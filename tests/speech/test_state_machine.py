"""Unit tests for Tom's continuous voice state machine."""

import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from openjarvis.core.types import Message, Role
from openjarvis.speech.audio_stream import AudioStreamManager
from openjarvis.speech.interruption import InterruptionMonitor
from openjarvis.speech.state_machine import (
    TomVoiceStateMachine,
    VoiceState,
    generate_ack_chime,
)
from openjarvis.speech.wakeword import WakeWordDetector
from openjarvis.speech._stubs import TranscriptionResult


class DummySTT:
    def __init__(self, text: str = "What time is it?"):
        self.text = text
    def transcribe(self, audio: bytes, **kwargs) -> TranscriptionResult:
        return TranscriptionResult(text=self.text)


class DummyTTS:
    def synthesize(self, text: str, **kwargs):
        class Result:
            audio = np.zeros(24000, dtype=np.float32)
            sample_rate = 24000
        return Result()


class DummyEngine:
    def __init__(self, response: str = "It is 2:30 AM, boss."):
        self.response = response
    def generate(self, messages, **kwargs):
        return {"content": self.response}


class DummyWakeDetector:
    def __init__(self, should_detect: bool = True):
        self.should_detect = should_detect
        self.detect_calls = 0
    def detect(self, chunk) -> bool:
        self.detect_calls += 1
        return self.should_detect
    def reset(self):
        pass


class TestTomVoiceStateMachine(unittest.TestCase):
    """Test suite for TomVoiceStateMachine."""

    def setUp(self):
        self.audio_mgr = AudioStreamManager(input_sample_rate=16000, output_sample_rate=24000)
        self.wake_detector = DummyWakeDetector(should_detect=True)
        self.stt = DummySTT("Hello Tom")
        self.tts = DummyTTS()
        self.engine = DummyEngine("Hello boss, how can I help you?")

        self.state_changes = []
        def on_change(old_s, new_s):
            self.state_changes.append((old_s, new_s))

        self.sm = TomVoiceStateMachine(
            audio_manager=self.audio_mgr,
            wake_detector=self.wake_detector,
            stt_backend=self.stt,
            tts_backend=self.tts,
            engine=self.engine,
            silence_threshold=200.0,
            silence_seconds=0.2,
            startup_silence_seconds=0.5,
            max_record_seconds=2.0,
            post_speech_cooldown=0.1,
            wake_ack="none",  # Silent during unit tests
            on_state_change=on_change,
        )

    def tearDown(self):
        self.sm.stop()
        self.audio_mgr.close()

    def test_ack_chime_generation(self):
        """Verify the synthesized acknowledgement chime audio properties."""
        chime = generate_ack_chime(sample_rate=24000)
        self.assertIsInstance(chime, np.ndarray)
        self.assertEqual(chime.dtype, np.float32)
        self.assertGreater(len(chime), 0)
        # Check max amplitude does not clip (> 0 and <= 1.0)
        max_amp = float(np.max(np.abs(chime)))
        self.assertGreater(max_amp, 0.05)
        self.assertLessEqual(max_amp, 1.0)

    def test_risky_action_detection(self):
        """Verify detection of destructive actions."""
        self.assertTrue(self.sm.is_risky_action("rm -rf /home/user/docs"))
        self.assertTrue(self.sm.is_risky_action("rm -r testdir"))
        self.assertTrue(self.sm.is_risky_action("reboot"))
        self.assertTrue(self.sm.is_risky_action("shutdown now"))
        self.assertFalse(self.sm.is_risky_action("read the file readme.md"))
        self.assertFalse(self.sm.is_risky_action("what is the weather in London?"))

    def test_risky_action_requires_confirmation(self):
        """Verify that risky action is blocked if user declines confirmation."""
        self.sm.confirm_callback = lambda prompt: False
        res = self.sm.step_think("rm -rf /important_files")
        self.assertIn("cancelled by user confirmation", res.lower())

    def test_step_wake_listen_success(self):
        """Verify step_wake_listen detects wake word and updates state."""
        # Feed dummy chunk into audio manager
        self.audio_mgr.start_recording()
        self.audio_mgr._audio_queue.put(b"\x00" * 2048)

        detected = self.sm.step_wake_listen()
        self.assertTrue(detected)
        self.assertEqual(self.sm.state, VoiceState.WAKE_LISTEN)

    def test_user_listen_timeout(self):
        """Verify USER_LISTEN returns None if startup silence expires."""
        self.sm.startup_silence_seconds = 0.2
        self.sm._running.set()
        self.audio_mgr.start_recording()

        # Mock read_chunk to return pure silence so ambient room noise doesn't interfere
        silence_chunk = b"\x00" * 2048
        t0 = time.time()
        with patch.object(self.audio_mgr, "read_chunk", return_value=silence_chunk):
            wav_res = self.sm.step_user_listen()
        dur = time.time() - t0

        self.assertIsNone(wav_res)
        self.assertGreaterEqual(dur, 0.18)

    def test_step_transcribe_and_think(self):
        """Verify speech transcription and engine thinking."""
        dummy_wav = b"RIFF" + b"\x00" * 40
        self.stt.text = "Tell me a joke"

        tx = self.sm.step_transcribe(dummy_wav)
        self.assertEqual(tx, "Tell me a joke")

        resp = self.sm.step_think(tx)
        self.assertEqual(resp, "Hello boss, how can I help you?")
        self.assertEqual(len(self.sm.history), 2)
        self.assertEqual(self.sm.history[-2].role, Role.USER)
        self.assertEqual(self.sm.history[-1].role, Role.ASSISTANT)

    def test_cancel_command_in_transcribe_aborts_thinking(self):
        """Verify saying 'Tom, stop' or 'never mind' cleanly aborts."""
        res = self.sm.step_think("never mind")
        self.assertIn("Cancelled", res)

    def test_speak_interruption(self):
        """Verify speak_text stops immediately when interrupted."""
        self.sm._running.set()

        # Mock interruption monitor triggering during playback
        self.sm.interruption_monitor.cancellation_token.cancel("User said stop")

        completed = self.sm.speak_text("This is a long response that should be interrupted.", interruptible=True)
        self.assertFalse(completed)

    def test_full_cycle_step(self):
        """Verify complete WAKE -> LISTEN -> TRANSCRIBE -> THINK -> SPEAK cycle."""
        self.sm._running.set()
        self.audio_mgr.start_recording = MagicMock()
        self.audio_mgr.play_pcm = MagicMock()

        # 1. Enqueue chunk for wake word
        self.audio_mgr._audio_queue.put(b"\x00" * 2048)

        # 2. Mock step_user_listen to return dummy WAV
        dummy_wav = b"RIFF" + b"\x00" * 1000
        self.sm.step_user_listen = MagicMock(return_value=dummy_wav)

        # 3. Execute one full step
        self.sm.step()

        # Verify state returned to WAKE_LISTEN
        self.assertEqual(self.sm.state, VoiceState.WAKE_LISTEN)
        # Verify history recorded exchange
        self.assertEqual(len(self.sm.history), 2)


if __name__ == "__main__":
    unittest.main()
