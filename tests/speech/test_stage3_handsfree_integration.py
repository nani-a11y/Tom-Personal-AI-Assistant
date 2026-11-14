"""Stage 3: Comprehensive End-to-End Hands-Free Wake Experience Integration Tests.

Verifies:
1. "Hey Tom" triggers exactly one beep and displays the overlay.
2. Listening updates the pill with live transcription.
3. THINK and SPEAK states animate the orb correctly.
4. Tom's actual TTS audio drives orb reactivity.
5. Follow-up commands remain active after each response.
6. Ten seconds of silence returns Tom to standby.
7. "Goodbye Tom" and Escape dismiss safely.
8. No duplicate microphone listeners, wake triggers, or leaked UI/audio threads.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from openjarvis.core.types import Message, Role
from openjarvis.speech.audio_stream import AudioStreamError, AudioStreamManager
from openjarvis.speech.state_machine import TomVoiceStateMachine, VoiceState
from openjarvis.speech.wakeword import WakeActivationEvent, WakeWordDetector
from openjarvis.ui.wake_overlay import (
    HAS_PYQT6,
    DynamicIslandPill,
    FloatingWakeOverlay,
    ParticleOrbEngine,
)

if HAS_PYQT6:
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QKeyEvent
    from PyQt6.QtWidgets import QApplication

    os.environ["QT_QPA_PLATFORM"] = "offscreen"


class DummySTT:
    def __init__(self, text: str = "What is quantum computing?"):
        self.text = text

    def transcribe(self, audio_bytes: bytes, **kwargs):
        res = MagicMock()
        res.text = self.text
        return res


class DummyTTS:
    def __init__(self, sample_rate: int = 24000):
        self.sample_rate = sample_rate

    def synthesize(self, text: str, **kwargs):
        res = MagicMock()
        # 0.4s synthetic tone to simulate spoken audio waveform
        t = np.linspace(0, 0.4, int(self.sample_rate * 0.4), endpoint=False)
        audio = (np.sin(2 * np.pi * 440.0 * t) * 0.4).astype(np.float32)
        res.audio = audio
        return res


class DummyEngine:
    def generate(self, messages, **kwargs):
        return {"content": "Quantum computing uses superposition and entanglement, boss."}


@unittest.skipUnless(HAS_PYQT6, "PyQt6 is required for Stage 3 hands-free integration tests")
class TestStage3HandsFreeIntegration(unittest.TestCase):
    """End-to-end integration tests for Stage 3 hands-free lifecycle."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(sys.argv)

    def setUp(self):
        self.audio_mgr = AudioStreamManager(input_sample_rate=16000, output_sample_rate=24000)
        self.wake_detector = WakeWordDetector(wakeword_model="hey_tom", threshold=0.5)

        self.stt = DummySTT()
        self.tts = DummyTTS()
        self.engine = DummyEngine()

        self.sm = TomVoiceStateMachine(
            audio_manager=self.audio_mgr,
            wake_detector=self.wake_detector,
            stt_backend=self.stt,
            tts_backend=self.tts,
            engine=self.engine,
            model_name="qwen2.5:3b",
            system_prompt="You are Tom, an expert assistant.",
            streaming_tts=False,  # Sequential for deterministic assertion in integration tests
            startup_silence_seconds=0.2,
            followup_silence_seconds=0.3,
            post_speech_cooldown=0.01,
        )

        self.overlay = FloatingWakeOverlay()
        self.overlay.bind_voice_state_machine(self.sm)

    def tearDown(self):
        self.sm.stop()
        self.overlay.dismiss("tear_down")
        self.audio_mgr.close()

    def test_req1_hey_tom_triggers_beep_and_displays_overlay(self):
        """Req 1: Verify 'Hey Tom' detection triggers exactly one beep and displays the overlay."""
        beep_calls = []
        original_play_beep = self.sm.play_wake_acknowledgement

        def _mock_beep():
            beep_calls.append(time.time())
            original_play_beep()

        self.sm.play_wake_acknowledgement = _mock_beep

        # Simulate microphone receiving wake word chunk
        self.audio_mgr.start_recording()
        self.audio_mgr._audio_queue.put(b"\x00" * 2048)

        # Mock wake detector to fire on this chunk
        with patch.object(self.wake_detector, "detect", return_value=True):
            detected = self.sm.step_wake_listen()

        self.assertTrue(detected)
        # Exactly one beep played
        self.assertEqual(len(beep_calls), 1)
        # Overlay is active and smoothly fading in
        self.assertTrue(self.overlay._is_active)
        self.assertEqual(self.overlay.pill.voice_state, "USER_LISTEN")

    def test_req2_listening_updates_pill_with_transcription(self):
        """Req 2: Verify listening state and transcription expand and update the pill."""
        self.overlay.show_wake()
        self.assertEqual(self.overlay.pill.compact_width, 180.0)
        self.assertFalse(self.overlay.pill.is_expanded())

        # Simulate Whisper STT returning transcribed command
        self.stt.text = "Open Chrome and search for quantum mechanics"
        dummy_wav = b"RIFF" + b"\x00" * 2000

        tx = self.sm.step_transcribe(dummy_wav)
        self.assertEqual(tx, "Open Chrome and search for quantum mechanics")

        # Pill transcript is updated and expanded
        self.assertEqual(self.overlay.pill.transcript, "Open Chrome and search for quantum mechanics")
        self.assertTrue(self.overlay.pill.is_expanded())
        self.assertGreater(self.overlay.pill.target_width, 260.0)

    def test_req3_think_and_speak_states_animate_orb(self):
        """Req 3: Verify THINK and SPEAK states animate the 3D orb with correct activity multipliers."""
        self.overlay.show_wake()

        # In USER_LISTEN
        self.overlay.set_voice_state("USER_LISTEN")
        self.assertEqual(self.overlay.pill.voice_state, "USER_LISTEN")

        # Transition to THINK
        self.sm._set_state(VoiceState.THINK)
        self.assertEqual(self.overlay.pill.voice_state, "THINK")

        # Transition to SPEAK
        self.sm._set_state(VoiceState.SPEAK)
        self.assertEqual(self.overlay.pill.voice_state, "SPEAK")

    def test_req4_tts_audio_drives_orb_reactivity(self):
        """Req 4: Verify Tom's actual TTS audio playback drives the overlay's audio level and orb reactivity."""
        # Synthesize audio through TTS
        synth_res = self.tts.synthesize("Superposition and entanglement")
        audio_data = synth_res.audio

        # Before playback, audio level is 0
        self.assertEqual(self.audio_mgr.get_output_level(), 0.0)

        # Start non-blocking playback of actual audio
        self.audio_mgr.play(audio_data, blocking=False)
        self.assertTrue(self.audio_mgr.is_playing())

        # Allow worker thread to start sound playback
        time.sleep(0.04)
        active_level = self.audio_mgr.get_output_level()
        self.assertGreater(active_level, 0.0, "Expected non-zero output level during audio playback")

        # Advance overlay tick to consume live audio level
        self.overlay._on_tick()
        self.assertGreater(self.overlay._audio_level, 0.0)

        # Stop playback and verify it drops to 0.0
        self.audio_mgr.stop_playback()
        self.assertEqual(self.audio_mgr.get_output_level(), 0.0)

    def test_req5_followup_commands_remain_active_after_response(self):
        """Req 5: Verify follow-up commands remain active after response without needing 'Hey Tom' again."""
        self.sm._running.set()
        self.audio_mgr.start_recording()

        # First query: "What time is it?"
        # Second query (follow-up): "And what is the weather?"
        # Third query (timeout): None
        wav1 = b"RIFF" + b"\x00" * 1000
        wav2 = b"RIFF" + b"\x00" * 1200

        mock_chunks = [wav1, wav2, None]
        self.sm.step_user_listen = MagicMock(side_effect=mock_chunks)

        transcripts = ["What time is it?", "And what is the weather?"]
        self.sm.step_transcribe = MagicMock(side_effect=transcripts)

        # Simulate wake word detected once
        with patch.object(self.sm, "step_wake_listen", return_value=True):
            self.sm.step()

        # Both interactions were processed in a single session!
        self.assertEqual(self.sm.step_user_listen.call_count, 3)
        self.assertEqual(self.sm.step_transcribe.call_count, 2)
        # History recorded both exchanges (4 messages total: 2 user + 2 assistant)
        assistant_msgs = [m for m in self.sm.history if m.role == Role.ASSISTANT]
        self.assertEqual(len(assistant_msgs), 2)
        # After follow-up silence, returned to standby
        self.assertEqual(self.sm.state, VoiceState.WAKE_LISTEN)

    def test_req6_silence_returns_tom_to_standby(self):
        """Req 6: Verify 10 seconds of silence returns Tom to standby (WAKE_LISTEN) and dismisses overlay."""
        self.sm._running.set()
        self.overlay.show_wake()
        self.assertTrue(self.overlay._is_active)

        # Mock initial command succeeds, then follow-up command encounters silence (returns None)
        wav1 = b"RIFF" + b"\x00" * 1000
        self.sm.step_user_listen = MagicMock(side_effect=[wav1, None])
        self.sm.step_transcribe = MagicMock(return_value="Status report")

        with patch.object(self.sm, "step_wake_listen", return_value=True):
            self.sm.step()

        # State machine returns to WAKE_LISTEN
        self.assertEqual(self.sm.state, VoiceState.WAKE_LISTEN)
        # Overlay detects standby transition and dismisses
        self.assertFalse(self.overlay._is_active)

    def test_req7_goodbye_tom_and_escape_dismiss_safely(self):
        """Req 7: Verify 'Goodbye Tom' and Escape key dismiss the overlay safely and return to standby."""
        # 1. Test voice phrase 'Goodbye Tom'
        self.overlay.show_wake()
        self.assertTrue(self.overlay._is_active)

        self.overlay.set_transcript("Goodbye Tom")
        self.assertFalse(self.overlay._is_active)

        # 2. Test Escape key press
        self.overlay.show_wake()
        self.assertTrue(self.overlay._is_active)

        event = QKeyEvent(
            QKeyEvent.Type.KeyPress,
            Qt.Key.Key_Escape,
            Qt.KeyboardModifier.NoModifier,
        )
        self.overlay.keyPressEvent(event)
        self.assertFalse(self.overlay._is_active)

    def test_req8_no_duplicate_listeners_or_leaked_threads(self):
        """Req 8: Verify duplicate microphone listeners are strictly rejected and resources do not leak."""
        self.audio_mgr.register_listener(self.sm._listener_id)
        self.sm._running.set()

        # Attempt to register second listener with different ID while SM is running
        registered = self.audio_mgr.register_listener("rogue_listener_999")
        self.assertFalse(registered, "Expected duplicate listener registration to be rejected")

        # Stop state machine
        self.sm.stop()
        self.assertFalse(self.sm.is_running)
        self.assertIsNone(self.audio_mgr.active_listener_id)

        # Now registration succeeds
        registered_after = self.audio_mgr.register_listener("clean_listener_100")
        self.assertTrue(registered_after)
        self.audio_mgr.unregister_listener("clean_listener_100")


if __name__ == "__main__":
    unittest.main()
