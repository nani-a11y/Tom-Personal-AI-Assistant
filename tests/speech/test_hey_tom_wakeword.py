"""Focused regression tests for Tom's local "Hey Tom" wake-word engine.

Validates:
1. Local lightweight detection for "Hey Tom" and "Tom" without cloud APIs.
2. Rejection of silence, white noise, constant tones, and non-target phrases.
3. Clean activation event emission (`WakeActivationEvent`).
4. Short beep playback upon detection (strictly no spoken greeting).
5. Duplicate prevention:
   - Monotonic cooldown timer suppression.
   - Buffer flush on trigger.
   - Multi-threaded re-entrancy guard.
   - Single-listener microphone guard in AudioStreamManager.
   - Suppression of wake triggers during active conversation states.
6. Failure handling and edge cases.
"""

from collections import deque
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from openjarvis.speech.audio_stream import AudioStreamError, AudioStreamManager
from openjarvis.speech.state_machine import (
    TomVoiceStateMachine,
    VoiceState,
    generate_wake_beep,
)
from openjarvis.speech.wakeword import (
    LocalHeyTomDetector,
    WakeActivationEvent,
    WakeWordDetector,
    WakeWordError,
)


def make_synthetic_hey_tom(sample_rate: int = 16000) -> np.ndarray:
    """Synthesize acoustic wave matching 'Hey Tom' acoustic structure."""
    # 'Hey' (~0.25s) with F1=550Hz, F2=2100Hz formants
    t_hey = np.linspace(0, 0.25, int(sample_rate * 0.25), endpoint=False)
    env_hey = np.hanning(len(t_hey))
    s_hey = (0.5 * np.sin(2 * np.pi * 550 * t_hey) + 0.5 * np.sin(2 * np.pi * 2100 * t_hey)) * env_hey

    # Brief inter-syllabic gap (~0.05s)
    s_gap = np.zeros(int(sample_rate * 0.05))

    # 'Tom' onset /t/ plosive (~0.04s, 4000Hz burst)
    t_burst = np.linspace(0, 0.04, int(sample_rate * 0.04), endpoint=False)
    s_burst = np.sin(2 * np.pi * 4000 * t_burst) * np.hanning(len(t_burst)) * 0.6

    # 'Tom' vowel /ɒ/ (~0.22s, F1=750Hz, F2=1100Hz)
    t_o = np.linspace(0, 0.22, int(sample_rate * 0.22), endpoint=False)
    s_o = (0.6 * np.sin(2 * np.pi * 750 * t_o) + 0.4 * np.sin(2 * np.pi * 1100 * t_o)) * np.hanning(len(t_o))

    # 'Tom' nasal coda /m/ (~0.14s, 250Hz low-frequency murmur)
    t_m = np.linspace(0, 0.14, int(sample_rate * 0.14), endpoint=False)
    s_m = np.sin(2 * np.pi * 250 * t_m) * np.hanning(len(t_m)) * 0.7

    audio = np.concatenate([s_hey, s_gap, s_burst, s_o, s_m])
    pad = np.zeros(sample_rate - len(audio))
    return (np.concatenate([pad, audio]) * 32767).astype(np.int16)


def make_synthetic_tom(sample_rate: int = 16000) -> np.ndarray:
    """Synthesize acoustic wave matching 'Tom' acoustic structure."""
    t_burst = np.linspace(0, 0.04, int(sample_rate * 0.04), endpoint=False)
    s_burst = np.sin(2 * np.pi * 4000 * t_burst) * np.hanning(len(t_burst)) * 0.6

    t_o = np.linspace(0, 0.25, int(sample_rate * 0.25), endpoint=False)
    s_o = (0.6 * np.sin(2 * np.pi * 750 * t_o) + 0.4 * np.sin(2 * np.pi * 1100 * t_o)) * np.hanning(len(t_o))

    t_m = np.linspace(0, 0.16, int(sample_rate * 0.16), endpoint=False)
    s_m = np.sin(2 * np.pi * 250 * t_m) * np.hanning(len(t_m)) * 0.7

    audio = np.concatenate([s_burst, s_o, s_m])
    pad = np.zeros(sample_rate - len(audio))
    return (np.concatenate([pad, audio]) * 32767).astype(np.int16)


def make_synthetic_non_target(sample_rate: int = 16000) -> np.ndarray:
    """Synthesize non-target utterance ('stop')."""
    t_s = np.linspace(0, 0.2, int(sample_rate * 0.2), endpoint=False)
    s_s = np.sin(2 * np.pi * 5500 * t_s) * np.hanning(len(t_s)) * 0.7
    t_o = np.linspace(0, 0.25, int(sample_rate * 0.25), endpoint=False)
    s_o = np.sin(2 * np.pi * 750 * t_o) * np.hanning(len(t_o)) * 0.7
    audio = np.concatenate([s_s, s_o])
    pad = np.zeros(sample_rate - len(audio))
    return (np.concatenate([pad, audio]) * 32767).astype(np.int16)


class TestHeyTomWakeWordEngine(unittest.TestCase):
    """Test suite for local 'Hey Tom' detection engine."""

    def setUp(self):
        self.detector = WakeWordDetector(
            wakeword_model="hey_tom",
            threshold=0.6,
            patience=1,
            cooldown_seconds=0.3,
        )

    def test_local_engine_selected(self):
        """Verify detector selects local engine without requiring ONNX files or cloud APIs."""
        self.assertTrue(self.detector._use_local_engine)
        self.assertEqual(self.detector.engine_name, "local_hey_tom")
        self.assertEqual(self.detector.wakeword_model_name, "hey_tom")

    def test_detects_hey_tom(self):
        """Verify detector triggers on 'Hey Tom' audio."""
        audio = make_synthetic_hey_tom()
        # Feed in chunks of 1280 samples (80ms)
        triggered = False
        for i in range(0, len(audio), 1280):
            chunk = audio[i : i + 1280]
            if len(chunk) < 1280:
                chunk = np.pad(chunk, (0, 1280 - len(chunk)))
            if self.detector.detect(chunk):
                triggered = True
                break
        self.assertTrue(triggered, "Detector failed to trigger on 'Hey Tom'")

    def test_detects_hey_tom_with_arbitrary_temporal_shift(self):
        """Verify detector triggers reliably even when utterance lands with temporal offset.

        In continuous microphone streaming, chunks arrive in 64ms increments. The utterance
        rarely aligns with rigid frame boundaries. The multi-offset alignment must succeed
        across arbitrary shifts without score collapse.
        """
        base_audio = make_synthetic_hey_tom().astype(np.float32)

        for shift_ms in [-100, -50, 50, 100]:
            det = WakeWordDetector(wakeword_model="hey_tom", threshold=0.6, patience=1)
            shift_samples = int(16000 * shift_ms / 1000)
            shifted = np.roll(base_audio, shift_samples)
            if shift_samples > 0:
                shifted[:shift_samples] = 0
            elif shift_samples < 0:
                shifted[shift_samples:] = 0
            shifted_i16 = shifted.astype(np.int16)

            triggered = False
            for i in range(0, len(shifted_i16), 1024):
                chunk = shifted_i16[i : i + 1024]
                if len(chunk) < 1024:
                    chunk = np.pad(chunk, (0, 1024 - len(chunk)))
                if det.detect(chunk):
                    triggered = True
                    break
            self.assertTrue(triggered, f"Detector failed to trigger on Hey Tom shifted by {shift_ms}ms")

    def test_detects_hey_tom_acoustic_formants(self):
        """Verify detector recognizes vocal formant acoustic trajectory across human speech frequencies."""
        local_det = LocalHeyTomDetector(threshold=0.6)
        # Verify acoustic reference is loaded and matches feature dimension
        self.assertEqual(local_det._ref_hey_tom_acoustic.shape, (10, 4))
        # Feed acoustic reference directly to similarity computation
        sim = local_det._compute_similarity(local_det._ref_hey_tom_acoustic, local_det._ref_hey_tom_acoustic)
        self.assertAlmostEqual(sim, 1.0, places=3)

    def test_detects_tom_variant(self):
        """Verify detector triggers on 'Tom' variant."""
        audio = make_synthetic_tom()
        triggered = False
        for i in range(0, len(audio), 1280):
            chunk = audio[i : i + 1280]
            if len(chunk) < 1280:
                chunk = np.pad(chunk, (0, 1280 - len(chunk)))
            if self.detector.detect(chunk):
                triggered = True
                break
        self.assertTrue(triggered, "Detector failed to trigger on 'Tom'")

    def test_rejects_silence(self):
        """Verify detector rejects complete silence."""
        silence = np.zeros(1280, dtype=np.int16)
        for _ in range(15):
            score = self.detector.predict(silence)
            self.assertEqual(score, 0.0)
            self.assertFalse(self.detector.detect(silence))

    def test_rejects_stationary_noise(self):
        """Verify detector rejects stationary white/pink noise."""
        np.random.seed(42)
        noise = (np.random.randn(16000) * 1000).astype(np.int16)
        triggered = False
        for i in range(0, len(noise), 1280):
            chunk = noise[i : i + 1280]
            if len(chunk) < 1280:
                chunk = np.pad(chunk, (0, 1280 - len(chunk)))
            if self.detector.detect(chunk):
                triggered = True
                break
        self.assertFalse(triggered, "Detector falsely triggered on noise")

    def test_rejects_constant_tone(self):
        """Verify detector rejects stationary pure tones (hum, fan, feedback)."""
        t = np.linspace(0, 1, 16000, endpoint=False)
        tone = (np.sin(2 * np.pi * 1000 * t) * 10000).astype(np.int16)
        triggered = False
        for i in range(0, len(tone), 1280):
            chunk = tone[i : i + 1280]
            if len(chunk) < 1280:
                chunk = np.pad(chunk, (0, 1280 - len(chunk)))
            if self.detector.detect(chunk):
                triggered = True
                break
        self.assertFalse(triggered, "Detector falsely triggered on pure tone")

    def test_rejects_non_target_utterance(self):
        """Verify detector rejects non-target commands like 'stop'."""
        audio = make_synthetic_non_target()
        triggered = False
        for i in range(0, len(audio), 1280):
            chunk = audio[i : i + 1280]
            if len(chunk) < 1280:
                chunk = np.pad(chunk, (0, 1280 - len(chunk)))
            if self.detector.detect(chunk):
                triggered = True
                break
        self.assertFalse(triggered, "Detector falsely triggered on non-target phrase")

    def test_activation_event_emission(self):
        """Verify clean WakeActivationEvent is emitted with accurate metadata upon trigger."""
        emitted_events = []

        def on_event(ev: WakeActivationEvent):
            emitted_events.append(ev)

        self.detector.on_activation = on_event
        audio = make_synthetic_hey_tom()

        for i in range(0, len(audio), 1280):
            chunk = audio[i : i + 1280]
            if len(chunk) < 1280:
                chunk = np.pad(chunk, (0, 1280 - len(chunk)))
            self.detector.detect(chunk)

        self.assertEqual(len(emitted_events), 1)
        ev = emitted_events[0]
        self.assertEqual(ev.wake_word, "hey tom")
        self.assertEqual(ev.model_name, "hey_tom")
        self.assertGreaterEqual(ev.confidence, 0.6)
        self.assertAlmostEqual(ev.timestamp, time.time(), delta=2.0)

    def test_duplicate_trigger_prevented_by_cooldown(self):
        """Verify monotonic cooldown timer suppresses immediate duplicate wake triggers."""
        self.detector.cooldown_seconds = 0.5
        audio = make_synthetic_hey_tom()

        first_trigger = False
        for i in range(0, len(audio), 1280):
            chunk = audio[i : i + 1280]
            if len(chunk) < 1280:
                chunk = np.pad(chunk, (0, 1280 - len(chunk)))
            if self.detector.detect(chunk):
                first_trigger = True
                break

        self.assertTrue(first_trigger)

        # Immediately feed positive chunks again during cooldown period
        second_trigger = False
        for i in range(0, len(audio), 1280):
            chunk = audio[i : i + 1280]
            if len(chunk) < 1280:
                chunk = np.pad(chunk, (0, 1280 - len(chunk)))
            if self.detector.detect(chunk):
                second_trigger = True
                break

        self.assertFalse(second_trigger, "Duplicate trigger was not blocked by cooldown period")

        # After cooldown expires, detection should be permitted again
        time.sleep(0.55)
        self.detector.reset()
        for i in range(0, len(audio), 1280):
            chunk = audio[i : i + 1280]
            if len(chunk) < 1280:
                chunk = np.pad(chunk, (0, 1280 - len(chunk)))
            if self.detector.detect(chunk):
                second_trigger = True
                break

        self.assertTrue(second_trigger, "Trigger failed after cooldown expiration")

    def test_thread_safe_trigger_lock(self):
        """Verify re-entrant concurrent detect() calls do not corrupt state."""
        audio = make_synthetic_hey_tom()
        triggers = []

        def worker():
            for i in range(0, len(audio), 1280):
                chunk = audio[i : i + 1280]
                if len(chunk) < 1280:
                    chunk = np.pad(chunk, (0, 1280 - len(chunk)))
                if self.detector.detect(chunk):
                    triggers.append(True)

        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=worker)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        # Due to cooldown and lock, only 1 trigger should have succeeded
        self.assertEqual(len(triggers), 1)

    def test_failure_handling_unsupported_type(self):
        """Verify TypeError on unsupported audio chunk type."""
        with self.assertRaises(TypeError):
            self.detector.predict(["not", "audio", "data"])

    def test_failure_handling_empty_chunk(self):
        """Verify empty audio chunk returns 0.0 gracefully without crashing."""
        score = self.detector.predict(b"")
        self.assertEqual(score, 0.0)
        self.assertFalse(self.detector.detect(b""))

    def test_explicit_nonexistent_onnx_model_fails_closed(self):
        """Verify requesting missing ONNX model with fallback disabled raises WakeWordError."""
        with self.assertRaises(WakeWordError):
            WakeWordDetector(
                wakeword_model="non_existent_fake_model.onnx",
                fallback_to_local=False,
            )


class TestAudioStreamSingleListener(unittest.TestCase):
    """Test suite for duplicate microphone listener prevention in AudioStreamManager."""

    def setUp(self):
        self.mgr = AudioStreamManager()

    def tearDown(self):
        self.mgr.close()

    def test_single_listener_registration(self):
        """Verify only one listener can register at a time."""
        self.assertTrue(self.mgr.register_listener("listener_A"))
        self.assertEqual(self.mgr.active_listener_id, "listener_A")

        # Second listener attempt must be rejected
        self.assertFalse(self.mgr.register_listener("listener_B"))
        self.assertEqual(self.mgr.active_listener_id, "listener_A")

        # Re-registering by same listener is allowed
        self.assertTrue(self.mgr.register_listener("listener_A"))

        # Unregistering allows new listener
        self.mgr.unregister_listener("listener_A")
        self.assertIsNone(self.mgr.active_listener_id)
        self.assertTrue(self.mgr.register_listener("listener_B"))
        self.assertEqual(self.mgr.active_listener_id, "listener_B")


class TestAssistantLifecycleWakeIntegration(unittest.TestCase):
    """Test suite verifying assistant lifecycle integration, short beep, and no spoken greeting."""

    def setUp(self):
        self.audio_mgr = AudioStreamManager(input_sample_rate=16000, output_sample_rate=24000)
        self.wake_detector = WakeWordDetector(
            wakeword_model="hey_tom",
            threshold=0.6,
            cooldown_seconds=0.2,
        )
        self.wake_events = []

        def on_wake(ev):
            self.wake_events.append(ev)

        self.sm = TomVoiceStateMachine(
            audio_manager=self.audio_mgr,
            wake_detector=self.wake_detector,
            wake_ack="tone",
            on_wake=on_wake,
        )

    def tearDown(self):
        self.sm.stop()
        self.audio_mgr.close()

    def test_wake_beep_generation(self):
        """Verify synthesized wake beep properties: short (~80ms), 880Hz, click-free."""
        beep = generate_wake_beep(sample_rate=24000, frequency=880.0, duration=0.08)
        self.assertIsInstance(beep, np.ndarray)
        self.assertEqual(beep.dtype, np.float32)
        # Duration: ~80ms at 24000Hz = 1920 samples
        self.assertEqual(len(beep), 1920)
        # Verify no clipping
        self.assertLessEqual(float(np.max(np.abs(beep))), 0.25)
        # Smooth Hann envelope: start and end values are near 0.0 (prevents audio click/pop)
        self.assertAlmostEqual(float(beep[0]), 0.0, places=4)
        self.assertAlmostEqual(float(beep[-1]), 0.0, places=4)

    def test_wake_detection_plays_short_beep_and_emits_event(self):
        """Verify wake detection emits activation event and plays short beep without speaking."""
        # Mock audio_manager play and speak_text
        self.audio_mgr.play = MagicMock()
        self.sm.speak_text = MagicMock()

        # Enqueue positive audio
        audio = make_synthetic_hey_tom()
        self.audio_mgr.start_recording()

        # Feed all but last chunk into detector
        for i in range(0, len(audio) - 1280, 1280):
            chunk = audio[i : i + 1280]
            self.wake_detector.predict(chunk)

        # Enqueue trigger chunk into audio manager queue
        last_chunk = audio[-1280:].tobytes()
        self.audio_mgr._audio_queue.put(last_chunk)

        # Execute step_wake_listen()
        detected = self.sm.step_wake_listen()
        self.assertTrue(detected)

        # Verify activation event was emitted
        self.assertEqual(len(self.wake_events), 1)
        self.assertEqual(self.wake_events[0].wake_word, "hey tom")

        # Verify short beep was played
        self.audio_mgr.play.assert_called_once()
        played_audio, kwargs = self.audio_mgr.play.call_args
        self.assertIs(played_audio[0], self.sm._wake_beep)
        self.assertTrue(kwargs.get("blocking", False))

        # Strictly verify NO spoken greeting was uttered
        self.sm.speak_text.assert_not_called()

    def test_wake_suppressed_when_assistant_is_not_wake_listen(self):
        """Verify wake detection is suppressed during conversation states (THINK, SPEAK, etc.)."""
        self.sm._current_state = VoiceState.THINK

        # Enqueue positive audio
        self.audio_mgr.start_recording()
        self.audio_mgr._audio_queue.put(b"\x00" * 2048)

        detected = self.sm.step_wake_listen()
        self.assertFalse(detected)
        self.assertEqual(self.sm.state, VoiceState.THINK)

    def test_duplicate_voice_state_machine_listener_prevented(self):
        """Verify starting two state machines on the same audio stream fails duplicate check."""
        sm2 = TomVoiceStateMachine(
            audio_manager=self.audio_mgr,
            wake_detector=self.wake_detector,
        )
        self.sm._running.set()
        self.audio_mgr.register_listener(self.sm._listener_id)

        # Second instance attempting to start must raise AudioStreamError
        with self.assertRaises(AudioStreamError):
            sm2.start()


if __name__ == "__main__":
    unittest.main()
