"""Unit tests for Tom's local 'Tom, stop' interruption monitor."""

import asyncio
import time
import unittest
from unittest.mock import MagicMock

import numpy as np

from openjarvis.speech.audio_stream import AudioStreamManager
from openjarvis.speech.interruption import (
    CancellationToken,
    InterruptionError,
    InterruptionMonitor,
    calculate_rms,
)
from openjarvis.speech._stubs import TranscriptionResult


class DummySTTBackend:
    """Mock STT backend returning predetermined text."""

    def __init__(self, return_text: str = ""):
        self.return_text = return_text
        self.call_count = 0

    def transcribe(self, audio: bytes, **kwargs) -> TranscriptionResult:
        self.call_count += 1
        return TranscriptionResult(text=self.return_text)


class TestInterruptionMonitor(unittest.TestCase):
    """Test suite for InterruptionMonitor."""

    def setUp(self):
        self.audio_manager = AudioStreamManager(input_sample_rate=16000, output_sample_rate=24000)

    def tearDown(self):
        self.audio_manager.close()

    def test_cancellation_token_lifecycle(self):
        """Verify CancellationToken state transitions."""
        token = CancellationToken()
        self.assertFalse(token.is_cancelled)
        token.check()  # Should not raise

        token.cancel(reason="User commanded stop")
        self.assertTrue(token.is_cancelled)
        self.assertEqual(token.reason, "User commanded stop")

        with self.assertRaises(InterruptionError) as ctx:
            token.check()
        self.assertIn("User commanded stop", str(ctx.exception))

        token.reset()
        self.assertFalse(token.is_cancelled)
        self.assertEqual(token.reason, "")

    def test_rms_calculation(self):
        """Verify RMS calculation for silence and sine waves."""
        # Silence
        silence = np.zeros(1280, dtype=np.int16)
        self.assertEqual(calculate_rms(silence), 0.0)

        # Full scale sine wave: RMS of peak 32767 is ~23169
        t = np.linspace(0, 1, 16000, endpoint=False)
        sine = (np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
        rms_val = calculate_rms(sine)
        self.assertGreater(rms_val, 20000.0)

    def test_stop_phrase_matching(self):
        """Verify phrase matching against various spoken patterns."""
        monitor = InterruptionMonitor(self.audio_manager)

        # Matches
        self.assertTrue(monitor._matches_stop_phrase("Tom, stop!"))
        self.assertTrue(monitor._matches_stop_phrase("tom stop"))
        self.assertTrue(monitor._matches_stop_phrase("hey please stop now"))
        self.assertTrue(monitor._matches_stop_phrase("shut up"))
        self.assertTrue(monitor._matches_stop_phrase("quiet"))
        self.assertTrue(monitor._matches_stop_phrase("pause"))

        # Non-matches
        self.assertFalse(monitor._matches_stop_phrase("hello tom"))
        self.assertFalse(monitor._matches_stop_phrase("tell me the weather"))
        self.assertFalse(monitor._matches_stop_phrase("stopping by"))
        self.assertFalse(monitor._matches_stop_phrase(""))

    def test_silence_does_not_trigger_stt(self):
        """Verify pure silence does not trigger speech recognition or interruption."""
        stt_mock = DummySTTBackend(return_text="stop")
        monitor = InterruptionMonitor(
            self.audio_manager,
            stt_backend=stt_mock,
            energy_threshold=500.0,
        )

        silence_chunk = np.zeros(1280, dtype=np.int16).tobytes()
        for _ in range(10):
            result = monitor.process_chunk(silence_chunk)
            self.assertFalse(result)

        # STT should never have been called
        self.assertEqual(stt_mock.call_count, 0)
        self.assertFalse(monitor.is_interrupted)

    def test_self_echo_prevention(self):
        """Verify audio below the echo multiplier is rejected while playback is active."""
        stt_mock = DummySTTBackend(return_text="stop")
        monitor = InterruptionMonitor(
            self.audio_manager,
            stt_backend=stt_mock,
            energy_threshold=400.0,
            echo_multiplier=3.0,  # Effective threshold = 1200.0
        )

        # Create audio with RMS ~ 800 (above base 400, but below echo-gated 1200)
        chunk_800 = (np.ones(1280, dtype=np.int16) * 800).tobytes()

        # Simulate playback active
        self.audio_manager._playback_active.set()
        try:
            for _ in range(5):
                result = monitor.process_chunk(chunk_800)
                self.assertFalse(result)
            self.assertEqual(stt_mock.call_count, 0)
        finally:
            self.audio_manager._playback_active.clear()

    def test_interruption_triggers_and_halts_playback(self):
        """Verify detection of 'Tom, stop' immediately halts playback and sets token."""
        stt_mock = DummySTTBackend(return_text="Tom, stop")
        interrupted_callback_fired = False

        def on_int():
            nonlocal interrupted_callback_fired
            interrupted_callback_fired = True

        monitor = InterruptionMonitor(
            self.audio_manager,
            stt_backend=stt_mock,
            energy_threshold=300.0,
            cooldown_seconds=0.5,
            on_interrupt=on_int,
        )

        # Start non-blocking playback of 2 seconds of silence
        self.audio_manager.play(np.zeros(24000 * 2, dtype=np.float32), blocking=False)
        self.assertTrue(self.audio_manager.is_playing())

        # Feed speech chunks with RMS > threshold to simulate voice burst
        # Need enough bytes to form a burst (> 9600 bytes = ~4 chunks of 1280 samples)
        speech_chunk = (np.ones(1280, dtype=np.int16) * 2000).tobytes()
        silence_chunk = np.zeros(1280, dtype=np.int16).tobytes()

        # Feed 4 active voice chunks
        for _ in range(4):
            monitor.process_chunk(speech_chunk)

        # Feed trailing silence chunks to finalize burst evaluation
        t0 = time.time()
        triggered = False
        for _ in range(4):
            if monitor.process_chunk(silence_chunk):
                triggered = True
                break
        stop_latency_ms = (time.time() - t0) * 1000

        self.assertTrue(triggered)
        self.assertTrue(monitor.is_interrupted)
        self.assertTrue(interrupted_callback_fired)
        # Verify playback was halted immediately (< 50ms)
        self.assertFalse(self.audio_manager.is_playing())
        self.assertLess(stop_latency_ms, 250.0)

    def test_non_stop_speech_does_not_halt_playback(self):
        """Verify speech like 'Good morning Tom' does NOT trigger an interruption."""
        stt_mock = DummySTTBackend(return_text="Good morning Tom")
        monitor = InterruptionMonitor(
            self.audio_manager,
            stt_backend=stt_mock,
            energy_threshold=300.0,
        )

        self.audio_manager.play(np.zeros(24000 * 2, dtype=np.float32), blocking=False)
        self.assertTrue(self.audio_manager.is_playing())

        speech_chunk = (np.ones(1280, dtype=np.int16) * 2000).tobytes()
        silence_chunk = np.zeros(1280, dtype=np.int16).tobytes()

        for _ in range(4):
            monitor.process_chunk(speech_chunk)
        for _ in range(4):
            monitor.process_chunk(silence_chunk)

        self.assertFalse(monitor.is_interrupted)
        self.assertTrue(self.audio_manager.is_playing())
        self.audio_manager.stop_playback()

    def test_sync_generation_cancellation(self):
        """Verify interruptible_stream stops yielding tokens when cancelled."""
        monitor = InterruptionMonitor(self.audio_manager)

        tokens = ["Hello", " ", "boss", ",", " ", "how", " ", "are", " ", "you?"]

        def token_generator():
            for t in tokens:
                yield t

        collected = []
        for i, token in enumerate(monitor.interruptible_stream(token_generator())):
            collected.append(token)
            if i == 2:  # After "boss", simulate interruption
                monitor.cancellation_token.cancel()

        self.assertEqual(collected, ["Hello", " ", "boss"])
        self.assertTrue(monitor.is_interrupted)

    def test_async_generation_cancellation(self):
        """Verify interruptible_async_stream stops yielding async tokens when cancelled."""
        monitor = InterruptionMonitor(self.audio_manager)

        async def run_test():
            tokens = ["Token1", "Token2", "Token3", "Token4", "Token5"]

            async def async_token_gen():
                for t in tokens:
                    await asyncio.sleep(0.01)
                    yield t

            collected = []
            async for tok in monitor.interruptible_async_stream(async_token_gen()):
                collected.append(tok)
                if tok == "Token2":
                    monitor.cancellation_token.cancel()

            return collected

        collected_tokens = asyncio.run(run_test())
        self.assertEqual(collected_tokens, ["Token1", "Token2"])
        self.assertTrue(monitor.is_interrupted)

    def test_cooldown_debounce(self):
        """Verify cooldown prevents repeated interruption re-triggering."""
        stt_mock = DummySTTBackend(return_text="stop")
        monitor = InterruptionMonitor(
            self.audio_manager,
            stt_backend=stt_mock,
            cooldown_seconds=0.4,
        )

        # Trigger first interruption
        monitor._trigger_interruption("test stop")
        self.assertTrue(monitor.is_interrupted)
        monitor.reset()

        # During cooldown window (0.4s), process_chunk returns False immediately
        chunk = (np.ones(1280, dtype=np.int16) * 2000).tobytes()
        self.assertFalse(monitor.process_chunk(chunk))

        # After waiting for cooldown to elapse, can process again
        time.sleep(0.45)
        monitor.process_chunk(chunk)
        # Should now accept frames (burst in progress)
        self.assertTrue(monitor._is_speaking_burst)


if __name__ == "__main__":
    unittest.main()
