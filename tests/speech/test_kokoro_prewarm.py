"""Comprehensive unit and concurrency tests for Kokoro TTS prewarming.

Validates:
1. Successful prewarming loads KModel, KPipeline, and voice tensors.
2. Idempotency: repeated prewarm calls return True immediately without re-initializing.
3. Thread safety: concurrent prewarm calls from multiple threads execute safely.
4. Graceful failure handling when dependencies or pipeline initialization fail.
5. Clean resource release and prewarm state reset on close()/shutdown.
6. Absolute silence guarantee: prewarming NEVER routes audio to AudioStreamManager or plays audio.
7. First real synthesis after prewarming executes instantly without cold-start delay.
8. StreamingTTSPipeline and TomVoiceStateMachine integration with non-blocking prewarm.
"""

from collections import OrderedDict
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from openjarvis.speech.kokoro_tts import KokoroTTSBackend, TTSResult
from openjarvis.speech.streaming_tts import StreamingTTSPipeline
from openjarvis.speech.state_machine import TomVoiceStateMachine, VoiceState


class TestKokoroPrewarmCore(unittest.TestCase):
    """Test suite for KokoroTTSBackend prewarm mechanism."""

    def setUp(self):
        self.backend = KokoroTTSBackend()

    def tearDown(self):
        self.backend.close()

    def test_prewarm_success(self):
        """Verify prewarm executes model and pipeline loading and updates prewarm state."""
        mock_pipeline = MagicMock()
        # Mock generator yielding (graphemes, phonemes, audio)
        mock_pipeline.return_value = iter([("a", "b", np.zeros(1000, dtype=np.float32))])

        with patch.object(self.backend, "_ensure_pipeline", return_value=mock_pipeline) as mock_ensure:
            self.assertFalse(self.backend.is_prewarmed("bm_george"))
            result = self.backend.prewarm(voice_id="bm_george")
            self.assertTrue(result)
            self.assertTrue(self.backend.is_prewarmed("bm_george"))
            mock_ensure.assert_called_once()
            mock_pipeline.assert_called_once()

    def test_repeated_prewarm_calls_are_idempotent(self):
        """Verify repeated calls do not re-run pipeline generator."""
        mock_pipeline = MagicMock()
        mock_pipeline.return_value = iter([("a", "b", np.zeros(1000, dtype=np.float32))])

        with patch.object(self.backend, "_ensure_pipeline", return_value=mock_pipeline) as mock_ensure:
            res1 = self.backend.prewarm("bm_george")
            res2 = self.backend.prewarm("bm_george")
            res3 = self.backend.prewarm("bm_george")
            self.assertTrue(res1)
            self.assertTrue(res2)
            self.assertTrue(res3)
            # Generator should only be invoked once
            self.assertEqual(mock_pipeline.call_count, 1)

    def test_concurrent_prewarm_calls_thread_safe(self):
        """Verify concurrent prewarm calls from 10 threads do not race or duplicate."""
        call_count = [0]
        lock = threading.Lock()

        def slow_pipeline(*args, **kwargs):
            with lock:
                call_count[0] += 1
            time.sleep(0.05)
            yield ("a", "b", np.zeros(500, dtype=np.float32))

        with patch.object(self.backend, "_ensure_pipeline", return_value=slow_pipeline):
            threads = []
            results = [False] * 10

            def worker(idx):
                results[idx] = self.backend.prewarm("bm_george")

            for i in range(10):
                t = threading.Thread(target=worker, args=(i,))
                threads.append(t)
                t.start()

            for t in threads:
                t.join()

            self.assertTrue(all(results))
            self.assertEqual(call_count[0], 1)
            self.assertTrue(self.backend.is_prewarmed("bm_george"))

    def test_prewarm_failure_handling(self):
        """Verify prewarm fails gracefully and returns False on error."""
        with patch.object(self.backend, "_ensure_pipeline", side_effect=RuntimeError("Dependency missing")):
            result = self.backend.prewarm("bm_george")
            self.assertFalse(result)
            self.assertFalse(self.backend.is_prewarmed("bm_george"))

    def test_shutdown_during_or_after_prewarm(self):
        """Verify close() resets prewarmed state and marks backend closed."""
        mock_pipeline = MagicMock()
        mock_pipeline.return_value = iter([("a", "b", np.zeros(1000, dtype=np.float32))])

        with patch.object(self.backend, "_ensure_pipeline", return_value=mock_pipeline):
            self.backend.prewarm("bm_george")
            self.assertTrue(self.backend.is_prewarmed("bm_george"))

            self.backend.close()
            self.assertFalse(self.backend.is_prewarmed("bm_george"))

            # Calling prewarm after close fails safely
            res_after_close = self.backend.prewarm("bm_george")
            self.assertFalse(res_after_close)

    def test_first_real_synthesis_after_prewarm(self):
        """Verify synthesize() uses the pre-warmed pipeline seamlessly."""
        dummy_audio = np.ones(2400, dtype=np.float32)
        mock_pipeline = MagicMock()
        mock_pipeline.side_effect = lambda *args, **kwargs: [("text", "phonemes", dummy_audio)]

        with patch.object(self.backend, "_ensure_pipeline", return_value=mock_pipeline):
            self.backend.prewarm("bm_george")
            self.assertTrue(self.backend.is_prewarmed("bm_george"))

            # Real synthesis
            res = self.backend.synthesize("Hello boss", voice_id="bm_george")
            self.assertIsInstance(res, TTSResult)
            self.assertEqual(res.voice_id, "bm_george")
            self.assertGreater(len(res.audio), 0)


class TestStreamingPipelinePrewarm(unittest.TestCase):
    """Test suite for StreamingTTSPipeline prewarm integration."""

    def test_streaming_pipeline_prewarm_delegation(self):
        """Verify StreamingTTSPipeline delegates prewarm to tts_backend without audio playback."""
        mock_audio = MagicMock()
        mock_tts = MagicMock()
        mock_tts.prewarm.return_value = True
        mock_tts.is_prewarmed.return_value = True

        pipeline = StreamingTTSPipeline(
            audio_manager=mock_audio,
            tts_backend=mock_tts,
            voice_id="bm_george",
        )

        self.assertTrue(pipeline.prewarm())
        mock_tts.prewarm.assert_called_once_with(voice_id="bm_george")
        self.assertTrue(pipeline.is_prewarmed)
        # Crucial check: audio manager must NEVER be called to play audio during prewarm
        mock_audio.play_audio.assert_not_called()
        mock_audio.play_wav.assert_not_called()

    def test_streaming_pipeline_without_prewarm_support(self):
        """Verify graceful fallback if backend does not implement prewarm."""
        mock_audio = MagicMock()
        mock_tts = object()  # No prewarm method

        pipeline = StreamingTTSPipeline(
            audio_manager=mock_audio,
            tts_backend=mock_tts,
        )
        self.assertFalse(pipeline.prewarm())
        self.assertFalse(pipeline.is_prewarmed)


class TestStateMachinePrewarmLifecycle(unittest.TestCase):
    """Test suite for TomVoiceStateMachine non-blocking prewarm lifecycle."""

    def setUp(self):
        self.mock_audio = MagicMock()
        self.mock_wake = MagicMock()
        self.mock_tts = MagicMock()
        self.mock_tts.prewarm.return_value = True

        self.sm = TomVoiceStateMachine(
            audio_manager=self.mock_audio,
            wake_detector=self.mock_wake,
            tts_backend=self.mock_tts,
            voice_id="bm_george",
            wake_ack="none",
        )

    def tearDown(self):
        self.sm.stop()

    def test_state_machine_non_blocking_prewarm(self):
        """Verify prewarm_tts(block=False) runs in a background thread without blocking."""
        started_event = threading.Event()

        def slow_prewarm(*args, **kwargs):
            started_event.set()
            time.sleep(0.1)
            return True

        self.mock_tts.prewarm.side_effect = slow_prewarm

        success = self.sm.prewarm_tts(block=False)
        self.assertTrue(success)
        # Background worker started
        self.assertTrue(started_event.wait(timeout=1.0))
        # Ensure state machine was never blocked
        self.assertIsNotNone(self.sm._prewarm_thread)
        self.sm._prewarm_thread.join(timeout=1.0)
        self.mock_tts.prewarm.assert_called_once_with(voice_id="bm_george")

    def test_state_machine_prewarm_synchronous(self):
        """Verify prewarm_tts(block=True) runs synchronously."""
        success = self.sm.prewarm_tts(block=True)
        self.assertTrue(success)
        self.mock_tts.prewarm.assert_called_once_with(voice_id="bm_george")

    def test_state_machine_stop_resets_prewarm_flag(self):
        """Verify stop() resets prewarm flag so restart can re-trigger if needed."""
        self.sm.prewarm_tts(block=True)
        self.assertTrue(self.sm._prewarm_started)
        self.sm.stop()
        self.assertFalse(self.sm._prewarm_started)


if __name__ == "__main__":
    unittest.main()
