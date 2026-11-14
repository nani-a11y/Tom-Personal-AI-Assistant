"""Unit tests for lightweight local wake-word detection."""

import unittest
from pathlib import Path
import time
import numpy as np

from openjarvis.speech.wakeword import (
    WakeWordDetector,
    WakeWordError,
    FRAME_SAMPLES,
    DEFAULT_WAKEWORD_MODEL,
)


class TestWakeWordDetector(unittest.TestCase):
    """Test suite for WakeWordDetector using local ONNX models."""

    @classmethod
    def setUpClass(cls):
        cls.models_dir = Path(__file__).resolve().parents[2] / "models" / "wakeword"
        if not (cls.models_dir / DEFAULT_WAKEWORD_MODEL).exists():
            raise unittest.SkipTest(f"Models not found in {cls.models_dir}")

    def setUp(self):
        self.detector = WakeWordDetector(
            wakeword_model=DEFAULT_WAKEWORD_MODEL,
            threshold=0.6,
            patience=1,
            cooldown_seconds=0.2,
            model_dir=self.models_dir,
        )

    def test_initialization(self):
        """Verify detector attributes and session initialization."""
        self.assertEqual(self.detector.threshold, 0.6)
        self.assertEqual(self.detector.patience, 1)
        self.assertEqual(self.detector.cooldown_seconds, 0.2)
        self.assertEqual(self.detector.wakeword_model_name, "hey_jarvis_v0.1")

    def test_predict_silence(self):
        """Verify silence input produces near-zero activation scores."""
        silence_chunk = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        # Feed multiple frames of silence
        scores = [self.detector.predict(silence_chunk) for _ in range(5)]
        final_score = scores[-1]
        self.assertLess(final_score, 0.05, f"Silence score unexpectedly high: {final_score}")

    def test_detect_silence_never_triggers(self):
        """Verify detect() returns False for silence."""
        silence_chunk = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        for _ in range(10):
            triggered = self.detector.detect(silence_chunk)
            self.assertFalse(triggered, "Wake-word triggered on silence")

    def test_threshold_configuration(self):
        """Verify threshold clamping and configuration."""
        d1 = WakeWordDetector(threshold=0.01, model_dir=self.models_dir)
        self.assertGreaterEqual(d1.threshold, 0.05)

        d2 = WakeWordDetector(threshold=1.5, model_dir=self.models_dir)
        self.assertLessEqual(d2.threshold, 0.99)

    def test_arbitrary_chunk_sizes(self):
        """Verify detector handles chunks of different sizes without crashing."""
        sizes = [512, 1024, 1280, 2048, 4000]
        for sz in sizes:
            chunk = np.zeros(sz, dtype=np.int16)
            score = self.detector.predict(chunk)
            self.assertIsInstance(score, float)
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

    def test_bytes_input(self):
        """Verify detector accepts raw PCM bytes directly."""
        chunk = np.zeros(FRAME_SAMPLES, dtype=np.int16).tobytes()
        score = self.detector.predict(chunk)
        self.assertIsInstance(score, float)

    def test_cooldown_behavior(self):
        """Verify cooldown prevents immediate consecutive detections."""
        self.detector.cooldown_seconds = 0.5

        # Artificially trigger by setting last trigger time to now
        self.detector._last_trigger_time = time.monotonic()

        # With cooldown active, detect should return False even if score was high
        chunk = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        self.assertFalse(self.detector.detect(chunk))

        # Wait until cooldown expires
        time.sleep(0.55)
        # Should now be able to evaluate normally (still False for silence)
        self.assertFalse(self.detector.detect(chunk))

    def test_reset(self):
        """Verify reset clears internal buffers."""
        chunk = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        self.detector.predict(chunk)
        self.detector.reset()
        self.assertEqual(len(self.detector._raw_buffer), 0)
        self.assertEqual(self.detector._accumulated_samples, 0)
        self.assertEqual(self.detector._consecutive_hits, 0)

    def test_missing_model_raises_error(self):
        """Verify WakeWordError is raised for non-existent model."""
        with self.assertRaises(WakeWordError):
            WakeWordDetector(
                wakeword_model="non_existent_model_xyz.onnx",
                model_dir=self.models_dir,
            )


if __name__ == "__main__":
    unittest.main()
