"""Tests for Neural 'Hey Tom' wake-word detection engine."""

import time
import unittest
from pathlib import Path
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from openjarvis.speech.wakeword import (
    HeyTomStreamingClassifier,
    NeuralHeyTomDetector,
    WakeWordDetector,
    WakeWordError,
    DEFAULT_MODEL_DIRS,
)
from tests.speech.test_hey_tom_wakeword import (
    make_synthetic_hey_tom,
    make_synthetic_non_target,
)


class TestNeuralHeyTomDetector(unittest.TestCase):
    """Test suite for NeuralHeyTomDetector and neural integration."""

    @classmethod
    def setUpClass(cls):
        cls.weights_path = Path(__file__).resolve().parents[2] / "models" / "wakeword" / "hey_tom_v0.1.pt"
        if not cls.weights_path.is_file():
            raise unittest.SkipTest(f"Weights file not found: {cls.weights_path}")

    def test_model_architecture_and_weights_loading(self):
        """Verify model weights load into HeyTomStreamingClassifier."""
        detector = NeuralHeyTomDetector(model_path=self.weights_path)
        self.assertIsInstance(detector.model, HeyTomStreamingClassifier)
        param_count = sum(p.numel() for p in detector.model.parameters())
        self.assertEqual(param_count, 168913)

    def test_silence_rejection_fast_path(self):
        """Verify silence is rejected immediately without neural forward pass."""
        detector = NeuralHeyTomDetector(model_path=self.weights_path)
        # Push 1 second of silence
        silence_chunk = np.zeros(1280, dtype=np.int16)
        score = 0.0
        for _ in range(15):
            score = detector.predict(silence_chunk)
        self.assertEqual(score, 0.0)

    def test_predict_with_synthetic_audio(self):
        """Verify detector processes synthetic audio without errors and returns float probability."""
        detector = NeuralHeyTomDetector(model_path=self.weights_path)
        audio = make_synthetic_hey_tom()
        scores = []
        for i in range(0, len(audio), 1280):
            chunk = audio[i : i + 1280]
            if len(chunk) < 1280:
                chunk = np.pad(chunk, (0, 1280 - len(chunk)))
            scores.append(detector.predict(chunk))

        self.assertTrue(len(scores) > 0)
        for s in scores:
            self.assertIsInstance(s, float)
            self.assertTrue(0.0 <= s <= 1.0)

    def test_cpu_inference_latency(self):
        """Verify single-chunk inference latency is under 10ms on CPU."""
        detector = NeuralHeyTomDetector(model_path=self.weights_path)
        # Fill buffer with non-silent audio
        audio = np.random.normal(0, 0.1, 16000).astype(np.float32)
        detector.predict(audio)

        # Measure 20 forward passes
        chunk = np.random.normal(0, 0.1, 1280).astype(np.float32)
        latencies = []
        for _ in range(20):
            t0 = time.perf_counter()
            _ = detector.predict(chunk)
            latencies.append((time.perf_counter() - t0) * 1000)

        mean_lat = np.mean(latencies)
        self.assertLess(mean_lat, 10.0, f"Mean latency {mean_lat:.2f}ms exceeds 10ms target")

    def test_wakeword_detector_integration_neural(self):
        """Verify WakeWordDetector initializes neural engine when requested."""
        detector = WakeWordDetector(
            wakeword_model="neural_hey_tom",
            threshold=0.5,
            patience=1,
            fallback_to_local=False,
        )
        self.assertEqual(detector.engine_name, "neural_hey_tom")
        self.assertEqual(detector.wakeword_model_name, "hey_tom")
        self.assertIsInstance(detector._local_detector, NeuralHeyTomDetector)

    def test_wakeword_detector_fallback_on_missing_weights(self):
        """Verify WakeWordDetector gracefully falls back to local engine if neural weights missing."""
        detector = WakeWordDetector(
            wakeword_model="neural_hey_tom",
            threshold=0.5,
            model_dir="/nonexistent/directory",
            fallback_to_local=True,
        )
        self.assertEqual(detector.engine_name, "local_hey_tom")

    def test_reset_clears_buffer(self):
        """Verify reset clears streaming buffer."""
        detector = NeuralHeyTomDetector(model_path=self.weights_path)
        detector.predict(np.ones(1280, dtype=np.float32))
        self.assertGreater(len(detector._buffer), 0)
        detector.reset()
        self.assertEqual(len(detector._buffer), 0)


if __name__ == "__main__":
    unittest.main()
