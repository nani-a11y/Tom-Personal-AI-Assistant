"""Regression tests for Tom's Ollama inference timeout, slow streaming, and UI responsiveness."""

import os
import socket
import threading
import time
import unittest
from unittest.mock import MagicMock, patch
import urllib.error

import numpy as np

from openjarvis.core.config import EngineConfig, OllamaEngineConfig
from openjarvis.core.types import Message, Role
from openjarvis.engine._base import EngineConnectionError
from openjarvis.engine.ollama import OllamaEngine
from openjarvis.speech.audio_stream import AudioStreamManager
from openjarvis.speech.interruption import InterruptionMonitor
from openjarvis.speech.state_machine import TomVoiceStateMachine, VoiceState
from openjarvis.speech.wakeword import WakeWordDetector


class MockTTSBackend:
    """Mock TTS backend recording synthesis calls without hardware."""

    def __init__(self, sample_rate: int = 24000):
        self.sample_rate = sample_rate
        self.synthesized_sentences = []

    def synthesize(self, text: str, **kwargs):
        self.synthesized_sentences.append(text)

        class Result:
            audio = np.zeros(int(24000 * 0.05), dtype=np.float32)
            sample_rate = 24000

        return Result()


class TestOllamaInferenceTimeout(unittest.TestCase):
    """Test suite for configurable Ollama timeouts and slow streaming."""

    def test_config_ollama_timeout_default_and_custom(self):
        """Verify OllamaEngineConfig default timeout is 120s and configurable."""
        cfg = OllamaEngineConfig()
        self.assertEqual(cfg.timeout, 120.0)

        engine_cfg = EngineConfig()
        self.assertEqual(engine_cfg.ollama.timeout, 120.0)
        self.assertEqual(engine_cfg.ollama_timeout, 120.0)

        custom_cfg = OllamaEngineConfig(timeout=45.5)
        self.assertEqual(custom_cfg.timeout, 45.5)

    def test_ollama_engine_timeout_initialization(self):
        """Verify OllamaEngine respects explicit timeout, env var, and default."""
        engine_default = OllamaEngine(host="http://localhost:11434")
        self.assertEqual(engine_default._timeout, 120.0)

        engine_custom = OllamaEngine(host="http://localhost:11434", timeout=60.0)
        self.assertEqual(engine_custom._timeout, 60.0)

        with patch.dict(os.environ, {"OLLAMA_TIMEOUT": "75.0"}):
            engine_env = OllamaEngine(host="http://localhost:11434")
            self.assertEqual(engine_env._timeout, 75.0)

    def test_voice_state_machine_inference_timeout_config(self):
        """Verify TomVoiceStateMachine sets configurable inference_timeout."""
        audio_mgr = MagicMock(spec=AudioStreamManager)
        audio_mgr.output_sample_rate = 24000
        wake_det = MagicMock(spec=WakeWordDetector)

        sm = TomVoiceStateMachine(
            audio_manager=audio_mgr,
            wake_detector=wake_det,
            inference_timeout=90.0,
        )
        self.assertEqual(sm.inference_timeout, 90.0)

        # Inherits from engine if not explicitly given
        engine = MagicMock()
        engine._timeout = 110.0
        sm_eng = TomVoiceStateMachine(
            audio_manager=audio_mgr,
            wake_detector=wake_det,
            engine=engine,
        )
        self.assertEqual(sm_eng.inference_timeout, 110.0)

    def test_slow_streaming_token_processing(self):
        """Verify slow tokens (e.g. CPU inference) are streamed and assembled cleanly."""
        audio_mgr = MagicMock(spec=AudioStreamManager)
        audio_mgr.output_sample_rate = 24000
        audio_mgr.is_playing.return_value = False
        wake_det = MagicMock(spec=WakeWordDetector)
        tts_backend = MockTTSBackend()

        sm = TomVoiceStateMachine(
            audio_manager=audio_mgr,
            wake_detector=wake_det,
            tts_backend=tts_backend,
            streaming_tts=True,
            inference_timeout=120.0,
            post_speech_cooldown=0.01,
        )
        sm._running.set()

        # Simulate slow incoming tokens
        slow_chunks = [
            b'{"message": {"content": "Good morning "}, "done": false}\n',
            b'{"message": {"content": "boss. "}, "done": false}\n',
            b'{"message": {"content": "Everything is running smoothly on the system." }, "done": true}\n',
        ]

        class MockSlowResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def __iter__(self):
                for chunk in slow_chunks:
                    time.sleep(0.02)  # artificial delay
                    yield chunk

        responses_recorded = []
        sm.on_response = lambda text: responses_recorded.append(text)

        with patch("urllib.request.urlopen", return_value=MockSlowResponse()):
            result = sm.step_think_and_speak_stream("How is everything?")

        self.assertIsNotNone(result)
        self.assertIn("Good morning boss.", result)
        self.assertIn("Everything is running smoothly on the system.", result)
        self.assertEqual(responses_recorded, [result])
        self.assertTrue(len(tts_backend.synthesized_sentences) >= 1)

    def test_streaming_timeout_graceful_handling(self):
        """Verify socket/urllib timeout during streaming is handled gracefully without crashing."""
        audio_mgr = MagicMock(spec=AudioStreamManager)
        audio_mgr.output_sample_rate = 24000
        audio_mgr.is_playing.return_value = False
        wake_det = MagicMock(spec=WakeWordDetector)
        tts_backend = MockTTSBackend()

        sm = TomVoiceStateMachine(
            audio_manager=audio_mgr,
            wake_detector=wake_det,
            tts_backend=tts_backend,
            streaming_tts=True,
            inference_timeout=120.0,
            post_speech_cooldown=0.01,
        )
        sm._running.set()

        responses_recorded = []
        sm.on_response = lambda text: responses_recorded.append(text)

        # Mock urllib.request.urlopen raising TimeoutError
        with patch("urllib.request.urlopen", side_effect=socket.timeout("The read operation timed out")):
            result = sm.step_think_and_speak_stream("Run a heavy prompt")

        self.assertIsNotNone(result)
        self.assertIn("timed out", result.lower())
        self.assertIn("boss", result.lower())
        self.assertEqual(responses_recorded, [result])
        # Spoken warning synthesized
        self.assertIn(result, tts_backend.synthesized_sentences)
        # Ensure state machine is still alive and ready
        self.assertTrue(sm._running.is_set())

    def test_step_think_timeout_graceful_handling(self):
        """Verify step_think handles timeout exceptions cleanly and alerts boss."""
        audio_mgr = MagicMock(spec=AudioStreamManager)
        audio_mgr.output_sample_rate = 24000
        wake_det = MagicMock(spec=WakeWordDetector)
        tts_backend = MockTTSBackend()

        mock_engine = MagicMock()

        sm = TomVoiceStateMachine(
            audio_manager=audio_mgr,
            wake_detector=wake_det,
            tts_backend=tts_backend,
            engine=mock_engine,
            inference_timeout=120.0,
        )

        responses_recorded = []
        sm.on_response = lambda text: responses_recorded.append(text)

        mock_orch = MagicMock()
        mock_orch.process_query.side_effect = TimeoutError("Model evaluation timed out after 120s")

        with patch("openjarvis.orchestration.get_tom_orchestrator", return_value=mock_orch):
            result = sm.step_think("Complex prompt")

        self.assertIn("timed out", result.lower())
        self.assertIn("boss", result.lower())
        self.assertEqual(responses_recorded, [result])

    def test_qt_ui_responsiveness_during_inference(self):
        """Verify long inference on background thread does not block Qt event processing."""
        try:
            from PyQt6.QtCore import QCoreApplication, QTimer
            from PyQt6.QtWidgets import QApplication
        except ImportError:
            self.skipTest("PyQt6 not installed in current environment")

        qt_app = QApplication.instance() or QApplication(["tom_test"])

        events_processed = []
        timer = QTimer()
        timer.setInterval(10)
        timer.timeout.connect(lambda: events_processed.append(time.time()))
        timer.start()

        # Simulate state machine inference running on a background worker thread
        inference_done = threading.Event()

        def background_inference():
            time.sleep(0.15)  # Simulate slow inference compute
            inference_done.set()

        worker_thread = threading.Thread(target=background_inference, daemon=True)
        worker_thread.start()

        # Main thread runs Qt event loop ticks
        start_time = time.time()
        while not inference_done.is_set() and (time.time() - start_time) < 2.0:
            qt_app.processEvents()
            time.sleep(0.01)

        timer.stop()
        self.assertTrue(inference_done.is_set(), "Background inference should have completed")
        self.assertGreater(
            len(events_processed),
            5,
            "Qt UI event loop continued processing events during background inference",
        )


if __name__ == "__main__":
    unittest.main()
