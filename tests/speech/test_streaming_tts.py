"""Unit tests for Tom's sentence-streaming TTS pipeline."""

import time
import unittest
from unittest.mock import MagicMock

import numpy as np

from openjarvis.core.types import Message, Role
from openjarvis.speech.audio_stream import AudioStreamManager
from openjarvis.speech.interruption import CancellationToken, InterruptionMonitor
from openjarvis.speech.state_machine import TomVoiceStateMachine, VoiceState
from openjarvis.speech.streaming_tts import SentenceBuffer, StreamingTTSPipeline
from openjarvis.speech.wakeword import WakeWordDetector


class MockTTSBackend:
    """Mock TTS backend recording synthesis calls."""

    def __init__(self, sample_rate: int = 24000):
        self.sample_rate = sample_rate
        self.synthesized_sentences = []

    def synthesize(self, text: str, **kwargs):
        self.synthesized_sentences.append(text)

        class Result:
            audio = np.zeros(int(24000 * 0.1), dtype=np.float32)  # 100ms dummy audio
            sample_rate = 24000

        return Result()


class TestSentenceBuffer(unittest.TestCase):
    """Test suite for SentenceBuffer segmentation logic."""

    def test_single_sentence(self):
        """Verify tokens accumulate until complete sentence."""
        buf = SentenceBuffer(min_chars=10)
        tokens = ["Hello ", "boss. ", "I ", "am "]
        collected = []
        for tok in tokens:
            collected.extend(buf.add_token(tok))

        self.assertEqual(collected, ["Hello boss."])
        self.assertEqual(buf.buffer_content, "I am ")

    def test_multi_sentence_and_punctuation(self):
        """Verify splitting across '.', '!', '?'."""
        buf = SentenceBuffer(min_chars=10)
        text = "First sentence! Second sentence? Third sentence. "
        sentences = buf.add_token(text)
        self.assertEqual(
            sentences,
            ["First sentence!", "Second sentence?", "Third sentence."],
        )

    def test_abbreviation_and_decimal_protection(self):
        """Verify abbreviations like 'Dr.' and decimals like '3.14' do not trigger split."""
        buf = SentenceBuffer(min_chars=10)
        tokens = [
            "I met with Dr. ",
            "Smith at 3.14 ",
            "PM. It was ",
            "great! ",
        ]
        collected = []
        for tok in tokens:
            collected.extend(buf.add_token(tok))

        self.assertEqual(
            collected,
            ["I met with Dr. Smith at 3.14 PM.", "It was great!"],
        )

    def test_flush_final_without_punctuation(self):
        """Verify flush returns trailing sentence even without punctuation."""
        buf = SentenceBuffer(min_chars=10)
        buf.add_token("This is a final thought with no period")
        self.assertEqual(len(buf.add_token("")), 0)

        flushed = buf.flush()
        self.assertEqual(flushed, ["This is a final thought with no period"])
        self.assertEqual(buf.buffer_content, "")


class TestStreamingTTSPipeline(unittest.TestCase):
    """Test suite for StreamingTTSPipeline execution."""

    def setUp(self):
        self.audio_mgr = AudioStreamManager(input_sample_rate=16000, output_sample_rate=24000)
        self.audio_mgr.play_pcm = MagicMock()
        self.tts_mock = MockTTSBackend()
        self.pipeline = StreamingTTSPipeline(
            audio_manager=self.audio_mgr,
            tts_backend=self.tts_mock,
            min_sentence_chars=10,
        )

    def tearDown(self):
        self.audio_mgr.close()

    def test_streaming_pipeline_order(self):
        """Verify sentences are synthesized and played in exact sequence."""
        tokens = [
            "The capital ", "of France ", "is Paris. ",
            "It is ", "famous for ", "art and food. ",
            "Have a nice day!",
        ]
        played_sentences = []
        self.pipeline.on_sentence_played = lambda s: played_sentences.append(s)

        full_text, completed = self.pipeline.process_stream(tokens)

        self.assertTrue(completed)
        self.assertIn("The capital of France is Paris.", full_text)
        self.assertEqual(
            self.tts_mock.synthesized_sentences,
            [
                "The capital of France is Paris.",
                "It is famous for art and food.",
                "Have a nice day!",
            ],
        )
        self.assertEqual(
            played_sentences,
            [
                "The capital of France is Paris.",
                "It is famous for art and food.",
                "Have a nice day!",
            ],
        )

    def test_cancellation_during_stream(self):
        """Verify cancellation stops processing immediately and purges queues."""
        token = CancellationToken()

        def endless_token_stream():
            for i in range(100):
                if i == 2:
                    token.cancel("User said stop")
                yield f"Sentence number {i} is here. "

        full_text, completed = self.pipeline.process_stream(
            endless_token_stream(),
            cancellation_token=token,
        )

        self.assertFalse(completed)
        self.assertTrue(token.is_cancelled)
        # Should have synthesized only a small number before stopping
        self.assertLess(len(self.tts_mock.synthesized_sentences), 5)


class TestStateMachineStreamingTTS(unittest.TestCase):
    """Integration test for TomVoiceStateMachine with streaming TTS."""

    def setUp(self):
        self.audio_mgr = AudioStreamManager(input_sample_rate=16000, output_sample_rate=24000)
        self.audio_mgr.play_pcm = MagicMock()
        self.wake_detector = MagicMock(spec=WakeWordDetector)
        self.wake_detector.detect.return_value = True

        self.tts = MockTTSBackend()

        class DummyEngine:
            def generate(self, *args, **kwargs):
                return {"content": "Fallback response."}

        self.sm = TomVoiceStateMachine(
            audio_manager=self.audio_mgr,
            wake_detector=self.wake_detector,
            tts_backend=self.tts,
            engine=DummyEngine(),
            streaming_tts=True,
            wake_ack="none",
        )

    def tearDown(self):
        self.sm.stop()
        self.audio_mgr.close()

    def test_step_think_and_speak_stream_fallback(self):
        """Verify graceful fallback if token generator encounters connection error."""
        # When engine host is not running or invalid, falls back to step_think
        self.sm.engine._host = "http://localhost:9999"  # invalid host
        resp = self.sm.step_think_and_speak_stream("Hello")
        self.assertIsNotNone(resp)
        self.assertEqual(self.sm.history[-1].content, "Fallback response.")


if __name__ == "__main__":
    unittest.main()
