"""Unit and integration tests for Tom Voice Milestone 1."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from openjarvis.core.config import JarvisConfig, SpeechConfig, IntelligenceConfig
from openjarvis.engine.ollama import _default_num_ctx
from openjarvis.speech._stubs import TranscriptionResult
from openjarvis.speech.faster_whisper import FasterWhisperBackend
from openjarvis.cli._voice_chat import VoiceSession, speak, record_voice


class TestTomVoiceMilestone1(unittest.TestCase):
    """Test suite for Tom Voice Milestone 1 requirements."""

    def test_default_config_is_local_first_and_cpu_optimized(self):
        """Defaults must target local-first Ollama qwen2.5:3b and Faster-Whisper on CPU int8."""
        config = JarvisConfig()
        self.assertEqual(config.engine.default, "ollama")
        self.assertEqual(config.intelligence.default_model, "qwen2.5:3b")
        self.assertEqual(config.speech.backend, "faster-whisper")
        self.assertEqual(config.speech.model, "tiny.en")
        self.assertEqual(config.speech.language, "en")
        self.assertEqual(config.speech.device, "cpu")
        self.assertEqual(config.speech.compute_type, "int8")
        self.assertEqual(config.speech.tts_backend, "kokoro")
        self.assertEqual(config.speech.voice_silence_seconds, 1.0)
        self.assertEqual(config.speech.voice_startup_silence_seconds, 4.0)
        self.assertEqual(config.speech.voice_max_record_seconds, 25.0)

    def test_voice_silence_seconds_configurable(self):
        """voice_silence_seconds must be configurable and allow restoring 1.5s."""
        config = JarvisConfig()
        config.speech.voice_silence_seconds = 1.5
        self.assertEqual(config.speech.voice_silence_seconds, 1.5)

    def test_ollama_default_num_ctx_is_2048(self):
        """Ollama context window must default to 2048 for 8GB RAM laptops."""
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(_default_num_ctx(), 2048)

    def test_faster_whisper_initializes_with_cpu_int8(self):
        """Faster-Whisper must initialize with CPU and int8 compute type."""
        mock_model = MagicMock()
        with patch("openjarvis.speech.faster_whisper.WhisperModel", return_value=mock_model) as mock_wm:
            backend = FasterWhisperBackend(model_size="tiny.en", device="cpu", compute_type="int8")
            model = backend._ensure_model()
            self.assertIs(model, mock_model)
            mock_wm.assert_called_once_with("tiny.en", device="cpu", compute_type="int8")

    def test_faster_whisper_switch_back_to_base(self):
        """Faster-Whisper must support switching back to base model via config."""
        mock_model = MagicMock()
        with patch("openjarvis.speech.faster_whisper.WhisperModel", return_value=mock_model) as mock_wm:
            backend = FasterWhisperBackend(model_size="base", device="cpu", compute_type="int8")
            model = backend._ensure_model()
            self.assertIs(model, mock_model)
            mock_wm.assert_called_once_with("base", device="cpu", compute_type="int8")

    def test_faster_whisper_fallback_on_download_failure(self):
        """Faster-Whisper must gracefully fallback to base if tiny.en fails to load."""
        mock_base_model = MagicMock()

        def mock_init(model_name, **kwargs):
            if model_name == "tiny.en":
                raise RuntimeError("HuggingFace download failed or missing model files")
            return mock_base_model

        with patch("openjarvis.speech.faster_whisper.WhisperModel", side_effect=mock_init):
            backend = FasterWhisperBackend(model_size="tiny.en", device="cpu", compute_type="int8")
            model = backend._ensure_model()
            self.assertIs(model, mock_base_model)

    def test_speak_skips_empty_and_whitespace_text(self):
        """speak() must return immediately if text is empty or whitespace."""
        session = MagicMock()
        console = MagicMock()
        speak("", console, session)
        speak("   \n\t  ", console, session)
        session.get_tts_backend.assert_not_called()

    def test_empty_transcription_returns_none(self):
        """When transcription results in empty text, record_voice returns None."""
        backend = MagicMock()
        backend.transcribe.return_value = TranscriptionResult(
            text="",
            language="en",
            confidence=0.9,
            duration_seconds=1.0,
            segments=[],
        )
        session = VoiceSession(JarvisConfig())
        session._stt_backend = backend
        session._stt_resolved = True

        console = MagicMock()
        with patch("openjarvis.speech.voice_io.record_until_silence", return_value=b"fake_wav"):
            result = record_voice(console, session)

        self.assertIsNone(result)
        console.print.assert_any_call("[dim]Nothing heard — try again.[/dim]")

    def test_successful_voice_transcription(self):
        """Successful audio transcription returns clean text."""
        backend = MagicMock()
        backend.transcribe.return_value = TranscriptionResult(
            text="Hello Tom",
            language="en",
            confidence=0.95,
            duration_seconds=1.2,
            segments=[],
        )
        session = VoiceSession(JarvisConfig())
        session._stt_backend = backend
        session._stt_resolved = True

        console = MagicMock()
        with patch("openjarvis.speech.voice_io.record_until_silence", return_value=b"fake_wav"):
            result = record_voice(console, session)

        self.assertEqual(result, "Hello Tom")

    def test_end_to_end_voice_turn_flow(self):
        """Simulate Mic -> Transcribe -> Understand (Ollama) -> Synthesize (Kokoro) -> Play."""
        stt_backend = MagicMock()
        stt_backend.transcribe.return_value = TranscriptionResult(
            text="What time is it?",
            language="en",
            confidence=0.98,
            duration_seconds=1.0,
            segments=[],
        )

        tts_backend = MagicMock()
        tts_backend.backend_id = "kokoro"
        tts_backend.health.return_value = True
        tts_backend.synthesize.return_value = MagicMock(
            audio=b"synthesized_audio_bytes",
            sample_rate=24000,
            voice_id="bm_george",
        )

        session = VoiceSession(JarvisConfig())
        session._stt_backend = stt_backend
        session._stt_resolved = True
        session._tts_backend = tts_backend

        console = MagicMock()

        # 1. User records and transcribes
        with patch("openjarvis.speech.voice_io.record_until_silence", return_value=b"fake_wav"):
            user_text = record_voice(console, session)
        self.assertEqual(user_text, "What time is it?")

        # 2. Simulated Ollama response
        assistant_reply = "It is 12:00 PM."

        # 3. Speak assistant reply
        with patch("openjarvis.speech.voice_io.play_wav") as mock_play:
            speak(assistant_reply, console, session)
            mock_play.assert_called_once_with(b"synthesized_audio_bytes", sample_rate=24000)


if __name__ == "__main__":
    unittest.main()
