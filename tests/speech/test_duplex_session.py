"""Deterministic unit and CLI tests for the PersonaPlex-inspired voice session."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
from click.testing import CliRunner

from openjarvis.cli import cli
from openjarvis.speech.duplex_session import (
    BoundedAudioQueue,
    LanguageFlowPolicy,
    LocalVoiceSessionConfig,
    LocalVoiceSessionController,
    SimpleCancellationToken,
    StreamSentenceChunker,
    VoiceSessionBufferError,
    VoiceSessionBusyError,
    VoiceSessionCancelledError,
    VoiceSessionError,
    VoiceSessionPolicyError,
    VoiceSessionState,
    VoiceSessionTimeoutError,
    detect_script_language,
)


class TestLazyImport:
    def test_cli_does_not_eagerly_import_duplex_session(self) -> None:
        res = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, openjarvis.cli; "
                "assert 'openjarvis.speech.duplex_session' not in sys.modules; "
                "assert 'numpy' not in sys.modules",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr


class TestConfigAndPrivacyPolicies:
    def test_rejects_cloud_fallback_and_audio_persistence(self) -> None:
        with pytest.raises(VoiceSessionPolicyError, match="Cloud fallback"):
            LocalVoiceSessionConfig(allow_cloud_fallback=True)
        with pytest.raises(VoiceSessionPolicyError, match="persistence"):
            LocalVoiceSessionConfig(persist_audio=True)

    def test_rejects_invalid_bounds(self) -> None:
        with pytest.raises(VoiceSessionError):
            LocalVoiceSessionConfig(voice_speed=3.0)
        with pytest.raises(VoiceSessionError):
            LocalVoiceSessionConfig(silence_endpoint_ms=10)
        with pytest.raises(VoiceSessionError):
            LocalVoiceSessionConfig(max_audio_bytes=0)
        with pytest.raises(VoiceSessionError):
            LocalVoiceSessionConfig(max_queue_chunks=0)
        with pytest.raises(VoiceSessionError):
            LocalVoiceSessionConfig(overflow_policy="invalid")
        with pytest.raises(VoiceSessionError):
            LocalVoiceSessionConfig(max_turn_seconds=20.0, max_session_seconds=10.0)


class TestBoundedAudioQueue:
    def test_drop_oldest_and_redacted_repr(self) -> None:
        q = BoundedAudioQueue(max_chunks=2, max_bytes=10, overflow_policy="drop_oldest")
        q.push(b"aaaa")
        q.push(b"bbbb")
        q.push(b"cccc")
        assert q.chunk_count == 2
        assert q.dropped_chunks == 1
        assert "audio=<redacted>" in repr(q)
        assert "bbbb" not in repr(q)
        assert q.pop() == b"bbbb"
        assert q.pop() == b"cccc"
        assert q.pop() is None

    def test_reject_policy_and_oversized_chunk(self) -> None:
        q = BoundedAudioQueue(max_chunks=1, max_bytes=4, overflow_policy="reject")
        q.push(b"abcd")
        with pytest.raises(VoiceSessionBufferError, match="reject"):
            q.push(b"efgh")
        with pytest.raises(VoiceSessionBufferError, match="Single audio chunk"):
            q.push(b"12345")
        with pytest.raises(VoiceSessionBufferError, match="bytes"):
            q.push("not-bytes")  # type: ignore[arg-type]

        # Byte-limit eviction while chunk_count < max_chunks
        qb = BoundedAudioQueue(
            max_chunks=10, max_bytes=6, overflow_policy="drop_oldest"
        )
        qb.push(b"aaaa")
        qb.push(b"bbbb")
        assert qb.chunk_count == 1
        assert qb.dropped_chunks == 1
        assert qb.total_bytes == 4
        assert qb.pop() == b"bbbb"


class TestSentenceChunker:
    def test_english_and_abbreviations_and_indic_danda(self) -> None:
        c = StreamSentenceChunker(min_chars=15)
        assert c.add_token("Dr. Smith ") == []
        out = c.add_token("checked the server. ")
        assert out == ["Dr. Smith checked the server."]
        out2 = c.add_token("నమస్కారం మీరు ఎలా ఉన్నారు। ")
        assert out2 == ["నమస్కారం మీరు ఎలా ఉన్నారు।"]
        assert c.add_token("Trailing fragment") == []
        assert c.flush() == ["Trailing fragment"]
        assert c.flush() == []


class TestLanguageFlowPolicy:
    def test_english_supported(self) -> None:
        res = LanguageFlowPolicy.resolve(text="What time is it today?")
        assert res.detected_language == "en"
        assert res.response_language == "en"
        assert res.tts_language_supported is True
        assert res.kokoro_lang_code == "a"
        assert res.preserve_original_language is True

    def test_telugu_preserved_and_honest_tts_gap(self) -> None:
        text = "నమస్కారం! మీరు ఎలా ఉన్నారు?"
        assert detect_script_language(text) == "te"
        res = LanguageFlowPolicy.resolve(text=text)
        assert res.detected_language == "te"
        assert res.response_language == "te"
        assert res.tts_language_supported is False
        assert res.kokoro_lang_code is None
        assert "not supported" in res.note.lower()

    def test_explicit_translation_target(self) -> None:
        res = LanguageFlowPolicy.resolve(
            text="Hello world", requested_target_language="hi"
        )
        assert res.detected_language == "en"
        assert res.response_language == "hi"
        assert res.tts_language_supported is True
        assert res.preserve_original_language is False


class TestControllerLifecycleSecurityAndInterruption:
    def test_streaming_turn_and_metrics_and_sanitization(self) -> None:
        played: list[bytes] = []
        tts_calls: list[str] = []
        ctrl = LocalVoiceSessionController()

        def stt_fn(_audio: bytes, _lang: str) -> tuple[str, str]:
            return (
                "Check key sk-1234567890abcdef1234567890abcdef in /home/alice/a.txt",
                "en",
            )

        def llm_fn(_framed: str, _lang) -> list[str]:
            return [
                "First complete sentence here with /Users/bob/secret. ",
                "Second sentence sk-1234567890abcdef1234567890abcdef follows.",
            ]

        def tts_fn(text: str, _voice: str, _speed: float) -> bytes:
            tts_calls.append(text)
            return b"WAV" + bytes([len(tts_calls)])

        res = ctrl.run_turn(
            b"pcm-audio",
            stt_fn=stt_fn,
            llm_stream_fn=llm_fn,
            tts_fn=tts_fn,
            play_fn=played.append,
        )
        assert ctrl.state == VoiceSessionState.IDLE
        assert "<untrusted_content" in res.transcript_framed
        assert "sk-1234567890abcdef1234567890abcdef" not in res.transcript_framed
        assert "/home/alice" not in res.transcript_framed
        assert "sk-1234567890abcdef1234567890abcdef" not in res.response_text
        assert "/Users/bob" not in res.response_text
        assert all("/Users/bob" not in t for t in tts_calls)
        assert all("sk-1234567890abcdef1234567890abcdef" not in t for t in tts_calls)
        assert res.metrics.sentences_emitted == 2
        assert len(played) == 2
        assert res.metrics.end_to_end_first_audio_ms >= 0.0
        assert res.interrupted is False
        assert ctrl.audio_queue.chunk_count == 0
        ctrl.close()
        ctrl.close()  # idempotent
        assert ctrl.state == VoiceSessionState.CLOSED

    def test_telugu_turn_skips_unsupported_tts(self) -> None:
        tts_called = False
        ctrl = LocalVoiceSessionController()

        def tts_fn(_t: str, _v: str, _s: float) -> bytes:
            nonlocal tts_called
            tts_called = True
            return b"WAV"

        res = ctrl.run_turn(
            b"pcm",
            stt_fn=lambda _a, _l: ("నమస్కారం", "te"),
            llm_stream_fn=lambda _f, _lr: ["నేను బాగున్నాను."],
            tts_fn=tts_fn,
        )
        assert tts_called is False
        assert res.language.tts_language_supported is False
        assert res.warnings

    def test_barge_in_cancels_turn_and_clears_audio(self) -> None:
        ctrl = LocalVoiceSessionController()

        def llm_fn(_framed: str, _lang):
            yield "First sentence is ready. "
            ctrl.cancel_current_turn(reason="user barge-in")
            yield "Stale sentence must not play."

        played: list[bytes] = []
        with pytest.raises(VoiceSessionCancelledError, match="barge-in"):
            ctrl.run_turn(
                b"pcm",
                stt_fn=lambda _a, _l: ("hello", "en"),
                llm_stream_fn=llm_fn,
                tts_fn=lambda _t, _v, _s: b"WAV",
                play_fn=played.append,
            )
        assert ctrl.state == VoiceSessionState.INTERRUPTED
        assert ctrl.audio_queue.chunk_count == 0
        assert len(played) == 1

    def test_timeout_and_oversized_audio_and_closed_session(self) -> None:
        ctrl = LocalVoiceSessionController(
            config=LocalVoiceSessionConfig(max_audio_bytes=4, max_turn_seconds=1.0)
        )
        with pytest.raises(VoiceSessionBufferError):
            ctrl.run_turn(
                b"12345",
                stt_fn=lambda _a, _l: ("hi", "en"),
                llm_stream_fn=lambda _f, _lr: ["hi"],
            )

        ctrl2 = LocalVoiceSessionController(
            config=LocalVoiceSessionConfig(max_turn_seconds=1.0)
        )
        ctrl2._started_at -= 999.0  # session deadline
        with pytest.raises(VoiceSessionTimeoutError, match="max_session_seconds"):
            ctrl2.run_turn(
                b"ok",
                stt_fn=lambda _a, _l: ("hi", "en"),
                llm_stream_fn=lambda _f, _lr: ["hi"],
            )
        assert ctrl2.state == VoiceSessionState.IDLE

        # Per-turn timeout
        import time as _time

        ctrl3 = LocalVoiceSessionController(
            config=LocalVoiceSessionConfig(max_turn_seconds=1.0)
        )
        with pytest.raises(VoiceSessionTimeoutError, match="max_turn_seconds"):
            ctrl3.run_turn(
                b"ok",
                stt_fn=lambda _a, _l: (_time.sleep(1.05) or "hi", "en"),
                llm_stream_fn=lambda _f, _lr: ["hi"],
            )
        assert ctrl3.state == VoiceSessionState.IDLE

        ctrl.close()
        with pytest.raises(VoiceSessionError, match="closed"):
            ctrl.run_turn(
                b"ok",
                stt_fn=lambda _a, _l: ("hi", "en"),
                llm_stream_fn=lambda _f, _lr: ["hi"],
            )

    def test_concurrent_turn_rejected(self) -> None:
        ctrl = LocalVoiceSessionController()
        ctrl._turn_semaphore.acquire()
        try:
            with pytest.raises(VoiceSessionBusyError):
                ctrl.run_turn(
                    b"ok",
                    stt_fn=lambda _a, _l: ("hi", "en"),
                    llm_stream_fn=lambda _f, _lr: ["hi"],
                )
        finally:
            ctrl._turn_semaphore.release()

    def test_cancellation_token_runs_callback_once(self) -> None:
        tok = SimpleCancellationToken()
        calls: list[int] = []
        tok.add_callback(lambda: calls.append(1))
        tok.cancel("stop")
        tok.cancel("stop again")
        tok.add_callback(lambda: calls.append(2))
        assert calls == [1, 2]
        assert tok.is_cancelled is True


class TestVoiceSessionCLI:
    def test_status_languages_and_check_config(self) -> None:
        runner = CliRunner()
        res_st = runner.invoke(cli, ["voice-session", "status", "--json"])
        assert res_st.exit_code == 0
        st = json.loads(res_st.output)
        assert st["mode"] == "interruptible_half_duplex"
        assert st["true_full_duplex"] is False
        assert st["persist_audio"] is False
        assert st["cloud_fallback"] is False

        res_lg = runner.invoke(cli, ["voice-session", "languages", "--json"])
        assert res_lg.exit_code == 0
        langs = {r["language"]: r for r in json.loads(res_lg.output)}
        assert langs["en"]["kokoro_tts_supported"] is True
        assert langs["te"]["kokoro_tts_supported"] is False

        res_cfg = runner.invoke(
            cli, ["voice-session", "check-config", "--language", "te"]
        )
        assert res_cfg.exit_code == 0
        assert "tts_supported=False" in res_cfg.output

        res_bad = runner.invoke(
            cli, ["voice-session", "check-config", "--speed", "9.9"]
        )
        assert res_bad.exit_code != 0
        assert "Error:" in res_bad.output
