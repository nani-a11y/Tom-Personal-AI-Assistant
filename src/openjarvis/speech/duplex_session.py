"""Tom Voice Intelligence — local interruptible voice session controller.

Upstream research reference (clean-room; NOT PersonaPlex-7B execution, NOT copied code):
- Upstream reference: NVIDIA/personaplex @ 5eaf65760b25b076478166b62a7b84c44bb81124
- Concepts adapted for CPU-only ~8 GB RAM hardware:
  1. Clear turn-taking lifecycle with bounded queues and backpressure.
  2. Sentence-level streaming handoff from local LLM tokens to local TTS
     so first audio can start before full completion finishes.
  3. Immediate user barge-in / interruption propagation canceling in-flight
     generation and draining stale audio buffers safely.
  4. Consistent multilingual flow preserving input language and explicitly
     reporting when local TTS lacks a language (e.g. Telugu in Kokoro 0.9.x).
  5. Strict privacy/security: zero audio persistence by default, zero cloud
     fallback, fail-closed BoundaryGuard + CredentialStripper + path masking
     + ``<untrusted_content>`` framing on transcripts.

Honest capability disclosure:
- This controller implements **interruptible half-duplex / near-duplex** local
  orchestration over existing STT (Faster-Whisper), LLM (Ollama), and TTS
  (Kokoro TTS) backends — NOT true neural full-duplex speech-to-speech.
- Zero third-party ML/audio dependencies at import time (lazy only).
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable, Iterable, Iterator, Optional

from openjarvis.security.boundary import BoundaryGuard
from openjarvis.security.credential_stripper import CredentialStripper
from openjarvis.security.prompt_guard import wrap_untrusted_content

logger = logging.getLogger(__name__)

# Kokoro 0.9.x voice-prefix language coverage (mirrors speech/kokoro_tts.py).
# Telugu ("te") is intentionally NOT listed here because Kokoro does not ship a
# Telugu G2P pipeline.
KOKORO_SUPPORTED_LANGS: dict[str, str] = {
    "en": "a",  # American English (British English uses "b")
    "zh": "z",  # Mandarin Chinese
    "ja": "j",  # Japanese
    "fr": "f",  # French
    "it": "i",  # Italian
    "pt": "p",  # Brazilian Portuguese
    "hi": "h",  # Hindi
    "es": "e",  # Spanish
}

# Representative Whisper-supported languages relevant to Tom users.
LOCAL_STT_KNOWN_LANGS: frozenset[str] = frozenset(
    {"en", "te", "hi", "es", "fr", "it", "pt", "ja", "zh", "de", "ta", "kn", "ml"}
)

DEFAULT_VOICE_ID = "bm_george"
DEFAULT_VOICE_SPEED = 1.0
DEFAULT_SILENCE_ENDPOINT_MS = 650
DEFAULT_MAX_AUDIO_BYTES = 5 * 1024 * 1024  # 5 MiB
MAX_ALLOWED_AUDIO_BYTES = 20 * 1024 * 1024  # 20 MiB
DEFAULT_MAX_QUEUE_CHUNKS = 32
MAX_ALLOWED_QUEUE_CHUNKS = 256
DEFAULT_MAX_TURN_SECONDS = 30.0
DEFAULT_MAX_SESSION_SECONDS = 600.0
DEFAULT_MIN_SENTENCE_CHARS = 15

_USER_HOME_PATH_RE = re.compile(r"(?:/home/[^/\s'\"]+|/Users/[^/\s'\"]+)")
_TELUGU_SCRIPT_RE = re.compile(r"[\u0C00-\u0C7F]")
_DEVANAGARI_SCRIPT_RE = re.compile(r"[\u0900-\u097F]")
_CJK_SCRIPT_RE = re.compile(r"[\u4E00-\u9FFF]")
_HIRAGANA_KATAKANA_RE = re.compile(r"[\u3040-\u30FF]")
_ABBREVIATIONS = frozenset(
    {
        "mr.",
        "mrs.",
        "ms.",
        "dr.",
        "prof.",
        "sr.",
        "jr.",
        "vs.",
        "etc.",
        "eg.",
        "ie.",
        "st.",
        "inc.",
        "ltd.",
        "co.",
        "dept.",
    }
)
_SENTENCE_BOUNDARY_RE = re.compile(r"([.!?।]+)(?:\s+|\n+)")


def _mask_paths(text: str) -> str:
    return _USER_HOME_PATH_RE.sub("<user_home>", text)


class VoiceSessionError(Exception):
    """Base error for local voice session failures."""


class VoiceSessionPolicyError(VoiceSessionError):
    """Raised on privacy, persistence, or cloud-fallback policy violations."""


class VoiceSessionBusyError(VoiceSessionError):
    """Raised when attempting to run concurrent turns in a single-slot session."""


class VoiceSessionBufferError(VoiceSessionError):
    """Raised when audio buffer or queue limits are exceeded."""


class VoiceSessionTimeoutError(VoiceSessionError):
    """Raised when a voice turn or session exceeds configured time limits."""


class VoiceSessionCancelledError(VoiceSessionError):
    """Raised when an active voice turn is interrupted or cancelled."""


class VoiceSessionState(str, Enum):
    """Explicit lifecycle states for local interruptible voice orchestration."""

    IDLE = "idle"
    LISTENING = "listening"
    SPEECH_DETECTED = "speech_detected"
    TRANSCRIBING = "transcribing"
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"
    CLOSED = "closed"


@dataclass(frozen=True)
class LanguageResolution:
    """Resolved STT/LLM/TTS language handling for one utterance."""

    detected_language: str
    response_language: str
    tts_language_supported: bool
    kokoro_lang_code: Optional[str]
    preserve_original_language: bool
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_script_language(text: str, fallback: str = "en") -> str:
    """Lightweight stdlib Unicode-script heuristic for language preservation."""
    if not text:
        return fallback
    if _TELUGU_SCRIPT_RE.search(text):
        return "te"
    if _DEVANAGARI_SCRIPT_RE.search(text):
        return "hi"
    if _HIRAGANA_KATAKANA_RE.search(text):
        return "ja"
    if _CJK_SCRIPT_RE.search(text):
        return "zh"
    return fallback


class LanguageFlowPolicy:
    """Consistent multilingual routing across STT -> LLM -> TTS."""

    @staticmethod
    def resolve(
        *,
        text: str = "",
        configured_language: str = "auto",
        stt_detected_language: Optional[str] = None,
        requested_target_language: Optional[str] = None,
    ) -> LanguageResolution:
        cfg_lang = (configured_language or "auto").strip().lower()
        stt_lang = (stt_detected_language or "").strip().lower()

        if stt_lang and stt_lang != "auto":
            detected = stt_lang
        elif cfg_lang != "auto":
            detected = cfg_lang
        else:
            detected = detect_script_language(text, fallback="en")

        target = (requested_target_language or "").strip().lower()
        response_lang = target if target and target != "auto" else detected
        preserve = response_lang == detected

        kokoro_code = KOKORO_SUPPORTED_LANGS.get(response_lang)
        tts_ok = kokoro_code is not None
        note = ""
        if not tts_ok:
            note = (
                f"Language '{response_lang}' is not supported by local Kokoro TTS; "
                "return text response without silently translating."
            )
        elif response_lang not in LOCAL_STT_KNOWN_LANGS:
            note = f"Language '{response_lang}' is outside known local STT languages."

        return LanguageResolution(
            detected_language=detected,
            response_language=response_lang,
            tts_language_supported=tts_ok,
            kokoro_lang_code=kokoro_code,
            preserve_original_language=preserve,
            note=note,
        )


@dataclass(frozen=True)
class LocalVoiceSessionConfig:
    """Validated, CPU-safe configuration for local interruptible voice sessions."""

    voice_id: str = DEFAULT_VOICE_ID
    voice_speed: float = DEFAULT_VOICE_SPEED
    language: str = "auto"
    silence_endpoint_ms: int = DEFAULT_SILENCE_ENDPOINT_MS
    max_audio_bytes: int = DEFAULT_MAX_AUDIO_BYTES
    max_queue_chunks: int = DEFAULT_MAX_QUEUE_CHUNKS
    overflow_policy: str = "drop_oldest"  # "drop_oldest" | "reject"
    max_turn_seconds: float = DEFAULT_MAX_TURN_SECONDS
    max_session_seconds: float = DEFAULT_MAX_SESSION_SECONDS
    min_sentence_chars: int = DEFAULT_MIN_SENTENCE_CHARS
    interruption_enabled: bool = True
    streaming_sentences: bool = True
    persist_audio: bool = False
    allow_cloud_fallback: bool = False

    def __post_init__(self) -> None:
        if self.allow_cloud_fallback:
            raise VoiceSessionPolicyError(
                "Cloud fallback is disabled for local voice sessions."
            )
        if self.persist_audio:
            raise VoiceSessionPolicyError(
                "Raw audio persistence is disabled by default and requires explicit "
                "user consent outside this controller."
            )
        if not (0.5 <= self.voice_speed <= 2.0):
            raise VoiceSessionError("voice_speed must be between 0.5 and 2.0.")
        if not (100 <= self.silence_endpoint_ms <= 5000):
            raise VoiceSessionError("silence_endpoint_ms must be between 100 and 5000.")
        if not (1 <= self.max_audio_bytes <= MAX_ALLOWED_AUDIO_BYTES):
            raise VoiceSessionError(
                f"max_audio_bytes must be between 1 and {MAX_ALLOWED_AUDIO_BYTES}."
            )
        if not (1 <= self.max_queue_chunks <= MAX_ALLOWED_QUEUE_CHUNKS):
            raise VoiceSessionError(
                f"max_queue_chunks must be between 1 and {MAX_ALLOWED_QUEUE_CHUNKS}."
            )
        if self.overflow_policy not in ("drop_oldest", "reject"):
            raise VoiceSessionError(
                "overflow_policy must be 'drop_oldest' or 'reject'."
            )
        if not (1.0 <= self.max_turn_seconds <= 180.0):
            raise VoiceSessionError("max_turn_seconds must be between 1.0 and 180.0.")
        if not (self.max_turn_seconds <= self.max_session_seconds <= 3600.0):
            raise VoiceSessionError(
                "max_session_seconds must be >= max_turn_seconds and <= 3600.0."
            )
        if not (5 <= self.min_sentence_chars <= 200):
            raise VoiceSessionError("min_sentence_chars must be between 5 and 200.")


class BoundedAudioQueue:
    """Thread-safe bounded audio chunk queue with redacted repr and backpressure."""

    def __init__(
        self,
        *,
        max_chunks: int = DEFAULT_MAX_QUEUE_CHUNKS,
        max_bytes: int = DEFAULT_MAX_AUDIO_BYTES,
        overflow_policy: str = "drop_oldest",
    ) -> None:
        if overflow_policy not in ("drop_oldest", "reject"):
            raise VoiceSessionBufferError(
                "overflow_policy must be 'drop_oldest' or 'reject'."
            )
        self._max_chunks = max(1, int(max_chunks))
        self._max_bytes = max(1, int(max_bytes))
        self._overflow_policy = overflow_policy
        self._queue: deque[bytes] = deque()
        self._total_bytes = 0
        self._dropped_chunks = 0
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        with self._lock:
            return (
                f"BoundedAudioQueue(chunks={len(self._queue)}/{self._max_chunks}, "
                f"bytes={self._total_bytes}/{self._max_bytes}, "
                f"dropped={self._dropped_chunks}, audio=<redacted>)"
            )

    __str__ = __repr__

    @property
    def chunk_count(self) -> int:
        with self._lock:
            return len(self._queue)

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    @property
    def dropped_chunks(self) -> int:
        with self._lock:
            return self._dropped_chunks

    def push(self, chunk: bytes) -> None:
        if not isinstance(chunk, (bytes, bytearray)):
            raise VoiceSessionBufferError("Audio chunk must be bytes.")
        raw = bytes(chunk)
        if not raw:
            return
        if len(raw) > self._max_bytes:
            raise VoiceSessionBufferError(
                f"Single audio chunk ({len(raw)} bytes) exceeds max_bytes "
                f"({self._max_bytes})."
            )
        with self._lock:
            while (
                len(self._queue) >= self._max_chunks
                or self._total_bytes + len(raw) > self._max_bytes
            ):
                if self._overflow_policy == "reject":
                    raise VoiceSessionBufferError(
                        "Audio queue limit exceeded (overflow_policy='reject')."
                    )
                evicted = self._queue.popleft()
                self._total_bytes -= len(evicted)
                self._dropped_chunks += 1
            self._queue.append(raw)
            self._total_bytes += len(raw)

    def pop(self) -> Optional[bytes]:
        with self._lock:
            if not self._queue:
                return None
            chunk = self._queue.popleft()
            self._total_bytes -= len(chunk)
            return chunk

    def drain(self) -> list[bytes]:
        with self._lock:
            items = list(self._queue)
            self._queue.clear()
            self._total_bytes = 0
            return items

    def clear(self) -> int:
        with self._lock:
            count = len(self._queue)
            self._queue.clear()
            self._total_bytes = 0
            return count


class StreamSentenceChunker:
    """Zero-numpy mirror of ``streaming_tts.SentenceBuffer`` plus Indic danda."""

    def __init__(self, min_chars: int = DEFAULT_MIN_SENTENCE_CHARS) -> None:
        self._min_chars = max(5, int(min_chars))
        self._buffer = ""

    def add_token(self, token: str) -> list[str]:
        if not token:
            return []
        self._buffer += token
        out: list[str] = []
        while True:
            found = False
            for m in _SENTENCE_BOUNDARY_RE.finditer(self._buffer):
                cand = self._buffer[: m.end(1)].strip()
                words = cand.split()
                last_word = words[-1].lower() if words else ""
                if last_word in _ABBREVIATIONS or re.search(r"\d+\.\s*$", cand):
                    continue
                if len(cand) >= self._min_chars:
                    out.append(cand)
                    self._buffer = self._buffer[m.end() :]
                    found = True
                    break
            if not found:
                break
        return out

    def flush(self) -> list[str]:
        rem = self._buffer.strip()
        self._buffer = ""
        return [rem] if rem else []

    def reset(self) -> None:
        self._buffer = ""


class SimpleCancellationToken:
    """Stdlib cancellation token mirroring ``interruption.CancellationToken``."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._reason = ""
        self._callbacks: list[Callable[[], None]] = []
        self._lock = threading.Lock()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason

    def add_callback(self, cb: Callable[[], None]) -> None:
        with self._lock:
            if not self._event.is_set():
                self._callbacks.append(cb)
                return
        try:
            cb()
        except Exception as exc:
            logger.debug("Immediate cancel callback error: %s", exc)

    def cancel(self, reason: str = "Interrupted by user") -> None:
        with self._lock:
            if self._event.is_set():
                return
            self._reason = reason
            self._event.set()
            cbs = list(self._callbacks)
            self._callbacks.clear()
        for cb in cbs:
            try:
                cb()
            except Exception as exc:
                logger.debug("Cancel callback error: %s", exc)


@dataclass
class TurnMetrics:
    """Component-level latency and outcome telemetry (never stores raw audio)."""

    stt_ms: float = 0.0
    llm_ttft_ms: float = 0.0
    llm_first_sentence_ms: float = 0.0
    llm_total_ms: float = 0.0
    tts_first_audio_ms: float = 0.0
    end_to_end_first_audio_ms: float = 0.0
    interruption_stop_ms: float = 0.0
    total_turn_ms: float = 0.0
    sentences_emitted: int = 0
    detected_language: str = "en"
    response_language: str = "en"
    tts_language_supported: bool = True
    interrupted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TurnResult:
    """Sanitized result of one local voice session turn."""

    response_text: str
    transcript_framed: str
    language: LanguageResolution
    metrics: TurnMetrics
    audio_chunks_played: int = 0
    interrupted: bool = False
    warnings: list[str] = field(default_factory=list)


class LocalVoiceSessionController:
    """Interruptible near-duplex local voice orchestrator reusing Tom's security."""

    def __init__(
        self,
        config: Optional[LocalVoiceSessionConfig] = None,
        *,
        boundary_guard: Optional[BoundaryGuard] = None,
        stripper: Optional[CredentialStripper] = None,
    ) -> None:
        self._config = config or LocalVoiceSessionConfig()
        self._boundary_guard = (
            boundary_guard
            if boundary_guard is not None
            else BoundaryGuard(mode="redact", enabled=True, require_scanners=True)
        )
        self._stripper = stripper or CredentialStripper()
        self._state = VoiceSessionState.IDLE
        self._state_lock = threading.Lock()
        self._turn_semaphore = threading.BoundedSemaphore(1)
        self._audio_queue = BoundedAudioQueue(
            max_chunks=self._config.max_queue_chunks,
            max_bytes=self._config.max_audio_bytes,
            overflow_policy=self._config.overflow_policy,
        )
        self._active_cancel: Optional[SimpleCancellationToken] = None
        self._started_at = time.monotonic()
        self._closed = False

    @property
    def config(self) -> LocalVoiceSessionConfig:
        return self._config

    @property
    def state(self) -> VoiceSessionState:
        with self._state_lock:
            return self._state

    @property
    def audio_queue(self) -> BoundedAudioQueue:
        return self._audio_queue

    def _set_state(self, new_state: VoiceSessionState) -> None:
        with self._state_lock:
            if self._closed and new_state != VoiceSessionState.CLOSED:
                return
            self._state = new_state

    def sanitize_text(self, text: str, *, source: str = "voice") -> str:
        if not text:
            return ""
        scanned = self._boundary_guard.scan_outbound(
            str(text), destination=f"voice_session:{source}"
        )
        stripped = self._stripper.strip(scanned)
        return _mask_paths(stripped)

    def sanitize_transcript(self, transcript: str) -> str:
        clean = self.sanitize_text(transcript, source="transcript")
        return wrap_untrusted_content(
            clean, source="local_voice_stt", data_type="transcript"
        )

    def cancel_current_turn(self, reason: str = "Interrupted by user") -> float:
        """Immediately cancel the active turn, drain stale audio, return stop ms."""
        t0 = time.perf_counter()
        with self._state_lock:
            tok = self._active_cancel
        if tok is not None:
            tok.cancel(reason=reason)
        self._audio_queue.clear()
        if self.state != VoiceSessionState.CLOSED:
            self._set_state(VoiceSessionState.INTERRUPTED)
        return (time.perf_counter() - t0) * 1000.0

    def _check_deadline(
        self, turn_start: float, cancel: SimpleCancellationToken
    ) -> None:
        if cancel.is_cancelled:
            raise VoiceSessionCancelledError(cancel.reason or "Turn cancelled.")
        now = time.monotonic()
        if now - turn_start > self._config.max_turn_seconds:
            raise VoiceSessionTimeoutError(
                "Voice turn exceeded max_turn_seconds "
                f"({self._config.max_turn_seconds})."
            )
        if now - self._started_at > self._config.max_session_seconds:
            raise VoiceSessionTimeoutError(
                f"Voice session exceeded max_session_seconds "
                f"({self._config.max_session_seconds})."
            )

    def run_turn(
        self,
        audio_bytes: bytes,
        *,
        stt_fn: Callable[[bytes, str], tuple[str, Optional[str]]],
        llm_stream_fn: Callable[[str, LanguageResolution], Iterable[str]],
        tts_fn: Optional[Callable[[str, str, float], bytes]] = None,
        play_fn: Optional[Callable[[bytes], None]] = None,
        requested_target_language: Optional[str] = None,
    ) -> TurnResult:
        """Execute one interruptible local voice turn with streaming sentence TTS."""
        if self.state == VoiceSessionState.CLOSED:
            raise VoiceSessionError("Voice session is closed.")
        if not isinstance(audio_bytes, (bytes, bytearray)):
            raise VoiceSessionBufferError("audio_bytes must be bytes.")
        if len(audio_bytes) > self._config.max_audio_bytes:
            raise VoiceSessionBufferError(
                f"Audio payload exceeds max_audio_bytes "
                f"({self._config.max_audio_bytes})."
            )

        if not self._turn_semaphore.acquire(blocking=False):
            raise VoiceSessionBusyError("A voice turn is already in progress.")

        cancel = SimpleCancellationToken()
        with self._state_lock:
            if self._closed:
                self._turn_semaphore.release()
                raise VoiceSessionError("Voice session is closed.")
            self._active_cancel = cancel

        metrics = TurnMetrics()
        warnings: list[str] = []
        audio_chunks_played = 0
        turn_start = time.monotonic()
        t_turn = time.perf_counter()

        try:
            # 1. Speech detection -> STT
            self._set_state(VoiceSessionState.TRANSCRIBING)
            self._check_deadline(turn_start, cancel)
            t_stt = time.perf_counter()
            raw_transcript, stt_lang = stt_fn(bytes(audio_bytes), self._config.language)
            metrics.stt_ms = (time.perf_counter() - t_stt) * 1000.0
            self._check_deadline(turn_start, cancel)

            lang_res = LanguageFlowPolicy.resolve(
                text=raw_transcript,
                configured_language=self._config.language,
                stt_detected_language=stt_lang,
                requested_target_language=requested_target_language,
            )
            metrics.detected_language = lang_res.detected_language
            metrics.response_language = lang_res.response_language
            metrics.tts_language_supported = lang_res.tts_language_supported
            if lang_res.note:
                warnings.append(lang_res.note)

            framed_transcript = self.sanitize_transcript(raw_transcript)

            # 2. Streaming LLM -> synchronous sentence-chunked TTS handoff
            self._set_state(VoiceSessionState.THINKING)
            chunker = StreamSentenceChunker(min_chars=self._config.min_sentence_chars)
            full_parts: list[str] = []
            t_llm = time.perf_counter()
            first_token_seen = False
            first_sentence_seen = False
            first_audio_seen = False

            def _emit_sentence(sentence: str) -> None:
                nonlocal audio_chunks_played, first_audio_seen
                clean_sent = self.sanitize_text(sentence, source="tts_input")
                if (
                    not clean_sent
                    or tts_fn is None
                    or not lang_res.tts_language_supported
                ):
                    return
                self._check_deadline(turn_start, cancel)
                self._set_state(VoiceSessionState.SPEAKING)
                t_tts = time.perf_counter()
                wav = tts_fn(
                    clean_sent,
                    self._config.voice_id,
                    self._config.voice_speed,
                )
                if not first_audio_seen:
                    metrics.tts_first_audio_ms = (time.perf_counter() - t_tts) * 1000.0
                    metrics.end_to_end_first_audio_ms = (
                        time.perf_counter() - t_turn
                    ) * 1000.0
                    first_audio_seen = True
                if wav and not cancel.is_cancelled:
                    self._audio_queue.push(wav)
                    if play_fn is not None and not cancel.is_cancelled:
                        chunk = self._audio_queue.pop()
                        if chunk is not None and not cancel.is_cancelled:
                            play_fn(chunk)
                            audio_chunks_played += 1

            token_iter: Iterator[str] = iter(llm_stream_fn(framed_transcript, lang_res))
            for tok in token_iter:
                self._check_deadline(turn_start, cancel)
                if not tok:
                    continue
                if not first_token_seen:
                    metrics.llm_ttft_ms = (time.perf_counter() - t_llm) * 1000.0
                    first_token_seen = True
                full_parts.append(tok)
                if self._config.streaming_sentences:
                    for sent in chunker.add_token(tok):
                        if not first_sentence_seen:
                            metrics.llm_first_sentence_ms = (
                                time.perf_counter() - t_llm
                            ) * 1000.0
                            first_sentence_seen = True
                        metrics.sentences_emitted += 1
                        _emit_sentence(sent)

            metrics.llm_total_ms = (time.perf_counter() - t_llm) * 1000.0
            tail_sentences = (
                chunker.flush()
                if self._config.streaming_sentences
                else (["".join(full_parts).strip()] if full_parts else [])
            )
            for sent in tail_sentences:
                if not sent:
                    continue
                if not first_sentence_seen:
                    metrics.llm_first_sentence_ms = metrics.llm_total_ms
                    first_sentence_seen = True
                metrics.sentences_emitted += 1
                _emit_sentence(sent)

            clean_response = self.sanitize_text("".join(full_parts), source="response")
            metrics.total_turn_ms = (time.perf_counter() - t_turn) * 1000.0
            self._set_state(VoiceSessionState.IDLE)
            return TurnResult(
                response_text=clean_response,
                transcript_framed=framed_transcript,
                language=lang_res,
                metrics=metrics,
                audio_chunks_played=audio_chunks_played,
                interrupted=False,
                warnings=warnings,
            )
        except VoiceSessionCancelledError:
            t_stop = time.perf_counter()
            self._audio_queue.clear()
            metrics.interrupted = True
            metrics.interruption_stop_ms = (time.perf_counter() - t_stop) * 1000.0
            metrics.total_turn_ms = (time.perf_counter() - t_turn) * 1000.0
            self._set_state(VoiceSessionState.INTERRUPTED)
            raise
        except Exception:
            if self.state != VoiceSessionState.CLOSED:
                self._set_state(VoiceSessionState.IDLE)
            raise
        finally:
            with self._state_lock:
                self._active_cancel = None
            self._audio_queue.clear()
            self._turn_semaphore.release()

    def close(self) -> None:
        """Idempotently cancel any active turn, drain buffers, and close session."""
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            tok = self._active_cancel
            self._state = VoiceSessionState.CLOSED
        if tok is not None:
            tok.cancel(reason="Session closed")
        self._audio_queue.clear()


__all__ = [
    "BoundedAudioQueue",
    "DEFAULT_MAX_AUDIO_BYTES",
    "DEFAULT_MAX_QUEUE_CHUNKS",
    "DEFAULT_MAX_SESSION_SECONDS",
    "DEFAULT_MAX_TURN_SECONDS",
    "DEFAULT_MIN_SENTENCE_CHARS",
    "DEFAULT_SILENCE_ENDPOINT_MS",
    "DEFAULT_VOICE_ID",
    "DEFAULT_VOICE_SPEED",
    "KOKORO_SUPPORTED_LANGS",
    "LOCAL_STT_KNOWN_LANGS",
    "LanguageFlowPolicy",
    "LanguageResolution",
    "LocalVoiceSessionConfig",
    "LocalVoiceSessionController",
    "SimpleCancellationToken",
    "StreamSentenceChunker",
    "TurnMetrics",
    "TurnResult",
    "VoiceSessionBufferError",
    "VoiceSessionBusyError",
    "VoiceSessionCancelledError",
    "VoiceSessionError",
    "VoiceSessionPolicyError",
    "VoiceSessionState",
    "VoiceSessionTimeoutError",
    "detect_script_language",
]
