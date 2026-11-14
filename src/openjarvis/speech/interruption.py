"""Local interruption monitor for the Tom voice system.

Listens on the existing microphone stream during audio playback or LLM generation
to detect "Tom, stop" (and synonyms), halting audio playback immediately (< 50ms)
and terminating ongoing generation without running Faster-Whisper continuously.
"""

from __future__ import annotations

import io
import logging
import re
import threading
import time
import wave
from collections import deque
from typing import Any, AsyncIterator, Callable, Generator, Iterable, Optional, Sequence, Tuple, Union

import numpy as np

from openjarvis.speech.audio_stream import AudioStreamError, AudioStreamManager

logger = logging.getLogger(__name__)

DEFAULT_STOP_PHRASES: tuple[str, ...] = (
    "tom stop",
    "tom, stop",
    "stop",
    "stop please",
    "please stop",
    "shut up",
    "quiet",
    "cancel",
    "pause",
    "halt",
    "abort",
    "enough",
)

DEFAULT_ENERGY_THRESHOLD: float = 500.0
DEFAULT_ECHO_MULTIPLIER: float = 2.5
DEFAULT_COOLDOWN_SECONDS: float = 1.0
DEFAULT_MAX_BURST_SECONDS: float = 1.2
DEFAULT_SAMPLE_RATE: int = 16000


class InterruptionError(AudioStreamError):
    """Base exception for interruption monitoring."""


class CancellationToken:
    """Thread-safe cancellation token for interrupting generation or playback."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._reason: str = ""
        self._callbacks: list[Callable[[], None]] = []
        self._lock = threading.Lock()

    def add_callback(self, cb: Callable[[], None]) -> None:
        """Register a callback to be invoked immediately upon cancellation.

        If cancellation has already occurred, the callback is executed immediately.
        """
        with self._lock:
            already_cancelled = self._event.is_set()
            if not already_cancelled:
                self._callbacks.append(cb)
                return
        try:
            cb()
        except Exception as exc:
            logger.debug("Error in immediate cancellation callback: %s", exc)

    def cancel(self, reason: str = "Interrupted by user") -> None:
        """Mark the token as cancelled and execute registered abort callbacks."""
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
                logger.debug("Error in cancellation callback: %s", exc)

    @property
    def is_cancelled(self) -> bool:
        """Return True if cancellation has been requested."""
        return self._event.is_set()

    @property
    def reason(self) -> str:
        """Return the cancellation reason."""
        return self._reason

    def reset(self) -> None:
        """Reset the cancellation token."""
        with self._lock:
            self._reason = ""
            self._callbacks.clear()
            self._event.clear()

    def check(self) -> None:
        """Raise an InterruptionError if cancelled."""
        if self._event.is_set():
            raise InterruptionError(self._reason or "Operation cancelled")


def calculate_rms(chunk: Union[bytes, bytearray, np.ndarray]) -> float:
    """Calculate the Root Mean Square (RMS) energy of a 16-bit PCM audio chunk."""
    if isinstance(chunk, (bytes, bytearray)):
        if len(chunk) < 2:
            return 0.0
        samples = np.frombuffer(chunk, dtype=np.int16)
    elif isinstance(chunk, np.ndarray):
        if chunk.dtype == np.int16:
            samples = chunk
        elif chunk.dtype in (np.float32, np.float64):
            samples = (np.clip(chunk, -1.0, 1.0) * 32767.0).astype(np.int16)
        else:
            samples = chunk.astype(np.int16)
    else:
        return 0.0

    if len(samples) == 0:
        return 0.0

    # Avoid integer overflow by casting to float64
    samples_f = samples.astype(np.float64)
    return float(np.sqrt(np.mean(samples_f * samples_f)))


def pcm_to_wav_bytes(pcm_data: bytes, sample_rate: int = DEFAULT_SAMPLE_RATE) -> bytes:
    """Convert raw 16-bit mono PCM bytes to WAV format."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)
    return buf.getvalue()


class InterruptionMonitor:
    """Monitors the microphone during playback or generation for 'Tom, stop'."""

    def __init__(
        self,
        audio_manager: AudioStreamManager,
        stt_backend: Optional[Any] = None,
        stop_phrases: Sequence[str] = DEFAULT_STOP_PHRASES,
        energy_threshold: float = DEFAULT_ENERGY_THRESHOLD,
        echo_multiplier: float = DEFAULT_ECHO_MULTIPLIER,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
        max_burst_seconds: float = DEFAULT_MAX_BURST_SECONDS,
        on_interrupt: Optional[Callable[[], None]] = None,
    ) -> None:
        """Initialize the interruption monitor.

        Args:
            audio_manager: Active AudioStreamManager instance.
            stt_backend: STT backend (e.g. FasterWhisperBackend). If None, resolves lazily.
            stop_phrases: Phrases that trigger an interruption.
            energy_threshold: Base RMS energy threshold for speech detection.
            echo_multiplier: Sensitivity multiplier applied while speaker playback is active
                             to prevent speaker output from triggering self-interruption.
            cooldown_seconds: Debounce cooldown period following an interruption.
            max_burst_seconds: Maximum length of audio burst to accumulate before transcribing.
            on_interrupt: Optional callback invoked immediately when an interruption is verified.
        """
        self.audio_manager = audio_manager
        self._stt_backend = stt_backend
        self.stop_phrases = tuple(p.lower().strip() for p in stop_phrases if p.strip())
        self.energy_threshold = max(50.0, float(energy_threshold))
        self.echo_multiplier = max(1.0, float(echo_multiplier))
        self.cooldown_seconds = max(0.1, float(cooldown_seconds))
        self.max_burst_seconds = max(0.4, float(max_burst_seconds))
        self.on_interrupt = on_interrupt

        self.cancellation_token = CancellationToken()

        # Threading and lifecycle
        self._running = threading.Event()
        self._monitor_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # Internal audio accumulation
        self._accumulated_burst: bytearray = bytearray()
        self._silence_frames_after_speech: int = 0
        self._last_interrupt_time: float = 0.0
        self._is_speaking_burst: bool = False

    @property
    def is_interrupted(self) -> bool:
        """Return True if an interruption has triggered and token is cancelled."""
        return self.cancellation_token.is_cancelled

    def reset(self) -> None:
        """Reset interruption state and buffers."""
        with self._lock:
            self.cancellation_token.reset()
            self._accumulated_burst.clear()
            self._silence_frames_after_speech = 0
            self._is_speaking_burst = False

    def _get_stt_backend(self) -> Any:
        """Resolve the STT backend lazily if not provided."""
        if self._stt_backend is not None:
            return self._stt_backend

        try:
            from openjarvis.cli._voice_chat import VoiceSession

            session = VoiceSession()
            self._stt_backend = session.get_stt_backend()
            return self._stt_backend
        except Exception as exc:
            logger.warning("Could not lazily resolve STT backend: %s", exc)
            return None

    def _matches_stop_phrase(self, text: str) -> bool:
        """Check if transcribed text contains any of the configured stop phrases."""
        if not text:
            return False

        # Normalize text: lowercase and strip extra whitespace
        clean_text = text.lower().strip()

        for phrase in self.stop_phrases:
            # Word-boundary matching to prevent substring false positives
            # (e.g. 'stop' must not match 'stopping by' or 'nonstop')
            pattern = r"\b" + re.escape(phrase) + r"\b"
            if re.search(pattern, clean_text):
                return True

        return False

    def process_chunk(self, chunk: Union[bytes, bytearray, np.ndarray]) -> bool:
        """Process a single audio chunk and return True if an interruption was triggered.

        This method can be called directly or from the background monitor thread.
        It runs zero STT until energy exceeds the echo-gated threshold.
        """
        now = time.monotonic()
        if (now - self._last_interrupt_time) < self.cooldown_seconds:
            return False

        if isinstance(chunk, np.ndarray):
            raw_bytes = chunk.astype(np.int16).tobytes()
        else:
            raw_bytes = bytes(chunk)

        if not raw_bytes:
            return False

        rms = calculate_rms(raw_bytes)

        # Dynamic Echo Thresholding:
        # Scale threshold when Tom is actively speaking to prevent self-interruption
        is_playing = self.audio_manager.is_playing()
        current_threshold = (
            self.energy_threshold * self.echo_multiplier
            if is_playing
            else self.energy_threshold
        )

        max_burst_bytes = int(
            self.max_burst_seconds * DEFAULT_SAMPLE_RATE * 2
        )  # 16-bit = 2 bytes/sample

        if rms >= current_threshold:
            # Voice activity detected above echo gate
            self._is_speaking_burst = True
            self._silence_frames_after_speech = 0
            self._accumulated_burst.extend(raw_bytes)

            # If burst has reached optimal size, verify immediately
            if len(self._accumulated_burst) >= max_burst_bytes:
                return self._evaluate_burst()
        else:
            if self._is_speaking_burst:
                # User was speaking and just stopped or paused
                self._silence_frames_after_speech += 1
                self._accumulated_burst.extend(raw_bytes)

                # 3 consecutive silent chunks (~240ms) signals end of spoken phrase
                if self._silence_frames_after_speech >= 3 or len(self._accumulated_burst) >= max_burst_bytes:
                    return self._evaluate_burst()

        return False

    def _evaluate_burst(self) -> bool:
        """Transcribe the accumulated voice burst and test for stop phrases."""
        if not self._accumulated_burst:
            self._is_speaking_burst = False
            return False

        burst_audio = bytes(self._accumulated_burst)
        self._accumulated_burst.clear()
        self._is_speaking_burst = False
        self._silence_frames_after_speech = 0

        # Minimum audio length for meaningful speech recognition (0.3s = 9600 bytes)
        if len(burst_audio) < 9600:
            return False

        backend = self._get_stt_backend()
        if backend is None:
            return False

        try:
            wav_data = pcm_to_wav_bytes(burst_audio, sample_rate=DEFAULT_SAMPLE_RATE)
            result = backend.transcribe(wav_data, format="wav", language="en")
            transcript = getattr(result, "text", "") or ""

            if self._matches_stop_phrase(transcript):
                self._trigger_interruption(transcript)
                return True
            else:
                logger.debug("Heard non-stop speech during monitor: %r", transcript)
        except Exception as exc:
            logger.debug("Transcription failed during interruption check: %s", exc)

        return False

    def _trigger_interruption(self, trigger_phrase: str = "") -> None:
        """Halt playback immediately, clear recording buffers, and signal cancellation."""
        self._last_interrupt_time = time.monotonic()

        # 1. Immediate audio playback halt (< 15ms)
        self.audio_manager.stop_playback()

        # 2. Flush captured microphone queue so trailing speech or stop command is not captured
        self.audio_manager.clear_recording()

        # 3. Set cancellation token for LLM generation and Kokoro playback
        self.cancellation_token.cancel(reason=f"Interrupted by: {trigger_phrase or 'stop'}")

        logger.info(
            "Interruption triggered! Phrase: %r. Playback halted and buffers cleared immediately.",
            trigger_phrase,
        )

        # 4. Fire optional callback
        if self.on_interrupt is not None:
            try:
                self.on_interrupt()
            except Exception as exc:
                logger.warning("Error in on_interrupt callback: %s", exc)

    def trigger_manual_interruption(self, reason: str = "manual_stop") -> None:
        """Manually trigger an immediate interruption from external UI/keyboard events."""
        self._trigger_interruption(trigger_phrase=reason)

    def _monitor_loop(self) -> None:
        """Background thread loop consuming microphone chunks from AudioStreamManager."""
        logger.debug("Interruption monitor thread started.")
        while self._running.is_set():
            try:
                # Read 80ms chunks (1280 samples * 2 bytes = 2560 bytes)
                chunk = self.audio_manager.read_chunk(timeout=0.08)
                if chunk:
                    self.process_chunk(chunk)
            except Exception as exc:
                logger.debug("Error in interruption monitor loop: %s", exc)
                time.sleep(0.02)
        logger.debug("Interruption monitor thread exiting.")

    def start_monitoring(self) -> None:
        """Start the background interruption monitoring thread."""
        with self._lock:
            if self._running.is_set():
                return
            self._running.set()
            # Ensure audio manager is recording
            if not self.audio_manager.is_recording():
                self.audio_manager.start_recording()

            self._monitor_thread = threading.Thread(
                target=self._monitor_loop,
                name="tom-interruption-monitor",
                daemon=True,
            )
            self._monitor_thread.start()

    def stop_monitoring(self) -> None:
        """Stop the background interruption monitoring thread."""
        with self._lock:
            if not self._running.is_set():
                return
            self._running.clear()
            if self._monitor_thread is not None and self._monitor_thread.is_alive():
                self._monitor_thread.join(timeout=0.3)
            self._monitor_thread = None

    def __enter__(self) -> InterruptionMonitor:
        self.start_monitoring()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop_monitoring()

    def interruptible_stream(
        self,
        stream_iterable: Iterable[Any],
    ) -> Generator[Any, None, None]:
        """Wrap a synchronous token generator, breaking immediately if interrupted."""
        for item in stream_iterable:
            if self.is_interrupted:
                logger.info("Generation stream terminated by interruption.")
                break
            yield item

    async def interruptible_async_stream(
        self,
        stream_iterable: AsyncIterator[Any],
    ) -> AsyncIterator[Any]:
        """Wrap an async token stream, terminating immediately if interrupted."""
        async for item in stream_iterable:
            if self.is_interrupted:
                logger.info("Async generation stream terminated by interruption.")
                break
            yield item
