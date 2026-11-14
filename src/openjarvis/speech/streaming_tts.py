"""Sentence-streaming TTS with overlapping LLM token generation.

Splits incoming tokens into grammatical sentences on punctuation boundaries,
synthesizes each sentence sequentially via Kokoro TTS, and streams playback
through AudioStreamManager using bounded queues and immediate interruption cancellation.
"""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from typing import Any, Callable, Dict, Generator, Iterable, List, Optional, Tuple, Union

import numpy as np

from openjarvis.speech.audio_stream import AudioStreamError, AudioStreamManager
from openjarvis.speech.interruption import CancellationToken, InterruptionMonitor

logger = logging.getLogger(__name__)

# Common English abbreviations that should not trigger sentence boundaries
ABBREVIATIONS = frozenset({
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.",
    "vs.", "etc.", "eg.", "ie.", "st.", "inc.", "ltd.", "co.", "dept.",
})

DEFAULT_MIN_SENTENCE_CHARS: int = 15
DEFAULT_QUEUE_TIMEOUT: float = 0.05
DEFAULT_MAX_SENTENCE_QUEUE: int = 3
DEFAULT_MAX_AUDIO_QUEUE: int = 2


class SentenceBuffer:
    """Buffers streaming text tokens and segments complete sentences."""

    def __init__(self, min_chars: int = DEFAULT_MIN_SENTENCE_CHARS) -> None:
        self.min_chars = max(5, int(min_chars))
        self._buffer: str = ""

    @property
    def buffer_content(self) -> str:
        """Return the current buffered text."""
        return self._buffer

    def add_token(self, token: str) -> List[str]:
        """Add a token chunk and return any newly completed sentences."""
        if not token:
            return []

        self._buffer += token
        sentences: List[str] = []

        while True:
            found = False
            for m in re.finditer(r"([.!?]+)(?:\s+|\n+)", self._buffer):
                cand = self._buffer[:m.end(1)].strip()
                words = cand.split()
                last_word = words[-1].lower() if words else ""
                if last_word in ABBREVIATIONS or re.search(r"\d+\.\s*$", cand):
                    continue
                if len(cand) >= self.min_chars:
                    sentences.append(cand)
                    self._buffer = self._buffer[m.end():]
                    found = True
                    break
            if not found:
                break

        return sentences

    def flush(self) -> List[str]:
        """Flush and return any remaining text as the final sentence."""
        remaining = self._buffer.strip()
        self._buffer = ""
        if remaining:
            return [remaining]
        return []

    def reset(self) -> None:
        """Clear internal buffer."""
        self._buffer = ""


class StreamingTTSPipeline:
    """Overlapped Ollama token generation, Kokoro TTS synthesis, and audio playback."""

    def __init__(
        self,
        audio_manager: AudioStreamManager,
        tts_backend: Any,
        interruption_monitor: Optional[InterruptionMonitor] = None,
        voice_id: str = "bm_george",
        voice_speed: float = 1.0,
        min_sentence_chars: int = DEFAULT_MIN_SENTENCE_CHARS,
        max_sentence_queue: int = DEFAULT_MAX_SENTENCE_QUEUE,
        max_audio_queue: int = DEFAULT_MAX_AUDIO_QUEUE,
        on_sentence_synthesized: Optional[Callable[[str, float], None]] = None,
        on_sentence_started: Optional[Callable[[str], None]] = None,
        on_sentence_played: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Initialize the sentence streaming TTS pipeline."""
        self.audio_manager = audio_manager
        self.tts_backend = tts_backend
        self.interruption_monitor = interruption_monitor
        self.voice_id = voice_id
        self.voice_speed = float(voice_speed)
        self.min_sentence_chars = min_sentence_chars

        # Bounded queues to keep memory consumption low on 8GB RAM laptop
        self.max_sentence_queue = max(1, max_sentence_queue)
        self.max_audio_queue = max(1, max_audio_queue)

        # Callbacks
        self.on_sentence_synthesized = on_sentence_synthesized
        self.on_sentence_started = on_sentence_started
        self.on_sentence_played = on_sentence_played

    def prewarm(self) -> bool:
        """Pre-warm the underlying TTS backend for the configured voice without audio output."""
        if hasattr(self.tts_backend, "prewarm") and callable(self.tts_backend.prewarm):
            try:
                return bool(self.tts_backend.prewarm(voice_id=self.voice_id))
            except Exception as exc:
                logger.warning("StreamingTTSPipeline prewarm failed: %s", exc)
                return False
        return False

    @property
    def is_prewarmed(self) -> bool:
        """Check whether the underlying TTS backend is pre-warmed."""
        if hasattr(self.tts_backend, "is_prewarmed") and callable(self.tts_backend.is_prewarmed):
            try:
                return bool(self.tts_backend.is_prewarmed(voice_id=self.voice_id))
            except Exception:
                return False
        return False

    def process_stream(
        self,
        token_stream: Iterable[str],
        cancellation_token: Optional[CancellationToken] = None,
    ) -> Tuple[str, bool]:
        """Stream tokens, synthesize sentences sequentially, and play audio with overlap.

        Args:
            token_stream: Iterator yielding text tokens from Ollama.
            cancellation_token: Optional token signalling early user interruption.

        Returns:
            Tuple of (full_assembled_text, was_completed).
            was_completed is True if playback completed naturally, False if interrupted.
        """
        token = cancellation_token or CancellationToken()
        sentence_queue: queue.Queue[Optional[str]] = queue.Queue(maxsize=self.max_sentence_queue)
        audio_queue: queue.Queue[Optional[Tuple[str, Any]]] = queue.Queue(maxsize=self.max_audio_queue)

        assembled_sentences: List[str] = []
        assembled_lock = threading.Lock()
        was_interrupted = threading.Event()

        def _on_cancel() -> None:
            was_interrupted.set()
            try:
                self.audio_manager.stop_playback()
            except Exception:
                pass

        token.add_callback(_on_cancel)

        def is_cancelled() -> bool:
            if token.is_cancelled or was_interrupted.is_set():
                return True
            if self.interruption_monitor is not None and self.interruption_monitor.is_interrupted:
                was_interrupted.set()
                return True
            return False

        # ---------------------------------------------------------------------
        # Thread 1: Synthesizer Worker (Sequentially synthesizes sentences)
        # ---------------------------------------------------------------------
        def _synthesizer_worker() -> None:
            synth_kwargs: Dict[str, Any] = {
                "output_format": "wav",
                "speed": self.voice_speed,
            }
            if self.voice_id:
                synth_kwargs["voice_id"] = self.voice_id

            while not is_cancelled():
                try:
                    sentence = sentence_queue.get(timeout=DEFAULT_QUEUE_TIMEOUT)
                except queue.Empty:
                    continue

                if sentence is None:
                    # End of sentence stream
                    sentence_queue.task_done()
                    # Forward sentinel to audio queue
                    while not is_cancelled():
                        try:
                            audio_queue.put(None, timeout=DEFAULT_QUEUE_TIMEOUT)
                            break
                        except queue.Full:
                            continue
                    break

                if is_cancelled():
                    sentence_queue.task_done()
                    break

                try:
                    t0 = time.perf_counter()
                    synth_res = self.tts_backend.synthesize(sentence, **synth_kwargs)
                    synth_dur = time.perf_counter() - t0
                    audio_data = getattr(synth_res, "audio", None)

                    if self.on_sentence_synthesized is not None:
                        try:
                            self.on_sentence_synthesized(sentence, synth_dur)
                        except Exception as cb_exc:
                            logger.debug("Error in on_sentence_synthesized: %s", cb_exc)

                    if audio_data is not None and len(audio_data) > 0:
                        # Put in bounded audio queue
                        while not is_cancelled():
                            try:
                                audio_queue.put((sentence, audio_data), timeout=DEFAULT_QUEUE_TIMEOUT)
                                break
                            except queue.Full:
                                continue
                except Exception as exc:
                    logger.error("Synthesis error on sentence %r: %s", sentence, exc)
                finally:
                    sentence_queue.task_done()

        # ---------------------------------------------------------------------
        # Thread 2: Audio Player Worker (Continuously plays audio chunks)
        # ---------------------------------------------------------------------
        def _player_worker() -> None:
            if self.interruption_monitor is not None:
                self.interruption_monitor.start_monitoring()

            try:
                while not is_cancelled():
                    try:
                        item = audio_queue.get(timeout=DEFAULT_QUEUE_TIMEOUT)
                    except queue.Empty:
                        continue

                    if item is None:
                        # End of audio stream
                        audio_queue.task_done()
                        break

                    sentence_text, audio_data = item

                    if is_cancelled():
                        audio_queue.task_done()
                        break

                    try:
                        if self.on_sentence_started is not None:
                            try:
                                self.on_sentence_started(sentence_text)
                            except Exception as cb_exc:
                                logger.debug("Error in on_sentence_started: %s", cb_exc)

                        # Play audio synchronously for this sentence while next synthesizes
                        self.audio_manager.play(audio_data, blocking=False)

                        # Wait until this sentence finishes playing or interruption fires
                        while self.audio_manager.is_playing() and not is_cancelled():
                            time.sleep(0.02)

                        if is_cancelled():
                            self.audio_manager.stop_playback()
                            audio_queue.task_done()
                            break

                        if self.on_sentence_played is not None:
                            try:
                                self.on_sentence_played(sentence_text)
                            except Exception as cb_exc:
                                logger.debug("Error in on_sentence_played: %s", cb_exc)
                    finally:
                        audio_queue.task_done()
            finally:
                if self.interruption_monitor is not None:
                    self.interruption_monitor.stop_monitoring()

        synth_thread = threading.Thread(target=_synthesizer_worker, name="TomTTSSynth", daemon=True)
        player_thread = threading.Thread(target=_player_worker, name="TomTTSPlay", daemon=True)

        synth_thread.start()
        player_thread.start()

        # ---------------------------------------------------------------------
        # Main Thread: Token Stream Consumer & Sentence Buffering
        # ---------------------------------------------------------------------
        buffer = SentenceBuffer(min_chars=self.min_sentence_chars)
        full_text_parts: List[str] = []

        try:
            for token_chunk in token_stream:
                if is_cancelled():
                    break

                full_text_parts.append(token_chunk)
                new_sentences = buffer.add_token(token_chunk)

                for sent in new_sentences:
                    with assembled_lock:
                        assembled_sentences.append(sent)
                    while not is_cancelled():
                        try:
                            sentence_queue.put(sent, timeout=DEFAULT_QUEUE_TIMEOUT)
                            break
                        except queue.Full:
                            continue

            # Flush final sentence
            if not is_cancelled():
                for final_sent in buffer.flush():
                    with assembled_lock:
                        assembled_sentences.append(final_sent)
                    while not is_cancelled():
                        try:
                            sentence_queue.put(final_sent, timeout=DEFAULT_QUEUE_TIMEOUT)
                            break
                        except queue.Full:
                            continue

                # Signal sentinel to synthesizer
                while not is_cancelled():
                    try:
                        sentence_queue.put(None, timeout=DEFAULT_QUEUE_TIMEOUT)
                        break
                    except queue.Full:
                        continue

        except Exception as exc:
            logger.error("Error consuming token stream: %s", exc)
            was_interrupted.set()
        finally:
            if is_cancelled():
                # Purge queues and stop playback immediately
                self.audio_manager.stop_playback()
                while not sentence_queue.empty():
                    try:
                        sentence_queue.get_nowait()
                        sentence_queue.task_done()
                    except (queue.Empty, ValueError):
                        break
                while not audio_queue.empty():
                    try:
                        audio_queue.get_nowait()
                        audio_queue.task_done()
                    except (queue.Empty, ValueError):
                        break

                synth_thread.join(timeout=1.0)
                player_thread.join(timeout=1.0)
            else:
                synth_thread.join()
                player_thread.join()

        completed = not is_cancelled()
        full_assembled_text = "".join(full_text_parts).strip()
        if not full_assembled_text:
            full_assembled_text = " ".join(assembled_sentences).strip()

        return full_assembled_text, completed
