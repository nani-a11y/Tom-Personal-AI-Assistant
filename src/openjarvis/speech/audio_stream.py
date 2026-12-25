"""Non-blocking audio input and output stream management.

Provides concurrent, non-blocking microphone recording and speaker playback
with immediate interruption capabilities for the Tom voice system.
"""

from __future__ import annotations

import io
import logging
import queue
import threading
import time
import wave
from typing import Any, Generator, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

# Default audio parameters aligned with Tom's voice pipeline:
# - Microphone: 16 kHz, 16-bit mono PCM (Faster-Whisper / VAD standard)
# - Playback: 24 kHz (Kokoro TTS standard), mono or stereo
DEFAULT_INPUT_SAMPLE_RATE: int = 16000
DEFAULT_INPUT_CHANNELS: int = 1
DEFAULT_INPUT_BLOCKSIZE: int = 1024  # 64 ms per chunk at 16 kHz
DEFAULT_INPUT_DTYPE: str = "int16"

DEFAULT_OUTPUT_SAMPLE_RATE: int = 24000
DEFAULT_OUTPUT_CHANNELS: int = 1
DEFAULT_QUEUE_MAXSIZE: int = 500  # ~32 seconds of audio buffer


class AudioStreamError(RuntimeError):
    """Base exception for audio stream operations."""


class MicrophoneError(AudioStreamError):
    """Raised when an error occurs during microphone capture."""


class PlaybackError(AudioStreamError):
    """Raised when an error occurs during audio playback."""


def _check_audio_dependencies() -> None:
    """Verify sounddevice and numpy are installed."""
    try:
        import sounddevice  # noqa: F401
        import numpy  # noqa: F401
    except ImportError as exc:
        raise AudioStreamError(
            "sounddevice and numpy are required for audio operations. "
            "Install them with: pip install sounddevice numpy"
        ) from exc


def parse_audio_data(
    audio: Union[bytes, bytearray, Any],
    default_sample_rate: int = DEFAULT_OUTPUT_SAMPLE_RATE,
) -> Tuple[Any, int]:
    """Parse audio from WAV bytes or numpy array into (data_array, sample_rate)."""
    import numpy as np

    if isinstance(audio, np.ndarray):
        if audio.dtype not in (np.float32, np.int16):
            audio = audio.astype(np.float32)
        return audio, default_sample_rate

    if not isinstance(audio, (bytes, bytearray)):
        raise TypeError(f"Unsupported audio data type: {type(audio)!r}")

    buf = io.BytesIO(audio)

    # 1. Try reading with soundfile
    try:
        import soundfile as sf

        data, sr = sf.read(buf, dtype="float32")
        return data, int(sr)
    except Exception:
        buf.seek(0)

    # 2. Try reading with standard wave module
    try:
        with wave.open(buf, "rb") as wf:
            sr = wf.getframerate()
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())

            if width == 2:
                data = (
                    np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
                )
            elif width == 1:
                data = (
                    np.frombuffer(frames, dtype=np.uint8).astype(np.float32) / 128.0
                    - 1.0
                )
            else:
                data = (
                    np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
                )

            if channels > 1:
                data = data.reshape(-1, channels)
            return data, int(sr)
    except Exception:
        pass

    # 3. Fallback: treat as raw 16-bit PCM
    try:
        data = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        return data, default_sample_rate
    except Exception as exc:
        raise PlaybackError(f"Could not parse audio buffer for playback: {exc}") from exc


class AudioStreamManager:
    """Manages concurrent, non-blocking audio capture and playback."""

    def __init__(
        self,
        *,
        input_sample_rate: int = DEFAULT_INPUT_SAMPLE_RATE,
        input_channels: int = DEFAULT_INPUT_CHANNELS,
        input_blocksize: int = DEFAULT_INPUT_BLOCKSIZE,
        input_dtype: str = DEFAULT_INPUT_DTYPE,
        output_sample_rate: int = DEFAULT_OUTPUT_SAMPLE_RATE,
        queue_maxsize: int = DEFAULT_QUEUE_MAXSIZE,
    ) -> None:
        self.input_sample_rate = input_sample_rate
        self.input_channels = input_channels
        self.input_blocksize = input_blocksize
        self.input_dtype = input_dtype
        self.output_sample_rate = output_sample_rate
        self.queue_maxsize = queue_maxsize

        self._audio_queue: queue.Queue[bytes] = queue.Queue(maxsize=queue_maxsize)
        self._recorded_frames: list[bytes] = []
        self._frames_lock = threading.Lock()

        self._in_stream: Any = None
        self._recording_active = threading.Event()

        self._playback_active = threading.Event()
        self._playback_stop_requested = threading.Event()
        self._playback_thread: Optional[threading.Thread] = None
        self._playback_lock = threading.Lock()
        self._stream_lock = threading.RLock()
        self._is_closed = False
        self._active_listener_id: Optional[str] = None
        self._playback_data: Optional[np.ndarray] = None
        self._playback_sr: int = output_sample_rate
        self._playback_start_time: float = 0.0

        # Device resilience and recovery attributes
        self._device_disconnected = threading.Event()
        self._last_device_info: Optional[dict[str, Any]] = None
        self._device_preference: Optional[Any] = None
        self._last_recovery_attempt: float = 0.0
        self._recovery_cooldown_seconds: float = 0.5
        self._native_sample_rate: Optional[int] = None
        self._consecutive_recovery_failures: int = 0
        self._recovery_lock = threading.Lock()

    @property
    def active_listener_id(self) -> Optional[str]:
        """Return the ID of the currently registered microphone listener, or None."""
        with self._stream_lock:
            return self._active_listener_id

    def register_listener(self, listener_id: str) -> bool:
        """Register an active microphone listener.

        Returns True if successfully registered, or False if another listener
        is already active (preventing duplicate listeners).
        """
        if not listener_id or not isinstance(listener_id, str):
            raise ValueError("listener_id must be a non-empty string.")
        with self._stream_lock:
            if self._active_listener_id is not None and self._active_listener_id != listener_id:
                logger.warning(
                    "Microphone listener registration rejected: '%s' is already active.",
                    self._active_listener_id,
                )
                return False
            self._active_listener_id = listener_id
            return True

    def unregister_listener(self, listener_id: str) -> None:
        """Unregister an active microphone listener."""
        with self._stream_lock:
            if self._active_listener_id == listener_id:
                self._active_listener_id = None

    # -------------------------------------------------------------------------
    # Lifecycle Methods
    # -------------------------------------------------------------------------

    def start(self, device: Optional[Any] = None) -> None:
        """Start the audio stream manager and begin microphone recording."""
        self.start_recording(device=device)

    def stop(self) -> None:
        """Stop both active playback and active recording immediately."""
        self.stop_playback()
        self.stop_recording()

    def close(self) -> None:
        """Tear down all audio resources, closing active streams and clearing buffers."""
        with self._stream_lock:
            if self._is_closed:
                return
            self._is_closed = True
            self.stop()
            if self._in_stream is not None:
                try:
                    self._in_stream.close()
                except Exception as exc:
                    logger.debug("Error closing input stream: %s", exc)
                finally:
                    self._in_stream = None
            thread = self._playback_thread
            if thread is not None and thread.is_alive():
                thread.join(timeout=1.0)
            self._playback_thread = None
            self._active_listener_id = None
            self.clear_recording()

    def __enter__(self) -> "AudioStreamManager":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    # -------------------------------------------------------------------------
    # Microphone Capture (Non-Blocking)
    # -------------------------------------------------------------------------

    @staticmethod
    def _resample_pcm16(data_bytes: bytes, orig_sr: int, target_sr: int) -> bytes:
        """Resample 16-bit mono PCM bytes from orig_sr to target_sr using linear interpolation."""
        if orig_sr == target_sr or not data_bytes:
            return data_bytes
        samples = np.frombuffer(data_bytes, dtype=np.int16).astype(np.float32)
        target_len = int(round(len(samples) * float(target_sr) / float(orig_sr)))
        if target_len <= 0:
            return b""
        orig_indices = np.linspace(0, len(samples) - 1, num=len(samples))
        target_indices = np.linspace(0, len(samples) - 1, num=target_len)
        resampled = np.interp(target_indices, orig_indices, samples).astype(np.int16)
        return resampled.tobytes()

    def check_device_changed(self) -> bool:
        """Check if the active or default input device has changed."""
        try:
            import sounddevice as sd
            current_info = (
                sd.query_devices(self._device_preference, kind="input")
                if self._device_preference is not None
                else sd.query_devices(kind="input")
            )
            if not isinstance(current_info, dict):
                return False
            if self._last_device_info is None:
                return False
            if current_info.get("name") != self._last_device_info.get("name"):
                logger.info(
                    "Detected input device change: %r -> %r",
                    self._last_device_info.get("name"),
                    current_info.get("name"),
                )
                return True
            if current_info.get("index") != self._last_device_info.get("index"):
                logger.info(
                    "Detected input device index change: %r -> %r",
                    self._last_device_info.get("index"),
                    current_info.get("index"),
                )
                return True
            return False
        except Exception:
            return False

    def is_stream_healthy(self) -> bool:
        """Return True if the input capture stream is active and healthy."""
        with self._stream_lock:
            if not self._recording_active.is_set():
                return True
            if self._device_disconnected.is_set():
                return False
            if self._in_stream is None:
                return False
            try:
                if not getattr(self._in_stream, "active", False):
                    return False
            except Exception:
                return False
            if self.check_device_changed():
                return False
            return True

    def recover_input_stream(self, device: Optional[Any] = None) -> bool:
        """Recover and reinitialize the input capture stream.
        
        Tears down dead resources, purges stale audio buffers, queries available
        devices, adapts sample rates if necessary, and re-establishes capture.
        Returns True if recovery succeeded, False otherwise.
        """
        _check_audio_dependencies()
        import sounddevice as sd

        if not self._recovery_lock.acquire(blocking=False):
            return False

        try:
            with self._stream_lock:
                if self._is_closed or not self._recording_active.is_set():
                    return False

                now = time.monotonic()
                if (now - self._last_recovery_attempt) < self._recovery_cooldown_seconds:
                    return False
                self._last_recovery_attempt = now

                target_device = device if device is not None else self._device_preference
                logger.info("Attempting automatic audio stream recovery (device=%s)...", target_device)

                # 1. Cleanly close old stream and clear stale buffers
                # Temporarily clear _recording_active so the old stream's finished_callback
                # does not falsely flag an unexpected device disconnection during recovery.
                self._recording_active.clear()
                if self._in_stream is not None:
                    try:
                        self._in_stream.stop()
                        self._in_stream.close()
                    except Exception as exc:
                        logger.debug("Error during recovery close of dead stream: %s", exc)
                    finally:
                        self._in_stream = None

                self.clear_recording()
                self._device_disconnected.clear()

                # 2. Query available devices
                device_info = None
                try:
                    if target_device is not None:
                        device_info = sd.query_devices(target_device, kind="input")
                    else:
                        device_info = sd.query_devices(kind="input")
                except Exception as exc:
                    self._consecutive_recovery_failures += 1
                    logger.warning(
                        "Audio stream recovery check failed (no input device available: %s). Will retry.",
                        exc,
                    )
                    self._device_disconnected.set()
                    return False

                # 3. Determine sample rate support
                sample_rate = self.input_sample_rate
                native_rate = None
                try:
                    sd.check_input_settings(
                        device=target_device,
                        samplerate=sample_rate,
                        channels=self.input_channels,
                        dtype=self.input_dtype,
                    )
                except Exception as exc:
                    default_sr = int(device_info.get("default_samplerate", 44100))
                    logger.info(
                        "Device does not support requested %d Hz directly (%s); adapting to native %d Hz.",
                        sample_rate,
                        exc,
                        default_sr,
                    )
                    native_rate = default_sr

                # 4. Resilient callbacks
                def _input_callback(
                    indata: Any,
                    frames: int,
                    time_info: Any,
                    status: sd.CallbackFlags,
                ) -> None:
                    if status and status.input_overflow:
                        logger.debug("Input overflow in recovered audio stream callback")
                    if not self._recording_active.is_set():
                        return

                    try:
                        if native_rate is not None and native_rate != sample_rate:
                            chunk = self._resample_pcm16(bytes(indata), native_rate, sample_rate)
                        else:
                            chunk = bytes(indata)
                    except Exception as exc:
                        logger.debug("Error processing audio chunk in callback: %s", exc)
                        return

                    with self._frames_lock:
                        self._recorded_frames.append(chunk)

                    try:
                        self._audio_queue.put_nowait(chunk)
                    except queue.Full:
                        try:
                            self._audio_queue.get_nowait()
                            self._audio_queue.put_nowait(chunk)
                        except Exception:
                            pass

                def _finished_callback() -> None:
                    if self._recording_active.is_set():
                        logger.warning("Audio input stream terminated unexpectedly (device disconnected).")
                        self._device_disconnected.set()

                # 5. Open new RawInputStream
                try:
                    actual_sr = native_rate if native_rate is not None else sample_rate
                    blocksize = int(self.input_blocksize * (actual_sr / sample_rate))

                    self._in_stream = sd.RawInputStream(
                        samplerate=actual_sr,
                        channels=self.input_channels,
                        dtype=self.input_dtype,
                        blocksize=blocksize,
                        callback=_input_callback,
                        finished_callback=_finished_callback,
                        device=target_device,
                    )
                    self._in_stream.start()
                    self._recording_active.set()
                    self._last_device_info = dict(device_info) if isinstance(device_info, dict) else None
                    self._native_sample_rate = native_rate
                    self._consecutive_recovery_failures = 0
                    self._device_disconnected.clear()
                    logger.info(
                        "Audio stream recovery successful: active on device '%s'.",
                        device_info.get("name", "default"),
                    )
                    return True
                except Exception as exc:
                    self._consecutive_recovery_failures += 1
                    logger.warning("Failed to restart input stream during recovery: %s", exc)
                    self._recording_active.clear()
                    self._device_disconnected.set()
                    if self._in_stream is not None:
                        try:
                            self._in_stream.close()
                        except Exception:
                            pass
                        self._in_stream = None
                    return False
        finally:
            self._recovery_lock.release()

    def check_and_recover(self) -> bool:
        """Verify stream health and trigger recovery if disconnected or dead."""
        if not self.is_stream_healthy():
            return self.recover_input_stream()
        return True

    def start_recording(self, device: Optional[Any] = None) -> None:
        """Open and start the microphone stream.
        
        Captured chunks (16-bit mono PCM bytes) are delivered into the internal
        queue and recorded frames buffer.
        """
        _check_audio_dependencies()
        import sounddevice as sd

        with self._stream_lock:
            if self._is_closed:
                raise AudioStreamError("AudioStreamManager is closed")
            if self._recording_active.is_set():
                return

            self._device_preference = device
            self.clear_recording()
            self._device_disconnected.clear()

            # Query current device info
            native_rate = None
            try:
                if device is not None:
                    d_info = sd.query_devices(device, kind="input")
                else:
                    d_info = sd.query_devices(kind="input")
                self._last_device_info = dict(d_info) if isinstance(d_info, dict) else None
            except Exception as exc:
                logger.debug("Could not query input device info: %s", exc)
                self._last_device_info = None

            # Test sample rate support
            sample_rate = self.input_sample_rate
            try:
                sd.check_input_settings(
                    device=device,
                    samplerate=sample_rate,
                    channels=self.input_channels,
                    dtype=self.input_dtype,
                )
            except Exception as exc:
                if self._last_device_info:
                    native_rate = int(self._last_device_info.get("default_samplerate", 44100))
                    logger.info(
                        "Input device does not directly support %d Hz (%s); adapting to native %d Hz.",
                        sample_rate,
                        exc,
                        native_rate,
                    )

            def _input_callback(
                indata: Any,
                frames: int,
                time_info: Any,
                status: sd.CallbackFlags,
            ) -> None:
                if status and status.input_overflow:
                    logger.debug("Input overflow in audio stream callback")
                if not self._recording_active.is_set():
                    return

                try:
                    if native_rate is not None and native_rate != sample_rate:
                        chunk = self._resample_pcm16(bytes(indata), native_rate, sample_rate)
                    else:
                        chunk = bytes(indata)
                except Exception as exc:
                    logger.debug("Error processing chunk in input callback: %s", exc)
                    return

                with self._frames_lock:
                    self._recorded_frames.append(chunk)

                try:
                    self._audio_queue.put_nowait(chunk)
                except queue.Full:
                    try:
                        self._audio_queue.get_nowait()
                        self._audio_queue.put_nowait(chunk)
                    except Exception:
                        pass

            def _finished_callback() -> None:
                if self._recording_active.is_set():
                    logger.warning("Audio input stream terminated unexpectedly (device disconnected).")
                    self._device_disconnected.set()

            actual_sr = native_rate if native_rate is not None else sample_rate
            blocksize = int(self.input_blocksize * (actual_sr / sample_rate))

            try:
                self._in_stream = sd.RawInputStream(
                    samplerate=actual_sr,
                    channels=self.input_channels,
                    dtype=self.input_dtype,
                    blocksize=blocksize,
                    callback=_input_callback,
                    finished_callback=_finished_callback,
                    device=device,
                )
                self._in_stream.start()
                self._native_sample_rate = native_rate
                self._recording_active.set()
                self._consecutive_recovery_failures = 0
            except Exception as exc:
                self._recording_active.clear()
                self._device_disconnected.set()
                if self._in_stream is not None:
                    try:
                        self._in_stream.close()
                    except Exception:
                        pass
                    self._in_stream = None
                raise MicrophoneError(f"Failed to start microphone recording: {exc}") from exc

    def stop_recording(self) -> None:
        """Stop microphone recording and close the input stream."""
        with self._stream_lock:
            self._recording_active.clear()
            self._device_disconnected.clear()
            if self._in_stream is not None:
                try:
                    self._in_stream.stop()
                    self._in_stream.close()
                except Exception as exc:
                    logger.debug("Error stopping input stream: %s", exc)
                finally:
                    self._in_stream = None

    def is_recording(self) -> bool:
        """Return True if microphone recording is currently active."""
        return self._recording_active.is_set()

    def read_chunk(
        self, timeout: Optional[float] = 0.1, auto_recover: bool = True
    ) -> Optional[bytes]:
        """Read the next captured audio chunk from the queue.
        
        If auto_recover is True and the stream is disconnected or unhealthy,
        attempts automatic recovery without raising unhandled errors.
        """
        try:
            return self._audio_queue.get(timeout=timeout)
        except queue.Empty:
            if auto_recover and self.is_recording():
                self.check_and_recover()
            return None

    def stream_chunks(
        self, timeout: Optional[float] = 1.0, auto_recover: bool = True
    ) -> Generator[bytes, None, None]:
        """Yield captured audio chunks continuously while recording is active."""
        while self.is_recording():
            chunk = self.read_chunk(timeout=timeout, auto_recover=auto_recover)
            if chunk is not None:
                yield chunk

    def clear_recording(self) -> None:
        """Clear all buffered audio chunks and recorded frames."""
        with self._frames_lock:
            self._recorded_frames.clear()
        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break

    def get_recorded_wav(self, clear: bool = False) -> bytes:
        """Package all recorded frames into standard WAV bytes.
        
        If ``clear`` is True, resets the recorded frames buffer after export.
        """
        with self._frames_lock:
            frames = list(self._recorded_frames)
            if clear:
                self._recorded_frames.clear()

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(self.input_channels)
            wf.setsampwidth(2)  # 16-bit PCM = 2 bytes per sample
            wf.setframerate(self.input_sample_rate)
            wf.writeframes(b"".join(frames))
        return buf.getvalue()

    # -------------------------------------------------------------------------
    # Audio Playback (Non-Blocking & Interruptible)
    # -------------------------------------------------------------------------

    def play(
        self,
        audio: Union[bytes, bytearray, Any],
        sample_rate: Optional[int] = None,
        blocking: bool = False,
        device: Optional[Any] = None,
    ) -> None:
        """Play audio either non-blockingly (default) or synchronously.
        
        Supports WAV bytes or numpy arrays. In non-blocking mode, playback occurs
        in a background worker that can be interrupted immediately via ``stop_playback()``.
        """
        _check_audio_dependencies()
        import sounddevice as sd

        data, sr = parse_audio_data(
            audio, default_sample_rate=sample_rate or self.output_sample_rate
        )

        with self._playback_lock:
            # Stop any currently running playback before starting new audio
            if self._playback_active.is_set():
                self.stop_playback()

            self._playback_stop_requested.clear()
            self._playback_active.set()
            self._playback_data = data
            self._playback_sr = sr
            self._playback_start_time = time.monotonic()

            def _worker() -> None:
                try:
                    sd.play(data, sr, device=device)
                    # Poll stream activity until complete or interrupted
                    while self._playback_active.is_set():
                        if self._playback_stop_requested.wait(timeout=0.01):
                            break
                        stream = sd.get_stream()
                        if stream is None or not stream.active:
                            break
                except Exception as exc:
                    logger.error("Error during audio playback: %s", exc)
                finally:
                    self._playback_active.clear()
                    self._playback_data = None

            self._playback_thread = threading.Thread(
                target=_worker, name="TomAudioPlayback", daemon=True
            )
            self._playback_thread.start()

        if blocking:
            self.wait_playback()

    def is_playing(self) -> bool:
        """Return True if speaker playback is currently active."""
        return self._playback_active.is_set()

    def stop_playback(self) -> None:
        """Immediately interrupt and halt any ongoing speaker playback.
        
        Executes in < 15ms and resets the playback state.
        """
        with self._playback_lock:
            if not self._playback_active.is_set() and (
                self._playback_thread is None or not self._playback_thread.is_alive()
            ):
                return

            _check_audio_dependencies()
            import sounddevice as sd

            self._playback_stop_requested.set()
            try:
                sd.stop()
            except Exception as exc:
                logger.debug("Error stopping playback stream: %s", exc)
            self._playback_active.clear()

            thread = self._playback_thread
            if (
                thread is not None
                and thread.is_alive()
                and threading.current_thread() != thread
            ):
                thread.join(timeout=0.02)
            self._playback_thread = None
            self._playback_data = None

    def get_output_level(self) -> float:
        """Return instantaneous normalized audio playback level [0.0, 1.0]."""
        if not self._playback_active.is_set() or self._playback_data is None:
            return 0.0

        try:
            now = time.monotonic()
            elapsed = now - self._playback_start_time
            sr = self._playback_sr
            idx = int(elapsed * sr)
            data = self._playback_data

            if idx < 0 or idx >= len(data):
                return 0.0

            # Window of 512 samples (~21ms at 24kHz)
            window = data[idx : idx + 512]
            if len(window) == 0:
                return 0.0

            # RMS calculation
            rms = float(np.sqrt(np.mean(window.astype(np.float32) ** 2)))
            # Boost RMS to 0.0 - 1.0 dynamic range
            level = min(1.0, max(0.0, rms * 4.5))
            return level
        except Exception:
            return 0.0

    def wait_playback(self, timeout: Optional[float] = None) -> bool:
        """Wait for audio playback to complete or be interrupted.
        
        Returns True if playback finished/stopped, False if timeout occurred.
        """
        thread = self._playback_thread
        if thread is None or not thread.is_alive():
            return True
        thread.join(timeout=timeout)
        return not self.is_playing()


__all__ = [
    "AudioStreamError",
    "AudioStreamManager",
    "MicrophoneError",
    "PlaybackError",
    "DEFAULT_INPUT_SAMPLE_RATE",
    "DEFAULT_INPUT_CHANNELS",
    "DEFAULT_INPUT_BLOCKSIZE",
    "DEFAULT_INPUT_DTYPE",
    "DEFAULT_OUTPUT_SAMPLE_RATE",
    "DEFAULT_OUTPUT_CHANNELS",
    "parse_audio_data",
]
