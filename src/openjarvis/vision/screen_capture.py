"""Screen capture service for Tom / OpenJarvis.

Provides on-demand, single-frame desktop screenshot capture with mandatory
human authorization, active cancellation, process isolation, and safe image processing.
"""

from __future__ import annotations

import abc
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import io
import logging
import os
from pathlib import Path
import selectors
import shutil
import signal
import subprocess
import time
from typing import Any, Callable, Optional, Union

from openjarvis.automation.permissions import (
    ActionType,
    HumanInteractiveToken,
    PermissionManager,
)
from openjarvis.speech.interruption import CancellationToken, InterruptionError
from openjarvis.vision.file_interface import (
    DEFAULT_VISION_CACHE_DIR,
    SafeImageFileInterface,
    sanitize_image_log,
)
from openjarvis.vision.processor import (
    MAX_RAW_INPUT_BYTES,
    ImageProcessor,
    ProcessedImage,
    VisionError,
)

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Exceptions
# -----------------------------------------------------------------------------

class ScreenCaptureError(VisionError):
    """Base exception for screen capture operations."""


class ScreenCapturePermissionError(ScreenCaptureError):
    """Raised when screen capture authorization is denied or unauthenticated."""


class DisplayBackendUnavailableError(ScreenCaptureError):
    """Raised when no supported display capture backend is available."""


class CaptureTimeoutError(ScreenCaptureError):
    """Raised when a capture subprocess exceeds its execution timeout."""


class CapturePayloadLimitExceededError(ScreenCaptureError):
    """Raised when capture output exceeds the maximum raw byte limit."""


# -----------------------------------------------------------------------------
# Capture Result
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class CaptureResult:
    """Immutable result of an authorized visual capture operation.

    Security & Privacy:
    - Holds ProcessedImage in memory for multimodal LLM context.
    - Explicitly redacts image binary and base64 payloads in __repr__ and __str__
      to prevent accidental credential, token, or display data leakage in logs or audit traces.
    """

    image: ProcessedImage
    target: str
    captured_at: str
    source_backend: str

    def __repr__(self) -> str:
        return (
            f"<CaptureResult target={self.target!r} backend={self.source_backend!r} "
            f"format={self.image.format!r} dimensions=({self.image.width}, {self.image.height}) "
            f"size_bytes={self.image.size_bytes} captured_at={self.captured_at!r}>"
        )

    def __str__(self) -> str:
        return self.__repr__()


# -----------------------------------------------------------------------------
# Process Management and Safe Subprocess Runner
# -----------------------------------------------------------------------------

def _set_nonblocking(fd: int) -> None:
    """Configure a file descriptor for non-blocking I/O."""
    flags = fcntl.fcntl(fd, fcntl.F_GETFL)
    fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)


def _terminate_process_group(pgid: int, proc: subprocess.Popen, grace_period_sec: float = 0.2) -> None:
    """Safely terminate an entire process group, escalating to SIGKILL.

    Invariants:
    - Never operates on invalid PGID (pgid <= 1).
    - Sends SIGTERM to the process group.
    - Polls os.killpg(pgid, 0) during the grace period to verify whether ANY
      descendant process remains alive in the group, regardless of whether
      the initial parent has already exited.
    - If any group member survives after the grace period, escalates to SIGKILL.
    - Reaps the parent process to avoid zombie processes.
    """
    if pgid <= 1:
        return

    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass

    deadline = time.monotonic() + max(0.01, grace_period_sec)
    group_survived = True

    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
            time.sleep(0.02)
        except ProcessLookupError:
            group_survived = False
            break
        except PermissionError:
            time.sleep(0.02)

    if group_survived:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    try:
        proc.wait(timeout=0.3)
    except (subprocess.TimeoutExpired, OSError):
        try:
            proc.kill()
            proc.wait(timeout=0.2)
        except OSError:
            pass

    if proc.stdout and not proc.stdout.closed:
        try:
            proc.stdout.close()
        except OSError:
            pass
    if proc.stderr and not proc.stderr.closed:
        try:
            proc.stderr.close()
        except OSError:
            pass


def safe_capture_subprocess(
    cmd: list[str],
    timeout: float = 5.0,
    max_raw_bytes: int = MAX_RAW_INPUT_BYTES,
    cancellation_token: Optional[CancellationToken] = None,
) -> bytes:
    """Execute a capture subprocess with active cancellation, timeout, and bounded I/O.

    Guarantees:
    - Runs in an isolated process group (start_new_session=True).
    - Uses non-blocking selectors to poll both stdout and stderr.
    - Continuously drains stderr into a bounded ring buffer (max 16 KB) to prevent
      pipe buffer deadlocks (> 64 KB OS pipe limit).
    - Enforces explicit byte accounting: tracks `total_stdout_bytes` and checks
      before appending each chunk. Never uses chunk count as byte count.
    - Checks cancellation token during execution and terminates process group immediately.
    - Cleans up and reaps processes and closes file descriptors in all exit paths.
    """
    if cancellation_token and cancellation_token.is_cancelled:
        raise InterruptionError(cancellation_token.reason or "Capture cancelled before subprocess execution")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    pgid = proc.pid

    if proc.stdout is None or proc.stderr is None:
        _terminate_process_group(pgid, proc)
        raise ScreenCaptureError("Subprocess pipes could not be initialized")

    _set_nonblocking(proc.stdout.fileno())
    _set_nonblocking(proc.stderr.fileno())

    sel = selectors.DefaultSelector()
    sel.register(proc.stdout, selectors.EVENT_READ, data="stdout")
    sel.register(proc.stderr, selectors.EVENT_READ, data="stderr")

    stdout_chunks: list[bytes] = []
    total_stdout_bytes: int = 0
    stderr_ring: deque[bytes] = deque()
    total_stderr_bytes: int = 0
    max_stderr_retain = 16 * 1024
    chunk_size = 4096

    deadline = time.monotonic() + max(0.1, timeout)

    try:
        while True:
            if cancellation_token and cancellation_token.is_cancelled:
                _terminate_process_group(pgid, proc)
                raise InterruptionError(cancellation_token.reason or "Capture cancelled by user")

            now = time.monotonic()
            if now >= deadline:
                _terminate_process_group(pgid, proc)
                raise CaptureTimeoutError(f"Capture command timed out after {timeout:.1f}s")

            select_timeout = min(0.05, max(0.001, deadline - now))
            events = sel.select(timeout=select_timeout)

            for key, _ in events:
                stream_name = key.data
                fileobj = key.fileobj
                try:
                    data = fileobj.read(chunk_size)
                except (BlockingIOError, InterruptedError):
                    continue
                except OSError:
                    data = b""

                if stream_name == "stdout":
                    if data:
                        # Enforce byte limit before appending chunk
                        if total_stdout_bytes + len(data) > max_raw_bytes:
                            _terminate_process_group(pgid, proc)
                            raise CapturePayloadLimitExceededError(
                                f"Capture output exceeded raw byte limit of {max_raw_bytes} bytes "
                                f"(attempted {total_stdout_bytes + len(data)} bytes)"
                            )
                        stdout_chunks.append(data)
                        total_stdout_bytes += len(data)
                    else:
                        try:
                            sel.unregister(fileobj)
                        except (KeyError, OSError):
                            pass
                elif stream_name == "stderr":
                    if data:
                        stderr_ring.append(data)
                        total_stderr_bytes += len(data)
                        while total_stderr_bytes > max_stderr_retain and stderr_ring:
                            dropped = stderr_ring.popleft()
                            total_stderr_bytes -= len(dropped)
                    else:
                        try:
                            sel.unregister(fileobj)
                        except (KeyError, OSError):
                            pass

            # Exit when both streams are closed
            if not sel.get_map():
                break

            # If process has exited, drain remaining pipe data non-blocking
            if proc.poll() is not None:
                for key in list(sel.get_map().values()):
                    stream_name = key.data
                    fileobj = key.fileobj
                    while True:
                        try:
                            data = fileobj.read(chunk_size)
                        except (BlockingIOError, InterruptedError):
                            break
                        except OSError:
                            break
                        if not data:
                            break
                        if stream_name == "stdout":
                            if total_stdout_bytes + len(data) > max_raw_bytes:
                                _terminate_process_group(pgid, proc)
                                raise CapturePayloadLimitExceededError(
                                    f"Capture output exceeded raw byte limit of {max_raw_bytes} bytes"
                                )
                            stdout_chunks.append(data)
                            total_stdout_bytes += len(data)
                        elif stream_name == "stderr":
                            stderr_ring.append(data)
                            total_stderr_bytes += len(data)
                            while total_stderr_bytes > max_stderr_retain and stderr_ring:
                                dropped = stderr_ring.popleft()
                                total_stderr_bytes -= len(dropped)
                    try:
                        sel.unregister(fileobj)
                    except (KeyError, OSError):
                        pass
                break

        try:
            proc.wait(timeout=0.5)
        except (subprocess.TimeoutExpired, OSError):
            _terminate_process_group(pgid, proc)

        if proc.returncode != 0:
            stderr_text = b"".join(stderr_ring).decode("utf-8", errors="replace").strip()
            raise ScreenCaptureError(
                f"Capture subprocess failed with exit code {proc.returncode}: {stderr_text}"
            )

        return b"".join(stdout_chunks)

    finally:
        sel.close()
        if proc.stdout:
            try:
                proc.stdout.close()
            except OSError:
                pass
        if proc.stderr:
            try:
                proc.stderr.close()
            except OSError:
                pass
        if proc.poll() is None:
            _terminate_process_group(pgid, proc)


# -----------------------------------------------------------------------------
# Backends
# -----------------------------------------------------------------------------

class ScreenCaptureBackend(abc.ABC):
    """Abstract interface for screen capture implementations."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Name of the backend."""

    @abc.abstractmethod
    def capture(
        self,
        timeout: float = 5.0,
        max_raw_bytes: int = MAX_RAW_INPUT_BYTES,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> bytes:
        """Acquire raw screen capture bytes."""


class ImportScreenCaptureBackend(ScreenCaptureBackend):
    """Screen capture backend using ImageMagick's import utility."""

    def __init__(self, import_binary: Optional[str] = None) -> None:
        self.import_binary = import_binary or shutil.which("import") or "/bin/import"

    @property
    def name(self) -> str:
        return "imagemagick_import"

    def capture(
        self,
        timeout: float = 5.0,
        max_raw_bytes: int = MAX_RAW_INPUT_BYTES,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> bytes:
        if not self.import_binary or not Path(self.import_binary).exists():
            raise DisplayBackendUnavailableError(f"ImageMagick import binary not found at '{self.import_binary}'")

        cmd = [self.import_binary, "-window", "root", "png:-"]
        try:
            return safe_capture_subprocess(
                cmd=cmd,
                timeout=timeout,
                max_raw_bytes=max_raw_bytes,
                cancellation_token=cancellation_token,
            )
        except ScreenCaptureError as exc:
            if isinstance(exc, (CaptureTimeoutError, CapturePayloadLimitExceededError)):
                raise
            raise DisplayBackendUnavailableError(f"ImageMagick capture failed: {exc}") from exc


class PILScreenCaptureBackend(ScreenCaptureBackend):
    """Screen capture backend using Pillow's ImageGrab."""

    @property
    def name(self) -> str:
        return "pillow_imagegrab"

    def capture(
        self,
        timeout: float = 5.0,
        max_raw_bytes: int = MAX_RAW_INPUT_BYTES,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> bytes:
        if cancellation_token and cancellation_token.is_cancelled:
            raise InterruptionError(cancellation_token.reason or "Capture cancelled by user")
        try:
            from PIL import ImageGrab
            img = ImageGrab.grab()
            if img is None:
                raise DisplayBackendUnavailableError("ImageGrab.grab() returned None (no active display).")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            raw = buf.getvalue()
            if len(raw) > max_raw_bytes:
                raise CapturePayloadLimitExceededError(
                    f"Screen capture exceeded raw limit of {max_raw_bytes} bytes"
                )
            return raw
        except Exception as exc:
            raise DisplayBackendUnavailableError(f"Pillow ImageGrab failed: {exc}") from exc


class MockScreenCaptureBackend(ScreenCaptureBackend):
    """Mock screen capture backend for testing."""

    def __init__(
        self,
        sample_bytes: Optional[bytes] = None,
        name: str = "mock_screen",
        delay: float = 0.0,
        exception_to_raise: Optional[Exception] = None,
    ) -> None:
        self._sample_bytes = sample_bytes
        self._name = name
        self._delay = delay
        self._exception_to_raise = exception_to_raise
        self.call_count = 0

    @property
    def name(self) -> str:
        return self._name

    def capture(
        self,
        timeout: float = 5.0,
        max_raw_bytes: int = MAX_RAW_INPUT_BYTES,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> bytes:
        self.call_count += 1
        if self._delay > 0:
            deadline = time.monotonic() + self._delay
            while time.monotonic() < deadline:
                if cancellation_token and cancellation_token.is_cancelled:
                    raise InterruptionError(cancellation_token.reason or "Cancelled during mock delay")
                time.sleep(min(0.01, max(0.001, deadline - time.monotonic())))
        if cancellation_token and cancellation_token.is_cancelled:
            raise InterruptionError(cancellation_token.reason or "Cancelled by user")
        if self._exception_to_raise:
            raise self._exception_to_raise
        if self._sample_bytes is None:
            from PIL import Image
            buf = io.BytesIO()
            Image.new("RGB", (10, 10), (0, 128, 255)).save(buf, format="PNG")
            return buf.getvalue()
        if len(self._sample_bytes) > max_raw_bytes:
            raise CapturePayloadLimitExceededError(
                f"Mock output exceeded raw byte limit of {max_raw_bytes} bytes"
            )
        return self._sample_bytes


# -----------------------------------------------------------------------------
# Service
# -----------------------------------------------------------------------------

class ScreenCaptureService:
    """Service for authorized, on-demand desktop screen capture.

    Security & Safety Properties:
    - On-demand single capture only: no background or continuous screen monitoring.
    - Mandatory Authorization: Evaluates ActionType.SCREEN_CAPTURE and strictly requires an
      authenticated, single-use HumanInteractiveToken through PermissionManager.
      Unauthenticated boolean flags or arbitrary callbacks are strictly rejected.
    - Safe Sandboxed I/O: Captured raw data is validated via SafeImageFileInterface
      and ImageProcessor, guaranteeing dimensions <= 4096, pixels <= 16 MP, and
      payload <= 10 MB.
    - Ephemeral storage: Temp files created with 0o600 permissions in secure cache dir
      and reliably cleaned up in finally blocks.
    - Redacted logging: Visual binaries are never logged or exposed in string representations.
    """

    def __init__(
        self,
        file_interface: Optional[SafeImageFileInterface] = None,
        permission_manager: Optional[PermissionManager] = None,
        processor: Optional[ImageProcessor] = None,
        backend: Optional[ScreenCaptureBackend] = None,
    ) -> None:
        self.permission_manager = permission_manager or PermissionManager()
        self.file_interface = file_interface or SafeImageFileInterface(
            permission_manager=self.permission_manager
        )
        self.processor = processor or ImageProcessor()

        if backend is not None:
            self.backend: Optional[ScreenCaptureBackend] = backend
        else:
            import_bin = shutil.which("import") or "/bin/import"
            has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
            if Path(import_bin).exists() and has_display:
                self.backend = ImportScreenCaptureBackend(import_bin)
            else:
                self.backend = PILScreenCaptureBackend()

    def capture(
        self,
        confirm_callback: Optional[Callable[..., Any]] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
        cancellation_token: Optional[CancellationToken] = None,
        target: str = "primary_screen",
        preferred_format: str = "JPEG",
        timeout: float = 5.0,
    ) -> CaptureResult:
        """Capture a single screenshot on-demand with strict human authorization."""
        if cancellation_token and cancellation_token.is_cancelled:
            raise InterruptionError(cancellation_token.reason or "Capture cancelled by user")

        if self.backend is None:
            raise DisplayBackendUnavailableError(
                "No screen capture backend is configured or available in this environment."
            )

        # 1. Authorize via PermissionManager (fail-closed)
        decision = self.permission_manager.evaluate(
            ActionType.SCREEN_CAPTURE,
            target,
            details={"target": target},
        )
        authorized = self.permission_manager.authorize(
            decision,
            confirm_callback=confirm_callback,
            interactive_token=interactive_token,
        )
        if not authorized:
            raise ScreenCapturePermissionError(
                f"Screen capture authorization denied for target '{target}'. "
                f"An authenticated HumanInteractiveToken is strictly required."
            )

        # 2. Check cancellation after interactive authorization prompt
        if cancellation_token and cancellation_token.is_cancelled:
            raise InterruptionError(cancellation_token.reason or "Capture cancelled by user")

        # 3. Capture raw bytes via configured backend
        raw_bytes = self.backend.capture(
            timeout=timeout,
            max_raw_bytes=MAX_RAW_INPUT_BYTES,
            cancellation_token=cancellation_token,
        )

        # 4. Ephemeral file storage and processing
        with self.file_interface.safe_temp_image(raw_bytes, suffix=".png") as temp_file:
            processed = self.processor.process(temp_file, preferred_format=preferred_format)

        captured_at = datetime.now(timezone.utc).isoformat()
        result = CaptureResult(
            image=processed,
            target=target,
            captured_at=captured_at,
            source_backend=self.backend.name,
        )
        logger.info(
            "Screen capture successfully acquired for target '%s': %s",
            target,
            sanitize_image_log(processed),
        )
        return result


__all__ = [
    "CapturePayloadLimitExceededError",
    "CaptureResult",
    "CaptureTimeoutError",
    "DisplayBackendUnavailableError",
    "ImportScreenCaptureBackend",
    "MockScreenCaptureBackend",
    "PILScreenCaptureBackend",
    "ScreenCaptureBackend",
    "ScreenCaptureError",
    "ScreenCapturePermissionError",
    "ScreenCaptureService",
    "safe_capture_subprocess",
]
