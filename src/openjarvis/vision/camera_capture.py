"""Camera and webcam capture service for Tom / OpenJarvis.

Provides on-demand, single-frame camera capture with hardware boundary protection,
strict interactive human authorization, device validation, process isolation,
and safe image processing.
"""

from __future__ import annotations

import abc
from datetime import datetime, timezone
import io
import logging
import os
import sys
from pathlib import Path
import shutil
import stat
import time
from typing import Any, Callable, Optional, Union

from openjarvis.automation.permissions import (
    ActionType,
    HumanInteractiveToken,
    PermissionManager,
)
from openjarvis.speech.interruption import CancellationToken, InterruptionError
from openjarvis.vision.file_interface import (
    SafeImageFileInterface,
    sanitize_image_log,
)
from openjarvis.vision.processor import (
    MAX_RAW_INPUT_BYTES,
    ImageProcessor,
    ProcessedImage,
    VisionError,
)
from openjarvis.vision.screen_capture import (
    CapturePayloadLimitExceededError,
    CaptureResult,
    CaptureTimeoutError,
    ScreenCaptureError,
    safe_capture_subprocess,
)

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Exceptions
# -----------------------------------------------------------------------------


class WebcamCaptureError(VisionError):
    """Base exception for camera and webcam capture operations."""


class WebcamPermissionError(WebcamCaptureError):
    """Raised when camera capture authorization is denied or unauthenticated."""


# Alias for consistency with ScreenCapturePermissionError
WebcamCapturePermissionError = WebcamPermissionError


class InvalidCameraDeviceError(WebcamCaptureError, ValueError):
    """Raised when a camera device path fails security or type validation."""


class CameraDeviceNotFoundError(WebcamCaptureError, FileNotFoundError):
    """Raised when a specified camera device node does not exist."""


class CameraDeviceBusyError(WebcamCaptureError):
    """Raised when a camera device is locked or in use by another application."""


# -----------------------------------------------------------------------------
# Device Validation
# -----------------------------------------------------------------------------


def validate_camera_device(device_path: Union[str, Path]) -> Path:
    """Validate camera device node for security, path containment, and device type.

    Security Invariants:
    - Path cannot be empty or None.
    - Path traversal sequences ('..') are strictly rejected.
    - Path must resolve strictly within '/dev/'.
    - Target file must exist.
    - Target file must be a character device (stat.S_ISCHR(st.st_mode) is True).
      Regular files, directories, sockets, symlinks escaping /dev/, and block devices
      are rejected.
    """
    if not device_path:
        raise InvalidCameraDeviceError("Camera device path cannot be empty.")

    if sys.platform != "linux":
        raise InvalidCameraDeviceError(
            f"V4L2 camera capture is only supported on Linux (current platform: '{sys.platform}')."
        )

    raw_p = Path(device_path)
    if ".." in raw_p.parts:
        raise InvalidCameraDeviceError(
            f"Path traversal ('..') detected in camera device path: '{device_path}'"
        )

    dev_root = Path("/dev").resolve()
    resolved_p = raw_p.resolve()

    try:
        resolved_p.relative_to(dev_root)
    except ValueError:
        raise InvalidCameraDeviceError(
            f"Camera device path '{device_path}' does not resolve within '/dev/' (resolved to '{resolved_p}')"
        )

    if not resolved_p.exists():
        raise CameraDeviceNotFoundError(
            f"Camera device node does not exist: '{device_path}'"
        )

    try:
        st = os.stat(resolved_p)
    except OSError as exc:
        raise CameraDeviceNotFoundError(
            f"Failed to inspect camera device '{device_path}': {exc}"
        ) from exc

    if not stat.S_ISCHR(st.st_mode):
        raise InvalidCameraDeviceError(
            f"Device '{device_path}' is not a character device (mode: {oct(st.st_mode)})"
        )

    return resolved_p


# -----------------------------------------------------------------------------
# Backends
# -----------------------------------------------------------------------------


class WebcamCaptureBackend(abc.ABC):
    """Abstract interface for camera capture backends."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Backend name."""

    @abc.abstractmethod
    def capture(
        self,
        device_path: Path,
        timeout: float = 5.0,
        max_raw_bytes: int = MAX_RAW_INPUT_BYTES,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> bytes:
        """Capture a single frame from the specified device node."""


class FFmpegWebcamBackend(WebcamCaptureBackend):
    """Webcam capture backend using ffmpeg v4l2 single-frame extraction."""

    def __init__(self, ffmpeg_path: Optional[str] = None) -> None:
        self.ffmpeg_path = ffmpeg_path or shutil.which("ffmpeg") or "/bin/ffmpeg"

    @property
    def name(self) -> str:
        return "ffmpeg_v4l2"

    def capture(
        self,
        device_path: Path,
        timeout: float = 5.0,
        max_raw_bytes: int = MAX_RAW_INPUT_BYTES,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> bytes:
        if not self.ffmpeg_path or not Path(self.ffmpeg_path).exists():
            raise WebcamCaptureError(f"ffmpeg binary not found at '{self.ffmpeg_path}'")

        cmd = [
            self.ffmpeg_path,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "v4l2",
            "-i",
            str(device_path),
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ]

        try:
            return safe_capture_subprocess(
                cmd=cmd,
                timeout=timeout,
                max_raw_bytes=max_raw_bytes,
                cancellation_token=cancellation_token,
            )
        except ScreenCaptureError as exc:
            err_msg = str(exc)
            if "Device or resource busy" in err_msg or "EBUSY" in err_msg:
                raise CameraDeviceBusyError(
                    f"Camera device '{device_path}' is busy: {err_msg}"
                ) from exc
            if isinstance(exc, (CaptureTimeoutError, CapturePayloadLimitExceededError)):
                raise
            raise WebcamCaptureError(
                f"ffmpeg camera capture failed: {err_msg}"
            ) from exc


class MockWebcamBackend(WebcamCaptureBackend):
    """Mock webcam backend for deterministic unit tests."""

    def __init__(
        self,
        sample_bytes: Optional[bytes] = None,
        name: str = "mock_webcam",
        delay: float = 0.0,
        exception_to_raise: Optional[Exception] = None,
    ) -> None:
        self._sample_bytes = sample_bytes
        self._name = name
        self._delay = delay
        self._exception_to_raise = exception_to_raise
        self.call_count = 0
        self.last_device_path: Optional[Path] = None

    @property
    def name(self) -> str:
        return self._name

    def capture(
        self,
        device_path: Path,
        timeout: float = 5.0,
        max_raw_bytes: int = MAX_RAW_INPUT_BYTES,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> bytes:
        self.call_count += 1
        self.last_device_path = device_path
        if self._delay > 0:
            deadline = time.monotonic() + self._delay
            while time.monotonic() < deadline:
                if cancellation_token and cancellation_token.is_cancelled:
                    raise InterruptionError(
                        cancellation_token.reason or "Cancelled during mock delay"
                    )
                time.sleep(min(0.01, max(0.001, deadline - time.monotonic())))
        if cancellation_token and cancellation_token.is_cancelled:
            raise InterruptionError(cancellation_token.reason or "Cancelled by user")
        if self._exception_to_raise:
            raise self._exception_to_raise
        if self._sample_bytes is None:
            from PIL import Image

            buf = io.BytesIO()
            Image.new("RGB", (10, 10), (255, 128, 0)).save(buf, format="PNG")
            return buf.getvalue()
        if len(self._sample_bytes) > max_raw_bytes:
            raise CapturePayloadLimitExceededError(
                f"Mock output exceeded raw byte limit of {max_raw_bytes} bytes"
            )
        return self._sample_bytes


# -----------------------------------------------------------------------------
# Service
# -----------------------------------------------------------------------------


class WebcamCaptureService:
    """Service for authorized, on-demand camera frame capture.

    Security & Safety Invariants:
    - Hardware Protection Boundary: The hardware device node is NEVER accessed,
      inspected, opened, or probed before affirmative user authorization succeeds.
    - Device Path Validation: Device path is verified to reside strictly in /dev/
      without traversal, and confirmed to be a character device before opening.
    - Single-frame on-demand only: Strictly captures 1 frame via -frames:v 1.
      No continuous video streaming, background recording, or passive listening.
    - Mandatory Authorization: Evaluates ActionType.CAMERA_CAPTURE and requires an
      authenticated HumanInteractiveToken through PermissionManager.
    - Ephemeral storage and bounded processing: Writes through safe_temp_image with
      0o600 permissions, processes with ImageProcessor, and cleans up reliably.
    - Redacted logging: Raw image data is never logged.
    """

    DEFAULT_DEVICE = "/dev/video0"

    def __init__(
        self,
        file_interface: Optional[SafeImageFileInterface] = None,
        permission_manager: Optional[PermissionManager] = None,
        processor: Optional[ImageProcessor] = None,
        backend: Optional[WebcamCaptureBackend] = None,
    ) -> None:
        self.permission_manager = permission_manager or PermissionManager()
        self.file_interface = file_interface or SafeImageFileInterface(
            permission_manager=self.permission_manager
        )
        self.processor = processor or ImageProcessor()
        self.backend: WebcamCaptureBackend = backend or FFmpegWebcamBackend()

    def capture(
        self,
        confirm_callback: Optional[Callable[..., Any]] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
        cancellation_token: Optional[CancellationToken] = None,
        device_path: str = DEFAULT_DEVICE,
        preferred_format: str = "JPEG",
        timeout: float = 5.0,
    ) -> CaptureResult:
        """Capture a single camera frame on-demand with strict authorization."""
        if cancellation_token and cancellation_token.is_cancelled:
            raise InterruptionError(
                cancellation_token.reason or "Capture cancelled by user"
            )

        # 1. HARDWARE PROTECTION BOUNDARY:
        # Evaluate and authorize BEFORE touching or validating the hardware device node!
        decision = self.permission_manager.evaluate(
            ActionType.CAMERA_CAPTURE,
            device_path,
            details={"device": device_path},
        )
        authorized = self.permission_manager.authorize(
            decision,
            confirm_callback=confirm_callback,
            interactive_token=interactive_token,
        )
        if not authorized:
            raise WebcamPermissionError(
                f"Camera capture authorization denied for device '{device_path}'. "
                f"An authenticated HumanInteractiveToken is strictly required."
            )

        # 2. Check cancellation after interactive confirmation prompt
        if cancellation_token and cancellation_token.is_cancelled:
            raise InterruptionError(
                cancellation_token.reason or "Capture cancelled by user"
            )

        # 3. Validate device node ONLY AFTER authorization has succeeded
        validated_device = validate_camera_device(device_path)

        # 4. Capture single frame via backend
        raw_bytes = self.backend.capture(
            device_path=validated_device,
            timeout=timeout,
            max_raw_bytes=MAX_RAW_INPUT_BYTES,
            cancellation_token=cancellation_token,
        )

        # 5. Process through safe ephemeral file
        with self.file_interface.safe_temp_image(raw_bytes, suffix=".png") as temp_file:
            processed = self.processor.process(
                temp_file, preferred_format=preferred_format
            )

        captured_at = datetime.now(timezone.utc).isoformat()
        result = CaptureResult(
            image=processed,
            target=str(validated_device),
            captured_at=captured_at,
            source_backend=self.backend.name,
        )
        logger.info(
            "Camera capture successfully acquired from '%s': %s",
            validated_device,
            sanitize_image_log(processed),
        )
        return result


__all__ = [
    "CameraDeviceBusyError",
    "CameraDeviceNotFoundError",
    "FFmpegWebcamBackend",
    "InvalidCameraDeviceError",
    "MockWebcamBackend",
    "WebcamCaptureBackend",
    "WebcamCaptureError",
    "WebcamCapturePermissionError",
    "WebcamCaptureService",
    "WebcamPermissionError",
    "validate_camera_device",
]
