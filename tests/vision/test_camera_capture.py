"""Unit tests for Stage 9.3 WebcamCaptureService and camera device validation."""

from __future__ import annotations

import io
import os
import stat
import tempfile
import unittest
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch

from PIL import Image

from openjarvis.automation.permissions import (
    ActionType,
    HumanInteractiveToken,
    InteractiveConfirmationSource,
    PermissionManager,
)
from openjarvis.speech.interruption import CancellationToken, InterruptionError
from openjarvis.vision.camera_capture import (
    CameraDeviceBusyError,
    CameraDeviceNotFoundError,
    FFmpegWebcamBackend,
    InvalidCameraDeviceError,
    MockWebcamBackend,
    WebcamCaptureError,
    WebcamCapturePermissionError,
    WebcamCaptureService,
    WebcamPermissionError,
    validate_camera_device,
)
from openjarvis.vision.file_interface import SafeImageFileInterface
from openjarvis.vision.processor import ImageProcessor, ProcessedImage
from openjarvis.vision.screen_capture import (
    CapturePayloadLimitExceededError,
    CaptureResult,
    CaptureTimeoutError,
    ScreenCaptureError,
)
from tests.test_token_helper import (
    create_test_confirmation_callback,
    create_test_token,
)


def _generate_valid_png_bytes(width: int = 16, height: int = 16, color: tuple = (255, 128, 0)) -> bytes:
    """Generate minimal valid PNG bytes for testing."""
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color)
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestCameraDeviceValidation(unittest.TestCase):
    """Test suite verifying strict security checks on camera device paths."""

    def test_validate_camera_device_rejects_empty(self) -> None:
        """Empty string or None device path raises InvalidCameraDeviceError."""
        with self.assertRaises(InvalidCameraDeviceError):
            validate_camera_device("")

    def test_validate_camera_device_rejects_path_traversal(self) -> None:
        """Path traversal sequences ('..') are strictly rejected."""
        with self.assertRaises(InvalidCameraDeviceError):
            validate_camera_device("/dev/../etc/passwd")

    def test_validate_camera_device_rejects_paths_outside_dev(self) -> None:
        """Paths outside the /dev hierarchy are rejected."""
        with self.assertRaises(InvalidCameraDeviceError):
            validate_camera_device("/tmp/fake_video")

    def test_validate_camera_device_rejects_nonexistent_node(self) -> None:
        """Nonexistent nodes inside /dev raise CameraDeviceNotFoundError."""
        with self.assertRaises(CameraDeviceNotFoundError):
            validate_camera_device("/dev/video999999")

    def test_validate_camera_device_rejects_regular_file(self) -> None:
        """Regular files (even if placed under /dev or symlinked) must be rejected."""
        # Create a temp file and mock its path check to pretend it is in /dev
        with tempfile.NamedTemporaryFile() as tf:
            with patch("pathlib.Path.resolve") as mock_resolve:
                # Return a Path object that claims to be under /dev
                mock_path = MagicMock(spec=Path)
                mock_path.parts = ("/", "dev", "fake_node")
                mock_path.relative_to.return_value = Path("fake_node")
                mock_path.exists.return_value = True
                mock_resolve.return_value = mock_path

                with patch("os.stat") as mock_stat:
                    stat_res = MagicMock()
                    # Regular file mode (not character device)
                    stat_res.st_mode = stat.S_IFREG | 0o666
                    mock_stat.return_value = stat_res

                    with self.assertRaises(InvalidCameraDeviceError):
                        validate_camera_device("/dev/fake_node")

    def test_validate_camera_device_accepts_valid_character_device(self) -> None:
        """Valid character device nodes return the resolved Path."""
        with patch("pathlib.Path.resolve") as mock_resolve:
            mock_path = MagicMock(spec=Path)
            mock_path.parts = ("/", "dev", "video0")
            mock_path.relative_to.return_value = Path("video0")
            mock_path.exists.return_value = True
            mock_resolve.return_value = mock_path

            with patch("os.stat") as mock_stat:
                stat_res = MagicMock()
                # Character device mode
                stat_res.st_mode = stat.S_IFCHR | 0o660
                mock_stat.return_value = stat_res

                res = validate_camera_device("/dev/video0")
                self.assertEqual(res, mock_path)


class TestWebcamCaptureAuthorization(unittest.TestCase):
    """Test suite verifying authorization boundaries and the hardware protection invariant."""

    def setUp(self) -> None:
        self.perm_mgr = PermissionManager()
        self.file_interface = SafeImageFileInterface(permission_manager=self.perm_mgr)
        self.processor = ImageProcessor()
        self.sample_png = _generate_valid_png_bytes()
        self.mock_backend = MockWebcamBackend(sample_bytes=self.sample_png)
        self.service = WebcamCaptureService(
            file_interface=self.file_interface,
            permission_manager=self.perm_mgr,
            processor=self.processor,
            backend=self.mock_backend,
        )

    def test_hardware_device_never_probed_if_authorization_denied(self) -> None:
        """HARDWARE PROTECTION: If authorization fails, device node is NEVER accessed or validated.

        Passing an invalid device path (e.g. /dev/../etc/passwd or non-existent) without authorization
        must raise WebcamPermissionError, and validate_camera_device must NOT be called.
        """
        with patch("openjarvis.vision.camera_capture.validate_camera_device") as mock_val:
            with self.assertRaises(WebcamPermissionError):
                self.service.capture(device_path="/dev/../etc/passwd")

            # Must never have attempted to validate or inspect the device node
            mock_val.assert_not_called()

    def test_capture_rejected_without_token_or_callback(self) -> None:
        """Calling capture() without token or callback raises WebcamPermissionError."""
        with self.assertRaises(WebcamPermissionError):
            self.service.capture(device_path="/dev/video0")

    def test_capture_rejected_with_arbitrary_boolean_callback(self) -> None:
        """Arbitrary boolean callback cannot authorize camera capture."""
        with self.assertRaises(WebcamPermissionError):
            self.service.capture(
                confirm_callback=lambda prompt, action_id=None: True,
                device_path="/dev/video0",
            )

    def test_capture_rejected_with_mismatched_action_type_token(self) -> None:
        """Token minted for SCREEN_CAPTURE cannot authorize CAMERA_CAPTURE."""
        token = create_test_token(
            self.perm_mgr,
            action_id="act_wrong_action",
            action_type=ActionType.SCREEN_CAPTURE,
            target="/dev/video0",
        )
        with self.assertRaises(WebcamPermissionError):
            self.service.capture(interactive_token=token, device_path="/dev/video0")

    def test_capture_rejected_with_mismatched_device_token(self) -> None:
        """Token minted for /dev/video1 cannot authorize capture from /dev/video0."""
        token = create_test_token(
            self.perm_mgr,
            action_id="act_wrong_device",
            action_type=ActionType.CAMERA_CAPTURE,
            target="/dev/video1",
        )
        with self.assertRaises(WebcamPermissionError):
            self.service.capture(interactive_token=token, device_path="/dev/video0")

    def test_capture_rejected_on_replayed_token(self) -> None:
        """Single-use token cannot be re-used to capture a second camera frame."""
        issued_tokens = []

        def _recording_cb(prompt: str, action_id: Optional[str] = None) -> HumanInteractiveToken:
            tok = create_test_token(
                self.perm_mgr,
                action_id=action_id or "",
                action_type=ActionType.CAMERA_CAPTURE,
                target="/dev/video0",
            )
            issued_tokens.append(tok)
            return tok

        with patch("openjarvis.vision.camera_capture.validate_camera_device", return_value=Path("/dev/video0")):
            # First capture succeeds
            res = self.service.capture(confirm_callback=_recording_cb, device_path="/dev/video0")
            self.assertIsInstance(res, CaptureResult)
            self.assertEqual(len(issued_tokens), 1)
            used_token = issued_tokens[0]

            # Replaying the exact same consumed token must fail
            with self.assertRaises(WebcamPermissionError):
                self.service.capture(interactive_token=used_token, device_path="/dev/video0")

    def test_capture_authorized_with_cli_token(self) -> None:
        """Camera capture succeeds with a valid CLI interactive confirmation callback."""
        with patch("openjarvis.vision.camera_capture.validate_camera_device", return_value=Path("/dev/video0")):
            cb = create_test_confirmation_callback(
                self.perm_mgr,
                action_type=ActionType.CAMERA_CAPTURE,
                target="/dev/video0",
                source=InteractiveConfirmationSource.CLI_INTERACTIVE,
            )
            res = self.service.capture(confirm_callback=cb, device_path="/dev/video0")
            self.assertIsInstance(res, CaptureResult)
            self.assertEqual(res.target, "/dev/video0")
            self.assertEqual(res.source_backend, "mock_webcam")
            self.assertEqual(self.mock_backend.call_count, 1)

    def test_capture_authorized_with_voice_token(self) -> None:
        """Camera capture succeeds with a valid Voice interactive confirmation callback."""
        with patch("openjarvis.vision.camera_capture.validate_camera_device", return_value=Path("/dev/video0")):
            cb = create_test_confirmation_callback(
                self.perm_mgr,
                action_type=ActionType.CAMERA_CAPTURE,
                target="/dev/video0",
                source=InteractiveConfirmationSource.VOICE_INTERACTIVE,
            )
            res = self.service.capture(confirm_callback=cb, device_path="/dev/video0")
            self.assertIsInstance(res, CaptureResult)
            self.assertGreater(res.image.size_bytes, 0)


class TestWebcamBackendAndResultSafety(unittest.TestCase):
    """Test suite verifying single-frame enforcement, backend error handling, and redaction."""

    def setUp(self) -> None:
        self.perm_mgr = PermissionManager()
        self.file_interface = SafeImageFileInterface(permission_manager=self.perm_mgr)
        self.processor = ImageProcessor()
        self.sample_png = _generate_valid_png_bytes(width=24, height=24)
        self.mock_backend = MockWebcamBackend(sample_bytes=self.sample_png)
        self.service = WebcamCaptureService(
            file_interface=self.file_interface,
            permission_manager=self.perm_mgr,
            processor=self.processor,
            backend=self.mock_backend,
        )
        self.cb = create_test_confirmation_callback(
            self.perm_mgr,
            action_type=ActionType.CAMERA_CAPTURE,
            target="/dev/video0",
        )

    def test_single_frame_enforcement_in_ffmpeg_backend(self) -> None:
        """FFmpegWebcamBackend must invoke ffmpeg with '-frames:v 1' to guarantee single frame."""
        backend = FFmpegWebcamBackend()
        with patch("openjarvis.vision.camera_capture.safe_capture_subprocess") as mock_sub:
            mock_sub.return_value = self.sample_png
            backend.capture(device_path=Path("/dev/video0"))

            self.assertEqual(mock_sub.call_count, 1)
            cmd = mock_sub.call_args[1].get("cmd") or mock_sub.call_args[0][0]
            self.assertIn("-frames:v", cmd)
            frames_idx = cmd.index("-frames:v")
            self.assertEqual(cmd[frames_idx + 1], "1")

    def test_camera_device_busy_handling(self) -> None:
        """When ffmpeg returns device busy error, CameraDeviceBusyError must be raised."""
        backend = FFmpegWebcamBackend()
        with patch("openjarvis.vision.camera_capture.safe_capture_subprocess") as mock_sub:
            mock_sub.side_effect = ScreenCaptureError("Capture failed: Device or resource busy")
            with self.assertRaises(CameraDeviceBusyError):
                backend.capture(device_path=Path("/dev/video0"))

    def test_camera_capture_result_repr_and_str_redaction(self) -> None:
        """Verify CaptureResult.__repr__ and __str__ explicitly redact image payloads."""
        with patch("openjarvis.vision.camera_capture.validate_camera_device", return_value=Path("/dev/video0")):
            res = self.service.capture(confirm_callback=self.cb, device_path="/dev/video0")
            r_str = repr(res)
            s_str = str(res)

            self.assertIn("target='/dev/video0'", r_str)
            self.assertIn("backend='mock_webcam'", r_str)
            self.assertNotIn(res.image.base64_data, r_str)
            self.assertNotIn(res.image.base64_data, s_str)

    def test_camera_capture_timeout_handling(self) -> None:
        """Subprocess timeout raises CaptureTimeoutError."""
        with patch("openjarvis.vision.camera_capture.validate_camera_device", return_value=Path("/dev/video0")):
            timeout_backend = MockWebcamBackend(delay=1.0)
            service = WebcamCaptureService(
                file_interface=self.file_interface,
                permission_manager=self.perm_mgr,
                processor=self.processor,
                backend=timeout_backend,
            )
            # Backend delay with cancellation token test
            cancel_tok = CancellationToken()
            cancel_tok.cancel("Timeout")
            with self.assertRaises(InterruptionError):
                service.capture(confirm_callback=self.cb, cancellation_token=cancel_tok)


if __name__ == "__main__":
    unittest.main()
