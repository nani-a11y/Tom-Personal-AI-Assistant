"""Unit tests for Stage 9.3 ScreenCaptureService and subprocess management."""

from __future__ import annotations

import io
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch

from PIL import Image

from openjarvis.automation.permissions import (
    ActionTier,
    ActionType,
    HumanInteractiveToken,
    InteractiveConfirmationSource,
    PermissionManager,
)
from openjarvis.speech.interruption import CancellationToken, InterruptionError
from openjarvis.vision.file_interface import SafeImageFileInterface
from openjarvis.vision.processor import (
    ImageProcessor,
    ProcessedImage,
    MAX_RAW_INPUT_BYTES,
)
from openjarvis.vision.screen_capture import (
    CapturePayloadLimitExceededError,
    CaptureResult,
    CaptureTimeoutError,
    DisplayBackendUnavailableError,
    ImportScreenCaptureBackend,
    MockScreenCaptureBackend,
    PILScreenCaptureBackend,
    ScreenCaptureError,
    ScreenCapturePermissionError,
    ScreenCaptureService,
    _terminate_process_group,
    safe_capture_subprocess,
)
from tests.test_token_helper import (
    create_test_confirmation_callback,
    create_test_token,
)


def _generate_valid_png_bytes(width: int = 16, height: int = 16, color: tuple = (0, 100, 200)) -> bytes:
    """Generate minimal valid PNG bytes for testing."""
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color)
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestScreenCaptureSubprocessHardening(unittest.TestCase):
    """Rigorous tests for subprocess management, byte accounting, and process termination."""

    def test_byte_limit_accounting_not_chunk_count(self) -> None:
        """Correction 1: Byte limit must be enforced against accumulated bytes, not chunk count.

        A subprocess writing 5 chunks of 30 bytes (total 150 bytes) with a 100-byte limit
        must trigger CapturePayloadLimitExceededError. If chunk count was checked (5 < 100),
        it would fail to raise.
        """
        # Script writes 5 chunks of 30 'A's separated by small flushes
        cmd = [
            sys.executable,
            "-c",
            "import sys, time; "
            "data = b'A' * 30; "
            "[sys.stdout.buffer.write(data) or sys.stdout.buffer.flush() or time.sleep(0.01) for _ in range(5)]",
        ]
        with self.assertRaises(CapturePayloadLimitExceededError):
            safe_capture_subprocess(cmd=cmd, timeout=3.0, max_raw_bytes=100)

    def test_single_chunk_exceeding_byte_limit(self) -> None:
        """Single large chunk exceeding limit triggers CapturePayloadLimitExceededError immediately."""
        cmd = [
            sys.executable,
            "-c",
            "import sys; sys.stdout.buffer.write(b'B' * 500); sys.stdout.buffer.flush()",
        ]
        with self.assertRaises(CapturePayloadLimitExceededError):
            safe_capture_subprocess(cmd=cmd, timeout=3.0, max_raw_bytes=100)

    def test_process_group_kills_surviving_child(self) -> None:
        """Correction 2: Descendants surviving parent exit must be terminated via group SIGKILL.

        Parent script creates a child process in background, then parent exits or traps SIGTERM.
        _terminate_process_group must verify group members with killpg(pgid, 0) and escalate to SIGKILL.
        """
        # Create a temp file to communicate child PID
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            pid_file = tf.name

        try:
            # Script writes background child PID to pid_file, background child sleeps 30s
            script = (
                f"import os, sys, time, subprocess; "
                f"child = subprocess.Popen(['{sys.executable}', '-c', 'import time; time.sleep(30)']); "
                f"open('{pid_file}', 'w').write(str(child.pid)); "
                f"child.wait()"
            )
            proc = subprocess.Popen(
                [sys.executable, "-c", script],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            pgid = proc.pid

            # Wait until child PID is written
            child_pid = None
            for _ in range(50):
                if os.path.exists(pid_file) and os.path.getsize(pid_file) > 0:
                    with open(pid_file) as f:
                        content = f.read().strip()
                    if content.isdigit():
                        child_pid = int(content)
                        break
                time.sleep(0.05)

            self.assertIsNotNone(child_pid, "Failed to obtain background child PID")

            # Verify child is alive initially
            os.kill(child_pid, 0)  # Should not raise

            # Terminate parent's process group
            _terminate_process_group(pgid, proc, grace_period_sec=0.1)

            # Verify child process in the group is dead
            with self.assertRaises(ProcessLookupError):
                os.kill(child_pid, 0)

        finally:
            if os.path.exists(pid_file):
                try:
                    os.unlink(pid_file)
                except OSError:
                    pass

    def test_large_stderr_does_not_deadlock(self) -> None:
        """Correction 3: Large stderr (> 64 KB pipe buffer) must be continuously drained without deadlocking."""
        # 128 KB of stderr output
        large_size = 128 * 1024
        cmd = [
            sys.executable,
            "-c",
            f"import sys; "
            f"sys.stderr.buffer.write(b'E' * {large_size}); "
            f"sys.stderr.buffer.flush(); "
            f"sys.stdout.buffer.write(b'SUCCESS'); "
            f"sys.stdout.buffer.flush()",
        ]
        start_time = time.monotonic()
        out = safe_capture_subprocess(cmd=cmd, timeout=5.0)
        elapsed = time.monotonic() - start_time
        self.assertEqual(out, b"SUCCESS")
        self.assertLess(elapsed, 4.0, "Subprocess took unexpectedly long; may have blocked on stderr pipe")

    def test_normal_process_completion_does_not_kill_unrelated_processes(self) -> None:
        """Correction 4: Clean subprocess exit completes properly without touching other processes."""
        cmd = [sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'NORMAL_OUTPUT')"]
        out = safe_capture_subprocess(cmd=cmd, timeout=3.0)
        self.assertEqual(out, b"NORMAL_OUTPUT")

    def test_subprocess_timeout_triggers_termination(self) -> None:
        """Subprocess exceeding timeout raises CaptureTimeoutError."""
        cmd = [sys.executable, "-c", "import time; time.sleep(10)"]
        with self.assertRaises(CaptureTimeoutError):
            safe_capture_subprocess(cmd=cmd, timeout=0.2)

    def test_active_cancellation_during_subprocess(self) -> None:
        """Cancellation token active during subprocess terminates process group and raises InterruptionError."""
        token = CancellationToken()

        def _cancel_soon():
            time.sleep(0.05)
            token.cancel("User aborted capture")

        import threading
        t = threading.Thread(target=_cancel_soon)
        t.start()

        cmd = [sys.executable, "-c", "import time; time.sleep(5)"]
        try:
            with self.assertRaises(InterruptionError):
                safe_capture_subprocess(cmd=cmd, timeout=5.0, cancellation_token=token)
        finally:
            t.join()


class TestScreenCaptureAuthorization(unittest.TestCase):
    """Test suite verifying strict authorization boundary enforcement for ScreenCaptureService."""

    def setUp(self) -> None:
        self.perm_mgr = PermissionManager()
        self.file_interface = SafeImageFileInterface(permission_manager=self.perm_mgr)
        self.processor = ImageProcessor()
        self.sample_png = _generate_valid_png_bytes()
        self.mock_backend = MockScreenCaptureBackend(sample_bytes=self.sample_png)
        self.service = ScreenCaptureService(
            file_interface=self.file_interface,
            permission_manager=self.perm_mgr,
            processor=self.processor,
            backend=self.mock_backend,
        )

    def test_capture_rejected_without_token_or_callback(self) -> None:
        """Calling capture() with no token and no callback must raise ScreenCapturePermissionError."""
        with self.assertRaises(ScreenCapturePermissionError):
            self.service.capture(target="primary_screen")

    def test_capture_rejected_with_arbitrary_boolean_callback(self) -> None:
        """Arbitrary boolean-returning callbacks must be strictly rejected."""
        with self.assertRaises(ScreenCapturePermissionError):
            self.service.capture(
                confirm_callback=lambda prompt, action_id=None: True,
                target="primary_screen",
            )

    def test_capture_rejected_with_mismatched_action_type_token(self) -> None:
        """Token minted for CAMERA_CAPTURE cannot authorize SCREEN_CAPTURE."""
        # Pre-mint a token for CAMERA_CAPTURE
        token = create_test_token(
            self.perm_mgr,
            action_id="act_wrong_type",
            action_type=ActionType.CAMERA_CAPTURE,
            target="primary_screen",
        )
        with self.assertRaises(ScreenCapturePermissionError):
            self.service.capture(interactive_token=token, target="primary_screen")

    def test_capture_rejected_with_mismatched_target_token(self) -> None:
        """Token minted for 'secondary_display' cannot authorize 'primary_screen'."""
        token = create_test_token(
            self.perm_mgr,
            action_id="act_wrong_target",
            action_type=ActionType.SCREEN_CAPTURE,
            target="secondary_display",
        )
        with self.assertRaises(ScreenCapturePermissionError):
            self.service.capture(interactive_token=token, target="primary_screen")

    def test_capture_rejected_on_replayed_token(self) -> None:
        """Single-use token cannot be re-used to capture a second screen frame."""
        issued_tokens = []

        def _recording_cb(prompt: str, action_id: Optional[str] = None) -> HumanInteractiveToken:
            tok = create_test_token(
                self.perm_mgr,
                action_id=action_id or "",
                action_type=ActionType.SCREEN_CAPTURE,
                target="primary_screen",
            )
            issued_tokens.append(tok)
            return tok

        # First capture succeeds
        res1 = self.service.capture(confirm_callback=_recording_cb, target="primary_screen")
        self.assertIsInstance(res1, CaptureResult)
        self.assertEqual(len(issued_tokens), 1)
        used_token = issued_tokens[0]

        # Replaying the exact same consumed token must fail
        with self.assertRaises(ScreenCapturePermissionError):
            self.service.capture(interactive_token=used_token, target="primary_screen")

    def test_capture_authorized_with_cli_token(self) -> None:
        """Capture succeeds with a valid CLI interactive confirmation callback."""
        cb = create_test_confirmation_callback(
            self.perm_mgr,
            action_type=ActionType.SCREEN_CAPTURE,
            target="primary_screen",
            source=InteractiveConfirmationSource.CLI_INTERACTIVE,
        )
        res = self.service.capture(confirm_callback=cb, target="primary_screen")
        self.assertIsInstance(res, CaptureResult)
        self.assertEqual(res.target, "primary_screen")
        self.assertEqual(res.source_backend, "mock_screen")
        self.assertEqual(self.mock_backend.call_count, 1)

    def test_capture_authorized_with_voice_token(self) -> None:
        """Capture succeeds with a valid Voice interactive confirmation callback."""
        cb = create_test_confirmation_callback(
            self.perm_mgr,
            action_type=ActionType.SCREEN_CAPTURE,
            target="primary_screen",
            source=InteractiveConfirmationSource.VOICE_INTERACTIVE,
        )
        res = self.service.capture(confirm_callback=cb, target="primary_screen")
        self.assertIsInstance(res, CaptureResult)
        self.assertGreater(res.image.size_bytes, 0)


class TestScreenCaptureResultSafety(unittest.TestCase):
    """Test suite verifying CaptureResult data protection, redaction, and backend operations."""

    def setUp(self) -> None:
        self.perm_mgr = PermissionManager()
        self.file_interface = SafeImageFileInterface(permission_manager=self.perm_mgr)
        self.processor = ImageProcessor()
        self.sample_png = _generate_valid_png_bytes(width=32, height=32)
        self.mock_backend = MockScreenCaptureBackend(sample_bytes=self.sample_png)
        self.service = ScreenCaptureService(
            file_interface=self.file_interface,
            permission_manager=self.perm_mgr,
            processor=self.processor,
            backend=self.mock_backend,
        )
        self.cb = create_test_confirmation_callback(
            self.perm_mgr,
            action_type=ActionType.SCREEN_CAPTURE,
            target="primary_screen",
        )

    def test_capture_result_fields_and_metadata(self) -> None:
        """Verify CaptureResult properties and image processing normalization."""
        res = self.service.capture(confirm_callback=self.cb, target="primary_screen", preferred_format="JPEG")
        self.assertIsInstance(res.image, ProcessedImage)
        self.assertEqual(res.image.format, "JPEG")
        self.assertEqual(res.target, "primary_screen")
        self.assertTrue(res.captured_at)

    def test_capture_result_repr_and_str_redaction(self) -> None:
        """Verify CaptureResult.__repr__ and __str__ explicitly redact image payloads."""
        res = self.service.capture(confirm_callback=self.cb, target="primary_screen")
        r_str = repr(res)
        s_str = str(res)

        # Must describe metadata
        self.assertIn("target='primary_screen'", r_str)
        self.assertIn("backend='mock_screen'", r_str)
        self.assertIn("dimensions=(32, 32)", r_str)

        # Must never expose base64 data or raw pixels
        self.assertNotIn(res.image.base64_data, r_str)
        self.assertNotIn(res.image.base64_data, s_str)

    def test_display_backend_unavailable_handling(self) -> None:
        """When no backend is configured or display is missing, DisplayBackendUnavailableError is raised."""
        service_no_backend = ScreenCaptureService(
            file_interface=self.file_interface,
            permission_manager=self.perm_mgr,
            processor=self.processor,
            backend=None,
        )
        # Set backend to None explicitly
        service_no_backend.backend = None
        with self.assertRaises(DisplayBackendUnavailableError):
            service_no_backend.capture(confirm_callback=self.cb)

    def test_pre_execution_cancellation(self) -> None:
        """A pre-cancelled CancellationToken raises InterruptionError before authorization."""
        token = CancellationToken()
        token.cancel("User canceled before capture")
        with self.assertRaises(InterruptionError):
            self.service.capture(confirm_callback=self.cb, cancellation_token=token)


if __name__ == "__main__":
    unittest.main()
