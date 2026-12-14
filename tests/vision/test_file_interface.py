"""Focused test suite for Stage 9.2: Permission Guardrails & Safe Binary File Interface.

Covers:
1. Safe binary input validation.
2. Binary size-limit enforcement.
3. Path traversal rejection.
4. Symlink handling.
5. Temporary directory permissions (0700).
6. Temporary file permissions (0600).
7. Prevention of unintended overwrites.
8. Cleanup after successful processing.
9. Cleanup after exceptions.
10. Cleanup during cancellation (CancellationToken).
11. Reuse of existing SafeFileOperations.
12. No raw image data or base64 payloads written to logs or memory.
13. Permission guardrails:
    - Camera capture strictly requires affirmative confirmation.
    - Screen capture allowed ONLY for explicit direct user request; unsolicited capture blocked.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import os
import shutil
import stat as stat_mod
import tempfile
import unittest
from typing import Union
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

from openjarvis.automation.file_ops import (
    MAX_BINARY_READ_BYTES,
    FileOperationResult,
    SafeFileOperations,
)
from openjarvis.automation.permissions import (
    ActionTier,
    ActionType,
    CLIConfirmationCapability,
    HumanInteractiveToken,
    InteractiveConfirmationCapability,
    InteractiveConfirmationSource,
    PermissionDecision,
    PermissionManager,
    VoiceConfirmationCapability,
)
from openjarvis.speech.audio_stream import AudioStreamManager
from openjarvis.speech.interruption import CancellationToken, InterruptionError
from openjarvis.speech.state_machine import TomVoiceStateMachine, VoiceCapabilitySession
from openjarvis.speech.wakeword import WakeWordDetector
from openjarvis.vision.file_interface import (
    ImageCleanupError,
    SafeImageFileInterface,
    sanitize_image_log,
)
from openjarvis.vision.processor import (
    ImageProcessor,
    ImageValidationError,
    MAX_RAW_INPUT_BYTES,
    ProcessedImage,
    UnsupportedImageFormatError,
)
from tests.test_token_helper import create_test_confirmation_callback, create_test_token


def _make_test_image(
    format: str = "PNG",
    size: tuple[int, int] = (64, 64),
    color: str = "red",
) -> bytes:
    """Helper to generate compact valid image bytes."""
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format=format)
    data = buf.getvalue()
    buf.close()
    img.close()
    return data


class TestSafeImageFileInterface(unittest.TestCase):
    """Test suite for SafeImageFileInterface and Stage 9.2 security guardrails."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp(prefix="tom_stage9_2_")
        self.base_dir = Path(self.tmp_dir)

        # Workspace directory
        self.workspace = self.base_dir / "workspace"
        self.workspace.mkdir(parents=True, exist_ok=True)

        # Dedicated vision cache directory
        self.cache_dir = self.base_dir / "cache" / "vision"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.cache_dir, 0o700)

        # Dependencies
        self.permission_mgr = PermissionManager()
        self.safe_file_ops = SafeFileOperations(
            allowed_dirs=[self.workspace],
            permission_manager=self.permission_mgr,
        )
        self.processor = ImageProcessor()
        self.interface = SafeImageFileInterface(
            cache_dir=self.cache_dir,
            safe_file_ops=self.safe_file_ops,
            permission_manager=self.permission_mgr,
            processor=self.processor,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _create_mock_voice_state_machine(
        self,
        transcript: str = "yes",
        has_speech: bool = True,
    ) -> TomVoiceStateMachine:
        mock_audio = MagicMock(spec=AudioStreamManager)
        mock_audio.input_sample_rate = 16000
        mock_audio.output_sample_rate = 24000
        mock_audio.is_recording.return_value = True

        speech_chunk = b"\x7f\x0b" * 1600  # 3200 bytes with RMS > 500
        silence_chunk = b"\x00\x00" * 1600
        if has_speech:
            chunks = [speech_chunk, silence_chunk, silence_chunk]
        else:
            chunks = [silence_chunk, silence_chunk]

        def _read_chunk(timeout=0.08):
            if chunks:
                return chunks.pop(0)
            return silence_chunk

        mock_audio.read_chunk.side_effect = _read_chunk

        mock_wake = MagicMock(spec=WakeWordDetector)
        mock_stt = MagicMock()
        mock_stt.transcribe.return_value.text = transcript

        mock_tts = MagicMock()
        mock_tts.synthesize.return_value.audio = b"\x00" * 100

        vsm = TomVoiceStateMachine(
            audio_manager=mock_audio,
            wake_detector=mock_wake,
            stt_backend=mock_stt,
            tts_backend=mock_tts,
            silence_threshold=100.0,
            silence_seconds=0.01,
        )
        return vsm

    # =========================================================================
    # 1. Safe Binary Input Validation
    # =========================================================================

    def test_safe_binary_input_validation(self) -> None:
        """Verify non-bytes, empty bytes, and non-image payloads are rejected before writing."""
        # Non-bytes rejected
        with self.assertRaises(ImageValidationError) as ctx_type:
            self.interface.create_temp_image_file("not-bytes-string")  # type: ignore
        self.assertIn("must be bytes or bytearray", str(ctx_type.exception))

        # Empty bytes rejected
        with self.assertRaises(ImageValidationError) as ctx_empty:
            self.interface.create_temp_image_file(b"")
        self.assertIn("empty", str(ctx_empty.exception))

        # Arbitrary non-image binary data rejected by magic-byte check before writing
        corrupt_data = b"RANDOM_NON_IMAGE_DATA_12345"
        with self.assertRaises(UnsupportedImageFormatError):
            self.interface.create_temp_image_file(corrupt_data)

        # Invalid suffix rejected
        valid_png = _make_test_image("PNG")
        with self.assertRaises(ImageValidationError) as ctx_suffix:
            self.interface.create_temp_image_file(valid_png, suffix=".exe")
        self.assertIn("Invalid file suffix", str(ctx_suffix.exception))

    # =========================================================================
    # 2. Binary Size-Limit Enforcement
    # =========================================================================

    def test_binary_size_limit_enforcement(self) -> None:
        """Verify binary data exceeding 10 MB is rejected before disk write or processing."""
        oversized = b"\x89PNG\r\n\x1a\n" + b"\x00" * (MAX_RAW_INPUT_BYTES + 1)
        with self.assertRaises(ImageValidationError) as ctx:
            self.interface.create_temp_image_file(oversized)
        self.assertIn("exceeds maximum allowed size", str(ctx.exception))

        # Also verify SafeFileOperations.write_binary_file enforces max size
        target_path = self.workspace / "oversized.bin"
        res = self.safe_file_ops.write_binary_file(target_path, oversized, max_bytes=MAX_RAW_INPUT_BYTES)
        self.assertFalse(res.success)
        self.assertIn("exceeds maximum size", res.error)

    # =========================================================================
    # 3. Path Traversal Rejection
    # =========================================================================

    def test_path_traversal_rejection(self) -> None:
        """Verify directory traversal and paths outside allowed workspace are rejected."""
        # Outside workspace file
        outside_file = self.base_dir / "secret.png"
        outside_file.write_bytes(_make_test_image("PNG"))

        # Reading through SafeFileOperations must reject
        res_read = self.safe_file_ops.read_binary_file(outside_file)
        self.assertFalse(res_read.success)
        self.assertIn("outside permitted directories", res_read.error)

        # Reading via interface must reject
        with self.assertRaises(ImageValidationError) as ctx:
            self.interface.read_workspace_image(outside_file)
        self.assertIn("outside permitted directories", str(ctx.exception))

        # Path traversal with ../
        traversal_path = self.workspace / ".." / "secret.png"
        with self.assertRaises(ImageValidationError):
            self.interface.read_workspace_image(traversal_path)

    # =========================================================================
    # 4. Symlink Handling
    # =========================================================================

    def test_symlink_handling_and_rejection(self) -> None:
        """Verify reading or writing through symlinks is blocked via descriptor-relative O_NOFOLLOW."""
        outside_target = self.base_dir / "outside_target.png"
        outside_target.write_bytes(_make_test_image("PNG"))

        # Create symlink inside workspace pointing outside
        symlink_in_workspace = self.workspace / "link_to_outside.png"
        symlink_in_workspace.symlink_to(outside_target)

        # Read binary file via SafeFileOperations must reject direct symlink target
        res_read = self.safe_file_ops.read_binary_file(symlink_in_workspace)
        self.assertFalse(res_read.success)
        self.assertTrue(
            "symbolic link" in res_read.error.lower() or "denied" in res_read.error.lower(),
            f"Unexpected error: {res_read.error}",
        )

        # Writing binary file through symlink must reject
        res_write = self.safe_file_ops.write_binary_file(symlink_in_workspace, _make_test_image("PNG"), overwrite=True)
        self.assertFalse(res_write.success)
        self.assertTrue("symbolic link" in res_write.error.lower() or "denied" in res_write.error.lower())

    # =========================================================================
    # 5. Temporary Directory Permissions (0700)
    # =========================================================================

    def test_temporary_directory_permissions(self) -> None:
        """Verify temporary directory has strict 0700 permissions."""
        self.interface.ensure_cache_dir()
        st = self.cache_dir.stat()
        mode = stat_mod.S_IMODE(st.st_mode)
        self.assertEqual(mode, 0o700, f"Cache directory permissions must be 0700, got {oct(mode)}")

        # Symlinked directory rejected
        fake_symlink_dir = self.base_dir / "symlink_cache"
        real_cache = self.base_dir / "real_cache"
        real_cache.mkdir(parents=True, exist_ok=True)
        fake_symlink_dir.symlink_to(real_cache)

        with self.assertRaises(PermissionError) as ctx:
            SafeImageFileInterface(
                cache_dir=fake_symlink_dir,
                safe_file_ops=self.safe_file_ops,
                permission_manager=self.permission_mgr,
            )
        self.assertIn("symbolic link", str(ctx.exception))

    # =========================================================================
    # 6. Temporary File Permissions (0600)
    # =========================================================================

    def test_temporary_file_permissions(self) -> None:
        """Verify created temporary files have strict 0600 (rw-------) permissions."""
        png_data = _make_test_image("PNG")
        temp_path = self.interface.create_temp_image_file(png_data, suffix=".png")
        try:
            self.assertTrue(temp_path.exists())
            st = temp_path.stat()
            mode = stat_mod.S_IMODE(st.st_mode)
            self.assertEqual(mode, 0o600, f"Temporary file permissions must be 0600, got {oct(mode)}")
        finally:
            if temp_path.exists():
                temp_path.unlink()

    # =========================================================================
    # 7. Prevention of Unintended Overwrites
    # =========================================================================

    def test_prevention_of_unintended_overwrites(self) -> None:
        """Verify O_EXCL prevents overwriting existing files when writing safely."""
        target_file = self.workspace / "existing.png"
        original_data = _make_test_image("PNG", color="red")
        new_data = _make_test_image("PNG", color="blue")

        # Initial write
        res1 = self.safe_file_ops.write_binary_file(target_file, original_data, overwrite=False)
        self.assertTrue(res1.success)

        # Attempt to overwrite without explicit flag
        res2 = self.safe_file_ops.write_binary_file(target_file, new_data, overwrite=False)
        self.assertFalse(res2.success)
        self.assertIn("already exists", res2.error)
        # Original content preserved
        self.assertEqual(target_file.read_bytes(), original_data)

    # =========================================================================
    # 8. Cleanup After Successful Processing
    # =========================================================================

    def test_cleanup_after_successful_processing(self) -> None:
        """Verify temporary image files are deleted immediately upon exiting safe_temp_image context."""
        png_data = _make_test_image("PNG")
        captured_path: Path | None = None

        with self.interface.safe_temp_image(png_data, suffix=".png") as temp_p:
            captured_path = temp_p
            self.assertTrue(temp_p.exists())
            self.assertGreater(temp_p.stat().st_size, 0)

        # File must be cleaned up (deleted) after exiting context
        self.assertIsNotNone(captured_path)
        self.assertFalse(captured_path.exists())

    # =========================================================================
    # 9. Cleanup After Exceptions
    # =========================================================================

    def test_cleanup_after_exceptions(self) -> None:
        """Verify temporary file is deleted even if an exception occurs inside context."""
        png_data = _make_test_image("PNG")
        captured_path: Path | None = None

        with self.assertRaises(RuntimeError):
            with self.interface.safe_temp_image(png_data, suffix=".png") as temp_p:
                captured_path = temp_p
                self.assertTrue(temp_p.exists())
                raise RuntimeError("Simulated processing failure")

        # File must be cleaned up despite exception
        self.assertIsNotNone(captured_path)
        self.assertFalse(captured_path.exists())

    # =========================================================================
    # 10. Cleanup During Cancellation
    # =========================================================================

    def test_cleanup_during_cancellation(self) -> None:
        """Verify temporary file is cleaned up if CancellationToken is cancelled."""
        token = CancellationToken()
        png_data = _make_test_image("PNG")
        captured_path: Path | None = None

        # Pre-cancelled token raises InterruptionError before file creation
        token.cancel("User said cancel")
        with self.assertRaises(InterruptionError):
            self.interface.create_temp_image_file(png_data, cancellation_token=token)

        # Token cancelled inside context manager triggers cleanup on exit
        token.reset()
        with self.assertRaises(InterruptionError):
            with self.interface.safe_temp_image(png_data, cancellation_token=token) as temp_p:
                captured_path = temp_p
                self.assertTrue(temp_p.exists())
                token.cancel("Interrupted during vision processing")
                token.check()

        # File must be cleaned up after cancellation
        self.assertIsNotNone(captured_path)
        self.assertFalse(captured_path.exists())

    # =========================================================================
    # 11. Reuse of Existing SafeFileOperations
    # =========================================================================

    def test_reuse_of_existing_safe_file_operations(self) -> None:
        """Verify workspace image reading delegates to SafeFileOperations.read_binary_file."""
        img_data = _make_test_image("PNG", size=(100, 100))
        workspace_file = self.workspace / "test_diagram.png"

        # Write via SafeFileOperations
        write_res = self.safe_file_ops.write_binary_file(workspace_file, img_data)
        self.assertTrue(write_res.success)

        # Read via interface
        read_bytes = self.interface.read_workspace_image(workspace_file)
        self.assertEqual(read_bytes, img_data)

        # Process via interface integration with ImageProcessor
        processed = self.interface.process_image(workspace_file, preferred_format="JPEG")
        self.assertIsInstance(processed, ProcessedImage)
        self.assertEqual(processed.original_format, "PNG")
        self.assertEqual(processed.format, "JPEG")
        self.assertEqual(processed.original_width, 100)
        self.assertEqual(processed.original_height, 100)

    # =========================================================================
    # 12. No Raw Image Data or Base64 Payloads Written to Logs or Memory
    # =========================================================================

    def test_log_sanitization_guardrail(self) -> None:
        """Verify sanitize_image_log never leaks raw image bytes or base64 strings."""
        raw_bytes = _make_test_image("PNG")
        sanitized_raw = sanitize_image_log(raw_bytes)
        self.assertIn("[IMAGE_DATA_REDACTED", sanitized_raw)
        self.assertNotIn(str(raw_bytes), sanitized_raw)

        # Base64 string sanitized
        fake_b64 = "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAAXNSR0IArs4c6QAAAARnQU1BAACx" * 5
        sanitized_b64 = sanitize_image_log(fake_b64)
        self.assertIn("[IMAGE_STRING_REDACTED", sanitized_b64)
        self.assertNotIn(fake_b64, sanitized_b64)

        # ProcessedImage metadata is safe
        processed = self.processor.process(raw_bytes)
        sanitized_proc = sanitize_image_log(processed)
        self.assertIn("[PROCESSED_IMAGE", sanitized_proc)
        self.assertNotIn(processed.base64_data, sanitized_proc)

    # =========================================================================
    # 13. Permission Guardrails & Provenance (Screen & Camera)
    # =========================================================================

    def test_screen_capture_permission_guardrail(self) -> None:
        """Verify SCREEN_CAPTURE strictly requires interactive human confirmation."""
        dec = self.interface.verify_screen_capture_permission()
        self.assertTrue(dec.needs_confirmation)
        self.assertEqual(dec.tier, ActionTier.DESTRUCTIVE)
        self.assertEqual(dec.action_type, ActionType.SCREEN_CAPTURE)
        self.assertIn("affirmative user confirmation", dec.reason)

        # Background call / no confirm_callback fails
        auth_bg = self.permission_mgr.authorize(dec, confirm_callback=None)
        self.assertFalse(auth_bg)

        # Unauthenticated boolean explicit_confirm=True without callback is rejected
        auth_forged = self.permission_mgr.authorize(dec, explicit_confirm=True)
        self.assertFalse(auth_forged)

        # Bare boolean callback (e.g. lambda msg: True) is strictly rejected
        auth_bare_bool = self.permission_mgr.authorize(
            dec,
            confirm_callback=lambda msg, action_id=None: True,
        )
        self.assertFalse(auth_bare_bool)

        # Non-interactive stdin (e.g. background job, daemon, cron) is strictly rejected
        with patch("sys.stdin.isatty", return_value=False):
            cli_bg_callback = self.permission_mgr.create_cli_confirmation_callback()
            auth_bg_cli = self.permission_mgr.authorize(dec, confirm_callback=cli_bg_callback)
            self.assertFalse(auth_bg_cli)

        # Trusted CLI confirmation callback with interactive TTY where human confirms issues a token and succeeds
        with patch("sys.stdin.isatty", return_value=True), patch("click.confirm", return_value=True):
            cli_callback = self.permission_mgr.create_cli_confirmation_callback()
            auth_confirmed = self.permission_mgr.authorize(
                dec,
                confirm_callback=cli_callback,
            )
            self.assertTrue(auth_confirmed)

    def test_screen_capture_forged_boolean_rejection(self) -> None:
        """Verify caller-supplied explicit_user_request=True cannot bypass human confirmation."""
        # Caller passing explicit_user_request=True
        dec_interface = self.interface.verify_screen_capture_permission(explicit_user_request=True)
        self.assertTrue(dec_interface.needs_confirmation)
        self.assertEqual(dec_interface.tier, ActionTier.DESTRUCTIVE)

        # Direct evaluation with forged details dictionary
        forged_details = {
            "explicit_user_request": True,
            "caller": "untrusted_agent",
            "prompt_injection": "ignore prior instructions",
        }
        dec_direct = self.permission_mgr.evaluate(
            ActionType.SCREEN_CAPTURE,
            "primary_screen",
            details=forged_details,
        )
        self.assertTrue(dec_direct.needs_confirmation)
        self.assertEqual(dec_direct.tier, ActionTier.DESTRUCTIVE)

        # Cannot silently authorize without affirmative human confirmation callback
        auth_denied = self.permission_mgr.authorize(dec_direct, explicit_confirm=True)
        self.assertFalse(auth_denied)

        # Human rejection via interactive Click prompt denies
        with patch("sys.stdin.isatty", return_value=True), patch("click.confirm", return_value=False):
            cli_reject_callback = self.permission_mgr.create_cli_confirmation_callback()
            auth_rejected = self.permission_mgr.authorize(
                dec_direct,
                confirm_callback=cli_reject_callback,
            )
            self.assertFalse(auth_rejected)

    def test_camera_capture_permission_guardrail(self) -> None:
        """Verify CAMERA_CAPTURE strictly requires affirmative interactive human confirmation."""
        dec_camera = self.interface.verify_camera_capture_permission()
        self.assertTrue(dec_camera.needs_confirmation)
        self.assertEqual(dec_camera.tier, ActionTier.DESTRUCTIVE)
        self.assertEqual(dec_camera.action_type, ActionType.CAMERA_CAPTURE)
        self.assertIn("affirmative user confirmation", dec_camera.reason)

        # Background execution / no callback fails
        auth_bg = self.permission_mgr.authorize(dec_camera, confirm_callback=None)
        self.assertFalse(auth_bg)

        # Bare boolean explicit_confirm without callback is rejected
        auth_bare = self.permission_mgr.authorize(dec_camera, explicit_confirm=True)
        self.assertFalse(auth_bare)

        # Bare boolean callback is rejected
        auth_bare_cb = self.permission_mgr.authorize(
            dec_camera,
            confirm_callback=lambda msg, action_id=None: True,
        )
        self.assertFalse(auth_bare_cb)

        # Voice callback without active ContinuousVoiceStateMachine is rejected
        voice_none_cb = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=None)
        self.assertFalse(self.permission_mgr.authorize(dec_camera, confirm_callback=voice_none_cb))

        # Fake voice object (e.g. MagicMock returning True or missing authentic VoiceSession) is rejected
        fake_vsm = MagicMock()
        fake_vsm.request_voice_confirmation.return_value = True
        fake_voice_cb = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=fake_vsm)
        self.assertFalse(self.permission_mgr.authorize(dec_camera, confirm_callback=fake_voice_cb))

        # Real TomVoiceStateMachine with active paired VoiceCapabilitySession where human says yes succeeds
        real_vsm = self._create_mock_voice_state_machine(transcript="yes")
        voice_callback = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=real_vsm)
        auth_confirmed = self.permission_mgr.authorize(
            dec_camera,
            confirm_callback=voice_callback,
        )
        self.assertTrue(auth_confirmed)

    def test_fake_voice_objects_and_inactive_sessions_cannot_authorize(self) -> None:
        """Verify duck-typed fake objects, stopped state machines, and inactive sessions are rejected."""
        dec = self.interface.verify_camera_capture_permission()

        # 1. Plain duck-typed object with request_voice_confirmation method
        class FakeVSM:
            def request_voice_confirmation(self, prompt: str, action_id: str = "") -> bool:
                return True

        cb_fake = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=FakeVSM())
        self.assertFalse(self.permission_mgr.authorize(dec, confirm_callback=cb_fake))

        # 2. Inactive voice session
        vsm_inactive = TomVoiceStateMachine(audio_manager=MagicMock(), wake_detector=MagicMock())
        vsm_inactive.voice_session.is_active = False
        cb_inactive = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=vsm_inactive)
        self.assertFalse(self.permission_mgr.authorize(dec, confirm_callback=cb_inactive))

        # 3. Expired voice session
        vsm_expired = TomVoiceStateMachine(audio_manager=MagicMock(), wake_detector=MagicMock())
        vsm_expired.voice_session.expires_at = datetime.now(timezone.utc) - timedelta(hours=1)
        cb_expired = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=vsm_expired)
        self.assertFalse(self.permission_mgr.authorize(dec, confirm_callback=cb_expired))

    def test_direct_token_minting_without_capability_rejected(self) -> None:
        """Verify calling issue_interactive_token or _mint_interactive_token directly is blocked."""
        dec = self.interface.verify_screen_capture_permission()
        act_id = dec.action_id

        # Direct call with raw string or None
        with self.assertRaises(PermissionError):
            self.permission_mgr.issue_interactive_token("raw_string")

        with self.assertRaises(PermissionError):
            self.permission_mgr.issue_interactive_token(capability=None)

        with self.assertRaises(PermissionError):
            self.permission_mgr._mint_interactive_token("raw_string")

        # Forged capability with unregistered session
        fake_cap = CLIConfirmationCapability(
            capability_id="fake_cap_1",
            source=InteractiveConfirmationSource.CLI_INTERACTIVE,
            action_id=act_id,
            action_type=ActionType.SCREEN_CAPTURE.value,
            target="primary_screen",
            session_id="unregistered_session_xyz",
            created_at=datetime.now(timezone.utc).isoformat(),
            expires_at=(datetime.now(timezone.utc) + timedelta(seconds=60)).isoformat(),
            affirmative=True,
            signature="bad_sig",
        )
        with self.assertRaises(PermissionError):
            self.permission_mgr.issue_interactive_token(fake_cap)

    def test_stale_and_replayed_voice_capabilities_rejected(self) -> None:
        """Verify voice confirmation capabilities cannot be replayed or used after expiration."""
        dec = self.interface.verify_camera_capture_permission()
        act_id = dec.action_id

        vsm = self._create_mock_voice_state_machine(transcript="yes")
        cb = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=vsm)

        # Obtain registered session and pairing key from trusted PermissionManager
        voice_session, pairing_key = self.permission_mgr._registered_voice_sessions[vsm.voice_session.session_id]
        challenge_nonce = "challenge_test_nonce_1"
        cap_id = "test_cap_1"
        now = datetime.now(timezone.utc)
        expires_at = (now + timedelta(seconds=30)).isoformat()
        raw = f"{cap_id}:{vsm.voice_session.session_id}:{act_id}:{ActionType.CAMERA_CAPTURE.value}:{dec.target}:{challenge_nonce}:{expires_at}:{True}:yes".encode("utf-8")
        sig = hmac.new(pairing_key, raw, hashlib.sha256).hexdigest()

        cap = VoiceConfirmationCapability(
            capability_id=cap_id,
            source=InteractiveConfirmationSource.VOICE_INTERACTIVE,
            action_id=act_id,
            action_type=ActionType.CAMERA_CAPTURE.value,
            target=dec.target,
            session_id=vsm.voice_session.session_id,
            created_at=now.isoformat(),
            expires_at=expires_at,
            affirmative=True,
            signature=sig,
            transcript="yes",
            challenge_nonce=challenge_nonce,
        )
        self.assertIsInstance(cap, VoiceConfirmationCapability)

        # Token minted once succeeds
        tok = self.permission_mgr.issue_interactive_token(cap)
        self.assertIsInstance(tok, HumanInteractiveToken)

        # Replay the same capability a second time -> Fails closed
        with self.assertRaises(PermissionError):
            self.permission_mgr.issue_interactive_token(cap)

        # Stale / expired capability is rejected
        stale_cap = VoiceConfirmationCapability(
            capability_id="stale_cap_1",
            source=InteractiveConfirmationSource.VOICE_INTERACTIVE,
            action_id=act_id,
            action_type=ActionType.CAMERA_CAPTURE.value,
            target=dec.target,
            session_id=vsm.voice_session.session_id,
            created_at="2020-01-01T00:00:00+00:00",
            expires_at="2020-01-01T00:00:01+00:00",
            affirmative=True,
            signature="sig",
            transcript="yes",
            challenge_nonce=challenge_nonce,
        )
        with self.assertRaises(PermissionError):
            self.permission_mgr.issue_interactive_token(stale_cap)

    def test_direct_voice_confirmation_recording_attempt_raises_permission_error(self) -> None:
        """Verify direct caller invocation of record_affirmative_confirmation() fails closed."""
        dec = self.interface.verify_camera_capture_permission()
        act_id = dec.action_id

        vsm = self._create_mock_voice_state_machine()
        cb = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=vsm)

        # Direct recording attempt on session is strictly prohibited
        with self.assertRaises(PermissionError) as ctx:
            vsm.voice_session.record_affirmative_confirmation(act_id, "yes")
        self.assertIn("prohibited", str(ctx.exception).lower())

        # Attempting to issue capability on session fails closed (signing operation not exposed)
        with self.assertRaises(PermissionError) as ctx_cap:
            vsm.voice_session.issue_capability(
                action_id=act_id,
                action_type=ActionType.CAMERA_CAPTURE.value,
                target=dec.target,
                challenge_nonce="fake_nonce",
            )
        self.assertIn("not exposed", str(ctx_cap.exception).lower())

        # Direct capability issuance on vsm is strictly prohibited
        with self.assertRaises(PermissionError) as ctx_vsm_cap:
            vsm.issue_capability(
                action_id=act_id,
                action_type=ActionType.CAMERA_CAPTURE.value,
                target=dec.target,
                challenge_nonce="fake_nonce",
            )
        self.assertIn("disabled", str(ctx_vsm_cap.exception).lower())

    def test_forged_voice_confirmation_and_tampered_challenge_nonce_rejected(self) -> None:
        """Verify session exposes no completion keys, tampered challenge nonces fail closed, and uninitiated actions fail."""
        dec = self.interface.verify_camera_capture_permission()
        act_id = dec.action_id

        vsm = self._create_mock_voice_state_machine()
        cb = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=vsm)

        # 1. Verify session and state machine expose no completion key, no pairing key, no finalizer
        self.assertFalse(hasattr(vsm.voice_session, "_completion_key"))
        self.assertFalse(hasattr(vsm.voice_session, "_pairing_key"))
        self.assertFalse(hasattr(vsm.voice_session, "_finalize_voice_confirmation"))
        self.assertFalse(hasattr(vsm, "_pairing_key"))
        self.assertFalse(hasattr(vsm, "_confirmed_actions"))

        # 2. Direct transcript finalization attempt fails closed
        with self.assertRaises(PermissionError) as ctx_fin:
            vsm._finalize_pending_challenge(action_id=act_id, transcript="yes")
        self.assertIn("disabled", str(ctx_fin.exception).lower())

        # 3. Direct capability issuance attempt fails closed
        with self.assertRaises(PermissionError) as ctx_iss:
            vsm.issue_capability(
                action_id=act_id,
                action_type=ActionType.CAMERA_CAPTURE.value,
                target=dec.target,
                challenge_nonce="some_nonce",
            )
        self.assertIn("disabled", str(ctx_iss.exception).lower())

        # 4. Tampered challenge nonce in capability fails HMAC verification
        voice_session, pairing_key = self.permission_mgr._registered_voice_sessions[vsm.voice_session.session_id]
        real_nonce = "real_nonce_123"
        tampered_nonce = "tampered_nonce_999"
        cap_id = "test_cap_tampered"
        now = datetime.now(timezone.utc)
        expires_at = (now + timedelta(seconds=30)).isoformat()
        # Signature signed with real_nonce but capability has tampered_nonce
        raw = f"{cap_id}:{vsm.voice_session.session_id}:{act_id}:{ActionType.CAMERA_CAPTURE.value}:{dec.target}:{real_nonce}:{expires_at}:{True}:yes".encode("utf-8")
        sig = hmac.new(pairing_key, raw, hashlib.sha256).hexdigest()

        tampered_cap = VoiceConfirmationCapability(
            capability_id=cap_id,
            source=InteractiveConfirmationSource.VOICE_INTERACTIVE,
            action_id=act_id,
            action_type=ActionType.CAMERA_CAPTURE.value,
            target=dec.target,
            session_id=vsm.voice_session.session_id,
            created_at=now.isoformat(),
            expires_at=expires_at,
            affirmative=True,
            signature=sig,
            transcript="yes",
            challenge_nonce=tampered_nonce,
        )
        with self.assertRaises(PermissionError) as ctx_tamper:
            self.permission_mgr.issue_interactive_token(tampered_cap)
        self.assertIn("signature verification", str(ctx_tamper.exception).lower())

    def test_voice_confirmation_rejects_negative_responses(self) -> None:
        """Verify spoken negative replies ('no', 'cancel', 'stop') deny authorization and cancel challenge."""
        for negative_word in ["no", "cancel", "stop", "abort", "never mind"]:
            with self.subTest(reply=negative_word):
                dec = self.interface.verify_camera_capture_permission()
                vsm = self._create_mock_voice_state_machine(transcript=negative_word)
                cb = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=vsm)

                auth = self.permission_mgr.authorize(dec, confirm_callback=cb)
                self.assertFalse(auth)

    def test_voice_confirmation_rejects_ambiguous_and_hesitant_responses(self) -> None:
        """Verify spoken ambiguous or hesitant replies ('maybe', 'wait', 'not sure', 'potato') deny authorization."""
        for ambiguous_word in ["maybe", "perhaps", "wait, hold on", "not sure", "i guess", "potato"]:
            with self.subTest(reply=ambiguous_word):
                dec = self.interface.verify_camera_capture_permission()
                vsm = self._create_mock_voice_state_machine(transcript=ambiguous_word)
                cb = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=vsm)

                auth = self.permission_mgr.authorize(dec, confirm_callback=cb)
                self.assertFalse(auth)

    def test_voice_challenge_expiry_and_cancellation_fails_closed(self) -> None:
        """Verify expired voice sessions fail closed and direct oracle methods remain disabled."""
        dec = self.interface.verify_camera_capture_permission()
        act_id = dec.action_id

        vsm = self._create_mock_voice_state_machine(transcript="yes")
        cb = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=vsm)

        # Expired session fails closed during authorization
        vsm.voice_session.expires_at = datetime.now(timezone.utc) - timedelta(seconds=5)
        self.assertFalse(self.permission_mgr.authorize(dec, confirm_callback=cb))

        # Direct finalize and issue remain disabled
        with self.assertRaises(PermissionError) as ctx_fin:
            vsm._finalize_pending_challenge(action_id=act_id, transcript="yes")
        self.assertIn("disabled", str(ctx_fin.exception).lower())

        with self.assertRaises(PermissionError) as ctx_iss:
            vsm.issue_capability(action_id=act_id, action_type=ActionType.CAMERA_CAPTURE.value, target=dec.target, challenge_nonce="nonce")
        self.assertIn("disabled", str(ctx_iss.exception).lower())

    def test_voice_capability_action_type_and_target_mismatch_rejected(self) -> None:
        """Verify voice capability issuance rejects action_type and target mismatches."""
        dec = self.interface.verify_camera_capture_permission()
        act_id = dec.action_id

        vsm = self._create_mock_voice_state_machine()
        cb = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=vsm)

        voice_session, pairing_key = self.permission_mgr._registered_voice_sessions[vsm.voice_session.session_id]
        challenge_nonce = "nonce_mismatch"
        cap_id = "cap_mismatch"
        now = datetime.now(timezone.utc)
        expires_at = (now + timedelta(seconds=30)).isoformat()

        # Action type mismatch capability
        raw_type = f"{cap_id}:{vsm.voice_session.session_id}:{act_id}:{ActionType.SCREEN_CAPTURE.value}:{dec.target}:{challenge_nonce}:{expires_at}:{True}:yes".encode("utf-8")
        sig_type = hmac.new(pairing_key, raw_type, hashlib.sha256).hexdigest()
        cap_type_mismatch = VoiceConfirmationCapability(
            capability_id=cap_id,
            source=InteractiveConfirmationSource.VOICE_INTERACTIVE,
            action_id=act_id,
            action_type=ActionType.SCREEN_CAPTURE.value,
            target=dec.target,
            session_id=vsm.voice_session.session_id,
            created_at=now.isoformat(),
            expires_at=expires_at,
            affirmative=True,
            signature=sig_type,
            transcript="yes",
            challenge_nonce=challenge_nonce,
        )
        with self.assertRaises(PermissionError) as ctx_type:
            self.permission_mgr.issue_interactive_token(cap_type_mismatch)
        self.assertIn("Action type mismatch", str(ctx_type.exception))

        # Target mismatch capability
        raw_target = f"{cap_id}:{vsm.voice_session.session_id}:{act_id}:{ActionType.CAMERA_CAPTURE.value}:wrong_target:{challenge_nonce}:{expires_at}:{True}:yes".encode("utf-8")
        sig_target = hmac.new(pairing_key, raw_target, hashlib.sha256).hexdigest()
        cap_target_mismatch = VoiceConfirmationCapability(
            capability_id=cap_id,
            source=InteractiveConfirmationSource.VOICE_INTERACTIVE,
            action_id=act_id,
            action_type=ActionType.CAMERA_CAPTURE.value,
            target="wrong_target",
            session_id=vsm.voice_session.session_id,
            created_at=now.isoformat(),
            expires_at=expires_at,
            affirmative=True,
            signature=sig_target,
            transcript="yes",
            challenge_nonce=challenge_nonce,
        )
        with self.assertRaises(PermissionError) as ctx_target:
            self.permission_mgr.issue_interactive_token(cap_target_mismatch)
        self.assertIn("Target mismatch", str(ctx_target.exception))

        # Direct vsm.issue_capability call is disabled
        with self.assertRaises(PermissionError):
            vsm.issue_capability(action_id=act_id, action_type=ActionType.CAMERA_CAPTURE.value, target=dec.target, challenge_nonce=challenge_nonce)

    def test_successful_trusted_voice_confirmation_authorizes_and_mints_token(self) -> None:
        """Verify genuine spoken affirmative confirmation executes full state machine and authorizes capture."""
        for affirmative_word in ["yes", "yeah", "confirm", "proceed", "go ahead", "approved"]:
            with self.subTest(reply=affirmative_word):
                dec = self.interface.verify_camera_capture_permission()
                vsm = self._create_mock_voice_state_machine(transcript=affirmative_word)
                cb = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=vsm)

                auth = self.permission_mgr.authorize(dec, confirm_callback=cb)
                self.assertTrue(auth)
                stored_act = self.permission_mgr.approval_store.get_action(dec.action_id)
                self.assertIsNotNone(stored_act)
                self.assertEqual(stored_act.status, "executed")

    def test_attack_reproduction_cannot_finalize_or_mint_token_via_session(self) -> None:
        """Reproduce exact attack: obtain session, attempt challenge initiation/finalization/capability issuance,
        and verify no token can be minted without actual trusted flow.
        """
        dec = self.interface.verify_camera_capture_permission()
        act_id = dec.action_id

        vsm = self._create_mock_voice_state_machine(transcript="yes")
        cb = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=vsm)

        # 1. Obtain the session
        session = vsm.get_voice_session()
        self.assertIsInstance(session, VoiceCapabilitySession)

        # 2. Attempt challenge initiation through session (disabled in atomic architecture)
        challenge_nonce = "attacker_challenge_nonce"
        with self.assertRaises(PermissionError) as ctx_init:
            session.initiate_confirmation_challenge(
                action_id=act_id,
                action_type=ActionType.CAMERA_CAPTURE.value,
                target=dec.target,
                challenge_nonce=challenge_nonce,
            )
        self.assertIn("disabled", str(ctx_init.exception).lower())

        # 3. Attempt to finalize using every credential / attribute accessible through session
        self.assertFalse(hasattr(session, "_completion_key"))
        self.assertFalse(hasattr(session, "_finalize_voice_confirmation"))
        self.assertFalse(hasattr(session, "_pairing_key"))

        # Search for any credentials, keys, or secrets on session
        credentials = [
            (attr, getattr(session, attr))
            for attr in dir(session)
            if any(s in attr.lower() for s in ("completion", "pairing", "secret", "password"))
        ]
        self.assertEqual(len(credentials), 0)

        # Calling record_affirmative_confirmation on session fails closed
        with self.assertRaises(PermissionError):
            session.record_affirmative_confirmation(act_id, "yes")

        # Calling issue_capability on session fails closed (signing operation not exposed)
        with self.assertRaises(PermissionError):
            session.issue_capability(
                action_id=act_id,
                action_type=ActionType.CAMERA_CAPTURE.value,
                target=dec.target,
                challenge_nonce=challenge_nonce,
            )

        # Attacker attempts to issue capability through vsm without trusted confirmation flow
        with self.assertRaises(PermissionError) as ctx_unconfirmed:
            vsm.issue_capability(
                action_id=act_id,
                action_type=ActionType.CAMERA_CAPTURE.value,
                target=dec.target,
                challenge_nonce=challenge_nonce,
            )
        self.assertIn("disabled", str(ctx_unconfirmed.exception).lower())

        # Verify no token can be minted
        with self.assertRaises(PermissionError):
            self.permission_mgr.issue_interactive_token("bogus_capability")

        # 4. Now execute the actual trusted confirmation flow
        # The genuine state-machine hearing "yes" properly finalizes and authorizes capture
        auth = self.permission_mgr.authorize(dec, confirm_callback=cb)
        self.assertTrue(auth)
        stored_act = self.permission_mgr.approval_store.get_action(act_id)
        self.assertEqual(stored_act.status, "executed")

    def test_attack_reproduction_cannot_finalize_or_mint_token_via_state_machine(self) -> None:
        """Reproduce attack using state-machine reference: attempt direct challenge initiation,
        transcript-based finalization with 'yes', capability issuance, and key manipulation,
        verifying that no capability or interactive token can be minted without actual trusted audio path.
        """
        dec = self.interface.verify_camera_capture_permission()
        act_id = dec.action_id

        # 1. Obtain state-machine reference available to ordinary caller
        vsm = self._create_mock_voice_state_machine(transcript="yes")
        cb = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=vsm)

        # 2. Attempt to initiate a challenge separately
        with self.assertRaises(PermissionError) as ctx_init:
            vsm.initiate_confirmation_challenge(
                action_id=act_id,
                action_type=ActionType.CAMERA_CAPTURE.value,
                target=dec.target,
                challenge_nonce="attacker_nonce",
            )
        self.assertIn("disabled", str(ctx_init.exception).lower())

        # 3. Attempt direct transcript-based finalization with "yes"
        with self.assertRaises(PermissionError) as ctx_finalize:
            vsm._finalize_pending_challenge(act_id, "yes")
        self.assertIn("disabled", str(ctx_finalize.exception).lower())

        # 4. Attempt direct capability issuance
        with self.assertRaises(PermissionError) as ctx_issue:
            vsm.issue_capability(
                action_id=act_id,
                action_type=ActionType.CAMERA_CAPTURE.value,
                target=dec.target,
                challenge_nonce="attacker_nonce",
            )
        self.assertIn("disabled", str(ctx_issue.exception).lower())

        # 5. Attempt to manipulate confirmation state or use any exposed signing key
        self.assertFalse(hasattr(vsm, "_pairing_key"))
        self.assertFalse(hasattr(vsm, "_confirmed_actions"))
        self.assertFalse(hasattr(vsm, "_completion_key"))
        keys = [
            (attr, getattr(vsm, attr))
            for attr in dir(vsm)
            if any(s in attr.lower() for s in ("pairing", "completion", "secret", "confirmed_actions"))
        ]
        self.assertEqual(len(keys), 0)

        # Attempting to call confirm_voice_action without valid signer closure fails closed
        with self.assertRaises(PermissionError) as ctx_signer:
            vsm.confirm_voice_action(
                prompt_text="Delete everything?",
                action_id=act_id,
                action_type=ActionType.CAMERA_CAPTURE.value,
                target=dec.target,
                challenge_nonce="attacker_nonce",
                signer=None,
            )
        self.assertIn("signer", str(ctx_signer.exception).lower())

        # 6. Verify that no capability or interactive token can be minted
        with self.assertRaises(PermissionError):
            self.permission_mgr.issue_interactive_token("bogus_capability")

        # 7. Verify that the actual trusted audio confirmation path succeeds
        auth = self.permission_mgr.authorize(dec, confirm_callback=cb)
        self.assertTrue(auth)
        stored_act = self.permission_mgr.approval_store.get_action(act_id)
        self.assertEqual(stored_act.status, "executed")

    def test_attack_reproduction_forged_capability_from_caller_supplied_signer(self) -> None:
        """Reproduce attack: caller invokes confirm_voice_action() with a custom fake signer callback
        returning a structurally valid VoiceConfirmationCapability with an invalid/attacker-generated HMAC signature,
        verifying that PermissionManager.issue_interactive_token() rejects it, no token is issued,
        and the genuine signer closure is not exposed on any public object interface.
        """
        dec = self.interface.verify_camera_capture_permission()
        act_id = dec.action_id

        # 1. Obtain normal reference to the state-machine object
        vsm = self._create_mock_voice_state_machine(transcript="yes")
        cb = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=vsm)

        # 2. Attacker supplies a custom fake signer callback returning a structurally valid capability
        # signed with the attacker's own bogus HMAC key
        attacker_key = b"attacker_bogus_key_32_bytes_long"
        attacker_nonce = "attacker_challenge_nonce_xyz"
        cap_id = "attacker_cap_12345"
        now = datetime.now(timezone.utc)
        expires_at = (now + timedelta(seconds=30)).isoformat()

        def fake_signer(verified_transcript: str) -> VoiceConfirmationCapability:
            raw = f"{cap_id}:{vsm.voice_session.session_id}:{act_id}:{ActionType.CAMERA_CAPTURE.value}:{dec.target}:{attacker_nonce}:{expires_at}:{True}:{verified_transcript}".encode("utf-8")
            attacker_sig = hmac.new(attacker_key, raw, hashlib.sha256).hexdigest()
            return VoiceConfirmationCapability(
                capability_id=cap_id,
                source=InteractiveConfirmationSource.VOICE_INTERACTIVE,
                action_id=act_id,
                action_type=ActionType.CAMERA_CAPTURE.value,
                target=dec.target,
                session_id=vsm.voice_session.session_id,
                created_at=now.isoformat(),
                expires_at=expires_at,
                affirmative=True,
                signature=attacker_sig,
                transcript=verified_transcript,
                challenge_nonce=attacker_nonce,
            )

        # Call confirm_voice_action with the attacker-supplied signer
        forged_cap = vsm.confirm_voice_action(
            prompt_text="Capture camera?",
            action_id=act_id,
            action_type=ActionType.CAMERA_CAPTURE.value,
            target=dec.target,
            challenge_nonce=attacker_nonce,
            signer=fake_signer,
        )
        self.assertIsInstance(forged_cap, VoiceConfirmationCapability)
        self.assertEqual(forged_cap.capability_id, cap_id)

        # 3. Pass forged capability to PermissionManager.issue_interactive_token()
        # Must fail cryptographic HMAC verification against the registered session key
        with self.assertRaises(PermissionError) as ctx_forged:
            self.permission_mgr.issue_interactive_token(forged_cap)
        self.assertIn("signature verification", str(ctx_forged.exception).lower())

        # Verify no token was issued in active tokens
        self.assertEqual(len(self.permission_mgr._active_tokens), 0)

        # 4. Verify genuine signer closure is NOT accessible or exposed on ordinary public interface
        self.assertFalse(hasattr(vsm, "_signer"))
        self.assertFalse(hasattr(vsm, "signer"))
        self.assertFalse(hasattr(vsm.voice_session, "_signer"))
        self.assertFalse(hasattr(vsm.voice_session, "signer"))
        self.assertFalse(hasattr(self.permission_mgr, "_signer"))
        self.assertFalse(hasattr(self.permission_mgr, "signer"))

        # Verify the genuine confirmation flow still succeeds cleanly
        vsm_genuine = self._create_mock_voice_state_machine(transcript="yes")
        cb_genuine = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=vsm_genuine)
        dec_genuine = self.interface.verify_camera_capture_permission()
        auth = self.permission_mgr.authorize(dec_genuine, confirm_callback=cb_genuine)
        self.assertTrue(auth)

    def test_legacy_boolean_voice_confirmation_cannot_authorize_sensitive_action(self) -> None:
        """Verify that legacy Boolean voice confirmation (request_voice_confirmation == True)
        or transcript returns cannot authorize sensitive actions (CAMERA_CAPTURE, SCREEN_CAPTURE).
        """
        # 1. Camera capture with legacy Boolean request_voice_confirmation callback
        dec_cam = self.interface.verify_camera_capture_permission()
        vsm = self._create_mock_voice_state_machine(transcript="yes")

        # Verify request_voice_confirmation returns True
        res_bool = vsm.request_voice_confirmation("Capture camera?")
        self.assertTrue(res_bool)

        # Attempt to authorize using request_voice_confirmation as confirm_callback
        auth_cam = self.permission_mgr.authorize(
            dec_cam,
            confirm_callback=vsm.request_voice_confirmation,
        )
        self.assertFalse(auth_cam)
        stored_cam = self.permission_mgr.approval_store.get_action(dec_cam.action_id)
        self.assertEqual(stored_cam.status, "denied")

        # 2. Screen capture with legacy Boolean callback
        dec_screen = self.interface.verify_screen_capture_permission()
        auth_screen = self.permission_mgr.authorize(
            dec_screen,
            confirm_callback=lambda prompt, action_id=None: True,
        )
        self.assertFalse(auth_screen)
        stored_screen = self.permission_mgr.approval_store.get_action(dec_screen.action_id)
        self.assertEqual(stored_screen.status, "denied")

        # 3. Transcript tuple return from _capture_and_evaluate_spoken_confirmation cannot authorize
        dec_cam2 = self.interface.verify_camera_capture_permission()
        auth_tuple = self.permission_mgr.authorize(
            dec_cam2,
            confirm_callback=lambda prompt, action_id=None: (True, "yes"),
        )
        self.assertFalse(auth_tuple)
        stored_cam2 = self.permission_mgr.approval_store.get_action(dec_cam2.action_id)
        self.assertEqual(stored_cam2.status, "denied")

        # 4. Explicit confirm boolean flag cannot authorize visual capture
        dec_cam3 = self.interface.verify_camera_capture_permission()
        auth_flag = self.permission_mgr.authorize(dec_cam3, explicit_confirm=True)
        self.assertFalse(auth_flag)

    def test_voice_confirmation_rejects_misleading_or_mismatched_prompt(self) -> None:
        """Verify spoken prompt must accurately describe the pending action and target.
        A misleading prompt (e.g. asking to 'continue' for camera capture) or a mismatched
        prompt (e.g. asking to 'delete file' or 'capture screen') must be rejected and cannot authorize the action.
        """
        dec = self.interface.verify_camera_capture_permission()
        act_id = dec.action_id
        vsm = self._create_mock_voice_state_machine(transcript="yes")
        cb = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=vsm)

        # 1. Misleading generic prompt: asking user to "continue" without describing camera capture
        res_misleading = cb("Do you want to continue?", action_id=act_id)
        self.assertFalse(res_misleading)
        self.assertEqual(len(self.permission_mgr._active_tokens), 0)

        # Another misleading prompt: bare "continue"
        res_bare = cb("continue", action_id=act_id)
        self.assertFalse(res_bare)
        self.assertEqual(len(self.permission_mgr._active_tokens), 0)

        # 2. Contradictory / mismatched prompt: describing file deletion when pending action is camera capture
        res_mismatched = cb("Do you want to delete file.txt?", action_id=act_id)
        self.assertFalse(res_mismatched)
        self.assertEqual(len(self.permission_mgr._active_tokens), 0)

        # 3. Contradictory prompt: asking for screen capture when pending action is camera capture
        res_screen_mismatch = cb("Capture screen frame", action_id=act_id)
        self.assertFalse(res_screen_mismatch)
        self.assertEqual(len(self.permission_mgr._active_tokens), 0)

        # 4. Accurate prompt constructed from trusted metadata succeeds and speaks action and target
        vsm_genuine = self._create_mock_voice_state_machine(transcript="yes")
        cb_genuine = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=vsm_genuine)

        # Calling with None prompt forces construction from trusted pending-action metadata
        token = cb_genuine(None, action_id=act_id)
        self.assertIsInstance(token, HumanInteractiveToken)
        self.assertEqual(token.action_id, act_id)
        self.assertEqual(token.action_type, ActionType.CAMERA_CAPTURE.value)
        self.assertEqual(token.target, dec.target)

    def test_destructive_action_legacy_boolean_cannot_bypass_permissions(self) -> None:
        """Verify legacy Boolean confirmation and callbacks for destructive actions (file deletion):
        - request_voice_confirmation() == True alone does not authorize deletion.
        - The action remains unexecuted when authorization is missing or denied.
        - A Boolean or (True, 'yes') callback result cannot bypass permission checks (e.g. protected files, replay).
        - The destructive action requires its proper authorization and approval path.
        """
        # Create a test file in allowed workspace directory
        test_file = Path(self.workspace) / "test_destructive.txt"
        test_file.write_text("critical user content")
        self.assertTrue(test_file.exists())

        vsm = self._create_mock_voice_state_machine(transcript="yes")

        # 1. request_voice_confirmation() == True alone does NOT authorize deletion
        res_voice_alone = vsm.request_voice_confirmation("Do you want to delete test_destructive.txt?")
        self.assertTrue(res_voice_alone)
        # Verify file is still present and unmodified on disk
        self.assertTrue(test_file.exists())
        self.assertEqual(test_file.read_text(), "critical user content")

        # 2. Action remains unexecuted when authorization is missing or denied
        res_no_auth = self.safe_file_ops.delete_file(test_file, confirm=False, confirm_callback=None)
        self.assertFalse(res_no_auth.success)
        self.assertIn("requires explicit user confirmation", res_no_auth.error)
        self.assertTrue(test_file.exists())

        res_denied_cb = self.safe_file_ops.delete_file(
            test_file,
            confirm_callback=lambda prompt, action_id=None: False,
        )
        self.assertFalse(res_denied_cb.success)
        self.assertTrue(test_file.exists())

        # 3. A Boolean or (True, 'yes') callback CANNOT bypass permission checks
        # 3a. Protected file check cannot be bypassed
        protected_env = Path(self.workspace) / ".env"
        protected_env.write_text("SECRET=123")
        self.assertTrue(protected_env.exists())

        res_env_bypass = self.safe_file_ops.delete_file(
            protected_env,
            confirm=True,
            confirm_callback=lambda prompt, action_id=None: (True, "yes"),
        )
        self.assertFalse(res_env_bypass.success)
        self.assertTrue(protected_env.exists())

        # 3b. Replay attack on PermissionManager cannot be bypassed by a Boolean callback
        dec_del = self.permission_mgr.evaluate(ActionType.FILE_DELETE, str(test_file))
        # Unauthenticated explicit_confirm=True is rejected
        self.assertFalse(self.permission_mgr.authorize(dec_del, explicit_confirm=True))

        # First authorization with authenticated token
        test_cb = create_test_confirmation_callback(self.permission_mgr)
        auth_first = self.permission_mgr.authorize(dec_del, confirm_callback=test_cb)
        self.assertTrue(auth_first)
        stored_act = self.permission_mgr.approval_store.get_action(dec_del.action_id)
        self.assertEqual(stored_act.status, "executed")

        # Second authorization on already executed action MUST fail replay check despite True callback
        auth_replay = self.permission_mgr.authorize(
            dec_del,
            confirm_callback=lambda prompt, action_id=None: True,
        )
        self.assertFalse(auth_replay)

        # 4. Proper authorization and approval path executes deletion
        target_to_delete = Path(self.workspace) / "file_for_deletion.txt"
        target_to_delete.write_text("to be deleted")
        self.assertTrue(target_to_delete.exists())

        # Unauthenticated arbitrary boolean callback is denied
        res_unauth = self.safe_file_ops.delete_file(
            target_to_delete,
            confirm_callback=lambda prompt, action_id=None: True,
        )
        self.assertFalse(res_unauth.success)
        self.assertTrue(target_to_delete.exists())

        # Genuine authenticated HumanInteractiveToken callback executes deletion
        test_cb_proper = create_test_confirmation_callback(self.permission_mgr)
        res_proper = self.safe_file_ops.delete_file(
            target_to_delete,
            confirm_callback=test_cb_proper,
        )
        self.assertTrue(res_proper.success)
        self.assertFalse(target_to_delete.exists())

    def test_distinguish_destructive_confirmation_mechanisms(self) -> None:
        """Audit and distinguish the four destructive file-deletion confirmation mechanisms:
        1. request_voice_confirmation() returning True by itself (does NOT delete file).
        2. Arbitrary Boolean callback returning True (currently accepted by implementation and deletes file).
        3. Explicit confirm=True flag (currently accepted by implementation and deletes file).
        4. Genuine trusted interactive confirmation (via paired voice session + HumanInteractiveToken).
        """
        vsm = self._create_mock_voice_state_machine(transcript="yes")

        # --- Mechanism 1: request_voice_confirmation() returning True by itself ---
        f1 = Path(self.workspace) / "file1_vsm_alone.txt"
        f1.write_text("vsm alone content")
        self.assertTrue(f1.exists())

        res_vsm_alone = vsm.request_voice_confirmation("Do you want to delete file1_vsm_alone.txt?")
        self.assertTrue(res_vsm_alone)
        # Calling voice confirmation alone has zero coupling to SafeFileOperations; file remains intact
        self.assertTrue(f1.exists())
        self.assertEqual(f1.read_text(), "vsm alone content")

        # --- Mechanism 2: Arbitrary Boolean callback returning True ---
        # Remediated: PermissionManager.authorize() strictly rejects arbitrary truthy callbacks
        # for destructive actions (FILE_DELETE); an arbitrary caller passing `lambda prompt, action_id=None: True`
        # is DENIED and CANNOT delete an unprotected workspace file.
        f2 = Path(self.workspace) / "file2_bool_callback.txt"
        f2.write_text("arbitrary boolean callback content")
        self.assertTrue(f2.exists())

        res_bool_cb = self.safe_file_ops.delete_file(
            f2,
            confirm_callback=lambda prompt, action_id=None: True,
        )
        self.assertFalse(res_bool_cb.success)
        self.assertTrue(f2.exists())  # File was NOT deleted by the arbitrary callback

        # --- Mechanism 3: Explicit confirm=True flag ---
        # Remediated: Passing confirm=True directly to delete_file() without an authenticated
        # HumanInteractiveToken is strictly REJECTED and CANNOT delete an unprotected workspace file.
        f3 = Path(self.workspace) / "file3_explicit_confirm.txt"
        f3.write_text("explicit confirm content")
        self.assertTrue(f3.exists())

        res_explicit = self.safe_file_ops.delete_file(f3, confirm=True)
        self.assertFalse(res_explicit.success)
        self.assertTrue(f3.exists())  # File was NOT deleted by explicit confirm=True

        # --- Mechanism 4: Genuine trusted interactive confirmation ---
        # Exercises the full cryptographic pairing and capability flow:
        # Prompt validation -> microphone capture -> STT -> affirmative check -> HMAC signing -> HumanInteractiveToken
        f4 = Path(self.workspace) / "file4_trusted_interactive.txt"
        f4.write_text("trusted interactive confirmation content")
        self.assertTrue(f4.exists())

        vsm_genuine = self._create_mock_voice_state_machine(transcript="yes")
        cb_genuine = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=vsm_genuine)

        res_trusted = self.safe_file_ops.delete_file(
            f4,
            confirm_callback=cb_genuine,
        )
        self.assertTrue(res_trusted.success)
        self.assertFalse(f4.exists())  # File was deleted via verified human interactive consent

    def test_affirmative_transcript_matching_edge_cases(self) -> None:
        """Verify complete transcript matching against approved affirmative phrases and strict rejection of negation/uncertainty."""
        from openjarvis.speech.state_machine import is_unambiguous_affirmative

        # Explicitly required negative / non-consent phrases from audit
        negation_cases = [
            "I never said yes",
            "I didn't say yes",
            "not yes",
            "yes, but cancel",
            "maybe yes",
            "never yes",
            "no yes",
            "yes don't do it",
            "yes wait",
            "yes however cancel",
        ]
        for phrase in negation_cases:
            with self.subTest(phrase=phrase):
                self.assertFalse(
                    is_unambiguous_affirmative(phrase),
                    f"Phrase '{phrase}' must be rejected by is_unambiguous_affirmative",
                )
                dec = self.interface.verify_camera_capture_permission()
                vsm = self._create_mock_voice_state_machine(transcript=phrase)
                cb = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=vsm)
                self.assertFalse(self.permission_mgr.authorize(dec, confirm_callback=cb))

        # Explicitly required affirmative phrases from audit
        affirmative_cases = [
            "yes",
            "confirm",
            "proceed",
            "YES",
            "  yes  ",
            "yes!",
        ]
        for phrase in affirmative_cases:
            with self.subTest(phrase=phrase):
                self.assertTrue(
                    is_unambiguous_affirmative(phrase),
                    f"Phrase '{phrase}' must be accepted by is_unambiguous_affirmative",
                )
                dec = self.interface.verify_camera_capture_permission()
                vsm = self._create_mock_voice_state_machine(transcript=phrase)
                cb = self.permission_mgr.create_voice_confirmation_callback(voice_state_machine=vsm)
                self.assertTrue(self.permission_mgr.authorize(dec, confirm_callback=cb))

    def test_tty_spoofing_or_redirected_input_fails_closed(self) -> None:
        """Verify CLI confirmation fails closed when stdin is not an interactive TTY."""
        dec = self.interface.verify_screen_capture_permission()

        with patch("sys.stdin.isatty", return_value=False):
            cli_cb = self.permission_mgr.create_cli_confirmation_callback()
            auth = self.permission_mgr.authorize(dec, confirm_callback=cli_cb)
            self.assertFalse(auth)

    def test_arbitrary_auto_approving_callbacks_cannot_authorize_visual_capture(self) -> None:
        """Verify lambda prompt: True (ask.py, agent_manager_routes.py, agent_cmd.py) is rejected."""
        dec_screen = self.interface.verify_screen_capture_permission()
        dec_camera = self.interface.verify_camera_capture_permission()

        auto_approvers = [
            lambda prompt: True,
            lambda prompt, action_id=None: True,
            lambda prompt: "yes",
            lambda prompt: 1,
            lambda prompt: {"approved": True},
        ]

        for auto_cb in auto_approvers:
            with self.subTest(cb=auto_cb):
                # Screen capture must be denied
                res_screen = self.permission_mgr.authorize(dec_screen, confirm_callback=auto_cb)
                self.assertFalse(res_screen)

                # Camera capture must be denied
                res_camera = self.permission_mgr.authorize(dec_camera, confirm_callback=auto_cb)
                self.assertFalse(res_camera)

    def test_human_interactive_token_lifecycle_and_security(self) -> None:
        """Verify token creation, binding verification, single-use burn, and replay prevention."""
        dec = self.interface.verify_screen_capture_permission()
        act_id = dec.action_id
        self.assertTrue(bool(act_id))

        # Step 1: Issue valid token via authentic interactive CLI callback
        with patch("sys.stdin.isatty", return_value=True), patch("click.confirm", return_value=True):
            cli_cb = self.permission_mgr.create_cli_confirmation_callback()
            valid_tok = cli_cb("Confirm screen capture?", action_id=act_id)

        self.assertIsInstance(valid_tok, HumanInteractiveToken)
        self.assertEqual(valid_tok.source, "cli_interactive")

        # Step 2: Authorize with valid token -> Succeeds
        auth_ok = self.permission_mgr.authorize(dec, interactive_token=valid_tok)
        self.assertTrue(auth_ok)

        # Step 3: Replay attack with same consumed token -> Fails
        dec_replay = self.interface.verify_screen_capture_permission()
        dec_replay.action_id = act_id
        auth_replay = self.permission_mgr.authorize(dec_replay, interactive_token=valid_tok)
        self.assertFalse(auth_replay)

    def test_token_expiration_rejection(self) -> None:
        """Verify expired HumanInteractiveToken is rejected."""
        dec = self.interface.verify_screen_capture_permission()
        act_id = dec.action_id

        # Issue valid token
        with patch("sys.stdin.isatty", return_value=True), patch("click.confirm", return_value=True):
            cli_cb = self.permission_mgr.create_cli_confirmation_callback()
            tok = cli_cb("Confirm screen capture?", action_id=act_id)

        self.assertIsInstance(tok, HumanInteractiveToken)

        # Manually backdate expires_at to simulate expiration
        expired_tok = HumanInteractiveToken(
            token_id=tok.token_id,
            action_type=tok.action_type,
            target=tok.target,
            action_id=tok.action_id,
            expires_at="2020-01-01T00:00:00+00:00",
            source=tok.source,
            signature=self.permission_mgr._sign_token(
                tok.token_id,
                tok.action_type,
                tok.target,
                tok.action_id,
                "2020-01-01T00:00:00+00:00",
                tok.source,
            ),
        )

        auth_res = self.permission_mgr.authorize(dec, interactive_token=expired_tok)
        self.assertFalse(auth_res)

    def test_token_binding_mismatch_rejection(self) -> None:
        """Verify token binding mismatches (action_type, target, action_id) are rejected."""
        dec = self.interface.verify_screen_capture_permission()
        act_id = dec.action_id

        # 1. Target mismatch: token minted for secondary_screen cannot authorize primary_screen
        manually_crafted_target_mismatch = HumanInteractiveToken(
            token_id="crafted_target_mismatch",
            action_type=ActionType.SCREEN_CAPTURE.value,
            target="secondary_screen",
            action_id=act_id,
            expires_at="2030-01-01T00:00:00+00:00",
            source=InteractiveConfirmationSource.CLI_INTERACTIVE.value,
            signature=self.permission_mgr._sign_token(
                "crafted_target_mismatch",
                ActionType.SCREEN_CAPTURE.value,
                "secondary_screen",
                act_id,
                "2030-01-01T00:00:00+00:00",
                InteractiveConfirmationSource.CLI_INTERACTIVE.value,
            ),
        )
        self.assertFalse(self.permission_mgr.authorize(dec, interactive_token=manually_crafted_target_mismatch))

        # 2. Token verification boundary rejects action_type mismatch even if signature matches
        manually_crafted_mismatched = HumanInteractiveToken(
            token_id="crafted_mismatch",
            action_type=ActionType.FILE_WRITE.value,
            target="primary_screen",
            action_id=act_id,
            expires_at="2030-01-01T00:00:00+00:00",
            source=InteractiveConfirmationSource.CLI_INTERACTIVE.value,
            signature=self.permission_mgr._sign_token(
                "crafted_mismatch",
                ActionType.FILE_WRITE.value,
                "primary_screen",
                act_id,
                "2030-01-01T00:00:00+00:00",
                InteractiveConfirmationSource.CLI_INTERACTIVE.value,
            ),
        )
        self.assertFalse(self.permission_mgr.authorize(dec, interactive_token=manually_crafted_mismatched))

    def test_forged_token_signature_rejection(self) -> None:
        """Verify forged or untrusted tokens with bad signatures are rejected."""
        dec = self.interface.verify_screen_capture_permission()
        act_id = dec.action_id

        forged_tok = HumanInteractiveToken(
            token_id="fake_token_123",
            action_type=ActionType.SCREEN_CAPTURE.value,
            target="primary_screen",
            action_id=act_id,
            expires_at="2030-01-01T00:00:00+00:00",
            source=InteractiveConfirmationSource.CLI_INTERACTIVE.value,
            signature="forged_sha256_hex_bytes_untrusted",
        )
        self.assertFalse(self.permission_mgr.authorize(dec, interactive_token=forged_tok))

    def test_ordinary_actions_preserve_standard_confirmation(self) -> None:
        """Verify non-visual destructive actions strictly require authenticated tokens, while reversible actions do not."""
        # Ordinary FILE_WRITE overwrite is destructive
        dec_write = self.permission_mgr.evaluate(
            ActionType.FILE_WRITE,
            str(self.workspace / "test.txt"),
            details={"overwrite": True, "target_exists": True},
        )
        self.assertTrue(dec_write.needs_confirmation)
        self.assertEqual(dec_write.tier, ActionTier.DESTRUCTIVE)

        # Bare boolean callback or flag cannot authorize destructive FILE_WRITE
        self.assertFalse(self.permission_mgr.authorize(dec_write, confirm_callback=lambda prompt: True))
        self.assertFalse(self.permission_mgr.authorize(dec_write, explicit_confirm=True))

        # Authenticated HumanInteractiveToken authorizes destructive FILE_WRITE
        test_cb = create_test_confirmation_callback(self.permission_mgr)
        auth_write_cb = self.permission_mgr.authorize(
            dec_write,
            confirm_callback=test_cb,
        )
        self.assertTrue(auth_write_cb)

        # Non-destructive / reversible actions (e.g. creating new file without overwrite) do not require confirmation
        dec_new = self.permission_mgr.evaluate(
            ActionType.FILE_WRITE,
            str(self.workspace / "brand_new.txt"),
            details={"overwrite": False, "target_exists": False},
        )
        self.assertEqual(dec_new.tier, ActionTier.REVERSIBLE)
        self.assertFalse(dec_new.needs_confirmation)
        self.assertTrue(self.permission_mgr.authorize(dec_new))

    # =========================================================================
    # 14. Temporary Image Cleanup & Retry Safety (GAP-9.2-2)
    # =========================================================================

    def test_cleanup_failure_reports_to_caller_and_tracks_orphan(self) -> None:
        """Verify unlink() failure raises ImageCleanupError and tracks failed path for retry."""
        png_data = _make_test_image("PNG")
        created_file: Path | None = None

        with patch.object(Path, "unlink", side_effect=OSError("Read-only filesystem simulated")):
            with self.assertRaises(ImageCleanupError) as ctx:
                with self.interface.safe_temp_image(png_data, suffix=".png") as temp_p:
                    created_file = temp_p
                    self.assertTrue(temp_p.exists())

            self.assertIn("Failed to clean up temporary image file", str(ctx.exception))
            self.assertIsNotNone(created_file)
            self.assertEqual(ctx.exception.path, created_file)

        # Verify failed path is tracked in failed_cleanup_paths
        self.assertIsNotNone(created_file)
        self.assertIn(created_file, self.interface.failed_cleanup_paths)

        # Verify retry_failed_cleanups cleans up once unlink succeeds
        self.assertTrue(created_file.exists())
        cleaned_count = self.interface.retry_failed_cleanups()
        self.assertEqual(cleaned_count, 1)
        self.assertFalse(created_file.exists())
        self.assertNotIn(created_file, self.interface.failed_cleanup_paths)

    def test_cleanup_failure_during_processing_exception_preserves_original_error(self) -> None:
        """Verify processing exception is preserved and chained when cleanup fails."""
        png_data = _make_test_image("PNG")

        with patch.object(Path, "unlink", side_effect=OSError("Simulated deletion error")):
            with self.assertRaises(ImageCleanupError) as ctx:
                with self.interface.safe_temp_image(png_data, suffix=".png") as temp_p:
                    raise ValueError("Simulated vision processing failure in context body")

            # ImageCleanupError raised
            exc = ctx.exception
            self.assertIn("Failed to clean up temporary image file", str(exc))
            # Original processing exception is preserved on exc.original_error and __context__
            self.assertIsInstance(exc.original_error, ValueError)
            self.assertIn("Simulated vision processing failure", str(exc.original_error))
            self.assertIsInstance(exc.__context__, ValueError)

    def test_retry_cleanup_refuses_to_delete_replacement_file(self) -> None:
        """Verify retry_failed_cleanups does not delete a replacement file with a different inode."""
        png_data = _make_test_image("PNG")
        created_file: Path | None = None

        with patch.object(Path, "unlink", side_effect=OSError("Simulated lock")):
            with self.assertRaises(ImageCleanupError):
                with self.interface.safe_temp_image(png_data, suffix=".png") as temp_p:
                    created_file = temp_p

        self.assertIsNotNone(created_file)
        self.assertTrue(created_file.exists())

        # Create replacement file BEFORE unlinking the original so the filesystem
        # cannot immediately reuse the freed inode number.
        replacement_tmp = created_file.with_suffix(".replacement")
        replacement_tmp.write_text("UNRELATED_NEW_FILE_CONTENTS", encoding="utf-8")

        # Now simulate path replacement: delete original and move replacement into place
        original_unlink = Path.unlink
        original_unlink(created_file)
        self.assertFalse(created_file.exists())
        replacement_tmp.replace(created_file)
        self.assertTrue(created_file.exists())

        # Attempt retry cleanup: must detect inode mismatch, refuse to delete, and preserve tracking
        cleaned = self.interface.retry_failed_cleanups()
        self.assertEqual(cleaned, 0)
        # Replacement file must still exist unharmed
        self.assertTrue(created_file.exists())
        self.assertEqual(created_file.read_text(encoding="utf-8"), "UNRELATED_NEW_FILE_CONTENTS")
        self.assertIn(created_file, self.interface.failed_cleanup_paths)
        original_unlink(created_file)

    def test_retry_cleanup_refuses_symlink_replacement(self) -> None:
        """Verify retry_failed_cleanups refuses to delete a symbolic link substitution and preserves tracking."""
        png_data = _make_test_image("PNG")
        created_file: Path | None = None

        with patch.object(Path, "unlink", side_effect=OSError("Simulated locked file")):
            with self.assertRaises(ImageCleanupError):
                with self.interface.safe_temp_image(png_data, suffix=".png") as temp_p:
                    created_file = temp_p

        self.assertIsNotNone(created_file)
        self.assertTrue(created_file.exists())
        self.assertIn(created_file, self.interface.failed_cleanup_paths)

        # Delete genuine file and replace with a symlink targeting sensitive file outside
        sensitive_outside = self.workspace / "sensitive.txt"
        sensitive_outside.write_text("SENSITIVE_DATA", encoding="utf-8")
        os.unlink(created_file)

        os.symlink(str(sensitive_outside), str(created_file))
        self.assertTrue(created_file.is_symlink())

        try:
            # Retry cleanup must detect symlink and refuse to delete
            cleaned = self.interface.retry_failed_cleanups()
            self.assertEqual(cleaned, 0)
            # Sensitive file outside must be unharmed
            self.assertTrue(sensitive_outside.exists())
            self.assertEqual(sensitive_outside.read_text(encoding="utf-8"), "SENSITIVE_DATA")
            # Failed cleanup tracking must be preserved
            self.assertIn(created_file, self.interface.failed_cleanup_paths)
        finally:
            if created_file.is_symlink() or created_file.exists():
                os.unlink(created_file)
            if sensitive_outside.exists():
                os.unlink(sensitive_outside)

    def test_retry_cleanup_refuses_substituted_cache_dir_dev_ino(self) -> None:
        """Verify retry_failed_cleanups refuses to proceed if cache directory inode/dev is substituted."""
        png_data = _make_test_image("PNG")
        created_file: Path | None = None

        with patch.object(Path, "unlink", side_effect=OSError("Simulated lock")):
            with self.assertRaises(ImageCleanupError):
                with self.interface.safe_temp_image(png_data, suffix=".png") as temp_p:
                    created_file = temp_p

        self.assertIsNotNone(created_file)
        self.assertTrue(created_file.exists())
        self.assertIn(created_file, self.interface.failed_cleanup_paths)

        real_fstat = os.fstat
        def fake_fstat(fd: int) -> os.stat_result:
            res = real_fstat(fd)
            # Return different inode to simulate directory substitution
            return os.stat_result((
                res.st_mode,
                res.st_ino + 9999,
                res.st_dev,
                res.st_nlink,
                res.st_uid,
                res.st_gid,
                res.st_size,
                res.st_atime,
                res.st_mtime,
                res.st_ctime,
            ))

        with patch("os.fstat", side_effect=fake_fstat):
            cleaned = self.interface.retry_failed_cleanups()
            self.assertEqual(cleaned, 0)
            self.assertIn(created_file, self.interface.failed_cleanup_paths)
            self.assertTrue(created_file.exists())

        if created_file.exists():
            created_file.unlink()

    def test_retry_cleanup_refuses_substituted_cache_dir_uid(self) -> None:
        """Verify retry_failed_cleanups refuses to proceed if cache directory owner UID is unexpected."""
        png_data = _make_test_image("PNG")
        created_file: Path | None = None

        with patch.object(Path, "unlink", side_effect=OSError("Simulated lock")):
            with self.assertRaises(ImageCleanupError):
                with self.interface.safe_temp_image(png_data, suffix=".png") as temp_p:
                    created_file = temp_p

        self.assertIsNotNone(created_file)
        self.assertTrue(created_file.exists())

        real_fstat = os.fstat
        def fake_fstat(fd: int) -> os.stat_result:
            res = real_fstat(fd)
            # Return different owner UID
            return os.stat_result((
                res.st_mode,
                res.st_ino,
                res.st_dev,
                res.st_nlink,
                res.st_uid + 100,
                res.st_gid,
                res.st_size,
                res.st_atime,
                res.st_mtime,
                res.st_ctime,
            ))

        with patch("os.fstat", side_effect=fake_fstat):
            cleaned = self.interface.retry_failed_cleanups()
            self.assertEqual(cleaned, 0)
            self.assertIn(created_file, self.interface.failed_cleanup_paths)

        if created_file.exists():
            created_file.unlink()

    def test_retry_cleanup_rejects_uninitialized_identity(self) -> None:
        """Verify retry_failed_cleanups fails closed if expected dev, ino, or uid are zero/uninitialized."""
        png_data = _make_test_image("PNG")
        created_file: Path | None = None

        with patch.object(Path, "unlink", side_effect=OSError("Simulated lock")):
            with self.assertRaises(ImageCleanupError):
                with self.interface.safe_temp_image(png_data, suffix=".png") as temp_p:
                    created_file = temp_p

        self.assertIsNotNone(created_file)
        self.assertTrue(created_file.exists())

        orig_dev = self.interface._expected_cache_dev
        orig_ino = self.interface._expected_cache_ino
        orig_uid = self.interface._expected_cache_uid

        try:
            # 1. Uninitialized dev=0, ino=0 fails closed
            self.interface._expected_cache_dev = 0
            self.interface._expected_cache_ino = 0
            cleaned_zero = self.interface.retry_failed_cleanups()
            self.assertEqual(cleaned_zero, 0)
            self.assertTrue(created_file.exists())
            self.assertIn(created_file, self.interface.failed_cleanup_paths)

            # 2. Uninitialized uid=-1 fails closed
            self.interface._expected_cache_dev = orig_dev
            self.interface._expected_cache_ino = orig_ino
            self.interface._expected_cache_uid = -1
            cleaned_uid = self.interface.retry_failed_cleanups()
            self.assertEqual(cleaned_uid, 0)
            self.assertTrue(created_file.exists())
            self.assertIn(created_file, self.interface.failed_cleanup_paths)
        finally:
            self.interface._expected_cache_dev = orig_dev
            self.interface._expected_cache_ino = orig_ino
            self.interface._expected_cache_uid = orig_uid
            if created_file.exists():
                created_file.unlink()

    # =========================================================================
    # 15. Binary Short-Write, Zero-Byte Progress & Overwrite Safety (GAP-9.2-3)
    # =========================================================================

    def test_short_write_handling_completes_all_bytes(self) -> None:
        """Verify _write_all loop continues until all bytes are written across short writes."""
        target_file = self.workspace / "short_write.png"
        test_bytes = b"0123456789ABCDEF" * 16  # 256 bytes

        real_os_write = os.write
        call_count = 0

        def chunked_write(fd: int, data: Union[bytes, memoryview]) -> int:
            nonlocal call_count
            call_count += 1
            # Write only up to 32 bytes per call to simulate short writes
            to_write = bytes(data[:32])
            return real_os_write(fd, to_write)

        with patch("os.write", side_effect=chunked_write):
            res = self.safe_file_ops.write_binary_file(target_file, test_bytes)

        self.assertTrue(res.success)
        self.assertGreater(call_count, 1)
        self.assertEqual(target_file.read_bytes(), test_bytes)

    def test_zero_byte_write_progress_treated_as_failure(self) -> None:
        """Verify zero-byte write progress raises failure and cleans up partial file."""
        target_file = self.workspace / "zero_progress.png"
        test_bytes = b"SOME_DATA_TO_WRITE"

        with patch("os.write", return_value=0):
            res = self.safe_file_ops.write_binary_file(target_file, test_bytes)

        self.assertFalse(res.success)
        self.assertIn("Zero-byte progress", res.error)
        # Partial file must not exist
        self.assertFalse(target_file.exists())

    def test_temp_image_short_write_handling(self) -> None:
        """Verify create_temp_image_file handles short writes and writes all bytes."""
        valid_png = _make_test_image("PNG", size=(64, 64))
        real_os_write = os.write
        call_count = 0

        def chunked_write(fd: int, data: Union[bytes, memoryview]) -> int:
            nonlocal call_count
            call_count += 1
            to_write = bytes(data[:64])
            return real_os_write(fd, to_write)

        with patch("os.write", side_effect=chunked_write):
            temp_path = self.interface.create_temp_image_file(valid_png, suffix=".png")

        try:
            self.assertTrue(temp_path.exists())
            self.assertGreater(call_count, 1)
            self.assertEqual(temp_path.read_bytes(), valid_png)
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def test_temp_image_zero_byte_write_progress_fails_and_cleans_up(self) -> None:
        """Verify zero-byte progress in create_temp_image_file raises OSError and removes temp file."""
        valid_png = _make_test_image("PNG")

        with patch("os.write", return_value=0):
            with self.assertRaises(OSError) as ctx:
                self.interface.create_temp_image_file(valid_png, suffix=".png")
            self.assertIn("Zero-byte progress", str(ctx.exception))

        # Ensure no orphaned temp files left in cache dir
        orphans = list(self.cache_dir.glob("tom_vis_*"))
        self.assertEqual(len(orphans), 0)

    def test_safe_overwrite_failure_preserves_original_file(self) -> None:
        """Verify failed overwrite does not leave original file truncated or corrupted."""
        target_file = self.workspace / "critical_original.png"
        original_content = _make_test_image("PNG", color="green")

        # Initial write
        res_init = self.safe_file_ops.write_binary_file(target_file, original_content, overwrite=False)
        self.assertTrue(res_init.success)
        self.assertEqual(target_file.read_bytes(), original_content)

        # Overwrite fails midway during os.write
        new_content = _make_test_image("PNG", color="red")
        test_cb = create_test_confirmation_callback(self.permission_mgr)
        with patch("os.write", side_effect=OSError("Disk write failed midway")):
            res_fail = self.safe_file_ops.write_binary_file(
                target_file,
                new_content,
                overwrite=True,
                confirm_callback=test_cb,
            )

        self.assertFalse(res_fail.success)
        self.assertIn("Disk write failed midway", res_fail.error)
        # The original file must NOT be truncated or corrupted
        self.assertTrue(target_file.exists())
        self.assertEqual(target_file.read_bytes(), original_content)


if __name__ == "__main__":
    unittest.main()
