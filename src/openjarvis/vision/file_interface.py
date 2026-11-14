"""Safe binary file interface and temporary image handling for Tom / OpenJarvis vision.

Enforces:
1. Reusable filesystem security via SafeFileOperations (descriptor-relative O_NOFOLLOW,
   directory boundary enforcement, intermediate symlink detection, sensitive file blocking).
2. Dedicated controlled temporary directory (~/.openjarvis/cache/vision/) with mode 0o700.
3. Cryptographically unpredictable temporary filenames with mode 0o600.
4. Input validation (type, size <= 10 MB, and magic-byte format verification) before writing.
5. Guaranteed prompt cleanup on success, exceptions, and CancellationToken cancellation.
6. Strict permission boundaries:
   - Camera access strictly requires explicit affirmative user confirmation.
   - Screen capture strictly requires direct, verified user request (no background capture).
   - No raw image bytes or base64 payloads leaked to logs or long-term memory.
"""

from __future__ import annotations

import errno
import logging
import os
import secrets
import stat as stat_mod
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Generator, Optional, Union

if sys.platform != "win32":
    import fcntl

from openjarvis.automation.file_ops import SafeFileOperations
from openjarvis.automation.permissions import (
    ActionTier,
    ActionType,
    PermissionDecision,
    PermissionManager,
)
from openjarvis.security.root_check import ensure_non_root
from openjarvis.speech.interruption import CancellationToken, InterruptionError
from openjarvis.vision.processor import (
    ImageProcessor,
    ImageValidationError,
    MAX_RAW_INPUT_BYTES,
    ProcessedImage,
    detect_image_format,
)

logger = logging.getLogger(__name__)

# Default vision temporary cache directory
DEFAULT_VISION_CACHE_DIR = Path.home() / ".openjarvis" / "cache" / "vision"

# Approved image file suffixes
APPROVED_IMAGE_SUFFIXES = {
    "PNG": ".png",
    "JPEG": ".jpg",
    "WEBP": ".webp",
    "GIF": ".gif",
}
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


def sanitize_image_log(data: Union[bytes, bytearray, str, ProcessedImage]) -> str:
    """Format safe log representation without leaking raw image bytes or base64 payloads."""
    if isinstance(data, (bytes, bytearray)):
        return f"[IMAGE_DATA_REDACTED len={len(data)}]"
    if isinstance(data, ProcessedImage):
        return (
            f"[PROCESSED_IMAGE {data.format} {data.width}x{data.height} "
            f"size_bytes={data.size_bytes} orig={data.original_format}]"
        )
    if isinstance(data, str):
        # Truncate strings and redact potential base64 strings
        if len(data) > 64:
            return f"[IMAGE_STRING_REDACTED len={len(data)}]"
        return data
    return "[IMAGE_DATA_REDACTED]"


def _write_all(fd: int, data: Union[bytes, bytearray, memoryview]) -> int:
    """Reliably write all bytes to a file descriptor, handling short writes and EINTR.

    Raises OSError if zero progress is made or an invalid write occurs.
    """
    view = memoryview(data)
    total_len = len(view)
    offset = 0
    while offset < total_len:
        try:
            n = os.write(fd, view[offset:])
        except InterruptedError:
            continue
        except OSError as exc:
            if exc.errno == errno.EINTR:
                continue
            raise
        if n <= 0:
            raise OSError(errno.EIO, f"Zero-byte progress during write (wrote {offset}/{total_len} bytes)")
        offset += n
    return offset


class ImageCleanupError(OSError):
    """Raised when an ephemeral vision temporary image cannot be deleted."""

    def __init__(
        self,
        message: str,
        path: Path,
        original_error: Optional[BaseException] = None,
    ) -> None:
        super().__init__(message)
        self.path = path
        self.original_error = original_error


class SafeImageFileInterface:
    """Secure boundary for temporary image files, workspace image reads, and vision permissions."""

    def __init__(
        self,
        cache_dir: Optional[Union[str, Path]] = None,
        safe_file_ops: Optional[SafeFileOperations] = None,
        permission_manager: Optional[PermissionManager] = None,
        processor: Optional[ImageProcessor] = None,
        max_raw_bytes: int = MAX_RAW_INPUT_BYTES,
    ) -> None:
        ensure_non_root("SafeImageFileInterface")
        self.permission_mgr = permission_manager or PermissionManager()
        self.safe_file_ops = safe_file_ops or SafeFileOperations(permission_manager=self.permission_mgr)
        self.processor = processor or ImageProcessor()
        self.max_raw_bytes = max_raw_bytes
        self._failed_cleanups: dict[Path, tuple[int, int]] = {}
        self._expected_cache_dev: int = 0
        self._expected_cache_ino: int = 0
        self._expected_cache_uid: int = -1

        # Configure and initialize dedicated cache directory
        raw_cache = Path(cache_dir).expanduser() if cache_dir is not None else DEFAULT_VISION_CACHE_DIR
        if raw_cache.is_symlink():
            raise PermissionError(f"Temporary image cache directory '{raw_cache}' cannot be a symbolic link.")
        self.raw_cache_path = raw_cache
        self.cache_dir = raw_cache.resolve()

        self.ensure_cache_dir()
        try:
            self.cleanup_stale_temp_images(max_age_seconds=3600.0)
        except Exception as _exc:
            logger.debug("Initial stale temporary image sweep: %s", _exc)

    def ensure_cache_dir(self) -> Path:
        """Ensure dedicated temporary image cache directory exists with strict 0700 permissions and record identity."""
        if self.raw_cache_path.is_symlink() or self.cache_dir.is_symlink():
            raise PermissionError(f"Temporary image cache directory '{self.cache_dir}' cannot be a symbolic link.")

        if not self.cache_dir.exists():
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Enforce directory permissions 0700 (rwx------)
        try:
            os.chmod(self.cache_dir, 0o700)
        except OSError as exc:
            logger.warning("Could not set 0700 permissions on cache dir '%s': %s", self.cache_dir, exc)

        st = self.cache_dir.stat()
        mode = stat_mod.S_IMODE(st.st_mode)
        if mode != 0o700:
            raise PermissionError(
                f"Temporary image cache directory '{self.cache_dir}' must have mode 0700, got {oct(mode)}."
            )

        if not stat_mod.S_ISDIR(st.st_mode):
            raise PermissionError(f"Temporary image cache directory '{self.cache_dir}' is not a directory.")

        # Enforce owner UID matches the current running process UID
        current_uid = os.getuid()
        if st.st_uid != current_uid:
            raise PermissionError(
                f"Temporary image cache directory '{self.cache_dir}' owner UID mismatch: "
                f"expected {current_uid}, got {st.st_uid}."
            )

        if self.cache_dir.is_symlink():
            raise PermissionError(f"Temporary image cache directory '{self.cache_dir}' cannot be a symbolic link.")

        # Securely record expected directory identity
        self._expected_cache_dev = st.st_dev
        self._expected_cache_ino = st.st_ino
        self._expected_cache_uid = st.st_uid

        return self.cache_dir

    def create_temp_image_file(
        self,
        data: Union[bytes, bytearray],
        suffix: Optional[str] = None,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> Path:
        """Safely write binary image data to a unique temporary file with 0600 permissions.

        Enforces:
        - Input validation (bytes, non-empty, <= max_raw_bytes).
        - Magic-byte sniffing before writing (rejects non-image payloads).
        - Unpredictable filename in dedicated 0700 directory.
        - O_CREAT | O_EXCL | O_NOFOLLOW (no overwrites, no symlink traversal).
        - File permissions 0600 (rw-------).
        - Cancellation token checking before disk I/O.
        """
        if cancellation_token:
            cancellation_token.check()

        if not isinstance(data, (bytes, bytearray)):
            raise ImageValidationError(f"Image data must be bytes or bytearray, got {type(data).__name__}.")

        raw_bytes = bytes(data)
        if len(raw_bytes) == 0:
            raise ImageValidationError("Image data is empty (0 bytes).")

        if len(raw_bytes) > self.max_raw_bytes:
            raise ImageValidationError(
                f"Image data ({len(raw_bytes)} bytes) exceeds maximum allowed size ({self.max_raw_bytes} bytes)."
            )

        # Content sniffing: validates format magic bytes BEFORE writing to disk
        detected_fmt = detect_image_format(raw_bytes)
        target_suffix = suffix.lower() if suffix else APPROVED_IMAGE_SUFFIXES.get(detected_fmt, ".png")
        if target_suffix not in ALLOWED_EXTENSIONS:
            raise ImageValidationError(
                f"Invalid file suffix '{target_suffix}'. Allowed suffixes: {sorted(ALLOWED_EXTENSIONS)}"
            )

        self.ensure_cache_dir()

        # Generate unpredictable filename using cryptographic randomness
        filename = f"tom_vis_{secrets.token_hex(16)}{target_suffix}"
        temp_path = self.cache_dir / filename

        # Open and create using O_CREAT | O_EXCL | O_NOFOLLOW with 0o600 permissions
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(str(temp_path), flags, 0o600)
        except OSError as oerr:
            if oerr.errno in (errno.ELOOP, getattr(errno, "EMLINK", 31)):
                raise PermissionError(f"Cannot create temporary file through symbolic link: {temp_path}") from oerr
            raise

        write_succeeded = False
        try:
            _write_all(fd, raw_bytes)
            write_succeeded = True
        finally:
            os.close(fd)
            if not write_succeeded:
                try:
                    if temp_path.exists() or temp_path.is_symlink():
                        temp_path.unlink()
                except OSError:
                    pass

        # Enforce exact 0600 permissions
        try:
            os.chmod(temp_path, 0o600)
        except OSError:
            pass

        return temp_path

    @contextmanager
    def safe_temp_image(
        self,
        data: Union[bytes, bytearray],
        suffix: Optional[str] = None,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> Generator[Path, None, None]:
        """Context manager managing the ephemeral lifecycle of a temporary image file.

        Guarantees prompt cleanup (deletion) on:
        - Normal completion
        - Intermediate exceptions
        - Cancellation via CancellationToken

        Raises:
            ImageCleanupError: If the temporary image file cannot be deleted.
        """
        temp_path = self.create_temp_image_file(
            data,
            suffix=suffix,
            cancellation_token=cancellation_token,
        )

        # Process-safe active file protection: hold exclusive non-blocking lock during active request.
        # On POSIX/Linux platforms, fail-closed: if descriptor open or exclusive lock acquisition
        # fails, clean up the temporary file immediately and raise ImageCleanupError without yielding.
        # Note: on unsupported platforms (e.g. Windows), POSIX fcntl advisory locking is not available.
        lock_fd = -1
        open_flags = os.O_RDWR
        if hasattr(os, "O_NOFOLLOW"):
            open_flags |= os.O_NOFOLLOW

        if sys.platform != "win32":
            try:
                lock_fd = os.open(str(temp_path), open_flags)
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as lock_err:
                if lock_fd >= 0:
                    try:
                        os.close(lock_fd)
                    except OSError:
                        pass
                    lock_fd = -1
                # Fail-closed: safely clean up the created temporary file before raising
                st = None
                try:
                    if temp_path.exists() or temp_path.is_symlink():
                        try:
                            st = temp_path.stat(follow_symlinks=False)
                        except OSError:
                            pass
                        temp_path.unlink()
                except OSError as unl_err:
                    st_info = (st.st_dev, st.st_ino) if st is not None else (0, 0)
                    self._failed_cleanups[temp_path] = st_info
                    logger.error(
                        "Failed to clean up temporary file '%s' after lock failure: %s (tracked for retry)",
                        temp_path.name,
                        unl_err,
                    )
                raise ImageCleanupError(
                    f"Failed to acquire exclusive active lock on temporary image '{temp_path.name}': {lock_err}",
                    path=temp_path,
                    original_error=lock_err,
                ) from lock_err

        cleanup_exc: Optional[OSError] = None
        orig_err: Optional[BaseException] = None
        try:
            if cancellation_token:
                cancellation_token.check()
            yield temp_path
        except BaseException as exc:
            orig_err = exc
            raise
        finally:
            st = None
            try:
                if temp_path.exists() or temp_path.is_symlink():
                    try:
                        st = temp_path.stat(follow_symlinks=False)
                    except OSError:
                        pass
                    temp_path.unlink()
                    self._failed_cleanups.pop(temp_path, None)
                    logger.debug("Promptly cleaned up temporary image file: %s", temp_path.name)
            except OSError as exc:
                st_info = (st.st_dev, st.st_ino) if st is not None else (0, 0)
                self._failed_cleanups[temp_path] = st_info
                logger.error(
                    "Failed to clean up temporary image file '%s': %s (tracked for retry)",
                    temp_path.name,
                    exc,
                )
                cleanup_exc = exc
            finally:
                if lock_fd >= 0:
                    try:
                        os.close(lock_fd)
                    except OSError:
                        pass

            if cleanup_exc is not None:
                err = ImageCleanupError(
                    f"Failed to clean up temporary image file '{temp_path.name}': {cleanup_exc}",
                    temp_path,
                    original_error=orig_err,
                )
                if orig_err is not None:
                    err.__context__ = orig_err
                raise err from cleanup_exc

    def read_workspace_image(
        self,
        path: Union[str, Path],
        cancellation_token: Optional[CancellationToken] = None,
    ) -> bytes:
        """Safely read binary image file from allowed workspace reusing SafeFileOperations."""
        if cancellation_token:
            cancellation_token.check()

        res = self.safe_file_ops.read_binary_file(path, max_bytes=self.max_raw_bytes)
        if not res.success or res.binary_content is None:
            raise ImageValidationError(f"Failed to read image from workspace: {res.error}")

        if cancellation_token:
            cancellation_token.check()

        return res.binary_content

    def process_image(
        self,
        image_input: Union[bytes, bytearray, str, Path],
        preferred_format: str = "JPEG",
        cancellation_token: Optional[CancellationToken] = None,
    ) -> ProcessedImage:
        """Process an image using the secure interface without bypassing ImageProcessor validations."""
        if cancellation_token:
            cancellation_token.check()

        raw_bytes: bytes
        if isinstance(image_input, (str, Path)):
            raw_bytes = self.read_workspace_image(image_input, cancellation_token=cancellation_token)
        elif isinstance(image_input, (bytes, bytearray)):
            raw_bytes = bytes(image_input)
        else:
            raise ImageValidationError(f"Unsupported image input type: {type(image_input).__name__}")

        if cancellation_token:
            cancellation_token.check()

        return self.processor.process(raw_bytes, preferred_format=preferred_format)

    @property
    def failed_cleanup_paths(self) -> list[Path]:
        """Return a copy of paths that failed deletion."""
        return list(self._failed_cleanups.keys())

    def retry_failed_cleanups(self) -> int:
        """Attempt to delete any orphaned temporary files that previously failed cleanup.

        Guarantees:
        - Pins directory descriptor with O_RDONLY | O_DIRECTORY | O_NOFOLLOW to prevent directory swap TOCTOU.
        - Verifies directory descriptor points to expected vision cache with mode 0700.
        - Uses descriptor-relative fstatat/unlinkat (via dir_fd=cache_fd) to prevent traversal races.
        - Verifies exact filesystem device and inode before deletion to reject replacement files or symlinks.
        - Preserves tracking of failed cleanups whenever deletion cannot safely complete.
        - Reliably closes descriptors in finally blocks.
        - Redacts all image contents from logs.

        Returns:
            The number of files successfully unlinked during retry.
        """
        cleaned = 0
        cache_fd = -1
        try:
            open_flags = os.O_RDONLY | os.O_DIRECTORY
            if hasattr(os, "O_NOFOLLOW"):
                open_flags |= os.O_NOFOLLOW

            try:
                cache_fd = os.open(str(self.cache_dir), open_flags)
            except OSError as exc:
                logger.warning("Failed to open cache directory descriptor for retry cleanup: %s", exc)
                return 0

            # Inspect directory file descriptor before deletion
            try:
                dir_stat = os.fstat(cache_fd)
            except OSError as exc:
                logger.warning("Failed to fstat cache directory descriptor: %s", exc)
                return 0

            if not stat_mod.S_ISDIR(dir_stat.st_mode):
                logger.warning("Cache directory descriptor is not a directory.")
                return 0

            # Verify permissions are strictly 0700
            if (dir_stat.st_mode & 0o777) != 0o700:
                logger.warning("Cache directory descriptor permissions not 0700: %o", dir_stat.st_mode & 0o777)
                return 0

            # Verify initialized expected identity (reject uninitialized, zero, or negative expected values)
            if self._expected_cache_dev <= 0 or self._expected_cache_ino <= 0 or self._expected_cache_uid < 0:
                logger.warning(
                    "Rejecting retry cleanup: uninitialized or invalid expected cache directory identity "
                    "(dev=%s, ino=%s, uid=%s). Failing closed.",
                    self._expected_cache_dev,
                    self._expected_cache_ino,
                    self._expected_cache_uid,
                )
                return 0

            # Verify owner UID matches expected owner
            if dir_stat.st_uid != self._expected_cache_uid:
                logger.warning(
                    "Cache directory descriptor owner UID mismatch: expected %s, got %s. Rejecting cleanup.",
                    self._expected_cache_uid,
                    dir_stat.st_uid,
                )
                return 0

            # Verify exact filesystem device and inode match expected cache directory identity (reject substitution)
            if (dir_stat.st_dev, dir_stat.st_ino) != (self._expected_cache_dev, self._expected_cache_ino):
                logger.warning(
                    "Cache directory descriptor identity mismatch (directory substitution detected): "
                    "expected (dev=%s, ino=%s), got (dev=%s, ino=%s). Rejecting cleanup.",
                    self._expected_cache_dev,
                    self._expected_cache_ino,
                    dir_stat.st_dev,
                    dir_stat.st_ino,
                )
                return 0

            for path, (exp_dev, exp_ino) in list(self._failed_cleanups.items()):
                leaf_name = path.name

                # Validate leaf filename
                if not leaf_name.startswith("tom_vis_") or os.sep in leaf_name or "/" in leaf_name or ".." in leaf_name:
                    logger.warning("Rejecting retry cleanup for untrusted leaf filename: %s", leaf_name)
                    continue

                # Verify path is directly under cache_dir
                if path.parent != self.cache_dir:
                    logger.warning("Rejecting retry cleanup for path outside cache dir: %s", leaf_name)
                    continue

                try:
                    # Descriptor-relative stat with follow_symlinks=False
                    st = os.stat(leaf_name, dir_fd=cache_fd, follow_symlinks=False)

                    # Reject symlinks
                    if stat_mod.S_ISLNK(st.st_mode):
                        logger.warning("Rejecting retry cleanup for symbolic link replacement: %s", leaf_name)
                        continue

                    # Require regular file
                    if not stat_mod.S_ISREG(st.st_mode):
                        logger.warning("Rejecting retry cleanup for non-regular file: %s", leaf_name)
                        continue

                    # Verify inode and device
                    if exp_dev != 0 and exp_ino != 0 and (st.st_dev, st.st_ino) != (exp_dev, exp_ino):
                        logger.warning(
                            "Rejecting retry cleanup for replacement file '%s' (inode mismatch: %s != %s)",
                            leaf_name,
                            (st.st_dev, st.st_ino),
                            (exp_dev, exp_ino),
                        )
                        continue

                    # Descriptor-relative unlink
                    os.unlink(leaf_name, dir_fd=cache_fd)
                    self._failed_cleanups.pop(path, None)
                    cleaned += 1
                    logger.debug("Successfully cleaned up previously orphaned file: %s", leaf_name)
                except FileNotFoundError:
                    # File already gone, safe to remove tracking
                    self._failed_cleanups.pop(path, None)
                except OSError as exc:
                    logger.warning("Retry cleanup failed for '%s': %s (preserved for future retry)", leaf_name, exc)
                    # Preserve failed cleanup tracking when deletion cannot safely complete
        finally:
            if cache_fd >= 0:
                try:
                    os.close(cache_fd)
                except OSError:
                    pass

        return cleaned

    def cleanup_stale_temp_images(self, max_age_seconds: float = 3600.0) -> int:
        """Scan cache directory and safely unlink stale, orphaned temporary image files.

        Guarantees:
        - Validates dedicated cache directory ownership (UID) and permissions (0700).
        - Opens cache directory with O_RDONLY | O_DIRECTORY | O_NOFOLLOW descriptor.
        - Verifies exact filesystem device and inode to reject directory substitution.
        - Strictly inspects filenames starting with 'tom_vis_' and rejects subdirs or traversal.
        - Rejects and preserves symbolic links, non-regular files, or unexpected types without following them.
        - Never deletes actively protected files: checks OS-level lock (fcntl.flock); skips files
          locked by an active Tom process or request.
        - Preserves recent files younger than max_age_seconds unless max_age_seconds <= 0.
        - Verifies file identity immediately before deletion via fstat on open descriptor.
        - Safe descriptor-relative unlink (dir_fd=cache_fd).
        - Note: unlinking removes the directory entry from the filesystem; it does not guarantee
          physical block overwriting (no physical secure erasure claimed).

        Returns:
            The number of stale temporary files successfully cleaned up.
        """
        # Fail-closed on unsupported platforms (e.g. Windows) where reliable POSIX advisory locking is unavailable
        if sys.platform == "win32":
            logger.warning(
                "Stale temporary image sweep is disabled on Windows: reliable POSIX advisory locking is unavailable."
            )
            return 0

        cleaned_count = 0
        cache_fd = -1
        try:
            if not self.cache_dir.exists():
                return 0
            open_flags = os.O_RDONLY | os.O_DIRECTORY
            if hasattr(os, "O_NOFOLLOW"):
                open_flags |= os.O_NOFOLLOW

            try:
                cache_fd = os.open(str(self.cache_dir), open_flags)
            except OSError as exc:
                logger.warning("Failed to open cache directory descriptor for stale cleanup: %s", exc)
                return 0

            try:
                dir_stat = os.fstat(cache_fd)
            except OSError as exc:
                logger.warning("Failed to fstat cache directory descriptor: %s", exc)
                return 0

            if not stat_mod.S_ISDIR(dir_stat.st_mode):
                logger.warning("Cache directory descriptor is not a directory.")
                return 0

            if (dir_stat.st_mode & 0o777) != 0o700:
                logger.warning("Cache directory descriptor permissions not 0700: %o", dir_stat.st_mode & 0o777)
                return 0

            current_uid = os.getuid()
            if dir_stat.st_uid != current_uid or (self._expected_cache_uid >= 0 and dir_stat.st_uid != self._expected_cache_uid):
                logger.warning("Cache directory owner UID mismatch: expected %s, got %s", self._expected_cache_uid, dir_stat.st_uid)
                return 0

            if self._expected_cache_dev > 0 and (dir_stat.st_dev, dir_stat.st_ino) != (self._expected_cache_dev, self._expected_cache_ino):
                logger.warning("Cache directory substitution detected. Aborting stale cleanup.")
                return 0

            now = time.time()
            try:
                entries = os.listdir(self.cache_dir)
            except OSError as exc:
                logger.warning("Failed to list cache directory: %s", exc)
                return 0

            for leaf_name in entries:
                if not leaf_name.startswith("tom_vis_") or os.sep in leaf_name or "/" in leaf_name or ".." in leaf_name:
                    continue

                try:
                    st = os.stat(leaf_name, dir_fd=cache_fd, follow_symlinks=False)
                except OSError:
                    continue

                # Never follow or delete symlinks in stale cleanup
                if stat_mod.S_ISLNK(st.st_mode):
                    continue

                if not stat_mod.S_ISREG(st.st_mode):
                    continue

                file_age = now - st.st_mtime
                if max_age_seconds > 0 and file_age < max_age_seconds:
                    # Preserves recent files!
                    continue

                # Try opening and locking the file before deletion
                file_open_flags = os.O_RDWR
                if hasattr(os, "O_NOFOLLOW"):
                    file_open_flags |= os.O_NOFOLLOW
                file_fd = -1
                try:
                    file_fd = os.open(leaf_name, file_open_flags, dir_fd=cache_fd)
                except OSError:
                    continue

                try:
                    # Non-blocking lock check: if locked, file is in active use
                    if sys.platform != "win32":
                        try:
                            fcntl.flock(file_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except (BlockingIOError, OSError):
                            # Actively in use by another request or process! Skip!
                            continue

                    # Verify identity immediately before deletion
                    curr_st = os.fstat(file_fd)
                    if not stat_mod.S_ISREG(curr_st.st_mode) or (curr_st.st_dev, curr_st.st_ino) != (st.st_dev, st.st_ino):
                        continue

                    # Safe unlink via dir_fd
                    os.unlink(leaf_name, dir_fd=cache_fd)
                    self._failed_cleanups.pop(self.cache_dir / leaf_name, None)
                    cleaned_count += 1
                    logger.debug("Cleaned up stale temporary image file: %s", leaf_name)
                except OSError as exc:
                    logger.warning("Failed to unlink stale file '%s': %s", leaf_name, exc)
                finally:
                    if file_fd >= 0:
                        try:
                            os.close(file_fd)
                        except OSError:
                            pass
        finally:
            if cache_fd >= 0:
                try:
                    os.close(cache_fd)
                except OSError:
                    pass

        return cleaned_count

    def verify_screen_capture_permission(
        self,
        explicit_user_request: bool = False,
    ) -> PermissionDecision:
        """Evaluate permission for desktop screen capture.

        Strictly enforces:
        - Screen capture strictly requires explicit affirmative user confirmation.
        - Untrusted caller booleans cannot bypass human confirmation.
        """
        decision = self.permission_mgr.evaluate(
            ActionType.SCREEN_CAPTURE,
            "primary_screen",
            details={"target": "primary_screen"},
        )
        return decision

    def verify_camera_capture_permission(
        self,
        confirm_callback: Optional[Callable[[str], bool]] = None,
    ) -> PermissionDecision:
        """Evaluate permission for camera capture.

        Strictly enforces:
        - Camera access ALWAYS requires explicit affirmative user confirmation.
        - Never auto-authorized under any circumstances.
        """
        decision = self.permission_mgr.evaluate(
            ActionType.CAMERA_CAPTURE,
            "/dev/video0",
            details={"device": "/dev/video0"},
        )
        return decision


__all__ = [
    "ALLOWED_EXTENSIONS",
    "APPROVED_IMAGE_SUFFIXES",
    "DEFAULT_VISION_CACHE_DIR",
    "ImageCleanupError",
    "SafeImageFileInterface",
    "sanitize_image_log",
]
