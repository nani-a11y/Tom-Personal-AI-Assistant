"""Safe local file operations for Tom.

Enforces:
- Strict directory boundaries (defaults to dedicated ~/.openjarvis/workspace and cwd, never full $HOME).
- Path traversal prevention.
- Protection of user startup scripts (.bashrc, .profile, .zshrc), .ssh/*, .gitconfig, and autostart files.
- Symlink escapes and TOCTOU race condition prevention via os.O_NOFOLLOW.
- Sensitive credential and secret file blocking.
- Confirmation gates for deletion and overwrite protection.
- Safe read size limits (no memory bloat).
- Non-root UID enforcement.
"""

from __future__ import annotations

import errno
import logging
import os
import secrets
import shutil
import stat as stat_mod
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Union

from openjarvis.automation.permissions import ActionType, HumanInteractiveToken, PermissionManager
from openjarvis.core.config import load_config
from openjarvis.security.file_policy import is_sensitive_file
from openjarvis.security.root_check import ensure_non_root

logger = logging.getLogger(__name__)

# Absolute system paths that must NEVER be accessed, even if inside an allowed directory
FORBIDDEN_PREFIXES = (
    "/etc",
    "/root",
    "/sys",
    "/proc",
    "/dev",
    "/boot",
    "/bin",
    "/sbin",
    "/usr/bin",
    "/usr/sbin",
)

# Protected configuration, shell startup, and authentication filenames
PROTECTED_FILENAMES = {
    ".bashrc",
    ".bash_profile",
    ".bash_login",
    ".bash_logout",
    ".profile",
    ".zshrc",
    ".zprofile",
    ".zshenv",
    ".zlogin",
    ".zlogout",
    ".cshrc",
    ".tcshrc",
    ".kshrc",
    ".gitconfig",
    ".gitmodules",
    ".pam_environment",
    ".xprofile",
    ".xinitrc",
    ".xsession",
    "authorized_keys",
    "known_hosts",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
}

# Maximum file read limit: 1 MB text, 10 MB binary/image
MAX_READ_BYTES = 1_048_576
MAX_READ_LINES = 1_000
MAX_BINARY_READ_BYTES = 10 * 1024 * 1024  # 10 MB limit for binary files / images


@dataclass(slots=True)
class FileOperationResult:
    """Standard result structure for file operations."""

    success: bool
    path: str
    action: str
    message: str = ""
    content: str = ""
    binary_content: Optional[bytes] = None
    entries: List[Dict[str, Any]] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "path": self.path,
            "action": self.action,
            "message": self.message,
            "content": self.content,
            "has_binary": self.binary_content is not None,
            "binary_size_bytes": len(self.binary_content) if self.binary_content is not None else 0,
            "entries": self.entries,
            "error": self.error,
        }


def is_protected_file(path_obj: Path) -> tuple[bool, str]:
    """Check if the given path is a protected user startup, shell, or auth file."""
    name = path_obj.name.lower()
    if name in PROTECTED_FILENAMES:
        return True, f"Target '{name}' is a protected configuration or startup file."

    # Check for SSH directory components
    parts = [p.lower() for p in path_obj.parts]
    if ".ssh" in parts:
        return True, "Access to .ssh directory or its contents is strictly prohibited."

    # Check for autostart directories (.config/autostart)
    for i in range(len(parts) - 1):
        if parts[i] == ".config" and parts[i + 1] == "autostart":
            return True, "Access to desktop autostart configurations is strictly prohibited."

    return False, ""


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


class SafeFileOperations:
    """Controlled, safe local filesystem manager for Tom."""

    def __init__(
        self,
        allowed_dirs: Optional[List[Union[str, Path]]] = None,
        permission_manager: Optional[PermissionManager] = None,
    ) -> None:
        ensure_non_root("SafeFileOperations")
        self.permission_mgr = permission_manager or PermissionManager()

        # Resolve allowed directories
        dirs_to_use: List[Path] = []
        if allowed_dirs:
            for d in allowed_dirs:
                dirs_to_use.append(Path(d).expanduser().resolve())
        else:
            try:
                cfg = load_config()
                cfg_dirs = getattr(cfg.security, "allowed_dirs", [])
                if cfg_dirs:
                    for d in cfg_dirs:
                        dirs_to_use.append(Path(d).expanduser().resolve())
            except Exception:
                pass

        if not dirs_to_use:
            # Default to dedicated workspace; only add cwd if NOT home, root, or parent of home
            workspace = (Path.home() / ".openjarvis" / "workspace").resolve()
            workspace.mkdir(parents=True, exist_ok=True)
            dirs_to_use = [workspace]
            cwd = Path.cwd().resolve()
            home = Path.home().resolve()
            root = Path("/").resolve()
            if (
                cwd != home
                and cwd != root
                and not home.is_relative_to(cwd)
                and cwd != Path("/root").resolve()
                and cwd != Path("/home").resolve()
            ):
                dirs_to_use.append(cwd)

        self.allowed_dirs: List[Path] = dirs_to_use

    def _resolve_and_validate(
        self,
        raw_path: Union[str, Path],
        disallow_symlinks: bool = True,
    ) -> tuple[Optional[Path], Optional[str]]:
        """Validate and resolve path against directory allowlist, forbidden prefixes, and protected files.

        Strictly rejects symbolic link inputs and intermediate symlinks to prevent target manipulation.
        """
        if not raw_path or not str(raw_path).strip():
            return None, "Empty path provided."

        try:
            path_obj = Path(raw_path).expanduser()
            if not path_obj.is_absolute():
                base = self.allowed_dirs[0] if self.allowed_dirs else Path.cwd().resolve()
                path_obj = base / path_obj
            resolved = path_obj.resolve()
        except Exception as exc:
            return None, f"Invalid path syntax: {exc}"

        resolved_str = str(resolved)
        path_str = str(path_obj)

        # 1. Check forbidden system prefixes (both unresolved path and resolved target)
        for forbidden in FORBIDDEN_PREFIXES:
            if resolved_str == forbidden or resolved_str.startswith(f"{forbidden}/"):
                return None, f"Access denied: System path '{resolved_str}' is forbidden."
            if path_str == forbidden or path_str.startswith(f"{forbidden}/"):
                return None, f"Access denied: System path '{path_str}' is forbidden."

        # 2. Check path traversal / boundary (both path_obj and resolved must be within allowed_dirs)
        is_allowed = False
        for allowed in self.allowed_dirs:
            try:
                if (resolved == allowed or resolved.is_relative_to(allowed)) and (path_obj == allowed or path_obj.is_relative_to(allowed)):
                    is_allowed = True
                    break
            except Exception:
                pass

        if not is_allowed:
            return None, f"Access denied: Path '{resolved_str}' is outside permitted directories."

        # 3. Check protected startup and config files (both the given path and resolved target)
        prot, reason = is_protected_file(path_obj)
        if prot:
            return None, f"Access denied: {reason}"

        prot_resolved, reason_res = is_protected_file(resolved)
        if prot_resolved:
            return None, f"Access denied: {reason_res}"

        # 4. Check sensitive file policy (credentials, keys, passwords)
        if is_sensitive_file(resolved) or is_sensitive_file(path_obj):
            return None, f"Access denied: '{resolved.name}' is classified as a sensitive credential file."

        # 5. Intermediate directory symlink verification
        for allowed in self.allowed_dirs:
            if path_obj.is_relative_to(allowed):
                check_p = path_obj.parent
                while check_p != allowed and check_p != check_p.parent:
                    if check_p.is_symlink():
                        return None, f"Access denied: Path contains intermediate symbolic link '{check_p.name}'."
                    check_p = check_p.parent

        # 6. Reject direct symbolic link leaf inputs
        if disallow_symlinks and path_obj.is_symlink():
            return None, f"Access denied: Target '{path_obj.name}' is a symbolic link (symlink operations disallowed)."

        return path_obj, None

    @contextmanager
    def _open_parent_dirfd(self, path: Path) -> Generator[tuple[int, str], None, None]:
        """Open intermediate directories using descriptor-relative O_DIRECTORY | O_NOFOLLOW.

        Yields (parent_dir_fd, leaf_name). This prevents TOCTOU symlink races where
        an attacker swaps an intermediate directory with a symlink after validation.
        """
        matching_root: Optional[Path] = None
        for allowed in self.allowed_dirs:
            try:
                if path.is_relative_to(allowed):
                    matching_root = allowed
                    break
            except Exception:
                pass

        if not matching_root:
            raise PermissionError(f"Path '{path}' is not within any allowed directory.")

        rel = path.relative_to(matching_root)
        parts = rel.parts
        if not parts:
            raise ValueError("Target path cannot be the root directory itself.")

        leaf_name = parts[-1]
        dir_parts = parts[:-1]

        open_fds: List[int] = []
        try:
            # Open allowed root directory
            root_flags = os.O_RDONLY | os.O_DIRECTORY
            curr_fd = os.open(str(matching_root), root_flags)
            open_fds.append(curr_fd)

            # Traverse directory components with O_NOFOLLOW
            nofollow_flag = getattr(os, "O_NOFOLLOW", 0)
            comp_flags = os.O_RDONLY | os.O_DIRECTORY | nofollow_flag
            for part in dir_parts:
                next_fd = os.open(part, comp_flags, dir_fd=curr_fd)
                open_fds.append(next_fd)
                curr_fd = next_fd

            yield curr_fd, leaf_name
        finally:
            for fd in reversed(open_fds):
                try:
                    os.close(fd)
                except OSError:
                    pass

    def list_directory(self, target_dir: Union[str, Path], max_entries: int = 100) -> FileOperationResult:
        """List files and subdirectories safely."""
        path, err = self._resolve_and_validate(target_dir)
        if err or path is None:
            return FileOperationResult(success=False, path=str(target_dir), action="list", error=err or "Invalid path")

        if not path.exists():
            return FileOperationResult(success=False, path=str(path), action="list", error="Directory does not exist.")

        if not path.is_dir():
            return FileOperationResult(success=False, path=str(path), action="list", error="Target is a file, not a directory.")

        decision = self.permission_mgr.evaluate(ActionType.FILE_LIST, str(path))
        if not self.permission_mgr.authorize(decision):
            return FileOperationResult(success=False, path=str(path), action="list", error="Permission denied.")

        try:
            entries: List[Dict[str, Any]] = []
            for item in sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
                # Skip sensitive or protected files in listings
                if is_sensitive_file(item) or is_protected_file(item)[0]:
                    continue
                try:
                    stat = item.stat()
                    entries.append({
                        "name": item.name,
                        "is_dir": item.is_dir(),
                        "size_bytes": stat.st_size if item.is_file() else None,
                    })
                except (PermissionError, FileNotFoundError):
                    continue
                if len(entries) >= max_entries:
                    break

            msg = f"Found {len(entries)} items in '{path}'"
            return FileOperationResult(success=True, path=str(path), action="list", message=msg, entries=entries)
        except Exception as exc:
            return FileOperationResult(success=False, path=str(path), action="list", error=str(exc))

    def create_directory(self, target_dir: Union[str, Path]) -> FileOperationResult:
        """Create a directory, including parents, safely."""
        path, err = self._resolve_and_validate(target_dir)
        if err or path is None:
            return FileOperationResult(success=False, path=str(target_dir), action="mkdir", error=err or "Invalid path")

        if path.exists():
            if path.is_dir():
                return FileOperationResult(success=True, path=str(path), action="mkdir", message="Directory already exists.")
            return FileOperationResult(success=False, path=str(path), action="mkdir", error="A file already exists with this name.")

        decision = self.permission_mgr.evaluate(ActionType.DIR_CREATE, str(path))
        if not self.permission_mgr.authorize(decision):
            return FileOperationResult(success=False, path=str(path), action="mkdir", error="Permission denied.")

        try:
            path.mkdir(parents=True, exist_ok=True)
            return FileOperationResult(success=True, path=str(path), action="mkdir", message=f"Created folder '{path.name}'.")
        except Exception as exc:
            return FileOperationResult(success=False, path=str(path), action="mkdir", error=str(exc))

    def read_file(
        self,
        target_file: Union[str, Path],
        max_lines: Optional[int] = None,
    ) -> FileOperationResult:
        """Read text file contents safely with O_NOFOLLOW and size limits."""
        path, err = self._resolve_and_validate(target_file)
        if err or path is None:
            return FileOperationResult(success=False, path=str(target_file), action="read", error=err or "Invalid path")

        if not path.exists():
            return FileOperationResult(success=False, path=str(path), action="read", error="File not found.")

        if not path.is_file():
            return FileOperationResult(success=False, path=str(path), action="read", error="Target is a directory, not a file.")

        decision = self.permission_mgr.evaluate(ActionType.FILE_READ, str(path))
        if not self.permission_mgr.authorize(decision):
            return FileOperationResult(success=False, path=str(path), action="read", error="Permission denied.")

        try:
            # Prevent following symlinks and TOCTOU races with descriptor-relative O_NOFOLLOW
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
            try:
                with self._open_parent_dirfd(path) as (parent_fd, leaf_name):
                    fd = os.open(leaf_name, flags, dir_fd=parent_fd)
            except OSError as oerr:
                if oerr.errno in (errno.ELOOP, getattr(errno, "EMLINK", 31)):
                    return FileOperationResult(
                        success=False,
                        path=str(path),
                        action="read",
                        error="Access denied: Cannot read through symbolic link (O_NOFOLLOW enforced).",
                    )
                raise

            with os.fdopen(fd, "r", encoding="utf-8", errors="replace") as f:
                stat = os.fstat(fd)
                size = stat.st_size
                if size > MAX_READ_BYTES:
                    return FileOperationResult(
                        success=False,
                        path=str(path),
                        action="read",
                        error=f"File exceeds maximum read size ({size} > {MAX_READ_BYTES} bytes).",
                    )

                lines_limit = max_lines or MAX_READ_LINES
                content_lines: List[str] = []
                for idx, line in enumerate(f):
                    if idx >= lines_limit:
                        break
                    content_lines.append(line)

            text = "".join(content_lines)
            return FileOperationResult(
                success=True,
                path=str(path),
                action="read",
                content=text,
                message=f"Read {len(content_lines)} lines ({len(text)} characters).",
            )
        except Exception as exc:
            return FileOperationResult(success=False, path=str(path), action="read", error=str(exc))

    def write_file(
        self,
        target_file: Union[str, Path],
        content: str,
        mode: str = "write",
        overwrite: bool = False,
        confirm_callback: Optional[Callable[..., Any]] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
    ) -> FileOperationResult:
        """Write content to file with O_NOFOLLOW, overwrite protection, and directory boundary checks."""
        path, err = self._resolve_and_validate(target_file)
        if err or path is None:
            return FileOperationResult(success=False, path=str(target_file), action="write", error=err or "Invalid path")

        if path.is_dir():
            return FileOperationResult(success=False, path=str(path), action="write", error="Target is a directory.")

        exists = path.exists()
        if exists and mode == "write" and not overwrite:
            return FileOperationResult(
                success=False,
                path=str(path),
                action="write",
                error=f"File '{path.name}' already exists. Overwrite not permitted without confirmation.",
            )

        decision = self.permission_mgr.evaluate(
            ActionType.FILE_WRITE,
            str(path),
            details={"overwrite": overwrite, "target_exists": exists},
        )
        if not self.permission_mgr.authorize(
            decision,
            confirm_callback=confirm_callback,
            interactive_token=interactive_token,
        ):
            return FileOperationResult(success=False, path=str(path), action="write", error="Permission denied or cancelled.")

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            nofollow_flag = getattr(os, "O_NOFOLLOW", 0)

            if mode == "write":
                if overwrite:
                    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | nofollow_flag
                else:
                    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow_flag
            elif mode == "append":
                flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | nofollow_flag
            else:
                return FileOperationResult(success=False, path=str(path), action="write", error=f"Invalid mode '{mode}'.")

            try:
                with self._open_parent_dirfd(path) as (parent_fd, leaf_name):
                    fd = os.open(leaf_name, flags, 0o600, dir_fd=parent_fd)
            except OSError as oerr:
                if oerr.errno in (errno.ELOOP, getattr(errno, "EMLINK", 31)):
                    return FileOperationResult(
                        success=False,
                        path=str(path),
                        action="write",
                        error="Access denied: Cannot write through symbolic link (O_NOFOLLOW enforced).",
                    )
                raise

            with os.fdopen(fd, "w" if mode == "write" else "a", encoding="utf-8") as f:
                f.write(content)

            act_verb = "Overwrote" if (exists and mode == "write") else ("Appended to" if mode == "append" else "Created")
            return FileOperationResult(
                success=True,
                path=str(path),
                action="write",
                message=f"{act_verb} file '{path.name}'.",
            )
        except Exception as exc:
            return FileOperationResult(success=False, path=str(path), action="write", error=str(exc))

    def read_binary_file(
        self,
        target_file: Union[str, Path],
        max_bytes: int = MAX_BINARY_READ_BYTES,
    ) -> FileOperationResult:
        """Read raw binary file safely using descriptor-relative O_NOFOLLOW and size limits."""
        path, err = self._resolve_and_validate(target_file)
        if err or path is None:
            return FileOperationResult(success=False, path=str(target_file), action="read_binary", error=err or "Invalid path")

        if not path.exists():
            return FileOperationResult(success=False, path=str(path), action="read_binary", error="File not found.")

        if not path.is_file():
            return FileOperationResult(success=False, path=str(path), action="read_binary", error="Target is a directory, not a file.")

        decision = self.permission_mgr.evaluate(ActionType.FILE_READ, str(path), details={"is_binary": True})
        if not self.permission_mgr.authorize(decision):
            return FileOperationResult(success=False, path=str(path), action="read_binary", error="Permission denied.")

        try:
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
            try:
                with self._open_parent_dirfd(path) as (parent_fd, leaf_name):
                    fd = os.open(leaf_name, flags, dir_fd=parent_fd)
            except OSError as oerr:
                if oerr.errno in (errno.ELOOP, getattr(errno, "EMLINK", 31)):
                    return FileOperationResult(
                        success=False,
                        path=str(path),
                        action="read_binary",
                        error="Access denied: Cannot read through symbolic link (O_NOFOLLOW enforced).",
                    )
                raise

            try:
                stat = os.fstat(fd)
                if not stat_mod.S_ISREG(stat.st_mode):
                    return FileOperationResult(
                        success=False,
                        path=str(path),
                        action="read_binary",
                        error="Target is not a regular file.",
                    )
                size = stat.st_size
                if size > max_bytes:
                    return FileOperationResult(
                        success=False,
                        path=str(path),
                        action="read_binary",
                        error=f"File exceeds maximum read size ({size} > {max_bytes} bytes).",
                    )
                data = os.read(fd, max_bytes + 1)
                if len(data) > max_bytes:
                    return FileOperationResult(
                        success=False,
                        path=str(path),
                        action="read_binary",
                        error=f"File exceeds maximum read size ({len(data)} > {max_bytes} bytes).",
                    )
            finally:
                os.close(fd)

            return FileOperationResult(
                success=True,
                path=str(path),
                action="read_binary",
                binary_content=data,
                message=f"Read {len(data)} binary bytes from '{path.name}'.",
            )
        except Exception as exc:
            return FileOperationResult(success=False, path=str(path), action="read_binary", error=str(exc))

    def write_binary_file(
        self,
        target_file: Union[str, Path],
        data: Union[bytes, bytearray],
        overwrite: bool = False,
        max_bytes: int = MAX_BINARY_READ_BYTES,
        confirm_callback: Optional[Callable[..., Any]] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
    ) -> FileOperationResult:
        """Write binary data safely using descriptor-relative O_NOFOLLOW and 0o600 permissions."""
        if not isinstance(data, (bytes, bytearray)):
            return FileOperationResult(
                success=False,
                path=str(target_file),
                action="write_binary",
                error=f"Binary data must be bytes or bytearray, got {type(data).__name__}.",
            )
        if len(data) == 0:
            return FileOperationResult(
                success=False,
                path=str(target_file),
                action="write_binary",
                error="Binary data is empty.",
            )
        if len(data) > max_bytes:
            return FileOperationResult(
                success=False,
                path=str(target_file),
                action="write_binary",
                error=f"Binary data exceeds maximum size ({len(data)} > {max_bytes} bytes).",
            )

        path, err = self._resolve_and_validate(target_file)
        if err or path is None:
            return FileOperationResult(success=False, path=str(target_file), action="write_binary", error=err or "Invalid path")

        if path.is_dir():
            return FileOperationResult(success=False, path=str(path), action="write_binary", error="Target is a directory.")

        exists = path.exists()
        if exists and not overwrite:
            return FileOperationResult(
                success=False,
                path=str(path),
                action="write_binary",
                error=f"File '{path.name}' already exists. Overwrite not permitted without confirmation.",
            )

        decision = self.permission_mgr.evaluate(
            ActionType.FILE_WRITE,
            str(path),
            details={"overwrite": overwrite, "target_exists": exists, "is_binary": True},
        )
        if not self.permission_mgr.authorize(
            decision,
            confirm_callback=confirm_callback,
            interactive_token=interactive_token,
        ):
            return FileOperationResult(success=False, path=str(path), action="write_binary", error="Permission denied or cancelled.")

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            nofollow_flag = getattr(os, "O_NOFOLLOW", 0)

            with self._open_parent_dirfd(path) as (parent_fd, leaf_name):
                if exists:
                    # Safe atomic overwrite: write to a temporary file in the same parent dirfd,
                    # then atomically replace leaf_name upon complete write success.
                    # This prevents leaving the original file truncated or corrupted on write failure.
                    tmp_name = f".tmp_{secrets.token_hex(8)}_{leaf_name}"
                    tmp_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow_flag
                    fd = os.open(tmp_name, tmp_flags, 0o600, dir_fd=parent_fd)
                    write_succeeded = False
                    try:
                        _write_all(fd, data)
                        write_succeeded = True
                    finally:
                        os.close(fd)
                        if not write_succeeded:
                            try:
                                os.unlink(tmp_name, dir_fd=parent_fd)
                            except (OSError, TypeError):
                                pass

                    try:
                        os.replace(tmp_name, leaf_name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
                    except (TypeError, NotImplementedError):
                        os.replace(path.parent / tmp_name, path)
                else:
                    # New file creation: write directly with O_EXCL; unlink on failure
                    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow_flag
                    fd = os.open(leaf_name, flags, 0o600, dir_fd=parent_fd)
                    write_succeeded = False
                    try:
                        _write_all(fd, data)
                        write_succeeded = True
                    finally:
                        os.close(fd)
                        if not write_succeeded:
                            try:
                                os.unlink(leaf_name, dir_fd=parent_fd)
                            except (OSError, TypeError):
                                pass

            act_verb = "Overwrote" if exists else "Created"
            return FileOperationResult(
                success=True,
                path=str(path),
                action="write_binary",
                message=f"{act_verb} binary file '{path.name}' ({len(data)} bytes).",
            )
        except Exception as exc:
            return FileOperationResult(success=False, path=str(path), action="write_binary", error=str(exc))

    def move_file(
        self,
        source: Union[str, Path],
        destination: Union[str, Path],
        overwrite: bool = False,
        confirm_callback: Optional[Callable[..., Any]] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
    ) -> FileOperationResult:
        """Move or rename a file safely."""
        src_path, src_err = self._resolve_and_validate(source)
        if src_err or src_path is None:
            return FileOperationResult(success=False, path=str(source), action="move", error=src_err or "Invalid source")

        dst_path, dst_err = self._resolve_and_validate(destination)
        if dst_err or dst_path is None:
            return FileOperationResult(success=False, path=str(destination), action="move", error=dst_err or "Invalid destination")

        if not src_path.exists():
            return FileOperationResult(success=False, path=str(src_path), action="move", error="Source file not found.")

        dst_exists = dst_path.exists()
        if dst_exists and not overwrite:
            return FileOperationResult(
                success=False,
                path=str(dst_path),
                action="move",
                error=f"Destination '{dst_path.name}' already exists. Overwrite not permitted without confirmation.",
            )

        decision = self.permission_mgr.evaluate(
            ActionType.FILE_MOVE,
            f"{src_path} -> {dst_path}",
            details={"dst_exists": dst_exists},
        )
        if not self.permission_mgr.authorize(
            decision,
            confirm_callback=confirm_callback,
            interactive_token=interactive_token,
        ):
            return FileOperationResult(success=False, path=str(src_path), action="move", error="Permission denied or cancelled.")

        try:
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src_path), str(dst_path))
            return FileOperationResult(
                success=True,
                path=str(dst_path),
                action="move",
                message=f"Moved '{src_path.name}' to '{dst_path}'.",
            )
        except Exception as exc:
            return FileOperationResult(success=False, path=str(src_path), action="move", error=str(exc))

    def delete_file(
        self,
        target_file: Union[str, Path],
        confirm: bool = False,
        confirm_callback: Optional[Callable[..., Any]] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
    ) -> FileOperationResult:
        """Delete a file ONLY with explicit user confirmation and without following symlinks."""
        path, err = self._resolve_and_validate(target_file)
        if err or path is None:
            return FileOperationResult(success=False, path=str(target_file), action="delete", error=err or "Invalid path")

        if not path.exists() and not path.is_symlink():
            return FileOperationResult(success=False, path=str(path), action="delete", error="File not found.")

        if path.is_dir() and not path.is_symlink():
            return FileOperationResult(
                success=False,
                path=str(path),
                action="delete",
                error="Target is a directory. Recursive directory deletion is disallowed.",
            )

        decision = self.permission_mgr.evaluate(ActionType.FILE_DELETE, str(path))
        if not self.permission_mgr.authorize(
            decision,
            confirm_callback=confirm_callback,
            explicit_confirm=confirm,
            interactive_token=interactive_token,
        ):
            return FileOperationResult(
                success=False,
                path=str(path),
                action="delete",
                error="Action denied: File deletion requires explicit user confirmation.",
            )

        try:
            with self._open_parent_dirfd(path) as (parent_fd, leaf_name):
                # Verify leaf is not a symlink at the descriptor level
                st = os.stat(leaf_name, dir_fd=parent_fd, follow_symlinks=False)
                if stat_mod.S_ISLNK(st.st_mode):
                    return FileOperationResult(
                        success=False,
                        path=str(path),
                        action="delete",
                        error="Access denied: Target is a symbolic link.",
                    )
                os.unlink(leaf_name, dir_fd=parent_fd)
            return FileOperationResult(success=True, path=str(path), action="delete", message=f"Permanently deleted '{path.name}'.")
        except OSError as oerr:
            if oerr.errno in (errno.ELOOP, getattr(errno, "EMLINK", 31)):
                return FileOperationResult(
                    success=False,
                    path=str(path),
                    action="delete",
                    error="Access denied: Cannot delete through symbolic link (O_NOFOLLOW enforced).",
                )
            return FileOperationResult(success=False, path=str(path), action="delete", error=str(oerr))
        except Exception as exc:
            return FileOperationResult(success=False, path=str(path), action="delete", error=str(exc))


__all__ = [
    "FORBIDDEN_PREFIXES",
    "FileOperationResult",
    "MAX_BINARY_READ_BYTES",
    "PROTECTED_FILENAMES",
    "SafeFileOperations",
    "is_protected_file",
]
