"""Secure local Markdown note creation for Tom's MCP boundary.

Stores notes strictly inside ``~/.openjarvis/notes/`` using:
- Directory-descriptor (``dir_fd``) traversal with ``O_NOFOLLOW``.
- Exclusive atomic file creation (``O_CREAT | O_EXCL``) — never overwrites.
- Restrictive permissions: ``0o700`` on directories, ``0o600`` on note files.
- Fail-closed cleanup of incomplete files if write or ``fsync`` fails.
- Internally generated filenames derived from a sanitized title slug + UUID.

No caller-supplied directory, absolute path, or filename is accepted.
"""

from __future__ import annotations

import errno
import json
import os
import re
import stat
import threading
import unicodedata
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

MAX_NOTE_TITLE_CHARS = 160
MAX_NOTE_CONTENT_CHARS = 20_000
MAX_NOTE_CONTENT_BYTES = 80_000
MAX_NOTE_FILE_BYTES = 96_000
MAX_NOTE_TAGS = 10
MAX_NOTE_TAG_CHARS = 40

NOTES_DIR_MODE = 0o700
NOTE_FILE_MODE = 0o600

_SAFE_FILENAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,100}\.md$")
_SLUG_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


class NoteStorageError(Exception):
    """Sanitized storage failure raised without leaking absolute paths."""

    def __init__(self, message: str = "Failed to store note.") -> None:
        super().__init__(message)
        self.message = message


@dataclass(frozen=True, slots=True)
class CreatedNote:
    """Allowlisted metadata returned after secure note creation."""

    note_id: str
    title: str
    relative_path: str
    created_at: str
    tags: List[str]


def _slugify_title(title: str) -> str:
    """Convert *title* to a safe ASCII filename stem."""
    normalized = (
        unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode("ascii")
    )
    slug = _SLUG_NON_ALNUM_RE.sub("-", normalized.lower()).strip("-_")
    if not slug:
        slug = "note"
    # Reserve room for "-<8-hex>.md".
    slug = slug[:48].rstrip("-_")
    return slug or "note"


def _build_note_filename(title: str, unique_hex: str) -> str:
    """Generate a guaranteed-safe Markdown filename strictly inside notes root."""
    stem = _slugify_title(title)
    filename = f"{stem}-{unique_hex}.md"
    if (
        "/" in filename
        or "\\" in filename
        or filename in (".", "..")
        or not _SAFE_FILENAME_RE.fullmatch(filename)
    ):
        raise NoteStorageError("Failed to generate safe note filename.")
    return filename


def _render_markdown(
    *,
    note_id: str,
    title: str,
    created_at: str,
    tags: List[str],
    content: str,
) -> str:
    """Render note frontmatter using JSON-encoded scalars to prevent injection."""
    title_escaped = json.dumps(title, ensure_ascii=False)
    tags_escaped = json.dumps(tags, ensure_ascii=False)
    return (
        "---\n"
        f"id: {note_id}\n"
        f"title: {title_escaped}\n"
        f"created_at: {created_at}\n"
        f"tags: {tags_escaped}\n"
        "source: mcp\n"
        "---\n\n"
        f"{content}\n"
    )


def _open_or_create_dir_fd(
    parent_fd: int,
    name: str,
    *,
    mode: int = NOTES_DIR_MODE,
    enforce_mode: bool = True,
) -> int:
    """Open or create a single directory component safely without symlinks."""
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        raise NoteStorageError("Invalid notes storage path component.")

    dir_flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        dir_flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        dir_flags |= os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        dir_flags |= os.O_CLOEXEC

    try:
        os.mkdir(name, mode=mode, dir_fd=parent_fd)
    except FileExistsError:
        pass
    except OSError as exc:
        raise NoteStorageError("Unable to prepare notes directory.") from exc

    try:
        fd = os.open(name, dir_flags, dir_fd=parent_fd)
    except OSError as exc:
        raise NoteStorageError("Notes directory is unsafe or inaccessible.") from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            raise NoteStorageError("Notes storage target is not a directory.")
        if hasattr(os, "geteuid") and st.st_uid != os.geteuid():
            raise NoteStorageError("Notes directory ownership check failed.")
        if enforce_mode and hasattr(os, "fchmod"):
            current_perms = stat.S_IMODE(st.st_mode)
            if current_perms != mode:
                os.fchmod(fd, mode)
    except NoteStorageError:
        os.close(fd)
        raise
    except OSError as exc:
        os.close(fd)
        raise NoteStorageError("Unable to verify notes directory.") from exc

    return fd


def _open_notes_root_fd(notes_root: Path) -> Tuple[int, str]:
    """Open the fixed notes root directory securely using ``dir_fd`` traversal.

    Rejects symlinked ``~/.openjarvis`` or ``~/.openjarvis/notes`` components
    and ensures the resulting descriptor is a real directory owned by the
    current user with restrictive ``0o700`` permissions.
    """
    if not (
        hasattr(os, "O_NOFOLLOW")
        and hasattr(os, "O_DIRECTORY")
        and os.open in os.supports_dir_fd
    ):
        raise NoteStorageError(
            "Platform does not support safe descriptor-based note storage."
        )

    parent_dir = notes_root.parent
    dir_name = notes_root.name
    if not dir_name or "/" in dir_name or "\\" in dir_name or dir_name in (".", ".."):
        raise NoteStorageError("Invalid notes storage root.")

    # Reject if parent or root itself is a symlink before touching anything.
    if parent_dir.is_symlink() or notes_root.is_symlink():
        raise NoteStorageError("Symlinked notes storage path rejected.")

    # Traverse anchor -> parent components without following symlinks on the
    # final two OpenJarvis-owned components (~/.openjarvis and notes).
    grandparent = parent_dir.parent
    parent_name = parent_dir.name
    if not grandparent.exists():
        raise NoteStorageError("User base directory does not exist.")
    if grandparent.is_symlink():
        # Resolve system-level symlinks only if strictly above ~/.openjarvis?
        # Fail closed when grandparent itself is a symlinked directory to prevent
        # unexpected redirection outside the real home directory.
        raise NoteStorageError("Symlinked base directory rejected.")

    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        dir_flags |= os.O_CLOEXEC

    try:
        gp_fd = os.open(str(grandparent), dir_flags)
    except OSError as exc:
        raise NoteStorageError("Unable to open user base directory.") from exc

    parent_fd: Optional[int] = None
    try:
        # Ensure ~/.openjarvis exists with 0700 without following symlinks.
        parent_fd = _open_or_create_dir_fd(
            gp_fd,
            parent_name,
            mode=NOTES_DIR_MODE,
            enforce_mode=True,
        )
        # Ensure ~/.openjarvis/notes exists with 0700 without following symlinks.
        notes_fd = _open_or_create_dir_fd(
            parent_fd,
            dir_name,
            mode=NOTES_DIR_MODE,
            enforce_mode=True,
        )
        return notes_fd, dir_name
    finally:
        if parent_fd is not None:
            try:
                os.close(parent_fd)
            except OSError:
                pass
        try:
            os.close(gp_fd)
        except OSError:
            pass


def create_markdown_note(
    *,
    title: str,
    content: str,
    tags: Optional[List[str]] = None,
    notes_root: Optional[Path] = None,
    cancel_event: Optional[threading.Event] = None,
) -> CreatedNote:
    """Create a new Markdown note atomically inside the fixed notes directory.

    Parameters
    ----------
    title:
        Pre-validated, non-empty single-line title.
    content:
        Pre-validated, non-empty Markdown body (never silently modified).
    tags:
        Pre-validated list of unique tags.
    notes_root:
        Optional override used strictly by internal tests; MCP callers never
        supply this value. Defaults to ``~/.openjarvis/notes/``.
    """
    if notes_root is None:
        from openjarvis.core.config import DEFAULT_CONFIG_DIR

        root = DEFAULT_CONFIG_DIR / "notes"
    else:
        root = Path(notes_root)

    clean_tags = list(tags) if tags else []
    created_at = datetime.now(timezone.utc).isoformat()
    unique_full = uuid.uuid4().hex
    note_id = f"note_{unique_full[:12]}"
    filename = _build_note_filename(title, unique_full[:8])

    # Validate strict UTF-8 encoding and total size BEFORE touching disk.
    try:
        content_bytes = content.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise NoteStorageError("Note content contains invalid Unicode.") from exc
    if len(content_bytes) > MAX_NOTE_CONTENT_BYTES:
        raise NoteStorageError("Note content exceeds maximum UTF-8 byte limit.")

    rendered = _render_markdown(
        note_id=note_id,
        title=title,
        created_at=created_at,
        tags=clean_tags,
        content=content,
    )
    try:
        file_bytes = rendered.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise NoteStorageError("Note contains invalid Unicode.") from exc
    if len(file_bytes) > MAX_NOTE_FILE_BYTES:
        raise NoteStorageError("Rendered note exceeds maximum file size.")

    if cancel_event is not None and cancel_event.is_set():
        raise NoteStorageError("Note creation cancelled before write.")

    notes_fd, _ = _open_notes_root_fd(root)
    try:
        if cancel_event is not None and cancel_event.is_set():
            raise NoteStorageError("Note creation cancelled before write.")

        # Exclusive atomic creation — never follows symlinks, never overwrites.
        file_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            file_flags |= os.O_NOFOLLOW
        if hasattr(os, "O_CLOEXEC"):
            file_flags |= os.O_CLOEXEC

        try:
            file_fd = os.open(filename, file_flags, NOTE_FILE_MODE, dir_fd=notes_fd)
        except OSError as exc:
            if exc.errno == errno.EEXIST:
                raise NoteStorageError(
                    "Note filename collision; refusing to overwrite."
                ) from exc
            raise NoteStorageError("Unable to create note file.") from exc

        written_ok = False
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(file_fd, NOTE_FILE_MODE)
            view = memoryview(file_bytes)
            total_written = 0
            while total_written < len(view):
                wrote = os.write(file_fd, view[total_written:])
                if wrote <= 0:
                    raise NoteStorageError("Incomplete note write.")
                total_written += wrote
            os.fsync(file_fd)
            written_ok = True
        except NoteStorageError:
            raise
        except OSError as exc:
            raise NoteStorageError("Failed to write note content.") from exc
        finally:
            try:
                os.close(file_fd)
            except OSError:
                pass
            if not written_ok:
                try:
                    os.unlink(filename, dir_fd=notes_fd)
                except OSError:
                    pass

        try:
            os.fsync(notes_fd)
        except OSError:
            pass
    finally:
        try:
            os.close(notes_fd)
        except OSError:
            pass

    return CreatedNote(
        note_id=note_id,
        title=title,
        relative_path=filename,
        created_at=created_at,
        tags=clean_tags,
    )


__all__ = [
    "CreatedNote",
    "MAX_NOTE_CONTENT_BYTES",
    "MAX_NOTE_CONTENT_CHARS",
    "MAX_NOTE_FILE_BYTES",
    "MAX_NOTE_TAGS",
    "MAX_NOTE_TAG_CHARS",
    "MAX_NOTE_TITLE_CHARS",
    "NOTE_FILE_MODE",
    "NOTES_DIR_MODE",
    "NoteStorageError",
    "create_markdown_note",
]
