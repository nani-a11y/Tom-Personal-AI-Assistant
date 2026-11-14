"""Global superuser/root execution guard for Tom.

Prevents running Tom or any of its automation/filesystem subsystems with UID 0 (root).
"""

from __future__ import annotations

import os
import sys


def is_root_uid() -> bool:
    """Return True if current process UID is 0 (root)."""
    return hasattr(os, "geteuid") and os.geteuid() == 0


def ensure_non_root(context: str = "Tom") -> None:
    """Raise PermissionError if the current process is running with root/superuser UID."""
    if is_root_uid():
        msg = f"Security Error: Running {context} with root/superuser privileges is strictly prohibited."
        raise PermissionError(msg)


def check_and_exit_if_root(context: str = "Tom") -> None:
    """Exit immediately if running with root/superuser UID (for CLI entrypoints)."""
    if is_root_uid():
        sys.stderr.write(
            f"\n[CRITICAL SECURITY ERROR] Running {context} with root/superuser privileges is strictly prohibited.\n\n"
        )
        sys.exit(1)


__all__ = [
    "check_and_exit_if_root",
    "ensure_non_root",
    "is_root_uid",
]
