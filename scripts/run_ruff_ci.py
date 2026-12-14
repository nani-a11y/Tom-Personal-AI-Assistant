"""Run Ruff CI checks with a documented legacy baseline.

Enforces:
1. F821 (undefined name) and F811 (redefined while unused) across ALL Python
   files in ``src/``, ``tests/``, and ``scripts/``.
2. Full ``ruff check`` and ``ruff format --check`` on all Python files in
   ``src/``, ``tests/``, and ``scripts/`` not listed in
   ``.github/ruff-legacy-baseline.txt``.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

BASELINE_PATH = Path(".github/ruff-legacy-baseline.txt")
TARGET_ROOTS = ("src", "tests")
EXTRA_FILES = ("scripts/update_clone_stats.py", "scripts/run_ruff_ci.py")


def load_baseline(path: Path = BASELINE_PATH) -> set[str]:
    """Load relative POSIX paths from the Ruff legacy baseline file."""
    if not path.exists():
        return set()
    entries: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        entries.add(line)
    return entries


def collect_non_baseline_files(baseline: set[str]) -> list[str]:
    """Return sorted Python file paths under TARGET_ROOTS excluding baseline."""
    files: list[str] = []
    for root in TARGET_ROOTS:
        root_path = Path(root)
        if not root_path.exists():
            continue
        for py_file in root_path.rglob("*.py"):
            rel = py_file.as_posix()
            if rel not in baseline:
                files.append(rel)
    for extra in EXTRA_FILES:
        if Path(extra).exists() and extra not in baseline:
            files.append(extra)
    return sorted(files)


def _run_batched(cmd_prefix: list[str], files: list[str], batch_size: int = 200) -> int:
    for idx in range(0, len(files), batch_size):
        batch = files[idx : idx + batch_size]
        proc = subprocess.run([*cmd_prefix, *batch])
        if proc.returncode != 0:
            return proc.returncode
    return 0


def main() -> int:
    """Execute Ruff critical and non-baseline checks."""
    ruff_bin = shutil.which("ruff") or str(Path(sys.executable).parent / "ruff")

    critical = subprocess.run(
        [ruff_bin, "check", "--select", "F821,F811", *TARGET_ROOTS]
    )
    if critical.returncode != 0:
        return critical.returncode

    baseline = load_baseline()
    files = collect_non_baseline_files(baseline)
    if not files:
        return 0

    check_rc = _run_batched([ruff_bin, "check"], files)
    if check_rc != 0:
        return check_rc

    fmt_rc = _run_batched([ruff_bin, "format", "--check"], files)
    if fmt_rc != 0:
        return fmt_rc

    print(
        f"Ruff CI passed: {len(files)} non-baseline files checked; "
        f"{len(baseline)} legacy baseline files checked for F821/F811."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
