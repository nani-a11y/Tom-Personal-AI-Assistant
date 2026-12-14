"""Regression tests for scripts/run_ruff_ci.py and Ruff legacy baseline."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_ruff_ci.py"


def _load_ruff_ci_module():
    spec = importlib.util.spec_from_file_location("run_ruff_ci", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_load_baseline_ignores_comments_and_blank_lines(tmp_path: Path) -> None:
    """Verify baseline loader skips comments and whitespace."""
    mod = _load_ruff_ci_module()
    baseline_file = tmp_path / "baseline.txt"
    baseline_file.write_text(
        "# comment\n\nsrc/example.py\n  tests/test_example.py  \n",
        encoding="utf-8",
    )
    loaded = mod.load_baseline(baseline_file)
    assert loaded == {"src/example.py", "tests/test_example.py"}


def test_repo_baseline_file_exists_and_excludes_new_ci_files() -> None:
    """Verify documented baseline exists and does not hide new CI files."""
    mod = _load_ruff_ci_module()
    baseline = mod.load_baseline(REPO_ROOT / ".github" / "ruff-legacy-baseline.txt")
    assert len(baseline) > 0
    assert "scripts/update_clone_stats.py" not in baseline
    assert "scripts/run_ruff_ci.py" not in baseline
    assert "tests/ci/test_track_clones_workflow.py" not in baseline
    assert "tests/ci/test_ruff_ci.py" not in baseline
