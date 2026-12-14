"""Validation and regression tests for Track Git Clones workflow and script."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "track-clones.yml"
SCRIPT_PATH = REPO_ROOT / "scripts" / "update_clone_stats.py"


def _load_workflow() -> dict:
    return yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))


def _load_update_module():
    spec = importlib.util.spec_from_file_location("update_clone_stats", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_track_clones_checkout_has_token_fallback_and_gating() -> None:
    """Verify checkout falls back to github.token and steps gate on fetch.skip."""
    wf = _load_workflow()
    steps = wf["jobs"]["track-clones"]["steps"]

    checkout_step = next(
        s for s in steps if s.get("uses", "").startswith("actions/checkout")
    )
    token_expr = checkout_step["with"]["token"]
    assert "secrets.TRAFFIC_TOKEN" in token_expr
    assert "github.token" in token_expr

    fetch_step = next(s for s in steps if s.get("id") == "fetch")
    update_step = next(s for s in steps if s.get("name") == "Update accumulated data")
    push_step = next(s for s in steps if s.get("name") == "Commit and push")

    assert fetch_step["id"] == "fetch"
    assert update_step["if"] == "steps.fetch.outputs.skip != 'true'"
    assert push_step["if"] == "steps.fetch.outputs.skip != 'true'"


def test_track_clones_fetch_skips_gracefully_without_token(tmp_path: Path) -> None:
    """When TRAFFIC_TOKEN is unset, fetch step exits 0 and sets skip=true."""
    wf = _load_workflow()
    steps = wf["jobs"]["track-clones"]["steps"]
    fetch_step = next(s for s in steps if s.get("id") == "fetch")

    output_file = tmp_path / "github_output.txt"
    output_file.write_text("", encoding="utf-8")
    env = os.environ.copy()
    env["GITHUB_OUTPUT"] = str(output_file)
    env["GH_TOKEN"] = ""

    proc = subprocess.run(
        ["bash", "-c", fetch_step["run"]],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "::notice::" in proc.stdout
    outputs = dict(
        line.split("=", 1)
        for line in output_file.read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    assert outputs.get("skip") == "true"


def test_update_clone_stats_merges_and_formats_badge(tmp_path: Path) -> None:
    """Verify clone stats merge without double counting and update badge JSON."""
    mod = _load_update_module()
    data_path = tmp_path / "clone-data.json"
    badge_path = tmp_path / "badge.json"

    data_path.write_text(
        json.dumps(
            {
                "total_clones": 10,
                "last_updated": "2026-12-01T00:00:00Z",
                "daily": {"2026-12-01": 10},
            }
        ),
        encoding="utf-8",
    )

    traffic = {
        "clones": [
            {"timestamp": "2026-12-01T00:00:00Z", "count": 12, "uniques": 5},
            {"timestamp": "2026-12-02T00:00:00Z", "count": 1000, "uniques": 200},
        ]
    }
    fixed_now = datetime(2026, 12, 3, 6, 0, 0, tzinfo=timezone.utc)

    total = mod.update_clone_stats(traffic, data_path, badge_path, now=fixed_now)
    assert total == 1012

    updated_data = json.loads(data_path.read_text(encoding="utf-8"))
    assert updated_data["total_clones"] == 1012
    assert updated_data["last_updated"] == "2026-12-03T06:00:00Z"
    assert updated_data["daily"] == {"2026-12-01": 12, "2026-12-02": 1000}

    badge = json.loads(badge_path.read_text(encoding="utf-8"))
    assert badge["schemaVersion"] == 1
    assert badge["label"] == "Git Clones"
    assert badge["message"] == "1,012"
    assert badge["color"] == "green"
    assert badge["namedLogo"] == "git"
