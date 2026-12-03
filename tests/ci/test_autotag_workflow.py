"""Validation tests for .github/workflows/autotag.yml."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import yaml

WORKFLOW_PATH = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "autotag.yml"


def _load_workflow() -> dict:
    return yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))


def _init_temp_git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True, capture_output=True)
    (repo / "README.md").write_text("init\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=repo, check=True, capture_output=True)
    return repo


def _run_compute_step(repo: Path, tmp_path: Path) -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
    wf = _load_workflow()
    steps = wf["jobs"]["tag"]["steps"]
    compute_step = next(s for s in steps if s.get("id") == "version")
    output_file = tmp_path / "github_output.txt"
    output_file.write_text("", encoding="utf-8")
    env = os.environ.copy()
    env["GITHUB_OUTPUT"] = str(output_file)
    proc = subprocess.run(
        ["bash", "-c", compute_step["run"]],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
    )
    outputs: dict[str, str] = {}
    for line in output_file.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            outputs[k] = v
    return proc, outputs


def test_autotag_yaml_syntax_and_gating_expressions() -> None:
    """Verify autotag.yml parses cleanly and gates tagging/dispatch on should_tag."""
    wf = _load_workflow()
    steps = wf["jobs"]["tag"]["steps"]
    by_id = {s.get("id"): s for s in steps if "id" in s}

    assert "version" in by_id
    assert "tag" in by_id
    assert by_id["tag"]["if"] == "steps.version.outputs.should_tag == 'true'"

    dispatch_step = next(s for s in steps if s.get("name") == "Dispatch downstream workflows")
    assert dispatch_step["if"] == "steps.version.outputs.should_tag == 'true' && steps.tag.outputs.created == 'true'"


def test_autotag_skips_gracefully_when_no_release_tag(tmp_path: Path) -> None:
    """When no plain vX.Y.Z release tag exists (even with .devN tags), exit 0 with should_tag=false."""
    repo = _init_temp_git_repo(tmp_path)
    subprocess.run(["git", "tag", "v1.0.5.dev1298"], cwd=repo, check=True, capture_output=True)

    proc, outputs = _run_compute_step(repo, tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert outputs.get("should_tag") == "false"
    assert "tag" not in outputs
    assert "::notice::" in proc.stdout


def test_autotag_computes_next_dev_version_when_release_tag_exists(tmp_path: Path) -> None:
    """When a plain vX.Y.Z release tag is reachable, compute next patch .devN and set should_tag=true."""
    repo = _init_temp_git_repo(tmp_path)
    subprocess.run(["git", "tag", "v1.2.3"], cwd=repo, check=True, capture_output=True)
    (repo / "file.txt").write_text("change\n", encoding="utf-8")
    subprocess.run(["git", "add", "file.txt"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "second"], cwd=repo, check=True, capture_output=True)

    proc, outputs = _run_compute_step(repo, tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert outputs.get("should_tag") == "true"
    assert outputs.get("version") == "1.2.4.dev2"
    assert outputs.get("tag") == "v1.2.4.dev2"
