"""Tests for frontend/src-tauri/scripts/download-ollama.sh zip extraction fallbacks."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

SCRIPT_PATH = (
    Path(__file__).resolve().parents[2]
    / "frontend"
    / "src-tauri"
    / "scripts"
    / "download-ollama.sh"
)


def _make_sample_windows_arm64_zip(dest: Path) -> Path:
    zip_path = dest / "sample-ollama-windows-arm64.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("ollama.exe", "MZ-mock-arm64-ollama")
        zf.writestr("lib/ollama/llama-server.exe", "MZ-mock-arm64-llama")
    return zip_path


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def test_download_ollama_bash_syntax() -> None:
    proc = subprocess.run(["bash", "-n", str(SCRIPT_PATH)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_download_ollama_powershell_fallback_when_unzip_missing(tmp_path: Path) -> None:
    """When unzip is missing, zip extraction uses powershell.exe Expand-Archive with .zip suffix."""
    work = tmp_path / "repo" / "frontend" / "src-tauri" / "scripts"
    work.mkdir(parents=True)
    script_copy = work / "download-ollama.sh"
    script_copy.write_text(SCRIPT_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    script_copy.chmod(0o755)

    sample_zip = _make_sample_windows_arm64_zip(tmp_path)
    bin_dir = tmp_path / "fake-bin"
    bin_dir.mkdir()

    # Symlink minimal POSIX tools into fake-bin, omitting unzip intentionally
    for tool in ["bash", "mkdir", "dirname", "pwd", "uname", "mktemp", "rm", "mv", "cp", "chmod", "ls", "basename", "find"]:
        for candidate in [Path("/usr/bin") / tool, Path("/bin") / tool]:
            if candidate.exists():
                (bin_dir / tool).symlink_to(candidate)
                break

    # Mock curl to copy our local sample zip
    _write_executable(
        bin_dir / "curl",
        f"""#!/usr/bin/env bash
out=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    *) shift ;;
  esac
done
cp "{sample_zip}" "$out"
""",
    )

    # Mock cygpath -w to record translation
    _write_executable(
        bin_dir / "cygpath",
        """#!/usr/bin/env bash
if [[ "$1" == "-w" ]]; then
  echo "WIN:$2"
else
  echo "$1"
fi
""",
    )

    # Mock powershell.exe to verify Expand-Archive args and extract via python
    ps_log = tmp_path / "ps_args.txt"
    _write_executable(
        bin_dir / "powershell.exe",
        f"""#!/usr/bin/env bash
echo "$@" > "{ps_log}"
"{sys.executable}" - <<'PY' "$@"
import re, sys, zipfile
cmd = " ".join(sys.argv[1:])
m = re.search(r"-LiteralPath 'WIN:([^']+)' -DestinationPath 'WIN:([^']+)'", cmd)
assert m, f"Unexpected Expand-Archive command: {{cmd}}"
zip_path, dest_dir = m.group(1), m.group(2)
assert zip_path.endswith(".zip"), f"Expected .zip extension for Expand-Archive, got {{zip_path}}"
with zipfile.ZipFile(zip_path) as zf:
    zf.extractall(dest_dir)
PY
""",
    )

    env = {"PATH": str(bin_dir), "HOME": str(tmp_path)}
    proc = subprocess.run(
        ["bash", str(script_copy), "aarch64-pc-windows-msvc"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "Expand-Archive" in ps_log.read_text(encoding="utf-8")

    binaries_dir = work.parent / "binaries"
    assert (binaries_dir / "ollama-aarch64-pc-windows-msvc.exe").is_file()
    runtime_dir = binaries_dir / "ollama-runtime-aarch64-pc-windows-msvc"
    assert (runtime_dir / "lib" / "ollama" / "llama-server.exe").is_file()
    assert not (runtime_dir / "ollama-archive.zip").exists()
    assert not (runtime_dir / "ollama-archive").exists()


def test_download_ollama_python_zipfile_fallback(tmp_path: Path) -> None:
    """When neither unzip nor powershell is present, python3 -m zipfile extracts cleanly."""
    work = tmp_path / "repo" / "frontend" / "src-tauri" / "scripts"
    work.mkdir(parents=True)
    script_copy = work / "download-ollama.sh"
    script_copy.write_text(SCRIPT_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    script_copy.chmod(0o755)

    sample_zip = _make_sample_windows_arm64_zip(tmp_path)
    bin_dir = tmp_path / "fake-bin"
    bin_dir.mkdir()

    for tool in ["bash", "mkdir", "dirname", "pwd", "uname", "mktemp", "rm", "mv", "cp", "chmod", "ls", "basename", "find"]:
        for candidate in [Path("/usr/bin") / tool, Path("/bin") / tool]:
            if candidate.exists():
                (bin_dir / tool).symlink_to(candidate)
                break

    (bin_dir / "python3").symlink_to(Path(sys.executable))
    _write_executable(
        bin_dir / "curl",
        f"""#!/usr/bin/env bash
out=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    *) shift ;;
  esac
done
cp "{sample_zip}" "$out"
""",
    )

    env = {"PATH": str(bin_dir), "HOME": str(tmp_path)}
    proc = subprocess.run(
        ["bash", str(script_copy), "aarch64-pc-windows-msvc"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    binaries_dir = work.parent / "binaries"
    assert (binaries_dir / "ollama-aarch64-pc-windows-msvc.exe").is_file()
    assert (binaries_dir / "ollama-runtime-aarch64-pc-windows-msvc" / "lib" / "ollama" / "llama-server.exe").is_file()
