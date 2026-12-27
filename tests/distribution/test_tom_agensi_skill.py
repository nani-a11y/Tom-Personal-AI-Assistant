"""Tests for the standalone Tom Agent Skill package (Phase 3)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import stat
import zipfile
from pathlib import Path
from typing import Any

import pytest
import yaml

from openjarvis.mcp.tom_server import (
    _DEFAULT_RATE_LIMIT_BURST,
    _DEFAULT_RATE_LIMIT_RPM,
    ASK_TIMEOUT_SECONDS,
    MAX_MAX_TOKENS,
    MAX_PROMPT_CHARS,
    MAX_QUERY_CHARS,
    MAX_RESPONSE_BYTES,
    MAX_TOP_K,
    MEMORY_TIMEOUT_SECONDS,
    MIN_MAX_TOKENS,
    STATUS_TIMEOUT_SECONDS,
    TOM_MCP_ALLOWED_TOOLS,
    TOM_MCP_SERVER_NAME,
    VALID_MEMORY_CATEGORIES,
)
from openjarvis.security.capabilities import (
    MCP_DEFAULT_GRANTS,
    MCP_EXPLICIT_DENIES,
)
from openjarvis.skills.parser import SkillParser

try:
    import tomllib  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL_DIR = REPO_ROOT / "distribution" / "agensi-skill"
PACKAGER_SCRIPT = REPO_ROOT / "scripts" / "package_agensi_skill.py"

EXPECTED_ARCHIVE_FILES = frozenset(
    {
        "SKILL.md",
        "README.md",
        "SETUP.md",
        "SECURITY.md",
        "mcp-config/generic-stdio.json",
        "mcp-config/claude-desktop.json",
        "mcp-config/cursor.json",
    }
)


def _load_packager() -> Any:
    spec = importlib.util.spec_from_file_location(
        "package_agensi_skill", PACKAGER_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_in_tmp(tmp_path: Path, name: str = "skill.zip") -> tuple[Path, str]:
    packager = _load_packager()
    out_zip, digest, _ = packager.build_skill_zip(SKILL_DIR, tmp_path / name)
    return out_zip, digest


class TestTomAgensiSkillPackage:
    def test_skill_md_at_zip_root_and_exact_contents(self, tmp_path: Path) -> None:
        out_zip, _ = _build_in_tmp(tmp_path)
        with zipfile.ZipFile(out_zip) as zf:
            names = zf.namelist()
            assert "SKILL.md" in names
            assert set(names) == EXPECTED_ARCHIVE_FILES
            for name in names:
                assert not name.startswith("/")
                assert not name.startswith("./")
                assert ".." not in name.split("/")

    def test_frontmatter_valid_and_required_fields_present(
        self, tmp_path: Path
    ) -> None:
        out_zip, _ = _build_in_tmp(tmp_path)
        with zipfile.ZipFile(out_zip) as zf:
            content = zf.read("SKILL.md").decode("utf-8")

        assert content.startswith("---\n")
        end_idx = content.find("\n---\n", 4)
        assert end_idx != -1
        fm = yaml.safe_load(content[4:end_idx])
        assert isinstance(fm, dict)

        for field in ("name", "description"):
            value = fm.get(field)
            assert isinstance(value, str) and value.strip()
            for marker in ("TODO", "TBD", "FIXME"):
                assert marker not in value

        assert fm["name"] == TOM_MCP_SERVER_NAME
        parsed_skill = SkillParser().parse_frontmatter(fm)
        assert parsed_skill.name == TOM_MCP_SERVER_NAME
        assert parsed_skill.description == fm["description"]

    def test_mcp_config_templates_valid_stdio_json(self, tmp_path: Path) -> None:
        out_zip, _ = _build_in_tmp(tmp_path)
        with zipfile.ZipFile(out_zip) as zf:
            json_entries = [n for n in zf.namelist() if n.startswith("mcp-config/")]
            assert len(json_entries) >= 3
            for entry in json_entries:
                data = json.loads(zf.read(entry).decode("utf-8"))
                servers = data["mcpServers"]
                assert "tom" in servers
                cfg = servers["tom"]
                assert "url" not in cfg
                assert "<path-to-tom-venv>" in cfg["command"]
                assert "mcp" in cfg["args"] and "serve" in cfg["args"]
                assert cfg.get("env", {}).get("OPENJARVIS_NO_UPDATE_CHECK") == "1"

    def test_no_secrets_tokens_or_private_paths(self, tmp_path: Path) -> None:
        out_zip, _ = _build_in_tmp(tmp_path)
        forbidden = [
            re.compile(r"[A-Za-z]:\\Users\\[^\\\s'\"`]+"),
            re.compile(r"BEGIN [A-Z0-9 ]*PRIVATE KEY"),
            re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"),
            re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
            re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
            re.compile(r"\bkowshik\b", re.IGNORECASE),
        ]
        home_re = re.compile(r"(?:/home/[^/\s'\"`]+|/Users/[^/\s'\"`]+)")

        with zipfile.ZipFile(out_zip) as zf:
            for name in zf.namelist():
                text = zf.read(name).decode("utf-8")
                for pattern in forbidden:
                    assert pattern.search(text) is None, (
                        f"Forbidden pattern {pattern.pattern!r} matched in {name}"
                    )
                for match in home_re.finditer(text):
                    assert match.group(0) in ("/home/<user>", "/Users/<user>"), (
                        f"Private home path leaked in {name}: {match.group(0)!r}"
                    )

    def test_no_executable_payloads_or_symlinks(self, tmp_path: Path) -> None:
        out_zip, _ = _build_in_tmp(tmp_path)
        with zipfile.ZipFile(out_zip) as zf:
            for info in zf.infolist():
                ext = Path(info.filename).suffix.lower()
                assert ext in {".md", ".json"}, f"Unexpected extension: {info.filename}"
                mode = info.external_attr >> 16
                assert (mode & 0o111) == 0, f"Executable bit set on {info.filename}"
                assert not stat.S_ISLNK(mode), f"Symlink found: {info.filename}"

    def test_docs_match_live_mcp_server_contract(self) -> None:
        skill_text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
        security_text = (SKILL_DIR / "SECURITY.md").read_text(encoding="utf-8")
        combined = f"{skill_text}\n{security_text}"

        # Pinned to the shipped v1.0 Agensi skill package contract so Phase 8.1+
        # server additions do not break or mutate the submitted v1.0 artifact.
        v1_shipped_tools = {"tom_status", "tom_search_memory", "tom_ask"}
        v1_shipped_grants = ("memory:read", "tool:invoke")
        documented_tom_tools = set(re.findall(r"\btom_[a-z0-9_]+\b", combined)) - {
            "tom_memory"
        }
        assert documented_tom_tools == v1_shipped_tools
        assert v1_shipped_tools.issubset(TOM_MCP_ALLOWED_TOOLS)

        # Constants match the actual runtime server and security policy.
        assert TOM_MCP_SERVER_NAME in skill_text
        assert f"`{STATUS_TIMEOUT_SECONDS}` seconds" in skill_text
        assert f"`{MEMORY_TIMEOUT_SECONDS}` seconds" in skill_text
        assert f"`{ASK_TIMEOUT_SECONDS}` seconds" in skill_text
        assert f"`{MAX_QUERY_CHARS}` characters" in skill_text
        assert f"`1` to `{MAX_TOP_K}`" in skill_text
        assert f"`{MAX_PROMPT_CHARS}` characters" in skill_text
        assert f"`{MIN_MAX_TOKENS}` to `{MAX_MAX_TOKENS}`" in skill_text
        assert f"`{MAX_RESPONSE_BYTES}` bytes" in skill_text
        assert f"`{_DEFAULT_RATE_LIMIT_RPM}` requests per minute" in skill_text
        assert f"burst `{_DEFAULT_RATE_LIMIT_BURST}`" in skill_text
        for cat in VALID_MEMORY_CATEGORIES:
            assert f'"{cat}"' in skill_text
        for cap in v1_shipped_grants:
            assert cap in MCP_DEFAULT_GRANTS
            assert f"`{cap}`" in security_text
        for cap in MCP_EXPLICIT_DENIES:
            assert f"`{cap}`" in security_text

    def test_no_agensi_runtime_dependency(self) -> None:
        pyproject_data = tomllib.loads(
            (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        )
        project = pyproject_data["project"]
        deps = list(project.get("dependencies", []))
        for extra_deps in project.get("optional-dependencies", {}).values():
            deps.extend(extra_deps)
        for group_deps in pyproject_data.get("dependency-groups", {}).values():
            for item in group_deps:
                if isinstance(item, str):
                    deps.append(item)
        assert all("agensi" not in d.lower() for d in deps)

        for py_file in (REPO_ROOT / "src" / "openjarvis").rglob("*.py"):
            content = py_file.read_text(encoding="utf-8", errors="ignore")
            assert "import agensi" not in content
            assert "from agensi" not in content

    def test_reproducible_byte_for_byte_zip_build(self, tmp_path: Path) -> None:
        zip_a, digest_a = _build_in_tmp(tmp_path, "build_a.zip")
        zip_b, digest_b = _build_in_tmp(tmp_path, "build_b.zip")
        assert digest_a == digest_b
        assert zip_a.read_bytes() == zip_b.read_bytes()
        assert hashlib.sha256(zip_a.read_bytes()).hexdigest() == digest_a

    def test_packager_rejects_disallowed_file(self, tmp_path: Path) -> None:
        packager = _load_packager()
        bad_dir = tmp_path / "bad_skill"
        bad_dir.mkdir()
        (bad_dir / "SKILL.md").write_text(
            "---\nname: test-skill\ndescription: Test.\n---\nBody\n",
            encoding="utf-8",
        )
        (bad_dir / "evil.sh").write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Disallowed file extension"):
            packager.validate_skill_dir(bad_dir)

    def test_packager_accepts_compatibility_at_500_char_limit(
        self, tmp_path: Path
    ) -> None:
        packager = _load_packager()
        skill_dir = tmp_path / "boundary_skill"
        skill_dir.mkdir()
        compat = "a" * 500
        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text(
            "---\n"
            "name: test-skill\n"
            "description: Test.\n"
            f"compatibility: {compat}\n"
            "---\nBody\n",
            encoding="utf-8",
        )
        assert packager.validate_skill_dir(skill_dir) == [skill_md]

    def test_packager_rejects_compatibility_over_500_chars(
        self, tmp_path: Path
    ) -> None:
        packager = _load_packager()
        bad_dir = tmp_path / "overlimit_skill"
        bad_dir.mkdir()
        compat = "a" * 501
        (bad_dir / "SKILL.md").write_text(
            "---\n"
            "name: test-skill\n"
            "description: Test.\n"
            f"compatibility: {compat}\n"
            "---\nBody\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="exceeds 500 characters"):
            packager.validate_skill_dir(bad_dir)

    @pytest.mark.parametrize("raw_compat", ["123", "true", "[python, ollama]", "null"])
    def test_packager_rejects_non_string_compatibility(
        self, tmp_path: Path, raw_compat: str
    ) -> None:
        packager = _load_packager()
        bad_dir = tmp_path / "nonstring_skill"
        bad_dir.mkdir()
        (bad_dir / "SKILL.md").write_text(
            "---\n"
            "name: test-skill\n"
            "description: Test.\n"
            f"compatibility: {raw_compat}\n"
            "---\nBody\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="must be a string"):
            packager.validate_skill_dir(bad_dir)
