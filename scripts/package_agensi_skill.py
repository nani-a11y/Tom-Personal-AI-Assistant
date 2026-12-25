#!/usr/bin/env python3
"""Validate and deterministically package the standalone Tom Agent Skill ZIP.

This script lives intentionally outside ``distribution/agensi-skill/`` so no
executable scripts enter the distributable archive. The output artifact is
written to ``dist/tom-personal-ai-assistant-skill.zip`` (gitignored) with
``SKILL.md`` placed strictly at the archive root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE_DIR = REPO_ROOT / "distribution" / "agensi-skill"
DEFAULT_OUTPUT_ZIP = REPO_ROOT / "dist" / "tom-personal-ai-assistant-skill.zip"

ALLOWED_EXTENSIONS = frozenset({".md", ".json"})
FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
FIXED_FILE_MODE = 0o644 << 16

SPEC_FIELDS = frozenset(
    {
        "name",
        "description",
        "license",
        "compatibility",
        "metadata",
        "allowed-tools",
    }
)
NAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9]|-(?!-))*[a-z0-9]$|^[a-z0-9]$")
MAX_COMPATIBILITY_LENGTH = 500

SECRET_OR_PATH_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("unix_home_path", re.compile(r"(?:/home/[^/\s'\"`]+|/Users/[^/\s'\"`]+)")),
    ("windows_home_path", re.compile(r"[A-Za-z]:\\Users\\[^\\\s'\"`]+")),
    ("private_key", re.compile(r"BEGIN [A-Z0-9 ]*PRIVATE KEY")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9]{16,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("gitlab_token", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
)


def parse_frontmatter(markdown: str) -> Dict[str, object]:
    """Parse YAML frontmatter delimited by leading ``---`` lines."""
    if not markdown.startswith("---\n"):
        raise ValueError("SKILL.md must start with LF-terminated YAML frontmatter.")
    end_idx = markdown.find("\n---\n", 4)
    if end_idx == -1:
        raise ValueError("SKILL.md YAML frontmatter is missing closing '---'.")
    raw_yaml = markdown[4:end_idx]
    parsed = yaml.safe_load(raw_yaml)
    if not isinstance(parsed, dict):
        raise ValueError("SKILL.md frontmatter must parse to a YAML mapping.")
    return parsed


def validate_skill_dir(source_dir: Path) -> List[Path]:
    """Validate skill structure, frontmatter, JSON configs, and content hygiene."""
    if not source_dir.is_dir():
        raise ValueError(f"Skill source directory not found: {source_dir}")

    skill_md = source_dir / "SKILL.md"
    if not skill_md.is_file():
        raise ValueError("Missing required SKILL.md at skill source root.")

    files: List[Path] = []
    for path in sorted(source_dir.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Symlinks are forbidden in skill package: {path}")
        if path.is_dir():
            continue
        rel = path.relative_to(source_dir)
        if any(part.startswith(".") for part in rel.parts):
            raise ValueError(f"Hidden files are forbidden in skill package: {rel}")
        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            raise ValueError(
                f"Disallowed file extension in skill package: {rel} "
                f"(allowed: {sorted(ALLOWED_EXTENSIONS)})"
            )
        files.append(path)

    text = skill_md.read_text(encoding="utf-8")
    fm = parse_frontmatter(text)
    extra_keys = set(fm.keys()) - SPEC_FIELDS
    if extra_keys:
        raise ValueError(f"Unsupported frontmatter fields: {sorted(extra_keys)}")

    name = fm.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Frontmatter 'name' must be a non-empty string.")
    if len(name) > 64 or not NAME_RE.match(name):
        raise ValueError(
            f"Frontmatter 'name' must be lowercase kebab-case (<=64 chars): {name!r}"
        )

    description = fm.get("description")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("Frontmatter 'description' must be a non-empty string.")
    if len(description) > 1024:
        raise ValueError("Frontmatter 'description' exceeds 1024 characters.")

    if "compatibility" in fm:
        compatibility = fm["compatibility"]
        if not isinstance(compatibility, str):
            raise ValueError("Frontmatter 'compatibility' must be a string.")
        if len(compatibility) > MAX_COMPATIBILITY_LENGTH:
            raise ValueError(
                "Frontmatter 'compatibility' exceeds "
                f"{MAX_COMPATIBILITY_LENGTH} characters."
            )

    for path in files:
        rel = path.relative_to(source_dir)
        content = path.read_text(encoding="utf-8")
        if "\r\n" in content:
            raise ValueError(f"Use LF line endings in {rel}.")
        # Only scan concrete values; SECURITY.md intentionally documents the
        # generic masking patterns `/home/<user>` and `/Users/<user>`.
        for label, pattern in SECRET_OR_PATH_PATTERNS:
            for match in pattern.finditer(content):
                matched = match.group(0)
                if label == "unix_home_path" and matched in (
                    "/home/<user>",
                    "/Users/<user>",
                ):
                    continue
                raise ValueError(f"Potential {label} detected in {rel}: {matched!r}")

        if rel.suffix.lower() == ".json":
            data = json.loads(content)
            if not isinstance(data, dict) or not data.get("mcpServers"):
                raise ValueError(f"{rel} must define a non-empty 'mcpServers' object.")
            servers = data["mcpServers"]
            if not isinstance(servers, dict):
                raise ValueError(f"{rel} 'mcpServers' must be a JSON object.")
            for srv_name, cfg in servers.items():
                if not isinstance(cfg, dict):
                    raise ValueError(f"{rel} server '{srv_name}' must be an object.")
                if "url" in cfg:
                    raise ValueError(
                        f"{rel} server '{srv_name}' must use STDIO, not 'url'."
                    )
                if not isinstance(cfg.get("command"), str) or not cfg["command"]:
                    raise ValueError(
                        f"{rel} server '{srv_name}' must define string 'command'."
                    )
                if not isinstance(cfg.get("args"), list) or not cfg["args"]:
                    raise ValueError(
                        f"{rel} server '{srv_name}' must define non-empty 'args'."
                    )

    return files


def build_skill_zip(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    output_zip: Path = DEFAULT_OUTPUT_ZIP,
) -> Tuple[Path, str, List[str]]:
    """Validate and build a byte-for-byte reproducible root-flat ZIP archive."""
    files = validate_skill_dir(source_dir)
    output_zip.parent.mkdir(parents=True, exist_ok=True)

    archive_names: List[str] = []
    with zipfile.ZipFile(
        output_zip,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as zf:
        for path in files:
            rel_posix = path.relative_to(source_dir).as_posix()
            info = zipfile.ZipInfo(filename=rel_posix, date_time=FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3  # Unix
            info.external_attr = FIXED_FILE_MODE
            zf.writestr(info, path.read_bytes())
            archive_names.append(rel_posix)

    digest = hashlib.sha256(output_zip.read_bytes()).hexdigest()
    return output_zip, digest, archive_names


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate and package the standalone Tom Agent Skill ZIP."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        help="Path to the skill source directory (default: distribution/agensi-skill).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_ZIP,
        help="Output ZIP path (default: dist/tom-personal-ai-assistant-skill.zip).",
    )
    args = parser.parse_args(argv)

    try:
        out_path, digest, names = build_skill_zip(args.source, args.output)
    except ValueError as exc:
        print(f"Validation failed: {exc}", file=sys.stderr)
        return 1

    print(f"Built: {out_path}")
    print(f"SHA-256: {digest}")
    print("Entries:")
    for name in names:
        print(f"  - {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
