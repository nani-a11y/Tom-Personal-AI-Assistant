from __future__ import annotations

import re
from typing import List, Optional, Tuple

_CREDENTIAL_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("anthropic_key", re.compile(r"sk-ant-[a-zA-Z0-9_\-]{20,}")),
    ("api_key", re.compile(r"sk-[a-zA-Z0-9_\-]{20,}")),
    ("aws_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("github_token", re.compile(r"(?:ghp|gho|ghs|ghr|github_pat)_[a-zA-Z0-9_]{36,}")),
    ("slack_token", re.compile(r"xox[bpors]-[a-zA-Z0-9\-]{10,}")),
    ("stripe_key", re.compile(r"(?:sk|pk)_(?:test|live)_[0-9a-zA-Z]{20,}")),
    ("jwt_token", re.compile(r"\beyJ[a-zA-Z0-9_-]{10,}\.[a-zA-Z0-9_-]{10,}\.[a-zA-Z0-9_-]{10,}\b")),
    ("bearer_token", re.compile(r"Bearer\s+[a-zA-Z0-9_\-.]{20,}", re.IGNORECASE)),
    ("db_uri", re.compile(r"(?:postgres|postgresql|mysql|mongodb|redis):\/\/[^\s:]+:[^\s@]+@[^\s]+", re.IGNORECASE)),
    ("private_key", re.compile(r"-----BEGIN (?:[A-Z0-9_-]+ )?PRIVATE KEY-----[\s\S]*?(?:-----END (?:[A-Z0-9_-]+ )?PRIVATE KEY-----|$)", re.MULTILINE)),
    ("password_assignment", re.compile(r"""(?:password|passwd|pwd|secret)\s*[:=]\s*['"]?([^\s'"]{4,})['"]?""", re.IGNORECASE)),
]

_GENERIC_SECRET_RE = re.compile(
    r"(?i)((?:api[_-]?key|secret|token|password|passwd|auth)[\s:=]+['\"]?)([a-zA-Z0-9_\-.~]{8,})(['\"]?)"
)


def detect_credential(text: str) -> Optional[str]:
    """Return the label of the detected credential/secret pattern if present, else None."""
    if not text:
        return None
    for label, pattern in _CREDENTIAL_PATTERNS:
        if pattern.search(text):
            return label
    if _GENERIC_SECRET_RE.search(text):
        return "generic_secret"
    return None


class CredentialStripper:
    """Redacts credentials, tokens, connection strings, and keys from text."""

    def __init__(self) -> None:
        self._patterns = _CREDENTIAL_PATTERNS

    def has_credentials(self, text: str) -> bool:
        """Return True if text contains recognizable credential patterns."""
        return detect_credential(text) is not None

    def strip(self, text: str) -> str:
        if not text:
            return text
        for label, pattern in self._patterns:
            text = pattern.sub(f"[REDACTED:{label}]", text)
        text = _GENERIC_SECRET_RE.sub(r"\1[REDACTED:secret]\3", text)
        return text


def wrap_tool_output(tool_name: str, content: str, success: bool = True) -> str:
    status = "success" if success else "error"
    header = f'<tool_result name="{tool_name}" status="{status}">'
    return f"{header}\n{content}\n</tool_result>"


__all__ = [
    "CredentialStripper",
    "detect_credential",
    "wrap_tool_output",
]
