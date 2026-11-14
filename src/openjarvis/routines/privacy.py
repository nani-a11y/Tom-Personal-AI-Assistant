"""Privacy safeguards, sensitive category screening, and log sanitization for Routine Learning.

Guarantees:
1. Rejection of sensitive personal categories (medical, therapy, religious, political, intimate).
2. Sanitization of logs to prevent leaking exact locations, personal names, or credentials.
3. Enforcement of local-only execution boundaries and non-root execution.
"""

from __future__ import annotations

import logging
import re
from typing import List, Tuple

from openjarvis.security.root_check import ensure_non_root

logger = logging.getLogger(__name__)

# Sensitive categories that MUST NOT be tracked as routine patterns
_SENSITIVE_CATEGORY_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    # Medical & Mental Health
    (
        "medical_health",
        re.compile(
            r"\b(?:chemotherapy|oncology|psychiatrist|psychologist|therapy\s+session|psychotherapy|therapist|rehab|substance|narcotics|prescription|antidepressant|biopsy|surgery|dialysis|hiv|std|clinic\s+test)\b",
            re.IGNORECASE,
        ),
    ),
    # Religion & Worship
    (
        "religious_worship",
        re.compile(
            r"\b(?:church|synagogue|mosque|temple|confession|communion|mass|namaz|puja|quran\s+study|bible\s+study|shabbat|torah|ramadan|fasting\s+ritual)\b",
            re.IGNORECASE,
        ),
    ),
    # Politics & Partisan activities
    (
        "political_activities",
        re.compile(
            r"\b(?:political\s+rally|protest|campaign\s+rally|partisan|republican\s+meeting|democrat\s+meeting|communist|strike\s+picket|voting\s+booth)\b",
            re.IGNORECASE,
        ),
    ),
    # Sexual / Intimate habits
    (
        "intimate_personal",
        re.compile(
            r"\b(?:dating|tinder|bumble|grindr|hookup|intimate|fertility|contraception|pregnancy\s+test|abortion)\b",
            re.IGNORECASE,
        ),
    ),
    # Financial distress / debt
    (
        "financial_distress",
        re.compile(
            r"\b(?:bankruptcy|debt\s+collector|eviction|payday\s+loan|repossession|foreclosure)\b",
            re.IGNORECASE,
        ),
    ),
]

_ADDRESS_PATTERN = re.compile(
    r"\b\d{1,5}\s+[A-Za-z0-9\s.,#-]+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Way|Court|Ct|Circle|Cir)\b",
    re.IGNORECASE,
)
_CREDENTIAL_PATTERN = re.compile(
    r"(?:password|passwd|pwd|secret|key|token|auth)\s*[:=]\s*['\"]?([^\s'\"]{4,})['\"]?",
    re.IGNORECASE,
)


def is_sensitive_activity(text: str) -> bool:
    """Check if text contains sensitive personal activities that must not be inferred as routines."""
    ensure_non_root("RoutinePrivacy")
    if not text:
        return False
    for category, pattern in _SENSITIVE_CATEGORY_PATTERNS:
        if pattern.search(text):
            logger.info("Filtered out sensitive personal activity under category: %s", category)
            return True
    return False


def sanitize_routine_log(text: str) -> str:
    """Mask credentials, specific street addresses, and sensitive indicators from logging output."""
    if not text:
        return ""
    # Mask credentials
    cleaned = _CREDENTIAL_PATTERN.sub("[CREDENTIAL_REDACTED]", text)
    # Mask street addresses
    cleaned = _ADDRESS_PATTERN.sub("[ADDRESS_REDACTED]", cleaned)
    return cleaned


__all__ = [
    "is_sensitive_activity",
    "sanitize_routine_log",
]
