"""Tom Intent Intelligence — lightweight, native first-stage intent routing.

Design invariants:
- Pure Python stdlib plus internal ``openjarvis.security`` and existing
  ``openjarvis.speech.duplex_session.detect_script_language`` (zero ML models,
  zero downloads, zero network calls, zero heavyweight dependencies).
- Strict separation of routing and execution: ``TomIntentRouter.route()`` only
  returns a typed ``IntentDecision`` recommendation; it never invokes LLMs,
  tools, files, shell commands, or specialist agents.
- Explicit heuristic scoring: scores are deterministic rule-match heuristics
  in ``[0.0, 1.0]``, never calibrated model probabilities.
- Safe abstention: abstains on empty/oversized/ambiguous input, close top-2
  ties, unknown intent, unavailable/unregistered capabilities, or unresolved
  authorization for sensitive categories. Abstention never grants execution.
- Script awareness is explicitly NOT equivalent to full language identification;
  ambiguous Latin text defaults to ``"unknown"`` when no strong signal exists.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional

from openjarvis.security.credential_stripper import CredentialStripper

logger = logging.getLogger(__name__)

MAX_REQUEST_CHARS = 4096
AMBIGUITY_MARGIN_THRESHOLD = 0.15
MIN_DECISION_SCORE = 0.35
_USER_HOME_PATH_RE = re.compile(r"(?:/home/[^/\s'\"]+|/Users/[^/\s'\"]+)")


def _redact_text(text: str, stripper: CredentialStripper) -> str:
    return _USER_HOME_PATH_RE.sub("<user_home>", stripper.strip(text))


class IntentCategory(str, Enum):
    """Supported and anticipated Tom capability categories."""

    GENERAL_CONVERSATION = "general_conversation"
    RESEARCH_RETRIEVAL = "research_retrieval"
    IMAGE_GENERATION = "image_generation"
    VOICE_SPEECH = "voice_speech"
    CYBERSECURITY_ANALYSIS = "cybersecurity_analysis"
    AUTHORIZED_SECURITY_TESTING = "authorized_security_testing"
    MEMORY_RETRIEVAL = "memory_retrieval"
    PRODUCTIVITY_TASKS = "productivity_tasks"
    FILE_DOCUMENT_ANALYSIS = "file_document_analysis"
    DESKTOP_CONTROL = "desktop_control"
    SMART_ENVIRONMENT = "smart_environment"
    NAVIGATION = "navigation"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class CapabilityEntry:
    """Metadata describing a registered or known-unavailable Tom capability."""

    capability_id: str
    category: IntentCategory
    available: bool = True
    requires_authorization: bool = False
    description: str = ""


# Grounded in Tom's actual repository modules (unavailable capabilities are
# explicitly flagged ``available=False`` rather than faked).
DEFAULT_CAPABILITY_CATALOG: tuple[CapabilityEntry, ...] = (
    CapabilityEntry(
        "tom.conversation.local",
        IntentCategory.GENERAL_CONVERSATION,
        available=True,
        requires_authorization=False,
        description="Local Ollama general conversation.",
    ),
    CapabilityEntry(
        "tom.research.local",
        IntentCategory.RESEARCH_RETRIEVAL,
        available=True,
        requires_authorization=False,
        description="Local knowledge retrieval and research synthesis.",
    ),
    CapabilityEntry(
        "tom.image.generation",
        IntentCategory.IMAGE_GENERATION,
        available=False,
        requires_authorization=False,
        description="No local image-generation backend is configured in this host.",
    ),
    CapabilityEntry(
        "tom.voice.session",
        IntentCategory.VOICE_SPEECH,
        available=True,
        requires_authorization=True,
        description=(
            "Local interruptible voice session (explicit user action required)."
        ),
    ),
    CapabilityEntry(
        "tom.security.analysis",
        IntentCategory.CYBERSECURITY_ANALYSIS,
        available=True,
        requires_authorization=False,
        description="Defensive cybersecurity education, review, and log analysis.",
    ),
    CapabilityEntry(
        "tom.security.authorized_test",
        IntentCategory.AUTHORIZED_SECURITY_TESTING,
        available=True,
        requires_authorization=True,
        description="Authorized security testing (requires explicit scope & approval).",
    ),
    CapabilityEntry(
        "tom.memory.search",
        IntentCategory.MEMORY_RETRIEVAL,
        available=True,
        requires_authorization=False,
        description="Read-only local memory and knowledge search.",
    ),
    CapabilityEntry(
        "tom.productivity.tasks",
        IntentCategory.PRODUCTIVITY_TASKS,
        available=True,
        requires_authorization=False,
        description="Local personal tasks, notes, and reminders.",
    ),
    CapabilityEntry(
        "tom.files.analysis",
        IntentCategory.FILE_DOCUMENT_ANALYSIS,
        available=True,
        requires_authorization=True,
        description="Local file/document inspection (file permission checks apply).",
    ),
    CapabilityEntry(
        "tom.desktop.control",
        IntentCategory.DESKTOP_CONTROL,
        available=True,
        requires_authorization=True,
        description="Permission-gated Linux desktop control foundation.",
    ),
    CapabilityEntry(
        "tom.environment.control",
        IntentCategory.SMART_ENVIRONMENT,
        available=True,
        requires_authorization=True,
        description="Permission-gated smart environment foundation.",
    ),
    CapabilityEntry(
        "tom.navigation.offline",
        IntentCategory.NAVIGATION,
        available=True,
        requires_authorization=True,
        description=(
            "Offline navigation foundation (dataset & location consent required)."
        ),
    ),
)


@dataclass(frozen=True)
class ScriptSignal:
    """Inexpensive Unicode-script signal (NOT full statistical language ID)."""

    script: str  # "latin" | "telugu" | "devanagari" | "japanese" | "cjk" | "unknown"
    language_hint: str  # ISO code when script strongly narrows it, else "unknown"
    is_multilingual: bool
    caveat: str = (
        "Script detection is a lightweight routing hint, not accurate language ID."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_script_signal(text: str) -> ScriptSignal:
    """Extract a lightweight script signal without pretending to be full LID."""
    if not text or not text.strip():
        return ScriptSignal(
            script="unknown", language_hint="unknown", is_multilingual=False
        )

    has_latin = bool(re.search(r"[A-Za-z]", text))
    has_telugu = bool(re.search(r"[\u0C00-\u0C7F]", text))
    has_deva = bool(re.search(r"[\u0900-\u097F]", text))
    has_ja = bool(re.search(r"[\u3040-\u30FF]", text))
    has_cjk = bool(re.search(r"[\u4E00-\u9FFF]", text))

    scripts_present = [
        name
        for name, present in (
            ("latin", has_latin),
            ("telugu", has_telugu),
            ("devanagari", has_deva),
            ("japanese", has_ja),
            ("cjk", has_cjk),
        )
        if present
    ]
    if not scripts_present:
        return ScriptSignal(
            script="unknown", language_hint="unknown", is_multilingual=False
        )

    is_multi = len(scripts_present) > 1
    non_latin = [s for s in scripts_present if s != "latin"]
    if non_latin:
        _script_to_lang = {
            "telugu": "te",
            "devanagari": "hi",
            "japanese": "ja",
            "cjk": "zh",
        }
        primary = non_latin[0]
        return ScriptSignal(
            script=primary,
            language_hint=_script_to_lang.get(primary, "unknown"),
            is_multilingual=is_multi,
        )

    # Pure Latin script spans dozens of languages (en, es, fr, de, pt, it, ...);
    # avoid claiming a specific language without strong evidence.
    return ScriptSignal(
        script="latin",
        language_hint="unknown",
        is_multilingual=False,
    )


@dataclass(frozen=True)
class IntentCandidate:
    """One ranked rule-match candidate with an explicit heuristic score."""

    intent: IntentCategory
    capability_id: Optional[str]
    heuristic_score: float
    matched_signals: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent.value,
            "capability_id": self.capability_id,
            "heuristic_score": round(self.heuristic_score, 3),
            "matched_signals": list(self.matched_signals),
        }


@dataclass(frozen=True)
class IntentDecision:
    """Typed, immutable routing recommendation (never executes capabilities)."""

    intent: IntentCategory
    capability_id: Optional[str]
    script_signal: ScriptSignal
    heuristic_score: float
    score_type: str  # Always "heuristic_rule_score" (never calibrated probability)
    confidence_label: str  # "high" | "medium" | "low" | "none"
    abstained: bool
    abstention_reason: Optional[str]
    requires_authorization: bool
    needs_clarification: bool
    safe_to_execute: bool
    fallback_capability_id: Optional[str]
    evidence: tuple[str, ...] = ()
    candidates: tuple[IntentCandidate, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent.value,
            "capability_id": self.capability_id,
            "script_signal": self.script_signal.to_dict(),
            "heuristic_score": round(self.heuristic_score, 3),
            "score_type": self.score_type,
            "confidence_label": self.confidence_label,
            "abstained": self.abstained,
            "abstention_reason": self.abstention_reason,
            "requires_authorization": self.requires_authorization,
            "needs_clarification": self.needs_clarification,
            "safe_to_execute": self.safe_to_execute,
            "fallback_capability_id": self.fallback_capability_id,
            "evidence": list(self.evidence),
            "candidates": [c.to_dict() for c in self.candidates],
        }


# Deterministic keyword/phrase patterns: (IntentCategory, signal_label, regex, weight)
_INTENT_RULES: tuple[tuple[IntentCategory, str, re.Pattern[str], float], ...] = (
    # Authorized security testing (check explicitly so it abstains pending authz)
    (
        IntentCategory.AUTHORIZED_SECURITY_TESTING,
        "pentest_action",
        re.compile(
            r"\b(?:penetration\s+test|pentest|exploit|nmap\s+scan|run\s+sqlmap|"
            r"vulnerability\s+scan|scan\s+target|brute\s*force|attack\s+simulation)\b",
            re.IGNORECASE,
        ),
        0.75,
    ),
    # Cybersecurity education & defensive analysis
    (
        IntentCategory.CYBERSECURITY_ANALYSIS,
        "cyber_analysis",
        re.compile(
            r"\b(?:cve-\d{4}-\d+|owasp|sql\s+injection|xss|csrf|ssrf|"
            r"security\s+audit|threat\s+model|hardening|firewall|encryption|"
            r"malware\s+analysis|cybersecurity|analyze\s+logs?|incident\s+response)\b",
            re.IGNORECASE,
        ),
        0.65,
    ),
    # Image generation (explicitly unavailable on local CPU host by default)
    (
        IntentCategory.IMAGE_GENERATION,
        "image_gen",
        re.compile(
            r"\b(?:generate\s+(?:an?\s+)?image|create\s+(?:an?\s+)?(?:image|picture|logo|illustration)|"
            r"draw\s+(?:an?\s+)?(?:picture|image)|text[\s-]to[\s-]image|stable\s+diffusion)\b",
            re.IGNORECASE,
        ),
        0.80,
    ),
    # Voice and speech
    (
        IntentCategory.VOICE_SPEECH,
        "voice_speech",
        re.compile(
            r"\b(?:voice\s+mode|voice\s+session|speak\s+aloud|read\s+aloud|"
            r"text[\s-]to[\s-]speech|speech[\s-]to[\s-]text|microphone|whisper|kokoro|tts|stt)\b",
            re.IGNORECASE,
        ),
        0.65,
    ),
    # Memory retrieval
    (
        IntentCategory.MEMORY_RETRIEVAL,
        "memory_lookup",
        re.compile(
            r"\b(?:remember\s+when|what\s+did\s+(?:i|we)\s+(?:say|discuss|save|note)|"
            r"search\s+(?:my\s+)?memory|recall\s+from\s+memory|past\s+conversation|"
            r"earlier\s+note|from\s+my\s+knowledge\s+base)\b",
            re.IGNORECASE,
        ),
        0.70,
    ),
    # Productivity and task management
    (
        IntentCategory.PRODUCTIVITY_TASKS,
        "task_mgmt",
        re.compile(
            r"\b(?:add\s+(?:a\s+)?task|create\s+(?:a\s+)?(?:task|note|reminder|todo)|"
            r"list\s+(?:my\s+)?tasks|mark\s+task|complete\s+task|update\s+task|"
            r"to[\s-]?do\s+list|deadline|due\s+date|remind\s+me)\b",
            re.IGNORECASE,
        ),
        0.70,
    ),
    # File and document analysis
    (
        IntentCategory.FILE_DOCUMENT_ANALYSIS,
        "file_analysis",
        re.compile(
            r"\b(?:read\s+(?:this\s+|the\s+)?file|analyze\s+(?:this\s+|the\s+)?(?:pdf|document|csv|doc|file)|"
            r"summarize\s+(?:this\s+|the\s+)?(?:pdf|document|file)|open\s+(?:the\s+)?document|"
            r"extract\s+text\s+from)\b",
            re.IGNORECASE,
        ),
        0.65,
    ),
    # Research and information retrieval
    (
        IntentCategory.RESEARCH_RETRIEVAL,
        "research",
        re.compile(
            r"\b(?:research|look\s+up|find\s+(?:articles|papers|docs|documentation)|"
            r"compare\s+architectures|literature\s+review|gather\s+evidence|deep\s+dive)\b",
            re.IGNORECASE,
        ),
        0.55,
    ),
    # Desktop control
    (
        IntentCategory.DESKTOP_CONTROL,
        "desktop_ctrl",
        re.compile(
            r"\b(?:click\s+(?:the\s+)?button|type\s+text|launch\s+app|switch\s+window|"
            r"focus\s+window|move\s+mouse|take\s+(?:a\s+)?screenshot)\b",
            re.IGNORECASE,
        ),
        0.65,
    ),
    # Smart environment
    (
        IntentCategory.SMART_ENVIRONMENT,
        "smart_home",
        re.compile(
            r"\b(?:turn\s+(?:on|off)\s+(?:the\s+)?(?:light|lamp|fan|ac|thermostat)|"
            r"smart\s+home|dim\s+lights|set\s+thermostat|home\s+assistant)\b",
            re.IGNORECASE,
        ),
        0.70,
    ),
    # Navigation
    (
        IntentCategory.NAVIGATION,
        "navigation",
        re.compile(
            r"\b(?:directions\s+to|route\s+from|plan\s+(?:a\s+)?route|navigate\s+to|"
            r"how\s+far\s+is|distance\s+to)\b",
            re.IGNORECASE,
        ),
        0.65,
    ),
    # General conversation (gentle baseline signal)
    (
        IntentCategory.GENERAL_CONVERSATION,
        "greeting_chat",
        re.compile(
            r"^(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|"
            r"how\s+are\s+you|who\s+are\s+you|thank\s+you|thanks|నమస్కారం|नमस्ते)\b",
            re.IGNORECASE,
        ),
        0.50,
    ),
)

_SENSITIVE_CATEGORIES: frozenset[IntentCategory] = frozenset(
    {
        IntentCategory.AUTHORIZED_SECURITY_TESTING,
        IntentCategory.DESKTOP_CONTROL,
        IntentCategory.SMART_ENVIRONMENT,
        IntentCategory.FILE_DOCUMENT_ANALYSIS,
        IntentCategory.NAVIGATION,
        IntentCategory.VOICE_SPEECH,
    }
)


def _confidence_label(score: float, abstained: bool) -> str:
    if abstained or score < MIN_DECISION_SCORE:
        return "none" if score == 0.0 else "low"
    if score >= 0.70:
        return "high"
    if score >= 0.50:
        return "medium"
    return "low"


class TomIntentRouter:
    """Lightweight, non-executing first-stage intent & capability recommender."""

    def __init__(
        self,
        capabilities: Optional[Mapping[IntentCategory, CapabilityEntry]] = None,
        *,
        stripper: Optional[CredentialStripper] = None,
        ambiguity_margin: float = AMBIGUITY_MARGIN_THRESHOLD,
        min_score: float = MIN_DECISION_SCORE,
    ) -> None:
        if capabilities is not None:
            self._catalog: dict[IntentCategory, CapabilityEntry] = dict(capabilities)
        else:
            self._catalog = {
                entry.category: entry for entry in DEFAULT_CAPABILITY_CATALOG
            }
        self._stripper = stripper or CredentialStripper()
        self._ambiguity_margin = float(ambiguity_margin)
        self._min_score = float(min_score)

    def list_capabilities(self) -> list[dict[str, Any]]:
        """Return registered capability metadata for CLI/diagnostics."""
        return [
            {
                "capability_id": entry.capability_id,
                "category": entry.category.value,
                "available": entry.available,
                "requires_authorization": entry.requires_authorization,
                "description": entry.description,
            }
            for entry in self._catalog.values()
        ]

    def _fallback_capability_id(self) -> Optional[str]:
        entry = self._catalog.get(IntentCategory.GENERAL_CONVERSATION)
        if entry and entry.available:
            return entry.capability_id
        return None

    def route(
        self,
        request_text: str,
        *,
        authorization_granted: bool = False,
    ) -> IntentDecision:
        """Classify a request and recommend a capability WITHOUT executing it."""
        if not isinstance(request_text, str):
            return self._abstain(
                intent=IntentCategory.UNKNOWN,
                script=ScriptSignal("unknown", "unknown", False),
                reason="Request input must be a string.",
                needs_clarification=True,
            )

        if len(request_text) > MAX_REQUEST_CHARS:
            return self._abstain(
                intent=IntentCategory.UNKNOWN,
                script=detect_script_signal(request_text[:256]),
                reason=f"Request exceeds maximum length ({MAX_REQUEST_CHARS} chars).",
                needs_clarification=True,
            )

        cleaned = _redact_text(request_text.strip(), self._stripper)
        script = detect_script_signal(cleaned)

        if not cleaned:
            return self._abstain(
                intent=IntentCategory.UNKNOWN,
                script=script,
                reason="Empty request; clarification required.",
                needs_clarification=True,
            )

        # Accumulate deterministic heuristic scores per category.
        scores: dict[IntentCategory, float] = {}
        signals: dict[IntentCategory, list[str]] = {}
        for category, sig_name, pattern, weight in _INTENT_RULES:
            if pattern.search(cleaned):
                prev = scores.get(category, 0.0)
                scores[category] = min(0.95, prev + weight)
                signals.setdefault(category, []).append(sig_name)

        if not scores:
            return self._abstain(
                intent=IntentCategory.UNKNOWN,
                script=script,
                reason=(
                    "No strong intent signal matched; fallback or clarification needed."
                ),
                needs_clarification=True,
            )

        ranked = sorted(
            scores.items(),
            key=lambda item: (-item[1], item[0].value),
        )
        candidates = tuple(
            IntentCandidate(
                intent=cat,
                capability_id=(
                    self._catalog[cat].capability_id if cat in self._catalog else None
                ),
                heuristic_score=sc,
                matched_signals=tuple(signals.get(cat, ())),
            )
            for cat, sc in ranked
        )

        top_cat, top_score = ranked[0]
        top_entry = self._catalog.get(top_cat)
        top_cap_id = top_entry.capability_id if top_entry else None
        top_evidence = tuple(f"matched:{s}" for s in signals.get(top_cat, ())) + (
            f"script:{script.script}",
        )

        # Abstain on low confidence
        if top_score < self._min_score:
            return self._abstain(
                intent=top_cat,
                script=script,
                reason="Insufficient evidence for confident routing.",
                score=top_score,
                candidates=candidates,
                evidence=top_evidence,
                needs_clarification=True,
            )

        # Abstain on ambiguous tie / narrow margin between top 2 candidates
        if len(ranked) >= 2:
            runner_up_score = ranked[1][1]
            if (top_score - runner_up_score) < self._ambiguity_margin:
                return self._abstain(
                    intent=top_cat,
                    script=script,
                    reason=(
                        "Multiple capabilities are similarly plausible; "
                        "clarification required before routing."
                    ),
                    score=top_score,
                    candidates=candidates,
                    evidence=top_evidence,
                    needs_clarification=True,
                )

        # Abstain if capability is unregistered or unavailable
        if top_entry is None or not top_entry.available:
            return self._abstain(
                intent=top_cat,
                script=script,
                reason=(
                    f"Required capability for '{top_cat.value}' is unavailable "
                    "or not registered on this host."
                ),
                score=top_score,
                candidates=candidates,
                evidence=top_evidence,
                needs_clarification=False,
            )

        # Abstain on unresolved authorization for sensitive categories.
        # Strict identity check prevents non-bool truthy values (e.g. "false").
        needs_auth = (
            top_entry.requires_authorization or top_cat in _SENSITIVE_CATEGORIES
        )
        if needs_auth and authorization_granted is not True:
            return IntentDecision(
                intent=top_cat,
                capability_id=None,
                script_signal=script,
                heuristic_score=top_score,
                score_type="heuristic_rule_score",
                confidence_label=_confidence_label(top_score, abstained=True),
                abstained=True,
                abstention_reason=(
                    f"Category '{top_cat.value}' requires explicit permission/"
                    "authorization before execution."
                ),
                requires_authorization=True,
                needs_clarification=False,
                safe_to_execute=False,
                fallback_capability_id=None,
                evidence=top_evidence,
                candidates=candidates,
            )

        return IntentDecision(
            intent=top_cat,
            capability_id=top_cap_id,
            script_signal=script,
            heuristic_score=top_score,
            score_type="heuristic_rule_score",
            confidence_label=_confidence_label(top_score, abstained=False),
            abstained=False,
            abstention_reason=None,
            requires_authorization=needs_auth,
            needs_clarification=False,
            safe_to_execute=True,
            fallback_capability_id=self._fallback_capability_id(),
            evidence=top_evidence,
            candidates=candidates,
        )

    def _abstain(
        self,
        *,
        intent: IntentCategory,
        script: ScriptSignal,
        reason: str,
        score: float = 0.0,
        candidates: tuple[IntentCandidate, ...] = (),
        evidence: tuple[str, ...] = (),
        needs_clarification: bool = True,
    ) -> IntentDecision:
        involves_sensitive = intent in _SENSITIVE_CATEGORIES or any(
            c.intent in _SENSITIVE_CATEGORIES for c in candidates
        )
        return IntentDecision(
            intent=intent,
            capability_id=None,
            script_signal=script,
            heuristic_score=score,
            score_type="heuristic_rule_score",
            confidence_label=_confidence_label(score, abstained=True),
            abstained=True,
            abstention_reason=reason,
            requires_authorization=involves_sensitive,
            needs_clarification=needs_clarification,
            safe_to_execute=False,
            fallback_capability_id=(
                None if involves_sensitive else self._fallback_capability_id()
            ),
            evidence=evidence,
            candidates=candidates,
        )


__all__ = [
    "AMBIGUITY_MARGIN_THRESHOLD",
    "CapabilityEntry",
    "DEFAULT_CAPABILITY_CATALOG",
    "IntentCandidate",
    "IntentCategory",
    "IntentDecision",
    "MAX_REQUEST_CHARS",
    "MIN_DECISION_SCORE",
    "ScriptSignal",
    "TomIntentRouter",
    "detect_script_signal",
]
