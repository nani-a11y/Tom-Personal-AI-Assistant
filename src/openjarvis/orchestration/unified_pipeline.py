"""Tom Unified Integration & Assurance — single 10-step request lifecycle.

Connects Tom's three native Phase 1–3 foundations through one consistent,
secure, CPU-friendly request lifecycle:

    User Input (text or voice)
      → 1. Accept & validate request
      → 2. Normalize & sanitize input
      → 3. Route via TomIntentRouter (non-executing)
      → 4. Resolve capability against live UnifiedCapabilityRegistry
      → 5. Check availability & execution-disabled state
      → 6. Enforce permission & policy boundary (strict bool check; fail closed)
      → 7. Validate capability input schema
      → 8. Execute ONLY through registered handler (cancel/timeout aware)
      → 9. Normalize & sanitize response (never expose raw tracebacks/secrets)
      → 10. Return typed UnifiedResponse

Design invariants:
- Zero new dependencies, zero model downloads, zero cloud fallback.
- Never executes on an abstained or unauthorized decision.
- Active security testing remains strictly disabled (``EXECUTION_DISABLED``).
- Voice is an input/output modality passing through the exact same lifecycle.
- Cybersecurity is a specialist capability behind the same permission boundary.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping, Optional

from openjarvis.orchestration.intent_intelligence import (
    DEFAULT_CAPABILITY_CATALOG,
    MAX_REQUEST_CHARS,
    CapabilityEntry,
    IntentCategory,
    IntentDecision,
    TomIntentRouter,
)
from openjarvis.security.boundary import BoundaryGuard
from openjarvis.security.credential_stripper import CredentialStripper
from openjarvis.security.prompt_guard import (
    sanitize_untrusted_content,
    wrap_untrusted_content,
)

logger = logging.getLogger(__name__)

_USER_HOME_PATH_RE = re.compile(r"(?:/home/[^/\s'\"]+|/Users/[^/\s'\"]+)")
DEFAULT_TIMEOUT_SECONDS = 15.0
MAX_TIMEOUT_SECONDS = 120.0

CapabilityHandler = Callable[[str, Mapping[str, Any]], dict[str, Any]]
InputValidator = Callable[[Mapping[str, Any]], Optional[str]]


class ExecutionOutcome(str, Enum):
    """Consistent normalized outcome codes across the unified lifecycle."""

    SUCCESS = "success"
    UNKNOWN_INTENT = "unknown_intent"
    AMBIGUOUS_INTENT = "ambiguous_intent"
    CAPABILITY_UNAVAILABLE = "capability_unavailable"
    STALE_REGISTRATION = "stale_registration"
    PERMISSION_REQUIRED = "permission_required"
    PERMISSION_DENIED = "permission_denied"
    EXECUTION_DISABLED = "execution_disabled"
    INVALID_INPUT = "invalid_input"
    BACKEND_UNAVAILABLE = "backend_unavailable"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    MALFORMED_RESULT = "malformed_result"
    CAPABILITY_FAILURE = "capability_failure"


@dataclass(frozen=True)
class RegisteredCapability:
    """Live capability record uniting metadata with an optional safe handler."""

    entry: CapabilityEntry
    handler: Optional[CapabilityHandler] = None
    input_validator: Optional[InputValidator] = None
    execution_disabled: bool = False
    disabled_reason: str = ""
    local_only: bool = True


class UnifiedCapabilityRegistry:
    """Single live source of truth wrapping ``DEFAULT_CAPABILITY_CATALOG``."""

    def __init__(
        self,
        entries: Optional[tuple[CapabilityEntry, ...]] = None,
    ) -> None:
        self._records: dict[str, RegisteredCapability] = {}
        self._by_category: dict[IntentCategory, CapabilityEntry] = {}
        self._lock = threading.Lock()
        for entry in entries if entries is not None else DEFAULT_CAPABILITY_CATALOG:
            self._records[entry.capability_id] = RegisteredCapability(entry=entry)
            self._by_category[entry.category] = entry

    def register_handler(
        self,
        capability_id: str,
        handler: Optional[CapabilityHandler],
        *,
        available: Optional[bool] = None,
        input_validator: Optional[InputValidator] = None,
        execution_disabled: bool = False,
        disabled_reason: str = "",
    ) -> None:
        with self._lock:
            existing = self._records.get(capability_id)
            if existing is None:
                raise KeyError(
                    f"Cannot attach handler to unknown capability '{capability_id}'."
                )
            entry = existing.entry
            if available is not None and available != entry.available:
                entry = CapabilityEntry(
                    capability_id=entry.capability_id,
                    category=entry.category,
                    available=available,
                    requires_authorization=entry.requires_authorization,
                    description=entry.description,
                )
                self._by_category[entry.category] = entry
            self._records[capability_id] = RegisteredCapability(
                entry=entry,
                handler=handler,
                input_validator=input_validator,
                execution_disabled=execution_disabled,
                disabled_reason=disabled_reason,
                local_only=existing.local_only,
            )

    def remove(self, capability_id: str) -> None:
        """Remove a capability (used to verify stale-registration handling)."""
        with self._lock:
            rec = self._records.pop(capability_id, None)
            if rec is not None:
                self._by_category.pop(rec.entry.category, None)

    def get(self, capability_id: str) -> Optional[RegisteredCapability]:
        with self._lock:
            return self._records.get(capability_id)

    def category_map(self) -> dict[IntentCategory, CapabilityEntry]:
        with self._lock:
            return dict(self._by_category)

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "capability_id": rec.entry.capability_id,
                    "category": rec.entry.category.value,
                    "available": rec.entry.available,
                    "has_handler": rec.handler is not None,
                    "requires_authorization": rec.entry.requires_authorization,
                    "execution_disabled": rec.execution_disabled,
                    "local_only": rec.local_only,
                }
                for rec in self._records.values()
            ]


@dataclass(frozen=True)
class UnifiedRequest:
    """Normalized request entering Tom's unified lifecycle."""

    text: str
    modality: str = "text"  # "text" | "voice"
    authorization_granted: bool = False
    input_payload: Optional[dict[str, Any]] = None
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    voice_language: Optional[str] = None
    cancel_event: Optional[threading.Event] = None


@dataclass(frozen=True)
class UnifiedResponse:
    """Sanitized, typed result returned from Tom's unified lifecycle."""

    outcome: ExecutionOutcome
    intent: str
    capability_id: Optional[str]
    local_only: bool
    message: str
    data: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    latency_ms: float = 0.0
    sanitized: bool = True
    abstained: bool = False
    requires_authorization: bool = False
    intent_decision: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"outcome": self.outcome.value}


def _mask_paths(text: str) -> str:
    return _USER_HOME_PATH_RE.sub("<user_home>", text)


def _default_cyber_analysis_handler(
    text: str, payload: Mapping[str, Any]
) -> dict[str, Any]:
    """Read-only native cybersecurity knowledge or JSON report analysis."""
    from openjarvis.security.cyber_intelligence import (
        CyberReportAnalyzer,
        explain_security_concept,
        list_security_concepts,
    )

    raw_report = payload.get("report_bytes")
    if raw_report is not None:
        if not isinstance(raw_report, (bytes, bytearray)):
            raise ValueError("report_bytes must be bytes.")
        report = CyberReportAnalyzer().analyze_bytes(bytes(raw_report))
        return {
            "mode": "report_analysis",
            "report": report.to_dict(),
        }

    concept = payload.get("concept")
    if isinstance(concept, str) and concept.strip():
        entry = explain_security_concept(concept)
        return {"mode": "concept_explanation", "concept": entry.to_dict()}

    # Best-effort keyword lookup in offline defensive knowledge base
    lower = text.lower()
    for key in list_security_concepts():
        if key.replace("_", " ") in lower or key in lower:
            entry = explain_security_concept(key)
            return {"mode": "concept_explanation", "concept": entry.to_dict()}

    return {
        "mode": "overview",
        "available_concepts": list_security_concepts(),
        "note": "Provide 'concept' or 'report_bytes' for detailed defensive analysis.",
    }


def _default_cyber_testing_handler(
    _text: str, _payload: Mapping[str, Any]
) -> dict[str, Any]:
    """Defensive planning only; active execution stays strictly disabled."""
    raise RuntimeError("Active security testing is disabled in Phase 4.")


def _default_voice_status_handler(
    _text: str, _payload: Mapping[str, Any]
) -> dict[str, Any]:
    """Return local voice readiness without activating microphone capture."""
    from openjarvis.speech.duplex_session import (
        DEFAULT_VOICE_ID,
        KOKORO_SUPPORTED_LANGS,
    )

    return {
        "mode": "interruptible_half_duplex",
        "true_full_duplex": False,
        "default_voice": DEFAULT_VOICE_ID,
        "kokoro_tts_languages": sorted(KOKORO_SUPPORTED_LANGS.keys()),
        "microphone_activated": False,
    }


def build_default_registry() -> UnifiedCapabilityRegistry:
    """Build the default live registry connecting Phase 1–3 native handlers."""
    reg = UnifiedCapabilityRegistry()
    reg.register_handler(
        "tom.security.analysis",
        _default_cyber_analysis_handler,
        available=True,
    )
    reg.register_handler(
        "tom.security.authorized_test",
        _default_cyber_testing_handler,
        available=True,
        execution_disabled=True,
        disabled_reason=(
            "Active security testing is disabled pending explicit approval "
            "of an external testing backend."
        ),
    )
    reg.register_handler(
        "tom.voice.session",
        _default_voice_status_handler,
        available=True,
    )
    return reg


class TomUnifiedPipeline:
    """Cohesive 10-step request lifecycle reusing Tom's native foundations."""

    def __init__(
        self,
        registry: Optional[UnifiedCapabilityRegistry] = None,
        *,
        router: Optional[TomIntentRouter] = None,
        boundary_guard: Optional[BoundaryGuard] = None,
        stripper: Optional[CredentialStripper] = None,
    ) -> None:
        self._registry = registry if registry is not None else build_default_registry()
        self._router = (
            router
            if router is not None
            else TomIntentRouter(capabilities=self._registry.category_map())
        )
        self._boundary_guard = (
            boundary_guard
            if boundary_guard is not None
            else BoundaryGuard(mode="redact", enabled=True, require_scanners=True)
        )
        self._stripper = stripper or CredentialStripper()

    @property
    def registry(self) -> UnifiedCapabilityRegistry:
        return self._registry

    def _sanitize_text(self, text: str, *, source: str) -> str:
        if not text:
            return ""
        scanned = self._boundary_guard.scan_outbound(
            str(text), destination=f"unified_pipeline:{source}"
        )
        stripped = self._stripper.strip(scanned)
        return sanitize_untrusted_content(_mask_paths(stripped))

    def _sanitize_data(self, value: Any, *, key: str = "") -> Any:
        # Preserve already-framed evidence fields without double-escaping tags.
        if key == "evidence_framed" and isinstance(value, str):
            return value
        if isinstance(value, str):
            return self._sanitize_text(value, source="response_data")
        if isinstance(value, dict):
            return {
                str(k): self._sanitize_data(v, key=str(k)) for k, v in value.items()
            }
        if isinstance(value, list):
            return [self._sanitize_data(item, key=key) for item in value]
        if isinstance(value, tuple):
            return [self._sanitize_data(item, key=key) for item in value]
        return value

    def _elapsed_ms(self, t0: float) -> float:
        return round((time.perf_counter() - t0) * 1000.0, 3)

    def handle(self, request: UnifiedRequest) -> UnifiedResponse:
        """Process one text or voice request through the full 10-step lifecycle."""
        t0 = time.perf_counter()

        # 1. Accept & validate request
        if not isinstance(request, UnifiedRequest):
            return UnifiedResponse(
                outcome=ExecutionOutcome.INVALID_INPUT,
                intent=IntentCategory.UNKNOWN.value,
                capability_id=None,
                local_only=True,
                message="Invalid request object.",
                latency_ms=self._elapsed_ms(t0),
            )
        if request.cancel_event is not None and request.cancel_event.is_set():
            return UnifiedResponse(
                outcome=ExecutionOutcome.CANCELLED,
                intent=IntentCategory.UNKNOWN.value,
                capability_id=None,
                local_only=True,
                message="Request cancelled before processing.",
                latency_ms=self._elapsed_ms(t0),
            )
        if request.modality not in ("text", "voice"):
            return UnifiedResponse(
                outcome=ExecutionOutcome.INVALID_INPUT,
                intent=IntentCategory.UNKNOWN.value,
                capability_id=None,
                local_only=True,
                message="Unsupported modality; expected 'text' or 'voice'.",
                latency_ms=self._elapsed_ms(t0),
            )
        if (
            not isinstance(request.text, str)
            or not request.text.strip()
            or len(request.text) > MAX_REQUEST_CHARS
        ):
            msg = (
                "Empty voice transcription; please try speaking again."
                if request.modality == "voice"
                and isinstance(request.text, str)
                and not request.text.strip()
                else f"Request text must be 1-{MAX_REQUEST_CHARS} characters."
            )
            return UnifiedResponse(
                outcome=ExecutionOutcome.INVALID_INPUT,
                intent=IntentCategory.UNKNOWN.value,
                capability_id=None,
                local_only=True,
                message=msg,
                latency_ms=self._elapsed_ms(t0),
            )
        if (
            isinstance(request.timeout_seconds, bool)
            or not isinstance(request.timeout_seconds, (int, float))
            or not (0.05 <= float(request.timeout_seconds) <= MAX_TIMEOUT_SECONDS)
        ):
            return UnifiedResponse(
                outcome=ExecutionOutcome.INVALID_INPUT,
                intent=IntentCategory.UNKNOWN.value,
                capability_id=None,
                local_only=True,
                message=(
                    f"timeout_seconds must be between 0.05 and {MAX_TIMEOUT_SECONDS}."
                ),
                latency_ms=self._elapsed_ms(t0),
            )
        payload: dict[str, Any] = {}
        if request.input_payload is not None:
            if not isinstance(request.input_payload, dict):
                return UnifiedResponse(
                    outcome=ExecutionOutcome.INVALID_INPUT,
                    intent=IntentCategory.UNKNOWN.value,
                    capability_id=None,
                    local_only=True,
                    message="input_payload must be a dictionary.",
                    latency_ms=self._elapsed_ms(t0),
                )
            payload = dict(request.input_payload)

        # 2. Normalize & sanitize input
        normalized_text = self._sanitize_text(
            request.text.strip(), source=request.modality
        )
        warnings: list[str] = []
        if request.modality == "voice":
            payload["transcript_framed"] = wrap_untrusted_content(
                normalized_text, source="local_voice_stt", data_type="transcript"
            )
            if request.voice_language:
                payload.setdefault("voice_language", request.voice_language)

        # 3. Route via TomIntentRouter (non-executing; strict bool authz!)
        auth_ok = request.authorization_granted is True
        decision: IntentDecision = self._router.route(
            normalized_text, authorization_granted=auth_ok
        )
        decision_dict = decision.to_dict()

        if decision.abstained:
            if decision.requires_authorization:
                return UnifiedResponse(
                    outcome=ExecutionOutcome.PERMISSION_REQUIRED,
                    intent=decision.intent.value,
                    capability_id=None,
                    local_only=True,
                    message=(
                        decision.abstention_reason
                        or "Explicit authorization is required before execution."
                    ),
                    abstained=True,
                    requires_authorization=True,
                    latency_ms=self._elapsed_ms(t0),
                    intent_decision=decision_dict,
                )
            if decision.intent == IntentCategory.UNKNOWN:
                return UnifiedResponse(
                    outcome=ExecutionOutcome.UNKNOWN_INTENT,
                    intent=decision.intent.value,
                    capability_id=None,
                    local_only=True,
                    message=(
                        decision.abstention_reason
                        or "Could not determine intent; please clarify."
                    ),
                    abstained=True,
                    latency_ms=self._elapsed_ms(t0),
                    intent_decision=decision_dict,
                )
            if decision.needs_clarification:
                return UnifiedResponse(
                    outcome=ExecutionOutcome.AMBIGUOUS_INTENT,
                    intent=decision.intent.value,
                    capability_id=None,
                    local_only=True,
                    message=(
                        decision.abstention_reason
                        or "Multiple capabilities match; please clarify."
                    ),
                    abstained=True,
                    latency_ms=self._elapsed_ms(t0),
                    intent_decision=decision_dict,
                )
            return UnifiedResponse(
                outcome=ExecutionOutcome.CAPABILITY_UNAVAILABLE,
                intent=decision.intent.value,
                capability_id=None,
                local_only=True,
                message=(
                    decision.abstention_reason
                    or "Requested capability is unavailable on this host."
                ),
                abstained=True,
                latency_ms=self._elapsed_ms(t0),
                intent_decision=decision_dict,
            )

        # 4. Resolve against LIVE registry (catches stale router references)
        cap_id = decision.capability_id
        rec = self._registry.get(cap_id) if cap_id else None
        if rec is None:
            return UnifiedResponse(
                outcome=ExecutionOutcome.STALE_REGISTRATION,
                intent=decision.intent.value,
                capability_id=cap_id,
                local_only=True,
                message=f"Capability '{cap_id}' is no longer registered.",
                abstained=True,
                latency_ms=self._elapsed_ms(t0),
                intent_decision=decision_dict,
            )

        # 5. Check live availability & execution-disabled state
        if rec.execution_disabled:
            return UnifiedResponse(
                outcome=ExecutionOutcome.EXECUTION_DISABLED,
                intent=decision.intent.value,
                capability_id=cap_id,
                local_only=rec.local_only,
                message=rec.disabled_reason or "Capability execution is disabled.",
                requires_authorization=rec.entry.requires_authorization,
                latency_ms=self._elapsed_ms(t0),
                intent_decision=decision_dict,
            )
        if not rec.entry.available:
            return UnifiedResponse(
                outcome=ExecutionOutcome.CAPABILITY_UNAVAILABLE,
                intent=decision.intent.value,
                capability_id=cap_id,
                local_only=rec.local_only,
                message=f"Capability '{cap_id}' is currently unavailable.",
                latency_ms=self._elapsed_ms(t0),
                intent_decision=decision_dict,
            )

        # 6. Double-check permission & policy boundary at execution gate
        if rec.entry.requires_authorization and not auth_ok:
            return UnifiedResponse(
                outcome=ExecutionOutcome.PERMISSION_DENIED,
                intent=decision.intent.value,
                capability_id=cap_id,
                local_only=rec.local_only,
                message="Permission denied: explicit authorization is required.",
                requires_authorization=True,
                latency_ms=self._elapsed_ms(t0),
                intent_decision=decision_dict,
            )

        if rec.handler is None:
            return UnifiedResponse(
                outcome=ExecutionOutcome.BACKEND_UNAVAILABLE,
                intent=decision.intent.value,
                capability_id=cap_id,
                local_only=rec.local_only,
                message=(f"No runtime handler is attached for capability '{cap_id}'."),
                latency_ms=self._elapsed_ms(t0),
                intent_decision=decision_dict,
            )

        # 7. Validate capability input schema
        if rec.input_validator is not None:
            try:
                val_err = rec.input_validator(payload)
            except Exception as exc:
                logger.warning(
                    "Validator for capability '%s' failed: %s",
                    cap_id,
                    type(exc).__name__,
                )
                return UnifiedResponse(
                    outcome=ExecutionOutcome.INVALID_INPUT,
                    intent=decision.intent.value,
                    capability_id=cap_id,
                    local_only=rec.local_only,
                    message=self._sanitize_text(str(exc), source="validation"),
                    latency_ms=self._elapsed_ms(t0),
                    intent_decision=decision_dict,
                )
            if val_err:
                return UnifiedResponse(
                    outcome=ExecutionOutcome.INVALID_INPUT,
                    intent=decision.intent.value,
                    capability_id=cap_id,
                    local_only=rec.local_only,
                    message=self._sanitize_text(val_err, source="validation"),
                    latency_ms=self._elapsed_ms(t0),
                    intent_decision=decision_dict,
                )

        # 8. Execute through registered handler on a daemon thread so timeouts
        # never hang process shutdown, while polling cancel_event mid-flight.
        if request.cancel_event is not None and request.cancel_event.is_set():
            return UnifiedResponse(
                outcome=ExecutionOutcome.CANCELLED,
                intent=decision.intent.value,
                capability_id=cap_id,
                local_only=rec.local_only,
                message="Request cancelled before capability execution.",
                latency_ms=self._elapsed_ms(t0),
                intent_decision=decision_dict,
            )

        done_event = threading.Event()
        result_box: dict[str, Any] = {}

        def _worker() -> None:
            try:
                result_box["value"] = rec.handler(normalized_text, payload)
            except BaseException as exc:  # pragma: no cover - surfaced below
                result_box["error"] = exc
            finally:
                done_event.set()

        worker = threading.Thread(target=_worker, name=f"tom-cap-{cap_id}", daemon=True)
        worker.start()

        deadline = time.monotonic() + float(request.timeout_seconds)
        while not done_event.is_set():
            if request.cancel_event is not None and request.cancel_event.is_set():
                return UnifiedResponse(
                    outcome=ExecutionOutcome.CANCELLED,
                    intent=decision.intent.value,
                    capability_id=cap_id,
                    local_only=rec.local_only,
                    message="Request cancelled during capability execution.",
                    latency_ms=self._elapsed_ms(t0),
                    intent_decision=decision_dict,
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return UnifiedResponse(
                    outcome=ExecutionOutcome.TIMEOUT,
                    intent=decision.intent.value,
                    capability_id=cap_id,
                    local_only=rec.local_only,
                    message=(
                        f"Capability '{cap_id}' timed out after "
                        f"{request.timeout_seconds}s."
                    ),
                    latency_ms=self._elapsed_ms(t0),
                    intent_decision=decision_dict,
                )
            done_event.wait(timeout=min(remaining, 0.02))

        if "error" in result_box:
            exc = result_box["error"]
            logger.warning("Capability '%s' failed: %s", cap_id, type(exc).__name__)
            safe_msg = self._sanitize_text(str(exc), source="capability_error")
            return UnifiedResponse(
                outcome=ExecutionOutcome.CAPABILITY_FAILURE,
                intent=decision.intent.value,
                capability_id=cap_id,
                local_only=rec.local_only,
                message=f"Capability '{cap_id}' failed: {safe_msg}",
                latency_ms=self._elapsed_ms(t0),
                intent_decision=decision_dict,
            )

        raw_result = result_box.get("value")

        # 9. Normalize, validate result shape & recursively sanitize output
        if not isinstance(raw_result, dict):
            return UnifiedResponse(
                outcome=ExecutionOutcome.MALFORMED_RESULT,
                intent=decision.intent.value,
                capability_id=cap_id,
                local_only=rec.local_only,
                message=f"Capability '{cap_id}' returned a malformed result.",
                latency_ms=self._elapsed_ms(t0),
                intent_decision=decision_dict,
            )

        safe_data = self._sanitize_data(raw_result)

        # 10. Return typed, sanitized response
        return UnifiedResponse(
            outcome=ExecutionOutcome.SUCCESS,
            intent=decision.intent.value,
            capability_id=cap_id,
            local_only=rec.local_only,
            message=f"Completed via '{cap_id}'.",
            data=safe_data,
            warnings=tuple(warnings),
            latency_ms=self._elapsed_ms(t0),
            intent_decision=decision_dict,
        )


__all__ = [
    "CapabilityHandler",
    "DEFAULT_TIMEOUT_SECONDS",
    "ExecutionOutcome",
    "InputValidator",
    "MAX_TIMEOUT_SECONDS",
    "RegisteredCapability",
    "TomUnifiedPipeline",
    "UnifiedCapabilityRegistry",
    "UnifiedRequest",
    "UnifiedResponse",
    "build_default_registry",
]
