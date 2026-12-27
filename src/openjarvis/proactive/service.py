"""Deterministic, explainable predictive assistance service (Phase 11).

Reuses Tom's existing local task/memory data sources without introducing
heavyweight ML dependencies, continuous surveillance, or autonomous execution:
- Detects upcoming deadlines, scheduling conflicts, overdue/neglected tasks,
  and recurring task title patterns from explicitly authorized local sources.
- Distinguishes observed facts from predicted suggestions with explicit
  evidence and confidence labels.
- Applies fail-closed ``BoundaryGuard``, ``CredentialStripper``, path masking,
  and ``<untrusted_content>`` framing to all surfaced task/memory excerpts.
- Suppresses duplicate suggestions via stable SHA-256 fingerprints.
- Respects user opt-out flags, per-source enablement, and quiet hours.
- Never mutates tasks, sends messages, operates devices, or executes commands.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from openjarvis.security.boundary import BoundaryGuard
from openjarvis.security.credential_stripper import CredentialStripper
from openjarvis.security.prompt_guard import wrap_untrusted_content

logger = logging.getLogger(__name__)

_USER_HOME_PATH_RE = re.compile(r"(?:/home/[^/\s'\"]+|/Users/[^/\s'\"]+)")
_NORMALIZE_TITLE_RE = re.compile(r"[^a-z0-9]+")
_SENSITIVE_SOURCE_RE = re.compile(
    r"\b(password|passphrase|passwd|api[-_]?key|secret|token|credential|ssn|"
    r"credit\s*card|bank\s*account|private\s*key|medical|diagnosis)\b",
    re.IGNORECASE,
)

MAX_SUGGESTIONS_DEFAULT = 20
DEFAULT_DEADLINE_HORIZON_DAYS = 7
DEFAULT_OVERDUE_NEGLECT_DAYS = 3
DEFAULT_RECURRING_MIN_COUNT = 2


def _mask_paths(text: str) -> str:
    return _USER_HOME_PATH_RE.sub("~", text)


def _normalize_title(title: str) -> str:
    return _NORMALIZE_TITLE_RE.sub(" ", (title or "").lower()).strip()


def _parse_iso_date(raw: Optional[str]) -> Optional[date]:
    if not raw:
        return None
    text = str(raw).strip()
    if len(text) >= 10:
        try:
            return date.fromisoformat(text[:10])
        except ValueError:
            pass
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt.date()
    except ValueError:
        return None


def _is_in_quiet_hours(now_dt: datetime, start_hour: int, end_hour: int) -> bool:
    """Return True if ``now_dt.hour`` falls within ``[start_hour, end_hour)``."""
    h = now_dt.hour
    s = start_hour % 24
    e = end_hour % 24
    if s == e:
        return False
    if s < e:
        return s <= h < e
    return h >= s or h < e


@dataclass(frozen=True, slots=True)
class ProactiveConfig:
    """User-controlled settings for local predictive assistance."""

    enabled: bool = True
    enable_tasks_source: bool = True
    enable_personal_tasks_source: bool = True
    enable_memory_source: bool = False  # Opt-in only
    deadline_horizon_days: int = DEFAULT_DEADLINE_HORIZON_DAYS
    overdue_neglect_days: int = DEFAULT_OVERDUE_NEGLECT_DAYS
    recurring_min_count: int = DEFAULT_RECURRING_MIN_COUNT
    max_suggestions: int = MAX_SUGGESTIONS_DEFAULT
    quiet_hours_enabled: bool = False
    quiet_hours_start: int = 22
    quiet_hours_end: int = 7

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "sources": {
                "tasks": self.enable_tasks_source,
                "personal_tasks": self.enable_personal_tasks_source,
                "memory": self.enable_memory_source,
            },
            "deadline_horizon_days": self.deadline_horizon_days,
            "overdue_neglect_days": self.overdue_neglect_days,
            "recurring_min_count": self.recurring_min_count,
            "max_suggestions": self.max_suggestions,
            "quiet_hours": {
                "enabled": self.quiet_hours_enabled,
                "start_hour": self.quiet_hours_start,
                "end_hour": self.quiet_hours_end,
            },
        }


@dataclass(frozen=True, slots=True)
class TaskSnapshot:
    """Normalized read-only task record consumed by predictive analysis."""

    task_id: str
    title: str
    status: str = "open"
    priority: str = "normal"
    due_date: Optional[str] = None
    source: str = "personal_tasks"


@dataclass(frozen=True, slots=True)
class MemorySnapshot:
    """Normalized read-only memory snippet (opt-in source only)."""

    key: str
    content: str
    category: str = "project"


@dataclass(frozen=True, slots=True)
class Suggestion:
    """Explainable, non-executable proactive suggestion."""

    suggestion_id: str
    kind: str  # deadline | conflict | overdue | recurring_pattern | context
    title: str
    summary: str
    evidence: str
    evidence_untrusted: str
    fact_vs_prediction: str  # "observed_fact" | "predicted_pattern"
    confidence: str  # "high" | "medium" | "low"
    source: str
    requires_user_action: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "suggestion_id": self.suggestion_id,
            "kind": self.kind,
            "title": self.title,
            "summary": self.summary,
            "evidence": self.evidence,
            "evidence_untrusted": self.evidence_untrusted,
            "fact_vs_prediction": self.fact_vs_prediction,
            "confidence": self.confidence,
            "source": self.source,
            "requires_user_action": self.requires_user_action,
        }

    def __repr__(self) -> str:
        return (
            f"<Suggestion id={self.suggestion_id!r} kind={self.kind!r} "
            f"confidence={self.confidence!r} source={self.source!r}>"
        )


@dataclass(frozen=True, slots=True)
class ProactiveStatus:
    """Read-only configuration and readiness summary for predictive assistance."""

    enabled: bool
    enabled_sources: Tuple[str, ...]
    quiet_hours_active: bool
    autonomous_execution_enabled: bool = False
    suppressed_fingerprints_count: int = 0
    config: Dict[str, Any] = field(default_factory=dict)


def _fingerprint(kind: str, key: str) -> str:
    raw = f"{kind}:{key}".encode("utf-8")
    return f"psug_{hashlib.sha256(raw).hexdigest()[:12]}"


class PredictiveAssistanceService:
    """Deterministic, local-only, read-only predictive assistance engine."""

    def __init__(
        self,
        *,
        config: Optional[ProactiveConfig] = None,
        boundary_guard: Optional[BoundaryGuard] = None,
        stripper: Optional[CredentialStripper] = None,
    ) -> None:
        self._config = config or ProactiveConfig()
        self._boundary_guard = (
            boundary_guard
            if boundary_guard is not None
            else BoundaryGuard(mode="redact", enabled=True, require_scanners=True)
        )
        self._stripper = stripper or CredentialStripper()
        self._seen_fingerprints: dict[str, None] = {}
        self._max_seen_fingerprints = 2048

    @property
    def config(self) -> ProactiveConfig:
        return self._config

    def update_config(self, config: ProactiveConfig) -> None:
        """Replace active user configuration (never triggers background jobs)."""
        self._config = config

    def clear_suppressed(self) -> None:
        """Reset duplicate-suppression fingerprint cache."""
        self._seen_fingerprints.clear()

    def _sanitize_and_wrap(self, text: str, *, source: str) -> Tuple[str, str]:
        scanned = self._boundary_guard.scan_outbound(
            text, destination=f"proactive:{source}"
        )
        stripped = self._stripper.strip(scanned)
        clean = _mask_paths(stripped).strip()
        wrapped = wrap_untrusted_content(
            clean, source=f"tom_proactive_{source}", data_type="suggestion_evidence"
        )
        return clean, wrapped

    def _is_sensitive_text(self, text: str) -> bool:
        if not text:
            return False
        if _SENSITIVE_SOURCE_RE.search(text):
            return True
        if self._stripper.strip(text) != text:
            return True
        return False

    def status(self, *, now: Optional[datetime] = None) -> ProactiveStatus:
        """Report enabled sources, quiet-hours state, and opt-out configuration."""
        now_dt = now or datetime.now(timezone.utc)
        sources: List[str] = []
        if self._config.enable_tasks_source:
            sources.append("tasks")
        if self._config.enable_personal_tasks_source:
            sources.append("personal_tasks")
        if self._config.enable_memory_source:
            sources.append("memory")
        quiet = self._config.quiet_hours_enabled and _is_in_quiet_hours(
            now_dt, self._config.quiet_hours_start, self._config.quiet_hours_end
        )
        return ProactiveStatus(
            enabled=self._config.enabled,
            enabled_sources=tuple(sources),
            quiet_hours_active=quiet,
            autonomous_execution_enabled=False,
            suppressed_fingerprints_count=len(self._seen_fingerprints),
            config=self._config.to_dict(),
        )

    def load_local_tasks(self) -> List[TaskSnapshot]:
        """Load open/completed tasks read-only from authorized local stores."""
        snapshots: List[TaskSnapshot] = []
        if self._config.enable_personal_tasks_source:
            try:
                from openjarvis.core.config import DEFAULT_CONFIG_DIR
                from openjarvis.mcp.personal_tasks import PersonalTaskStore

                db_path = DEFAULT_CONFIG_DIR / "personal_tasks.db"
                if db_path.is_file():
                    with PersonalTaskStore(db_path=db_path, read_only=True) as store:
                        for item in store.list_tasks(include_completed=True, limit=100):
                            snapshots.append(
                                TaskSnapshot(
                                    task_id=item.id,
                                    title=item.title,
                                    status=item.status,
                                    priority=item.priority,
                                    due_date=item.due_date,
                                    source="personal_tasks",
                                )
                            )
            except Exception as exc:
                logger.debug("Personal task read skipped: %s", type(exc).__name__)

        if self._config.enable_tasks_source:
            try:
                from openjarvis.situational.tasks import TomTaskManager

                mgr = TomTaskManager(read_only=True)
                try:
                    for item in mgr.list_tasks(
                        include_completed=True, user_tasks_only=True
                    ):
                        snapshots.append(
                            TaskSnapshot(
                                task_id=str(getattr(item, "id", "")),
                                title=str(getattr(item, "prompt", "")),
                                status=str(getattr(item, "status", "open")),
                                priority=str(getattr(item, "priority", "normal")),
                                due_date=getattr(item, "deadline", None),
                                source="tasks",
                            )
                        )
                finally:
                    close_fn = getattr(mgr, "close", None)
                    if callable(close_fn):
                        close_fn()
            except Exception as exc:
                logger.debug("Scheduler task read skipped: %s", type(exc).__name__)

        return snapshots

    def generate_suggestions(
        self,
        *,
        tasks: Optional[Sequence[TaskSnapshot]] = None,
        memories: Optional[Sequence[MemorySnapshot]] = None,
        now: Optional[datetime] = None,
        deduplicate: bool = True,
    ) -> List[Suggestion]:
        """Generate explainable, non-executable suggestions from local data.

        Never modifies tasks, sends notifications, or executes actions.
        """
        if not self._config.enabled:
            return []

        now_dt = now or datetime.now(timezone.utc)
        if self._config.quiet_hours_enabled and _is_in_quiet_hours(
            now_dt, self._config.quiet_hours_start, self._config.quiet_hours_end
        ):
            return []

        today = now_dt.date()
        allowed_sources: set[str] = set()
        if self._config.enable_tasks_source:
            allowed_sources.add("tasks")
        if self._config.enable_personal_tasks_source:
            allowed_sources.add("personal_tasks")

        raw_tasks = list(tasks) if tasks is not None else self.load_local_tasks()
        filtered_tasks = [
            t
            for t in raw_tasks
            if t.source in allowed_sources and not self._is_sensitive_text(t.title)
        ]

        candidates: List[Suggestion] = []

        def _emit(
            *,
            kind: str,
            dedupe_key: str,
            title: str,
            summary: str,
            raw_evidence: str,
            fact_vs_prediction: str,
            confidence: str,
            source: str,
        ) -> None:
            sid = _fingerprint(kind, dedupe_key)
            if deduplicate and sid in self._seen_fingerprints:
                return
            clean_ev, wrapped_ev = self._sanitize_and_wrap(raw_evidence, source=source)
            clean_title, _ = self._sanitize_and_wrap(title, source=source)
            clean_summary, _ = self._sanitize_and_wrap(summary, source=source)
            candidates.append(
                Suggestion(
                    suggestion_id=sid,
                    kind=kind,
                    title=clean_title,
                    summary=clean_summary,
                    evidence=clean_ev,
                    evidence_untrusted=wrapped_ev,
                    fact_vs_prediction=fact_vs_prediction,
                    confidence=confidence,
                    source=source,
                    requires_user_action=True,
                )
            )

        open_by_date: Dict[date, List[TaskSnapshot]] = {}
        title_counts: Counter[str] = Counter()
        title_samples: Dict[str, str] = {}

        for task in filtered_tasks:
            norm = _normalize_title(task.title)
            if norm:
                title_counts[norm] += 1
                title_samples.setdefault(norm, task.title)

            if task.status not in ("open", "active"):
                continue

            due = _parse_iso_date(task.due_date)
            if due is None:
                continue

            open_by_date.setdefault(due, []).append(task)
            delta_days = (due - today).days
            if delta_days < 0:
                days_late = abs(delta_days)
                _emit(
                    kind="overdue",
                    dedupe_key=f"{task.task_id}:{due.isoformat()}",
                    title=f"Overdue task: {task.title}",
                    summary=(
                        f"Task due {due.isoformat()} is overdue by {days_late} day(s)."
                    ),
                    raw_evidence=(
                        f"task_id={task.task_id}, due={due.isoformat()}, "
                        f"status={task.status}, priority={task.priority}"
                    ),
                    fact_vs_prediction="observed_fact",
                    confidence="high",
                    source=task.source,
                )
            elif delta_days <= self._config.deadline_horizon_days:
                when = "today" if delta_days == 0 else f"in {delta_days} day(s)"
                _emit(
                    kind="deadline",
                    dedupe_key=f"{task.task_id}:{due.isoformat()}",
                    title=f"Upcoming deadline: {task.title}",
                    summary=f"Due {when} ({due.isoformat()}).",
                    raw_evidence=(
                        f"task_id={task.task_id}, due={due.isoformat()}, "
                        f"priority={task.priority}"
                    ),
                    fact_vs_prediction="observed_fact",
                    confidence="high",
                    source=task.source,
                )

        # Scheduling conflict detection (multiple open tasks sharing same due date).
        for due_dt, group in sorted(open_by_date.items()):
            if len(group) >= 2:
                names = ", ".join(t.title for t in group[:4])
                ids = ",".join(sorted(t.task_id for t in group))
                _emit(
                    kind="conflict",
                    dedupe_key=f"{due_dt.isoformat()}:{ids}",
                    title=f"Same-day task cluster on {due_dt.isoformat()}",
                    summary=(
                        f"{len(group)} open tasks share due date "
                        f"{due_dt.isoformat()}: {names}."
                    ),
                    raw_evidence=f"due={due_dt.isoformat()}, count={len(group)}",
                    fact_vs_prediction="observed_fact",
                    confidence="high",
                    source="tasks",
                )

        # Recurring task pattern detection (explicitly predicted, not observed fact).
        for norm_title, count in title_counts.most_common():
            if count >= max(2, self._config.recurring_min_count):
                sample = title_samples[norm_title]
                _emit(
                    kind="recurring_pattern",
                    dedupe_key=f"{norm_title}:{count}",
                    title=f"Possible recurring task: {sample}",
                    summary=(
                        f"'{sample}' appears {count} time(s) in local task history. "
                        "Consider reviewing if it should be tracked regularly."
                    ),
                    raw_evidence=f"normalized_title={norm_title}, occurrences={count}",
                    fact_vs_prediction="predicted_pattern",
                    confidence="medium" if count >= 3 else "low",
                    source="tasks",
                )

        # Opt-in contextual memory suggestions (sensitive items excluded).
        if self._config.enable_memory_source and memories:
            for mem in memories:
                if self._is_sensitive_text(mem.key) or self._is_sensitive_text(
                    mem.content
                ):
                    continue
                _emit(
                    kind="context",
                    dedupe_key=f"{mem.category}:{mem.key}",
                    title=f"Context note: {mem.key}",
                    summary="Relevant opt-in local memory item available for review.",
                    raw_evidence=f"category={mem.category}, key={mem.key}",
                    fact_vs_prediction="observed_fact",
                    confidence="low",
                    source="memory",
                )

        selected = candidates[: max(1, int(self._config.max_suggestions))]
        if deduplicate:
            for item in selected:
                self._seen_fingerprints.pop(item.suggestion_id, None)
                self._seen_fingerprints[item.suggestion_id] = None
            while len(self._seen_fingerprints) > self._max_seen_fingerprints:
                self._seen_fingerprints.pop(next(iter(self._seen_fingerprints)))
        return selected


__all__ = [
    "DEFAULT_DEADLINE_HORIZON_DAYS",
    "DEFAULT_OVERDUE_NEGLECT_DAYS",
    "DEFAULT_RECURRING_MIN_COUNT",
    "MAX_SUGGESTIONS_DEFAULT",
    "MemorySnapshot",
    "PredictiveAssistanceService",
    "ProactiveConfig",
    "ProactiveStatus",
    "Suggestion",
    "TaskSnapshot",
]
