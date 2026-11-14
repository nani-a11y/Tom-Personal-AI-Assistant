"""Specialist subagent for travel-aware scheduling, proactive conflict detection, and departure calculations.

Adheres strictly to Tom persona guidelines:
1. Always addresses the user as 'boss'.
2. Advisory only: never automatically modifies, cancels, or creates appointments.
3. Clearly identifies simulated route estimates (is_simulated=True).
4. Explains why conflicts occur and states assumptions clearly.
5. Reports when real offline routing datasets/engines are missing.
6. Does not access user's current GPS location without verified permission.
7. Supports cooperative cancellation and clean error handling.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple, Union

from openjarvis.agents._stubs import AgentResult
from openjarvis.automation.permissions import HumanInteractiveToken, PermissionManager
from openjarvis.engine._stubs import InferenceEngine
from openjarvis.navigation.models import TravelMode
from openjarvis.orchestration.agents.base_specialist import TomSpecialistBase
from openjarvis.scheduling.models import (
    ConflictSeverity,
    ConflictType,
    ScheduleAnalysisResult,
    ScheduleConflict,
    SuggestedDeparture,
)
from openjarvis.scheduling.service import TravelAwareSchedulingService
from openjarvis.security.root_check import ensure_non_root
from openjarvis.speech.interruption import CancellationToken

logger = logging.getLogger(__name__)

SCHEDULING_SYSTEM_PROMPT = """You are Tom's Travel-Aware Scheduling & Conflict Specialist.
Your mission is to analyze schedules, appointments, deadlines, and travel feasibility for the user ('boss').

Strict behavioral guidelines:
1. You are strictly advisory: never automatically edit, cancel, reschedule, or create commitments.
2. If travel estimates are simulated, explicitly state that results are simulated.
3. If offline map datasets are not installed, state that real travel estimates are currently unavailable.
4. Explain clearly why any conflict or tight schedule warning was detected.
5. Address the user as 'boss' in every response.
6. Respect user location privacy: do not access current location without permission."""


@dataclass
class SchedulingActionResult:
    """Outcome of a schedule conflict analysis task."""

    success: bool
    query_type: str  # "schedule_check", "conflict_check", "departure_time", "cancelled", "error"
    message: str
    result: Optional[ScheduleAnalysisResult] = None
    has_conflicts: bool = False
    is_simulated: bool = False
    error: Optional[str] = None


class TomSchedulingAgent(TomSpecialistBase):
    """Specialist subagent for proactive schedule conflict detection and travel feasibility."""

    agent_name: str = "scheduling"
    role_description: str = "Travel-Aware Scheduling & Conflict Specialist"
    default_max_turns: int = 3
    default_max_tokens: int = 512
    default_temperature: float = 0.1

    def __init__(
        self,
        engine: Optional[InferenceEngine] = None,
        model: str = "qwen2.5:3b",
        *,
        scheduling_service: Optional[TravelAwareSchedulingService] = None,
        permission_manager: Optional[PermissionManager] = None,
        predictive_service: Optional[Any] = None,
        system_prompt: Optional[str] = None,
        max_turns: Optional[int] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> None:
        ensure_non_root("TomSchedulingAgent")
        super().__init__(
            engine=engine,
            model=model,
            system_prompt=system_prompt or SCHEDULING_SYSTEM_PROMPT,
            max_turns=max_turns or self.default_max_turns,
            temperature=temperature or self.default_temperature,
            max_tokens=max_tokens or self.default_max_tokens,
            permission_mgr=permission_manager,
        )
        self.service = scheduling_service or TravelAwareSchedulingService()
        self.predictive_service = predictive_service

    @staticmethod
    def parse_scheduling_intent(query: str) -> Dict[str, Any]:
        """Extract intent and target date from query."""
        low = query.strip().lower()

        # Target date extraction
        target_date = "today"
        if re.search(r"\btomorrow\b", low):
            target_date = "tomorrow"
        elif re.search(r"\byesterday\b", low):
            target_date = "yesterday"
        else:
            # Check for ISO or date pattern
            m_date = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", low)
            if m_date:
                target_date = m_date.group(1)

        # Travel mode extraction
        mode = TravelMode.DRIVING
        if re.search(r"\b(?:walking|walk|on\s+foot)\b", low):
            mode = TravelMode.WALKING
        elif re.search(r"\b(?:cycling|cycle|bicycle|bike)\b", low):
            mode = TravelMode.CYCLING
        elif re.search(r"\b(?:transit|bus|train|metro|public\s+transport)\b", low):
            mode = TravelMode.PUBLIC_TRANSPORT

        # Query classification
        if re.search(r"\b(?:when\s+should\s+i\s+leave|departure\s+time|when\s+to\s+leave)\b", low):
            q_type = "departure_time"
        elif re.search(r"\b(?:conflicts?|overlap|overlapping|tight\s+schedule|enough\s+travel\s+time)\b", low):
            q_type = "conflict_check"
        elif re.search(r"\b(?:reach\s+(?:my\s+)?(?:next\s+)?appointment|on\s+time|reach\s+on\s+time)\b", low):
            q_type = "reachability"
        else:
            q_type = "schedule_check"

        return {
            "query_type": q_type,
            "target_date": target_date,
            "travel_mode": mode,
        }

    def execute_pipeline(
        self,
        query: str,
        confirm_callback: Optional[Callable[..., Any]] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
        cancellation_token: Optional[CancellationToken] = None,
        **kwargs: Any,
    ) -> SchedulingActionResult:
        """Execute schedule conflict and departure analysis under strict persona and privacy rules."""
        ensure_non_root("TomSchedulingAgent")

        # 1. Cancellation check
        if cancellation_token and cancellation_token.is_cancelled:
            return SchedulingActionResult(
                success=False,
                query_type="cancelled",
                message="Schedule check cancelled, boss.",
                error="cancelled",
            )

        # 2. Extract intent
        intent = self.parse_scheduling_intent(query)
        q_type = intent["query_type"]
        target_date = intent["target_date"]
        mode = intent["travel_mode"]

        # 3. Execute analysis
        try:
            analysis = self.service.analyze_schedule_for_date(
                target_date=target_date,
                travel_mode=mode,
                auth_token=interactive_token,
            )

            # Format response text
            msg = self._format_analysis_response(analysis, q_type, mode)

            return SchedulingActionResult(
                success=True,
                query_type=q_type,
                message=msg,
                result=analysis,
                has_conflicts=len(analysis.conflicts) > 0,
                is_simulated=analysis.is_simulated,
            )

        except Exception as exc:
            logger.error("Schedule analysis error: %s", exc)
            return SchedulingActionResult(
                success=False,
                query_type=q_type,
                message=f"I couldn't analyze your schedule, boss: {exc}",
                error=str(exc),
            )

    def _format_analysis_response(
        self,
        analysis: ScheduleAnalysisResult,
        query_type: str,
        mode: TravelMode,
    ) -> str:
        """Synthesize canonical boss-addressed advice from analysis result."""
        date_label = analysis.date_analyzed

        # Case 1: No appointments on this day
        if analysis.entries_count == 0:
            return f"You don't have any appointments scheduled for {date_label}, boss."

        # Case 2: User specifically asked when to leave / departure time
        if query_type == "departure_time":
            if analysis.departure_suggestions:
                lines = [f"Here are your suggested departure times for {date_label}, boss:"]
                for s in analysis.departure_suggestions:
                    lines.append(f"- {s.explanation}")
                if analysis.is_simulated:
                    lines.append("Note: Travel estimates are simulated as local offline map datasets are not yet installed.")
                return "\n".join(lines)
            elif analysis.conflicts:
                return (
                    f"I couldn't calculate an exact departure time due to schedule conflicts, boss:\n"
                    + "\n".join(f"- {c.description}" for c in analysis.conflicts)
                )
            else:
                return (
                    f"Your appointments for {date_label} do not require inter-city transit or have no location set, boss."
                )

        # Case 3: Reachability check ("Can I reach my next appointment on time?")
        if query_type == "reachability":
            critical_conflicts = [
                c for c in analysis.conflicts if c.severity == ConflictSeverity.CRITICAL
            ]
            if critical_conflicts:
                lines = [
                    f"It will be difficult to reach all your appointments on time {date_label}, boss! "
                    f"I detected critical conflicts:"
                ]
                for c in critical_conflicts:
                    lines.append(f"- {c.description}")
                return "\n".join(lines)
            elif analysis.departure_suggestions:
                lines = [
                    f"Yes, boss, you can reach your appointments on time {date_label} with proper planning:"
                ]
                for s in analysis.departure_suggestions:
                    lines.append(f"- {s.explanation}")
                return "\n".join(lines)
            else:
                return f"Yes, boss, your schedule for {date_label} looks clear with no travel conflicts."

        # Case 4: General conflict check or schedule review
        if not analysis.conflicts:
            if analysis.departure_suggestions:
                lines = [
                    f"Your schedule for {date_label} looks clear with no conflicts, boss! "
                    f"You have {analysis.entries_count} scheduled entry/entries. Suggested departures:"
                ]
                for s in analysis.departure_suggestions:
                    lines.append(f"- {s.explanation}")
                return "\n".join(lines)
            return (
                f"Your schedule for {date_label} looks clear, boss! "
                f"You have {analysis.entries_count} scheduled entry/entries with no overlapping appointments or travel deficits."
            )

        # There are conflicts
        lines = [f"I found {len(analysis.conflicts)} potential schedule issue(s) for {date_label}, boss:"]
        for c in analysis.conflicts:
            lines.append(f"- {c.description}")

        if analysis.departure_suggestions:
            lines.append("\nSuggested departures for viable appointments:")
            for s in analysis.departure_suggestions:
                lines.append(f"- {s.explanation}")

        return "\n".join(lines)

    def execute_scheduling_task(
        self,
        query: str,
        confirm_callback: Optional[Callable[..., Any]] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
        cancellation_token: Optional[CancellationToken] = None,
        **kwargs: Any,
    ) -> str:
        """Top-level task execution invoked by TomOrchestrator."""
        res = self.execute_pipeline(
            query=query,
            confirm_callback=confirm_callback,
            interactive_token=interactive_token,
            cancellation_token=cancellation_token,
            **kwargs,
        )
        return res.message


__all__ = [
    "SCHEDULING_SYSTEM_PROMPT",
    "SchedulingActionResult",
    "TomSchedulingAgent",
]
