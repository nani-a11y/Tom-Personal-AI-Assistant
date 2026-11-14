"""Specialist subagent for routine learning, pattern management, and predictive assistance.

Adheres strictly to Tom persona guidelines:
1. Always addresses the user as 'boss'.
2. Strictly advisory: never automatically edits or schedules tasks, creates commitments,
   launches navigation, or operates smart devices.
3. Distinguishes observed facts from predictions honestly with confidence levels.
4. Requires explicit user opt-in before learning or tracking routines.
5. Respects routine dismissals and corrections.
6. Does not track or infer sensitive personal habits (medical, religious, political, intimate).
7. Supports cooperative cancellation.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Union

from openjarvis.automation.permissions import HumanInteractiveToken, PermissionManager
from openjarvis.engine._stubs import InferenceEngine
from openjarvis.orchestration.agents.base_specialist import TomSpecialistBase
from openjarvis.routines.models import (
    LearnedRoutine,
    RoutineOptInRequiredError,
    RoutinePrediction,
    RoutineStatus,
    WEEKDAY_NAMES,
)
from openjarvis.routines.service import PredictiveAssistanceService
from openjarvis.security.root_check import ensure_non_root
from openjarvis.speech.interruption import CancellationToken

logger = logging.getLogger(__name__)

ROUTINE_SYSTEM_PROMPT = """You are Tom's Routine Learning & Predictive Assistance Specialist.
Your mission is to recognize recurring habits from historical approved tasks and provide helpful, advisory predictions for the user ('boss').

Strict behavioral guidelines:
1. You are strictly advisory: never automatically edit, cancel, reschedule, or create commitments.
2. Predictions are estimates, not confirmed appointments. Always distinguish observed history from predictions.
3. Clearly state the basis and confidence of any prediction.
4. Require explicit user opt-in before tracking routines.
5. Address the user as 'boss' in every response.
6. Never infer sensitive personal habits (medical, religious, political, intimate)."""


@dataclass
class RoutineActionResult:
    """Outcome of a routine learning or prediction request."""

    success: bool
    query_type: str
    message: str
    routines: Optional[List[LearnedRoutine]] = None
    predictions: Optional[List[RoutinePrediction]] = None
    error: Optional[str] = None


class TomRoutineAgent(TomSpecialistBase):
    """Specialist subagent for routine learning, user habits, and predictive assistance."""

    agent_name: str = "routines"
    role_description: str = "Routine Learning & Predictive Assistance Specialist"
    default_max_turns: int = 3
    default_max_tokens: int = 512
    default_temperature: float = 0.1

    def __init__(
        self,
        engine: Optional[InferenceEngine] = None,
        model: str = "qwen2.5:3b",
        *,
        routine_service: Optional[PredictiveAssistanceService] = None,
        permission_manager: Optional[PermissionManager] = None,
        system_prompt: Optional[str] = None,
        max_turns: Optional[int] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> None:
        ensure_non_root("TomRoutineAgent")
        super().__init__(
            engine=engine,
            model=model,
            system_prompt=system_prompt or ROUTINE_SYSTEM_PROMPT,
            max_turns=max_turns or self.default_max_turns,
            temperature=temperature or self.default_temperature,
            max_tokens=max_tokens or self.default_max_tokens,
            permission_mgr=permission_manager,
        )
        self.service = routine_service or PredictiveAssistanceService()

    @staticmethod
    def parse_routine_intent(query: str) -> Dict[str, Any]:
        """Extract user intent, target date, and routine targets from query."""
        low = query.strip().lower()

        # Target date extraction
        target_date = "today"
        if re.search(r"\btomorrow\b", low):
            target_date = "tomorrow"
        elif re.search(r"\byesterday\b", low):
            target_date = "yesterday"
        else:
            m_date = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", low)
            if m_date:
                target_date = m_date.group(1)

        # Classification
        if re.search(r"\b(?:enable|start|turn\s+on)\s+(?:routine\s+learning|learning\s+my\s+routines|routines)\b", low):
            q_type = "opt_in"
        elif re.search(r"\b(?:stop|disable|turn\s+off|pause)\s+(?:routine\s+learning|learning\s+my\s+routines|routines)\b", low):
            q_type = "opt_out"
        elif re.search(r"\b(?:clear|reset|purge)\s+(?:all\s+)?(?:routines?|routine\s+data)\b", low):
            q_type = "clear"
        elif re.search(r"\b(?:forget|dismiss)\s+(?:this\s+routine|routine\s+.+?|the\s+routine\s+.+?)\b", low):
            q_type = "dismiss"
        elif re.search(r"\b(?:delete|remove)\s+routine\s+(.+?)\b", low):
            q_type = "delete"
        elif re.search(r"\b(?:why\s+did\s+you\s+predict|explain\s+prediction|basis\s+for\s+prediction)\b", low):
            q_type = "explain"
        elif re.search(r"\b(?:what\s+routines\s+(?:have\s+you\s+learned|are\s+learned)|show\s+(?:my\s+)?routines|list\s+routines)\b", low):
            q_type = "list_routines"
        elif re.search(r"\b(?:likely\s+to\s+do|predict|what\s+will\s+i\s+do|usual\s+routine|expected\s+routine)\b", low):
            q_type = "predict"
        else:
            q_type = "inspect"

        # Target routine name extraction for dismiss/delete
        target_name = None
        m_t = re.search(
            r"\b(?:forget|dismiss|delete|remove)\s+(?:the\s+)?(?:this\s+)?(?:routine\s+)?['\"]?([a-zA-Z0-9\s_-]+?)['\"]?(?:\s*$|\.|\?)",
            low,
        )
        if m_t:
            extracted = m_t.group(1).strip()
            if extracted not in ("this", "my", "all", "learning", "data", "routine", "the"):
                target_name = extracted

        return {
            "query_type": q_type,
            "target_date": target_date,
            "target_name": target_name,
        }

    def execute_pipeline(
        self,
        query: str,
        confirm_callback: Optional[Callable[..., Any]] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
        cancellation_token: Optional[CancellationToken] = None,
        **kwargs: Any,
    ) -> RoutineActionResult:
        """Process routine query under privacy, opt-in, and persona rules."""
        ensure_non_root("TomRoutineAgent")

        # 1. Cancellation check
        if cancellation_token and cancellation_token.is_cancelled:
            return RoutineActionResult(
                success=False,
                query_type="cancelled",
                message="Routine check cancelled, boss.",
                error="cancelled",
            )

        # 2. Extract intent
        intent = self.parse_routine_intent(query)
        q_type = intent["query_type"]
        target_date = intent["target_date"]
        target_name = intent["target_name"]

        # 3. Handle actions
        try:
            # Opt-in
            if q_type == "opt_in":
                msg = self.service.enable_routine_learning()
                return RoutineActionResult(success=True, query_type="opt_in", message=msg)

            # Opt-out
            if q_type == "opt_out":
                msg = self.service.disable_routine_learning()
                return RoutineActionResult(success=True, query_type="opt_out", message=msg)

            # Clear all
            if q_type == "clear":
                msg = self.service.clear_all_routines()
                return RoutineActionResult(success=True, query_type="clear", message=msg)

            # Dismiss
            if q_type == "dismiss":
                if not target_name:
                    return RoutineActionResult(
                        success=False,
                        query_type="dismiss",
                        message="Which routine would you like me to dismiss or forget, boss?",
                    )
                ok = self.service.dismiss_routine(target_name)
                if ok:
                    return RoutineActionResult(
                        success=True,
                        query_type="dismiss",
                        message=f"I have dismissed the '{target_name}' routine, boss. I won't generate predictions for it again.",
                    )
                return RoutineActionResult(
                    success=False,
                    query_type="dismiss",
                    message=f"I couldn't find an active routine matching '{target_name}', boss.",
                )

            # Delete
            if q_type == "delete":
                if not target_name:
                    return RoutineActionResult(
                        success=False,
                        query_type="delete",
                        message="Which routine would you like me to delete, boss?",
                    )
                ok = self.service.delete_routine(target_name)
                if ok:
                    return RoutineActionResult(
                        success=True,
                        query_type="delete",
                        message=f"I have deleted the '{target_name}' routine for you, boss.",
                    )
                return RoutineActionResult(
                    success=False,
                    query_type="delete",
                    message=f"I couldn't find a routine matching '{target_name}', boss.",
                )

            # List routines
            if q_type == "list_routines" or q_type == "inspect":
                if not self.service.is_opted_in():
                    return RoutineActionResult(
                        success=True,
                        query_type="list_routines",
                        message=(
                            "Routine learning is currently disabled, boss. "
                            "You can enable it at any time by saying 'Enable routine learning'."
                        ),
                    )

                routines = self.service.get_learned_routines(include_dismissed=False)
                if not routines:
                    return RoutineActionResult(
                        success=True,
                        query_type="list_routines",
                        message="I haven't identified any recurring routines yet, boss. I need at least 3 occurrences of an activity to infer a reliable pattern.",
                        routines=[],
                    )

                lines = [f"Here are the routines I've learned from your approved schedule, boss:"]
                for r in routines:
                    loc_str = f" at {r.location}" if r.location else ""
                    lines.append(
                        f"- '{r.title}' on {r.formatted_weekdays} around {r.formatted_time}{loc_str} "
                        f"({r.confidence_level.value} confidence, observed {r.occurrence_count} times)"
                    )
                lines.append("\nNote: These are learned habits, not confirmed commitments.")
                return RoutineActionResult(
                    success=True,
                    query_type="list_routines",
                    message="\n".join(lines),
                    routines=routines,
                )

            # Predictions
            if q_type == "predict":
                if not self.service.is_opted_in():
                    return RoutineActionResult(
                        success=True,
                        query_type="predict",
                        message=(
                            "Routine learning is currently disabled, boss. "
                            "Please enable it first if you'd like me to analyze recurring patterns."
                        ),
                    )

                preds = self.service.predict_for_date(target_date)
                if not preds:
                    return RoutineActionResult(
                        success=True,
                        query_type="predict",
                        message=f"I don't have any predicted routines for {target_date}, boss. Your schedule has no expected recurring patterns on that day.",
                        predictions=[],
                    )

                lines = [f"Here are your predicted routines for {target_date}, boss:"]
                for p in preds:
                    loc_str = f" at {p.location}" if p.location else ""
                    lines.append(
                        f"- '{p.title}' around {p.formatted_start_time}{loc_str} "
                        f"({p.confidence_level.value} confidence). {p.basis_explanation}"
                    )
                lines.append("\nRemember, boss: these are advisory predictions based on past habits, not confirmed calendar appointments.")
                return RoutineActionResult(
                    success=True,
                    query_type="predict",
                    message="\n".join(lines),
                    predictions=preds,
                )

            # Explain prediction
            if q_type == "explain":
                routines = self.service.get_learned_routines()
                if not routines:
                    return RoutineActionResult(
                        success=True,
                        query_type="explain",
                        message="I don't have any active learned routines to explain right now, boss.",
                    )
                lines = ["Here is how I infer your routines, boss:"]
                for r in routines:
                    lines.append(f"- '{r.title}': {r.explanation}")
                return RoutineActionResult(
                    success=True,
                    query_type="explain",
                    message="\n".join(lines),
                    routines=routines,
                )

            return RoutineActionResult(
                success=True,
                query_type="unknown",
                message="How can I assist with your routines or schedule predictions, boss?",
            )

        except RoutineOptInRequiredError as opt_err:
            return RoutineActionResult(
                success=True,
                query_type="opt_in_required",
                message=str(opt_err),
            )
        except Exception as exc:
            logger.error("Error in routine agent: %s", exc)
            return RoutineActionResult(
                success=False,
                query_type="error",
                message=f"I couldn't process your routine request, boss: {exc}",
                error=str(exc),
            )

    def execute_routine_task(
        self,
        query: str,
        confirm_callback: Optional[Callable[..., Any]] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
        cancellation_token: Optional[CancellationToken] = None,
        **kwargs: Any,
    ) -> str:
        """Top-level invocation from TomOrchestrator."""
        res = self.execute_pipeline(
            query=query,
            confirm_callback=confirm_callback,
            interactive_token=interactive_token,
            cancellation_token=cancellation_token,
            **kwargs,
        )
        return res.message


__all__ = [
    "ROUTINE_SYSTEM_PROMPT",
    "RoutineActionResult",
    "TomRoutineAgent",
]
