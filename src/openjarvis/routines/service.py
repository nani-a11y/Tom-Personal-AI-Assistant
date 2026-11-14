"""Predictive assistance and routine coordination service.

Acts as the single point of coordination between Task Storage, Travel-Aware Scheduling,
Routine Learning, and Orchestration.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Union

from openjarvis.routines.engine import RoutineLearningEngine
from openjarvis.routines.models import (
    LearnedRoutine,
    RoutineOptInRequiredError,
    RoutinePrediction,
    RoutineSettings,
    RoutineStatus,
)
from openjarvis.routines.store import RoutineStore
from openjarvis.scheduling.models import ScheduleEntry
from openjarvis.scheduling.service import TravelAwareSchedulingService
from openjarvis.security.root_check import ensure_non_root
from openjarvis.situational.tasks import TaskItem, TomTaskManager

logger = logging.getLogger(__name__)


class PredictiveAssistanceService:
    """High-level service managing routine learning, user opt-in, and predictive assistance."""

    def __init__(
        self,
        store: Optional[RoutineStore] = None,
        learning_engine: Optional[RoutineLearningEngine] = None,
        task_manager: Optional[TomTaskManager] = None,
        scheduling_service: Optional[TravelAwareSchedulingService] = None,
    ) -> None:
        ensure_non_root("PredictiveAssistanceService")
        self.store = store or RoutineStore()
        self.engine = learning_engine or RoutineLearningEngine(store=self.store)
        self.task_manager = task_manager or TomTaskManager()
        self.scheduling_service = scheduling_service or TravelAwareSchedulingService(
            task_manager=self.task_manager
        )

    # -----------------------------------------------------------------------
    # Opt-In / Opt-Out Controls
    # -----------------------------------------------------------------------

    def enable_routine_learning(self) -> str:
        """Explicitly enable routine learning and perform initial pattern ingestion."""
        ensure_non_root("PredictiveAssistanceService")
        self.store.set_opt_in(True)
        routines = self.learn_from_history()
        count = len(routines)
        if count > 0:
            return f"Routine learning has been enabled, boss. I analyzed your past schedule and identified {count} routine pattern(s)."
        return "Routine learning has been enabled, boss. As you schedule and complete activities, I will identify recurring patterns for you."

    def disable_routine_learning(self) -> str:
        """Disable routine learning so no future patterns are collected or inferred."""
        ensure_non_root("PredictiveAssistanceService")
        self.store.set_opt_in(False)
        return "Routine learning has been stopped, boss. I will not infer or update any schedule routines."

    def is_opted_in(self) -> bool:
        return self.store.is_opted_in()

    # -----------------------------------------------------------------------
    # Learning Ingestion
    # -----------------------------------------------------------------------

    def learn_from_history(self, force: bool = False) -> List[LearnedRoutine]:
        """Fetch all historical approved tasks, parse into ScheduleEntries, and learn patterns."""
        ensure_non_root("PredictiveAssistanceService")
        if not self.is_opted_in() and not force:
            raise RoutineOptInRequiredError(
                "Routine learning is currently disabled, boss. Please enable routine learning first."
            )

        # 1. Fetch all tasks (both active and completed)
        all_tasks = self.task_manager.list_tasks(include_completed=True)
        entries: List[ScheduleEntry] = []

        for task in all_tasks:
            entry = self.scheduling_service.parse_task_to_schedule_entry(task)
            if entry is not None:
                entries.append(entry)

        # 2. Feed to learning engine
        return self.engine.learn_from_history(entries, force=force)

    def learn_from_entries(self, entries: List[ScheduleEntry], force: bool = False) -> List[LearnedRoutine]:
        """Learn patterns directly from an explicit list of ScheduleEntry objects."""
        ensure_non_root("PredictiveAssistanceService")
        return self.engine.learn_from_history(entries, force=force)

    # -----------------------------------------------------------------------
    # Routine Management (Inspect, Correct, Dismiss, Delete, Clear)
    # -----------------------------------------------------------------------

    def get_learned_routines(self, include_dismissed: bool = False) -> List[LearnedRoutine]:
        ensure_non_root("PredictiveAssistanceService")
        return self.store.list_routines(include_dismissed=include_dismissed)

    def find_routine(self, query: str) -> Optional[LearnedRoutine]:
        """Find routine by exact ID or case-insensitive title search."""
        q_clean = query.strip().lower()
        # Direct ID
        r = self.store.get_routine(query.strip())
        if r:
            return r
        # Title match
        for r in self.store.list_routines(include_dismissed=True):
            if r.title.strip().lower() == q_clean or q_clean in r.title.strip().lower():
                return r
        return None

    def dismiss_routine(self, identifier: str) -> bool:
        """Dismiss a routine so it never produces predictions again."""
        ensure_non_root("PredictiveAssistanceService")
        r = self.find_routine(identifier)
        if not r:
            return False
        return self.store.dismiss_routine(r.id)

    def delete_routine(self, identifier: str) -> bool:
        """Permanently delete a routine."""
        ensure_non_root("PredictiveAssistanceService")
        r = self.find_routine(identifier)
        if not r:
            return False
        return self.store.delete_routine(r.id)

    def correct_routine(
        self,
        identifier: str,
        new_time: Optional[str] = None,
        new_days: Optional[List[int]] = None,
        new_duration: Optional[float] = None,
    ) -> bool:
        """Allow user to manually correct an inferred routine's time or days."""
        ensure_non_root("PredictiveAssistanceService")
        r = self.find_routine(identifier)
        if not r:
            return False

        if new_time:
            # Validate HH:MM
            parts = new_time.split(":")
            if len(parts) == 2 and 0 <= int(parts[0]) <= 23 and 0 <= int(parts[1]) <= 59:
                r.typical_start_time = new_time
        if new_days is not None:
            r.weekdays = sorted([d for d in new_days if 0 <= d <= 6])
        if new_duration is not None and new_duration > 0:
            r.typical_duration_minutes = float(new_duration)

        r.explanation += " (User corrected)"
        self.store.save_routine(r)
        return True

    def clear_all_routines(self) -> str:
        """Purge all learned routines while keeping opt-in settings."""
        ensure_non_root("PredictiveAssistanceService")
        self.store.clear_all(keep_settings=True)
        return "I have cleared all learned routine data for you, boss."

    # -----------------------------------------------------------------------
    # Predictions
    # -----------------------------------------------------------------------

    def predict_for_date(
        self,
        target_date: Optional[Union[datetime, str]] = None,
    ) -> List[RoutinePrediction]:
        """Produce advisory predictions for target date against current scheduled commitments."""
        ensure_non_root("PredictiveAssistanceService")
        if not self.is_opted_in():
            return []

        now = datetime.now().astimezone()
        target_dt: datetime

        if target_date is None or (isinstance(target_date, str) and target_date.lower() == "today"):
            target_dt = now
        elif isinstance(target_date, str) and target_date.lower() == "tomorrow":
            target_dt = now + timedelta(days=1)
        elif isinstance(target_date, str) and target_date.lower() == "yesterday":
            target_dt = now - timedelta(days=1)
        elif isinstance(target_date, str):
            try:
                target_dt = datetime.fromisoformat(target_date)
                if target_dt.tzinfo is None:
                    target_dt = target_dt.replace(tzinfo=now.tzinfo)
            except Exception:
                target_dt = now
        elif isinstance(target_date, datetime):
            target_dt = target_date.astimezone() if target_date.tzinfo else target_date.replace(tzinfo=now.tzinfo)
        else:
            target_dt = now

        # Get existing scheduled entries for this target date to detect overlaps/deviations
        sched_res = self.scheduling_service.analyze_schedule_for_date(target_dt)
        current_entries = sched_res.entries

        # In case store routines are empty, attempt quick learning scan
        if not self.store.list_routines(include_dismissed=False):
            try:
                self.learn_from_history()
            except Exception:
                pass

        return self.engine.predict_for_date(target_dt, current_entries=current_entries)


__all__ = ["PredictiveAssistanceService"]
