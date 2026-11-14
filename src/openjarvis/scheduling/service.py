"""Service orchestrator for travel-aware scheduling and conflict detection.

Coordinates between:
- Task/Appointment stores (TomTaskManager / SchedulerStore)
- Navigation routing services (NavigationService)
- Conflict detection algorithms (ConflictDetector)
- Non-root UID execution guards and local-only execution boundaries
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Union

from openjarvis.automation.permissions import HumanInteractiveToken
from openjarvis.navigation.models import (
    DestinationNotFoundError,
    NavigationError,
    ProviderUnavailableError,
    RouteResult,
    RoutingNotAvailableError,
    TravelMode,
)
from openjarvis.navigation.service import NavigationService
from openjarvis.scheduling.conflict_detector import ConflictDetector
from openjarvis.scheduling.models import (
    AnalysisError,
    InvalidScheduleEntryError,
    ScheduleAnalysisResult,
    ScheduleConflict,
    ScheduleEntry,
    SuggestedDeparture,
    TravelEstimate,
)
from openjarvis.security.root_check import ensure_non_root
from openjarvis.situational.tasks import TaskItem, TomTaskManager
from openjarvis.situational.temporal import get_current_time, get_relative_date

logger = logging.getLogger(__name__)

# Common regex patterns to detect appointments and extract locations
_APPOINTMENT_KEYWORDS = re.compile(
    r"\b(?:meeting|appointment|interview|consultation|doctor|dentist|class|lecture|exam|presentation|flight|train|conference|visit|session|dinner|lunch|breakfast)\b",
    re.IGNORECASE,
)
_LOCATION_EXTRACT_PATTERNS = [
    re.compile(r"\b(?:at|in)\s+([A-Z][a-zA-Z0-9\s,&.-]+?)(?:\s+(?:at|on|for|from|to|by|with|\.|\?|$))"),
    re.compile(r"\b(?:location|destination|venue|place):\s*([a-zA-Z0-9\s,&.-]+?)(?:$|\.|\?)", re.IGNORECASE),
]


class TravelAwareSchedulingService:
    """Central service analyzing schedules and travel feasibility for Tom."""

    def __init__(
        self,
        task_manager: Optional[TomTaskManager] = None,
        navigation_service: Optional[NavigationService] = None,
        conflict_detector: Optional[ConflictDetector] = None,
        default_buffer_minutes: float = 5.0,
        default_travel_mode: TravelMode = TravelMode.DRIVING,
    ) -> None:
        ensure_non_root("TravelAwareSchedulingService")
        self.task_manager = task_manager or TomTaskManager()
        self.navigation_service = navigation_service or NavigationService()
        self.conflict_detector = conflict_detector or ConflictDetector(
            default_buffer_minutes=default_buffer_minutes,
            default_travel_mode=default_travel_mode,
        )
        self.default_buffer_minutes = default_buffer_minutes
        self.default_travel_mode = default_travel_mode

    def parse_task_to_schedule_entry(self, task: TaskItem) -> Optional[ScheduleEntry]:
        """Convert a stored TaskItem into a typed ScheduleEntry if temporal data exists."""
        meta = task.metadata if isinstance(task.metadata, dict) else {}
        prompt = task.prompt.strip()

        # 1. Determine if this task represents an appointment
        is_appt = meta.get("is_appointment")
        if is_appt is None:
            # Check prompt keywords or metadata category
            category = str(meta.get("category", "")).lower()
            if category in ("appointment", "meeting", "event", "calendar"):
                is_appt = True
            elif _APPOINTMENT_KEYWORDS.search(prompt):
                is_appt = True
            else:
                is_appt = False

        # 2. Extract start and end times
        now = datetime.now().astimezone()
        start_dt: Optional[datetime] = None
        end_dt: Optional[datetime] = None

        raw_start = meta.get("start_time") or task.deadline or task.next_run
        if raw_start:
            try:
                start_dt = datetime.fromisoformat(str(raw_start))
                if start_dt.tzinfo is None:
                    start_dt = start_dt.replace(tzinfo=now.tzinfo)
            except Exception as exc:
                logger.debug("Could not parse start_time '%s': %s", raw_start, exc)

        if start_dt is None:
            # Cannot schedule an entry without a start or deadline timestamp
            return None

        raw_end = meta.get("end_time")
        if raw_end:
            try:
                end_dt = datetime.fromisoformat(str(raw_end))
                if end_dt.tzinfo is None:
                    end_dt = end_dt.replace(tzinfo=now.tzinfo)
            except Exception:
                pass

        if end_dt is None:
            # Default duration: from metadata or 60 minutes
            duration_mins = float(meta.get("duration_minutes", 60.0))
            end_dt = start_dt + timedelta(minutes=duration_mins)

        # 3. Extract location / destination
        loc = meta.get("location") or meta.get("destination")
        if not loc:
            for pat in _LOCATION_EXTRACT_PATTERNS:
                m = pat.search(prompt)
                if m:
                    extracted = m.group(1).strip().rstrip(".,;")
                    if len(extracted) >= 3:
                        loc = extracted
                        break

        try:
            return ScheduleEntry(
                id=task.id,
                title=prompt,
                start_time=start_dt,
                end_time=end_dt,
                location=str(loc).strip() if loc else None,
                is_appointment=bool(is_appt),
                priority=task.priority,
                metadata=meta,
            )
        except InvalidScheduleEntryError as ise_err:
            logger.debug("Skipping invalid entry %s: %s", task.id, ise_err)
            return None

    def estimate_travel(
        self,
        origin: str,
        destination: str,
        travel_mode: TravelMode = TravelMode.DRIVING,
        auth_token: Optional[HumanInteractiveToken] = None,
    ) -> Optional[TravelEstimate]:
        """Estimate travel metrics using NavigationService without fabricating data."""
        ensure_non_root("TravelAwareSchedulingService")

        if not origin or not destination:
            return None

        try:
            route = self.navigation_service.plan_route(
                origin=origin,
                destination=destination,
                travel_mode=travel_mode,
                auth_token=auth_token,
            )
            return TravelEstimate(
                origin=origin,
                destination=destination,
                travel_mode=travel_mode,
                distance_km=route.distance_km,
                duration_minutes=route.duration_minutes,
                duration_seconds=route.total_duration_seconds,
                formatted_duration=route.formatted_duration,
                is_simulated=route.is_simulated,
                provider_id=route.provider_id,
            )
        except RoutingNotAvailableError as rna_err:
            logger.info("Routing not available for travel estimate: %s", rna_err)
            return TravelEstimate(
                origin=origin,
                destination=destination,
                travel_mode=travel_mode,
                distance_km=0.0,
                duration_minutes=0.0,
                duration_seconds=0.0,
                formatted_duration="Unavailable",
                is_simulated=False,
                error=f"Offline routing unavailable: {rna_err}",
            )
        except DestinationNotFoundError as dnf_err:
            logger.debug("Destination not found for travel estimate: %s", dnf_err)
            return TravelEstimate(
                origin=origin,
                destination=destination,
                travel_mode=travel_mode,
                distance_km=0.0,
                duration_minutes=0.0,
                duration_seconds=0.0,
                formatted_duration="Location unresolved",
                is_simulated=False,
                error=f"Unresolved location: {dnf_err}",
            )
        except ProviderUnavailableError as pu_err:
            logger.debug("Provider unavailable for travel estimate: %s", pu_err)
            return TravelEstimate(
                origin=origin,
                destination=destination,
                travel_mode=travel_mode,
                distance_km=0.0,
                duration_minutes=0.0,
                duration_seconds=0.0,
                formatted_duration="Provider offline",
                is_simulated=False,
                error=f"Navigation provider offline: {pu_err}",
            )
        except Exception as exc:
            logger.error("Unexpected error estimating travel from '%s' to '%s': %s", origin, destination, exc)
            return TravelEstimate(
                origin=origin,
                destination=destination,
                travel_mode=travel_mode,
                distance_km=0.0,
                duration_minutes=0.0,
                duration_seconds=0.0,
                formatted_duration="Error",
                is_simulated=False,
                error=str(exc),
            )

    def analyze_schedule_for_date(
        self,
        target_date: Optional[Union[datetime, str]] = None,
        *,
        buffer_minutes: Optional[float] = None,
        travel_mode: Optional[TravelMode] = None,
        origin_for_first_entry: Optional[str] = None,
        auth_token: Optional[HumanInteractiveToken] = None,
    ) -> ScheduleAnalysisResult:
        """Fetch tasks from store, filter for target_date, and execute conflict analysis."""
        ensure_non_root("TravelAwareSchedulingService")

        now = datetime.now().astimezone()
        analysis_date: datetime
        date_label: str

        if target_date is None or (isinstance(target_date, str) and target_date.lower() == "today"):
            analysis_date = now
            date_label = "today"
        elif isinstance(target_date, str) and target_date.lower() == "tomorrow":
            analysis_date = now + timedelta(days=1)
            date_label = "tomorrow"
        elif isinstance(target_date, str):
            try:
                analysis_date = datetime.fromisoformat(target_date)
                if analysis_date.tzinfo is None:
                    analysis_date = analysis_date.replace(tzinfo=now.tzinfo)
                date_label = analysis_date.strftime("%Y-%m-%d")
            except Exception:
                analysis_date = now
                date_label = target_date
        elif isinstance(target_date, datetime):
            analysis_date = target_date.astimezone() if target_date.tzinfo else target_date.replace(tzinfo=now.tzinfo)
            date_label = analysis_date.strftime("%Y-%m-%d")
        else:
            analysis_date = now
            date_label = "today"

        # Start and end of target day
        start_of_day = analysis_date.replace(hour=0, minute=0, second=0, microsecond=0)
        end_of_day = analysis_date.replace(hour=23, minute=59, second=59, microsecond=999999)

        # 1. Fetch all tasks from storage
        all_tasks = self.task_manager.list_tasks(include_completed=False)
        day_entries: List[ScheduleEntry] = []

        for task in all_tasks:
            entry = self.parse_task_to_schedule_entry(task)
            if entry is not None:
                # Check if entry intersects target day
                if (entry.start_time <= end_of_day) and (entry.end_time >= start_of_day):
                    day_entries.append(entry)

        # 2. Origin for first entry: check if current location is authorized and available
        effective_origin = origin_for_first_entry
        if not effective_origin and self.navigation_service.has_current_location():
            if self.navigation_service.location_gate.is_location_authorized(token=auth_token):
                try:
                    curr_loc = self.navigation_service.get_current_location(auth_token=auth_token)
                    effective_origin = curr_loc.display_name
                except Exception:
                    pass

        # 3. Create travel estimator bound to auth_token
        def _estimator(orig: str, dest: str, mode: TravelMode) -> Optional[TravelEstimate]:
            return self.estimate_travel(orig, dest, mode, auth_token=auth_token)

        # 4. Run conflict detection
        return self.conflict_detector.analyze_schedule(
            entries=day_entries,
            travel_estimator=_estimator,
            date_label=date_label,
            origin_for_first_entry=effective_origin,
            buffer_minutes=buffer_minutes or self.default_buffer_minutes,
            travel_mode=travel_mode or self.default_travel_mode,
        )

    def analyze_entries(
        self,
        entries: List[ScheduleEntry],
        *,
        date_label: Optional[str] = None,
        buffer_minutes: Optional[float] = None,
        travel_mode: Optional[TravelMode] = None,
        origin_for_first_entry: Optional[str] = None,
        auth_token: Optional[HumanInteractiveToken] = None,
    ) -> ScheduleAnalysisResult:
        """Analyze a specific list of ScheduleEntry objects directly."""
        ensure_non_root("TravelAwareSchedulingService")

        def _estimator(orig: str, dest: str, mode: TravelMode) -> Optional[TravelEstimate]:
            return self.estimate_travel(orig, dest, mode, auth_token=auth_token)

        return self.conflict_detector.analyze_schedule(
            entries=entries,
            travel_estimator=_estimator,
            date_label=date_label,
            origin_for_first_entry=origin_for_first_entry,
            buffer_minutes=buffer_minutes or self.default_buffer_minutes,
            travel_mode=travel_mode or self.default_travel_mode,
        )


__all__ = ["TravelAwareSchedulingService"]
