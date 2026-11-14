"""Routine learning and pattern extraction engine.

Identifies recurring habits, weekday frequencies, time-of-day clusters,
and travel patterns from historical user-approved tasks and appointments.
Produces honest, probabilistic predictions with explicit evidence tracking.
"""

from __future__ import annotations

import logging
import math
import re
import uuid
from collections import defaultdict
from datetime import datetime, time, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from openjarvis.routines.models import (
    LearnedRoutine,
    PredictionConfidence,
    RoutineOptInRequiredError,
    RoutinePatternType,
    RoutinePrediction,
    RoutineSettings,
    RoutineStatus,
    WEEKDAY_NAMES,
)
from openjarvis.routines.privacy import is_sensitive_activity
from openjarvis.routines.store import RoutineStore
from openjarvis.scheduling.models import ScheduleEntry
from openjarvis.security.root_check import ensure_non_root

logger = logging.getLogger(__name__)

# Prefixes to strip during activity normalization
_NORMALIZATION_PREFIXES = re.compile(
    r"^(?:attend\s+|go\s+to\s+|participate\s+in\s+|join\s+|check\s+|work\s+on\s+|weekly\s+|daily\s+)",
    re.IGNORECASE,
)


def normalize_activity_title(title: str) -> str:
    """Normalize activity title by stripping common prefixes and normalizing whitespace."""
    if not title:
        return ""
    cleaned = title.strip()
    cleaned = _NORMALIZATION_PREFIXES.sub("", cleaned).strip()
    # Collapse multiple whitespaces
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


class RoutineLearningEngine:
    """Algorithmic engine discovering recurring schedule patterns from approved history."""

    def __init__(self, store: Optional[RoutineStore] = None) -> None:
        ensure_non_root("RoutineLearningEngine")
        self.store = store or RoutineStore()

    def learn_from_history(
        self,
        entries: Sequence[ScheduleEntry],
        force: bool = False,
    ) -> List[LearnedRoutine]:
        """Analyze past approved schedule entries and update learned routines in the store.

        Raises:
            RoutineOptInRequiredError: If user has not opted into routine learning.
        """
        ensure_non_root("RoutineLearningEngine")
        settings = self.store.get_settings()

        if not settings.opted_in and not force:
            raise RoutineOptInRequiredError(
                "Routine learning is currently disabled, boss. Please enable routine learning first."
            )

        if not entries:
            return []

        # 1. Filter out sensitive items, entries without timestamps, and dismissed patterns
        valid_entries: List[ScheduleEntry] = []
        for e in entries:
            # Check sensitive content
            if is_sensitive_activity(e.title) or (e.location and is_sensitive_activity(e.location)):
                continue
            # Check if dismissed
            norm_title = normalize_activity_title(e.title)
            if self.store.is_pattern_dismissed(norm_title):
                continue
            valid_entries.append(e)

        # 2. Cluster entries by normalized title
        grouped: Dict[str, List[ScheduleEntry]] = defaultdict(list)
        for e in valid_entries:
            norm_title = normalize_activity_title(e.title)
            if len(norm_title) >= 3:
                grouped[norm_title.lower()].append(e)

        learned_routines: List[LearnedRoutine] = []

        # 3. Analyze each cluster
        for lower_title, group in grouped.items():
            if len(group) < settings.min_occurrences:
                # Insufficient evidence (e.g. fewer than 3 occurrences)
                logger.debug("Cluster '%s' has only %d occurrences (minimum %d required).", lower_title, len(group), settings.min_occurrences)
                continue

            # Sort cluster chronologically
            group.sort(key=lambda x: x.start_time)
            display_title = group[-1].title.strip()  # Most recent title formatting

            # Analyze start times (minutes from midnight)
            start_mins_list: List[int] = [e.start_time.hour * 60 + e.start_time.minute for e in group]
            avg_start_mins = sum(start_mins_list) / len(start_mins_list)

            # Variance / Standard deviation
            variance = sum((m - avg_start_mins) ** 2 for m in start_mins_list) / len(start_mins_list)
            std_dev = math.sqrt(variance)

            # If time variance is wildly irregular (> 2 hours spread on average), skip pattern
            if std_dev > (settings.time_tolerance_minutes * 2.5):
                logger.debug("Cluster '%s' has irregular start times (std_dev=%.1f mins).", lower_title, std_dev)
                continue

            # Analyze weekdays
            weekday_counts: Dict[int, int] = defaultdict(int)
            for e in group:
                weekday_counts[e.start_time.weekday()] += 1

            # Determine dominant weekdays (adapting threshold for daily vs weekly patterns)
            min_day_ratio = 0.10 if len(weekday_counts) >= 5 else 0.20
            dominant_weekdays = [
                w for w, cnt in weekday_counts.items() if (cnt / len(group)) >= min_day_ratio
            ]
            dominant_weekdays.sort()

            # Analyze typical duration
            durations = [e.duration_minutes for e in group if e.duration_minutes > 0]
            avg_duration = sum(durations) / len(durations) if durations else 60.0

            # Analyze location (if present in >= 50% of entries)
            locations = [e.location.strip() for e in group if e.location and e.location.strip()]
            loc_counts: Dict[str, int] = defaultdict(int)
            for l in locations:
                loc_counts[l] += 1
            typical_location: Optional[str] = None
            for l, count in loc_counts.items():
                if count / len(group) >= 0.5:
                    typical_location = l
                    break

            # Calculate confidence score (0.0 to 1.0)
            # Base confidence scales with count: 3 -> 0.65, 4 -> 0.75, 5+ -> 0.85+
            count_factor = min(0.95, 0.45 + (0.10 * len(group)))
            # Consistency penalty for standard deviation
            std_dev_penalty = min(0.25, (std_dev / 120.0) * 0.25)
            confidence = max(0.1, min(1.0, count_factor - std_dev_penalty))

            if confidence < settings.min_confidence:
                logger.debug("Cluster '%s' confidence %.2f below threshold %.2f", lower_title, confidence, settings.min_confidence)
                continue

            # Format typical start time
            avg_h = int(avg_start_mins // 60)
            avg_m = int(round(avg_start_mins % 60))
            if avg_m == 60:
                avg_h = (avg_h + 1) % 24
                avg_m = 0
            typical_time_str = f"{avg_h:02d}:{avg_m:02d}"

            # Pattern classification
            if len(dominant_weekdays) >= 5:
                pattern_type = RoutinePatternType.TIME_OF_DAY
            elif typical_location and settings.allow_travel_routines:
                pattern_type = RoutinePatternType.TRAVEL_DESTINATION
            else:
                pattern_type = RoutinePatternType.WEEKDAY_RECURRENCE

            # Build human-readable explanation
            days_str = ", ".join(WEEKDAY_NAMES[w] for w in dominant_weekdays)
            first_time_str = datetime(2000, 1, 1, avg_h, avg_m).strftime("%I:%M %p").lstrip("0")
            explanation = (
                f"Observed {len(group)} times on {days_str} around {first_time_str} "
                f"(confidence: {int(round(confidence * 100))}%)."
            )

            # Check if this routine was already stored
            existing = self.store.get_routine_by_title(display_title)
            routine_id = existing.id if existing else f"routine_{uuid.uuid4().hex[:8]}"

            routine = LearnedRoutine(
                id=routine_id,
                title=display_title,
                pattern_type=pattern_type,
                weekdays=dominant_weekdays,
                typical_start_time=typical_time_str,
                typical_duration_minutes=round(avg_duration, 1),
                location=typical_location,
                occurrence_count=len(group),
                confidence_score=round(confidence, 2),
                first_observed=group[0].start_time,
                last_observed=group[-1].start_time,
                status=RoutineStatus.ACTIVE,
                explanation=explanation,
            )

            self.store.save_routine(routine)
            learned_routines.append(routine)

        return learned_routines

    def predict_for_date(
        self,
        target_date: datetime,
        current_entries: Optional[List[ScheduleEntry]] = None,
    ) -> List[RoutinePrediction]:
        """Generate advisory predictions for target_date based on learned routines."""
        ensure_non_root("RoutineLearningEngine")
        settings = self.store.get_settings()

        if not settings.opted_in:
            return []

        active_routines = self.store.list_routines(include_dismissed=False)
        if not active_routines:
            return []

        target_weekday = target_date.weekday()
        target_day_str = target_date.strftime("%Y-%m-%d")
        predictions: List[RoutinePrediction] = []

        # Map current entries by start hour/minute to detect collisions/deviations
        current_times: List[Tuple[datetime, datetime, str]] = []
        if current_entries:
            for ce in current_entries:
                current_times.append((ce.start_time, ce.end_time, ce.title))

        for routine in active_routines:
            # Check if routine applies to target weekday
            if target_weekday not in routine.weekdays and len(routine.weekdays) < 7:
                continue

            # Calculate predicted start and end time
            try:
                h, m = map(int, routine.typical_start_time.split(":"))
                pred_start = target_date.replace(hour=h, minute=m, second=0, microsecond=0)
            except Exception:
                continue

            pred_end = pred_start + timedelta(minutes=routine.typical_duration_minutes)

            # Check if user already has this specific activity confirmed in schedule
            already_confirmed = False
            schedule_deviation = None

            for ce_start, ce_end, ce_title in current_times:
                # Check title similarity
                if normalize_activity_title(ce_title).lower() == normalize_activity_title(routine.title).lower():
                    already_confirmed = True
                    break

                # Check if a different activity occupies this timeslot
                if max(pred_start, ce_start) < min(pred_end, ce_end):
                    schedule_deviation = ce_title

            if already_confirmed:
                # Routine is already explicitly scheduled; no need to predict an unconfirmed action
                continue

            # Formulate advisory explanation
            time_fmt = pred_start.strftime("%I:%M %p").lstrip("0")
            day_name = WEEKDAY_NAMES[target_weekday]

            if schedule_deviation:
                basis = (
                    f"Your schedule looks different from your usual routine, boss: "
                    f"you usually have '{routine.title}' on {day_name}s around {time_fmt}, "
                    f"but '{schedule_deviation}' is scheduled instead. "
                    f"({routine.explanation})"
                )
                action_sugg = f"Should I check your schedule for '{routine.title}', boss?"
            else:
                basis = (
                    f"You usually have '{routine.title}' on {day_name}s around {time_fmt}. "
                    f"({routine.explanation})"
                )
                action_sugg = f"Should I check your schedule for '{routine.title}', boss?"

            pred = RoutinePrediction(
                prediction_id=f"pred_{uuid.uuid4().hex[:8]}",
                routine_id=routine.id,
                title=routine.title,
                predicted_start_time=pred_start,
                predicted_end_time=pred_end,
                location=routine.location,
                confidence=routine.confidence_score,
                confidence_level=routine.confidence_level,
                basis_explanation=basis,
                is_confirmed_appointment=False,
                suggested_action=action_sugg,
            )
            predictions.append(pred)

        # Sort predictions chronologically by start time
        predictions.sort(key=lambda p: p.predicted_start_time)
        return predictions


__all__ = [
    "RoutineLearningEngine",
    "normalize_activity_title",
]
