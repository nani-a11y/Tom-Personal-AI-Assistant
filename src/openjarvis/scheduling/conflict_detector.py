"""Pure logic engine for schedule conflict detection and departure time calculations.

Implements:
- Overlapping appointment detection
- Insufficient travel time detection between consecutive appointments
- Tight schedule margin analysis
- Missing destination tracking
- Travel-aware departure time calculation with configurable preparation buffers
- Non-root execution guards
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional

from openjarvis.navigation.models import TravelMode
from openjarvis.scheduling.models import (
    ConflictSeverity,
    ConflictType,
    ScheduleAnalysisResult,
    ScheduleConflict,
    ScheduleEntry,
    SuggestedDeparture,
    TravelEstimate,
)
from openjarvis.security.root_check import ensure_non_root

logger = logging.getLogger(__name__)


class ConflictDetector:
    """Evaluates schedules and transit times to identify potential conflicts and departure times."""

    def __init__(
        self,
        default_buffer_minutes: float = 5.0,
        default_travel_mode: TravelMode = TravelMode.DRIVING,
    ) -> None:
        ensure_non_root("ConflictDetector")
        self.default_buffer_minutes = max(0.0, float(default_buffer_minutes))
        self.default_travel_mode = default_travel_mode

    def analyze_schedule(
        self,
        entries: List[ScheduleEntry],
        travel_estimator: Optional[
            Callable[[str, str, TravelMode], Optional[TravelEstimate]]
        ] = None,
        *,
        date_label: Optional[str] = None,
        origin_for_first_entry: Optional[str] = None,
        buffer_minutes: Optional[float] = None,
        travel_mode: Optional[TravelMode] = None,
    ) -> ScheduleAnalysisResult:
        """Analyze a list of schedule entries for temporal and travel conflicts."""
        ensure_non_root("ConflictDetector")

        buf_mins = self.default_buffer_minutes if buffer_minutes is None else max(0.0, float(buffer_minutes))
        mode = travel_mode or self.default_travel_mode

        if not entries:
            return ScheduleAnalysisResult(
                date_analyzed=date_label or datetime.now().strftime("%Y-%m-%d"),
                entries_count=0,
                entries=[],
                conflicts=[],
                departure_suggestions=[],
                has_critical_conflicts=False,
                is_simulated=False,
                explanation="No scheduled appointments found for this time period, boss.",
            )

        # 1. Separate appointments from flexible/unbounded tasks
        appointments = [e for e in entries if e.is_appointment]
        appointments.sort(key=lambda x: x.start_time)

        conflicts: List[ScheduleConflict] = []
        departure_suggestions: List[SuggestedDeparture] = []
        has_simulated_estimates = False

        # 2. Check for overlapping appointments
        overlapping_ids: set[str] = set()
        for i in range(len(appointments)):
            a = appointments[i]
            for j in range(i + 1, len(appointments)):
                b = appointments[j]
                # If b starts before a ends -> overlap!
                if b.start_time < a.end_time:
                    overlap_duration = (
                        min(a.end_time, b.end_time) - max(a.start_time, b.start_time)
                    ).total_seconds() / 60.0
                    overlap_mins = int(round(overlap_duration))
                    desc = (
                        f"Overlapping appointments detected, boss: '{a.title}' ({a.formatted_time_range}) "
                        f"and '{b.title}' ({b.formatted_time_range}) overlap by {overlap_mins} mins."
                    )
                    conflicts.append(
                        ScheduleConflict(
                            conflict_type=ConflictType.OVERLAPPING_APPOINTMENTS,
                            severity=ConflictSeverity.CRITICAL,
                            description=desc,
                            entries=[a, b],
                            details={
                                "overlap_minutes": overlap_duration,
                                "first_entry_id": a.id,
                                "second_entry_id": b.id,
                            },
                        )
                    )
                    overlapping_ids.add(a.id)
                    overlapping_ids.add(b.id)
                else:
                    # Sorted by start_time; subsequent appointments will start even later
                    break

        # 3. Check travel times between consecutive appointments
        for i in range(len(appointments) - 1):
            curr_appt = appointments[i]
            next_appt = appointments[i + 1]

            # Skip travel gap evaluation if they overlap (already reported as CRITICAL overlap)
            if curr_appt.end_time > next_appt.start_time:
                continue

            gap_seconds = (next_appt.start_time - curr_appt.end_time).total_seconds()
            gap_minutes = gap_seconds / 60.0

            loc1 = (curr_appt.location or "").strip()
            loc2 = (next_appt.location or "").strip()

            # If both locations are present and distinct
            if loc1 and loc2 and loc1.lower() != loc2.lower():
                if travel_estimator is not None:
                    estimate = travel_estimator(loc1, loc2, mode)
                    if estimate is None or estimate.error:
                        err_msg = estimate.error if estimate else "Route unavailable"
                        conflicts.append(
                            ScheduleConflict(
                                conflict_type=ConflictType.ROUTE_ESTIMATE_UNAVAILABLE,
                                severity=ConflictSeverity.WARNING,
                                description=(
                                    f"Could not calculate travel estimate from '{loc1}' to '{loc2}' "
                                    f"for appointment '{next_appt.title}', boss: {err_msg}."
                                ),
                                entries=[curr_appt, next_appt],
                                travel_estimate=estimate,
                            )
                        )
                    else:
                        if estimate.is_simulated:
                            has_simulated_estimates = True

                        travel_mins = estimate.duration_minutes
                        needed_mins = travel_mins + buf_mins

                        # Calculate suggested departure from curr_appt to next_appt
                        dept_time = next_appt.start_time - timedelta(minutes=needed_mins)
                        sim_note = (
                            " (Note: travel duration is simulated as offline road network datasets are not yet installed)"
                            if estimate.is_simulated
                            else ""
                        )
                        dept_expl = (
                            f"Your appointment '{next_appt.title}' starts at {next_appt.start_time.strftime('%I:%M %p').lstrip('0')}. "
                            f"Estimated travel from {loc1} is {int(round(travel_mins))} mins ({mode.value}). "
                            f"You should leave by {dept_time.strftime('%I:%M %p').lstrip('0')} to allow a {int(round(buf_mins))}-min buffer.{sim_note}"
                        )

                        dep_sugg = SuggestedDeparture(
                            entry_id=next_appt.id,
                            destination=loc2,
                            appointment_start=next_appt.start_time,
                            suggested_departure_time=dept_time,
                            travel_duration_minutes=travel_mins,
                            buffer_minutes=buf_mins,
                            travel_estimate=estimate,
                            is_simulated=estimate.is_simulated,
                            explanation=dept_expl,
                        )
                        departure_suggestions.append(dep_sugg)

                        # Insufficient travel time
                        if gap_minutes < travel_mins:
                            deficit = travel_mins - gap_minutes
                            desc = (
                                f"Insufficient travel time between appointments, boss! "
                                f"'{curr_appt.title}' ends at {curr_appt.end_time.strftime('%I:%M %p').lstrip('0')}, "
                                f"and '{next_appt.title}' starts at {next_appt.start_time.strftime('%I:%M %p').lstrip('0')} "
                                f"(gap: {int(round(gap_minutes))} mins). Estimated travel from {loc1} to {loc2} is "
                                f"{int(round(travel_mins))} mins ({mode.value}), leaving a deficit of {int(round(deficit))} mins."
                                f"{sim_note}"
                            )
                            conflicts.append(
                                ScheduleConflict(
                                    conflict_type=ConflictType.INSUFFICIENT_TRAVEL_TIME,
                                    severity=ConflictSeverity.CRITICAL,
                                    description=desc,
                                    entries=[curr_appt, next_appt],
                                    travel_estimate=estimate,
                                    suggested_departure=dep_sugg,
                                    details={
                                        "available_gap_minutes": gap_minutes,
                                        "required_travel_minutes": travel_mins,
                                        "deficit_minutes": deficit,
                                    },
                                )
                            )
                        # Tight schedule (travel fits, but buffer is compressed)
                        elif gap_minutes < needed_mins:
                            remaining_buf = gap_minutes - travel_mins
                            desc = (
                                f"Tight schedule warning, boss: '{curr_appt.title}' and '{next_appt.title}' "
                                f"have an available gap of {int(round(gap_minutes))} mins. "
                                f"Estimated travel from {loc1} to {loc2} is {int(round(travel_mins))} mins ({mode.value}), "
                                f"leaving only {int(round(remaining_buf))} mins of buffer (desired buffer: {int(round(buf_mins))} mins)."
                                f"{sim_note}"
                            )
                            conflicts.append(
                                ScheduleConflict(
                                    conflict_type=ConflictType.TIGHT_SCHEDULE,
                                    severity=ConflictSeverity.WARNING,
                                    description=desc,
                                    entries=[curr_appt, next_appt],
                                    travel_estimate=estimate,
                                    suggested_departure=dep_sugg,
                                    details={
                                        "available_gap_minutes": gap_minutes,
                                        "required_travel_minutes": travel_mins,
                                        "remaining_buffer_minutes": remaining_buf,
                                    },
                                )
                            )
                else:
                    conflicts.append(
                        ScheduleConflict(
                            conflict_type=ConflictType.ROUTE_ESTIMATE_UNAVAILABLE,
                            severity=ConflictSeverity.WARNING,
                            description=(
                                f"No route estimator available to evaluate travel between '{loc1}' "
                                f"and '{loc2}' for appointment '{next_appt.title}', boss."
                            ),
                            entries=[curr_appt, next_appt],
                        )
                    )

            # If next appointment has location but previous did not
            elif loc2 and not loc1:
                conflicts.append(
                    ScheduleConflict(
                        conflict_type=ConflictType.MISSING_LOCATION,
                        severity=ConflictSeverity.WARNING,
                        description=(
                            f"Appointment '{curr_appt.title}' has no location specified, boss, "
                            f"so travel time to '{next_appt.title}' at {loc2} cannot be calculated."
                        ),
                        entries=[curr_appt],
                    )
                )

            # If previous appointment had location but next does not
            elif loc1 and not loc2:
                conflicts.append(
                    ScheduleConflict(
                        conflict_type=ConflictType.MISSING_LOCATION,
                        severity=ConflictSeverity.WARNING,
                        description=(
                            f"Appointment '{next_appt.title}' has no location specified, boss, "
                            f"so travel time from '{curr_appt.title}' at {loc1} cannot be calculated."
                        ),
                        entries=[next_appt],
                    )
                )

        # 4. Check departure time for the FIRST appointment if origin_for_first_entry is known
        if appointments:
            first_appt = appointments[0]
            first_loc = (first_appt.location or "").strip()
            if first_loc and origin_for_first_entry:
                orig_clean = origin_for_first_entry.strip()
                if orig_clean.lower() != first_loc.lower() and travel_estimator is not None:
                    est = travel_estimator(orig_clean, first_loc, mode)
                    if est and not est.error:
                        if est.is_simulated:
                            has_simulated_estimates = True
                        travel_m = est.duration_minutes
                        needed_m = travel_m + buf_mins
                        d_time = first_appt.start_time - timedelta(minutes=needed_m)

                        sim_str = (
                            " (Note: travel duration is simulated as offline road network datasets are not yet installed)"
                            if est.is_simulated
                            else ""
                        )
                        sugg_expl = (
                            f"Your appointment '{first_appt.title}' at {first_loc} starts at "
                            f"{first_appt.start_time.strftime('%I:%M %p').lstrip('0')}. "
                            f"Estimated travel from {orig_clean} is {int(round(travel_m))} mins ({mode.value}). "
                            f"You should leave by {d_time.strftime('%I:%M %p').lstrip('0')} to allow a {int(round(buf_mins))}-min buffer.{sim_str}"
                        )
                        # Check if first appointment already has departure suggestion
                        if not any(s.entry_id == first_appt.id for s in departure_suggestions):
                            departure_suggestions.insert(
                                0,
                                SuggestedDeparture(
                                    entry_id=first_appt.id,
                                    destination=first_loc,
                                    appointment_start=first_appt.start_time,
                                    suggested_departure_time=d_time,
                                    travel_duration_minutes=travel_m,
                                    buffer_minutes=buf_mins,
                                    travel_estimate=est,
                                    is_simulated=est.is_simulated,
                                    explanation=sugg_expl,
                                ),
                            )

        # 5. Synthesize overall explanation
        has_critical = any(c.severity == ConflictSeverity.CRITICAL for c in conflicts)
        date_str = date_label or (
            appointments[0].start_time.strftime("%A, %B %d") if appointments else "today"
        )

        if not conflicts:
            if departure_suggestions:
                expl = (
                    f"I analyzed your schedule for {date_str}, boss. No conflicts detected! "
                    f"All appointments have sufficient travel time. "
                    + " ".join(s.explanation for s in departure_suggestions)
                )
            else:
                expl = (
                    f"I checked your schedule for {date_str}, boss. "
                    f"You have {len(appointments)} appointment(s) and everything is well-spaced with no conflicts."
                )
        else:
            conflict_descriptions = [c.description for c in conflicts]
            expl = (
                f"I identified {len(conflicts)} scheduling issue(s) for {date_str}, boss:\n"
                + "\n".join(f"- {d}" for d in conflict_descriptions)
            )

        return ScheduleAnalysisResult(
            date_analyzed=date_label or (appointments[0].start_time.strftime("%Y-%m-%d") if appointments else "today"),
            entries_count=len(entries),
            entries=entries,
            conflicts=conflicts,
            departure_suggestions=departure_suggestions,
            has_critical_conflicts=has_critical,
            is_simulated=has_simulated_estimates,
            explanation=expl,
        )


__all__ = ["ConflictDetector"]
