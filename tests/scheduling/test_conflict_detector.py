"""Unit tests for ConflictDetector pure logic engine."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from typing import Optional

from openjarvis.navigation.models import TravelMode
from openjarvis.scheduling.conflict_detector import ConflictDetector
from openjarvis.scheduling.models import (
    ConflictSeverity,
    ConflictType,
    ScheduleEntry,
    TravelEstimate,
)


class TestConflictDetector(unittest.TestCase):
    """Tests for schedule conflict detection and departure calculations."""

    def setUp(self) -> None:
        self.detector = ConflictDetector(default_buffer_minutes=5.0, default_travel_mode=TravelMode.DRIVING)
        self.base_time = datetime(2026, 11, 5, 9, 0, tzinfo=timezone.utc)

    def _make_entry(
        self,
        entry_id: str,
        title: str,
        offset_start_mins: int,
        duration_mins: int,
        location: Optional[str] = None,
        is_appointment: bool = True,
    ) -> ScheduleEntry:
        start = self.base_time + timedelta(minutes=offset_start_mins)
        end = start + timedelta(minutes=duration_mins)
        return ScheduleEntry(
            id=entry_id,
            title=title,
            start_time=start,
            end_time=end,
            location=location,
            is_appointment=is_appointment,
        )

    def test_empty_schedule(self) -> None:
        result = self.detector.analyze_schedule([])
        self.assertEqual(result.entries_count, 0)
        self.assertEqual(len(result.conflicts), 0)
        self.assertFalse(result.has_critical_conflicts)
        self.assertIn("No scheduled appointments found", result.explanation)

    def test_overlapping_appointments_detected(self) -> None:
        # Appt A: 09:00 - 10:00
        # Appt B: 09:30 - 10:30 (overlaps by 30 mins)
        entry_a = self._make_entry("e1", "Client Meeting", 0, 60, "Office")
        entry_b = self._make_entry("e2", "Team Sync", 30, 60, "Office")

        result = self.detector.analyze_schedule([entry_a, entry_b])
        self.assertEqual(len(result.conflicts), 1)
        conflict = result.conflicts[0]
        self.assertEqual(conflict.conflict_type, ConflictType.OVERLAPPING_APPOINTMENTS)
        self.assertEqual(conflict.severity, ConflictSeverity.CRITICAL)
        self.assertTrue(result.has_critical_conflicts)
        self.assertEqual(conflict.details["overlap_minutes"], 30.0)

    def test_insufficient_travel_time_detected(self) -> None:
        # Appt A: 09:00 - 10:00 at Office
        # Appt B: 10:15 - 11:00 at Campus
        # Available gap: 15 mins. Travel required: 30 mins. Deficit: 15 mins.
        entry_a = self._make_entry("e1", "Morning Meeting", 0, 60, "Office")
        entry_b = self._make_entry("e2", "Campus Lecture", 75, 45, "Campus")

        def mock_estimator(orig: str, dest: str, mode: TravelMode) -> TravelEstimate:
            return TravelEstimate(
                origin=orig,
                destination=dest,
                travel_mode=mode,
                distance_km=20.0,
                duration_minutes=30.0,
                duration_seconds=1800.0,
                formatted_duration="30 mins",
                is_simulated=False,
            )

        result = self.detector.analyze_schedule([entry_a, entry_b], travel_estimator=mock_estimator)
        self.assertEqual(len(result.conflicts), 1)
        conflict = result.conflicts[0]
        self.assertEqual(conflict.conflict_type, ConflictType.INSUFFICIENT_TRAVEL_TIME)
        self.assertEqual(conflict.severity, ConflictSeverity.CRITICAL)
        self.assertTrue(result.has_critical_conflicts)
        self.assertEqual(conflict.details["deficit_minutes"], 15.0)

    def test_tight_schedule_warning_detected(self) -> None:
        # Appt A: 09:00 - 10:00 at Office
        # Appt B: 10:32 - 11:30 at Campus
        # Available gap: 32 mins. Travel required: 30 mins. Buffer needed: 5 mins. Total needed: 35 mins.
        # Gap 32 >= 30, but 32 < 35 -> Tight schedule!
        entry_a = self._make_entry("e1", "Morning Meeting", 0, 60, "Office")
        entry_b = self._make_entry("e2", "Campus Lecture", 92, 58, "Campus")

        def mock_estimator(orig: str, dest: str, mode: TravelMode) -> TravelEstimate:
            return TravelEstimate(
                origin=orig,
                destination=dest,
                travel_mode=mode,
                distance_km=20.0,
                duration_minutes=30.0,
                duration_seconds=1800.0,
                formatted_duration="30 mins",
                is_simulated=False,
            )

        result = self.detector.analyze_schedule([entry_a, entry_b], travel_estimator=mock_estimator)
        self.assertEqual(len(result.conflicts), 1)
        conflict = result.conflicts[0]
        self.assertEqual(conflict.conflict_type, ConflictType.TIGHT_SCHEDULE)
        self.assertEqual(conflict.severity, ConflictSeverity.WARNING)
        self.assertFalse(result.has_critical_conflicts)
        self.assertEqual(conflict.details["remaining_buffer_minutes"], 2.0)

    def test_sufficient_travel_time_no_conflicts(self) -> None:
        # Appt A: 09:00 - 10:00 at Office
        # Appt B: 11:00 - 12:00 at Campus
        # Gap: 60 mins. Travel: 30 mins + 5 min buffer = 35 mins. Fits comfortably!
        entry_a = self._make_entry("e1", "Morning Meeting", 0, 60, "Office")
        entry_b = self._make_entry("e2", "Campus Lecture", 120, 60, "Campus")

        def mock_estimator(orig: str, dest: str, mode: TravelMode) -> TravelEstimate:
            return TravelEstimate(
                origin=orig,
                destination=dest,
                travel_mode=mode,
                distance_km=20.0,
                duration_minutes=30.0,
                duration_seconds=1800.0,
                formatted_duration="30 mins",
                is_simulated=False,
            )

        result = self.detector.analyze_schedule([entry_a, entry_b], travel_estimator=mock_estimator)
        self.assertEqual(len(result.conflicts), 0)
        self.assertFalse(result.has_critical_conflicts)
        self.assertEqual(len(result.departure_suggestions), 1)
        suggestion = result.departure_suggestions[0]
        self.assertEqual(suggestion.destination, "Campus")
        # Appt B starts at 11:00. Travel: 30 min + 5 min buffer = departure at 10:25 AM
        self.assertEqual(suggestion.formatted_departure, "10:25 AM")

    def test_missing_location_between_consecutive_appointments(self) -> None:
        # Appt A has location, Appt B has none
        entry_a = self._make_entry("e1", "Meeting", 0, 60, "Office")
        entry_b = self._make_entry("e2", "Call", 90, 30, None)

        result = self.detector.analyze_schedule([entry_a, entry_b])
        self.assertEqual(len(result.conflicts), 1)
        self.assertEqual(result.conflicts[0].conflict_type, ConflictType.MISSING_LOCATION)
        self.assertEqual(result.conflicts[0].severity, ConflictSeverity.WARNING)

    def test_route_estimate_unavailable(self) -> None:
        # Estimator returns error
        entry_a = self._make_entry("e1", "Meeting A", 0, 60, "Office")
        entry_b = self._make_entry("e2", "Meeting B", 90, 60, "Unknown Place")

        def error_estimator(orig: str, dest: str, mode: TravelMode) -> TravelEstimate:
            return TravelEstimate(
                origin=orig,
                destination=dest,
                travel_mode=mode,
                distance_km=0.0,
                duration_minutes=0.0,
                duration_seconds=0.0,
                formatted_duration="Unavailable",
                is_simulated=False,
                error="Offline routing dataset missing",
            )

        result = self.detector.analyze_schedule([entry_a, entry_b], travel_estimator=error_estimator)
        self.assertEqual(len(result.conflicts), 1)
        self.assertEqual(result.conflicts[0].conflict_type, ConflictType.ROUTE_ESTIMATE_UNAVAILABLE)
        self.assertEqual(result.conflicts[0].severity, ConflictSeverity.WARNING)

    def test_first_entry_origin_departure_suggestion(self) -> None:
        # Appt A starts at 09:30 at Campus. Origin is Home.
        # Travel: 20 mins + 5 min buffer = leave by 09:05 AM.
        entry_a = self._make_entry("e1", "Morning Class", 30, 60, "Campus")

        def mock_estimator(orig: str, dest: str, mode: TravelMode) -> TravelEstimate:
            return TravelEstimate(
                origin=orig,
                destination=dest,
                travel_mode=mode,
                distance_km=10.0,
                duration_minutes=20.0,
                duration_seconds=1200.0,
                formatted_duration="20 mins",
                is_simulated=True,
            )

        result = self.detector.analyze_schedule(
            [entry_a],
            travel_estimator=mock_estimator,
            origin_for_first_entry="Home",
        )
        self.assertEqual(len(result.departure_suggestions), 1)
        suggestion = result.departure_suggestions[0]
        self.assertEqual(suggestion.destination, "Campus")
        self.assertEqual(suggestion.formatted_departure, "9:05 AM")
        self.assertTrue(result.is_simulated)
        self.assertTrue(suggestion.is_simulated)
        self.assertIn("simulated", suggestion.explanation)

    def test_same_location_no_unnecessary_routing(self) -> None:
        # Consecutive appointments in same room/building
        entry_a = self._make_entry("e1", "Session 1", 0, 60, "Room 101")
        entry_b = self._make_entry("e2", "Session 2", 70, 60, "Room 101")

        calls = []

        def tracking_estimator(orig: str, dest: str, mode: TravelMode) -> TravelEstimate:
            calls.append((orig, dest))
            return TravelEstimate(
                origin=orig, destination=dest, travel_mode=mode, distance_km=0,
                duration_minutes=0, duration_seconds=0, formatted_duration="0", is_simulated=False,
            )

        result = self.detector.analyze_schedule([entry_a, entry_b], travel_estimator=tracking_estimator)
        self.assertEqual(len(calls), 0)
        self.assertEqual(len(result.conflicts), 0)


if __name__ == "__main__":
    unittest.main()
