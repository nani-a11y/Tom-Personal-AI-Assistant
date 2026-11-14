"""Unit tests for travel-aware scheduling data models, exceptions, and serialization."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from openjarvis.navigation.models import TravelMode
from openjarvis.scheduling.models import (
    AnalysisError,
    ConflictSeverity,
    ConflictType,
    InvalidScheduleEntryError,
    ScheduleAnalysisResult,
    ScheduleConflict,
    ScheduleEntry,
    SchedulingError,
    SuggestedDeparture,
    TravelEstimate,
)


class TestSchedulingEnumsAndExceptions(unittest.TestCase):
    """Tests for scheduling enums and exception hierarchy."""

    def test_conflict_types(self) -> None:
        self.assertEqual(ConflictType.OVERLAPPING_APPOINTMENTS.value, "OVERLAPPING_APPOINTMENTS")
        self.assertEqual(ConflictType.INSUFFICIENT_TRAVEL_TIME.value, "INSUFFICIENT_TRAVEL_TIME")
        self.assertEqual(ConflictType.TIGHT_SCHEDULE.value, "TIGHT_SCHEDULE")
        self.assertEqual(ConflictType.MISSING_LOCATION.value, "MISSING_LOCATION")
        self.assertEqual(ConflictType.ROUTE_ESTIMATE_UNAVAILABLE.value, "ROUTE_ESTIMATE_UNAVAILABLE")

    def test_conflict_severities(self) -> None:
        self.assertEqual(ConflictSeverity.CRITICAL.value, "CRITICAL")
        self.assertEqual(ConflictSeverity.WARNING.value, "WARNING")
        self.assertEqual(ConflictSeverity.INFO.value, "INFO")

    def test_exception_inheritance(self) -> None:
        self.assertTrue(issubclass(InvalidScheduleEntryError, SchedulingError))
        self.assertTrue(issubclass(AnalysisError, SchedulingError))
        self.assertTrue(issubclass(SchedulingError, Exception))


class TestScheduleEntryModel(unittest.TestCase):
    """Tests for ScheduleEntry validation, duration calculation, and serialization."""

    def setUp(self) -> None:
        self.start = datetime(2026, 11, 5, 10, 0, tzinfo=timezone.utc)
        self.end = datetime(2026, 11, 5, 11, 0, tzinfo=timezone.utc)

    def test_valid_schedule_entry(self) -> None:
        entry = ScheduleEntry(
            id="entry_01",
            title="Meeting with Dean",
            start_time=self.start,
            end_time=self.end,
            location="Parul University",
            is_appointment=True,
            priority="high",
            metadata={"room": "Admin 301"},
        )
        self.assertEqual(entry.id, "entry_01")
        self.assertEqual(entry.title, "Meeting with Dean")
        self.assertEqual(entry.duration_minutes, 60.0)
        self.assertEqual(entry.location, "Parul University")
        self.assertTrue(entry.is_appointment)
        self.assertEqual(entry.priority, "high")
        self.assertIn("10:00 AM", entry.formatted_time_range)
        self.assertIn("11:00 AM", entry.formatted_time_range)

    def test_empty_id_rejected(self) -> None:
        with self.assertRaises(InvalidScheduleEntryError) as ctx:
            ScheduleEntry(id="  ", title="Test", start_time=self.start, end_time=self.end)
        self.assertIn("id must be a non-empty string", str(ctx.exception))

    def test_empty_title_rejected(self) -> None:
        with self.assertRaises(InvalidScheduleEntryError) as ctx:
            ScheduleEntry(id="e1", title="   ", start_time=self.start, end_time=self.end)
        self.assertIn("title must be a non-empty string", str(ctx.exception))

    def test_non_datetime_timestamps_rejected(self) -> None:
        with self.assertRaises(InvalidScheduleEntryError):
            ScheduleEntry(id="e1", title="Test", start_time="2026-11-05 10:00", end_time=self.end)  # type: ignore

        with self.assertRaises(InvalidScheduleEntryError):
            ScheduleEntry(id="e1", title="Test", start_time=self.start, end_time="2026-11-05 11:00")  # type: ignore

    def test_end_before_start_rejected(self) -> None:
        earlier_end = self.start - timedelta(minutes=15)
        with self.assertRaises(InvalidScheduleEntryError) as ctx:
            ScheduleEntry(id="e1", title="Test", start_time=self.start, end_time=earlier_end)
        self.assertIn("cannot be earlier than start_time", str(ctx.exception))

    def test_naive_datetime_auto_localized(self) -> None:
        naive_start = datetime(2026, 11, 5, 9, 0)
        naive_end = datetime(2026, 11, 5, 10, 0)
        entry = ScheduleEntry(id="e1", title="Test", start_time=naive_start, end_time=naive_end)
        self.assertIsNotNone(entry.start_time.tzinfo)
        self.assertIsNotNone(entry.end_time.tzinfo)

    def test_to_dict_serialization(self) -> None:
        entry = ScheduleEntry(
            id="e1",
            title="Lecture",
            start_time=self.start,
            end_time=self.end,
            location="Room 101",
        )
        d = entry.to_dict()
        self.assertEqual(d["id"], "e1")
        self.assertEqual(d["title"], "Lecture")
        self.assertEqual(d["duration_minutes"], 60.0)
        self.assertEqual(d["location"], "Room 101")
        self.assertTrue(d["is_appointment"])


class TestTravelAndAnalysisModels(unittest.TestCase):
    """Tests for TravelEstimate, SuggestedDeparture, ScheduleConflict, and ScheduleAnalysisResult."""

    def test_travel_estimate_to_dict(self) -> None:
        est = TravelEstimate(
            origin="Home",
            destination="Parul University",
            travel_mode=TravelMode.DRIVING,
            distance_km=15.5,
            duration_minutes=25.0,
            duration_seconds=1500.0,
            formatted_duration="25 mins",
            is_simulated=True,
            provider_id="mock",
        )
        d = est.to_dict()
        self.assertEqual(d["origin"], "Home")
        self.assertEqual(d["destination"], "Parul University")
        self.assertEqual(d["travel_mode"], "driving")
        self.assertEqual(d["distance_km"], 15.5)
        self.assertEqual(d["duration_minutes"], 25.0)
        self.assertTrue(d["is_simulated"])

    def test_suggested_departure(self) -> None:
        start = datetime(2026, 11, 5, 10, 0, tzinfo=timezone.utc)
        dep_time = datetime(2026, 11, 5, 9, 30, tzinfo=timezone.utc)
        sugg = SuggestedDeparture(
            entry_id="e1",
            destination="Parul University",
            appointment_start=start,
            suggested_departure_time=dep_time,
            travel_duration_minutes=25.0,
            buffer_minutes=5.0,
            is_simulated=True,
            explanation="Leave by 9:30 AM to arrive with buffer.",
        )
        self.assertEqual(sugg.formatted_departure, "9:30 AM")
        d = sugg.to_dict()
        self.assertEqual(d["entry_id"], "e1")
        self.assertEqual(d["formatted_departure"], "9:30 AM")
        self.assertTrue(d["is_simulated"])

    def test_schedule_conflict_to_dict(self) -> None:
        start = datetime(2026, 11, 5, 10, 0, tzinfo=timezone.utc)
        end = datetime(2026, 11, 5, 11, 0, tzinfo=timezone.utc)
        entry = ScheduleEntry(id="e1", title="Meeting", start_time=start, end_time=end)
        conflict = ScheduleConflict(
            conflict_type=ConflictType.OVERLAPPING_APPOINTMENTS,
            severity=ConflictSeverity.CRITICAL,
            description="Overlap detected",
            entries=[entry],
        )
        d = conflict.to_dict()
        self.assertEqual(d["conflict_type"], "OVERLAPPING_APPOINTMENTS")
        self.assertEqual(d["severity"], "CRITICAL")
        self.assertEqual(len(d["entries"]), 1)

    def test_schedule_analysis_result(self) -> None:
        res = ScheduleAnalysisResult(
            date_analyzed="2026-11-05",
            entries_count=1,
            entries=[],
            conflicts=[],
            departure_suggestions=[],
            has_critical_conflicts=False,
            is_simulated=False,
            explanation="All clear",
        )
        d = res.to_dict()
        self.assertEqual(d["date_analyzed"], "2026-11-05")
        self.assertFalse(d["has_critical_conflicts"])
        self.assertEqual(d["explanation"], "All clear")


if __name__ == "__main__":
    unittest.main()
