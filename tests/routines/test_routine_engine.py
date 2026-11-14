"""Unit tests for RoutineLearningEngine clustering, evidence grading, and predictions."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from openjarvis.routines.engine import RoutineLearningEngine, normalize_activity_title
from openjarvis.routines.models import (
    LearnedRoutine,
    PredictionConfidence,
    RoutineOptInRequiredError,
    RoutinePatternType,
    RoutineStatus,
)
from openjarvis.routines.store import RoutineStore
from openjarvis.scheduling.models import ScheduleEntry


class TestRoutineEngine(unittest.TestCase):
    """Tests for algorithmic routine learning and prediction generation."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = RoutineStore(storage_path=Path(self.temp_dir.name) / "routines.json")
        self.engine = RoutineLearningEngine(store=self.store)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _make_entry(
        self,
        title: str,
        dt: datetime,
        duration_minutes: float = 60.0,
        location: str | None = None,
    ) -> ScheduleEntry:
        return ScheduleEntry(
            id=f"e_{title.lower()}_{dt.strftime('%Y%m%d%H%M')}",
            title=title,
            start_time=dt,
            end_time=dt + timedelta(minutes=duration_minutes),
            location=location,
        )

    def test_learn_without_opt_in_raises_error(self) -> None:
        self.assertFalse(self.store.is_opted_in())
        entries = [
            self._make_entry("Meeting", datetime(2026, 11, 6, 10, 0, tzinfo=timezone.utc)),
        ]
        with self.assertRaises(RoutineOptInRequiredError):
            self.engine.learn_from_history(entries)

    def test_insufficient_evidence_ignored(self) -> None:
        self.store.set_opt_in(True)
        # Only 2 occurrences (minimum is 3)
        entries = [
            self._make_entry("Strategy Review", datetime(2026, 10, 16, 14, 0, tzinfo=timezone.utc)),
            self._make_entry("Strategy Review", datetime(2026, 10, 23, 14, 0, tzinfo=timezone.utc)),
        ]
        routines = self.engine.learn_from_history(entries)
        self.assertEqual(len(routines), 0)
        self.assertEqual(len(self.store.list_routines()), 0)

    def test_weekday_recurrence_pattern_learned(self) -> None:
        self.store.set_opt_in(True)
        # 4 consecutive Fridays at 10:00 AM
        fridays = [
            datetime(2026, 10, 9, 10, 0, tzinfo=timezone.utc),
            datetime(2026, 10, 16, 10, 0, tzinfo=timezone.utc),
            datetime(2026, 10, 23, 10, 5, tzinfo=timezone.utc),
            datetime(2026, 10, 30, 9, 55, tzinfo=timezone.utc),
        ]
        entries = [self._make_entry("Team Sync", dt, location="Conference Room A") for dt in fridays]

        routines = self.engine.learn_from_history(entries)
        self.assertEqual(len(routines), 1)
        r = routines[0]
        self.assertEqual(r.title, "Team Sync")
        self.assertEqual(r.weekdays, [4])  # Friday is 4
        self.assertEqual(r.typical_start_time, "10:00")
        self.assertEqual(r.occurrence_count, 4)
        self.assertEqual(r.confidence_level, PredictionConfidence.HIGH)
        self.assertEqual(r.location, "Conference Room A")

    def test_time_of_day_daily_standup_learned(self) -> None:
        self.store.set_opt_in(True)
        # 5 consecutive weekdays around 09:30 AM
        base_mon = datetime(2026, 10, 12, 9, 30, tzinfo=timezone.utc)
        entries = [
            self._make_entry("Daily Standup", base_mon + timedelta(days=i, minutes=(i % 2) * 5))
            for i in range(5)
        ]
        routines = self.engine.learn_from_history(entries)
        self.assertEqual(len(routines), 1)
        r = routines[0]
        self.assertEqual(r.pattern_type, RoutinePatternType.TIME_OF_DAY)
        self.assertEqual(len(r.weekdays), 5)
        self.assertEqual(r.typical_start_time, "09:32")

    def test_irregular_schedules_rejected(self) -> None:
        self.store.set_opt_in(True)
        # 4 occurrences at wildly erratic hours (08:00, 14:00, 23:00, 05:00)
        entries = [
            self._make_entry("Spontaneous Task", datetime(2026, 10, 5, 8, 0, tzinfo=timezone.utc)),
            self._make_entry("Spontaneous Task", datetime(2026, 10, 12, 14, 0, tzinfo=timezone.utc)),
            self._make_entry("Spontaneous Task", datetime(2026, 10, 19, 23, 0, tzinfo=timezone.utc)),
            self._make_entry("Spontaneous Task", datetime(2026, 10, 26, 5, 0, tzinfo=timezone.utc)),
        ]
        routines = self.engine.learn_from_history(entries)
        self.assertEqual(len(routines), 0)

    def test_sensitive_activities_excluded(self) -> None:
        self.store.set_opt_in(True)
        # 4 chemotherapy and 4 church visits
        base_date = datetime(2026, 10, 4, 10, 0, tzinfo=timezone.utc)
        entries = [
            self._make_entry("Chemotherapy session", base_date + timedelta(days=i * 7))
            for i in range(4)
        ] + [
            self._make_entry("Sunday church mass", base_date + timedelta(days=i * 7 + 1))
            for i in range(4)
        ]
        routines = self.engine.learn_from_history(entries)
        self.assertEqual(len(routines), 0)

    def test_dismissed_patterns_ignored(self) -> None:
        self.store.set_opt_in(True)
        # User explicitly dismissed 'Old Review'
        self.store.dismiss_routine("non_existent_id")
        self.store._dismissed_patterns.add("old review")

        entries = [
            self._make_entry("Old Review", datetime(2026, 10, 9 + i * 7, 11, 0, tzinfo=timezone.utc))
            for i in range(4)
        ]
        routines = self.engine.learn_from_history(entries)
        self.assertEqual(len(routines), 0)

    def test_predict_for_matching_and_non_matching_dates(self) -> None:
        self.store.set_opt_in(True)
        # Learn Friday routine
        fridays = [datetime(2026, 10, 9 + i * 7, 10, 0, tzinfo=timezone.utc) for i in range(4)]
        self.engine.learn_from_history([self._make_entry("Team Sync", dt) for dt in fridays])

        # Target 1: A Friday (2026-11-06)
        target_friday = datetime(2026, 11, 6, 0, 0, tzinfo=timezone.utc)
        preds_fri = self.engine.predict_for_date(target_friday)
        self.assertEqual(len(preds_fri), 1)
        pred = preds_fri[0]
        self.assertEqual(pred.title, "Team Sync")
        self.assertEqual(pred.formatted_start_time, "10:00 AM")
        self.assertIn("You usually have 'Team Sync'", pred.basis_explanation)
        self.assertFalse(pred.is_confirmed_appointment)

        # Target 2: A Thursday (2026-11-05)
        target_thu = datetime(2026, 11, 5, 0, 0, tzinfo=timezone.utc)
        preds_thu = self.engine.predict_for_date(target_thu)
        self.assertEqual(len(preds_thu), 0)

    def test_predict_detects_schedule_deviation(self) -> None:
        self.store.set_opt_in(True)
        fridays = [datetime(2026, 10, 9 + i * 7, 10, 0, tzinfo=timezone.utc) for i in range(4)]
        self.engine.learn_from_history([self._make_entry("Team Sync", dt) for dt in fridays])

        target_friday = datetime(2026, 11, 6, 0, 0, tzinfo=timezone.utc)
        # Existing conflicting commitment at 10:00 AM
        existing_conflict = self._make_entry(
            "Dentist Appointment",
            datetime(2026, 11, 6, 10, 0, tzinfo=timezone.utc),
        )
        preds = self.engine.predict_for_date(target_friday, current_entries=[existing_conflict])
        self.assertEqual(len(preds), 1)
        self.assertIn("schedule looks different from your usual routine", preds[0].basis_explanation)
        self.assertIn("Dentist Appointment", preds[0].basis_explanation)

    def test_predict_omits_already_scheduled_routine(self) -> None:
        self.store.set_opt_in(True)
        fridays = [datetime(2026, 10, 9 + i * 7, 10, 0, tzinfo=timezone.utc) for i in range(4)]
        self.engine.learn_from_history([self._make_entry("Team Sync", dt) for dt in fridays])

        target_friday = datetime(2026, 11, 6, 0, 0, tzinfo=timezone.utc)
        # Already confirmed in calendar
        already_scheduled = self._make_entry(
            "Team Sync",
            datetime(2026, 11, 6, 10, 0, tzinfo=timezone.utc),
        )
        preds = self.engine.predict_for_date(target_friday, current_entries=[already_scheduled])
        self.assertEqual(len(preds), 0)


if __name__ == "__main__":
    unittest.main()
