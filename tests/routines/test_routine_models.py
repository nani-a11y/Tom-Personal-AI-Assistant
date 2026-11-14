"""Unit tests for Routine Learning data models, enums, settings, and validation."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

from openjarvis.routines.models import (
    InvalidRoutineError,
    LearnedRoutine,
    PredictionConfidence,
    RoutineError,
    RoutineOptInRequiredError,
    RoutinePatternType,
    RoutinePrediction,
    RoutineSettings,
    RoutineStatus,
    SensitiveRoutineError,
    WEEKDAY_NAMES,
)


class TestRoutineEnumsAndExceptions(unittest.TestCase):
    """Tests for routine enums and exception hierarchy."""

    def test_pattern_types(self) -> None:
        self.assertEqual(RoutinePatternType.WEEKDAY_RECURRENCE.value, "WEEKDAY_RECURRENCE")
        self.assertEqual(RoutinePatternType.TIME_OF_DAY.value, "TIME_OF_DAY")
        self.assertEqual(RoutinePatternType.ACTIVITY_INTERVAL.value, "ACTIVITY_INTERVAL")
        self.assertEqual(RoutinePatternType.TRAVEL_DESTINATION.value, "TRAVEL_DESTINATION")

    def test_routine_status(self) -> None:
        self.assertEqual(RoutineStatus.ACTIVE.value, "ACTIVE")
        self.assertEqual(RoutineStatus.DISMISSED.value, "DISMISSED")
        self.assertEqual(RoutineStatus.PENDING.value, "PENDING")

    def test_prediction_confidence(self) -> None:
        self.assertEqual(PredictionConfidence.HIGH.value, "HIGH")
        self.assertEqual(PredictionConfidence.MEDIUM.value, "MEDIUM")
        self.assertEqual(PredictionConfidence.LOW.value, "LOW")

    def test_exceptions_inheritance(self) -> None:
        self.assertTrue(issubclass(RoutineOptInRequiredError, RoutineError))
        self.assertTrue(issubclass(InvalidRoutineError, RoutineError))
        self.assertTrue(issubclass(SensitiveRoutineError, RoutineError))
        self.assertTrue(issubclass(RoutineError, Exception))


class TestRoutineSettings(unittest.TestCase):
    """Tests for RoutineSettings serialization and defaults."""

    def test_default_settings(self) -> None:
        settings = RoutineSettings()
        self.assertFalse(settings.opted_in)  # Must be False by default!
        self.assertEqual(settings.min_occurrences, 3)
        self.assertEqual(settings.min_confidence, 0.6)
        self.assertEqual(settings.time_tolerance_minutes, 30)

    def test_serialization_round_trip(self) -> None:
        settings = RoutineSettings(
            opted_in=True,
            min_occurrences=4,
            min_confidence=0.75,
            time_tolerance_minutes=45,
            allow_travel_routines=False,
            quiet_hours_start="23:00",
            quiet_hours_end="06:00",
        )
        d = settings.to_dict()
        restored = RoutineSettings.from_dict(d)
        self.assertTrue(restored.opted_in)
        self.assertEqual(restored.min_occurrences, 4)
        self.assertEqual(restored.min_confidence, 0.75)
        self.assertEqual(restored.time_tolerance_minutes, 45)
        self.assertFalse(restored.allow_travel_routines)
        self.assertEqual(restored.quiet_hours_start, "23:00")
        self.assertEqual(restored.quiet_hours_end, "06:00")


class TestLearnedRoutineModel(unittest.TestCase):
    """Tests for LearnedRoutine validation and properties."""

    def test_valid_learned_routine(self) -> None:
        routine = LearnedRoutine(
            id="r1",
            title="Team Standup",
            pattern_type=RoutinePatternType.WEEKDAY_RECURRENCE,
            weekdays=[0, 2, 4],  # Mon, Wed, Fri
            typical_start_time="09:30",
            typical_duration_minutes=30.0,
            location="Office",
            occurrence_count=5,
            confidence_score=0.85,
        )
        self.assertEqual(routine.id, "r1")
        self.assertEqual(routine.title, "Team Standup")
        self.assertEqual(routine.confidence_level, PredictionConfidence.HIGH)
        self.assertEqual(routine.formatted_time, "9:30 AM")
        self.assertEqual(routine.formatted_weekdays, "Monday, Wednesday, Friday")

    def test_weekdays_formatting_all_days_and_weekdays(self) -> None:
        r_weekdays = LearnedRoutine(
            id="r2",
            title="Work",
            pattern_type=RoutinePatternType.WEEKDAY_RECURRENCE,
            weekdays=[0, 1, 2, 3, 4],
            typical_start_time="09:00",
        )
        self.assertEqual(r_weekdays.formatted_weekdays, "every weekday")

        r_daily = LearnedRoutine(
            id="r3",
            title="Morning Walk",
            pattern_type=RoutinePatternType.WEEKDAY_RECURRENCE,
            weekdays=[0, 1, 2, 3, 4, 5, 6],
            typical_start_time="07:00",
        )
        self.assertEqual(r_daily.formatted_weekdays, "every day")

    def test_invalid_routine_parameters(self) -> None:
        with self.assertRaises(InvalidRoutineError):
            LearnedRoutine(id="", title="Test", pattern_type=RoutinePatternType.WEEKDAY_RECURRENCE, weekdays=[0], typical_start_time="09:00")

        with self.assertRaises(InvalidRoutineError):
            LearnedRoutine(id="r1", title="   ", pattern_type=RoutinePatternType.WEEKDAY_RECURRENCE, weekdays=[0], typical_start_time="09:00")

        with self.assertRaises(InvalidRoutineError):
            LearnedRoutine(id="r1", title="Test", pattern_type=RoutinePatternType.WEEKDAY_RECURRENCE, weekdays=[0], typical_start_time="25:99")

    def test_serialization_round_trip(self) -> None:
        now = datetime(2026, 11, 5, 10, 0, tzinfo=timezone.utc)
        routine = LearnedRoutine(
            id="r1",
            title="Lab Research",
            pattern_type=RoutinePatternType.TRAVEL_DESTINATION,
            weekdays=[1],
            typical_start_time="14:00",
            location="Campus Lab",
            occurrence_count=4,
            confidence_score=0.72,
            first_observed=now,
            last_observed=now,
            explanation="Observed 4 times on Tuesdays",
        )
        d = routine.to_dict()
        restored = LearnedRoutine.from_dict(d)
        self.assertEqual(restored.id, "r1")
        self.assertEqual(restored.title, "Lab Research")
        self.assertEqual(restored.confidence_level, PredictionConfidence.MEDIUM)
        self.assertEqual(restored.typical_start_time, "14:00")
        self.assertEqual(restored.location, "Campus Lab")


class TestRoutinePredictionModel(unittest.TestCase):
    """Tests for RoutinePrediction properties and serialization."""

    def test_prediction_properties(self) -> None:
        start = datetime(2026, 11, 6, 10, 0, tzinfo=timezone.utc)
        end = datetime(2026, 11, 6, 11, 0, tzinfo=timezone.utc)
        pred = RoutinePrediction(
            prediction_id="p1",
            routine_id="r1",
            title="Faculty Sync",
            predicted_start_time=start,
            predicted_end_time=end,
            location="Admin 101",
            confidence=0.88,
            confidence_level=PredictionConfidence.HIGH,
            basis_explanation="Observed 5 times on Fridays",
            is_confirmed_appointment=False,
            suggested_action="Should I check your schedule, boss?",
        )
        self.assertEqual(pred.formatted_start_time, "10:00 AM")
        self.assertFalse(pred.is_confirmed_appointment)
        d = pred.to_dict()
        self.assertEqual(d["prediction_id"], "p1")
        self.assertEqual(d["confidence"], 0.88)
        self.assertEqual(d["confidence_level"], "HIGH")
        self.assertFalse(d["is_confirmed_appointment"])


if __name__ == "__main__":
    unittest.main()
