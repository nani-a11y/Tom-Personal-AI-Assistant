"""Unit tests for RoutineStore local persistence and lifecycle."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from openjarvis.routines.models import (
    LearnedRoutine,
    RoutinePatternType,
    RoutineSettings,
    RoutineStatus,
)
from openjarvis.routines.store import RoutineStore


class TestRoutineStore(unittest.TestCase):
    """Tests for RoutineStore persistence, opt-in settings, and CRUD operations."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store_file = Path(self.temp_dir.name) / "routines.json"
        self.store = RoutineStore(storage_path=self.store_file)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_default_opt_in_is_false(self) -> None:
        self.assertFalse(self.store.is_opted_in())
        settings = self.store.get_settings()
        self.assertFalse(settings.opted_in)

    def test_set_opt_in(self) -> None:
        self.store.set_opt_in(True)
        self.assertTrue(self.store.is_opted_in())
        self.store.set_opt_in(False)
        self.assertFalse(self.store.is_opted_in())

    def test_save_and_retrieve_routine(self) -> None:
        routine = LearnedRoutine(
            id="r1",
            title="Team Sync",
            pattern_type=RoutinePatternType.WEEKDAY_RECURRENCE,
            weekdays=[0],
            typical_start_time="10:00",
            location="Room 101",
            occurrence_count=4,
            confidence_score=0.8,
        )
        self.store.save_routine(routine)

        retrieved = self.store.get_routine("r1")
        self.assertIsNotNone(retrieved)
        assert retrieved is not None
        self.assertEqual(retrieved.title, "Team Sync")
        self.assertEqual(retrieved.typical_start_time, "10:00")

        by_title = self.store.get_routine_by_title("team sync")
        self.assertIsNotNone(by_title)
        assert by_title is not None
        self.assertEqual(by_title.id, "r1")

    def test_dismiss_routine(self) -> None:
        routine = LearnedRoutine(
            id="r2",
            title="Old Standup",
            pattern_type=RoutinePatternType.WEEKDAY_RECURRENCE,
            weekdays=[1],
            typical_start_time="09:00",
        )
        self.store.save_routine(routine)
        self.assertEqual(len(self.store.list_routines(include_dismissed=False)), 1)

        ok = self.store.dismiss_routine("r2")
        self.assertTrue(ok)
        self.assertTrue(self.store.is_pattern_dismissed("old standup"))

        # Default list excludes dismissed routines
        self.assertEqual(len(self.store.list_routines(include_dismissed=False)), 0)
        # Including dismissed reveals it
        self.assertEqual(len(self.store.list_routines(include_dismissed=True)), 1)
        dismissed = self.store.get_routine("r2")
        assert dismissed is not None
        self.assertEqual(dismissed.status, RoutineStatus.DISMISSED)

    def test_delete_routine(self) -> None:
        routine = LearnedRoutine(
            id="r3",
            title="Temporary Routine",
            pattern_type=RoutinePatternType.WEEKDAY_RECURRENCE,
            weekdays=[2],
            typical_start_time="11:00",
        )
        self.store.save_routine(routine)
        self.assertTrue(self.store.delete_routine("r3"))
        self.assertIsNone(self.store.get_routine("r3"))

    def test_clear_all_routines(self) -> None:
        self.store.set_opt_in(True)
        routine = LearnedRoutine(
            id="r4",
            title="Daily Standup",
            pattern_type=RoutinePatternType.WEEKDAY_RECURRENCE,
            weekdays=[0, 1, 2, 3, 4],
            typical_start_time="09:30",
        )
        self.store.save_routine(routine)
        self.store.clear_all(keep_settings=True)

        self.assertEqual(len(self.store.list_routines(include_dismissed=True)), 0)
        self.assertTrue(self.store.is_opted_in())  # Settings preserved

    def test_persistence_across_reloads(self) -> None:
        self.store.set_opt_in(True)
        routine = LearnedRoutine(
            id="r5",
            title="Persisted Sync",
            pattern_type=RoutinePatternType.WEEKDAY_RECURRENCE,
            weekdays=[3],
            typical_start_time="15:00",
            confidence_score=0.9,
        )
        self.store.save_routine(routine)

        # Open brand new store instance on same file path
        second_store = RoutineStore(storage_path=self.store_file)
        self.assertTrue(second_store.is_opted_in())
        loaded = second_store.get_routine("r5")
        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(loaded.title, "Persisted Sync")
        self.assertEqual(loaded.typical_start_time, "15:00")


if __name__ == "__main__":
    unittest.main()
