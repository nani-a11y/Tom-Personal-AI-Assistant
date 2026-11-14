"""Unit tests for PredictiveAssistanceService coordination and management."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

from openjarvis.routines.models import (
    LearnedRoutine,
    PredictionConfidence,
    RoutineOptInRequiredError,
    RoutinePatternType,
    RoutineStatus,
)
from openjarvis.routines.service import PredictiveAssistanceService
from openjarvis.routines.store import RoutineStore
from openjarvis.scheduling.models import ScheduleAnalysisResult, ScheduleEntry
from openjarvis.scheduling.service import TravelAwareSchedulingService
from openjarvis.situational.tasks import TaskItem, TomTaskManager


class TestRoutineService(unittest.TestCase):
    """Tests for PredictiveAssistanceService."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = RoutineStore(storage_path=Path(self.temp_dir.name) / "routines.json")
        self.mock_task_mgr = MagicMock(spec=TomTaskManager)
        self.mock_sched_service = MagicMock(spec=TravelAwareSchedulingService)

        self.service = PredictiveAssistanceService(
            store=self.store,
            task_manager=self.mock_task_mgr,
            scheduling_service=self.mock_sched_service,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_enable_and_disable_routine_learning(self) -> None:
        self.assertFalse(self.service.is_opted_in())

        self.mock_task_mgr.list_tasks.return_value = []
        enable_msg = self.service.enable_routine_learning()
        self.assertTrue(self.service.is_opted_in())
        self.assertIn("enabled", enable_msg)
        self.assertIn("boss", enable_msg)

        disable_msg = self.service.disable_routine_learning()
        self.assertFalse(self.service.is_opted_in())
        self.assertIn("stopped", disable_msg)
        self.assertIn("boss", disable_msg)

    def test_learn_from_history_without_opt_in_raises(self) -> None:
        with self.assertRaises(RoutineOptInRequiredError):
            self.service.learn_from_history()

    def test_learn_from_history_integrates_task_manager(self) -> None:
        self.service.enable_routine_learning()

        # Create 4 tasks representing a weekly routine
        base_dt = datetime(2026, 10, 2, 11, 0, tzinfo=timezone.utc)
        tasks = [
            TaskItem(
                id=f"t_{i}",
                prompt="Faculty Meeting",
                status="completed",
                priority="medium",
                metadata={"start_time": (base_dt + timedelta(days=i * 7)).isoformat()},
            )
            for i in range(4)
        ]
        self.mock_task_mgr.list_tasks.return_value = tasks

        # Mock scheduling_service.parse_task_to_schedule_entry
        def mock_parse(t: TaskItem) -> ScheduleEntry:
            st = datetime.fromisoformat(t.metadata["start_time"])
            return ScheduleEntry(id=t.id, title=t.prompt, start_time=st, end_time=st + timedelta(hours=1))

        self.mock_sched_service.parse_task_to_schedule_entry.side_effect = mock_parse

        routines = self.service.learn_from_history()
        self.assertEqual(len(routines), 1)
        self.assertEqual(routines[0].title, "Faculty Meeting")
        self.assertEqual(routines[0].typical_start_time, "11:00")

    def test_routine_correction(self) -> None:
        self.service.enable_routine_learning()
        routine = LearnedRoutine(
            id="r100",
            title="Design Review",
            pattern_type=RoutinePatternType.WEEKDAY_RECURRENCE,
            weekdays=[1],
            typical_start_time="14:00",
            typical_duration_minutes=60.0,
        )
        self.store.save_routine(routine)

        ok = self.service.correct_routine("Design Review", new_time="15:30", new_days=[2], new_duration=45.0)
        self.assertTrue(ok)

        updated = self.store.get_routine("r100")
        assert updated is not None
        self.assertEqual(updated.typical_start_time, "15:30")
        self.assertEqual(updated.weekdays, [2])
        self.assertEqual(updated.typical_duration_minutes, 45.0)
        self.assertIn("User corrected", updated.explanation)

    def test_routine_dismissal_and_deletion(self) -> None:
        self.service.enable_routine_learning()
        routine = LearnedRoutine(
            id="r101",
            title="Archived Standup",
            pattern_type=RoutinePatternType.WEEKDAY_RECURRENCE,
            weekdays=[0],
            typical_start_time="09:00",
        )
        self.store.save_routine(routine)

        # Dismiss
        dismiss_ok = self.service.dismiss_routine("Archived Standup")
        self.assertTrue(dismiss_ok)
        self.assertEqual(len(self.service.get_learned_routines(include_dismissed=False)), 0)

        # Delete
        delete_ok = self.service.delete_routine("Archived Standup")
        self.assertTrue(delete_ok)
        self.assertIsNone(self.store.get_routine("r101"))

    def test_predict_for_date_advisory_guarantee(self) -> None:
        self.service.enable_routine_learning()
        # Friday routine
        routine = LearnedRoutine(
            id="r102",
            title="Project Sprint",
            pattern_type=RoutinePatternType.WEEKDAY_RECURRENCE,
            weekdays=[4],  # Friday
            typical_start_time="10:00",
            confidence_score=0.85,
        )
        self.store.save_routine(routine)

        mock_analysis = ScheduleAnalysisResult(
            date_analyzed="2026-11-06",
            entries_count=0,
            entries=[],
            conflicts=[],
            departure_suggestions=[],
        )
        self.mock_sched_service.analyze_schedule_for_date.return_value = mock_analysis

        preds = self.service.predict_for_date("2026-11-06")
        self.assertEqual(len(preds), 1)
        pred = preds[0]
        self.assertEqual(pred.title, "Project Sprint")
        self.assertFalse(pred.is_confirmed_appointment)  # Strictly advisory!
        # Verify no task or schedule modifications were attempted
        self.mock_task_mgr.create_task.assert_not_called()
        self.mock_task_mgr.update_task.assert_not_called()

    def test_clear_all_routines(self) -> None:
        self.service.enable_routine_learning()
        routine = LearnedRoutine(
            id="r103",
            title="Weekly Walk",
            pattern_type=RoutinePatternType.WEEKDAY_RECURRENCE,
            weekdays=[0],
            typical_start_time="07:00",
        )
        self.store.save_routine(routine)

        msg = self.service.clear_all_routines()
        self.assertIn("cleared all learned routine data", msg)
        self.assertIn("boss", msg)
        self.assertEqual(len(self.service.get_learned_routines(include_dismissed=True)), 0)
        self.assertTrue(self.service.is_opted_in())


if __name__ == "__main__":
    unittest.main()
