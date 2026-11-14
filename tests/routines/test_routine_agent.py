"""Unit tests for TomRoutineAgent specialist agent."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock

from openjarvis.orchestration.agents.routine_agent import (
    ROUTINE_SYSTEM_PROMPT,
    RoutineActionResult,
    TomRoutineAgent,
)
from openjarvis.routines.models import (
    LearnedRoutine,
    PredictionConfidence,
    RoutinePatternType,
    RoutinePrediction,
    RoutineStatus,
)
from openjarvis.routines.service import PredictiveAssistanceService
from openjarvis.speech.interruption import CancellationToken


class TestTomRoutineAgent(unittest.TestCase):
    """Tests for TomRoutineAgent persona, intent handling, and cancellation."""

    def setUp(self) -> None:
        self.mock_service = MagicMock(spec=PredictiveAssistanceService)
        self.agent = TomRoutineAgent(
            engine=None,
            routine_service=self.mock_service,
        )

    def test_initialization(self) -> None:
        self.assertEqual(self.agent.agent_name, "routines")
        self.assertEqual(self.agent.role_description, "Routine Learning & Predictive Assistance Specialist")
        self.assertIn("boss", self.agent.system_prompt)
        self.assertIn("advisory", self.agent.system_prompt)

    def test_parse_routine_intents(self) -> None:
        res1 = self.agent.parse_routine_intent("Enable routine learning please")
        self.assertEqual(res1["query_type"], "opt_in")

        res2 = self.agent.parse_routine_intent("Stop learning my routines")
        self.assertEqual(res2["query_type"], "opt_out")

        res3 = self.agent.parse_routine_intent("What am I likely to do tomorrow?")
        self.assertEqual(res3["query_type"], "predict")
        self.assertEqual(res3["target_date"], "tomorrow")

        res4 = self.agent.parse_routine_intent("What routines have you learned?")
        self.assertEqual(res4["query_type"], "list_routines")

        res5 = self.agent.parse_routine_intent("Why did you predict that?")
        self.assertEqual(res5["query_type"], "explain")

        res6 = self.agent.parse_routine_intent("Forget routine Team Sync")
        self.assertEqual(res6["query_type"], "dismiss")
        self.assertEqual(res6["target_name"], "team sync")

        res7 = self.agent.parse_routine_intent("Delete routine Old Review")
        self.assertEqual(res7["query_type"], "delete")
        self.assertEqual(res7["target_name"], "old review")

        res8 = self.agent.parse_routine_intent("Clear all routine data")
        self.assertEqual(res8["query_type"], "clear")

    def test_cancellation_handling(self) -> None:
        ct = CancellationToken()
        ct.cancel("Interrupted by user")

        res = self.agent.execute_pipeline("Show my routines", cancellation_token=ct)
        self.assertFalse(res.success)
        self.assertEqual(res.query_type, "cancelled")
        self.assertIn("boss", res.message)

    def test_disabled_opt_in_notice(self) -> None:
        self.mock_service.is_opted_in.return_value = False

        res = self.agent.execute_pipeline("What routines have you learned?")
        self.assertTrue(res.success)
        self.assertIn("disabled", res.message)
        self.assertIn("boss", res.message)

    def test_list_learned_routines(self) -> None:
        self.mock_service.is_opted_in.return_value = True
        routine = LearnedRoutine(
            id="r1",
            title="Team Sync",
            pattern_type=RoutinePatternType.WEEKDAY_RECURRENCE,
            weekdays=[0],
            typical_start_time="10:00",
            location="Room 101",
            occurrence_count=4,
            confidence_score=0.85,
        )
        self.mock_service.get_learned_routines.return_value = [routine]

        res = self.agent.execute_pipeline("Show my routines")
        self.assertTrue(res.success)
        self.assertIn("Team Sync", res.message)
        self.assertIn("HIGH confidence", res.message)
        self.assertIn("boss", res.message)
        self.assertIn("not confirmed commitments", res.message)

    def test_predict_routines_response(self) -> None:
        self.mock_service.is_opted_in.return_value = True
        start = datetime(2026, 11, 6, 10, 0, tzinfo=timezone.utc)
        pred = RoutinePrediction(
            prediction_id="p1",
            routine_id="r1",
            title="Team Sync",
            predicted_start_time=start,
            predicted_end_time=start,
            confidence=0.85,
            confidence_level=PredictionConfidence.HIGH,
            basis_explanation="You usually have 'Team Sync' on Fridays around 10:00 AM.",
            is_confirmed_appointment=False,
        )
        self.mock_service.predict_for_date.return_value = [pred]

        res = self.agent.execute_pipeline("What am I likely to do tomorrow?")
        self.assertTrue(res.success)
        self.assertEqual(res.query_type, "predict")
        self.assertIn("Team Sync", res.message)
        self.assertIn("HIGH confidence", res.message)
        self.assertIn("advisory predictions", res.message)
        self.assertIn("boss", res.message)

    def test_execute_routine_task_returns_string(self) -> None:
        self.mock_service.enable_routine_learning.return_value = "Routine learning enabled, boss."
        msg = self.agent.execute_routine_task("Enable routine learning")
        self.assertIsInstance(msg, str)
        self.assertIn("boss", msg)


if __name__ == "__main__":
    unittest.main()
