"""Unit tests for TomSchedulingAgent specialist agent."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock

from openjarvis.navigation.models import TravelMode
from openjarvis.orchestration.agents.scheduling_agent import (
    SCHEDULING_SYSTEM_PROMPT,
    SchedulingActionResult,
    TomSchedulingAgent,
)
from openjarvis.scheduling.models import (
    ConflictSeverity,
    ConflictType,
    ScheduleAnalysisResult,
    ScheduleConflict,
    ScheduleEntry,
    SuggestedDeparture,
)
from openjarvis.scheduling.service import TravelAwareSchedulingService
from openjarvis.speech.interruption import CancellationToken


class TestTomSchedulingAgent(unittest.TestCase):
    """Tests for TomSchedulingAgent."""

    def setUp(self) -> None:
        self.mock_service = MagicMock(spec=TravelAwareSchedulingService)
        self.agent = TomSchedulingAgent(
            engine=None,
            scheduling_service=self.mock_service,
        )

    def test_initialization(self) -> None:
        self.assertEqual(self.agent.agent_name, "scheduling")
        self.assertEqual(self.agent.role_description, "Travel-Aware Scheduling & Conflict Specialist")
        self.assertIn("boss", self.agent.system_prompt)
        self.assertIn("strictly advisory", self.agent.system_prompt)

    def test_parse_scheduling_intent_dates_and_modes(self) -> None:
        # Tomorrow and walking
        res = self.agent.parse_scheduling_intent("Check my schedule tomorrow for walking conflicts")
        self.assertEqual(res["target_date"], "tomorrow")
        self.assertEqual(res["travel_mode"], TravelMode.WALKING)
        self.assertEqual(res["query_type"], "conflict_check")

        # Specific ISO date and cycling
        res2 = self.agent.parse_scheduling_intent("When should I leave on 2026-11-12 on bike?")
        self.assertEqual(res2["target_date"], "2026-11-12")
        self.assertEqual(res2["travel_mode"], TravelMode.CYCLING)
        self.assertEqual(res2["query_type"], "departure_time")

        # Reachability query
        res3 = self.agent.parse_scheduling_intent("Can I reach my next appointment on time today?")
        self.assertEqual(res3["target_date"], "today")
        self.assertEqual(res3["query_type"], "reachability")

    def test_execute_pipeline_cancellation(self) -> None:
        cancel_token = CancellationToken()
        cancel_token.cancel("User spoke")

        result = self.agent.execute_pipeline(
            "Check my schedule for conflicts",
            cancellation_token=cancel_token,
        )
        self.assertFalse(result.success)
        self.assertEqual(result.query_type, "cancelled")
        self.assertIn("boss", result.message)

    def test_execute_pipeline_no_appointments(self) -> None:
        empty_analysis = ScheduleAnalysisResult(
            date_analyzed="today",
            entries_count=0,
            entries=[],
            conflicts=[],
            departure_suggestions=[],
            has_critical_conflicts=False,
            is_simulated=False,
            explanation="No appointments",
        )
        self.mock_service.analyze_schedule_for_date.return_value = empty_analysis

        result = self.agent.execute_pipeline("Check my schedule today")
        self.assertTrue(result.success)
        self.assertIn("boss", result.message)
        self.assertIn("don't have any appointments scheduled", result.message)

    def test_execute_pipeline_departure_time_with_simulation_note(self) -> None:
        start = datetime(2026, 11, 5, 10, 0, tzinfo=timezone.utc)
        dep = datetime(2026, 11, 5, 9, 25, tzinfo=timezone.utc)
        suggestion = SuggestedDeparture(
            entry_id="e1",
            destination="Parul University",
            appointment_start=start,
            suggested_departure_time=dep,
            travel_duration_minutes=30.0,
            buffer_minutes=5.0,
            is_simulated=True,
            explanation="Your appointment at Parul University starts at 10:00 AM. Estimated travel is 30 mins. You should leave by 9:25 AM.",
        )
        analysis = ScheduleAnalysisResult(
            date_analyzed="today",
            entries_count=1,
            entries=[],
            conflicts=[],
            departure_suggestions=[suggestion],
            has_critical_conflicts=False,
            is_simulated=True,
            explanation="",
        )
        self.mock_service.analyze_schedule_for_date.return_value = analysis

        result = self.agent.execute_pipeline("When should I leave for Parul University?")
        self.assertTrue(result.success)
        self.assertEqual(result.query_type, "departure_time")
        self.assertIn("boss", result.message)
        self.assertIn("9:25 AM", result.message)
        self.assertIn("simulated", result.message.lower())

    def test_execute_pipeline_reachability_with_critical_conflict(self) -> None:
        start = datetime(2026, 11, 5, 10, 0, tzinfo=timezone.utc)
        end = datetime(2026, 11, 5, 11, 0, tzinfo=timezone.utc)
        entry = ScheduleEntry(id="e1", title="Meeting", start_time=start, end_time=end)
        conflict = ScheduleConflict(
            conflict_type=ConflictType.INSUFFICIENT_TRAVEL_TIME,
            severity=ConflictSeverity.CRITICAL,
            description="Insufficient travel time between appointments, boss! Deficit: 20 mins.",
            entries=[entry],
        )
        analysis = ScheduleAnalysisResult(
            date_analyzed="today",
            entries_count=2,
            entries=[entry],
            conflicts=[conflict],
            departure_suggestions=[],
            has_critical_conflicts=True,
            is_simulated=False,
            explanation="",
        )
        self.mock_service.analyze_schedule_for_date.return_value = analysis

        result = self.agent.execute_pipeline("Can I reach my next appointment on time today?")
        self.assertTrue(result.success)
        self.assertEqual(result.query_type, "reachability")
        self.assertIn("boss", result.message)
        self.assertIn("difficult to reach", result.message)
        self.assertIn("Insufficient travel time", result.message)

    def test_execute_scheduling_task_returns_string(self) -> None:
        empty_analysis = ScheduleAnalysisResult(
            date_analyzed="tomorrow",
            entries_count=0,
            entries=[],
            conflicts=[],
            departure_suggestions=[],
            has_critical_conflicts=False,
            is_simulated=False,
            explanation="No appointments",
        )
        self.mock_service.analyze_schedule_for_date.return_value = empty_analysis

        msg = self.agent.execute_scheduling_task("What's my schedule tomorrow?")
        self.assertIsInstance(msg, str)
        self.assertIn("boss", msg)


if __name__ == "__main__":
    unittest.main()
