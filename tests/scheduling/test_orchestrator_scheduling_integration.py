"""Integration tests for IntentRouter and TomOrchestrator scheduling and conflict pipeline."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock

from openjarvis.navigation.service import NavigationService
from openjarvis.orchestration.agents.scheduling_agent import TomSchedulingAgent
from openjarvis.orchestration.orchestrator import TomOrchestrator
from openjarvis.orchestration.router import IntentRouter, IntentType
from openjarvis.scheduling.conflict_detector import ConflictDetector
from openjarvis.scheduling.models import (
    ConflictSeverity,
    ConflictType,
    ScheduleAnalysisResult,
    ScheduleConflict,
    ScheduleEntry,
)
from openjarvis.scheduling.service import TravelAwareSchedulingService
from openjarvis.situational.tasks import TomTaskManager
from openjarvis.speech.interruption import CancellationToken


class TestRouterSchedulingIntegration(unittest.TestCase):
    """Verify IntentRouter correctly classifies scheduling and conflict queries."""

    def setUp(self) -> None:
        self.router = IntentRouter()

    def test_classify_conflict_check(self) -> None:
        intent, detail = self.router.classify(
            "Check my schedule for conflicts today"
        )
        self.assertEqual(intent, IntentType.SPECIALIST_SCHEDULING)

    def test_classify_overlapping_appointments(self) -> None:
        intent, detail = self.router.classify(
            "Are there any overlapping appointments tomorrow?"
        )
        self.assertEqual(intent, IntentType.SPECIALIST_SCHEDULING)

    def test_classify_departure_time_query(self) -> None:
        intent, detail = self.router.classify(
            "When should I leave for my appointment at Parul University?"
        )
        self.assertEqual(intent, IntentType.SPECIALIST_SCHEDULING)

    def test_classify_reachability_query(self) -> None:
        intent, detail = self.router.classify(
            "Can I reach my next appointment on time?"
        )
        self.assertEqual(intent, IntentType.SPECIALIST_SCHEDULING)

    def test_classify_travel_time_query(self) -> None:
        intent, detail = self.router.classify(
            "Do I have enough travel time between my meetings?"
        )
        self.assertEqual(intent, IntentType.SPECIALIST_SCHEDULING)

    def test_classify_ambiguous_check_schedule(self) -> None:
        intent, clarification = self.router.classify("check schedule")
        self.assertEqual(intent, IntentType.AMBIGUOUS)
        self.assertIn("Which day would you like me to check", clarification)

    def test_classify_ambiguous_when_should_i_leave(self) -> None:
        intent, clarification = self.router.classify("when should i leave")
        self.assertEqual(intent, IntentType.AMBIGUOUS)
        self.assertIn("Which appointment or destination should I calculate departure time for, boss?", clarification)


class TestOrchestratorSchedulingIntegration(unittest.TestCase):
    """Verify TomOrchestrator dispatch to TomSchedulingAgent."""

    def setUp(self) -> None:
        self.mock_task_mgr = MagicMock(spec=TomTaskManager)
        self.mock_task_mgr.list_tasks.return_value = []
        self.mock_nav_service = NavigationService(provider_type="mock")
        self.scheduling_service = TravelAwareSchedulingService(
            task_manager=self.mock_task_mgr,
            navigation_service=self.mock_nav_service,
        )
        self.scheduling_agent = TomSchedulingAgent(
            scheduling_service=self.scheduling_service,
        )
        self.orchestrator = TomOrchestrator(
            scheduling_agent=self.scheduling_agent,
            engine=MagicMock(),
        )

    def test_agent_status_includes_scheduling(self) -> None:
        statuses = self.orchestrator.get_agents_status()
        sched_status = next((s for s in statuses if s["name"] == "scheduling"), None)
        self.assertIsNotNone(sched_status)
        assert sched_status is not None
        self.assertEqual(sched_status["name"], "scheduling")
        self.assertIn("conflict_detection", sched_status["tools"])
        self.assertIn("departure_estimation", sched_status["tools"])
        self.assertEqual(sched_status["status"], "idle")

    def test_orchestrator_dispatches_scheduling_query_with_ack(self) -> None:
        ack_received = []

        def ack_cb(msg: str) -> None:
            ack_received.append(msg)

        reply = self.orchestrator.process_query(
            "Check my schedule for conflicts today",
            on_ack=ack_cb,
        )
        self.assertIn("Checking your schedule and travel times, boss...", ack_received)
        self.assertIn("boss", reply.lower())
        self.assertIn("don't have any appointments scheduled for today", reply.lower())

    def test_orchestrator_handles_ambiguous_scheduling_query(self) -> None:
        reply = self.orchestrator.process_query("check schedule")
        self.assertIn("Which day would you like me to check", reply)

    def test_orchestrator_handles_cancellation(self) -> None:
        ct = CancellationToken()
        ct.cancel()
        reply = self.orchestrator.process_query(
            "Check my schedule for conflicts today",
            cancellation_token=ct,
        )
        self.assertEqual(reply, "Cancelled, boss.")


if __name__ == "__main__":
    unittest.main()
