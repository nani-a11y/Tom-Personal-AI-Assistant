"""Integration tests for IntentRouter and TomOrchestrator routine learning pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from openjarvis.orchestration.agents.routine_agent import TomRoutineAgent
from openjarvis.orchestration.orchestrator import TomOrchestrator
from openjarvis.orchestration.router import IntentRouter, IntentType
from openjarvis.routines.service import PredictiveAssistanceService
from openjarvis.routines.store import RoutineStore
from openjarvis.situational.tasks import TomTaskManager
from openjarvis.speech.interruption import CancellationToken


class TestRouterRoutineIntegration(unittest.TestCase):
    """Verify IntentRouter correctly classifies routine queries and ambiguities."""

    def setUp(self) -> None:
        self.router = IntentRouter()

    def test_classify_enable_routines(self) -> None:
        intent, detail = self.router.classify("Enable routine learning")
        self.assertEqual(intent, IntentType.SPECIALIST_ROUTINE)

    def test_classify_disable_routines(self) -> None:
        intent, detail = self.router.classify("Stop learning my routines")
        self.assertEqual(intent, IntentType.SPECIALIST_ROUTINE)

    def test_classify_list_routines(self) -> None:
        intent, detail = self.router.classify("What routines have you learned?")
        self.assertEqual(intent, IntentType.SPECIALIST_ROUTINE)

    def test_classify_predict_query(self) -> None:
        intent, detail = self.router.classify("What am I likely to do tomorrow?")
        self.assertEqual(intent, IntentType.SPECIALIST_ROUTINE)

    def test_classify_explain_prediction(self) -> None:
        intent, detail = self.router.classify("Why did you predict that?")
        self.assertEqual(intent, IntentType.SPECIALIST_ROUTINE)

    def test_classify_forget_routine(self) -> None:
        intent, detail = self.router.classify("Forget this routine")
        self.assertEqual(intent, IntentType.SPECIALIST_ROUTINE)

    def test_classify_clear_routine_data(self) -> None:
        intent, detail = self.router.classify("Clear all routine data")
        self.assertEqual(intent, IntentType.SPECIALIST_ROUTINE)

    def test_classify_ambiguous_predict(self) -> None:
        intent, clarification = self.router.classify("predict my schedule")
        self.assertEqual(intent, IntentType.AMBIGUOUS)
        self.assertIn("Which day would you like me to predict routines for, boss?", clarification)

    def test_classify_ambiguous_forget(self) -> None:
        intent, clarification = self.router.classify("forget routine")
        self.assertEqual(intent, IntentType.AMBIGUOUS)
        self.assertIn("Which routine would you like me to forget or delete, boss?", clarification)


class TestOrchestratorRoutineIntegration(unittest.TestCase):
    """Verify TomOrchestrator dispatch to TomRoutineAgent."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = RoutineStore(storage_path=Path(self.temp_dir.name) / "routines.json")
        self.routine_service = PredictiveAssistanceService(store=self.store)
        self.routine_agent = TomRoutineAgent(routine_service=self.routine_service)
        self.orchestrator = TomOrchestrator(
            routine_agent=self.routine_agent,
            engine=MagicMock(),
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_agent_status_includes_routines(self) -> None:
        statuses = self.orchestrator.get_agents_status()
        routine_status = next((s for s in statuses if s["name"] == "routines"), None)
        self.assertIsNotNone(routine_status)
        assert routine_status is not None
        self.assertEqual(routine_status["name"], "routines")
        self.assertIn("routine_learning", routine_status["tools"])
        self.assertIn("pattern_recognition", routine_status["tools"])
        self.assertIn("predictive_assistance", routine_status["tools"])
        self.assertEqual(routine_status["status"], "idle")

    def test_orchestrator_dispatches_routine_query_with_ack(self) -> None:
        ack_received = []

        def ack_cb(msg: str) -> None:
            ack_received.append(msg)

        reply = self.orchestrator.process_query(
            "What routines have you learned?",
            on_ack=ack_cb,
        )
        self.assertIn("Checking your routines and predictions, boss...", ack_received)
        self.assertIn("boss", reply.lower())

    def test_orchestrator_handles_ambiguous_routine_query(self) -> None:
        reply = self.orchestrator.process_query("predict my schedule")
        self.assertIn("Which day would you like me to predict routines for, boss?", reply)

    def test_orchestrator_handles_cancellation(self) -> None:
        ct = CancellationToken()
        ct.cancel()
        reply = self.orchestrator.process_query(
            "What routines have you learned?",
            cancellation_token=ct,
        )
        self.assertEqual(reply, "Cancelled, boss.")


if __name__ == "__main__":
    unittest.main()
