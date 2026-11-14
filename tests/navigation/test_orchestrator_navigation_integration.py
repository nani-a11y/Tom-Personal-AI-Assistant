"""Integration tests for IntentRouter and TomOrchestrator navigation pipeline."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from openjarvis.automation.permissions import HumanInteractiveToken
from openjarvis.navigation.models import Location
from openjarvis.navigation.service import NavigationService
from openjarvis.orchestration.agents.navigation_agent import TomNavigationAgent
from openjarvis.orchestration.orchestrator import TomOrchestrator
from openjarvis.orchestration.router import IntentRouter, IntentType
from openjarvis.speech.interruption import CancellationToken


class TestRouterNavigationIntegration(unittest.TestCase):
    """Verify IntentRouter correctly classifies navigation queries and ambiguities."""

    def setUp(self) -> None:
        self.router = IntentRouter()

    def test_classify_route_planning(self) -> None:
        intent, detail = self.router.classify(
            "Plan a route from Vadodara Railway Station to Parul University"
        )
        self.assertEqual(intent, IntentType.SPECIALIST_NAVIGATION)

    def test_classify_distance_query(self) -> None:
        intent, detail = self.router.classify(
            "How far is Parul University from Vadodara Railway Station?"
        )
        self.assertEqual(intent, IntentType.SPECIALIST_NAVIGATION)

    def test_classify_directions(self) -> None:
        intent, detail = self.router.classify(
            "Directions to Vadodara Airport"
        )
        self.assertEqual(intent, IntentType.SPECIALIST_NAVIGATION)

    def test_classify_ambiguous_navigate(self) -> None:
        intent, clarification = self.router.classify("navigate")
        self.assertEqual(intent, IntentType.AMBIGUOUS)
        self.assertIn("Where would you like to navigate to, boss?", clarification)

    def test_classify_ambiguous_distance(self) -> None:
        intent, clarification = self.router.classify("how far is it")
        self.assertEqual(intent, IntentType.AMBIGUOUS)
        self.assertIn("Which origin and destination would you like me to check the distance between, boss?", clarification)


class TestOrchestratorNavigationIntegration(unittest.TestCase):
    """Verify TomOrchestrator dispatch to TomNavigationAgent."""

    def setUp(self) -> None:
        self.mock_service = NavigationService(provider_type="mock")
        self.nav_agent = TomNavigationAgent(navigation_service=self.mock_service)
        self.orchestrator = TomOrchestrator(
            navigation_agent=self.nav_agent,
            engine=MagicMock(),  # Stubbed engine
        )

    def test_agent_status_includes_navigation(self) -> None:
        statuses = self.orchestrator.get_agents_status()
        nav_status = next((s for s in statuses if s["name"] == "navigation"), None)
        self.assertIsNotNone(nav_status)
        assert nav_status is not None
        self.assertEqual(nav_status["name"], "navigation")
        self.assertIn("route_calculation", nav_status["tools"])
        self.assertIn("destination_resolution", nav_status["tools"])
        self.assertEqual(nav_status["status"], "idle")

    def test_orchestrator_dispatches_route_request(self) -> None:
        ack_received = []

        def ack_cb(msg: str) -> None:
            ack_received.append(msg)

        reply = self.orchestrator.process_query(
            "Plan a route from Vadodara Railway Station to Parul University",
            on_ack=ack_cb,
        )
        self.assertIn("Planning your route, boss...", ack_received)
        self.assertIn("boss", reply.lower())
        self.assertIn("simulated route", reply.lower())
        self.assertIn("guidance has not been started", reply.lower())

    def test_orchestrator_dispatches_distance_query(self) -> None:
        reply = self.orchestrator.process_query(
            "How far is Parul University from Vadodara Railway Station?"
        )
        self.assertIn("boss", reply.lower())
        self.assertIn("approximately", reply.lower())
        self.assertIn("simulated", reply.lower())

    def test_orchestrator_handles_ambiguous_query(self) -> None:
        reply = self.orchestrator.process_query("navigate")
        self.assertEqual(reply, "Where would you like to navigate to, boss?")

    def test_orchestrator_handles_cancellation(self) -> None:
        ct = CancellationToken()
        ct.cancel()
        reply = self.orchestrator.process_query(
            "Plan a route from Vadodara Railway Station to Parul University",
            cancellation_token=ct,
        )
        self.assertEqual(reply, "Cancelled, boss.")

    def test_orchestrator_handles_current_location_permission(self) -> None:
        home = Location(display_name="Boss Residence", latitude=22.3106, longitude=73.1812)
        self.mock_service.set_current_location(home)

        # 1. Denied permission via callback
        denied_reply = self.orchestrator.process_query(
            "Plan a route from my current location to Parul University",
            confirm_callback=lambda p: False,
        )
        self.assertIn("cannot access your current location without authorization, boss", denied_reply)

        # 2. Granted permission via callback
        granted_reply = self.orchestrator.process_query(
            "Plan a route from my current location to Parul University",
            confirm_callback=lambda p: True,
        )
        self.assertIn("boss", granted_reply.lower())
        self.assertIn("Boss Residence", granted_reply)
        self.assertIn("Parul University", granted_reply)


if __name__ == "__main__":
    unittest.main()
