"""Unit tests for TomNavigationAgent persona, intent parsing, privacy, and execution pipeline."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

from openjarvis.automation.permissions import HumanInteractiveToken
from openjarvis.navigation.models import (
    Destination,
    Location,
    NavigationStatus,
    TravelMode,
)
from openjarvis.navigation.service import NavigationService
from openjarvis.orchestration.agents.navigation_agent import (
    NavigationActionResult,
    TomNavigationAgent,
)
from openjarvis.speech.interruption import CancellationToken


class TestTomNavigationAgent(unittest.TestCase):
    """Tests for TomNavigationAgent."""

    def setUp(self) -> None:
        self.mock_service = NavigationService(provider_type="mock")
        self.agent = TomNavigationAgent(navigation_service=self.mock_service)

    def test_agent_metadata(self) -> None:
        self.assertEqual(self.agent.agent_name, "navigation")
        self.assertIn("Navigation", self.agent.role_description)

    def test_parse_navigation_intent_distance_from(self) -> None:
        query = "How far is Parul University from Vadodara Railway Station?"
        parsed = self.agent.parse_navigation_intent(query)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["query_type"], "distance")
        self.assertEqual(parsed["origin"], "vadodara railway station")
        self.assertEqual(parsed["destination"], "parul university")
        self.assertEqual(parsed["travel_mode"], TravelMode.DRIVING)

    def test_parse_navigation_intent_distance_between(self) -> None:
        query = (
            "What is the distance between Vadodara Airport and Sayaji Garden by bike?"
        )
        parsed = self.agent.parse_navigation_intent(query)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["query_type"], "distance")
        self.assertEqual(parsed["origin"], "vadodara airport")
        self.assertEqual(parsed["destination"], "sayaji garden")
        self.assertEqual(parsed["travel_mode"], TravelMode.CYCLING)

    def test_parse_navigation_intent_route_from_to(self) -> None:
        query = "Plan a route from Vadodara Railway Station to Parul University"
        parsed = self.agent.parse_navigation_intent(query)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["query_type"], "route")
        self.assertEqual(parsed["origin"], "vadodara railway station")
        self.assertEqual(parsed["destination"], "parul university")

    def test_parse_navigation_intent_walking_mode(self) -> None:
        query = "Find a route to Sayaji Garden on foot"
        parsed = self.agent.parse_navigation_intent(query)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["query_type"], "route")
        self.assertIsNone(parsed["origin"])
        self.assertEqual(parsed["destination"], "sayaji garden")
        self.assertEqual(parsed["travel_mode"], TravelMode.WALKING)

    def test_execute_route_planning_success(self) -> None:
        res = self.agent.execute_pipeline(
            "Plan a route from Vadodara Railway Station to Parul University"
        )
        self.assertTrue(res.success)
        self.assertEqual(res.query_type, "route")
        self.assertTrue(res.is_simulated)
        self.assertIn("boss", res.message.lower())
        self.assertIn("simulated route", res.message.lower())
        self.assertIn("guidance has not been started", res.message.lower())

    def test_execute_distance_query_success(self) -> None:
        res = self.agent.execute_pipeline(
            "How far is Parul University from Vadodara Railway Station?"
        )
        self.assertTrue(res.success)
        self.assertEqual(res.query_type, "distance")
        self.assertTrue(res.is_simulated)
        self.assertIn("boss", res.message.lower())
        self.assertIn("simulated as offline road network", res.message.lower())

    def test_execute_missing_destination_clarification(self) -> None:
        res = self.agent.execute_pipeline("Plan a route")
        self.assertFalse(res.success)
        self.assertEqual(res.error, "missing_destination")
        self.assertIn("boss", res.message.lower())
        self.assertIn("Where would you like to plan a route to, boss?", res.message)

    def test_execute_missing_origin_clarification(self) -> None:
        # No origin specified and current location not set
        res = self.agent.execute_pipeline("Plan a route to Parul University")
        self.assertFalse(res.success)
        self.assertEqual(res.error, "missing_origin")
        self.assertIn("boss", res.message.lower())
        self.assertIn("Where are you starting from, boss?", res.message)

    def test_current_location_permission_denied_flow(self) -> None:
        # Set current location but do not grant permission
        home = Location(display_name="Home", latitude=22.3106, longitude=73.1812)
        self.mock_service.set_current_location(home)

        # Without confirmation callback
        res1 = self.agent.execute_pipeline(
            "Plan a route from my current location to Parul University"
        )
        self.assertFalse(res1.success)
        self.assertEqual(res1.error, "location_permission_required")
        self.assertIn("requires permission, boss", res1.message)

        # With confirmation callback returning False (denial)
        res2 = self.agent.execute_pipeline(
            "Plan a route from my current location to Parul University",
            confirm_callback=lambda prompt: False,
        )
        self.assertFalse(res2.success)
        self.assertEqual(res2.error, "location_permission_denied")
        self.assertIn(
            "cannot access your current location without authorization, boss",
            res2.message,
        )

    def test_current_location_permission_granted_flow(self) -> None:
        home = Location(display_name="Home", latitude=22.3106, longitude=73.1812)
        self.mock_service.set_current_location(home)

        # With confirmation callback returning True
        res = self.agent.execute_pipeline(
            "Plan a route from my current location to Parul University",
            confirm_callback=lambda prompt: True,
        )
        self.assertTrue(res.success)
        self.assertIn("boss", res.message.lower())
        self.assertIn("Home", res.message)
        self.assertIn("Parul University", res.message)

    def test_current_location_interactive_token_flow(self) -> None:
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from openjarvis.automation.permissions import PermissionManager
        from openjarvis.tools.approval_store import ApprovalStore

        home = Location(display_name="Home", latitude=22.3106, longitude=73.1812)
        self.mock_service.set_current_location(home)

        with tempfile.TemporaryDirectory() as td:
            store = ApprovalStore(Path(td) / "approvals.db")
            pm = PermissionManager(approval_store=store)
            self.mock_service.location_gate._permission_mgr = pm
            pending = store.queue_action(
                action_type="navigation",
                description="Plan route from current location",
                payload={"target": "current_location"},
                permission_key="nav:current_location",
                tier="high",
            )
            cb = pm.create_cli_confirmation_callback()
            with (
                patch("sys.stdin.isatty", return_value=True),
                patch("click.confirm", return_value=True),
            ):
                token = cb("Allow location access", action_id=pending.id)

            res = self.agent.execute_pipeline(
                "Plan a route from my current location to Parul University",
                interactive_token=token,
            )
        self.assertTrue(res.success)
        self.assertIn("boss", res.message.lower())

    def test_offline_provider_fails_closed_with_boss_message(self) -> None:
        offline_service = NavigationService(provider_type="offline")
        offline_agent = TomNavigationAgent(navigation_service=offline_service)

        res = offline_agent.execute_pipeline(
            "Plan a route from Vadodara Railway Station to Parul University"
        )
        self.assertFalse(res.success)
        self.assertEqual(res.error, "RoutingNotAvailableError")
        self.assertIn(
            "Real offline navigation is currently unavailable, boss:", res.message
        )

    def test_cancellation_token_handling(self) -> None:
        ct = CancellationToken()
        ct.cancel()

        res = self.agent.execute_pipeline(
            "Plan a route from Vadodara Railway Station to Parul University",
            cancellation_token=ct,
        )
        self.assertFalse(res.success)
        self.assertEqual(res.query_type, "cancelled")
        self.assertEqual(res.message, "Route planning cancelled, boss.")

    def test_execute_navigation_task_returns_boss_string(self) -> None:
        reply = self.agent.execute_navigation_task(
            "How far is Parul University from Vadodara Railway Station?"
        )
        self.assertIsInstance(reply, str)
        self.assertIn("boss", reply.lower())


if __name__ == "__main__":
    unittest.main()
