"""Unit tests for LocationAuthorizationGate and NavigationService."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

from openjarvis.automation.permissions import HumanInteractiveToken
from openjarvis.navigation.mock_provider import MockNavigationProvider
from openjarvis.navigation.models import (
    Destination,
    DestinationNotFoundError,
    InvalidLocationError,
    InvalidRouteRequestError,
    Location,
    LocationPermissionRequiredError,
    NavigationError,
    NavigationStatus,
    ProviderUnavailableError,
    RouteRequest,
    RouteResult,
    RoutingNotAvailableError,
    TravelMode,
    UnsupportedTravelModeError,
)
from openjarvis.navigation.offline_provider import OfflineNavigationProvider
from openjarvis.navigation.permissions import LocationAuthorizationGate, redact_coordinates
from openjarvis.navigation.service import NavigationService


class TestLocationAuthorizationGate(unittest.TestCase):
    """Tests for location authorization gate and coordinate redaction."""

    def test_default_unauthorized(self) -> None:
        gate = LocationAuthorizationGate()
        self.assertFalse(gate.is_location_authorized())
        with self.assertRaises(LocationPermissionRequiredError):
            gate.require_location_authorization()

    def test_grant_and_revoke_location_access(self) -> None:
        gate = LocationAuthorizationGate()
        gate.grant_location_access("session_123")
        self.assertTrue(gate.is_location_authorized(session_id="session_123"))
        # Other sessions still unauthorized
        self.assertFalse(gate.is_location_authorized(session_id="session_456"))

        gate.revoke_location_access("session_123")
        self.assertFalse(gate.is_location_authorized(session_id="session_123"))

    def test_human_interactive_token_authorization(self) -> None:
        gate = LocationAuthorizationGate()
        valid_token = HumanInteractiveToken(
            token_id="tok_1",
            action_type="location_access",
            target="current_location",
            action_id="act_1",
            expires_at="2099-01-01T00:00:00Z",
            source="terminal",
            signature="sig_1",
        )
        self.assertTrue(gate.is_location_authorized(token=valid_token))

        nav_token = HumanInteractiveToken(
            token_id="tok_2",
            action_type="navigation",
            target="current_location",
            action_id="act_2",
            expires_at="2099-01-01T00:00:00Z",
            source="terminal",
            signature="sig_2",
        )
        self.assertTrue(gate.is_location_authorized(token=nav_token))

        invalid_token = HumanInteractiveToken(
            token_id="tok_3",
            action_type="shell_exec",
            target="current_location",
            action_id="act_3",
            expires_at="2099-01-01T00:00:00Z",
            source="terminal",
            signature="sig_3",
        )
        self.assertFalse(gate.is_location_authorized(token=invalid_token))

    def test_redact_coordinates(self) -> None:
        redacted = redact_coordinates(22.3106, 73.1812)
        self.assertIn("22.3", redacted)
        self.assertIn("73.2", redacted)
        self.assertNotIn("22.3106", redacted)
        self.assertNotIn("73.1812", redacted)


class TestNavigationService(unittest.TestCase):
    """Tests for NavigationService orchestration and routing."""

    def setUp(self) -> None:
        self.service = NavigationService(provider_type="mock")

    def test_default_mock_provider(self) -> None:
        self.assertTrue(self.service.is_mock)
        self.assertEqual(self.service.primary_provider.provider_id, "mock")
        self.assertIn(TravelMode.DRIVING, self.service.supported_travel_modes)

    def test_offline_provider_selection(self) -> None:
        offline_service = NavigationService(provider_type="offline")
        self.assertFalse(offline_service.is_mock)
        self.assertEqual(offline_service.primary_provider.provider_id, "offline")

    def test_unsupported_provider_raises(self) -> None:
        with self.assertRaises(NavigationError) as ctx:
            NavigationService(provider_type="google_maps_cloud")
        self.assertIn("Unsupported navigation provider type", str(ctx.exception))

    def test_current_location_permission_flow(self) -> None:
        # 1. No current location set
        self.assertFalse(self.service.has_current_location())

        loc = Location(
            display_name="Home",
            latitude=22.3106,
            longitude=73.1812,
        )
        self.service.set_current_location(loc)
        self.assertTrue(self.service.has_current_location())

        # 2. Reading location without permission raises LocationPermissionRequiredError
        with self.assertRaises(LocationPermissionRequiredError):
            self.service.get_current_location()

        # 3. Granting permission allows reading location
        self.service.location_gate.grant_location_access()
        curr = self.service.get_current_location()
        self.assertEqual(curr.display_name, "Home")
        self.assertEqual(curr.latitude, 22.3106)

        # 4. Clearing location
        self.service.clear_current_location()
        self.assertFalse(self.service.has_current_location())
        with self.assertRaises(DestinationNotFoundError):
            self.service.get_current_location()

    def test_resolve_destination(self) -> None:
        dest = self.service.resolve_destination("Vadodara Railway Station")
        self.assertEqual(dest.name, "Vadodara Railway Station")

        with self.assertRaises(DestinationNotFoundError):
            self.service.resolve_destination("")

        with self.assertRaises(DestinationNotFoundError):
            self.service.resolve_destination("Unknown Mystery Atlantis Base")

    def test_plan_route_with_named_locations(self) -> None:
        route = self.service.plan_route(
            origin="Vadodara Railway Station",
            destination="Parul University",
            travel_mode=TravelMode.DRIVING,
        )
        self.assertIsInstance(route, RouteResult)
        self.assertTrue(route.is_simulated)
        self.assertGreater(route.total_distance_meters, 15000)
        self.assertGreater(route.total_duration_seconds, 1000)
        self.assertIn("Vadodara Railway Station", route.origin.display_name)
        self.assertIn("Parul University", route.destination.display_name)

    def test_plan_route_with_current_location_origin(self) -> None:
        home = Location(display_name="User Home", latitude=22.3106, longitude=73.1812)
        self.service.set_current_location(home)

        # Without permission, raises LocationPermissionRequiredError
        with self.assertRaises(LocationPermissionRequiredError):
            self.service.plan_route(
                origin="current location",
                destination="Parul University",
            )

        # With permission grant, succeeds
        self.service.location_gate.grant_location_access()
        route = self.service.plan_route(
            origin="current location",
            destination="Parul University",
        )
        self.assertEqual(route.origin.display_name, "User Home")
        self.assertIn("Parul University", route.destination.display_name)

    def test_no_silent_fallback_for_offline_provider(self) -> None:
        offline_service = NavigationService(provider_type="offline")
        with self.assertRaises(RoutingNotAvailableError) as ctx:
            offline_service.plan_route(
                origin=Location(display_name="A", latitude=22.0, longitude=73.0),
                destination=Location(display_name="B", latitude=22.1, longitude=73.1),
            )
        self.assertIn("Offline routing engine or map dataset is not installed", str(ctx.exception))

    def test_get_distance(self) -> None:
        dist_m, dur_s = self.service.get_distance(
            origin="Vadodara Railway Station",
            destination="Parul University",
            travel_mode=TravelMode.DRIVING,
        )
        self.assertGreater(dist_m, 15000.0)
        self.assertGreater(dur_s, 1000.0)


if __name__ == "__main__":
    unittest.main()
