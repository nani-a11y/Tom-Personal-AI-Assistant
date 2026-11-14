"""Unit tests for MockNavigationProvider and OfflineNavigationProvider."""

from __future__ import annotations

import tempfile
import unittest

from openjarvis.navigation.mock_provider import MockNavigationProvider
from openjarvis.navigation.models import (
    Destination,
    DestinationNotFoundError,
    Location,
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


class TestMockNavigationProvider(unittest.TestCase):
    """Tests for deterministic MockNavigationProvider."""

    def setUp(self) -> None:
        self.provider = MockNavigationProvider()

    def test_provider_metadata(self) -> None:
        self.assertEqual(self.provider.provider_id, "mock")
        self.assertTrue(self.provider.is_mock)
        self.assertTrue(self.provider.is_available)
        self.assertTrue(self.provider.health_check())
        self.assertIn(TravelMode.DRIVING, self.provider.supported_travel_modes)
        self.assertIn(TravelMode.WALKING, self.provider.supported_travel_modes)
        self.assertIn(TravelMode.CYCLING, self.provider.supported_travel_modes)
        self.assertIn(TravelMode.PUBLIC_TRANSPORT, self.provider.supported_travel_modes)

    def test_resolve_known_destination(self) -> None:
        dest = self.provider.resolve_destination("Vadodara Railway Station")
        self.assertIsNotNone(dest)
        assert dest is not None
        self.assertEqual(dest.name, "Vadodara Railway Station")
        self.assertAlmostEqual(dest.location.latitude, 22.3106, places=3)
        self.assertAlmostEqual(dest.location.longitude, 73.1812, places=3)

    def test_resolve_parul_university(self) -> None:
        dest = self.provider.resolve_destination("Parul University")
        self.assertIsNotNone(dest)
        assert dest is not None
        self.assertEqual(dest.name, "Parul University")
        self.assertAlmostEqual(dest.location.latitude, 22.2887, places=3)

    def test_resolve_coordinate_string(self) -> None:
        dest = self.provider.resolve_destination("22.3129, 73.1904")
        self.assertIsNotNone(dest)
        assert dest is not None
        self.assertAlmostEqual(dest.location.latitude, 22.3129, places=4)
        self.assertAlmostEqual(dest.location.longitude, 73.1904, places=4)

    def test_resolve_unknown_destination_returns_none(self) -> None:
        dest = self.provider.resolve_destination("Nonexistent Fantasy City Under The Sea 12345")
        self.assertIsNone(dest)

    def test_calculate_route_driving(self) -> None:
        orig = Location(display_name="Station", latitude=22.3106, longitude=73.1812)
        dest = Location(display_name="Campus", latitude=22.2887, longitude=73.3634)
        req = RouteRequest(origin=orig, destination=dest, travel_mode=TravelMode.DRIVING)

        res = self.provider.calculate_route(req)
        self.assertIsInstance(res, RouteResult)
        self.assertTrue(res.is_simulated)
        self.assertEqual(res.provider_id, "mock")
        self.assertEqual(res.status, NavigationStatus.AVAILABLE)
        self.assertGreater(res.total_distance_meters, 15000.0)  # ~19-25 km
        self.assertGreater(res.total_duration_seconds, 1000.0)
        self.assertGreaterEqual(len(res.segments), 1)

    def test_travel_mode_duration_scaling(self) -> None:
        orig = Location(display_name="Station", latitude=22.3106, longitude=73.1812)
        dest = Location(display_name="Garden", latitude=22.3129, longitude=73.1904)

        walk_res = self.provider.calculate_route(
            RouteRequest(origin=orig, destination=dest, travel_mode=TravelMode.WALKING)
        )
        cycle_res = self.provider.calculate_route(
            RouteRequest(origin=orig, destination=dest, travel_mode=TravelMode.CYCLING)
        )
        drive_res = self.provider.calculate_route(
            RouteRequest(origin=orig, destination=dest, travel_mode=TravelMode.DRIVING)
        )

        # Walking must take longer than cycling, which takes longer than driving
        self.assertGreater(walk_res.total_duration_seconds, cycle_res.total_duration_seconds)
        self.assertGreater(cycle_res.total_duration_seconds, drive_res.total_duration_seconds)

    def test_simulate_unavailable(self) -> None:
        prov = MockNavigationProvider(simulate_unavailable=True)
        self.assertFalse(prov.is_available)
        self.assertFalse(prov.health_check())

        orig = Location(display_name="A", latitude=22.0, longitude=73.0)
        dest = Location(display_name="B", latitude=22.1, longitude=73.1)
        req = RouteRequest(origin=orig, destination=dest)

        with self.assertRaises(ProviderUnavailableError):
            prov.calculate_route(req)

    def test_simulate_error(self) -> None:
        prov = MockNavigationProvider(simulate_error=True)
        orig = Location(display_name="A", latitude=22.0, longitude=73.0)
        dest = Location(display_name="B", latitude=22.1, longitude=73.1)
        req = RouteRequest(origin=orig, destination=dest)

        with self.assertRaises(NavigationError):
            prov.calculate_route(req)


class TestOfflineNavigationProvider(unittest.TestCase):
    """Tests for local OfflineNavigationProvider and fail-closed verification."""

    def test_provider_metadata(self) -> None:
        provider = OfflineNavigationProvider()
        self.assertEqual(provider.provider_id, "offline")
        self.assertFalse(provider.is_mock)
        # In current environment, no local routing engine or dataset exists
        self.assertFalse(provider.is_available)
        self.assertFalse(provider.health_check())
        self.assertIn(TravelMode.DRIVING, provider.supported_travel_modes)
        self.assertIn(TravelMode.WALKING, provider.supported_travel_modes)
        self.assertIn(TravelMode.CYCLING, provider.supported_travel_modes)

    def test_resolve_destination_when_unavailable_returns_none(self) -> None:
        provider = OfflineNavigationProvider()
        self.assertIsNone(provider.resolve_destination("Vadodara"))

    def test_calculate_route_fails_closed_when_engine_absent(self) -> None:
        provider = OfflineNavigationProvider()
        orig = Location(display_name="Station", latitude=22.3106, longitude=73.1812)
        dest = Location(display_name="Campus", latitude=22.2887, longitude=73.3634)
        req = RouteRequest(origin=orig, destination=dest)

        with self.assertRaises(RoutingNotAvailableError) as ctx:
            provider.calculate_route(req)
        self.assertIn("Local offline routing engine or map dataset is not installed", str(ctx.exception))

    def test_health_check_with_dataset_path(self) -> None:
        with tempfile.NamedTemporaryFile() as tmp:
            provider = OfflineNavigationProvider(map_dataset_path=tmp.name)
            self.assertTrue(provider.health_check())
            self.assertTrue(provider.is_available)

    def test_health_check_with_missing_dataset_path(self) -> None:
        provider = OfflineNavigationProvider(map_dataset_path="/tmp/nonexistent_map_data_12345.osm.pbf")
        self.assertFalse(provider.health_check())
        self.assertFalse(provider.is_available)


if __name__ == "__main__":
    unittest.main()
