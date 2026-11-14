"""Unit tests for Personal Navigation data models, exceptions, and validation rules."""

from __future__ import annotations

import unittest

from openjarvis.navigation.models import (
    Destination,
    DestinationNotFoundError,
    InvalidLocationError,
    InvalidRouteRequestError,
    Location,
    LocationPermissionDeniedError,
    LocationPermissionRequiredError,
    NavigationError,
    NavigationStatus,
    ProviderUnavailableError,
    RouteRequest,
    RouteResult,
    RouteSegment,
    RoutingNotAvailableError,
    TravelMode,
    UnsupportedTravelModeError,
)


class TestLocationModel(unittest.TestCase):
    """Tests for Location data model validation and serialization."""

    def test_valid_location(self) -> None:
        loc = Location(
            display_name="Vadodara Railway Station",
            latitude=22.3106,
            longitude=73.1812,
            address="Sayajiganj, Vadodara, Gujarat",
            accuracy_meters=5.0,
        )
        self.assertEqual(loc.latitude, 22.3106)
        self.assertEqual(loc.longitude, 73.1812)
        self.assertEqual(loc.display_name, "Vadodara Railway Station")

    def test_empty_display_name_rejected(self) -> None:
        with self.assertRaises(InvalidLocationError) as ctx:
            Location(display_name="   ", latitude=22.3106, longitude=73.1812)
        self.assertIn("display_name must be a non-empty string", str(ctx.exception))

    def test_latitude_out_of_bounds_high(self) -> None:
        with self.assertRaises(InvalidLocationError) as ctx:
            Location(display_name="Test", latitude=91.0, longitude=73.1812)
        self.assertIn("Latitude must be between -90.0 and 90.0", str(ctx.exception))

    def test_latitude_out_of_bounds_low(self) -> None:
        with self.assertRaises(InvalidLocationError) as ctx:
            Location(display_name="Test", latitude=-90.001, longitude=73.1812)
        self.assertIn("Latitude must be between -90.0 and 90.0", str(ctx.exception))

    def test_longitude_out_of_bounds_high(self) -> None:
        with self.assertRaises(InvalidLocationError) as ctx:
            Location(display_name="Test", latitude=22.3106, longitude=180.5)
        self.assertIn("Longitude must be between -180.0 and 180.0", str(ctx.exception))

    def test_longitude_out_of_bounds_low(self) -> None:
        with self.assertRaises(InvalidLocationError) as ctx:
            Location(display_name="Test", latitude=22.3106, longitude=-181.0)
        self.assertIn("Longitude must be between -180.0 and 180.0", str(ctx.exception))

    def test_nan_coordinate_rejected(self) -> None:
        with self.assertRaises(InvalidLocationError) as ctx:
            Location(display_name="Test", latitude=float("nan"), longitude=73.1812)
        self.assertIn("cannot be NaN or Infinite", str(ctx.exception))

    def test_inf_coordinate_rejected(self) -> None:
        with self.assertRaises(InvalidLocationError) as ctx:
            Location(display_name="Test", latitude=22.3106, longitude=float("inf"))
        self.assertIn("cannot be NaN or Infinite", str(ctx.exception))

    def test_negative_accuracy_rejected(self) -> None:
        with self.assertRaises(InvalidLocationError) as ctx:
            Location(display_name="Test", latitude=22.3106, longitude=73.1812, accuracy_meters=-1.0)
        self.assertIn("accuracy_meters must be a non-negative number", str(ctx.exception))

    def test_to_dict_and_privacy_redaction(self) -> None:
        loc = Location(
            display_name="Parul University",
            latitude=22.2887,
            longitude=73.3634,
            address="Limda, Waghodia, Vadodara",
        )
        full_dict = loc.to_dict(redact_precise_coordinates=False)
        self.assertEqual(full_dict["latitude"], 22.2887)
        self.assertEqual(full_dict["longitude"], 73.3634)
        self.assertEqual(full_dict["display_name"], "Parul University")

        redacted_dict = loc.to_dict(redact_precise_coordinates=True)
        self.assertEqual(redacted_dict["latitude"], 22.3)
        self.assertEqual(redacted_dict["longitude"], 73.4)


class TestDestinationModel(unittest.TestCase):
    """Tests for Destination data model."""

    def test_valid_destination(self) -> None:
        loc = Location(display_name="Vadodara Station", latitude=22.3106, longitude=73.1812)
        dest = Destination(
            name="Vadodara Station",
            location=loc,
            category="transit_station",
        )
        self.assertEqual(dest.name, "Vadodara Station")
        self.assertEqual(dest.location.latitude, 22.3106)
        d = dest.to_dict()
        self.assertEqual(d["name"], "Vadodara Station")
        self.assertEqual(d["category"], "transit_station")

    def test_empty_destination_name_rejected(self) -> None:
        loc = Location(display_name="Station", latitude=22.3106, longitude=73.1812)
        with self.assertRaises(InvalidLocationError) as ctx:
            Destination(name="   ", location=loc)
        self.assertIn("Destination name must be a non-empty string", str(ctx.exception))


class TestRouteRequestModel(unittest.TestCase):
    """Tests for RouteRequest construction and validation."""

    def test_valid_route_request(self) -> None:
        orig = Location(display_name="Station", latitude=22.3106, longitude=73.1812)
        dest = Location(display_name="Campus", latitude=22.2887, longitude=73.3634)
        req = RouteRequest(
            origin=orig,
            destination=dest,
            travel_mode=TravelMode.DRIVING,
        )
        self.assertEqual(req.travel_mode, TravelMode.DRIVING)
        self.assertEqual(req.origin.latitude, 22.3106)
        self.assertEqual(req.destination.latitude, 22.2887)

    def test_missing_origin_raises(self) -> None:
        dest = Location(display_name="Campus", latitude=22.2887, longitude=73.3634)
        with self.assertRaises(InvalidRouteRequestError) as ctx:
            RouteRequest(origin=None, destination=dest)  # type: ignore
        self.assertIn("Origin must be a Location", str(ctx.exception))

    def test_missing_destination_raises(self) -> None:
        orig = Location(display_name="Station", latitude=22.3106, longitude=73.1812)
        with self.assertRaises(InvalidRouteRequestError) as ctx:
            RouteRequest(origin=orig, destination=None)  # type: ignore
        self.assertIn("Destination must be a Location", str(ctx.exception))


class TestRouteSegmentAndResult(unittest.TestCase):
    """Tests for RouteSegment and RouteResult calculation helpers."""

    def setUp(self) -> None:
        self.loc_a = Location(display_name="Point A", latitude=22.3106, longitude=73.1812)
        self.loc_b = Location(display_name="Point B", latitude=22.2887, longitude=73.3634)

    def test_route_segment_valid(self) -> None:
        seg = RouteSegment(
            start_location=self.loc_a,
            end_location=self.loc_b,
            distance_meters=500.0,
            duration_seconds=60.0,
            instruction="Head east on Station Road",
            travel_mode=TravelMode.DRIVING,
        )
        self.assertEqual(seg.distance_meters, 500.0)
        self.assertEqual(seg.duration_seconds, 60.0)
        self.assertEqual(seg.instruction, "Head east on Station Road")

    def test_route_segment_negative_distance_rejected(self) -> None:
        with self.assertRaises(InvalidRouteRequestError) as ctx:
            RouteSegment(
                start_location=self.loc_a,
                end_location=self.loc_b,
                distance_meters=-10.0,
                duration_seconds=30.0,
                instruction="Invalid distance",
                travel_mode=TravelMode.DRIVING,
            )
        self.assertIn("Segment distance_meters cannot be negative", str(ctx.exception))

    def test_route_segment_negative_duration_rejected(self) -> None:
        with self.assertRaises(InvalidRouteRequestError) as ctx:
            RouteSegment(
                start_location=self.loc_a,
                end_location=self.loc_b,
                distance_meters=100.0,
                duration_seconds=-5.0,
                instruction="Invalid duration",
                travel_mode=TravelMode.DRIVING,
            )
        self.assertIn("Segment duration_seconds cannot be negative", str(ctx.exception))

    def test_route_result_formatted_helpers(self) -> None:
        res = RouteResult(
            origin=self.loc_a,
            destination=self.loc_b,
            travel_mode=TravelMode.DRIVING,
            segments=[],
            total_distance_meters=19400.0,
            total_duration_seconds=2100.0,  # 35 mins
            provider_id="mock_test",
            status=NavigationStatus.AVAILABLE,
            is_simulated=True,
        )
        self.assertEqual(res.formatted_distance, "19.4 km")
        self.assertEqual(res.formatted_duration, "35 mins")
        self.assertTrue(res.is_simulated)
        self.assertEqual(res.distance_km, 19.4)
        self.assertEqual(res.duration_minutes, 35.0)

    def test_route_result_short_distance_meters(self) -> None:
        res = RouteResult(
            origin=self.loc_a,
            destination=self.loc_b,
            travel_mode=TravelMode.WALKING,
            segments=[],
            total_distance_meters=350.0,
            total_duration_seconds=240.0,  # 4 mins
            provider_id="mock_test",
            status=NavigationStatus.AVAILABLE,
            is_simulated=True,
        )
        self.assertEqual(res.formatted_distance, "350 m")
        self.assertEqual(res.formatted_duration, "4 mins")

    def test_route_result_hours_duration(self) -> None:
        res = RouteResult(
            origin=self.loc_a,
            destination=self.loc_b,
            travel_mode=TravelMode.DRIVING,
            segments=[],
            total_distance_meters=120000.0,
            total_duration_seconds=5400.0,  # 1 hour 30 mins
            provider_id="mock_test",
            status=NavigationStatus.AVAILABLE,
        )
        self.assertEqual(res.formatted_duration, "1 hr 30 min")


class TestNavigationExceptions(unittest.TestCase):
    """Verify exception hierarchy."""

    def test_all_exceptions_inherit_from_navigation_error(self) -> None:
        errors = [
            InvalidLocationError("test"),
            InvalidRouteRequestError("test"),
            DestinationNotFoundError("test"),
            ProviderUnavailableError("test"),
            RoutingNotAvailableError("test"),
            UnsupportedTravelModeError("test"),
            LocationPermissionRequiredError("test"),
            LocationPermissionDeniedError("test"),
        ]
        for err in errors:
            self.assertIsInstance(err, NavigationError)


if __name__ == "__main__":
    unittest.main()
