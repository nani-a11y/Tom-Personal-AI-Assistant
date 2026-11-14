"""Deterministic mock navigation provider for testing and development.

Calculates simulated routes with explicit non-fabrication disclosure:
always flags results with is_simulated=True and is_mock=True.
Never presents simulated routes as real live navigation.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Set

from openjarvis.navigation.models import (
    Destination,
    DestinationNotFoundError,
    InvalidRouteRequestError,
    Location,
    NavigationError,
    NavigationStatus,
    ProviderUnavailableError,
    RouteRequest,
    RouteResult,
    RouteSegment,
    TravelMode,
    UnsupportedTravelModeError,
)
from openjarvis.navigation.provider import BaseNavigationProvider
from openjarvis.security.root_check import ensure_non_root


def _haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance between two points on Earth in meters."""
    radius_earth_m = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return radius_earth_m * c


class MockNavigationProvider(BaseNavigationProvider):
    """Deterministic in-memory mock navigation provider.

    Explicitly identifies all computed routes as simulated test routes.
    """

    def __init__(
        self,
        *,
        simulate_unavailable: bool = False,
        simulate_error: bool = False,
    ) -> None:
        ensure_non_root("MockNavigationProvider")
        self._simulate_unavailable = bool(simulate_unavailable)
        self._simulate_error = bool(simulate_error)

        # Preloaded geographic database for tests (Vadodara region)
        self._destinations: Dict[str, Destination] = {}
        self._load_default_mock_destinations()

    @property
    def provider_id(self) -> str:
        return "mock"

    @property
    def provider_name(self) -> str:
        return "Deterministic Mock Navigation Provider"

    @property
    def is_available(self) -> bool:
        return not self._simulate_unavailable

    @property
    def is_mock(self) -> bool:
        return True

    @property
    def supported_travel_modes(self) -> Set[TravelMode]:
        return {
            TravelMode.DRIVING,
            TravelMode.WALKING,
            TravelMode.CYCLING,
            TravelMode.PUBLIC_TRANSPORT,
        }

    def health_check(self) -> bool:
        return not self._simulate_unavailable

    def _load_default_mock_destinations(self) -> None:
        """Seed known destinations for automated route tests."""
        seeds = [
            Destination(
                name="Vadodara Railway Station",
                location=Location(
                    display_name="Vadodara Railway Station, Station Road",
                    latitude=22.3106,
                    longitude=73.1812,
                    address="Station Road, Alkapuri, Vadodara, Gujarat 390002",
                    source="mock",
                    accuracy_meters=5.0,
                ),
                category="transit_station",
            ),
            Destination(
                name="Parul University",
                location=Location(
                    display_name="Parul University, Limda",
                    latitude=22.2887,
                    longitude=73.3634,
                    address="P.O. Limda, Waghodia, Vadodara, Gujarat 391760",
                    source="mock",
                    accuracy_meters=5.0,
                ),
                category="university",
            ),
            Destination(
                name="Vadodara Airport",
                location=Location(
                    display_name="Vadodara Airport (Civil Aerodrome), Harni",
                    latitude=22.3325,
                    longitude=73.2263,
                    address="Harni Road, Harni, Vadodara, Gujarat 390022",
                    source="mock",
                    accuracy_meters=5.0,
                ),
                category="airport",
            ),
            Destination(
                name="Sayaji Garden",
                location=Location(
                    display_name="Sayaji Baug (Kamati Baug)",
                    latitude=22.3129,
                    longitude=73.1904,
                    address="Dak Bungalow, Sayajiganj, Vadodara, Gujarat 390005",
                    source="mock",
                    accuracy_meters=5.0,
                ),
                category="park",
            ),
            Destination(
                name="Lakshmi Vilas Palace",
                location=Location(
                    display_name="Lakshmi Vilas Palace, Gate 2",
                    latitude=22.2936,
                    longitude=73.1908,
                    address="J.N.Marg, Rajmahal Road, Vadodara, Gujarat 390001",
                    source="mock",
                    accuracy_meters=5.0,
                ),
                category="heritage",
            ),
        ]
        for dest in seeds:
            self._destinations[dest.name.lower()] = dest

    def register_destination(self, destination: Destination) -> None:
        """Register an additional destination into the mock database."""
        self._destinations[destination.name.lower()] = destination

    def resolve_destination(self, query: str) -> Optional[Destination]:
        """Resolve query to a known mock destination using fuzzy keyword search or coordinates."""
        if not query or not query.strip():
            return None

        q_clean = query.strip().lower()

        # Check for coordinate string: e.g. "22.3129, 73.1904"
        coord_parts = q_clean.split(",")
        if len(coord_parts) == 2:
            try:
                lat = float(coord_parts[0].strip())
                lon = float(coord_parts[1].strip())
                if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
                    loc = Location(
                        display_name=f"Point ({lat:.5f}, {lon:.5f})",
                        latitude=lat,
                        longitude=lon,
                        source="mock",
                    )
                    return Destination(name=loc.display_name, location=loc, category="coordinate")
            except ValueError:
                pass

        # 1. Exact or substring key match
        for key, dest in self._destinations.items():
            if q_clean == key or q_clean in key or key in q_clean:
                return dest

        # 2. Keyword / token overlap match
        q_tokens = set(q_clean.replace(",", " ").replace(".", " ").split())
        best_dest: Optional[Destination] = None
        best_overlap = 0

        for key, dest in self._destinations.items():
            key_tokens = set(key.split()) | set(dest.location.display_name.lower().split())
            overlap = len(q_tokens & key_tokens)
            if overlap > best_overlap:
                best_overlap = overlap
                best_dest = dest

        if best_overlap >= 1:
            return best_dest

        return None

    def calculate_route(self, request: RouteRequest) -> RouteResult:
        """Calculate a simulated mock route using deterministic haversine distance."""
        ensure_non_root("MockNavigationProvider")

        if self._simulate_unavailable:
            raise ProviderUnavailableError("Mock navigation provider is currently simulated offline.")

        if self._simulate_error:
            raise NavigationError("Simulated internal mock provider error.")

        if request.travel_mode not in self.supported_travel_modes:
            raise UnsupportedTravelModeError(
                f"Travel mode '{request.travel_mode.value}' is not supported by mock provider."
            )

        origin = request.origin
        dest = request.destination

        # Reject identical origin and destination
        straight_line_dist = _haversine_distance(
            origin.latitude, origin.longitude, dest.latitude, dest.longitude
        )

        # Winding factor & speed by travel mode
        # Winding factor simulates realistic road network distance over straight-line distance
        mode_configs = {
            TravelMode.DRIVING: {"winding": 1.30, "speed_mps": 11.11},  # ~40 km/h
            TravelMode.CYCLING: {"winding": 1.20, "speed_mps": 4.17},   # ~15 km/h
            TravelMode.WALKING: {"winding": 1.15, "speed_mps": 1.33},   # ~4.8 km/h
            TravelMode.PUBLIC_TRANSPORT: {"winding": 1.40, "speed_mps": 6.94},  # ~25 km/h
        }
        cfg = mode_configs[request.travel_mode]
        route_dist_meters = round(straight_line_dist * cfg["winding"], 1)

        # If origin equals destination, minimum distance 0
        if straight_line_dist < 10.0:
            route_dist_meters = 0.0
            route_duration_seconds = 0.0
            segments = [
                RouteSegment(
                    start_location=origin,
                    end_location=dest,
                    distance_meters=0.0,
                    duration_seconds=0.0,
                    instruction=f"You are already at {dest.display_name}.",
                    travel_mode=request.travel_mode,
                )
            ]
        else:
            route_duration_seconds = round(route_dist_meters / cfg["speed_mps"], 1)

            # Generate 3 realistic segments
            seg1_dist = round(route_dist_meters * 0.25, 1)
            seg2_dist = round(route_dist_meters * 0.55, 1)
            seg3_dist = round(route_dist_meters - seg1_dist - seg2_dist, 1)

            seg1_dur = round(route_duration_seconds * 0.25, 1)
            seg2_dur = round(route_duration_seconds * 0.55, 1)
            seg3_dur = round(route_duration_seconds - seg1_dur - seg2_dur, 1)

            segments = [
                RouteSegment(
                    start_location=origin,
                    end_location=Location(
                        display_name="Main Arterial Junction",
                        latitude=(origin.latitude * 0.75 + dest.latitude * 0.25),
                        longitude=(origin.longitude * 0.75 + dest.longitude * 0.25),
                        source="mock",
                    ),
                    distance_meters=seg1_dist,
                    duration_seconds=seg1_dur,
                    instruction=f"Depart {origin.display_name} toward Main Arterial Road.",
                    travel_mode=request.travel_mode,
                ),
                RouteSegment(
                    start_location=Location(
                        display_name="Main Arterial Junction",
                        latitude=(origin.latitude * 0.75 + dest.latitude * 0.25),
                        longitude=(origin.longitude * 0.75 + dest.longitude * 0.25),
                        source="mock",
                    ),
                    end_location=Location(
                        display_name="Destination Approach",
                        latitude=(origin.latitude * 0.25 + dest.latitude * 0.75),
                        longitude=(origin.longitude * 0.25 + dest.longitude * 0.75),
                        source="mock",
                    ),
                    distance_meters=seg2_dist,
                    duration_seconds=seg2_dur,
                    instruction=f"Continue along Primary Corridor toward {dest.display_name}.",
                    travel_mode=request.travel_mode,
                ),
                RouteSegment(
                    start_location=Location(
                        display_name="Destination Approach",
                        latitude=(origin.latitude * 0.25 + dest.latitude * 0.75),
                        longitude=(origin.longitude * 0.25 + dest.longitude * 0.75),
                        source="mock",
                    ),
                    end_location=dest,
                    distance_meters=seg3_dist,
                    duration_seconds=seg3_dur,
                    instruction=f"Turn toward entry and arrive at {dest.display_name}.",
                    travel_mode=request.travel_mode,
                ),
            ]

        summary = (
            f"[SIMULATED MOCK ROUTE] Direct simulated navigation from {origin.display_name} "
            f"to {dest.display_name} via {request.travel_mode.value}."
        )

        return RouteResult(
            origin=origin,
            destination=dest,
            travel_mode=request.travel_mode,
            segments=segments,
            total_distance_meters=route_dist_meters,
            total_duration_seconds=route_duration_seconds,
            provider_id=self.provider_id,
            status=NavigationStatus.AVAILABLE,
            is_simulated=True,  # Crucial non-fabrication guarantee
            summary=summary,
        )


__all__ = ["MockNavigationProvider"]
