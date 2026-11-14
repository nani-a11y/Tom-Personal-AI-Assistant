"""Navigation service orchestrating location resolution, providers, and route planning.

Enforces:
- Explicit provider selection ('mock' or 'offline') with no silent fallbacks.
- Location privacy and permission gates before reading current location.
- Strict input validation on coordinates, destinations, and travel modes.
- Transparent reporting of simulated vs real routing outcomes.
- Non-root UID execution guard.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from openjarvis.automation.permissions import HumanInteractiveToken, PermissionManager
from openjarvis.navigation.mock_provider import MockNavigationProvider
from openjarvis.navigation.models import (
    Destination,
    DestinationNotFoundError,
    InvalidLocationError,
    InvalidRouteRequestError,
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
from openjarvis.navigation.permissions import LocationAuthorizationGate, redact_coordinates
from openjarvis.navigation.provider import BaseNavigationProvider
from openjarvis.security.root_check import ensure_non_root

logger = logging.getLogger(__name__)


class NavigationService:
    """Central service managing navigation providers, destination lookup, and routing."""

    def __init__(
        self,
        provider: Optional[BaseNavigationProvider] = None,
        *,
        provider_type: Optional[str] = None,
        location_gate: Optional[LocationAuthorizationGate] = None,
        permission_manager: Optional[PermissionManager] = None,
        routing_engine_url: Optional[str] = None,
        map_dataset_path: Optional[str] = None,
        default_location_permitted: bool = False,
    ) -> None:
        ensure_non_root("NavigationService")

        self.location_gate = location_gate or LocationAuthorizationGate(
            permission_manager=permission_manager,
            default_location_permitted=default_location_permitted,
        )

        self._providers: Dict[str, BaseNavigationProvider] = {}
        self._current_location: Optional[Location] = None

        if provider is not None:
            self.register_provider(provider)
            self._primary_provider_id = provider.provider_id
        else:
            sel_type = (
                provider_type
                or os.environ.get("OPENJARVIS_NAVIGATION_PROVIDER")
                or "mock"
            ).strip().lower()

            if sel_type == "mock":
                mock_prov = MockNavigationProvider()
                self.register_provider(mock_prov)
                self._primary_provider_id = mock_prov.provider_id
            elif sel_type in ("offline", "local", "osrm", "valhalla"):
                offline_prov = OfflineNavigationProvider(
                    routing_engine_url=routing_engine_url,
                    map_dataset_path=map_dataset_path,
                )
                self.register_provider(offline_prov)
                self._primary_provider_id = offline_prov.provider_id
            else:
                raise NavigationError(
                    f"Unsupported navigation provider type '{sel_type}'. "
                    "Supported providers are: 'mock', 'offline'."
                )

    def register_provider(self, provider: BaseNavigationProvider) -> None:
        """Register a navigation provider with the service."""
        ensure_non_root("NavigationService")
        self._providers[provider.provider_id] = provider
        logger.debug(
            "Registered navigation provider '%s' (is_mock=%s)",
            provider.provider_id,
            provider.is_mock,
        )

    @property
    def primary_provider(self) -> BaseNavigationProvider:
        """Return the active navigation provider."""
        return self._providers[self._primary_provider_id]

    @property
    def is_mock(self) -> bool:
        """Whether the active provider is a simulated mock provider."""
        return self.primary_provider.is_mock

    @property
    def supported_travel_modes(self) -> Set[TravelMode]:
        """Travel modes advertised and supported by the active provider."""
        return self.primary_provider.supported_travel_modes

    # ---------------------------------------------------------------------------
    # Current Location Management (Privacy & Authorization)
    # ---------------------------------------------------------------------------

    def set_current_location(self, location: Location) -> None:
        """Set the current user location context."""
        ensure_non_root("NavigationService")
        if not isinstance(location, Location):
            raise InvalidLocationError(f"Current location must be a Location, got: {type(location)}")
        self._current_location = location
        logger.debug(
            "Current location updated to %s",
            redact_coordinates(location.latitude, location.longitude),
        )

    def clear_current_location(self) -> None:
        """Clear current location context to avoid persisting location history."""
        self._current_location = None

    def has_current_location(self) -> bool:
        """Whether current location context has been set."""
        return self._current_location is not None

    def get_current_location(
        self,
        auth_token: Optional[HumanInteractiveToken] = None,
        session_id: str = "current_session",
    ) -> Location:
        """Retrieve current user location, enforcing explicit permission check.

        Raises:
            LocationPermissionRequiredError: If permission has not been explicitly granted.
            DestinationNotFoundError: If location permission is granted but location is not set.
        """
        ensure_non_root("NavigationService")

        # 1. Privacy gate enforcement
        self.location_gate.require_location_authorization(
            token=auth_token, session_id=session_id
        )

        # 2. Presence check
        if self._current_location is None:
            raise DestinationNotFoundError(
                "Current location is not set. Please provide an origin location or set current location."
            )

        return self._current_location

    # ---------------------------------------------------------------------------
    # Destination & Geocoding Resolution
    # ---------------------------------------------------------------------------

    def resolve_destination(self, query: str) -> Destination:
        """Resolve a natural language query or place name to a typed Destination.

        Raises:
            DestinationNotFoundError: If query cannot be resolved.
        """
        ensure_non_root("NavigationService")
        if not query or not str(query).strip():
            raise DestinationNotFoundError("Destination query cannot be empty.")

        if not self.primary_provider.is_available:
            if not self.primary_provider.is_mock:
                raise RoutingNotAvailableError(
                    f"Selected provider '{self.primary_provider.provider_id}' is unavailable. "
                    "Offline routing engine or map dataset is not installed."
                )
            raise ProviderUnavailableError(
                f"Selected navigation provider '{self.primary_provider.provider_id}' is currently unavailable."
            )

        dest = self.primary_provider.resolve_destination(query)
        if dest is None:
            raise DestinationNotFoundError(f"Could not resolve destination '{query}'.")

        return dest

    # ---------------------------------------------------------------------------
    # Route Calculation
    # ---------------------------------------------------------------------------

    def calculate_route(self, request: RouteRequest) -> RouteResult:
        """Calculate a route using the active navigation provider.

        Raises:
            InvalidRouteRequestError: If request parameters are invalid.
            UnsupportedTravelModeError: If travel mode is not supported by provider.
            ProviderUnavailableError: If provider is offline.
            RoutingNotAvailableError: If offline routing engine/dataset is absent.
        """
        ensure_non_root("NavigationService")

        provider = self.primary_provider
        if not provider.is_available:
            if not provider.is_mock:
                raise RoutingNotAvailableError(
                    f"Selected provider '{provider.provider_id}' is unavailable. "
                    "Offline routing engine or map dataset is not installed."
                )
            raise ProviderUnavailableError(
                f"Selected navigation provider '{provider.provider_id}' is currently unavailable."
            )

        if request.travel_mode not in provider.supported_travel_modes:
            raise UnsupportedTravelModeError(
                f"Travel mode '{request.travel_mode.value}' is not supported by provider '{provider.provider_id}'. "
                f"Supported modes are: {[m.value for m in provider.supported_travel_modes]}."
            )

        return provider.calculate_route(request)

    def plan_route(
        self,
        origin: Union[str, Location],
        destination: Union[str, Location],
        travel_mode: TravelMode = TravelMode.DRIVING,
        *,
        auth_token: Optional[HumanInteractiveToken] = None,
        avoid_tolls: bool = False,
        avoid_highways: bool = False,
    ) -> RouteResult:
        """Plan a route between origin and destination from names or Locations."""
        ensure_non_root("NavigationService")

        # 1. Resolve origin
        resolved_origin: Location
        if isinstance(origin, Location):
            resolved_origin = origin
        elif isinstance(origin, str):
            origin_clean = origin.strip().lower()
            if origin_clean in ("current", "current location", "my location", "here", "current_location"):
                resolved_origin = self.get_current_location(auth_token=auth_token)
            else:
                resolved_origin = self.resolve_destination(origin).location
        else:
            raise InvalidRouteRequestError(f"Invalid origin type: {type(origin)}")

        # 2. Resolve destination
        resolved_dest: Location
        if isinstance(destination, Location):
            resolved_dest = destination
        elif isinstance(destination, str):
            resolved_dest = self.resolve_destination(destination).location
        else:
            raise InvalidRouteRequestError(f"Invalid destination type: {type(destination)}")

        req = RouteRequest(
            origin=resolved_origin,
            destination=resolved_dest,
            travel_mode=travel_mode,
            avoid_tolls=avoid_tolls,
            avoid_highways=avoid_highways,
        )

        return self.calculate_route(req)

    def get_distance(
        self,
        origin: Union[str, Location],
        destination: Union[str, Location],
        travel_mode: TravelMode = TravelMode.DRIVING,
        *,
        auth_token: Optional[HumanInteractiveToken] = None,
    ) -> Tuple[float, float]:
        """Compute distance (meters) and duration (seconds) between two points."""
        result = self.plan_route(
            origin=origin,
            destination=destination,
            travel_mode=travel_mode,
            auth_token=auth_token,
        )
        return (result.total_distance_meters, result.total_duration_seconds)


__all__ = ["NavigationService"]
