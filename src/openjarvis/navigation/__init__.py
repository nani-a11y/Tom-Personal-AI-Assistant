"""Tom Personal Navigation and Offline Route Planning Subsystem (Phase 11 Stage 11.5)."""

from openjarvis.navigation.mock_provider import MockNavigationProvider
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
from openjarvis.navigation.offline_provider import OfflineNavigationProvider
from openjarvis.navigation.permissions import LocationAuthorizationGate, redact_coordinates
from openjarvis.navigation.provider import BaseNavigationProvider
from openjarvis.navigation.service import NavigationService

__all__ = [
    "BaseNavigationProvider",
    "Destination",
    "DestinationNotFoundError",
    "InvalidLocationError",
    "InvalidRouteRequestError",
    "Location",
    "LocationAuthorizationGate",
    "LocationPermissionDeniedError",
    "LocationPermissionRequiredError",
    "MockNavigationProvider",
    "NavigationError",
    "NavigationService",
    "NavigationStatus",
    "OfflineNavigationProvider",
    "ProviderUnavailableError",
    "RouteRequest",
    "RouteResult",
    "RouteSegment",
    "RoutingNotAvailableError",
    "TravelMode",
    "UnsupportedTravelModeError",
    "redact_coordinates",
]
