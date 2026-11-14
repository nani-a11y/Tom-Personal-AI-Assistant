"""Base provider interface for Tom's personal navigation subsystem.

Defines the contract for destination resolution, travel mode reporting,
route calculation, and provider availability checks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Set

from openjarvis.navigation.models import (
    Destination,
    RouteRequest,
    RouteResult,
    TravelMode,
)


class BaseNavigationProvider(ABC):
    """Abstract base provider for navigation and routing engines."""

    @property
    @abstractmethod
    def provider_id(self) -> str:
        """Unique identifier for this provider (e.g. 'mock', 'offline')."""
        ...

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable display name for this provider."""
        ...

    @property
    @abstractmethod
    def is_available(self) -> bool:
        """Whether this provider is currently available and ready for routing."""
        ...

    @property
    @abstractmethod
    def is_mock(self) -> bool:
        """Whether this provider produces simulated/mock data."""
        ...

    @property
    @abstractmethod
    def supported_travel_modes(self) -> Set[TravelMode]:
        """Set of TravelModes supported by this provider."""
        ...

    @abstractmethod
    def health_check(self) -> bool:
        """Verify provider availability and operational readiness."""
        ...

    @abstractmethod
    def resolve_destination(self, query: str) -> Optional[Destination]:
        """Resolve a natural-language query to a known Destination."""
        ...

    @abstractmethod
    def calculate_route(self, request: RouteRequest) -> RouteResult:
        """Calculate a route between origin and destination for the specified travel mode.

        Raises:
            InvalidRouteRequestError: If origin, destination, or mode is invalid.
            UnsupportedTravelModeError: If requested mode is not supported.
            ProviderUnavailableError: If provider backend is unreachable.
            RoutingNotAvailableError: If underlying routing engine or dataset is missing.
        """
        ...


__all__ = ["BaseNavigationProvider"]
