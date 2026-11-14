"""Offline navigation provider integration point for local map datasets.

Designed to integrate with local-first routing engines (e.g. OSRM, Valhalla,
or embedded routing datasets) without sending location data to third-party clouds.

In Stage 11.5, establishes the verified integration architecture and fails closed
with RoutingNotAvailableError if no local routing engine or dataset is installed.
Never fabricates navigation results.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Set

from openjarvis.navigation.models import (
    Destination,
    DestinationNotFoundError,
    NavigationStatus,
    RouteRequest,
    RouteResult,
    RoutingNotAvailableError,
    TravelMode,
)
from openjarvis.navigation.provider import BaseNavigationProvider
from openjarvis.security.root_check import ensure_non_root

logger = logging.getLogger(__name__)


class OfflineNavigationProvider(BaseNavigationProvider):
    """Local offline routing provider.

    Connects to local routing daemon or offline road network datasets.
    Reports is_mock=False and fails closed if local datasets are absent.
    """

    def __init__(
        self,
        *,
        routing_engine_url: Optional[str] = None,
        map_dataset_path: Optional[str] = None,
    ) -> None:
        ensure_non_root("OfflineNavigationProvider")
        self._routing_engine_url = routing_engine_url or os.environ.get("OPENJARVIS_ROUTING_URL")
        self._map_dataset_path = map_dataset_path or os.environ.get("OPENJARVIS_MAP_DATASET_PATH")

    @property
    def provider_id(self) -> str:
        return "offline"

    @property
    def provider_name(self) -> str:
        return "Local Offline Map & Routing Provider"

    @property
    def is_available(self) -> bool:
        """Reports True only if a real local routing engine or map dataset is verified."""
        return self.health_check()

    @property
    def is_mock(self) -> bool:
        """Reports False: this is designed for genuine offline physical routing."""
        return False

    @property
    def supported_travel_modes(self) -> Set[TravelMode]:
        return {
            TravelMode.DRIVING,
            TravelMode.WALKING,
            TravelMode.CYCLING,
        }

    def health_check(self) -> bool:
        """Check whether local routing daemon is running or map dataset is present."""
        # 1. Check local map dataset file if configured
        if self._map_dataset_path and os.path.exists(self._map_dataset_path):
            return True

        # 2. Check local routing engine endpoint if configured
        if self._routing_engine_url:
            # Placeholder for local health check ping
            return False

        # In Stage 11.5 foundation: no routing engine or map dataset installed
        return False

    def resolve_destination(self, query: str) -> Optional[Destination]:
        """Resolve destination against local offline gazetteer or geocoding index."""
        ensure_non_root("OfflineNavigationProvider")
        if not self.is_available:
            return None
        # Future local offline gazetteer lookup
        return None

    def calculate_route(self, request: RouteRequest) -> RouteResult:
        """Calculate route through local offline routing engine.

        Fails closed: raises RoutingNotAvailableError if no local engine is available.
        """
        ensure_non_root("OfflineNavigationProvider")

        if not self.is_available:
            raise RoutingNotAvailableError(
                "Local offline routing engine or map dataset is not installed. "
                "Real offline navigation is currently unavailable."
            )

        raise RoutingNotAvailableError("Offline route calculation is not yet initialized.")


__all__ = ["OfflineNavigationProvider"]
