"""Data models, enums, and exceptions for Tom's personal navigation subsystem.

Defines typed representations for locations, destinations, route requests,
segments, route results, and navigation errors with strict coordinate bounds
and non-fabrication guarantees.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


class TravelMode(str, enum.Enum):
    """Supported modes of transportation."""

    WALKING = "walking"
    CYCLING = "cycling"
    DRIVING = "driving"
    PUBLIC_TRANSPORT = "public_transport"


class NavigationStatus(str, enum.Enum):
    """Status of route calculation or navigation service."""

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    UNSUPPORTED = "unsupported"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class NavigationError(Exception):
    """Base exception for all navigation and routing operations."""


class InvalidLocationError(NavigationError):
    """Raised when coordinates, names, or location fields are out of bounds or malformed."""


class InvalidRouteRequestError(NavigationError):
    """Raised when a route request is missing required parameters or malformed."""


class DestinationNotFoundError(NavigationError):
    """Raised when a query cannot be resolved to any known destination."""


class ProviderUnavailableError(NavigationError):
    """Raised when the selected navigation provider is offline or unreachable."""


class RoutingNotAvailableError(NavigationError):
    """Raised when real offline routing engine or map dataset is not installed."""


class UnsupportedTravelModeError(NavigationError):
    """Raised when the requested travel mode is not supported by the provider."""


class LocationPermissionRequiredError(NavigationError):
    """Raised when current location access is requested without authorization."""


class LocationPermissionDeniedError(NavigationError):
    """Raised when user or security policy denies location access."""


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Location:
    """Geographic point with coordinate boundaries and accuracy metadata."""

    display_name: str
    latitude: float
    longitude: float
    address: Optional[str] = None
    source: str = "resolved"  # "gps", "resolved", "manual", "mock"
    accuracy_meters: Optional[float] = None

    def __post_init__(self) -> None:
        if not self.display_name or not str(self.display_name).strip():
            raise InvalidLocationError("Location display_name must be a non-empty string.")

        if not isinstance(self.latitude, (int, float)) or isinstance(self.latitude, bool):
            raise InvalidLocationError(f"Latitude must be a float, got: {type(self.latitude)}")

        if not isinstance(self.longitude, (int, float)) or isinstance(self.longitude, bool):
            raise InvalidLocationError(f"Longitude must be a float, got: {type(self.longitude)}")

        if math.isnan(self.latitude) or math.isinf(self.latitude):
            raise InvalidLocationError("Latitude cannot be NaN or Infinite.")

        if math.isnan(self.longitude) or math.isinf(self.longitude):
            raise InvalidLocationError("Longitude cannot be NaN or Infinite.")

        if not (-90.0 <= self.latitude <= 90.0):
            raise InvalidLocationError(
                f"Latitude must be between -90.0 and 90.0 degrees, got: {self.latitude}"
            )

        if not (-180.0 <= self.longitude <= 180.0):
            raise InvalidLocationError(
                f"Longitude must be between -180.0 and 180.0 degrees, got: {self.longitude}"
            )

        if self.accuracy_meters is not None:
            if not isinstance(self.accuracy_meters, (int, float)) or self.accuracy_meters < 0:
                raise InvalidLocationError("accuracy_meters must be a non-negative number.")

    def to_dict(self, redact_precise_coordinates: bool = False) -> Dict[str, Any]:
        """Convert Location to dictionary, optionally redacting precise coordinates for privacy."""
        lat = round(self.latitude, 1) if redact_precise_coordinates else self.latitude
        lon = round(self.longitude, 1) if redact_precise_coordinates else self.longitude
        return {
            "display_name": self.display_name,
            "latitude": lat,
            "longitude": lon,
            "address": self.address,
            "source": self.source,
            "accuracy_meters": self.accuracy_meters,
        }


@dataclass(frozen=True)
class Destination:
    """Named destination target with resolved location and optional categorization."""

    name: str
    location: Location
    category: Optional[str] = None  # e.g. "transit_station", "airport", "university"

    def __post_init__(self) -> None:
        if not self.name or not str(self.name).strip():
            raise InvalidLocationError("Destination name must be a non-empty string.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "location": self.location.to_dict(),
            "category": self.category,
        }


@dataclass(frozen=True)
class RouteRequest:
    """Request specification for route calculation between origin and destination."""

    origin: Location
    destination: Location
    travel_mode: TravelMode = TravelMode.DRIVING
    avoid_tolls: bool = False
    avoid_highways: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.origin, Location):
            raise InvalidRouteRequestError(f"Origin must be a Location, got: {type(self.origin)}")
        if not isinstance(self.destination, Location):
            raise InvalidRouteRequestError(
                f"Destination must be a Location, got: {type(self.destination)}"
            )
        if not isinstance(self.travel_mode, TravelMode):
            raise InvalidRouteRequestError(
                f"travel_mode must be an instance of TravelMode, got: {type(self.travel_mode)}"
            )


@dataclass(frozen=True)
class RouteSegment:
    """Turn-by-turn or leg-by-leg component of a calculated route."""

    start_location: Location
    end_location: Location
    distance_meters: float
    duration_seconds: float
    instruction: str
    travel_mode: TravelMode

    def __post_init__(self) -> None:
        if self.distance_meters < 0:
            raise InvalidRouteRequestError("Segment distance_meters cannot be negative.")
        if self.duration_seconds < 0:
            raise InvalidRouteRequestError("Segment duration_seconds cannot be negative.")
        if not self.instruction or not str(self.instruction).strip():
            raise InvalidRouteRequestError("Segment instruction must be a non-empty string.")


@dataclass
class RouteResult:
    """Complete computed route result with provenance, distance, and duration."""

    origin: Location
    destination: Location
    travel_mode: TravelMode
    segments: List[RouteSegment]
    total_distance_meters: float
    total_duration_seconds: float
    provider_id: str
    status: NavigationStatus
    is_simulated: bool = False
    summary: Optional[str] = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    error: Optional[str] = None

    def __post_init__(self) -> None:
        if self.total_distance_meters < 0:
            raise InvalidRouteRequestError("total_distance_meters cannot be negative.")
        if self.total_duration_seconds < 0:
            raise InvalidRouteRequestError("total_duration_seconds cannot be negative.")

    @property
    def distance_km(self) -> float:
        """Total distance in kilometers, rounded to 2 decimal places."""
        return round(self.total_distance_meters / 1000.0, 2)

    @property
    def duration_minutes(self) -> float:
        """Total duration in minutes, rounded to 1 decimal place."""
        return round(self.total_duration_seconds / 60.0, 1)

    @property
    def formatted_distance(self) -> str:
        """Formatted human-readable distance (km or m)."""
        if self.total_distance_meters >= 1000.0:
            return f"{self.distance_km} km"
        return f"{int(round(self.total_distance_meters))} m"

    @property
    def formatted_duration(self) -> str:
        """Formatted human-readable duration."""
        mins = int(round(self.total_duration_seconds / 60.0))
        if mins < 60:
            return f"{mins} min" if mins == 1 else f"{mins} mins"
        hours = mins // 60
        rem_mins = mins % 60
        if rem_mins == 0:
            return f"{hours} hr" if hours == 1 else f"{hours} hrs"
        return f"{hours} hr {rem_mins} min"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "origin": self.origin.to_dict(),
            "destination": self.destination.to_dict(),
            "travel_mode": self.travel_mode.value,
            "segments_count": len(self.segments),
            "total_distance_meters": self.total_distance_meters,
            "total_duration_seconds": self.total_duration_seconds,
            "formatted_distance": self.formatted_distance,
            "formatted_duration": self.formatted_duration,
            "provider_id": self.provider_id,
            "status": self.status.value,
            "is_simulated": self.is_simulated,
            "summary": self.summary,
            "error": self.error,
        }


__all__ = [
    "Destination",
    "DestinationNotFoundError",
    "InvalidLocationError",
    "InvalidRouteRequestError",
    "Location",
    "LocationPermissionDeniedError",
    "LocationPermissionRequiredError",
    "NavigationError",
    "NavigationStatus",
    "ProviderUnavailableError",
    "RouteRequest",
    "RouteResult",
    "RouteSegment",
    "RoutingNotAvailableError",
    "TravelMode",
    "UnsupportedTravelModeError",
]
