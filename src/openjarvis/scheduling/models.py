"""Data models, enums, and exceptions for proactive conflict detection and travel-aware scheduling.

Defines typed representations for schedule entries, travel estimates,
conflict classifications, suggested departure times, and analysis results.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from openjarvis.navigation.models import TravelMode


class ConflictType(str, enum.Enum):
    """Categorization of detected schedule and travel conflicts."""

    OVERLAPPING_APPOINTMENTS = "OVERLAPPING_APPOINTMENTS"
    INSUFFICIENT_TRAVEL_TIME = "INSUFFICIENT_TRAVEL_TIME"
    TIGHT_SCHEDULE = "TIGHT_SCHEDULE"
    MISSING_LOCATION = "MISSING_LOCATION"
    ROUTE_ESTIMATE_UNAVAILABLE = "ROUTE_ESTIMATE_UNAVAILABLE"


class ConflictSeverity(str, enum.Enum):
    """Severity classification of detected schedule conflicts."""

    CRITICAL = "CRITICAL"
    WARNING = "WARNING"
    INFO = "INFO"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SchedulingError(Exception):
    """Base exception for travel-aware scheduling and conflict detection operations."""


class InvalidScheduleEntryError(SchedulingError):
    """Raised when an entry's timestamps, identifiers, or fields are invalid."""


class AnalysisError(SchedulingError):
    """Raised when schedule analysis cannot be completed."""


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScheduleEntry:
    """A scheduled task, appointment, or commitment with temporal bounds."""

    id: str
    title: str
    start_time: datetime
    end_time: datetime
    location: Optional[str] = None
    is_appointment: bool = True
    priority: str = "medium"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id or not str(self.id).strip():
            raise InvalidScheduleEntryError("ScheduleEntry id must be a non-empty string.")

        if not self.title or not str(self.title).strip():
            raise InvalidScheduleEntryError("ScheduleEntry title must be a non-empty string.")

        if not isinstance(self.start_time, datetime):
            raise InvalidScheduleEntryError(
                f"start_time must be a datetime, got: {type(self.start_time)}"
            )

        if not isinstance(self.end_time, datetime):
            raise InvalidScheduleEntryError(
                f"end_time must be a datetime, got: {type(self.end_time)}"
            )

        # Standardize timezone awareness (convert naive to local system timezone)
        if self.start_time.tzinfo is None:
            object.__setattr__(
                self, "start_time", self.start_time.astimezone()
            )
        if self.end_time.tzinfo is None:
            object.__setattr__(
                self, "end_time", self.end_time.astimezone()
            )

        if self.end_time < self.start_time:
            raise InvalidScheduleEntryError(
                f"end_time ({self.end_time.isoformat()}) cannot be earlier than start_time ({self.start_time.isoformat()})."
            )

    @property
    def duration_minutes(self) -> float:
        """Duration of appointment in minutes."""
        return (self.end_time - self.start_time).total_seconds() / 60.0

    @property
    def formatted_time_range(self) -> str:
        """Formatted human-readable start and end time."""
        start_str = self.start_time.strftime("%I:%M %p").lstrip("0")
        end_str = self.end_time.strftime("%I:%M %p").lstrip("0")
        return f"{start_str} - {end_str}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat(),
            "duration_minutes": self.duration_minutes,
            "formatted_time_range": self.formatted_time_range,
            "location": self.location,
            "is_appointment": self.is_appointment,
            "priority": self.priority,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class TravelEstimate:
    """Estimated travel metrics between two consecutive locations."""

    origin: str
    destination: str
    travel_mode: TravelMode
    distance_km: float
    duration_minutes: float
    duration_seconds: float
    formatted_duration: str
    is_simulated: bool
    is_cached: bool = False
    provider_id: str = "mock"
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "origin": self.origin,
            "destination": self.destination,
            "travel_mode": self.travel_mode.value,
            "distance_km": self.distance_km,
            "duration_minutes": self.duration_minutes,
            "duration_seconds": self.duration_seconds,
            "formatted_duration": self.formatted_duration,
            "is_simulated": self.is_simulated,
            "is_cached": self.is_cached,
            "provider_id": self.provider_id,
            "error": self.error,
        }


@dataclass(frozen=True)
class SuggestedDeparture:
    """Calculated departure guidance incorporating route duration and preparation buffer."""

    entry_id: str
    destination: str
    appointment_start: datetime
    suggested_departure_time: datetime
    travel_duration_minutes: float
    buffer_minutes: float
    travel_estimate: Optional[TravelEstimate] = None
    is_simulated: bool = False
    explanation: str = ""

    @property
    def formatted_departure(self) -> str:
        """Formatted time by which user should depart."""
        return self.suggested_departure_time.strftime("%I:%M %p").lstrip("0")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "destination": self.destination,
            "appointment_start": self.appointment_start.isoformat(),
            "suggested_departure_time": self.suggested_departure_time.isoformat(),
            "formatted_departure": self.formatted_departure,
            "travel_duration_minutes": self.travel_duration_minutes,
            "buffer_minutes": self.buffer_minutes,
            "is_simulated": self.is_simulated,
            "explanation": self.explanation,
            "travel_estimate": self.travel_estimate.to_dict() if self.travel_estimate else None,
        }


@dataclass
class ScheduleConflict:
    """A detected scheduling anomaly, overlap, or travel time deficit."""

    conflict_type: ConflictType
    severity: ConflictSeverity
    description: str
    entries: List[ScheduleEntry]
    travel_estimate: Optional[TravelEstimate] = None
    suggested_departure: Optional[SuggestedDeparture] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "conflict_type": self.conflict_type.value,
            "severity": self.severity.value,
            "description": self.description,
            "entries": [e.to_dict() for e in self.entries],
            "travel_estimate": self.travel_estimate.to_dict() if self.travel_estimate else None,
            "suggested_departure": (
                self.suggested_departure.to_dict() if self.suggested_departure else None
            ),
            "details": self.details,
        }


@dataclass
class ScheduleAnalysisResult:
    """Consolidated outcome of proactive schedule and travel conflict analysis."""

    date_analyzed: str
    entries_count: int
    entries: List[ScheduleEntry]
    conflicts: List[ScheduleConflict]
    departure_suggestions: List[SuggestedDeparture]
    has_critical_conflicts: bool = False
    is_simulated: bool = False
    explanation: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "date_analyzed": self.date_analyzed,
            "entries_count": self.entries_count,
            "entries": [e.to_dict() for e in self.entries],
            "conflicts": [c.to_dict() for c in self.conflicts],
            "departure_suggestions": [s.to_dict() for s in self.departure_suggestions],
            "has_critical_conflicts": self.has_critical_conflicts,
            "is_simulated": self.is_simulated,
            "explanation": self.explanation,
        }


__all__ = [
    "AnalysisError",
    "ConflictSeverity",
    "ConflictType",
    "InvalidScheduleEntryError",
    "ScheduleAnalysisResult",
    "ScheduleConflict",
    "ScheduleEntry",
    "SchedulingError",
    "SuggestedDeparture",
    "TravelEstimate",
]
