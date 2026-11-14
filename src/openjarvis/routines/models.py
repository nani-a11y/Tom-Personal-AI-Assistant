"""Data models, enums, settings, and exceptions for Routine Learning & Predictive Assistance.

Defines typed representations for learned user routines, confidence tracking,
probabilistic routine predictions, settings, and lifecycle management.
"""

from __future__ import annotations

import enum
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


class RoutinePatternType(str, enum.Enum):
    """Classification of learned routine patterns."""

    WEEKDAY_RECURRENCE = "WEEKDAY_RECURRENCE"
    TIME_OF_DAY = "TIME_OF_DAY"
    ACTIVITY_INTERVAL = "ACTIVITY_INTERVAL"
    TRAVEL_DESTINATION = "TRAVEL_DESTINATION"


class RoutineStatus(str, enum.Enum):
    """Lifecycle status of a learned routine."""

    ACTIVE = "ACTIVE"
    DISMISSED = "DISMISSED"
    PENDING = "PENDING"


class PredictionConfidence(str, enum.Enum):
    """Qualitative confidence grading for routine predictions."""

    HIGH = "HIGH"       # >= 0.80
    MEDIUM = "MEDIUM"   # >= 0.60
    LOW = "LOW"         # < 0.60


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class RoutineError(Exception):
    """Base exception for routine learning and predictive assistance."""


class RoutineOptInRequiredError(RoutineError):
    """Raised when routine learning or prediction is attempted without explicit user opt-in."""


class InvalidRoutineError(RoutineError):
    """Raised when a routine's timestamps, identifiers, or parameters are invalid."""


class SensitiveRoutineError(RoutineError):
    """Raised when an activity touches prohibited personal sensitive categories."""


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


WEEKDAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


@dataclass
class RoutineSettings:
    """User privacy settings and thresholds for routine learning."""

    opted_in: bool = False
    min_occurrences: int = 3
    min_confidence: float = 0.6
    time_tolerance_minutes: int = 30
    allow_travel_routines: bool = True
    quiet_hours_start: Optional[str] = None  # e.g. "22:00"
    quiet_hours_end: Optional[str] = None    # e.g. "07:00"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "opted_in": self.opted_in,
            "min_occurrences": self.min_occurrences,
            "min_confidence": self.min_confidence,
            "time_tolerance_minutes": self.time_tolerance_minutes,
            "allow_travel_routines": self.allow_travel_routines,
            "quiet_hours_start": self.quiet_hours_start,
            "quiet_hours_end": self.quiet_hours_end,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RoutineSettings:
        return cls(
            opted_in=bool(data.get("opted_in", False)),
            min_occurrences=int(data.get("min_occurrences", 3)),
            min_confidence=float(data.get("min_confidence", 0.6)),
            time_tolerance_minutes=int(data.get("time_tolerance_minutes", 30)),
            allow_travel_routines=bool(data.get("allow_travel_routines", True)),
            quiet_hours_start=data.get("quiet_hours_start"),
            quiet_hours_end=data.get("quiet_hours_end"),
        )


@dataclass
class LearnedRoutine:
    """A recurring user habit or schedule pattern discovered from approved history."""

    id: str
    title: str
    pattern_type: RoutinePatternType
    weekdays: List[int]  # 0 = Monday, ..., 6 = Sunday
    typical_start_time: str  # "HH:MM" in 24-hour format
    typical_duration_minutes: float = 60.0
    location: Optional[str] = None
    occurrence_count: int = 0
    confidence_score: float = 0.0
    first_observed: Optional[datetime] = None
    last_observed: Optional[datetime] = None
    status: RoutineStatus = RoutineStatus.ACTIVE
    explanation: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id or not str(self.id).strip():
            raise InvalidRoutineError("LearnedRoutine id must be a non-empty string.")
        if not self.title or not str(self.title).strip():
            raise InvalidRoutineError("LearnedRoutine title must be a non-empty string.")

        # Validate typical_start_time format HH:MM
        if self.typical_start_time:
            parts = self.typical_start_time.split(":")
            if len(parts) != 2:
                raise InvalidRoutineError(f"Invalid typical_start_time: {self.typical_start_time}")
            try:
                h, m = int(parts[0]), int(parts[1])
                if not (0 <= h <= 23 and 0 <= m <= 59):
                    raise ValueError()
            except ValueError:
                raise InvalidRoutineError(f"Invalid typical_start_time values: {self.typical_start_time}")

    @property
    def confidence_level(self) -> PredictionConfidence:
        if self.confidence_score >= 0.8:
            return PredictionConfidence.HIGH
        elif self.confidence_score >= 0.6:
            return PredictionConfidence.MEDIUM
        return PredictionConfidence.LOW

    @property
    def formatted_weekdays(self) -> str:
        if not self.weekdays:
            return "any day"
        if len(self.weekdays) == 5 and set(self.weekdays) == {0, 1, 2, 3, 4}:
            return "every weekday"
        if len(self.weekdays) == 7:
            return "every day"
        return ", ".join(WEEKDAY_NAMES[w] for w in sorted(self.weekdays) if 0 <= w <= 6)

    @property
    def formatted_time(self) -> str:
        try:
            h, m = map(int, self.typical_start_time.split(":"))
            dt = datetime(2000, 1, 1, h, m)
            return dt.strftime("%I:%M %p").lstrip("0")
        except Exception:
            return self.typical_start_time

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "pattern_type": self.pattern_type.value,
            "weekdays": self.weekdays,
            "typical_start_time": self.typical_start_time,
            "typical_duration_minutes": self.typical_duration_minutes,
            "location": self.location,
            "occurrence_count": self.occurrence_count,
            "confidence_score": round(self.confidence_score, 2),
            "confidence_level": self.confidence_level.value,
            "first_observed": self.first_observed.isoformat() if self.first_observed else None,
            "last_observed": self.last_observed.isoformat() if self.last_observed else None,
            "status": self.status.value,
            "explanation": self.explanation,
            "formatted_weekdays": self.formatted_weekdays,
            "formatted_time": self.formatted_time,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> LearnedRoutine:
        first_obs = None
        if data.get("first_observed"):
            try:
                first_obs = datetime.fromisoformat(data["first_observed"])
            except Exception:
                pass

        last_obs = None
        if data.get("last_observed"):
            try:
                last_obs = datetime.fromisoformat(data["last_observed"])
            except Exception:
                pass

        return cls(
            id=data["id"],
            title=data["title"],
            pattern_type=RoutinePatternType(data.get("pattern_type", RoutinePatternType.WEEKDAY_RECURRENCE.value)),
            weekdays=data.get("weekdays", []),
            typical_start_time=data.get("typical_start_time", "09:00"),
            typical_duration_minutes=float(data.get("typical_duration_minutes", 60.0)),
            location=data.get("location"),
            occurrence_count=int(data.get("occurrence_count", 0)),
            confidence_score=float(data.get("confidence_score", 0.0)),
            first_observed=first_obs,
            last_observed=last_obs,
            status=RoutineStatus(data.get("status", RoutineStatus.ACTIVE.value)),
            explanation=data.get("explanation", ""),
            metadata=data.get("metadata", {}),
        )


@dataclass
class RoutinePrediction:
    """An advisory upcoming activity estimate derived from a learned routine."""

    prediction_id: str
    routine_id: str
    title: str
    predicted_start_time: datetime
    predicted_end_time: datetime
    location: Optional[str] = None
    confidence: float = 0.0
    confidence_level: PredictionConfidence = PredictionConfidence.MEDIUM
    basis_explanation: str = ""
    is_confirmed_appointment: bool = False  # Strictly advisory!
    suggested_action: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def formatted_start_time(self) -> str:
        return self.predicted_start_time.strftime("%I:%M %p").lstrip("0")

    @property
    def formatted_date(self) -> str:
        return self.predicted_start_time.strftime("%A, %B %d")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prediction_id": self.prediction_id,
            "routine_id": self.routine_id,
            "title": self.title,
            "predicted_start_time": self.predicted_start_time.isoformat(),
            "predicted_end_time": self.predicted_end_time.isoformat(),
            "formatted_start_time": self.formatted_start_time,
            "formatted_date": self.formatted_date,
            "location": self.location,
            "confidence": round(self.confidence, 2),
            "confidence_level": self.confidence_level.value,
            "basis_explanation": self.basis_explanation,
            "is_confirmed_appointment": self.is_confirmed_appointment,
            "suggested_action": self.suggested_action,
            "metadata": self.metadata,
        }


__all__ = [
    "InvalidRoutineError",
    "LearnedRoutine",
    "PredictionConfidence",
    "RoutineError",
    "RoutineOptInRequiredError",
    "RoutinePatternType",
    "RoutinePrediction",
    "RoutineSettings",
    "RoutineStatus",
    "SensitiveRoutineError",
    "WEEKDAY_NAMES",
]
