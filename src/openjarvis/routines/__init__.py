"""Routine learning and predictive assistance package.

Exposes typed models, store, engine, and service.
"""

from __future__ import annotations

from openjarvis.routines.engine import RoutineLearningEngine, normalize_activity_title
from openjarvis.routines.models import (
    InvalidRoutineError,
    LearnedRoutine,
    PredictionConfidence,
    RoutineError,
    RoutineOptInRequiredError,
    RoutinePatternType,
    RoutinePrediction,
    RoutineSettings,
    RoutineStatus,
    SensitiveRoutineError,
    WEEKDAY_NAMES,
)
from openjarvis.routines.privacy import is_sensitive_activity, sanitize_routine_log
from openjarvis.routines.service import PredictiveAssistanceService
from openjarvis.routines.store import RoutineStore

__all__ = [
    "InvalidRoutineError",
    "LearnedRoutine",
    "PredictionConfidence",
    "PredictiveAssistanceService",
    "RoutineError",
    "RoutineLearningEngine",
    "RoutineOptInRequiredError",
    "RoutinePatternType",
    "RoutinePrediction",
    "RoutineSettings",
    "RoutineStatus",
    "RoutineStore",
    "SensitiveRoutineError",
    "WEEKDAY_NAMES",
    "is_sensitive_activity",
    "normalize_activity_title",
    "sanitize_routine_log",
]
