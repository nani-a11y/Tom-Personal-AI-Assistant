"""Local thread-safe persistent store for Learned Routines and User Privacy Settings.

Stores routine configurations, settings, active routines, and dismissed routines
in local persistent storage without external synchronization or telemetric export.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

from openjarvis.core.paths import get_data_dir
from openjarvis.routines.models import (
    LearnedRoutine,
    RoutineSettings,
    RoutineStatus,
)
from openjarvis.security.root_check import ensure_non_root

logger = logging.getLogger(__name__)


class RoutineStore:
    """Thread-safe file-backed storage for user routines and privacy settings."""

    def __init__(self, storage_path: Optional[Union[str, Path]] = None) -> None:
        ensure_non_root("RoutineStore")
        if storage_path is None:
            self._storage_path = get_data_dir() / "routines.json"
        else:
            self._storage_path = Path(storage_path)

        self._lock = threading.RLock()
        self._settings: RoutineSettings = RoutineSettings()
        self._routines: Dict[str, LearnedRoutine] = {}
        self._dismissed_patterns: Set[str] = set()

        self._load()

    @property
    def storage_path(self) -> Path:
        return self._storage_path

    def _load(self) -> None:
        """Load routines and settings from disk if the file exists."""
        with self._lock:
            if not self._storage_path.exists():
                return

            try:
                raw_text = self._storage_path.read_text(encoding="utf-8")
                if not raw_text.strip():
                    return
                data = json.loads(raw_text)

                if "settings" in data:
                    self._settings = RoutineSettings.from_dict(data["settings"])

                self._routines.clear()
                for r_data in data.get("routines", []):
                    try:
                        routine = LearnedRoutine.from_dict(r_data)
                        self._routines[routine.id] = routine
                    except Exception as e:
                        logger.warning("Failed to deserialize routine: %s", e)

                self._dismissed_patterns = set(data.get("dismissed_patterns", []))
            except Exception as exc:
                logger.error("Error reading routine store from %s: %s", self._storage_path, exc)

    def _persist(self) -> None:
        """Write current state to disk atomically."""
        with self._lock:
            try:
                self._storage_path.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "version": 1,
                    "settings": self._settings.to_dict(),
                    "routines": [r.to_dict() for r in self._routines.values()],
                    "dismissed_patterns": sorted(list(self._dismissed_patterns)),
                }
                # Write to temp file then rename for atomic guarantee
                tmp_path = self._storage_path.with_suffix(".tmp")
                tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                tmp_path.replace(self._storage_path)
            except Exception as exc:
                logger.error("Failed to persist routines to %s: %s", self._storage_path, exc)

    # -----------------------------------------------------------------------
    # Settings & Opt-In
    # -----------------------------------------------------------------------

    def get_settings(self) -> RoutineSettings:
        with self._lock:
            return self._settings

    def update_settings(self, settings: RoutineSettings) -> None:
        with self._lock:
            self._settings = settings
            self._persist()

    def set_opt_in(self, opted_in: bool) -> None:
        with self._lock:
            self._settings.opted_in = bool(opted_in)
            self._persist()

    def is_opted_in(self) -> bool:
        with self._lock:
            return self._settings.opted_in

    # -----------------------------------------------------------------------
    # Routine CRUD
    # -----------------------------------------------------------------------

    def save_routine(self, routine: LearnedRoutine) -> None:
        with self._lock:
            self._routines[routine.id] = routine
            self._persist()

    def get_routine(self, routine_id: str) -> Optional[LearnedRoutine]:
        with self._lock:
            return self._routines.get(routine_id)

    def get_routine_by_title(self, title: str) -> Optional[LearnedRoutine]:
        with self._lock:
            t_low = title.strip().lower()
            for r in self._routines.values():
                if r.title.strip().lower() == t_low:
                    return r
            return None

    def list_routines(self, include_dismissed: bool = False) -> List[LearnedRoutine]:
        with self._lock:
            results = list(self._routines.values())
            if not include_dismissed:
                results = [r for r in results if r.status != RoutineStatus.DISMISSED]
            # Sort by confidence score descending
            results.sort(key=lambda x: x.confidence_score, reverse=True)
            return results

    def dismiss_routine(self, routine_id: str) -> bool:
        """Mark a routine as dismissed so it generates no future predictions."""
        with self._lock:
            r = self._routines.get(routine_id)
            if not r:
                return False
            r.status = RoutineStatus.DISMISSED
            self._dismissed_patterns.add(r.title.strip().lower())
            self._persist()
            return True

    def is_pattern_dismissed(self, title: str) -> bool:
        with self._lock:
            return title.strip().lower() in self._dismissed_patterns

    def delete_routine(self, routine_id: str) -> bool:
        with self._lock:
            if routine_id in self._routines:
                del self._routines[routine_id]
                self._persist()
                return True
            return False

    def clear_all(self, keep_settings: bool = True) -> None:
        """Purge all learned routines and pattern history."""
        with self._lock:
            self._routines.clear()
            self._dismissed_patterns.clear()
            if not keep_settings:
                self._settings = RoutineSettings(opted_in=False)
            self._persist()


__all__ = ["RoutineStore"]
