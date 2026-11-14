"""Persistent background reminder service for Tom.

Features:
- One-time reminders ("in 30 minutes", "tomorrow at 8 AM", ISO datetime).
- Recurring reminders: interval ("every 2 hours") and daily/weekly schedules.
- Restart persistence via OpenJarvis's SQLite SchedulerStore.
- Reliable delivery: registered in-process callbacks + desktop `notify-send`.
- Strict duplicate suppression: atomic state updates prevent multi-triggering.
- Sensible recovery from downtime: detects missed reminders and alerts the user.
- Pure Python 3.13 implementation with zero external dependencies.

Delivery Semantics & Guarantees:
- Concurrency & Multi-Process Safety: Atomic conditional SQLite transitions
  (status='active' -> 'delivering') prevent duplicate claims across concurrent workers.
- At-Least-Once Recovery: If a process crashes while holding a reminder in
  'delivering' status, the 60-second stale-claim recovery sweep restores the task
  to 'active', ensuring it is delivered as a missed notification upon restart.
- Commit-to-Delivery Window: Because state transition to 'completed' is committed
  to SQLite prior to physical dispatch (desktop notify-send and voice TTS listeners),
  an unhandled process kill during that microsecond window results in an at-most-once
  outcome where the database records completion without physical user delivery.
- Exactly-Once Disclaimer: Tom provides at-least-once recovery for crashed claims
  with single-process in-memory deduplication. Exactly-once delivery across arbitrary
  host crashes and sensory delivery channels is not claimed or guaranteed.
"""

from __future__ import annotations

import json
import logging
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

from openjarvis.core.config import DEFAULT_CONFIG_DIR, load_config
from openjarvis.scheduler.store import SchedulerStore
from openjarvis.security.root_check import ensure_non_root

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Notification:
    """Delivered reminder notification."""

    id: str
    reminder_id: str
    message: str
    scheduled_for: str
    delivered_at: str
    is_missed: bool = False

    def formatted_text(self) -> str:
        if self.is_missed:
            return f"⚠️ [Missed Reminder] {self.message} (was scheduled for {self.scheduled_for})"
        return f"🔔 [Reminder] {self.message}"


@dataclass(slots=True)
class ReminderItem:
    """A scheduled reminder representation."""

    id: str
    message: str
    remind_at_iso: str
    schedule_type: str  # "once" | "interval" | "daily" | "weekly"
    schedule_value: str
    priority: str = "medium"
    status: str = "active"  # "active" | "completed" | "cancelled"
    last_run_iso: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "message": self.message,
            "remind_at_iso": self.remind_at_iso,
            "schedule_type": self.schedule_type,
            "schedule_value": self.schedule_value,
            "priority": self.priority,
            "status": self.status,
            "last_run_iso": self.last_run_iso,
            "metadata": self.metadata,
        }


def _send_desktop_notification(title: str, text: str) -> bool:
    """Send desktop notification via notify-send if present."""
    try:
        subprocess.run(
            ["notify-send", title, text],
            check=False,
            timeout=3,
            capture_output=True,
        )
        return True
    except Exception:
        return False


class TomReminderService:
    """Manages persistent reminders, recurring intervals, and delivery for Tom."""

    def __init__(
        self,
        store: Optional[SchedulerStore] = None,
        db_path: Optional[Union[str, Path]] = None,
        poll_interval_seconds: float = 2.0,
    ) -> None:
        ensure_non_root("TomReminderService")
        if store is not None:
            self._store = store
        else:
            if db_path is None:
                config = load_config()
                sched_cfg = getattr(config, "scheduler", None)
                db_path = getattr(sched_cfg, "db_path", None) or str(DEFAULT_CONFIG_DIR / "scheduler.db")
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            self._store = SchedulerStore(db_path)

        self.poll_interval = max(0.5, float(poll_interval_seconds))
        self._listeners: List[Callable[[Notification], None]] = []
        self._delivered_ids: set[str] = set()

        self._stop_event = threading.Event()
        self._poll_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # Check for missed reminders on service startup
        self.missed_notifications: List[Notification] = self.check_missed_reminders()

    def add_notification_listener(self, callback: Callable[[Notification], None]) -> None:
        """Register a callback for reminder notifications."""
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def remove_notification_listener(self, callback: Callable[[Notification], None]) -> None:
        """Unregister a notification callback."""
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def close(self) -> None:
        """Stop background thread and close database connection."""
        self.stop()
        if hasattr(self, "_store") and self._store and hasattr(self._store, "_conn"):
            try:
                self._store.close()
            except Exception:
                pass

    def start(self) -> None:
        """Start background polling thread."""
        with self._lock:
            if self._poll_thread is not None and self._poll_thread.is_alive():
                return
            self._stop_event.clear()
            self._poll_thread = threading.Thread(
                target=self._poll_loop,
                daemon=True,
                name="tom-reminder-poller",
            )
            self._poll_thread.start()
            logger.info("TomReminderService background poller started.")

    def stop(self) -> None:
        """Stop background polling thread."""
        self._stop_event.set()
        if self._poll_thread is not None:
            self._poll_thread.join(timeout=3.0)
            self._poll_thread = None
            logger.info("TomReminderService background poller stopped.")

    # -- Scheduling Calculations ----------------------------------------------

    @staticmethod
    def compute_next_run(
        schedule_type: str,
        schedule_value: str,
        base_dt: Optional[datetime] = None,
    ) -> Optional[datetime]:
        """Compute next run datetime for one-time, interval, daily, or weekly schedules."""
        now = base_dt or datetime.now(timezone.utc)

        if schedule_type == "once":
            try:
                dt = datetime.fromisoformat(schedule_value)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt
            except Exception:
                return None

        if schedule_type == "interval":
            try:
                secs = float(schedule_value)
                return now + timedelta(seconds=secs)
            except Exception:
                return None

        if schedule_type == "daily":
            # schedule_value: "HH:MM" (local or UTC)
            try:
                parts = schedule_value.strip().split(":")
                hh, mm = int(parts[0]), int(parts[1])
                target = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
                if target <= now:
                    target += timedelta(days=1)
                return target
            except Exception:
                return None

        if schedule_type == "weekly":
            # schedule_value: "monday:09:00"
            try:
                parts = schedule_value.strip().lower().split(":")
                day_name = parts[0]
                hh = int(parts[1]) if len(parts) > 1 else 9
                mm = int(parts[2]) if len(parts) > 2 else 0

                day_map = {
                    "monday": 0, "tuesday": 1, "wednesday": 2,
                    "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6,
                }
                target_day = day_map.get(day_name, 0)
                days_ahead = (target_day - now.weekday()) % 7
                target = now.replace(hour=hh, minute=mm, second=0, microsecond=0) + timedelta(days=days_ahead)
                if target <= now:
                    target += timedelta(days=7)
                return target
            except Exception:
                return None

        return None

    # -- CRUD ----------------------------------------------------------------

    def create_reminder(
        self,
        message: str,
        schedule_type: str,
        schedule_value: str,
        priority: str = "medium",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ReminderItem:
        """Create and persist a new reminder in SchedulerStore."""
        rem_id = f"rem_{uuid.uuid4().hex[:8]}"
        now = datetime.now(timezone.utc)

        next_dt = self.compute_next_run(schedule_type, schedule_value, base_dt=now)
        if next_dt is None:
            raise ValueError(f"Invalid schedule specification: {schedule_type}={schedule_value}")

        next_iso = next_dt.isoformat()
        meta = metadata or {}
        meta["is_reminder"] = True
        meta["priority"] = priority.lower() if priority.lower() in ("high", "medium", "low") else "medium"

        record = {
            "id": rem_id,
            "prompt": message.strip(),
            "schedule_type": schedule_type,
            "schedule_value": schedule_value,
            "context_mode": "isolated",
            "status": "active",
            "next_run": next_iso,
            "last_run": None,
            "agent": "reminder",
            "tools": "",
            "metadata": meta,
        }

        with self._lock:
            self._store.save_task(record)

        logger.info("Created reminder %s: '%s' scheduled for %s", rem_id, message, next_iso)
        return ReminderItem(
            id=rem_id,
            message=message.strip(),
            remind_at_iso=next_iso,
            schedule_type=schedule_type,
            schedule_value=schedule_value,
            priority=meta["priority"],
            status="active",
            last_run_iso=None,
            metadata=meta,
        )

    def list_reminders(self, status: Optional[str] = "active") -> List[ReminderItem]:
        """List stored reminders."""
        with self._lock:
            tasks = self._store.list_tasks(status=status)

        items: List[ReminderItem] = []
        for t in tasks:
            meta = t.get("metadata", {})
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except Exception:
                    meta = {}
            if not meta.get("is_reminder") and not t.get("agent") == "reminder":
                continue

            items.append(
                ReminderItem(
                    id=t["id"],
                    message=t["prompt"],
                    remind_at_iso=t.get("next_run") or "",
                    schedule_type=t["schedule_type"],
                    schedule_value=t["schedule_value"],
                    priority=meta.get("priority", "medium"),
                    status=t.get("status", "active"),
                    last_run_iso=t.get("last_run"),
                    metadata=meta,
                )
            )
        # Sort by remind_at_iso ascending
        items.sort(key=lambda r: r.remind_at_iso)
        return items

    def cancel_reminder(self, reminder_id: str) -> bool:
        """Cancel an active reminder."""
        with self._lock:
            record = self._store.get_task(reminder_id)
            if not record:
                return False
            record["status"] = "cancelled"
            record["next_run"] = None
            self._store.save_task(record)
        logger.info("Cancelled reminder %s.", reminder_id)
        return True

    # -- Delivery and Missed Recovery ----------------------------------------

    def _deliver(self, notification: Notification) -> None:
        """Deliver notification to listeners and desktop."""
        # 1. Desktop notification
        _send_desktop_notification("Tom Reminder", notification.message)

        # 2. In-process callbacks (Voice, CLI)
        listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(notification)
            except Exception as exc:
                logger.error("Error in reminder listener: %s", exc)

    def check_missed_reminders(self, now: Optional[datetime] = None) -> List[Notification]:
        """Detect reminders that became due while Tom was offline (downtime).

        Performs at-least-once recovery of tasks left in 'delivering' status from
        prior crashed instances (>60s stale cutoff), atomically claiming and delivering
        missed notifications.
        """
        curr_now = now or datetime.now(timezone.utc)
        curr_iso = curr_now.isoformat()

        missed: List[Notification] = []
        with self._lock:
            # 1. Recover stale 'delivering' tasks if previous process crashed
            stale_cutoff = (curr_now - timedelta(seconds=60)).isoformat()
            self._store._conn.execute(
                "UPDATE scheduled_tasks SET status = 'active' WHERE status = 'delivering' AND last_run < ?",
                (stale_cutoff,),
            )
            self._store._conn.commit()

            due_records = self._store.get_due_tasks(curr_iso)

            for r in due_records:
                meta = r.get("metadata", {})
                if isinstance(meta, str):
                    try:
                        meta = json.loads(meta)
                    except Exception:
                        meta = {}
                if not meta.get("is_reminder") and not r.get("agent") == "reminder":
                    continue

                rem_id = r["id"]
                sched_type = r.get("schedule_type", "once")
                sched_val = r.get("schedule_value", "")
                due_time = r.get("next_run", curr_iso)

                # Atomic claim in SQLite across all threads and processes
                cur = self._store._conn.execute(
                    "UPDATE scheduled_tasks SET status = 'delivering', last_run = ? "
                    "WHERE id = ? AND status = 'active' AND (next_run <= ? OR next_run IS NULL)",
                    (curr_iso, rem_id, curr_iso),
                )
                self._store._conn.commit()
                if cur.rowcount != 1:
                    # Already claimed or modified by another process
                    continue

                notif = Notification(
                    id=f"notif_{uuid.uuid4().hex[:8]}",
                    reminder_id=rem_id,
                    message=r["prompt"],
                    scheduled_for=due_time,
                    delivered_at=curr_iso,
                    is_missed=True,
                )
                missed.append(notif)

                # Update reminder state
                if sched_type == "once":
                    self._store._conn.execute(
                        "UPDATE scheduled_tasks SET status = 'completed', next_run = NULL, last_run = ? WHERE id = ?",
                        (curr_iso, rem_id),
                    )
                else:
                    # Recurring: advance to next future occurrence from current time
                    next_run_dt = self.compute_next_run(sched_type, sched_val, base_dt=curr_now)
                    next_iso = next_run_dt.isoformat() if next_run_dt else None
                    new_st = "active" if next_iso else "completed"
                    self._store._conn.execute(
                        "UPDATE scheduled_tasks SET status = ?, next_run = ?, last_run = ? WHERE id = ?",
                        (new_st, next_iso, curr_iso, rem_id),
                    )

                self._store._conn.commit()
                self._delivered_ids.add(rem_id)

        logger.info("Checked missed reminders: found %d missed.", len(missed))
        return missed

    def check_due_reminders(self, now: Optional[datetime] = None) -> List[Notification]:
        """Poll and trigger due reminders, updating state atomically in SQLite to prevent duplicates.

        Provides multi-process claim safety via atomic SQLite status transitions.
        Delivers notifications at-least-once for recovered claims, with single-process
        in-memory deduplication.
        """
        curr_now = now or datetime.now(timezone.utc)
        curr_iso = curr_now.isoformat()

        triggered: List[Notification] = []
        with self._lock:
            # 1. Recover stale 'delivering' tasks if previous process crashed
            stale_cutoff = (curr_now - timedelta(seconds=60)).isoformat()
            self._store._conn.execute(
                "UPDATE scheduled_tasks SET status = 'active' WHERE status = 'delivering' AND last_run < ?",
                (stale_cutoff,),
            )
            self._store._conn.commit()

            due_records = self._store.get_due_tasks(curr_iso)

            for r in due_records:
                meta = r.get("metadata", {})
                if isinstance(meta, str):
                    try:
                        meta = json.loads(meta)
                    except Exception:
                        meta = {}
                if not meta.get("is_reminder") and not r.get("agent") == "reminder":
                    continue

                rem_id = r["id"]
                sched_type = r.get("schedule_type", "once")
                sched_val = r.get("schedule_value", "")
                due_time = r.get("next_run", curr_iso)

                # Suppress duplicate execution in the same cycle within this process
                dup_key = f"{rem_id}:{due_time}"
                if dup_key in self._delivered_ids:
                    continue

                # 2. Atomic claim in SQLite across all processes
                cur = self._store._conn.execute(
                    "UPDATE scheduled_tasks SET status = 'delivering', last_run = ? "
                    "WHERE id = ? AND status = 'active' AND (next_run <= ? OR next_run IS NULL)",
                    (curr_iso, rem_id, curr_iso),
                )
                self._store._conn.commit()
                if cur.rowcount != 1:
                    # Another concurrent worker or process claimed it
                    continue

                self._delivered_ids.add(dup_key)

                notif = Notification(
                    id=f"notif_{uuid.uuid4().hex[:8]}",
                    reminder_id=rem_id,
                    message=r["prompt"],
                    scheduled_for=due_time,
                    delivered_at=curr_iso,
                    is_missed=False,
                )
                triggered.append(notif)

                # 3. Transition to completed or next recurring schedule
                if sched_type == "once":
                    self._store._conn.execute(
                        "UPDATE scheduled_tasks SET status = 'completed', next_run = NULL, last_run = ? WHERE id = ?",
                        (curr_iso, rem_id),
                    )
                else:
                    # Recurring: compute next run from now
                    next_run_dt = self.compute_next_run(sched_type, sched_val, base_dt=curr_now)
                    next_iso = next_run_dt.isoformat() if next_run_dt else None
                    new_st = "active" if next_iso else "completed"
                    self._store._conn.execute(
                        "UPDATE scheduled_tasks SET status = ?, next_run = ?, last_run = ? WHERE id = ?",
                        (new_st, next_iso, curr_iso, rem_id),
                    )
                self._store._conn.commit()

                # Log run in task_run_logs
                self._store.log_run(
                    task_id=rem_id,
                    started_at=curr_iso,
                    finished_at=curr_iso,
                    success=True,
                    result=f"Reminder delivered: {r['prompt']}",
                    error="",
                )

        # Deliver triggered notifications outside lock
        for n in triggered:
            self._deliver(n)

        return triggered

    def _poll_loop(self) -> None:
        """Background poller thread loop."""
        while not self._stop_event.is_set():
            try:
                self.check_due_reminders()
            except Exception as exc:
                logger.debug("Error during reminder check: %s", exc)
            self._stop_event.wait(timeout=self.poll_interval)


__all__ = [
    "Notification",
    "ReminderItem",
    "TomReminderService",
]
