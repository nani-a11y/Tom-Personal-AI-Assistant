"""Task and deadline awareness module for Tom.

Integrates directly with OpenJarvis's SchedulerStore (SQLite) to track:
- Pending and completed tasks
- Priorities (high, medium, low)
- Deadlines and upcoming commitments
- Overdue tasks and schedule status

Reuses the existing SchedulerStore without creating duplicate storage.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from openjarvis.core.config import DEFAULT_CONFIG_DIR, load_config
from openjarvis.scheduler.store import SchedulerStore
from openjarvis.situational.temporal import format_time_difference

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TaskItem:
    """A task with priority, deadline, and status."""

    id: str
    prompt: str
    status: str  # "active" | "completed" | "paused"
    priority: str  # "high" | "medium" | "low"
    deadline: Optional[str] = None
    next_run: Optional[str] = None
    schedule_type: str = "once"
    schedule_value: str = ""
    is_overdue: bool = False
    due_relative: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "prompt": self.prompt,
            "status": self.status,
            "priority": self.priority,
            "deadline": self.deadline,
            "next_run": self.next_run,
            "schedule_type": self.schedule_type,
            "is_overdue": self.is_overdue,
            "due_relative": self.due_relative,
            "metadata": self.metadata,
        }


def is_user_task_item(item: TaskItem) -> bool:
    """Return True only when *item* is explicitly classified as a user task.

    Fail-closed policy: requires ``metadata["kind"] == "task"``. Legacy records
    without an explicit ``kind`` marker, cron/interval scheduler jobs,
    reminders, operator tasks, and ``TomTaskExecutor`` automated records are
    all excluded so they can never be misclassified as user tasks.
    """
    meta = item.metadata if isinstance(item.metadata, dict) else {}
    return meta.get("kind") == "task"


class TomTaskManager:
    """Manager for Tom's tasks, deadlines, and schedule awareness."""

    def __init__(
        self,
        store: Optional[SchedulerStore] = None,
        db_path: Optional[str | Path] = None,
        *,
        read_only: bool = False,
    ) -> None:
        self._owns_store = store is None
        if store is not None:
            self._store = store
        else:
            if db_path is None:
                config = load_config()
                sched_cfg = getattr(config, "scheduler", None)
                db_path = getattr(sched_cfg, "db_path", None) or str(DEFAULT_CONFIG_DIR / "scheduler.db")
            if read_only:
                self._store = SchedulerStore(db_path, read_only=True)
            else:
                Path(db_path).parent.mkdir(parents=True, exist_ok=True)
                self._store = SchedulerStore(db_path)

    def create_task(
        self,
        prompt: str,
        priority: str = "medium",
        deadline: Optional[str | datetime] = None,
        schedule_type: str = "once",
        schedule_value: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Create and persist a task in SchedulerStore."""
        task_id = f"task_{uuid.uuid4().hex[:8]}"
        meta = dict(metadata) if metadata else {}
        meta["kind"] = "task"
        prio = priority.lower() if priority.lower() in ("high", "medium", "low") else "medium"
        meta["priority"] = prio

        dl_iso = None
        if isinstance(deadline, datetime):
            dl_iso = deadline.isoformat()
        elif isinstance(deadline, str) and deadline.strip():
            dl_iso = deadline.strip()
        if dl_iso:
            meta["deadline"] = dl_iso

        sched_val = schedule_value or dl_iso or datetime.now(timezone.utc).isoformat()

        record = {
            "id": task_id,
            "prompt": prompt.strip(),
            "schedule_type": schedule_type,
            "schedule_value": sched_val,
            "context_mode": "isolated",
            "status": "active",
            "next_run": dl_iso or sched_val,
            "last_run": None,
            "agent": "simple",
            "tools": "",
            "metadata": meta,
        }
        self._store.save_task(record)
        logger.debug("Created task %s with priority %s", task_id, prio)
        return task_id

    def list_tasks(
        self,
        status: Optional[str] = None,
        include_completed: bool = False,
        *,
        user_tasks_only: bool = False,
    ) -> List[TaskItem]:
        """List tasks, calculating deadline and overdue status relative to now."""
        raw_tasks = self._store.list_tasks(status=status)
        now = datetime.now().astimezone()
        items: List[TaskItem] = []

        for r in raw_tasks:
            st = r.get("status", "active")
            if not include_completed and st == "completed" and status is None:
                continue

            meta = {}
            if isinstance(r.get("metadata"), str):
                try:
                    meta = json.loads(r["metadata"])
                except Exception:
                    pass
            elif isinstance(r.get("metadata"), dict):
                meta = r["metadata"]

            prio = meta.get("priority", "medium")
            deadline_str = meta.get("deadline")

            is_overdue = False
            due_rel = "No deadline"
            if deadline_str:
                try:
                    # Parse deadline ISO
                    dt = datetime.fromisoformat(deadline_str)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=now.tzinfo)
                    is_overdue = (dt < now) and (st == "active")
                    due_rel = format_time_difference(dt, base_dt=now)
                except Exception:
                    due_rel = deadline_str

            items.append(
                TaskItem(
                    id=r["id"],
                    prompt=r["prompt"],
                    status=st,
                    priority=prio,
                    deadline=deadline_str,
                    next_run=r.get("next_run"),
                    schedule_type=r.get("schedule_type", "once"),
                    schedule_value=r.get("schedule_value", ""),
                    is_overdue=is_overdue,
                    due_relative=due_rel,
                    metadata=meta,
                )
            )

        # Sort: overdue first, then by priority (high > medium > low), then by deadline
        prio_order = {"high": 0, "medium": 1, "low": 2}
        if user_tasks_only:
            items = [t for t in items if is_user_task_item(t)]
        items.sort(key=lambda t: (not t.is_overdue, prio_order.get(t.priority, 1)))
        return items

    def get_pending_tasks(self) -> List[TaskItem]:
        """Return all active tasks."""
        return [t for t in self.list_tasks(status="active")]

    def get_overdue_tasks(self) -> List[TaskItem]:
        """Return all active tasks that have passed their deadline."""
        return [t for t in self.list_tasks(status="active") if t.is_overdue]

    def get_upcoming_tasks(self, days: int = 7) -> List[TaskItem]:
        """Return tasks with deadlines within the next *days*."""
        now = datetime.now().astimezone()
        cutoff = now + timedelta(days=days)
        upcoming: List[TaskItem] = []

        for t in self.get_pending_tasks():
            if t.deadline:
                try:
                    dt = datetime.fromisoformat(t.deadline)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=now.tzinfo)
                    if now <= dt <= cutoff:
                        upcoming.append(t)
                except Exception:
                    pass
        return upcoming

    def complete_task(self, task_id: str, result_note: str = "") -> bool:
        """Mark a task as completed and log timestamp."""
        task = self._store.get_task(task_id)
        if not task:
            return False
        now_iso = datetime.now(timezone.utc).isoformat()
        task["status"] = "completed"
        task["last_run"] = now_iso
        task["next_run"] = None
        self._store.save_task(task)
        self._store.log_run(
            task_id=task_id,
            started_at=now_iso,
            finished_at=now_iso,
            success=True,
            result=result_note or "Marked as completed.",
            error="",
        )
        return True

    def update_task(
        self,
        task_id: str,
        prompt: Optional[str] = None,
        priority: Optional[str] = None,
        deadline: Optional[Union[str, datetime]] = None,
        status: Optional[str] = None,
    ) -> bool:
        """Update properties of an existing task."""
        record = self._store.get_task(task_id)
        if not record:
            return False

        meta = record.get("metadata", {})
        if not isinstance(meta, dict):
            try:
                meta = json.loads(meta)
            except Exception:
                meta = {}

        if prompt is not None:
            record["prompt"] = prompt.strip()
        if priority is not None:
            prio = priority.lower() if priority.lower() in ("high", "medium", "low") else "medium"
            meta["priority"] = prio
        if deadline is not None:
            dl_iso = deadline.isoformat() if isinstance(deadline, datetime) else str(deadline).strip()
            meta["deadline"] = dl_iso
            record["next_run"] = dl_iso
        if status is not None:
            record["status"] = status

        record["metadata"] = meta
        self._store.save_task(record)
        return True

    def cancel_task(self, task_id: str, reason: str = "") -> bool:
        """Cancel an active task."""
        record = self._store.get_task(task_id)
        if not record:
            return False

        now_iso = datetime.now(timezone.utc).isoformat()
        record["status"] = "cancelled"
        record["next_run"] = None
        self._store.save_task(record)
        self._store.log_run(
            task_id=task_id,
            started_at=now_iso,
            finished_at=now_iso,
            success=False,
            result="",
            error=reason or "Task cancelled.",
        )
        return True

    def execute_task(
        self,
        task_id: str,
        confirm: bool = False,
        confirm_callback: Optional[Any] = None,
    ) -> Any:
        """Execute a supported task via TomTaskExecutor."""
        from openjarvis.automation.task_executor import TomTaskExecutor

        executor = TomTaskExecutor(store=self._store)
        return executor.execute_task(task_id, confirm=confirm, confirm_callback=confirm_callback)

    def get_task_logs(self, task_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Retrieve execution run logs for task."""
        return self._store.get_run_logs(task_id, limit=limit)

    def delete_task(self, task_id: str) -> bool:
        """Delete a task permanently."""
        task = self._store.get_task(task_id)
        if not task:
            return False
        self._store.delete_task(task_id)
        return True

    def close(self) -> None:
        """Close connection to SchedulerStore if owned by this manager."""
        if not getattr(self, "_owns_store", True):
            return
        if hasattr(self, "_store") and hasattr(self._store, "close"):
            try:
                self._store.close()
            except Exception:
                pass
        elif hasattr(self, "_store") and hasattr(self._store, "_conn") and self._store._conn:
            try:
                self._store._conn.close()
            except Exception:
                pass

    def format_tasks_summary(self) -> str:
        """Format a compact tasks summary for situational prompt context."""
        pending = self.get_pending_tasks()
        overdue = [t for t in pending if t.is_overdue]

        if not pending:
            return "Tasks & Commitments: No pending tasks."

        summary_parts = [f"Tasks: {len(pending)} pending"]
        if overdue:
            summary_parts.append(f"({len(overdue)} OVERDUE)")

        # List up to top 3 high/overdue tasks
        top_tasks = pending[:3]
        task_previews = []
        for t in top_tasks:
            prio_tag = f"[{t.priority.capitalize()}]"
            due = f" ({t.due_relative})" if t.deadline else ""
            task_previews.append(f'"{t.prompt[:35]}" {prio_tag}{due}')

        return f"{', '.join(summary_parts)}. Top: {'; '.join(task_previews)}."


__all__ = [
    "TaskItem",
    "TomTaskManager",
    "is_user_task_item",
]
