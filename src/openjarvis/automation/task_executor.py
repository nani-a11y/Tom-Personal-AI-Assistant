"""Task execution and lifecycle management for Tom.

Extends OpenJarvis's SQLite SchedulerStore to support:
- Task CRUD: create, list, update, complete, cancel, delete.
- Preserves priority (high, medium, low) and deadlines from Phase 5.
- Tracks execution timestamps, run duration, success/failure status, and error logs in `task_run_logs`.
- Integrates with CommandExecutor and SafeFileOperations for local automated tasks.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

from openjarvis.automation.file_ops import SafeFileOperations
from openjarvis.automation.permissions import ActionType, PermissionManager
from openjarvis.automation.terminal import CommandExecutor, CommandResult
from openjarvis.core.config import DEFAULT_CONFIG_DIR, load_config
from openjarvis.scheduler.store import SchedulerStore
from openjarvis.security.credential_stripper import CredentialStripper
from openjarvis.security.root_check import ensure_non_root

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TaskExecutionResult:
    """Result of a task execution run."""

    task_id: str
    prompt: str
    success: bool
    started_at: str
    finished_at: str
    duration_seconds: float
    result: str = ""
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "prompt": self.prompt,
            "success": self.success,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_seconds": self.duration_seconds,
            "result": self.result,
            "error": self.error,
        }


class TomTaskExecutor:
    """Manages task lifecycle, priority, execution, and SQLite run logs for Tom."""

    def __init__(
        self,
        store: Optional[SchedulerStore] = None,
        db_path: Optional[Union[str, Path]] = None,
        command_executor: Optional[CommandExecutor] = None,
        file_ops: Optional[SafeFileOperations] = None,
        permission_manager: Optional[PermissionManager] = None,
    ) -> None:
        ensure_non_root("TomTaskExecutor")
        if store is not None:
            self._store = store
        else:
            if db_path is None:
                config = load_config()
                sched_cfg = getattr(config, "scheduler", None)
                db_path = getattr(sched_cfg, "db_path", None) or str(DEFAULT_CONFIG_DIR / "scheduler.db")
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            self._store = SchedulerStore(db_path)

        self.permission_mgr = permission_manager or PermissionManager()
        self.cmd_executor = command_executor or CommandExecutor(permission_manager=self.permission_mgr)
        self.file_ops = file_ops or SafeFileOperations(permission_manager=self.permission_mgr)
        self._stripper = CredentialStripper()

    def close(self) -> None:
        """Close database connection."""
        if hasattr(self, "_store") and self._store and hasattr(self._store, "_conn"):
            try:
                self._store.close()
            except Exception:
                pass

    def create_task(
        self,
        prompt: str,
        priority: str = "medium",
        deadline: Optional[Union[str, datetime]] = None,
        schedule_type: str = "once",
        schedule_value: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Create and store a task with priority and deadline metadata."""
        task_id = f"task_{uuid.uuid4().hex[:8]}"
        meta = metadata or {}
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
        logger.info("Created task %s with priority %s: '%s'", task_id, prio, prompt)
        return task_id

    def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a task dictionary by ID."""
        return self._store.get_task(task_id)

    def list_tasks(self, status: Optional[str] = None, include_completed: bool = False) -> List[Dict[str, Any]]:
        """List tasks optionally filtered by status."""
        raw = self._store.list_tasks(status=status)
        results = []
        for r in raw:
            st = r.get("status", "active")
            if not include_completed and st == "completed" and status is None:
                continue
            results.append(r)
        return results

    def update_task(
        self,
        task_id: str,
        prompt: Optional[str] = None,
        priority: Optional[str] = None,
        deadline: Optional[Union[str, datetime]] = None,
        status: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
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
        if metadata:
            meta.update(metadata)

        record["metadata"] = meta
        self._store.save_task(record)
        logger.info("Updated task %s: status=%s", task_id, record.get("status"))
        return True

    def complete_task(self, task_id: str, result_note: str = "") -> bool:
        """Mark a task as completed and log timestamp."""
        record = self._store.get_task(task_id)
        if not record:
            return False

        now_iso = datetime.now(timezone.utc).isoformat()
        record["status"] = "completed"
        record["last_run"] = now_iso
        record["next_run"] = None
        self._store.save_task(record)

        self._store.log_run(
            task_id=task_id,
            started_at=now_iso,
            finished_at=now_iso,
            success=True,
            result=self._stripper.strip(result_note or "Marked as completed by user."),
            error="",
        )
        logger.info("Marked task %s as completed.", task_id)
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
            error=self._stripper.strip(reason or "Task cancelled."),
        )
        logger.info("Cancelled task %s: %s", task_id, reason)
        return True

    def delete_task(self, task_id: str, confirm: bool = False, confirm_callback: Optional[Callable[[str], bool]] = None) -> bool:
        """Permanently delete a task after confirmation."""
        record = self._store.get_task(task_id)
        if not record:
            return False

        decision = self.permission_mgr.evaluate(ActionType.TASK_DELETE, f"task {task_id}: '{record['prompt']}'")
        if not self.permission_mgr.authorize(decision, confirm_callback=confirm_callback, explicit_confirm=confirm):
            logger.warning("Deletion of task %s cancelled or denied.", task_id)
            return False

        self._store.delete_task(task_id)
        logger.info("Deleted task %s.", task_id)
        return True

    def execute_task(
        self,
        task_id: str,
        confirm: bool = False,
        confirm_callback: Optional[Callable[[str], bool]] = None,
    ) -> TaskExecutionResult:
        """Execute a supported task and persist execution results in task_run_logs."""
        record = self._store.get_task(task_id)
        if not record:
            return TaskExecutionResult(
                task_id=task_id,
                prompt="",
                success=False,
                started_at=datetime.now(timezone.utc).isoformat(),
                finished_at=datetime.now(timezone.utc).isoformat(),
                duration_seconds=0.0,
                error=f"Task {task_id} not found.",
            )

        prompt = record["prompt"]
        meta = record.get("metadata", {})
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except Exception:
                meta = {}

        started_at = datetime.now(timezone.utc).isoformat()
        start_time = time.monotonic()
        success = False
        result_text = ""
        error_text = ""

        try:
            # Check if task specifies an explicit command
            cmd_to_run = meta.get("command")
            if not cmd_to_run and (prompt.startswith("run:") or prompt.startswith("exec:")):
                cmd_to_run = prompt.split(":", 1)[1].strip()

            if cmd_to_run:
                # Execute via controlled terminal executor
                cmd_res: CommandResult = self.cmd_executor.execute(
                    cmd_line=cmd_to_run,
                    confirm=confirm,
                    confirm_callback=confirm_callback,
                )
                success = cmd_res.success
                if success:
                    result_text = cmd_res.stdout or "(command executed successfully with no stdout)"
                else:
                    error_text = cmd_res.error or cmd_res.stderr or "Command failed with non-zero exit code."
            else:
                # Default execution note for non-shell task
                result_text = f"Executed task '{prompt}' successfully."
                success = True

        except Exception as exc:
            error_text = str(exc)
            success = False
            logger.error("Failed to execute task %s: %s", task_id, exc)

        end_time = time.monotonic()
        finished_at = datetime.now(timezone.utc).isoformat()
        duration = round(end_time - start_time, 3)

        # Log run in SQLite task_run_logs
        self._store.log_run(
            task_id=task_id,
            started_at=started_at,
            finished_at=finished_at,
            success=success,
            result=self._stripper.strip(result_text),
            error=self._stripper.strip(error_text),
        )

        # Update task state
        record["last_run"] = finished_at
        if record.get("schedule_type") == "once":
            record["status"] = "completed" if success else "failed"
            record["next_run"] = None
        self._store.save_task(record)

        return TaskExecutionResult(
            task_id=task_id,
            prompt=prompt,
            success=success,
            started_at=started_at,
            finished_at=finished_at,
            duration_seconds=duration,
            result=result_text,
            error=error_text,
        )

    def get_task_logs(self, task_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Retrieve recent run history logs for a task."""
        return self._store.get_run_logs(task_id, limit=limit)


__all__ = [
    "TaskExecutionResult",
    "TomTaskExecutor",
]
