"""Natural language intent parsing and execution engine for Tom automation.

Provides:
- Intent classification for Reminders, Tasks, Files, and Terminal Commands.
- Ambiguity detection with targeted clarification questions.
- Voice and text parity.
- Safe execution dispatch with permission and confirmation gates.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

from openjarvis.automation.file_ops import FileOperationResult, SafeFileOperations
from openjarvis.automation.permissions import ActionType, PermissionDecision, PermissionManager
from openjarvis.automation.reminders import ReminderItem, TomReminderService
from openjarvis.automation.task_executor import TaskExecutionResult, TomTaskExecutor
from openjarvis.automation.terminal import CommandExecutor, CommandResult
from openjarvis.situational.temporal import get_current_time, parse_relative_date_query

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class AutomationIntent:
    """Parsed automation intent representation."""

    action_type: str
    target: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    is_ambiguous: bool = False
    clarification_question: str = ""


class AutomationIntentParser:
    """Parses natural language requests into structured automation intents."""

    @staticmethod
    def parse(query: str) -> Optional[AutomationIntent]:
        if not query or not query.strip():
            return None

        text = query.strip()

        # Remove polite prefix: "tom, ", "please ", "can you "
        clean = re.sub(r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?", "", text, flags=re.IGNORECASE).strip()
        low_clean = clean.lower()

        # 1. Ambiguity detection
        if low_clean in ("delete that file", "delete the file", "delete it", "remove the file"):
            return AutomationIntent(
                action_type="file_delete",
                is_ambiguous=True,
                clarification_question="Which file would you like me to delete, boss? Please specify the file name or path.",
            )

        if low_clean in ("fix it", "fix this", "fix the issue"):
            return AutomationIntent(
                action_type="unknown",
                is_ambiguous=True,
                clarification_question="Could you clarify what you would like me to fix, boss? Please provide more details.",
            )

        if low_clean in ("remind me later", "remind me"):
            return AutomationIntent(
                action_type="reminder_create",
                is_ambiguous=True,
                clarification_question="What would you like me to remind you about, and when, boss?",
            )

        if low_clean in ("create a folder", "make a directory", "create directory"):
            return AutomationIntent(
                action_type="dir_create",
                is_ambiguous=True,
                clarification_question="What name should I give the new folder, boss?",
            )

        if low_clean in ("run the update", "run the script", "execute the command"):
            return AutomationIntent(
                action_type="command_exec",
                is_ambiguous=True,
                clarification_question="Which command or script would you like me to execute, boss?",
            )

        # 2. Reminders
        # "remind me every day at 8 AM to <msg>"
        m_daily = re.match(
            r"remind\s+me\s+every\s+day\s+at\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)(?:\s+to|\s+about)?\s+(.+)",
            clean,
            re.IGNORECASE,
        )
        if m_daily:
            time_str = m_daily.group(1).strip()
            msg = m_daily.group(2).strip()
            # Convert 12h to 24h HH:MM
            hh, mm = AutomationIntentParser._parse_time_str(time_str)
            sched_val = f"{hh:02d}:{mm:02d}"
            return AutomationIntent(
                action_type="reminder_create",
                target=msg,
                params={"schedule_type": "daily", "schedule_value": sched_val, "message": msg},
            )

        # "remind me every X hours/minutes to <msg>"
        m_interval = re.match(
            r"remind\s+me\s+every\s+(\d+)\s+(hours?|mins?|minutes?|seconds?)(?:\s+to|\s+about)?\s+(.+)",
            clean,
            re.IGNORECASE,
        )
        if m_interval:
            val = int(m_interval.group(1))
            unit = m_interval.group(2).lower()
            msg = m_interval.group(3).strip()
            multiplier = 1
            if "hour" in unit:
                multiplier = 3600
            elif "min" in unit:
                multiplier = 60
            secs = val * multiplier
            return AutomationIntent(
                action_type="reminder_create",
                target=msg,
                params={"schedule_type": "interval", "schedule_value": str(secs), "message": msg},
            )

        # "remind me in 30 minutes to <msg>" / "remind me to <msg> in 30 minutes"
        m_in = re.match(
            r"remind\s+me\s+(?:to\s+)?(.+?)\s+in\s+(\d+)\s+(mins?|minutes?|hours?|days?|seconds?)",
            clean,
            re.IGNORECASE,
        )
        if m_in:
            msg = m_in.group(1).strip()
            val = int(m_in.group(2))
            unit = m_in.group(3).lower()
            now = datetime.now(timezone.utc)
            delta = timedelta(minutes=val)
            if "hour" in unit:
                delta = timedelta(hours=val)
            elif "day" in unit:
                delta = timedelta(days=val)
            elif "sec" in unit:
                delta = timedelta(seconds=val)
            target_dt = now + delta
            return AutomationIntent(
                action_type="reminder_create",
                target=msg,
                params={"schedule_type": "once", "schedule_value": target_dt.isoformat(), "message": msg},
            )

        m_in_reverse = re.match(
            r"remind\s+me\s+in\s+(\d+)\s+(mins?|minutes?|hours?|days?|seconds?)\s+(?:to\s+)?(.+)",
            clean,
            re.IGNORECASE,
        )
        if m_in_reverse:
            val = int(m_in_reverse.group(1))
            unit = m_in_reverse.group(2).lower()
            msg = m_in_reverse.group(3).strip()
            now = datetime.now(timezone.utc)
            delta = timedelta(minutes=val)
            if "hour" in unit:
                delta = timedelta(hours=val)
            elif "day" in unit:
                delta = timedelta(days=val)
            elif "sec" in unit:
                delta = timedelta(seconds=val)
            target_dt = now + delta
            return AutomationIntent(
                action_type="reminder_create",
                target=msg,
                params={"schedule_type": "once", "schedule_value": target_dt.isoformat(), "message": msg},
            )

        # "show reminders" / "list reminders"
        if re.search(r"\b(?:show|list|get)\s+(?:my\s+)?reminders\b", clean):
            return AutomationIntent(action_type="reminder_list")

        # "cancel reminder <id>"
        m_cancel_rem = re.match(r"cancel\s+reminder\s+([a-zA-Z0-9_-]+)", clean)
        if m_cancel_rem:
            return AutomationIntent(action_type="reminder_cancel", target=m_cancel_rem.group(1))

        # 3. Tasks
        # "show pending tasks" / "show my tasks" / "list tasks"
        if re.search(r"\b(?:show|list|get|what\s+are)\s+(?:my\s+)?(?:pending\s+)?tasks\b", clean):
            return AutomationIntent(action_type="task_list")

        # "add task <prompt> [with priority high/medium/low]" / "create task: <prompt>"
        m_add_task = re.match(r"(?:add|create)\s+task:?\s+(.+)", clean)
        if m_add_task:
            task_raw = m_add_task.group(1).strip()
            prio = "medium"
            if "high priority" in task_raw or "priority high" in task_raw:
                prio = "high"
                task_raw = re.sub(r"\b(?:with\s+)?(?:high\s+priority|priority\s+high)\b", "", task_raw, flags=re.IGNORECASE).strip()
            elif "low priority" in task_raw or "priority low" in task_raw:
                prio = "low"
                task_raw = re.sub(r"\b(?:with\s+)?(?:low\s+priority|priority\s+low)\b", "", task_raw, flags=re.IGNORECASE).strip()
            return AutomationIntent(
                action_type="task_create",
                target=task_raw,
                params={"priority": prio, "prompt": task_raw},
            )

        # "complete task <id>" / "mark task <id> as done"
        m_done_task = re.match(r"(?:complete|finish|mark)\s+task\s+([a-zA-Z0-9_-]+)(?:\s+as\s+done)?", clean)
        if m_done_task:
            return AutomationIntent(action_type="task_complete", target=m_done_task.group(1))

        # "cancel task <id>"
        m_cancel_task = re.match(r"cancel\s+task\s+([a-zA-Z0-9_-]+)", clean)
        if m_cancel_task:
            return AutomationIntent(action_type="task_cancel", target=m_cancel_task.group(1))

        # "run task <id>" / "execute task <id>"
        m_exec_task = re.match(r"(?:run|execute)\s+task\s+([a-zA-Z0-9_-]+)", clean)
        if m_exec_task:
            return AutomationIntent(action_type="task_exec", target=m_exec_task.group(1))

        # 4. Local File Operations
        # "list the files in [my] <folder>" / "list files in <folder>"
        m_list_dir = re.match(r"(?:list|show)(?:\s+the)?\s+files\s+in\s+(?:my\s+)?(.+)", clean)
        if m_list_dir:
            dir_name = m_list_dir.group(1).strip().strip("'\"")
            # Convert "downloads folder" to "~/Downloads"
            dir_resolved = AutomationIntentParser._normalize_folder_name(dir_name)
            return AutomationIntent(action_type="file_list", target=dir_resolved)

        # "create a folder called <name>" / "make directory <name>"
        m_mkdir = re.match(r"(?:create|make)\s+(?:a\s+)?(?:folder|directory)(?:\s+called)?\s+(.+)", clean)
        if m_mkdir:
            folder_name = m_mkdir.group(1).strip().strip("'\"")
            return AutomationIntent(action_type="dir_create", target=folder_name)

        # "read [the] file <path>"
        m_read_file = re.match(r"read(?:\s+the)?\s+file\s+(.+)", clean)
        if m_read_file:
            fpath = m_read_file.group(1).strip().strip("'\"")
            return AutomationIntent(action_type="file_read", target=fpath)

        # "delete [the] file <path>"
        m_del_file = re.match(r"delete(?:\s+the)?\s+file\s+(.+)", clean)
        if m_del_file:
            fpath = m_del_file.group(1).strip().strip("'\"")
            return AutomationIntent(action_type="file_delete", target=fpath)

        # "create [the] file <path> with content <content>"
        m_write_file = re.match(r"create(?:\s+the)?\s+file\s+(.+?)\s+with\s+content\s+(.+)", clean)
        if m_write_file:
            fpath = m_write_file.group(1).strip().strip("'\"")
            content = m_write_file.group(2).strip()
            return AutomationIntent(
                action_type="file_write",
                target=fpath,
                params={"content": content, "mode": "write"},
            )

        # 5. Terminal execution
        # "run command: <cmd>" / "execute command: <cmd>" / "run <cmd>"
        m_cmd = re.match(r"(?:run|execute)\s+command:?\s+(.+)", clean)
        if m_cmd:
            cmd_text = m_cmd.group(1).strip()
            return AutomationIntent(action_type="command_exec", target=cmd_text)

        # Not recognized as direct automation command
        return None

    @staticmethod
    def _parse_time_str(time_str: str) -> tuple[int, int]:
        """Convert '8 AM', '8:30 PM', '14:00' to (hour, minute)."""
        time_clean = time_str.strip().lower()
        is_pm = "pm" in time_clean
        is_am = "am" in time_clean
        num_part = re.sub(r"[^\d:]", "", time_clean)
        parts = num_part.split(":")
        hh = int(parts[0])
        mm = int(parts[1]) if len(parts) > 1 else 0

        if is_pm and hh < 12:
            hh += 12
        elif is_am and hh == 12:
            hh = 0
        return hh, mm

    @staticmethod
    def _normalize_folder_name(folder: str) -> str:
        """Map common folder descriptions to actual paths."""
        low = folder.lower().strip()
        low = re.sub(r"\s+(?:folder|directory)$", "", low).strip()
        home = str(Path.home())

        if low in ("downloads", "download"):
            return f"{home}/Downloads"
        if low in ("documents", "document"):
            return f"{home}/Documents"
        if low in ("desktop",):
            return f"{home}/Desktop"
        if low in ("pictures", "photos"):
            return f"{home}/Pictures"
        if low in ("music",):
            return f"{home}/Music"
        if low in ("videos",):
            return f"{home}/Videos"
        if low in ("projects", "project"):
            return f"{home}/Projects" if Path(f"{home}/Projects").exists() else str(Path.cwd())
        return folder


class AutomationEngine:
    """Dispatches automation commands, enforcing safety, permissions, and feedback."""

    def __init__(
        self,
        reminder_service: Optional[TomReminderService] = None,
        task_executor: Optional[TomTaskExecutor] = None,
        file_ops: Optional[SafeFileOperations] = None,
        command_executor: Optional[CommandExecutor] = None,
        permission_manager: Optional[PermissionManager] = None,
    ) -> None:
        self.permission_mgr = permission_manager or PermissionManager()
        self.reminders = reminder_service or TomReminderService()
        self.tasks = task_executor or TomTaskExecutor(permission_manager=self.permission_mgr)
        self.files = file_ops or SafeFileOperations(permission_manager=self.permission_mgr)
        self.commands = command_executor or CommandExecutor(permission_manager=self.permission_mgr)

    def close(self) -> None:
        """Close managed services."""
        if hasattr(self, "reminders") and self.reminders:
            self.reminders.close()
        if hasattr(self, "tasks") and self.tasks:
            self.tasks.close()

    def process_query(
        self,
        query: str,
        confirm: bool = False,
        confirm_callback: Optional[Callable[[str], bool]] = None,
    ) -> Optional[str]:
        """Parse and execute a query if it matches an automation intent.

        Returns string response if handled, or None if the query should go to LLM.
        """
        intent = AutomationIntentParser.parse(query)
        if intent is None:
            return None

        # Handle ambiguous intents directly
        if intent.is_ambiguous:
            return intent.clarification_question

        # Execute intent
        return self.execute_intent(intent, confirm=confirm, confirm_callback=confirm_callback)

    def execute_intent(
        self,
        intent: AutomationIntent,
        confirm: bool = False,
        confirm_callback: Optional[Callable[[str], bool]] = None,
    ) -> str:
        """Execute a parsed intent safely."""
        act = intent.action_type

        # 1. Reminders
        if act == "reminder_create":
            sched_type = intent.params.get("schedule_type", "once")
            sched_val = intent.params.get("schedule_value", "")
            msg = intent.params.get("message", intent.target)
            try:
                item = self.reminders.create_reminder(
                    message=msg,
                    schedule_type=sched_type,
                    schedule_value=sched_val,
                )
                if sched_type == "daily":
                    return f"Reminder set, boss: I'll remind you every day at {sched_val} to {msg}."
                if sched_type == "interval":
                    mins = int(float(sched_val) / 60)
                    return f"Reminder set, boss: I'll remind you every {mins} minutes to {msg}."
                return f"Reminder set, boss: '{msg}' scheduled for {item.remind_at_iso}."
            except Exception as exc:
                return f"Could not create reminder, boss: {exc}"

        if act == "reminder_list":
            items = self.reminders.list_reminders(status="active")
            if not items:
                return "You have no active reminders scheduled, boss."
            lines = [f"You have {len(items)} active reminder(s), boss:"]
            for idx, r in enumerate(items, 1):
                lines.append(f"{idx}. '{r.message}' [{r.schedule_type}: {r.remind_at_iso}] (ID: {r.id})")
            return "\n".join(lines)

        if act == "reminder_cancel":
            ok = self.reminders.cancel_reminder(intent.target)
            if ok:
                return f"Reminder '{intent.target}' has been cancelled, boss."
            return f"Could not find reminder '{intent.target}', boss."

        # 2. Tasks
        if act == "task_list":
            raw_tasks = self.tasks.list_tasks(status="active")
            if not raw_tasks:
                return "You have no active tasks pending, boss."
            lines = [f"You have {len(raw_tasks)} pending task(s), boss:"]
            for idx, t in enumerate(raw_tasks, 1):
                prio = t.get("metadata", {}).get("priority", "medium") if isinstance(t.get("metadata"), dict) else "medium"
                lines.append(f"{idx}. '{t['prompt']}' [{prio.capitalize()}] (ID: {t['id']})")
            return "\n".join(lines)

        if act == "task_create":
            prompt = intent.params.get("prompt", intent.target)
            prio = intent.params.get("priority", "medium")
            tid = self.tasks.create_task(prompt=prompt, priority=prio)
            return f"Task created, boss: '{prompt}' [{prio.upper()}] (ID: {tid})."

        if act == "task_complete":
            ok = self.tasks.complete_task(intent.target)
            if ok:
                return f"Marked task '{intent.target}' as completed, boss."
            return f"Task '{intent.target}' was not found, boss."

        if act == "task_cancel":
            ok = self.tasks.cancel_task(intent.target)
            if ok:
                return f"Cancelled task '{intent.target}', boss."
            return f"Task '{intent.target}' was not found, boss."

        if act == "task_exec":
            res = self.tasks.execute_task(intent.target, confirm=confirm, confirm_callback=confirm_callback)
            if res.success:
                return f"Task '{intent.target}' executed successfully in {res.duration_seconds}s, boss:\n{res.result}"
            return f"Task '{intent.target}' failed to execute, boss: {res.error}"

        # 3. Local Files
        if act == "file_list":
            res_list = self.files.list_directory(intent.target)
            if not res_list.success:
                return f"Could not list directory, boss: {res_list.error}"
            if not res_list.entries:
                return f"Folder '{intent.target}' is empty, boss."
            entries_preview = []
            for e in res_list.entries[:15]:
                kind = "[DIR]" if e["is_dir"] else "[FILE]"
                size = f" ({e['size_bytes']} bytes)" if e["size_bytes"] is not None else ""
                entries_preview.append(f"- {kind} {e['name']}{size}")
            extra = f"\n... and {len(res_list.entries) - 15} more items." if len(res_list.entries) > 15 else ""
            return f"Contents of '{intent.target}' ({len(res_list.entries)} items), boss:\n" + "\n".join(entries_preview) + extra

        if act == "dir_create":
            res_mkdir = self.files.create_directory(intent.target)
            if res_mkdir.success:
                return f"{res_mkdir.message}, boss."
            return f"Could not create directory, boss: {res_mkdir.error}"

        if act == "file_read":
            res_read = self.files.read_file(intent.target)
            if not res_read.success:
                return f"Could not read file, boss: {res_read.error}"
            lines = res_read.content.splitlines()
            preview = "\n".join(lines[:20])
            extra = f"\n... ({len(lines) - 20} more lines)" if len(lines) > 20 else ""
            return f"File '{intent.target}', boss:\n```\n{preview}{extra}\n```"

        if act == "file_write":
            res_write = self.files.write_file(
                target_file=intent.target,
                content=intent.params.get("content", ""),
                mode=intent.params.get("mode", "write"),
                overwrite=confirm,
                confirm_callback=confirm_callback,
            )
            if res_write.success:
                return f"{res_write.message}, boss."
            return f"Could not write file, boss: {res_write.error}"

        if act == "file_delete":
            res_del = self.files.delete_file(
                target_file=intent.target,
                confirm=confirm,
                confirm_callback=confirm_callback,
            )
            if res_del.success:
                return f"{res_del.message}, boss."
            return f"File deletion could not proceed, boss: {res_del.error}"

        # 4. Command execution
        if act == "command_exec":
            cmd_res = self.commands.execute(
                cmd_line=intent.target,
                confirm=confirm,
                confirm_callback=confirm_callback,
            )
            if cmd_res.success:
                output = cmd_res.stdout.strip() or "(no stdout output)"
                return f"Command completed successfully, boss:\n```\n{output}\n```"
            return f"Command execution failed (code {cmd_res.returncode}), boss:\n{cmd_res.error}"

        return "I could not process that automation request, boss."


# Singleton instance
_GLOBAL_AUTOMATION: Optional[AutomationEngine] = None


def get_automation_engine() -> AutomationEngine:
    """Return the global AutomationEngine instance."""
    global _GLOBAL_AUTOMATION
    if _GLOBAL_AUTOMATION is None:
        _GLOBAL_AUTOMATION = AutomationEngine()
    return _GLOBAL_AUTOMATION


__all__ = [
    "AutomationEngine",
    "AutomationIntent",
    "AutomationIntentParser",
    "get_automation_engine",
]
