"""Unified situational awareness and reasoning engine for Tom.

Combines:
- Temporal awareness (system clock, timezones, relative dates)
- System awareness (CPU, RAM, disk, battery, network, processes)
- Task and deadline awareness (pending, upcoming, overdue)
- Project continuity (ongoing projects, progress, decisions, next steps)

Provides:
- Compact prompt injection blocks (<250 tokens) to preserve context budget
- Deterministic situational reasoning for instant, accurate answers
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Dict, Optional

from openjarvis.memory import TomMemory, get_tom_memory
from openjarvis.situational.projects import TomProjectManager
from openjarvis.situational.system_info import format_system_summary, get_system_health
from openjarvis.situational.tasks import TomTaskManager
from openjarvis.situational.temporal import (
    get_current_time,
    get_relative_date,
    get_temporal_context_summary,
    parse_relative_date_query,
)

logger = logging.getLogger(__name__)


class SituationalEngine:
    """Central engine coordinating Tom's temporal, task, system, and project context."""

    def __init__(
        self,
        memory: Optional[TomMemory] = None,
        task_manager: Optional[TomTaskManager] = None,
        project_manager: Optional[TomProjectManager] = None,
    ) -> None:
        self.memory = memory or get_tom_memory()
        self.task_mgr = task_manager or TomTaskManager()
        self.proj_mgr = project_manager or TomProjectManager(memory=self.memory)
        self._ensure_default_project_seeded()

    def _ensure_default_project_seeded(self) -> None:
        """Seed or update initial Tom project memory if none exists."""
        try:
            curr = self.proj_mgr.get_project("tom")
            if not curr:
                self.proj_mgr.update_project(
                    name="Tom",
                    objective="Personal local voice AI assistant and second brain",
                    tech_stack="Python 3.13, Ollama (qwen2.5:3b), Faster-Whisper, Kokoro TTS",
                    progress="Phase 4 completed (persistent SQLite+FTS5 long-term memory); Phase 5 underway",
                    decisions="Local SQLite for zero external dependencies; tiny.en STT model; sentence-streaming TTS",
                    blockers="None currently",
                    next_steps="Implement and verify Phase 5 situational awareness and temporal context",
                )
        except Exception as exc:
            logger.debug("Could not seed default project status: %s", exc)

    def close(self) -> None:
        """Close managed subsystem resources."""
        if hasattr(self, "task_mgr") and self.task_mgr:
            self.task_mgr.close()
        if hasattr(self, "memory") and self.memory:
            self.memory.close()

    def build_situational_context(self, max_tokens: int = 250) -> str:
        """Construct a dense, structured context block for model prompt injection."""
        lines = ["## Current Situational Context:"]

        # 1. Temporal context
        now = get_current_time()
        tom = get_relative_date(1)
        yest = get_relative_date(-1)
        lines.append(f"- Time & Date: {now.formatted} ({now.utc_offset})")
        lines.append(
            f"- Temporal Anchors: Today is {now.day_of_week}; Tomorrow is {tom.day_of_week} ({tom.date_str}); "
            f"Yesterday was {yest.day_of_week} ({yest.date_str})."
        )

        # 2. Project context
        projs = self.proj_mgr.list_projects()
        if projs:
            p = projs[0]
            nxt = f" Next step: {p.next_steps}" if p.next_steps else ""
            lines.append(f"- Active Project: {p.name} (Progress: {p.progress}.{nxt})")

        # 3. Task context
        pending = self.task_mgr.get_pending_tasks()
        overdue = [t for t in pending if t.is_overdue]
        if pending:
            prio_high = [t for t in pending if t.priority == "high"]
            overdue_str = f", {len(overdue)} OVERDUE" if overdue else ""
            top_task = pending[0]
            due_str = f" due {top_task.due_relative}" if top_task.deadline else ""
            lines.append(
                f"- Tasks & Deadlines: {len(pending)} pending ({len(prio_high)} high priority{overdue_str}). "
                f"Next: '{top_task.prompt[:40]}'{due_str}."
            )
        else:
            lines.append("- Tasks & Deadlines: No pending tasks.")

        # 3b. Active Reminders
        try:
            from openjarvis.automation.reminders import TomReminderService

            rems = TomReminderService(store=self.task_mgr._store).list_reminders(status="active")
            if rems:
                lines.append(f"- Reminders: {len(rems)} active (Next: '{rems[0].message[:30]}').")
        except Exception:
            pass

        # 4. System health
        sys_str = format_system_summary()
        lines.append(f"- {sys_str}")

        lines.append("\nUse this current state to answer accurately without inventing timestamps, tasks, or system metrics.")
        return "\n".join(lines)

    def answer_situational_query(
        self,
        query: str,
        confirm: bool = False,
        confirm_callback: Optional[Callable[[str], bool]] = None,
    ) -> Optional[str]:
        """Provide deterministic direct answers to common situational and automation questions.

        Returns string response if matched, or None if the query should be handled by LLM.
        """
        if not query:
            return None

        low = query.lower().strip()
        now = get_current_time()

        # 0. Check automation actions & intents first (reminders, tasks, files, commands, ambiguity)
        try:
            from openjarvis.automation.intent import get_automation_engine

            auto_res = get_automation_engine().process_query(
                query,
                confirm=confirm,
                confirm_callback=confirm_callback,
            )
            if auto_res is not None:
                return auto_res
        except Exception as _exc:
            logger.debug("Automation query processing error: %s", _exc)

        # 1. Time & Date queries
        if re.search(r"\b(?:what(?:'s|\s+is)\s+the\s+time|what\s+time\s+is\s+it|current\s+time)\b", low):
            return f"It is currently {now.time_str} {now.timezone_name} ({now.day_of_week}), boss."

        if re.search(r"\b(?:what(?:'s|\s+is)\s+today(?:'s)?\s+date|what\s+date\s+is\s+today|today(?:'s)?\s+date)\b", low):
            return f"Today is {now.day_of_week}, {now.formatted.split()[1]} {now.date_str.split('-')[2]}, {now.date_str.split('-')[0]} ({now.timezone_name}), boss."

        if re.search(r"\b(?:what\s+day\s+is\s+today|what\s+day\s+is\s+it)\b", low):
            return f"Today is {now.day_of_week}, boss."

        # 2. Tomorrow / Yesterday queries
        if re.search(r"\b(?:what\s+day\s+is\s+tomorrow|what\s+is\s+tomorrow(?:'s)?\s+date)\b", low):
            tom = get_relative_date(1)
            return f"Tomorrow is {tom.day_of_week}, {tom.date_str}, boss."

        if re.search(r"\b(?:what\s+day\s+was\s+yesterday|what\s+was\s+yesterday(?:'s)?\s+date)\b", low):
            yest = get_relative_date(-1)
            return f"Yesterday was {yest.day_of_week}, {yest.date_str}, boss."

        # 3. Project status ("Where did we stop with Tom?")
        if re.search(r"\b(?:where\s+did\s+we\s+stop(?:\s+with\s+\w+)?|what(?:\s+is|\s*'s)\s+(?:the\s+)?status\s+of\s+tom)\b", low):
            proj_name = "tom"
            m = re.search(r"with\s+([a-zA-Z0-9_-]+)", low)
            if m:
                proj_name = m.group(1)
            return self.proj_mgr.answer_where_we_stopped(proj_name)

        # 4. Next task / "What should I work on next?"
        if re.search(r"\b(?:what\s+should\s+i\s+work\s+on\s+next|what(?:\s+is|\s*'s)\s+next|what\s+should\s+we\s+do\s+next)\b", low):
            pending = self.task_mgr.get_pending_tasks()
            overdue = [t for t in pending if t.is_overdue]
            proj = self.proj_mgr.get_project("tom")

            resp_lines = ["Here is what I recommend focusing on, boss:"]
            if overdue:
                resp_lines.append(f"1. OVERDUE Task: '{overdue[0].prompt}' ({overdue[0].due_relative})")
            elif pending:
                resp_lines.append(f"1. Priority Task: '{pending[0].prompt}' [{pending[0].priority.capitalize()}]")

            if proj and proj.next_steps:
                resp_lines.append(f"2. Project Next Step ({proj.name}): {proj.next_steps}")

            if len(resp_lines) == 1:
                resp_lines.append("No active tasks or blockers recorded. You're clear to start a new initiative.")

            return "\n".join(resp_lines)

        # 5. Commitments / "What is happening tomorrow?"
        if re.search(r"\b(?:what(?:\s+is|\s*'s)\s+happening\s+tomorrow|what\s+do\s+i\s+have\s+tomorrow|schedule\s+for\s+tomorrow)\b", low):
            tom_date = get_relative_date(1).date_str
            matching_tasks = [t for t in self.task_mgr.get_pending_tasks() if t.deadline and t.deadline.startswith(tom_date)]
            if matching_tasks:
                items = [f"- {t.prompt} [{t.priority.capitalize()}]" for t in matching_tasks]
                return f"You have {len(matching_tasks)} commitment(s) scheduled for tomorrow, boss:\n" + "\n".join(items)
            return "You have no scheduled tasks or commitments logged for tomorrow, boss. Clear calendar."

        # 6. System health query
        if re.search(r"\b(?:how\s+is\s+my\s+system\s+doing|system\s+status|check\s+(?:the\s+)?system|how\s+is\s+the\s+laptop)\b", low):
            h = get_system_health()
            alert = ""
            if h.ram_percent > 85.0:
                alert = "\nWarning: RAM usage is above 85%. Consider closing unused background apps."
            elif h.cpu_percent > 90.0:
                alert = "\nWarning: High CPU load detected."

            return (
                f"System health report, boss:\n"
                f"- OS: {h.os_name} ({h.architecture})\n"
                f"- CPU: {h.cpu_percent}% usage ({h.cpu_count} cores)\n"
                f"- Memory: {h.ram_used_gb}/{h.ram_total_gb} GB ({h.ram_percent}%)\n"
                f"- Disk: {h.disk_free_gb} GB free ({h.disk_percent}% used)\n"
                f"- Battery: {h.battery_status_str}\n"
                f"- Network: {'Connected' if h.network_connected else 'Disconnected'}"
                f"{alert}"
            )

        # 7. CPU / RAM specific queries
        if re.search(r"\b(?:what(?:\s+is|\s*'s)\s+my\s+(?:cpu|ram|memory)\s+usage|check\s+(?:cpu|ram|memory))\b", low):
            h = get_system_health()
            return f"CPU: {h.cpu_percent}%, Memory: {h.ram_used_gb}/{h.ram_total_gb} GB ({h.ram_percent}%), boss."

        return None


# Global singleton instance
_GLOBAL_ENGINE: Optional[SituationalEngine] = None


def get_situational_engine() -> SituationalEngine:
    """Return the global SituationalEngine instance."""
    global _GLOBAL_ENGINE
    if _GLOBAL_ENGINE is None:
        _GLOBAL_ENGINE = SituationalEngine()
    return _GLOBAL_ENGINE


__all__ = [
    "SituationalEngine",
    "get_situational_engine",
]
