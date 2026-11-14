"""Tom's Situational Awareness and Temporal Context subsystem.

Combines:
- Temporal Awareness: system clock, timezones, relative dates, deadlines.
- System Awareness: CPU, RAM, disk, battery, network, processes.
- Task Awareness: pending, upcoming, overdue tasks via SchedulerStore.
- Project Continuity: ongoing projects, progress, decisions, blockers.
- Unified Reasoning Engine: compact context injection and deterministic answers.
"""

from __future__ import annotations

from openjarvis.situational.awareness import SituationalEngine, get_situational_engine
from openjarvis.situational.projects import ProjectStatus, TomProjectManager
from openjarvis.situational.system_info import (
    SystemHealth,
    check_network_connectivity,
    format_system_summary,
    get_os_release_name,
    get_system_health,
    get_top_processes,
)
from openjarvis.situational.tasks import TaskItem, TomTaskManager
from openjarvis.situational.temporal import (
    DateTimeInfo,
    format_time_difference,
    get_current_time,
    get_relative_date,
    get_temporal_context_summary,
    parse_relative_date_query,
)

__all__ = [
    "DateTimeInfo",
    "ProjectStatus",
    "SituationalEngine",
    "SystemHealth",
    "TaskItem",
    "TomProjectManager",
    "TomTaskManager",
    "check_network_connectivity",
    "format_system_summary",
    "format_time_difference",
    "get_current_time",
    "get_os_release_name",
    "get_relative_date",
    "get_situational_engine",
    "get_system_health",
    "get_temporal_context_summary",
    "get_top_processes",
    "parse_relative_date_query",
]
