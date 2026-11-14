"""Tom Phase 6: Task Execution & Local Automation module.

Exports:
- Reminders: TomReminderService, ReminderItem, Notification
- Task Execution: TomTaskExecutor, TaskExecutionResult
- Safe File Operations: SafeFileOperations, FileOperationResult
- Controlled Terminal: CommandExecutor, CommandResult, ALLOWED_COMMANDS
- Permissions & Confirmation: PermissionManager, ActionTier, ActionType, PermissionDecision
- Automation Intents & Engine: AutomationEngine, AutomationIntent, AutomationIntentParser, get_automation_engine
"""

from openjarvis.automation.file_ops import FileOperationResult, SafeFileOperations
from openjarvis.automation.intent import (
    AutomationEngine,
    AutomationIntent,
    AutomationIntentParser,
    get_automation_engine,
)
from openjarvis.automation.permissions import (
    ActionTier,
    ActionType,
    PermissionDecision,
    PermissionManager,
)
from openjarvis.automation.reminders import (
    Notification,
    ReminderItem,
    TomReminderService,
)
from openjarvis.automation.task_executor import (
    TaskExecutionResult,
    TomTaskExecutor,
)
from openjarvis.automation.terminal import (
    ALLOWED_COMMANDS,
    CommandExecutor,
    CommandResult,
)

__all__ = [
    "ALLOWED_COMMANDS",
    "ActionTier",
    "ActionType",
    "AutomationEngine",
    "AutomationIntent",
    "AutomationIntentParser",
    "CommandExecutor",
    "CommandResult",
    "FileOperationResult",
    "Notification",
    "PermissionDecision",
    "PermissionManager",
    "ReminderItem",
    "SafeFileOperations",
    "TaskExecutionResult",
    "TomReminderService",
    "TomTaskExecutor",
    "get_automation_engine",
]
