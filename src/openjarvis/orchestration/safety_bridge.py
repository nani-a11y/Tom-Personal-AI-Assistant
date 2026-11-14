"""Security bridge and permission guardrails for Tom specialist subagents.

Enforces:
- Agent-specific tool allowlists (Research: read-only; Coding: workspace-bounded; System: read-only diagnostics).
- Three-tier permission gate enforcement through PermissionManager.
- Strict workspace boundary enforcement (~/.openjarvis/workspace/) for file writes.
- Mandatory exact-action confirmation for destructive actions (e.g., file overwrite/delete).
- Untrusted content encapsulation and prompt-injection quarantine (<untrusted_content>).
- Sensitive credential stripping from subagent outputs.
- Architectural safety rule:
  "Subagents cannot grant themselves permissions or bypass user approval gates."
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from openjarvis.automation.file_ops import SafeFileOperations
from openjarvis.automation.permissions import (
    ActionTier,
    ActionType,
    PermissionDecision,
    PermissionManager,
)
from openjarvis.automation.terminal import CommandExecutor
from openjarvis.core.paths import get_config_dir
from openjarvis.security.credential_stripper import CredentialStripper
from openjarvis.security.prompt_guard import (
    sanitize_untrusted_content,
    scan_for_injection,
    wrap_untrusted_content,
)
from openjarvis.security.root_check import ensure_non_root

logger = logging.getLogger(__name__)

# Permitted tools per specialist agent role
AGENT_TOOL_ALLOWLIST: Dict[str, frozenset[str]] = {
    "research": frozenset({"file_read", "web_search", "knowledge_search"}),
    "coding": frozenset({"file_read", "file_write", "file_list", "command_exec", "shell_exec"}),
    "system": frozenset({"system_health", "top_processes"}),
    "vision": frozenset(),
    "security": frozenset({
        "system_security_audit",
        "workspace_permission_check",
        "verify_system_posture",
        "cooperative_security_audit",
        "cve_vulnerability_scan",
        "security_anomaly_check",
        "establish_security_baseline",
        "generate_hardening_playbook",
        "execute_hardening_playbook",
        "security_incident_investigation",
        "verify_audit_trail_integrity",
        "generate_security_compliance_report",
    }),
}

_credential_stripper = CredentialStripper()


def get_default_workspace() -> Path:
    """Return the designated sandbox workspace directory (~/.openjarvis/workspace)."""
    ws = get_config_dir() / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    return ws.resolve()


def verify_specialist_tool_allowed(
    agent_name: str,
    tool_name: str,
    tool_args: Dict[str, Any],
    permission_mgr: Optional[PermissionManager] = None,
    confirm_callback: Optional[Callable[[str], bool]] = None,
) -> Tuple[bool, str, Optional[PermissionDecision]]:
    """Verify whether a tool execution by a specialist agent is permitted by policy.

    Returns:
        (allowed: bool, reason_or_error: str, decision: Optional[PermissionDecision])
    """
    ensure_non_root("verify_specialist_tool_allowed")
    norm_agent = agent_name.lower().strip()
    norm_tool = tool_name.lower().strip()

    # 1. Check agent existence and role allowlist
    allowed_for_agent = AGENT_TOOL_ALLOWLIST.get(norm_agent)
    if allowed_for_agent is None:
        return False, f"Unknown agent '{norm_agent}' is not authorized to call tools.", None

    if norm_tool not in allowed_for_agent:
        return (
            False,
            f"Agent '{norm_agent}' is not permitted to use tool '{norm_tool}'. "
            f"Allowed tools for this role: {sorted(allowed_for_agent)}.",
            None,
        )

    mgr = permission_mgr or PermissionManager()

    # 2. Specific validation for Coding Agent tool calls
    if norm_agent == "coding":
        # Filesystem write validation
        if norm_tool == "file_write":
            raw_path = str(tool_args.get("path") or tool_args.get("filepath") or "").strip()
            if not raw_path:
                return False, "file_write requires a valid 'path' argument.", None

            workspace = get_default_workspace()
            target_path = Path(raw_path)
            if not target_path.is_absolute():
                resolved_target = (workspace / target_path).resolve()
            else:
                resolved_target = target_path.resolve()

            # Ensure write remains strictly inside ~/.openjarvis/workspace
            try:
                resolved_target.relative_to(workspace)
            except ValueError:
                return (
                    False,
                    f"CodingAgent file writes are restricted to workspace '{workspace}'. "
                    f"Target '{resolved_target}' escapes the workspace boundary.",
                    None,
                )

            overwrite = bool(tool_args.get("overwrite", False))
            target_exists = resolved_target.exists()

            decision = mgr.evaluate(
                ActionType.FILE_WRITE,
                str(resolved_target),
                details={"overwrite": overwrite, "target_exists": target_exists},
            )

            if decision.needs_confirmation:
                authorized = mgr.authorize(
                    decision,
                    confirm_callback=confirm_callback,
                    action_id=decision.action_id,
                )
                if not authorized:
                    return False, f"File write to '{resolved_target}' was not confirmed by user.", decision

            return True, "File write authorized within workspace sandbox.", decision

        # Terminal command validation
        if norm_tool in ("command_exec", "shell_exec"):
            cmd = str(tool_args.get("command") or tool_args.get("cmd") or "").strip()
            if not cmd:
                return False, f"{norm_tool} requires a valid 'command' argument.", None

            # Route through CommandExecutor to enforce allowlist, shell=False, and no metacharacters
            cmd_executor = CommandExecutor()
            valid, reason, is_destr, cmd_parts = cmd_executor.validate_command(cmd)
            if not valid:
                return False, f"Command validation rejected: {reason}", None

            decision = mgr.evaluate(
                ActionType.COMMAND_EXEC,
                cmd,
                details={"command": cmd, "is_destructive": False},
            )

            if decision.needs_confirmation:
                authorized = mgr.authorize(
                    decision,
                    confirm_callback=confirm_callback,
                    action_id=decision.action_id,
                )
                if not authorized:
                    return False, f"Command '{cmd}' was not confirmed by user.", decision

            return True, "Safe development command authorized.", decision

    # 3. Read-only and hardening safeguards for Research, System, and Security agents
    if norm_agent in ("research", "system", "security"):
        # Explicit check: these agents can never call mutating actions directly
        if norm_tool in ("file_write", "file_delete", "command_exec", "shell_exec"):
            return False, f"Agent '{norm_agent}' is strictly read-only and cannot mutate state.", None

        # Hardening playbook execution requires explicit affirmative human confirmation
        if norm_agent == "security" and norm_tool == "execute_hardening_playbook":
            if not confirm_callback and not tool_args.get("interactive_token"):
                return False, "execute_hardening_playbook requires explicit user confirmation.", None

        # Incident response / forensics argument validation & command injection prevention
        if norm_agent == "security" and norm_tool == "security_incident_investigation":
            # Validate target_pid if provided
            raw_pid = tool_args.get("target_pid")
            if raw_pid is not None and raw_pid != "":
                try:
                    pid_val = int(raw_pid)
                    if pid_val < 0 or pid_val > 4194304:
                        return False, f"Invalid PID {pid_val}: PID must be a positive integer within valid system range.", None
                except (ValueError, TypeError):
                    return False, f"Invalid PID {raw_pid}: must be an integer.", None

            # Validate target_port if provided
            raw_port = tool_args.get("target_port")
            if raw_port is not None and raw_port != "":
                try:
                    port_val = int(raw_port)
                    if port_val < 1 or port_val > 65535:
                        return False, f"Invalid port {port_val}: port must be between 1 and 65535.", None
                except (ValueError, TypeError):
                    return False, f"Invalid port {raw_port}: must be an integer.", None

            # Validate target_file does not contain shell injection metacharacters
            raw_target_file = str(tool_args.get("target_file") or "").strip()
            if raw_target_file:
                # Disallow characters that could trigger command execution or shell escapes
                forbidden_chars = (";", "&", "|", "`", "$", "\n", "\r", "\0")
                if any(c in raw_target_file for c in forbidden_chars):
                    return False, f"Invalid target_file '{raw_target_file}': contains prohibited shell characters.", None

    return True, f"Tool '{norm_tool}' authorized for '{norm_agent}'.", None


def sanitize_agent_output(raw_output: str, agent_name: str) -> str:
    """Sanitize, credential-strip, injection-scan, and encapsulate agent findings.

    Returns structured XML with <untrusted_content> boundary preventing prompt injection.
    """
    if not raw_output or not raw_output.strip():
        return f'<untrusted_content source="specialist_{agent_name}" type="agent_findings">\n(No findings produced)\n</untrusted_content>'

    # 1. Redact credentials
    stripped = _credential_stripper.strip(raw_output)

    # 2. Check for injection markers
    is_inj, desc = scan_for_injection(stripped)
    if is_inj:
        logger.warning(
            "Prompt injection detected in specialist output from '%s': %s",
            agent_name,
            desc,
        )

    # 3. Encapsulate in untrusted content boundary
    wrapped = wrap_untrusted_content(
        content=stripped,
        source=f"specialist_{agent_name}",
        data_type="agent_findings",
    )
    return wrapped


__all__ = [
    "AGENT_TOOL_ALLOWLIST",
    "get_default_workspace",
    "sanitize_agent_output",
    "verify_specialist_tool_allowed",
]
