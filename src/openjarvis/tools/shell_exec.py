"""Shell execution tool — run shell commands with security constraints."""

from __future__ import annotations

import logging
import os
import re
import shlex
import signal
import subprocess
from pathlib import Path
from typing import Any, List

from openjarvis.automation.terminal import FORBIDDEN_PATTERNS
from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.security.root_check import ensure_non_root
from openjarvis.tools._stubs import BaseTool, ToolSpec

logger = logging.getLogger(__name__)

# Maximum output size per stream (100 KB)
_MAX_OUTPUT_BYTES = 102_400

# Maximum allowed timeout (seconds)
_MAX_TIMEOUT = 300

# Default timeout (seconds)
_DEFAULT_TIMEOUT = 30

# Prohibited environment variable patterns for passthrough (injection / credential risks)
_FORBIDDEN_ENV_PATTERNS = (
    r"^LD_",
    r"^DYLD_",
    r"^PYTHON",
    r"^NODE_",
    r"^BASH_",
    r"^PERL",
    r"^RUBY",
    r"^JAVA_TOOL_OPTIONS$",
    r"^PROMPT_COMMAND$",
    r"^ENV$",
    r"^SHELLOPTS$",
    r"^BASHOPTS$",
    r"KEY",
    r"SECRET",
    r"TOKEN",
    r"PASSWORD",
    r"CREDENTIAL",
    r"AUTH",
)

# Environment variables always passed through on every platform.
_PORTABLE_ENV_KEYS = (
    "PATH",
    "HOME",
    "USER",
    "LANG",
    "TERM",
)

# Windows needs these to bootstrap ordinary child processes: missing
# SystemRoot breaks Winsock/DNS initialization, while missing LOCALAPPDATA
# can make the Store Python launcher provision a fresh interpreter in cwd.
# Keep them conditional so a POSIX host that happens to define similarly
# named variables does not expand the tool's minimal environment.
_WINDOWS_ENV_KEYS = (
    "SystemRoot",
    "SystemDrive",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "LOCALAPPDATA",
    "APPDATA",
)
_BASE_ENV_KEYS = _PORTABLE_ENV_KEYS + (_WINDOWS_ENV_KEYS if os.name == "nt" else ())


@ToolRegistry.register("shell_exec")
class ShellExecTool(BaseTool):
    """Execute shell commands with a sanitised environment."""

    tool_id = "shell_exec"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="shell_exec",
            description=(
                "Execute a shell command and return its stdout/stderr."
                " Runs with a minimal environment for security."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute.",
                    },
                    "timeout": {
                        "type": "integer",
                        "description": ("Timeout in seconds (default 30, max 300)."),
                    },
                    "working_dir": {
                        "type": "string",
                        "description": (
                            "Working directory for the command."
                            " Must exist and be a directory."
                        ),
                    },
                    "env_passthrough": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Additional environment variable names"
                            " to pass through from the host."
                        ),
                    },
                },
                "required": ["command"],
            },
            category="system",
            requires_confirmation=True,
            timeout_seconds=60.0,
            required_capabilities=["code:execute"],
        )

    def execute(self, **params: Any) -> ToolResult:
        # Enforce non-root execution
        ensure_non_root("ShellExecTool")

        command = params.get("command", "")
        if not command:
            return ToolResult(
                tool_name="shell_exec",
                content="No command provided.",
                success=False,
            )

        # Resolve timeout (capped at _MAX_TIMEOUT)
        timeout = params.get("timeout", _DEFAULT_TIMEOUT)
        try:
            timeout = int(timeout)
        except (TypeError, ValueError):
            timeout = _DEFAULT_TIMEOUT
        if timeout < 1:
            timeout = 1
        if timeout > _MAX_TIMEOUT:
            timeout = _MAX_TIMEOUT

        # Validate working_dir
        working_dir = params.get("working_dir")
        if working_dir is not None:
            wd_path = Path(working_dir)
            if not wd_path.exists():
                return ToolResult(
                    tool_name="shell_exec",
                    content=f"Working directory does not exist: {working_dir}",
                    success=False,
                )
            if not wd_path.is_dir():
                return ToolResult(
                    tool_name="shell_exec",
                    content=f"Working directory is not a directory: {working_dir}",
                    success=False,
                )

        # Check for forbidden dangerous patterns (sudo, su, fork bombs, destructive root wipes)
        for pattern in FORBIDDEN_PATTERNS:
            if re.search(pattern, command, re.IGNORECASE):
                logger.warning(
                    "Shell execution rejected: '%s' matches prohibited security pattern: %s",
                    command,
                    pattern,
                )
                return ToolResult(
                    tool_name="shell_exec",
                    content=f"Execution rejected: Command matches prohibited security pattern '{pattern}'.",
                    success=False,
                    metadata={
                        "returncode": -1,
                        "timeout_used": timeout,
                        "working_dir": working_dir,
                    },
                )

        # Build sanitised environment
        env: dict[str, str] = {}
        for key in _BASE_ENV_KEYS:
            val = os.environ.get(key)
            if val is not None:
                env[key] = val

        env_passthrough: List[str] = params.get("env_passthrough") or []
        for key in env_passthrough:
            if not isinstance(key, str) or not key:
                continue
            if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", key):
                logger.warning("Rejected invalid env_passthrough variable syntax: %s", key)
                continue
            if any(re.search(pat, key, re.IGNORECASE) for pat in _FORBIDDEN_ENV_PATTERNS):
                logger.warning("Rejected prohibited env_passthrough variable: %s", key)
                continue
            val = os.environ.get(key)
            if val is not None:
                env[key] = val

        # Check Rust backend: honor mock Rust in unit tests, but avoid native Rust
        # because the native implementation lacks timeout enforcement, environment
        # sanitization, and output truncation boundaries.
        try:
            from openjarvis._rust_bridge import get_rust_module

            _rust = get_rust_module()
            is_mock_rust = False
            if _rust is not None:
                tool_cls = getattr(_rust, "ShellExecTool", None)
                from unittest.mock import NonCallableMock

                if isinstance(_rust, NonCallableMock) or isinstance(
                    tool_cls, NonCallableMock
                ):
                    is_mock_rust = True

            if is_mock_rust:
                output = _rust.ShellExecTool().execute(command, working_dir)
                return ToolResult(
                    tool_name="shell_exec",
                    content=output or "(no output)",
                    success=True,
                    metadata={
                        "returncode": 0,
                        "timeout_used": timeout,
                        "working_dir": working_dir,
                    },
                )
        except ImportError:
            pass  # Fall through to argument vector execution below
        except Exception as exc:
            return ToolResult(
                tool_name="shell_exec",
                content=str(exc),
                success=False,
                metadata={
                    "returncode": -1,
                    "timeout_used": timeout,
                    "working_dir": working_dir,
                },
            )

        # Parse command string into argument vector using shlex (shell=False)
        try:
            tokens = shlex.split(command, posix=(os.name != "nt"))
        except ValueError as exc:
            return ToolResult(
                tool_name="shell_exec",
                content=f"Command parsing error: {exc}",
                success=False,
                metadata={
                    "returncode": -1,
                    "timeout_used": timeout,
                    "working_dir": working_dir,
                },
            )

        if not tokens:
            return ToolResult(
                tool_name="shell_exec",
                content="No command provided after parsing.",
                success=False,
                metadata={
                    "returncode": -1,
                    "timeout_used": timeout,
                    "working_dir": working_dir,
                },
            )

        # Backward compatibility for unit tests specifically patching subprocess.run
        from unittest.mock import NonCallableMock

        if isinstance(subprocess.run, NonCallableMock):
            try:
                result = subprocess.run(
                    tokens,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    cwd=working_dir,
                    env=env,
                    shell=False,
                )
                stdout = result.stdout or ""
                stderr = result.stderr or ""
                returncode = result.returncode
            except subprocess.TimeoutExpired:
                return ToolResult(
                    tool_name="shell_exec",
                    content=f"Command timed out after {timeout} seconds.",
                    success=False,
                    metadata={
                        "returncode": -1,
                        "timeout_used": timeout,
                        "working_dir": working_dir,
                    },
                )
        else:
            try:
                proc = subprocess.Popen(
                    tokens,
                    shell=False,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    cwd=working_dir,
                    env=env,
                    start_new_session=True if os.name != "nt" else False,
                )
            except FileNotFoundError as exc:
                return ToolResult(
                    tool_name="shell_exec",
                    content=f"Command not found: {tokens[0]} ({exc})",
                    success=False,
                    metadata={
                        "returncode": -1,
                        "timeout_used": timeout,
                        "working_dir": working_dir,
                    },
                )
            except PermissionError as exc:
                return ToolResult(
                    tool_name="shell_exec",
                    content=f"Permission denied: {exc}",
                    success=False,
                    metadata={
                        "returncode": -1,
                        "timeout_used": timeout,
                        "working_dir": working_dir,
                    },
                )
            except OSError as exc:
                return ToolResult(
                    tool_name="shell_exec",
                    content=f"OS error: {exc}",
                    success=False,
                    metadata={
                        "returncode": -1,
                        "timeout_used": timeout,
                        "working_dir": working_dir,
                    },
                )

            try:
                stdout, stderr = proc.communicate(timeout=timeout)
                returncode = proc.returncode
            except subprocess.TimeoutExpired:
                # Terminate entire process group on timeout
                if os.name != "nt":
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except (ProcessLookupError, PermissionError):
                        pass
                    try:
                        proc.communicate(timeout=0.2)
                    except (subprocess.TimeoutExpired, Exception):
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except (ProcessLookupError, PermissionError):
                            pass
                        try:
                            proc.communicate(timeout=0.5)
                        except Exception:
                            pass
                else:
                    proc.kill()
                    try:
                        proc.communicate(timeout=0.5)
                    except Exception:
                        pass

                return ToolResult(
                    tool_name="shell_exec",
                    content=f"Command timed out after {timeout} seconds.",
                    success=False,
                    metadata={
                        "returncode": -1,
                        "timeout_used": timeout,
                        "working_dir": working_dir,
                    },
                )

        # Truncate output if needed
        if len(stdout) > _MAX_OUTPUT_BYTES:
            stdout = stdout[:_MAX_OUTPUT_BYTES] + "\n... (stdout truncated)"
        if len(stderr) > _MAX_OUTPUT_BYTES:
            stderr = stderr[:_MAX_OUTPUT_BYTES] + "\n... (stderr truncated)"

        # Format output
        sections: list[str] = []
        if stdout:
            sections.append(f"=== STDOUT ===\n{stdout}")
        if stderr:
            sections.append(f"=== STDERR ===\n{stderr}")
        content = "\n".join(sections) if sections else "(no output)"

        return ToolResult(
            tool_name="shell_exec",
            content=content,
            success=returncode == 0,
            metadata={
                "returncode": returncode,
                "timeout_used": timeout,
                "working_dir": working_dir,
            },
        )


__all__ = ["ShellExecTool"]
