"""Controlled terminal execution layer for Tom.

Enforces:
- Strict allowlist of permitted CLI binaries (with 'rm' removed and routed to SafeFileOperations).
- Strict rejection of shell metacharacters and chaining (no shell=True).
- Deep per-command argument validation for python3, find, curl, npm, and git.
- Full process-group termination (start_new_session=True + os.killpg) on timeout.
- Automatic credential stripping on stdout and stderr.
- Explicit action-bound user confirmation gate for destructive actions.
- Output size bounding to preserve RAM.
- Sanitized minimal execution environment.
- Non-root UID enforcement.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import signal
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

from openjarvis.automation.file_ops import FORBIDDEN_PREFIXES, PROTECTED_FILENAMES, is_protected_file
from openjarvis.automation.permissions import ActionType, HumanInteractiveToken, PermissionManager
from openjarvis.security.credential_stripper import CredentialStripper
from openjarvis.security.file_policy import is_sensitive_file
from openjarvis.security.root_check import ensure_non_root

logger = logging.getLogger(__name__)

# Base binaries permitted for execution (rm is intentionally excluded!)
ALLOWED_COMMANDS: Set[str] = {
    "ls",
    "cat",
    "grep",
    "find",
    "pwd",
    "date",
    "uptime",
    "whoami",
    "df",
    "free",
    "ps",
    "git",
    "python",
    "python3",
    "pytest",
    "npm",
    "echo",
    "mkdir",
    "cp",
    "mv",
    "curl",
    "tree",
    "wc",
    "head",
    "tail",
    "touch",
    "diff",
    "uname",
    "which",
    "du",
}

# Explicit rejection of shell metacharacters, command chaining, redirections, and newlines
SHELL_METACHARS_PATTERN = re.compile(r"[;&|`$<>\n\r\x00]")

# Explicitly forbidden commands and privilege escalation tokens
FORBIDDEN_PATTERNS: List[str] = [
    r"\bsudo\b",
    r"\bsu\b",
    r"\bdoas\b",
    r"\bpkexec\b",
    r"\bshutdown\b",
    r"\breboot\b",
    r"\bpoweroff\b",
    r"\bhalt\b",
    r"\binit\s+\d",
    r"\bmkfs\b",
    r"\bdd\s+if=",
    r":\(\)\s*\{\s*:\|:&\s*\};:",  # fork bomb
    r">\s*/dev/",
    r">\s*/etc/",
    r">\s*/boot/",
    r">\s*/sys/",
    r"\|\s*(?:ba)?sh\b",  # piping into shell
    r"\bchmod\s+(-R\s+)?777\b",
    r"\bchown\s+-R\b",
    r"\bkill\s+-9\s+-1\b",
    r"\brm\s+(-[a-zA-Z]*r[a-zA-Z]*f|[a-zA-Z]*f[a-zA-Z]*r)\s+/(?:\s|$)",  # rm -rf /
]

# Commands that alter state destructively and require user confirmation
DESTRUCTIVE_PATTERNS: List[str] = [
    r"\brm\b",
    r"\bgit\s+reset\s+--hard\b",
    r"\bgit\s+clean\s+-[a-zA-Z]*f\b",
    r"\bgit\s+push\s+--force\b",
    r"\bdropdb\b",
    r"\btruncate\b",
]

DEFAULT_TIMEOUT = 30
MAX_TIMEOUT = 120
MAX_OUTPUT_BYTES = 51_200  # 50 KB

# Minimal sanitized environment
SAFE_ENV_VARS = (
    "PATH",
    "HOME",
    "USER",
    "LANG",
    "TERM",
    "PWD",
    "PYTHONPATH",
)


@dataclass(slots=True)
class CommandResult:
    """Outcome of a controlled command execution."""

    command: str
    returncode: int
    stdout: str
    stderr: str
    success: bool
    timed_out: bool = False
    cancelled: bool = False
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "command": self.command,
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "success": self.success,
            "timed_out": self.timed_out,
            "cancelled": self.cancelled,
            "error": self.error,
        }


class CommandExecutor:
    """Manages secure, audited, non-shell command execution for Tom."""

    def __init__(
        self,
        allowed_commands: Optional[Set[str]] = None,
        permission_manager: Optional[PermissionManager] = None,
        allowed_dirs: Optional[List[Union[str, Path]]] = None,
    ) -> None:
        ensure_non_root("CommandExecutor")
        self.allowed_commands: Set[str] = set(allowed_commands) if allowed_commands is not None else set(ALLOWED_COMMANDS)
        self.permission_mgr = permission_manager or PermissionManager()
        self.stripper = CredentialStripper()

        dirs_to_use: List[Path] = []
        if allowed_dirs:
            for d in allowed_dirs:
                dirs_to_use.append(Path(d).expanduser().resolve())
        else:
            try:
                from openjarvis.core.config import load_config

                cfg = load_config()
                cfg_dirs = getattr(cfg.security, "allowed_dirs", [])
                if cfg_dirs:
                    for d in cfg_dirs:
                        dirs_to_use.append(Path(d).expanduser().resolve())
            except Exception:
                pass

        if not dirs_to_use:
            workspace = (Path.home() / ".openjarvis" / "workspace").resolve()
            workspace.mkdir(parents=True, exist_ok=True)
            dirs_to_use = [workspace]
            cwd = Path.cwd().resolve()
            home = Path.home().resolve()
            root = Path("/").resolve()
            # Only add cwd if it is NOT the entire home directory, root, or parent of home
            if (
                cwd != home
                and cwd != root
                and not home.is_relative_to(cwd)
                and cwd != Path("/root").resolve()
                and cwd != Path("/home").resolve()
            ):
                dirs_to_use.append(cwd)

        self.allowed_dirs: List[Path] = dirs_to_use

    def _validate_path_argument(self, path_str: str, cwd: Path) -> Tuple[bool, str]:
        """Validate that a command path argument is strictly inside allowed directories and not sensitive/protected."""
        if not path_str or not path_str.strip():
            return False, "Empty path argument."

        raw = path_str.strip()
        try:
            path_obj = Path(raw).expanduser()
            if not path_obj.is_absolute():
                path_obj = cwd / path_obj
            resolved = path_obj.resolve()
        except Exception as exc:
            return False, f"Invalid path syntax '{path_str}': {exc}"

        resolved_str = str(resolved)

        # 1. Check forbidden system prefixes
        for forbidden in FORBIDDEN_PREFIXES:
            if resolved_str == forbidden or resolved_str.startswith(f"{forbidden}/"):
                return False, f"Access denied: System path '{resolved_str}' is forbidden."

        # 2. Check path traversal / boundary against allowed dirs
        is_allowed = False
        for allowed in self.allowed_dirs:
            try:
                if resolved == allowed or resolved.is_relative_to(allowed):
                    is_allowed = True
                    break
            except Exception:
                pass

        if not is_allowed:
            return False, f"Access denied: Path '{resolved_str}' is outside permitted directories."

        # 3. Check protected startup and config files (raw and resolved)
        prot, reason = is_protected_file(path_obj)
        if prot:
            return False, f"Access denied: {reason}"

        prot_resolved, reason_res = is_protected_file(resolved)
        if prot_resolved:
            return False, f"Access denied: {reason_res}"

        # 4. Check sensitive credential files (keys, tokens, database files)
        if is_sensitive_file(resolved) or is_sensitive_file(path_obj):
            return False, f"Access denied: '{resolved.name}' is classified as a sensitive credential file."

        # 5. Check symlink escapes
        if path_obj.is_symlink():
            return False, f"Access denied: Target '{path_obj.name}' is a symbolic link."

        for allowed in self.allowed_dirs:
            if path_obj.is_relative_to(allowed):
                check_p = path_obj.parent
                while check_p != allowed and check_p != check_p.parent:
                    if check_p.is_symlink():
                        return False, f"Access denied: Path contains intermediate symbolic link '{check_p.name}'."
                    check_p = check_p.parent

        return True, "Allowed"

    def _validate_command_arguments(self, tokens: List[str], cwd: Optional[Path] = None) -> Tuple[bool, str]:
        """Deep validation of command-specific arguments for allowed binaries."""
        bin_name = os.path.basename(tokens[0])
        args = tokens[1:]
        target_cwd = cwd or (self.allowed_dirs[0] if self.allowed_dirs else Path.cwd().resolve())

        # 1. Python validator: disallow arbitrary scripts and -c; allow only -m unittest or --version/-V
        if bin_name in ("python", "python3"):
            if not args:
                return False, "Interactive Python shell is not permitted."
            if args in (["--version"], ["-V"], ["-v"]):
                return True, "Allowed"
            if len(args) >= 2 and args[0] == "-m" and args[1] == "unittest":
                return True, "Allowed"
            return (
                False,
                "Arbitrary script execution and '-c' with Python are disallowed. "
                "Only '-m unittest' and '--version' are permitted.",
            )

        # 2. Find validator: disallow -exec, -execdir, -ok, -okdir, -delete; validate search roots
        if bin_name == "find":
            forbidden_find = {"-exec", "-execdir", "-ok", "-okdir", "-delete"}
            for arg in args:
                if arg in forbidden_find or any(arg.startswith(f"{f}=") for f in forbidden_find):
                    return False, f"Find argument '{arg}' is disallowed for security."
            # Validate search path roots
            paths: List[str] = []
            for arg in args:
                if arg.startswith("-") or arg in ("!", "(", ")"):
                    break
                paths.append(arg)
            if not paths:
                paths = ["."]
            for p in paths:
                valid, reason = self._validate_path_argument(p, target_cwd)
                if not valid:
                    return False, f"find: {reason}"
            return True, "Allowed"

        # 3. Cat validator: validate all target files strictly inside workspace
        if bin_name == "cat":
            files = [a for a in args if not a.startswith("-")]
            if not files:
                return False, "cat requires at least one target file argument."
            for f in files:
                valid, reason = self._validate_path_argument(f, target_cwd)
                if not valid:
                    return False, f"cat: {reason}"
            return True, "Allowed"

        # 4. Grep validator: validate pattern and target files inside workspace
        if bin_name == "grep":
            files: List[str] = []
            pattern_found = False
            i = 0
            while i < len(args):
                arg = args[i]
                if arg.startswith("-"):
                    if arg in ("-e", "--regexp", "-f", "--file"):
                        pattern_found = True
                        i += 2
                        continue
                    if arg in ("-m", "-A", "-B", "-C", "--max-count"):
                        i += 2
                        continue
                    i += 1
                    continue
                if not pattern_found:
                    pattern_found = True
                else:
                    files.append(arg)
                i += 1

            targets = files if files else ["."]
            for f in targets:
                valid, reason = self._validate_path_argument(f, target_cwd)
                if not valid:
                    return False, f"grep: {reason}"
            return True, "Allowed"

        # 5. Head, Tail, WC validators
        if bin_name in ("head", "tail", "wc"):
            files: List[str] = []
            i = 0
            while i < len(args):
                arg = args[i]
                if arg.startswith("-"):
                    if arg in ("-n", "-c", "-l", "--lines", "--bytes"):
                        i += 2
                        continue
                    i += 1
                    continue
                files.append(arg)
                i += 1
            if not files:
                return False, f"{bin_name} requires a target file argument."
            for f in files:
                valid, reason = self._validate_path_argument(f, target_cwd)
                if not valid:
                    return False, f"{bin_name}: {reason}"
            return True, "Allowed"

        # 6. LS and Tree validators
        if bin_name in ("ls", "tree"):
            paths = [a for a in args if not a.startswith("-")]
            if not paths:
                paths = ["."]
            for p in paths:
                valid, reason = self._validate_path_argument(p, target_cwd)
                if not valid:
                    return False, f"{bin_name}: {reason}"
            return True, "Allowed"

        # 7. Curl validator: disallow file output (-o, -O), uploads, and file:// URLs
        if bin_name == "curl":
            for i, arg in enumerate(args):
                # Disallow file:// scheme and local resource access
                if re.search(r"\bfile://", arg, re.IGNORECASE) or arg.lower().startswith("file:"):
                    return False, "Curl access to local files via 'file://' scheme is disallowed."
                if "://" in arg:
                    scheme = arg.split("://")[0].lower()
                    if scheme not in ("http", "https"):
                        return False, f"Curl protocol scheme '{scheme}://' is disallowed. Only http:// and https:// are permitted."
                if arg in ("-o", "-O", "--output", "-T", "--upload-file"):
                    return False, f"Curl flag '{arg}' (writing or uploading files) is disallowed."
                if arg in ("-d", "--data", "--data-raw", "--data-binary", "--data-ascii", "-F", "--form"):
                    if i + 1 < len(args) and args[i + 1].startswith("@"):
                        return False, "Curl uploading local files via '@' is disallowed."
                if any(arg.startswith(prefix) for prefix in ("-d@", "--data-binary@", "--data@", "-F@")):
                    return False, "Curl uploading local files via '@' is disallowed."
            return True, "Allowed"

        # 8. NPM validator: allow only test, list, audit, --version
        if bin_name == "npm":
            if not args:
                return False, "npm requires a safe subcommand (e.g. 'npm test', 'npm list', 'npm audit')."
            subcmd = args[0]
            if subcmd in ("--version", "-v", "version", "test", "t", "list", "ls", "audit"):
                return True, "Allowed"
            return (
                False,
                f"npm subcommand '{subcmd}' is disallowed. Only test, list, audit, and --version are permitted.",
            )

        # 9. Git validator: strictly restrict to safe read-only operations
        if bin_name == "git":
            if not args:
                return False, "Git command requires a safe subcommand."
            subcmd = args[0].lower()
            safe_git_subcommands = {
                "status",
                "log",
                "diff",
                "branch",
                "show",
                "rev-parse",
                "version",
                "--version",
            }
            if subcmd not in safe_git_subcommands:
                return (
                    False,
                    f"Git subcommand '{subcmd}' is disallowed. Only read-only operations "
                    "(status, log, diff, branch, show, rev-parse) are permitted.",
                )
            if subcmd == "branch":
                for a in args[1:]:
                    if a in ("-d", "-D", "--delete") or a.startswith("-d") or a.startswith("-D"):
                        return False, "Destructive git branch deletion is disallowed."
            for a in args[1:]:
                if not a.startswith("-") and (os.path.exists(a) or "/" in a):
                    valid, reason = self._validate_path_argument(a, target_cwd)
                    if not valid:
                        return False, f"git: {reason}"
            return True, "Allowed"

        return True, "Allowed"

    def validate_command(
        self,
        cmd_line: str,
        working_dir: Optional[Union[str, Path]] = None,
    ) -> tuple[bool, str, bool, List[str]]:
        """Validate command string against metacharacters, allowlist, and command-specific rules.

        Returns: (is_valid: bool, reason: str, is_destructive: bool, tokens: List[str])
        """
        if not cmd_line or not cmd_line.strip():
            return False, "Empty command.", False, []

        cmd_clean = cmd_line.strip()
        cwd = Path(working_dir).resolve() if working_dir else (self.allowed_dirs[0] if self.allowed_dirs else Path.cwd().resolve())

        # 1. Check for shell metacharacters and command chaining
        if SHELL_METACHARS_PATTERN.search(cmd_clean):
            return (
                False,
                "Rejected dangerous shell metacharacters or command chaining: command must be a single direct invocation.",
                False,
                [],
            )

        # 2. Check forbidden regex patterns (sudo, forkbomb, etc.)
        for pattern in FORBIDDEN_PATTERNS:
            if re.search(pattern, cmd_clean, re.IGNORECASE):
                return False, f"Rejected dangerous or privileged pattern: {pattern}", False, []

        # 3. Tokenize command respecting quotes
        try:
            tokens = shlex.split(cmd_clean)
        except ValueError as exc:
            return False, f"Command parsing error: {exc}", False, []

        if not tokens:
            return False, "Empty command.", False, []

        # 4. Check binary in allowlist
        bin_name = os.path.basename(tokens[0])
        if bin_name not in self.allowed_commands:
            if bin_name == "rm":
                return (
                    False,
                    "Command binary 'rm' is disallowed. Filesystem deletions must be performed through SafeFileOperations.",
                    False,
                    [],
                )
            return (
                False,
                f"Command binary '{bin_name}' is not in the permitted allowlist.",
                False,
                [],
            )

        # 5. Deep argument validation for specific commands
        valid_args, arg_reason = self._validate_command_arguments(tokens, cwd=cwd)
        if not valid_args:
            return False, arg_reason, False, []

        # 6. Check destructive patterns
        has_destructive = False
        for dest_pat in DESTRUCTIVE_PATTERNS:
            if re.search(dest_pat, cmd_clean, re.IGNORECASE):
                has_destructive = True
                break

        return True, "Command allowed.", has_destructive, tokens

        cmd_clean = cmd_line.strip()

        # 1. Check for shell metacharacters and command chaining
        if SHELL_METACHARS_PATTERN.search(cmd_clean):
            return (
                False,
                "Rejected dangerous shell metacharacters or command chaining: command must be a single direct invocation.",
                False,
                [],
            )

        # 2. Check forbidden regex patterns (sudo, forkbomb, etc.)
        for pattern in FORBIDDEN_PATTERNS:
            if re.search(pattern, cmd_clean, re.IGNORECASE):
                return False, f"Rejected dangerous or privileged pattern: {pattern}", False, []

        # 3. Tokenize command respecting quotes
        try:
            tokens = shlex.split(cmd_clean)
        except ValueError as exc:
            return False, f"Command parsing error: {exc}", False, []

        if not tokens:
            return False, "Empty command.", False, []

        # 4. Check binary in allowlist
        bin_name = os.path.basename(tokens[0])
        if bin_name not in self.allowed_commands:
            if bin_name == "rm":
                return (
                    False,
                    "Command binary 'rm' is disallowed. Filesystem deletions must be performed through SafeFileOperations.",
                    False,
                    [],
                )
            return (
                False,
                f"Command binary '{bin_name}' is not in the permitted allowlist.",
                False,
                [],
            )

        # 5. Deep argument validation for specific commands
        valid_args, arg_reason = self._validate_command_arguments(tokens, cwd=cwd)
        if not valid_args:
            return False, arg_reason, False, []

        # 6. Check destructive patterns
        has_destructive = False
        for dest_pat in DESTRUCTIVE_PATTERNS:
            if re.search(dest_pat, cmd_clean, re.IGNORECASE):
                has_destructive = True
                break

        return True, "Command allowed.", has_destructive, tokens

    def execute(
        self,
        cmd_line: str,
        working_dir: Optional[Union[str, Path]] = None,
        timeout: int = DEFAULT_TIMEOUT,
        confirm: bool = False,
        confirm_callback: Optional[Callable[..., Any]] = None,
        cancellation_token: Optional[Any] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
    ) -> CommandResult:
        """Execute a validated command using shell=False and process groups with credential stripping."""
        # 1. Non-root privilege enforcement
        ensure_non_root("CommandExecutor")

        # 2. Check if already cancelled
        if cancellation_token is not None and getattr(cancellation_token, "is_cancelled", False):
            reason = getattr(cancellation_token, "reason", "Operation cancelled")
            return CommandResult(
                command=cmd_line,
                returncode=-1,
                stdout="",
                stderr="",
                success=False,
                cancelled=True,
                error=f"Command cancelled before execution: {reason}",
            )

        # 3. Resolve working directory first for path validation
        cwd = Path(working_dir).resolve() if working_dir else Path.cwd().resolve()
        if not cwd.exists() or not cwd.is_dir():
            return CommandResult(
                command=cmd_line,
                returncode=-1,
                stdout="",
                stderr="",
                success=False,
                error=f"Working directory does not exist: {cwd}",
            )

        # 4. Validate command
        is_valid, reason, is_destructive, tokens = self.validate_command(cmd_line, working_dir=cwd)
        if not is_valid:
            logger.warning("Terminal command rejected: '%s' - %s", cmd_line, reason)
            return CommandResult(
                command=cmd_line,
                returncode=-1,
                stdout="",
                stderr="",
                success=False,
                error=f"Command rejected: {reason}",
            )

        # 5. Check permissions & confirmation
        decision = self.permission_mgr.evaluate(
            ActionType.COMMAND_EXEC,
            target=cmd_line,
            details={"command": cmd_line, "is_destructive": is_destructive},
        )
        if not self.permission_mgr.authorize(
            decision,
            confirm_callback=confirm_callback,
            explicit_confirm=confirm,
            interactive_token=interactive_token,
        ):
            return CommandResult(
                command=cmd_line,
                returncode=-1,
                stdout="",
                stderr="",
                success=False,
                error="Action cancelled or denied: Potentially destructive command requires user confirmation.",
            )

        # 6. Build minimal sanitized environment
        env: Dict[str, str] = {}
        for key in SAFE_ENV_VARS:
            val = os.environ.get(key)
            if val is not None:
                env[key] = val

        env["PWD"] = str(cwd)

        # Immunize Git external diff helpers, textconv filters, attributes, and pagers
        if tokens and tokens[0] == "git":
            subcmd = tokens[1].lower() if len(tokens) > 1 else ""
            git_flags = [
                "git",
                "--no-pager",
                "-c", "core.pager=cat",
                "-c", "diff.external=",
                "-c", "diff.textconv=false",
                "-c", "core.attributesFile=/dev/null",
                "-c", "pager.show=false",
                "-c", "pager.log=false",
                "-c", "pager.diff=false",
                "-c", "pager.status=false",
                "-c", "pager.branch=false",
            ]
            rest_args = list(tokens[1:])
            if subcmd == "diff":
                if "--no-ext-diff" not in rest_args:
                    rest_args.append("--no-ext-diff")
                if "--no-textconv" not in rest_args:
                    rest_args.append("--no-textconv")
            elif subcmd in ("show", "log"):
                if "--no-textconv" not in rest_args:
                    rest_args.append("--no-textconv")
            tokens = git_flags + rest_args

            env["GIT_EXTERNAL_DIFF"] = ""
            env["GIT_PAGER"] = "cat"
            env["PAGER"] = "cat"
            env["GIT_CONFIG_NOSYSTEM"] = "1"
            env["GIT_TERMINAL_PROMPT"] = "0"
            env["GIT_ALLOW_PROTOCOL"] = "file"

        # 7. Apply bounded timeout
        effective_timeout = max(1, min(timeout, MAX_TIMEOUT))

        try:
            logger.info("Executing safe command: %s (cwd=%s, timeout=%ds)", tokens, cwd, effective_timeout)
            # Use shell=False and start_new_session=True to establish a new process group
            proc = subprocess.Popen(
                tokens,
                shell=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=cwd,
                env=env,
                start_new_session=True,
            )

            cancelled_during_exec = threading.Event()
            proc_done = threading.Event()

            if cancellation_token is not None:
                def _watch_cancel() -> None:
                    event = getattr(cancellation_token, "_event", None)
                    if isinstance(event, threading.Event):
                        while not proc_done.is_set():
                            if event.wait(timeout=0.02):
                                break
                    else:
                        while not proc_done.is_set():
                            if getattr(cancellation_token, "is_cancelled", False):
                                break
                            proc_done.wait(timeout=0.02)

                    if getattr(cancellation_token, "is_cancelled", False) and not proc_done.is_set():
                        cancelled_during_exec.set()
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except (ProcessLookupError, PermissionError):
                            pass

                cancel_watcher = threading.Thread(target=_watch_cancel, daemon=True)
                cancel_watcher.start()

            try:
                stdout_raw, stderr_raw = proc.communicate(timeout=effective_timeout)
            except subprocess.TimeoutExpired:
                proc_done.set()
                if cancelled_during_exec.is_set() or (cancellation_token is not None and getattr(cancellation_token, "is_cancelled", False)):
                    reason = getattr(cancellation_token, "reason", "Operation cancelled")
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
                    try:
                        proc.communicate(timeout=1)
                    except Exception:
                        pass
                    return CommandResult(
                        command=cmd_line,
                        returncode=-1,
                        stdout="",
                        stderr="",
                        success=False,
                        cancelled=True,
                        error=f"Command cancelled by user: {reason}. Process group {proc.pid} was terminated.",
                    )

                logger.warning(
                    "Command timed out after %ds; terminating process group %d for '%s'",
                    effective_timeout,
                    proc.pid,
                    cmd_line,
                )
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                proc.communicate()
                return CommandResult(
                    command=cmd_line,
                    returncode=-1,
                    stdout="",
                    stderr="",
                    success=False,
                    timed_out=True,
                    error=f"Command timed out after {effective_timeout} seconds and process group {proc.pid} was terminated.",
                )
            finally:
                proc_done.set()

            if cancelled_during_exec.is_set() or (cancellation_token is not None and getattr(cancellation_token, "is_cancelled", False)):
                reason = getattr(cancellation_token, "reason", "Operation cancelled")
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                return CommandResult(
                    command=cmd_line,
                    returncode=-1,
                    stdout="",
                    stderr="",
                    success=False,
                    cancelled=True,
                    error=f"Command cancelled by user: {reason}. Process group {proc.pid} was terminated.",
                )

            # Strip secrets/credentials and truncate output
            clean_stdout = self.stripper.strip(stdout_raw[:MAX_OUTPUT_BYTES])
            clean_stderr = self.stripper.strip(stderr_raw[:MAX_OUTPUT_BYTES])

            return CommandResult(
                command=cmd_line,
                returncode=proc.returncode,
                stdout=clean_stdout,
                stderr=clean_stderr,
                success=(proc.returncode == 0),
                timed_out=False,
                error=clean_stderr if proc.returncode != 0 else "",
            )
        except Exception as exc:
            logger.error("Command execution failed for '%s': %s", cmd_line, exc)
            return CommandResult(
                command=cmd_line,
                returncode=-1,
                stdout="",
                stderr="",
                success=False,
                error=str(exc),
            )


__all__ = [
    "ALLOWED_COMMANDS",
    "CommandExecutor",
    "CommandResult",
    "DEFAULT_TIMEOUT",
    "FORBIDDEN_PATTERNS",
    "SHELL_METACHARS_PATTERN",
]
