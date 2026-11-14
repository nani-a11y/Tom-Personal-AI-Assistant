"""Safe Desktop Application Launcher for Tom / OpenJarvis (Substage 10.2).

Enforces strict allowlists, argument validation, shell execution prevention (shell=False),
sensitive application authorization gates, process tracking, and safe staged execution.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
from typing import Any, Dict, List, Optional, Set, Tuple

from openjarvis.desktop.models import (
    AppLaunchError,
    AppLaunchExecutionDeferredError,
    AppLaunchPolicy,
    AppLaunchRequest,
    AppLaunchResult,
    AppNotAllowedError,
    BooleanConfirmationRejectedError,
    DesktopActionRequest,
    DesktopActionType,
    DesktopTokenExpiredError,
    DesktopTokenMismatchError,
    DesktopTokenRequiredError,
    InvalidArgumentsError,
    InvalidExecutableError,
    SensitiveAppRequiresAuthError,
    TrackedProcess,
)

logger = logging.getLogger(__name__)

# Standard allowlisted applications and their classification
DEFAULT_ALLOWED_APPS: Dict[str, bool] = {
    # Non-sensitive tools (sensitive=False)
    "gnome-calculator": False,
    "gedit": False,
    "gnome-system-monitor": False,
    "gnome-calendar": False,
    "nautilus": False,
    "brave-browser": False,
    "brave": False,
    "firefox": False,
    "google-chrome": False,
    "google-chrome-stable": False,
    "chromium": False,
    "chromium-browser": False,
    "chrome": False,
    # Sensitive applications requiring explicit HumanInteractiveToken (sensitive=True)
    "gnome-terminal": True,
    "xterm": True,
    "ptyxis": True,
    "gnome-control-center": True,
}

# Standard application aliases mapped to candidate binary names
APP_ALIASES: Dict[str, List[str]] = {
    "chrome": ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome"],
    "google-chrome": ["google-chrome", "google-chrome-stable", "chrome"],
    "google-chrome-stable": ["google-chrome-stable", "google-chrome", "chrome"],
    "google chrome": ["google-chrome", "google-chrome-stable", "chrome"],
    "chromium": ["chromium", "chromium-browser", "google-chrome", "chrome"],
    "chromium-browser": ["chromium-browser", "chromium", "google-chrome", "chrome"],
    "firefox": ["firefox"],
    "brave": ["brave-browser", "brave"],
    "brave-browser": ["brave-browser", "brave"],
    "browser": ["google-chrome", "google-chrome-stable", "firefox", "brave-browser", "chromium"],
}

# Dangerous characters strictly forbidden in command-line arguments
DISALLOWED_ARG_CHARS = {";", "&", "|", "`", "$", "\n", "\r", "\x00", "<", ">", "\t"}

# Substrings indicating command substitution, expansion, or directory traversal
DISALLOWED_ARG_PATTERNS = ("$(", "${", "`", "../", "..\\")


class ProcessTracker:
    """Thread-safe registry for tracking and monitoring processes launched by Tom."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._processes: Dict[int, TrackedProcess] = {}
        self._popen_handles: Dict[int, subprocess.Popen] = {}

    def register(
        self,
        pid: int,
        app_id: str,
        executable_path: str,
        args: List[str],
        popen_handle: Optional[subprocess.Popen] = None,
    ) -> TrackedProcess:
        """Register a newly launched process."""
        with self._lock:
            now_iso = datetime.now(timezone.utc).isoformat()
            tracked = TrackedProcess(
                pid=pid,
                app_id=app_id,
                executable_path=executable_path,
                args=list(args),
                started_at=now_iso,
                is_running=True,
            )
            self._processes[pid] = tracked
            if popen_handle is not None:
                self._popen_handles[pid] = popen_handle
            return tracked

    def get(self, pid: int) -> Optional[TrackedProcess]:
        """Retrieve a tracked process by PID, updating its live status."""
        with self._lock:
            proc = self._processes.get(pid)
            if proc is None:
                return None
            proc.is_running = self._check_is_running(pid)
            return proc

    def list_all(self) -> List[TrackedProcess]:
        """List all tracked processes, updating their running status."""
        with self._lock:
            results: List[TrackedProcess] = []
            for pid, proc in self._processes.items():
                proc.is_running = self._check_is_running(pid)
                results.append(proc)
            return results

    def _check_is_running(self, pid: int) -> bool:
        """Check whether a PID is currently running."""
        handle = self._popen_handles.get(pid)
        if handle is not None:
            return handle.poll() is None

        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            # Process exists but owned by another user / restricted
            return True
        except Exception:
            return False


class SafeAppLauncher:
    """Secure application launcher with strict allowlisting and argument validation.

    Guarantees:
    - Never uses shell=True. Commands are executed strictly as argument vectors.
    - Rejects any application not present in the strict allowlist.
    - Requires authenticated HumanInteractiveToken for sensitive applications (terminals, settings).
    - Validates each argument token against shell metacharacters and injection patterns.
    - Tracks spawned PIDs and start times in ProcessTracker.
    - Supports staged deferred execution (validating policy now without spawning until Substage 10.3).
    """

    def __init__(
        self,
        policy: Optional[AppLaunchPolicy] = None,
        process_tracker: Optional[ProcessTracker] = None,
        auth_gate: Optional[Any] = None,
    ) -> None:
        """Initialize launcher with policy, process tracker, and optional authorization gate."""
        self._tracker = process_tracker or ProcessTracker()
        self._policy = policy or self._create_default_policy()
        self._auth_gate = auth_gate

    @property
    def auth_gate(self) -> Optional[Any]:
        """Get the bound desktop authorization gate."""
        return self._auth_gate

    @property
    def policy(self) -> AppLaunchPolicy:
        """Get the active application launch policy."""
        return self._policy

    @property
    def process_tracker(self) -> ProcessTracker:
        """Get the active process tracker."""
        return self._tracker

    @classmethod
    def get_app_aliases(cls, app_id: str) -> List[str]:
        """Return candidate binary names/aliases for a requested app identifier."""
        norm = app_id.strip().lower()
        return list(APP_ALIASES.get(norm, [norm]))

    def is_app_allowed(self, app_id: str) -> bool:
        """Check whether an application identifier or any of its known aliases is allowlisted."""
        app_clean = app_id.strip().lower()
        if not app_clean:
            return False

        if app_clean in self._policy.allowed_executables:
            return True

        candidates = self.get_app_aliases(app_clean)
        for cand in candidates:
            if cand in self._policy.allowed_executables:
                return True
            resolved = shutil.which(cand)
            if resolved:
                if (
                    resolved in self._policy.allowed_executables
                    or os.path.realpath(resolved) in self._policy.allowed_executables
                    or Path(resolved).name in self._policy.allowed_executables
                ):
                    return True

        return False

    @classmethod
    def _create_default_policy(cls, execution_deferred: bool = True) -> AppLaunchPolicy:
        """Create the default production security policy."""
        allowed: Set[str] = set()
        sensitive: Set[str] = set()

        for app_id, is_sensitive in DEFAULT_ALLOWED_APPS.items():
            allowed.add(app_id)
            if is_sensitive:
                sensitive.add(app_id)
            # Add canonical path if resolvable on this host
            resolved = shutil.which(app_id)
            if resolved:
                real_p = os.path.realpath(resolved)
                allowed.add(resolved)
                allowed.add(real_p)
                if is_sensitive:
                    sensitive.add(resolved)
                    sensitive.add(real_p)

        # Also register alias mappings
        for alias, targets in APP_ALIASES.items():
            if alias in DEFAULT_ALLOWED_APPS or any(t in DEFAULT_ALLOWED_APPS for t in targets):
                allowed.add(alias)
                for t in targets:
                    allowed.add(t)
                    res_t = shutil.which(t)
                    if res_t:
                        allowed.add(res_t)
                        allowed.add(os.path.realpath(res_t))

        return AppLaunchPolicy(
            allowed_executables=allowed,
            sensitive_executables=sensitive,
            max_args_count=20,
            max_arg_length=256,
            allow_custom_env=False,
            execution_deferred=execution_deferred,
        )

    def resolve_executable(self, app_id: str) -> Path:
        """Resolve and validate an application executable path against the allowlist.

        Args:
            app_id: Executable name (e.g. 'gnome-calculator', 'chrome') or absolute path.

        Returns:
            Resolved Path object.

        Raises:
            AppNotAllowedError: If the application is not in the allowlist.
            InvalidExecutableError: If the binary does not exist or is not executable.
        """
        app_clean = app_id.strip()
        if not app_clean:
            raise InvalidExecutableError("Application identifier cannot be empty.")

        resolved_str: Optional[str] = None
        candidates = self.get_app_aliases(app_clean)
        if app_clean.lower() not in [c.lower() for c in candidates]:
            candidates.append(app_clean)

        # Check if already an absolute path
        if os.path.isabs(app_clean):
            resolved_str = app_clean
        else:
            # Resolve via PATH across alias candidates
            for cand in candidates:
                found = shutil.which(cand)
                if found:
                    resolved_str = found
                    break

            # If not found in PATH, check if any candidate is in allowed_executables as virtual/uninstalled app
            if not resolved_str:
                for cand in candidates:
                    if cand in self._policy.allowed_executables:
                        resolved_str = f"/usr/bin/{cand}"
                        break

            # Fallback to direct app_clean allowlist entry
            if not resolved_str and app_clean in self._policy.allowed_executables:
                resolved_str = f"/usr/bin/{app_clean}"

        if not resolved_str:
            raise AppNotAllowedError(f"Application '{app_id}' is not in the desktop allowlist.")

        real_path = os.path.realpath(resolved_str)
        path_obj = Path(real_path)

        # Allowlist check: check app_id, resolved_str, realpath, and candidate aliases
        is_allowed = (
            app_clean in self._policy.allowed_executables
            or resolved_str in self._policy.allowed_executables
            or real_path in self._policy.allowed_executables
            or path_obj.name in self._policy.allowed_executables
            or any(cand in self._policy.allowed_executables for cand in candidates)
        )

        if not is_allowed:
            logger.warning("Rejected launch of unlisted executable: %s", real_path)
            raise AppNotAllowedError(f"Executable '{real_path}' is not permitted by desktop launch policy.")

        # Existence and execution permissions check
        if not path_obj.exists():
            raise InvalidExecutableError(f"Executable path '{real_path}' does not exist.")
        if not path_obj.is_file():
            raise InvalidExecutableError(f"Path '{real_path}' is not a regular file.")
        if not os.access(real_path, os.X_OK):
            raise InvalidExecutableError(f"File '{real_path}' does not have executable permissions.")

        return path_obj

    def validate_arguments(self, args: List[str]) -> List[str]:
        """Validate command-line arguments against shell injection and buffer bounds.

        Args:
            args: List of argument strings.

        Returns:
            Validated list of argument strings.

        Raises:
            InvalidArgumentsError: If arguments violate safety bounds or contain metacharacters.
        """
        if not isinstance(args, (list, tuple)):
            raise InvalidArgumentsError("Arguments must be provided as a list of strings, not a raw command string.")

        if len(args) > self._policy.max_args_count:
            raise InvalidArgumentsError(
                f"Argument count ({len(args)}) exceeds maximum allowed ({self._policy.max_args_count})."
            )

        sanitized_args: List[str] = []
        for idx, arg in enumerate(args):
            if not isinstance(arg, str):
                raise InvalidArgumentsError(f"Argument at index {idx} must be a string, got {type(arg).__name__}.")

            if len(arg) > self._policy.max_arg_length:
                raise InvalidArgumentsError(
                    f"Argument at index {idx} exceeds maximum length ({len(arg)} > {self._policy.max_arg_length})."
                )

            # Check for disallowed shell metacharacters
            for char in DISALLOWED_ARG_CHARS:
                if char in arg:
                    raise InvalidArgumentsError(
                        f"Argument at index {idx} contains forbidden shell metacharacter: '{repr(char)}'."
                    )

            # Check for disallowed injection patterns
            for pattern in DISALLOWED_ARG_PATTERNS:
                if pattern in arg:
                    raise InvalidArgumentsError(
                        f"Argument at index {idx} contains forbidden command substitution or traversal: '{pattern}'."
                    )

            sanitized_args.append(arg)

        return sanitized_args

    def check_sensitive_authorization(
        self,
        app_id: str,
        exe_path: Path,
        auth_token: Optional[Any],
        **kwargs: Any,
    ) -> bool:
        """Verify affirmative human authorization for sensitive applications.

        Args:
            app_id: Requested app ID.
            exe_path: Resolved executable path.
            auth_token: Optional HumanInteractiveToken.
            **kwargs: Extra parameters (checked for forbidden boolean flags).

        Returns:
            True if authorized or non-sensitive.

        Raises:
            BooleanConfirmationRejectedError: If caller supplies a boolean flag in place of an interactive token.
            SensitiveAppRequiresAuthError: If sensitive and authorization token is missing or invalid.
        """
        # 1. Enforce strict rejection of boolean confirmation flags
        if isinstance(auth_token, bool):
            raise BooleanConfirmationRejectedError(
                "auth_token cannot be a boolean (True/False). An authentic HumanInteractiveToken is strictly required."
            )
        for key in ("confirm", "explicit_confirm", "force", "confirmed", "bypass"):
            if key in kwargs and isinstance(kwargs[key], bool):
                raise BooleanConfirmationRejectedError(
                    f"Caller-supplied boolean '{key}={kwargs[key]}' is strictly forbidden. "
                    "An authentic HumanInteractiveToken is required."
                )

        is_sensitive = (
            app_id in self._policy.sensitive_executables
            or str(exe_path) in self._policy.sensitive_executables
            or exe_path.name in self._policy.sensitive_executables
        )

        if not is_sensitive:
            return True

        if auth_token is None:
            raise SensitiveAppRequiresAuthError(
                f"Sensitive application '{app_id}' ({exe_path.name}) requires affirmative human interactive authorization."
            )

        # 2. If dedicated DesktopAuthorizationGate is bound, delegate to it
        if self._auth_gate is not None:
            act_req = DesktopActionRequest(
                action_type=DesktopActionType.APP_LAUNCH,
                target=app_id,
                auth_token=auth_token,
                is_sensitive=True,
            )
            self._auth_gate.authorize(act_req, **kwargs)
            return True

        # 3. Direct HumanInteractiveToken validation fallback
        try:
            from openjarvis.automation.permissions import HumanInteractiveToken
            if not isinstance(auth_token, HumanInteractiveToken):
                raise SensitiveAppRequiresAuthError(
                    "Invalid authorization token type: expected HumanInteractiveToken."
                )

            # Check action_type
            if auth_token.action_type not in ("app_launch", "desktop_control", "command_exec"):
                raise DesktopTokenMismatchError(
                    f"Token action_type mismatch: expected 'app_launch', got '{auth_token.action_type}'."
                )

            # Check target matches
            target_norm = auth_token.target.lower().strip()
            if target_norm not in (app_id.lower().strip(), exe_path.name.lower().strip(), str(exe_path).lower().strip()):
                raise DesktopTokenMismatchError(
                    f"Token target mismatch: expected '{app_id}', got '{auth_token.target}'."
                )

            # Check expiration
            expires = datetime.fromisoformat(auth_token.expires_at)
            now = datetime.now(timezone.utc)
            if now > expires:
                raise DesktopTokenExpiredError("HumanInteractiveToken has expired.")

            return True
        except SensitiveAppRequiresAuthError:
            raise
        except Exception as exc:
            raise SensitiveAppRequiresAuthError(f"Failed validating HumanInteractiveToken: {exc}") from exc

    def validate_request(self, request: AppLaunchRequest, **kwargs: Any) -> Tuple[Path, List[str]]:
        """Perform complete policy validation for an application launch request.

        Returns:
            Tuple of (resolved executable Path, validated argument list).
        """
        if isinstance(request.auth_token, bool):
            raise BooleanConfirmationRejectedError(
                "auth_token cannot be a boolean (True/False). An authentic HumanInteractiveToken is strictly required."
            )
        for key in ("confirm", "explicit_confirm", "force", "confirmed", "bypass"):
            if key in kwargs and isinstance(kwargs[key], bool):
                raise BooleanConfirmationRejectedError(
                    f"Caller-supplied boolean '{key}={kwargs[key]}' is strictly forbidden. "
                    "An authentic HumanInteractiveToken is required."
                )

        exe_path = self.resolve_executable(request.app_id)
        validated_args = self.validate_arguments(request.args)
        self.check_sensitive_authorization(request.app_id, exe_path, request.auth_token, **kwargs)
        return exe_path, validated_args

    def prepare_launch(self, request: AppLaunchRequest) -> AppLaunchResult:
        """Validate request and prepare an approved execution plan without launching."""
        try:
            exe_path, validated_args = self.validate_request(request)
            now_iso = datetime.now(timezone.utc).isoformat()
            return AppLaunchResult(
                success=True,
                app_id=request.app_id,
                executable_path=str(exe_path),
                started_at=now_iso,
                status="validated",
                policy_decision="approved_plan",
            )
        except AppLaunchError as exc:
            return AppLaunchResult(
                success=False,
                app_id=request.app_id,
                status="rejected",
                policy_decision="rejected",
                error_message=str(exc),
            )

    def launch(self, request: AppLaunchRequest, **kwargs: Any) -> AppLaunchResult:
        """Evaluate launch policy and execute or defer according to staging rules.

        In Substage 10.2:
        - Strict policy checks are fully enforced.
        - By default (policy.execution_deferred=True), execution is deferred to Substage 10.3.
        - If dry_run=True, returns dry_run validation.
        - If policy.execution_deferred=False, executes with subprocess.Popen(shell=False).
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        exe_path, validated_args = self.validate_request(request, **kwargs)

        if request.dry_run:
            return AppLaunchResult(
                success=True,
                app_id=request.app_id,
                executable_path=str(exe_path),
                started_at=now_iso,
                status="dry_run",
                policy_decision="dry_run_validated",
            )

        if self._policy.execution_deferred:
            logger.info("Application launch validated for '%s'; execution deferred per Substage 10.2 policy.", request.app_id)
            return AppLaunchResult(
                success=True,
                app_id=request.app_id,
                executable_path=str(exe_path),
                started_at=now_iso,
                status="deferred",
                policy_decision="approved_deferred",
                error_message="Execution deferred to Substage 10.3 per staging policy.",
            )

        # Actual execution when explicitly enabled
        cmd = [str(exe_path)] + validated_args
        safe_env = dict(os.environ) if not self._policy.allow_custom_env else None

        try:
            proc = subprocess.Popen(
                cmd,
                shell=False,  # Hard requirement: never shell=True
                cwd=request.working_dir,
                close_fds=True,
                env=safe_env,
                start_new_session=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            tracked = self._tracker.register(
                pid=proc.pid,
                app_id=request.app_id,
                executable_path=str(exe_path),
                args=validated_args,
                popen_handle=proc,
            )
            logger.info("Launched application '%s' with PID %d", request.app_id, proc.pid)
            return AppLaunchResult(
                success=True,
                app_id=request.app_id,
                executable_path=str(exe_path),
                pid=proc.pid,
                started_at=tracked.started_at,
                status="launched",
                policy_decision="launched",
            )
        except Exception as exc:
            logger.error("Failed executing process '%s': %s", exe_path, exc)
            return AppLaunchResult(
                success=False,
                app_id=request.app_id,
                executable_path=str(exe_path),
                started_at=now_iso,
                status="failed",
                policy_decision="execution_failed",
                error_message=str(exc),
            )
