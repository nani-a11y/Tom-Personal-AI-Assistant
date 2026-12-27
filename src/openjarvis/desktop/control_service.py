"""Unified, permission-gated, cancellable desktop control facade (Phase 10).

Composes existing OpenJarvis desktop primitives without duplicating them:
- ``DesktopAuthorizationGate`` for cryptographic single-use ``HumanInteractiveToken``
  enforcement and boolean confirmation rejection.
- ``DesktopActionController`` for bounded mouse/keyboard synthesis, sensitive
  field protection, and backend isolation (no silent backend fallback).
- ``DesktopWindowManager`` for read-only window discovery and honest Wayland
  compositor restriction reporting.
- ``BoundaryGuard`` + ``CredentialStripper`` + ``wrap_untrusted_content`` so
  window titles and metadata are always treated as untrusted sensory data.

Security invariants:
- Deny by default; zero autonomous or background desktop interaction.
- Never automates terminals, password managers, auth dialogs, payment flows,
  or security settings.
- Never executes shell commands as a GUI shortcut.
- Never logs typed text, credentials, screenshots, or raw private paths.
- Conservative rate limiting (20 ops/min, burst 5) and serialized execution.
- Immediate ``CancellationToken`` checks before dispatch and between actions.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from openjarvis.automation.permissions import HumanInteractiveToken
from openjarvis.desktop.input_controller import (
    BaseInputBackend,
    DesktopActionController,
    MockInputBackend,
)
from openjarvis.desktop.models import (
    BoundingBox,
    DesktopActionRequest,
    DesktopActionResult,
    DesktopActionType,
    DesktopError,
    UIElementNode,
    WaylandUnsupportedOperationError,
    WindowInfo,
)
from openjarvis.desktop.permissions import (
    DEFAULT_SENSITIVE_DESKTOP_APPS,
    DesktopAuthorizationGate,
)
from openjarvis.desktop.window_manager import DesktopWindowManager
from openjarvis.security.boundary import BoundaryGuard
from openjarvis.security.credential_stripper import CredentialStripper
from openjarvis.security.prompt_guard import wrap_untrusted_content
from openjarvis.speech.interruption import CancellationToken, InterruptionError

logger = logging.getLogger(__name__)

MAX_TYPE_TEXT_CHARS = 500
MAX_CLICK_BUTTON = 3
DEFAULT_CONTROL_RPM = 20
DEFAULT_CONTROL_BURST = 5

_SENSITIVE_TARGET_RE = re.compile(
    r"\b("
    r"password|passphrase|passwd|keychain|keyring|seahorse|bitwarden|keepass|"
    r"1password|lastpass|sudo|polkit|authentication|authenticate|unlock|"
    r"payment|checkout|billing|credit\s*card|bank|wallet|"
    r"settings|control\s*center|gparted|dconf|terminal|ptyxis|xterm|"
    r"alacritty|kitty|tilix|konsole|gnome-terminal"
    r")\b",
    re.IGNORECASE,
)
_USER_HOME_PATH_RE = re.compile(r"(?:/home/[^/\s'\"]+|/Users/[^/\s'\"]+)")


class DesktopControlError(DesktopError):
    """Base error for Phase 10 desktop control facade operations."""


class DesktopControlRateLimitError(DesktopControlError):
    """Raised when desktop control operations exceed the conservative rate limit."""


class DesktopSensitiveTargetError(DesktopControlError):
    """Raised when attempting to automate a sensitive or prohibited target window."""


class _ControlRateLimiter:
    """Thread-safe token bucket limiter for serialized desktop control actions."""

    def __init__(self, rpm: int, burst: int) -> None:
        self._rate = max(1, int(rpm)) / 60.0
        self._burst = float(max(1, int(burst)))
        self._tokens = self._burst
        self._last = time.monotonic()
        self._lock = threading.Lock()

    def allow(self) -> bool:
        now = time.monotonic()
        with self._lock:
            elapsed = max(0.0, now - self._last)
            self._last = now
            self._tokens = min(self._burst, self._tokens + elapsed * self._rate)
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return True
            return False


@dataclass(frozen=True, slots=True)
class DesktopActionPreview:
    """Sanitized human-readable preview shown before confirming a GUI action.

    Typed text and secrets are intentionally redacted (only length is exposed).
    """

    action_type: str
    target: str
    summary: str
    parameters_redacted: Dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        return (
            f"<DesktopActionPreview action={self.action_type!r} "
            f"target={self.target!r} summary={self.summary!r}>"
        )


@dataclass(frozen=True, slots=True)
class DesktopControlStatus:
    """Offline-safe readiness report for Tom's local desktop control layer."""

    platform: str
    session_type: str
    backend_name: str
    backend_available: bool
    supports_native_wayland: bool
    window_switching_supported: bool
    rate_limit_rpm: int
    max_type_text_chars: int
    limitations: Tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class SafeWindowSummary:
    """Allowlisted, sanitized, untrusted-framed window metadata."""

    app_name: str
    window_name: str
    window_name_untrusted: str
    is_active: bool
    is_focused: bool


def _detect_session_type() -> str:
    """Detect the active display session type without probing OS input devices."""
    xdg = (os.environ.get("XDG_SESSION_TYPE") or "").strip().lower()
    if xdg in ("wayland", "x11"):
        return xdg
    if os.environ.get("WAYLAND_DISPLAY"):
        return "wayland"
    if os.environ.get("DISPLAY"):
        return "x11"
    return "headless"


def _mask_paths(text: str) -> str:
    return _USER_HOME_PATH_RE.sub("~", text)


class DesktopControlService:
    """Local, opt-in, permission-gated, cancellable desktop control service."""

    def __init__(
        self,
        *,
        auth_gate: Optional[DesktopAuthorizationGate] = None,
        controller: Optional[DesktopActionController] = None,
        window_manager: Optional[DesktopWindowManager] = None,
        backend: Optional[BaseInputBackend] = None,
        boundary_guard: Optional[BoundaryGuard] = None,
        stripper: Optional[CredentialStripper] = None,
        rate_limit_rpm: int = DEFAULT_CONTROL_RPM,
        rate_limit_burst: int = DEFAULT_CONTROL_BURST,
        max_text_chars: int = MAX_TYPE_TEXT_CHARS,
        sensitive_apps: Optional[Set[str]] = None,
    ) -> None:
        self._auth_gate = auth_gate or DesktopAuthorizationGate()
        self._window_manager = window_manager or DesktopWindowManager()
        self._controller = controller or DesktopActionController(
            auth_gate=self._auth_gate,
            backend=backend,
            window_manager=self._window_manager,
        )
        self._boundary_guard = (
            boundary_guard
            if boundary_guard is not None
            else BoundaryGuard(mode="redact", enabled=True, require_scanners=True)
        )
        self._stripper = stripper or CredentialStripper()
        self._rate_limiter = _ControlRateLimiter(
            rpm=rate_limit_rpm, burst=rate_limit_burst
        )
        self._rate_limit_rpm = max(1, int(rate_limit_rpm))
        self._max_text_chars = max(1, int(max_text_chars))
        self._sensitive_apps = (
            {a.lower() for a in sensitive_apps}
            if sensitive_apps is not None
            else {a.lower() for a in DEFAULT_SENSITIVE_DESKTOP_APPS}
        )
        self._lock = threading.Lock()
        self._closed = False

    @property
    def auth_gate(self) -> DesktopAuthorizationGate:
        return self._auth_gate

    @property
    def controller(self) -> DesktopActionController:
        return self._controller

    @property
    def window_manager(self) -> DesktopWindowManager:
        return self._window_manager

    def _sanitize_text(self, text: str, *, destination: str) -> str:
        scanned = self._boundary_guard.scan_outbound(text, destination=destination)
        stripped = self._stripper.strip(scanned)
        return _mask_paths(stripped)

    def _check_not_closed(self) -> None:
        if self._closed:
            raise DesktopControlError("Desktop control session is closed.")

    def _check_cancellation(
        self, cancellation_token: Optional[CancellationToken]
    ) -> None:
        if cancellation_token and cancellation_token.is_cancelled:
            raise InterruptionError(
                cancellation_token.reason or "Desktop control action cancelled."
            )

    def _check_sensitive_target(
        self,
        target: str,
        window: Optional[WindowInfo] = None,
    ) -> None:
        candidates = [target]
        if window is not None:
            candidates.extend([window.app_name, window.window_name])
        for raw in candidates:
            low = (raw or "").strip().lower()
            if not low:
                continue
            if (
                low in self._sensitive_apps
                or Path(low).name in self._sensitive_apps
                or _SENSITIVE_TARGET_RE.search(low)
            ):
                raise DesktopSensitiveTargetError(
                    "Automated interaction with sensitive or privileged windows "
                    "(terminals, auth/password dialogs, payments, or system settings) "
                    "is prohibited."
                )

    def status(self) -> DesktopControlStatus:
        """Return offline-safe readiness status without triggering OS prompts."""
        session = _detect_session_type()
        backend = self._controller.backend
        backend_avail = backend.is_available()
        limitations: List[str] = []
        if sys.platform != "linux":
            limitations.append(
                f"Platform '{sys.platform}' is not verified in Phase 10 foundation."
            )
        if session == "headless":
            limitations.append("No active display server detected (headless session).")
        if session == "wayland":
            limitations.append(
                "Wayland compositors restrict arbitrary window switching, moving, "
                "resizing, minimizing, and closing by unprivileged clients."
            )
        if not backend_avail:
            limitations.append(
                f"Input backend '{backend.backend_name}' is currently unavailable."
            )
        window_switch_ok = (
            isinstance(backend, MockInputBackend)
            and backend_avail
            and session != "wayland"
        )
        return DesktopControlStatus(
            platform=sys.platform,
            session_type=session,
            backend_name=backend.backend_name,
            backend_available=backend_avail,
            supports_native_wayland=backend.supports_native_wayland,
            window_switching_supported=window_switch_ok,
            rate_limit_rpm=self._rate_limit_rpm,
            max_type_text_chars=self._max_text_chars,
            limitations=tuple(limitations),
        )

    def list_windows(self, app_name: Optional[str] = None) -> List[SafeWindowSummary]:
        """List accessible windows with untrusted-content framing on titles."""
        self._check_not_closed()
        windows = self._window_manager.list_windows(app_name=app_name)
        out: List[SafeWindowSummary] = []
        for win in windows:
            safe_app = self._sanitize_text(
                win.app_name, destination="desktop:window_app"
            )
            safe_title = self._sanitize_text(
                win.window_name, destination="desktop:window_title"
            )
            wrapped = wrap_untrusted_content(
                safe_title, source="tom_desktop_window", data_type="window_title"
            )
            out.append(
                SafeWindowSummary(
                    app_name=safe_app,
                    window_name=safe_title,
                    window_name_untrusted=wrapped,
                    is_active=bool(win.is_active),
                    is_focused=bool(win.is_focused),
                )
            )
        return out

    def preview_action(
        self,
        action_type: DesktopActionType,
        target: str,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> DesktopActionPreview:
        """Build a redacted, human-readable preview prior to confirmation."""
        params = dict(parameters or {})
        safe_target = self._sanitize_text(target, destination="desktop:preview_target")
        redacted: Dict[str, Any] = {}
        if action_type == DesktopActionType.KEYBOARD_INPUT and "text" in params:
            text_val = str(params["text"])
            redacted["char_count"] = len(text_val)
            summary = f"Type {len(text_val)} characters into '{safe_target}'"
        elif action_type == DesktopActionType.MOUSE_INPUT:
            x = params.get("x")
            y = params.get("y")
            button = params.get("button", 1)
            double = bool(params.get("double", False))
            redacted.update({"x": x, "y": y, "button": button, "double": double})
            kind = "Double-click" if double else "Click"
            summary = f"{kind} button {button} at ({x}, {y}) on '{safe_target}'"
        elif action_type == DesktopActionType.WINDOW_INTERACT:
            summary = f"Switch/focus window '{safe_target}'"
            redacted["operation"] = self._sanitize_text(
                str(params.get("operation", "switch_window")),
                destination="desktop:preview_operation",
            )
        else:
            summary = f"Execute {action_type.value} on '{safe_target}'"
        return DesktopActionPreview(
            action_type=action_type.value,
            target=safe_target,
            summary=summary,
            parameters_redacted=redacted,
        )

    def _acquire_rate_slot(self) -> None:
        if not self._rate_limiter.allow():
            raise DesktopControlRateLimitError(
                "Desktop control rate limit exceeded; please retry shortly."
            )

    def click(
        self,
        target: str,
        x: int,
        y: int,
        *,
        button: int = 1,
        double: bool = False,
        auth_token: Optional[HumanInteractiveToken] = None,
        target_element: Optional[UIElementNode] = None,
        bounds: Optional[BoundingBox] = None,
        target_window: Optional[WindowInfo] = None,
        cancellation_token: Optional[CancellationToken] = None,
        **kwargs: Any,
    ) -> DesktopActionResult:
        """Execute a bounded, authorized, cancellable mouse click."""
        self._check_not_closed()
        self._check_cancellation(cancellation_token)
        if (
            isinstance(button, bool)
            or not isinstance(button, int)
            or not (1 <= button <= MAX_CLICK_BUTTON)
        ):
            raise DesktopControlError(
                f"Mouse button must be an integer between 1 and {MAX_CLICK_BUTTON}."
            )
        self._check_sensitive_target(target, target_window)
        self._acquire_rate_slot()

        with self._lock:
            self._check_not_closed()
            self._check_cancellation(cancellation_token)
            params: Dict[str, Any] = {
                "sub_type": "double_click" if double else "click",
                "x": int(x),
                "y": int(y),
                "button": button,
                "double": bool(double),
            }
            req = DesktopActionRequest(
                action_type=DesktopActionType.MOUSE_INPUT,
                target=target,
                parameters=params,
                auth_token=auth_token,
            )
            return self._controller.execute_action(
                req,
                target_element=target_element,
                bounds=bounds,
                **kwargs,
            )

    def type_text(
        self,
        target: str,
        text: str,
        *,
        auth_token: Optional[HumanInteractiveToken] = None,
        target_element: Optional[UIElementNode] = None,
        target_window: Optional[WindowInfo] = None,
        cancellation_token: Optional[CancellationToken] = None,
        **kwargs: Any,
    ) -> DesktopActionResult:
        """Execute bounded, authorized, cancellable keyboard text entry."""
        self._check_not_closed()
        self._check_cancellation(cancellation_token)
        if not isinstance(text, str) or not text:
            raise DesktopControlError("Text to type must be a non-empty string.")
        if len(text) > self._max_text_chars:
            raise DesktopControlError(
                f"Text exceeds maximum length ({self._max_text_chars} characters)."
            )
        self._check_sensitive_target(target, target_window)
        self._acquire_rate_slot()

        with self._lock:
            self._check_not_closed()
            self._check_cancellation(cancellation_token)
            req = DesktopActionRequest(
                action_type=DesktopActionType.KEYBOARD_INPUT,
                target=target,
                parameters={"text": text},
                auth_token=auth_token,
            )
            return self._controller.execute_action(
                req,
                target_element=target_element,
                **kwargs,
            )

    def switch_window(
        self,
        title_substring: str,
        *,
        app_name: Optional[str] = None,
        auth_token: Optional[HumanInteractiveToken] = None,
        cancellation_token: Optional[CancellationToken] = None,
        **kwargs: Any,
    ) -> DesktopActionResult:
        """Switch focus to an existing non-sensitive window (fail-closed on Wayland).

        Never invokes shell commands (``wmctrl``, ``xdotool``) to bypass compositor
        boundaries.
        """
        self._check_not_closed()
        self._check_cancellation(cancellation_token)
        target = (title_substring or "").strip()
        if not target:
            raise DesktopControlError("Target window title cannot be empty.")
        self._check_sensitive_target(target)
        if app_name:
            self._check_sensitive_target(app_name)
        self._acquire_rate_slot()

        with self._lock:
            self._check_not_closed()
            self._check_cancellation(cancellation_token)
            req = DesktopActionRequest(
                action_type=DesktopActionType.WINDOW_INTERACT,
                target=target,
                parameters={"operation": "switch_window", "app_name": app_name},
                is_sensitive=True,
                auth_token=auth_token,
            )
            # Authorize and consume single-use token BEFORE querying windows.
            self._auth_gate.authorize(req, **kwargs)
            self._check_cancellation(cancellation_token)

            win = self._window_manager.get_window_by_title(target, app_name=app_name)
            self._check_sensitive_target(target, win)

            session = _detect_session_type()
            if session == "wayland" or not isinstance(
                self._controller.backend, MockInputBackend
            ):
                raise WaylandUnsupportedOperationError(
                    "Arbitrary window switching is unsupported on this display "
                    "session without a privileged compositor protocol. "
                    "No shell workaround was executed."
                )

            return DesktopActionResult(
                success=True,
                action_type=DesktopActionType.WINDOW_INTERACT,
                target=self._sanitize_text(
                    win.window_name, destination="desktop:switch_window"
                ),
                input_type="switch_window",
                status="executed",
                details={
                    "app_name": self._sanitize_text(
                        win.app_name, destination="desktop:switch_window"
                    ),
                },
                backend_used=self._controller.backend.backend_name,
            )

    def run_sequence(
        self,
        actions: Sequence[Callable[[CancellationToken], DesktopActionResult]],
        *,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> List[DesktopActionResult]:
        """Run a bounded sequence of actions, checking cancellation before each."""
        token = cancellation_token or CancellationToken()
        results: List[DesktopActionResult] = []
        try:
            for action_fn in actions:
                self._check_not_closed()
                self._check_cancellation(token)
                res = action_fn(token)
                results.append(res)
                if not res.success:
                    break
        except BaseException:
            token.cancel("Action sequence aborted.")
            raise
        return results

    def close(self) -> None:
        """Close the control session and clean up any owned backend session."""
        with self._lock:
            self._closed = True
            backend = self._controller.backend
            close_fn = getattr(backend, "close_session", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    def __enter__(self) -> "DesktopControlService":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


__all__ = [
    "DEFAULT_CONTROL_BURST",
    "DEFAULT_CONTROL_RPM",
    "DesktopActionPreview",
    "DesktopControlError",
    "DesktopControlRateLimitError",
    "DesktopControlService",
    "DesktopControlStatus",
    "DesktopSensitiveTargetError",
    "MAX_CLICK_BUTTON",
    "MAX_TYPE_TEXT_CHARS",
    "SafeWindowSummary",
]
