"""Secure Desktop Input Synthesis and Action Controller for Tom / OpenJarvis (Substage 10.4).

Provides a controlled, fail-closed desktop input system allowing Tom to perform authorized
keyboard and mouse actions through supported Linux/Wayland mechanisms.

Key Guarantees:
- Strict authorization: every state-changing input action requires a valid, unconsumed
  HumanInteractiveToken bound to action type, target, and canonical parameter fingerprint.
- Immediate single-use consumption: tokens are consumed right before execution.
- Boolean rejection: any caller-supplied boolean confirmation flag raises BooleanConfirmationRejectedError.
- Wayland compatibility: modular backends (AtspiInputBackend, PortalRemoteDesktopBackend, MockInputBackend).
- Bounded coordinates: mouse coordinates are strictly verified against target element/window extents.
- Ambiguity prevention: ambiguous target controls without unique paths fail closed.
- Sensitive field protection: typing into password, PIN, or credential fields is strictly rejected.
- Credential redaction: audit records and logs are sanitized via CredentialStripper.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from openjarvis.automation.permissions import HumanInteractiveToken
from openjarvis.desktop.discovery import DesktopDiscoveryService
from openjarvis.desktop.models import (
    AmbiguousTargetError,
    BooleanConfirmationRejectedError,
    BoundingBox,
    CoordinateOutOfBoundsError,
    DesktopActionRequest,
    DesktopActionResult,
    DesktopActionType,
    DesktopAuthorizationError,
    DesktopInputType,
    DesktopTokenRequiredError,
    InputBackendUnavailableError,
    InputControllerError,
    PortalConsentDeniedError,
    PortalSessionClosedError,
    PortalSessionError,
    SensitiveFieldInputRejectedError,
    TargetStateChangedError,
    UIElementNode,
    UnsupportedKeyError,
    WaylandInputDeliveryBlockedError,
    WaylandUnsupportedOperationError,
    WindowInfo,
    WindowNotFoundError,
)
from openjarvis.desktop.permissions import DesktopAuthorizationGate
from openjarvis.desktop.window_manager import DesktopWindowManager
from openjarvis.security.credential_stripper import CredentialStripper, detect_credential
from openjarvis.security.root_check import ensure_non_root

logger = logging.getLogger(__name__)

# Standard XKB / Gdk keysym values for desktop keyboard synthesis
KEY_NAME_MAP: Dict[str, int] = {
    "return": 0xFF0D,
    "enter": 0xFF0D,
    "linefeed": 0xFF0A,
    "tab": 0xFF09,
    "backspace": 0xFF08,
    "delete": 0xFFFF,
    "del": 0xFFFF,
    "escape": 0xFF1B,
    "esc": 0xFF1B,
    "space": 0x0020,
    "home": 0xFF50,
    "left": 0xFF51,
    "up": 0xFF52,
    "right": 0xFF53,
    "down": 0xFF54,
    "page_up": 0xFF55,
    "pageup": 0xFF55,
    "page_down": 0xFF56,
    "pagedown": 0xFF56,
    "end": 0xFF57,
    "insert": 0xFF63,
    "ctrl": 0xFFE3,
    "control": 0xFFE3,
    "control_l": 0xFFE3,
    "control_r": 0xFFE4,
    "shift": 0xFFE1,
    "shift_l": 0xFFE1,
    "shift_r": 0xFFE2,
    "alt": 0xFFE9,
    "alt_l": 0xFFE9,
    "alt_r": 0xFFEA,
    "meta": 0xFFE7,
    "super": 0xFFEB,
    "super_l": 0xFFEB,
    "super_r": 0xFFEC,
    "win": 0xFFEB,
    "f1": 0xFFBE,
    "f2": 0xFFBF,
    "f3": 0xFFC0,
    "f4": 0xFFC1,
    "f5": 0xFFC2,
    "f6": 0xFFC3,
    "f7": 0xFFC4,
    "f8": 0xFFC5,
    "f9": 0xFFC6,
    "f10": 0xFFC7,
    "f11": 0xFFC8,
    "f12": 0xFFC9,
}

# Regex pattern detecting password or credential control names/descriptions
SENSITIVE_CONTROL_NAME_RE = re.compile(
    r"\b(password|passwd|pwd|passcode|secret|pin|api[-_]?key|private[-_]?key|auth[-_]?token)\b",
    re.IGNORECASE,
)


def resolve_keysym(key_name: str) -> int:
    """Resolve a key identifier into a standard keysym integer.

    Args:
        key_name: Case-insensitive key string (e.g. 'Enter', 'ctrl', 'a', 'F5').

    Returns:
        Integer keysym value.

    Raises:
        UnsupportedKeyError: If key name cannot be resolved.
    """
    clean_key = str(key_name).strip().lower()
    if not clean_key:
        raise UnsupportedKeyError("Key name cannot be empty.")

    if clean_key in KEY_NAME_MAP:
        return KEY_NAME_MAP[clean_key]

    if len(clean_key) == 1:
        return ord(clean_key)

    raise UnsupportedKeyError(f"Unsupported or unrecognized keyboard key name: '{key_name}'.")


# -----------------------------------------------------------------------------
# Input Backend Interfaces & Implementations
# -----------------------------------------------------------------------------

class BaseInputBackend(ABC):
    """Abstract base class for desktop input synthesis backends."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Identifier name of the backend."""

    @property
    def supports_native_wayland(self) -> bool:
        """Whether this backend delivers physical input directly to native Wayland client surfaces."""
        return False

    @abstractmethod
    def is_available(self) -> bool:
        """Check whether the input backend is available and active."""

    @abstractmethod
    def send_key(self, keyval: int, keystring: str, synth_type: str = "press_release") -> bool:
        """Synthesize a keyboard key event."""

    @abstractmethod
    def send_text(self, text: str) -> bool:
        """Synthesize typing a sequence of characters."""

    @abstractmethod
    def move_mouse(self, x: int, y: int) -> bool:
        """Synthesize absolute mouse movement to (x, y)."""

    @abstractmethod
    def click_mouse(self, x: int, y: int, button: int = 1, double: bool = False) -> bool:
        """Synthesize a mouse button click or double-click at (x, y)."""

    @abstractmethod
    def scroll_mouse(self, x: int, y: int, lines: int) -> bool:
        """Synthesize mouse wheel scrolling at (x, y)."""

    @abstractmethod
    def perform_accessible_action(self, element: Any, action_index: int = 0) -> bool:
        """Invoke a semantic AccessibleAction directly on a UI control."""


class AtspiInputBackend(BaseInputBackend):
    """Native AT-SPI2 / D-Bus accessibility event synthesis backend.

    Note on Wayland:
        Under GNOME Wayland, Atspi.generate_keyboard_event() and Atspi.generate_mouse_event()
        rely on the legacy X11 XTest extension bridge in at-spi2-registryd on DISPLAY=:0.
        Mutter isolates native Wayland surfaces from synthetic XTest events. Therefore, while
        API and D-Bus calls return True, native Wayland application windows do NOT receive
        the events. For native Wayland delivery, use PortalRemoteDesktopBackend or semantic
        accessible actions (perform_accessible_action).
    """

    def __init__(self) -> None:
        self._initialized = False

    @property
    def backend_name(self) -> str:
        return "atspi2"

    @property
    def supports_native_wayland(self) -> bool:
        """AT-SPI synthesizes through XTest on DISPLAY=:0; Mutter isolates native Wayland surfaces."""
        return False

    def _ensure_init(self) -> bool:
        if self._initialized:
            return True
        try:
            import gi
            gi.require_version("Atspi", "2.0")
            from gi.repository import Atspi
            res = Atspi.init()
            self._initialized = (res == 0 or getattr(Atspi, "is_initialized", lambda: True)())
            return self._initialized
        except Exception as exc:
            logger.warning("AtspiInputBackend initialization failed: %s", exc)
            return False

    def is_available(self) -> bool:
        try:
            return self._ensure_init()
        except Exception:
            return False

    def send_key(self, keyval: int, keystring: str, synth_type: str = "press_release") -> bool:
        if not self._ensure_init():
            return False
        from gi.repository import Atspi

        synth_type_lower = synth_type.lower()
        if synth_type_lower == "press":
            atspi_type = Atspi.KeySynthType.PRESS
        elif synth_type_lower == "release":
            atspi_type = Atspi.KeySynthType.RELEASE
        elif synth_type_lower == "string":
            atspi_type = Atspi.KeySynthType.STRING
        else:
            atspi_type = Atspi.KeySynthType.PRESSRELEASE

        try:
            return bool(Atspi.generate_keyboard_event(keyval, keystring, atspi_type))
        except Exception as exc:
            logger.warning("AT-SPI generate_keyboard_event failed: %s", exc)
            return False

    def send_text(self, text: str) -> bool:
        if not self._ensure_init():
            return False
        from gi.repository import Atspi
        try:
            return bool(Atspi.generate_keyboard_event(0, text, Atspi.KeySynthType.STRING))
        except Exception as exc:
            logger.warning("AT-SPI send_text failed: %s", exc)
            return False

    def move_mouse(self, x: int, y: int) -> bool:
        if not self._ensure_init():
            return False
        from gi.repository import Atspi
        try:
            return bool(Atspi.generate_mouse_event(int(x), int(y), "abs"))
        except Exception as exc:
            logger.warning("AT-SPI move_mouse failed: %s", exc)
            return False

    def click_mouse(self, x: int, y: int, button: int = 1, double: bool = False) -> bool:
        if not self._ensure_init():
            return False
        from gi.repository import Atspi

        # In AT-SPI: "b1c" = button 1 click, "b1d" = button 1 double click
        btn = max(1, min(3, int(button)))
        action_name = f"b{btn}d" if double else f"b{btn}c"
        try:
            # First position mouse, then click
            Atspi.generate_mouse_event(int(x), int(y), "abs")
            return bool(Atspi.generate_mouse_event(int(x), int(y), action_name))
        except Exception as exc:
            logger.warning("AT-SPI click_mouse failed: %s", exc)
            return False

    def scroll_mouse(self, x: int, y: int, lines: int) -> bool:
        if not self._ensure_init():
            return False
        from gi.repository import Atspi

        # In AT-SPI mouse events: b4c = scroll up, b5c = scroll down
        count = abs(int(lines))
        action_name = "b4c" if lines > 0 else "b5c"
        try:
            Atspi.generate_mouse_event(int(x), int(y), "abs")
            success = True
            for _ in range(max(1, count)):
                if not Atspi.generate_mouse_event(int(x), int(y), action_name):
                    success = False
            return success
        except Exception as exc:
            logger.warning("AT-SPI scroll_mouse failed: %s", exc)
            return False

    def perform_accessible_action(self, element: Any, action_index: int = 0) -> bool:
        try:
            if hasattr(element, "do_action"):
                return bool(element.do_action(int(action_index)))
            return False
        except Exception as exc:
            logger.warning("AT-SPI perform_accessible_action failed: %s", exc)
            return False


class MockInputBackend(BaseInputBackend):
    """In-memory event recording backend for deterministic unit and regression testing."""

    def __init__(self, available: bool = True, simulate_failure: bool = False) -> None:
        self.available = available
        self.simulate_failure = simulate_failure
        self.key_events: List[Dict[str, Any]] = []
        self.text_events: List[str] = []
        self.mouse_moves: List[Tuple[int, int]] = []
        self.mouse_clicks: List[Dict[str, Any]] = []
        self.mouse_scrolls: List[Dict[str, Any]] = []
        self.action_events: List[Dict[str, Any]] = []

    @property
    def backend_name(self) -> str:
        return "mock"

    @property
    def supports_native_wayland(self) -> bool:
        return True

    def is_available(self) -> bool:
        return self.available

    def send_key(self, keyval: int, keystring: str, synth_type: str = "press_release") -> bool:
        if not self.available or self.simulate_failure:
            return False
        self.key_events.append({"keyval": keyval, "keystring": keystring, "synth_type": synth_type})
        return True

    def send_text(self, text: str) -> bool:
        if not self.available or self.simulate_failure:
            return False
        self.text_events.append(text)
        return True

    def move_mouse(self, x: int, y: int) -> bool:
        if not self.available or self.simulate_failure:
            return False
        self.mouse_moves.append((x, y))
        return True

    def click_mouse(self, x: int, y: int, button: int = 1, double: bool = False) -> bool:
        if not self.available or self.simulate_failure:
            return False
        self.mouse_clicks.append({"x": x, "y": y, "button": button, "double": double})
        return True

    def scroll_mouse(self, x: int, y: int, lines: int) -> bool:
        if not self.available or self.simulate_failure:
            return False
        self.mouse_scrolls.append({"x": x, "y": y, "lines": lines})
        return True

    def perform_accessible_action(self, element: Any, action_index: int = 0) -> bool:
        if not self.available or self.simulate_failure:
            return False
        self.action_events.append({"element": str(element), "action_index": action_index})
        return True


# -----------------------------------------------------------------------------
# Action Controller
# -----------------------------------------------------------------------------

class DesktopActionController:
    """Secure, authorized desktop input and action execution coordinator."""

    def __init__(
        self,
        auth_gate: Optional[DesktopAuthorizationGate] = None,
        backend: Optional[BaseInputBackend] = None,
        discovery_service: Optional[DesktopDiscoveryService] = None,
        window_manager: Optional[DesktopWindowManager] = None,
        max_screen_width: int = 3840,
        max_screen_height: int = 2160,
    ) -> None:
        """Initialize the desktop action controller.

        Args:
            auth_gate: DesktopAuthorizationGate enforcing token checks and single-use consumption.
            backend: BaseInputBackend implementation (defaults to AtspiInputBackend).
            discovery_service: DesktopDiscoveryService for UI inspection.
            window_manager: DesktopWindowManager for active window queries.
            max_screen_width: Maximum valid screen coordinate X.
            max_screen_height: Maximum valid screen coordinate Y.
        """
        ensure_non_root("DesktopActionController")
        self._lock = threading.Lock()
        self._auth_gate = auth_gate or DesktopAuthorizationGate()
        self._backend = backend or AtspiInputBackend()
        self._discovery = discovery_service or DesktopDiscoveryService()
        self._window_manager = window_manager or DesktopWindowManager(self._discovery)
        self._max_screen_width = max(100, int(max_screen_width))
        self._max_screen_height = max(100, int(max_screen_height))
        self._stripper = CredentialStripper()

    @property
    def auth_gate(self) -> DesktopAuthorizationGate:
        """Access the bound desktop authorization gate."""
        return self._auth_gate

    @property
    def backend(self) -> BaseInputBackend:
        """Access the bound input synthesis backend."""
        return self._backend

    @property
    def window_manager(self) -> DesktopWindowManager:
        """Access the window manager."""
        return self._window_manager

    # -------------------------------------------------------------------------
    # Safety Checkers & Resolvers
    # -------------------------------------------------------------------------

    def _check_sensitive_field(
        self,
        target_element: Optional[UIElementNode],
        text: str,
    ) -> None:
        """Verify that target control and text do not expose or type passwords/credentials.

        Raises:
            SensitiveFieldInputRejectedError: If target is a password field or text contains credentials.
        """
        # 1. Target element inspection
        if target_element is not None:
            if target_element.is_sensitive:
                raise SensitiveFieldInputRejectedError(
                    f"Input rejected: target element '{target_element.name}' is marked sensitive."
                )

            role_norm = str(target_element.role).strip().lower()
            if role_norm in ("password_text", "password text", "password"):
                raise SensitiveFieldInputRejectedError(
                    f"Input rejected: target element '{target_element.name}' is a password field (role={target_element.role})."
                )

            states_lower = {str(s).lower() for s in target_element.states}
            if "protected" in states_lower or "sensitive" in states_lower:
                raise SensitiveFieldInputRejectedError(
                    f"Input rejected: target element '{target_element.name}' has protected accessibility state."
                )

            if SENSITIVE_CONTROL_NAME_RE.search(target_element.name) or SENSITIVE_CONTROL_NAME_RE.search(target_element.description):
                raise SensitiveFieldInputRejectedError(
                    f"Input rejected: target element name or description indicates credential field ('{target_element.name}')."
                )

        # 2. Text inspection: check for recognized credentials/keys
        detected_secret = detect_credential(text)
        if detected_secret:
            raise SensitiveFieldInputRejectedError(
                f"Input rejected: text payload contains detected credential ({detected_secret}). Typing secrets is forbidden."
            )

    def _validate_coordinates(
        self,
        x: int,
        y: int,
        bounds: Optional[BoundingBox] = None,
    ) -> None:
        """Verify that target coordinates fall strictly within allowable boundaries.

        Raises:
            CoordinateOutOfBoundsError: If coordinates are out of bounds or negative.
        """
        if x < 0 or y < 0:
            raise CoordinateOutOfBoundsError(f"Coordinates cannot be negative: ({x}, {y}).")

        if x > self._max_screen_width or y > self._max_screen_height:
            raise CoordinateOutOfBoundsError(
                f"Coordinates ({x}, {y}) exceed maximum screen bounds ({self._max_screen_width}, {self._max_screen_height})."
            )

        if bounds is not None:
            if not bounds.contains(x, y):
                raise CoordinateOutOfBoundsError(
                    f"Coordinates ({x}, {y}) fall outside target bounding box {bounds.to_dict()}."
                )

    def resolve_target_element(
        self,
        app_name: str,
        element_name: str,
        role: Optional[str] = None,
    ) -> UIElementNode:
        """Resolve a specific, unambiguous UI element in an open application.

        Args:
            app_name: Target application name.
            element_name: Accessible element name substring or exact match.
            role: Optional accessible role filter.

        Returns:
            Resolved unambiguous UIElementNode.

        Raises:
            WindowNotFoundError: If the target application window cannot be found.
            AmbiguousTargetError: If multiple distinct controls match without a unique selector.
            InputControllerError: If no element matches.
        """
        windows = self._window_manager.list_windows(app_name)
        if not windows:
            raise WindowNotFoundError(f"No open window found for application '{app_name}'.")

        matches: List[UIElementNode] = []
        target_name_clean = element_name.strip().lower()

        for win in windows:
            inspected = self._discovery.inspect_window(win, max_depth=5)
            if not inspected or not inspected.root_element:
                continue

            found_nodes = inspected.root_element.find_by_name(target_name_clean)
            for node in found_nodes:
                if role is not None and node.role.lower().strip() != role.lower().strip():
                    continue
                matches.append(node)

        if not matches:
            raise InputControllerError(
                f"Target element '{element_name}' (role={role}) not found in application '{app_name}'."
            )

        if len(matches) > 1:
            # Check if all matches share identical identity or if genuinely ambiguous
            distinct_names = [f"role={m.role}, path={m.path}" for m in matches[:5]]
            raise AmbiguousTargetError(
                f"Ambiguous target: found {len(matches)} controls matching '{element_name}' in '{app_name}'. "
                f"Candidates: {'; '.join(distinct_names)}."
            )

        return matches[0]

    def verify_target_element_active(self, element: UIElementNode) -> None:
        """Verify that a target element has not become defunct or invalid before dispatch.

        Raises:
            TargetStateChangedError: If element is in an invalid state.
        """
        states_lower = {str(s).lower() for s in element.states}
        if "defunct" in states_lower or "invalid" in states_lower:
            raise TargetStateChangedError(
                f"Target element '{element.name}' became defunct or was destroyed before input dispatch."
            )

    # -------------------------------------------------------------------------
    # Unified Execution Engine
    # -------------------------------------------------------------------------

    def execute_action(
        self,
        request: DesktopActionRequest,
        target_element: Optional[UIElementNode] = None,
        bounds: Optional[BoundingBox] = None,
        **kwargs: Any,
    ) -> DesktopActionResult:
        """Authorize and execute a desktop input action under strict gate enforcement.

        Args:
            request: Action request specifying action_type, target, parameters, and auth_token.
            target_element: Optional UIElementNode providing target control boundaries and state.
            bounds: Optional explicit BoundingBox coordinate bounds.
            **kwargs: Extra parameters (checked for forbidden boolean flags).

        Returns:
            DesktopActionResult recording execution status and audit details.

        Raises:
            BooleanConfirmationRejectedError: If any boolean confirmation argument is detected.
            DesktopTokenRequiredError: If an interactive token is required but missing.
            DesktopTokenExpiredError: If token has expired.
            DesktopTokenReplayError: If token was already consumed.
            DesktopTokenMismatchError: If token does not match action_type or target.
            DesktopParameterTamperingError: If parameters have been altered.
            CoordinateOutOfBoundsError: If coordinates are out of target bounds.
            SensitiveFieldInputRejectedError: If typing into password/credential fields.
            UnsupportedKeyError: If key name is unrecognized.
            InputBackendUnavailableError: If input backend is offline or unsupported.
        """
        now_iso = datetime.now(timezone.utc).isoformat()

        # Infer input type for auditing
        if request.action_type == DesktopActionType.KEYBOARD_INPUT:
            if "text" in request.parameters:
                input_type_str = DesktopInputType.TYPE_TEXT.value
            elif "+" in str(request.parameters.get("key_name", "")):
                input_type_str = DesktopInputType.KEY_COMBINATION.value
            else:
                input_type_str = DesktopInputType.KEY_PRESS.value
        elif request.action_type == DesktopActionType.MOUSE_INPUT:
            sub = request.parameters.get("sub_type", "click")
            if sub == "move":
                input_type_str = DesktopInputType.MOUSE_MOVE.value
            elif sub == "double_click":
                input_type_str = DesktopInputType.MOUSE_DOUBLE_CLICK.value
            elif sub == "scroll":
                input_type_str = DesktopInputType.MOUSE_SCROLL.value
            else:
                input_type_str = DesktopInputType.MOUSE_CLICK.value
        elif request.action_type == DesktopActionType.WINDOW_INTERACT:
            input_type_str = DesktopInputType.ACCESSIBLE_ACTION.value
        else:
            input_type_str = str(request.parameters.get("input_type", request.action_type.value))

        with self._lock:
            # 1. Safety Pre-checks before authorization
            if request.action_type == DesktopActionType.KEYBOARD_INPUT:
                text_to_type = request.parameters.get("text")
                if text_to_type is not None:
                    self._check_sensitive_field(target_element, str(text_to_type))

                key_name = request.parameters.get("key_name")
                if key_name is not None:
                    str_key = str(key_name).strip().lower()
                    if "+" in str_key:
                        for part in str_key.split("+"):
                            resolve_keysym(part.strip())
                    else:
                        resolve_keysym(str_key)

            elif request.action_type == DesktopActionType.MOUSE_INPUT:
                x = request.parameters.get("x")
                y = request.parameters.get("y")
                if x is not None and y is not None:
                    eff_bounds = bounds or (target_element.extents if target_element else None)
                    self._validate_coordinates(int(x), int(y), eff_bounds)

            # Target element active state verification
            if target_element is not None:
                self.verify_target_element_active(target_element)

            # Native Wayland delivery requirement check
            require_native = bool(kwargs.pop("require_native_wayland", False))
            if require_native and not self._backend.supports_native_wayland:
                raise WaylandInputDeliveryBlockedError(
                    f"Action strictly requires native Wayland delivery, but backend '{self._backend.backend_name}' "
                    "cannot synthesize to native Wayland client surfaces (isolated via XTest)."
                )

            # 2. Authorization and Atomic Single-Use Token Consumption
            # Fails closed immediately if token is missing, expired, replayed, mismatched, or tampered.
            # Consumes the single-use token in DesktopAuthorizationGate and ApprovalStore.
            auth_res = self._auth_gate.authorize(request, **kwargs)

            # 3. Backend Availability Check
            if not self._backend.is_available():
                msg = f"Input backend '{self._backend.backend_name}' is unavailable or disconnected."
                logger.error(msg)
                raise InputBackendUnavailableError(msg)

            # 4. Dispatch to Input Backend
            success = False
            details: Dict[str, Any] = {
                "input_type": input_type_str,
                "token_id": auth_res.token_id,
                "action_id": auth_res.action_id,
            }

            if request.action_type == DesktopActionType.KEYBOARD_INPUT:
                text = request.parameters.get("text")
                key_name = request.parameters.get("key_name")
                synth_type = str(request.parameters.get("synth_type", "press_release"))

                if text is not None:
                    success = self._backend.send_text(str(text))
                    details["char_count"] = len(str(text))
                elif key_name is not None:
                    str_key = str(key_name).strip().lower()
                    if "+" in str_key:
                        parts = [p.strip() for p in str_key.split("+")]
                        for mod in parts[:-1]:
                            self._backend.send_key(resolve_keysym(mod), mod, synth_type="press")
                        final_k = parts[-1]
                        success = self._backend.send_key(resolve_keysym(final_k), final_k, synth_type=synth_type)
                        for mod in reversed(parts[:-1]):
                            self._backend.send_key(resolve_keysym(mod), mod, synth_type="release")
                        details["key_name"] = str_key
                        details["synth_type"] = "key_combination" if synth_type == "press_release" else synth_type
                    else:
                        keyval = resolve_keysym(str_key)
                        success = self._backend.send_key(keyval, str_key, synth_type=synth_type)
                        details["key_name"] = str_key
                        details["synth_type"] = synth_type

            elif request.action_type == DesktopActionType.MOUSE_INPUT:
                sub_type = str(request.parameters.get("sub_type", "click")).lower()
                x = int(request.parameters.get("x", 0))
                y = int(request.parameters.get("y", 0))
                details["x"] = x
                details["y"] = y

                if sub_type == "move":
                    success = self._backend.move_mouse(x, y)
                elif sub_type in ("click", "double_click"):
                    button = int(request.parameters.get("button", 1))
                    double = sub_type == "double_click" or bool(request.parameters.get("double", False))
                    details["button"] = button
                    details["double"] = double
                    success = self._backend.click_mouse(x, y, button=button, double=double)
                elif sub_type == "scroll":
                    lines = int(request.parameters.get("lines", 1))
                    details["lines"] = lines
                    success = self._backend.scroll_mouse(x, y, lines=lines)
                else:
                    success = self._backend.click_mouse(x, y)

            elif request.action_type == DesktopActionType.WINDOW_INTERACT:
                action_idx = int(request.parameters.get("action_index", 0))
                raw_element = getattr(target_element, "_raw_accessible", target_element)
                success = self._backend.perform_accessible_action(raw_element, action_index=action_idx)
                details["action_index"] = action_idx

            else:
                raise InputControllerError(f"Unsupported action_type for input controller: {request.action_type}")

            status_str = "executed" if success else "failed"
            safe_target = self._stripper.strip(request.target)
            logger.info(
                "Input action '%s' (%s) on '%s': status=%s (backend=%s)",
                request.action_type.value,
                input_type_str,
                safe_target,
                status_str,
                self._backend.backend_name,
            )

            return DesktopActionResult(
                success=success,
                action_type=request.action_type,
                target=request.target,
                input_type=input_type_str,
                status=status_str,
                details=details,
                timestamp=now_iso,
                error_message=None if success else "Backend event synthesis failed.",
                backend_used=self._backend.backend_name,
            )

    # -------------------------------------------------------------------------
    # Typed Convenience Methods
    # -------------------------------------------------------------------------

    def type_text(
        self,
        request: DesktopActionRequest,
        text: Optional[str] = None,
        target_element: Optional[UIElementNode] = None,
        **kwargs: Any,
    ) -> DesktopActionResult:
        """Type text into the active or targeted UI control."""
        eff_text = text if text is not None else str(request.parameters.get("text", ""))
        self._check_sensitive_field(target_element, eff_text)
        if text is not None and "text" not in request.parameters:
            request.parameters["text"] = text
        return self.execute_action(request, target_element=target_element, **kwargs)

    def press_key(
        self,
        request: DesktopActionRequest,
        key_name: Optional[str] = None,
        synth_type: str = "press_release",
        **kwargs: Any,
    ) -> DesktopActionResult:
        """Press or release a keyboard key."""
        eff_key = key_name if key_name is not None else str(request.parameters.get("key_name", ""))
        eff_clean = str(eff_key).strip().lower()
        if "+" in eff_clean:
            for part in eff_clean.split("+"):
                resolve_keysym(part.strip())
        else:
            resolve_keysym(eff_clean)
        if key_name is not None and "key_name" not in request.parameters:
            request.parameters["key_name"] = key_name
        if "synth_type" not in request.parameters:
            request.parameters["synth_type"] = synth_type
        return self.execute_action(request, **kwargs)

    def move_mouse(
        self,
        request: DesktopActionRequest,
        x: Optional[int] = None,
        y: Optional[int] = None,
        bounds: Optional[BoundingBox] = None,
        **kwargs: Any,
    ) -> DesktopActionResult:
        """Move the mouse pointer to screen coordinates (x, y)."""
        eff_x = x if x is not None else request.parameters.get("x", 0)
        eff_y = y if y is not None else request.parameters.get("y", 0)
        self._validate_coordinates(int(eff_x), int(eff_y), bounds=bounds)
        if x is not None and "x" not in request.parameters:
            request.parameters["x"] = x
        if y is not None and "y" not in request.parameters:
            request.parameters["y"] = y
        if "sub_type" not in request.parameters:
            request.parameters["sub_type"] = "move"
        return self.execute_action(request, bounds=bounds, **kwargs)

    def click_mouse(
        self,
        request: DesktopActionRequest,
        x: Optional[int] = None,
        y: Optional[int] = None,
        button: int = 1,
        double: bool = False,
        bounds: Optional[BoundingBox] = None,
        **kwargs: Any,
    ) -> DesktopActionResult:
        """Click or double-click the mouse at screen coordinates (x, y)."""
        eff_x = x if x is not None else request.parameters.get("x", 0)
        eff_y = y if y is not None else request.parameters.get("y", 0)
        self._validate_coordinates(int(eff_x), int(eff_y), bounds=bounds)
        if x is not None and "x" not in request.parameters:
            request.parameters["x"] = x
        if y is not None and "y" not in request.parameters:
            request.parameters["y"] = y
        if "button" not in request.parameters:
            request.parameters["button"] = button
        if "double" not in request.parameters:
            request.parameters["double"] = double
        if "sub_type" not in request.parameters:
            request.parameters["sub_type"] = "double_click" if double else "click"
        return self.execute_action(request, bounds=bounds, **kwargs)

    def scroll_mouse(
        self,
        request: DesktopActionRequest,
        x: Optional[int] = None,
        y: Optional[int] = None,
        lines: int = 1,
        bounds: Optional[BoundingBox] = None,
        **kwargs: Any,
    ) -> DesktopActionResult:
        """Scroll the mouse wheel at screen coordinates (x, y)."""
        eff_x = x if x is not None else request.parameters.get("x", 0)
        eff_y = y if y is not None else request.parameters.get("y", 0)
        self._validate_coordinates(int(eff_x), int(eff_y), bounds=bounds)
        if x is not None and "x" not in request.parameters:
            request.parameters["x"] = x
        if y is not None and "y" not in request.parameters:
            request.parameters["y"] = y
        if "lines" not in request.parameters:
            request.parameters["lines"] = lines
        if "sub_type" not in request.parameters:
            request.parameters["sub_type"] = "scroll"
        return self.execute_action(request, bounds=bounds, **kwargs)

    def invoke_accessible_action(
        self,
        request: DesktopActionRequest,
        target_element: UIElementNode,
        action_index: int = 0,
        **kwargs: Any,
    ) -> DesktopActionResult:
        """Invoke a semantic AccessibleAction directly on an accessible UI element."""
        if "action_index" not in request.parameters:
            request.parameters["action_index"] = action_index
        return self.execute_action(request, target_element=target_element, **kwargs)


from openjarvis.desktop.portal_backend import PortalRemoteDesktopBackend

__all__ = [
    "AtspiInputBackend",
    "BaseInputBackend",
    "DesktopActionController",
    "KEY_NAME_MAP",
    "MockInputBackend",
    "PortalRemoteDesktopBackend",
    "resolve_keysym",
]
