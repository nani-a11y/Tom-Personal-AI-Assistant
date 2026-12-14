"""Data models and exception definitions for Tom Desktop Automation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


# -----------------------------------------------------------------------------
# Enums
# -----------------------------------------------------------------------------

class ConnectionState(str, Enum):
    """Lifecycle states of the AT-SPI2 accessibility connection."""

    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    FAILED = "failed"
    CLOSED = "closed"


# -----------------------------------------------------------------------------
# Exceptions Hierarchy
# -----------------------------------------------------------------------------

class DesktopError(Exception):
    """Base domain exception for all desktop automation and accessibility errors."""


class AtspiConnectionError(DesktopError):
    """Raised when an error occurs establishing or managing the AT-SPI2 connection."""


class AccessibilityBusUnavailableError(AtspiConnectionError):
    """Raised when the accessibility D-Bus daemon is unreachable or inactive."""


class AtspiInitializationError(AtspiConnectionError):
    """Raised when Atspi.init() returns a non-zero exit code or fails to initialize."""


class DesktopRootUnavailableError(AtspiConnectionError):
    """Raised when Atspi.get_desktop(0) returns None or cannot be accessed."""


class AtspiDisconnectedError(AtspiConnectionError):
    """Raised when an operation is attempted while the accessibility bus is disconnected."""


class AtspiConnectionTimeoutError(AtspiConnectionError):
    """Raised when an AT-SPI connection operation exceeds the caller's timeout deadline."""


# -----------------------------------------------------------------------------
# Window Management Exceptions (Substage 10.2)
# -----------------------------------------------------------------------------

class WindowManagementError(DesktopError):
    """Base exception for window management and inspection errors."""


class WindowNotFoundError(WindowManagementError):
    """Raised when a specified window cannot be found across applications."""


class WaylandUnsupportedOperationError(WindowManagementError):
    """Raised when an operation is prohibited or unsupported under GNOME Wayland compositor restrictions."""


# -----------------------------------------------------------------------------
# Application Launch Exceptions (Substage 10.2)
# -----------------------------------------------------------------------------

class AppLaunchError(DesktopError):
    """Base exception for desktop application launching errors."""


class AppNotAllowedError(AppLaunchError):
    """Raised when an application is not included in the strict allowlist."""


# -----------------------------------------------------------------------------
# Desktop Authorization Exceptions (Substage 10.3)
# -----------------------------------------------------------------------------

class DesktopAuthorizationError(DesktopError):
    """Base domain exception for desktop authorization and gate enforcement errors."""


class BooleanConfirmationRejectedError(DesktopAuthorizationError, AppLaunchError):
    """Raised when a caller supplies a boolean flag (e.g. confirm=True) in place of an authenticated HumanInteractiveToken."""


class SensitiveAppRequiresAuthError(DesktopAuthorizationError, AppLaunchError):
    """Raised when a sensitive application (e.g. terminal, settings) lacks human interactive authorization."""


class DesktopTokenRequiredError(DesktopAuthorizationError):
    """Raised when an operation requires an affirmative HumanInteractiveToken, but none was provided."""


class DesktopTokenExpiredError(DesktopAuthorizationError):
    """Raised when a supplied HumanInteractiveToken has expired."""


class DesktopTokenReplayError(DesktopAuthorizationError):
    """Raised when an already-consumed HumanInteractiveToken is replayed."""


class DesktopTokenMismatchError(DesktopAuthorizationError):
    """Raised when a HumanInteractiveToken does not match the action_type, target, or action_id."""


class DesktopParameterTamperingError(DesktopAuthorizationError):
    """Raised when action parameters have been modified after authorization or do not match the token's bound fingerprint."""


# -----------------------------------------------------------------------------
# Input Synthesis & Action Controller Exceptions (Substage 10.4)
# -----------------------------------------------------------------------------

class InputControllerError(DesktopError):
    """Base exception for desktop input execution and synthesis errors."""


class CoordinateOutOfBoundsError(InputControllerError):
    """Raised when requested mouse coordinates fall outside target element, active window, or display bounds."""


class AmbiguousTargetError(InputControllerError):
    """Raised when an action target identifier matches multiple distinct controls without a unique selector."""


class SensitiveFieldInputRejectedError(InputControllerError, DesktopAuthorizationError):
    """Raised when keyboard typing is attempted on a password or credential-bearing control."""


class UnsupportedKeyError(InputControllerError):
    """Raised when an unrecognized or unmappable key name is specified for keyboard synthesis."""


class InputBackendUnavailableError(InputControllerError):
    """Raised when the requested input injection backend is unconfigured, disconnected, or unsupported."""


class TargetStateChangedError(InputControllerError):
    """Raised when the target UI element or window state changed between discovery and execution."""


class PortalSessionError(InputControllerError):
    """Base exception for XDG Desktop Portal RemoteDesktop errors."""


class PortalConsentDeniedError(PortalSessionError):
    """Raised when the user denies, cancels, or times out the genuine GNOME RemoteDesktop consent dialog."""


class PortalSessionClosedError(PortalSessionError):
    """Raised when an input operation is attempted on a closed, invalid, or lost RemoteDesktop portal session."""


PortalSessionNotActiveError = PortalSessionClosedError


class WaylandInputDeliveryBlockedError(InputControllerError):
    """Raised when native Wayland input synthesis cannot reach a target due to compositor isolation or lack of portal session."""


class VisualGroundingError(DesktopError):
    """Base exception for visual grounding and target resolution errors."""


class TargetNotFoundError(VisualGroundingError):
    """Raised when no matching desktop target could be resolved for a query."""


class AmbiguousGroundedTargetError(VisualGroundingError):
    """Raised when multiple candidate UI targets match a natural language query without a unique winner."""


class StaleTargetError(VisualGroundingError):
    """Raised when a previously resolved UI target has moved, closed, or become invalid."""


class VisualCaptureUnauthorizedError(VisualGroundingError, DesktopAuthorizationError):
    """Raised when screen capture for visual grounding lacks required authorization."""


class InvalidExecutableError(AppLaunchError):
    """Raised when the resolved executable path does not exist or is not a valid executable file."""


class InvalidArgumentsError(AppLaunchError):
    """Raised when arguments violate safety bounds or contain shell injection characters."""


class AppLaunchExecutionDeferredError(AppLaunchError):
    """Raised when application launch execution is deferred to a future stage per staging policy."""


# -----------------------------------------------------------------------------
# Status Models
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class AccessibilityStatus:
    """Snapshot of desktop accessibility bus status and toolkit capabilities."""

    bus_available: bool
    bus_address: Optional[str] = None
    toolkit_accessibility_enabled: bool = False
    deep_widget_inspection_supported: bool = False
    desktop_application_count: int = 0
    warning_message: Optional[str] = None
    connected_at: Optional[str] = None
    connection_state: ConnectionState = ConnectionState.DISCONNECTED

    @classmethod
    def disconnected(cls, warning: Optional[str] = None) -> AccessibilityStatus:
        """Create a default disconnected status."""
        return cls(
            bus_available=False,
            bus_address=None,
            toolkit_accessibility_enabled=False,
            deep_widget_inspection_supported=False,
            desktop_application_count=0,
            warning_message=warning or "AT-SPI2 connection is disconnected.",
            connected_at=None,
            connection_state=ConnectionState.DISCONNECTED,
        )

    def to_dict(self) -> dict:
        """Convert status to a telemetry-safe dictionary."""
        return {
            "bus_available": self.bus_available,
            "bus_address": self.bus_address,
            "toolkit_accessibility_enabled": self.toolkit_accessibility_enabled,
            "deep_widget_inspection_supported": self.deep_widget_inspection_supported,
            "desktop_application_count": self.desktop_application_count,
            "warning_message": self.warning_message,
            "connected_at": self.connected_at,
            "connection_state": self.connection_state.value,
        }


# -----------------------------------------------------------------------------
# Geometry and Element Models (Substage 10.1.3)
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class BoundingBox:
    """Screen coordinate bounding rectangle for a UI element."""

    x: int
    y: int
    width: int
    height: int

    @property
    def is_empty(self) -> bool:
        """Check whether the rectangle has non-positive area."""
        return self.width <= 0 or self.height <= 0

    def to_dict(self) -> dict:
        """Convert bounding box to dictionary."""
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}

    def contains(self, x: int, y: int) -> bool:
        """Check whether point (x, y) falls inside or on the boundary of this rectangle."""
        if self.is_empty:
            return False
        return self.x <= x <= (self.x + self.width) and self.y <= y <= (self.y + self.height)


@dataclass
class UIElementNode:
    """Represents an accessible UI element node in the desktop hierarchy."""

    name: str
    role: str
    description: str = ""
    states: list[str] = field(default_factory=list)
    extents: Optional[BoundingBox] = None
    actions: list[str] = field(default_factory=list)
    is_sensitive: bool = False
    text_value: Optional[str] = None
    children: list[UIElementNode] = field(default_factory=list)
    path: str = ""
    depth: int = 0
    child_count: int = 0

    def to_dict(self, include_children: bool = True) -> dict:
        """Convert element node to dictionary."""
        data = {
            "name": self.name,
            "role": self.role,
            "description": self.description,
            "states": list(self.states),
            "extents": self.extents.to_dict() if self.extents else None,
            "actions": list(self.actions),
            "is_sensitive": self.is_sensitive,
            "text_value": self.text_value,
            "path": self.path,
            "depth": self.depth,
            "child_count": self.child_count,
        }
        if include_children:
            data["children"] = [c.to_dict(include_children=True) for c in self.children]
        return data

    def find_by_role(self, role: str) -> list[UIElementNode]:
        """Recursively find all descendant elements matching a specific role."""
        results: list[UIElementNode] = []
        target = role.lower().strip()
        if self.role.lower().strip() == target:
            results.append(self)
        for child in self.children:
            results.extend(child.find_by_role(role))
        return results

    def find_by_name(self, name: str, exact: bool = False) -> list[UIElementNode]:
        """Recursively find all descendant elements matching a name substring or exact match."""
        results: list[UIElementNode] = []
        target = name.strip() if exact else name.lower().strip()
        current = self.name.strip() if exact else self.name.lower().strip()
        if (target == current) if exact else (target in current):
            results.append(self)
        for child in self.children:
            results.extend(child.find_by_name(name, exact=exact))
        return results

    def collect_elements(self) -> list[UIElementNode]:
        """Recursively collect self and all descendant UI element nodes."""
        nodes: list[UIElementNode] = [self]
        for child in self.children:
            nodes.extend(child.collect_elements())
        return nodes


@dataclass
class WindowInfo:
    """Information about an accessible top-level window/frame."""

    app_name: str
    window_name: str
    role: str = "frame"
    states: list[str] = field(default_factory=list)
    extents: Optional[BoundingBox] = None
    actions: list[str] = field(default_factory=list)
    is_active: bool = False
    is_focused: bool = False
    inner_tree_available: bool = True
    limitation_note: Optional[str] = None
    root_element: Optional[UIElementNode] = None
    element_count: int = 0

    def to_dict(self, include_tree: bool = True) -> dict:
        """Convert window info to dictionary."""
        return {
            "app_name": self.app_name,
            "window_name": self.window_name,
            "role": self.role,
            "states": list(self.states),
            "extents": self.extents.to_dict() if self.extents else None,
            "actions": list(self.actions),
            "is_active": self.is_active,
            "is_focused": self.is_focused,
            "inner_tree_available": self.inner_tree_available,
            "limitation_note": self.limitation_note,
            "element_count": self.element_count,
            "root_element": self.root_element.to_dict() if (include_tree and self.root_element) else None,
        }


@dataclass
class ApplicationInfo:
    """Information about a registered desktop application."""

    name: str
    role: str = "application"
    app_index: int = 0
    window_count: int = 0
    windows: list[WindowInfo] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Convert application info to dictionary."""
        return {
            "name": self.name,
            "role": self.role,
            "app_index": self.app_index,
            "window_count": self.window_count,
            "windows": [w.to_dict(include_tree=False) for w in self.windows],
        }


@dataclass
class DesktopDiscoveryResult:
    """Full snapshot of desktop applications, windows, and UI element hierarchy."""

    applications: list[ApplicationInfo] = field(default_factory=list)
    windows: list[WindowInfo] = field(default_factory=list)
    active_window: Optional[WindowInfo] = None
    total_elements_discovered: int = 0
    toolkit_accessibility_enabled: bool = False
    timestamp: str = ""
    warning: Optional[str] = None

    def to_dict(self) -> dict:
        """Convert discovery result to dictionary."""
        return {
            "applications": [a.to_dict() for a in self.applications],
            "windows": [w.to_dict(include_tree=True) for w in self.windows],
            "active_window": self.active_window.to_dict(include_tree=False) if self.active_window else None,
            "total_elements_discovered": self.total_elements_discovered,
            "toolkit_accessibility_enabled": self.toolkit_accessibility_enabled,
            "timestamp": self.timestamp,
            "warning": self.warning,
        }


# -----------------------------------------------------------------------------
# Application Launch Models (Substage 10.2)
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class AppLaunchPolicy:
    """Security policy governing application launching and argument validation."""

    allowed_executables: set[str] = field(default_factory=set)
    sensitive_executables: set[str] = field(default_factory=set)
    max_args_count: int = 20
    max_arg_length: int = 256
    allow_custom_env: bool = False
    execution_deferred: bool = True  # In Substage 10.2, execution is deferred by default


@dataclass
class AppLaunchRequest:
    """Request to prepare or launch a desktop application."""

    app_id: str
    args: list[str] = field(default_factory=list)
    working_dir: Optional[str] = None
    auth_token: Optional[Any] = None  # HumanInteractiveToken if sensitive
    dry_run: bool = False


@dataclass
class AppLaunchResult:
    """Outcome of application launch evaluation and execution."""

    success: bool
    app_id: str
    executable_path: str = ""
    pid: Optional[int] = None
    started_at: str = ""
    status: str = ""  # "validated", "deferred", "launched", "dry_run", "rejected"
    policy_decision: str = ""
    error_message: Optional[str] = None

    def to_dict(self) -> dict:
        """Convert launch result to dictionary."""
        return {
            "success": self.success,
            "app_id": self.app_id,
            "executable_path": self.executable_path,
            "pid": self.pid,
            "started_at": self.started_at,
            "status": self.status,
            "policy_decision": self.policy_decision,
            "error_message": self.error_message,
        }


@dataclass
class TrackedProcess:
    """Information about a process launched and monitored by Tom."""

    pid: int
    app_id: str
    executable_path: str
    args: list[str]
    started_at: str
    is_running: bool = True

    def to_dict(self) -> dict:
        """Convert tracked process to dictionary."""
        return {
            "pid": self.pid,
            "app_id": self.app_id,
            "executable_path": self.executable_path,
            "args": list(self.args),
            "started_at": self.started_at,
            "is_running": self.is_running,
        }


# -----------------------------------------------------------------------------
# Desktop Interaction Authorization Models (Substage 10.3)
# -----------------------------------------------------------------------------

class DesktopActionType(str, Enum):
    """Catalog of desktop actions governed by the authorization gate."""

    APP_LAUNCH = "app_launch"
    WINDOW_INTERACT = "window_interact"
    KEYBOARD_INPUT = "keyboard_input"
    MOUSE_INPUT = "mouse_input"
    WINDOW_CLOSE = "window_close"
    SYSTEM_SETTING = "system_setting"


@dataclass
class DesktopActionRequest:
    """Request to authorize or execute a desktop action."""

    action_type: DesktopActionType
    target: str
    parameters: dict[str, Any] = field(default_factory=dict)
    action_id: Optional[str] = None
    is_sensitive: bool = False
    is_destructive: bool = False
    auth_token: Optional[Any] = None  # Expected to be HumanInteractiveToken
    description: str = ""

    def to_dict(self) -> dict:
        return {
            "action_type": self.action_type.value if isinstance(self.action_type, DesktopActionType) else str(self.action_type),
            "target": self.target,
            "parameters": dict(self.parameters),
            "action_id": self.action_id,
            "is_sensitive": self.is_sensitive,
            "is_destructive": self.is_destructive,
            "has_auth_token": self.auth_token is not None,
            "description": self.description,
        }


@dataclass
class DesktopAuthorizationResult:
    """Outcome of desktop authorization evaluation."""

    authorized: bool
    action_type: DesktopActionType
    target: str
    action_id: str
    parameter_fingerprint: str
    token_id: Optional[str] = None
    source: Optional[str] = None
    reason: str = ""
    error_message: Optional[str] = None
    timestamp: str = ""

    def to_dict(self) -> dict:
        return {
            "authorized": self.authorized,
            "action_type": self.action_type.value if isinstance(self.action_type, DesktopActionType) else str(self.action_type),
            "target": self.target,
            "action_id": self.action_id,
            "parameter_fingerprint": self.parameter_fingerprint,
            "token_id": self.token_id,
            "source": self.source,
            "reason": self.reason,
            "error_message": self.error_message,
            "timestamp": self.timestamp,
        }


# -----------------------------------------------------------------------------
# Desktop Input Synthesis Models (Substage 10.4)
# -----------------------------------------------------------------------------

class DesktopInputType(str, Enum):
    """Catalog of discrete input events supported by the action controller."""

    KEY_PRESS = "key_press"
    KEY_RELEASE = "key_release"
    KEY_COMBINATION = "key_combination"
    TYPE_TEXT = "type_text"
    MOUSE_MOVE = "mouse_move"
    MOUSE_CLICK = "mouse_click"
    MOUSE_DOUBLE_CLICK = "mouse_double_click"
    MOUSE_SCROLL = "mouse_scroll"
    ACCESSIBLE_ACTION = "accessible_action"


@dataclass
class DesktopActionResult:
    """Outcome of desktop input synthesis and action execution."""

    success: bool
    action_type: DesktopActionType
    target: str
    input_type: str
    status: str  # "executed", "rejected", "failed", "simulated"
    details: dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""
    error_message: Optional[str] = None
    backend_used: str = ""

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "action_type": self.action_type.value if isinstance(self.action_type, DesktopActionType) else str(self.action_type),
            "target": self.target,
            "input_type": self.input_type,
            "status": self.status,
            "details": dict(self.details),
            "timestamp": self.timestamp,
            "error_message": self.error_message,
            "backend_used": self.backend_used,
        }


# -----------------------------------------------------------------------------
# Visual Grounding Models (Stage 10.5)
# -----------------------------------------------------------------------------

@dataclass
class GroundedTarget:
    """A visually and accessibility-grounded UI control or window target."""

    target_id: str
    name: str
    role: str
    app_name: str
    window_name: str
    screen_bounds: Optional[BoundingBox] = None
    visual_bounds: Optional[BoundingBox] = None
    confidence: float = 0.0
    evidence: list[str] = field(default_factory=list)
    states: list[str] = field(default_factory=list)
    is_safe: bool = True
    needs_confirmation: bool = False
    element_node: Optional[UIElementNode] = None
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "name": self.name,
            "role": self.role,
            "app_name": self.app_name,
            "window_name": self.window_name,
            "screen_bounds": self.screen_bounds.to_dict() if self.screen_bounds else None,
            "visual_bounds": self.visual_bounds.to_dict() if self.visual_bounds else None,
            "confidence": self.confidence,
            "evidence": list(self.evidence),
            "states": list(self.states),
            "is_safe": self.is_safe,
            "needs_confirmation": self.needs_confirmation,
            "timestamp": self.timestamp,
        }


@dataclass
class GroundingResult:
    """Result of natural-language target resolution against visible desktop state."""

    query: str
    candidates: list[GroundedTarget] = field(default_factory=list)
    best_match: Optional[GroundedTarget] = None
    is_ambiguous: bool = False
    ambiguity_reason: Optional[str] = None
    screenshot_acquired: bool = False
    accessibility_used: bool = False
    evidence_summary: str = ""
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "candidates": [c.to_dict() for c in self.candidates],
            "best_match": self.best_match.to_dict() if self.best_match else None,
            "is_ambiguous": self.is_ambiguous,
            "ambiguity_reason": self.ambiguity_reason,
            "screenshot_acquired": self.screenshot_acquired,
            "accessibility_used": self.accessibility_used,
            "evidence_summary": self.evidence_summary,
            "timestamp": self.timestamp,
        }


