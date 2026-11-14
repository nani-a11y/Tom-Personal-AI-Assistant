"""Desktop Accessibility Discovery & UI Element Inspection for Tom / OpenJarvis.

Provides bounded, read-only AT-SPI2 accessibility tree traversal, application discovery,
window management metadata, and UI element hierarchy inspection with strict sensitive-data
redaction and cyclic reference protection.
"""

from __future__ import annotations

import concurrent.futures
from datetime import datetime, timezone
import logging
import threading
from typing import Any, List, Optional, Set, Tuple, Union
import warnings

try:
    import gi
    gi.require_version("Atspi", "2.0")
except Exception:
    pass

from openjarvis.desktop.connection import AtspiConnectionManager
from openjarvis.desktop.models import (
    ApplicationInfo,
    AtspiConnectionError,
    AtspiConnectionTimeoutError,
    AtspiDisconnectedError,
    BoundingBox,
    DesktopDiscoveryResult,
    DesktopError,
    UIElementNode,
    WindowInfo,
)
from openjarvis.security.credential_stripper import CredentialStripper

logger = logging.getLogger(__name__)

# Bounding limits for recursive UI hierarchy traversal
DEFAULT_MAX_DEPTH = 5
MAX_ALLOWED_DEPTH = 15
DEFAULT_MAX_ELEMENTS = 250
MAX_ALLOWED_ELEMENTS = 1000

# Roles recognized as top-level window frames
WINDOW_ROLES = {
    "frame",
    "window",
    "dialog",
    "alert",
    "file chooser",
    "color chooser",
    "font chooser",
}

# Roles recognized as sensitive password fields
PASSWORD_ROLES = {
    "password text",
    "password",
}

# Substrings indicating sensitive credential or password fields across role, name, and description
SENSITIVE_KEYWORDS = {
    "password",
    "passwd",
    "secret",
    "credential",
    "auth_token",
    "token",
    "api_key",
    "apikey",
    "private_key",
    "passcode",
    "pin",
}


def safe_get_action_name(acc: Any, index: int) -> str:
    """Retrieve accessible action name using modern localized name first, then safe scoped fallback.

    Avoids global warning suppression while preventing runtime DeprecationWarning spam.
    """
    try:
        if hasattr(acc, "get_localized_name"):
            loc = acc.get_localized_name(index)
            if loc and loc.strip():
                return loc.strip()
    except Exception:
        pass

    try:
        if hasattr(acc, "get_action_name"):
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    category=DeprecationWarning,
                    message=".*Atspi.Action.get_action_name.*",
                )
                name = acc.get_action_name(index)
                if name and name.strip():
                    return name.strip()
    except Exception:
        pass

    return ""


def safe_get_text(acc: Any, start: int = 0, end: int = 100) -> Optional[str]:
    """Retrieve text content safely from an accessible object without deprecation warnings.

    Prioritizes modern Atspi.Text interface call over deprecated AtspiAccessible method.
    """
    try:
        if hasattr(acc, "is_text") and not acc.is_text():
            return None
    except Exception:
        return None

    # 1. Try canonical Atspi.Text interface function
    try:
        from gi.repository import Atspi
        if hasattr(Atspi, "Text") and hasattr(Atspi.Text, "get_text"):
            text = Atspi.Text.get_text(acc, start, end)
            if text and text.strip():
                return text.strip()
            return None
    except Exception:
        pass

    # 2. Scoped fallback for mocks or older runtimes
    try:
        if hasattr(acc, "get_text"):
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    category=DeprecationWarning,
                    message=".*Atspi.Accessible.get_text.*",
                )
                text = acc.get_text(start, end)
                if text and text.strip():
                    return text.strip()
    except Exception:
        pass

    return None


class DesktopDiscoveryService:
    """Read-only desktop accessibility discovery and element inspection service.

    Reuses AtspiConnectionManager for lifecycle, manages bounded tree traversal,
    handles missing or dead accessible references, and redacts sensitive field data.
    """

    def __init__(self, connection_manager: Optional[AtspiConnectionManager] = None) -> None:
        """Initialize discovery service with an optional shared connection manager."""
        self._conn = connection_manager or AtspiConnectionManager(auto_connect=False)
        self._stripper = CredentialStripper()

    @property
    def connection_manager(self) -> AtspiConnectionManager:
        """Get the underlying connection manager."""
        return self._conn

    def _ensure_connected(self) -> Any:
        """Ensure connection manager is connected and return desktop root object."""
        if not self._conn.is_connected():
            self._conn.connect()
        return self._conn.get_desktop_root()

    def list_applications(self) -> List[ApplicationInfo]:
        """Enumerate registered desktop applications and their top-level windows.

        Handles applications that disappear or crash during enumeration without failing.
        """
        root = self._ensure_connected()
        apps: List[ApplicationInfo] = []

        try:
            app_count = root.get_child_count()
        except Exception as exc:
            logger.error("Failed to query desktop application count: %s", exc)
            return []

        for i in range(app_count):
            try:
                app_acc = root.get_child_at_index(i)
                if app_acc is None:
                    continue
                app_name = app_acc.get_name() or f"application_{i}"
                app_role = app_acc.get_role_name() or "application"

                # Discover top-level windows for this application
                windows: List[WindowInfo] = []
                try:
                    win_count = app_acc.get_child_count()
                    for j in range(win_count):
                        win_acc = app_acc.get_child_at_index(j)
                        if win_acc is None:
                            continue
                        win_info = self._read_window_metadata(app_name, win_acc)
                        if win_info is not None:
                            windows.append(win_info)
                except Exception as win_exc:
                    logger.debug("Error reading windows for application '%s': %s", app_name, win_exc)

                apps.append(
                    ApplicationInfo(
                        name=app_name,
                        role=app_role,
                        app_index=i,
                        window_count=len(windows),
                        windows=windows,
                    )
                )
            except Exception as app_exc:
                logger.debug("Application at index %d unavailable or terminated: %s", i, app_exc)
                continue

        return apps

    def list_windows(self) -> List[WindowInfo]:
        """Collect all open accessible top-level windows across all applications."""
        windows: List[WindowInfo] = []
        for app in self.list_applications():
            windows.extend(app.windows)
        return windows

    def get_active_window(self) -> Optional[WindowInfo]:
        """Retrieve the currently active or focused top-level window.

        Prioritizes windows with ACTIVE state, falling back to FOCUSED state.
        """
        windows = self.list_windows()
        active_candidate: Optional[WindowInfo] = None
        focused_candidate: Optional[WindowInfo] = None

        for win in windows:
            if win.is_active:
                return win
            if win.is_focused and focused_candidate is None:
                focused_candidate = win

        return active_candidate or focused_candidate or (windows[0] if windows else None)

    def _read_window_metadata(self, app_name: str, win_acc: Any) -> Optional[WindowInfo]:
        """Extract metadata, bounding box, states, and actions from a top-level window accessible."""
        try:
            win_name = win_acc.get_name() or "Untitled Window"
            role = win_acc.get_role_name() or "frame"

            # State inspection
            states: List[str] = []
            is_active = False
            is_focused = False
            try:
                state_set = win_acc.get_state_set()
                from gi.repository import Atspi
                if state_set.contains(Atspi.StateType.ACTIVE):
                    states.append("ACTIVE")
                    is_active = True
                if state_set.contains(Atspi.StateType.FOCUSED):
                    states.append("FOCUSED")
                    is_focused = True
                if state_set.contains(Atspi.StateType.VISIBLE):
                    states.append("VISIBLE")
                if state_set.contains(Atspi.StateType.SHOWING):
                    states.append("SHOWING")
                if state_set.contains(Atspi.StateType.MAXIMIZED):
                    states.append("MAXIMIZED")
                if state_set.contains(Atspi.StateType.MINIMIZED):
                    states.append("MINIMIZED")
            except Exception as st_exc:
                logger.debug("Failed reading states for window '%s': %s", win_name, st_exc)

            # Geometry / Extents
            extents: Optional[BoundingBox] = None
            try:
                if win_acc.is_component():
                    from gi.repository import Atspi
                    rect = win_acc.get_extents(Atspi.CoordType.SCREEN)
                    extents = BoundingBox(x=rect.x, y=rect.y, width=rect.width, height=rect.height)
            except Exception as ext_exc:
                logger.debug("Failed reading extents for window '%s': %s", win_name, ext_exc)

            # Actions
            actions: List[str] = []
            try:
                if win_acc.is_action():
                    n_actions = win_acc.get_n_actions()
                    for idx in range(min(n_actions, 10)):
                        act_name = safe_get_action_name(win_acc, idx)
                        if act_name:
                            actions.append(act_name)
            except Exception as act_exc:
                logger.debug("Failed reading actions for window '%s': %s", win_name, act_exc)

            # Toolkit accessibility limitation detection
            inner_tree_available = True
            limitation_note: Optional[str] = None
            try:
                child_count = win_acc.get_child_count()
                if child_count > 0:
                    first_child = win_acc.get_child_at_index(0)
                    if first_child is None:
                        inner_tree_available = False
                        limitation_note = (
                            "Inner UI tree is unpopulated by the toolkit (toolkit-accessibility is disabled in desktop settings)."
                        )
            except Exception:
                pass

            return WindowInfo(
                app_name=app_name,
                window_name=win_name,
                role=role,
                states=states,
                extents=extents,
                actions=actions,
                is_active=is_active,
                is_focused=is_focused,
                inner_tree_available=inner_tree_available,
                limitation_note=limitation_note,
                element_count=0,
            )
        except Exception as exc:
            logger.debug("Error extracting window metadata: %s", exc)
            return None

    def inspect_window(
        self,
        window_target: Union[WindowInfo, str, Any],
        max_depth: int = DEFAULT_MAX_DEPTH,
        max_elements: int = DEFAULT_MAX_ELEMENTS,
        cancel_event: Optional[threading.Event] = None,
    ) -> WindowInfo:
        """Inspect the full accessible UI element hierarchy for a specific window.

        Args:
            window_target: A WindowInfo object, window title substring, or raw Atspi.Accessible.
            max_depth: Maximum recursion depth (clamped between 1 and 15).
            max_elements: Maximum element count limit (clamped between 10 and 1000).
            cancel_event: Optional threading.Event to abort traversal if cancelled.

        Returns:
            WindowInfo populated with root_element hierarchy tree and element_count.
        """
        clamped_depth = min(max(1, max_depth), MAX_ALLOWED_DEPTH)
        clamped_elements = min(max(10, max_elements), MAX_ALLOWED_ELEMENTS)

        # 1. Resolve target accessible object
        win_info, win_acc = self._resolve_window_accessible(window_target)
        if win_acc is None:
            if isinstance(window_target, WindowInfo):
                return window_target
            return WindowInfo(
                app_name="unknown",
                window_name=str(window_target),
                limitation_note="Target window could not be resolved on accessibility bus.",
            )

        # 2. Check if inner tree is accessible
        try:
            c_count = win_acc.get_child_count()
            if c_count > 0 and win_acc.get_child_at_index(0) is None:
                win_info.inner_tree_available = False
                win_info.limitation_note = (
                    "Inner UI tree is unpopulated by the toolkit (toolkit-accessibility is disabled in desktop settings)."
                )
                return win_info
        except Exception:
            pass

        # 3. Perform bounded recursive traversal with collision-resistant identity tracking
        visited_nodes: Set[Tuple[str, ...]] = set()
        visited_refs: List[Any] = []
        element_counter = [0]

        root_node = self._traverse_element(
            acc=win_acc,
            depth=0,
            max_depth=clamped_depth,
            max_elements=clamped_elements,
            visited=visited_nodes,
            visited_refs=visited_refs,
            counter=element_counter,
            current_path="/0",
            cancel_event=cancel_event,
        )

        win_info.root_element = root_node
        win_info.element_count = element_counter[0]
        return win_info

    def _resolve_window_accessible(
        self, window_target: Union[WindowInfo, str, Any]
    ) -> Tuple[WindowInfo, Optional[Any]]:
        """Resolve a WindowInfo or title query into a live Atspi.Accessible window reference."""
        root = self._ensure_connected()
        app_count = root.get_child_count()

        target_title = ""
        target_app = ""
        if isinstance(window_target, WindowInfo):
            target_title = window_target.window_name.lower().strip()
            target_app = window_target.app_name.lower().strip()
        elif isinstance(window_target, str):
            target_title = window_target.lower().strip()
        elif hasattr(window_target, "get_role_name"):
            # Raw accessible object provided directly
            app_name = "application"
            try:
                parent = window_target.get_parent()
                if parent:
                    app_name = parent.get_name() or "application"
            except Exception:
                pass
            info = self._read_window_metadata(app_name, window_target)
            return (info or WindowInfo(app_name=app_name, window_name=window_target.get_name() or "window"), window_target)

        # Search across all applications and windows
        best_match_info: Optional[WindowInfo] = None
        best_match_acc: Optional[Any] = None

        for i in range(app_count):
            try:
                app_acc = root.get_child_at_index(i)
                if app_acc is None:
                    continue
                app_name = app_acc.get_name() or ""
                for j in range(app_acc.get_child_count()):
                    win_acc = app_acc.get_child_at_index(j)
                    if win_acc is None:
                        continue
                    w_name = win_acc.get_name() or ""
                    w_lower = w_name.lower()
                    info = self._read_window_metadata(app_name, win_acc)
                    if not info:
                        continue

                    # Exact title & app match
                    if target_app and target_app == app_name.lower() and target_title == w_lower:
                        return info, win_acc
                    # Substring match
                    if target_title and (target_title == w_lower or target_title in w_lower):
                        best_match_info = info
                        best_match_acc = win_acc
            except Exception as exc:
                logger.debug(
                    "Error while resolving window target: %s",
                    self._stripper.strip(str(exc)),
                )

        if best_match_info and best_match_acc:
            return best_match_info, best_match_acc

        # If not found, return empty placeholder
        fallback_name = window_target.window_name if isinstance(window_target, WindowInfo) else str(window_target)
        return WindowInfo(app_name=target_app or "unknown", window_name=fallback_name), None

    @staticmethod
    def _get_node_identity(acc: Any) -> Tuple[str, ...]:
        """Derive collision-resistant object identity for cycle detection without relying on Python hash().

        Uses canonical D-Bus bus_name + object path for real AT-SPI2 accessibles, and memory address
        anchored with reference tracking for mock/in-memory objects.
        """
        try:
            app = getattr(acc, "app", None)
            path = getattr(acc, "path", None)
            if app is not None and path is not None:
                bus_name = getattr(app, "bus_name", "") or ""
                return ("atspi", str(bus_name), str(path))
        except Exception:
            pass

        try:
            if hasattr(acc, "get_object_path"):
                p = acc.get_object_path()
                if p:
                    return ("obj_path", str(p))
        except Exception:
            pass

        return ("mem_id", str(id(acc)))

    def _traverse_element(
        self,
        acc: Any,
        depth: int,
        max_depth: int,
        max_elements: int,
        visited: Set[Tuple[str, ...]],
        visited_refs: List[Any],
        counter: List[int],
        current_path: str,
        cancel_event: Optional[threading.Event] = None,
    ) -> Optional[UIElementNode]:
        """Recursively traverse and extract an accessible UI element and its children."""
        if acc is None or counter[0] >= max_elements or depth > max_depth:
            return None

        if cancel_event is not None and cancel_event.is_set():
            return None

        # Cycle & duplicate reference detection via collision-resistant object identity
        node_id = self._get_node_identity(acc)
        if node_id in visited:
            return None
        visited.add(node_id)
        visited_refs.append(acc)
        counter[0] += 1

        # Extract basic identity
        try:
            name = acc.get_name() or ""
            role = acc.get_role_name() or "unknown"
            description = acc.get_description() or ""
        except Exception as exc:
            logger.debug(
                "Failed reading accessible element attributes at %s: %s",
                current_path,
                self._stripper.strip(str(exc)),
            )
            return None

        # Sensitive field detection & password redaction
        is_sensitive = False
        text_value: Optional[str] = None
        role_lower = role.lower()
        name_lower = name.lower()
        desc_lower = description.lower()

        if (
            role_lower in PASSWORD_ROLES
            or any(k in role_lower for k in SENSITIVE_KEYWORDS)
            or any(k in name_lower for k in SENSITIVE_KEYWORDS)
            or any(k in desc_lower for k in SENSITIVE_KEYWORDS)
        ):
            is_sensitive = True
            text_value = "[REDACTED_PASSWORD]"
        else:
            # Read non-sensitive text content safely if available
            raw_text = safe_get_text(acc, 0, 100)
            if raw_text:
                # Defense-in-depth: scrub inadvertent credential patterns
                text_value = self._stripper.strip(raw_text)

        # Extract states
        states: List[str] = []
        try:
            state_set = acc.get_state_set()
            from gi.repository import Atspi
            for st_name, st_enum in [
                ("VISIBLE", Atspi.StateType.VISIBLE),
                ("SHOWING", Atspi.StateType.SHOWING),
                ("FOCUSED", Atspi.StateType.FOCUSED),
                ("ENABLED", Atspi.StateType.ENABLED),
                ("SENSITIVE", Atspi.StateType.SENSITIVE),
                ("CHECKED", Atspi.StateType.CHECKED),
                ("PRESSED", Atspi.StateType.PRESSED),
                ("EXPANDED", Atspi.StateType.EXPANDED),
                ("SELECTABLE", Atspi.StateType.SELECTABLE),
                ("SELECTED", Atspi.StateType.SELECTED),
            ]:
                if state_set.contains(st_enum):
                    states.append(st_name)
        except Exception:
            pass

        # Extract extents
        extents: Optional[BoundingBox] = None
        try:
            if acc.is_component():
                from gi.repository import Atspi
                rect = acc.get_extents(Atspi.CoordType.SCREEN)
                extents = BoundingBox(x=rect.x, y=rect.y, width=rect.width, height=rect.height)
        except Exception:
            pass

        # Extract actions
        actions: List[str] = []
        try:
            if acc.is_action():
                n_act = acc.get_n_actions()
                for a_idx in range(min(n_act, 5)):
                    act = safe_get_action_name(acc, a_idx)
                    if act:
                        actions.append(act)
        except Exception:
            pass

        # Traverse children recursively
        children: List[UIElementNode] = []
        child_count = 0
        try:
            child_count = acc.get_child_count()
        except Exception:
            child_count = 0

        if depth < max_depth and counter[0] < max_elements:
            for c_idx in range(child_count):
                if (cancel_event is not None and cancel_event.is_set()) or counter[0] >= max_elements:
                    break
                try:
                    child_acc = acc.get_child_at_index(c_idx)
                    if child_acc is None:
                        continue
                    child_node = self._traverse_element(
                        acc=child_acc,
                        depth=depth + 1,
                        max_depth=max_depth,
                        max_elements=max_elements,
                        visited=visited,
                        visited_refs=visited_refs,
                        counter=counter,
                        current_path=f"{current_path}/{c_idx}",
                        cancel_event=cancel_event,
                    )
                    if child_node is not None:
                        children.append(child_node)
                except Exception as child_exc:
                    logger.debug(
                        "Child at index %d unavailable: %s",
                        c_idx,
                        self._stripper.strip(str(child_exc)),
                    )

        return UIElementNode(
            name=name,
            role=role,
            description=description,
            states=states,
            extents=extents,
            actions=actions,
            is_sensitive=is_sensitive,
            text_value=text_value,
            children=children,
            path=current_path,
            depth=depth,
            child_count=child_count,
        )

    def discover_desktop(
        self,
        max_depth: int = 3,
        max_elements_per_window: int = 100,
        cancel_event: Optional[threading.Event] = None,
    ) -> DesktopDiscoveryResult:
        """Execute complete desktop discovery across all applications and open windows.

        Args:
            max_depth: Hierarchy recursion depth per window.
            max_elements_per_window: Maximum elements discovered per window.
            cancel_event: Optional threading.Event to abort discovery.

        Returns:
            DesktopDiscoveryResult containing applications, windows, inspected trees, and active window.
        """
        status = self._conn.get_status()
        apps = self.list_applications()
        all_windows: List[WindowInfo] = []
        total_elements = 0

        for app in apps:
            if cancel_event is not None and cancel_event.is_set():
                break
            for win in app.windows:
                if cancel_event is not None and cancel_event.is_set():
                    break
                inspected_win = self.inspect_window(
                    window_target=win,
                    max_depth=max_depth,
                    max_elements=max_elements_per_window,
                    cancel_event=cancel_event,
                )
                all_windows.append(inspected_win)
                total_elements += inspected_win.element_count

        active_win = None
        for w in all_windows:
            if w.is_active:
                active_win = w
                break
            if w.is_focused and active_win is None:
                active_win = w

        warning = status.warning_message
        now_iso = datetime.now(timezone.utc).isoformat()

        return DesktopDiscoveryResult(
            applications=apps,
            windows=all_windows,
            active_window=active_win,
            total_elements_discovered=total_elements,
            toolkit_accessibility_enabled=status.toolkit_accessibility_enabled,
            timestamp=now_iso,
            warning=warning,
        )

    def discover_desktop_with_timeout(
        self,
        timeout_sec: float = 3.0,
        max_depth: int = 3,
        max_elements_per_window: int = 100,
    ) -> DesktopDiscoveryResult:
        """Execute desktop discovery with explicit caller-side timeout protection.

        Decouples discovery traversal from latency-sensitive control loops.
        Guarantees that the calling thread returns immediately on timeout without
        blocking on background worker thread termination.

        Safety & Cancellation Design:
        - Executes discovery in a dedicated worker thread via ThreadPoolExecutor.
        - Upon timeout, signals an internal threading.Event to abort further Python-level
          element and window recursion, and immediately calls
          executor.shutdown(wait=False, cancel_futures=True).
        - The calling thread raises AtspiConnectionTimeoutError immediately without waiting.
        - Unsafe thread termination (e.g. pthread_cancel or async thread interrupts) is
          explicitly avoided to prevent C library corruption or D-Bus socket corruption.

        Platform Limitation Note:
        - If the worker thread is blocked inside a synchronous low-level C libatspi / D-Bus
          socket call, Python cannot force-terminate the C call from another thread.
          However, because the caller is immediately released and subsequent recursion steps
          are halted by the cancellation event as soon as the in-flight call completes,
          Tom's voice assistant loop is completely protected from latency spikes or hangs.

        Raises:
            AtspiConnectionTimeoutError: If discovery does not complete within timeout_sec.
        """
        timeout = max(0.2, timeout_sec)
        cancel_event = threading.Event()
        executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="desktop_discovery",
        )
        try:
            future = executor.submit(
                self.discover_desktop,
                max_depth=max_depth,
                max_elements_per_window=max_elements_per_window,
                cancel_event=cancel_event,
            )
            try:
                return future.result(timeout=timeout)
            except concurrent.futures.TimeoutError as exc:
                cancel_event.set()
                msg = f"Desktop discovery timed out after {timeout:.2f}s."
                logger.error(msg)
                raise AtspiConnectionTimeoutError(msg) from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
