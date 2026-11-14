"""Desktop Window Management and Inspection Layer for Tom / OpenJarvis (Substage 10.2).

Provides high-level, read-only window discovery, active window tracking, window metadata
inspection, and honest Wayland compositor limitation reporting.
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional, Union

from openjarvis.desktop.discovery import DesktopDiscoveryService
from openjarvis.desktop.models import (
    ApplicationInfo,
    DesktopDiscoveryResult,
    UIElementNode,
    WaylandUnsupportedOperationError,
    WindowInfo,
    WindowNotFoundError,
)

logger = logging.getLogger(__name__)


class DesktopWindowManager:
    """Read-only desktop window management and inspection coordinator.

    Reuses DesktopDiscoveryService for AT-SPI2 accessibility queries and reports
    Wayland compositor restrictions honestly for prohibited window manipulations.
    """

    def __init__(self, discovery_service: Optional[DesktopDiscoveryService] = None) -> None:
        """Initialize window manager with an existing or default discovery service."""
        self._discovery = discovery_service or DesktopDiscoveryService()

    @property
    def discovery_service(self) -> DesktopDiscoveryService:
        """Access the underlying desktop discovery service."""
        return self._discovery

    def list_running_applications(self) -> List[ApplicationInfo]:
        """List all currently registered desktop applications and their top-level windows."""
        return self._discovery.list_applications()

    def list_windows(self, app_name: Optional[str] = None) -> List[WindowInfo]:
        """List open accessible top-level windows, optionally filtered by application name."""
        all_windows = self._discovery.list_windows()
        if not app_name:
            return all_windows

        target_app = app_name.lower().strip()
        return [w for w in all_windows if target_app in w.app_name.lower()]

    def get_active_window(self) -> Optional[WindowInfo]:
        """Retrieve the currently active top-level window.

        Prioritizes windows with the ACTIVE state flag, falling back to FOCUSED.
        """
        return self._discovery.get_active_window()

    def get_focused_window(self) -> Optional[WindowInfo]:
        """Retrieve the currently focused top-level window, if any."""
        for win in self._discovery.list_windows():
            if win.is_focused:
                return win
        return None

    def get_window_by_title(
        self,
        title_substring: str,
        app_name: Optional[str] = None,
    ) -> WindowInfo:
        """Find a specific top-level window by title substring.

        Args:
            title_substring: Substring to match in window title.
            app_name: Optional application name filter.

        Returns:
            Matching WindowInfo object.

        Raises:
            WindowNotFoundError: If no matching window is found.
        """
        windows = self.list_windows(app_name=app_name)
        target = title_substring.lower().strip()

        for win in windows:
            if target in win.window_name.lower():
                return win

        err_msg = f"Window matching '{title_substring}' not found"
        if app_name:
            err_msg += f" for application '{app_name}'"
        raise WindowNotFoundError(err_msg)

    def get_window_metadata(self, window_target: Union[WindowInfo, str]) -> WindowInfo:
        """Retrieve detailed metadata for a target window.

        Detects whether inner widget tree inspection is supported or unpopulated by
        the toolkit (e.g. Chromium / Electron under toolkit-accessibility=false).
        """
        if isinstance(window_target, WindowInfo):
            return window_target
        return self.get_window_by_title(str(window_target))

    def inspect_window_tree(
        self,
        window_target: Union[WindowInfo, str, Any],
        max_depth: int = 3,
        max_elements: int = 100,
    ) -> WindowInfo:
        """Inspect the accessible UI element tree for a target window with depth and element bounds."""
        return self._discovery.inspect_window(
            window_target=window_target,
            max_depth=max_depth,
            max_elements=max_elements,
        )

    # -------------------------------------------------------------------------
    # Wayland Compositor Boundary & Safety Constraints
    # -------------------------------------------------------------------------

    def move_window(self, window_target: Union[WindowInfo, str], x: int, y: int) -> None:
        """Direct window movement is prohibited under GNOME Wayland security architecture.

        Raises:
            WaylandUnsupportedOperationError: Always raised to report Wayland restrictions honestly.
        """
        raise WaylandUnsupportedOperationError(
            "Direct window movement is prohibited under GNOME Wayland compositor restrictions. "
            "Client applications cannot arbitrarily reposition windows without compositor privilege."
        )

    def resize_window(
        self, window_target: Union[WindowInfo, str], width: int, height: int
    ) -> None:
        """Direct window resizing is prohibited under GNOME Wayland security architecture.

        Raises:
            WaylandUnsupportedOperationError: Always raised to report Wayland restrictions honestly.
        """
        raise WaylandUnsupportedOperationError(
            "Direct window resizing is prohibited under GNOME Wayland compositor restrictions. "
            "Client applications cannot arbitrarily resize windows without compositor privilege."
        )

    def minimize_window(self, window_target: Union[WindowInfo, str]) -> None:
        """Window minimization is prohibited under GNOME Wayland security architecture.

        Raises:
            WaylandUnsupportedOperationError: Always raised to report Wayland restrictions honestly.
        """
        raise WaylandUnsupportedOperationError(
            "Window minimization is prohibited under GNOME Wayland compositor restrictions. "
            "Standard Wayland clients cannot change external window state."
        )

    def maximize_window(self, window_target: Union[WindowInfo, str]) -> None:
        """Window maximization is prohibited under GNOME Wayland security architecture.

        Raises:
            WaylandUnsupportedOperationError: Always raised to report Wayland restrictions honestly.
        """
        raise WaylandUnsupportedOperationError(
            "Window maximization is prohibited under GNOME Wayland compositor restrictions. "
            "Standard Wayland clients cannot change external window state."
        )

    def close_window(self, window_target: Union[WindowInfo, str]) -> None:
        """Automated window closing is prohibited in Substage 10.2 to prevent unsaved user work loss.

        Raises:
            WaylandUnsupportedOperationError: Always raised.
        """
        raise WaylandUnsupportedOperationError(
            "Automated window closing is prohibited in Substage 10.2 to prevent unsaved user work loss. "
            "Explicit user confirmation and safe compositor protocol handling are required before closing applications."
        )
