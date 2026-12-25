"""Comprehensive tests for Desktop Accessibility Discovery & UI Element Inspection (Substage 10.1.3).

Verifies:
1. Application and top-level window enumeration.
2. Handling of disappearing, crashing, or dead applications during enumeration.
3. Active window detection with focused window fallback.
4. UI element hierarchy traversal and nested UIElementNode construction.
5. Search by role (find_by_role) and name (find_by_name exact/substring).
6. Bounded depth limit enforcement and clamping.
7. Bounded element count limit enforcement and clamping.
8. Cyclic accessible reference protection via visited hash set.
9. Sensitive password field identification and strict redaction.
10. Toolkit accessibility limitation detection (inner_tree_available=False).
11. Action name retrieval deprecation safety (safe_get_action_name).
12. Full desktop discovery aggregation and to_dict serialization.
13. Caller-side timeout protection (discover_desktop_with_timeout).
14. Live GNOME Wayland desktop discovery and element inspection.
"""

from __future__ import annotations

import concurrent.futures
from datetime import datetime
import time
import unittest
from typing import Any
from unittest.mock import MagicMock, PropertyMock, patch

import pytest

from openjarvis.desktop.connection import AtspiConnectionManager
from openjarvis.desktop.discovery import (
    DEFAULT_MAX_DEPTH,
    DEFAULT_MAX_ELEMENTS,
    MAX_ALLOWED_DEPTH,
    MAX_ALLOWED_ELEMENTS,
    DesktopDiscoveryService,
    safe_get_action_name,
    safe_get_text,
)
from openjarvis.desktop.models import (
    AccessibilityStatus,
    ApplicationInfo,
    AtspiConnectionTimeoutError,
    BoundingBox,
    ConnectionState,
    DesktopDiscoveryResult,
    UIElementNode,
    WindowInfo,
)


class MockAccessible:
    """Mock accessible object simulating libatspi C-structures for isolated testing."""

    def __init__(
        self,
        name: str = "TestNode",
        role_name: str = "panel",
        description: str = "",
        children: list[MockAccessible] | None = None,
        states: list[str] | None = None,
        extents: tuple[int, int, int, int] | None = (10, 20, 100, 50),
        actions: list[str] | None = None,
        text: str | None = None,
    ) -> None:
        self._name = name
        self._role_name = role_name
        self._description = description
        self._children = children or []
        self._states = states or ["VISIBLE", "SHOWING"]
        self._extents = extents
        self._actions = actions or []
        self._text = text
        self._parent = None

    def get_name(self) -> str:
        return self._name

    def get_role_name(self) -> str:
        return self._role_name

    def get_description(self) -> str:
        return self._description

    def get_child_count(self) -> int:
        return len(self._children)

    def get_child_at_index(self, index: int) -> MockAccessible | None:
        if 0 <= index < len(self._children):
            return self._children[index]
        return None

    def get_parent(self) -> MockAccessible | None:
        return self._parent

    def get_state_set(self) -> Any:
        class MockStateSet:
            def __init__(self, states: list[str]) -> None:
                self._states = set(states)

            def contains(self, state_enum: Any) -> bool:
                # Matches enum attribute name (e.g. Atspi.StateType.ACTIVE -> "ACTIVE")
                enum_str = str(state_enum).upper()
                for s in self._states:
                    if s.upper() in enum_str:
                        return True
                return False

        return MockStateSet(self._states)

    def is_component(self) -> bool:
        return self._extents is not None

    def get_extents(self, coord_type: Any) -> Any:
        class MockRect:
            def __init__(self, x: int, y: int, w: int, h: int) -> None:
                self.x = x
                self.y = y
                self.width = w
                self.height = h

        if self._extents:
            return MockRect(*self._extents)
        return MockRect(0, 0, 0, 0)

    def is_action(self) -> bool:
        return bool(self._actions)

    def get_n_actions(self) -> int:
        return len(self._actions)

    def get_localized_name(self, index: int) -> str:
        if 0 <= index < len(self._actions):
            return self._actions[index]
        return ""

    def get_action_name(self, index: int) -> str:
        if 0 <= index < len(self._actions):
            return self._actions[index]
        return ""

    def is_text(self) -> bool:
        return self._text is not None

    def get_text(self, start: int, end: int) -> str:
        if self._text:
            return self._text[start:end]
        return ""


class TestAtspiDiscoveryIsolated(unittest.TestCase):
    """Isolated unit tests using mocked accessible trees."""

    def setUp(self) -> None:
        self.mock_conn = MagicMock(spec=AtspiConnectionManager)
        self.mock_conn.is_connected.return_value = True
        self.mock_conn.get_status.return_value = AccessibilityStatus(
            bus_available=True,
            bus_address="unix:path=/tmp/test.sock",
            toolkit_accessibility_enabled=False,
            deep_widget_inspection_supported=False,
            desktop_application_count=2,
            warning_message=None,
            connected_at=datetime.now().isoformat(),
            connection_state=ConnectionState.CONNECTED,
        )
        self.service = DesktopDiscoveryService(connection_manager=self.mock_conn)
        self._gi_patcher = None
        try:
            from gi.repository import Atspi  # noqa: F401
        except ImportError:
            import sys
            from types import SimpleNamespace

            fake_atspi = SimpleNamespace(
                StateType=SimpleNamespace(
                    ACTIVE="ACTIVE",
                    FOCUSED="FOCUSED",
                    VISIBLE="VISIBLE",
                    SHOWING="SHOWING",
                    MAXIMIZED="MAXIMIZED",
                )
            )
            fake_repo = SimpleNamespace(Atspi=fake_atspi)
            fake_gi = SimpleNamespace(repository=fake_repo)
            self._gi_patcher = patch.dict(
                sys.modules,
                {"gi": fake_gi, "gi.repository": fake_repo, "gi.repository.Atspi": fake_atspi},
            )
            self._gi_patcher.start()

    def tearDown(self) -> None:
        if self._gi_patcher is not None:
            self._gi_patcher.stop()

    def test_list_applications_success(self) -> None:
        """Verify successful enumeration of applications and their window frames."""
        win1 = MockAccessible(name="Inbox", role_name="frame", states=["VISIBLE", "SHOWING"])
        win2 = MockAccessible(name="Settings", role_name="dialog", states=["VISIBLE"])
        app1 = MockAccessible(name="MailApp", role_name="application", children=[win1, win2])
        app2 = MockAccessible(name="Terminal", role_name="application", children=[])
        desktop_root = MockAccessible(name="main_desktop", role_name="desktop frame", children=[app1, app2])

        self.mock_conn.get_desktop_root.return_value = desktop_root

        apps = self.service.list_applications()
        self.assertEqual(len(apps), 2)
        self.assertEqual(apps[0].name, "MailApp")
        self.assertEqual(apps[0].window_count, 2)
        self.assertEqual(apps[0].windows[0].window_name, "Inbox")
        self.assertEqual(apps[0].windows[0].role, "frame")
        self.assertEqual(apps[0].windows[1].window_name, "Settings")
        self.assertEqual(apps[1].name, "Terminal")
        self.assertEqual(apps[1].window_count, 0)

    def test_list_applications_handles_crashing_or_disappearing_apps(self) -> None:
        """Verify that disappearing apps during enumeration do not cause whole discovery failure."""
        app1 = MockAccessible(name="StableApp", role_name="application", children=[])

        class CrashingAccessible(MockAccessible):
            def get_name(self) -> str:
                raise RuntimeError("D-Bus error: application disconnected")

        app2 = CrashingAccessible(name="CrashingApp", role_name="application")
        desktop_root = MockAccessible(name="main_desktop", role_name="desktop frame", children=[app1, app2])
        self.mock_conn.get_desktop_root.return_value = desktop_root

        apps = self.service.list_applications()
        self.assertEqual(len(apps), 1)
        self.assertEqual(apps[0].name, "StableApp")

    def test_list_applications_handles_desktop_root_query_failure(self) -> None:
        """Verify empty list is returned if get_child_count on desktop root raises."""
        mock_root = MagicMock()
        mock_root.get_child_count.side_effect = RuntimeError("Bridge failure")
        self.mock_conn.get_desktop_root.return_value = mock_root

        apps = self.service.list_applications()
        self.assertEqual(apps, [])

    def test_list_windows(self) -> None:
        """Verify list_windows collects windows across all applications."""
        win1 = MockAccessible(name="Editor", role_name="frame")
        win2 = MockAccessible(name="Find", role_name="dialog")
        app1 = MockAccessible(name="CodeEditor", role_name="application", children=[win1, win2])

        win3 = MockAccessible(name="Browser", role_name="frame")
        app2 = MockAccessible(name="WebBrowser", role_name="application", children=[win3])

        desktop_root = MockAccessible(name="main_desktop", role_name="desktop frame", children=[app1, app2])
        self.mock_conn.get_desktop_root.return_value = desktop_root

        windows = self.service.list_windows()
        self.assertEqual(len(windows), 3)
        names = [w.window_name for w in windows]
        self.assertIn("Editor", names)
        self.assertIn("Find", names)
        self.assertIn("Browser", names)

    def test_get_active_window_prioritizes_active(self) -> None:
        """Verify get_active_window prioritizes window with ACTIVE state over FOCUSED."""
        win_inactive = MockAccessible(name="Background", role_name="frame", states=["VISIBLE"])
        win_focused = MockAccessible(name="Secondary", role_name="frame", states=["VISIBLE", "FOCUSED"])
        win_active = MockAccessible(name="Primary", role_name="frame", states=["VISIBLE", "ACTIVE", "FOCUSED"])

        app = MockAccessible(name="TestApp", role_name="application", children=[win_inactive, win_focused, win_active])
        self.mock_conn.get_desktop_root.return_value = MockAccessible(children=[app])

        active = self.service.get_active_window()
        self.assertIsNotNone(active)
        self.assertEqual(active.window_name, "Primary")
        self.assertTrue(active.is_active)

    def test_get_active_window_falls_back_to_focused(self) -> None:
        """Verify get_active_window falls back to FOCUSED window when none has ACTIVE."""
        win_inactive = MockAccessible(name="Background", role_name="frame", states=["VISIBLE"])
        win_focused = MockAccessible(name="FocusedWin", role_name="frame", states=["VISIBLE", "FOCUSED"])

        app = MockAccessible(name="TestApp", role_name="application", children=[win_inactive, win_focused])
        self.mock_conn.get_desktop_root.return_value = MockAccessible(children=[app])

        active = self.service.get_active_window()
        self.assertIsNotNone(active)
        self.assertEqual(active.window_name, "FocusedWin")
        self.assertTrue(active.is_focused)

    def test_get_active_window_empty_when_no_windows(self) -> None:
        """Verify get_active_window returns None when no windows exist."""
        self.mock_conn.get_desktop_root.return_value = MockAccessible(children=[])
        self.assertIsNone(self.service.get_active_window())

    def test_inspect_window_hierarchy_and_search(self) -> None:
        """Verify full hierarchy traversal and find_by_role / find_by_name querying."""
        btn_save = MockAccessible(name="Save", role_name="push button", actions=["click"])
        btn_cancel = MockAccessible(name="Cancel", role_name="push button", actions=["click"])
        txt_name = MockAccessible(name="Username", role_name="text", text="alice")
        panel = MockAccessible(name="FormPanel", role_name="panel", children=[txt_name, btn_save, btn_cancel])
        win = MockAccessible(name="UserDialog", role_name="dialog", children=[panel])

        app = MockAccessible(name="MyApp", role_name="application", children=[win])
        self.mock_conn.get_desktop_root.return_value = MockAccessible(children=[app])

        inspected = self.service.inspect_window("UserDialog", max_depth=5, max_elements=50)
        self.assertIsNotNone(inspected.root_element)
        self.assertEqual(inspected.element_count, 5)  # win, panel, txt_name, btn_save, btn_cancel

        root = inspected.root_element
        self.assertEqual(root.name, "UserDialog")
        self.assertEqual(root.role, "dialog")
        self.assertEqual(len(root.children), 1)

        # find_by_role
        buttons = root.find_by_role("push button")
        self.assertEqual(len(buttons), 2)
        btn_names = [b.name for b in buttons]
        self.assertIn("Save", btn_names)
        self.assertIn("Cancel", btn_names)

        # find_by_name exact and substring
        save_btn = root.find_by_name("Save", exact=True)
        self.assertEqual(len(save_btn), 1)
        self.assertEqual(save_btn[0].actions, ["click"])

        user_field = root.find_by_name("user", exact=False)
        self.assertEqual(len(user_field), 2)  # UserDialog and Username
        user_exact = root.find_by_name("Username", exact=True)
        self.assertEqual(len(user_exact), 1)
        self.assertEqual(user_exact[0].text_value, "alice")

    def test_bounded_depth_limit_enforcement(self) -> None:
        """Verify recursive traversal halts strictly at max_depth."""
        # Deep chain: lvl0 -> lvl1 -> lvl2 -> lvl3 -> lvl4
        lvl4 = MockAccessible(name="Deepest", role_name="label")
        lvl3 = MockAccessible(name="Lvl3", role_name="panel", children=[lvl4])
        lvl2 = MockAccessible(name="Lvl2", role_name="panel", children=[lvl3])
        lvl1 = MockAccessible(name="Lvl1", role_name="panel", children=[lvl2])
        lvl0 = MockAccessible(name="RootWin", role_name="frame", children=[lvl1])

        app = MockAccessible(name="DeepApp", role_name="application", children=[lvl0])
        self.mock_conn.get_desktop_root.return_value = MockAccessible(children=[app])

        # Limit to depth 2 (lvl0=0, lvl1=1, lvl2=2)
        inspected = self.service.inspect_window("RootWin", max_depth=2, max_elements=100)
        self.assertIsNotNone(inspected.root_element)
        self.assertEqual(inspected.element_count, 3)

        lvl2_nodes = inspected.root_element.find_by_name("Lvl2")
        self.assertEqual(len(lvl2_nodes), 1)
        # lvl2 should have no children visited because depth was capped at 2
        self.assertEqual(len(lvl2_nodes[0].children), 0)

    def test_bounded_element_limit_enforcement(self) -> None:
        """Verify recursive traversal halts strictly at max_elements limit."""
        # Window with 30 child buttons
        buttons = [MockAccessible(name=f"Btn_{i}", role_name="push button") for i in range(30)]
        win = MockAccessible(name="ButtonPalette", role_name="frame", children=buttons)
        app = MockAccessible(name="PaletteApp", role_name="application", children=[win])
        self.mock_conn.get_desktop_root.return_value = MockAccessible(children=[app])

        # Clamped element limit: minimum allowed is 10
        inspected = self.service.inspect_window("ButtonPalette", max_depth=5, max_elements=15)
        self.assertLessEqual(inspected.element_count, 15)

    def test_cyclic_accessible_reference_protection(self) -> None:
        """Verify visited node tracking prevents infinite recursion on cyclic accessibility trees."""
        node_a = MockAccessible(name="NodeA", role_name="panel")
        node_b = MockAccessible(name="NodeB", role_name="panel")

        # Establish cycle: node_a -> node_b -> node_a
        node_a._children = [node_b]
        node_b._children = [node_a]

        win = MockAccessible(name="CyclicWindow", role_name="frame", children=[node_a])
        app = MockAccessible(name="CycleApp", role_name="application", children=[win])
        self.mock_conn.get_desktop_root.return_value = MockAccessible(children=[app])

        # Traversal must finish without RecursionError or infinite loop
        inspected = self.service.inspect_window("CyclicWindow", max_depth=10, max_elements=50)
        self.assertIsNotNone(inspected.root_element)
        self.assertLessEqual(inspected.element_count, 3)  # CyclicWindow, NodeA, NodeB

    def test_hash_collision_does_not_falsely_prune_distinct_nodes(self) -> None:
        """Verify cycle detection does not rely on Python integer hashes, preventing collision pruning."""
        class CollidingMockAccessible(MockAccessible):
            def __hash__(self) -> int:
                # Force identical integer hash for all instances
                return 42

            def __eq__(self, other: Any) -> bool:
                # Python equality checks instance identity
                return self is other

        node1 = CollidingMockAccessible(name="Field1", role_name="text")
        node2 = CollidingMockAccessible(name="Field2", role_name="text")
        win = CollidingMockAccessible(name="CollidingWindow", role_name="frame", children=[node1, node2])
        app = MockAccessible(name="CollidingApp", role_name="application", children=[win])
        self.mock_conn.get_desktop_root.return_value = MockAccessible(children=[app])

        inspected = self.service.inspect_window("CollidingWindow", max_depth=5, max_elements=50)
        self.assertIsNotNone(inspected.root_element)
        # Both Field1 and Field2 must be present despite having the identical integer hash (42)
        children_names = [c.name for c in inspected.root_element.children]
        self.assertIn("Field1", children_names)
        self.assertIn("Field2", children_names)
        self.assertEqual(len(children_names), 2)

    def test_sensitive_password_redaction_by_role(self) -> None:
        """Verify role_name containing 'password text' causes redaction without reading text."""
        class GuardedPasswordAccessible(MockAccessible):
            def get_text(self, start: int, end: int) -> str:
                raise AssertionError("SECURITY VIOLATION: get_text() was invoked on a sensitive password element!")

        pwd_field = GuardedPasswordAccessible(
            name="PasswordInput",
            role_name="password text",
        )
        win = MockAccessible(name="LoginWindow", role_name="frame", children=[pwd_field])
        app = MockAccessible(name="AuthApp", role_name="application", children=[win])
        self.mock_conn.get_desktop_root.return_value = MockAccessible(children=[app])

        inspected = self.service.inspect_window("LoginWindow")
        pwd_node = inspected.root_element.find_by_name("PasswordInput", exact=True)[0]

        self.assertTrue(pwd_node.is_sensitive)
        self.assertEqual(pwd_node.text_value, "[REDACTED_PASSWORD]")

    def test_sensitive_password_redaction_by_description(self) -> None:
        """Verify description mentioning secret/password triggers redaction without reading text."""
        class GuardedSecretAccessible(MockAccessible):
            def get_text(self, start: int, end: int) -> str:
                raise AssertionError("SECURITY VIOLATION: get_text() was invoked on a secret element!")

        secret_field = GuardedSecretAccessible(
            name="GenericInput",
            role_name="text",
            description="Enter master secret password",
        )
        win = MockAccessible(name="SecretDescWindow", role_name="frame", children=[secret_field])
        app = MockAccessible(name="SecretDescApp", role_name="application", children=[win])
        self.mock_conn.get_desktop_root.return_value = MockAccessible(children=[app])

        inspected = self.service.inspect_window("SecretDescWindow")
        node = inspected.root_element.find_by_name("GenericInput", exact=True)[0]

        self.assertTrue(node.is_sensitive)
        self.assertEqual(node.text_value, "[REDACTED_PASSWORD]")

    def test_non_sensitive_field_scrubs_inadvertent_credentials(self) -> None:
        """Verify CredentialStripper defense-in-depth scrubs credentials from non-sensitive fields."""
        token_field = MockAccessible(
            name="TerminalOutput",
            role_name="label",
            text="API authorization key: sk-ant-api03-12345678901234567890123456789012",
        )
        win = MockAccessible(name="ConsoleWindow", role_name="frame", children=[token_field])
        app = MockAccessible(name="ConsoleApp", role_name="application", children=[win])
        self.mock_conn.get_desktop_root.return_value = MockAccessible(children=[app])

        inspected = self.service.inspect_window("ConsoleWindow")
        node = inspected.root_element.find_by_name("TerminalOutput", exact=True)[0]

        self.assertFalse(node.is_sensitive)
        self.assertIsNotNone(node.text_value)
        self.assertNotIn("sk-ant-api03-12345678901234567890123456789012", node.text_value)
        self.assertIn("[REDACTED", node.text_value)

    def test_sensitive_password_redaction_by_name(self) -> None:
        """Verify name containing 'credential' or 'password' causes redaction."""
        cred_field = MockAccessible(
            name="User Credential Secret",
            role_name="text",
            text="private_token_xyz",
        )
        win = MockAccessible(name="SecretWindow", role_name="frame", children=[cred_field])
        app = MockAccessible(name="SecretApp", role_name="application", children=[win])
        self.mock_conn.get_desktop_root.return_value = MockAccessible(children=[app])

        inspected = self.service.inspect_window("SecretWindow")
        cred_node = inspected.root_element.find_by_name("Credential", exact=False)[0]

        self.assertTrue(cred_node.is_sensitive)
        self.assertEqual(cred_node.text_value, "[REDACTED_PASSWORD]")
        self.assertNotIn("private_token_xyz", str(cred_node.to_dict()))

    def test_toolkit_accessibility_limitation_handling(self) -> None:
        """Verify detection of unpopulated inner trees when toolkit accessibility is disabled."""
        class UnpopulatedAccessible(MockAccessible):
            def get_child_count(self) -> int:
                return 1

            def get_child_at_index(self, index: int) -> MockAccessible | None:
                return None  # Unpopulated child reference

        win = UnpopulatedAccessible(name="Chromium Window", role_name="frame")
        app = MockAccessible(name="Brave", role_name="application", children=[win])
        self.mock_conn.get_desktop_root.return_value = MockAccessible(children=[app])

        inspected = self.service.inspect_window("Chromium Window")
        self.assertFalse(inspected.inner_tree_available)
        self.assertIsNotNone(inspected.limitation_note)
        self.assertIn("toolkit-accessibility is disabled", inspected.limitation_note)
        self.assertIsNone(inspected.root_element)

    def test_safe_get_action_name_deprecations_and_failures(self) -> None:
        """Verify safe_get_action_name handles deprecations and missing methods without raising."""
        # 1. Modern get_localized_name present
        acc1 = MagicMock()
        acc1.get_localized_name.return_value = "Activate"
        self.assertEqual(safe_get_action_name(acc1, 0), "Activate")

        # 2. Localized name absent, fallback to get_action_name
        acc2 = MagicMock()
        del acc2.get_localized_name
        acc2.get_action_name.return_value = "click"
        self.assertEqual(safe_get_action_name(acc2, 0), "click")

        # 3. Both raise exceptions
        acc3 = MagicMock()
        acc3.get_localized_name.side_effect = RuntimeError("Bridge down")
        acc3.get_action_name.side_effect = RuntimeError("Action bridge down")
        self.assertEqual(safe_get_action_name(acc3, 0), "")

    def test_safe_get_text_scenarios(self) -> None:
        """Verify safe_get_text handles non-text nodes, empty text, whitespace, and exceptions."""
        # 1. Not a text node
        acc_non_text = MagicMock()
        acc_non_text.is_text.return_value = False
        self.assertIsNone(safe_get_text(acc_non_text, 0, 50))

        # 2. Valid text content
        acc_text = MagicMock()
        acc_text.is_text.return_value = True
        acc_text.get_text.return_value = "  hello world  "
        self.assertEqual(safe_get_text(acc_text, 0, 50), "hello world")

        # 3. Empty text
        acc_empty = MagicMock()
        acc_empty.is_text.return_value = True
        acc_empty.get_text.return_value = "   "
        self.assertIsNone(safe_get_text(acc_empty, 0, 50))

        # 4. Exception handling
        acc_err = MagicMock()
        acc_err.is_text.return_value = True
        acc_err.get_text.side_effect = RuntimeError("D-Bus failure")
        self.assertIsNone(safe_get_text(acc_err, 0, 50))

    def test_discover_desktop_aggregation_and_dict(self) -> None:
        """Verify discover_desktop produces accurate aggregation and serializable dict."""
        btn = MockAccessible(name="Submit", role_name="push button")
        win = MockAccessible(name="MainForm", role_name="frame", states=["VISIBLE", "ACTIVE"], children=[btn])
        app = MockAccessible(name="App1", role_name="application", children=[win])
        self.mock_conn.get_desktop_root.return_value = MockAccessible(children=[app])

        result = self.service.discover_desktop(max_depth=3, max_elements_per_window=20)
        self.assertEqual(len(result.applications), 1)
        self.assertEqual(len(result.windows), 1)
        self.assertIsNotNone(result.active_window)
        self.assertEqual(result.active_window.window_name, "MainForm")
        self.assertEqual(result.total_elements_discovered, 2)

        data = result.to_dict()
        self.assertEqual(len(data["applications"]), 1)
        self.assertEqual(len(data["windows"]), 1)
        self.assertEqual(data["active_window"]["window_name"], "MainForm")
        self.assertEqual(data["total_elements_discovered"], 2)

    def test_discover_desktop_with_timeout_success(self) -> None:
        """Verify discover_desktop_with_timeout completes successfully within timeout."""
        app = MockAccessible(name="QuickApp", role_name="application", children=[])
        self.mock_conn.get_desktop_root.return_value = MockAccessible(children=[app])

        res = self.service.discover_desktop_with_timeout(timeout_sec=2.0)
        self.assertIsInstance(res, DesktopDiscoveryResult)
        self.assertEqual(len(res.applications), 1)

    def test_discover_desktop_with_timeout_exceeded(self) -> None:
        """Verify discover_desktop_with_timeout raises AtspiConnectionTimeoutError and returns immediately."""
        def hanging_list():
            time.sleep(2.0)
            return []

        with patch.object(self.service, "list_applications", side_effect=hanging_list):
            t0 = time.time()
            with self.assertRaises(AtspiConnectionTimeoutError):
                self.service.discover_desktop_with_timeout(timeout_sec=0.2)
            t1 = time.time()
            # Must return immediately after timeout deadline (0.2s) without waiting for hanging worker (2.0s)
            self.assertLess(t1 - t0, 0.45, f"Timeout took too long ({t1 - t0:.2f}s), indicating worker blocked shutdown.")


@pytest.mark.live
class TestAtspiDiscoveryLive(unittest.TestCase):
    """Live environment tests executed against real host GNOME Wayland desktop."""

    def setUp(self) -> None:
        self.conn_mgr = AtspiConnectionManager(auto_connect=False)
        self.service = DesktopDiscoveryService(connection_manager=self.conn_mgr)

    def test_live_list_applications_and_windows(self) -> None:
        """Verify live discovery of active desktop applications and open windows."""
        apps = self.service.list_applications()
        self.assertGreaterEqual(len(apps), 1, "At least one desktop application should be registered")

        app_names = [a.name for a in apps]
        # At least gnome-shell or desktop frame should exist
        has_gnome = any("gnome" in name.lower() or "shell" in name.lower() for name in app_names)
        self.assertTrue(has_gnome, f"Expected GNOME components in application list: {app_names}")

        windows = self.service.list_windows()
        self.assertIsInstance(windows, list)
        for w in windows:
            self.assertIsInstance(w, WindowInfo)
            self.assertIsNotNone(w.window_name)

    def test_live_active_window_detection(self) -> None:
        """Verify live active or focused window detection."""
        active = self.service.get_active_window()
        # Active window might be None if no window has focus, or a WindowInfo
        if active is not None:
            self.assertIsInstance(active, WindowInfo)
            self.assertTrue(active.is_active or active.is_focused or len(self.service.list_windows()) > 0)

    def test_live_inspect_gnome_shell_hierarchy(self) -> None:
        """Verify deep accessible widget inspection on GNOME Shell (which exposes its full tree)."""
        # Find gnome-shell window
        windows = self.service.list_windows()
        shell_win = None
        for w in windows:
            if "gnome-shell" in w.app_name.lower() or "shell" in w.app_name.lower():
                shell_win = w
                break

        if shell_win is not None:
            inspected = self.service.inspect_window(shell_win, max_depth=3, max_elements=50)
            self.assertIsNotNone(inspected.root_element)
            self.assertGreater(inspected.element_count, 0)
            root = inspected.root_element
            self.assertIsInstance(root, UIElementNode)
            self.assertGreaterEqual(len(root.children), 0)

    def test_live_discover_desktop_full(self) -> None:
        """Verify complete end-to-end desktop discovery against active desktop session."""
        result = self.service.discover_desktop(max_depth=2, max_elements_per_window=30)
        self.assertIsInstance(result, DesktopDiscoveryResult)
        self.assertGreater(len(result.applications), 0)
        self.assertIsInstance(result.windows, list)
        self.assertIsInstance(result.total_elements_discovered, int)

        # Test dictionary serialization
        result_dict = result.to_dict()
        self.assertIn("applications", result_dict)
        self.assertIn("windows", result_dict)
        self.assertIn("total_elements_discovered", result_dict)
        self.assertIn("timestamp", result_dict)


if __name__ == "__main__":
    unittest.main()
