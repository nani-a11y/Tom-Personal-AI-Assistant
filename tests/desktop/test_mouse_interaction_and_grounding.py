"""Focused regression tests for mouse interaction and visual grounding.

Covers:
1. "click save" and "click save button" routing to SPECIALIST_DESKTOP and resolving controls.
2. Accessible description and role-based matching in visual grounding.
3. AT-SPI accessibility-tree limitation reporting under GNOME Wayland.
4. Safe mouse-coordinate interaction:
   - Bounded coordinate click within validated application window.
   - Rejection of out-of-bounds coordinates (screen boundaries).
   - Rejection of arbitrary coordinates outside application windows.
   - Strict HumanInteractiveToken enforcement and rejection of boolean bypass.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock

from openjarvis.automation.permissions import HumanInteractiveToken, PermissionManager
from openjarvis.desktop.app_launcher import AppLaunchPolicy, SafeAppLauncher
from openjarvis.desktop.discovery import DesktopDiscoveryService
from openjarvis.desktop.input_controller import (
    DesktopActionController,
    MockInputBackend,
)
from openjarvis.desktop.models import (
    ApplicationInfo,
    BooleanConfirmationRejectedError,
    BoundingBox,
    DesktopActionRequest,
    DesktopActionType,
    UIElementNode,
    WindowInfo,
)
from openjarvis.desktop.permissions import DesktopAuthorizationGate
from openjarvis.desktop.visual_grounding import DesktopVisualGroundingService, DisplayGeometry
from openjarvis.desktop.window_manager import DesktopWindowManager
from openjarvis.orchestration.agents.desktop_agent import (
    DesktopActionCategory,
    TomDesktopAgent,
)
from openjarvis.orchestration.router import IntentRouter, IntentType
from openjarvis.tools.approval_store import ApprovalStore
from tests.desktop.test_visual_grounding import MockWindowTree
from tests.test_token_helper import create_test_token


class TestMouseInteractionAndGrounding(unittest.TestCase):
    """Test suite for mouse interaction fixes and visual grounding enhancements."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="tom_mouse_test_")
        self.db_path = os.path.join(self.temp_dir, "approvals.db")
        self.approval_store = ApprovalStore(db_path=self.db_path)
        self.perm_mgr = PermissionManager(approval_store=self.approval_store)
        self.auth_gate = DesktopAuthorizationGate(
            permission_manager=self.perm_mgr,
            approval_store=self.approval_store,
        )

        self.mock_backend = MockInputBackend(available=True)
        self.mock_discovery = MagicMock(spec=DesktopDiscoveryService)
        self.mock_wm = MagicMock(spec=DesktopWindowManager)

        self.mock_window = MockWindowTree.create_mock_window()
        self.mock_discovery.inspect_window.return_value = self.mock_window
        self.mock_wm.list_windows.return_value = [self.mock_window]
        self.mock_wm.get_active_window.return_value = self.mock_window
        self.mock_wm.list_running_applications.return_value = [
            ApplicationInfo(name="text_editor", window_count=1, windows=[self.mock_window])
        ]

        self.action_controller = DesktopActionController(
            auth_gate=self.auth_gate,
            window_manager=self.mock_wm,
            backend=self.mock_backend,
        )

        self.visual_grounding = DesktopVisualGroundingService(
            discovery_service=self.mock_discovery,
            window_manager=self.mock_wm,
            permission_manager=self.perm_mgr,
            geometry=DisplayGeometry(width=1366, height=768),
        )

        policy = AppLaunchPolicy(
            allowed_executables={"firefox", "gedit"},
            sensitive_executables=set(),
            execution_deferred=False,
        )
        self.app_launcher = SafeAppLauncher(
            policy=policy,
            auth_gate=self.auth_gate,
        )

        self.agent = TomDesktopAgent(
            discovery_service=self.mock_discovery,
            window_manager=self.mock_wm,
            action_controller=self.action_controller,
            visual_grounding=self.visual_grounding,
            app_launcher=self.app_launcher,
            auth_gate=self.auth_gate,
        )
        self.router = IntentRouter()

    def tearDown(self) -> None:
        self.approval_store.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # =========================================================================
    # 1. Intent Routing Tests
    # =========================================================================

    def test_click_save_routes_to_specialist_desktop(self) -> None:
        """Verify 'click save' and variants route to SPECIALIST_DESKTOP rather than DIRECT."""
        queries = [
            "click save",
            "Click save",
            "click save.",
            "click Save",
            "click save button",
            "Click the Save button.",
            "click on Submit",
            "click at 500, 300",
            "click (200, 150)",
        ]
        for q in queries:
            intent, _ = self.router.classify(q)
            self.assertEqual(
                intent,
                IntentType.SPECIALIST_DESKTOP,
                f"Query '{q}' should route to SPECIALIST_DESKTOP, got {intent}",
            )

    # =========================================================================
    # 2. Visual Grounding Tests
    # =========================================================================

    def test_visual_grounding_matches_save_and_save_button(self) -> None:
        """Verify visual grounding successfully resolves both 'save' and 'save button'."""
        res_btn = self.visual_grounding.resolve_target("save button")
        self.assertIsNotNone(res_btn.best_match)
        self.assertEqual(res_btn.best_match.name, "Save")
        self.assertEqual(res_btn.best_match.role, "push_button")

        res_save = self.visual_grounding.resolve_target("save")
        self.assertIsNotNone(res_save.best_match)
        self.assertEqual(res_save.best_match.name, "Save")

    def test_visual_grounding_matches_element_by_description(self) -> None:
        """Verify visual grounding matches controls where keywords appear in description."""
        icon_node = UIElementNode(
            name="btn_1",
            role="push_button",
            description="Save document",
            extents=BoundingBox(x=50, y=50, width=30, height=30),
            states=["VISIBLE", "SHOWING", "ENABLED"],
            actions=["click"],
        )
        root_node = UIElementNode(
            name="Document Editor",
            role="frame",
            extents=BoundingBox(x=0, y=0, width=800, height=600),
            children=[icon_node],
        )
        custom_win = WindowInfo(
            app_name="writer",
            window_name="Document Editor",
            extents=BoundingBox(x=0, y=0, width=800, height=600),
            root_element=root_node,
        )
        self.mock_discovery.inspect_window.return_value = custom_win
        self.mock_wm.list_windows.return_value = [custom_win]

        res = self.visual_grounding.resolve_target("save button")
        self.assertIsNotNone(res.best_match)
        self.assertEqual(res.best_match.name, "btn_1")
        self.assertEqual(res.best_match.role, "push_button")

    # =========================================================================
    # 3. Wayland AT-SPI Limitation Reporting
    # =========================================================================

    def test_wayland_unpopulated_tree_limitation_reported_honestly(self) -> None:
        """Verify transparent reporting when target is not found due to disabled toolkit accessibility."""
        empty_win = WindowInfo(
            app_name="brave",
            window_name="Browser",
            extents=BoundingBox(x=0, y=0, width=1366, height=768),
            inner_tree_available=False,
            limitation_note="toolkit-accessibility is disabled in desktop settings",
            root_element=None,
        )
        self.mock_discovery.inspect_window.return_value = empty_win
        self.mock_wm.list_windows.return_value = [empty_win]
        self.mock_wm.get_active_window.return_value = empty_win

        res = self.agent.execute_pipeline("click submit button")
        self.assertFalse(res.success)
        self.assertEqual(res.error, "target_not_found")
        self.assertIn("toolkit-accessibility is disabled in desktop settings", res.message)
        self.assertIn("boss", res.message.lower())

    # =========================================================================
    # 4. Safe Mouse-Coordinate Interaction Fallback
    # =========================================================================

    def test_coordinate_click_authorized_execution(self) -> None:
        """Verify authorized coordinate click within active window bounds dispatches to backend."""
        def _cb(prompt: str, action_id: str = "") -> HumanInteractiveToken:
            return create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type=DesktopActionType.MOUSE_INPUT,
                target=f"{self.mock_window.window_name}:(200, 150)",
            )

        res = self.agent.execute_pipeline("click at 200, 150", confirm_callback=_cb)
        self.assertTrue(res.success)
        self.assertTrue(res.verified)
        self.assertIn("200", res.message)
        self.assertIn("150", res.message)
        self.assertIn("boss", res.message.lower())
        self.assertEqual(len(self.mock_backend.mouse_clicks), 1)
        self.assertEqual(self.mock_backend.mouse_clicks[0]["x"], 200)
        self.assertEqual(self.mock_backend.mouse_clicks[0]["y"], 150)

    def test_coordinate_click_requires_authorization(self) -> None:
        """Verify coordinate click without token or confirmation callback fails closed."""
        res = self.agent.execute_pipeline("click at 200, 150")
        self.assertFalse(res.success)
        self.assertEqual(res.error, "authorization_required")
        self.assertIn("explicit authorization", res.message)
        self.assertEqual(len(self.mock_backend.mouse_clicks), 0)

    def test_coordinate_click_rejects_boolean_token(self) -> None:
        """Verify boolean confirmation bypass attempt is rejected."""
        with self.assertRaises(BooleanConfirmationRejectedError):
            self.agent.execute_pipeline(
                "click at 200, 150",
                confirm_callback=lambda *a, **kw: True,
            )
        self.assertEqual(len(self.mock_backend.mouse_clicks), 0)

    def test_coordinate_click_rejects_out_of_screen_bounds(self) -> None:
        """Verify coordinates exceeding physical display geometry are safely rejected."""
        res = self.agent.execute_pipeline("click at 9999, 9999")
        self.assertFalse(res.success)
        self.assertEqual(res.error, "coordinate_out_of_bounds")
        self.assertIn("outside desktop screen bounds", res.message)
        self.assertEqual(len(self.mock_backend.mouse_clicks), 0)

    def test_coordinate_click_rejects_arbitrary_unvalidated_coordinates(self) -> None:
        """Verify coordinates outside any open application window are rejected."""
        # Active window has extents (100, 100, 600, 400)
        small_win = WindowInfo(
            app_name="editor",
            window_name="Small Window",
            extents=BoundingBox(x=100, y=100, width=300, height=200),
        )
        self.mock_wm.list_windows.return_value = [small_win]
        self.mock_wm.get_active_window.return_value = small_win

        # Point (800, 600) is on screen, but outside small_win (x: 100..400, y: 100..300)
        res = self.agent.execute_pipeline("click at 800, 600")
        self.assertFalse(res.success)
        self.assertEqual(res.error, "target_validation_failed")
        self.assertIn("do not fall within any validated open application window", res.message)
        self.assertEqual(len(self.mock_backend.mouse_clicks), 0)


if __name__ == "__main__":
    unittest.main()
