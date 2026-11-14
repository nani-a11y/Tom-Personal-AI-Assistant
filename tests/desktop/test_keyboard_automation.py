"""Focused regression test suite for Tom's keyboard automation.

Validates:
1. "press enter", "Press Enter", and key variants are correctly classified as KEYBOARD_KEY,
   not misclassified as MOUSE_CLICK.
2. Missing KEYBOARD_KEY action builder in execute_pipeline() is restored and functional.
3. Keyboard actions strictly enforce existing authorization gates (requiring authentic
   HumanInteractiveTokens, rejecting boolean confirmations, and preventing execution without approval).
4. End-to-end execution for:
   - Press Enter
   - Press Escape
   - Press Ctrl+C (key combinations / shortcuts)
   - Invalid keyboard keys (fail-closed rejection with honest reporting)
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
    resolve_keysym,
)
from openjarvis.desktop.models import (
    ApplicationInfo,
    BooleanConfirmationRejectedError,
    DesktopActionRequest,
    DesktopActionType,
    UnsupportedKeyError,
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


class TestKeyboardAutomation(unittest.TestCase):
    """Focused regression tests for keyboard automation, classification, and safety."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="tom_kb_test_")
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
    # 1. Classification & Routing: "press enter" vs MOUSE_CLICK
    # =========================================================================

    def test_press_enter_classified_as_keyboard_key_not_mouse_click(self) -> None:
        """Verify 'press enter' and variants classify as KEYBOARD_KEY, never MOUSE_CLICK."""
        queries = [
            "press enter",
            "Press enter",
            "Press Enter",
            "press Enter",
            "press the enter key",
            "press the Return key",
            "hit enter",
            "Tom, please press enter for me",
        ]
        for q in queries:
            cat, params = self.agent.classify_request(q)
            self.assertEqual(
                cat,
                DesktopActionCategory.KEYBOARD_KEY,
                f"Query '{q}' was misclassified as {cat} instead of KEYBOARD_KEY",
            )
            self.assertIn(params["key"], ("enter", "return"))

    def test_press_escape_and_combinations_classified_as_keyboard_key(self) -> None:
        """Verify 'Press Escape' and 'Press Ctrl+C' classify as KEYBOARD_KEY."""
        cases = [
            ("Press Escape", "escape"),
            ("press escape", "escape"),
            ("press esc", "esc"),
            ("press the escape key", "escape"),
            ("Press Ctrl+C", "ctrl+c"),
            ("press ctrl+c", "ctrl+c"),
            ("press ctrl + c", "ctrl+c"),
            ("ctrl+c", "ctrl+c"),
        ]
        for q, expected_key in cases:
            cat, params = self.agent.classify_request(q)
            self.assertEqual(
                cat,
                DesktopActionCategory.KEYBOARD_KEY,
                f"Query '{q}' was expected to be KEYBOARD_KEY, got {cat}",
            )
            self.assertEqual(params["key"], expected_key)

    def test_button_press_preserves_mouse_click_classification(self) -> None:
        """Verify button click commands like 'Click the Save button' remain MOUSE_CLICK."""
        click_queries = [
            ("Click the Save button", "Save button"),
            ("press the Save button", "Save button"),
            ("click on Submit", "Submit"),
            ("double click on folder", "folder"),
        ]
        for q, expected_target in click_queries:
            cat, params = self.agent.classify_request(q)
            self.assertEqual(
                cat,
                DesktopActionCategory.MOUSE_CLICK,
                f"Query '{q}' should be classified as MOUSE_CLICK, got {cat}",
            )
            self.assertEqual(params["target"], expected_target)

    def test_router_routes_keyboard_actions_to_specialist_desktop(self) -> None:
        """Verify IntentRouter routes key presses and combinations to SPECIALIST_DESKTOP."""
        key_queries = [
            "Press Enter",
            "press enter",
            "Press Escape",
            "Press Ctrl+C",
            "ctrl+c",
            "press the escape key",
            "press invalidkey",
        ]
        for q in key_queries:
            intent, _ = self.router.classify(q)
            self.assertEqual(
                intent,
                IntentType.SPECIALIST_DESKTOP,
                f"Query '{q}' was expected to route to SPECIALIST_DESKTOP, got {intent}",
            )

    # =========================================================================
    # 2. Safety & Permission Controls for Keyboard Actions
    # =========================================================================

    def test_keyboard_key_action_requires_authorization_fail_closed(self) -> None:
        """Verify keyboard key execution without token/callback fails closed."""
        res = self.agent.execute_pipeline("Press Enter")
        self.assertFalse(res.success)
        self.assertEqual(res.error, "authorization_required")
        self.assertIn("explicit authorization", res.message)
        self.assertIn("boss", res.message.lower())
        self.assertEqual(len(self.mock_backend.key_events), 0)

    def test_keyboard_key_rejects_boolean_token(self) -> None:
        """Verify caller-supplied boolean confirm=True is strictly rejected."""
        with self.assertRaises(BooleanConfirmationRejectedError):
            self.agent.execute_pipeline(
                "Press Enter",
                confirm_callback=lambda *a, **kw: True,  # Forbidden boolean
            )
        self.assertEqual(len(self.mock_backend.key_events), 0)

    # =========================================================================
    # 3. Execution: Press Enter
    # =========================================================================

    def test_execute_press_enter_authorized(self) -> None:
        """Verify authorized 'Press Enter' dispatches keysym 0xFF0D to backend."""
        def _cb(prompt: str, action_id: str = "") -> HumanInteractiveToken:
            return create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type=DesktopActionType.KEYBOARD_INPUT,
                target=self.mock_window.window_name,
            )

        res = self.agent.execute_pipeline("Press Enter", confirm_callback=_cb)
        self.assertTrue(res.success)
        self.assertTrue(res.verified)
        self.assertIn("enter", res.message.lower())
        self.assertIn("boss", res.message.lower())
        self.assertEqual(len(self.mock_backend.key_events), 1)
        self.assertEqual(self.mock_backend.key_events[0]["keyval"], 0xFF0D)
        self.assertEqual(self.mock_backend.key_events[0]["keystring"], "enter")
        self.assertEqual(self.mock_backend.key_events[0]["synth_type"], "press_release")

    # =========================================================================
    # 4. Execution: Press Escape
    # =========================================================================

    def test_execute_press_escape_authorized(self) -> None:
        """Verify authorized 'Press Escape' dispatches keysym 0xFF1B to backend."""
        def _cb(prompt: str, action_id: str = "") -> HumanInteractiveToken:
            return create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type=DesktopActionType.KEYBOARD_INPUT,
                target=self.mock_window.window_name,
            )

        res = self.agent.execute_pipeline("Press Escape", confirm_callback=_cb)
        self.assertTrue(res.success)
        self.assertTrue(res.verified)
        self.assertIn("escape", res.message.lower())
        self.assertIn("boss", res.message.lower())
        self.assertEqual(len(self.mock_backend.key_events), 1)
        self.assertEqual(self.mock_backend.key_events[0]["keyval"], 0xFF1B)
        self.assertEqual(self.mock_backend.key_events[0]["keystring"], "escape")

    # =========================================================================
    # 5. Execution: Press Ctrl+C (Key Combination / Shortcut)
    # =========================================================================

    def test_execute_press_ctrl_c_authorized(self) -> None:
        """Verify authorized 'Press Ctrl+C' executes modifier sequence and final key."""
        def _cb(prompt: str, action_id: str = "") -> HumanInteractiveToken:
            return create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type=DesktopActionType.KEYBOARD_INPUT,
                target=self.mock_window.window_name,
            )

        res = self.agent.execute_pipeline("Press Ctrl+C", confirm_callback=_cb)
        self.assertTrue(res.success)
        self.assertTrue(res.verified)
        self.assertIn("ctrl+c", res.message.lower())
        self.assertIn("boss", res.message.lower())

        # Verify modifier sequence:
        # 1. ctrl pressed
        # 2. c pressed & released
        # 3. ctrl released
        self.assertEqual(len(self.mock_backend.key_events), 3)
        self.assertEqual(self.mock_backend.key_events[0]["keyval"], 0xFFE3)  # ctrl
        self.assertEqual(self.mock_backend.key_events[0]["synth_type"], "press")
        self.assertEqual(self.mock_backend.key_events[1]["keyval"], ord("c"))
        self.assertEqual(self.mock_backend.key_events[1]["synth_type"], "press_release")
        self.assertEqual(self.mock_backend.key_events[2]["keyval"], 0xFFE3)  # ctrl
        self.assertEqual(self.mock_backend.key_events[2]["synth_type"], "release")

    # =========================================================================
    # 6. Invalid Keyboard Keys: Fail-Closed Safety & Rejection
    # =========================================================================

    def test_invalid_keyboard_key_pipeline_rejection(self) -> None:
        """Verify unrecognized key names fail closed at Step 4/5 without consuming tokens."""
        res = self.agent.execute_pipeline("Press invalidkey_xyz123")
        self.assertFalse(res.success)
        self.assertEqual(res.error, "unsupported_key")
        self.assertIn("invalidkey_xyz123", res.message)
        self.assertIn("not recognized or supported", res.message)
        self.assertIn("boss", res.message.lower())
        self.assertEqual(len(self.mock_backend.key_events), 0)

    def test_invalid_keyboard_key_controller_raises_unsupported_key_error(self) -> None:
        """Verify action controller press_key rejects invalid keys directly."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="active_window",
            parameters={"key_name": "unknown_key_999"},
        )
        with self.assertRaises(UnsupportedKeyError):
            self.action_controller.press_key(req, key_name="unknown_key_999")
        self.assertEqual(len(self.mock_backend.key_events), 0)

    def test_invalid_combo_key_rejected(self) -> None:
        """Verify invalid key inside a combo (e.g. 'ctrl+nonexistent') is rejected."""
        res = self.agent.execute_pipeline("Press ctrl+nonexistentkey")
        self.assertFalse(res.success)
        self.assertEqual(res.error, "unsupported_key")
        self.assertIn("not recognized or supported", res.message)
        self.assertEqual(len(self.mock_backend.key_events), 0)


if __name__ == "__main__":
    unittest.main()
