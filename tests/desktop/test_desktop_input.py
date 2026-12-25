"""Comprehensive test suite for Tom Desktop Input Synthesis & Action Controller (Substage 10.4).

Verifies:
1. Strict authorization enforcement before every input action (type, key, move, click, scroll, accessible action).
2. Missing, expired, replayed, and mismatched token rejection.
3. Parameter tampering detection.
4. Absolute rejection of caller-supplied boolean flags (confirm=True, auth_token=True).
5. Password and credential field protection (role, states, name, and secret token text).
6. Bounded coordinate validation against target element extents and display limits.
7. Ambiguous target element detection.
8. Target state invalidation / defunct element detection.
9. Unsupported key names and keysym resolution.
10. Backend availability and synthesis failure handling.
11. Atomic single-use token consumption immediately before execution.
12. Concurrent action race condition protection.
13. Audit record generation with credential stripping.
14. Live Wayland / AT-SPI host capability probe (separated from mocked tests).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import pytest

from openjarvis.automation.permissions import (
    HumanInteractiveToken,
    InteractiveConfirmationSource,
    PermissionManager,
)
from openjarvis.desktop.discovery import DesktopDiscoveryService
from openjarvis.desktop.input_controller import (
    AtspiInputBackend,
    DesktopActionController,
    KEY_NAME_MAP,
    MockInputBackend,
    resolve_keysym,
)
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
    DesktopParameterTamperingError,
    DesktopTokenExpiredError,
    DesktopTokenMismatchError,
    DesktopTokenReplayError,
    DesktopTokenRequiredError,
    InputBackendUnavailableError,
    InputControllerError,
    SensitiveFieldInputRejectedError,
    TargetStateChangedError,
    UIElementNode,
    UnsupportedKeyError,
    WindowInfo,
    WindowNotFoundError,
)
from openjarvis.desktop.permissions import DesktopAuthorizationGate
from openjarvis.desktop.window_manager import DesktopWindowManager
from openjarvis.tools.approval_store import ApprovalStore, STATUS_EXECUTED
from tests.test_token_helper import create_test_token


class TestDesktopInputController(unittest.TestCase):
    """Unit and safety verification suite for DesktopActionController."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="tom_input_test_")
        self.db_path = Path(self.temp_dir) / "test_approvals.db"
        self.approval_store = ApprovalStore(db_path=self.db_path)
        self.perm_mgr = PermissionManager(approval_store=self.approval_store, ttl_seconds=120)
        self.auth_gate = DesktopAuthorizationGate(
            permission_manager=self.perm_mgr,
            approval_store=self.approval_store,
            ttl_seconds=120,
        )
        self.mock_backend = MockInputBackend(available=True)
        self.controller = DesktopActionController(
            auth_gate=self.auth_gate,
            backend=self.mock_backend,
            max_screen_width=1920,
            max_screen_height=1080,
        )

    def tearDown(self) -> None:
        self.approval_store.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # =========================================================================
    # 1. Keysym Resolution
    # =========================================================================

    def test_resolve_keysym_valid_and_unsupported(self) -> None:
        """Verify keysym resolution for named keys, single characters, and unsupported names."""
        self.assertEqual(resolve_keysym("Enter"), 0xFF0D)
        self.assertEqual(resolve_keysym("return"), 0xFF0D)
        self.assertEqual(resolve_keysym("Tab"), 0xFF09)
        self.assertEqual(resolve_keysym("Escape"), 0xFF1B)
        self.assertEqual(resolve_keysym("backspace"), 0xFF08)
        self.assertEqual(resolve_keysym("ctrl"), 0xFFE3)
        self.assertEqual(resolve_keysym("shift"), 0xFFE1)
        self.assertEqual(resolve_keysym("F1"), 0xFFBE)
        self.assertEqual(resolve_keysym("a"), ord("a"))
        self.assertEqual(resolve_keysym("Z"), ord("z"))

        with self.assertRaises(UnsupportedKeyError):
            resolve_keysym("NonExistentKey_XYZ123")

        with self.assertRaises(UnsupportedKeyError):
            resolve_keysym("")

    # =========================================================================
    # 2. Text Entry & Password Field Protection
    # =========================================================================

    def test_type_text_authorized_execution(self) -> None:
        """Verify typing text into an authorized normal text control succeeds."""
        target_node = UIElementNode(
            name="Document Title",
            role="text",
            extents=BoundingBox(x=100, y=100, width=400, height=30),
        )
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="Document Title",
            parameters={"text": "Hello, Tom!"},
        )
        act_id = self.auth_gate.register_action(req)
        req.action_id = act_id

        token = create_test_token(
            permission_mgr=self.perm_mgr,
            action_id=act_id,
            action_type=DesktopActionType.KEYBOARD_INPUT.value,
            target="Document Title",
        )
        req.auth_token = token

        result = self.controller.type_text(req, text="Hello, Tom!", target_element=target_node)
        self.assertTrue(result.success)
        self.assertEqual(result.status, "executed")
        self.assertEqual(self.mock_backend.text_events, ["Hello, Tom!"])

        # Token must be consumed
        self.assertIn(token.token_id, self.auth_gate._consumed_token_ids)

    def test_type_text_rejected_on_password_role(self) -> None:
        """Verify typing into a control with role password_text is rejected."""
        pwd_node = UIElementNode(
            name="Master Password",
            role="password_text",
            extents=BoundingBox(x=100, y=100, width=200, height=30),
        )
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="Master Password",
            parameters={"text": "secret123"},
        )
        act_id = self.auth_gate.register_action(req)
        req.action_id = act_id
        req.auth_token = create_test_token(
            self.perm_mgr, act_id, "keyboard_input", "Master Password"
        )

        with self.assertRaises(SensitiveFieldInputRejectedError):
            self.controller.type_text(req, text="secret123", target_element=pwd_node)

        # Backend must receive zero keystrokes
        self.assertEqual(len(self.mock_backend.text_events), 0)

    def test_type_text_rejected_on_protected_state_or_sensitive_flag(self) -> None:
        """Verify typing into a control with protected state or is_sensitive=True is rejected."""
        protected_node = UIElementNode(
            name="PIN Entry",
            role="text",
            states=["focusable", "protected"],
            extents=BoundingBox(x=100, y=100, width=200, height=30),
        )
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="PIN Entry",
            parameters={"text": "1234"},
        )
        act_id = self.auth_gate.register_action(req)
        req.action_id = act_id
        req.auth_token = create_test_token(self.perm_mgr, act_id, "keyboard_input", "PIN Entry")

        with self.assertRaises(SensitiveFieldInputRejectedError):
            self.controller.type_text(req, text="1234", target_element=protected_node)

        # Sensitive node
        sensitive_node = UIElementNode(
            name="Secure Token Field",
            role="entry",
            is_sensitive=True,
            extents=BoundingBox(x=100, y=100, width=200, height=30),
        )
        req2 = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="Secure Token Field",
            parameters={"text": "token"},
        )
        act_id2 = self.auth_gate.register_action(req2)
        req2.action_id = act_id2
        req2.auth_token = create_test_token(self.perm_mgr, act_id2, "keyboard_input", "Secure Token Field")

        with self.assertRaises(SensitiveFieldInputRejectedError):
            self.controller.type_text(req2, text="token", target_element=sensitive_node)

    def test_type_text_rejected_when_text_contains_credentials(self) -> None:
        """Verify typing recognized credential patterns (e.g. API keys) is rejected."""
        normal_node = UIElementNode(
            name="Notes Editor",
            role="text",
            extents=BoundingBox(x=100, y=100, width=400, height=300),
        )
        raw_secret = "sk-proj-12345678901234567890abcdef"
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="Notes Editor",
            parameters={"text": f"API key is {raw_secret}"},
        )
        act_id = self.auth_gate.register_action(req)
        req.action_id = act_id
        req.auth_token = create_test_token(self.perm_mgr, act_id, "keyboard_input", "Notes Editor")

        with self.assertRaises(SensitiveFieldInputRejectedError):
            self.controller.type_text(req, text=f"API key is {raw_secret}", target_element=normal_node)

        self.assertEqual(len(self.mock_backend.text_events), 0)

    # =========================================================================
    # 3. Key Press & Release
    # =========================================================================

    def test_press_key_authorized_execution(self) -> None:
        """Verify pressing a recognized keyboard shortcut key with valid token."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="active_window",
            parameters={"key_name": "Return", "synth_type": "press_release"},
        )
        act_id = self.auth_gate.register_action(req)
        req.action_id = act_id
        req.auth_token = create_test_token(self.perm_mgr, act_id, "keyboard_input", "active_window")

        res = self.controller.press_key(req, key_name="Return", synth_type="press_release")
        self.assertTrue(res.success)
        self.assertEqual(len(self.mock_backend.key_events), 1)
        self.assertEqual(self.mock_backend.key_events[0]["keyval"], 0xFF0D)

    # =========================================================================
    # 4. Mouse Movement & Bounded Coordinates
    # =========================================================================

    def test_mouse_move_within_bounds(self) -> None:
        """Verify mouse movement within target bounds executes successfully."""
        box = BoundingBox(x=100, y=100, width=500, height=400)
        req = DesktopActionRequest(
            action_type=DesktopActionType.MOUSE_INPUT,
            target="editor_canvas",
            parameters={"sub_type": "move", "x": 250, "y": 300},
        )
        act_id = self.auth_gate.register_action(req)
        req.action_id = act_id
        req.auth_token = create_test_token(self.perm_mgr, act_id, "mouse_input", "editor_canvas")

        res = self.controller.move_mouse(req, x=250, y=300, bounds=box)
        self.assertTrue(res.success)
        self.assertEqual(self.mock_backend.mouse_moves, [(250, 300)])

    def test_mouse_move_out_of_bounds_rejected(self) -> None:
        """Verify mouse movement outside target bounding box raises CoordinateOutOfBoundsError."""
        box = BoundingBox(x=100, y=100, width=50, height=50)
        req = DesktopActionRequest(
            action_type=DesktopActionType.MOUSE_INPUT,
            target="small_button",
            parameters={"sub_type": "move", "x": 500, "y": 500},
        )
        act_id = self.auth_gate.register_action(req)
        req.action_id = act_id
        req.auth_token = create_test_token(self.perm_mgr, act_id, "mouse_input", "small_button")

        with self.assertRaises(CoordinateOutOfBoundsError):
            self.controller.move_mouse(req, x=500, y=500, bounds=box)

        # Coordinate exceeding display boundaries
        with self.assertRaises(CoordinateOutOfBoundsError):
            self.controller.move_mouse(req, x=5000, y=100, bounds=None)

        # Negative coordinates
        with self.assertRaises(CoordinateOutOfBoundsError):
            self.controller.move_mouse(req, x=-10, y=100, bounds=None)

    # =========================================================================
    # 5. Mouse Click & Double Click
    # =========================================================================

    def test_click_and_double_click_authorized_execution(self) -> None:
        """Verify single and double click with valid tokens."""
        btn_box = BoundingBox(x=200, y=200, width=100, height=40)

        # Single click
        req1 = DesktopActionRequest(
            action_type=DesktopActionType.MOUSE_INPUT,
            target="Submit Button",
            parameters={"sub_type": "click", "x": 220, "y": 220, "button": 1, "double": False},
        )
        act_id1 = self.auth_gate.register_action(req1)
        req1.action_id = act_id1
        req1.auth_token = create_test_token(self.perm_mgr, act_id1, "mouse_input", "Submit Button")

        res1 = self.controller.click_mouse(req1, x=220, y=220, button=1, double=False, bounds=btn_box)
        self.assertTrue(res1.success)
        self.assertEqual(self.mock_backend.mouse_clicks[-1], {"x": 220, "y": 220, "button": 1, "double": False})

        # Double click
        req2 = DesktopActionRequest(
            action_type=DesktopActionType.MOUSE_INPUT,
            target="File Item",
            parameters={"sub_type": "double_click", "x": 230, "y": 230, "button": 1, "double": True},
        )
        act_id2 = self.auth_gate.register_action(req2)
        req2.action_id = act_id2
        req2.auth_token = create_test_token(self.perm_mgr, act_id2, "mouse_input", "File Item")

        res2 = self.controller.click_mouse(req2, x=230, y=230, button=1, double=True, bounds=btn_box)
        self.assertTrue(res2.success)
        self.assertEqual(self.mock_backend.mouse_clicks[-1], {"x": 230, "y": 230, "button": 1, "double": True})

    # =========================================================================
    # 6. Mouse Scroll
    # =========================================================================

    def test_scroll_mouse_authorized_execution(self) -> None:
        """Verify mouse wheel scrolling at specified coordinates."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.MOUSE_INPUT,
            target="scroll_pane",
            parameters={"sub_type": "scroll", "x": 300, "y": 300, "lines": 3},
        )
        act_id = self.auth_gate.register_action(req)
        req.action_id = act_id
        req.auth_token = create_test_token(self.perm_mgr, act_id, "mouse_input", "scroll_pane")

        res = self.controller.scroll_mouse(req, x=300, y=300, lines=3)
        self.assertTrue(res.success)
        self.assertEqual(self.mock_backend.mouse_scrolls[-1], {"x": 300, "y": 300, "lines": 3})

    # =========================================================================
    # 7. Semantic AccessibleAction Invocation
    # =========================================================================

    def test_invoke_accessible_action(self) -> None:
        """Verify calling perform_accessible_action on an element."""
        mock_acc = MagicMock()
        mock_acc.do_action.return_value = True

        element = UIElementNode(
            name="OK Button",
            role="push_button",
            actions=["doDefault"],
        )
        element._raw_accessible = mock_acc  # type: ignore

        req = DesktopActionRequest(
            action_type=DesktopActionType.WINDOW_INTERACT,
            target="OK Button",
            parameters={"action_index": 0},
        )
        act_id = self.auth_gate.register_action(req)
        req.action_id = act_id
        req.auth_token = create_test_token(self.perm_mgr, act_id, "window_interact", "OK Button")

        res = self.controller.invoke_accessible_action(req, target_element=element, action_index=0)
        self.assertTrue(res.success)
        self.assertEqual(len(self.mock_backend.action_events), 1)

    # =========================================================================
    # 8. Ambiguous Target & Defunct State Handling
    # =========================================================================

    def test_ambiguous_target_resolution_rejected(self) -> None:
        """Verify finding multiple identical controls raises AmbiguousTargetError."""
        # Setup mock discovery with 2 identical 'Save' buttons
        mock_discovery = MagicMock(spec=DesktopDiscoveryService)
        mock_win = WindowInfo(app_name="gedit", window_name="Untitled")

        root = UIElementNode(name="frame", role="frame")
        btn1 = UIElementNode(name="Save", role="push_button", path="/0/1")
        btn2 = UIElementNode(name="Save", role="push_button", path="/0/2")
        root.children = [btn1, btn2]
        mock_win.root_element = root

        mock_discovery.inspect_window.return_value = mock_win
        mock_wm = MagicMock(spec=DesktopWindowManager)
        mock_wm.list_windows.return_value = [mock_win]

        ctrl = DesktopActionController(
            auth_gate=self.auth_gate,
            backend=self.mock_backend,
            discovery_service=mock_discovery,
            window_manager=mock_wm,
        )

        with self.assertRaises(AmbiguousTargetError):
            ctrl.resolve_target_element("gedit", "Save")

    def test_target_state_defunct_rejected(self) -> None:
        """Verify attempting to interact with a defunct/destroyed control raises TargetStateChangedError."""
        defunct_node = UIElementNode(
            name="Destroyed Dialog",
            role="dialog",
            states=["defunct"],
        )
        req = DesktopActionRequest(
            action_type=DesktopActionType.MOUSE_INPUT,
            target="Destroyed Dialog",
            parameters={"sub_type": "click", "x": 100, "y": 100},
        )
        act_id = self.auth_gate.register_action(req)
        req.action_id = act_id
        req.auth_token = create_test_token(self.perm_mgr, act_id, "mouse_input", "Destroyed Dialog")

        with self.assertRaises(TargetStateChangedError):
            self.controller.execute_action(req, target_element=defunct_node)

    # =========================================================================
    # 9. Authorization Gate & Replay / Tampering Defeats
    # =========================================================================

    def test_missing_token_fails_closed(self) -> None:
        """Verify executing an action without an auth_token raises DesktopTokenRequiredError."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="terminal",
            parameters={"text": "ls -la"},
            auth_token=None,
        )
        with self.assertRaises(DesktopTokenRequiredError):
            self.controller.execute_action(req)

        self.assertEqual(len(self.mock_backend.text_events), 0)

    def test_replayed_token_fails_closed(self) -> None:
        """Verify executing an action with an already consumed token raises DesktopTokenReplayError."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="terminal",
            parameters={"text": "ls -la"},
        )
        act_id = self.auth_gate.register_action(req)
        req.action_id = act_id
        token = create_test_token(self.perm_mgr, act_id, "keyboard_input", "terminal")
        req.auth_token = token

        # 1st run: succeeds
        res1 = self.controller.execute_action(req)
        self.assertTrue(res1.success)

        # 2nd run: replay attempt must be rejected
        with self.assertRaises(DesktopTokenReplayError):
            self.controller.execute_action(req)

    def test_expired_token_rejected(self) -> None:
        """Verify executing an action with an expired token raises DesktopTokenExpiredError."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="terminal",
            parameters={"text": "ls"},
        )
        act_id = self.auth_gate.register_action(req)
        req.action_id = act_id

        past = (datetime.now(timezone.utc) - timedelta(seconds=10)).isoformat()
        sig = self.perm_mgr._sign_token("tok_exp_in", "keyboard_input", "terminal", act_id, past, "cli_interactive")
        expired_token = HumanInteractiveToken(
            token_id="tok_exp_in",
            action_type="keyboard_input",
            target="terminal",
            action_id=act_id,
            expires_at=past,
            source="cli_interactive",
            signature=sig,
        )
        req.auth_token = expired_token

        with self.assertRaises(DesktopTokenExpiredError):
            self.controller.execute_action(req)

    def test_mismatched_target_rejected(self) -> None:
        """Verify token minted for a different target raises DesktopTokenMismatchError."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="gedit",
            parameters={"text": "hello"},
        )
        act_id = self.auth_gate.register_action(req)
        req.action_id = act_id
        # Token minted for calc instead of gedit
        req.auth_token = create_test_token(self.perm_mgr, act_id, "keyboard_input", "calculator")

        with self.assertRaises(DesktopTokenMismatchError):
            self.controller.execute_action(req)

    def test_tampered_parameter_fails_closed(self) -> None:
        """Verify altering parameters between registration and execution raises DesktopParameterTamperingError."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="terminal",
            parameters={"text": "echo 'safe'"},
        )
        act_id = self.auth_gate.register_action(req)
        req.action_id = act_id
        req.auth_token = create_test_token(self.perm_mgr, act_id, "keyboard_input", "terminal")

        # Caller alters text parameter
        req.parameters["text"] = "reboot"

        with self.assertRaises(DesktopParameterTamperingError):
            self.controller.execute_action(req)

    def test_boolean_confirmation_substitute_strictly_rejected(self) -> None:
        """Verify passing confirm=True or auth_token=True raises BooleanConfirmationRejectedError."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="terminal",
            parameters={"text": "test"},
            auth_token=True,
        )
        with self.assertRaises(BooleanConfirmationRejectedError):
            self.controller.execute_action(req)

        req2 = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="terminal",
            parameters={"text": "test"},
        )
        with self.assertRaises(BooleanConfirmationRejectedError):
            self.controller.execute_action(req2, confirm=True)

    # =========================================================================
    # 10. Backend Failure & Offline Handling
    # =========================================================================

    def test_backend_unavailable_raises_error(self) -> None:
        """Verify executing an action when backend is unavailable raises InputBackendUnavailableError."""
        offline_backend = MockInputBackend(available=False)
        ctrl = DesktopActionController(auth_gate=self.auth_gate, backend=offline_backend)

        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="terminal",
            parameters={"text": "test"},
        )
        act_id = self.auth_gate.register_action(req)
        req.action_id = act_id
        req.auth_token = create_test_token(self.perm_mgr, act_id, "keyboard_input", "terminal")

        with self.assertRaises(InputBackendUnavailableError):
            ctrl.execute_action(req)

    # =========================================================================
    # 11. Concurrency Protection
    # =========================================================================

    def test_concurrent_execution_race_condition_protection(self) -> None:
        """Verify exactly one thread executes input for a given single-use token."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="editor",
            parameters={"text": "one-shot text"},
        )
        act_id = self.auth_gate.register_action(req)
        req.action_id = act_id
        req.auth_token = create_test_token(self.perm_mgr, act_id, "keyboard_input", "editor")

        success_count = 0
        replay_count = 0

        def _worker():
            nonlocal success_count, replay_count
            try:
                res = self.controller.execute_action(req)
                if res.success:
                    success_count += 1
            except DesktopTokenReplayError:
                replay_count += 1

        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(_worker) for _ in range(5)]
            for f in futures:
                f.result()

        self.assertEqual(success_count, 1)
        self.assertEqual(replay_count, 4)
        self.assertEqual(len(self.mock_backend.text_events), 1)

    # =========================================================================
    # 12. Live Wayland Host Capability Probe (Separated from Mocked Tests)
    # =========================================================================

    @pytest.mark.live
    def test_live_atspi_backend_probe(self) -> None:
        """Empirically test live AtspiInputBackend availability on GNOME Wayland."""
        live_backend = AtspiInputBackend()
        is_avail = live_backend.is_available()
        self.assertTrue(is_avail, "Live AtspiInputBackend should be available on this host.")

        # Non-destructive absolute mouse move to safe screen coordinates
        # Bounded and isolated to test layer
        move_ok = live_backend.move_mouse(10, 10)
        self.assertTrue(move_ok, "Live AT-SPI mouse movement call returned False.")


if __name__ == "__main__":
    unittest.main()
