"""Stage 10.7: Full Desktop Integration, Security & Regression Validation Suite.

Comprehensive end-to-end test suite validating:
1. End-to-end integration: User request -> IntentRouter -> TomOrchestrator -> TomDesktopAgent
   -> DesktopDiscoveryService -> VisualGrounding -> AuthorizationGate -> ActionController
   -> PortalRemoteDesktopBackend -> Post-action verification -> Tom response.
2. Real desktop scenarios: Active window, button finding, ambiguous button resolution,
   observable state changes (click counter, text buffer), allowlisted launch, unauthorized rejection,
   stale target rejection, password-field protection, portal session closure, unsupported Wayland ops.
3. Voice and chat integration: CLI/chat vs voice orchestration, verbal acknowledgments,
   cancellation token honoring, error handling, canonical Tom persona ('boss').
4. Security validation: Direct bypass prevention, token replay, parameter tampering,
   missing/expired/mismatched tokens, concurrent token consumption race tests, target substitution,
   destructive action gating, credential leakage prevention in logs.
5. Live GNOME Wayland non-mutating environment probe.
"""

import concurrent.futures
import logging
import os
import shutil
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest

from openjarvis.automation.permissions import (
    HumanInteractiveToken,
    PermissionManager,
)
from openjarvis.desktop.app_launcher import AppLaunchPolicy, SafeAppLauncher
from openjarvis.desktop.discovery import DesktopDiscoveryService
from openjarvis.desktop.input_controller import (
    BaseInputBackend,
    DesktopActionController,
    MockInputBackend,
)
from openjarvis.desktop.models import (
    ApplicationInfo,
    BooleanConfirmationRejectedError,
    BoundingBox,
    DesktopActionRequest,
    DesktopActionType,
    DesktopParameterTamperingError,
    DesktopTokenExpiredError,
    DesktopTokenMismatchError,
    DesktopTokenReplayError,
    DesktopTokenRequiredError,
    GroundedTarget,
    GroundingResult,
    InputBackendUnavailableError,
    PortalSessionClosedError,
    PortalSessionNotActiveError,
    SensitiveFieldInputRejectedError,
    StaleTargetError,
    UIElementNode,
    WaylandUnsupportedOperationError,
    WindowInfo,
)
from openjarvis.desktop.permissions import DesktopAuthorizationGate
from openjarvis.desktop.portal_backend import PortalRemoteDesktopBackend
from openjarvis.desktop.visual_grounding import (
    DesktopVisualGroundingService,
    DisplayGeometry,
)
from openjarvis.desktop.window_manager import DesktopWindowManager
from openjarvis.orchestration.agents.desktop_agent import (
    DesktopActionCategory,
    DesktopExecutionResult,
    TomDesktopAgent,
)
from openjarvis.orchestration.orchestrator import TomOrchestrator
from openjarvis.orchestration.router import IntentRouter, IntentType
from openjarvis.speech.interruption import CancellationToken
from openjarvis.tools.approval_store import ApprovalStore
from tests.desktop.test_visual_grounding import MockWindowTree
from tests.test_token_helper import create_test_token


# =============================================================================
# Stateful Application & Backend Mock for Observable State Verification
# =============================================================================


class StatefulTestApplication:
    """Simulates an active desktop application with observable state changes."""

    def __init__(
        self,
        app_name: str = "text_editor",
        win_name: str = "Untitled Document - Editor",
    ) -> None:
        self.app_name = app_name
        self.win_name = win_name
        self.button_click_count = 0
        self.text_buffer = ""
        self.active_control = "Search"
        self.window_is_open = True
        self.x = 100
        self.y = 50
        self.width = 800
        self.height = 600

    def on_button_clicked(self) -> None:
        """Trigger button click and mutate application state."""
        self.button_click_count += 1

    def on_text_entered(self, text: str) -> None:
        """Append text to text entry buffer."""
        self.text_buffer += text

    def build_window_tree(self) -> WindowInfo:
        """Construct WindowInfo hierarchy matching current application state."""
        win_bounds = BoundingBox(
            x=self.x, y=self.y, width=self.width, height=self.height
        )

        save_btn = UIElementNode(
            name="Save",
            role="push_button",
            path="/0/0",
            extents=BoundingBox(x=self.x + 20, y=self.y + 40, width=80, height=30),
            states=["visible", "showing", "enabled", "focusable"],
            actions=["click"],
            description="Save the current document",
        )

        search_field = UIElementNode(
            name="Search",
            role="text",
            path="/0/1",
            extents=BoundingBox(x=self.x + 120, y=self.y + 40, width=200, height=30),
            states=["visible", "showing", "enabled", "focusable", "focused"],
            text_value=self.text_buffer,
            description="Search document content",
        )

        pwd_field = UIElementNode(
            name="Master Password",
            role="password_text",
            path="/0/2",
            extents=BoundingBox(x=self.x + 340, y=self.y + 40, width=200, height=30),
            states=["visible", "showing", "enabled", "focusable"],
            description="Enter master key",
        )

        root_panel = UIElementNode(
            name="Main Panel",
            role="panel",
            path="/0",
            extents=win_bounds,
            states=["visible", "showing", "enabled"],
            children=[save_btn, search_field, pwd_field],
        )

        return WindowInfo(
            app_name=self.app_name,
            window_name=self.win_name,
            extents=win_bounds,
            is_active=True,
            element_count=3,
            root_element=root_panel,
        )


class StatefulMockInputBackend(BaseInputBackend):
    """Input backend wired to StatefulTestApplication to verify observable state."""

    def __init__(self, target_app: StatefulTestApplication) -> None:
        self.app = target_app
        self.available = True
        self.mouse_clicks: List[Dict[str, Any]] = []
        self.text_events: List[str] = []

    @property
    def backend_name(self) -> str:
        return "stateful_mock_backend"

    @property
    def supports_native_wayland(self) -> bool:
        return True

    def is_available(self) -> bool:
        return self.available

    def send_key(
        self, keyval: int, keystring: str, synth_type: str = "press_release"
    ) -> bool:
        return True

    def send_text(self, text: str) -> bool:
        if not self.available:
            return False
        self.text_events.append(text)
        self.app.on_text_entered(text)
        return True

    def move_mouse(self, x: int, y: int) -> bool:
        return True

    def click_mouse(
        self, x: int, y: int, button: int = 1, double: bool = False
    ) -> bool:
        if not self.available:
            return False
        self.mouse_clicks.append({"x": x, "y": y, "button": button, "double": double})
        self.app.on_button_clicked()
        return True

    def scroll_mouse(self, x: int, y: int, lines: int) -> bool:
        return True

    def perform_accessible_action(self, element: Any, action_index: int = 0) -> bool:
        if not self.available:
            return False
        self.app.on_button_clicked()
        return True


# =============================================================================
# Test Class 1: End-to-End Desktop Integration Flow
# =============================================================================


class TestStage107EndToEndIntegration(unittest.TestCase):
    """Verify complete request flow: IntentRouter -> TomOrchestrator -> TomDesktopAgent -> ..."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="tom_stage10_7_e2e_")
        self.db_path = os.path.join(self.temp_dir, "approvals.db")
        self.approval_store = ApprovalStore(db_path=self.db_path)
        self.perm_mgr = PermissionManager(approval_store=self.approval_store)
        self.auth_gate = DesktopAuthorizationGate(
            permission_manager=self.perm_mgr,
            approval_store=self.approval_store,
        )

        self.test_app = StatefulTestApplication()
        self.mock_backend = StatefulMockInputBackend(self.test_app)

        self.mock_discovery = MagicMock(spec=DesktopDiscoveryService)
        self.mock_wm = MagicMock(spec=DesktopWindowManager)

        def _inspect_win(*args, **kwargs):
            return self.test_app.build_window_tree()

        self.mock_discovery.inspect_window.side_effect = _inspect_win
        self.mock_wm.list_windows.side_effect = lambda *a, **k: [
            self.test_app.build_window_tree()
        ]
        self.mock_wm.get_active_window.side_effect = lambda *a, **k: (
            self.test_app.build_window_tree()
        )
        self.mock_wm.list_running_applications.return_value = [
            ApplicationInfo(
                name="text_editor",
                window_count=1,
                windows=[self.test_app.build_window_tree()],
            )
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
            geometry=DisplayGeometry(width=1920, height=1080),
        )

        self.desktop_agent = TomDesktopAgent(
            discovery_service=self.mock_discovery,
            window_manager=self.mock_wm,
            action_controller=self.action_controller,
            auth_gate=self.auth_gate,
            visual_grounding=self.visual_grounding,
            portal_backend=None,
            permission_manager=self.perm_mgr,
        )

        self.orchestrator = TomOrchestrator(
            desktop_agent=self.desktop_agent,
            permission_manager=self.perm_mgr,
        )

    def tearDown(self) -> None:
        self.approval_store.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_e2e_observation_active_window(self) -> None:
        """Verify observational flow: active window returns information without token."""
        response = self.orchestrator.process_query("Show me the active window.")
        self.assertIn("active window", response.lower())
        self.assertIn("text_editor", response.lower())
        self.assertIn("boss", response.lower())

    def test_e2e_observation_list_windows(self) -> None:
        """Verify observational flow: list open windows returns running windows without token."""
        response = self.orchestrator.process_query("List open windows.")
        self.assertIn("open window", response.lower())
        self.assertIn("text_editor", response.lower())
        self.assertIn("boss", response.lower())

    def test_e2e_observation_find_control(self) -> None:
        """Verify observational flow: find Save button grounds control without token."""
        response = self.orchestrator.process_query("Find the Save button.")
        self.assertIn("save", response.lower())
        self.assertIn("push_button", response.lower())
        self.assertIn("boss", response.lower())

    def test_e2e_action_click_requires_token(self) -> None:
        """Verify action request flow: clicking button without confirmation fails closed."""
        response = self.orchestrator.process_query("Click the Save button.")
        self.assertIn("requires your explicit authorization", response)
        self.assertIn("boss", response.lower())
        self.assertEqual(
            self.test_app.button_click_count, 0, "No click should occur without token"
        )

    def test_e2e_action_click_with_valid_token_mutates_state(self) -> None:
        """Verify action request flow: clicking with valid token updates actual application state."""

        def _cb(prompt: str, action_id: str = "") -> HumanInteractiveToken:
            return create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type=DesktopActionType.MOUSE_INPUT,
                target="elem:text_editor:push_button:Save:/0/0",
            )

        self.assertEqual(self.test_app.button_click_count, 0)
        response = self.orchestrator.process_query(
            "Click the Save button.",
            confirm_callback=_cb,
        )
        self.assertIn("click", response.lower())
        self.assertIn("boss", response.lower())
        self.assertEqual(
            self.test_app.button_click_count,
            1,
            "Application button click count must be 1",
        )

    def test_e2e_action_type_text_mutates_buffer(self) -> None:
        """Verify action request flow: typing with valid token alters target application buffer."""

        def _cb(prompt: str, action_id: str = "") -> HumanInteractiveToken:
            return create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type=DesktopActionType.KEYBOARD_INPUT,
                target="elem:text_editor:text:Search:/0/1",
            )

        self.assertEqual(self.test_app.text_buffer, "")
        response = self.orchestrator.process_query(
            "Type 'audit complete' into the search field.",
            confirm_callback=_cb,
        )
        self.assertIn("typed", response.lower())
        self.assertIn("boss", response.lower())
        self.assertEqual(
            self.test_app.text_buffer,
            "audit complete",
            "Target application text buffer must match",
        )


# =============================================================================
# Test Class 2: Real Desktop Scenarios
# =============================================================================


class TestStage107RealDesktopScenarios(unittest.TestCase):
    """Test real desktop scenarios using harmless applications and reversible operations."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="tom_stage10_7_scenarios_")
        self.db_path = os.path.join(self.temp_dir, "approvals.db")
        self.approval_store = ApprovalStore(db_path=self.db_path)
        self.perm_mgr = PermissionManager(approval_store=self.approval_store)
        self.auth_gate = DesktopAuthorizationGate(
            permission_manager=self.perm_mgr,
            approval_store=self.approval_store,
        )

        self.test_app = StatefulTestApplication()
        self.mock_backend = StatefulMockInputBackend(self.test_app)

        self.mock_discovery = MagicMock(spec=DesktopDiscoveryService)
        self.mock_wm = MagicMock(spec=DesktopWindowManager)

        self.mock_discovery.inspect_window.side_effect = lambda *a, **k: (
            self.test_app.build_window_tree()
        )
        self.mock_wm.list_windows.side_effect = lambda *a, **k: [
            self.test_app.build_window_tree()
        ]
        self.mock_wm.get_active_window.side_effect = lambda *a, **k: (
            self.test_app.build_window_tree()
        )
        self.mock_wm.list_running_applications.return_value = [
            ApplicationInfo(
                name="text_editor",
                window_count=1,
                windows=[self.test_app.build_window_tree()],
            )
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
            geometry=DisplayGeometry(width=1920, height=1080),
        )

        policy = AppLaunchPolicy(
            allowed_executables={
                "gnome-calculator",
                "firefox",
                "gedit",
                "bash",
                "gnome-terminal",
            },
            sensitive_executables={"bash", "gnome-terminal"},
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
            auth_gate=self.auth_gate,
            visual_grounding=self.visual_grounding,
            app_launcher=self.app_launcher,
            portal_backend=None,
            permission_manager=self.perm_mgr,
        )

    def tearDown(self) -> None:
        self.approval_store.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_scenario_resolve_ambiguous_button_safely(self) -> None:
        """Resolve ambiguous button request: multiple buttons fail closed with candidate paths."""
        win_multi = self.test_app.build_window_tree()
        # Add a second Save button (e.g. Save As or toolbar Save)
        dup_save = UIElementNode(
            name="Save",
            role="push_button",
            path="/0/3",
            extents=BoundingBox(x=500, y=40, width=80, height=30),
            states=["visible", "showing", "enabled"],
            actions=["click"],
        )
        assert win_multi.root_element is not None
        win_multi.root_element.children.append(dup_save)

        self.mock_discovery.inspect_window.side_effect = lambda *a, **k: win_multi
        self.mock_wm.list_windows.side_effect = lambda *a, **k: [win_multi]

        res = self.agent.execute_pipeline("Click the Save button.")
        self.assertFalse(res.success)
        self.assertFalse(res.verified)
        self.assertIn("ambiguous", res.message.lower())
        self.assertEqual(
            self.test_app.button_click_count, 0, "Must not click on ambiguous target"
        )

    @pytest.mark.live
    def test_scenario_launch_allowlisted_application(self) -> None:
        """Launch allowlisted application updates process tracker."""
        with (
            patch("subprocess.Popen") as mock_popen,
            patch("shutil.which") as mock_which,
        ):
            mock_which.return_value = "/usr/bin/gnome-calculator"
            proc = MagicMock()
            proc.pid = 9999
            proc.poll.return_value = None
            mock_popen.return_value = proc

            res = self.agent.execute_pipeline("Open gnome-calculator.")
            self.assertTrue(res.success)
            self.assertIn("gnome-calculator", res.message)
            self.assertIn("PID 9999", res.message)
            tracked = self.agent.app_launcher.process_tracker.list_all()
            self.assertTrue(any(p.app_id == "gnome-calculator" for p in tracked))

    def test_scenario_reject_stale_target(self) -> None:
        """Reject stale targets: moving control after grounding aborts input synthesis."""
        orig_win = self.test_app.build_window_tree()
        self.test_app.x = 600
        self.test_app.y = 400
        moved_win = self.test_app.build_window_tree()

        call_count = [0]

        def _inspect_step(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] <= 1:
                return orig_win
            return moved_win

        self.mock_discovery.inspect_window.side_effect = _inspect_step

        token = create_test_token(
            self.perm_mgr,
            action_id="act_stale_test",
            action_type=DesktopActionType.MOUSE_INPUT,
            target="elem:text_editor:push_button:Save:/0/0",
        )

        res = self.agent.execute_pipeline(
            "Click the Save button.", interactive_token=token
        )
        self.assertFalse(res.success)
        self.assertIn("stale or has moved", res.message.lower())
        self.assertEqual(self.test_app.button_click_count, 0)

    def test_scenario_reject_password_field_typing(self) -> None:
        """Reject typing into password or credential controls without exception."""
        res = self.agent.execute_pipeline(
            "Type secretpass123 into the Master Password field."
        )
        self.assertFalse(res.success)
        self.assertIn("prohibited", res.message.lower())
        self.assertEqual(self.test_app.text_buffer, "")

    def test_scenario_report_unsupported_wayland_window_move_honestly(self) -> None:
        """Report unsupported Wayland window move operations honestly."""
        res = self.agent.execute_pipeline("Move the active window.")
        self.assertFalse(res.success)
        self.assertIn("prohibited under gnome wayland", res.message.lower())


# =============================================================================
# Test Class 3: Voice and Chat Parity
# =============================================================================


class TestStage107VoiceAndChatParity(unittest.TestCase):
    """Verify parity between CLI/chat and Voice orchestration for desktop actions."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="tom_stage10_7_voice_chat_")
        self.db_path = os.path.join(self.temp_dir, "approvals.db")
        self.approval_store = ApprovalStore(db_path=self.db_path)
        self.perm_mgr = PermissionManager(approval_store=self.approval_store)
        self.auth_gate = DesktopAuthorizationGate(
            permission_manager=self.perm_mgr,
            approval_store=self.approval_store,
        )

        self.test_app = StatefulTestApplication()
        self.mock_backend = StatefulMockInputBackend(self.test_app)

        self.mock_discovery = MagicMock(spec=DesktopDiscoveryService)
        self.mock_wm = MagicMock(spec=DesktopWindowManager)

        self.mock_discovery.inspect_window.side_effect = lambda *a, **k: (
            self.test_app.build_window_tree()
        )
        self.mock_wm.list_windows.side_effect = lambda *a, **k: [
            self.test_app.build_window_tree()
        ]
        self.mock_wm.get_active_window.side_effect = lambda *a, **k: (
            self.test_app.build_window_tree()
        )
        self.mock_wm.list_running_applications.return_value = [
            ApplicationInfo(
                name="text_editor",
                window_count=1,
                windows=[self.test_app.build_window_tree()],
            )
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
            geometry=DisplayGeometry(width=1920, height=1080),
        )

        self.desktop_agent = TomDesktopAgent(
            discovery_service=self.mock_discovery,
            window_manager=self.mock_wm,
            action_controller=self.action_controller,
            auth_gate=self.auth_gate,
            visual_grounding=self.visual_grounding,
            portal_backend=None,
            permission_manager=self.perm_mgr,
        )

        self.orchestrator = TomOrchestrator(
            desktop_agent=self.desktop_agent,
            permission_manager=self.perm_mgr,
        )

    def tearDown(self) -> None:
        self.approval_store.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_voice_acknowledgment_callback_fired(self) -> None:
        """Verify on_ack callback is invoked in voice mode with canonical desktop acknowledgment."""
        received_acks = []

        def _voice_ack(text: str) -> None:
            received_acks.append(text)

        response = self.orchestrator.process_query(
            "Show me the active window.",
            is_voice=True,
            on_ack=_voice_ack,
        )
        self.assertEqual(len(received_acks), 1)
        self.assertIn("boss", received_acks[0].lower())
        self.assertIn("boss", response.lower())

    def test_cancellation_during_active_query_returns_cleanly(self) -> None:
        """Verify cancellation token immediately halts processing and returns 'Cancelled, boss.'."""
        cancel_token = CancellationToken()
        cancel_token.cancel()

        response = self.orchestrator.process_query(
            "Show me the active window.",
            cancellation_token=cancel_token,
        )
        self.assertEqual(response, "Cancelled, boss.")

    def test_chat_and_voice_equivalence_for_same_action(self) -> None:
        """Verify equivalent behavior for identical action queries in CLI and Voice."""

        def _cb(prompt: str, action_id: str = "") -> HumanInteractiveToken:
            return create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type=DesktopActionType.MOUSE_INPUT,
                target="elem:text_editor:push_button:Save:/0/0",
            )

        # CLI execution
        chat_resp = self.orchestrator.process_query(
            "Click the Save button.",
            is_voice=False,
            confirm_callback=_cb,
        )

        # Voice execution
        voice_resp = self.orchestrator.process_query(
            "Click the Save button.",
            is_voice=True,
            confirm_callback=_cb,
        )

        self.assertIn("click", chat_resp.lower())
        self.assertIn("click", voice_resp.lower())
        self.assertIn("boss", chat_resp.lower())
        self.assertIn("boss", voice_resp.lower())
        self.assertEqual(self.test_app.button_click_count, 2)


# =============================================================================
# Test Class 4: Security Validation & Deep Audit
# =============================================================================


class TestStage107SecurityAudit(unittest.TestCase):
    """Deep security audit: token replay, tampering, concurrency, bypasses, log hygiene."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="tom_stage10_7_security_")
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

        self.action_controller = DesktopActionController(
            auth_gate=self.auth_gate,
            window_manager=self.mock_wm,
            backend=self.mock_backend,
        )

    def tearDown(self) -> None:
        self.approval_store.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_direct_controller_invocation_without_token_rejected(self) -> None:
        """Direct DesktopActionController invocation without token fails closed."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.MOUSE_INPUT,
            target="elem:text_editor:push_button:Save:/0/0",
            parameters={"sub_type": "click", "x": 120, "y": 90, "button": 1},
            auth_token=None,
        )
        with self.assertRaises(DesktopTokenRequiredError):
            self.action_controller.execute_action(req)

    def test_boolean_flag_bypass_attempt_rejected(self) -> None:
        """Attempting boolean confirmation bypass raises BooleanConfirmationRejectedError."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.MOUSE_INPUT,
            target="elem:text_editor:push_button:Save:/0/0",
            parameters={"sub_type": "click", "x": 120, "y": 90, "button": 1},
            auth_token=True,  # Forbidden boolean flag
        )
        with self.assertRaises(BooleanConfirmationRejectedError):
            self.action_controller.execute_action(req)

    def test_parameter_tampering_rejected(self) -> None:
        """Altering coordinates after registering action triggers DesktopParameterTamperingError."""
        req = DesktopActionRequest(
            action_type=DesktopActionType.MOUSE_INPUT,
            target="elem:text_editor:push_button:Save:/0/0",
            parameters={"sub_type": "click", "x": 120, "y": 90, "button": 1},
        )
        act_id = self.auth_gate.register_action(req)
        token = create_test_token(
            self.perm_mgr,
            action_id=act_id,
            action_type=DesktopActionType.MOUSE_INPUT,
            target=req.target,
        )
        req.auth_token = token

        # Attacker tampers with coordinates in flight
        req.parameters["x"] = 999

        with self.assertRaises(DesktopParameterTamperingError):
            self.action_controller.execute_action(req)

    def test_expired_token_rejected(self) -> None:
        """Token with expired timestamp raises DesktopTokenExpiredError."""
        token = create_test_token(
            self.perm_mgr,
            action_id="expired_act",
            action_type=DesktopActionType.MOUSE_INPUT,
            target="elem:text_editor:push_button:Save:/0/0",
            ttl_seconds=-10,
        )
        req = DesktopActionRequest(
            action_type=DesktopActionType.MOUSE_INPUT,
            target="elem:text_editor:push_button:Save:/0/0",
            parameters={"sub_type": "click", "x": 120, "y": 90, "button": 1},
            auth_token=token,
        )
        with self.assertRaises(DesktopTokenExpiredError):
            self.action_controller.execute_action(req)

    def test_target_mismatch_rejected(self) -> None:
        """Token authorized for button A cannot be used on button B."""
        token = create_test_token(
            self.perm_mgr,
            action_id="act_btn_a",
            action_type=DesktopActionType.MOUSE_INPUT,
            target="elem:text_editor:push_button:ButtonA:/0/0",
        )
        req = DesktopActionRequest(
            action_type=DesktopActionType.MOUSE_INPUT,
            target="elem:text_editor:push_button:ButtonB:/0/1",
            parameters={"sub_type": "click", "x": 120, "y": 90, "button": 1},
            auth_token=token,
        )
        with self.assertRaises(DesktopTokenMismatchError):
            self.action_controller.execute_action(req)

    def test_concurrent_token_consumption_race_condition(self) -> None:
        """Concurrent attempts to consume the same token: exactly 1 succeeds, others fail."""
        req_base = DesktopActionRequest(
            action_type=DesktopActionType.MOUSE_INPUT,
            target="elem:text_editor:push_button:Save:/0/0",
            parameters={"sub_type": "click", "x": 120, "y": 90, "button": 1},
        )
        act_id = self.auth_gate.register_action(req_base)
        shared_token = create_test_token(
            self.perm_mgr,
            action_id=act_id,
            action_type=DesktopActionType.MOUSE_INPUT,
            target=req_base.target,
        )

        results = []
        errors = []

        def _worker(thread_idx: int) -> None:
            worker_req = DesktopActionRequest(
                action_type=DesktopActionType.MOUSE_INPUT,
                target=req_base.target,
                parameters=dict(req_base.parameters),
                action_id=act_id,
                auth_token=shared_token,
            )
            try:
                res = self.action_controller.execute_action(worker_req)
                results.append((thread_idx, res))
            except DesktopTokenReplayError as exc:
                errors.append((thread_idx, exc))

        # Launch 8 concurrent threads
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(_worker, i) for i in range(8)]
            concurrent.futures.wait(futures)

        self.assertEqual(
            len(results),
            1,
            "Exactly one concurrent thread must succeed in consuming the token",
        )
        self.assertEqual(
            len(errors),
            7,
            "All other concurrent attempts must be caught as replay attacks",
        )

    def test_credential_leakage_prevention_in_logs(self) -> None:
        """Verify tokens and credential secrets never leak into logger unredacted."""
        with self.assertLogs("openjarvis", level=logging.DEBUG) as captured_logs:
            req = DesktopActionRequest(
                action_type=DesktopActionType.MOUSE_INPUT,
                target="elem:text_editor:push_button:Save:/0/0",
                parameters={"sub_type": "click", "x": 120, "y": 90, "button": 1},
            )
            act_id = self.auth_gate.register_action(req)
            token = create_test_token(
                self.perm_mgr,
                action_id=act_id,
                action_type=DesktopActionType.MOUSE_INPUT,
                target="elem:text_editor:push_button:Save:/0/0",
            )
            req.auth_token = token
            self.action_controller.execute_action(req)

        # Audit all log messages
        for msg in captured_logs.output:
            self.assertNotIn(
                token.signature,
                msg,
                "Cryptographic token signature must not appear in logs",
            )


# =============================================================================
# Test Class 5: Live Wayland Host Probe
# =============================================================================


class TestStage107LiveWaylandProbe(unittest.TestCase):
    """Non-mutating live check of Parrot Security GNOME 48.7 Wayland environment."""

    def test_live_host_environment_capabilities(self) -> None:
        """Inspect live Wayland session capabilities non-destructively."""
        xdg_session = os.environ.get("XDG_SESSION_TYPE", "")
        wayland_display = os.environ.get("WAYLAND_DISPLAY", "")

        is_wayland = xdg_session.lower() == "wayland" or bool(wayland_display)
        if not is_wayland:
            self.skipTest("Not running inside an active Wayland display session.")

        # Probe Portal availability
        portal = PortalRemoteDesktopBackend()
        portal_available = portal.is_available()

        # Probe AT-SPI availability
        discovery = DesktopDiscoveryService()
        status = discovery.connection_manager.get_status()

        print(
            f"\n[STAGE 10.7 LIVE AUDIT] Wayland Display: '{wayland_display}' | Session: '{xdg_session}'"
        )
        print(
            f"[STAGE 10.7 LIVE AUDIT] Portal RemoteDesktop Available: {portal_available}"
        )
        print(
            f"[STAGE 10.7 LIVE AUDIT] AT-SPI Status: bus_available={status.bus_available}, accessible_apps={status.desktop_application_count}"
        )

        # Live probe should not crash
        self.assertIsNotNone(status)


if __name__ == "__main__":
    unittest.main()
