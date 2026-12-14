"""Comprehensive Integration Tests for Stage 10.6: Desktop Agent & Orchestrator Integration.

Covers:
1. Desktop intent routing and ambiguous query clarification.
2. Observational requests (active window, open window list, control finding).
3. Target resolution, fail-closed ambiguity handling, and stale target rejection.
4. Authorization gate enforcement, single-use token binding, and replay prevention.
5. Password field protection and sensitive control safety.
6. Execution result verification (verified state change vs honest inconclusive reporting).
7. Native Wayland PortalRemoteDesktopBackend integration and session-loss handling.
8. Wayland unsupported window manipulation honest error reporting.
9. End-to-end TomOrchestrator voice/chat desktop integration and persona compliance.
10. Live host Wayland observational probe.
"""

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from openjarvis.automation.permissions import (
    ActionType,
    HumanInteractiveToken,
    PermissionManager,
)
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
    DesktopTokenReplayError,
    GroundedTarget,
    GroundingResult,
    StaleTargetError,
    UIElementNode,
    WaylandUnsupportedOperationError,
    WindowInfo,
)
from openjarvis.desktop.permissions import DesktopAuthorizationGate
from openjarvis.desktop.portal_backend import (
    PortalRemoteDesktopBackend,
    PortalSessionClosedError,
    PortalSessionNotActiveError,
)
from openjarvis.desktop.visual_grounding import DesktopVisualGroundingService, DisplayGeometry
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


class TestDesktopIntentRouting(unittest.TestCase):
    """Test IntentRouter classification for desktop queries and ambiguous phrases."""

    def setUp(self) -> None:
        self.router = IntentRouter()

    def test_desktop_action_routing(self) -> None:
        """Verify standard desktop actions route to SPECIALIST_DESKTOP."""
        desktop_queries = [
            "Open Firefox.",
            "Show me the active window.",
            "Find the Save button.",
            "Click the search field.",
            "Type this text into the selected field.",
            "Switch to the browser window.",
            "Close this application.",
            "Launch terminal",
            "Start gedit",
            "What windows are open?",
            "List open windows",
        ]
        for q in desktop_queries:
            intent, detail = self.router.classify(q)
            self.assertEqual(
                intent,
                IntentType.SPECIALIST_DESKTOP,
                f"Query '{q}' should route to SPECIALIST_DESKTOP, got {intent}",
            )

    def test_ambiguous_desktop_queries_trigger_clarification(self) -> None:
        """Verify vague desktop phrasing triggers AMBIGUOUS with specific clarification."""
        ambiguous_queries = [
            ("Click it", "Which button or control would you like me to click, boss?"),
            ("Click that", "Which button or control would you like me to click, boss?"),
            ("Click on the screen", "Which button or control would you like me to click, boss?"),
            ("Type something", "What text would you like me to type, and into which field, boss?"),
            ("Type text", "What text would you like me to type, and into which field, boss?"),
            ("Switch window", "Which window or application would you like me to switch to, boss?"),
            ("Close the window", "Which application or window would you like me to close, boss?"),
            ("Open it", "Which application would you like me to open, boss?"),
        ]
        for q, expected_clarification in ambiguous_queries:
            intent, clarification = self.router.classify(q)
            self.assertEqual(intent, IntentType.AMBIGUOUS, f"Query '{q}' must be AMBIGUOUS")
            self.assertIn("boss", clarification.lower())
            self.assertEqual(clarification, expected_clarification)

    def test_non_desktop_routing_precedence_preserved(self) -> None:
        """Verify vision, fast-path, coding, and system queries preserve precedence."""
        self.assertEqual(self.router.classify("what is the time")[0], IntentType.FAST_PATH)
        self.assertEqual(self.router.classify("what's on my screen")[0], IntentType.SPECIALIST_VISION)
        self.assertEqual(self.router.classify("analyze this python script")[0], IntentType.SPECIALIST_CODING)
        self.assertEqual(self.router.classify("write a patch for the IndexError in parser.py")[0], IntentType.SPECIALIST_CODING)
        self.assertEqual(self.router.classify("triage memory")[0], IntentType.SPECIALIST_SYSTEM)
        self.assertEqual(self.router.classify("research quantum computing")[0], IntentType.SPECIALIST_RESEARCH)


class TestDesktopAgentCorePipeline(unittest.TestCase):
    """Test 11-step safe execution pipeline in TomDesktopAgent."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="tom_desktop_agent_test_")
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
            allowed_executables={"firefox", "gedit", "bash", "gnome-terminal"},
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
            permission_manager=self.perm_mgr,
        )

    def tearDown(self) -> None:
        self.approval_store.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # Observation Requests
    # -------------------------------------------------------------------------

    def test_observe_active_window(self) -> None:
        """Verify 'Show me the active window.' returns current window name and app."""
        res = self.agent.execute_pipeline("Show me the active window.")
        self.assertTrue(res.success)
        self.assertTrue(res.verified)
        self.assertIn("Editor - Document1", res.message)
        self.assertIn("text_editor", res.message)
        self.assertIn("boss", res.message.lower())

    def test_observe_list_windows(self) -> None:
        """Verify 'List open windows.' returns all running windows."""
        res = self.agent.execute_pipeline("List open windows.")
        self.assertTrue(res.success)
        self.assertTrue(res.verified)
        self.assertIn("Editor - Document1", res.message)
        self.assertIn("1 open window", res.message)

    def test_observe_find_save_button(self) -> None:
        """Verify 'Find the Save button.' resolves and reports coordinates."""
        res = self.agent.execute_pipeline("Find the Save button.")
        self.assertTrue(res.success)
        self.assertTrue(res.verified)
        self.assertIn("Save", res.message)
        self.assertIn("push_button", res.message)
        self.assertIn("coordinates", res.message)

    def test_observe_find_nonexistent_control_fails_cleanly(self) -> None:
        """Verify finding a missing control reports failure without crashing."""
        res = self.agent.execute_pipeline("Find the NonexistentWidget button.")
        self.assertFalse(res.success)
        self.assertFalse(res.verified)
        self.assertIn("couldn't find", res.message.lower())

    # -------------------------------------------------------------------------
    # Target Resolution, Ambiguity, and Staleness
    # -------------------------------------------------------------------------

    def test_ambiguous_target_rejection(self) -> None:
        """Verify duplicate targets trigger fail-closed rejection without guessing."""
        ambig_win = MockWindowTree.create_mock_window(duplicate_buttons=True)
        self.mock_discovery.inspect_window.return_value = ambig_win
        self.mock_wm.list_windows.return_value = [ambig_win]
        self.mock_wm.get_active_window.return_value = ambig_win

        res = self.agent.execute_pipeline("Click the Cancel button.")
        self.assertFalse(res.success)
        self.assertFalse(res.verified)
        self.assertIn("ambiguous", res.message.lower())
        self.assertIn("Cancel", res.message)

    def test_stale_target_rejection_when_control_moved(self) -> None:
        """Verify StaleTargetError is raised and click is aborted when control moved."""
        # Initial target has Save at (120, 90)
        # We simulate the window moving before interaction occurs
        orig_win = self.mock_window
        moved_win = MockWindowTree.create_mock_window(win_x=400, win_y=300)

        # On freshness check inspect_window returns moved window
        call_count = [0]

        def _inspect_side_effect(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] <= 1:
                return orig_win
            return moved_win

        self.mock_discovery.inspect_window.side_effect = _inspect_side_effect

        # Create token
        token = create_test_token(
            self.perm_mgr,
            action_id="stale_act_1",
            action_type=DesktopActionType.MOUSE_INPUT,
            target="elem:text_editor:push_button:Save:/0/0",
        )

        res = self.agent.execute_pipeline(
            "Click the Save button.",
            interactive_token=token,
        )
        self.assertFalse(res.success)
        self.assertFalse(res.verified)
        self.assertIn("stale or has moved", res.message.lower())
        self.assertEqual(len(self.mock_backend.mouse_clicks), 0, "No mouse events emitted on stale target")

    def test_password_field_typing_strictly_prohibited(self) -> None:
        """Verify typing into password control is rejected without authorization."""
        res = self.agent.execute_pipeline("Type secret123 into the Password field.")
        self.assertFalse(res.success)
        self.assertFalse(res.verified)
        self.assertIn("prohibited", res.message.lower())
        self.assertEqual(len(self.mock_backend.text_events), 0)

    # -------------------------------------------------------------------------
    # Authorization & Security Gate Enforcement
    # -------------------------------------------------------------------------

    def test_click_requires_authorization(self) -> None:
        """Verify click action strictly fails closed without token or callback."""
        res = self.agent.execute_pipeline("Click the Save button.")
        self.assertFalse(res.success)
        self.assertFalse(res.verified)
        self.assertIn("requires your explicit authorization", res.message)
        self.assertEqual(len(self.mock_backend.mouse_clicks), 0)

    def test_boolean_confirmation_rejected(self) -> None:
        """Verify boolean confirmation flags (confirm=True) are strictly rejected."""
        def _bad_callback(prompt: str, action_id: str = "") -> bool:
            return True  # Prohibited bare boolean

        with self.assertRaises(BooleanConfirmationRejectedError):
            self.agent.execute_pipeline(
                "Click the Save button.",
                confirm_callback=_bad_callback,
            )

    def test_token_replay_rejected(self) -> None:
        """Verify consumed token cannot be replayed for a second action."""
        issued_tokens: list[HumanInteractiveToken] = []

        def _cb(prompt: str, action_id: str = "") -> HumanInteractiveToken:
            t = create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type=DesktopActionType.MOUSE_INPUT,
                target="elem:text_editor:push_button:Save:/0/0",
            )
            issued_tokens.append(t)
            return t

        # First execution succeeds
        res1 = self.agent.execute_pipeline(
            "Click the Save button.",
            confirm_callback=_cb,
        )
        self.assertTrue(res1.success)
        self.assertEqual(len(issued_tokens), 1)
        consumed_token = issued_tokens[0]

        # Replaying the exact same consumed token must fail
        res2 = self.agent.execute_pipeline(
            "Click the Save button.",
            interactive_token=consumed_token,
        )
        self.assertFalse(res2.success)
        self.assertIn("rejected", res2.message.lower())

    def test_close_application_destructive_requires_confirmation(self) -> None:
        """Verify closing application is marked destructive and requires confirmation."""
        # Unconfirmed attempt fails closed
        res_unconfirmed = self.agent.execute_pipeline("Close this application.")
        self.assertFalse(res_unconfirmed.success)
        self.assertIn("requires your explicit authorization", res_unconfirmed.message)

    # -------------------------------------------------------------------------
    # Execution & Verification
    # -------------------------------------------------------------------------

    def test_click_mouse_authorized_execution(self) -> None:
        """Verify authorized click executes via backend."""
        def _cb(prompt: str, action_id: str = "") -> HumanInteractiveToken:
            return create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type=DesktopActionType.MOUSE_INPUT,
                target="elem:text_editor:push_button:Save:/0/0",
            )

        res = self.agent.execute_pipeline(
            "Click the Save button.",
            confirm_callback=_cb,
        )
        self.assertTrue(res.success)
        self.assertIn("Save", res.message)
        self.assertIn("boss", res.message.lower())

    def test_type_text_authorized_execution(self) -> None:
        """Verify authorized typing enters text into Search field."""
        def _cb(prompt: str, action_id: str = "") -> HumanInteractiveToken:
            return create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type=DesktopActionType.KEYBOARD_INPUT,
                target="elem:text_editor:entry:Search:/0/1",
            )

        res = self.agent.execute_pipeline(
            "Type 'openjarvis' into the Search field.",
            confirm_callback=_cb,
        )
        self.assertTrue(res.success)
        self.assertIn("openjarvis", res.message)
        self.assertIn("Search", res.message)

    def test_app_launch_authorized_execution(self) -> None:
        """Verify launching allowlisted application updates process tracker."""
        with patch("subprocess.Popen") as mock_popen, patch("shutil.which") as mock_which:
            mock_which.return_value = "/usr/bin/firefox"
            proc = MagicMock()
            proc.pid = 9999
            proc.poll.return_value = None
            mock_popen.return_value = proc

            res = self.agent.execute_pipeline("Open Firefox.")
            self.assertTrue(res.success)
            self.assertTrue(res.verified)
            self.assertIn("PID 9999", res.message)
            self.assertIn("firefox", res.message.lower())

    def test_unsupported_wayland_window_move_honestly_reported(self) -> None:
        """Verify window movement returns Wayland restriction error honestly."""
        res = self.agent.execute_pipeline("Move the active window.")
        self.assertFalse(res.success)
        self.assertFalse(res.verified)
        self.assertIn("prohibited under gnome wayland", res.message.lower())


class TestDesktopAgentPortalIntegration(unittest.TestCase):
    """Test PortalRemoteDesktopBackend integration and session-loss handling."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="tom_portal_test_")
        self.db_path = os.path.join(self.temp_dir, "approvals.db")
        self.approval_store = ApprovalStore(db_path=self.db_path)
        self.perm_mgr = PermissionManager(approval_store=self.approval_store)
        self.auth_gate = DesktopAuthorizationGate(
            permission_manager=self.perm_mgr,
            approval_store=self.approval_store,
        )

        self.mock_portal = MagicMock(spec=PortalRemoteDesktopBackend)
        self.mock_portal.supports_native_wayland.return_value = True
        self.mock_portal.backend_name.return_value = "portal_remote_desktop"

        self.mock_discovery = MagicMock(spec=DesktopDiscoveryService)
        self.mock_wm = MagicMock(spec=DesktopWindowManager)

        self.mock_window = MockWindowTree.create_mock_window()
        self.mock_discovery.inspect_window.return_value = self.mock_window
        self.mock_wm.list_windows.return_value = [self.mock_window]
        self.mock_wm.get_active_window.return_value = self.mock_window

        self.action_controller = DesktopActionController(
            auth_gate=self.auth_gate,
            window_manager=self.mock_wm,
            backend=self.mock_portal,
        )

        self.visual_grounding = DesktopVisualGroundingService(
            discovery_service=self.mock_discovery,
            window_manager=self.mock_wm,
            permission_manager=self.perm_mgr,
            geometry=DisplayGeometry(width=1366, height=768),
        )

        self.agent = TomDesktopAgent(
            discovery_service=self.mock_discovery,
            window_manager=self.mock_wm,
            action_controller=self.action_controller,
            auth_gate=self.auth_gate,
            visual_grounding=self.visual_grounding,
            portal_backend=self.mock_portal,
            permission_manager=self.perm_mgr,
        )

    def tearDown(self) -> None:
        self.approval_store.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_portal_input_success_when_session_active(self) -> None:
        """Verify portal input executes when portal session is active."""
        self.mock_portal.is_session_active.return_value = True
        self.mock_portal.is_available.return_value = True
        self.mock_portal.click_mouse.return_value = True

        def _cb(prompt: str, action_id: str = "") -> HumanInteractiveToken:
            return create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type=DesktopActionType.MOUSE_INPUT,
                target="elem:text_editor:push_button:Save:/0/0",
            )

        res = self.agent.execute_pipeline(
            "Click the Save button.",
            confirm_callback=_cb,
        )
        self.assertTrue(res.success)
        self.mock_portal.click_mouse.assert_called_once()

    def test_portal_session_loss_fails_closed(self) -> None:
        """Verify portal input strictly fails closed when portal session was closed."""
        self.mock_portal.is_session_active.return_value = False
        self.mock_portal.is_available.return_value = False
        self.mock_portal.click_mouse.side_effect = PortalSessionNotActiveError(
            "Portal session was revoked or lost."
        )

        def _cb(prompt: str, action_id: str = "") -> HumanInteractiveToken:
            return create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type=DesktopActionType.MOUSE_INPUT,
                target="elem:text_editor:push_button:Save:/0/0",
            )

        res = self.agent.execute_pipeline(
            "Click the Save button.",
            confirm_callback=_cb,
        )
        self.assertFalse(res.success)
        self.assertIn("native wayland input delivery failed", res.message.lower())


class TestOrchestratorDesktopIntegration(unittest.TestCase):
    """Test TomOrchestrator integration with TomDesktopAgent."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="tom_orch_desktop_test_")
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

        self.visual_grounding = DesktopVisualGroundingService(
            discovery_service=self.mock_discovery,
            window_manager=self.mock_wm,
            permission_manager=self.perm_mgr,
            geometry=DisplayGeometry(width=1366, height=768),
        )

        self.desktop_agent = TomDesktopAgent(
            discovery_service=self.mock_discovery,
            window_manager=self.mock_wm,
            action_controller=self.action_controller,
            auth_gate=self.auth_gate,
            visual_grounding=self.visual_grounding,
            permission_manager=self.perm_mgr,
        )

        self.orchestrator = TomOrchestrator(
            desktop_agent=self.desktop_agent,
            permission_manager=self.perm_mgr,
        )

    def tearDown(self) -> None:
        self.approval_store.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_desktop_agent_registration_in_status(self) -> None:
        """Verify desktop agent is included in get_agents_status."""
        statuses = self.orchestrator.get_agents_status()
        desktop_meta = next((s for s in statuses if s["name"] == "desktop"), None)
        self.assertIsNotNone(desktop_meta)
        self.assertIn("Desktop Automation", desktop_meta["role"])
        self.assertIn("target_ground", desktop_meta["tools"])

    def test_orchestrator_observe_active_window_routing(self) -> None:
        """Verify 'Show me the active window.' processes cleanly through orchestrator."""
        resp = self.orchestrator.process_query("Show me the active window.")
        self.assertIn("Editor - Document1", resp)
        self.assertIn("boss", resp.lower())

    def test_orchestrator_cancellation_honored(self) -> None:
        """Verify cancellation token immediately halts desktop processing."""
        token = CancellationToken()
        token.cancel()

        resp = self.orchestrator.process_query(
            "Show me the active window.",
            cancellation_token=token,
        )
        self.assertEqual(resp, "Cancelled, boss.")

    def test_orchestrator_acknowledgment_callback(self) -> None:
        """Verify verbal acknowledgment is emitted for voice mode."""
        acks = []
        resp = self.orchestrator.process_query(
            "Show me the active window.",
            on_ack=lambda text: acks.append(text),
        )
        self.assertGreater(len(acks), 0)
        self.assertIn("desktop request", acks[0].lower())
        self.assertIn("Editor - Document1", resp)


@pytest.mark.live
class TestLiveWaylandDesktopProbe(unittest.TestCase):
    """Empirical probe of live host GNOME Wayland desktop environment."""

    def test_live_desktop_environment_probe(self) -> None:
        """Probe real running desktop applications and active window without state mutations."""
        wm = DesktopWindowManager()
        apps = wm.list_running_applications()
        active = wm.get_active_window()
        windows = wm.list_windows()

        self.assertIsInstance(apps, list)
        self.assertIsInstance(windows, list)
        print(f"\n[LIVE PROBE] Discovered {len(apps)} running applications, {len(windows)} open windows.")
        if active:
            print(f"[LIVE PROBE] Currently active window: '{active.window_name}' ({active.app_name})")


if __name__ == "__main__":
    unittest.main()
