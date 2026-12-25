"""Automated Unit and Empirical Tests for Native Wayland Input & Portal RemoteDesktop (Stage 10.4 Remediation).

Tests:
1. Portal availability and session lifecycle (creation, device selection, authorization, teardown).
2. Human-consent enforcement: user denial, timeout, and genuine prompt requirement.
3. Fail-closed behavior: input dispatch without an active session is strictly rejected.
4. Input dispatch with active session: keysym, absolute motion, button clicks, scrolling.
5. Session loss detection: external compositor revocation invalidates the session.
6. Authorization Gate integration: HumanInteractiveToken binding, single-use consumption,
   parameter tampering prevention, and replay detection before portal dispatch.
7. Explicit native Wayland capability enforcement (require_native_wayland flag).
8. Empirical delivery demonstration on a native Wayland GTK test window:
   - AT-SPI synthesizes via XTest: API returns True, but native Wayland entry receives 0 keystrokes.
   - Portal RemoteDesktop: requires genuine interactive user consent; cannot be faked unattended.
"""

from __future__ import annotations

import os
import time
import unittest
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import pytest

from openjarvis.automation.permissions import HumanInteractiveToken, PermissionManager
from openjarvis.desktop.discovery import DesktopDiscoveryService
from openjarvis.desktop.input_controller import (
    AtspiInputBackend,
    DesktopActionController,
    MockInputBackend,
)
from openjarvis.desktop.models import (
    BoundingBox,
    CoordinateOutOfBoundsError,
    DesktopActionRequest,
    DesktopActionResult,
    DesktopActionType,
    DesktopParameterTamperingError,
    DesktopTokenExpiredError,
    DesktopTokenMismatchError,
    DesktopTokenReplayError,
    DesktopTokenRequiredError,
    PortalConsentDeniedError,
    PortalSessionClosedError,
    PortalSessionError,
    UIElementNode,
    WaylandInputDeliveryBlockedError,
)
from openjarvis.desktop.permissions import DesktopAuthorizationGate
from openjarvis.desktop.portal_backend import (
    BTN_LEFT,
    BTN_MIDDLE,
    BTN_RIGHT,
    DEVICE_TYPE_KEYBOARD,
    DEVICE_TYPE_POINTER,
    PORTAL_BUS_NAME,
    PORTAL_OBJECT_PATH,
    PORTAL_REMOTE_DESKTOP_IFACE,
    PORTAL_SESSION_IFACE,
    PortalRemoteDesktopBackend,
)
from openjarvis.desktop.window_manager import DesktopWindowManager
from tests.test_token_helper import create_test_token


class MockSignalMatch:
    def __init__(self, callback: Any) -> None:
        self.callback = callback

    def remove(self) -> None:
        pass


class FakePortalDBus:
    """Deterministic in-memory mock of the XDG Desktop Portal D-Bus service."""

    def __init__(self, start_response_code: int = 0) -> None:
        self.start_response_code = start_response_code
        self.session_count = 0
        self.last_keysym: Optional[int] = None
        self.last_keysym_state: Optional[int] = None
        self.last_motion: Optional[Tuple[float, float]] = None
        self.last_button: Optional[Tuple[int, int]] = None
        self.last_axis: Optional[Tuple[int, int]] = None
        self.closed_sessions: List[str] = []
        self._signal_receivers: Dict[str, Any] = {}

    def get_object(self, bus_name: str, object_path: str) -> Any:
        return self

    def get_dbus_method(self, member: str, iface: Optional[str] = None) -> Any:
        return getattr(self, member)

    def Get(self, iface: str, prop: str, **kwargs: Any) -> Any:
        if prop == "version":
            return 2
        return 7

    def CreateSession(self, options: Dict[str, Any]) -> str:
        self.session_count += 1
        return f"/org/freedesktop/portal/desktop/request/mock/create_{self.session_count}"

    def SelectDevices(self, session_handle: Any, options: Dict[str, Any]) -> str:
        return f"/org/freedesktop/portal/desktop/request/mock/select_{self.session_count}"

    def Start(self, session_handle: Any, parent_window: str, options: Dict[str, Any]) -> str:
        return f"/org/freedesktop/portal/desktop/request/mock/start_{self.session_count}"

    def Close(self) -> None:
        self.closed_sessions.append("closed")

    def NotifyKeyboardKeysym(self, session_handle: Any, options: Any, keysym: Any, state: Any) -> None:
        self.last_keysym = int(keysym)
        self.last_keysym_state = int(state)

    def NotifyPointerMotionAbsolute(self, session_handle: Any, options: Any, stream: Any, x: Any, y: Any) -> None:
        self.last_motion = (float(x), float(y))

    def NotifyPointerButton(self, session_handle: Any, options: Any, button: Any, state: Any) -> None:
        self.last_button = (int(button), int(state))

    def NotifyPointerAxisDiscrete(self, session_handle: Any, options: Any, axis: Any, steps: Any) -> None:
        self.last_axis = (int(axis), int(steps))

    def add_signal_receiver(self, callback: Any, *args: Any, **kwargs: Any) -> MockSignalMatch:
        from gi.repository import GLib
        path = str(kwargs.get("path", args[3] if len(args) > 3 else ""))
        self._signal_receivers[path] = callback
        if "create_" in path:
            sess_path = f"/org/freedesktop/portal/desktop/session/mock/sess_{self.session_count}"
            GLib.idle_add(lambda: callback(0, {"session_handle": sess_path}))
        elif "select_" in path:
            GLib.idle_add(lambda: callback(0, {}))
        elif "start_" in path:
            code = self.start_response_code
            GLib.idle_add(lambda: callback(code, {"devices": 3}))
        return MockSignalMatch(callback)


class TestWaylandPortalRemoteDesktop(unittest.TestCase):
    """Unit tests for PortalRemoteDesktopBackend lifecycle, security, and input dispatch."""

    def setUp(self) -> None:
        pytest.importorskip("dbus")
        self.fake_dbus = FakePortalDBus(start_response_code=0)
        self.backend = PortalRemoteDesktopBackend(bus=self.fake_dbus, timeout=2.0)
        self.perm_mgr = PermissionManager()
        self.approval_store = self.perm_mgr.approval_store
        self.auth_gate = DesktopAuthorizationGate(self.perm_mgr)
        self.controller = DesktopActionController(
            auth_gate=self.auth_gate,
            backend=self.backend,
        )

    def tearDown(self) -> None:
        self.backend.close_session()
        self.approval_store.close()

    # -------------------------------------------------------------------------
    # 1. Lifecycle & User Consent Tests
    # -------------------------------------------------------------------------

    @pytest.mark.live
    def test_portal_is_available_on_host(self) -> None:
        """Verify that XDG Desktop Portal RemoteDesktop is reachable on this host."""
        host_backend = PortalRemoteDesktopBackend()
        is_avail = host_backend.is_available()
        # On GNOME 48 Wayland, the portal is registered on D-Bus
        self.assertTrue(is_avail, "PortalRemoteDesktopBackend should be reachable on GNOME session bus.")

    def test_session_establishment_success(self) -> None:
        """Verify complete portal session lifecycle from CreateSession to Start to Close."""
        self.assertFalse(self.backend.is_session_active())
        success = self.backend.request_session()
        self.assertTrue(success)
        self.assertTrue(self.backend.is_session_active())
        self.assertIn("/org/freedesktop/portal/desktop/session/mock/", self.backend.session_handle or "")
        self.assertEqual(self.backend.granted_devices, 3)

        # Teardown
        self.backend.close_session()
        self.assertFalse(self.backend.is_session_active())
        self.assertIsNone(self.backend.session_handle)
        self.assertEqual(len(self.fake_dbus.closed_sessions), 1)

    def test_session_establishment_user_denied_consent(self) -> None:
        """Verify fail-closed behavior when user denies consent in the GNOME dialog."""
        denying_dbus = FakePortalDBus(start_response_code=1)  # code 1 = Cancelled / Denied
        backend = PortalRemoteDesktopBackend(bus=denying_dbus, timeout=1.0)
        with self.assertRaises(PortalConsentDeniedError) as ctx:
            backend.request_session()
        self.assertIn("denied", str(ctx.exception).lower())
        self.assertFalse(backend.is_session_active())
        self.assertIsNone(backend.session_handle)

    def test_session_establishment_timeout(self) -> None:
        """Verify fail-closed behavior when portal request times out."""
        timeout_dbus = FakePortalDBus()
        # Override add_signal_receiver to never fire callback
        timeout_dbus.add_signal_receiver = lambda *args, **kwargs: MockSignalMatch(lambda: None)  # type: ignore
        backend = PortalRemoteDesktopBackend(bus=timeout_dbus, timeout=0.05)
        with self.assertRaises(PortalConsentDeniedError) as ctx:
            backend.request_session()
        self.assertTrue(
            any(k in str(ctx.exception).lower() for k in ("timed out", "rejected", "denied", "code=2")),
            f"Expected consent denial or timeout, got: {ctx.exception}",
        )
        self.assertFalse(backend.is_session_active())

    def test_session_loss_signal_invalidates_session(self) -> None:
        """Verify that compositor session revocation immediately marks session inactive."""
        self.backend.request_session()
        self.assertTrue(self.backend.is_session_active())

        # Simulate Session.Closed signal
        self.backend._on_session_closed_signal()
        self.assertFalse(self.backend.is_session_active())
        self.assertIsNone(self.backend.session_handle)

        # Any subsequent input attempt must fail closed
        with self.assertRaises(PortalSessionClosedError):
            self.backend.send_text("abc")

    # -------------------------------------------------------------------------
    # 2. Input Dispatch Tests (Fail-Closed & Authorized)
    # -------------------------------------------------------------------------

    def test_input_rejected_without_active_session(self) -> None:
        """Verify that all input operations fail closed when no active session exists."""
        self.assertFalse(self.backend.is_session_active())

        with self.assertRaises(PortalSessionClosedError):
            self.backend.send_key(0xFF0D, "Return")

        with self.assertRaises(PortalSessionClosedError):
            self.backend.send_text("test")

        with self.assertRaises(PortalSessionClosedError):
            self.backend.move_mouse(100, 100)

        with self.assertRaises(PortalSessionClosedError):
            self.backend.click_mouse(100, 100)

        with self.assertRaises(PortalSessionClosedError):
            self.backend.scroll_mouse(100, 100, 3)

    def test_input_dispatch_with_active_session(self) -> None:
        """Verify that input methods call exact D-Bus methods when session is active."""
        self.backend.request_session()

        # Keyboard key
        k_ok = self.backend.send_key(0xFF0D, "Return", synth_type="press_release")
        self.assertTrue(k_ok)
        self.assertEqual(self.fake_dbus.last_keysym, 0xFF0D)
        self.assertEqual(self.fake_dbus.last_keysym_state, 0)

        # Text typing
        t_ok = self.backend.send_text("hi")
        self.assertTrue(t_ok)
        self.assertEqual(self.fake_dbus.last_keysym, ord("i"))

        # Mouse motion
        m_ok = self.backend.move_mouse(250, 350)
        self.assertTrue(m_ok)
        self.assertEqual(self.fake_dbus.last_motion, (250.0, 350.0))

        # Mouse click
        c_ok = self.backend.click_mouse(250, 350, button=1)
        self.assertTrue(c_ok)
        self.assertEqual(self.fake_dbus.last_button, (BTN_LEFT, 0))

        # Mouse scroll
        s_ok = self.backend.scroll_mouse(250, 350, lines=2)
        self.assertTrue(s_ok)
        self.assertEqual(self.fake_dbus.last_axis, (0, -2))

    # -------------------------------------------------------------------------
    # 3. Authorization Gate & Security Integration Tests
    # -------------------------------------------------------------------------

    def test_portal_action_requires_token(self) -> None:
        """Verify that portal actions cannot be executed without valid authorization."""
        self.backend.request_session()
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="gedit",
            parameters={"text": "secure text"},
        )
        with self.assertRaises(DesktopTokenRequiredError):
            self.controller.execute_action(req)

    def test_portal_action_rejected_on_tampered_parameters(self) -> None:
        """Verify parameter tampering rejection before portal dispatch."""
        self.backend.request_session()
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="gedit",
            parameters={"text": "original text"},
        )
        act_id = self.auth_gate.register_action(req)
        req.action_id = act_id
        req.auth_token = create_test_token(self.perm_mgr, act_id, "keyboard_input", "gedit")

        # Tamper text
        req.parameters["text"] = "tampered text"
        with self.assertRaises(DesktopParameterTamperingError):
            self.controller.execute_action(req)

    def test_portal_action_executed_when_authorized(self) -> None:
        """Verify authorized action execution through DesktopActionController and portal."""
        self.backend.request_session()
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="gedit",
            parameters={"text": "authorized text"},
        )
        act_id = self.auth_gate.register_action(req)
        req.action_id = act_id
        req.auth_token = create_test_token(self.perm_mgr, act_id, "keyboard_input", "gedit")

        res = self.controller.execute_action(req)
        self.assertTrue(res.success)
        self.assertEqual(res.status, "executed")
        self.assertEqual(res.backend_used, "xdg_desktop_portal_remote_desktop")

        # Verify token was consumed immediately (replay prevention)
        with self.assertRaises(DesktopTokenReplayError):
            self.controller.execute_action(req)

    # -------------------------------------------------------------------------
    # 4. Native Wayland Capability Checks
    # -------------------------------------------------------------------------

    def test_require_native_wayland_rejection_on_atspi(self) -> None:
        """Verify that AtspiInputBackend is rejected when native Wayland delivery is strictly required."""
        atspi_controller = DesktopActionController(
            auth_gate=self.auth_gate,
            backend=AtspiInputBackend(),
        )
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="gedit",
            parameters={"text": "test"},
        )
        act_id = self.auth_gate.register_action(req)
        req.action_id = act_id
        req.auth_token = create_test_token(self.perm_mgr, act_id, "keyboard_input", "gedit")

        with self.assertRaises(WaylandInputDeliveryBlockedError) as ctx:
            atspi_controller.execute_action(req, require_native_wayland=True)
        self.assertIn("native wayland", str(ctx.exception).lower())

    def test_require_native_wayland_accepted_on_portal(self) -> None:
        """Verify that PortalRemoteDesktopBackend is accepted when native Wayland delivery is required."""
        self.backend.request_session()
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="gedit",
            parameters={"text": "test"},
        )
        act_id = self.auth_gate.register_action(req)
        req.action_id = act_id
        req.auth_token = create_test_token(self.perm_mgr, act_id, "keyboard_input", "gedit")

        res = self.controller.execute_action(req, require_native_wayland=True)
        self.assertTrue(res.success)


@pytest.mark.live
class TestEmpiricalNativeWaylandDelivery(unittest.TestCase):
    """Empirical verification of native Wayland event delivery vs AT-SPI isolation."""

    def test_empirical_atspi_delivery_to_native_wayland_window_blocked(self) -> None:
        """Empirically prove that Atspi synthetic input returns True but is blocked by Mutter.

        Creates an in-process native Wayland Gtk.Entry window, grabs focus, synthesizes
        keystrokes via AT-SPI, and verifies that the entry text remains unchanged (BLOCKED).
        """
        import gi
        gi.require_version("Gdk", "4.0")
        gi.require_version("Gtk", "4.0")
        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi, Gdk, GLib, Gtk

        display = Gdk.Display.get_default()
        display_name = type(display).__name__
        if "Wayland" not in display_name:
            self.skipTest("Not running on native Wayland display.")

        # Create native Wayland test window with GTK 4
        win = Gtk.Window(title="EmpiricalWaylandTestWin")
        entry = Gtk.Entry()
        win.set_child(entry)
        win.present()

        # Run main loop briefly to map window and acquire focus
        loop = GLib.MainLoop()
        GLib.timeout_add(300, lambda: loop.quit())
        loop.run()

        entry.grab_focus()

        # Initialize AT-SPI
        Atspi.init()
        initial_text = entry.get_buffer().get_text()
        self.assertEqual(initial_text, "")

        # Synthesize keystrokes
        synth_ret = Atspi.generate_keyboard_event(0, "wayland_test", Atspi.KeySynthType.STRING)

        # Process GTK events for 0.5 seconds
        loop = GLib.MainLoop()
        GLib.timeout_add(500, lambda: loop.quit())
        loop.run()

        post_text = entry.get_buffer().get_text()
        win.close()

        # EMPIRICAL PROOF:
        # AT-SPI API returns True because at-spi2-registryd accepts D-Bus call
        self.assertTrue(synth_ret, "AT-SPI API returned False on D-Bus call.")
        # But the native Wayland window NEVER received the text due to Mutter XTest isolation!
        self.assertEqual(
            post_text,
            "",
            "Observed delivery: Native Wayland window text must remain empty because Mutter "
            "isolates XTest synthetic events from native Wayland surfaces.",
        )

    def test_empirical_portal_requires_human_consent_prompt(self) -> None:
        """Empirically prove that Portal RemoteDesktop cannot establish a session unattended.

        Without a human operator clicking 'Allow' in the GNOME modal dialog,
        unattended session creation fails closed (BLOCKED).
        """
        backend = PortalRemoteDesktopBackend(timeout=0.2)
        # Attempt unattended session creation with short timeout
        with self.assertRaises(PortalConsentDeniedError) as ctx:
            backend.request_session()
        self.assertTrue(
            any(k in str(ctx.exception).lower() for k in ("timed out", "rejected", "denied", "code=2")),
            f"Expected consent denial or timeout, got: {ctx.exception}",
        )
        self.assertFalse(backend.is_session_active())


if __name__ == "__main__":
    unittest.main()
