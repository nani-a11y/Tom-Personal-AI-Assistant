"""Comprehensive tests for AT-SPI2 Accessibility Connection Manager (Substage 10.1.2).

Verifies:
1. Live desktop connection & application enumeration on GNOME Wayland.
2. Independent detection of bus availability vs toolkit accessibility.
3. Missing accessibility bus error handling.
4. Atspi.init() failure handling.
5. Missing desktop root object handling.
6. Disconnection state and get_desktop_root() protection.
7. Connection health verification and broken connection detection.
8. Bounded reconnection and retry exhaustion protection.
9. Clean shutdown and context manager lifecycle.
10. Thread safety under concurrent access.
"""

from __future__ import annotations

import concurrent.futures
from datetime import datetime
import os
from pathlib import Path
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import pytest

from openjarvis.desktop.connection import (
    DEFAULT_MAX_RECONNECT_ATTEMPTS,
    DEFAULT_RECONNECT_BACKOFF_SEC,
    AtspiConnectionManager,
)
from openjarvis.desktop.models import (
    AccessibilityBusUnavailableError,
    AccessibilityStatus,
    AtspiConnectionError,
    AtspiConnectionTimeoutError,
    AtspiDisconnectedError,
    AtspiInitializationError,
    ConnectionState,
    DesktopError,
    DesktopRootUnavailableError,
)


@pytest.mark.live
class TestAtspiConnectionManagerLive(unittest.TestCase):
    """Live environment tests against real host AT-SPI2 accessibility bus."""

    def test_live_desktop_connection_and_status(self) -> None:
        """Verify successful connection and accurate status against active GNOME Wayland session."""
        mgr = AtspiConnectionManager(auto_connect=False)
        self.assertEqual(mgr.state, ConnectionState.DISCONNECTED)
        self.assertFalse(mgr.is_connected())

        try:
            status = mgr.connect()
            self.assertEqual(mgr.state, ConnectionState.CONNECTED)
            self.assertTrue(mgr.is_connected())
            self.assertTrue(status.bus_available)
            self.assertIsNotNone(status.bus_address)
            self.assertGreaterEqual(status.desktop_application_count, 1)

            # On this machine, toolkit accessibility is empirically false
            self.assertFalse(status.toolkit_accessibility_enabled)
            self.assertFalse(status.deep_widget_inspection_supported)
            self.assertIsNotNone(status.warning_message)
            self.assertIn("Toolkit accessibility is disabled", status.warning_message)

            # Desktop root accessible
            root = mgr.get_desktop_root()
            self.assertIsNotNone(root)
            self.assertEqual(root.get_role_name(), "desktop frame")
            self.assertGreaterEqual(root.get_child_count(), 1)
            first_child = root.get_child_at_index(0)
            self.assertIsNotNone(first_child)
            self.assertEqual(first_child.get_role_name(), "application")

            # Health check
            self.assertTrue(mgr.check_connection_health())

            # Status to_dict
            st_dict = status.to_dict()
            self.assertTrue(st_dict["bus_available"])
            self.assertEqual(st_dict["connection_state"], "connected")
        finally:
            mgr.disconnect()
            self.assertEqual(mgr.state, ConnectionState.DISCONNECTED)
            self.assertFalse(mgr.is_connected())

    def test_context_manager_clean_lifecycle(self) -> None:
        """Verify context manager automatically connects and cleans up on exit."""
        with AtspiConnectionManager() as mgr:
            self.assertTrue(mgr.is_connected())
            self.assertEqual(mgr.state, ConnectionState.CONNECTED)
            root = mgr.get_desktop_root()
            self.assertIsNotNone(root)

        # After exiting with block, manager should be shut down
        self.assertEqual(mgr.state, ConnectionState.CLOSED)
        self.assertFalse(mgr.is_connected())
        with self.assertRaises(AtspiDisconnectedError):
            mgr.get_desktop_root()


class TestAtspiConnectionManagerIsolated(unittest.TestCase):
    """Isolated unit tests for failure modes, bounded retries, and edge cases using mocks."""

    def setUp(self) -> None:
        self.mgr = AtspiConnectionManager(
            max_reconnect_attempts=3,
            reconnect_backoff_sec=0.01,
            auto_connect=False,
        )

    def tearDown(self) -> None:
        self.mgr.shutdown()

    def test_status_disconnected_factory(self) -> None:
        """Verify AccessibilityStatus.disconnected creates safe default values."""
        st = AccessibilityStatus.disconnected(warning="Test custom warning")
        self.assertFalse(st.bus_available)
        self.assertIsNone(st.bus_address)
        self.assertFalse(st.toolkit_accessibility_enabled)
        self.assertFalse(st.deep_widget_inspection_supported)
        self.assertEqual(st.desktop_application_count, 0)
        self.assertEqual(st.warning_message, "Test custom warning")
        self.assertEqual(st.connection_state, ConnectionState.DISCONNECTED)

    def test_missing_accessibility_bus_raises_error(self) -> None:
        """Verify AccessibilityBusUnavailableError when bus socket and address are absent."""
        with patch.object(self.mgr, "_check_bus_available", return_value=(False, None)):
            with self.assertRaises(AccessibilityBusUnavailableError) as ctx:
                self.mgr.connect()
            self.assertIn("Accessibility bus is unavailable", str(ctx.exception))
            self.assertEqual(self.mgr.state, ConnectionState.FAILED)
            self.assertFalse(self.mgr.is_connected())

    def test_atspi_init_failure_code(self) -> None:
        """Verify AtspiInitializationError when Atspi.init() returns non-zero failure code."""
        mock_atspi = MagicMock()
        mock_atspi.is_initialized.return_value = False
        mock_atspi.init.return_value = -1  # Failure code
        with patch.object(self.mgr, "_check_bus_available", return_value=(True, "unix:path=/mock")):
            with patch.object(self.mgr, "_import_atspi", return_value=mock_atspi):
                with self.assertRaises(AtspiInitializationError) as ctx:
                    self.mgr.connect()
                self.assertIn("failed with exit code -1", str(ctx.exception))
                self.assertEqual(self.mgr.state, ConnectionState.FAILED)

    def test_atspi_init_exception_handling(self) -> None:
        """Verify AtspiInitializationError when Atspi.init() raises an unexpected exception."""
        mock_atspi = MagicMock()
        mock_atspi.is_initialized.return_value = False
        mock_atspi.init.side_effect = RuntimeError("D-Bus initialization crash")
        with patch.object(self.mgr, "_check_bus_available", return_value=(True, "unix:path=/mock")):
            with patch.object(self.mgr, "_import_atspi", return_value=mock_atspi):
                with self.assertRaises(AtspiInitializationError) as ctx:
                    self.mgr.connect()
                self.assertIn("Exception during Atspi.init()", str(ctx.exception))

    def test_desktop_root_none_raises_error(self) -> None:
        """Verify DesktopRootUnavailableError when Atspi.get_desktop(0) returns None."""
        mock_atspi = MagicMock()
        mock_atspi.init.return_value = 0
        mock_atspi.get_desktop.return_value = None  # None desktop root
        with patch.object(self.mgr, "_check_bus_available", return_value=(True, "unix:path=/mock")):
            with patch.object(self.mgr, "_import_atspi", return_value=mock_atspi):
                with self.assertRaises(DesktopRootUnavailableError) as ctx:
                    self.mgr.connect()
                self.assertIn("returned None", str(ctx.exception))
                self.assertEqual(self.mgr.state, ConnectionState.FAILED)

    def test_desktop_root_exception_raises_error(self) -> None:
        """Verify DesktopRootUnavailableError when Atspi.get_desktop(0) raises an exception."""
        mock_atspi = MagicMock()
        mock_atspi.init.return_value = 0
        mock_atspi.get_desktop.side_effect = OSError("Accessibility bridge communication failed")
        with patch.object(self.mgr, "_check_bus_available", return_value=(True, "unix:path=/mock")):
            with patch.object(self.mgr, "_import_atspi", return_value=mock_atspi):
                with self.assertRaises(DesktopRootUnavailableError) as ctx:
                    self.mgr.connect()
                self.assertIn("Failed to acquire desktop root object", str(ctx.exception))

    def test_toolkit_accessibility_enabled_reporting(self) -> None:
        """Verify status when toolkit accessibility is enabled."""
        mock_root = MagicMock()
        mock_root.get_child_count.return_value = 5
        mock_atspi = MagicMock()
        mock_atspi.init.return_value = 0
        mock_atspi.get_desktop.return_value = mock_root

        with patch.object(self.mgr, "_check_bus_available", return_value=(True, "unix:path=/mock")):
            with patch.object(self.mgr, "_check_toolkit_accessibility", return_value=True):
                with patch.object(self.mgr, "_import_atspi", return_value=mock_atspi):
                    status = self.mgr.connect()
                    self.assertTrue(status.toolkit_accessibility_enabled)
                    self.assertTrue(status.deep_widget_inspection_supported)
                    self.assertIsNone(status.warning_message)
                    self.assertEqual(status.desktop_application_count, 5)

    def test_disconnected_get_desktop_root_protection(self) -> None:
        """Verify get_desktop_root() raises AtspiDisconnectedError if disconnected."""
        self.mgr.disconnect()
        with self.assertRaises(AtspiDisconnectedError):
            self.mgr.get_desktop_root()

    def test_health_check_detection_and_disconnect(self) -> None:
        """Verify check_connection_health marks disconnected when D-Bus peer fails."""
        mock_root = MagicMock()
        mock_root.get_child_count.side_effect = RuntimeError("D-Bus broken pipe")
        self.mgr._desktop_root = mock_root
        self.mgr._state = ConnectionState.CONNECTED

        self.assertFalse(self.mgr.check_connection_health())
        self.assertEqual(self.mgr.state, ConnectionState.DISCONNECTED)
        self.assertFalse(self.mgr.is_connected())

    def test_bounded_reconnection_exhaustion(self) -> None:
        """Verify bounded retry stops after max attempts and does not loop indefinitely."""
        attempts = 0

        def failing_connect() -> AccessibilityStatus:
            nonlocal attempts
            attempts += 1
            raise AtspiInitializationError("Simulated persistent failure")

        with patch.object(self.mgr, "connect", side_effect=failing_connect):
            with self.assertRaises(AtspiConnectionError) as ctx:
                self.mgr.reconnect(force=True)
            self.assertIn("reconnection failed after 3 bounded attempts", str(ctx.exception))
            self.assertEqual(attempts, 3)
            self.assertEqual(self.mgr.state, ConnectionState.FAILED)

    def test_bounded_reconnection_success(self) -> None:
        """Verify reconnection succeeds if an intermediate attempt recovers."""
        attempts = 0

        def flaky_connect() -> AccessibilityStatus:
            nonlocal attempts
            attempts += 1
            if attempts < 2:
                raise AtspiInitializationError("Temporary failure")
            self.mgr._state = ConnectionState.CONNECTED
            self.mgr._desktop_root = MagicMock()
            return AccessibilityStatus(
                bus_available=True,
                connection_state=ConnectionState.CONNECTED,
            )

        with patch.object(self.mgr, "connect", side_effect=flaky_connect):
            status = self.mgr.reconnect(force=True)
            self.assertEqual(attempts, 2)
            self.assertTrue(status.bus_available)

    def test_thread_safety_concurrent_access(self) -> None:
        """Verify multiple threads querying state and status concurrently without race conditions."""
        mock_root = MagicMock()
        mock_root.get_child_count.return_value = 10
        mock_atspi = MagicMock()
        mock_atspi.init.return_value = 0
        mock_atspi.get_desktop.return_value = mock_root

        with patch.object(self.mgr, "_check_bus_available", return_value=(True, "unix:path=/mock")):
            with patch.object(self.mgr, "_import_atspi", return_value=mock_atspi):
                self.mgr.connect()

        errors = []

        def reader_task() -> None:
            try:
                for _ in range(50):
                    _ = self.mgr.is_connected()
                    _ = self.mgr.state
                    _ = self.mgr.get_status()
                    _ = self.mgr.get_desktop_root()
                    time.sleep(0.001)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=reader_task) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        self.assertTrue(self.mgr.is_connected())

    def test_verify_address_reachable_valid_and_invalid(self) -> None:
        """Verify _verify_address_reachable correctly distinguishes live and dead addresses."""
        # Invalid / dead socket address
        self.assertFalse(
            AtspiConnectionManager._verify_address_reachable("unix:path=/tmp/dead_nonexistent.sock")
        )
        self.assertFalse(AtspiConnectionManager._verify_address_reachable("malformed_address"))
        self.assertFalse(AtspiConnectionManager._verify_address_reachable(""))

        # Real listening UNIX domain socket
        import socket
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            test_sock_path = os.path.join(tmpdir, "test.sock")
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(test_sock_path)
            server.listen(1)
            try:
                self.assertTrue(
                    AtspiConnectionManager._verify_address_reachable(f"unix:path={test_sock_path}")
                )
            finally:
                server.close()

    def test_stale_configured_env_address_fails_closed(self) -> None:
        """Verify stale or unreachable AT_SPI_BUS_ADDRESS fails closed without false positive."""
        dead_addr = "unix:path=/tmp/stale_dead_socket_never_exists.sock"
        with patch.dict(os.environ, {"AT_SPI_BUS_ADDRESS": dead_addr}):
            with self.assertRaises(AccessibilityBusUnavailableError):
                self.mgr.connect()
            self.assertEqual(self.mgr.state, ConnectionState.FAILED)
            self.assertFalse(self.mgr.is_connected())

    def test_unresponsive_dbus_endpoint_fails_closed(self) -> None:
        """Verify unreachable D-Bus address returned by GetAddress fails closed."""
        pytest.importorskip("gi")
        with patch.dict(os.environ, {}, clear=True):
            if "AT_SPI_BUS_ADDRESS" in os.environ:
                del os.environ["AT_SPI_BUS_ADDRESS"]
            with patch.object(Path, "exists", return_value=False):
                with patch("gi.repository.Gio.bus_get_sync", side_effect=RuntimeError("D-Bus unresponsive")):
                    with self.assertRaises(AccessibilityBusUnavailableError):
                        self.mgr.connect()
                    self.assertEqual(self.mgr.state, ConnectionState.FAILED)

    def test_non_blocking_reconnect_allows_concurrent_state_readers(self) -> None:
        """Verify state readers are NOT blocked during reconnection backoff sleep."""
        mgr = AtspiConnectionManager(
            max_reconnect_attempts=2,
            reconnect_backoff_sec=0.15,
            auto_connect=False,
        )
        attempts = 0

        def flaky_connect() -> AccessibilityStatus:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise AtspiInitializationError("Transient fail")
            mgr._state = ConnectionState.CONNECTED
            mgr._desktop_root = MagicMock()
            return AccessibilityStatus(bus_available=True, connection_state=ConnectionState.CONNECTED)

        reconnect_started = threading.Event()
        read_completed = threading.Event()
        read_latency: list[float] = []

        def background_reconnect() -> None:
            reconnect_started.set()
            mgr.reconnect(force=True)

        with patch.object(mgr, "connect", side_effect=flaky_connect):
            t_rec = threading.Thread(target=background_reconnect)
            t_rec.start()
            reconnect_started.wait(timeout=1.0)
            time.sleep(0.02)  # Give time to fail attempt 1 and enter backoff sleep

            # Concurrently read state while reconnect is sleeping
            t_start = time.time()
            _ = mgr.is_connected()
            _ = mgr.state
            _ = mgr.get_status()
            elapsed = time.time() - t_start
            read_latency.append(elapsed)
            read_completed.set()

            t_rec.join(timeout=2.0)

        self.assertTrue(read_completed.is_set())
        self.assertLess(read_latency[0], 0.05, f"Reader was blocked! Latency: {read_latency[0]:.4f}s")
        self.assertEqual(attempts, 2)
        self.assertTrue(mgr.is_connected())

    def test_reconnect_aborts_if_shutdown_during_backoff(self) -> None:
        """Verify reconnection halts immediately if shutdown is called during backoff."""
        mgr = AtspiConnectionManager(
            max_reconnect_attempts=3,
            reconnect_backoff_sec=0.2,
            auto_connect=False,
        )
        reconnect_started = threading.Event()
        reconnect_error: list[Exception] = []

        def flaky_connect() -> None:
            raise AtspiInitializationError("Always fails")

        def background_reconnect() -> None:
            reconnect_started.set()
            try:
                mgr.reconnect(force=True)
            except Exception as e:
                reconnect_error.append(e)

        with patch.object(mgr, "connect", side_effect=flaky_connect):
            t_rec = threading.Thread(target=background_reconnect)
            t_rec.start()
            reconnect_started.wait(timeout=1.0)
            time.sleep(0.03)  # Reconnect is now in backoff sleep

            # Shutdown from another thread
            mgr.shutdown()
            t_rec.join(timeout=2.0)

        self.assertEqual(len(reconnect_error), 1)
        self.assertIn("manager is shut down", str(reconnect_error[0]))
        self.assertEqual(mgr.state, ConnectionState.CLOSED)

    def test_connect_with_timeout_success(self) -> None:
        """Verify connect_with_timeout succeeds when connection completes promptly."""
        mock_root = MagicMock()
        mock_root.get_child_count.return_value = 5
        mock_atspi = MagicMock()
        mock_atspi.is_initialized.return_value = True
        mock_atspi.get_desktop.return_value = mock_root

        with patch.object(self.mgr, "_check_bus_available", return_value=(True, "unix:path=/mock")):
            with patch.object(self.mgr, "_import_atspi", return_value=mock_atspi):
                status = self.mgr.connect_with_timeout(timeout_sec=1.0)
                self.assertTrue(status.bus_available)
                self.assertTrue(self.mgr.is_connected())

    def test_connect_with_timeout_exceeded(self) -> None:
        """Verify connect_with_timeout raises AtspiConnectionTimeoutError when connection hangs."""
        def slow_connect() -> None:
            time.sleep(0.3)
            return None

        with patch.object(self.mgr, "connect", side_effect=slow_connect):
            with self.assertRaises(AtspiConnectionTimeoutError) as ctx:
                self.mgr.connect_with_timeout(timeout_sec=0.05)
            self.assertIn("timed out after 0.10s", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
