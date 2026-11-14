"""Accessibility connection manager for Tom / OpenJarvis.

Provides safe, read-only lifecycle management for the Linux AT-SPI2 accessibility bus.
Detects bus availability and verifies reachability, distinguishes toolkit accessibility,
handles disconnections, and prevents uncontrolled reconnection loops.

Blocking & Timeout Contract:
- Pre-flight D-Bus status introspection queries enforce a strict 500 ms timeout via GIO.
- Low-level C library operations (Atspi.init() and Atspi.get_desktop(0)) execute synchronous
  calls whose internal socket timeouts are governed by libatspi / libdbus (typically 2–25 seconds).
- Callers in latency-sensitive control loops (such as the voice assistant state machine)
  should use `connect_with_timeout(timeout_sec=...)` to decouple connection delays from the main loop.
"""

from __future__ import annotations

import concurrent.futures
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import re
import socket
import threading
import time
from typing import Any, Optional, Tuple

from openjarvis.desktop.models import (
    AccessibilityBusUnavailableError,
    AccessibilityStatus,
    AtspiConnectionError,
    AtspiConnectionTimeoutError,
    AtspiDisconnectedError,
    AtspiInitializationError,
    ConnectionState,
    DesktopRootUnavailableError,
)

logger = logging.getLogger(__name__)

# Default connection parameters
DEFAULT_MAX_RECONNECT_ATTEMPTS = 3
DEFAULT_RECONNECT_BACKOFF_SEC = 0.1
MAX_ALLOWED_RETRY_ATTEMPTS = 10


class AtspiConnectionManager:
    """Thread-safe, read-only AT-SPI2 connection manager.

    Manages connection lifecycle, monitors health, inspects toolkit accessibility,
    and protects against runaway reconnection loops.
    """

    def __init__(
        self,
        *,
        max_reconnect_attempts: int = DEFAULT_MAX_RECONNECT_ATTEMPTS,
        reconnect_backoff_sec: float = DEFAULT_RECONNECT_BACKOFF_SEC,
        auto_connect: bool = False,
    ) -> None:
        """Initialize connection manager with bounded retry parameters."""
        self._max_reconnect_attempts = min(
            max(1, max_reconnect_attempts), MAX_ALLOWED_RETRY_ATTEMPTS
        )
        self._reconnect_backoff_sec = max(0.01, reconnect_backoff_sec)
        self._lock = threading.RLock()
        self._reconnect_lock = threading.Lock()

        self._state: ConnectionState = ConnectionState.DISCONNECTED
        self._desktop_root: Any = None
        self._status: AccessibilityStatus = AccessibilityStatus.disconnected()
        self._atspi_module: Any = None

        if auto_connect:
            self.connect()

    @property
    def state(self) -> ConnectionState:
        """Get the current lifecycle state."""
        with self._lock:
            return self._state

    def is_connected(self) -> bool:
        """Check whether the manager is actively connected without throwing."""
        with self._lock:
            return (
                self._state == ConnectionState.CONNECTED
                and self._desktop_root is not None
            )

    def get_status(self) -> AccessibilityStatus:
        """Retrieve the current accessibility status snapshot."""
        with self._lock:
            return self._status

    def _import_atspi(self) -> Any:
        """Safely import gi.repository.Atspi, raising AtspiInitializationError on failure."""
        if self._atspi_module is not None:
            return self._atspi_module
        try:
            import gi
            gi.require_version("Atspi", "2.0")
            from gi.repository import Atspi
            self._atspi_module = Atspi
            return Atspi
        except Exception as exc:
            msg = f"Failed to import PyGObject AT-SPI2 bindings: {exc}"
            logger.error(msg)
            raise AtspiInitializationError(msg) from exc

    @staticmethod
    def _verify_address_reachable(addr: str, timeout_sec: float = 0.5) -> bool:
        """Verify that a D-Bus address endpoint is actively reachable.

        Supports standard Linux D-Bus address formats (unix:path, unix:abstract, tcp).
        Tests socket connectivity with a strict timeout to distinguish configured
        addresses from truly reachable endpoints.
        """
        if not addr or not isinstance(addr, str):
            return False
        addr_str = addr.strip()

        # 1. UNIX domain socket path
        if "unix:path=" in addr_str:
            m = re.search(r"unix:path=([^,;]+)", addr_str)
            if not m:
                return False
            path = m.group(1)
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.settimeout(timeout_sec)
                    s.connect(path)
                    return True
            except Exception:
                return False

        # 2. Linux abstract UNIX socket
        if "unix:abstract=" in addr_str:
            m = re.search(r"unix:abstract=([^,;]+)", addr_str)
            if not m:
                return False
            name = m.group(1)
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.settimeout(timeout_sec)
                    s.connect("\0" + name)
                    return True
            except Exception:
                return False

        # 3. TCP socket
        if "tcp:host=" in addr_str:
            m_host = re.search(r"tcp:host=([^,;]+)", addr_str)
            m_port = re.search(r"port=([0-9]+)", addr_str)
            if not m_host or not m_port:
                return False
            try:
                with socket.create_connection(
                    (m_host.group(1), int(m_port.group(1))), timeout=timeout_sec
                ) as s:
                    return True
            except Exception:
                return False

        return False

    def _check_bus_available(self) -> Tuple[bool, Optional[str]]:
        """Verify whether the accessibility D-Bus daemon is available and reachable.

        Distinguishes between configured endpoints and actively reachable daemons.
        Checks:
        1. Environment variable AT_SPI_BUS_ADDRESS (verified via socket connection).
        2. Standard systemd user socket path /run/user/<uid>/at-spi/bus (verified reachable).
        3. Session D-Bus query to org.a11y.Bus GetAddress (with 500ms timeout & reachability test).
        """
        # 1. Configured environment variable (verified reachable)
        env_addr = os.environ.get("AT_SPI_BUS_ADDRESS")
        if env_addr is not None and env_addr.strip():
            candidate = env_addr.strip()
            if self._verify_address_reachable(candidate):
                return True, candidate
            logger.warning(
                "Configured AT_SPI_BUS_ADDRESS is present but unreachable: %s",
                candidate,
            )
            # Fail closed: C libatspi reads getenv('AT_SPI_BUS_ADDRESS') and would abort if dead.
            return False, None

        # 2. Standard systemd user socket path (verified reachable)
        uid = os.getuid()
        socket_path = Path(f"/run/user/{uid}/at-spi/bus")
        if socket_path.exists() and socket_path.is_socket():
            candidate = f"unix:path={socket_path}"
            if self._verify_address_reachable(candidate):
                return True, candidate
            logger.warning(
                "Systemd accessibility socket exists but endpoint is unreachable: %s",
                socket_path,
            )

        # 3. Session D-Bus query to org.a11y.Bus (verified reachable)
        try:
            from gi.repository import Gio
            conn = Gio.bus_get_sync(Gio.BusType.SESSION, None)
            res = conn.call_sync(
                "org.a11y.Bus",
                "/org/a11y/bus",
                "org.a11y.Bus",
                "GetAddress",
                None,
                None,
                Gio.DBusCallFlags.NONE,
                500,  # 500ms timeout
                None,
            )
            addr = res.unpack()[0]
            if addr and str(addr).strip():
                candidate = str(addr).strip()
                if self._verify_address_reachable(candidate):
                    return True, candidate
                logger.warning(
                    "Address returned by org.a11y.Bus is unreachable: %s",
                    candidate,
                )
        except Exception as exc:
            logger.debug("D-Bus query to org.a11y.Bus failed or timed out: %s", exc)

        return False, None

    def _check_toolkit_accessibility(self) -> bool:
        """Check whether toolkit accessibility is enabled in GNOME or D-Bus.

        Does NOT mutate or enable any settings; strictly inspects existing values.
        """
        # 1. Inspect GNOME desktop interface GSettings
        try:
            from gi.repository import Gio
            source = Gio.SettingsSchemaSource.get_default()
            if source and source.lookup("org.gnome.desktop.interface", True):
                settings = Gio.Settings.new("org.gnome.desktop.interface")
                return bool(settings.get_boolean("toolkit-accessibility"))
        except Exception as exc:
            logger.debug("GSettings toolkit-accessibility check failed: %s", exc)

        # 2. Inspect org.a11y.Status D-Bus property
        try:
            from gi.repository import Gio, GLib
            conn = Gio.bus_get_sync(Gio.BusType.SESSION, None)
            res = conn.call_sync(
                "org.a11y.Bus",
                "/org/a11y/bus",
                "org.freedesktop.DBus.Properties",
                "Get",
                GLib.Variant("(ss)", ("org.a11y.Status", "IsEnabled")),
                None,
                Gio.DBusCallFlags.NONE,
                500,
                None,
            )
            val = res.unpack()[0]
            return bool(val)
        except Exception as exc:
            logger.debug("D-Bus IsEnabled check failed: %s", exc)

        return False

    def connect(self) -> AccessibilityStatus:
        """Establish connection to the AT-SPI2 accessibility bus.

        Raises:
            AccessibilityBusUnavailableError: If the bus daemon or socket is absent or unreachable.
            AtspiInitializationError: If Atspi.init() fails.
            DesktopRootUnavailableError: If Atspi.get_desktop(0) returns None.
        """
        with self._lock:
            if self._state == ConnectionState.CONNECTED and self._desktop_root is not None:
                return self._status

            self._state = ConnectionState.CONNECTING
            logger.info("Connecting to AT-SPI2 accessibility bus...")

            # 1. Bus availability & reachability check
            bus_available, bus_addr = self._check_bus_available()
            if not bus_available:
                self._state = ConnectionState.FAILED
                self._status = AccessibilityStatus.disconnected(
                    warning="Accessibility D-Bus daemon is unavailable or socket unreachable."
                )
                msg = "Accessibility bus is unavailable or unreachable."
                logger.error(msg)
                raise AccessibilityBusUnavailableError(msg)

            # 2. Toolkit accessibility inspection (Independent of bus availability)
            toolkit_enabled = self._check_toolkit_accessibility()

            # 3. AT-SPI2 Module initialization
            Atspi = self._import_atspi()
            try:
                if not Atspi.is_initialized():
                    init_res = Atspi.init()
                    if init_res not in (0, 1) or not Atspi.is_initialized():
                        self._state = ConnectionState.FAILED
                        msg = f"Atspi.init() failed with exit code {init_res} (is_initialized={Atspi.is_initialized()})"
                        logger.error(msg)
                        raise AtspiInitializationError(msg)
            except AtspiInitializationError:
                raise
            except Exception as exc:
                self._state = ConnectionState.FAILED
                msg = f"Exception during Atspi.init(): {exc}"
                logger.error(msg)
                raise AtspiInitializationError(msg) from exc

            # 4. Desktop root extraction
            try:
                root = Atspi.get_desktop(0)
                if root is None:
                    self._state = ConnectionState.FAILED
                    msg = "Atspi.get_desktop(0) returned None (desktop root unavailable)."
                    logger.error(msg)
                    raise DesktopRootUnavailableError(msg)
                self._desktop_root = root
            except DesktopRootUnavailableError:
                raise
            except Exception as exc:
                self._state = ConnectionState.FAILED
                msg = f"Failed to acquire desktop root object: {exc}"
                logger.error(msg)
                raise DesktopRootUnavailableError(msg) from exc

            # 5. Application enumeration count
            app_count = 0
            try:
                app_count = self._desktop_root.get_child_count()
            except Exception as exc:
                logger.warning("Could not query initial desktop application count: %s", exc)

            # 6. Status and warning formulation
            warning = None
            if not toolkit_enabled:
                warning = (
                    "Toolkit accessibility is disabled (org.gnome.desktop.interface toolkit-accessibility = false). "
                    "Top-level application windows are inspectable, but deep inner widgets in Chromium/Electron/GTK apps may be unpopulated."
                )
                logger.warning(warning)

            now_iso = datetime.now(timezone.utc).isoformat()
            self._status = AccessibilityStatus(
                bus_available=True,
                bus_address=bus_addr,
                toolkit_accessibility_enabled=toolkit_enabled,
                deep_widget_inspection_supported=toolkit_enabled,
                desktop_application_count=app_count,
                warning_message=warning,
                connected_at=now_iso,
                connection_state=ConnectionState.CONNECTED,
            )
            self._state = ConnectionState.CONNECTED
            logger.info(
                "AT-SPI2 connection established (apps=%d, toolkit_a11y=%s)",
                app_count,
                toolkit_enabled,
            )
            return self._status

    def connect_with_timeout(self, timeout_sec: float = 2.0) -> AccessibilityStatus:
        """Connect to AT-SPI2 with explicit caller-side timeout protection.

        Runs connect() within a bounded thread pool executor so the caller
        (such as Tom's voice-assistant control loop) is guaranteed not to block
        beyond timeout_sec even if low-level C libraries or D-Bus daemon hang.

        Blocking and Timeout Contract:
        - GIO D-Bus introspection queries enforce a 500 ms timeout.
        - C library operations (Atspi.init() and Atspi.get_desktop(0)) are synchronous
          C calls whose internal socket timeouts are governed by libatspi / libdbus
          (typically 2 to 25 seconds).
        - This method provides application-level timeout isolation for latency-sensitive
          callers without performing dangerous C-level thread kills.

        Raises:
            AtspiConnectionTimeoutError: If connection does not complete within timeout_sec.
            AtspiConnectionError: If connection fails within timeout_sec.
        """
        timeout = max(0.1, timeout_sec)
        executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="atspi_connect",
        )
        try:
            future = executor.submit(self.connect)
            try:
                return future.result(timeout=timeout)
            except concurrent.futures.TimeoutError as exc:
                msg = f"AT-SPI2 connection timed out after {timeout:.2f}s."
                logger.error(msg)
                raise AtspiConnectionTimeoutError(msg) from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def get_desktop_root(self) -> Any:
        """Retrieve the desktop root accessible object.

        Raises:
            AtspiDisconnectedError: If the manager is not connected.
        """
        with self._lock:
            if not self.is_connected():
                raise AtspiDisconnectedError(
                    "AT-SPI2 manager is disconnected. Call connect() first."
                )
            return self._desktop_root

    def check_connection_health(self) -> bool:
        """Verify that the desktop root object is still responsive over D-Bus."""
        with self._lock:
            if not self.is_connected():
                return False
            try:
                # Lightweight call to verify responsive D-Bus peer
                _ = self._desktop_root.get_child_count()
                return True
            except Exception as exc:
                logger.warning("AT-SPI2 health check failed: %s. Marking disconnected.", exc)
                self._state = ConnectionState.DISCONNECTED
                self._desktop_root = None
                return False

    def reconnect(self, force: bool = False) -> AccessibilityStatus:
        """Attempt bounded reconnection with exponential backoff.

        Strictly prevents uncontrolled retry loops and does NOT hold the state lock
        during backoff sleep, allowing concurrent readers to query state without blocking.

        Raises:
            AtspiConnectionError: If all retry attempts are exhausted or aborted.
        """
        with self._reconnect_lock:
            with self._lock:
                if not force and self.check_connection_health():
                    return self._status
                self.disconnect()

            logger.info(
                "Initiating bounded reconnection (max_attempts=%d, backoff=%.2fs)...",
                self._max_reconnect_attempts,
                self._reconnect_backoff_sec,
            )

            last_error: Optional[Exception] = None
            for attempt in range(1, self._max_reconnect_attempts + 1):
                # Check if shutdown occurred before attempting connect
                with self._lock:
                    if self._state == ConnectionState.CLOSED:
                        raise AtspiConnectionError("Reconnection aborted: manager is shut down.")

                try:
                    logger.debug("Reconnection attempt %d/%d...", attempt, self._max_reconnect_attempts)
                    status = self.connect()
                    logger.info("Successfully reconnected on attempt %d.", attempt)
                    return status
                except Exception as exc:
                    last_error = exc
                    logger.warning("Reconnection attempt %d failed: %s", attempt, exc)
                    if attempt < self._max_reconnect_attempts:
                        # Sleep WITHOUT holding self._lock so readers remain responsive!
                        backoff = self._reconnect_backoff_sec * attempt
                        deadline = time.time() + backoff
                        while time.time() < deadline:
                            with self._lock:
                                if self._state == ConnectionState.CLOSED:
                                    raise AtspiConnectionError("Reconnection aborted: manager is shut down.")
                            time.sleep(min(0.01, max(0.001, deadline - time.time())))

            with self._lock:
                self._state = ConnectionState.FAILED
                msg = f"AT-SPI2 reconnection failed after {self._max_reconnect_attempts} bounded attempts: {last_error}"
                logger.error(msg)
                raise AtspiConnectionError(msg) from last_error

    def disconnect(self) -> None:
        """Safely release desktop root reference and set state to DISCONNECTED."""
        with self._lock:
            if self._state == ConnectionState.CLOSED:
                return
            self._desktop_root = None
            self._state = ConnectionState.DISCONNECTED
            self._status = AccessibilityStatus.disconnected(
                warning="AT-SPI2 connection was intentionally disconnected."
            )
            logger.debug("AT-SPI2 connection manager disconnected.")

    def shutdown(self) -> None:
        """Perform full, permanent cleanup and set state to CLOSED.

        Note: Atspi.exit() is intentionally NOT invoked here because in C libatspi,
        atspi_exit() permanently tears down global process-wide hash tables that cannot
        be re-created in the same process. Releasing Python object references is sufficient
        for complete resource cleanup.
        """
        with self._lock:
            self.disconnect()
            self._state = ConnectionState.CLOSED
            logger.info("AT-SPI2 connection manager permanently shut down.")

    def __enter__(self) -> AtspiConnectionManager:
        """Support context manager for scoped connections."""
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Ensure clean resource disconnection upon context exit."""
        self.shutdown()
