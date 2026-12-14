"""Comprehensive tests for Window Management & Safe Application Launching (Substage 10.2).

Verifies:
1. Window manager running application enumeration and window filtering.
2. Active and focused window resolution.
3. Window title substring search and WindowNotFoundError handling.
4. Window metadata inspection and toolkit accessibility limitation reporting.
5. Honest Wayland unsupported operation rejection (move, resize, minimize, maximize, close).
6. Application launcher allowlist enforcement and unlisted binary rejection.
7. Executable path existence, format, and execution permission verification.
8. Shell injection resistance across arguments (; & | ` $ \n \r < > \t).
9. Command substitution and path traversal rejection ($(env), `id`, ../).
10. Argument count and length bounding limits.
11. Sensitive application gating requiring affirmative HumanInteractiveToken.
12. Token target, action_type, and expiration enforcement.
13. Substage 10.2 staging rule: execution deferred by default without accidental process spawn.
14. Process tracker PID registration and running status queries.
15. Controlled non-deferred execution verification (shell=False, process tracking).
16. Live desktop window manager queries against GNOME Wayland session.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import subprocess
import sys

import pytest
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from openjarvis.automation.permissions import (
    ActionType,
    HumanInteractiveToken,
    InteractiveConfirmationSource,
    PermissionManager,
)
from openjarvis.desktop.app_launcher import (
    DEFAULT_ALLOWED_APPS,
    ProcessTracker,
    SafeAppLauncher,
)
from openjarvis.desktop.discovery import DesktopDiscoveryService
from openjarvis.desktop.models import (
    AppLaunchError,
    AppLaunchExecutionDeferredError,
    AppLaunchPolicy,
    AppLaunchRequest,
    AppLaunchResult,
    AppNotAllowedError,
    ApplicationInfo,
    BoundingBox,
    InvalidArgumentsError,
    InvalidExecutableError,
    SensitiveAppRequiresAuthError,
    TrackedProcess,
    UIElementNode,
    WaylandUnsupportedOperationError,
    WindowInfo,
    WindowNotFoundError,
)
from openjarvis.desktop.window_manager import DesktopWindowManager


class TestDesktopWindowManagerIsolated(unittest.TestCase):
    """Isolated unit tests for DesktopWindowManager with mocked discovery service."""

    def setUp(self) -> None:
        self.mock_discovery = MagicMock(spec=DesktopDiscoveryService)
        self.wm = DesktopWindowManager(discovery_service=self.mock_discovery)

    def test_list_running_applications(self) -> None:
        """Verify list_running_applications queries discovery service."""
        apps = [
            ApplicationInfo(name="Terminal", role="application", app_index=0),
            ApplicationInfo(name="Browser", role="application", app_index=1),
        ]
        self.mock_discovery.list_applications.return_value = apps

        result = self.wm.list_running_applications()
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].name, "Terminal")
        self.assertEqual(result[1].name, "Browser")

    def test_list_windows_unfiltered_and_filtered(self) -> None:
        """Verify list_windows returns all windows or filters by application name."""
        win1 = WindowInfo(app_name="TextEditor", window_name="notes.txt")
        win2 = WindowInfo(app_name="TextEditor", window_name="todo.txt")
        win3 = WindowInfo(app_name="WebBrowser", window_name="Search")
        self.mock_discovery.list_windows.return_value = [win1, win2, win3]

        all_wins = self.wm.list_windows()
        self.assertEqual(len(all_wins), 3)

        editor_wins = self.wm.list_windows(app_name="TextEditor")
        self.assertEqual(len(editor_wins), 2)
        self.assertEqual(editor_wins[0].window_name, "notes.txt")

        browser_wins = self.wm.list_windows(app_name="browser")
        self.assertEqual(len(browser_wins), 1)
        self.assertEqual(browser_wins[0].window_name, "Search")

    def test_get_active_and_focused_window(self) -> None:
        """Verify active and focused window retrieval."""
        win_active = WindowInfo(app_name="Editor", window_name="Doc1", is_active=True, is_focused=True)
        win_focused = WindowInfo(app_name="Terminal", window_name="Shell", is_active=False, is_focused=True)
        self.mock_discovery.get_active_window.return_value = win_active
        self.mock_discovery.list_windows.return_value = [win_active, win_focused]

        active = self.wm.get_active_window()
        self.assertIsNotNone(active)
        self.assertEqual(active.window_name, "Doc1")

        focused = self.wm.get_focused_window()
        self.assertIsNotNone(focused)
        self.assertTrue(focused.is_focused)

    def test_get_window_by_title_success_and_not_found(self) -> None:
        """Verify finding window by title substring and raising WindowNotFoundError."""
        win1 = WindowInfo(app_name="CodeApp", window_name="main.py - Project")
        self.mock_discovery.list_windows.return_value = [win1]

        found = self.wm.get_window_by_title("main.py")
        self.assertEqual(found.window_name, "main.py - Project")

        with self.assertRaises(WindowNotFoundError):
            self.wm.get_window_by_title("non_existent_file.c")

    def test_get_window_metadata_and_tree_inspection(self) -> None:
        """Verify window metadata extraction and tree inspection delegation."""
        win = WindowInfo(
            app_name="Brave",
            window_name="Browser",
            inner_tree_available=False,
            limitation_note="toolkit-accessibility is false",
        )
        self.mock_discovery.list_windows.return_value = [win]
        self.mock_discovery.inspect_window.return_value = win

        meta = self.wm.get_window_metadata("Browser")
        self.assertFalse(meta.inner_tree_available)
        self.assertIn("toolkit-accessibility", meta.limitation_note)

        inspected = self.wm.inspect_window_tree(win, max_depth=2, max_elements=20)
        self.assertEqual(inspected.window_name, "Browser")

    def test_wayland_move_window_unsupported(self) -> None:
        """Verify move_window raises WaylandUnsupportedOperationError."""
        with self.assertRaises(WaylandUnsupportedOperationError) as ctx:
            self.wm.move_window("TestWindow", 100, 200)
        self.assertIn("GNOME Wayland compositor restrictions", str(ctx.exception))

    def test_wayland_resize_window_unsupported(self) -> None:
        """Verify resize_window raises WaylandUnsupportedOperationError."""
        with self.assertRaises(WaylandUnsupportedOperationError) as ctx:
            self.wm.resize_window("TestWindow", 800, 600)
        self.assertIn("GNOME Wayland compositor restrictions", str(ctx.exception))

    def test_wayland_minimize_window_unsupported(self) -> None:
        """Verify minimize_window raises WaylandUnsupportedOperationError."""
        with self.assertRaises(WaylandUnsupportedOperationError) as ctx:
            self.wm.minimize_window("TestWindow")
        self.assertIn("Standard Wayland clients cannot change external window state", str(ctx.exception))

    def test_wayland_maximize_window_unsupported(self) -> None:
        """Verify maximize_window raises WaylandUnsupportedOperationError."""
        with self.assertRaises(WaylandUnsupportedOperationError) as ctx:
            self.wm.maximize_window("TestWindow")
        self.assertIn("Standard Wayland clients cannot change external window state", str(ctx.exception))

    def test_wayland_close_window_unsupported_protects_unsaved_work(self) -> None:
        """Verify close_window raises WaylandUnsupportedOperationError to protect user work."""
        with self.assertRaises(WaylandUnsupportedOperationError) as ctx:
            self.wm.close_window("TestWindow")
        self.assertIn("prevent unsaved user work loss", str(ctx.exception))


class TestSafeAppLauncherIsolated(unittest.TestCase):
    """Isolated unit tests for SafeAppLauncher and ProcessTracker."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.fake_bin = Path(self.temp_dir.name) / "fake_calc"
        self.fake_bin.write_text("#!/bin/sh\nexit 0\n")
        self.fake_bin.chmod(0o755)

        self.fake_terminal = Path(self.temp_dir.name) / "fake_term"
        self.fake_terminal.write_text("#!/bin/sh\nexit 0\n")
        self.fake_terminal.chmod(0o755)

        self.policy = AppLaunchPolicy(
            allowed_executables={str(self.fake_bin), "fake_calc", str(self.fake_terminal), "fake_term"},
            sensitive_executables={str(self.fake_terminal), "fake_term"},
            max_args_count=5,
            max_arg_length=50,
            allow_custom_env=False,
            execution_deferred=True,
        )
        self.tracker = ProcessTracker()
        self.launcher = SafeAppLauncher(policy=self.policy, process_tracker=self.tracker)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_allowlist_enforcement_rejects_unlisted_app(self) -> None:
        """Verify executable not in allowlist is rejected immediately."""
        req = AppLaunchRequest(app_id="unlisted_evil_binary")
        with self.assertRaises(AppNotAllowedError):
            self.launcher.launch(req)

    def test_invalid_executable_path_raises_error(self) -> None:
        """Verify non-existent executable raises InvalidExecutableError."""
        # Add non-existent path to policy to test existence check specifically
        policy_with_ghost = AppLaunchPolicy(
            allowed_executables={"/usr/bin/ghost_app_does_not_exist"},
            sensitive_executables=set(),
        )
        launcher = SafeAppLauncher(policy=policy_with_ghost)
        req = AppLaunchRequest(app_id="/usr/bin/ghost_app_does_not_exist")
        with self.assertRaises(InvalidExecutableError):
            launcher.launch(req)

    def test_non_executable_file_raises_error(self) -> None:
        """Verify file without execute bit raises InvalidExecutableError."""
        non_exec = Path(self.temp_dir.name) / "notes.txt"
        non_exec.write_text("plain text")
        non_exec.chmod(0o644)

        policy = AppLaunchPolicy(allowed_executables={str(non_exec)})
        launcher = SafeAppLauncher(policy=policy)
        req = AppLaunchRequest(app_id=str(non_exec))
        with self.assertRaises(InvalidExecutableError):
            launcher.launch(req)

    def test_empty_app_id_raises_error(self) -> None:
        """Verify empty app identifier raises InvalidExecutableError."""
        req = AppLaunchRequest(app_id="   ")
        with self.assertRaises(InvalidExecutableError):
            self.launcher.launch(req)

    def test_shell_injection_metacharacters_rejected(self) -> None:
        """Verify arguments with shell metacharacters (; & | ` $ \n \r < > \t) are rejected."""
        dangerous_args = [
            ["foo; rm -rf /"],
            ["foo & bar"],
            ["foo | grep secret"],
            ["foo`id`"],
            ["foo$USER"],
            ["foo\nbar"],
            ["foo\rbar"],
            ["foo < /etc/shadow"],
            ["foo > /tmp/out"],
            ["foo\tbar"],
        ]
        for args in dangerous_args:
            req = AppLaunchRequest(app_id=str(self.fake_bin), args=args)
            with self.assertRaises(InvalidArgumentsError, msg=f"Failed to reject: {args}"):
                self.launcher.validate_arguments(req.args)

    def test_command_substitution_and_traversal_rejected(self) -> None:
        """Verify $(cmd), ${ENV}, `id`, and path traversal (../) in args are rejected."""
        injection_args = [
            ["--file=$(cat /etc/passwd)"],
            ["--file=${PATH}"],
            ["--file=../../../etc/passwd"],
            ["--file=..\\..\\windows"],
            ["`whoami`"],
        ]
        for args in injection_args:
            req = AppLaunchRequest(app_id=str(self.fake_bin), args=args)
            with self.assertRaises(InvalidArgumentsError, msg=f"Failed to reject: {args}"):
                self.launcher.validate_arguments(req.args)

    def test_non_list_arguments_rejected(self) -> None:
        """Verify raw command strings passed instead of argument list are rejected."""
        req = AppLaunchRequest(app_id=str(self.fake_bin), args="--help")  # type: ignore[arg-type]
        with self.assertRaises(InvalidArgumentsError):
            self.launcher.validate_arguments(req.args)

    def test_argument_count_and_length_limits(self) -> None:
        """Verify exceeding max argument count or length raises InvalidArgumentsError."""
        # max_args_count is 5
        too_many = ["arg1", "arg2", "arg3", "arg4", "arg5", "arg6"]
        with self.assertRaises(InvalidArgumentsError):
            self.launcher.validate_arguments(too_many)

        # max_arg_length is 50
        too_long = ["a" * 51]
        with self.assertRaises(InvalidArgumentsError):
            self.launcher.validate_arguments(too_long)

    def test_sensitive_app_without_token_raises_error(self) -> None:
        """Verify launching sensitive application without auth token raises SensitiveAppRequiresAuthError."""
        req = AppLaunchRequest(app_id=str(self.fake_terminal), auth_token=None)
        with self.assertRaises(SensitiveAppRequiresAuthError):
            self.launcher.launch(req)

    def test_sensitive_app_with_mismatched_target_token_rejected(self) -> None:
        """Verify token minted for another application cannot authorize sensitive launch."""
        now = datetime.now(timezone.utc)
        future = (now + timedelta(seconds=60)).isoformat()
        mismatched_tok = HumanInteractiveToken(
            token_id="tok_1",
            action_type="app_launch",
            target="gnome-calculator",  # Wrong target!
            action_id="act_1",
            expires_at=future,
            source=InteractiveConfirmationSource.CLI_INTERACTIVE.value,
            signature="valid_sig",
        )
        req = AppLaunchRequest(app_id=str(self.fake_terminal), auth_token=mismatched_tok)
        with self.assertRaises(SensitiveAppRequiresAuthError):
            self.launcher.launch(req)

    def test_sensitive_app_with_expired_token_rejected(self) -> None:
        """Verify expired token is rejected for sensitive application launch."""
        past = (datetime.now(timezone.utc) - timedelta(seconds=60)).isoformat()
        expired_tok = HumanInteractiveToken(
            token_id="tok_2",
            action_type="app_launch",
            target=str(self.fake_terminal),
            action_id="act_2",
            expires_at=past,  # Expired
            source=InteractiveConfirmationSource.CLI_INTERACTIVE.value,
            signature="valid_sig",
        )
        req = AppLaunchRequest(app_id=str(self.fake_terminal), auth_token=expired_tok)
        with self.assertRaises(SensitiveAppRequiresAuthError):
            self.launcher.launch(req)

    def test_sensitive_app_with_valid_token_passes_validation(self) -> None:
        """Verify valid HumanInteractiveToken passes policy check for sensitive application."""
        future = (datetime.now(timezone.utc) + timedelta(seconds=60)).isoformat()
        valid_tok = HumanInteractiveToken(
            token_id="tok_3",
            action_type="app_launch",
            target=str(self.fake_terminal),
            action_id="act_3",
            expires_at=future,
            source=InteractiveConfirmationSource.CLI_INTERACTIVE.value,
            signature="valid_sig",
        )
        req = AppLaunchRequest(app_id=str(self.fake_terminal), auth_token=valid_tok)
        exe_path, args = self.launcher.validate_request(req)
        self.assertEqual(exe_path, self.fake_terminal)

    def test_staging_policy_execution_deferred_by_default(self) -> None:
        """Verify Substage 10.2 safety staging: policy passes and returns deferred status."""
        req = AppLaunchRequest(app_id=str(self.fake_bin), args=["--calc"])
        res = self.launcher.launch(req)

        self.assertTrue(res.success)
        self.assertEqual(res.status, "deferred")
        self.assertEqual(res.policy_decision, "approved_deferred")
        self.assertIsNone(res.pid, "No process should be spawned when execution is deferred")
        self.assertIn("deferred to Substage 10.3", res.error_message)

    def test_prepare_launch_plan(self) -> None:
        """Verify prepare_launch validates plan without launching process."""
        req = AppLaunchRequest(app_id=str(self.fake_bin), args=["--test"])
        res = self.launcher.prepare_launch(req)

        self.assertTrue(res.success)
        self.assertEqual(res.status, "validated")
        self.assertEqual(res.policy_decision, "approved_plan")
        self.assertIsNone(res.pid)

    def test_dry_run_validation(self) -> None:
        """Verify dry_run=True returns dry_run_validated result."""
        req = AppLaunchRequest(app_id=str(self.fake_bin), dry_run=True)
        res = self.launcher.launch(req)

        self.assertTrue(res.success)
        self.assertEqual(res.status, "dry_run")
        self.assertEqual(res.policy_decision, "dry_run_validated")
        self.assertIsNone(res.pid)

    def test_controlled_execution_when_deferred_disabled(self) -> None:
        """Verify controlled process execution and tracking when execution_deferred=False."""
        live_policy = AppLaunchPolicy(
            allowed_executables={str(self.fake_bin)},
            sensitive_executables=set(),
            execution_deferred=False,  # Explicitly enabled for this test
        )
        live_launcher = SafeAppLauncher(policy=live_policy, process_tracker=self.tracker)
        req = AppLaunchRequest(app_id=str(self.fake_bin))

        res = live_launcher.launch(req)
        self.assertTrue(res.success)
        self.assertEqual(res.status, "launched")
        self.assertIsNotNone(res.pid)

        try:
            # Verify process is tracked
            tracked = self.tracker.get(res.pid)
            self.assertIsNotNone(tracked)
            self.assertEqual(tracked.app_id, str(self.fake_bin))
            self.assertEqual(tracked.pid, res.pid)
        finally:
            handle = self.tracker._popen_handles.get(res.pid)
            if handle is not None:
                try:
                    handle.wait(timeout=1.0)
                except Exception:
                    pass

    def test_process_tracker_lifecycle(self) -> None:
        """Verify ProcessTracker register, get, list_all, and dict serialization."""
        tracked = self.tracker.register(
            pid=os.getpid(),
            app_id="current_test_runner",
            executable_path=sys.executable,
            args=["-m", "unittest"],
        )
        self.assertEqual(tracked.pid, os.getpid())
        self.assertTrue(tracked.is_running)

        fetched = self.tracker.get(os.getpid())
        self.assertIsNotNone(fetched)
        self.assertTrue(fetched.is_running)

        all_tracked = self.tracker.list_all()
        self.assertEqual(len(all_tracked), 1)

        # Check dead PID
        dead_tracked = self.tracker.register(
            pid=9999999,
            app_id="ghost",
            executable_path="/bin/ghost",
            args=[],
        )
        self.assertFalse(self.tracker.get(9999999).is_running)


@pytest.mark.live
class TestDesktopManagementLive(unittest.TestCase):
    """Live environment tests executed against real host GNOME Wayland desktop."""

    def setUp(self) -> None:
        self.wm = DesktopWindowManager()
        self.launcher = SafeAppLauncher()

    def test_live_window_manager_listing(self) -> None:
        """Verify live window manager queries running apps and windows on GNOME Wayland."""
        apps = self.wm.list_running_applications()
        self.assertGreaterEqual(len(apps), 1)

        windows = self.wm.list_windows()
        self.assertIsInstance(windows, list)

    def test_live_active_window_query(self) -> None:
        """Verify live active window query via window manager."""
        active = self.wm.get_active_window()
        if active is not None:
            self.assertIsInstance(active, WindowInfo)
            self.assertIsNotNone(active.window_name)

    def test_live_wayland_operation_blocking(self) -> None:
        """Verify that attempted window manipulations raise WaylandUnsupportedOperationError."""
        with self.assertRaises(WaylandUnsupportedOperationError):
            self.wm.move_window("ActiveWindow", 0, 0)

        with self.assertRaises(WaylandUnsupportedOperationError):
            self.wm.resize_window("ActiveWindow", 1024, 768)

        with self.assertRaises(WaylandUnsupportedOperationError):
            self.wm.close_window("ActiveWindow")

    def test_live_app_launcher_policy_allowlist(self) -> None:
        """Verify default launcher policy correctly resolves allowlisted host binaries."""
        policy = self.launcher.policy
        # Verify non-sensitive allowlisted apps exist in policy
        self.assertIn("gnome-calculator", policy.allowed_executables)
        self.assertIn("gedit", policy.allowed_executables)

        # Verify sensitive apps exist in sensitive allowlist
        self.assertIn("gnome-terminal", policy.sensitive_executables)
        self.assertIn("xterm", policy.sensitive_executables)

        # In Substage 10.2, execution is strictly deferred
        self.assertTrue(policy.execution_deferred)


if __name__ == "__main__":
    unittest.main()
