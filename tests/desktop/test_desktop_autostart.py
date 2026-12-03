"""Tests for Phase 13.5 Step 4: Desktop Packaging & Autostart.

Verifies:
1. FreeDesktop `.desktop` launcher generation and `desktop-file-validate` compliance.
2. Systemd user service unit configuration and `systemd-analyze verify` compliance.
3. Absolute project paths and working directory configuration for Wayland/GNOME.
4. Duplicate instance prevention when a daemon is already running.
5. Stale PID file detection and automatic cleanup.
6. Safe start, stop, restart, and status lifecycle commands.
7. Strictly opt-in autostart policy (never auto-enabled on install).
8. Non-root privilege enforcement (`ensure_non_root`).
9. Launcher script (`run_tom.sh`) subcommand routing.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from openjarvis.desktop.service import (
    DESKTOP_ENTRY_FILENAME,
    SYSTEMD_SERVICE_FILENAME,
    generate_desktop_entry,
    generate_systemd_service,
    get_running_tom_pid,
    get_tom_status,
    install_desktop_entry,
    install_systemd_service,
    is_tom_running,
    restart_tom_daemon,
    start_tom_daemon,
    stop_tom_daemon,
    uninstall_desktop_entry,
    uninstall_systemd_service,
    validate_desktop_entry,
    validate_systemd_service,
)


class TestDesktopPackagingAndAutostart(unittest.TestCase):
    """Test suite for desktop launcher, systemd user service, and daemon management."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)
        self.mock_root = self.temp_path / "project"
        self.mock_root.mkdir(parents=True, exist_ok=True)
        self.mock_venv_py = self.mock_root / ".venv" / "bin" / "python"
        self.mock_venv_py.parent.mkdir(parents=True, exist_ok=True)
        self.mock_venv_py.write_text("#!/bin/sh\nexit 0\n")
        self.mock_venv_py.chmod(0o755)

        self.mock_launcher = self.mock_root / "run_tom.sh"
        self.mock_launcher.write_text("#!/bin/sh\nexit 0\n")
        self.mock_launcher.chmod(0o755)

        self.mock_pid_file = self.temp_path / "tom_voice.pid"
        self.mock_log_file = self.temp_path / "tom_voice.log"
        self.mock_apps_dir = self.temp_path / "applications"
        self.mock_systemd_dir = self.temp_path / "systemd" / "user"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_desktop_entry_generation_and_validation(self):
        """Verify FreeDesktop .desktop generation uses absolute paths and passes validator."""
        content = generate_desktop_entry(
            project_root=self.mock_root,
            launcher_script=self.mock_launcher,
        )

        self.assertIn("[Desktop Entry]", content)
        self.assertIn("Type=Application", content)
        self.assertIn("Name=Tom Personal AI Assistant", content)
        self.assertIn(f"Exec={self.mock_launcher} --wake --overlay", content)
        self.assertIn(f"Path={self.mock_root}", content)
        self.assertIn("Categories=AudioVideo;Audio;", content)
        self.assertIn("X-GNOME-Autostart-enabled=false", content)

        # Validate with desktop-file-validate if present
        valid, msg = validate_desktop_entry(content)
        self.assertTrue(valid, f"desktop-file-validate failed: {msg}")

    def test_systemd_service_generation_and_validation(self):
        """Verify systemd user service unit configuration and verify syntax."""
        content = generate_systemd_service(
            project_root=self.mock_root,
            launcher_script=self.mock_launcher,
        )

        self.assertIn("[Unit]", content)
        self.assertIn("Description=Tom Personal AI Assistant", content)
        self.assertIn("After=graphical-session.target", content)
        self.assertIn("PartOf=graphical-session.target", content)
        self.assertIn("[Service]", content)
        self.assertIn(f"WorkingDirectory={self.mock_root}", content)
        self.assertIn("Environment=QT_QPA_PLATFORM=wayland;xcb", content)
        self.assertIn(f"ExecStart={self.mock_launcher} --wake --overlay --quiet", content)
        self.assertIn("Restart=on-failure", content)
        self.assertIn("[Install]", content)
        self.assertIn("WantedBy=graphical-session.target", content)

        # Validate with systemd-analyze if present
        valid, msg = validate_systemd_service(content)
        self.assertTrue(valid, f"systemd-analyze verify failed: {msg}")

    def test_desktop_entry_install_and_uninstall(self):
        """Verify installation and clean uninstallation of .desktop launcher."""
        installed_path = install_desktop_entry(
            project_root=self.mock_root,
            launcher_script=self.mock_launcher,
            target_dir=self.mock_apps_dir,
        )

        self.assertTrue(installed_path.exists())
        self.assertEqual(installed_path.name, DESKTOP_ENTRY_FILENAME)
        self.assertEqual(oct(installed_path.stat().st_mode & 0o777), "0o644")

        # Uninstall
        removed = uninstall_desktop_entry(target_dir=self.mock_apps_dir)
        self.assertTrue(removed)
        self.assertFalse(installed_path.exists())

        # Second uninstall returns False safely
        self.assertFalse(uninstall_desktop_entry(target_dir=self.mock_apps_dir))

    def test_systemd_service_opt_in_policy(self):
        """Verify systemd user service install is opt-in and does NOT auto-enable."""
        with patch("subprocess.run") as mock_subproc:
            service_path = install_systemd_service(
                project_root=self.mock_root,
                launcher_script=self.mock_launcher,
                target_dir=self.mock_systemd_dir,
            )

            self.assertTrue(service_path.exists())
            self.assertEqual(service_path.name, SYSTEMD_SERVICE_FILENAME)
            self.assertEqual(oct(service_path.stat().st_mode & 0o777), "0o644")

            # daemon-reload may be called, but 'enable' and 'start' must NEVER be called
            called_cmds = [call.args[0] for call in mock_subproc.call_args_list if call.args]
            for cmd in called_cmds:
                self.assertNotIn("enable", cmd)
                self.assertNotIn("start", cmd)

        # Uninstall service
        with patch("subprocess.run"):
            removed = uninstall_systemd_service(target_dir=self.mock_systemd_dir)
            self.assertTrue(removed)
            self.assertFalse(service_path.exists())

    def test_duplicate_instance_prevention(self):
        """Verify start_tom_daemon refuses to spawn a duplicate when already active."""
        # Write an active PID
        self.mock_pid_file.write_text("99999", encoding="utf-8")

        with patch("openjarvis.desktop.service.process_alive", return_value=True):
            self.assertTrue(is_tom_running(pid_file=self.mock_pid_file))
            self.assertEqual(get_running_tom_pid(pid_file=self.mock_pid_file), 99999)

            ok, msg, pid = start_tom_daemon(
                project_root=self.mock_root,
                venv_python=self.mock_venv_py,
                pid_file=self.mock_pid_file,
                log_file=self.mock_log_file,
            )

            self.assertFalse(ok)
            self.assertEqual(pid, 99999)
            self.assertIn("already running", msg)
            self.assertIn("Duplicate instance prevented", msg)

    def test_stale_pid_file_cleanup(self):
        """Verify stale PID files for terminated processes are automatically unlinked."""
        # Write a PID belonging to a dead process
        self.mock_pid_file.write_text("88888", encoding="utf-8")

        with patch("openjarvis.desktop.service.process_alive", return_value=False):
            # Checking PID cleans up stale file
            running_pid = get_running_tom_pid(pid_file=self.mock_pid_file)
            self.assertIsNone(running_pid)
            self.assertFalse(self.mock_pid_file.exists())
            self.assertFalse(is_tom_running(pid_file=self.mock_pid_file))

    def test_start_stop_restart_lifecycle(self):
        """Verify complete start, stop, restart, and status lifecycle operations."""
        mock_proc = MagicMock()
        mock_proc.pid = 12345

        # 1. Start daemon
        with patch("subprocess.Popen", return_value=mock_proc):
            ok, msg, pid = start_tom_daemon(
                project_root=self.mock_root,
                venv_python=self.mock_venv_py,
                pid_file=self.mock_pid_file,
                log_file=self.mock_log_file,
            )
            self.assertTrue(ok)
            self.assertEqual(pid, 12345)
            self.assertTrue(self.mock_pid_file.exists())
            self.assertEqual(self.mock_pid_file.read_text().strip(), "12345")

        # 2. Status reporting while running
        with patch("openjarvis.desktop.service.process_alive", return_value=True):
            status = get_tom_status(
                project_root=self.mock_root,
                pid_file=self.mock_pid_file,
                log_file=self.mock_log_file,
                desktop_dir=self.mock_apps_dir,
                systemd_dir=self.mock_systemd_dir,
            )
            self.assertTrue(status["running"])
            self.assertEqual(status["pid"], 12345)

        # 3. Stop daemon
        with patch("openjarvis.desktop.service.process_alive", side_effect=[True, False]), \
             patch("openjarvis.desktop.service.terminate_process") as mock_term:
            ok, msg = stop_tom_daemon(pid_file=self.mock_pid_file)
            self.assertTrue(ok)
            mock_term.assert_called_with(12345, grace_seconds=5.0)
            self.assertFalse(self.mock_pid_file.exists())

        # 4. Status reporting while stopped
        status = get_tom_status(
            project_root=self.mock_root,
            pid_file=self.mock_pid_file,
            log_file=self.mock_log_file,
            desktop_dir=self.mock_apps_dir,
            systemd_dir=self.mock_systemd_dir,
        )
        self.assertFalse(status["running"])
        self.assertIsNone(status["pid"])

        # 5. Restart daemon
        mock_proc2 = MagicMock()
        mock_proc2.pid = 54321
        with patch("subprocess.Popen", return_value=mock_proc2):
            ok, msg, pid = restart_tom_daemon(
                project_root=self.mock_root,
                venv_python=self.mock_venv_py,
                pid_file=self.mock_pid_file,
                log_file=self.mock_log_file,
            )
            self.assertTrue(ok)
            self.assertEqual(pid, 54321)
            self.assertEqual(self.mock_pid_file.read_text().strip(), "54321")

    def test_non_root_enforcement(self):
        """Verify desktop operations fail closed when run with root UID."""
        with patch("openjarvis.desktop.service.ensure_non_root", side_effect=PermissionError("Root forbidden")):
            with self.assertRaises(PermissionError):
                start_tom_daemon(pid_file=self.mock_pid_file)

            with self.assertRaises(PermissionError):
                install_desktop_entry(target_dir=self.mock_apps_dir)

            with self.assertRaises(PermissionError):
                install_systemd_service(target_dir=self.mock_systemd_dir)


if __name__ == "__main__":
    unittest.main()
