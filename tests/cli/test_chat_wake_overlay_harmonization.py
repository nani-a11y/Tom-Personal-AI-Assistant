"""Tests for Phase 13.5 Step 1: CLI & Launch Harmonization.

Verifies:
1. Harmonization of --wake, --overlay, --no-audio-feedback, --daemon, and --quiet.
2. Argument conflict validation (e.g. daemon without wake/overlay, daemon with pick-model).
3. Detached background daemon spawning and PID recording.
4. Terminal output suppression in quiet/daemon modes while preserving error logging.
5. run_tom.sh argument forwarding across voice, text, wake, overlay, daemon, and help modes.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest import mock
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from openjarvis.cli.chat_cmd import chat
from openjarvis.core.config import JarvisConfig


class TestCliOptionsAndHarmonization:
    """Test Click options, flag harmonization, and conflict validation."""

    def test_cli_options_registered(self) -> None:
        """Verify all new and harmonized options appear in help output."""
        result = CliRunner().invoke(chat, ["--help"])
        assert result.exit_code == 0
        assert "--wake" in result.output
        assert "--overlay" in result.output
        assert "--no-audio-feedback" in result.output
        assert "--daemon" in result.output
        assert "-d" in result.output
        assert "--quiet" in result.output
        assert "-q" in result.output

    def test_daemon_without_wake_or_overlay_raises_error(self) -> None:
        """Daemon mode without wake or overlay must fail because text chat requires stdin."""
        result = CliRunner().invoke(chat, ["--daemon"])
        assert result.exit_code != 0
        assert "requires --wake or --overlay" in result.output

    def test_daemon_with_pick_model_raises_error(self) -> None:
        """Daemon mode cannot prompt for interactive model picking."""
        result = CliRunner().invoke(chat, ["--daemon", "--wake", "--pick-model"])
        assert result.exit_code != 0
        assert "--pick-model cannot be used with --daemon" in result.output

    def test_overlay_auto_enables_wake_mode(self) -> None:
        """Passing --overlay without --wake must auto-enable wake_mode."""
        config = JarvisConfig()
        config.intelligence.default_model = "test-model"

        mock_app = MagicMock()
        mock_app.exec.return_value = 0
        mock_qt_widgets = MagicMock()
        mock_qt_widgets.QApplication.return_value = mock_app
        mock_qt_widgets.QApplication.instance.return_value = mock_app
        mock_qt_core = MagicMock()
        mock_overlay_mod = MagicMock()

        with (
            patch("openjarvis.security.root_check.check_and_exit_if_root"),
            patch("openjarvis.cli.chat_cmd.load_config", return_value=config),
            patch("openjarvis.engine.get_engine") as mock_engine,
            patch("openjarvis.cli._model_switch.resolve_chat_cli_model", return_value="test-model"),
            patch("openjarvis.security.setup_security") as mock_sec,
            patch("openjarvis.speech.audio_stream.AudioStreamManager") as mock_audio_mgr,
            patch("openjarvis.speech.wakeword.WakeWordDetector"),
            patch("openjarvis.speech.interruption.InterruptionMonitor"),
            patch("openjarvis.speech.state_machine.TomVoiceStateMachine") as mock_sm,
            patch("openjarvis.cli._voice_chat.VoiceSession"),
            patch.dict(
                "sys.modules",
                {
                    "PyQt6.QtWidgets": mock_qt_widgets,
                    "PyQt6.QtCore": mock_qt_core,
                    "openjarvis.ui.wake_overlay": mock_overlay_mod,
                },
            ),
        ):
            mock_sec.return_value.engine = MagicMock()
            mock_engine.return_value = ("mock", MagicMock())
            mock_audio_mgr.return_value.__enter__.return_value = MagicMock()

            result = CliRunner().invoke(chat, ["--overlay", "--skip-runtime-panel"])
            # Assert state machine was initialized, proving wake_mode was auto-enabled
            assert mock_sm.called
            assert mock_overlay_mod.FloatingWakeOverlay.called

    def test_no_audio_feedback_passes_wake_ack_none(self) -> None:
        """Passing --no-audio-feedback sets wake_ack='none' in TomVoiceStateMachine."""
        config = JarvisConfig()
        config.intelligence.default_model = "test-model"
        config.speech.voice_wake_ack = "tone"

        with (
            patch("openjarvis.security.root_check.check_and_exit_if_root"),
            patch("openjarvis.cli.chat_cmd.load_config", return_value=config),
            patch("openjarvis.engine.get_engine") as mock_engine,
            patch("openjarvis.cli._model_switch.resolve_chat_cli_model", return_value="test-model"),
            patch("openjarvis.security.setup_security") as mock_sec,
            patch("openjarvis.speech.audio_stream.AudioStreamManager") as mock_audio_mgr,
            patch("openjarvis.speech.wakeword.WakeWordDetector"),
            patch("openjarvis.speech.interruption.InterruptionMonitor"),
            patch("openjarvis.speech.state_machine.TomVoiceStateMachine") as mock_sm,
            patch("openjarvis.cli._voice_chat.VoiceSession"),
        ):
            mock_sec.return_value.engine = MagicMock()
            mock_engine.return_value = ("mock", MagicMock())
            mock_audio_mgr.return_value.__enter__.return_value = MagicMock()
            mock_sm.return_value.start.side_effect = KeyboardInterrupt()

            result = CliRunner().invoke(chat, ["--wake", "--no-audio-feedback", "--skip-runtime-panel"])
            assert mock_sm.called
            _, kwargs = mock_sm.call_args
            assert kwargs.get("wake_ack") == "none"

    def test_daemon_parent_spawns_detached_process(self, tmp_path: Path) -> None:
        """--daemon from parent process spawns detached child and writes PID file."""
        config = JarvisConfig()
        mock_proc = MagicMock()
        mock_proc.pid = 98765

        with (
            patch("openjarvis.security.root_check.check_and_exit_if_root"),
            patch("openjarvis.core.config.DEFAULT_CONFIG_DIR", tmp_path),
            patch("subprocess.Popen", return_value=mock_proc) as mock_popen,
        ):
            result = CliRunner().invoke(chat, ["--wake", "--daemon"])
            assert result.exit_code == 0
            assert "Tom hands-free wake daemon started" in result.output
            assert "98765" in result.output
            assert mock_popen.called

            # Check that child was invoked with _OPENJARVIS_DAEMON_CHILD=1
            _, popen_kwargs = mock_popen.call_args
            assert popen_kwargs["env"].get("_OPENJARVIS_DAEMON_CHILD") == "1"
            assert popen_kwargs.get("start_new_session") is True

            # Verify PID file wrote PID
            pid_file = tmp_path / "tom_voice.pid"
            assert pid_file.exists()
            assert pid_file.read_text().strip() == "98765"

    def test_daemon_duplicate_prevention(self, tmp_path: Path) -> None:
        """--daemon refuses to spawn a duplicate when a daemon is already active."""
        pid_file = tmp_path / "tom_voice.pid"
        pid_file.write_text("77777")

        with (
            patch("openjarvis.security.root_check.check_and_exit_if_root"),
            patch("openjarvis.core.config.DEFAULT_CONFIG_DIR", tmp_path),
            patch("openjarvis.desktop.service.process_alive", return_value=True),
            patch("subprocess.Popen") as mock_popen,
        ):
            result = CliRunner().invoke(chat, ["--wake", "--daemon"])
            assert result.exit_code == 0
            assert "already running" in result.output
            assert "Duplicate instance" in result.output
            assert not mock_popen.called

    def test_quiet_mode_suppresses_console_output_while_logging(self) -> None:
        """In quiet mode, console prints are suppressed but log entries are preserved."""
        config = JarvisConfig()
        config.intelligence.default_model = "test-model"

        with (
            patch("openjarvis.security.root_check.check_and_exit_if_root"),
            patch("openjarvis.cli.chat_cmd.load_config", return_value=config),
            patch("openjarvis.engine.get_engine") as mock_engine,
            patch("openjarvis.cli._model_switch.resolve_chat_cli_model", return_value="test-model"),
            patch("openjarvis.security.setup_security") as mock_sec,
            patch("openjarvis.speech.audio_stream.AudioStreamManager") as mock_audio_mgr,
            patch("openjarvis.speech.wakeword.WakeWordDetector"),
            patch("openjarvis.speech.interruption.InterruptionMonitor"),
            patch("openjarvis.speech.state_machine.TomVoiceStateMachine") as mock_sm,
            patch("openjarvis.cli._voice_chat.VoiceSession"),
            patch("openjarvis.cli.chat_cmd.logger") as mock_logger,
        ):
            mock_sec.return_value.engine = MagicMock()
            mock_engine.return_value = ("mock", MagicMock())
            mock_audio_mgr.return_value.__enter__.return_value = MagicMock()
            mock_sm.return_value.start.side_effect = KeyboardInterrupt()

            result = CliRunner().invoke(chat, ["--wake", "--quiet", "--skip-runtime-panel"])
            # State banner and listening prompt should be suppressed
            assert "Tom Continuous Hands-Free Voice Mode Active" not in result.output

            # Test callbacks directly
            _, kwargs = mock_sm.call_args
            on_user_tx = kwargs["on_transcript"]
            on_bot_resp = kwargs["on_response"]

            on_user_tx("hello tom")
            mock_logger.info.assert_any_call("Voice Input: %s", "hello tom")

            on_bot_resp("hello boss")
            mock_logger.info.assert_any_call("Tom Response: %s", "hello boss")


class TestRunTomLauncherScript:
    """Test run_tom.sh argument forwarding across invocation modes."""

    repo_root = Path(__file__).resolve().parents[2]
    launcher_path = repo_root / "run_tom.sh"

    def test_launcher_bash_syntax_valid(self) -> None:
        """run_tom.sh must pass bash -n syntax verification."""
        proc = subprocess.run(["bash", "-n", str(self.launcher_path)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr

    def test_run_tom_sh_help_flag_forwarding(self) -> None:
        """run_tom.sh --help must forward --help to openjarvis.cli chat without crashing."""
        proc = subprocess.run(
            [str(self.launcher_path), "--help"],
            capture_output=True,
            text=True,
            cwd=str(self.repo_root),
        )
        assert proc.returncode == 0
        assert "--wake" in proc.stdout
        assert "--overlay" in proc.stdout
        assert "--no-audio-feedback" in proc.stdout
        assert "--daemon" in proc.stdout

    def test_run_tom_sh_status_subcommand(self) -> None:
        """run_tom.sh status executes cleanly and outputs formatted diagnostic status."""
        proc = subprocess.run(
            [str(self.launcher_path), "status"],
            capture_output=True,
            text=True,
            cwd=str(self.repo_root),
        )
        assert proc.returncode == 0
        assert "Tom Personal AI Assistant - Desktop & Service Status" in proc.stdout
        assert "Desktop Launcher:" in proc.stdout
        assert "systemd Service:" in proc.stdout

    def test_run_tom_sh_stop_when_not_running(self) -> None:
        """run_tom.sh stop reports gracefully if no daemon is running."""
        proc = subprocess.run(
            [str(self.launcher_path), "stop"],
            capture_output=True,
            text=True,
            cwd=str(self.repo_root),
        )
        # Should inform that Tom is not currently running
        assert "Tom voice assistant is not currently running" in proc.stdout or proc.returncode == 0

    def test_run_tom_sh_daemon_conflict_validation(self) -> None:
        """run_tom.sh --text --daemon must fail validation because text mode cannot run as daemon."""
        proc = subprocess.run(
            [str(self.launcher_path), "--text", "--daemon"],
            capture_output=True,
            text=True,
            cwd=str(self.repo_root),
        )
        assert proc.returncode != 0
        assert "requires --wake or --overlay" in proc.stderr
