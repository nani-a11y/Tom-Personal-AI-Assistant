"""CLI integration tests for ``jarvis desktop`` (Phase 10)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from openjarvis.cli import cli
from openjarvis.desktop.control_service import DesktopControlStatus, SafeWindowSummary


class TestDesktopCLI:
    """Verify ``jarvis desktop`` read-only commands and non-TTY fail-closed gating."""

    def test_status_text_and_json(self):
        runner = CliRunner()
        mock_svc = MagicMock()
        mock_svc.status.return_value = DesktopControlStatus(
            platform="linux",
            session_type="wayland",
            backend_name="mock_input",
            backend_available=True,
            supports_native_wayland=False,
            window_switching_supported=False,
            rate_limit_rpm=20,
            max_type_text_chars=500,
            limitations=("Wayland restricts arbitrary window switching.",),
        )

        with patch("openjarvis.cli.desktop_cmd._make_service", return_value=mock_svc):
            r_txt = runner.invoke(cli, ["desktop", "status"])
            assert r_txt.exit_code == 0
            assert "wayland" in r_txt.output
            assert "20 ops/min" in r_txt.output

            r_json = runner.invoke(cli, ["desktop", "status", "--json"])
            assert r_json.exit_code == 0
            data = json.loads(r_json.output)
            assert data["session_type"] == "wayland"
            assert data["window_switching_supported"] is False

    def test_windows_json_output(self):
        runner = CliRunner()
        mock_svc = MagicMock()
        mock_svc.list_windows.return_value = [
            SafeWindowSummary(
                app_name="gedit",
                window_name="notes.txt",
                window_name_untrusted=(
                    '<untrusted_content source="tom_desktop_window" '
                    'type="window_title">\nnotes.txt\n</untrusted_content>'
                ),
                is_active=True,
                is_focused=True,
            )
        ]

        with patch("openjarvis.cli.desktop_cmd._make_service", return_value=mock_svc):
            res = runner.invoke(cli, ["desktop", "windows", "--json"])
            assert res.exit_code == 0
            data = json.loads(res.output)
            assert data[0]["app_name"] == "gedit"
            assert data[0]["is_active"] is True
            assert "<untrusted_content" in data[0]["window_name_untrusted"]

    def test_mutating_commands_fail_closed_in_non_tty(self):
        runner = CliRunner()
        for args in (
            ["desktop", "click", "notes.txt", "10", "20"],
            ["desktop", "type", "notes.txt", "hello"],
            ["desktop", "switch-window", "notes.txt"],
        ):
            res = runner.invoke(cli, args)
            assert res.exit_code != 0
            assert "TTY confirmation" in res.output
