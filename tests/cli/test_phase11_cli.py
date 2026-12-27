"""CLI integration tests for Phase 11 (environment, navigation, proactive)."""

from __future__ import annotations

import json

from click.testing import CliRunner

from openjarvis.cli import cli


class TestPhase11CLI:
    """Verify lazy CLI groups, JSON output, missing-dataset honesty, and TTY gates."""

    def test_environment_status_and_non_tty_action_denied(self):
        runner = CliRunner()
        res = runner.invoke(cli, ["environment", "status", "--json"])
        assert res.exit_code == 0
        data = json.loads(res.output)
        assert data["cloud_fallback"] is False
        assert isinstance(data["providers"], list)

        res_act = runner.invoke(cli, ["environment", "action", "light.desk", "turn_on"])
        assert res_act.exit_code != 0
        assert "TTY confirmation" in res_act.output

    def test_navigation_status_and_bad_coordinates(self, monkeypatch):
        monkeypatch.delenv("OPENJARVIS_MAP_DATASET_PATH", raising=False)
        monkeypatch.delenv("OPENJARVIS_ROUTING_URL", raising=False)
        runner = CliRunner()

        res = runner.invoke(cli, ["navigation", "status", "--json"])
        assert res.exit_code == 0
        data = json.loads(res.output)
        assert data["available"] is False
        assert data["cloud_fallback"] is False

        res_bad = runner.invoke(cli, ["navigation", "route", "999,0", "10,10"])
        assert res_bad.exit_code != 0
        assert "out of range" in res_bad.output.lower()

        res_missing = runner.invoke(
            cli, ["navigation", "route", "12.9,77.6", "13.0,77.7"]
        )
        assert res_missing.exit_code != 0

    def test_environment_devices_inspect_and_status(self):
        runner = CliRunner()
        res_txt = runner.invoke(cli, ["environment", "status"])
        assert res_txt.exit_code == 0
        assert "Mock" in res_txt.output or "mock_provider" in res_txt.output

        res_devs = runner.invoke(cli, ["environment", "devices", "--json"])
        assert res_devs.exit_code == 0
        devs = json.loads(res_devs.output)
        assert isinstance(devs, list)
        if devs:
            assert "device_id" in devs[0]
            res_insp = runner.invoke(
                cli, ["environment", "inspect", devs[0]["device_id"], "--json"]
            )
            assert res_insp.exit_code == 0
            insp = json.loads(res_insp.output)
            assert insp["device_id"] == devs[0]["device_id"]

    def test_navigation_nan_and_mock_route(self):
        from unittest.mock import patch

        from openjarvis.navigation.mock_provider import MockNavigationProvider
        from openjarvis.navigation.service import NavigationService

        runner = CliRunner()
        res_nan = runner.invoke(cli, ["navigation", "route", "nan,0", "10,10"])
        assert res_nan.exit_code != 0
        assert "finite" in res_nan.output.lower()

        mock_svc = NavigationService(provider=MockNavigationProvider())
        with patch(
            "openjarvis.cli.navigation_cmd._make_service", return_value=mock_svc
        ):
            res_ok = runner.invoke(
                cli,
                ["navigation", "route", "12.9,77.6", "13.0,77.7", "--json"],
            )
            assert res_ok.exit_code == 0
            data = json.loads(res_ok.output)
            assert "distance_meters" in data
            assert "duration_seconds" in data

    def test_proactive_status_json(self):
        runner = CliRunner()
        res = runner.invoke(cli, ["proactive", "status", "--json"])
        assert res.exit_code == 0
        data = json.loads(res.output)
        assert data["autonomous_execution_enabled"] is False
        assert "memory" not in data["enabled_sources"]
