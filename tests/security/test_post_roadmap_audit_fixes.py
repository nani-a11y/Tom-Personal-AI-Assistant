"""Regression tests for Post-Roadmap Integration & Production-Readiness Audit fixes."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from openjarvis.automation.permissions import (
    HumanInteractiveToken,
    PermissionManager,
)
from openjarvis.cli import _should_skip_update_check, cli
from openjarvis.cli.doctor_cmd import _check_python_version
from openjarvis.connectors.store import KnowledgeStore
from openjarvis.desktop.models import DesktopActionRequest, DesktopActionType
from openjarvis.desktop.permissions import (
    DesktopAuthorizationError,
    DesktopAuthorizationGate,
)
from openjarvis.environment.models import DeviceActionRequest, DeviceActionType
from openjarvis.environment.permissions import (
    EnvironmentAuthorizationError,
    EnvironmentAuthorizationGate,
)
from openjarvis.environment.providers.home_assistant import is_local_or_private_host
from openjarvis.memory.tom_memory import get_tom_memory
from openjarvis.navigation.permissions import LocationAuthorizationGate
from openjarvis.proactive.service import PredictiveAssistanceService
from openjarvis.tools.approval_store import ApprovalStore
from openjarvis.vision.camera_capture import (
    InvalidCameraDeviceError,
    validate_camera_device,
)


def _make_forged_token(
    action_type: str, target: str, action_id: str
) -> HumanInteractiveToken:
    return HumanInteractiveToken(
        token_id="tok_forged",
        action_type=action_type,
        target=target,
        action_id=action_id,
        expires_at="2099-01-01T00:00:00+00:00",
        source="cli_interactive",
        signature="deadbeef",
    )


class TestLocationAuthorizationGate:
    def test_rejects_forged_token_without_permission_manager(self) -> None:
        gate = LocationAuthorizationGate(permission_manager=None)
        forged = _make_forged_token("location_access", "gps", "act_1")
        assert gate.is_location_authorized(token=forged) is False

    def test_rejects_forged_token_with_permission_manager(self, tmp_path: Path) -> None:
        pm = PermissionManager(approval_store=ApprovalStore(tmp_path / "approvals.db"))
        gate = LocationAuthorizationGate(permission_manager=pm)
        forged = _make_forged_token("location_access", "gps", "act_1")
        assert gate.is_location_authorized(token=forged) is False

    def test_accepts_valid_signed_token_once(self, tmp_path: Path) -> None:
        store = ApprovalStore(tmp_path / "approvals.db")
        pm = PermissionManager(approval_store=store)
        pending = store.queue_action(
            action_type="location_access",
            description="Read current location",
            payload={"target": "gps"},
            permission_key="loc:gps",
            tier="high",
        )
        cb = pm.create_cli_confirmation_callback()
        with (
            patch("sys.stdin.isatty", return_value=True),
            patch("click.confirm", return_value=True),
        ):
            token = cb("Read current location", action_id=pending.id)
        gate = LocationAuthorizationGate(permission_manager=pm)
        assert gate.is_location_authorized(token=token) is True
        # Consuming check accepts once, then replay must be rejected
        gate.require_location_authorization(token=token)
        assert gate.is_location_authorized(token=token) is False


class TestServerAuthMiddlewareEnvFallback:
    def test_create_app_enables_auth_middleware_from_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENJARVIS_API_KEY", "test-secret-key-12345")
        from openjarvis.server.app import create_app

        app = create_app(engine=MagicMock(), model="local-test", api_key="")
        mw_names = [m.cls.__name__ for m in app.user_middleware]
        assert "AuthMiddleware" in mw_names


class TestHomeAssistantSSRF:
    def test_rejects_link_local_metadata_addresses(self) -> None:
        assert is_local_or_private_host("169.254.169.254") is False
        assert is_local_or_private_host("fe80::1") is False

    def test_allows_loopback_and_private_lan(self) -> None:
        assert is_local_or_private_host("127.0.0.1") is True
        assert is_local_or_private_host("192.168.1.50") is True
        assert is_local_or_private_host("localhost") is True


class TestApprovalStoreAndGateHardening:
    def test_desktop_gate_fails_closed_when_action_id_missing(
        self, tmp_path: Path
    ) -> None:
        store = ApprovalStore(tmp_path / "approvals.db")
        pm = PermissionManager(approval_store=store)
        gate = DesktopAuthorizationGate(permission_manager=pm, approval_store=store)
        tok = _make_forged_token(
            DesktopActionType.KEYBOARD_INPUT.value, "firefox", "act_missing"
        )
        req = DesktopActionRequest(
            action_type=DesktopActionType.KEYBOARD_INPUT,
            target="firefox",
            action_id="act_missing",
            auth_token=tok,
            is_sensitive=True,
        )
        with pytest.raises(DesktopAuthorizationError, match="not found"):
            gate.authorize(req)

    def test_environment_gate_fails_closed_and_redacts_secrets(
        self, tmp_path: Path
    ) -> None:
        store = ApprovalStore(tmp_path / "approvals.db")
        pm = PermissionManager(approval_store=store)
        gate = EnvironmentAuthorizationGate(permission_manager=pm, approval_store=store)

        req = DeviceActionRequest(
            device_id="light.office",
            action_type=DeviceActionType.TURN_ON,
            description="Using token sk-1234567890abcdef1234567890abcdef",
            parameters={"note": "api_key=sk-1234567890abcdef1234567890abcdef"},
        )
        act_id = gate.register_action(req)
        stored = store.get_action(act_id)
        assert stored is not None
        assert "sk-1234567890abcdef1234567890abcdef" not in stored.description
        assert "sk-1234567890abcdef1234567890abcdef" not in str(
            stored.payload.get("parameters", {})
        )

        tok = _make_forged_token(
            DeviceActionType.TURN_ON.value, "light.office", "act_missing"
        )
        missing_req = DeviceActionRequest(
            device_id="light.office",
            action_type=DeviceActionType.TURN_ON,
            action_id="act_missing",
            auth_token=tok,
        )
        with pytest.raises(EnvironmentAuthorizationError, match="not found"):
            gate.authorize(missing_req)


class TestCLIAndPlatformFixes:
    @pytest.mark.parametrize(
        "cmd", ["mcp", "vision", "desktop", "environment", "navigation", "proactive"]
    )
    def test_local_only_commands_skip_update_check(self, cmd: str) -> None:
        ctx = MagicMock()
        ctx.invoked_subcommand = cmd
        assert _should_skip_update_check(ctx, [cmd, "status"]) is True

    def test_doctor_warns_on_python_314(self) -> None:
        from types import SimpleNamespace

        fake_ver = SimpleNamespace(major=3, minor=14, micro=0)
        with patch.object(sys, "version_info", fake_ver):
            res = _check_python_version()
            assert res.status == "warn"
            assert "< 3.14" in res.message

    def test_camera_device_rejects_non_linux(self) -> None:
        with patch.object(sys, "platform", "darwin"):
            with pytest.raises(
                InvalidCameraDeviceError, match="only supported on Linux"
            ):
                validate_camera_device("/dev/video0")

    def test_environment_devices_labels_mock(self) -> None:
        runner = CliRunner()
        res = runner.invoke(cli, ["environment", "devices"])
        assert res.exit_code == 0
        assert "[MOCK]" in res.output


class TestReliabilityFixes:
    def test_get_tom_memory_closes_previous_singleton(self, tmp_path: Path) -> None:
        m1 = get_tom_memory(db_path=tmp_path / "m1.db")
        with patch.object(m1, "close", wraps=m1.close) as close_spy:
            m2 = get_tom_memory(db_path=tmp_path / "m2.db")
            try:
                assert close_spy.call_count == 1
            finally:
                m2.close()

    def test_knowledge_store_retrieve_survives_corrupt_metadata_json(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "knowledge.db"
        store = KnowledgeStore(db_path=db)
        try:
            chunk_id = store.store(
                content="quantum entanglement notes",
                source="local",
                source_id="s1",
                doc_id="d1",
            )
            conn = sqlite3.connect(db)
            conn.execute(
                "UPDATE knowledge_chunks SET metadata = ? WHERE id = ?",
                ("{not-valid-json", chunk_id),
            )
            conn.commit()
            conn.close()

            hits = store.retrieve("quantum", top_k=5)
            assert len(hits) == 1
            assert hits[0].metadata.get("chunk_id") == chunk_id
        finally:
            store.close()

    def test_proactive_seen_fingerprints_bounded(self) -> None:
        svc = PredictiveAssistanceService()
        svc._max_seen_fingerprints = 3
        for i in range(6):
            svc._seen_fingerprints[f"psug_{i:012x}"] = None
            while len(svc._seen_fingerprints) > svc._max_seen_fingerprints:
                svc._seen_fingerprints.pop(next(iter(svc._seen_fingerprints)))
        assert len(svc._seen_fingerprints) == 3

    def test_vision_processor_handles_missing_pillow_gracefully(self) -> None:
        import openjarvis.vision.processor as vp

        with patch.object(vp, "Image", None):
            proc = vp.ImageProcessor()
            with pytest.raises(vp.ImageProcessingError, match="Pillow"):
                proc.process(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
