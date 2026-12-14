"""Tests for Stage 12.5: Security Hardening Playbooks & Verification.

Validates:
1. Strict non-root enforcement across all playbook operations.
2. Safe playbook generation synthesizing findings from permissions, network, credentials, and CVEs.
3. Pre-execution checks: file existence, workspace boundary containment, and symlink protection.
4. Mandatory explicit human approval: execution blocked without affirmative consent.
5. Automated post-change verification of file mode restrictions.
6. Audit logging of all hardening lifecycle events.
7. Cooperative cancellation support.
8. Safety bridge allowlist enforcement and specialist tool execution.
9. IntentRouter classification and TomOrchestrator dispatch.
"""

from __future__ import annotations

import os
from pathlib import Path
import stat
from unittest.mock import MagicMock, patch

import pytest

from openjarvis.automation.permissions import HumanInteractiveToken
from openjarvis.core.types import Role
from openjarvis.orchestration.agents.security_agent import TomSecurityAgent
from openjarvis.orchestration.orchestrator import TomOrchestrator
from openjarvis.orchestration.router import IntentRouter, IntentType
from openjarvis.orchestration.safety_bridge import (
    AGENT_TOOL_ALLOWLIST,
    verify_specialist_tool_allowed,
)
from openjarvis.security.audit import AuditLogger
from openjarvis.security.audit_service import SecurityAuditService
from openjarvis.security.playbooks import (
    HardeningPlaybook,
    HardeningPlaybookService,
    PlaybookStatus,
    PlaybookStep,
    PostVerification,
    PreCheck,
    StepStatus,
)
from openjarvis.security.root_check import ensure_non_root
from openjarvis.security.types import ThreatLevel
from openjarvis.speech.interruption import CancellationToken


# ==============================================================================
# 1. Non-Root Enforcement
# ==============================================================================

class TestNonRootEnforcement:
    def test_playbook_service_rejects_root_on_init(self):
        with patch("os.geteuid", return_value=0):
            with pytest.raises(PermissionError, match="root/superuser privileges is strictly prohibited"):
                HardeningPlaybookService()

    def test_generate_playbook_rejects_root(self, tmp_path):
        service = HardeningPlaybookService()
        with patch("os.geteuid", return_value=0):
            with pytest.raises(PermissionError, match="root/superuser privileges is strictly prohibited"):
                service.generate_playbook(workspace_dir=tmp_path)

    def test_execute_playbook_rejects_root(self, tmp_path):
        service = HardeningPlaybookService()
        dummy_pb = HardeningPlaybook(
            playbook_id="pb-test",
            title="Test",
            created_at="",
            workspace=str(tmp_path),
            steps=[],
        )
        with patch("os.geteuid", return_value=0):
            with pytest.raises(PermissionError, match="root/superuser privileges is strictly prohibited"):
                service.execute_playbook(dummy_pb, workspace_dir=tmp_path)


# ==============================================================================
# 2. Playbook Generation
# ==============================================================================

class TestPlaybookGeneration:
    def test_generate_playbook_from_audit_findings(self, tmp_path):
        service = HardeningPlaybookService()

        # Mock comprehensive audit report
        mock_audit = {
            "ports_audit": {
                "listening_sockets": [
                    {"proto": "tcp", "ip": "0.0.0.0", "port": 8080, "scope": "public", "process": "dev_web"}
                ]
            },
            "permissions_audit": {
                "exposed_private_keys": [
                    {"path": "id_rsa", "permissions": "0644", "risk": "Exposed private key"}
                ],
                "world_writable_files": [
                    {"path": "deploy.sh", "permissions": "0777", "type": "script", "risk": "World-writable executable"}
                ],
            },
            "credentials_audit": {
                "findings": [
                    {"file": "config.json", "line_number": 12, "credential_type": "OpenAI API Key"}
                ]
            },
            "cve_audit": {
                "vulnerable_packages": [
                    {
                        "package": "requests",
                        "version": "2.28.0",
                        "remediation": "pip install --upgrade requests",
                        "cves": [{"cve_id": "CVE-2023-32681"}],
                    }
                ]
            },
        }

        playbook = service.generate_playbook(workspace_dir=tmp_path, audit_report=mock_audit)

        assert isinstance(playbook, HardeningPlaybook)
        assert len(playbook.steps) == 5
        assert playbook.status == PlaybookStatus.AWAITING_APPROVAL

        # Key hardening step
        key_step = next(s for s in playbook.steps if s.target == "id_rsa")
        assert key_step.automated is True
        assert key_step.target_mode == 0o600
        assert key_step.command == "chmod 600 id_rsa"
        assert len(key_step.pre_checks) >= 2
        assert key_step.post_verification is not None

        # Script hardening step
        script_step = next(s for s in playbook.steps if s.target == "deploy.sh")
        assert script_step.automated is True
        assert script_step.target_mode == 0o755
        assert script_step.command == "chmod 0755 deploy.sh"

        # Network rebind step (manual for boss)
        net_step = next(s for s in playbook.steps if "8080" in s.target)
        assert net_step.automated is False
        assert "127.0.0.1" in net_step.description

        # Credential quarantine step (manual for boss)
        cred_step = next(s for s in playbook.steps if "config.json" in s.target)
        assert cred_step.automated is False

        # CVE upgrade step (manual for boss)
        cve_step = next(s for s in playbook.steps if s.target == "requests")
        assert cve_step.automated is False
        assert "pip install --upgrade requests" in cve_step.command


# ==============================================================================
# 3. Pre-Checks & Boundary Safeguards
# ==============================================================================

class TestPreChecksAndSafeguards:
    def test_pre_check_fails_if_file_does_not_exist(self, tmp_path):
        service = HardeningPlaybookService()
        step = PlaybookStep(
            step_id="step_1",
            title="Chmod Missing File",
            category="permissions",
            severity=ThreatLevel.HIGH,
            description="Test",
            action_type="chmod_file",
            target="nonexistent.sh",
            command="chmod 755 nonexistent.sh",
            automated=True,
            target_mode=0o755,
        )

        passed, err = service.run_pre_checks(step, tmp_path)
        assert passed is False
        assert "does not exist" in err

    def test_pre_check_fails_if_target_escapes_workspace(self, tmp_path):
        service = HardeningPlaybookService()
        outside_file = tmp_path.parent / "outside_target.txt"
        outside_file.write_text("sensitive", encoding="utf-8")

        step = PlaybookStep(
            step_id="step_escape",
            title="Chmod Escape",
            category="permissions",
            severity=ThreatLevel.HIGH,
            description="Test",
            action_type="chmod_file",
            target=str(outside_file),
            command=f"chmod 600 {outside_file}",
            automated=True,
            target_mode=0o600,
        )

        ws_dir = tmp_path / "workspace"
        ws_dir.mkdir()

        passed, err = service.run_pre_checks(step, ws_dir)
        assert passed is False
        assert "escapes workspace boundary" in err

    def test_pre_check_fails_on_symlink_escape(self, tmp_path):
        service = HardeningPlaybookService()
        ws_dir = tmp_path / "workspace"
        ws_dir.mkdir()

        outside_secret = tmp_path / "secret.env"
        outside_secret.write_text("SECRET=123", encoding="utf-8")

        # Symlink inside workspace pointing outside
        symlink_path = ws_dir / "symlink_escape.env"
        symlink_path.symlink_to(outside_secret)

        step = PlaybookStep(
            step_id="step_symlink",
            title="Symlink Chmod",
            category="permissions",
            severity=ThreatLevel.HIGH,
            description="Test",
            action_type="chmod_file",
            target="symlink_escape.env",
            command="chmod 600 symlink_escape.env",
            automated=True,
            target_mode=0o600,
        )

        passed, err = service.run_pre_checks(step, ws_dir)
        assert passed is False
        assert "escapes workspace boundary" in err or "outside workspace boundary" in err


# ==============================================================================
# 4. Mandatory Human Approval Gate
# ==============================================================================

class TestHumanApprovalGate:
    def test_execution_blocked_without_human_approval(self, tmp_path):
        service = HardeningPlaybookService()
        target_file = tmp_path / "insecure_key"
        target_file.write_text("KEY_DATA", encoding="utf-8")
        target_file.chmod(0o644)

        step = PlaybookStep(
            step_id="step_key",
            title="Secure Key",
            category="permissions",
            severity=ThreatLevel.CRITICAL,
            description="Secure key",
            action_type="chmod_file",
            target="insecure_key",
            command="chmod 600 insecure_key",
            automated=True,
            target_mode=0o600,
            post_verification=PostVerification(
                name="verify_0600",
                description="Verify 0600",
                target="insecure_key",
                expected_condition="0600",
            ),
        )
        playbook = HardeningPlaybook(
            playbook_id="pb-1",
            title="Test",
            created_at="",
            workspace=str(tmp_path),
            steps=[step],
        )

        # Confirm callback returns False (human denies)
        res = service.execute_playbook_step(
            playbook=playbook,
            step_id="step_key",
            workspace_dir=tmp_path,
            confirm_callback=lambda _: False,
        )

        assert res["success"] is False
        assert res["status"] == StepStatus.REJECTED.value
        # Ensure permissions were NOT modified!
        assert stat.S_IMODE(target_file.stat().st_mode) == 0o644

    def test_execution_proceeds_with_affirmative_approval(self, tmp_path):
        service = HardeningPlaybookService()
        target_file = tmp_path / "insecure_key"
        target_file.write_text("KEY_DATA", encoding="utf-8")
        target_file.chmod(0o644)

        step = PlaybookStep(
            step_id="step_key",
            title="Secure Key",
            category="permissions",
            severity=ThreatLevel.CRITICAL,
            description="Secure key",
            action_type="chmod_file",
            target="insecure_key",
            command="chmod 600 insecure_key",
            automated=True,
            target_mode=0o600,
            post_verification=PostVerification(
                name="verify_0600",
                description="Verify 0600",
                target="insecure_key",
                expected_condition="0600",
            ),
        )
        playbook = HardeningPlaybook(
            playbook_id="pb-1",
            title="Test",
            created_at="",
            workspace=str(tmp_path),
            steps=[step],
        )

        # Confirm callback returns True (human approves)
        res = service.execute_playbook_step(
            playbook=playbook,
            step_id="step_key",
            workspace_dir=tmp_path,
            confirm_callback=lambda prompt: "Secure Key" in prompt and True,
        )

        assert res["success"] is True
        assert res["status"] == StepStatus.VERIFIED.value
        # Ensure permissions were properly tightened to 0600!
        assert stat.S_IMODE(target_file.stat().st_mode) == 0o600


# ==============================================================================
# 5. Full Playbook Execution & Verification
# ==============================================================================

class TestFullPlaybookExecution:
    def test_execute_entire_playbook_with_mixed_steps(self, tmp_path):
        ws_dir = tmp_path / "workspace"
        ws_dir.mkdir()

        # Step 1: Automated file
        key_file = ws_dir / "id_ed25519"
        key_file.write_text("PRIV", encoding="utf-8")
        key_file.chmod(0o644)

        # Step 2: Automated script
        script_file = ws_dir / "build.sh"
        script_file.write_text("#!/bin/bash\nexit 0", encoding="utf-8")
        script_file.chmod(0o777)

        service = HardeningPlaybookService()
        mock_audit = {
            "ports_audit": {"listening_sockets": []},
            "permissions_audit": {
                "exposed_private_keys": [{"path": "id_ed25519", "permissions": "0644"}],
                "world_writable_files": [{"path": "build.sh", "permissions": "0777", "type": "script"}],
            },
            "credentials_audit": {"findings": []},
            "cve_audit": {
                "vulnerable_packages": [
                    {"package": "pyyaml", "version": "5.3", "remediation": "pip install --upgrade pyyaml", "cves": []}
                ]
            },
        }

        playbook = service.generate_playbook(workspace_dir=ws_dir, audit_report=mock_audit)
        assert len(playbook.steps) == 3

        # Execute playbook with approval callback
        executed_pb = service.execute_playbook(
            playbook=playbook,
            workspace_dir=ws_dir,
            confirm_callback=lambda _: True,
        )

        assert executed_pb.status == PlaybookStatus.COMPLETED
        assert stat.S_IMODE(key_file.stat().st_mode) == 0o600
        assert stat.S_IMODE(script_file.stat().st_mode) == 0o755
        assert "Security Hardening Playbook" in executed_pb.summary
        assert "[VERIFIED]" in executed_pb.summary


# ==============================================================================
# 6. Audit Logging
# ==============================================================================

class TestAuditLoggingIntegration:
    def test_audit_events_recorded_during_hardening(self, tmp_path):
        mock_audit_logger = MagicMock(spec=AuditLogger)
        service = HardeningPlaybookService(audit_logger=mock_audit_logger)

        key_file = tmp_path / "id_rsa"
        key_file.write_text("KEY", encoding="utf-8")
        key_file.chmod(0o644)

        step = PlaybookStep(
            step_id="step_log",
            title="Log Test",
            category="permissions",
            severity=ThreatLevel.HIGH,
            description="Test",
            action_type="chmod_file",
            target="id_rsa",
            command="chmod 600 id_rsa",
            automated=True,
            target_mode=0o600,
            post_verification=PostVerification(
                name="verify_0600",
                description="Verify",
                target="id_rsa",
                expected_condition="0600",
            ),
        )
        playbook = HardeningPlaybook(
            playbook_id="pb-audit",
            title="Audit Test",
            created_at="",
            workspace=str(tmp_path),
            steps=[step],
        )

        service.execute_playbook_step(
            playbook=playbook,
            step_id="step_log",
            workspace_dir=tmp_path,
            confirm_callback=lambda _: True,
        )

        # Verify audit event was logged
        assert mock_audit_logger.log.called is True
        event = mock_audit_logger.log.call_args[0][0]
        assert "step_verified" in event.action_taken


# ==============================================================================
# 7. Cancellation Enforcement
# ==============================================================================

class TestCancellationEnforcement:
    def test_cancellation_halts_playbook_generation(self, tmp_path):
        service = HardeningPlaybookService()
        token = CancellationToken()
        token.cancel()

        playbook = service.generate_playbook(workspace_dir=tmp_path, cancellation_token=token)
        assert playbook.status == PlaybookStatus.CANCELLED
        assert len(playbook.steps) == 0

    def test_cancellation_halts_playbook_execution(self, tmp_path):
        service = HardeningPlaybookService()
        token = CancellationToken()
        token.cancel()

        step = PlaybookStep(
            step_id="step_cancel",
            title="Cancel Test",
            category="permissions",
            severity=ThreatLevel.HIGH,
            description="Test",
            action_type="chmod_file",
            target="test.txt",
            command="chmod 600 test.txt",
            automated=True,
            target_mode=0o600,
        )
        playbook = HardeningPlaybook(
            playbook_id="pb-cancel",
            title="Cancel Test",
            created_at="",
            workspace=str(tmp_path),
            steps=[step],
        )

        res = service.execute_playbook_step(
            playbook=playbook,
            step_id="step_cancel",
            workspace_dir=tmp_path,
            cancellation_token=token,
        )
        assert res["success"] is False
        assert "cancelled" in res["message"].lower()


# ==============================================================================
# 8. Tool Execution & Safety Bridge
# ==============================================================================

class TestSecurityAgentToolsStage12_5:
    def test_safety_bridge_allows_playbook_tools(self):
        assert "generate_hardening_playbook" in AGENT_TOOL_ALLOWLIST["security"]
        assert "execute_hardening_playbook" in AGENT_TOOL_ALLOWLIST["security"]

        allowed_gen, _, _ = verify_specialist_tool_allowed("security", "generate_hardening_playbook", {})
        assert allowed_gen is True

        # Execution without confirm_callback or token must be rejected by safety bridge!
        allowed_exec_bad, reason_bad, _ = verify_specialist_tool_allowed("security", "execute_hardening_playbook", {})
        assert allowed_exec_bad is False
        assert "explicit user confirmation" in reason_bad

        # Execution with confirm_callback is authorized
        allowed_exec_ok, _, _ = verify_specialist_tool_allowed(
            "security",
            "execute_hardening_playbook",
            {},
            confirm_callback=lambda _: True,
        )
        assert allowed_exec_ok is True

    def test_agent_executes_generate_hardening_playbook(self, tmp_path):
        agent = TomSecurityAgent(engine=None)
        res = agent._execute_tool("generate_hardening_playbook", {"workspace_path": str(tmp_path)})
        assert res.success is True
        assert "boss" in res.content.lower()

    def test_agent_executes_execute_hardening_playbook(self, tmp_path):
        agent = TomSecurityAgent(engine=None)
        res = agent._execute_tool(
            "execute_hardening_playbook",
            {"workspace_path": str(tmp_path)},
            confirm_callback=lambda _: True,
        )
        assert res.success is True
        assert "boss" in res.content.lower()

    def test_execute_security_task_direct_routing(self, tmp_path):
        agent = TomSecurityAgent(engine=None)
        res_gen = agent.execute_security_task("generate hardening playbook")
        assert "hardening" in res_gen.lower()
        assert "boss" in res_gen.lower()


# ==============================================================================
# 9. Router & Orchestrator Integration
# ==============================================================================

class TestRouterAndOrchestratorStage12_5:
    @pytest.mark.parametrize(
        "query",
        [
            "generate hardening playbook",
            "create a security playbook",
            "apply hardening playbook",
            "execute the hardening playbook",
            "fix security issues",
            "harden the system",
            "show hardening plan",
        ],
    )
    def test_router_classifies_as_security(self, query: str):
        router = IntentRouter()
        intent, _ = router.classify(query)
        assert intent == IntentType.SPECIALIST_SECURITY

    def test_orchestrator_agent_status_contains_playbook_tools(self):
        orchestrator = TomOrchestrator(engine=MagicMock())
        status = orchestrator.get_agents_status()
        sec = next(s for s in status if s["name"] == "security")
        assert "generate_hardening_playbook" in sec["tools"]
        assert "execute_hardening_playbook" in sec["tools"]

    def test_orchestrator_dispatches_playbook_query(self):
        mock_engine = MagicMock()
        mock_engine.generate.return_value = {
            "content": "Here is the hardening playbook, boss."
        }
        orchestrator = TomOrchestrator(engine=mock_engine)
        response = orchestrator.process_query("generate hardening playbook")
        assert "boss" in response.lower()
        assert "playbook" in response.lower()
