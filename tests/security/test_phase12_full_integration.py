"""End-to-end full integration & regression validation for Phase 12.

Stage 12.8 validates the complete security workflows across Tom:
1. System Security Audit (12.1): Listening ports, loopback binding vs wildcard exposure, process owner detection.
2. Cooperative Posture Verification (12.2): Multi-specialist cross-checking, posture scoring (Grade A-F, 0-100), prioritized remediation recommendations.
3. Vulnerability Intelligence & CVE Correlation (12.3): Offline local CVE advisory correlation for installed packages.
4. Security Monitoring & Anomaly Detection (12.4): Baseline establishment, change detection (ports, processes, permissions).
5. Hardening Playbooks & Verification (12.5): Safe playbook generation, affirmative human confirmation token, pre-check safeguards, non-root execution, post-change verification.
6. Incident Response & Forensics Guidance (12.6): Read-only digital evidence collection, SHA-256 chain of custody, timeline reconstruction, severity classification, non-destructive process freezing guidance (kill -STOP).
7. Tamper-Evident Audit Logging & Compliance Reporting (12.7): Cryptographic Merkle tree and hash chain verification, tamper detection, multi-standard compliance evaluation (POL-01, AUD-01, SEC-01, ISO-01, HYG-01, NET-01).
8. TomCore & Safety Bridge Integration: Intent routing, tool allowlist enforcement, non-root enforcement, secret stripping, and cooperative cancellation across all entrypoints.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from openjarvis.automation.permissions import HumanInteractiveToken, PermissionManager
from openjarvis.core.types import ToolResult
from openjarvis.orchestration.agents.security_agent import TomSecurityAgent
from openjarvis.orchestration.orchestrator import TomOrchestrator
from openjarvis.orchestration.router import IntentRouter, IntentType
from openjarvis.orchestration.safety_bridge import AGENT_TOOL_ALLOWLIST
from openjarvis.security.audit import AuditLogger
from openjarvis.security.audit_service import SecurityAuditService
from openjarvis.security.compliance import AuditVerificationService
from openjarvis.security.cooperative_verifier import CooperativeSecurityVerifier
from openjarvis.security.cve_service import VulnerabilityIntelligenceService
from openjarvis.security.forensics import IncidentResponseService
from openjarvis.security.monitoring import SecurityMonitoringService
from openjarvis.security.playbooks import HardeningPlaybookService
from openjarvis.security.posture import SystemPostureEvaluator
from openjarvis.security.types import (
    ScanFinding,
    SecurityEvent,
    SecurityEventType,
    ThreatLevel,
)
from openjarvis.speech.interruption import CancellationToken


@pytest.fixture
def mock_env(tmp_path):
    """Fixture providing isolated workspace and audit database."""
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir(parents=True, exist_ok=True)
    audit_db_path = tmp_path / "audit.db"

    # Seed clean initial audit event
    audit_logger = AuditLogger(db_path=audit_db_path)
    audit_logger.log(
        SecurityEvent(
            event_type=SecurityEventType.SECRET_DETECTED,
            timestamp=time.time(),
            findings=[
                ScanFinding(
                    pattern_name="init_token",
                    matched_text="***",
                    threat_level=ThreatLevel.LOW,
                    start=0,
                    end=3,
                    description="Init event",
                )
            ],
            content_preview="system initial security state",
            action_taken="record",
        )
    )
    audit_logger.close()

    return {
        "workspace_dir": workspace_dir,
        "audit_db_path": audit_db_path,
        "tmp_path": tmp_path,
    }


class TestPhase12FullSecurityWorkflows:
    """End-to-end integration tests connecting all Stage 12.1 through 12.7 capabilities."""

    def test_workflow_1_system_audit_and_posture(self, mock_env):
        """Workflow 1: Run port/socket inspection, workspace check, and cooperative posture evaluation."""
        ws_dir = mock_env["workspace_dir"]
        audit_db = mock_env["audit_db_path"]

        # Create safe workspace file
        (ws_dir / "service.py").write_text("print('running service')", encoding="utf-8")

        audit_svc = SecurityAuditService()
        verifier = CooperativeSecurityVerifier(audit_service=audit_svc)
        agent = TomSecurityAgent(
            audit_service=audit_svc,
            cooperative_verifier=verifier,
            compliance_service=AuditVerificationService(db_path=audit_db),
        )

        # 1. Audit ports tool
        res_ports = agent._execute_tool("system_security_audit", {})
        assert res_ports.success is True
        assert "Total listening ports" in res_ports.content

        # 2. Workspace permission check
        res_perms = agent._execute_tool("workspace_permission_check", {"workspace_path": str(ws_dir)})
        assert res_perms.success is True
        assert "Files Scanned" in res_perms.content
        assert "Permission & Isolation Issues: 0" in res_perms.content

        # 3. Posture verification
        res_posture = agent._execute_tool("verify_system_posture", {"workspace_path": str(ws_dir)})
        assert res_posture.success is True
        assert "System Security Posture" in res_posture.content
        assert "Prioritized Remediation Recommendations" in res_posture.content

    def test_workflow_2_cve_and_anomaly_monitoring(self, mock_env):
        """Workflow 2: CVE correlation and baseline anomaly detection."""
        ws_dir = mock_env["workspace_dir"]
        audit_db = mock_env["audit_db_path"]

        audit_svc = SecurityAuditService()
        mon_svc = SecurityMonitoringService(audit_service=audit_svc)
        agent = TomSecurityAgent(
            audit_service=audit_svc,
            monitoring_service=mon_svc,
            compliance_service=AuditVerificationService(db_path=audit_db),
        )

        # 1. Establish baseline
        res_base = agent._execute_tool("establish_security_baseline", {"workspace_path": str(ws_dir)})
        assert res_base.success is True
        assert "security baseline" in res_base.content.lower()

        # 2. Add an anomaly: world-writable file in workspace
        anom_file = ws_dir / "insecure_script.sh"
        anom_file.write_text("#!/bin/bash\necho hello", encoding="utf-8")
        anom_file.chmod(0o777)

        # 3. Detect anomaly
        res_anom = agent._execute_tool("security_anomaly_check", {"workspace_path": str(ws_dir)})
        assert res_anom.success is True
        assert "changes detected" in res_anom.content.lower() or "anomal" in res_anom.content.lower()
        assert "insecure_script.sh" in res_anom.content

        # 4. CVE correlation
        res_cve = agent._execute_tool("cve_vulnerability_scan", {})
        assert res_cve.success is True
        assert "vulnerability intelligence" in res_cve.content.lower()

    def test_workflow_3_hardening_playbook_approval_and_verification(self, mock_env):
        """Workflow 3: Playbook generation, affirmative human confirmation, and post-check verification."""
        ws_dir = mock_env["workspace_dir"]
        audit_db = mock_env["audit_db_path"]

        # Create world-writable script that needs fixing
        script_path = ws_dir / "worker.sh"
        script_path.write_text("#!/bin/bash\necho test", encoding="utf-8")
        script_path.chmod(0o777)

        audit_svc = SecurityAuditService()
        pb_svc = HardeningPlaybookService(audit_service=audit_svc)
        agent = TomSecurityAgent(
            audit_service=audit_svc,
            playbook_service=pb_svc,
            compliance_service=AuditVerificationService(db_path=audit_db),
        )

        # 1. Generate playbook
        res_pb = agent._execute_tool("generate_hardening_playbook", {"workspace_path": str(ws_dir)})
        assert res_pb.success is True
        assert "Security Hardening Playbook" in res_pb.content
        assert "worker.sh" in res_pb.content

        # 2. Refuse execution without confirmation callback (blocked by safety bridge)
        res_exec_no_confirm = agent._execute_tool(
            "execute_hardening_playbook",
            {"workspace_path": str(ws_dir)},
            confirm_callback=None,
        )
        assert res_exec_no_confirm.success is False
        assert "explicit user confirmation" in res_exec_no_confirm.content or "denied" in res_exec_no_confirm.content.lower()

        # 3. Execute with affirmative user confirmation
        res_exec = agent._execute_tool(
            "execute_hardening_playbook",
            {"workspace_path": str(ws_dir)},
            confirm_callback=lambda action: True,
        )
        assert res_exec.success is True
        assert "COMPLETED" in res_exec.content
        assert "VERIFIED" in res_exec.content

        # 4. Confirm permissions tightened on disk to 0755
        current_mode = oct(script_path.stat().st_mode & 0o777)
        assert current_mode == oct(0o755)

    def test_workflow_4_incident_response_forensics_guidance(self, mock_env):
        """Workflow 4: Incident investigation, non-destructive evidence collection, timeline and containment."""
        ws_dir = mock_env["workspace_dir"]
        audit_db = mock_env["audit_db_path"]

        # Create suspicious file with secret
        suspicious_file = ws_dir / "exfil_config.json"
        suspicious_file.write_text(
            '{"target": "0.0.0.0", "api_key": "sk-1234567890abcdef1234567890abcdef"}',
            encoding="utf-8",
        )

        audit_svc = SecurityAuditService()
        forensics_svc = IncidentResponseService(
            audit_service=audit_svc,
            audit_logger=AuditLogger(db_path=audit_db),
        )
        agent = TomSecurityAgent(
            audit_service=audit_svc,
            forensics_service=forensics_svc,
            compliance_service=AuditVerificationService(db_path=audit_db),
        )

        res_incident = agent._execute_tool(
            "security_incident_investigation",
            {
                "query": "Suspected credential leak in workspace",
                "workspace_path": str(ws_dir),
                "target_file": str(suspicious_file),
            },
        )
        assert res_incident.success is True
        assert "Security Incident Assessment" in res_incident.content
        assert "Preserved Evidence Artifacts" in res_incident.content
        assert "Chronological Incident Timeline" in res_incident.content
        assert "Actionable Containment Guidance" in res_incident.content

    def test_workflow_5_tamper_evident_audit_and_compliance(self, mock_env):
        """Workflow 5: Cryptographic Merkle chain audit and exportable compliance report."""
        ws_dir = mock_env["workspace_dir"]
        audit_db = mock_env["audit_db_path"]

        # Append several events
        logger = AuditLogger(db_path=audit_db)
        for i in range(3):
            logger.log(
                SecurityEvent(
                    event_type=SecurityEventType.TOOL_EXECUTED,
                    timestamp=time.time(),
                    findings=[],
                    content_preview=f"Audit step {i}",
                    action_taken="pass",
                )
            )
        logger.close()

        comp_svc = AuditVerificationService(db_path=audit_db)
        agent = TomSecurityAgent(compliance_service=comp_svc)

        # 1. Clean audit verification
        res_audit = agent._execute_tool("verify_audit_trail_integrity", {})
        assert res_audit.success is True
        assert "Audit trail verified successfully" in res_audit.content
        assert "Status: CLEAN" in res_audit.content

        # 2. Compliance report generation
        res_comp = agent._execute_tool(
            "generate_security_compliance_report",
            {"workspace_path": str(ws_dir)},
        )
        assert res_comp.success is True
        assert "Tom Security Compliance & Audit Verification Report" in res_comp.content
        assert "POL-01 (Least Privilege)" in res_comp.content
        assert "AUD-01 (Audit Trail)" in res_comp.content

        # 3. Simulate tampering: corrupt row hash directly in SQLite
        conn = sqlite3.connect(audit_db)
        conn.execute("UPDATE security_events SET content_preview = 'MALICIOUS_MOD' WHERE id = 2")
        conn.commit()
        conn.close()

        res_tampered = agent._execute_tool("verify_audit_trail_integrity", {})
        assert res_tampered.success is False
        assert "COMPROMISED" in res_tampered.content
        assert "Tampered row data" in res_tampered.content


class TestSecuritySafetyBoundariesAndOrchestrator:
    """Verify safety boundaries, routing, and deterministic orchestrator handoff."""

    def test_all_stage12_tools_registered_in_allowlist(self):
        """Verify all Phase 12 specialist tools are present in safety bridge allowlist."""
        tools = AGENT_TOOL_ALLOWLIST["security"]
        expected = {
            "system_security_audit",
            "workspace_permission_check",
            "verify_system_posture",
            "cooperative_security_audit",
            "cve_vulnerability_scan",
            "security_anomaly_check",
            "establish_security_baseline",
            "generate_hardening_playbook",
            "execute_hardening_playbook",
            "security_incident_investigation",
            "verify_audit_trail_integrity",
            "generate_security_compliance_report",
        }
        assert expected.issubset(tools)

    def test_intent_router_classifies_all_phase12_domains(self):
        """Intent router classifies all Phase 12 security queries into SPECIALIST_SECURITY."""
        router = IntentRouter()
        queries = [
            # 12.1
            "check open listening ports",
            "audit workspace permissions",
            # 12.2
            "what is our security posture",
            "cooperative security audit",
            # 12.3
            "scan for cve vulnerabilities",
            "are any packages vulnerable",
            # 12.4
            "detect security anomalies",
            "check for suspicious changes",
            "establish a security baseline",
            # 12.5
            "generate hardening playbook",
            "apply hardening playbook",
            # 12.6
            "investigate security incident",
            "digital forensics timeline",
            # 12.7
            "verify audit log integrity",
            "generate security compliance report",
        ]
        for q in queries:
            intent, _ = router.classify(q)
            assert intent == IntentType.SPECIALIST_SECURITY, f"Query failed routing: '{q}' -> {intent}"

    def test_non_root_enforced_across_all_services(self, monkeypatch, tmp_path):
        """Non-root check ensures all Phase 12 services immediately raise PermissionError as root."""
        monkeypatch.setattr(os, "geteuid", lambda: 0)

        with pytest.raises(PermissionError):
            SecurityAuditService().audit_listening_ports()

        with pytest.raises(PermissionError):
            CooperativeSecurityVerifier().verify_posture(tmp_path)

        with pytest.raises(PermissionError):
            VulnerabilityIntelligenceService().correlate_vulnerabilities()

        with pytest.raises(PermissionError):
            SecurityMonitoringService().detect_anomalies(tmp_path)

        with pytest.raises(PermissionError):
            HardeningPlaybookService().generate_playbook(tmp_path)

        with pytest.raises(PermissionError):
            IncidentResponseService().assess_incident("test", tmp_path)

        with pytest.raises(PermissionError):
            AuditVerificationService(db_path=tmp_path / "test.db").verify_audit_trail()

        with pytest.raises(PermissionError):
            TomSecurityAgent().execute_security_task("audit ports")

    def test_cancellation_cooperative_propagation(self, mock_env):
        """Cancellation tokens immediately halt execution across Phase 12 services."""
        token = CancellationToken()
        token.cancel()

        agent = TomSecurityAgent(
            compliance_service=AuditVerificationService(db_path=mock_env["audit_db_path"])
        )
        res = agent.execute_security_task("verify audit log integrity", cancellation_token=token)
        assert "cancelled" in res.lower()

        res_tool = agent._execute_tool("system_security_audit", {}, cancellation_token=token)
        assert res_tool.success is False
        assert "Cancelled" in res_tool.content

    def test_secret_redaction_across_all_outputs(self, mock_env):
        """Verify secret tokens are never exposed in any tool response."""
        ws_dir = mock_env["workspace_dir"]
        secret_file = ws_dir / "secret.env"
        secret_file.write_text("OPENAI_API_KEY=sk-abcdef1234567890abcdef1234567890\n", encoding="utf-8")

        audit_svc = SecurityAuditService()
        agent = TomSecurityAgent(
            audit_service=audit_svc,
            compliance_service=AuditVerificationService(db_path=mock_env["audit_db_path"]),
        )

        res = agent._execute_tool("workspace_permission_check", {"workspace_path": str(ws_dir)})
        assert res.success is True
        assert "sk-abcdef" not in res.content
        assert "Credential Leaks Found: 1" in res.content

    def test_orchestrator_status_lists_full_security_capabilities(self):
        """Orchestrator lists all 12 security specialist tools and reports idle status."""
        orch = TomOrchestrator()
        statuses = orch.get_agents_status()
        sec_agent = next(a for a in statuses if a["name"] == "security")

        assert len(sec_agent["tools"]) == 12
        assert "system_security_audit" in sec_agent["tools"]
        assert "verify_system_posture" in sec_agent["tools"]
        assert "cve_vulnerability_scan" in sec_agent["tools"]
        assert "security_anomaly_check" in sec_agent["tools"]
        assert "generate_hardening_playbook" in sec_agent["tools"]
        assert "execute_hardening_playbook" in sec_agent["tools"]
        assert "security_incident_investigation" in sec_agent["tools"]
        assert "verify_audit_trail_integrity" in sec_agent["tools"]
        assert "generate_security_compliance_report" in sec_agent["tools"]
