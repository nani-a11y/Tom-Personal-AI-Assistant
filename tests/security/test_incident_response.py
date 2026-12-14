"""Tests for Stage 12.6: Security Incident Response & Forensics Guidance.

Validates:
1. Strict non-root enforcement across all incident response operations.
2. Read-only digital evidence collection with SHA-256 cryptographic integrity.
3. Secret redaction within collected evidence snippets.
4. Process & socket evidence collection without destructive operations.
5. Chronological forensic timeline reconstruction.
6. Accurate multi-tier severity classification (CRITICAL, HIGH, MEDIUM, LOW).
7. Actionable containment guidance (strictly manual, never automated).
8. Cooperative cancellation token enforcement.
9. Safety bridge allowlist validation and specialist tool execution.
10. IntentRouter classification and TomOrchestrator dispatch.
"""

from __future__ import annotations

import os
from pathlib import Path
import stat
import time
from unittest.mock import MagicMock, patch

import pytest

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
from openjarvis.security.forensics import (
    EvidenceItem,
    IncidentReport,
    IncidentResponseService,
    TimelineEvent,
)
from openjarvis.security.root_check import ensure_non_root
from openjarvis.security.types import SecurityEvent, SecurityEventType, ThreatLevel
from openjarvis.speech.interruption import CancellationToken


# ==============================================================================
# 1. Non-Root Enforcement
# ==============================================================================

class TestNonRootEnforcement:
    def test_forensics_service_rejects_root_on_init(self):
        with patch("os.geteuid", return_value=0):
            with pytest.raises(PermissionError, match="root/superuser privileges is strictly prohibited"):
                IncidentResponseService()

    def test_assess_incident_rejects_root(self, tmp_path):
        service = IncidentResponseService()
        with patch("os.geteuid", return_value=0):
            with pytest.raises(PermissionError, match="root/superuser privileges is strictly prohibited"):
                service.assess_incident("test incident", workspace_dir=tmp_path)

    def test_collect_evidence_rejects_root(self, tmp_path):
        service = IncidentResponseService()
        dummy_file = tmp_path / "test.txt"
        dummy_file.write_text("data", encoding="utf-8")
        with patch("os.geteuid", return_value=0):
            with pytest.raises(PermissionError, match="root/superuser privileges is strictly prohibited"):
                service.collect_file_evidence(dummy_file)


# ==============================================================================
# 2. Evidence Collection & Integrity
# ==============================================================================

class TestEvidenceCollectionAndIntegrity:
    def test_collect_file_evidence_sha256_and_metadata(self, tmp_path):
        service = IncidentResponseService()
        ws_dir = tmp_path / "workspace"
        ws_dir.mkdir()

        script_file = ws_dir / "target_script.sh"
        script_content = "#!/bin/bash\necho 'running test'\n"
        script_file.write_text(script_content, encoding="utf-8")
        script_file.chmod(0o755)

        evidence = service.collect_file_evidence("target_script.sh", workspace_dir=ws_dir)

        assert evidence is not None
        assert isinstance(evidence, EvidenceItem)
        assert evidence.target_type == "file"
        assert evidence.target_identifier == "target_script.sh"
        assert len(evidence.sha256_hash) == 64
        assert evidence.metadata["permissions_octal"] == "0755"
        assert evidence.metadata["size_bytes"] == len(script_content.encode("utf-8"))
        assert "echo 'running test'" in evidence.content_snippet

    def test_collect_file_evidence_redacts_secrets(self, tmp_path):
        service = IncidentResponseService()
        ws_dir = tmp_path / "workspace"
        ws_dir.mkdir()

        secret_file = ws_dir / "api_config.env"
        secret_file.write_text("OPENAI_API_KEY=sk-abcdefghijklmnopqrstuvwxyz1234567890\n", encoding="utf-8")

        evidence = service.collect_file_evidence("api_config.env", workspace_dir=ws_dir)

        assert evidence is not None
        assert evidence.content_snippet is not None
        # Verify secret value was stripped completely
        assert "sk-abcdefghijklmnopqrstuvwxyz1234567890" not in evidence.content_snippet
        assert "REDACTED" in evidence.content_snippet

    def test_collect_file_evidence_preserves_atime_mtime_ctime(self, tmp_path):
        service = IncidentResponseService()
        ws_dir = tmp_path / "workspace"
        ws_dir.mkdir()

        test_file = ws_dir / "immutable_evidence.txt"
        test_file.write_text("forensic investigation content for verification\n", encoding="utf-8")

        # Capture initial stat nanoseconds
        st_before = os.stat(test_file)
        atime_ns_before = st_before.st_atime_ns
        mtime_ns_before = st_before.st_mtime_ns
        ctime_ns_before = st_before.st_ctime_ns

        # Small sleep to ensure any clock tick would change timestamps if touched
        time.sleep(0.01)

        evidence = service.collect_file_evidence("immutable_evidence.txt", workspace_dir=ws_dir)

        st_after = os.stat(test_file)
        assert evidence is not None
        assert evidence.sha256_hash is not None
        assert "forensic investigation" in evidence.content_snippet

        # Strict assertion: atime, mtime, and ctime MUST remain completely unchanged
        assert st_after.st_atime_ns == atime_ns_before
        assert st_after.st_mtime_ns == mtime_ns_before
        assert st_after.st_ctime_ns == ctime_ns_before

    def test_collect_file_evidence_fails_closed_when_noatime_unsupported(self, tmp_path):
        service = IncidentResponseService()
        ws_dir = tmp_path / "workspace"
        ws_dir.mkdir()
        test_file = ws_dir / "sample.txt"
        test_file.write_text("some data\n", encoding="utf-8")

        with patch.object(os, "O_NOATIME", create=True):
            with patch("os.hasattr", side_effect=lambda obj, name: False if name == "O_NOATIME" else hasattr(obj, name)):
                evidence = service.collect_file_evidence("sample.txt", workspace_dir=ws_dir)
                assert evidence is None

    def test_collect_file_evidence_fails_closed_on_noatime_permission_denied(self, tmp_path):
        service = IncidentResponseService()
        ws_dir = tmp_path / "workspace"
        ws_dir.mkdir()
        test_file = ws_dir / "sample.txt"
        test_file.write_text("some data\n", encoding="utf-8")

        # Mock os.open raising PermissionError on O_NOATIME (e.g. file owned by different user)
        with patch("os.open", side_effect=PermissionError("Operation not permitted (O_NOATIME)")):
            evidence = service.collect_file_evidence("sample.txt", workspace_dir=ws_dir)
            assert evidence is None

    def test_collect_file_evidence_refuses_symlink_following(self, tmp_path):
        service = IncidentResponseService()
        ws_dir = tmp_path / "workspace"
        ws_dir.mkdir()

        real_file = ws_dir / "secret_store.txt"
        real_file.write_text("confidential secrets\n", encoding="utf-8")

        symlink_file = ws_dir / "symlink_pointer.txt"
        symlink_file.symlink_to(real_file)

        # Fail closed on symlink: must refuse collection and return None
        evidence = service.collect_file_evidence("symlink_pointer.txt", workspace_dir=ws_dir)
        assert evidence is None

    def test_collect_process_evidence(self):
        service = IncidentResponseService()
        current_pid = os.getpid()

        evidence = service.collect_process_evidence(current_pid)

        assert evidence is not None
        assert evidence.target_type == "process"
        assert f"PID {current_pid}" in evidence.target_identifier
        assert len(evidence.sha256_hash) == 64
        assert evidence.metadata["pid"] == current_pid
        assert any(x in evidence.metadata["name"].lower() for x in ("python", "pytest"))

    def test_collect_socket_evidence(self):
        service = IncidentResponseService()
        mock_audit = MagicMock()
        mock_audit.audit_listening_ports.return_value = {
            "listening_sockets": [
                {"proto": "tcp", "ip": "127.0.0.1", "port": 11434, "scope": "local", "process": "ollama"}
            ]
        }
        service.audit_service = mock_audit

        evidence = service.collect_socket_evidence(11434, proto="tcp")

        assert evidence is not None
        assert evidence.target_type == "socket"
        assert "11434" in evidence.target_identifier
        assert evidence.metadata["process"] == "ollama"
        assert len(evidence.sha256_hash) == 64


# ==============================================================================
# 3. Forensic Timeline Reconstruction
# ==============================================================================

class TestTimelineReconstruction:
    def test_build_timeline_chronological_ordering(self, tmp_path):
        mock_logger = MagicMock(spec=AuditLogger)
        t_base = time.time() - 3600
        t_audit_1 = time.time() - 1800
        t_audit_2 = time.time() - 900

        mock_event_1 = MagicMock(
            timestamp=t_audit_1,
            event_type=MagicMock(value="secret_detected"),
            action_taken="Secret scan alert",
            highest_threat=ThreatLevel.HIGH,
        )
        mock_event_2 = MagicMock(
            timestamp=t_audit_2,
            event_type=MagicMock(value="tool_executed"),
            action_taken="Security audit executed",
            highest_threat=ThreatLevel.LOW,
        )
        mock_logger.query.return_value = [mock_event_1, mock_event_2]

        service = IncidentResponseService(audit_logger=mock_logger)

        # Mock baseline
        mock_mon = MagicMock()
        mock_mon.load_baseline.return_value = MagicMock(
            timestamp="2026-11-07T12:00:00+00:00",
            posture_grade="A",
            posture_score=98,
        )
        service.monitoring_service = mock_mon

        # Add evidence item with mtime
        ev_item = EvidenceItem(
            evidence_id="ev-1",
            target_type="file",
            target_identifier="exploit.py",
            collected_at="2026-11-07T13:00:00+00:00",
            sha256_hash="abc",
            metadata={
                "permissions_octal": "0777",
                "mtime_iso": "2026-11-07T12:30:00+00:00",
            },
        )

        timeline = service.build_timeline(workspace_dir=tmp_path, evidence_items=[ev_item])

        assert len(timeline) >= 3
        # Chronological ordering assertion: timestamps must be strictly non-decreasing
        timestamps = [t.unix_timestamp for t in timeline]
        assert timestamps == sorted(timestamps)


# ==============================================================================
# 4. Severity Classification
# ==============================================================================

class TestSeverityClassification:
    def test_classify_critical_on_miner_process(self):
        service = IncidentResponseService()
        ev_proc = EvidenceItem(
            evidence_id="ev-miner",
            target_type="process",
            target_identifier="PID 9999 (xmrig)",
            collected_at="",
            sha256_hash="hash",
            metadata={"pid": 9999, "name": "xmrig", "exe": "/usr/local/bin/xmrig"},
        )
        sev = service.classify_severity([ev_proc], findings=["Miner process active"])
        assert sev == ThreatLevel.CRITICAL

    def test_classify_critical_on_exposed_ssh_key(self):
        service = IncidentResponseService()
        ev_key = EvidenceItem(
            evidence_id="ev-key",
            target_type="file",
            target_identifier="id_rsa",
            collected_at="",
            sha256_hash="hash",
            metadata={"permissions_octal": "0644"},
        )
        sev = service.classify_severity([ev_key], findings=["Private key exposed"])
        assert sev == ThreatLevel.CRITICAL

    def test_classify_high_on_public_wildcard_socket(self):
        service = IncidentResponseService()
        ev_sock = EvidenceItem(
            evidence_id="ev-sock",
            target_type="socket",
            target_identifier="TCP 0.0.0.0:8080",
            collected_at="",
            sha256_hash="hash",
            metadata={"scope": "public", "ip": "0.0.0.0", "port": 8080},
        )
        sev = service.classify_severity([ev_sock], findings=["Wildcard listener active"])
        assert sev == ThreatLevel.HIGH


# ==============================================================================
# 5. Containment Guidance (Never Automated)
# ==============================================================================

class TestContainmentGuidance:
    def test_containment_guidance_generates_manual_commands(self):
        service = IncidentResponseService()
        ev_proc = EvidenceItem(
            evidence_id="ev-1",
            target_type="process",
            target_identifier="PID 1234",
            collected_at="",
            sha256_hash="h1",
            metadata={"pid": 1234, "name": "suspicious_daemon"},
        )
        ev_sock = EvidenceItem(
            evidence_id="ev-2",
            target_type="socket",
            target_identifier="TCP 0.0.0.0:9000",
            collected_at="",
            sha256_hash="h2",
            metadata={"port": 9000, "ip": "0.0.0.0", "process": "suspicious_daemon"},
        )

        guidance = service.generate_containment_guidance(
            ThreatLevel.CRITICAL,
            [ev_proc, ev_sock],
            findings=["Suspicious process listening on port 9000"],
        )

        assert len(guidance) >= 3
        # Check non-destructive evidence freeze recommendation
        assert any("kill -STOP 1234" in g for g in guidance)
        # Check firewall isolation recommendation
        assert any("ufw deny 9000" in g for g in guidance)
        # Check post-incident verification recommendation
        assert any("post-incident verification" in g.lower() for g in guidance)


# ==============================================================================
# 6. Comprehensive Incident Assessment
# ==============================================================================

class TestAssessIncident:
    def test_assess_incident_by_port_and_file(self, tmp_path):
        ws_dir = tmp_path / "workspace"
        ws_dir.mkdir()

        bad_file = ws_dir / "backdoor.py"
        bad_file.write_text("import socket\n", encoding="utf-8")
        bad_file.chmod(0o777)

        service = IncidentResponseService()

        # Mock socket audit
        mock_audit = MagicMock()
        mock_audit.audit_listening_ports.return_value = {
            "listening_sockets": [
                {"proto": "tcp", "ip": "0.0.0.0", "port": 4444, "scope": "public", "process": "python"}
            ]
        }
        service.audit_service = mock_audit

        report = service.assess_incident(
            "Investigate backdoor.py listening on port 4444",
            workspace_dir=ws_dir,
            target_file="backdoor.py",
            target_port=4444,
        )

        assert isinstance(report, IncidentReport)
        assert report.status == "assessed"
        assert report.severity in (ThreatLevel.HIGH, ThreatLevel.CRITICAL)
        assert len(report.evidence_items) >= 2
        assert "backdoor.py" in report.summary
        assert "4444" in report.summary
        assert "boss" in report.summary.lower()


# ==============================================================================
# 7. Cancellation Enforcement
# ==============================================================================

class TestCancellationEnforcement:
    def test_cancellation_halts_incident_assessment(self, tmp_path):
        service = IncidentResponseService()
        token = CancellationToken()
        token.cancel()

        report = service.assess_incident("test incident", workspace_dir=tmp_path, cancellation_token=token)
        assert report.status == "cancelled"
        assert "cancelled by user" in report.summary.lower()


# ==============================================================================
# 8. Tool Execution & Safety Bridge
# ==============================================================================

class TestSecurityAgentToolsStage12_6:
    def test_safety_bridge_allows_incident_investigation(self):
        assert "security_incident_investigation" in AGENT_TOOL_ALLOWLIST["security"]
        allowed, _, _ = verify_specialist_tool_allowed("security", "security_incident_investigation", {})
        assert allowed is True

    def test_safety_bridge_disallows_incident_investigation_for_other_roles(self):
        # Research and Coding roles must not be allowed to run security_incident_investigation
        allowed_res, _, _ = verify_specialist_tool_allowed("research", "security_incident_investigation", {})
        assert allowed_res is False
        allowed_cod, _, _ = verify_specialist_tool_allowed("coding", "security_incident_investigation", {})
        assert allowed_cod is False

    def test_safety_bridge_validates_tool_arguments(self):
        # Valid arguments
        allowed, _, _ = verify_specialist_tool_allowed(
            "security",
            "security_incident_investigation",
            {"target_pid": 1234, "target_port": 8080, "target_file": "clean_script.py"},
        )
        assert allowed is True

        # Invalid PID (out of range / non-integer)
        allowed, reason, _ = verify_specialist_tool_allowed(
            "security",
            "security_incident_investigation",
            {"target_pid": -5},
        )
        assert allowed is False
        assert "Invalid PID" in reason

        # Invalid port (> 65535)
        allowed, reason, _ = verify_specialist_tool_allowed(
            "security",
            "security_incident_investigation",
            {"target_port": 70000},
        )
        assert allowed is False
        assert "Invalid port" in reason

        # Prohibited shell characters in target_file
        allowed, reason, _ = verify_specialist_tool_allowed(
            "security",
            "security_incident_investigation",
            {"target_file": "backdoor.py; rm -rf /"},
        )
        assert allowed is False
        assert "prohibited shell characters" in reason

    def test_audit_service_investigate_security_incident_delegation(self, tmp_path):
        audit_svc = SecurityAuditService()
        ws_dir = tmp_path / "workspace"
        ws_dir.mkdir()
        dummy_file = ws_dir / "target.py"
        dummy_file.write_text("print('test')\n", encoding="utf-8")

        res = audit_svc.investigate_security_incident(
            indicator_or_query="investigate target.py",
            workspace_dir=ws_dir,
            target_file="target.py",
        )
        assert isinstance(res, dict)
        assert "incident_id" in res
        assert res["status"] == "assessed"
        assert len(res["evidence_items"]) >= 1
        assert "boss" in res["summary"].lower()

    def test_agent_executes_security_incident_investigation(self, tmp_path):
        agent = TomSecurityAgent(engine=None)
        res = agent._execute_tool(
            "security_incident_investigation",
            {"query": "Investigate potential security breach in workspace", "workspace_path": str(tmp_path)},
        )
        assert res.success is True
        assert "boss" in res.content.lower()

    def test_execute_security_task_direct_routing(self, tmp_path):
        agent = TomSecurityAgent(engine=None)
        res = agent.execute_security_task("investigate security incident in my workspace")
        assert "incident" in res.lower()
        assert "boss" in res.lower()


# ==============================================================================
# 9. Router & Orchestrator Integration
# ==============================================================================

class TestRouterAndOrchestratorStage12_6:
    @pytest.mark.parametrize(
        "query",
        [
            "investigate security incident",
            "incident response for port 8080",
            "digital forensics on backdoor.py",
            "collect evidence for pid 1234",
            "timeline of events for security incident",
            "containment guidance for compromised service",
            "investigate suspicious activity",
            "investigate suspicious process",
            "compromised systems investigation",
            "investigate compromised system",
        ],
    )
    def test_router_classifies_as_security(self, query: str):
        router = IntentRouter()
        intent, _ = router.classify(query)
        assert intent == IntentType.SPECIALIST_SECURITY

    def test_ordinary_informational_security_questions_do_not_trigger_forensics(self):
        # Ordinary informational queries must NOT trigger incident forensics
        agent = TomSecurityAgent(engine=None)
        
        # 1. Listening ports query should run socket audit, not incident investigation
        res_ports = agent.execute_security_task("what ports are listening?")
        assert "incident investigation and forensic assessment" not in res_ports.lower()

        # 2. Permissions check query should run permissions check, not incident investigation
        res_perms = agent.execute_security_task("check workspace file permissions")
        assert "incident investigation and forensic assessment" not in res_perms.lower()

        # 3. Posture query should run posture evaluation, not incident investigation
        res_posture = agent.execute_security_task("what is our security posture?")
        assert "incident investigation and forensic assessment" not in res_posture.lower()
        assert "posture" in res_posture.lower()

    def test_orchestrator_agent_status_contains_incident_tool(self):
        orchestrator = TomOrchestrator(engine=MagicMock())
        status = orchestrator.get_agents_status()
        sec = next(s for s in status if s["name"] == "security")
        assert "security_incident_investigation" in sec["tools"]

    def test_orchestrator_dispatches_incident_query(self):
        mock_engine = MagicMock()
        mock_engine.generate.return_value = {
            "content": "Incident investigation complete, boss."
        }
        orchestrator = TomOrchestrator(engine=mock_engine)
        response = orchestrator.process_query("investigate security incident")
        assert "boss" in response.lower()
        assert "incident" in response.lower() or "investigation" in response.lower() or "security" in response.lower()
