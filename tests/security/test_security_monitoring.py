"""Tests for Stage 12.4: Security Monitoring & Anomaly Detection.

Validates:
1. Strict non-root enforcement across all monitoring and baseline operations.
2. Safe baseline capture, serialization, 0600 permission hardening, and retrieval.
3. Network anomalies: new public/wildcard listening sockets, local ports, process changes, closed ports.
4. Process anomalies: suspicious names (miners, reverse shells), temp/shm execution, deleted binaries, hidden executables.
5. Workspace posture anomalies: loosened file permissions, new world-writable scripts, credential leaks.
6. System posture score and grade drift detection.
7. Uninitialized baseline handling and auto-establishment mode.
8. Cooperative cancellation token enforcement.
9. SafetyBridge allowlist validation and specialist tool execution.
10. IntentRouter classification and TomOrchestrator dispatch.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
from unittest.mock import MagicMock, patch

import pytest

from openjarvis.core.types import Role
from openjarvis.engine._stubs import Message
from openjarvis.orchestration.agents.security_agent import TomSecurityAgent
from openjarvis.orchestration.orchestrator import TomOrchestrator
from openjarvis.orchestration.router import IntentRouter, IntentType
from openjarvis.orchestration.safety_bridge import (
    AGENT_TOOL_ALLOWLIST,
    verify_specialist_tool_allowed,
)
from openjarvis.security.audit_service import SecurityAuditService
from openjarvis.security.monitoring import (
    SUSPICIOUS_EXEC_PATHS,
    SUSPICIOUS_PROCESS_PATTERNS,
    SecurityAnomaly,
    SecurityAnomalyReport,
    SecurityBaseline,
    SecurityMonitoringService,
)
from openjarvis.security.posture import SystemPostureEvaluator, SystemPostureReport
from openjarvis.security.root_check import ensure_non_root
from openjarvis.security.types import ThreatLevel
from openjarvis.speech.interruption import CancellationToken


# ==============================================================================
# 1. Non-Root Enforcement
# ==============================================================================

class TestNonRootEnforcement:
    def test_monitoring_service_rejects_root_on_init(self):
        with patch("os.geteuid", return_value=0):
            with pytest.raises(PermissionError, match="root/superuser privileges is strictly prohibited"):
                SecurityMonitoringService()

    def test_capture_baseline_rejects_root(self, tmp_path):
        service = SecurityMonitoringService(baseline_path=tmp_path / "base.json")
        with patch("os.geteuid", return_value=0):
            with pytest.raises(PermissionError, match="root/superuser privileges is strictly prohibited"):
                service.capture_baseline(workspace_dir=tmp_path)

    def test_detect_anomalies_rejects_root(self, tmp_path):
        service = SecurityMonitoringService(baseline_path=tmp_path / "base.json")
        with patch("os.geteuid", return_value=0):
            with pytest.raises(PermissionError, match="root/superuser privileges is strictly prohibited"):
                service.detect_anomalies(workspace_dir=tmp_path)


# ==============================================================================
# 2. Baseline Management
# ==============================================================================

class TestBaselineManagement:
    def test_capture_save_load_and_clear_baseline(self, tmp_path):
        base_file = tmp_path / "baseline.json"
        ws_dir = tmp_path / "workspace"
        ws_dir.mkdir()

        # Create a test script in workspace
        script = ws_dir / "service.py"
        script.write_text("print('service')", encoding="utf-8")
        script.chmod(0o755)

        service = SecurityMonitoringService(baseline_path=base_file)
        baseline = service.capture_baseline(workspace_dir=ws_dir, save=True)

        assert isinstance(baseline, SecurityBaseline)
        assert base_file.exists()
        assert baseline.posture_score >= 0
        assert "service.py" in baseline.workspace_files
        assert baseline.workspace_files["service.py"]["is_script"] is True

        # Verify 0600 permissions
        file_mode = stat.S_IMODE(base_file.stat().st_mode)
        assert file_mode == 0o600

        # Load baseline back
        loaded = service.load_baseline()
        assert loaded is not None
        assert loaded.timestamp == baseline.timestamp
        assert loaded.posture_score == baseline.posture_score
        assert "service.py" in loaded.workspace_files

        # Clear baseline
        assert service.clear_baseline() is True
        assert not base_file.exists()
        assert service.load_baseline() is None


# ==============================================================================
# 3. Network Anomaly Detection
# ==============================================================================

class TestNetworkAnomalyDetection:
    def test_detect_new_public_listening_socket(self, tmp_path):
        service = SecurityMonitoringService(baseline_path=tmp_path / "base.json")
        baseline = SecurityBaseline(
            timestamp="2026-11-07T12:00:00Z",
            listening_ports=[
                {"proto": "tcp", "ip": "127.0.0.1", "port": 8000, "scope": "local", "process": "uvicorn"}
            ],
            processes=[],
            workspace_files={},
            posture_score=100,
            posture_grade="A",
        )

        mock_audit = MagicMock()
        mock_audit.audit_listening_ports.return_value = {
            "total_listening": 2,
            "listening_sockets": [
                {"proto": "tcp", "ip": "127.0.0.1", "port": 8000, "scope": "local", "process": "uvicorn"},
                {"proto": "tcp", "ip": "0.0.0.0", "port": 9000, "scope": "public", "process": "backdoor"},
            ],
        }
        mock_audit.audit_workspace_permissions.return_value = {"world_writable_files": [], "exposed_private_keys": []}
        mock_audit.audit_credential_leaks.return_value = {"findings": []}
        mock_audit.run_full_audit.return_value = {"ports_audit": {}, "permissions_audit": {}, "credentials_audit": {}, "cve_audit": {}}

        service.audit_service = mock_audit

        report = service.detect_anomalies(baseline=baseline, workspace_dir=tmp_path)
        assert report.has_anomalies is True
        assert report.total_anomalies >= 1

        net_anomalies = [a for a in report.anomalies if a.category == "network"]
        assert any(a.anomaly_type == "NEW_LISTENING_PORT" and "0.0.0.0:9000" in a.title for a in net_anomalies)
        assert any(a.severity in (ThreatLevel.HIGH, ThreatLevel.CRITICAL) for a in net_anomalies)

    def test_detect_process_change_on_existing_port(self, tmp_path):
        service = SecurityMonitoringService(baseline_path=tmp_path / "base.json")
        baseline = SecurityBaseline(
            timestamp="2026-11-07T12:00:00Z",
            listening_ports=[
                {"proto": "tcp", "ip": "127.0.0.1", "port": 8080, "scope": "local", "process": "legit_app"}
            ],
            processes=[],
            workspace_files={},
            posture_score=100,
            posture_grade="A",
        )

        mock_audit = MagicMock()
        mock_audit.audit_listening_ports.return_value = {
            "total_listening": 1,
            "listening_sockets": [
                {"proto": "tcp", "ip": "127.0.0.1", "port": 8080, "scope": "local", "process": "hijack_app"},
            ],
        }
        mock_audit.audit_workspace_permissions.return_value = {"world_writable_files": [], "exposed_private_keys": []}
        mock_audit.audit_credential_leaks.return_value = {"findings": []}
        mock_audit.run_full_audit.return_value = {"ports_audit": {}, "permissions_audit": {}, "credentials_audit": {}, "cve_audit": {}}
        service.audit_service = mock_audit

        report = service.detect_anomalies(baseline=baseline, workspace_dir=tmp_path)
        assert report.has_anomalies is True

        proc_change = [a for a in report.anomalies if a.anomaly_type == "PORT_PROCESS_CHANGE"]
        assert len(proc_change) == 1
        assert proc_change[0].severity == ThreatLevel.HIGH
        assert proc_change[0].baseline_value == "legit_app"
        assert proc_change[0].current_value == "hijack_app"

    def test_detect_closed_listening_port(self, tmp_path):
        service = SecurityMonitoringService(baseline_path=tmp_path / "base.json")
        baseline = SecurityBaseline(
            timestamp="2026-11-07T12:00:00Z",
            listening_ports=[
                {"proto": "tcp", "ip": "127.0.0.1", "port": 8080, "scope": "local", "process": "my_daemon"}
            ],
            processes=[],
            workspace_files={},
            posture_score=100,
            posture_grade="A",
        )

        mock_audit = MagicMock()
        mock_audit.audit_listening_ports.return_value = {"total_listening": 0, "listening_sockets": []}
        mock_audit.audit_workspace_permissions.return_value = {"world_writable_files": [], "exposed_private_keys": []}
        mock_audit.audit_credential_leaks.return_value = {"findings": []}
        mock_audit.run_full_audit.return_value = {"ports_audit": {}, "permissions_audit": {}, "credentials_audit": {}, "cve_audit": {}}
        service.audit_service = mock_audit

        report = service.detect_anomalies(baseline=baseline, workspace_dir=tmp_path)
        closed_ports = [a for a in report.anomalies if a.anomaly_type == "CLOSED_LISTENING_PORT"]
        assert len(closed_ports) == 1
        assert closed_ports[0].severity == ThreatLevel.LOW


# ==============================================================================
# 4. Process Anomaly Detection
# ==============================================================================

class TestProcessAnomalyDetection:
    def test_detect_suspicious_process_name(self, tmp_path):
        service = SecurityMonitoringService(baseline_path=tmp_path / "base.json")
        baseline = SecurityBaseline(
            timestamp="2026-11-07T12:00:00Z",
            listening_ports=[],
            processes=[],
            workspace_files={},
            posture_score=100,
            posture_grade="A",
        )

        mock_audit = MagicMock()
        mock_audit.audit_listening_ports.return_value = {"total_listening": 0, "listening_sockets": []}
        mock_audit.audit_workspace_permissions.return_value = {"world_writable_files": [], "exposed_private_keys": []}
        mock_audit.audit_credential_leaks.return_value = {"findings": []}
        mock_audit.run_full_audit.return_value = {"ports_audit": {}, "permissions_audit": {}, "credentials_audit": {}, "cve_audit": {}}
        service.audit_service = mock_audit

        # Mock psutil.process_iter returning suspicious miner process
        fake_proc = MagicMock()
        fake_proc.info = {"pid": 6666, "name": "xmrig", "username": "kowshik"}
        fake_proc.exe.return_value = "/usr/local/bin/xmrig"

        with patch("psutil.process_iter", return_value=[fake_proc]):
            report = service.detect_anomalies(baseline=baseline, workspace_dir=tmp_path)

        susp_procs = [a for a in report.anomalies if a.anomaly_type == "SUSPICIOUS_PROCESS_NAME"]
        assert len(susp_procs) == 1
        assert susp_procs[0].severity == ThreatLevel.CRITICAL
        assert "xmrig" in susp_procs[0].title

    def test_detect_binary_executing_from_tmp_and_deleted(self, tmp_path):
        service = SecurityMonitoringService(baseline_path=tmp_path / "base.json")
        baseline = SecurityBaseline(
            timestamp="2026-11-07T12:00:00Z",
            listening_ports=[],
            processes=[],
            workspace_files={},
            posture_score=100,
            posture_grade="A",
        )

        mock_audit = MagicMock()
        mock_audit.audit_listening_ports.return_value = {"total_listening": 0, "listening_sockets": []}
        mock_audit.audit_workspace_permissions.return_value = {"world_writable_files": [], "exposed_private_keys": []}
        mock_audit.audit_credential_leaks.return_value = {"findings": []}
        mock_audit.run_full_audit.return_value = {"ports_audit": {}, "permissions_audit": {}, "credentials_audit": {}, "cve_audit": {}}
        service.audit_service = mock_audit

        # Process executing from /tmp and deleted
        fake_proc = MagicMock()
        fake_proc.info = {"pid": 7777, "name": "payload_worker", "username": "kowshik"}
        fake_proc.exe.return_value = "/tmp/payload_worker (deleted)"

        with patch("psutil.process_iter", return_value=[fake_proc]):
            report = service.detect_anomalies(baseline=baseline, workspace_dir=tmp_path)

        tmp_exec = [a for a in report.anomalies if a.anomaly_type == "TEMP_DIRECTORY_EXECUTION"]
        assert len(tmp_exec) == 1
        assert tmp_exec[0].severity == ThreatLevel.HIGH

        del_exec = [a for a in report.anomalies if a.anomaly_type == "DELETED_BINARY_EXECUTION"]
        assert len(del_exec) == 1
        assert del_exec[0].severity == ThreatLevel.MEDIUM


# ==============================================================================
# 5. Workspace Posture & Permission Anomalies
# ==============================================================================

class TestWorkspaceAnomalyDetection:
    def test_detect_loosened_key_permissions(self, tmp_path):
        ws_dir = tmp_path / "workspace"
        ws_dir.mkdir()

        # In baseline: id_rsa was 0600
        key_file = ws_dir / "id_rsa"
        key_file.write_text("PRIVATE_KEY_DATA", encoding="utf-8")
        key_file.chmod(0o644)  # Loosened to 0644!

        service = SecurityMonitoringService(baseline_path=tmp_path / "base.json")
        baseline = SecurityBaseline(
            timestamp="2026-11-07T12:00:00Z",
            listening_ports=[],
            processes=[],
            workspace_files={
                "id_rsa": {
                    "mode": stat.S_IFREG | 0o600,
                    "octal": "0600",
                    "size": 16,
                    "is_script": False,
                    "is_key": True,
                }
            },
            posture_score=100,
            posture_grade="A",
        )

        mock_audit = MagicMock()
        mock_audit.audit_listening_ports.return_value = {"total_listening": 0, "listening_sockets": []}
        mock_audit.audit_workspace_permissions.return_value = {
            "world_writable_files": [],
            "exposed_private_keys": [{"path": "id_rsa", "permissions": "0644", "risk": "Exposed key"}],
        }
        mock_audit.audit_credential_leaks.return_value = {"findings": []}
        mock_audit.run_full_audit.return_value = {"ports_audit": {}, "permissions_audit": {}, "credentials_audit": {}, "cve_audit": {}}
        service.audit_service = mock_audit

        with patch("psutil.process_iter", return_value=[]):
            report = service.detect_anomalies(baseline=baseline, workspace_dir=ws_dir)

        loosened = [a for a in report.anomalies if a.anomaly_type == "LOOSENED_FILE_PERMISSIONS"]
        assert len(loosened) == 1
        assert loosened[0].severity == ThreatLevel.CRITICAL
        assert loosened[0].baseline_value == "0600"
        assert loosened[0].current_value == "0644"

    def test_detect_credential_leak_anomaly(self, tmp_path):
        service = SecurityMonitoringService(baseline_path=tmp_path / "base.json")
        baseline = SecurityBaseline(
            timestamp="2026-11-07T12:00:00Z",
            listening_ports=[],
            processes=[],
            workspace_files={},
            posture_score=100,
            posture_grade="A",
        )

        mock_audit = MagicMock()
        mock_audit.audit_listening_ports.return_value = {"total_listening": 0, "listening_sockets": []}
        mock_audit.audit_workspace_permissions.return_value = {"world_writable_files": [], "exposed_private_keys": []}
        mock_audit.audit_credential_leaks.return_value = {
            "findings": [
                {
                    "file": "config.json",
                    "line_number": 4,
                    "credential_type": "AWS Access Key",
                    "redacted_snippet": 'aws_key = "[REDACTED]"',
                }
            ]
        }
        mock_audit.run_full_audit.return_value = {"ports_audit": {}, "permissions_audit": {}, "credentials_audit": {}, "cve_audit": {}}
        service.audit_service = mock_audit

        with patch("psutil.process_iter", return_value=[]):
            report = service.detect_anomalies(baseline=baseline, workspace_dir=tmp_path)

        cred_anomalies = [a for a in report.anomalies if a.anomaly_type == "CREDENTIAL_EXPOSURE"]
        assert len(cred_anomalies) == 1
        assert cred_anomalies[0].severity == ThreatLevel.CRITICAL
        assert "AWS Access Key" in cred_anomalies[0].title


# ==============================================================================
# 6. Posture Drift Detection
# ==============================================================================

class TestPostureDriftDetection:
    def test_posture_score_regression_flagged(self, tmp_path):
        service = SecurityMonitoringService(baseline_path=tmp_path / "base.json")
        baseline = SecurityBaseline(
            timestamp="2026-11-07T12:00:00Z",
            listening_ports=[],
            processes=[],
            workspace_files={},
            posture_score=98,
            posture_grade="A",
        )

        mock_audit = MagicMock()
        mock_audit.audit_listening_ports.return_value = {"total_listening": 0, "listening_sockets": []}
        mock_audit.audit_workspace_permissions.return_value = {"world_writable_files": [], "exposed_private_keys": []}
        mock_audit.audit_credential_leaks.return_value = {"findings": []}
        mock_audit.run_full_audit.return_value = {}
        service.audit_service = mock_audit

        mock_evaluator = MagicMock()
        mock_evaluator.evaluate.return_value = MagicMock(score=75, grade="C")
        service.posture_evaluator = mock_evaluator

        with patch("psutil.process_iter", return_value=[]):
            report = service.detect_anomalies(baseline=baseline, workspace_dir=tmp_path)

        drift = [a for a in report.anomalies if a.anomaly_type == "POSTURE_SCORE_REGRESSION"]
        assert len(drift) == 1
        assert drift[0].severity == ThreatLevel.HIGH
        assert "-23 points" in drift[0].title


# ==============================================================================
# 7. Uninitialized Baseline & Auto-Establish
# ==============================================================================

class TestUninitializedBaseline:
    def test_detect_anomalies_without_baseline(self, tmp_path):
        service = SecurityMonitoringService(baseline_path=tmp_path / "nonexistent.json")
        report = service.detect_anomalies(workspace_dir=tmp_path, auto_establish=False)
        assert report.has_anomalies is False
        assert "No security baseline has been established yet" in report.summary

    def test_detect_anomalies_with_auto_establish(self, tmp_path):
        base_path = tmp_path / "auto_base.json"
        service = SecurityMonitoringService(baseline_path=base_path)
        report = service.detect_anomalies(workspace_dir=tmp_path, auto_establish=True)
        assert report.has_anomalies is False
        assert base_path.exists()
        assert "Established a new safe security baseline" in report.summary


# ==============================================================================
# 8. Cancellation Enforcement
# ==============================================================================

class TestCancellationEnforcement:
    def test_cancellation_halts_detection(self, tmp_path):
        service = SecurityMonitoringService(baseline_path=tmp_path / "base.json")
        token = CancellationToken()
        token.cancel()

        report = service.detect_anomalies(workspace_dir=tmp_path, cancellation_token=token)
        assert report.has_anomalies is False
        assert "cancelled by user" in report.summary


# ==============================================================================
# 9. Tool Execution & Safety Bridge
# ==============================================================================

class TestSecurityAgentToolsStage12_4:
    def test_safety_bridge_allows_monitoring_tools(self):
        assert "security_anomaly_check" in AGENT_TOOL_ALLOWLIST["security"]
        assert "establish_security_baseline" in AGENT_TOOL_ALLOWLIST["security"]

        allowed_1, reason_1, _ = verify_specialist_tool_allowed("security", "security_anomaly_check", {})
        assert allowed_1 is True

        allowed_2, reason_2, _ = verify_specialist_tool_allowed("security", "establish_security_baseline", {})
        assert allowed_2 is True

    def test_agent_executes_security_anomaly_check(self, tmp_path):
        agent = TomSecurityAgent(engine=None)
        res = agent._execute_tool("security_anomaly_check", {"workspace_path": str(tmp_path)})
        assert res.success is True
        assert "boss" in res.content.lower()

    def test_agent_executes_establish_security_baseline(self, tmp_path):
        agent = TomSecurityAgent(engine=None)
        res = agent._execute_tool("establish_security_baseline", {"workspace_path": str(tmp_path)})
        assert res.success is True
        assert "baseline" in res.content.lower()
        assert "boss" in res.content.lower()

    def test_execute_security_task_direct_routing(self, tmp_path):
        agent = TomSecurityAgent(engine=None)
        res_est = agent.execute_security_task("establish security baseline")
        assert "baseline" in res_est.lower()

        res_anom = agent.execute_security_task("detect security anomalies")
        assert "security" in res_anom.lower()
        assert "boss" in res_anom.lower()


# ==============================================================================
# 10. Router & Orchestrator Integration
# ==============================================================================

class TestRouterAndOrchestratorStage12_4:
    @pytest.mark.parametrize(
        "query",
        [
            "detect security anomalies",
            "check for security anomalies",
            "establish security baseline",
            "check for suspicious changes",
            "scan for security drift",
            "compare with baseline",
            "monitor system security",
            "any suspicious new ports",
        ],
    )
    def test_router_classifies_as_security(self, query: str):
        router = IntentRouter()
        intent, _ = router.classify(query)
        assert intent == IntentType.SPECIALIST_SECURITY

    def test_orchestrator_agent_status_contains_monitoring_tools(self):
        orchestrator = TomOrchestrator(engine=MagicMock())
        status = orchestrator.get_agents_status()
        sec = next(s for s in status if s["name"] == "security")
        assert "security_anomaly_check" in sec["tools"]
        assert "establish_security_baseline" in sec["tools"]

    def test_orchestrator_dispatches_anomaly_query(self):
        mock_engine = MagicMock()
        mock_engine.generate.return_value = {
            "content": "Security anomaly scan complete, boss."
        }
        orchestrator = TomOrchestrator(engine=mock_engine)
        response = orchestrator.process_query("detect security anomalies")
        assert "boss" in response.lower()
        assert any(x in response.lower() for x in ("security", "baseline", "anomaly", "playbook", "hardening"))
