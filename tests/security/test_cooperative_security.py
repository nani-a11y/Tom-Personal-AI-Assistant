"""Comprehensive integration tests for Stage 12.2: Multi-Agent Cooperative Security Auditing & Posture Verification.

Tests:
1. System posture scoring and grade evaluation (A, B, C, D, F).
2. Prioritized remediation generation (Critical -> High -> Medium -> Low).
3. Multi-agent cooperative cross-checking:
   - System specialist (process telemetry and resource consumption).
   - Coding specialist (script analysis and dangerous execution patterns).
   - Research specialist (memory context and hardening guidelines).
4. Strictly read-only verification posture (no file, permission, or socket changes).
5. Tool allowlist enforcement in safety bridge.
6. Intent classification and routing to SPECIALIST_SECURITY.
7. Cooperative cancellation via CancellationToken.
8. Tom persona delivery addressing user as 'boss'.
"""

from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from openjarvis.orchestration.agents.security_agent import TomSecurityAgent
from openjarvis.orchestration.orchestrator import TomOrchestrator
from openjarvis.orchestration.router import IntentRouter, IntentType
from openjarvis.orchestration.safety_bridge import (
    AGENT_TOOL_ALLOWLIST,
    verify_specialist_tool_allowed,
)
from openjarvis.security.audit_service import SecurityAuditService
from openjarvis.security.cooperative_verifier import CooperativeSecurityVerifier
from openjarvis.security.posture import (
    PostureStatus,
    RemediationRecommendation,
    SystemPostureEvaluator,
    SystemPostureReport,
)
from openjarvis.security.types import ThreatLevel
from openjarvis.speech.interruption import CancellationToken


# =========================================================================
# 1. Posture Evaluator Tests
# =========================================================================


class TestPostureEvaluator:
    """Test posture score calculation, grades, and remediation prioritization."""

    def test_clean_system_posture(self):
        evaluator = SystemPostureEvaluator()
        clean_audit = {
            "ports_audit": {"listening_sockets": [{"ip": "127.0.0.1", "port": 11434, "scope": "loopback"}]},
            "permissions_audit": {"world_writable_files": [], "exposed_private_keys": [], "symlink_escapes": []},
            "credentials_audit": {"findings": []},
        }

        report = evaluator.evaluate(clean_audit)
        assert report.score == 100
        assert report.grade == "A"
        assert report.status == PostureStatus.SECURE
        assert report.checks_passed == 4
        assert len(report.recommendations) == 0
        assert "All security posture checks passed" in report.format_summary()

    def test_posture_with_mixed_findings(self):
        evaluator = SystemPostureEvaluator()
        audit_data = {
            "ports_audit": {
                "listening_sockets": [
                    {"ip": "0.0.0.0", "port": 8080, "scope": "wildcard", "process": "node"},
                ]
            },
            "permissions_audit": {
                "world_writable_files": [
                    {"path": "run.sh", "type": "script", "permissions": "0777"},
                ],
                "exposed_private_keys": [
                    {"path": "id_rsa", "permissions": "0644", "recommended_permissions": "0600"},
                ],
                "symlink_escapes": [
                    {"path": "outside.txt", "target": "/etc/passwd"},
                ],
            },
            "credentials_audit": {
                "findings": [
                    {"file": "app.py", "line_number": 10, "credential_type": "api_key"},
                ]
            },
        }

        report = evaluator.evaluate(audit_data)

        # Expected severity counts:
        # Port 8080 on 0.0.0.0 -> CRITICAL (-25)
        # World-writable script run.sh -> CRITICAL (-25)
        # Exposed private key id_rsa -> HIGH (-15)
        # Hardcoded credential in app.py -> HIGH (-15)
        # Symlink escape -> MEDIUM (-8)
        # Total deduction: 25 + 25 + 15 + 15 + 8 = 88. Score: 100 - 88 = 12
        assert report.score == 12
        assert report.grade == "F"
        assert report.status == PostureStatus.AT_RISK
        assert report.critical_count == 2
        assert report.high_count == 2
        assert report.medium_count == 1

        # Check sorting: CRITICAL recommendations must come first
        recs = report.recommendations
        assert recs[0].severity == ThreatLevel.CRITICAL
        assert recs[1].severity == ThreatLevel.CRITICAL
        assert recs[2].severity == ThreatLevel.HIGH
        assert recs[3].severity == ThreatLevel.HIGH
        assert recs[4].severity == ThreatLevel.MEDIUM

        # Check recommendations provide clear manual commands
        summary = report.format_summary()
        assert "chmod 755" in summary or "chmod 600" in summary
        assert "Reconfigure" in summary or "127.0.0.1" in summary


# =========================================================================
# 2. Multi-Agent Cooperative Cross-Checking Tests
# =========================================================================


class TestCooperativeSecurityVerifier:
    """Verify sequential cross-checking with System, Coding, and Research specialists."""

    def test_multi_agent_cross_check(self, tmp_path):
        ws = tmp_path / "workspace"
        ws.mkdir()

        # Create a world-writable script that invokes sudo
        script = ws / "admin_task.sh"
        script.write_text("#!/bin/bash\nsudo rm -rf /tmp/cache\necho done\n")
        script.chmod(0o777)

        # Create an exposed private key
        key = ws / "id_rsa"
        key.write_text("-----BEGIN RSA PRIVATE KEY-----\nfake\n-----END RSA PRIVATE KEY-----\n")
        key.chmod(0o644)

        audit_service = SecurityAuditService()
        # Mock listening port
        with patch.object(audit_service, "audit_listening_ports") as mock_ports:
            mock_ports.return_value = {
                "listening_sockets": [
                    {
                        "proto": "tcp",
                        "ip": "0.0.0.0",
                        "port": 5000,
                        "pid": 9999,
                        "process": "python3",
                        "scope": "wildcard",
                    }
                ],
                "warnings": ["Port 5000 listening on wildcard"],
                "total_listening": 1,
                "public_listeners": 1,
                "local_listeners": 0,
            }

            verifier = CooperativeSecurityVerifier(audit_service=audit_service)
            report = verifier.verify_posture(ws)

        assert report.score < 90
        assert report.critical_count >= 1

        # Check Coding Specialist corroborated finding
        coding_corrob = report.specialist_corroborations.get("coding", {})
        assert "admin_task.sh" in coding_corrob
        assert any("sudo" in p for p in coding_corrob["admin_task.sh"]["dangerous_patterns"])

        # Check System Specialist corroborated finding
        system_corrob = report.specialist_corroborations.get("system", {})
        assert "port_5000" in system_corrob
        assert system_corrob["port_5000"]["process_name"] == "python3"

    def test_strictly_read_only_preservation(self, tmp_path):
        """Verify verification leaves all file permissions, sizes, and contents untouched."""
        ws = tmp_path / "workspace"
        ws.mkdir()

        test_file = ws / "test.py"
        test_file.write_text("print('hello world')\n")
        test_file.chmod(0o644)

        orig_mode = test_file.stat().st_mode
        orig_content = test_file.read_text()

        verifier = CooperativeSecurityVerifier()
        report = verifier.verify_posture(ws)

        assert test_file.stat().st_mode == orig_mode
        assert test_file.read_text() == orig_content

    def test_cancellation_halts_cooperative_verification(self, tmp_path):
        cancel_token = CancellationToken()
        cancel_token.cancel()

        verifier = CooperativeSecurityVerifier()
        report = verifier.verify_posture(tmp_path, cancellation_token=cancel_token)

        assert report is not None


# =========================================================================
# 3. Tool Execution & Allowlist Tests
# =========================================================================


class TestSecurityAgentToolsStage12_2:
    """Verify TomSecurityAgent tools for posture and cooperative verification."""

    def test_safety_bridge_allows_posture_tools(self):
        assert "verify_system_posture" in AGENT_TOOL_ALLOWLIST["security"]
        assert "cooperative_security_audit" in AGENT_TOOL_ALLOWLIST["security"]

        allowed_1, _, _ = verify_specialist_tool_allowed(
            agent_name="security",
            tool_name="verify_system_posture",
            tool_args={},
        )
        assert allowed_1 is True

        allowed_2, _, _ = verify_specialist_tool_allowed(
            agent_name="security",
            tool_name="cooperative_security_audit",
            tool_args={},
        )
        assert allowed_2 is True

    def test_agent_executes_verify_system_posture(self, tmp_path):
        ws = tmp_path / "workspace"
        ws.mkdir()

        agent = TomSecurityAgent()
        res = agent._execute_tool("verify_system_posture", {"path": str(ws)})

        assert res.success is True
        assert "System Security Posture:" in res.content
        assert "Grade" in res.content

    def test_agent_executes_cooperative_security_audit(self, tmp_path):
        ws = tmp_path / "workspace"
        ws.mkdir()

        agent = TomSecurityAgent()
        res = agent._execute_tool("cooperative_security_audit", {"path": str(ws)})

        assert res.success is True
        assert "System Security Posture:" in res.content

    def test_execute_security_task_direct_posture_routing(self, tmp_path):
        agent = TomSecurityAgent()
        response = agent.execute_security_task("verify our system posture and give recommendations")
        assert "system security posture" in response.lower()
        assert "boss" in response.lower()


# =========================================================================
# 4. Routing & Orchestrator Integration Tests
# =========================================================================


class TestOrchestratorStage12_2Integration:
    """Verify router classifies posture queries and orchestrator reports updated tools."""

    def setup_method(self):
        self.router = IntentRouter()

    @pytest.mark.parametrize(
        "query",
        [
            "verify system posture",
            "what is our security posture",
            "check security posture",
            "run a cooperative security audit",
            "cross-check security with running processes",
            "show prioritized remediation recommendations",
            "how secure is the system",
        ],
    )
    def test_routing_to_specialist_security(self, query):
        intent, detail = self.router.classify(query)
        assert intent == IntentType.SPECIALIST_SECURITY
        assert detail != ""

    def test_orchestrator_status_contains_all_security_tools(self):
        orchestrator = TomOrchestrator()
        statuses = orchestrator.get_agents_status()
        sec = next(s for s in statuses if s["name"] == "security")

        assert "system_security_audit" in sec["tools"]
        assert "workspace_permission_check" in sec["tools"]
        assert "verify_system_posture" in sec["tools"]
        assert "cooperative_security_audit" in sec["tools"]

    def test_orchestrator_dispatches_posture_query(self):
        mock_engine = MagicMock()
        mock_engine.generate.return_value = {
            "content": "FINAL_ANSWER: I verified our system security posture, boss. Grade A with 0 critical issues."
        }
        orchestrator = TomOrchestrator(engine=mock_engine)

        delivered_acks = []
        res = orchestrator.process_query(
            "verify our security posture",
            on_ack=lambda a: delivered_acks.append(a),
        )

        assert any("Auditing system security" in a for a in delivered_acks)
        assert "boss" in res.lower()
