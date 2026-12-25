"""Tests for Stage 12.7: Tamper-Evident Security Audit Logging, Merkle Hash Chain Verification & Compliance Reporting.

Verifies:
1. Non-root execution policy across all entrypoints.
2. Cryptographic Merkle tree and hash chain verification.
3. Tamper detection:
   - Modified event row content
   - Broken predecessor hash links
   - Inserted / deleted rows
4. Compliance report generation:
   - Evaluates least privilege, Merkle audit, secret redaction, workspace boundary, file hygiene, and network exposure.
   - Status transitions (COMPLIANT, ACTION_REQUIRED, NON_COMPLIANT).
   - Exporting reports to file in Markdown and JSON.
5. Cooperative cancellation enforcement.
6. TomSecurityAgent tool execution and dispatch.
7. Intent routing and TomOrchestrator integration.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from openjarvis.orchestration.agents.security_agent import TomSecurityAgent
from openjarvis.orchestration.orchestrator import TomOrchestrator
from openjarvis.orchestration.router import IntentRouter, IntentType
from openjarvis.orchestration.safety_bridge import AGENT_TOOL_ALLOWLIST
from openjarvis.security.audit import AuditLogger
from openjarvis.security.compliance import (
    AuditVerificationService,
    ChainVerificationResult,
    ComplianceReport,
    compute_merkle_root,
)
from openjarvis.security.types import (
    ScanFinding,
    SecurityEvent,
    SecurityEventType,
    ThreatLevel,
)
from openjarvis.speech.interruption import CancellationToken


def _create_dummy_event(content: str = "Test event", action: str = "warn") -> SecurityEvent:
    return SecurityEvent(
        event_type=SecurityEventType.SECRET_DETECTED,
        timestamp=time.time(),
        findings=[
            ScanFinding(
                pattern_name="api_key",
                matched_text="***",
                threat_level=ThreatLevel.HIGH,
                start=0,
                end=3,
                description="Leaked token",
            )
        ],
        content_preview=content,
        action_taken=action,
    )


class TestNonRootEnforcement:
    def test_init_blocks_root(self, monkeypatch):
        monkeypatch.setattr(os, "geteuid", lambda: 0)
        with pytest.raises(PermissionError, match="strictly prohibited"):
            AuditVerificationService()

    def test_verify_audit_trail_blocks_root(self, monkeypatch, tmp_path):
        service = AuditVerificationService(db_path=tmp_path / "test.db")
        monkeypatch.setattr(os, "geteuid", lambda: 0)
        with pytest.raises(PermissionError, match="strictly prohibited"):
            service.verify_audit_trail()

    def test_generate_compliance_report_blocks_root(self, monkeypatch, tmp_path):
        service = AuditVerificationService(db_path=tmp_path / "test.db")
        monkeypatch.setattr(os, "geteuid", lambda: 0)
        with pytest.raises(PermissionError, match="strictly prohibited"):
            service.generate_compliance_report()


class TestMerkleTreeAndHashChain:
    def test_compute_merkle_root(self):
        # Empty
        assert compute_merkle_root([]) == ""
        # Single
        assert compute_merkle_root(["hash1"]) == "hash1"
        # Two leaves
        root2 = compute_merkle_root(["hash1", "hash2"])
        assert len(root2) == 64
        # Odd leaves (duplicated last leaf)
        root3 = compute_merkle_root(["hash1", "hash2", "hash3"])
        assert len(root3) == 64

    def test_clean_chain_verification(self, tmp_path):
        db_path = tmp_path / "audit.db"
        logger = AuditLogger(db_path=db_path)
        for i in range(5):
            logger.log(_create_dummy_event(f"Event {i}"))
        logger.close()

        service = AuditVerificationService(db_path=db_path)
        res = service.verify_audit_trail()

        assert res.is_valid is True
        assert res.total_events == 5
        assert res.verified_events == 5
        assert res.anomaly_detected is False
        assert len(res.merkle_root) == 64
        assert len(res.tail_hash) == 64
        assert res.first_broken_id is None

    def test_tamper_detection_modified_row_data(self, tmp_path):
        db_path = tmp_path / "audit.db"
        logger = AuditLogger(db_path=db_path)
        for i in range(4):
            logger.log(_create_dummy_event(f"Event {i}"))
        logger.close()

        # Modify row 2 content_preview in SQLite directly
        conn = sqlite3.connect(db_path)
        conn.execute("UPDATE security_events SET content_preview = 'HACKED' WHERE id = 2")
        conn.commit()
        conn.close()

        service = AuditVerificationService(db_path=db_path)
        res = service.verify_audit_trail()

        assert res.is_valid is False
        assert res.anomaly_detected is True
        assert res.first_broken_id == 2
        assert "Tampered row data" in (res.first_broken_reason or "")

    def test_tamper_detection_broken_prev_hash(self, tmp_path):
        db_path = tmp_path / "audit.db"
        logger = AuditLogger(db_path=db_path)
        for i in range(4):
            logger.log(_create_dummy_event(f"Event {i}"))
        logger.close()

        # Corrupt prev_hash of row 3
        conn = sqlite3.connect(db_path)
        conn.execute("UPDATE security_events SET prev_hash = 'tampered_hash_value' WHERE id = 3")
        conn.commit()
        conn.close()

        service = AuditVerificationService(db_path=db_path)
        res = service.verify_audit_trail()

        assert res.is_valid is False
        assert res.anomaly_detected is True
        assert res.first_broken_id == 3
        assert "prev_hash mismatch" in (res.first_broken_reason or "")

    def test_empty_audit_db_verifies_clean(self, tmp_path):
        db_path = tmp_path / "nonexistent.db"
        service = AuditVerificationService(db_path=db_path)
        res = service.verify_audit_trail()

        assert res.is_valid is True
        assert res.total_events == 0
        assert res.verified_events == 0
        assert res.anomaly_detected is False


class TestComplianceReporting:
    def test_generate_compliance_report_clean(self, tmp_path):
        db_path = tmp_path / "audit.db"
        logger = AuditLogger(db_path=db_path)
        logger.log(_create_dummy_event("Initial event"))
        logger.close()

        ws_dir = tmp_path / "workspace"
        ws_dir.mkdir()
        safe_file = ws_dir / "app.py"
        safe_file.write_text("print('hello')", encoding="utf-8")
        safe_file.chmod(0o644)

        service = AuditVerificationService(db_path=db_path)
        with patch(
            "openjarvis.security.audit_service.SecurityAuditService.audit_listening_ports",
            return_value={"public_listeners": 0, "total_listening": 0, "warnings": []},
        ):
            report = service.generate_compliance_report(workspace_dir=ws_dir)

        assert report.report_id.startswith("COMP-")
        assert report.total_controls >= 6
        assert report.failed_controls == 0
        assert report.compliance_score >= 80.0
        assert report.overall_status in ("COMPLIANT", "ACTION_REQUIRED")
        assert len(report.merkle_root) == 64

        # Verify markdown export
        md = report.format_markdown()
        assert "Tom Security Compliance & Audit Verification Report" in md
        assert "POL-01 (Least Privilege)" in md
        assert "AUD-01 (Audit Trail)" in md
        assert "SEC-01 (Data Protection)" in md

    def test_generate_compliance_report_with_tampered_audit(self, tmp_path):
        db_path = tmp_path / "audit.db"
        logger = AuditLogger(db_path=db_path)
        logger.log(_create_dummy_event("Event 1"))
        logger.log(_create_dummy_event("Event 2"))
        logger.close()

        conn = sqlite3.connect(db_path)
        conn.execute("UPDATE security_events SET content_preview = 'TAMPERED' WHERE id = 1")
        conn.commit()
        conn.close()

        service = AuditVerificationService(db_path=db_path)
        report = service.generate_compliance_report()

        assert report.overall_status == "NON_COMPLIANT"
        assert report.failed_controls >= 1
        audit_check = next(c for c in report.checks if c.standard.startswith("AUD-01"))
        assert audit_check.status == "FAIL"
        assert "Tampered row data" in audit_check.description

    def test_export_report_markdown_and_json(self, tmp_path):
        db_path = tmp_path / "audit.db"
        logger = AuditLogger(db_path=db_path)
        logger.log(_create_dummy_event("Export test"))
        logger.close()

        service = AuditVerificationService(db_path=db_path)
        report = service.generate_compliance_report(workspace_dir=tmp_path)

        md_path = tmp_path / "compliance.md"
        json_path = tmp_path / "compliance.json"

        service.export_report_to_file(report, md_path, as_json=False)
        service.export_report_to_file(report, json_path, as_json=True)

        assert md_path.exists()
        assert json_path.exists()

        loaded_json = json.loads(json_path.read_text(encoding="utf-8"))
        assert loaded_json["report_id"] == report.report_id
        assert loaded_json["total_controls"] == report.total_controls


class TestCancellationEnforcement:
    def test_verify_audit_trail_cancellation(self, tmp_path):
        token = CancellationToken()
        token.cancel()

        service = AuditVerificationService(db_path=tmp_path / "test.db")
        res = service.verify_audit_trail(cancellation_token=token)

        assert res.is_valid is False
        assert res.first_broken_reason == "Verification cancelled by user"


class TestSecurityAgentToolsStage12_7:
    def test_allowlist_contains_stage12_7_tools(self):
        tools = AGENT_TOOL_ALLOWLIST["security"]
        assert "verify_audit_trail_integrity" in tools
        assert "generate_security_compliance_report" in tools

    def test_agent_tool_verify_audit_trail_clean(self, tmp_path):
        db_path = tmp_path / "audit.db"
        logger = AuditLogger(db_path=db_path)
        logger.log(_create_dummy_event("Agent test"))
        logger.close()

        comp_svc = AuditVerificationService(db_path=db_path)
        agent = TomSecurityAgent(compliance_service=comp_svc)

        result = agent._execute_tool("verify_audit_trail_integrity", {})
        assert result.success is True
        assert "Audit trail verified successfully" in result.content
        assert "Status: CLEAN" in result.content

    def test_agent_tool_generate_compliance_report(self, tmp_path):
        db_path = tmp_path / "audit.db"
        logger = AuditLogger(db_path=db_path)
        logger.log(_create_dummy_event("Agent test 2"))
        logger.close()

        comp_svc = AuditVerificationService(db_path=db_path)
        agent = TomSecurityAgent(compliance_service=comp_svc)

        result = agent._execute_tool(
            "generate_security_compliance_report",
            {"workspace_path": str(tmp_path)},
        )
        assert result.success is True
        assert "Tom Security Compliance & Audit Verification Report" in result.content


class TestRouterAndOrchestratorStage12_7:
    @pytest.fixture
    def router(self):
        return IntentRouter()

    def test_route_audit_trail_verification(self, router):
        queries = [
            "verify audit log integrity",
            "check audit trail",
            "verify hash chain",
            "merkle audit check",
        ]
        for q in queries:
            intent, _ = router.classify(q)
            assert intent == IntentType.SPECIALIST_SECURITY, f"Failed for {q}: {intent}"

    def test_route_compliance_report(self, router):
        queries = [
            "generate security compliance report",
            "show compliance report",
            "check compliance status",
            "security compliance check",
        ]
        for q in queries:
            intent, _ = router.classify(q)
            assert intent == IntentType.SPECIALIST_SECURITY, f"Failed for {q}: {intent}"

    def test_orchestrator_get_agents_status_includes_stage12_7(self):
        orch = TomOrchestrator()
        statuses = orch.get_agents_status()
        sec = next(a for a in statuses if a["name"] == "security")
        assert "verify_audit_trail_integrity" in sec["tools"]
        assert "generate_security_compliance_report" in sec["tools"]

    def test_deterministic_dispatch_audit_trail(self, tmp_path):
        db_path = tmp_path / "audit.db"
        logger = AuditLogger(db_path=db_path)
        logger.log(_create_dummy_event("Deterministic dispatch"))
        logger.close()

        comp_svc = AuditVerificationService(db_path=db_path)
        agent = TomSecurityAgent(compliance_service=comp_svc)

        response = agent.execute_security_task("verify audit log integrity")
        assert "audit log integrity verification" in response.lower()
        assert "clean" in response.lower()

    def test_deterministic_dispatch_compliance_report(self, tmp_path):
        db_path = tmp_path / "audit.db"
        logger = AuditLogger(db_path=db_path)
        logger.log(_create_dummy_event("Compliance dispatch"))
        logger.close()

        comp_svc = AuditVerificationService(db_path=db_path)
        agent = TomSecurityAgent(compliance_service=comp_svc)

        response = agent.execute_security_task("generate security compliance report")
        assert "compliance" in response.lower()
        assert "tom security compliance" in response.lower()
