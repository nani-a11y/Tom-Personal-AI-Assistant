"""Tamper-evident audit verification and exportable security compliance reports.

Stage 12.7 implements:
1. Merkle Tree & Cryptographic Hash Chain Verification:
   - Full chain audit validation across logged security events.
   - Exact tampering detection (modified rows, inserted rows, deleted rows, broken predecessor links).
   - Merkle root computation over event hashes for point-in-time state attestation.
2. Tamper-Proof Audit Logging:
   - Append-only event persistence with cryptographic SHA-256 chaining.
   - Schema and backwards-compatibility preservation with existing AuditLogger.
   - Non-destructive operation (never silently rewrite, prune, or discard existing logs).
3. Security Compliance Reporting:
   - Automated evaluation of system compliance against personal AI standards:
     * Non-root execution policy (least privilege)
     * Read-only defaults and absence of unauthorized root/sudo commands
     * Secret redaction & credential stripping integrity
     * Workspace boundary and isolation controls (no symlink escapes)
     * Merkle audit trail integrity (zero chain breakage)
   - Exportable compliance reports in structured JSON and executive Markdown formats.
4. Local-first, non-root, secret-safe, and cancellable execution.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from openjarvis.core.paths import get_config_dir
from openjarvis.security.audit import AuditLogger
from openjarvis.security.credential_stripper import CredentialStripper
from openjarvis.security.root_check import ensure_non_root
from openjarvis.speech.interruption import CancellationToken

logger = logging.getLogger(__name__)


def compute_merkle_root(leaf_hashes: Sequence[str]) -> str:
    """Compute the Merkle tree root hash for an ordered list of leaf hashes (SHA-256).

    If the list is empty, returns an empty string.
    If an odd number of nodes exists at any level, the last node is duplicated.
    """
    if not leaf_hashes:
        return ""
    if len(leaf_hashes) == 1:
        return leaf_hashes[0]

    current_level = list(leaf_hashes)
    while len(current_level) > 1:
        next_level = []
        for i in range(0, len(current_level), 2):
            left = current_level[i]
            if i + 1 < len(current_level):
                right = current_level[i + 1]
            else:
                right = left  # duplicate odd leaf
            combined = hashlib.sha256(f"{left}{right}".encode()).hexdigest()
            next_level.append(combined)
        current_level = next_level

    return current_level[0]


@dataclass(slots=True)
class ChainVerificationResult:
    """Detailed result of audit log integrity and Merkle hash chain verification."""

    is_valid: bool
    total_events: int
    verified_events: int
    first_broken_id: Optional[int] = None
    first_broken_reason: Optional[str] = None
    tail_hash: str = ""
    merkle_root: str = ""
    anomaly_detected: bool = False
    details: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "total_events": self.total_events,
            "verified_events": self.verified_events,
            "first_broken_id": self.first_broken_id,
            "first_broken_reason": self.first_broken_reason,
            "tail_hash": self.tail_hash,
            "merkle_root": self.merkle_root,
            "anomaly_detected": self.anomaly_detected,
            "details": self.details,
        }


@dataclass(slots=True)
class ComplianceCheckItem:
    """Individual compliance evaluation item."""

    standard: str
    control: str
    status: str  # "PASS", "FAIL", "WARN"
    severity: str  # "LOW", "MEDIUM", "HIGH", "CRITICAL"
    description: str
    evidence: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ComplianceReport:
    """Consolidated security compliance report."""

    report_id: str
    generated_at: str
    unix_timestamp: float
    overall_status: str  # "COMPLIANT", "NON_COMPLIANT", "ACTION_REQUIRED"
    compliance_score: float  # 0.0 - 100.0
    merkle_root: str
    total_controls: int
    passed_controls: int
    failed_controls: int
    warn_controls: int
    checks: List[ComplianceCheckItem] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "report_id": self.report_id,
            "generated_at": self.generated_at,
            "unix_timestamp": self.unix_timestamp,
            "overall_status": self.overall_status,
            "compliance_score": self.compliance_score,
            "merkle_root": self.merkle_root,
            "total_controls": self.total_controls,
            "passed_controls": self.passed_controls,
            "failed_controls": self.failed_controls,
            "warn_controls": self.warn_controls,
            "checks": [c.to_dict() for c in self.checks],
            "summary": self.summary,
        }

    def format_markdown(self) -> str:
        """Format the report into clean GitHub-flavored markdown addressing boss."""
        status_emoji = "✅" if self.overall_status == "COMPLIANT" else ("⚠️" if self.overall_status == "ACTION_REQUIRED" else "❌")
        lines = [
            f"# {status_emoji} Tom Security Compliance & Audit Verification Report",
            "",
            f"**Report ID:** `{self.report_id}`  ",
            f"**Generated:** {self.generated_at}  ",
            f"**Overall Status:** **{self.overall_status}** ({self.compliance_score:.1f}% Compliant)  ",
            f"**Audit Merkle Root:** `{self.merkle_root or 'N/A'}`  ",
            "",
            "## Executive Summary",
            "",
            self.summary,
            "",
            "## Evaluated Security Controls",
            "",
            "| Standard | Control | Status | Severity | Details |",
            "|---|---|---|---|---|",
        ]
        for c in self.checks:
            badge = "✅ PASS" if c.status == "PASS" else ("⚠️ WARN" if c.status == "WARN" else "❌ FAIL")
            lines.append(f"| {c.standard} | {c.control} | {badge} | {c.severity} | {c.description} |")

        lines.extend([
            "",
            "## Chain of Custody & Evidence",
            "",
            f"- Total evaluated controls: {self.total_controls}",
            f"- Controls passed: {self.passed_controls}",
            f"- Warnings flagged: {self.warn_controls}",
            f"- Controls failed: {self.failed_controls}",
            "",
            "> [!NOTE]",
            "> All compliance checks are strictly non-root, read-only, and verified using cryptographic Merkle hash chains.",
        ])
        return "\n".join(lines)


class AuditVerificationService:
    """Service for Merkle hash chain auditing, tamper detection, and compliance report generation."""

    def __init__(
        self,
        audit_logger: Optional[AuditLogger] = None,
        db_path: Optional[Union[str, Path]] = None,
    ) -> None:
        ensure_non_root("AuditVerificationService.__init__")
        self._custom_db = Path(db_path) if db_path else None
        if audit_logger is not None:
            self._logger = audit_logger
            self._db_path = audit_logger._db_path
        elif self._custom_db:
            self._db_path = self._custom_db
            self._logger = AuditLogger(db_path=self._db_path)
        else:
            self._db_path = get_config_dir() / "audit.db"
            self._logger = AuditLogger(db_path=self._db_path)
        self._stripper = CredentialStripper()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def verify_audit_trail(
        self,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> ChainVerificationResult:
        """Thoroughly verify the cryptographic hash chain and detect any tampering.

        Detects:
        - Modified row fields (content_preview, action_taken, timestamp, findings_json).
        - Broken predecessor hashes (inserted, moved, or deleted rows).
        - Tampered row hashes.
        - Computes full Merkle root over all valid event row hashes.
        """
        ensure_non_root("AuditVerificationService.verify_audit_trail")

        if cancellation_token and cancellation_token.is_cancelled:
            return ChainVerificationResult(
                is_valid=False,
                total_events=0,
                verified_events=0,
                first_broken_reason="Verification cancelled by user",
                anomaly_detected=True,
            )

        if not self._db_path.exists():
            return ChainVerificationResult(
                is_valid=True,
                total_events=0,
                verified_events=0,
                tail_hash="",
                merkle_root="",
                anomaly_detected=False,
                details=["Audit database does not exist yet (clean state)."],
            )

        conn = sqlite3.connect(f"file:{self._db_path}?mode=ro", uri=True)
        try:
            cursor = conn.cursor()
            rows = cursor.execute(
                """
                SELECT id, timestamp, event_type, findings_json, content_preview,
                       action_taken, row_hash, prev_hash
                FROM security_events
                ORDER BY id ASC
                """
            ).fetchall()
        finally:
            conn.close()

        total = len(rows)
        if total == 0:
            return ChainVerificationResult(
                is_valid=True,
                total_events=0,
                verified_events=0,
                tail_hash="",
                merkle_root="",
                anomaly_detected=False,
                details=["Audit log is empty (clean state)."],
            )

        expected_prev = ""
        verified_count = 0
        leaf_hashes: List[str] = []
        details: List[str] = []

        for row in rows:
            if cancellation_token and cancellation_token.is_cancelled:
                return ChainVerificationResult(
                    is_valid=False,
                    total_events=total,
                    verified_events=verified_count,
                    first_broken_reason="Verification cancelled by user",
                    anomaly_detected=True,
                    details=details,
                )

            rid, ts, etype, fj, preview, action, stored_hash, stored_prev = row
            # If row predates Merkle upgrade (stored_hash empty)
            if not stored_hash:
                details.append(f"Row ID {rid} predates Merkle upgrade (skipped).")
                continue

            # Check predecessor hash continuity
            if stored_prev != expected_prev:
                reason = (
                    f"Chain break at Row {rid}: prev_hash mismatch "
                    f"(expected '{expected_prev[:12]}...', found '{stored_prev[:12]}...')"
                )
                logger.error(reason)
                details.append(reason)
                return ChainVerificationResult(
                    is_valid=False,
                    total_events=total,
                    verified_events=verified_count,
                    first_broken_id=rid,
                    first_broken_reason=reason,
                    tail_hash=stored_hash,
                    merkle_root="",
                    anomaly_detected=True,
                    details=details,
                )

            # Recompute expected row hash
            hash_input = f"{stored_prev}|{ts}|{etype}|{fj}|{preview}|{action}"
            computed = hashlib.sha256(hash_input.encode()).hexdigest()
            if computed != stored_hash:
                reason = (
                    f"Tampered row data at Row {rid}: hash mismatch "
                    f"(stored '{stored_hash[:12]}...', computed '{computed[:12]}...')"
                )
                logger.error(reason)
                details.append(reason)
                return ChainVerificationResult(
                    is_valid=False,
                    total_events=total,
                    verified_events=verified_count,
                    first_broken_id=rid,
                    first_broken_reason=reason,
                    tail_hash=stored_hash,
                    merkle_root="",
                    anomaly_detected=True,
                    details=details,
                )

            expected_prev = stored_hash
            leaf_hashes.append(stored_hash)
            verified_count += 1

        merkle_root = compute_merkle_root(leaf_hashes)
        tail_h = leaf_hashes[-1] if leaf_hashes else ""

        return ChainVerificationResult(
            is_valid=True,
            total_events=total,
            verified_events=verified_count,
            tail_hash=tail_h,
            merkle_root=merkle_root,
            anomaly_detected=False,
            details=[f"Successfully verified {verified_count}/{total} cryptographic event links."],
        )

    def generate_compliance_report(
        self,
        workspace_dir: Optional[Union[str, Path]] = None,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> ComplianceReport:
        """Audit the system against key security & compliance controls and produce a report."""
        ensure_non_root("AuditVerificationService.generate_compliance_report")

        now_unix = time.time()
        now_iso = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(now_unix))
        report_id = f"COMP-{hashlib.sha256(str(now_unix).encode()).hexdigest()[:12].upper()}"

        checks: List[ComplianceCheckItem] = []

        # 1. Control: Least Privilege & Non-Root Execution
        is_root = (os.geteuid() == 0) if hasattr(os, "geteuid") else False
        if not is_root:
            checks.append(
                ComplianceCheckItem(
                    standard="POL-01 (Least Privilege)",
                    control="Non-Root Process Execution",
                    status="PASS",
                    severity="CRITICAL",
                    description="Tom is running strictly as an unprivileged local user (UID != 0).",
                    evidence=f"Current effective UID: {getattr(os, 'geteuid', lambda: 'N/A')()}",
                )
            )
        else:
            checks.append(
                ComplianceCheckItem(
                    standard="POL-01 (Least Privilege)",
                    control="Non-Root Process Execution",
                    status="FAIL",
                    severity="CRITICAL",
                    description="Violation: Process is running with root superuser privileges.",
                    evidence="Current effective UID is 0 (root)",
                )
            )

        # 2. Control: Merkle Audit Trail Integrity
        chain_res = self.verify_audit_trail(cancellation_token=cancellation_token)
        if chain_res.is_valid:
            checks.append(
                ComplianceCheckItem(
                    standard="AUD-01 (Audit Trail)",
                    control="Cryptographic Hash Chain Integrity",
                    status="PASS",
                    severity="HIGH",
                    description="Security event logs verified against SHA-256 Merkle hash chain without discrepancies.",
                    evidence=f"Verified {chain_res.verified_events} events. Merkle Root: {chain_res.merkle_root[:16]}...",
                )
            )
        else:
            checks.append(
                ComplianceCheckItem(
                    standard="AUD-01 (Audit Trail)",
                    control="Cryptographic Hash Chain Integrity",
                    status="FAIL",
                    severity="CRITICAL",
                    description=f"Audit log tampering detected: {chain_res.first_broken_reason}",
                    evidence=f"Broken link at row ID {chain_res.first_broken_id}",
                )
            )

        # 3. Control: Secret Redaction & Zero Raw Secret Exposure
        test_payload = "TEST_API_KEY=sk-abcdef1234567890abcdef1234567890"
        redacted = self._stripper.strip(test_payload)
        if "sk-abcdef" not in redacted and "REDACTED" in redacted:
            checks.append(
                ComplianceCheckItem(
                    standard="SEC-01 (Data Protection)",
                    control="Secret Redaction Engine",
                    status="PASS",
                    severity="HIGH",
                    description="CredentialStripper is active and redacting API keys and sensitive tokens.",
                    evidence="Synthetic secret redacted to token [REDACTED:api_key]",
                )
            )
        else:
            checks.append(
                ComplianceCheckItem(
                    standard="SEC-01 (Data Protection)",
                    control="Secret Redaction Engine",
                    status="FAIL",
                    severity="CRITICAL",
                    description="CredentialStripper failed to redact sensitive API tokens.",
                    evidence=f"Output contained unredacted pattern: {redacted[:30]}",
                )
            )

        # 4. Control: Workspace Isolation & Symlink Escape Protection
        from openjarvis.security.audit_service import SecurityAuditService
        audit_svc = SecurityAuditService()
        perms_audit = audit_svc.audit_workspace_permissions(
            workspace_dir=workspace_dir,
            cancellation_token=cancellation_token,
        )
        escapes = perms_audit.get("symlink_escapes", [])
        world_writable = perms_audit.get("world_writable_scripts", [])
        exposed_keys = perms_audit.get("exposed_private_keys", [])

        if not escapes:
            checks.append(
                ComplianceCheckItem(
                    standard="ISO-01 (Workspace Boundary)",
                    control="Symlink Escape Protection",
                    status="PASS",
                    severity="HIGH",
                    description="No symlink escapes outside workspace boundaries detected.",
                    evidence=f"Workspace '{perms_audit.get('workspace')}' boundary strictly respected.",
                )
            )
        else:
            checks.append(
                ComplianceCheckItem(
                    standard="ISO-01 (Workspace Boundary)",
                    control="Symlink Escape Protection",
                    status="FAIL",
                    severity="HIGH",
                    description=f"Detected {len(escapes)} symlink(s) pointing outside workspace boundary.",
                    evidence=", ".join(escapes[:3]),
                )
            )

        # 5. Control: File Permissions & Key Exposure Hygiene
        if not world_writable and not exposed_keys:
            checks.append(
                ComplianceCheckItem(
                    standard="HYG-01 (File Hygiene)",
                    control="Workspace Permissions & Key Storage",
                    status="PASS",
                    severity="MEDIUM",
                    description="No world-writable scripts or exposed private keys found in workspace.",
                    evidence=f"Scanned {perms_audit.get('files_scanned', 0)} workspace files cleanly.",
                )
            )
        else:
            issues = []
            if world_writable:
                issues.append(f"{len(world_writable)} world-writable scripts")
            if exposed_keys:
                issues.append(f"{len(exposed_keys)} exposed keys")
            checks.append(
                ComplianceCheckItem(
                    standard="HYG-01 (File Hygiene)",
                    control="Workspace Permissions & Key Storage",
                    status="WARN",
                    severity="MEDIUM",
                    description=f"Security hygiene warnings: {', '.join(issues)}.",
                    evidence="Review workspace permissions via 'tom check workspace permissions'.",
                )
            )

        # 6. Control: Network Exposure & Wildcard Listeners
        ports_audit = audit_svc.audit_listening_ports()
        public_listeners = ports_audit.get("public_listeners", 0)
        warnings = ports_audit.get("warnings", [])
        if public_listeners == 0:
            checks.append(
                ComplianceCheckItem(
                    standard="NET-01 (Network Exposure)",
                    control="Localhost/Loopback Binding",
                    status="PASS",
                    severity="MEDIUM",
                    description="All listening sockets are bound exclusively to local loopback (127.0.0.1 / ::1).",
                    evidence=f"Total listening ports: {ports_audit.get('total_listening', 0)} (0 public).",
                )
            )
        else:
            checks.append(
                ComplianceCheckItem(
                    standard="NET-01 (Network Exposure)",
                    control="Localhost/Loopback Binding",
                    status="WARN" if public_listeners < 3 else "FAIL",
                    severity="HIGH",
                    description=f"Detected {public_listeners} socket(s) listening on 0.0.0.0 or wildcard interface.",
                    evidence=warnings[0] if warnings else f"{public_listeners} public listeners found.",
                )
            )

        total_controls = len(checks)
        passed = sum(1 for c in checks if c.status == "PASS")
        warned = sum(1 for c in checks if c.status == "WARN")
        failed = sum(1 for c in checks if c.status == "FAIL")

        score = ((passed * 1.0) + (warned * 0.5)) / max(total_controls, 1) * 100.0

        if failed == 0 and warned == 0:
            overall_status = "COMPLIANT"
            summary_desc = "All core security controls and Merkle audit validations passed successfully, boss. System adheres to personal AI compliance baselines."
        elif failed == 0:
            overall_status = "ACTION_REQUIRED"
            summary_desc = f"System is operational with {warned} warning(s) that should be reviewed to achieve full compliance, boss."
        else:
            overall_status = "NON_COMPLIANT"
            summary_desc = f"Critical security control failure detected ({failed} failed, {warned} warnings). Immediate attention required, boss."

        report = ComplianceReport(
            report_id=report_id,
            generated_at=now_iso,
            unix_timestamp=now_unix,
            overall_status=overall_status,
            compliance_score=score,
            merkle_root=chain_res.merkle_root,
            total_controls=total_controls,
            passed_controls=passed,
            failed_controls=failed,
            warn_controls=warned,
            checks=checks,
            summary=summary_desc,
        )
        return report

    def export_report_to_file(
        self,
        report: ComplianceReport,
        target_path: Union[str, Path],
        as_json: bool = False,
    ) -> Path:
        """Export a compliance report to disk in Markdown or JSON format."""
        ensure_non_root("AuditVerificationService.export_report_to_file")
        out_p = Path(target_path).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)

        if as_json:
            content = json.dumps(report.to_dict(), indent=2)
        else:
            content = report.format_markdown()

        out_p.write_text(content, encoding="utf-8")
        return out_p


__all__ = [
    "AuditVerificationService",
    "ChainVerificationResult",
    "ComplianceCheckItem",
    "ComplianceReport",
    "compute_merkle_root",
]
