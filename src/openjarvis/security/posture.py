"""System security posture evaluation and prioritized remediation recommendations.

Evaluates security telemetry without modifying any system state.
Provides:
- Security Posture Score (0-100) and Grade (A, B, C, D, F).
- Structured, prioritized remediation recommendations (Critical, High, Medium, Low).
- Clear manual remediation commands and verification steps for boss.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from openjarvis.security.root_check import ensure_non_root
from openjarvis.security.types import ThreatLevel

logger = logging.getLogger(__name__)


class PostureStatus(str, Enum):
    """Overall posture health classification."""

    SECURE = "SECURE"
    ADEQUATE = "ADEQUATE"
    ATTENTION_NEEDED = "ATTENTION_NEEDED"
    AT_RISK = "AT_RISK"


@dataclass(slots=True)
class RemediationRecommendation:
    """Actionable, prioritized remediation recommendation for a security finding."""

    id: str
    title: str
    category: str
    severity: ThreatLevel
    detail: str
    impact: str
    action_cmd: Optional[str]
    verification: str
    corroborated_by: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "category": self.category,
            "severity": self.severity.value if isinstance(self.severity, ThreatLevel) else str(self.severity),
            "detail": self.detail,
            "impact": self.impact,
            "action_cmd": self.action_cmd,
            "verification": self.verification,
            "corroborated_by": self.corroborated_by,
        }


@dataclass(slots=True)
class SystemPostureReport:
    """Consolidated read-only system security posture assessment."""

    score: int
    grade: str
    status: PostureStatus
    total_checks: int
    checks_passed: int
    critical_count: int
    high_count: int
    medium_count: int
    low_count: int
    recommendations: List[RemediationRecommendation] = field(default_factory=list)
    specialist_corroborations: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": self.score,
            "grade": self.grade,
            "status": self.status.value,
            "total_checks": self.total_checks,
            "checks_passed": self.checks_passed,
            "critical_count": self.critical_count,
            "high_count": self.high_count,
            "medium_count": self.medium_count,
            "low_count": self.low_count,
            "recommendations": [r.to_dict() for r in self.recommendations],
            "specialist_corroborations": self.specialist_corroborations,
        }

    def format_summary(self) -> str:
        """Render a concise markdown summary addressing the user as boss."""
        lines = [
            f"### System Security Posture: Grade {self.grade} ({self.score}/100 - {self.status.value})",
            f"**Checks Passed:** {self.checks_passed}/{self.total_checks}",
            f"**Issues Detected:** {self.critical_count} Critical, {self.high_count} High, {self.medium_count} Medium, {self.low_count} Low",
            "",
        ]

        if not self.recommendations:
            lines.append("All security posture checks passed, boss. No vulnerabilities or exposed services found.")
            return "\n".join(lines)

        lines.append("### Prioritized Remediation Recommendations:")
        for rec in self.recommendations:
            sev_tag = rec.severity.value.upper()
            lines.append(f"#### [{sev_tag}] {rec.id}: {rec.title}")
            lines.append(f"- **Category:** {rec.category}")
            lines.append(f"- **Detail:** {rec.detail}")
            lines.append(f"- **Impact:** {rec.impact}")
            if rec.corroborated_by:
                lines.append(f"- **Corroborated By:** {', '.join(rec.corroborated_by)} specialist(s)")
            if rec.action_cmd:
                lines.append(f"- **Recommended Manual Action:** `{rec.action_cmd}`")
            lines.append(f"- **Verification Check:** {rec.verification}")
            lines.append("")

        lines.append(
            "> [!NOTE] Tom operates strictly in read-only advisory mode. "
            "Please review and run the suggested commands manually if you wish to apply them, boss."
        )
        return "\n".join(lines)


class SystemPostureEvaluator:
    """Evaluates security telemetry and calculates posture scores and recommendations."""

    def __init__(self) -> None:
        ensure_non_root("SystemPostureEvaluator")

    def evaluate(
        self,
        audit_report: Dict[str, Any],
        specialist_corroborations: Optional[Dict[str, Any]] = None,
    ) -> SystemPostureReport:
        """Compute posture score and prioritized recommendations from audit telemetry.

        Never alters system configuration or file permissions.
        """
        ensure_non_root("SystemPostureEvaluator.evaluate")

        corroborations = specialist_corroborations or {}
        recommendations: List[RemediationRecommendation] = []
        rec_counter = 1

        total_checks = 4  # Network sockets, workspace perms, keys/env, credential leaks
        checks_passed = 0

        # -------------------------------------------------------------
        # 1. Network Sockets Evaluation
        # -------------------------------------------------------------
        ports_audit = audit_report.get("ports_audit") or audit_report
        listening_sockets = ports_audit.get("listening_sockets", [])
        warnings = ports_audit.get("warnings", [])

        network_clean = True
        for sock in listening_sockets:
            scope = sock.get("scope")
            port = sock.get("port")
            ip = sock.get("ip")
            proc = sock.get("process")
            warning = sock.get("warning")

            if scope == "wildcard":
                network_clean = False
                # Correlate with system specialist findings if available
                corrob = ["security"]
                if proc:
                    corrob.append("system")

                is_critical = port in (21, 23, 80, 8080, 5000, 11434)
                sev = ThreatLevel.CRITICAL if is_critical else ThreatLevel.HIGH

                rec_id = f"REC-NET-{rec_counter:02d}"
                rec_counter += 1
                recommendations.append(
                    RemediationRecommendation(
                        id=rec_id,
                        title=f"Service listening on public wildcard interface ({ip}:{port})",
                        category="network_exposure",
                        severity=sev,
                        detail=(
                            f"Port {port} ({proc or 'unknown process'}) is bound to {ip}, "
                            f"making it accessible from the local network and external interfaces."
                        ),
                        impact="Potential unauthorized remote access or unencrypted communication intercept.",
                        action_cmd=f"Reconfigure {proc or 'service'} to bind to loopback address 127.0.0.1",
                        verification=f"Check /proc/net/tcp or run 'ss -tlpn' to verify port {port} is no longer bound to {ip}",
                        corroborated_by=corrob,
                    )
                )

        if network_clean:
            checks_passed += 1

        # -------------------------------------------------------------
        # 2. Workspace File Permissions Evaluation
        # -------------------------------------------------------------
        perms_audit = audit_report.get("permissions_audit") or audit_report
        world_writable = perms_audit.get("world_writable_files", [])
        exposed_keys = perms_audit.get("exposed_private_keys", [])
        symlink_escapes = perms_audit.get("symlink_escapes", [])

        # World-writable files
        if not world_writable:
            checks_passed += 1
        else:
            for item in world_writable:
                is_script = item.get("type") in ("script", "directory")
                sev = ThreatLevel.CRITICAL if is_script else ThreatLevel.MEDIUM
                corrob = ["security"]
                if is_script:
                    corrob.append("coding")

                rec_id = f"REC-PERM-{rec_counter:02d}"
                rec_counter += 1
                recommendations.append(
                    RemediationRecommendation(
                        id=rec_id,
                        title=f"World-writable {item.get('type')}: {item.get('path')}",
                        category="workspace_hygiene",
                        severity=sev,
                        detail=(
                            f"File/directory '{item.get('path')}' has permissions {item.get('permissions')} "
                            f"(other-writable bit set)."
                        ),
                        impact="Any local user or untrusted process can overwrite or hijack this file.",
                        action_cmd=f"chmod 755 {item.get('path')}" if is_script else f"chmod 644 {item.get('path')}",
                        verification=f"Verify permissions with 'stat -c %a {item.get('path')}' are 755 or 644",
                        corroborated_by=corrob,
                    )
                )

        # Exposed private keys & loose credentials
        keys_clean = True
        if exposed_keys:
            keys_clean = False
            for item in exposed_keys:
                rec_id = f"REC-KEY-{rec_counter:02d}"
                rec_counter += 1
                recommendations.append(
                    RemediationRecommendation(
                        id=rec_id,
                        title=f"Sensitive file with loose permissions: {item.get('path')}",
                        category="workspace_hygiene",
                        severity=ThreatLevel.HIGH,
                        detail=(
                            f"Sensitive file '{item.get('path')}' has permissions {item.get('permissions')}. "
                            f"Recommended permissions are {item.get('recommended_permissions', '0600')}."
                        ),
                        impact="Group members or local accounts may read secret keys or configuration parameters.",
                        action_cmd=f"chmod 600 {item.get('path')}",
                        verification=f"Verify permissions with 'stat -c %a {item.get('path')}' is 600",
                        corroborated_by=["security"],
                    )
                )

        # Symlink escapes
        if symlink_escapes:
            keys_clean = False
            for item in symlink_escapes:
                rec_id = f"REC-LINK-{rec_counter:02d}"
                rec_counter += 1
                recommendations.append(
                    RemediationRecommendation(
                        id=rec_id,
                        title=f"Symlink escapes workspace boundary: {item.get('path')}",
                        category="sandbox_containment",
                        severity=ThreatLevel.MEDIUM,
                        detail=f"Symlink points to external path: {item.get('target')}.",
                        impact="Potential path traversal or directory escape vulnerability.",
                        action_cmd=f"rm {item.get('path')} && cp {item.get('target')} {item.get('path')}",
                        verification=f"Confirm '{item.get('path')}' points strictly within workspace root",
                        corroborated_by=["security", "coding"],
                    )
                )

        if keys_clean:
            checks_passed += 1

        # -------------------------------------------------------------
        # 3. Credential Leaks Evaluation
        # -------------------------------------------------------------
        creds_audit = audit_report.get("credentials_audit") or audit_report
        leaks = creds_audit.get("findings", [])

        if not leaks:
            checks_passed += 1
        else:
            for item in leaks:
                rec_id = f"REC-CRED-{rec_counter:02d}"
                rec_counter += 1
                recommendations.append(
                    RemediationRecommendation(
                        id=rec_id,
                        title=f"Hardcoded credential ({item.get('credential_type')}) in {item.get('file')}",
                        category="credential_leak",
                        severity=ThreatLevel.HIGH,
                        detail=(
                            f"File '{item.get('file')}' at line {item.get('line_number')} contains an exposed "
                            f"{item.get('credential_type')} secret."
                        ),
                        impact="Exposed API credentials may allow unauthorized third-party service abuse.",
                        action_cmd=f"Rotate secret and move {item.get('credential_type')} to environment variable",
                        verification=f"Verify no raw secret tokens remain in {item.get('file')}",
                        corroborated_by=["security", "coding", "research"],
                    )
                )

        # -------------------------------------------------------------
        # 4. Vulnerability Intelligence (CVE) Evaluation
        # -------------------------------------------------------------
        cve_audit = audit_report.get("cve_audit")
        if cve_audit is not None:
            total_checks += 1
            cve_findings = cve_audit.get("cve_findings", [])
            if not cve_findings:
                checks_passed += 1
            else:
                for cve in cve_findings:
                    sev_val = cve.get("severity")
                    if isinstance(sev_val, str):
                        try:
                            sev = ThreatLevel(sev_val.lower())
                        except ValueError:
                            sev = ThreatLevel.MEDIUM
                    else:
                        sev = sev_val or ThreatLevel.MEDIUM

                    rec_id = f"REC-CVE-{rec_counter:02d}"
                    rec_counter += 1
                    recommendations.append(
                        RemediationRecommendation(
                            id=rec_id,
                            title=f"Known vulnerability {cve.get('cve_id')} in {cve.get('package')} ({cve.get('installed_version')})",
                            category="vulnerability_intelligence",
                            severity=sev,
                            detail=cve.get("summary", ""),
                            impact=f"CVSS score {cve.get('cvss_score', 'N/A')}. Known vulnerability in {cve.get('package')}.",
                            action_cmd=cve.get("remediation") or f"Upgrade {cve.get('package')} to >={cve.get('fixed_version')}",
                            verification=f"Confirm installed version of {cve.get('package')} >= {cve.get('fixed_version')}",
                            corroborated_by=["security", "research"],
                        )
                    )

        # -------------------------------------------------------------
        # 5. Score & Grade Calculation
        # -------------------------------------------------------------
        # Sorting order for severities
        severity_order = {
            ThreatLevel.CRITICAL: 0,
            ThreatLevel.HIGH: 1,
            ThreatLevel.MEDIUM: 2,
            ThreatLevel.LOW: 3,
        }
        recommendations.sort(key=lambda r: severity_order.get(r.severity, 4))

        critical_count = sum(1 for r in recommendations if r.severity == ThreatLevel.CRITICAL)
        high_count = sum(1 for r in recommendations if r.severity == ThreatLevel.HIGH)
        medium_count = sum(1 for r in recommendations if r.severity == ThreatLevel.MEDIUM)
        low_count = sum(1 for r in recommendations if r.severity == ThreatLevel.LOW)

        score = 100
        score -= critical_count * 25
        score -= high_count * 15
        score -= medium_count * 8
        score -= low_count * 3
        score = max(0, min(100, score))

        if score >= 90:
            grade = "A"
            status = PostureStatus.SECURE
        elif score >= 75:
            grade = "B"
            status = PostureStatus.ADEQUATE
        elif score >= 60:
            grade = "C"
            status = PostureStatus.ATTENTION_NEEDED
        else:
            grade = "D" if score >= 40 else "F"
            status = PostureStatus.AT_RISK

        return SystemPostureReport(
            score=score,
            grade=grade,
            status=status,
            total_checks=total_checks,
            checks_passed=checks_passed,
            critical_count=critical_count,
            high_count=high_count,
            medium_count=medium_count,
            low_count=low_count,
            recommendations=recommendations,
            specialist_corroborations=corroborations,
        )


__all__ = [
    "PostureStatus",
    "RemediationRecommendation",
    "SystemPostureEvaluator",
    "SystemPostureReport",
]
