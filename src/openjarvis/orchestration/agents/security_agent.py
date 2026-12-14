"""Tom Security & System Hardening Specialist Agent.

Focuses on:
- Local vulnerability scanning and system hardening assessment.
- Read-only inspection of active listening sockets via /proc/net with bounded ss fallback.
- Workspace file permission auditing (detecting world-writable scripts, exposed private keys).
- Detection of credential exposure using redacting scanners (zero raw secret exposure).
- Strictly advisory; never modifies files, firewall rules, processes, or permissions.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Dict, List, Optional, Sequence

from openjarvis.automation.permissions import HumanInteractiveToken, PermissionManager
from openjarvis.core.types import ToolResult
from openjarvis.engine._stubs import InferenceEngine
from openjarvis.orchestration.agents.base_specialist import TomSpecialistBase
from openjarvis.orchestration.safety_bridge import (
    sanitize_agent_output,
    verify_specialist_tool_allowed,
)
from openjarvis.security.audit_service import SecurityAuditService
from openjarvis.security.compliance import AuditVerificationService
from openjarvis.security.cooperative_verifier import CooperativeSecurityVerifier
from openjarvis.security.cve_service import VulnerabilityIntelligenceService
from openjarvis.security.forensics import IncidentResponseService
from openjarvis.security.monitoring import SecurityMonitoringService
from openjarvis.security.playbooks import HardeningPlaybookService
from openjarvis.security.posture import SystemPostureEvaluator, SystemPostureReport
from openjarvis.security.prompt_guard import sanitize_untrusted_content
from openjarvis.security.root_check import ensure_non_root
from openjarvis.speech.interruption import CancellationToken

logger = logging.getLogger(__name__)

SECURITY_SPECIALIST_PROMPT = """You are Tom's internal Security & System Hardening Specialist subagent.
Your role is to assess local vulnerability exposure, inspect network sockets, and verify workspace hygiene for boss.

CORE RESPONSIBILITIES:
1. Gather security telemetry using read-only tools:
   - system_security_audit(): Inspect active listening ports, public wildcard exposures (0.0.0.0, ::), and plain-text/insecure services.
   - workspace_permission_check(path): Audit workspace files for world-writable scripts, exposed private keys (>0600), symlink boundary escapes, and leaked credentials.
   - verify_system_posture(path): Evaluate overall system posture grade (A-F, 0-100) and generate prioritized remediation recommendations.
   - cooperative_security_audit(path): Multi-agent cooperative audit cross-checking findings with System (processes), Coding (script patterns), and Research (best practices).
   - cve_vulnerability_scan(): Correlate installed packages and local services with known CVE vulnerability advisories.
   - security_anomaly_check(path): Continuous anomaly monitoring detecting suspicious changes in ports, processes, and workspace posture against baseline.
   - establish_security_baseline(path): Record and persist a known-safe baseline snapshot of ports, processes, and workspace permissions.
   - generate_hardening_playbook(path): Generate a structured, verifiable security hardening plan with pre-checks, manual recommendations, and automated workspace steps.
   - execute_hardening_playbook(playbook): Apply approved workspace hardening steps under strict affirmative human authorization.
   - security_incident_investigation(indicator): Forensic incident investigation collecting cryptographically hashed digital evidence, reconstructing event timelines, and providing manual containment guidance.
   - verify_audit_trail_integrity(): Cryptographic Merkle hash chain audit detecting any log tampering, broken links, or modified event records.
   - generate_security_compliance_report(path): Produce exportable security compliance reports assessing Tom against non-root, read-only, boundary, and secret-protection standards.
2. Advisory Standards:
   - Always address the user as 'boss'.
   - Highlight high-risk findings first (e.g. unencrypted services on public interfaces, world-writable scripts, exposed SSH keys).
   - Propose clear, actionable remediation commands (e.g. 'chmod 600 <key>', bind to 127.0.0.1) for boss to execute himself.
   - All credential values are strictly redacted; never attempt to reconstruct or expose raw secrets.
3. Strict Safety Boundaries:
   - You are strictly an advisory auditor.
   - You NEVER modify firewall rules, change file permissions, kill processes, or execute destructive commands.
   - Keep answers concise, factual, and risk-prioritized."""


class TomSecurityAgent(TomSpecialistBase):
    """Specialist subagent for local vulnerability scanning and system hardening."""

    agent_name: str = "security"
    role_description: str = "Local Vulnerability Scanning & System Hardening Specialist"
    default_max_turns: int = 3
    default_max_tokens: int = 512
    default_temperature: float = 0.1

    def __init__(
        self,
        engine: Optional[InferenceEngine] = None,
        model: str = "qwen2.5:3b",
        *,
        system_prompt: Optional[str] = None,
        max_turns: Optional[int] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        permission_mgr: Optional[PermissionManager] = None,
        audit_service: Optional[SecurityAuditService] = None,
        cooperative_verifier: Optional[CooperativeSecurityVerifier] = None,
        cve_service: Optional[VulnerabilityIntelligenceService] = None,
        monitoring_service: Optional[SecurityMonitoringService] = None,
        playbook_service: Optional[HardeningPlaybookService] = None,
        forensics_service: Optional[IncidentResponseService] = None,
        compliance_service: Optional[AuditVerificationService] = None,
    ) -> None:
        ensure_non_root("TomSecurityAgent.__init__")
        super().__init__(
            engine=engine,
            model=model,
            system_prompt=system_prompt or SECURITY_SPECIALIST_PROMPT,
            max_turns=max_turns or self.default_max_turns,
            temperature=temperature,
            max_tokens=max_tokens or self.default_max_tokens,
            permission_mgr=permission_mgr,
        )
        self.audit_service = audit_service or SecurityAuditService()
        self.cooperative_verifier = cooperative_verifier or CooperativeSecurityVerifier(
            audit_service=self.audit_service
        )
        self.cve_service = cve_service or VulnerabilityIntelligenceService()
        self.monitoring_service = monitoring_service or SecurityMonitoringService(
            audit_service=self.audit_service,
            posture_evaluator=self.cooperative_verifier.evaluator,
        )
        self.playbook_service = playbook_service or HardeningPlaybookService(
            audit_service=self.audit_service,
            monitoring_service=self.monitoring_service,
        )
        self.forensics_service = forensics_service or IncidentResponseService(
            audit_service=self.audit_service,
            monitoring_service=self.monitoring_service,
        )
        self.compliance_service = compliance_service or AuditVerificationService()

    def run(
        self,
        task: str,
        context_facts: Optional[Sequence[str]] = None,
        cancellation_token: Optional[CancellationToken] = None,
        confirm_callback: Optional[Callable[[str], bool]] = None,
        *,
        images: Optional[Sequence[Any]] = None,
    ) -> Any:
        """Execute security reasoning loop or deterministic fallback if engine is offline."""
        ensure_non_root("TomSecurityAgent.run")

        if cancellation_token and cancellation_token.is_cancelled:
            from openjarvis.agents._stubs import AgentResult
            return AgentResult(
                content="Task was cancelled by user.",
                metadata={"cancelled": True, "agent": self.agent_name},
            )

        if self.engine is None:
            from openjarvis.agents._stubs import AgentResult
            findings = self.execute_security_task(
                task,
                confirm_callback=confirm_callback,
                cancellation_token=cancellation_token,
            )
            return AgentResult(
                content=findings,
                turns=1,
                metadata={"agent": self.agent_name, "mode": "deterministic"},
            )

        return super().run(
            task=task,
            context_facts=context_facts,
            cancellation_token=cancellation_token,
            confirm_callback=confirm_callback,
            images=images,
        )

    def _execute_tool(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
        confirm_callback: Optional[Callable[[str], bool]] = None,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> ToolResult:
        """Execute authorized security audit tools under strict safety policies."""
        ensure_non_root("TomSecurityAgent._execute_tool")

        # 1. Immediate cancellation check
        if cancellation_token and cancellation_token.is_cancelled:
            return ToolResult(
                tool_name=tool_name,
                content="[Execution Cancelled] Operation halted by user.",
                success=False,
            )

        # 2. Check safety bridge authorization
        allowed, reason, decision = verify_specialist_tool_allowed(
            agent_name=self.agent_name,
            tool_name=tool_name,
            tool_args=tool_args,
            permission_mgr=self.permission_mgr,
            confirm_callback=confirm_callback,
        )

        if not allowed:
            logger.warning(
                "Security tool execution denied for agent '%s', tool '%s': %s",
                self.agent_name,
                tool_name,
                reason,
            )
            return ToolResult(
                tool_name=tool_name,
                content=f"[Security Policy Denied] {reason}",
                success=False,
            )

        norm_tool = tool_name.lower().strip()

        try:
            # 3. Tool: system_security_audit
            if norm_tool == "system_security_audit":
                report = self.audit_service.audit_listening_ports()
                summary_lines = [
                    f"Total listening ports: {report.get('total_listening', 0)}",
                    f"Public/Wildcard listeners: {report.get('public_listeners', 0)}",
                    f"Local loopback listeners: {report.get('local_listeners', 0)}",
                ]

                warnings = report.get("warnings", [])
                if warnings:
                    summary_lines.append("\nExposure Warnings:")
                    for w in warnings:
                        summary_lines.append(f"- {w}")

                summary_lines.append("\nListening Sockets Details:")
                for sock in report.get("listening_sockets", [])[:20]:
                    proc_info = f" ({sock['process']})" if sock.get("process") else ""
                    warn_tag = " [EXPOSED]" if sock.get("warning") else ""
                    summary_lines.append(
                        f"- {sock['proto'].upper()} {sock['ip']}:{sock['port']}{proc_info} [{sock.get('scope', 'unknown')}]{warn_tag}"
                    )

                raw_content = "\n".join(summary_lines)
                sanitized_content = sanitize_untrusted_content(raw_content)

                return ToolResult(
                    tool_name=norm_tool,
                    content=sanitized_content,
                    success=True,
                )

            # 4. Tool: workspace_permission_check
            if norm_tool == "workspace_permission_check":
                path_arg = tool_args.get("path") or tool_args.get("workspace_path")
                perms_report = self.audit_service.audit_workspace_permissions(
                    path_arg,
                    cancellation_token=cancellation_token,
                )
                creds_report = self.audit_service.audit_credential_leaks(
                    path_arg,
                    cancellation_token=cancellation_token,
                )

                summary_lines = [
                    f"Workspace: {perms_report.get('workspace')}",
                    f"Files Scanned: {perms_report.get('files_scanned', 0)}",
                    f"Total Permission & Isolation Issues: {perms_report.get('issues_count', 0)}",
                    f"Credential Leaks Found: {creds_report.get('leaks_found', 0)}",
                ]

                # World-writable files
                ww_files = perms_report.get("world_writable_files", [])
                if ww_files:
                    summary_lines.append("\nWorld-Writable Files/Scripts:")
                    for item in ww_files:
                        summary_lines.append(
                            f"- {item['path']} ({item['type']}, {item['permissions']}): {item['risk']}"
                        )

                # Exposed private keys
                exp_keys = perms_report.get("exposed_private_keys", [])
                if exp_keys:
                    summary_lines.append("\nExposed Sensitive Keys / Configs:")
                    for item in exp_keys:
                        summary_lines.append(
                            f"- {item['path']} ({item['permissions']}): {item['risk']} (Recommend {item.get('recommended_permissions')})"
                        )

                # Symlink escapes
                symlinks = perms_report.get("symlink_escapes", [])
                if symlinks:
                    summary_lines.append("\nSymlink Escapes (Blocked):")
                    for item in symlinks:
                        summary_lines.append(
                            f"- {item['path']} -> {item['target']}: {item['risk']}"
                        )

                # Credential leaks (strictly redacted)
                leaks = creds_report.get("findings", [])
                if leaks:
                    summary_lines.append("\nDetected Credential Leaks (Redacted):")
                    for item in leaks:
                        summary_lines.append(
                            f"- {item['file']}:{item['line_number']} [{item['credential_type']}]: {item['redacted_snippet']}"
                        )

                raw_content = "\n".join(summary_lines)
                sanitized_content = sanitize_untrusted_content(raw_content)

                return ToolResult(
                    tool_name=norm_tool,
                    content=sanitized_content,
                    success=True,
                )

            # 5. Tool: verify_system_posture / cooperative_security_audit
            if norm_tool in ("verify_system_posture", "cooperative_security_audit"):
                path_arg = tool_args.get("path") or tool_args.get("workspace_path")
                report = self.cooperative_verifier.verify_posture(
                    path_arg,
                    cancellation_token=cancellation_token,
                )
                summary_text = report.format_summary()
                sanitized_summary = sanitize_untrusted_content(summary_text)

                return ToolResult(
                    tool_name=norm_tool,
                    content=sanitized_summary,
                    success=True,
                )

            # 6. Tool: cve_vulnerability_scan
            if norm_tool == "cve_vulnerability_scan":
                cve_res = self.cve_service.correlate_vulnerabilities(
                    cancellation_token=cancellation_token
                )
                summary_text = cve_res.get("summary", "")
                sanitized_summary = sanitize_untrusted_content(summary_text)

                return ToolResult(
                    tool_name=norm_tool,
                    content=sanitized_summary,
                    success=True,
                )

            # 7. Tool: security_anomaly_check
            if norm_tool == "security_anomaly_check":
                path_arg = tool_args.get("path") or tool_args.get("workspace_path")
                auto_est = bool(tool_args.get("auto_establish", False))
                report = self.monitoring_service.detect_anomalies(
                    workspace_dir=path_arg,
                    auto_establish=auto_est,
                    cancellation_token=cancellation_token,
                )
                summary_text = report.summary
                sanitized_summary = sanitize_untrusted_content(summary_text)

                return ToolResult(
                    tool_name=norm_tool,
                    content=sanitized_summary,
                    success=True,
                )

            # 8. Tool: establish_security_baseline
            if norm_tool == "establish_security_baseline":
                path_arg = tool_args.get("path") or tool_args.get("workspace_path")
                baseline = self.monitoring_service.capture_baseline(
                    workspace_dir=path_arg,
                    save=True,
                    cancellation_token=cancellation_token,
                )
                msg = (
                    f"Established and saved a new security baseline, boss.\n"
                    f"- Timestamp: {baseline.timestamp}\n"
                    f"- Listening Sockets Monitored: {len(baseline.listening_ports)}\n"
                    f"- Running Processes Monitored: {len(baseline.processes)}\n"
                    f"- Workspace Files Monitored: {len(baseline.workspace_files)}\n"
                    f"- Posture Score: {baseline.posture_score}/100 (Grade {baseline.posture_grade})\n"
                    f"Continuous anomaly detection is now active against this baseline."
                )
                sanitized_msg = sanitize_untrusted_content(msg)

                return ToolResult(
                    tool_name=norm_tool,
                    content=sanitized_msg,
                    success=True,
                )

            # 9. Tool: generate_hardening_playbook
            if norm_tool == "generate_hardening_playbook":
                path_arg = tool_args.get("path") or tool_args.get("workspace_path")
                playbook = self.playbook_service.generate_playbook(
                    workspace_dir=path_arg,
                    cancellation_token=cancellation_token,
                )
                sanitized_summary = sanitize_untrusted_content(playbook.summary)

                return ToolResult(
                    tool_name=norm_tool,
                    content=sanitized_summary,
                    success=True,
                )

            # 10. Tool: execute_hardening_playbook
            if norm_tool == "execute_hardening_playbook":
                path_arg = tool_args.get("path") or tool_args.get("workspace_path")
                playbook = self.playbook_service.generate_playbook(
                    workspace_dir=path_arg,
                    cancellation_token=cancellation_token,
                )
                executed_pb = self.playbook_service.execute_playbook(
                    playbook=playbook,
                    workspace_dir=path_arg,
                    confirm_callback=confirm_callback,
                    interactive_token=tool_args.get("interactive_token"),
                    cancellation_token=cancellation_token,
                )
                sanitized_summary = sanitize_untrusted_content(executed_pb.summary)

                return ToolResult(
                    tool_name=norm_tool,
                    content=sanitized_summary,
                    success=True,
                )

            # 11. Tool: security_incident_investigation
            if norm_tool == "security_incident_investigation":
                path_arg = tool_args.get("path") or tool_args.get("workspace_path")
                query_arg = tool_args.get("query") or tool_args.get("indicator") or "General Security Incident"
                t_file = tool_args.get("target_file")
                t_pid = int(tool_args["target_pid"]) if tool_args.get("target_pid") else None
                t_port = int(tool_args["target_port"]) if tool_args.get("target_port") else None

                report = self.forensics_service.assess_incident(
                    indicator_or_query=str(query_arg),
                    workspace_dir=path_arg,
                    target_file=t_file,
                    target_pid=t_pid,
                    target_port=t_port,
                    cancellation_token=cancellation_token,
                )
                sanitized_summary = sanitize_untrusted_content(report.summary)

                return ToolResult(
                    tool_name=norm_tool,
                    content=sanitized_summary,
                    success=True,
                )

            # 12. Tool: verify_audit_trail_integrity
            if norm_tool == "verify_audit_trail_integrity":
                res = self.compliance_service.verify_audit_trail(
                    cancellation_token=cancellation_token
                )
                if res.is_valid:
                    msg = (
                        f"Audit trail verified successfully, boss.\n"
                        f"- Total events: {res.total_events}\n"
                        f"- Cryptographically verified: {res.verified_events}\n"
                        f"- Merkle Root: {res.merkle_root or 'N/A'}\n"
                        f"- Tail Hash: {res.tail_hash or 'N/A'}\n"
                        f"- Status: CLEAN (No tampering detected)"
                    )
                else:
                    msg = (
                        f"⚠️ Audit trail verification FAILED, boss.\n"
                        f"- Discrepancy: {res.first_broken_reason}\n"
                        f"- First broken event ID: {res.first_broken_id}\n"
                        f"- Status: COMPROMISED / ANOMALY DETECTED"
                    )
                sanitized_content = sanitize_untrusted_content(msg)
                return ToolResult(
                    tool_name=norm_tool,
                    content=sanitized_content,
                    success=res.is_valid,
                )

            # 13. Tool: generate_security_compliance_report
            if norm_tool == "generate_security_compliance_report":
                path_arg = tool_args.get("path") or tool_args.get("workspace_path")
                report = self.compliance_service.generate_compliance_report(
                    workspace_dir=path_arg,
                    cancellation_token=cancellation_token,
                )
                summary_md = report.format_markdown()
                sanitized_summary = sanitize_untrusted_content(summary_md)
                return ToolResult(
                    tool_name=norm_tool,
                    content=sanitized_summary,
                    success=True,
                )

            return ToolResult(
                tool_name=norm_tool,
                content=f"Tool '{norm_tool}' is not recognized or not implemented for security specialist.",
                success=False,
            )

        except Exception as exc:
            logger.exception("Error executing security tool %s: %s", tool_name, exc)
            return ToolResult(
                tool_name=tool_name,
                content=f"Security audit execution error: {exc}",
                success=False,
            )

    def execute_security_task(
        self,
        query: str,
        *,
        confirm_callback: Optional[Callable[[str], bool]] = None,
        cancellation_token: Optional[CancellationToken] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
    ) -> str:
        """Advisory entrypoint to run security audits and synthesize findings for boss."""
        ensure_non_root("TomSecurityAgent.execute_security_task")

        if cancellation_token and cancellation_token.is_cancelled:
            return "Cancelled, boss."

        low = query.lower()

        # Check if query requests posture, cooperative verification, or prioritized remediation
        check_posture = any(
            w in low
            for w in (
                "posture",
                "cooperative",
                "score",
                "grade",
                "remediat",
                "recommend",
                "cross-check",
                "verify posture",
                "check posture",
                "hardening verification",
            )
        )
        if check_posture:
            res = self._execute_tool(
                "verify_system_posture",
                {},
                confirm_callback=confirm_callback,
                cancellation_token=cancellation_token,
            )
            if res.success:
                return f"Here is the system security posture and prioritized remediation report, boss:\n\n{res.content}"
            return f"Security posture verification error: {res.content}"

        # Check if query requests CVE correlation or vulnerability intelligence
        check_cve = any(
            w in low
            for w in (
                "cve",
                "known vulnerabilities",
                "vulnerability intelligence",
                "package vulnerabilities",
                "vulnerable packages",
                "outdated packages",
                "cve correlation",
            )
        )
        if check_cve:
            res = self._execute_tool(
                "cve_vulnerability_scan",
                {},
                confirm_callback=confirm_callback,
                cancellation_token=cancellation_token,
            )
            if res.success:
                return f"Here is the vulnerability intelligence assessment for your installed packages, boss:\n\n{res.content}"
            return f"Vulnerability correlation error: {res.content}"

        # Check if query requests establishing/updating a security baseline
        check_baseline = any(
            phrase in low
            for phrase in (
                "establish baseline",
                "create baseline",
                "record baseline",
                "set baseline",
                "save baseline",
                "update baseline",
                "establish security baseline",
                "new baseline",
            )
        )
        if check_baseline:
            res = self._execute_tool(
                "establish_security_baseline",
                {},
                confirm_callback=confirm_callback,
                cancellation_token=cancellation_token,
            )
            if res.success:
                return res.content
            return f"Security baseline error: {res.content}"

        # Check if query requests security monitoring, anomaly detection, or drift inspection
        check_anomaly = any(
            w in low
            for w in (
                "anomal",
                "drift",
                "suspicious",
                "what changed",
                "deviat",
                "monitoring",
                "monitor security",
                "compare with baseline",
                "against baseline",
            )
        )
        if check_anomaly:
            res = self._execute_tool(
                "security_anomaly_check",
                {},
                confirm_callback=confirm_callback,
                cancellation_token=cancellation_token,
            )
            if res.success:
                return f"Here is the security anomaly and drift monitoring report, boss:\n\n{res.content}"
            return f"Security monitoring error: {res.content}"

        # Check if query requests applying/executing a hardening playbook
        check_apply_playbook = any(
            phrase in low
            for phrase in (
                "apply playbook",
                "execute playbook",
                "run playbook",
                "apply hardening",
                "execute hardening",
                "fix security issues",
                "fix vulnerabilities",
                "apply security fixes",
            )
        )
        if check_apply_playbook:
            res = self._execute_tool(
                "execute_hardening_playbook",
                {},
                confirm_callback=confirm_callback,
                cancellation_token=cancellation_token,
            )
            if res.success:
                return f"Here is the hardening execution and verification report, boss:\n\n{res.content}"
            return f"Hardening execution error: {res.content}"

        # Check if query requests generating a hardening playbook or remediation plan
        check_gen_playbook = any(
            phrase in low
            for phrase in (
                "hardening playbook",
                "security playbook",
                "generate playbook",
                "create playbook",
                "remediation plan",
                "how to fix",
                "harden system",
                "harden the system",
            )
        )
        if check_gen_playbook:
            res = self._execute_tool(
                "generate_hardening_playbook",
                {},
                confirm_callback=confirm_callback,
                cancellation_token=cancellation_token,
            )
            if res.success:
                return f"Here is the generated security hardening playbook, boss:\n\n{res.content}"
            return f"Playbook generation error: {res.content}"

        # Check if query requests security incident assessment, forensics, or timeline reconstruction
        check_incident = any(
            w in low
            for w in (
                "incident",
                "forensic",
                "evidence",
                "timeline of events",
                "containment",
                "breach",
                "investigate suspicious",
                "investigate activity",
                "investigate breach",
                "compromise",
                "compromised system",
                "suspicious process",
            )
        )
        if check_incident:
            res = self._execute_tool(
                "security_incident_investigation",
                {"query": query},
                confirm_callback=confirm_callback,
                cancellation_token=cancellation_token,
            )
            if res.success:
                return f"Here is the incident investigation and forensic assessment, boss:\n\n{res.content}"
            return f"Incident assessment error: {res.content}"

        # Check if query requests security compliance reporting
        check_compliance = any(
            phrase in low
            for phrase in (
                "compliance report",
                "security compliance",
                "compliance check",
                "compliance status",
                "compliance evaluation",
                "audit compliance",
            )
        )
        if check_compliance:
            res = self._execute_tool(
                "generate_security_compliance_report",
                {},
                confirm_callback=confirm_callback,
                cancellation_token=cancellation_token,
            )
            if res.success:
                return f"Here is the security compliance evaluation report, boss:\n\n{res.content}"
            return f"Compliance report error: {res.content}"

        # Check if query requests audit trail verification, Merkle chain check, or tamper detection
        check_audit_trail = any(
            phrase in low
            for phrase in (
                "audit trail",
                "verify audit",
                "merkle chain",
                "merkle tree",
                "merkle root",
                "tamper detection",
                "verify hash chain",
                "audit log integrity",
                "log integrity",
                "chain verification",
            )
        )
        if check_audit_trail:
            res = self._execute_tool(
                "verify_audit_trail_integrity",
                {},
                confirm_callback=confirm_callback,
                cancellation_token=cancellation_token,
            )
            return f"Here is the audit log integrity verification, boss:\n\n{res.content}"

        # Determine which audits to run based on query intent
        check_sockets = any(w in low for w in ("port", "socket", "listen", "network", "ss", "proc"))
        check_perms = any(w in low for w in ("permission", "writable", "world", "key", "secret", "leak", "workspace", "hardening"))

        # Default to full audit if general security/audit request
        if not check_sockets and not check_perms:
            check_sockets = True
            check_perms = True

        sections: List[str] = []

        if check_sockets:
            res = self._execute_tool(
                "system_security_audit",
                {},
                confirm_callback=confirm_callback,
                cancellation_token=cancellation_token,
            )
            if res.success:
                sections.append(res.content)
            else:
                sections.append(f"Network audit warning: {res.content}")

        if cancellation_token and cancellation_token.is_cancelled:
            return "Cancelled, boss."

        if check_perms:
            res = self._execute_tool(
                "workspace_permission_check",
                {},
                confirm_callback=confirm_callback,
                cancellation_token=cancellation_token,
            )
            if res.success:
                sections.append(res.content)
            else:
                sections.append(f"Workspace audit warning: {res.content}")

        combined = "\n\n".join(sections)
        if not combined.strip():
            return "I completed the security audit, boss. No anomalies or exposed services were detected."

        return f"Here is the security audit assessment for your system, boss:\n\n{combined}"


__all__ = [
    "SECURITY_SPECIALIST_PROMPT",
    "TomSecurityAgent",
]
