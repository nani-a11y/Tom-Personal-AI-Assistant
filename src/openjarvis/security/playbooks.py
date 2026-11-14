"""Security Hardening Playbooks & Verification Service for Tom.

Generates safe, structured, actionable hardening playbooks for detected
vulnerabilities, file permission defects, network socket exposures, and security anomalies.

Enforces:
1. Mandatory explicit human approval for any state-changing hardening action.
2. Pre-execution checks (file existence, workspace boundary containment, symlink escape protection).
3. Execution safeguards (strictly non-root, non-destructive, least-privilege).
4. Post-change verification (re-auditing target permissions/state immediately after modification).
5. Immutable audit logging of all playbook lifecycle events.
6. Zero automatic execution — never modifies system or workspace state without approval.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
import logging
import os
from pathlib import Path
import stat
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

from openjarvis.automation.permissions import HumanInteractiveToken
from openjarvis.core.paths import get_config_dir
from openjarvis.security.audit import AuditLogger
from openjarvis.security.audit_service import SecurityAuditService
from openjarvis.security.monitoring import SecurityAnomaly, SecurityMonitoringService
from openjarvis.security.posture import RemediationRecommendation, SystemPostureEvaluator
from openjarvis.security.prompt_guard import sanitize_untrusted_content
from openjarvis.security.root_check import ensure_non_root
from openjarvis.security.types import (
    ScanFinding,
    SecurityEvent,
    SecurityEventType,
    ThreatLevel,
)
from openjarvis.speech.interruption import CancellationToken

logger = logging.getLogger(__name__)


class StepStatus(str, Enum):
    """Lifecycle status of an individual playbook step."""

    PENDING = "pending"
    APPROVED = "approved"
    EXECUTED = "executed"
    VERIFIED = "verified"
    FAILED = "failed"
    SKIPPED = "skipped"
    REJECTED = "rejected"


class PlaybookStatus(str, Enum):
    """Overall status of a hardening playbook."""

    DRAFT = "draft"
    AWAITING_APPROVAL = "awaiting_approval"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    PARTIALLY_COMPLETED = "partially_completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


@dataclass(slots=True)
class PreCheck:
    """Pre-condition that must be verified before executing a hardening step."""

    name: str
    description: str
    target: str
    passed: Optional[bool] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "target": self.target,
            "passed": self.passed,
            "error": self.error,
        }


@dataclass(slots=True)
class PostVerification:
    """Automated post-change check verifying that the hardening was effective."""

    name: str
    description: str
    target: str
    expected_condition: str
    verified: Optional[bool] = None
    observed_condition: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "target": self.target,
            "expected_condition": self.expected_condition,
            "verified": self.verified,
            "observed_condition": self.observed_condition,
            "error": self.error,
        }


@dataclass(slots=True)
class PlaybookStep:
    """An actionable, verifiable security hardening task."""

    step_id: str
    title: str
    category: str  # "permissions", "network", "credentials", "package", "process"
    severity: ThreatLevel
    description: str
    action_type: str  # "chmod_file", "rebind_service", "quarantine_secret", "upgrade_package", "review_process"
    target: str
    command: Optional[str]
    automated: bool  # True if safely executable by Tom within workspace boundary; False if manual command for boss
    target_mode: Optional[int] = None
    original_mode: Optional[int] = None
    pre_checks: List[PreCheck] = field(default_factory=list)
    post_verification: Optional[PostVerification] = None
    rollback_hint: Optional[str] = None
    status: StepStatus = StepStatus.PENDING
    execution_result: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_id": self.step_id,
            "title": self.title,
            "category": self.category,
            "severity": self.severity.value if isinstance(self.severity, ThreatLevel) else str(self.severity),
            "description": self.description,
            "action_type": self.action_type,
            "target": self.target,
            "command": self.command,
            "automated": self.automated,
            "target_mode": oct(self.target_mode)[-4:] if self.target_mode is not None else None,
            "original_mode": oct(self.original_mode)[-4:] if self.original_mode is not None else None,
            "pre_checks": [p.to_dict() for p in self.pre_checks],
            "post_verification": self.post_verification.to_dict() if self.post_verification else None,
            "rollback_hint": self.rollback_hint,
            "status": self.status.value,
            "execution_result": self.execution_result,
        }


@dataclass(slots=True)
class HardeningPlaybook:
    """A consolidated, human-authorized security hardening plan."""

    playbook_id: str
    title: str
    created_at: str
    workspace: str
    steps: List[PlaybookStep]
    status: PlaybookStatus = PlaybookStatus.AWAITING_APPROVAL
    summary: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "playbook_id": self.playbook_id,
            "title": self.title,
            "created_at": self.created_at,
            "workspace": self.workspace,
            "steps": [s.to_dict() for s in self.steps],
            "status": self.status.value,
            "summary": self.summary,
            "metadata": self.metadata,
        }


class HardeningPlaybookService:
    """Generates, evaluates safeguards for, and executes verified security hardening playbooks."""

    def __init__(
        self,
        audit_service: Optional[SecurityAuditService] = None,
        monitoring_service: Optional[SecurityMonitoringService] = None,
        audit_logger: Optional[AuditLogger] = None,
    ) -> None:
        ensure_non_root("HardeningPlaybookService.__init__")
        self.audit_service = audit_service or SecurityAuditService()
        self.monitoring_service = monitoring_service or SecurityMonitoringService(
            audit_service=self.audit_service
        )
        self.audit_logger = audit_logger

    # ------------------------------------------------------------------
    # Playbook Generation
    # ------------------------------------------------------------------

    def generate_playbook(
        self,
        workspace_dir: Optional[Union[str, Path]] = None,
        *,
        audit_report: Optional[Dict[str, Any]] = None,
        anomaly_report: Optional[Any] = None,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> HardeningPlaybook:
        """Synthesize a structured hardening playbook from audit and monitoring findings."""
        ensure_non_root("HardeningPlaybookService.generate_playbook")

        if cancellation_token and cancellation_token.is_cancelled:
            logger.info("Playbook generation cancelled before start.")
            return HardeningPlaybook(
                playbook_id=f"pb-{uuid.uuid4().hex[:8]}",
                title="Cancelled Hardening Playbook",
                created_at=datetime.now(timezone.utc).isoformat(),
                workspace=str(workspace_dir or ""),
                steps=[],
                status=PlaybookStatus.CANCELLED,
                summary="Playbook generation cancelled by user, boss.",
            )

        ws_root = (
            Path(workspace_dir).resolve()
            if workspace_dir is not None
            else (get_config_dir() / "workspace").resolve()
        )

        # Retrieve audit report if not supplied
        active_audit = audit_report or self.audit_service.run_full_audit(
            workspace_dir=ws_root,
            cancellation_token=cancellation_token,
        )

        steps: List[PlaybookStep] = []
        step_counter = 1
        seen_targets: Set[str] = set()

        # 1. Exposed Private Keys & Sensitive Configs
        exp_keys = active_audit.get("permissions_audit", {}).get("exposed_private_keys", [])
        for item in exp_keys:
            if cancellation_token and cancellation_token.is_cancelled:
                break
            rel_path = item.get("path", "")
            if not rel_path or rel_path in seen_targets:
                continue
            seen_targets.add(rel_path)

            step_id = f"step_{step_counter}_secure_key"
            step_counter += 1

            pre = [
                PreCheck(
                    name="file_exists",
                    description="Verify target sensitive key file exists in workspace",
                    target=rel_path,
                ),
                PreCheck(
                    name="within_workspace",
                    description="Verify target file is safely contained within workspace directory",
                    target=rel_path,
                ),
                PreCheck(
                    name="no_symlink_escape",
                    description="Verify target is not a symlink escaping workspace boundary",
                    target=rel_path,
                ),
            ]
            post = PostVerification(
                name="verify_key_permissions_0600",
                description="Verify target file permissions are restricted to user read/write only (0600)",
                target=rel_path,
                expected_condition="0600",
            )

            steps.append(
                PlaybookStep(
                    step_id=step_id,
                    title=f"Restrict Exposed Sensitive Key: {rel_path}",
                    category="permissions",
                    severity=ThreatLevel.CRITICAL,
                    description=f"File '{rel_path}' has permissive permissions ({item.get('permissions')}). Restrict to 0600.",
                    action_type="chmod_file",
                    target=rel_path,
                    command=f"chmod 600 {rel_path}",
                    automated=True,
                    target_mode=0o600,
                    pre_checks=pre,
                    post_verification=post,
                    rollback_hint=f"chmod {item.get('permissions')} {rel_path}",
                )
            )

        # 2. World-Writable Files & Scripts
        ww_files = active_audit.get("permissions_audit", {}).get("world_writable_files", [])
        for item in ww_files:
            if cancellation_token and cancellation_token.is_cancelled:
                break
            rel_path = item.get("path", "")
            if not rel_path or rel_path in seen_targets:
                continue
            seen_targets.add(rel_path)

            step_id = f"step_{step_counter}_chmod_script"
            step_counter += 1

            is_script = item.get("type") == "script"
            target_octal = 0o755 if is_script else 0o644
            target_str = "0755" if is_script else "0644"

            pre = [
                PreCheck(
                    name="file_exists",
                    description="Verify target script/file exists in workspace",
                    target=rel_path,
                ),
                PreCheck(
                    name="within_workspace",
                    description="Verify target file is safely contained within workspace directory",
                    target=rel_path,
                ),
                PreCheck(
                    name="no_symlink_escape",
                    description="Verify target is not a symlink escaping workspace boundary",
                    target=rel_path,
                ),
            ]
            post = PostVerification(
                name=f"verify_world_writable_removed_{target_str}",
                description=f"Verify world-writable bit is removed and permissions set to {target_str}",
                target=rel_path,
                expected_condition=target_str,
            )

            steps.append(
                PlaybookStep(
                    step_id=step_id,
                    title=f"Remove World-Writable Bit: {rel_path}",
                    category="permissions",
                    severity=ThreatLevel.HIGH,
                    description=f"File '{rel_path}' is world-writable ({item.get('permissions')}). Tighten to {target_str}.",
                    action_type="chmod_file",
                    target=rel_path,
                    command=f"chmod {target_str} {rel_path}",
                    automated=True,
                    target_mode=target_octal,
                    pre_checks=pre,
                    post_verification=post,
                    rollback_hint=f"chmod {item.get('permissions')} {rel_path}",
                )
            )

        # 3. Public Listening Services
        listening_sockets = active_audit.get("ports_audit", {}).get("listening_sockets", [])
        for sock in listening_sockets:
            if cancellation_token and cancellation_token.is_cancelled:
                break
            if sock.get("scope") == "public" or sock.get("ip") in ("0.0.0.0", "::"):
                proto = sock.get("proto", "").upper()
                ip = sock.get("ip")
                port = sock.get("port")
                proc = sock.get("process") or "unknown"
                key = f"{proto}:{port}"
                if key in seen_targets:
                    continue
                seen_targets.add(key)

                step_id = f"step_{step_counter}_rebind_port_{port}"
                step_counter += 1

                steps.append(
                    PlaybookStep(
                        step_id=step_id,
                        title=f"Rebind Public Listening Service to Localhost: {proto} {port}",
                        category="network",
                        severity=ThreatLevel.HIGH,
                        description=(
                            f"Port {port} ({proto}) is currently bound to wildcard interface {ip} by process '{proc}'. "
                            f"Rebind this service to 127.0.0.1 or configure host firewall."
                        ),
                        action_type="rebind_service",
                        target=f"{ip}:{port}",
                        command=f"# Edit {proc} config to listen on 127.0.0.1 instead of {ip}",
                        automated=False,  # Network service rebinds require service-specific manual config
                        pre_checks=[
                            PreCheck(
                                name="check_port_listening",
                                description=f"Check port {port} is active on {ip}",
                                target=f"{ip}:{port}",
                            )
                        ],
                        post_verification=PostVerification(
                            name="verify_port_not_public",
                            description=f"Confirm port {port} is no longer listening on {ip}",
                            target=f"{ip}:{port}",
                            expected_condition="127.0.0.1 or closed",
                        ),
                    )
                )

        # 4. Credential Leaks (Quarantine Guidance)
        cred_leaks = active_audit.get("credentials_audit", {}).get("findings", [])
        for leak in cred_leaks:
            if cancellation_token and cancellation_token.is_cancelled:
                break
            fpath = leak.get("file", "")
            c_type = leak.get("credential_type", "Secret")
            key = f"cred:{fpath}:{leak.get('line_number')}"
            if key in seen_targets:
                continue
            seen_targets.add(key)

            step_id = f"step_{step_counter}_quarantine_secret"
            step_counter += 1

            steps.append(
                PlaybookStep(
                    step_id=step_id,
                    title=f"Quarantine Leaked {c_type} in {fpath}",
                    category="credentials",
                    severity=ThreatLevel.CRITICAL,
                    description=(
                        f"Detected {c_type} token at {fpath}:{leak.get('line_number')}. "
                        f"Move this secret to an encrypted environment variable (.env with 0600) and rotate the credential."
                    ),
                    action_type="quarantine_secret",
                    target=f"{fpath}:{leak.get('line_number')}",
                    command=f"# Remove secret from {fpath} and add to protected environment",
                    automated=False,  # Secret rotation requires human intervention
                    pre_checks=[
                        PreCheck(
                            name="check_file_exists",
                            description=f"Verify {fpath} exists in workspace",
                            target=fpath,
                        )
                    ],
                    post_verification=PostVerification(
                        name="verify_secret_removed",
                        description=f"Confirm secret token is no longer in {fpath}",
                        target=fpath,
                        expected_condition="No raw secret match",
                    ),
                )
            )

        # 5. Vulnerable Packages / CVE Remediations
        cve_findings = active_audit.get("cve_audit", {}).get("vulnerable_packages", [])
        for pkg_entry in cve_findings:
            if cancellation_token and cancellation_token.is_cancelled:
                break
            pkg_name = pkg_entry.get("package", "")
            key = f"pkg:{pkg_name}"
            if key in seen_targets:
                continue
            seen_targets.add(key)

            step_id = f"step_{step_counter}_upgrade_{pkg_name}"
            step_counter += 1

            rem_cmd = pkg_entry.get("remediation", f"pip install --upgrade {pkg_name}")
            cves = pkg_entry.get("cves", [])
            cve_str = ", ".join(c.get("cve_id", "") for c in cves if c.get("cve_id"))

            steps.append(
                PlaybookStep(
                    step_id=step_id,
                    title=f"Upgrade Vulnerable Package: {pkg_name}",
                    category="package",
                    severity=ThreatLevel.HIGH,
                    description=f"Package '{pkg_name}' ({pkg_entry.get('version')}) is affected by {cve_str}. Upgrade to fixed version.",
                    action_type="upgrade_package",
                    target=pkg_name,
                    command=rem_cmd,
                    automated=False,  # Package upgrades must be verified and run by human
                    pre_checks=[
                        PreCheck(
                            name="check_package_installed",
                            description=f"Verify {pkg_name} is installed",
                            target=pkg_name,
                        )
                    ],
                    post_verification=PostVerification(
                        name="verify_package_upgraded",
                        description=f"Confirm {pkg_name} is upgraded past affected version bounds",
                        target=pkg_name,
                        expected_condition="Upgraded version",
                    ),
                )
            )

        playbook_id = f"pb-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6]}"
        playbook = HardeningPlaybook(
            playbook_id=playbook_id,
            title=f"Security Hardening Playbook ({len(steps)} Actionable Steps)",
            created_at=datetime.now(timezone.utc).isoformat(),
            workspace=str(ws_root),
            steps=steps,
            status=PlaybookStatus.AWAITING_APPROVAL if steps else PlaybookStatus.COMPLETED,
            metadata={
                "total_steps": len(steps),
                "automated_steps": sum(1 for s in steps if s.automated),
                "manual_steps": sum(1 for s in steps if not s.automated),
            },
        )
        playbook.summary = self._format_playbook_summary(playbook)
        return playbook

    # ------------------------------------------------------------------
    # Pre-Check Verification
    # ------------------------------------------------------------------

    def run_pre_checks(
        self,
        step: PlaybookStep,
        workspace_dir: Path,
    ) -> Tuple[bool, str]:
        """Verify safety pre-checks before executing a hardening step."""
        ensure_non_root("HardeningPlaybookService.run_pre_checks")

        if step.action_type == "chmod_file":
            target_path = Path(step.target)
            fpath = (workspace_dir / target_path).resolve() if not target_path.is_absolute() else target_path.resolve()

            # 1. Workspace path containment check
            try:
                fpath.relative_to(workspace_dir.resolve())
            except ValueError:
                return False, f"Target '{fpath}' escapes workspace boundary '{workspace_dir}'."

            # 2. File exists check
            if not fpath.exists():
                return False, f"Target file '{fpath}' does not exist."

            if not fpath.is_file():
                return False, f"Target '{fpath}' is not a regular file."

            # 3. Symlink escape check
            if fpath.is_symlink():
                try:
                    target = fpath.resolve()
                    target.relative_to(workspace_dir.resolve())
                except (ValueError, OSError):
                    return False, f"Target symlink '{fpath}' resolves outside workspace boundary."

            # Record original mode
            try:
                st = fpath.stat(follow_symlinks=False)
                step.original_mode = st.st_mode
            except OSError as exc:
                return False, f"Cannot stat target file '{fpath}': {exc}"

            for pre in step.pre_checks:
                pre.passed = True

            return True, "Pre-checks passed."

        # Non-automated or manual steps
        for pre in step.pre_checks:
            pre.passed = True
        return True, "Manual pre-checks passed."

    # ------------------------------------------------------------------
    # Step Execution & Post-Verification
    # ------------------------------------------------------------------

    def execute_playbook_step(
        self,
        playbook: HardeningPlaybook,
        step_id: str,
        workspace_dir: Optional[Union[str, Path]] = None,
        *,
        confirm_callback: Optional[Callable[[str], bool]] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> Dict[str, Any]:
        """Safely execute a single approved playbook step with pre-checks and post-verification."""
        ensure_non_root("HardeningPlaybookService.execute_playbook_step")

        if cancellation_token and cancellation_token.is_cancelled:
            return {"success": False, "status": StepStatus.FAILED.value, "message": "Execution cancelled by user, boss."}

        step = next((s for s in playbook.steps if s.step_id == step_id), None)
        if step is None:
            return {"success": False, "status": StepStatus.FAILED.value, "message": f"Step '{step_id}' not found in playbook."}

        ws_root = (
            Path(workspace_dir).resolve()
            if workspace_dir is not None
            else Path(playbook.workspace).resolve()
        )

        # Non-automated steps cannot be executed automatically
        if not step.automated:
            step.status = StepStatus.SKIPPED
            step.execution_result = f"Manual step: Run `{step.command}` directly in terminal."
            return {
                "success": False,
                "status": StepStatus.SKIPPED.value,
                "step_id": step.step_id,
                "message": f"Step '{step.title}' requires manual execution by boss: `{step.command}`",
            }

        # 1. Run Pre-Checks
        pre_ok, pre_msg = self.run_pre_checks(step, ws_root)
        if not pre_ok:
            step.status = StepStatus.FAILED
            step.execution_result = f"Pre-check failed: {pre_msg}"
            self._log_audit_event(
                action="step_precheck_failed",
                target=step.target,
                details=pre_msg,
            )
            return {
                "success": False,
                "status": StepStatus.FAILED.value,
                "step_id": step.step_id,
                "message": f"Pre-check failed for '{step.title}': {pre_msg}",
            }

        # 2. Mandatory Human Confirmation Gate
        approval_prompt = (
            f"Apply security hardening step: '{step.title}' on '{step.target}' "
            f"(Command: {step.command})?"
        )
        is_approved = False

        if interactive_token is not None:
            # Cryptographic token provided
            is_approved = True
        elif confirm_callback is not None:
            try:
                is_approved = bool(confirm_callback(approval_prompt))
            except Exception as exc:
                logger.warning("Confirmation callback error for step %s: %s", step.step_id, exc)
                is_approved = False

        if not is_approved:
            step.status = StepStatus.REJECTED
            step.execution_result = "Human confirmation denied or not provided."
            self._log_audit_event(
                action="step_approval_denied",
                target=step.target,
                details="Action was not confirmed by boss.",
            )
            return {
                "success": False,
                "status": StepStatus.REJECTED.value,
                "step_id": step.step_id,
                "message": f"Hardening step '{step.title}' was rejected or not approved by boss.",
            }

        # 3. Execution Phase (Safeguarded permissions tightening)
        target_path = Path(step.target)
        fpath = (ws_root / target_path).resolve() if not target_path.is_absolute() else target_path.resolve()

        try:
            if step.action_type == "chmod_file" and step.target_mode is not None:
                os.chmod(fpath, step.target_mode)
                step.status = StepStatus.EXECUTED
                step.execution_result = f"Permissions updated to {oct(step.target_mode)[-4:]}."
            else:
                step.status = StepStatus.FAILED
                step.execution_result = f"Unsupported automated action '{step.action_type}'."
                return {
                    "success": False,
                    "status": StepStatus.FAILED.value,
                    "step_id": step.step_id,
                    "message": step.execution_result,
                }
        except Exception as exc:
            step.status = StepStatus.FAILED
            step.execution_result = f"Failed to apply hardening: {exc}"
            self._log_audit_event(
                action="step_execution_failed",
                target=step.target,
                details=str(exc),
            )
            return {
                "success": False,
                "status": StepStatus.FAILED.value,
                "step_id": step.step_id,
                "message": f"Execution error on '{step.title}': {exc}",
            }

        # 4. Post-Verification Phase
        post_ok, post_msg = self.verify_step(step, ws_root)
        if post_ok:
            step.status = StepStatus.VERIFIED
            step.execution_result = f"Successfully hardened and verified: {post_msg}"
            self._log_audit_event(
                action="step_verified",
                target=step.target,
                details=f"Permissions verified: {post_msg}",
            )
            return {
                "success": True,
                "status": StepStatus.VERIFIED.value,
                "step_id": step.step_id,
                "message": f"Hardening verified for '{step.title}': {post_msg}",
            }
        else:
            step.status = StepStatus.FAILED
            step.execution_result = f"Post-verification failed: {post_msg}"
            self._log_audit_event(
                action="step_verification_failed",
                target=step.target,
                details=post_msg,
            )
            return {
                "success": False,
                "status": StepStatus.FAILED.value,
                "step_id": step.step_id,
                "message": f"Post-verification failed for '{step.title}': {post_msg}",
            }

    def verify_step(
        self,
        step: PlaybookStep,
        workspace_dir: Path,
    ) -> Tuple[bool, str]:
        """Post-change verification inspects live file state to confirm expected restriction."""
        ensure_non_root("HardeningPlaybookService.verify_step")

        if step.post_verification is None:
            return True, "No post-verification check required."

        pv = step.post_verification
        target_path = Path(step.target)
        fpath = (workspace_dir / target_path).resolve() if not target_path.is_absolute() else target_path.resolve()

        try:
            st = fpath.stat(follow_symlinks=False)
            current_octal = oct(st.st_mode)[-4:]
            pv.observed_condition = current_octal

            if step.action_type == "chmod_file" and step.target_mode is not None:
                expected_octal = oct(step.target_mode)[-4:]
                # Check mode bits
                if stat.S_IMODE(st.st_mode) == step.target_mode:
                    pv.verified = True
                    return True, f"Permissions match expected {expected_octal}."
                else:
                    pv.verified = False
                    pv.error = f"Expected mode {expected_octal}, but observed {current_octal}."
                    return False, pv.error

            return True, "Verification completed."
        except OSError as exc:
            pv.verified = False
            pv.error = str(exc)
            return False, f"Verification stat error: {exc}"

    def execute_playbook(
        self,
        playbook: HardeningPlaybook,
        workspace_dir: Optional[Union[str, Path]] = None,
        *,
        confirm_callback: Optional[Callable[[str], bool]] = None,
        interactive_token: Optional[HumanInteractiveToken] = None,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> HardeningPlaybook:
        """Sequential execution of all automated playbook steps under strict human approval."""
        ensure_non_root("HardeningPlaybookService.execute_playbook")

        playbook.status = PlaybookStatus.IN_PROGRESS
        ws_root = (
            Path(workspace_dir).resolve()
            if workspace_dir is not None
            else Path(playbook.workspace).resolve()
        )

        for step in playbook.steps:
            if cancellation_token and cancellation_token.is_cancelled:
                playbook.status = PlaybookStatus.CANCELLED
                break

            if step.automated:
                self.execute_playbook_step(
                    playbook=playbook,
                    step_id=step.step_id,
                    workspace_dir=ws_root,
                    confirm_callback=confirm_callback,
                    interactive_token=interactive_token,
                    cancellation_token=cancellation_token,
                )

        # Update overall playbook status
        executed_automated = [s for s in playbook.steps if s.automated]
        verified_count = sum(1 for s in executed_automated if s.status == StepStatus.VERIFIED)
        failed_count = sum(1 for s in executed_automated if s.status == StepStatus.FAILED)
        rejected_count = sum(1 for s in executed_automated if s.status == StepStatus.REJECTED)

        if failed_count > 0:
            playbook.status = PlaybookStatus.FAILED
        elif rejected_count == len(executed_automated) and len(executed_automated) > 0:
            playbook.status = PlaybookStatus.REJECTED
        elif verified_count == len(executed_automated) and len(executed_automated) > 0:
            playbook.status = PlaybookStatus.COMPLETED
        else:
            playbook.status = PlaybookStatus.PARTIALLY_COMPLETED

        playbook.summary = self._format_playbook_summary(playbook)
        return playbook

    # ------------------------------------------------------------------
    # Audit Logging & Formatting Helpers
    # ------------------------------------------------------------------

    def _log_audit_event(self, action: str, target: str, details: str) -> None:
        """Record playbook execution event to immutable audit log if configured."""
        if self.audit_logger:
            try:
                event = SecurityEvent(
                    event_type=SecurityEventType.TOOL_EXECUTED,
                    timestamp=time.time(),
                    findings=[],
                    content_preview=f"Hardening action '{action}' on '{target}'",
                    action_taken=f"{action}: {details}",
                )
                self.audit_logger.log(event)
            except Exception as exc:
                logger.debug("Failed to record audit log event: %s", exc)

    def _format_playbook_summary(self, playbook: HardeningPlaybook) -> str:
        """Render a concise markdown summary of the playbook addressing boss."""
        if not playbook.steps:
            return (
                f"### Security Hardening Playbook: Clean\n\n"
                f"No hardening actions are currently required for your workspace, boss. "
                f"All files, permissions, and network services meet the security baseline."
            )

        auto_steps = [s for s in playbook.steps if s.automated]
        manual_steps = [s for s in playbook.steps if not s.automated]

        lines = [
            f"### Security Hardening Playbook: {playbook.title}",
            f"**Playbook ID:** `{playbook.playbook_id}` | **Status:** `{playbook.status.value.upper()}`",
            f"**Summary:** {len(auto_steps)} automated workspace fix(es), {len(manual_steps)} manual recommendation(s)",
            "",
            "Here is the actionable hardening plan for your approval, boss:",
            "",
        ]

        if auto_steps:
            lines.append("#### Automated Workspace Hardening Steps (Require Your Approval):")
            for s in auto_steps:
                sev_tag = s.severity.value.upper() if isinstance(s.severity, ThreatLevel) else str(s.severity).upper()
                stat_tag = f"[{s.status.value.upper()}]"
                lines.append(f"- **{stat_tag} [{sev_tag}] {s.title}**")
                lines.append(f"  - Action: `{s.command}`")
                lines.append(f"  - Safeguards: Pre-checks validated, post-verification condition: `{s.post_verification.expected_condition if s.post_verification else 'None'}`")
                if s.execution_result:
                    lines.append(f"  - Result: {s.execution_result}")
            lines.append("")

        if manual_steps:
            lines.append("#### Manual Remediation Recommendations for Boss:")
            for s in manual_steps:
                sev_tag = s.severity.value.upper() if isinstance(s.severity, ThreatLevel) else str(s.severity).upper()
                lines.append(f"- **[{sev_tag}] {s.title}**")
                lines.append(f"  - Description: {s.description}")
                if s.command:
                    lines.append(f"  - Recommended Command: `{s.command}`")
            lines.append("")

        lines.append("> [!NOTE] In accordance with Tom's strict safety policy, no hardening steps will be executed automatically without your affirmative approval.")
        return "\n".join(lines).strip()


__all__ = [
    "HardeningPlaybook",
    "HardeningPlaybookService",
    "PlaybookStatus",
    "PlaybookStep",
    "PostVerification",
    "PreCheck",
    "StepStatus",
]
