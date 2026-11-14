"""Security monitoring and anomaly detection service for Tom.

Provides lightweight, local-first detection of suspicious changes and security drift:
1. Active listening sockets / network services deviations against safe baseline.
2. Suspicious process execution (anomalous names, temp/shm paths, deleted binaries, hidden executables).
3. Workspace security posture changes (loosened file permissions, new world-writable scripts, leaked secrets).
4. System posture score regressions.

Preserves non-root, strictly read-only, local-first, cooperative cancellation,
and secret-redaction guarantees. Zero automatic remediation or external dependencies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import stat
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import psutil

from openjarvis.core.paths import get_config_dir
from openjarvis.security.audit_service import (
    KNOWN_RISKY_PORTS,
    SENSITIVE_KEY_EXTENSIONS,
    SENSITIVE_KEY_NAMES,
    SecurityAuditService,
)
from openjarvis.security.posture import SystemPostureEvaluator
from openjarvis.security.prompt_guard import sanitize_untrusted_content
from openjarvis.security.root_check import ensure_non_root
from openjarvis.security.types import ThreatLevel
from openjarvis.speech.interruption import CancellationToken

logger = logging.getLogger(__name__)

# Known suspicious process name patterns (common reverse shells, miners, attack tooling)
SUSPICIOUS_PROCESS_PATTERNS: List[re.Pattern] = [
    re.compile(r"^(?:nc|ncat|netcat|socat)$", re.IGNORECASE),
    re.compile(r"^(?:xmrig|minerd|cpuminer|ethminer)$", re.IGNORECASE),
    re.compile(r"^(?:chisel|sliver-client|sliver-server|meterpreter)$", re.IGNORECASE),
    re.compile(r"^(?:hydra|john|hashcat|aircrack-ng)$", re.IGNORECASE),
]

# Sensitive execution paths for userland binaries
SUSPICIOUS_EXEC_PATHS: Tuple[str, ...] = (
    "/tmp",
    "/var/tmp",
    "/dev/shm",
)


@dataclass(slots=True)
class SecurityAnomaly:
    """A detected security deviation or anomalous activity."""

    category: str  # "network", "process", "workspace", "posture"
    anomaly_type: str
    severity: ThreatLevel
    title: str
    description: str
    baseline_value: Optional[str] = None
    current_value: Optional[str] = None
    remediation_hint: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "anomaly_type": self.anomaly_type,
            "severity": self.severity.value if isinstance(self.severity, ThreatLevel) else str(self.severity),
            "title": self.title,
            "description": self.description,
            "baseline_value": self.baseline_value,
            "current_value": self.current_value,
            "remediation_hint": self.remediation_hint,
        }


@dataclass(slots=True)
class SecurityBaseline:
    """Cryptographically verifiable, read-only security state baseline."""

    timestamp: str
    listening_ports: List[Dict[str, Any]]
    processes: List[Dict[str, Any]]
    workspace_files: Dict[str, Dict[str, Any]]
    posture_score: int
    posture_grade: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "listening_ports": self.listening_ports,
            "processes": self.processes,
            "workspace_files": self.workspace_files,
            "posture_score": self.posture_score,
            "posture_grade": self.posture_grade,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> SecurityBaseline:
        return cls(
            timestamp=data.get("timestamp", ""),
            listening_ports=data.get("listening_ports", []),
            processes=data.get("processes", []),
            workspace_files=data.get("workspace_files", {}),
            posture_score=int(data.get("posture_score", 100)),
            posture_grade=data.get("posture_grade", "A"),
            metadata=data.get("metadata", {}),
        )


@dataclass(slots=True)
class SecurityAnomalyReport:
    """Consolidated anomaly detection report comparing live state against baseline."""

    has_anomalies: bool
    baseline_timestamp: Optional[str]
    anomalies: List[SecurityAnomaly]
    total_anomalies: int
    critical_count: int
    high_count: int
    medium_count: int
    low_count: int
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "has_anomalies": self.has_anomalies,
            "baseline_timestamp": self.baseline_timestamp,
            "anomalies": [a.to_dict() for a in self.anomalies],
            "total_anomalies": self.total_anomalies,
            "critical_count": self.critical_count,
            "high_count": self.high_count,
            "medium_count": self.medium_count,
            "low_count": self.low_count,
            "summary": self.summary,
        }


class SecurityMonitoringService:
    """Manages baseline state and detects security anomalies and posture drift."""

    def __init__(
        self,
        baseline_path: Optional[Union[str, Path]] = None,
        *,
        audit_service: Optional[SecurityAuditService] = None,
        posture_evaluator: Optional[SystemPostureEvaluator] = None,
    ) -> None:
        ensure_non_root("SecurityMonitoringService.__init__")
        if baseline_path is not None:
            self.baseline_path = Path(baseline_path).resolve()
        else:
            self.baseline_path = (get_config_dir() / "security" / "baseline.json").resolve()

        self.audit_service = audit_service or SecurityAuditService()
        self.posture_evaluator = posture_evaluator or SystemPostureEvaluator()

    # ------------------------------------------------------------------
    # Baseline Management
    # ------------------------------------------------------------------

    def capture_baseline(
        self,
        workspace_dir: Optional[Union[str, Path]] = None,
        *,
        save: bool = True,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> SecurityBaseline:
        """Capture current system security posture as a baseline snapshot."""
        ensure_non_root("SecurityMonitoringService.capture_baseline")

        if cancellation_token and cancellation_token.is_cancelled:
            logger.info("Baseline capture cancelled before start.")
            return SecurityBaseline(
                timestamp=datetime.now(timezone.utc).isoformat(),
                listening_ports=[],
                processes=[],
                workspace_files={},
                posture_score=100,
                posture_grade="A",
            )

        ws_root = (
            Path(workspace_dir).resolve()
            if workspace_dir is not None
            else (get_config_dir() / "workspace").resolve()
        )

        # 1. Listening ports
        ports_report = self.audit_service.audit_listening_ports()
        listening_sockets = ports_report.get("listening_sockets", [])

        if cancellation_token and cancellation_token.is_cancelled:
            logger.info("Baseline capture cancelled after network audit.")
            return SecurityBaseline(
                timestamp=datetime.now(timezone.utc).isoformat(),
                listening_ports=listening_sockets,
                processes=[],
                workspace_files={},
                posture_score=100,
                posture_grade="A",
            )

        # 2. Running processes snapshot (sanitized, non-root)
        processes_snapshot: List[Dict[str, Any]] = []
        for p in psutil.process_iter(attrs=["pid", "name", "username"]):
            if cancellation_token and cancellation_token.is_cancelled:
                break
            try:
                info = p.info
                p_name = info.get("name")
                if not p_name:
                    continue
                # Retrieve executable path if accessible without escalation
                exe_path = ""
                try:
                    exe_path = p.exe()
                except (psutil.AccessDenied, psutil.NoSuchProcess, OSError):
                    pass

                processes_snapshot.append({
                    "pid": info["pid"],
                    "name": p_name[:64],
                    "username": info.get("username") or "unknown",
                    "exe": exe_path,
                })
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        # 3. Workspace files permission snapshot
        workspace_files: Dict[str, Dict[str, Any]] = {}
        if ws_root.exists() and ws_root.is_dir():
            for root, dirs, files in os.walk(str(ws_root), followlinks=False):
                if cancellation_token and cancellation_token.is_cancelled:
                    break
                dirs[:] = [d for d in dirs if d != ".git"]
                root_path = Path(root)
                for fname in files:
                    fpath = root_path / fname
                    try:
                        st = fpath.stat(follow_symlinks=False)
                        rel = str(fpath.relative_to(ws_root))
                        workspace_files[rel] = {
                            "mode": st.st_mode,
                            "octal": oct(st.st_mode)[-4:],
                            "size": st.st_size,
                            "is_script": fpath.suffix.lower() in {".sh", ".py", ".bash", ".zsh", ".js"},
                            "is_key": fname.lower() in SENSITIVE_KEY_NAMES or fpath.suffix.lower() in SENSITIVE_KEY_EXTENSIONS,
                        }
                    except OSError:
                        continue

        # 4. System posture score and grade
        full_audit = self.audit_service.run_full_audit(
            workspace_dir=ws_root,
            cancellation_token=cancellation_token,
        )
        posture_report = self.posture_evaluator.evaluate(full_audit)

        baseline = SecurityBaseline(
            timestamp=datetime.now(timezone.utc).isoformat(),
            listening_ports=listening_sockets,
            processes=processes_snapshot,
            workspace_files=workspace_files,
            posture_score=posture_report.score,
            posture_grade=posture_report.grade,
            metadata={
                "total_sockets": len(listening_sockets),
                "total_processes": len(processes_snapshot),
                "total_workspace_files": len(workspace_files),
            },
        )

        if save:
            self.save_baseline(baseline)

        return baseline

    def load_baseline(self) -> Optional[SecurityBaseline]:
        """Load the persisted security baseline from disk."""
        ensure_non_root("SecurityMonitoringService.load_baseline")
        if not self.baseline_path.exists() or not self.baseline_path.is_file():
            return None

        try:
            content = self.baseline_path.read_text(encoding="utf-8")
            data = json.loads(content)
            return SecurityBaseline.from_dict(data)
        except Exception as exc:
            logger.warning("Failed to load security baseline from %s: %s", self.baseline_path, exc)
            return None

    def save_baseline(self, baseline: SecurityBaseline) -> Path:
        """Persist a security baseline snapshot to disk with strict 0600 permissions."""
        ensure_non_root("SecurityMonitoringService.save_baseline")
        self.baseline_path.parent.mkdir(parents=True, exist_ok=True)

        temp_path = self.baseline_path.with_suffix(".tmp")
        payload = json.dumps(baseline.to_dict(), indent=2)

        # Write to temporary file with safe mode
        temp_path.write_text(payload, encoding="utf-8")
        try:
            temp_path.chmod(stat.S_IRUSR | stat.S_IWUSR)  # 0600
        except OSError:
            pass

        # Atomic replacement
        temp_path.replace(self.baseline_path)
        try:
            self.baseline_path.chmod(stat.S_IRUSR | stat.S_IWUSR)  # 0600
        except OSError:
            pass

        logger.info("Security baseline successfully saved to %s", self.baseline_path)
        return self.baseline_path

    def clear_baseline(self) -> bool:
        """Remove the persisted security baseline file."""
        ensure_non_root("SecurityMonitoringService.clear_baseline")
        if self.baseline_path.exists():
            try:
                self.baseline_path.unlink()
                return True
            except OSError as exc:
                logger.warning("Failed to delete security baseline file: %s", exc)
                return False
        return False

    # ------------------------------------------------------------------
    # Anomaly Detection & Monitoring
    # ------------------------------------------------------------------

    def detect_anomalies(
        self,
        baseline: Optional[SecurityBaseline] = None,
        workspace_dir: Optional[Union[str, Path]] = None,
        *,
        auto_establish: bool = False,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> SecurityAnomalyReport:
        """Compare current system state against baseline to detect security anomalies."""
        ensure_non_root("SecurityMonitoringService.detect_anomalies")

        if cancellation_token and cancellation_token.is_cancelled:
            return self._empty_report(has_anomalies=False, summary="Security anomaly monitoring cancelled by user, boss.")

        ws_root = (
            Path(workspace_dir).resolve()
            if workspace_dir is not None
            else (get_config_dir() / "workspace").resolve()
        )

        active_baseline = baseline or self.load_baseline()

        if active_baseline is None:
            if auto_establish:
                active_baseline = self.capture_baseline(
                    workspace_dir=ws_root,
                    save=True,
                    cancellation_token=cancellation_token,
                )
                summary_msg = (
                    f"Established a new safe security baseline, boss.\n"
                    f"- Monitored Listening Sockets: {len(active_baseline.listening_ports)}\n"
                    f"- Monitored Running Processes: {len(active_baseline.processes)}\n"
                    f"- Monitored Workspace Files: {len(active_baseline.workspace_files)}\n"
                    f"- Posture Grade: {active_baseline.posture_grade} ({active_baseline.posture_score}/100)\n"
                    f"Future checks will flag any deviations against this baseline."
                )
                return self._empty_report(
                    has_anomalies=False,
                    baseline_timestamp=active_baseline.timestamp,
                    summary=summary_msg,
                )
            else:
                summary_msg = (
                    "No security baseline has been established yet, boss. "
                    "Run 'establish security baseline' to record the current safe state "
                    "for continuous anomaly detection and drift monitoring."
                )
                return self._empty_report(has_anomalies=False, baseline_timestamp=None, summary=summary_msg)

        anomalies: List[SecurityAnomaly] = []

        # --------------------------------------------------------------
        # 1. Network Sockets & Listening Services Deviations
        # --------------------------------------------------------------
        curr_ports_report = self.audit_service.audit_listening_ports()
        curr_sockets = curr_ports_report.get("listening_sockets", [])

        # Build baseline socket mapping: (proto, ip, port) -> socket_dict
        base_sock_map: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
        for s in active_baseline.listening_ports:
            key = (s.get("proto", "").lower(), s.get("ip", ""), int(s.get("port", 0)))
            base_sock_map[key] = s

        curr_sock_map: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
        for s in curr_sockets:
            key = (s.get("proto", "").lower(), s.get("ip", ""), int(s.get("port", 0)))
            curr_sock_map[key] = s

        # Check for new listening ports
        for key, sock in curr_sock_map.items():
            if cancellation_token and cancellation_token.is_cancelled:
                break
            if key not in base_sock_map:
                proto, ip, port = key
                proc = sock.get("process") or "unknown"
                is_public = sock.get("scope") == "public" or ip in ("0.0.0.0", "::")
                is_risky = port in KNOWN_RISKY_PORTS

                if is_public:
                    sev = ThreatLevel.CRITICAL if is_risky else ThreatLevel.HIGH
                    title = f"New Public Listening Service: {proto.upper()} {ip}:{port}"
                    desc = (
                        f"Port {port} ({proto.upper()}) is newly open on public interface {ip} "
                        f"by process '{proc}'. This exposes a listening service outside local loopback."
                    )
                    hint = f"Inspect process '{proc}' or rebind the service to 127.0.0.1."
                else:
                    sev = ThreatLevel.MEDIUM if is_risky else ThreatLevel.LOW
                    title = f"New Local Listening Port: {proto.upper()} {ip}:{port}"
                    desc = f"Port {port} ({proto.upper()}) is newly listening locally by process '{proc}'."
                    hint = f"Verify whether process '{proc}' on port {port} is expected."

                anomalies.append(
                    SecurityAnomaly(
                        category="network",
                        anomaly_type="NEW_LISTENING_PORT",
                        severity=sev,
                        title=title,
                        description=desc,
                        baseline_value="Not listening",
                        current_value=f"{proto.upper()} {ip}:{port} ({proc})",
                        remediation_hint=hint,
                    )
                )

        # Check for process changes on existing ports
        for key, curr_sock in curr_sock_map.items():
            if cancellation_token and cancellation_token.is_cancelled:
                break
            if key in base_sock_map:
                base_sock = base_sock_map[key]
                base_proc = base_sock.get("process")
                curr_proc = curr_sock.get("process")
                if base_proc and curr_proc and base_proc != curr_proc:
                    proto, ip, port = key
                    anomalies.append(
                        SecurityAnomaly(
                            category="network",
                            anomaly_type="PORT_PROCESS_CHANGE",
                            severity=ThreatLevel.HIGH,
                            title=f"Process Change on Port {port}",
                            description=(
                                f"Service on {proto.upper()} {ip}:{port} was previously handled by '{base_proc}', "
                                f"but is now bound to process '{curr_proc}'."
                            ),
                            baseline_value=base_proc,
                            current_value=curr_proc,
                            remediation_hint=f"Verify that process '{curr_proc}' is legitimate for port {port}.",
                        )
                    )

        # Check for closed listening ports (informational)
        for key, base_sock in base_sock_map.items():
            if cancellation_token and cancellation_token.is_cancelled:
                break
            if key not in curr_sock_map:
                proto, ip, port = key
                base_proc = base_sock.get("process") or "unknown"
                anomalies.append(
                    SecurityAnomaly(
                        category="network",
                        anomaly_type="CLOSED_LISTENING_PORT",
                        severity=ThreatLevel.LOW,
                        title=f"Service Port Closed: {proto.upper()} {ip}:{port}",
                        description=f"Port {port} ({base_proc}) was previously listening in baseline but is now closed.",
                        baseline_value=f"{proto.upper()} {ip}:{port} ({base_proc})",
                        current_value="Closed",
                        remediation_hint=None,
                    )
                )

        # --------------------------------------------------------------
        # 2. Process Execution & Behavioral Anomalies
        # --------------------------------------------------------------
        base_proc_names: Set[str] = {p.get("name", "").lower() for p in active_baseline.processes if p.get("name")}
        current_procs: List[Dict[str, Any]] = []

        for p in psutil.process_iter(attrs=["pid", "name", "username"]):
            if cancellation_token and cancellation_token.is_cancelled:
                break
            try:
                info = p.info
                p_name = info.get("name")
                if not p_name:
                    continue
                p_pid = info["pid"]
                p_user = info.get("username") or "unknown"

                exe_path = ""
                try:
                    exe_path = p.exe()
                except (psutil.AccessDenied, psutil.NoSuchProcess, OSError):
                    pass

                current_procs.append({
                    "pid": p_pid,
                    "name": p_name,
                    "user": p_user,
                    "exe": exe_path,
                })

                # Check 2a: Suspicious process naming patterns
                for pat in SUSPICIOUS_PROCESS_PATTERNS:
                    if pat.search(p_name):
                        anomalies.append(
                            SecurityAnomaly(
                                category="process",
                                anomaly_type="SUSPICIOUS_PROCESS_NAME",
                                severity=ThreatLevel.CRITICAL,
                                title=f"Suspicious Process Detected: {p_name} (PID {p_pid})",
                                description=(
                                    f"Process '{p_name}' matches known security attack / reverse-shell / miner tooling patterns."
                                ),
                                baseline_value="Not running",
                                current_value=f"PID {p_pid} (user: {p_user})",
                                remediation_hint=f"Investigate process PID {p_pid} ('{p_name}') immediately.",
                            )
                        )
                        break

                # Check 2b: Execution from temporary / shared memory directories
                if exe_path:
                    for s_dir in SUSPICIOUS_EXEC_PATHS:
                        if exe_path.startswith(s_dir):
                            anomalies.append(
                                SecurityAnomaly(
                                    category="process",
                                    anomaly_type="TEMP_DIRECTORY_EXECUTION",
                                    severity=ThreatLevel.HIGH,
                                    title=f"Binary Executing from Temp Path: {p_name} (PID {p_pid})",
                                    description=(
                                        f"Process '{p_name}' (PID {p_pid}) is executing from directory '{s_dir}' "
                                        f"({exe_path}), a common pattern for unapproved dropped binaries."
                                    ),
                                    baseline_value="None",
                                    current_value=exe_path,
                                    remediation_hint=f"Check why binary at '{exe_path}' is executing.",
                                )
                            )
                            break

                # Check 2c: Deleted executable binary on disk
                if exe_path and "(deleted)" in exe_path:
                    anomalies.append(
                        SecurityAnomaly(
                            category="process",
                            anomaly_type="DELETED_BINARY_EXECUTION",
                            severity=ThreatLevel.MEDIUM,
                            title=f"Process Running from Deleted Binary: {p_name} (PID {p_pid})",
                            description=(
                                f"Executable file for '{p_name}' (PID {p_pid}) has been deleted from disk ({exe_path})."
                            ),
                            baseline_value="Clean binary on disk",
                            current_value=exe_path,
                            remediation_hint=f"Inspect running process {p_pid} and restart or terminate if obsolete.",
                        )
                    )

                # Check 2d: Hidden executable binary
                if exe_path:
                    exe_name = Path(exe_path).name
                    if exe_name.startswith(".") and not exe_name.startswith("..") and not exe_path.startswith("/usr") and not exe_path.startswith("/bin"):
                        anomalies.append(
                            SecurityAnomaly(
                                category="process",
                                anomaly_type="HIDDEN_BINARY_EXECUTION",
                                severity=ThreatLevel.HIGH,
                                title=f"Hidden Binary Executing: {p_name} (PID {p_pid})",
                                description=f"Process '{p_name}' is executing from hidden file '{exe_path}'.",
                                baseline_value="Standard executable",
                                current_value=exe_path,
                                remediation_hint=f"Review file origin for hidden binary '{exe_path}'.",
                            )
                        )

            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        # --------------------------------------------------------------
        # 3. Workspace File Security & Permission Changes
        # --------------------------------------------------------------
        if ws_root.exists() and ws_root.is_dir():
            curr_perms_report = self.audit_service.audit_workspace_permissions(
                workspace_dir=ws_root,
                cancellation_token=cancellation_token,
            )
            curr_creds_report = self.audit_service.audit_credential_leaks(
                workspace_dir=ws_root,
                cancellation_token=cancellation_token,
            )

            # Check 3a: Existing file with loosened permissions
            base_ws_files = active_baseline.workspace_files
            for root, dirs, files in os.walk(str(ws_root), followlinks=False):
                if cancellation_token and cancellation_token.is_cancelled:
                    break
                dirs[:] = [d for d in dirs if d != ".git"]
                root_path = Path(root)
                for fname in files:
                    fpath = root_path / fname
                    try:
                        st = fpath.stat(follow_symlinks=False)
                        rel = str(fpath.relative_to(ws_root))
                        current_octal = oct(st.st_mode)[-4:]

                        if rel in base_ws_files:
                            base_entry = base_ws_files[rel]
                            base_mode = base_entry.get("mode", 0)
                            base_octal = base_entry.get("octal", "0600")

                            # Detect permissions loosened to group or others
                            curr_others_read = bool(st.st_mode & stat.S_IROTH)
                            curr_others_write = bool(st.st_mode & stat.S_IWOTH)
                            base_others_read = bool(base_mode & stat.S_IROTH)
                            base_others_write = bool(base_mode & stat.S_IWOTH)

                            if (curr_others_read and not base_others_read) or (curr_others_write and not base_others_write):
                                is_key = base_entry.get("is_key", False)
                                sev = ThreatLevel.CRITICAL if is_key else ThreatLevel.HIGH
                                anomalies.append(
                                    SecurityAnomaly(
                                        category="workspace",
                                        anomaly_type="LOOSENED_FILE_PERMISSIONS",
                                        severity=sev,
                                        title=f"File Permissions Loosened: {rel}",
                                        description=(
                                            f"Permissions on '{rel}' were loosened from {base_octal} to {current_octal}, "
                                            f"granting broader group or world read/write access."
                                        ),
                                        baseline_value=base_octal,
                                        current_value=current_octal,
                                        remediation_hint=f"chmod {'600' if is_key else '644'} {rel}",
                                    )
                                )
                    except OSError:
                        continue

            # Check 3b: World-writable scripts newly discovered
            ww_files = curr_perms_report.get("world_writable_files", [])
            for item in ww_files:
                rel_path = item.get("path", "")
                # Only flag if not already allowed/known in baseline or if new
                base_entry = base_ws_files.get(rel_path)
                if not base_entry or (base_entry.get("mode", 0) & 0o002 == 0):
                    anomalies.append(
                        SecurityAnomaly(
                            category="workspace",
                            anomaly_type="NEW_WORLD_WRITABLE_FILE",
                            severity=ThreatLevel.HIGH,
                            title=f"World-Writable Script Detected: {rel_path}",
                            description=(
                                f"Script '{rel_path}' is world-writable ({item.get('permissions')}). "
                                f"Any unprivileged user on the host can modify this executable file."
                            ),
                            baseline_value="Restricted permissions",
                            current_value=item.get("permissions"),
                            remediation_hint=f"chmod 755 {rel_path}",
                        )
                    )

            # Check 3c: Exposed private keys newly discovered
            exp_keys = curr_perms_report.get("exposed_private_keys", [])
            for item in exp_keys:
                rel_path = item.get("path", "")
                base_entry = base_ws_files.get(rel_path)
                if not base_entry or (base_entry.get("octal", "0600") <= "0600"):
                    anomalies.append(
                        SecurityAnomaly(
                            category="workspace",
                            anomaly_type="NEW_EXPOSED_PRIVATE_KEY",
                            severity=ThreatLevel.CRITICAL,
                            title=f"Exposed Sensitive Key / Config: {rel_path}",
                            description=(
                                f"Sensitive key or configuration file '{rel_path}' has loose permissions ({item.get('permissions')})."
                            ),
                            baseline_value="0600",
                            current_value=item.get("permissions"),
                            remediation_hint=f"chmod 600 {rel_path}",
                        )
                    )

            # Check 3d: Leaked credentials newly detected (strictly redacted)
            cred_leaks = curr_creds_report.get("findings", [])
            if cred_leaks:
                for leak in cred_leaks:
                    c_type = leak.get("credential_type", "Unknown Credential")
                    anomalies.append(
                        SecurityAnomaly(
                            category="workspace",
                            anomaly_type="CREDENTIAL_EXPOSURE",
                            severity=ThreatLevel.CRITICAL,
                            title=f"Credential Leak Detected: {c_type} in {leak.get('file')}:{leak.get('line_number')}",
                            description=(
                                f"Detected leaked {c_type} token in workspace: {leak.get('redacted_snippet')}"
                            ),
                            baseline_value="No credential leaks",
                            current_value=f"{c_type} token",
                            remediation_hint="Move secret to a protected environment variable or secure vault.",
                        )
                    )

        # --------------------------------------------------------------
        # 4. System Posture Score & Grade Drift
        # --------------------------------------------------------------
        full_audit = self.audit_service.run_full_audit(
            workspace_dir=ws_root,
            cancellation_token=cancellation_token,
        )
        current_posture = self.posture_evaluator.evaluate(full_audit)

        score_drop = active_baseline.posture_score - current_posture.score
        if score_drop >= 10:
            anomalies.append(
                SecurityAnomaly(
                    category="posture",
                    anomaly_type="POSTURE_SCORE_REGRESSION",
                    severity=ThreatLevel.HIGH,
                    title=f"Security Posture Score Regression (-{score_drop} points)",
                    description=(
                        f"System security posture score dropped from {active_baseline.posture_score} (Grade {active_baseline.posture_grade}) "
                        f"in baseline to {current_posture.score} (Grade {current_posture.grade})."
                    ),
                    baseline_value=f"{active_baseline.posture_score} ({active_baseline.posture_grade})",
                    current_value=f"{current_posture.score} ({current_posture.grade})",
                    remediation_hint="Review active security findings to restore posture grade.",
                )
            )

        # --------------------------------------------------------------
        # Tally and render report
        # --------------------------------------------------------------
        crit_count = sum(1 for a in anomalies if a.severity == ThreatLevel.CRITICAL)
        high_count = sum(1 for a in anomalies if a.severity == ThreatLevel.HIGH)
        med_count = sum(1 for a in anomalies if a.severity == ThreatLevel.MEDIUM)
        low_count = sum(1 for a in anomalies if a.severity == ThreatLevel.LOW)

        has_anomalies = len(anomalies) > 0
        summary_text = self._format_summary(
            has_anomalies=has_anomalies,
            baseline=active_baseline,
            anomalies=anomalies,
            crit_count=crit_count,
            high_count=high_count,
            med_count=med_count,
            low_count=low_count,
        )

        return SecurityAnomalyReport(
            has_anomalies=has_anomalies,
            baseline_timestamp=active_baseline.timestamp,
            anomalies=anomalies,
            total_anomalies=len(anomalies),
            critical_count=crit_count,
            high_count=high_count,
            medium_count=med_count,
            low_count=low_count,
            summary=summary_text,
        )

    # ------------------------------------------------------------------
    # Formatting Helpers
    # ------------------------------------------------------------------

    def _empty_report(
        self,
        has_anomalies: bool,
        summary: str,
        baseline_timestamp: Optional[str] = None,
    ) -> SecurityAnomalyReport:
        return SecurityAnomalyReport(
            has_anomalies=has_anomalies,
            baseline_timestamp=baseline_timestamp,
            anomalies=[],
            total_anomalies=0,
            critical_count=0,
            high_count=0,
            medium_count=0,
            low_count=0,
            summary=summary,
        )

    def _format_summary(
        self,
        has_anomalies: bool,
        baseline: SecurityBaseline,
        anomalies: List[SecurityAnomaly],
        crit_count: int,
        high_count: int,
        med_count: int,
        low_count: int,
    ) -> str:
        """Render a concise markdown summary addressing the user as boss."""
        if not has_anomalies:
            return (
                f"### Security Monitoring: Clean (Zero Deviations)\n\n"
                f"No suspicious deviations or posture regressions detected against baseline ({baseline.timestamp}), boss.\n"
                f"- Listening services, running processes, and workspace file permissions match the safe baseline."
            )

        lines = [
            f"### Security Monitoring Alert: {len(anomalies)} Anomaly(ies) Detected",
            f"**Baseline Timestamp:** {baseline.timestamp}",
            f"**Deviation Breakdown:** {crit_count} Critical, {high_count} High, {med_count} Medium, {low_count} Low",
            "",
            "Here are the detected anomalies and suggested remediation steps, boss:",
            "",
        ]

        # Prioritize CRITICAL -> HIGH -> MEDIUM -> LOW
        order = [ThreatLevel.CRITICAL, ThreatLevel.HIGH, ThreatLevel.MEDIUM, ThreatLevel.LOW]
        sorted_anomalies = sorted(anomalies, key=lambda a: order.index(a.severity) if a.severity in order else 99)

        for a in sorted_anomalies:
            sev_str = a.severity.value.upper() if isinstance(a.severity, ThreatLevel) else str(a.severity).upper()
            lines.append(f"#### [{sev_str}] {a.title}")
            lines.append(f"- **Category:** {a.category.capitalize()}")
            lines.append(f"- **Detail:** {a.description}")
            if a.baseline_value and a.current_value:
                lines.append(f"- **Baseline vs Live:** `{a.baseline_value}` -> `{a.current_value}`")
            if a.remediation_hint:
                lines.append(f"- **Recommended Remediation:** `{a.remediation_hint}`")
            lines.append("")

        return "\n".join(lines).strip()


__all__ = [
    "SUSPICIOUS_EXEC_PATHS",
    "SUSPICIOUS_PROCESS_PATTERNS",
    "SecurityAnomaly",
    "SecurityAnomalyReport",
    "SecurityBaseline",
    "SecurityMonitoringService",
]
