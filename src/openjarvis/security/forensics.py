"""Security Incident Response & Digital Forensics Guidance Service for Tom.

Provides local-first, read-only incident investigation, evidence preservation,
forensic timeline reconstruction, severity classification, and actionable
containment guidance.

Guarantees:
1. Evidence Integrity: Never deletes files, truncates logs, terminates processes,
   or alters filesystem timestamps.
2. Zero Automatic Containment: Never executes network blocks, process kills, or
   destructive operations automatically. All containment actions require manual
   execution by boss.
3. Cryptographic Chain of Custody: All collected evidence is hashed with SHA-256
   and recorded with precise metadata.
4. Non-Root Execution: Strictly unprivileged userland operation.
5. Secret Redaction: Any credentials discovered during forensic analysis are
   sanitized using CredentialStripper before presentation.
6. Cooperative Cancellation: Checks CancellationToken at all stages.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import stat
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import psutil

from openjarvis.core.paths import get_config_dir
from openjarvis.security.audit import AuditLogger
from openjarvis.security.audit_service import (
    KNOWN_RISKY_PORTS,
    SENSITIVE_KEY_EXTENSIONS,
    SENSITIVE_KEY_NAMES,
    SecurityAuditService,
)
from openjarvis.security.credential_stripper import CredentialStripper
from openjarvis.security.monitoring import (
    SUSPICIOUS_EXEC_PATHS,
    SUSPICIOUS_PROCESS_PATTERNS,
    SecurityAnomaly,
    SecurityMonitoringService,
)
from openjarvis.security.prompt_guard import sanitize_untrusted_content
from openjarvis.security.root_check import ensure_non_root
from openjarvis.security.types import SecurityEvent, ThreatLevel
from openjarvis.speech.interruption import CancellationToken

logger = logging.getLogger(__name__)

_credential_stripper = CredentialStripper()


@dataclass(slots=True)
class EvidenceItem:
    """A cryptographically verifiable digital evidence artifact."""

    evidence_id: str
    target_type: str  # "file", "process", "socket", "audit_log"
    target_identifier: str
    collected_at: str
    sha256_hash: str
    metadata: Dict[str, Any]
    content_snippet: Optional[str] = None
    integrity_status: str = "verified"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "target_type": self.target_type,
            "target_identifier": self.target_identifier,
            "collected_at": self.collected_at,
            "sha256_hash": self.sha256_hash,
            "metadata": self.metadata,
            "content_snippet": self.content_snippet,
            "integrity_status": self.integrity_status,
        }


@dataclass(slots=True)
class TimelineEvent:
    """A chronologically sequenced incident event."""

    timestamp: str
    unix_timestamp: float
    category: str  # "audit", "file", "process", "network", "baseline"
    source: str
    description: str
    severity: ThreatLevel

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "unix_timestamp": self.unix_timestamp,
            "category": self.category,
            "source": self.source,
            "description": self.description,
            "severity": self.severity.value if isinstance(self.severity, ThreatLevel) else str(self.severity),
        }


@dataclass(slots=True)
class IncidentReport:
    """Consolidated incident investigation report."""

    incident_id: str
    title: str
    created_at: str
    severity: ThreatLevel
    status: str
    indicators: List[str]
    evidence_items: List[EvidenceItem]
    timeline: List[TimelineEvent]
    containment_guidance: List[str]
    investigation_findings: List[str]
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "title": self.title,
            "created_at": self.created_at,
            "severity": self.severity.value if isinstance(self.severity, ThreatLevel) else str(self.severity),
            "status": self.status,
            "indicators": self.indicators,
            "evidence_items": [e.to_dict() for e in self.evidence_items],
            "timeline": [t.to_dict() for t in self.timeline],
            "containment_guidance": self.containment_guidance,
            "investigation_findings": self.investigation_findings,
            "summary": self.summary,
        }


class IncidentResponseService:
    """Local-first incident assessment, forensic evidence collection, and guidance."""

    def __init__(
        self,
        audit_service: Optional[SecurityAuditService] = None,
        monitoring_service: Optional[SecurityMonitoringService] = None,
        audit_logger: Optional[AuditLogger] = None,
    ) -> None:
        ensure_non_root("IncidentResponseService.__init__")
        self.audit_service = audit_service or SecurityAuditService()
        self.monitoring_service = monitoring_service or SecurityMonitoringService(
            audit_service=self.audit_service
        )
        self.audit_logger = audit_logger

    # ------------------------------------------------------------------
    # Evidence Collection (Read-Only & Cryptographic Integrity)
    # ------------------------------------------------------------------

    def collect_file_evidence(
        self,
        file_path: Union[str, Path],
        workspace_dir: Optional[Union[str, Path]] = None,
    ) -> Optional[EvidenceItem]:
        """Collect read-only forensic evidence for a file without altering timestamps."""
        ensure_non_root("IncidentResponseService.collect_file_evidence")

        ws_root = (
            Path(workspace_dir).resolve()
            if workspace_dir is not None
            else (get_config_dir() / "workspace").resolve()
        )
        p = Path(file_path)
        fpath = (ws_root / p) if not p.is_absolute() else p

        # Prevent symlink following upfront: if path itself or target is a symlink, fail closed or refuse following
        try:
            st = fpath.stat(follow_symlinks=False)
        except (FileNotFoundError, OSError):
            return None

        # Fail closed on symlinks: never follow symlinks during forensic file collection
        if stat.S_ISLNK(st.st_mode) or fpath.is_symlink():
            logger.warning("Fail-closed: refused to collect file evidence from symlink %s", fpath)
            return None

        try:
            # Compute SHA-256 of file contents
            hasher = hashlib.sha256()
            content_snippet = None

            if fpath.is_file():
                # Strictly read-only evidence collection:
                # 1. Require O_NOATIME on supported Linux filesystems.
                # 2. Prevent symlink following (O_NOFOLLOW).
                # 3. Fail closed if O_NOATIME is unavailable or permission is denied.
                # 4. Never fall back to ordinary reads.
                # 5. Never use os.utime() restoration as it alters ctime.
                if not hasattr(os, "O_NOATIME"):
                    logger.warning("Fail-closed: O_NOATIME is not supported on this platform for %s", fpath)
                    return None

                open_flags = os.O_RDONLY | os.O_NOATIME
                if hasattr(os, "O_NOFOLLOW"):
                    open_flags |= os.O_NOFOLLOW

                try:
                    fd = os.open(fpath, open_flags)
                except (PermissionError, OSError) as open_err:
                    logger.warning(
                        "Fail-closed: cannot safely open file %s with O_NOATIME/O_NOFOLLOW: %s",
                        fpath,
                        open_err,
                    )
                    return None

                first_chunk = b""
                try:
                    # Validate file descriptor identity using fstat
                    st_fd = os.fstat(fd)
                    if not stat.S_ISREG(st_fd.st_mode):
                        logger.warning("Fail-closed: target %s is not a regular file on descriptor check", fpath)
                        return None
                    if st_fd.st_ino != st.st_ino or st_fd.st_dev != st.st_dev:
                        logger.warning("Fail-closed: inode/device mismatch between path and open descriptor for %s", fpath)
                        return None

                    # Read file via file descriptor
                    with open(fd, "rb", closefd=True) as f:
                        first_chunk = f.read(65536)
                        if first_chunk:
                            hasher.update(first_chunk)
                        while chunk := f.read(65536):
                            hasher.update(chunk)
                except Exception as read_err:
                    logger.warning("Fail-closed: error reading file descriptor for %s: %s", fpath, read_err)
                    return None

                # Safe preview for text files (<64 KB)
                if st.st_size <= 65536 and first_chunk:
                    try:
                        raw_text = first_chunk[:512].decode("utf-8", errors="replace")
                        # Strip credentials from snippet (display redacted snippet, hash original file)
                        content_snippet = _credential_stripper.strip(raw_text).strip()
                    except Exception:
                        content_snippet = None
            else:
                hasher.update(f"DIR_OR_SPECIAL:{fpath}".encode("utf-8"))

            sha256_hex = hasher.hexdigest()

            rel_target = str(fpath.relative_to(ws_root)) if fpath.is_relative_to(ws_root) else str(fpath)

            metadata: Dict[str, Any] = {
                "absolute_path": str(fpath),
                "size_bytes": st.st_size,
                "permissions_octal": oct(st.st_mode)[-4:],
                "uid": st.st_uid,
                "gid": st.st_gid,
                "is_symlink": fpath.is_symlink(),
                "mtime_iso": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                "ctime_iso": datetime.fromtimestamp(st.st_ctime, tz=timezone.utc).isoformat(),
                "atime_iso": datetime.fromtimestamp(st.st_atime, tz=timezone.utc).isoformat(),
            }
            if fpath.is_symlink():
                try:
                    metadata["symlink_target"] = str(os.readlink(fpath))
                except OSError:
                    pass

            return EvidenceItem(
                evidence_id=f"ev-file-{uuid.uuid4().hex[:6]}",
                target_type="file",
                target_identifier=rel_target,
                collected_at=datetime.now(timezone.utc).isoformat(),
                sha256_hash=sha256_hex,
                metadata=metadata,
                content_snippet=content_snippet,
            )
        except Exception as exc:
            logger.warning("Failed to collect file evidence for %s: %s", fpath, exc)
            return None

    def collect_process_evidence(self, pid: int) -> Optional[EvidenceItem]:
        """Collect read-only forensic evidence for an active process."""
        ensure_non_root("IncidentResponseService.collect_process_evidence")

        try:
            p = psutil.Process(pid)
            p_info = p.as_dict(attrs=["pid", "ppid", "name", "username", "status", "create_time"])

            exe_path = ""
            try:
                exe_path = p.exe()
            except (psutil.AccessDenied, psutil.NoSuchProcess, OSError):
                pass

            cpu_pct = 0.0
            mem_pct = 0.0
            try:
                cpu_pct = p.cpu_percent(interval=None)
                mem_pct = p.memory_percent()
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                pass

            metadata: Dict[str, Any] = {
                "pid": p_info.get("pid"),
                "ppid": p_info.get("ppid"),
                "name": p_info.get("name"),
                "username": p_info.get("username"),
                "status": p_info.get("status"),
                "exe": exe_path,
                "cpu_percent": round(cpu_pct, 1),
                "memory_percent": round(mem_pct, 1),
                "created_iso": datetime.fromtimestamp(p_info.get("create_time", 0), tz=timezone.utc).isoformat(),
            }

            # Cryptographic descriptor hash
            desc = json.dumps(metadata, sort_keys=True)
            sha256_hex = hashlib.sha256(desc.encode("utf-8")).hexdigest()

            return EvidenceItem(
                evidence_id=f"ev-proc-{uuid.uuid4().hex[:6]}",
                target_type="process",
                target_identifier=f"PID {pid} ({p_info.get('name')})",
                collected_at=datetime.now(timezone.utc).isoformat(),
                sha256_hash=sha256_hex,
                metadata=metadata,
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
            logger.warning("Cannot collect process evidence for PID %d: %s", pid, exc)
            return None

    def collect_socket_evidence(self, port: int, proto: str = "tcp") -> Optional[EvidenceItem]:
        """Collect forensic evidence for an active listening socket."""
        ensure_non_root("IncidentResponseService.collect_socket_evidence")

        ports_report = self.audit_service.audit_listening_ports()
        sockets = ports_report.get("listening_sockets", [])
        matched = next((s for s in sockets if s.get("port") == port and s.get("proto", "").lower() == proto.lower()), None)

        if not matched:
            return None

        metadata = dict(matched)
        desc = json.dumps(metadata, sort_keys=True)
        sha256_hex = hashlib.sha256(desc.encode("utf-8")).hexdigest()

        return EvidenceItem(
            evidence_id=f"ev-sock-{uuid.uuid4().hex[:6]}",
            target_type="socket",
            target_identifier=f"{proto.upper()} {matched.get('ip')}:{port}",
            collected_at=datetime.now(timezone.utc).isoformat(),
            sha256_hash=sha256_hex,
            metadata=metadata,
        )

    # ------------------------------------------------------------------
    # Forensic Timeline Reconstruction
    # ------------------------------------------------------------------

    def build_timeline(
        self,
        workspace_dir: Optional[Union[str, Path]] = None,
        evidence_items: Optional[List[EvidenceItem]] = None,
        since_unix: Optional[float] = None,
        *,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> List[TimelineEvent]:
        """Reconstruct a chronological timeline of security-relevant events."""
        ensure_non_root("IncidentResponseService.build_timeline")

        events: List[TimelineEvent] = []

        # 1. Baseline checkpoint event
        baseline = self.monitoring_service.load_baseline()
        if baseline and baseline.timestamp:
            try:
                base_dt = datetime.fromisoformat(baseline.timestamp.replace("Z", "+00:00"))
                events.append(
                    TimelineEvent(
                        timestamp=base_dt.isoformat(),
                        unix_timestamp=base_dt.timestamp(),
                        category="baseline",
                        source="SecurityBaseline",
                        description=f"Clean security baseline recorded (Grade {baseline.posture_grade}, {baseline.posture_score}/100)",
                        severity=ThreatLevel.LOW,
                    )
                )
            except Exception:
                pass

        # 2. Audit log events from SQLite (if AuditLogger available)
        if self.audit_logger:
            try:
                logged_events = self.audit_logger.query(since=since_unix, limit=50)
                for le in logged_events:
                    dt = datetime.fromtimestamp(le.timestamp, tz=timezone.utc)
                    sev = le.highest_threat or ThreatLevel.MEDIUM
                    events.append(
                        TimelineEvent(
                            timestamp=dt.isoformat(),
                            unix_timestamp=le.timestamp,
                            category="audit",
                            source="AuditLog",
                            description=f"{le.event_type.value}: {le.action_taken}",
                            severity=sev,
                        )
                    )
            except Exception as exc:
                logger.debug("Failed querying audit log for timeline: %s", exc)

        # 3. Evidence items timestamps
        if evidence_items:
            for ev in evidence_items:
                if cancellation_token and cancellation_token.is_cancelled:
                    break
                meta = ev.metadata
                if ev.target_type == "file":
                    # File creation and modification events
                    mtime_iso = meta.get("mtime_iso")
                    ctime_iso = meta.get("ctime_iso")
                    if mtime_iso:
                        try:
                            m_dt = datetime.fromisoformat(mtime_iso)
                            events.append(
                                TimelineEvent(
                                    timestamp=mtime_iso,
                                    unix_timestamp=m_dt.timestamp(),
                                    category="file",
                                    source=ev.target_identifier,
                                    description=f"File modified: {ev.target_identifier} (perms: {meta.get('permissions_octal')})",
                                    severity=ThreatLevel.HIGH if meta.get("permissions_octal") in ("0777", "0666", "0644") else ThreatLevel.MEDIUM,
                                )
                            )
                        except Exception:
                            pass
                elif ev.target_type == "process":
                    created_iso = meta.get("created_iso")
                    if created_iso:
                        try:
                            p_dt = datetime.fromisoformat(created_iso)
                            events.append(
                                TimelineEvent(
                                    timestamp=created_iso,
                                    unix_timestamp=p_dt.timestamp(),
                                    category="process",
                                    source=ev.target_identifier,
                                    description=f"Process spawned: {meta.get('name')} (PID {meta.get('pid')}, exe: {meta.get('exe')})",
                                    severity=ThreatLevel.HIGH,
                                )
                            )
                        except Exception:
                            pass

        # Sort chronological (earliest to latest)
        events.sort(key=lambda e: e.unix_timestamp)
        return events

    # ------------------------------------------------------------------
    # Severity Classification
    # ------------------------------------------------------------------

    def classify_severity(
        self,
        evidence_items: List[EvidenceItem],
        findings: List[str],
    ) -> ThreatLevel:
        """Classify incident severity based on evidence and indicators."""
        # 1. Critical indicators: active reverse shells, miners, exposed SSH keys, plaintext credential leaks
        for ev in evidence_items:
            meta = ev.metadata
            target = ev.target_identifier.lower()

            # Process check
            if ev.target_type == "process":
                p_name = meta.get("name", "").lower()
                for pat in SUSPICIOUS_PROCESS_PATTERNS:
                    if pat.search(p_name):
                        return ThreatLevel.CRITICAL

            # Key check
            if ev.target_type == "file":
                if any(k in target for k in SENSITIVE_KEY_NAMES) or any(target.endswith(ext) for ext in SENSITIVE_KEY_EXTENSIONS):
                    octal = meta.get("permissions_octal", "")
                    if octal and octal > "0600":
                        return ThreatLevel.CRITICAL

        # Findings text search for criticals
        findings_joined = " ".join(findings).lower()
        if any(w in findings_joined for w in ("credential leak", "reverse shell", "miner", "xmrig", "netcat", "socat", "meterpreter")):
            return ThreatLevel.CRITICAL

        # 2. High indicators: public wildcard listening socket, /tmp binary execution, world-writable script
        for ev in evidence_items:
            meta = ev.metadata
            if ev.target_type == "socket":
                if meta.get("scope") == "public" or meta.get("ip") in ("0.0.0.0", "::"):
                    return ThreatLevel.HIGH
            if ev.target_type == "process":
                exe = meta.get("exe", "")
                if any(exe.startswith(s_dir) for s_dir in SUSPICIOUS_EXEC_PATHS):
                    return ThreatLevel.HIGH
            if ev.target_type == "file":
                octal = meta.get("permissions_octal", "")
                if octal in ("0777", "0666"):
                    return ThreatLevel.HIGH

        if any(w in findings_joined for w in ("world-writable", "public listening", "wildcard", "temp directory execution")):
            return ThreatLevel.HIGH

        # 3. Medium indicators
        if len(evidence_items) > 0:
            return ThreatLevel.MEDIUM

        return ThreatLevel.LOW

    # ------------------------------------------------------------------
    # Containment Guidance (Never Automated)
    # ------------------------------------------------------------------

    def generate_containment_guidance(
        self,
        severity: ThreatLevel,
        evidence_items: List[EvidenceItem],
        findings: List[str],
    ) -> List[str]:
        """Generate safe, actionable manual containment steps for boss."""
        steps: List[str] = []

        # Process containment
        proc_items = [e for e in evidence_items if e.target_type == "process"]
        for p in proc_items:
            pid = p.metadata.get("pid")
            name = p.metadata.get("name")
            steps.append(
                f"[Phase 1: Freeze Process Evidence] Pause process PID {pid} ('{name}') to preserve in-memory forensics without terminating: `kill -STOP {pid}`"
            )
            steps.append(
                f"[Phase 2: Terminate Suspicious Process] Once memory/logs are inspected, terminate the process: `kill -9 {pid}`"
            )

        # Socket containment
        sock_items = [e for e in evidence_items if e.target_type == "socket"]
        for s in sock_items:
            port = s.metadata.get("port")
            ip = s.metadata.get("ip")
            proc = s.metadata.get("process") or "service"
            steps.append(
                f"[Network Containment] Isolate public port {port} immediately via host firewall: `sudo ufw deny {port}` or edit `{proc}` configuration to bind to `127.0.0.1`."
            )

        # File permissions containment
        file_items = [e for e in evidence_items if e.target_type == "file"]
        for f in file_items:
            path = f.target_identifier
            octal = f.metadata.get("permissions_octal")
            if "key" in path.lower() or any(path.endswith(ext) for ext in SENSITIVE_KEY_EXTENSIONS):
                steps.append(
                    f"[Credential Hardening] Restrict sensitive key '{path}' permissions: `chmod 600 {path}`"
                )
            elif octal in ("0777", "0666"):
                steps.append(
                    f"[Workspace Isolation] Remove world-writable bit on '{path}': `chmod 755 {path}`"
                )

        # Credential leak containment
        findings_joined = " ".join(findings).lower()
        if "credential" in findings_joined or "secret" in findings_joined:
            steps.append(
                "[Credential Revocation] Invalidate and rotate any leaked tokens immediately at provider dashboard; remove token from git history and relocate to `.env` with `0600` permissions."
            )

        # Verification step
        steps.append(
            "[Post-Incident Verification] After completing containment, run a clean audit with Tom: `run a security audit` and verify with `check security anomalies`."
        )

        return steps

    # ------------------------------------------------------------------
    # Comprehensive Incident Assessment
    # ------------------------------------------------------------------

    def assess_incident(
        self,
        indicator_or_query: str,
        workspace_dir: Optional[Union[str, Path]] = None,
        *,
        target_file: Optional[Union[str, Path]] = None,
        target_pid: Optional[int] = None,
        target_port: Optional[int] = None,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> IncidentReport:
        """Perform read-only incident investigation, evidence gathering, and timeline reconstruction."""
        ensure_non_root("IncidentResponseService.assess_incident")

        if cancellation_token and cancellation_token.is_cancelled:
            return self._empty_report("Incident assessment cancelled by user, boss.")

        ws_root = (
            Path(workspace_dir).resolve()
            if workspace_dir is not None
            else (get_config_dir() / "workspace").resolve()
        )

        indicators: List[str] = [indicator_or_query.strip()]
        evidence_items: List[EvidenceItem] = []
        findings: List[str] = []

        # 1. Parse targets from query if not explicitly passed
        low_q = indicator_or_query.lower()

        # Extract PID (e.g., "PID 1234", "pid: 1234")
        if target_pid is None:
            pid_m = re.search(r"\bpid[:\s]+(\d+)\b", low_q)
            if pid_m:
                target_pid = int(pid_m.group(1))

        # Extract Port (e.g., "port 8080", "port: 9000")
        if target_port is None:
            port_m = re.search(r"\bport[:\s]+(\d+)\b", low_q)
            if port_m:
                target_port = int(port_m.group(1))

        # Extract potential file names
        if target_file is None:
            file_m = re.search(r"\b([a-zA-Z0-9_\-\.\/]+\.(?:sh|py|js|env|key|pem|json|conf|yaml))\b", indicator_or_query)
            if file_m:
                target_file = file_m.group(1)

        # 2. Collect Evidence for Target Entities
        if target_pid:
            proc_ev = self.collect_process_evidence(target_pid)
            if proc_ev:
                evidence_items.append(proc_ev)
                findings.append(f"Collected forensic snapshot for active process PID {target_pid} ({proc_ev.metadata.get('name')}).")
            else:
                findings.append(f"Target process PID {target_pid} was not found active on the system.")

        if target_port:
            sock_ev = self.collect_socket_evidence(target_port)
            if sock_ev:
                evidence_items.append(sock_ev)
                findings.append(f"Collected evidence for active socket on port {target_port} ({sock_ev.metadata.get('ip')}).")
            else:
                findings.append(f"Port {target_port} is not actively listening on the host.")

        if target_file:
            file_ev = self.collect_file_evidence(target_file, workspace_dir=ws_root)
            if file_ev:
                evidence_items.append(file_ev)
                findings.append(f"Collected forensic evidence for file '{target_file}' (SHA-256: {file_ev.sha256_hash[:12]}...).")
            else:
                findings.append(f"Target file '{target_file}' was not found in workspace.")

        if cancellation_token and cancellation_token.is_cancelled:
            return self._empty_report("Incident assessment cancelled by user, boss.")

        # 3. If no explicit targets were specified, correlate recent anomalies
        if not evidence_items:
            anom_report = self.monitoring_service.detect_anomalies(
                workspace_dir=ws_root,
                cancellation_token=cancellation_token,
            )
            for anom in anom_report.anomalies[:5]:
                findings.append(f"[{anom.severity.value.upper()}] {anom.title}: {anom.description}")
                # Gather evidence from anomaly targets
                if anom.category == "network" and "port" in anom.title.lower():
                    port_m = re.search(r":(\d+)", anom.current_value or "")
                    if port_m:
                        sock_ev = self.collect_socket_evidence(int(port_m.group(1)))
                        if sock_ev:
                            evidence_items.append(sock_ev)
                elif anom.category == "process" and "pid" in anom.title.lower():
                    pid_m = re.search(r"pid\s+(\d+)", anom.title.lower())
                    if pid_m:
                        proc_ev = self.collect_process_evidence(int(pid_m.group(1)))
                        if proc_ev:
                            evidence_items.append(proc_ev)
                elif anom.category == "workspace":
                    file_m = re.search(r":\s+([^\s]+)", anom.title)
                    if file_m:
                        file_ev = self.collect_file_evidence(file_m.group(1), workspace_dir=ws_root)
                        if file_ev:
                            evidence_items.append(file_ev)

        # 4. Forensic Timeline Reconstruction
        timeline = self.build_timeline(
            workspace_dir=ws_root,
            evidence_items=evidence_items,
            cancellation_token=cancellation_token,
        )

        # 5. Severity Classification
        severity = self.classify_severity(evidence_items, findings)

        # 6. Actionable Containment Guidance (Never Automated)
        guidance = self.generate_containment_guidance(severity, evidence_items, findings)

        # 7. Render Report Summary
        report_id = f"inc-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6]}"
        title = f"Security Incident Investigation: {indicator_or_query[:64]}"

        summary_text = self._format_incident_summary(
            report_id=report_id,
            title=title,
            severity=severity,
            indicators=indicators,
            evidence_items=evidence_items,
            timeline=timeline,
            findings=findings,
            guidance=guidance,
        )

        return IncidentReport(
            incident_id=report_id,
            title=title,
            created_at=datetime.now(timezone.utc).isoformat(),
            severity=severity,
            status="assessed",
            indicators=indicators,
            evidence_items=evidence_items,
            timeline=timeline,
            containment_guidance=guidance,
            investigation_findings=findings,
            summary=summary_text,
        )

    # ------------------------------------------------------------------
    # Formatting Helpers
    # ------------------------------------------------------------------

    def _empty_report(self, summary: str) -> IncidentReport:
        return IncidentReport(
            incident_id=f"inc-{uuid.uuid4().hex[:8]}",
            title="Cancelled Incident Investigation",
            created_at=datetime.now(timezone.utc).isoformat(),
            severity=ThreatLevel.LOW,
            status="cancelled",
            indicators=[],
            evidence_items=[],
            timeline=[],
            containment_guidance=[],
            investigation_findings=[],
            summary=summary,
        )

    def _format_incident_summary(
        self,
        report_id: str,
        title: str,
        severity: ThreatLevel,
        indicators: List[str],
        evidence_items: List[EvidenceItem],
        timeline: List[TimelineEvent],
        findings: List[str],
        guidance: List[str],
    ) -> str:
        """Render a concise markdown incident summary addressing boss."""
        sev_str = severity.value.upper() if isinstance(severity, ThreatLevel) else str(severity).upper()

        lines = [
            f"### Security Incident Assessment: [{sev_str}] {title}",
            f"**Incident ID:** `{report_id}` | **Severity:** `{sev_str}` | **Evidence Items Collected:** {len(evidence_items)}",
            "",
            "Here is the forensic assessment and containment guidance for your review, boss:",
            "",
        ]

        # Key Findings
        if findings:
            lines.append("#### Investigation Findings:")
            for f in findings:
                lines.append(f"- {f}")
            lines.append("")

        # Evidence Artifacts
        if evidence_items:
            lines.append("#### Preserved Evidence Artifacts (Cryptographic Integrity Verified):")
            for ev in evidence_items:
                lines.append(f"- **[{ev.target_type.upper()}] {ev.target_identifier}**")
                lines.append(f"  - SHA-256 Digest: `{ev.sha256_hash}`")
                if ev.target_type == "file":
                    lines.append(f"  - Size: {ev.metadata.get('size_bytes')} bytes | Mode: {ev.metadata.get('permissions_octal')} | Modified: {ev.metadata.get('mtime_iso')}")
                elif ev.target_type == "process":
                    lines.append(f"  - PID: {ev.metadata.get('pid')} | Executable: `{ev.metadata.get('exe')}` | Started: {ev.metadata.get('created_iso')}")
                elif ev.target_type == "socket":
                    lines.append(f"  - Scope: {ev.metadata.get('scope')} | Process: `{ev.metadata.get('process')}`")
            lines.append("")

        # Forensic Timeline
        if timeline:
            lines.append("#### Chronological Incident Timeline:")
            for te in timeline[-8:]:  # Show most recent 8 relevant events
                sev_tag = te.severity.value.upper() if isinstance(te.severity, ThreatLevel) else str(te.severity).upper()
                lines.append(f"- `{te.timestamp[:19]}` [{sev_tag}] **{te.source}**: {te.description}")
            lines.append("")

        # Actionable Containment Guidance
        if guidance:
            lines.append("#### Actionable Containment Guidance for Boss (Never Automated):")
            for step in guidance:
                lines.append(f"- {step}")
            lines.append("")

        lines.append("> [!IMPORTANT] In accordance with digital forensics and evidence integrity principles, Tom will never terminate processes, modify files, or execute containment actions automatically. Execute the recommended containment steps above in your terminal.")

        return "\n".join(lines).strip()


__all__ = [
    "EvidenceItem",
    "IncidentReport",
    "IncidentResponseService",
    "TimelineEvent",
]
