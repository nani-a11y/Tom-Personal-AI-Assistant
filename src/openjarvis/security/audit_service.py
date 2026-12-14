"""Local vulnerability scanning and security auditing service for Tom.

Provides non-root, read-only inspection of:
1. Active listening ports and network sockets via /proc/net with bounded ss fallback.
2. Workspace file permissions (world-writable scripts, exposed private keys).
3. Secret and credential leak detection in workspace files (zero raw secret exposure).
4. Symlink escape protection and path containment.
"""

from __future__ import annotations

import ipaddress
import logging
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

from openjarvis.core.paths import get_config_dir
from openjarvis.security.credential_stripper import (
    CredentialStripper,
    detect_credential,
)
from openjarvis.security.root_check import ensure_non_root
from openjarvis.speech.interruption import CancellationToken

logger = logging.getLogger(__name__)

# Max file size to scan for credential leaks (1 MB)
MAX_SCAN_FILE_BYTES = 1024 * 1024

# Max files scanned in a single traversal
MAX_SCAN_FILES_LIMIT = 5000

# Script and executable extensions of interest for permission auditing
SCRIPT_EXTENSIONS: Set[str] = {
    ".sh",
    ".py",
    ".js",
    ".ts",
    ".bash",
    ".zsh",
    ".bin",
    ".rb",
    ".pl",
    ".php",
}

# Sensitive private key and secret configuration filenames / extensions
SENSITIVE_KEY_NAMES: Set[str] = {
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
    ".env",
    ".env.local",
    ".env.production",
}

SENSITIVE_KEY_EXTENSIONS: Set[str] = {
    ".pem",
    ".key",
    ".pfx",
    ".p12",
    ".pkcs12",
}

# Ports of known plaintext or potentially sensitive services
KNOWN_RISKY_PORTS: Dict[int, str] = {
    21: "FTP (Plaintext)",
    23: "Telnet (Unencrypted)",
    80: "HTTP (Unencrypted Web)",
    3000: "Development Web Server",
    5000: "Development Web Server (Flask)",
    8000: "Development Web Server",
    8080: "Development Web Server (HTTP Alternate)",
    11434: "Ollama Model Service",
}


def _parse_proc_ipv4(hex_addr: str) -> str:
    """Convert an 8-character little-endian hex string from /proc/net/tcp to an IPv4 string."""
    try:
        raw = bytes.fromhex(hex_addr)
        # /proc/net/tcp stores IPv4 addresses in little-endian order
        octets = [str(b) for b in reversed(raw)]
        return ".".join(octets)
    except Exception:
        return hex_addr


def _parse_proc_ipv6(hex_addr: str) -> str:
    """Convert a 32-character little-endian hex string from /proc/net/tcp6 to an IPv6 string."""
    try:
        if len(hex_addr) != 32:
            return hex_addr
        raw_bytes = bytearray()
        for i in range(0, 32, 8):
            word = bytes.fromhex(hex_addr[i : i + 8])
            raw_bytes.extend(reversed(word))
        return str(ipaddress.IPv6Address(bytes(raw_bytes)))
    except Exception:
        return hex_addr


class SecurityAuditService:
    """Read-only security auditing service for listening sockets, permissions, and secrets."""

    def __init__(self) -> None:
        ensure_non_root("SecurityAuditService")
        self._credential_stripper = CredentialStripper()

    def audit_listening_ports(
        self,
        *,
        proc_net_tcp_path: Optional[Path] = None,
        proc_net_tcp6_path: Optional[Path] = None,
        use_ss_fallback: bool = True,
        timeout: float = 2.0,
    ) -> Dict[str, Any]:
        """Inspect active listening sockets using /proc/net/tcp and /proc/net/tcp6.

        Optionally enriches results with process names via non-root `ss -tlpn`.
        Never executes sudo, shell=True, or mutating operations.
        """
        ensure_non_root("SecurityAuditService.audit_listening_ports")

        sockets: List[Dict[str, Any]] = []
        tcp_path = proc_net_tcp_path or Path("/proc/net/tcp")
        tcp6_path = proc_net_tcp6_path or Path("/proc/net/tcp6")

        # 1. Parse /proc/net/tcp (IPv4)
        if tcp_path.exists() and tcp_path.is_file():
            try:
                content = tcp_path.read_text(encoding="utf-8", errors="replace")
                sockets.extend(self._parse_proc_net_file(content, is_ipv6=False))
            except Exception as exc:
                logger.warning("Could not read /proc/net/tcp: %s", exc)

        # 2. Parse /proc/net/tcp6 (IPv6)
        if tcp6_path.exists() and tcp6_path.is_file():
            try:
                content = tcp6_path.read_text(encoding="utf-8", errors="replace")
                sockets.extend(self._parse_proc_net_file(content, is_ipv6=True))
            except Exception as exc:
                logger.warning("Could not read /proc/net/tcp6: %s", exc)

        # 3. Optional bounded ss fallback/enrichment for process names
        if use_ss_fallback and shutil.which("ss"):
            sockets = self._enrich_with_ss(sockets, timeout=timeout)

        # 4. Assess risk and exposure
        public_listeners = 0
        local_listeners = 0
        warnings: List[str] = []

        for sock in sockets:
            ip = sock["ip"]
            port = sock["port"]
            is_wildcard = ip in ("0.0.0.0", "::")
            is_loopback = ip in ("127.0.0.1", "::1", "localhost")

            if is_loopback:
                sock["scope"] = "loopback"
                local_listeners += 1
            elif is_wildcard:
                sock["scope"] = "wildcard"
                public_listeners += 1
                service_desc = KNOWN_RISKY_PORTS.get(port, "Unknown service")
                warn_msg = (
                    f"Port {port} ({service_desc}) is listening on all network interfaces ({ip}). "
                    f"It may be exposed to the local network or internet."
                )
                warnings.append(warn_msg)
                sock["warning"] = warn_msg
            else:
                sock["scope"] = "interface"
                public_listeners += 1
                if port in KNOWN_RISKY_PORTS:
                    warn_msg = f"Port {port} ({KNOWN_RISKY_PORTS[port]}) listening on external interface ({ip})."
                    warnings.append(warn_msg)
                    sock["warning"] = warn_msg

        return {
            "listening_sockets": sockets,
            "total_listening": len(sockets),
            "public_listeners": public_listeners,
            "local_listeners": local_listeners,
            "warnings": warnings,
        }

    def _parse_proc_net_file(self, content: str, is_ipv6: bool) -> List[Dict[str, Any]]:
        """Parse lines from /proc/net/tcp or /proc/net/tcp6 looking for listening sockets (st=0A)."""
        results: List[Dict[str, Any]] = []
        lines = content.strip().splitlines()
        if not lines:
            return results

        # Header: sl local_address rem_address st tx_queue rx_queue tr tm->when retrnsmt uid timeout inode
        for line in lines[1:]:
            parts = line.strip().split()
            if len(parts) < 4:
                continue

            local_addr = parts[1]
            st = parts[3]

            # 0A is TCP_LISTEN
            if st != "0A":
                continue

            if ":" not in local_addr:
                continue

            hex_ip, hex_port = local_addr.split(":", 1)
            try:
                port = int(hex_port, 16)
            except ValueError:
                continue

            ip = _parse_proc_ipv6(hex_ip) if is_ipv6 else _parse_proc_ipv4(hex_ip)

            inode = parts[9] if len(parts) > 9 else ""

            results.append({
                "proto": "tcp6" if is_ipv6 else "tcp",
                "ip": ip,
                "port": port,
                "inode": inode,
                "process": None,
                "pid": None,
            })

        return results

    def _enrich_with_ss(
        self,
        sockets: List[Dict[str, Any]],
        timeout: float = 2.0,
    ) -> List[Dict[str, Any]]:
        """Run non-root `ss -tlpn` safely to extract process names for listening ports."""
        try:
            res = subprocess.run(
                ["ss", "-tlpn"],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if res.returncode != 0 or not res.stdout:
                return sockets

            # Map (ip, port) or just port to process name
            port_to_proc: Dict[int, Tuple[str, Optional[int]]] = {}
            for line in res.stdout.strip().splitlines():
                if "LISTEN" not in line:
                    continue
                # Example: LISTEN 0 4096 127.0.0.1:42869 0.0.0.0:* users:(("language_server",pid=3545,fd=22))
                proc_match = re.search(r'users:\(\("([^"]+)",pid=(\d+)', line)
                port_match = re.search(r':(\d+)\s+', line)
                if port_match:
                    try:
                        p_num = int(port_match.group(1))
                        p_name = proc_match.group(1) if proc_match else "unknown"
                        p_pid = int(proc_match.group(2)) if proc_match else None
                        port_to_proc[p_num] = (p_name, p_pid)
                    except ValueError:
                        pass

            for sock in sockets:
                p_info = port_to_proc.get(sock["port"])
                if p_info:
                    sock["process"] = p_info[0]
                    sock["pid"] = p_info[1]

        except (subprocess.TimeoutExpired, FileNotFoundError, PermissionError) as exc:
            logger.debug("ss fallback non-critical exception: %s", exc)

        return sockets

    def audit_workspace_permissions(
        self,
        workspace_dir: Optional[Union[str, Path]] = None,
        *,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> Dict[str, Any]:
        """Audit filesystem permissions within the configured workspace.

        Detects:
        - World-writable scripts or executables.
        - Exposed private-key files and sensitive config with loose permissions (>0600).
        - Symlink escapes pointing outside the workspace sandbox.

        Never modifies files or permissions.
        """
        ensure_non_root("SecurityAuditService.audit_workspace_permissions")

        if workspace_dir is not None:
            ws_root = Path(workspace_dir).resolve()
        else:
            ws_root = (get_config_dir() / "workspace").resolve()

        if not ws_root.exists() or not ws_root.is_dir():
            return {
                "workspace": str(ws_root),
                "error": f"Workspace directory does not exist or is not a directory: {ws_root}",
                "files_scanned": 0,
                "world_writable_files": [],
                "exposed_private_keys": [],
                "symlink_escapes": [],
                "issues_count": 0,
            }

        world_writable_files: List[Dict[str, Any]] = []
        exposed_private_keys: List[Dict[str, Any]] = []
        symlink_escapes: List[Dict[str, Any]] = []
        files_scanned = 0

        # Traverse directory safely
        for root, dirs, files in os.walk(str(ws_root), followlinks=False):
            if cancellation_token and cancellation_token.is_cancelled:
                logger.info("Workspace permission audit cancelled.")
                break

            # Filter out hidden version control dirs
            dirs[:] = [d for d in dirs if d != ".git"]

            root_path = Path(root)

            # Check directory permissions
            try:
                dir_st = root_path.stat(follow_symlinks=False)
                if dir_st.st_mode & stat.S_IWOTH:
                    world_writable_files.append({
                        "path": str(root_path.relative_to(ws_root)),
                        "type": "directory",
                        "permissions": oct(dir_st.st_mode & 0o777),
                        "risk": "World-writable directory allows unauthorized file creation or deletion",
                    })
            except (OSError, ValueError):
                pass

            for fname in files:
                if cancellation_token and cancellation_token.is_cancelled:
                    break

                files_scanned += 1
                if files_scanned > MAX_SCAN_FILES_LIMIT:
                    logger.warning("Max file scan limit (%d) reached.", MAX_SCAN_FILES_LIMIT)
                    break

                fpath = root_path / fname
                rel_path = str(fpath.relative_to(ws_root))

                # 1. Symlink escape check
                if fpath.is_symlink():
                    try:
                        target = fpath.resolve()
                        target.relative_to(ws_root)
                    except ValueError:
                        symlink_escapes.append({
                            "path": rel_path,
                            "target": str(target),
                            "risk": "Symlink escapes configured workspace boundary",
                        })
                        # Do not inspect target further
                        continue
                    except OSError:
                        continue

                # 2. File stat & permissions inspection
                try:
                    st = fpath.stat(follow_symlinks=False)
                except OSError:
                    continue

                mode = st.st_mode
                perm_oct = oct(mode & 0o777)

                # World-writable check (S_IWOTH = 0o002)
                if mode & stat.S_IWOTH:
                    ext = fpath.suffix.lower()
                    is_script = ext in SCRIPT_EXTENSIONS or bool(mode & 0o111)
                    risk_desc = (
                        "World-writable script/executable can be tampered with by any local user"
                        if is_script
                        else "World-writable file can be modified or corrupted by any local user"
                    )
                    world_writable_files.append({
                        "path": rel_path,
                        "type": "script" if is_script else "file",
                        "permissions": perm_oct,
                        "risk": risk_desc,
                    })

                # Sensitive private key / credentials file check
                fname_lower = fname.lower()
                ext_lower = fpath.suffix.lower()
                is_sensitive_file = (
                    fname_lower in SENSITIVE_KEY_NAMES
                    or ext_lower in SENSITIVE_KEY_EXTENSIONS
                    or "id_rsa" in fname_lower
                    or "id_ed25519" in fname_lower
                )

                if is_sensitive_file:
                    # Permissions looser than 0600 (group or other readable/writable: mode & 0o077 != 0)
                    if mode & 0o077:
                        exposed_private_keys.append({
                            "path": rel_path,
                            "permissions": perm_oct,
                            "recommended_permissions": "0600",
                            "risk": "Sensitive file or private key has loose permissions accessible by other users",
                        })

        total_issues = (
            len(world_writable_files)
            + len(exposed_private_keys)
            + len(symlink_escapes)
        )

        return {
            "workspace": str(ws_root),
            "files_scanned": files_scanned,
            "world_writable_files": world_writable_files,
            "exposed_private_keys": exposed_private_keys,
            "symlink_escapes": symlink_escapes,
            "issues_count": total_issues,
        }

    def audit_credential_leaks(
        self,
        workspace_dir: Optional[Union[str, Path]] = None,
        *,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> Dict[str, Any]:
        """Scan readable text files in the workspace for exposed API keys and secrets.

        CRITICAL SECURITY REQUIREMENT:
        Never returns raw secrets. All matched credentials are strictly redacted.
        """
        ensure_non_root("SecurityAuditService.audit_credential_leaks")

        if workspace_dir is not None:
            ws_root = Path(workspace_dir).resolve()
        else:
            ws_root = (get_config_dir() / "workspace").resolve()

        if not ws_root.exists() or not ws_root.is_dir():
            return {
                "workspace": str(ws_root),
                "error": f"Workspace directory does not exist: {ws_root}",
                "files_scanned": 0,
                "leaks_found": 0,
                "findings": [],
            }

        findings: List[Dict[str, Any]] = []
        files_scanned = 0

        for root, dirs, files in os.walk(str(ws_root), followlinks=False):
            if cancellation_token and cancellation_token.is_cancelled:
                logger.info("Credential leak audit cancelled.")
                break

            dirs[:] = [d for d in dirs if d != ".git"]
            root_path = Path(root)

            for fname in files:
                if cancellation_token and cancellation_token.is_cancelled:
                    break

                files_scanned += 1
                if files_scanned > MAX_SCAN_FILES_LIMIT:
                    break

                fpath = root_path / fname
                rel_path = str(fpath.relative_to(ws_root))

                # Do not follow symlinks escaping workspace
                if fpath.is_symlink():
                    try:
                        target = fpath.resolve()
                        target.relative_to(ws_root)
                    except (ValueError, OSError):
                        continue

                # File size check (<1 MB)
                try:
                    st = fpath.stat(follow_symlinks=False)
                    if st.st_size > MAX_SCAN_FILE_BYTES or st.st_size == 0:
                        continue
                except OSError:
                    continue

                # Quick binary check
                try:
                    with open(fpath, "rb") as bf:
                        sample = bf.read(8192)
                        if b"\x00" in sample:
                            # Binary file, skip
                            continue
                except OSError:
                    continue

                # Read text safely
                try:
                    lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    continue

                for line_idx, line in enumerate(lines, start=1):
                    # Fast check for credentials
                    cred_label = detect_credential(line)
                    if cred_label:
                        # Redact raw secret completely
                        stripped_snippet = self._credential_stripper.strip(line).strip()
                        findings.append({
                            "file": rel_path,
                            "line_number": line_idx,
                            "credential_type": cred_label,
                            "redacted_snippet": stripped_snippet,
                        })

        return {
            "workspace": str(ws_root),
            "files_scanned": files_scanned,
            "leaks_found": len(findings),
            "findings": findings,
        }

    def audit_cve_vulnerabilities(
        self,
        packages: Optional[Dict[str, str]] = None,
        *,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> Dict[str, Any]:
        """Correlate installed software against local CVE vulnerability intelligence."""
        ensure_non_root("SecurityAuditService.audit_cve_vulnerabilities")
        from openjarvis.security.cve_service import VulnerabilityIntelligenceService
        cve_svc = VulnerabilityIntelligenceService()
        return cve_svc.correlate_vulnerabilities(packages, cancellation_token=cancellation_token)

    def detect_security_anomalies(
        self,
        workspace_dir: Optional[Union[str, Path]] = None,
        *,
        auto_establish: bool = False,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> Dict[str, Any]:
        """Detect security anomalies and drift by comparing live state against safe baseline."""
        ensure_non_root("SecurityAuditService.detect_security_anomalies")
        from openjarvis.security.monitoring import SecurityMonitoringService
        mon_svc = SecurityMonitoringService(audit_service=self)
        report = mon_svc.detect_anomalies(
            workspace_dir=workspace_dir,
            auto_establish=auto_establish,
            cancellation_token=cancellation_token,
        )
        return report.to_dict()

    def establish_security_baseline(
        self,
        workspace_dir: Optional[Union[str, Path]] = None,
        *,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> Dict[str, Any]:
        """Capture and persist a new baseline snapshot of current safe system security posture."""
        ensure_non_root("SecurityAuditService.establish_security_baseline")
        from openjarvis.security.monitoring import SecurityMonitoringService
        mon_svc = SecurityMonitoringService(audit_service=self)
        baseline = mon_svc.capture_baseline(
            workspace_dir=workspace_dir,
            save=True,
            cancellation_token=cancellation_token,
        )
        return {
            "success": True,
            "baseline": baseline.to_dict(),
            "message": f"Security baseline recorded at {baseline.timestamp} with posture grade {baseline.posture_grade} ({baseline.posture_score}/100).",
        }

    def generate_hardening_playbook(
        self,
        workspace_dir: Optional[Union[str, Path]] = None,
        *,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> Dict[str, Any]:
        """Generate a structured, actionable security hardening playbook for boss."""
        ensure_non_root("SecurityAuditService.generate_hardening_playbook")
        from openjarvis.security.playbooks import HardeningPlaybookService
        pb_svc = HardeningPlaybookService(audit_service=self)
        playbook = pb_svc.generate_playbook(
            workspace_dir=workspace_dir,
            cancellation_token=cancellation_token,
        )
        return playbook.to_dict()

    def execute_hardening_playbook(
        self,
        playbook_dict: Dict[str, Any],
        workspace_dir: Optional[Union[str, Path]] = None,
        *,
        confirm_callback: Optional[Callable[[str], bool]] = None,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> Dict[str, Any]:
        """Execute approved automated steps in a hardening playbook under human confirmation."""
        ensure_non_root("SecurityAuditService.execute_hardening_playbook")
        from openjarvis.security.playbooks import (
            HardeningPlaybook,
            HardeningPlaybookService,
            PlaybookStatus,
            PlaybookStep,
            PostVerification,
            PreCheck,
            StepStatus,
        )
        pb_svc = HardeningPlaybookService(audit_service=self)

        steps = []
        for s in playbook_dict.get("steps", []):
            pv_dict = s.get("post_verification")
            pv = (
                PostVerification(
                    name=pv_dict.get("name", ""),
                    description=pv_dict.get("description", ""),
                    target=pv_dict.get("target", ""),
                    expected_condition=pv_dict.get("expected_condition", ""),
                )
                if pv_dict
                else None
            )
            pre_checks = [
                PreCheck(
                    name=p.get("name", ""),
                    description=p.get("description", ""),
                    target=p.get("target", ""),
                )
                for p in s.get("pre_checks", [])
            ]
            steps.append(
                PlaybookStep(
                    step_id=s.get("step_id", ""),
                    title=s.get("title", ""),
                    category=s.get("category", ""),
                    severity=s.get("severity", "high"),
                    description=s.get("description", ""),
                    action_type=s.get("action_type", ""),
                    target=s.get("target", ""),
                    command=s.get("command"),
                    automated=bool(s.get("automated", False)),
                    target_mode=int(s["target_mode"], 8) if s.get("target_mode") else None,
                    pre_checks=pre_checks,
                    post_verification=pv,
                    rollback_hint=s.get("rollback_hint"),
                    status=StepStatus(s.get("status", "pending")),
                )
            )

        playbook = HardeningPlaybook(
            playbook_id=playbook_dict.get("playbook_id", ""),
            title=playbook_dict.get("title", ""),
            created_at=playbook_dict.get("created_at", ""),
            workspace=playbook_dict.get("workspace", str(workspace_dir or "")),
            steps=steps,
            status=PlaybookStatus(playbook_dict.get("status", "awaiting_approval")),
            metadata=playbook_dict.get("metadata", {}),
        )

        executed_pb = pb_svc.execute_playbook(
            playbook=playbook,
            workspace_dir=workspace_dir,
            confirm_callback=confirm_callback,
            cancellation_token=cancellation_token,
        )
        return executed_pb.to_dict()

    def investigate_security_incident(
        self,
        indicator_or_query: str,
        workspace_dir: Optional[Union[str, Path]] = None,
        *,
        target_file: Optional[Union[str, Path]] = None,
        target_pid: Optional[int] = None,
        target_port: Optional[int] = None,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> Dict[str, Any]:
        """Investigate a suspected security incident, gather digital evidence, and build a timeline."""
        ensure_non_root("SecurityAuditService.investigate_security_incident")
        from openjarvis.security.forensics import IncidentResponseService
        forensics_svc = IncidentResponseService(audit_service=self)
        report = forensics_svc.assess_incident(
            indicator_or_query=indicator_or_query,
            workspace_dir=workspace_dir,
            target_file=target_file,
            target_pid=target_pid,
            target_port=target_port,
            cancellation_token=cancellation_token,
        )
        return report.to_dict()

    def verify_audit_trail_integrity(
        self,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> Dict[str, Any]:
        """Verify the cryptographic Merkle hash chain and tamper evidence of the audit log."""
        ensure_non_root("SecurityAuditService.verify_audit_trail_integrity")
        from openjarvis.security.compliance import AuditVerificationService

        service = AuditVerificationService()
        res = service.verify_audit_trail(cancellation_token=cancellation_token)
        return res.to_dict()

    def generate_security_compliance_report(
        self,
        workspace_dir: Optional[Union[str, Path]] = None,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> Dict[str, Any]:
        """Generate a structured security compliance report evaluating personal AI baseline controls."""
        ensure_non_root("SecurityAuditService.generate_security_compliance_report")
        from openjarvis.security.compliance import AuditVerificationService

        service = AuditVerificationService()
        report = service.generate_compliance_report(
            workspace_dir=workspace_dir,
            cancellation_token=cancellation_token,
        )
        return report.to_dict()

    def run_full_audit(
        self,
        workspace_dir: Optional[Union[str, Path]] = None,
        *,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> Dict[str, Any]:
        """Perform a comprehensive security audit of network sockets, workspace hygiene, and CVEs."""
        ensure_non_root("SecurityAuditService.run_full_audit")

        ports_report = self.audit_listening_ports()
        perms_report = self.audit_workspace_permissions(
            workspace_dir=workspace_dir,
            cancellation_token=cancellation_token,
        )
        creds_report = self.audit_credential_leaks(
            workspace_dir=workspace_dir,
            cancellation_token=cancellation_token,
        )
        cve_report = self.audit_cve_vulnerabilities(
            cancellation_token=cancellation_token,
        )

        return {
            "ports_audit": ports_report,
            "permissions_audit": perms_report,
            "credentials_audit": creds_report,
            "cve_audit": cve_report,
            "total_issues": (
                len(ports_report.get("warnings", []))
                + perms_report.get("issues_count", 0)
                + creds_report.get("leaks_found", 0)
                + cve_report.get("vulnerable_packages_count", 0)
            ),
        }


__all__ = [
    "KNOWN_RISKY_PORTS",
    "MAX_SCAN_FILES_LIMIT",
    "MAX_SCAN_FILE_BYTES",
    "SCRIPT_EXTENSIONS",
    "SENSITIVE_KEY_EXTENSIONS",
    "SENSITIVE_KEY_NAMES",
    "SecurityAuditService",
]
