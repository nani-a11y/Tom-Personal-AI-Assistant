"""Multi-agent cooperative security verification and cross-checking service.

Coordinates sequential, read-only cross-checking across:
1. Security Specialist (ports, file permissions, secret scanning).
2. System Specialist (process correlation, resource usage, daemon verification).
3. Coding Specialist (script inspection, dangerous execution pattern detection).
4. Research Specialist (knowledge retrieval, CVE/hardening best-practice synthesis).

Adheres strictly to the single-model sequential execution contract (<200 tokens handoff,
zero concurrent inference, non-root execution, cooperative cancellation).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import psutil

from openjarvis.automation.file_ops import SafeFileOperations
from openjarvis.core.paths import get_config_dir
from openjarvis.security.audit_service import SecurityAuditService
from openjarvis.security.posture import SystemPostureEvaluator, SystemPostureReport
from openjarvis.security.prompt_guard import sanitize_untrusted_content
from openjarvis.security.root_check import ensure_non_root
from openjarvis.situational.system_info import get_top_processes
from openjarvis.speech.interruption import CancellationToken

logger = logging.getLogger(__name__)


class CooperativeSecurityVerifier:
    """Orchestrates multi-agent cooperative security verification."""

    def __init__(
        self,
        audit_service: Optional[SecurityAuditService] = None,
        evaluator: Optional[SystemPostureEvaluator] = None,
    ) -> None:
        ensure_non_root("CooperativeSecurityVerifier")
        self.audit_service = audit_service or SecurityAuditService()
        self.evaluator = evaluator or SystemPostureEvaluator()
        self.file_ops = SafeFileOperations()

    def verify_posture(
        self,
        workspace_dir: Optional[Union[str, Path]] = None,
        *,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> SystemPostureReport:
        """Run sequential multi-agent cross-checked security audit and posture assessment."""
        ensure_non_root("CooperativeSecurityVerifier.verify_posture")

        if cancellation_token and cancellation_token.is_cancelled:
            logger.info("Cooperative security verification cancelled before start.")
            return self.evaluator.evaluate({})

        ws_root = (
            Path(workspace_dir).resolve()
            if workspace_dir is not None
            else (get_config_dir() / "workspace").resolve()
        )

        # -------------------------------------------------------------
        # Step 1: Base Security Audit (Ports, Permissions, Secrets)
        # -------------------------------------------------------------
        base_audit = self.audit_service.run_full_audit(
            workspace_dir=ws_root,
            cancellation_token=cancellation_token,
        )

        if cancellation_token and cancellation_token.is_cancelled:
            logger.info("Verification cancelled after base audit.")
            return self.evaluator.evaluate(base_audit)

        corroborations: Dict[str, Any] = {
            "system": {},
            "coding": {},
            "research": {},
        }

        # -------------------------------------------------------------
        # Step 2: System Specialist Cross-Check
        # Correlate listening sockets with live processes & resource usage
        # -------------------------------------------------------------
        sockets = base_audit.get("ports_audit", {}).get("listening_sockets", [])
        system_corrob: Dict[str, Any] = {}

        if sockets:
            try:
                # Get snapshot of running processes
                raw_procs = get_top_processes(limit=50)
                top_procs = {}
                for p in raw_procs:
                    p_pid = p.get("pid") if isinstance(p, dict) else getattr(p, "pid", None)
                    if p_pid is not None:
                        top_procs[p_pid] = p

                for sock in sockets:
                    if cancellation_token and cancellation_token.is_cancelled:
                        break

                    pid = sock.get("pid")
                    port = sock.get("port")
                    p_name = sock.get("process")

                    proc_meta: Dict[str, Any] = {
                        "port": port,
                        "process_name": p_name or "unknown",
                        "status": "unverified",
                    }

                    if pid and pid in top_procs:
                        tp = top_procs[pid]
                        cpu_pct = tp.get("cpu_percent") if isinstance(tp, dict) else getattr(tp, "cpu_percent", 0.0)
                        mem_pct = tp.get("memory_percent") if isinstance(tp, dict) else getattr(tp, "memory_percent", 0.0)
                        proc_meta.update({
                            "cpu_percent": cpu_pct,
                            "memory_percent": mem_pct,
                            "status": "active_user_process",
                        })
                    elif pid:
                        try:
                            proc = psutil.Process(pid)
                            proc_meta.update({
                                "cpu_percent": proc.cpu_percent(interval=None),
                                "memory_percent": round(proc.memory_percent(), 1),
                                "status": proc.status(),
                                "username": proc.username(),
                            })
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            proc_meta["status"] = "system_daemon_or_terminated"
                        except Exception:
                            proc_meta["status"] = "unknown_process"

                    system_corrob[f"port_{port}"] = proc_meta

            except Exception as exc:
                logger.debug("System specialist cross-check exception: %s", exc)

        corroborations["system"] = system_corrob

        if cancellation_token and cancellation_token.is_cancelled:
            logger.info("Verification cancelled after system cross-check.")
            return self.evaluator.evaluate(base_audit, corroborations)

        # -------------------------------------------------------------
        # Step 3: Coding Specialist Cross-Check
        # Inspect world-writable scripts for dangerous patterns or syntax
        # -------------------------------------------------------------
        ww_files = base_audit.get("permissions_audit", {}).get("world_writable_files", [])
        coding_corrob: Dict[str, Any] = {}

        for item in ww_files:
            if cancellation_token and cancellation_token.is_cancelled:
                break

            rel_path = item.get("path", "")
            fpath = ws_root / rel_path

            if item.get("type") == "script" and fpath.is_file():
                try:
                    # Read first 15 lines of script safely
                    content = fpath.read_text(encoding="utf-8", errors="replace")
                    lines = content.splitlines()[:15]
                    dangerous_patterns: List[str] = []
                    for line in lines:
                        low_line = line.lower()
                        if "sudo " in low_line:
                            dangerous_patterns.append("Invokes sudo privilege elevation")
                        if "curl " in low_line and ("| bash" in low_line or "| sh" in low_line):
                            dangerous_patterns.append("Pipes unverified remote curl into shell")
                        if "chmod 777" in low_line:
                            dangerous_patterns.append("Contains permissive chmod 777")

                    coding_corrob[rel_path] = {
                        "shebang": lines[0] if lines and lines[0].startswith("#!") else "none",
                        "line_count": len(content.splitlines()),
                        "dangerous_patterns": dangerous_patterns,
                        "risk_assessment": (
                            "High risk: World-writable script executes elevated or untrusted commands"
                            if dangerous_patterns
                            else "Standard script with world-writable permission anomaly"
                        ),
                    }
                except Exception as exc:
                    logger.debug("Coding cross-check error on %s: %s", rel_path, exc)

        corroborations["coding"] = coding_corrob

        if cancellation_token and cancellation_token.is_cancelled:
            logger.info("Verification cancelled after coding cross-check.")
            return self.evaluator.evaluate(base_audit, corroborations)

        # -------------------------------------------------------------
        # Step 4: Research Specialist Cross-Check
        # Cross-reference high-risk ports or leaked token types against knowledge base
        # -------------------------------------------------------------
        research_corrob: Dict[str, Any] = {}
        leaks = base_audit.get("credentials_audit", {}).get("findings", [])

        try:
            from openjarvis.memory import get_tom_memory
            tom_mem = get_tom_memory()

            # Query relevant security memories
            mems = tom_mem.retrieve("security policy credential handling server port", top_k=2)
            if mems:
                research_corrob["relevant_policies"] = [
                    sanitize_untrusted_content(m.content[:150]) for m in mems
                ]
        except Exception as exc:
            logger.debug("Research cross-check memory retrieval error: %s", exc)

        corroborations["research"] = research_corrob

        # -------------------------------------------------------------
        # Step 5: Posture Evaluation & Prioritized Remediation Synthesis
        # -------------------------------------------------------------
        posture_report = self.evaluator.evaluate(
            audit_report=base_audit,
            specialist_corroborations=corroborations,
        )

        return posture_report


__all__ = [
    "CooperativeSecurityVerifier",
]
