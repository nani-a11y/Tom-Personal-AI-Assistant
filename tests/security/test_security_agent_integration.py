"""Comprehensive integration tests for TomSecurityAgent and SecurityAuditService.

Tests:
1. Routing (IntentRouter classifying security intents correctly).
2. Non-root enforcement (ensure_non_root guarding service and agent).
3. Listening socket discovery (parsing /proc/net/tcp, /proc/net/tcp6, public/local classification).
4. Permission anomalies (world-writable scripts/files, sensitive private keys with loose permissions).
5. Symlink escape protection (refusing and blocking links escaping workspace sandbox).
6. Credential leakage detection and zero raw-secret exposure (all matched secrets redacted).
7. Rejection of destructive actions (file_write, command_exec, chmod, etc. rejected by safety bridge).
8. TomOrchestrator lifecycle, agent status, and query dispatch.
9. Cooperative cancellation handling.
"""

from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest

from openjarvis.core.types import Message, Role
from openjarvis.orchestration.agents.security_agent import (
    SECURITY_SPECIALIST_PROMPT,
    TomSecurityAgent,
)
from openjarvis.orchestration.orchestrator import TomOrchestrator
from openjarvis.orchestration.router import IntentRouter, IntentType
from openjarvis.orchestration.safety_bridge import (
    AGENT_TOOL_ALLOWLIST,
    verify_specialist_tool_allowed,
)
from openjarvis.security.audit_service import SecurityAuditService
from openjarvis.security.credential_stripper import CredentialStripper
from openjarvis.speech.interruption import CancellationToken


# =========================================================================
# 1. Non-Root Enforcement Tests
# =========================================================================


class TestNonRootEnforcement:
    """Verify UID 0 (root) execution is rejected by service and agent."""

    def test_audit_service_rejects_root(self):
        with patch("openjarvis.security.root_check.is_root_uid", return_value=True):
            with pytest.raises(PermissionError, match="root/superuser privileges is strictly prohibited"):
                SecurityAuditService()

    def test_security_agent_rejects_root_on_init(self):
        with patch("openjarvis.security.root_check.is_root_uid", return_value=True):
            with pytest.raises(PermissionError, match="root/superuser privileges is strictly prohibited"):
                TomSecurityAgent()

    def test_security_agent_tool_exec_rejects_root(self):
        agent = TomSecurityAgent()
        with patch("openjarvis.security.root_check.is_root_uid", return_value=True):
            with pytest.raises(PermissionError, match="root/superuser privileges is strictly prohibited"):
                agent._execute_tool("system_security_audit", {})


# =========================================================================
# 2. Socket Discovery & Inspection Tests
# =========================================================================


class TestSocketDiscovery:
    """Verify /proc/net/tcp and /proc/net/tcp6 parsing, classification, and warnings."""

    SAMPLE_TCP_CONTENT = """  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode
   0: 0100007F:A775 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 28786 2 00000000e8516ba0 100 0 0 10 0
   1: 00000000:1F90 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 20609 1 00000000de886162 100 0 0 10 0
   2: 0100007F:2CAA 00000000:0000 0A 00000000:00000000 00:00000000 00000000   997        0 15140 2 00000000020918c2 100 0 0 10 0
   3: 850C4E0A:B1BC 15271268:01BB 01 00000000:00000000 02:00000173 00000000  1000        0 463910 2 00000000db192026 22 4 31 10 -1
"""

    SAMPLE_TCP6_CONTENT = """  sl  local_address                         remote_address                        st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode
   0: 00000000000000000000000001000000:1F90 00000000000000000000000000000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 28786 2
   1: 00000000000000000000000000000000:2CD8 00000000000000000000000000000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 28787 2
"""

    def test_parse_proc_net_ipv4(self, tmp_path):
        tcp_file = tmp_path / "tcp"
        tcp_file.write_text(self.SAMPLE_TCP_CONTENT)

        service = SecurityAuditService()
        report = service.audit_listening_ports(
            proc_net_tcp_path=tcp_file,
            proc_net_tcp6_path=tmp_path / "nonexistent",
            use_ss_fallback=False,
        )

        assert report["total_listening"] == 3  # entry 3 is st=01 (established), so skipped
        assert report["local_listeners"] == 2  # 127.0.0.1:42869, 127.0.0.1:11434 (0x2CAA)
        assert report["public_listeners"] == 1  # 0.0.0.0:8080 (0x1F90)
        assert any("Port 8080" in w and "all network interfaces" in w for w in report["warnings"])

    def test_parse_proc_net_ipv6(self, tmp_path):
        tcp6_file = tmp_path / "tcp6"
        tcp6_file.write_text(self.SAMPLE_TCP6_CONTENT)

        service = SecurityAuditService()
        report = service.audit_listening_ports(
            proc_net_tcp_path=tmp_path / "nonexistent",
            proc_net_tcp6_path=tcp6_file,
            use_ss_fallback=False,
        )

        assert report["total_listening"] == 2
        assert report["local_listeners"] == 1  # ::1
        assert report["public_listeners"] == 1  # :: (wildcard)

    def test_enrichment_with_mocked_ss(self, tmp_path):
        tcp_file = tmp_path / "tcp"
        tcp_file.write_text(self.SAMPLE_TCP_CONTENT)

        service = SecurityAuditService()
        mock_ss_out = (
            "State  Recv-Q Send-Q Local Address:Port Peer Address:Port Process\n"
            'LISTEN 0      4096   127.0.0.1:42869    0.0.0.0:*        users:(("lang_server",pid=1234,fd=5))\n'
        )

        with patch("shutil.which", return_value="/bin/ss"):
            with patch("subprocess.run") as mock_run:
                mock_run.return_value = MagicMock(returncode=0, stdout=mock_ss_out)
                report = service.audit_listening_ports(
                    proc_net_tcp_path=tcp_file,
                    proc_net_tcp6_path=tmp_path / "nonexistent",
                    use_ss_fallback=True,
                )

        sock_42869 = next(s for s in report["listening_sockets"] if s["port"] == 42869)
        assert sock_42869["process"] == "lang_server"
        assert sock_42869["pid"] == 1234


# =========================================================================
# 3. Workspace Permission & Hygiene Tests
# =========================================================================


class TestWorkspacePermissions:
    """Verify detection of world-writable scripts, exposed keys, and safe files."""

    def test_detect_world_writable_script(self, tmp_path):
        ws = tmp_path / "workspace"
        ws.mkdir()

        # World-writable script
        script = ws / "deploy.sh"
        script.write_text("#!/bin/bash\necho hello\n")
        script.chmod(0o777)

        # Normal script (not world-writable)
        safe_script = ws / "safe.py"
        safe_script.write_text("print('safe')\n")
        safe_script.chmod(0o755)

        service = SecurityAuditService()
        report = service.audit_workspace_permissions(ws)

        assert report["issues_count"] >= 1
        ww_paths = [item["path"] for item in report["world_writable_files"]]
        assert "deploy.sh" in ww_paths
        assert "safe.py" not in ww_paths

    def test_detect_exposed_private_keys(self, tmp_path):
        ws = tmp_path / "workspace"
        ws.mkdir()

        # Insecure private key (0644 - readable by others)
        key_file = ws / "id_rsa"
        key_file.write_text("-----BEGIN OPENSSH PRIVATE KEY-----\nfake\n-----END OPENSSH PRIVATE KEY-----\n")
        key_file.chmod(0o644)

        # Secure private key (0600 - user only)
        safe_key = ws / "id_ed25519"
        safe_key.write_text("-----BEGIN OPENSSH PRIVATE KEY-----\nsafe\n-----END OPENSSH PRIVATE KEY-----\n")
        safe_key.chmod(0o600)

        # Insecure .env file
        env_file = ws / ".env"
        env_file.write_text("DATABASE_URL=sqlite:///db.sqlite3\n")
        env_file.chmod(0o666)

        service = SecurityAuditService()
        report = service.audit_workspace_permissions(ws)

        exp_paths = [item["path"] for item in report["exposed_private_keys"]]
        assert "id_rsa" in exp_paths
        assert ".env" in exp_paths
        assert "id_ed25519" not in exp_paths


# =========================================================================
# 4. Symlink Protection Tests
# =========================================================================


class TestSymlinkProtection:
    """Verify symlinks pointing outside workspace sandbox are detected and blocked."""

    def test_symlink_escape_blocked(self, tmp_path):
        ws = tmp_path / "workspace"
        ws.mkdir()

        outside_secret = tmp_path / "outside_secret.txt"
        outside_secret.write_text("confidential outside data\n")

        # Create symlink pointing outside
        escape_link = ws / "outside_link.txt"
        os.symlink(outside_secret, escape_link)

        service = SecurityAuditService()
        report = service.audit_workspace_permissions(ws)

        escapes = report["symlink_escapes"]
        assert len(escapes) == 1
        assert escapes[0]["path"] == "outside_link.txt"
        assert "escapes configured workspace boundary" in escapes[0]["risk"]

    def test_internal_symlink_allowed(self, tmp_path):
        ws = tmp_path / "workspace"
        ws.mkdir()

        internal_file = ws / "target.txt"
        internal_file.write_text("internal content\n")
        internal_file.chmod(0o600)

        link = ws / "internal_link.txt"
        os.symlink(internal_file, link)

        service = SecurityAuditService()
        report = service.audit_workspace_permissions(ws)

        assert len(report["symlink_escapes"]) == 0


# =========================================================================
# 5. Credential Leak Scanning & Secret Redaction Tests
# =========================================================================


class TestCredentialLeakScanning:
    """Verify secrets are detected and raw secret values are NEVER exposed in outputs."""

    def test_credential_leak_redaction(self, tmp_path):
        ws = tmp_path / "workspace"
        ws.mkdir()

        # File containing high-entropy real-looking API keys
        raw_secret_key = "sk-ant-api03-abcdef123456789012345678"
        raw_gh_token = "ghp_123456789012345678901234567890123456"

        source_code = ws / "config.py"
        source_code.write_text(
            f"ANTHROPIC_KEY = '{raw_secret_key}'\n"
            f"GITHUB_PAT = '{raw_gh_token}'\n"
            "NORMAL_VAR = 42\n"
        )

        service = SecurityAuditService()
        report = service.audit_credential_leaks(ws)

        assert report["leaks_found"] == 2
        for finding in report["findings"]:
            # MANDATORY INVARIANT: Raw secret must NEVER appear in output
            assert raw_secret_key not in finding["redacted_snippet"]
            assert raw_gh_token not in finding["redacted_snippet"]
            assert "[REDACTED:" in finding["redacted_snippet"]

    def test_skip_large_files_and_binaries(self, tmp_path):
        ws = tmp_path / "workspace"
        ws.mkdir()

        # Binary file with null bytes
        bin_file = ws / "model.bin"
        bin_file.write_bytes(b"\x00\x01\x02sk-ant-testsecret1234567890\x00")

        # Large file (>1 MB)
        large_file = ws / "big_dump.txt"
        large_file.write_text("x" * (1024 * 1024 + 50))

        service = SecurityAuditService()
        report = service.audit_credential_leaks(ws)

        # Neither should produce leak findings
        assert report["leaks_found"] == 0


# =========================================================================
# 6. Rejection of Destructive Actions & Safety Bridge Tests
# =========================================================================


class TestDestructiveActionRejection:
    """Verify security agent is strictly read-only and cannot mutate system state."""

    def test_allowlist_contents(self):
        assert "security" in AGENT_TOOL_ALLOWLIST
        assert AGENT_TOOL_ALLOWLIST["security"] >= frozenset({
            "system_security_audit",
            "workspace_permission_check",
        })

    def test_rejection_of_file_write(self):
        allowed, reason, _ = verify_specialist_tool_allowed(
            agent_name="security",
            tool_name="file_write",
            tool_args={"path": "test.txt", "content": "data"},
        )
        assert allowed is False
        assert "not permitted to use tool 'file_write'" in reason or "strictly read-only" in reason

    def test_rejection_of_command_exec(self):
        allowed, reason, _ = verify_specialist_tool_allowed(
            agent_name="security",
            tool_name="command_exec",
            tool_args={"command": "chmod 777 test.sh"},
        )
        assert allowed is False

    def test_security_agent_execute_tool_policy_denial(self):
        agent = TomSecurityAgent()
        res = agent._execute_tool("command_exec", {"command": "rm -rf /"})
        assert res.success is False
        assert "[Security Policy Denied]" in res.content


# =========================================================================
# 7. Routing Tests
# =========================================================================


class TestSecurityRouting:
    """Verify IntentRouter routes security requests to SPECIALIST_SECURITY."""

    def setup_method(self):
        self.router = IntentRouter()

    @pytest.mark.parametrize(
        "query",
        [
            "audit listening ports",
            "what ports are open on this machine",
            "check open ports",
            "list listening sockets",
            "run a security audit",
            "check system security and hardening",
            "scan system for vulnerabilities",
            "check workspace permissions",
            "find world-writable scripts",
            "check for exposed private keys",
            "scan for leaked credentials in workspace",
        ],
    )
    def test_routes_to_specialist_security(self, query):
        intent, detail = self.router.classify(query)
        assert intent == IntentType.SPECIALIST_SECURITY
        assert detail != ""

    def test_ambiguous_security_query(self):
        intent, clarification = self.router.classify("check security")
        assert intent == IntentType.AMBIGUOUS
        assert "audit open listening ports" in clarification or "boss" in clarification


# =========================================================================
# 8. TomOrchestrator Lifecycle & Status Tests
# =========================================================================


class TestOrchestratorIntegration:
    """Verify TomOrchestrator lifecycle, agent status, and sequential query dispatch."""

    def test_orchestrator_agent_status_includes_security(self):
        orchestrator = TomOrchestrator()
        statuses = orchestrator.get_agents_status()
        sec_status = next((s for s in statuses if s["name"] == "security"), None)
        assert sec_status is not None
        assert sec_status["role"] == "Local Vulnerability Scanning & System Hardening Specialist"
        assert "system_security_audit" in sec_status["tools"]
        assert "workspace_permission_check" in sec_status["tools"]

    def test_orchestrator_delegation_to_security(self):
        mock_engine = MagicMock()
        mock_engine.generate.return_value = {
            "content": "FINAL_ANSWER: I inspected the system and found no critical open ports, boss."
        }
        orchestrator = TomOrchestrator(engine=mock_engine)

        delivered_acks = []
        res = orchestrator.process_query(
            "audit listening ports on my machine",
            on_ack=lambda ack: delivered_acks.append(ack),
        )

        assert any("Auditing system security" in a for a in delivered_acks)
        assert "boss" in res.lower()

    def test_cooperative_cancellation_in_orchestrator(self):
        cancel_token = CancellationToken()
        cancel_token.cancel()

        orchestrator = TomOrchestrator()
        res = orchestrator.process_query(
            "run a security audit on the system",
            cancellation_token=cancel_token,
        )
        assert "Cancelled, boss." in res


# =========================================================================
# 9. Security Agent Tool Execution Tests
# =========================================================================


class TestSecurityAgentToolExecution:
    """Verify tool execution within TomSecurityAgent."""

    def test_system_security_audit_tool(self, tmp_path):
        tcp_file = tmp_path / "tcp"
        tcp_file.write_text(TestSocketDiscovery.SAMPLE_TCP_CONTENT)

        service = SecurityAuditService()
        agent = TomSecurityAgent(audit_service=service)

        with patch.object(service, "audit_listening_ports") as mock_audit:
            mock_audit.return_value = {
                "total_listening": 1,
                "public_listeners": 1,
                "local_listeners": 0,
                "warnings": ["Port 8080 is exposed publicly."],
                "listening_sockets": [{"proto": "tcp", "ip": "0.0.0.0", "port": 8080, "scope": "wildcard", "warning": "exposed"}],
            }
            res = agent._execute_tool("system_security_audit", {})

        assert res.success is True
        assert "Total listening ports: 1" in res.content
        assert "Port 8080 is exposed publicly." in res.content

    def test_workspace_permission_check_tool(self, tmp_path):
        ws = tmp_path / "workspace"
        ws.mkdir()
        key_file = ws / "id_rsa"
        key_file.write_text("-----BEGIN RSA PRIVATE KEY-----\nkey\n-----END RSA PRIVATE KEY-----\n")
        key_file.chmod(0o644)

        service = SecurityAuditService()
        agent = TomSecurityAgent(audit_service=service)

        res = agent._execute_tool("workspace_permission_check", {"path": str(ws)})
        assert res.success is True
        assert "id_rsa" in res.content
        assert "Recommend 0600" in res.content
