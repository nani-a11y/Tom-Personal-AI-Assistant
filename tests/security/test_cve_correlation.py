"""Integration tests for Stage 12.3: Vulnerability Intelligence & CVE Correlation.

Tests:
1. Non-root execution enforcement.
2. Version comparison and affected range matching logic.
3. Local package discovery (importlib.metadata and dpkg parsing).
4. CVE correlation against local vulnerability intelligence database.
5. Prioritized severity reporting and actionable remediation instructions.
6. Safety bridge tool allowlist and execution through TomSecurityAgent.
7. Intent routing to SPECIALIST_SECURITY.
8. Cooperative cancellation via CancellationToken.
9. Orchestrator integration and persona preservation.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from openjarvis.orchestration.agents.security_agent import TomSecurityAgent
from openjarvis.orchestration.orchestrator import TomOrchestrator
from openjarvis.orchestration.router import IntentRouter, IntentType
from openjarvis.orchestration.safety_bridge import (
    AGENT_TOOL_ALLOWLIST,
    verify_specialist_tool_allowed,
)
from openjarvis.security.cve_service import (
    CVEFinding,
    VulnerabilityIntelligenceService,
    compare_versions,
    is_version_affected,
)
from openjarvis.security.types import ThreatLevel
from openjarvis.speech.interruption import CancellationToken


# =========================================================================
# 1. Non-Root Enforcement & Version Matching Tests
# =========================================================================


class TestCVEVersionMatching:
    """Test semver comparison and range evaluation."""

    def test_cve_service_rejects_root(self):
        with patch("openjarvis.security.root_check.is_root_uid", return_value=True):
            with pytest.raises(PermissionError, match="root/superuser privileges is strictly prohibited"):
                VulnerabilityIntelligenceService()

    def test_compare_versions(self):
        assert compare_versions("2.30.0", "2.31.0") == -1
        assert compare_versions("2.31.0", "2.31.0") == 0
        assert compare_versions("2.31.1", "2.31.0") == 1
        assert compare_versions("1.26.17", "1.26.18") == -1
        assert compare_versions("10.3.0", "10.2.0") == 1

    def test_is_version_affected(self):
        # < 2.31.0
        assert is_version_affected("2.30.0", "< 2.31.0") is True
        assert is_version_affected("2.28.1", "< 2.31.0") is True
        assert is_version_affected("2.31.0", "< 2.31.0") is False
        assert is_version_affected("2.32.0", "< 2.31.0") is False

        # Compound range: >= 2.0.0, < 2.0.7
        assert is_version_affected("2.0.4", ">= 2.0.0, < 2.0.7") is True
        assert is_version_affected("1.26.18", ">= 2.0.0, < 2.0.7") is False
        assert is_version_affected("2.0.7", ">= 2.0.0, < 2.0.7") is False


# =========================================================================
# 2. Package Discovery Tests
# =========================================================================


class TestPackageDiscovery:
    """Test discovery of installed packages from importlib and dpkg."""

    def test_discover_installed_python_packages(self):
        service = VulnerabilityIntelligenceService()
        pkgs = service.discover_installed_python_packages()

        assert len(pkgs) > 0
        assert isinstance(pkgs, dict)
        # Standard packages that must exist in this environment
        assert "pytest" in pkgs or "pip" in pkgs

    def test_discover_os_packages_from_synthetic_dpkg(self, tmp_path):
        dpkg_file = tmp_path / "status"
        dpkg_file.write_text(
            "Package: openssh-server\n"
            "Status: install ok installed\n"
            "Version: 8.9p1-3ubuntu0.10\n\n"
            "Package: curl\n"
            "Status: deinstall ok config-files\n"
            "Version: 7.81.0-1\n\n"
            "Package: nginx\n"
            "Status: install ok installed\n"
            "Version: 1.18.0-6ubuntu14.4\n"
        )

        service = VulnerabilityIntelligenceService()
        os_pkgs = service.discover_os_packages(dpkg_status_path=dpkg_file)

        assert "openssh-server" in os_pkgs
        assert os_pkgs["openssh-server"] == "8.9p1-3ubuntu0.10"
        assert "nginx" in os_pkgs
        # curl is deinstalled so should not be listed as installed
        assert "curl" not in os_pkgs

    def test_discover_listening_services(self):
        service = VulnerabilityIntelligenceService()
        with patch("openjarvis.security.audit_service.SecurityAuditService.audit_listening_ports") as mock_ports:
            mock_ports.return_value = {
                "listening_sockets": [
                    {"port": 11434, "process": "ollama", "ip": "127.0.0.1"},
                    {"port": 22, "process": "sshd", "ip": "0.0.0.0"},
                ]
            }
            services = service.discover_listening_services()
            assert "ollama" in services
            assert "openssh-server" in services


# =========================================================================
# 3. CVE Correlation Tests
# =========================================================================


class TestCVECorrelation:
    """Test correlation against local vulnerability intelligence database."""

    def test_ingest_osv_schema_record(self, tmp_path):
        import json
        cache_dir = tmp_path / "cve_cache"
        cache_dir.mkdir()
        cache_file = cache_dir / "cve_advisories.json"

        osv_record = [
            {
                "id": "GHSA-custom-1234",
                "aliases": ["CVE-2025-99999"],
                "summary": "Critical arbitrary code execution in demo-library",
                "database_specific": {"severity": "CRITICAL"},
                "affected": [
                    {
                        "package": {"name": "demo-library", "ecosystem": "PyPI"},
                        "ranges": [
                            {"type": "ECOSYSTEM", "events": [{"introduced": "0"}, {"fixed": "3.0.0"}]}
                        ],
                    }
                ],
            }
        ]
        cache_file.write_text(json.dumps(osv_record))

        service = VulnerabilityIntelligenceService(cache_dir=cache_dir)
        report = service.correlate_vulnerabilities(packages={"demo-library": "2.5.0"})

        assert report["vulnerable_packages_count"] == 1
        finding = report["cve_findings"][0]
        assert finding["cve_id"] == "CVE-2025-99999"
        assert finding["severity"] == "critical"
        assert finding["fixed_version"] == "3.0.0"

    def test_correlate_auto_discovery(self):
        service = VulnerabilityIntelligenceService()
        report = service.correlate_vulnerabilities()
        assert report["total_packages_checked"] > 0
        assert "summary" in report

    def test_correlate_vulnerable_packages(self):
        service = VulnerabilityIntelligenceService()
        test_inventory = {
            "requests": "2.28.1",  # CVE-2023-32681 (< 2.31.0, High)
            "urllib3": "1.26.17",  # CVE-2023-45803 (< 1.26.18, Medium)
            "safe-pkg": "1.0.0",
        }

        report = service.correlate_vulnerabilities(packages=test_inventory)

        assert report["vulnerable_packages_count"] == 2
        findings = report["cve_findings"]
        cve_ids = [f["cve_id"] for f in findings]
        assert "CVE-2023-32681" in cve_ids
        assert "CVE-2023-45803" in cve_ids

        # Verify remediation instructions provided
        req_finding = next(f for f in findings if f["cve_id"] == "CVE-2023-32681")
        assert "pip install --upgrade requests>=2.31.0" in req_finding["remediation"]

    def test_correlate_clean_packages(self):
        service = VulnerabilityIntelligenceService()
        clean_inventory = {
            "requests": "2.32.3",
            "urllib3": "2.2.2",
            "jinja2": "3.1.4",
        }

        report = service.correlate_vulnerabilities(packages=clean_inventory)

        assert report["vulnerable_packages_count"] == 0
        assert len(report["cve_findings"]) == 0
        assert "No known vulnerable packages detected" in report["summary"]

    def test_cancellation_during_correlation(self):
        cancel_token = CancellationToken()
        cancel_token.cancel()

        service = VulnerabilityIntelligenceService()
        report = service.correlate_vulnerabilities(
            packages={"requests": "2.28.0"},
            cancellation_token=cancel_token,
        )

        assert report["vulnerable_packages_count"] == 0
        assert "cancelled" in report["summary"].lower()


# =========================================================================
# 4. Tool & Safety Bridge Tests
# =========================================================================


class TestCVEToolExecution:
    """Verify tool execution via safety bridge and TomSecurityAgent."""

    def test_safety_bridge_allows_cve_tool(self):
        assert "cve_vulnerability_scan" in AGENT_TOOL_ALLOWLIST["security"]
        allowed, reason, _ = verify_specialist_tool_allowed(
            agent_name="security",
            tool_name="cve_vulnerability_scan",
            tool_args={},
        )
        assert allowed is True

    def test_agent_executes_cve_tool(self):
        agent = TomSecurityAgent()
        res = agent._execute_tool("cve_vulnerability_scan", {})

        assert res.success is True
        assert "Vulnerability Intelligence Report:" in res.content

    def test_execute_security_task_direct_cve_query(self):
        agent = TomSecurityAgent()
        response = agent.execute_security_task("scan for known package cves and vulnerabilities")

        assert "vulnerability intelligence" in response.lower()
        assert "boss" in response.lower()


# =========================================================================
# 5. Routing & Orchestrator Tests
# =========================================================================


class TestCVERoutingAndOrchestrator:
    """Verify intent router classifies CVE queries and orchestrator status."""

    def setup_method(self):
        self.router = IntentRouter()

    @pytest.mark.parametrize(
        "query",
        [
            "scan for cves",
            "check known vulnerabilities in my packages",
            "run a cve correlation",
            "vulnerability intelligence report",
            "are any of my packages vulnerable",
        ],
    )
    def test_routing_to_specialist_security(self, query):
        intent, detail = self.router.classify(query)
        assert intent == IntentType.SPECIALIST_SECURITY
        assert detail != ""

    def test_orchestrator_status_includes_cve_tool(self):
        orchestrator = TomOrchestrator()
        statuses = orchestrator.get_agents_status()
        sec = next(s for s in statuses if s["name"] == "security")
        assert "cve_vulnerability_scan" in sec["tools"]

    def test_orchestrator_dispatches_cve_query(self):
        mock_engine = MagicMock()
        mock_engine.generate.return_value = {
            "content": "FINAL_ANSWER: I ran a CVE correlation scan on your installed dependencies, boss. No critical advisories found."
        }
        orchestrator = TomOrchestrator(engine=mock_engine)

        delivered_acks = []
        res = orchestrator.process_query(
            "check for known package vulnerabilities",
            on_ack=lambda a: delivered_acks.append(a),
        )

        assert any("Auditing system security" in a for a in delivered_acks)
        assert "boss" in res.lower()
