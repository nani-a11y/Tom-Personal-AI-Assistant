"""Focused regression test suite for Tom's compound browser-search automation.

Verifies:
1. Intent Routing: compound browser search commands route to SPECIALIST_DESKTOP.
2. Semantic Parsing: browser and search query are parsed separately into BROWSER_SEARCH.
3. Three Major Browsers: Chrome, Firefox, Brave supported seamlessly.
4. URL Encoding & Safety: queries encoded via urllib.parse.quote_plus; arbitrary URL injection prevented.
5. Process Launch & Verification: verified launch via SafeAppLauncher with validated arguments (never shell=True).
6. Honest Status Reporting: reports live process PID and transparently notes page-load verification unavailability.
7. Malformed Query Handling: empty/whitespace queries cleanly prompt for clarification.
8. Security Boundaries: non-allowlisted browsers rejected; boolean confirmation tokens strictly refused.
9. Single-App Preservation: simple launch commands ('Open chrome') remain untouched.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
import urllib.parse
from pathlib import Path
from unittest.mock import MagicMock, patch

from openjarvis.automation.permissions import PermissionManager
from openjarvis.desktop.app_launcher import (
    DEFAULT_ALLOWED_APPS,
    APP_ALIASES,
    AppLaunchPolicy,
    AppLaunchRequest,
    SafeAppLauncher,
)
from openjarvis.desktop.models import (
    BooleanConfirmationRejectedError,
    DesktopActionRequest,
    DesktopActionType,
)
from openjarvis.desktop.permissions import DesktopAuthorizationGate
from openjarvis.orchestration.agents.desktop_agent import (
    DesktopActionCategory,
    TomDesktopAgent,
)
from openjarvis.orchestration.orchestrator import TomOrchestrator
from openjarvis.orchestration.router import IntentRouter, IntentType
from openjarvis.tools.approval_store import ApprovalStore


class TestBrowserSearchAutomation(unittest.TestCase):
    """Test suite for compound browser search automation."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="tom_browser_search_test_")
        self.db_path = os.path.join(self.temp_dir, "approvals.db")
        self.approval_store = ApprovalStore(db_path=self.db_path)
        self.perm_mgr = PermissionManager(approval_store=self.approval_store)
        self.auth_gate = DesktopAuthorizationGate(
            permission_manager=self.perm_mgr,
            approval_store=self.approval_store,
        )
        self.router = IntentRouter()

        self.bin_dir = Path(self.temp_dir) / "bin"
        self.bin_dir.mkdir(parents=True, exist_ok=True)

        self.dummy_chrome = self.bin_dir / "google-chrome"
        self.dummy_chrome.write_text("#!/bin/sh\nexit 0\n")
        self.dummy_chrome.chmod(0o755)

        self.dummy_firefox = self.bin_dir / "firefox"
        self.dummy_firefox.write_text("#!/bin/sh\nexit 0\n")
        self.dummy_firefox.chmod(0o755)

        self.dummy_brave = self.bin_dir / "brave-browser"
        self.dummy_brave.write_text("#!/bin/sh\nexit 0\n")
        self.dummy_brave.chmod(0o755)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # 1. Intent Routing Tests
    # -------------------------------------------------------------------------

    def test_intent_routing_compound_browser_searches(self) -> None:
        """Verify compound browser searches route to SPECIALIST_DESKTOP."""
        test_queries = [
            "Open Chrome and search for kettle",
            "Open Chrome and do a search for kettle",
            "Open Chrome and a search for kettle",
            "Open chrome and a search for kitill.",
            "Search for kettle using Chrome",
            "Search for Python tutorials in Firefox",
            "Open Brave and search for cybersecurity",
            "Open Chrome and search for kettle.",
            "Search for Python tutorials in Firefox!",
            "Open Brave and search for cybersecurity?",
            "launch chrome and search for AI agents",
            "search for local weather in brave",
            "look up documentation in firefox",
        ]
        for query in test_queries:
            intent, _ = self.router.classify(query)
            self.assertEqual(
                intent,
                IntentType.SPECIALIST_DESKTOP,
                f"Query '{query}' was expected to route to SPECIALIST_DESKTOP, got {intent}",
            )

    # -------------------------------------------------------------------------
    # 2. Semantic Parsing Tests
    # -------------------------------------------------------------------------

    def test_semantic_parsing_browser_and_query_separation(self) -> None:
        """Verify browser and search query are cleanly separated without greedy capture."""
        agent = TomDesktopAgent(auth_gate=self.auth_gate)

        cases = [
            ("Open Chrome and search for kettle", "chrome", "kettle"),
            ("Open Chrome and do a search for X", "chrome", "X"),
            ("Open Chrome and a search for X", "chrome", "X"),
            ("Search for X using Chrome", "chrome", "X"),
            ("Open chrome and a search for kitill.", "chrome", "kitill"),
            ("Search for Python tutorials in Firefox", "firefox", "Python tutorials"),
            ("Open Brave and search for cybersecurity", "brave", "cybersecurity"),
            ("open google-chrome and search for quantum computing", "google-chrome", "quantum computing"),
            ("search for best restaurants in brave", "brave", "best restaurants"),
            ("Open Firefox and look up rust async", "firefox", "rust async"),
        ]

        for query, expected_app, expected_query in cases:
            cat, params = agent.classify_request(query)
            self.assertEqual(
                cat,
                DesktopActionCategory.BROWSER_SEARCH,
                f"Expected BROWSER_SEARCH for '{query}', got {cat}",
            )
            self.assertEqual(params.get("app_id"), expected_app)
            self.assertEqual(params.get("query"), expected_query)

    def test_semantic_parsing_malformed_empty_queries(self) -> None:
        """Verify empty or missing search queries are categorized as AMBIGUOUS."""
        agent = TomDesktopAgent(auth_gate=self.auth_gate)
        malformed = [
            "Open Chrome and search for ",
            "Open Chrome and search for",
            "Open Chrome and search",
            "Search for in Firefox",
            "Search in Firefox",
            "Search for   in Brave",
        ]
        for q in malformed:
            cat, params = agent.classify_request(q)
            self.assertEqual(
                cat,
                DesktopActionCategory.AMBIGUOUS,
                f"Expected AMBIGUOUS for malformed query '{q}', got {cat}",
            )
            self.assertIn("clarification", params)

    # -------------------------------------------------------------------------
    # 3. Allowlist & Alias Verification for All Three Browsers
    # -------------------------------------------------------------------------

    def test_browser_allowlist_and_aliases(self) -> None:
        """Verify Chrome, Firefox, and Brave are approved non-sensitive applications."""
        launcher = SafeAppLauncher()
        for browser in ("chrome", "google-chrome", "firefox", "brave", "brave-browser"):
            self.assertTrue(launcher.is_app_allowed(browser), f"Browser '{browser}' should be allowed")

    # -------------------------------------------------------------------------
    # 4. URL Encoding & Safety Checks
    # -------------------------------------------------------------------------

    def test_url_encoding_special_characters(self) -> None:
        """Verify query characters are encoded with quote_plus and safely validated."""
        launcher = SafeAppLauncher()
        tricky_queries = [
            ("Python & AI", "Python+%26+AI"),
            ("c++ templates", "c%2B%2B+templates"),
            ("kettle; rm -rf /", "kettle%3B+rm+-rf+%2F"),
            ("$(whoami)", "%24%28whoami%29"),
            ("`id`", "%60id%60"),
            ("<script>alert(1)</script>", "%3Cscript%3Ealert%281%29%3C%2Fscript%3E"),
            ("file:///etc/passwd", "file%3A%2F%2F%2Fetc%2Fpasswd"),
        ]

        for raw_q, expected_enc in tricky_queries:
            enc = urllib.parse.quote_plus(raw_q)
            self.assertEqual(enc, expected_enc)
            url = f"https://www.google.com/search?q={enc}"
            validated = launcher.validate_arguments([url])
            self.assertEqual(validated, [url])
            self.assertNotIn(";", url)
            self.assertNotIn("`", url)
            self.assertNotIn("$", url)

    # -------------------------------------------------------------------------
    # 5. Pipeline Execution for Chrome, Firefox, and Brave
    # -------------------------------------------------------------------------

    def test_execute_pipeline_chrome_search(self) -> None:
        """Verify pipeline execution for 'Open Chrome and search for kettle'."""
        with (
            patch("shutil.which") as mock_which,
            patch("subprocess.Popen") as mock_popen,
        ):
            mock_which.side_effect = lambda app: str(self.dummy_chrome) if "chrome" in app else None

            mock_proc = MagicMock()
            mock_proc.pid = 4101
            mock_proc.poll.return_value = None
            mock_popen.return_value = mock_proc

            agent = TomDesktopAgent(auth_gate=self.auth_gate, permission_manager=self.perm_mgr)
            res = agent.execute_pipeline("Open Chrome and search for kettle")

            self.assertTrue(res.success)
            self.assertEqual(res.action_type, "browser_search")
            self.assertEqual(res.target, "chrome")
            self.assertIn("kettle", res.message)
            self.assertIn("PID 4101", res.message)
            self.assertIn("page-load verification is unavailable", res.message)

            mock_popen.assert_called_once()
            called_args, called_kwargs = mock_popen.call_args
            cmd = called_args[0]
            self.assertEqual(cmd[0], str(self.dummy_chrome))
            self.assertEqual(cmd[1], "https://www.google.com/search?q=kettle")
            self.assertFalse(called_kwargs.get("shell", True))

    def test_execute_pipeline_natural_variant_and_a_search(self) -> None:
        """Verify pipeline execution for 'Open chrome and a search for kitill.'."""
        with (
            patch("shutil.which") as mock_which,
            patch("subprocess.Popen") as mock_popen,
        ):
            mock_which.side_effect = lambda app: str(self.dummy_chrome) if "chrome" in app else None

            mock_proc = MagicMock()
            mock_proc.pid = 4105
            mock_proc.poll.return_value = None
            mock_popen.return_value = mock_proc

            agent = TomDesktopAgent(auth_gate=self.auth_gate, permission_manager=self.perm_mgr)
            res = agent.execute_pipeline("Open chrome and a search for kitill.")

            self.assertTrue(res.success)
            self.assertEqual(res.action_type, "browser_search")
            self.assertEqual(res.target, "chrome")
            self.assertIn("kitill", res.message)
            self.assertIn("PID 4105", res.message)

            mock_popen.assert_called_once()
            called_args, called_kwargs = mock_popen.call_args
            cmd = called_args[0]
            self.assertEqual(cmd[0], str(self.dummy_chrome))
            self.assertEqual(cmd[1], "https://www.google.com/search?q=kitill")
            self.assertFalse(called_kwargs.get("shell", True))

    def test_execute_pipeline_firefox_search(self) -> None:
        """Verify pipeline execution for 'Search for Python tutorials in Firefox'."""
        with (
            patch("shutil.which") as mock_which,
            patch("subprocess.Popen") as mock_popen,
        ):
            mock_which.side_effect = lambda app: str(self.dummy_firefox) if "firefox" in app else None

            mock_proc = MagicMock()
            mock_proc.pid = 4102
            mock_proc.poll.return_value = None
            mock_popen.return_value = mock_proc

            agent = TomDesktopAgent(auth_gate=self.auth_gate, permission_manager=self.perm_mgr)
            res = agent.execute_pipeline("Search for Python tutorials in Firefox")

            self.assertTrue(res.success)
            self.assertEqual(res.action_type, "browser_search")
            self.assertEqual(res.target, "firefox")
            self.assertIn("Python tutorials", res.message)
            self.assertIn("PID 4102", res.message)

            called_args, called_kwargs = mock_popen.call_args
            cmd = called_args[0]
            self.assertEqual(cmd[0], str(self.dummy_firefox))
            self.assertEqual(cmd[1], "https://www.google.com/search?q=Python+tutorials")
            self.assertFalse(called_kwargs.get("shell", True))

    def test_execute_pipeline_brave_search(self) -> None:
        """Verify pipeline execution for 'Open Brave and search for cybersecurity'."""
        with (
            patch("shutil.which") as mock_which,
            patch("subprocess.Popen") as mock_popen,
        ):
            mock_which.side_effect = lambda app: str(self.dummy_brave) if "brave" in app else None

            mock_proc = MagicMock()
            mock_proc.pid = 4103
            mock_proc.poll.return_value = None
            mock_popen.return_value = mock_proc

            agent = TomDesktopAgent(auth_gate=self.auth_gate, permission_manager=self.perm_mgr)
            res = agent.execute_pipeline("Open Brave and search for cybersecurity")

            self.assertTrue(res.success)
            self.assertEqual(res.action_type, "browser_search")
            self.assertEqual(res.target, "brave")
            self.assertIn("cybersecurity", res.message)
            self.assertIn("PID 4103", res.message)

            called_args, called_kwargs = mock_popen.call_args
            cmd = called_args[0]
            self.assertEqual(cmd[0], str(self.dummy_brave))
            self.assertEqual(cmd[1], "https://www.google.com/search?q=cybersecurity")
            self.assertFalse(called_kwargs.get("shell", True))

    # -------------------------------------------------------------------------
    # 6. Security Boundaries: Unapproved Apps & Boolean Confirmation Rejection
    # -------------------------------------------------------------------------

    def test_unapproved_browser_rejection(self) -> None:
        """Verify unapproved browser in search command is rejected by allowlist."""
        agent = TomDesktopAgent(auth_gate=self.auth_gate)
        res = agent.execute_pipeline("Open Safari and search for cats")
        self.assertFalse(res.success)
        self.assertEqual(res.error, "app_not_allowed")
        self.assertIn("safari", res.message.lower())

    def test_boolean_token_rejection(self) -> None:
        """Verify passing boolean auth_token=True is rejected."""
        agent = TomDesktopAgent(auth_gate=self.auth_gate)
        with self.assertRaises(BooleanConfirmationRejectedError):
            agent.app_launcher.check_sensitive_authorization(
                app_id="chrome",
                exe_path=self.dummy_chrome,
                auth_token=True,
            )

    # -------------------------------------------------------------------------
    # 7. Preservation of Single-Application Commands
    # -------------------------------------------------------------------------

    def test_single_application_launch_preserved(self) -> None:
        """Verify simple app launch commands are still classified as APP_LAUNCH."""
        agent = TomDesktopAgent(auth_gate=self.auth_gate)
        singles = [
            ("Open chrome", "chrome"),
            ("open firefox", "firefox"),
            ("Open Brave", "brave"),
            ("launch gedit", "gedit"),
            ("Open gnome-calculator", "gnome-calculator"),
        ]
        for query, expected_app in singles:
            cat, params = agent.classify_request(query)
            self.assertEqual(
                cat,
                DesktopActionCategory.APP_LAUNCH,
                f"Expected APP_LAUNCH for '{query}', got {cat}",
            )
            self.assertEqual(params.get("app_id"), expected_app)

    # -------------------------------------------------------------------------
    # 8. Full Orchestrator End-to-End Turn
    # -------------------------------------------------------------------------

    def test_orchestrator_process_query_browser_search(self) -> None:
        """Verify end-to-end TomOrchestrator dispatch for compound browser search."""
        with (
            patch("shutil.which") as mock_which,
            patch("subprocess.Popen") as mock_popen,
        ):
            mock_which.side_effect = lambda app: str(self.dummy_chrome) if "chrome" in app else None

            mock_proc = MagicMock()
            mock_proc.pid = 4104
            mock_proc.poll.return_value = None
            mock_popen.return_value = mock_proc

            mock_memory = MagicMock()
            mock_memory.retrieve.return_value = []

            orch = TomOrchestrator(
                engine=MagicMock(),
                memory=mock_memory,
                desktop_agent=TomDesktopAgent(auth_gate=self.auth_gate, permission_manager=self.perm_mgr),
                permission_manager=self.perm_mgr,
            )
            reply = orch.process_query("Open Chrome and search for kettle")

            self.assertIn("kettle", reply.lower())
            self.assertIn("chrome", reply.lower())
            self.assertIn("boss", reply.lower())


if __name__ == "__main__":
    unittest.main()
