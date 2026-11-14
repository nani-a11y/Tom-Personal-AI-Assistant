"""Regression test suite for Tom's 'Open chrome' request.

Validates the complete execution trace:
1. Intent Routing: verifies 'Open chrome' and variants route to SPECIALIST_DESKTOP.
2. Desktop Agent Semantic Parsing: verifies action category is APP_LAUNCH with app_id correctly identified.
3. Application Launcher Allowlist & Aliases: verifies 'chrome' and 'google-chrome' are approved non-sensitive apps.
4. Executable Resolution: verifies 'chrome' resolves to the installed binary via candidate aliases.
5. Permission Handling: verifies 'chrome' does not require interactive tokens while sensitive tools still do.
6. End-to-End Orchestrator Dispatch: verifies TomOrchestrator executes the approved desktop action and addresses boss.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from openjarvis.automation.permissions import PermissionManager
from openjarvis.desktop.app_launcher import (
    APP_ALIASES,
    DEFAULT_ALLOWED_APPS,
    AppLaunchPolicy,
    AppLaunchRequest,
    AppNotAllowedError,
    SafeAppLauncher,
)
from openjarvis.desktop.models import (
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


class TestOpenChromeRegression(unittest.TestCase):
    """Detailed regression tests for 'Open chrome' desktop requests."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="tom_chrome_test_")
        self.db_path = os.path.join(self.temp_dir, "approvals.db")
        self.approval_store = ApprovalStore(db_path=self.db_path)
        self.perm_mgr = PermissionManager(approval_store=self.approval_store)
        self.auth_gate = DesktopAuthorizationGate(
            permission_manager=self.perm_mgr,
            approval_store=self.approval_store,
        )
        self.router = IntentRouter()

    def tearDown(self) -> None:
        self.approval_store.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_intent_routing_chrome_queries(self) -> None:
        """Verify various natural language Chrome opening queries route to SPECIALIST_DESKTOP."""
        chrome_queries = [
            "Open chrome",
            "open chrome",
            "Open Chrome",
            "Open google chrome",
            "open google chrome",
            "Open Google Chrome",
            "launch chrome",
            "Open Chrome browser",
            "Can you open chrome",
            "Please open chrome",
            "Tom, open chrome",
            "open chrome for me",
        ]
        for query in chrome_queries:
            intent, _ = self.router.classify(query)
            self.assertEqual(
                intent,
                IntentType.SPECIALIST_DESKTOP,
                f"Query '{query}' was expected to route to SPECIALIST_DESKTOP, got {intent}",
            )

    def test_desktop_agent_semantic_parsing(self) -> None:
        """Verify TomDesktopAgent parses Chrome launch intents into APP_LAUNCH."""
        agent = TomDesktopAgent(auth_gate=self.auth_gate)
        queries_and_apps = [
            ("Open chrome", "chrome"),
            ("open chrome", "chrome"),
            ("Open Chrome", "chrome"),
            ("Open google chrome", "google chrome"),
            ("launch chrome", "chrome"),
            ("Please open chrome", "chrome"),
            ("Can you open chrome for me", "chrome"),
        ]
        for q, expected_app in queries_and_apps:
            cat, params = agent.classify_request(q)
            self.assertEqual(
                cat,
                DesktopActionCategory.APP_LAUNCH,
                f"Expected APP_LAUNCH for query '{q}', got {cat}",
            )
            self.assertEqual(params.get("app_id"), expected_app)

    def test_app_launcher_allowlist_and_aliases(self) -> None:
        """Verify chrome and google-chrome are allowlisted and aliases are registered."""
        self.assertIn("chrome", DEFAULT_ALLOWED_APPS)
        self.assertIn("google-chrome", DEFAULT_ALLOWED_APPS)
        self.assertFalse(DEFAULT_ALLOWED_APPS["chrome"])  # non-sensitive
        self.assertFalse(DEFAULT_ALLOWED_APPS["google-chrome"])  # non-sensitive

        self.assertIn("chrome", APP_ALIASES)
        self.assertIn("google-chrome", APP_ALIASES["chrome"])

        launcher = SafeAppLauncher()
        self.assertTrue(launcher.is_app_allowed("chrome"))
        self.assertTrue(launcher.is_app_allowed("google-chrome"))
        self.assertTrue(launcher.is_app_allowed("google chrome"))
        self.assertFalse(launcher.is_app_allowed("unapproved_browser_xyz"))

    def test_app_launcher_executable_resolution(self) -> None:
        """Verify SafeAppLauncher resolves 'chrome' to the candidate host binary."""
        with patch("shutil.which") as mock_which, patch("os.path.realpath") as mock_real, patch("os.access") as mock_access, patch("pathlib.Path.exists") as mock_exists, patch("pathlib.Path.is_file") as mock_is_file:
            mock_which.side_effect = lambda app: "/usr/bin/google-chrome" if app in ("google-chrome", "chrome") else None
            mock_real.return_value = "/usr/bin/google-chrome"
            mock_exists.return_value = True
            mock_is_file.return_value = True
            mock_access.return_value = True

            launcher = SafeAppLauncher()
            exe_path = launcher.resolve_executable("chrome")
            self.assertEqual(str(exe_path), "/usr/bin/google-chrome")

    def test_permission_handling_non_sensitive(self) -> None:
        """Verify Chrome is classified as non-sensitive and does not require interactive tokens."""
        action_req = DesktopActionRequest(
            action_type=DesktopActionType.APP_LAUNCH,
            target="chrome",
            parameters={"app_id": "chrome"},
            is_sensitive=False,
            is_destructive=False,
            description="Launch application 'chrome'",
        )
        self.assertFalse(self.auth_gate.is_authorization_required(action_req))

        # Conversely, sensitive terminal requires authorization
        term_req = DesktopActionRequest(
            action_type=DesktopActionType.APP_LAUNCH,
            target="gnome-terminal",
            parameters={"app_id": "gnome-terminal"},
            is_sensitive=True,
            is_destructive=False,
            description="Launch application 'gnome-terminal'",
        )
        self.assertTrue(self.auth_gate.is_authorization_required(term_req))

    def test_desktop_agent_execute_pipeline_open_chrome(self) -> None:
        """Verify TomDesktopAgent.execute_pipeline executes Chrome launch and verifies outcome."""
        agent = TomDesktopAgent(auth_gate=self.auth_gate)

        with patch("subprocess.Popen") as mock_popen, patch("shutil.which") as mock_which, patch("pathlib.Path.exists") as mock_exists, patch("pathlib.Path.is_file") as mock_is_file, patch("os.access") as mock_access:
            mock_which.side_effect = lambda app: "/usr/bin/google-chrome" if "chrome" in app else None
            mock_exists.return_value = True
            mock_is_file.return_value = True
            mock_access.return_value = True

            proc = MagicMock()
            proc.pid = 8888
            proc.poll.return_value = None
            mock_popen.return_value = proc

            res = agent.execute_pipeline("Open chrome")
            self.assertTrue(res.success)
            self.assertTrue(res.verified)
            self.assertIn("PID 8888", res.message)
            self.assertIn("chrome", res.message.lower())
            self.assertIn("boss", res.message.lower())

    def test_firefox_launch_with_existing_process_in_tracker_evaluates_path_without_name_error(self) -> None:
        """Verify launching Firefox when Chrome is already tracked does not trigger NameError on Path."""
        agent = TomDesktopAgent(auth_gate=self.auth_gate)

        # Pre-seed process tracker with another running application (Chrome)
        mock_chrome_proc = MagicMock()
        mock_chrome_proc.poll.return_value = None
        agent.app_launcher.process_tracker.register(
            pid=1234,
            app_id="chrome",
            executable_path="/usr/bin/google-chrome",
            args=["/usr/bin/google-chrome"],
            popen_handle=mock_chrome_proc,
        )

        with (
            patch("subprocess.Popen") as mock_popen,
            patch("shutil.which") as mock_which,
            patch("pathlib.Path.exists") as mock_exists,
            patch("pathlib.Path.is_file") as mock_is_file,
            patch("os.access") as mock_access,
        ):
            mock_which.side_effect = lambda app: "/usr/bin/firefox" if "firefox" in app else None
            mock_exists.return_value = True
            mock_is_file.return_value = True
            mock_access.return_value = True

            mock_firefox_proc = MagicMock()
            mock_firefox_proc.pid = 5678
            mock_firefox_proc.poll.return_value = None
            mock_popen.return_value = mock_firefox_proc

            res = agent.execute_pipeline("Open Firefox")
            self.assertTrue(res.success)
            self.assertTrue(res.verified)
            self.assertIn("PID 5678", res.message)
            self.assertIn("firefox", res.message.lower())
            self.assertIn("boss", res.message.lower())

    def test_orchestrator_process_query_open_chrome(self) -> None:
        """Verify full end-to-end TomOrchestrator dispatch for 'Open chrome'."""
        orchestrator = TomOrchestrator(engine=MagicMock())

        with patch("subprocess.Popen") as mock_popen, patch("shutil.which") as mock_which, patch("pathlib.Path.exists") as mock_exists, patch("pathlib.Path.is_file") as mock_is_file, patch("os.access") as mock_access:
            mock_which.side_effect = lambda app: "/usr/bin/google-chrome" if "chrome" in app else None
            mock_exists.return_value = True
            mock_is_file.return_value = True
            mock_access.return_value = True

            proc = MagicMock()
            proc.pid = 9999
            proc.poll.return_value = None
            mock_popen.return_value = proc

            reply = orchestrator.process_query("Open chrome")
            self.assertIn("boss", reply.lower())
            self.assertIn("chrome", reply.lower())
            self.assertIn("PID 9999", reply)
            # Ensure it does NOT fall back to local environment error
            self.assertNotIn("cannot access", reply.lower())
            self.assertNotIn("not in the approved", reply.lower())

    def test_unlisted_application_rejected_honestly(self) -> None:
        """Verify unlisted applications are blocked at the allowlist boundary."""
        orchestrator = TomOrchestrator(engine=MagicMock())
        reply = orchestrator.process_query("Open malicioustool")
        self.assertIn("not in the approved application allowlist", reply.lower())
        self.assertIn("boss", reply.lower())

    def test_live_chat_cmd_entrypoint_routes_open_chrome_to_desktop_agent(self) -> None:
        """Verify live chat CLI defaults to TomOrchestrator and launches Chrome without agent bypass."""
        from click.testing import CliRunner
        from openjarvis.cli.chat_cmd import chat
        from openjarvis.core.config import JarvisConfig

        config = JarvisConfig()
        config.agent.default_agent = "simple"  # Config has default_agent = "simple"
        config.intelligence.default_model = "test-model"

        engine = MagicMock()
        engine.engine_id = "mock"

        with (
            patch("openjarvis.cli.chat_cmd.load_config", return_value=config),
            patch("openjarvis.engine.get_engine", return_value=("mock", engine)),
            patch("openjarvis.intelligence.register_builtin_models"),
            patch("openjarvis.memory.build_memory_service", return_value=None),
            patch("openjarvis.cli.ask._get_memory_backend", return_value=None),
            patch("subprocess.Popen") as mock_popen,
        ):
            proc = MagicMock()
            proc.pid = 77777
            proc.poll.return_value = None
            mock_popen.return_value = proc

            result = CliRunner().invoke(
                chat,
                ["--model", "test-model", "--system", "You are Tom, boss's assistant."],
                input="Open chrome\n/quit\n",
            )

            self.assertEqual(result.exit_code, 0)
            # Verify Tom orchestrator handled the request
            self.assertIn("Agent: tom", result.output)
            self.assertIn("77777", result.output)
            self.assertIn("launched chrome", result.output.lower())
            self.assertIn("boss", result.output.lower())
            # Verify SimpleAgent fallback was NOT produced
            self.assertNotIn("I don't have direct access to your local environment", result.output)
            # Verify subprocess.Popen was called with shell=False and start_new_session=True
            mock_popen.assert_called_once()
            _, kwargs = mock_popen.call_args
            self.assertFalse(kwargs.get("shell", True))
            self.assertTrue(kwargs.get("start_new_session", False))


if __name__ == "__main__":
    unittest.main()
