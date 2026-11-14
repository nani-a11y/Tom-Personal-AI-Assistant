"""Unit tests for Tom specialist subagents (Research, Coding, System)."""

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from openjarvis.automation.permissions import ActionType, PermissionManager
from openjarvis.core.types import Message, Role
from openjarvis.orchestration.agents.base_specialist import TomSpecialistBase
from openjarvis.orchestration.agents.coding_agent import TomCodingAgent
from openjarvis.orchestration.agents.research_agent import TomResearchAgent
from openjarvis.orchestration.agents.system_agent import TomSystemAgent
from openjarvis.orchestration.safety_bridge import (
    get_default_workspace,
    verify_specialist_tool_allowed,
)
from openjarvis.speech.interruption import CancellationToken
from tests.test_token_helper import create_test_confirmation_callback


class MockEngine:
    """Mock engine simulating sequential generate calls."""

    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.call_count = 0
        self.recorded_calls = []

    def generate(self, messages, **kwargs):
        self.recorded_calls.append((messages, kwargs))
        self.call_count += 1
        if self.responses:
            return self.responses.pop(0)
        return {"content": "FINAL_ANSWER: Default analysis completed."}


class TestSpecialistAgents(unittest.TestCase):
    """Test specialist agent boundaries, tool permissions, and cancellation."""

    def setUp(self) -> None:
        self.perm_mgr = PermissionManager(require_confirmation_for_destructive=True)
        self.mock_engine = MockEngine()
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_research_agent_disallows_mutating_tools(self) -> None:
        """Verify ResearchAgent is strictly read-only."""
        agent = TomResearchAgent(engine=self.mock_engine, permission_mgr=self.perm_mgr)

        allowed, reason, _ = verify_specialist_tool_allowed(
            agent_name="research",
            tool_name="file_write",
            tool_args={"path": "test.txt", "content": "hi"},
            permission_mgr=self.perm_mgr,
        )
        self.assertFalse(allowed)
        self.assertIn("not permitted to use tool", reason)

        allowed, reason, _ = verify_specialist_tool_allowed(
            agent_name="research",
            tool_name="command_exec",
            tool_args={"command": "pytest"},
            permission_mgr=self.perm_mgr,
        )
        self.assertFalse(allowed)

    def test_research_agent_allows_read_only_tools(self) -> None:
        """Verify ResearchAgent is authorized to read files and search knowledge."""
        allowed, _, _ = verify_specialist_tool_allowed(
            agent_name="research",
            tool_name="file_read",
            tool_args={"path": "README.md"},
            permission_mgr=self.perm_mgr,
        )
        self.assertTrue(allowed)

        allowed, _, _ = verify_specialist_tool_allowed(
            agent_name="research",
            tool_name="knowledge_search",
            tool_args={"query": "architecture"},
            permission_mgr=self.perm_mgr,
        )
        self.assertTrue(allowed)

    def test_coding_agent_disallows_workspace_escape(self) -> None:
        """Verify CodingAgent cannot write outside ~/.openjarvis/workspace."""
        outside_path = "/tmp/escaped_test_file.py"
        allowed, reason, _ = verify_specialist_tool_allowed(
            agent_name="coding",
            tool_name="file_write",
            tool_args={"path": outside_path, "content": "print('malicious')"},
            permission_mgr=self.perm_mgr,
        )
        self.assertFalse(allowed)
        self.assertIn("escapes the workspace boundary", reason)

    def test_coding_agent_allows_workspace_write(self) -> None:
        """Verify CodingAgent can write new files inside ~/.openjarvis/workspace."""
        ws = get_default_workspace()
        target = ws / "safe_agent_patch.py"
        if target.exists():
            target.unlink()

        allowed, reason, dec = verify_specialist_tool_allowed(
            agent_name="coding",
            tool_name="file_write",
            tool_args={"path": str(target), "content": "def test(): pass", "overwrite": False},
            permission_mgr=self.perm_mgr,
        )
        self.assertTrue(allowed)
        self.assertIn("authorized within workspace", reason)

    def test_coding_agent_overwrite_requires_confirmation(self) -> None:
        """Verify overwriting an existing file requires user confirmation."""
        ws = get_default_workspace()
        target = ws / "existing_file.py"
        target.write_text("initial content", encoding="utf-8")

        # Without confirmation callback -> rejected
        allowed, reason, dec = verify_specialist_tool_allowed(
            agent_name="coding",
            tool_name="file_write",
            tool_args={"path": str(target), "content": "new content", "overwrite": True},
            permission_mgr=self.perm_mgr,
            confirm_callback=lambda _: False,  # User declines
        )
        self.assertFalse(allowed)
        self.assertIn("not confirmed", reason)

        # With confirmation callback -> authorized
        cb = create_test_confirmation_callback(
            self.perm_mgr,
            action_type=ActionType.FILE_WRITE,
            target=str(target),
        )
        allowed, reason, dec = verify_specialist_tool_allowed(
            agent_name="coding",
            tool_name="file_write",
            tool_args={"path": str(target), "content": "new content", "overwrite": True},
            permission_mgr=self.perm_mgr,
            confirm_callback=cb,
        )
        self.assertTrue(allowed)

        # Cleanup
        if target.exists():
            target.unlink()

    def test_coding_agent_command_validation(self) -> None:
        """Verify CodingAgent allowlisted vs dangerous commands."""
        # Allowed command
        allowed, reason, _ = verify_specialist_tool_allowed(
            agent_name="coding",
            tool_name="command_exec",
            tool_args={"command": "python3 -m unittest -v"},
            permission_mgr=self.perm_mgr,
        )
        self.assertTrue(allowed)

        # Disallowed command (unauthorized binary / shell injection)
        allowed, reason, _ = verify_specialist_tool_allowed(
            agent_name="coding",
            tool_name="command_exec",
            tool_args={"command": "rm -rf /tmp/data"},
            permission_mgr=self.perm_mgr,
        )
        self.assertFalse(allowed)

    def test_system_agent_read_only_boundaries(self) -> None:
        """Verify SystemAgent cannot execute mutating actions."""
        allowed, _, _ = verify_specialist_tool_allowed(
            agent_name="system",
            tool_name="system_health",
            tool_args={},
            permission_mgr=self.perm_mgr,
        )
        self.assertTrue(allowed)

        allowed, reason, _ = verify_specialist_tool_allowed(
            agent_name="system",
            tool_name="command_exec",
            tool_args={"command": "killall python"},
            permission_mgr=self.perm_mgr,
        )
        self.assertFalse(allowed)

    def test_cancellation_halts_specialist_execution(self) -> None:
        """Verify genuine cancellation terminates agent execution immediately."""
        token = CancellationToken()
        token.cancel(reason="User stopped execution")

        engine = MockEngine(
            responses=[
                {"content": "THOUGHT: Analyzing file.\nTOOL: file_read\nINPUT: {\"path\": \"test.py\"}"},
            ]
        )
        agent = TomCodingAgent(engine=engine, permission_mgr=self.perm_mgr)

        result = agent.run(
            task="Analyze syntax errors in test.py",
            cancellation_token=token,
        )
        self.assertTrue(result.metadata.get("cancelled"))
        self.assertIn("cancelled", result.content.lower())
        self.assertEqual(engine.call_count, 0)  # Inference never executed because token was cancelled upfront!


if __name__ == "__main__":
    unittest.main()
