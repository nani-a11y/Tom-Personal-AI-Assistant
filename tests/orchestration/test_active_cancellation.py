"""Targeted tests for Phase 8 Active Cancellation Remediation.

Verifies:
1. Active HTTP socket closure during Ollama inference via streaming and CancellationToken.
2. Immediate subprocess process-group termination (SIGKILL) in CommandExecutor.
3. Pre-execution cancellation short-circuiting in CommandExecutor.
4. Subagent and Orchestrator cancellation propagation and 'boss' persona handling.
"""

from __future__ import annotations

import os
import signal
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from openjarvis.automation.terminal import CommandExecutor, CommandResult
from openjarvis.core.types import Message, Role
from openjarvis.engine.ollama import OllamaEngine
from openjarvis.orchestration.agents.base_specialist import TomSpecialistBase
from openjarvis.orchestration.agents.coding_agent import TomCodingAgent
from openjarvis.orchestration.orchestrator import TomOrchestrator
from openjarvis.speech.interruption import CancellationToken


class TestActiveCancellation(unittest.TestCase):
    """Test active cancellation across engine, terminal, agents, and orchestrator."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp_dir.name)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_command_executor_pre_execution_cancellation(self) -> None:
        """CommandExecutor should abort before spawning if cancellation_token is already cancelled."""
        executor = CommandExecutor(allowed_dirs=[self.workspace])
        token = CancellationToken()
        token.cancel("Cancelled prior to execution")

        res = executor.execute("pwd", working_dir=self.workspace, cancellation_token=token)

        self.assertFalse(res.success)
        self.assertTrue(res.cancelled)
        self.assertEqual(res.returncode, -1)
        self.assertIn("Command cancelled before execution", res.error)

    def test_command_executor_active_subprocess_termination(self) -> None:
        """CommandExecutor should terminate the entire process group with SIGKILL when cancelled."""
        # Create a test script in the workspace that would run for 10 seconds if not killed
        sleep_test = self.workspace / "test_sleep.py"
        sleep_test.write_text(
            "import unittest, time\n"
            "class SleepTest(unittest.TestCase):\n"
            "    def test_sleep(self):\n"
            "        time.sleep(10)\n"
        )

        executor = CommandExecutor(allowed_dirs=[self.workspace])
        token = CancellationToken()

        # Cancel token after 0.3s in a background thread
        def _cancel_later():
            time.sleep(0.3)
            token.cancel("User said Tom, stop")

        threading.Thread(target=_cancel_later, daemon=True).start()

        start_time = time.perf_counter()
        res = executor.execute(
            "python3 -m unittest test_sleep.py",
            working_dir=self.workspace,
            timeout=15,
            cancellation_token=token,
        )
        elapsed = time.perf_counter() - start_time

        self.assertFalse(res.success)
        self.assertTrue(res.cancelled)
        self.assertEqual(res.returncode, -1)
        self.assertIn("Command cancelled by user", res.error)
        self.assertIn("was terminated", res.error)
        # Latency check: Must terminate promptly without waiting for the 10s sleep or 15s timeout
        self.assertLess(elapsed, 2.0, f"Expected cancellation < 2.0s, got {elapsed:.3f}s")

    def test_ollama_engine_active_stream_cancellation_mock(self) -> None:
        """OllamaEngine.generate should abort streaming HTTP response when token is cancelled."""
        engine = OllamaEngine(host="http://localhost:11434")
        token = CancellationToken()

        # Mock streaming response
        mock_response = MagicMock()
        mock_response.status_code = 200

        def fake_iter_lines():
            # Yield first chunk, then trigger cancellation
            yield '{"message": {"content": "Hello"}}'
            token.cancel("Interrupted by user")
            # Simulating closed stream upon token cancel
            raise OSError("Stream closed")

        mock_response.iter_lines = fake_iter_lines

        with patch("httpx.Client.stream") as mock_stream:
            mock_stream.return_value.__enter__.return_value = mock_response

            res = engine.generate(
                [Message(role=Role.USER, content="Hello")],
                model="qwen2.5:3b",
                cancellation_token=token,
            )

            self.assertTrue(res.get("cancelled"))
            self.assertEqual(res.get("finish_reason"), "cancelled")
            self.assertIn("Hello", res.get("content", ""))

    def test_ollama_engine_live_cancellation_latency(self) -> None:
        """Measure live cancellation latency against local Ollama running qwen2.5:3b."""
        engine = OllamaEngine(host="http://localhost:11434")
        if not engine.health():
            self.skipTest("Local Ollama is not healthy on port 11434")

        token = CancellationToken()

        def _cancel_job():
            time.sleep(0.4)
            token.cancel("User interrupt")

        cancel_thread = threading.Thread(target=_cancel_job, daemon=True)
        cancel_thread.start()

        start = time.perf_counter()
        res = engine.generate(
            [Message(role=Role.USER, content="Write a comprehensive 1500-word historical analysis of computing from 1800 to 2026.")],
            model="qwen2.5:3b",
            temperature=0.7,
            max_tokens=1024,
            num_ctx=2048,
            cancellation_token=token,
        )
        total_time = time.perf_counter() - start

        self.assertTrue(res.get("cancelled"), "Expected response to have cancelled=True")
        # Ensure generation stopped immediately rather than running for 60-100s
        self.assertLess(total_time, 2.5, f"Live cancellation took {total_time:.3f}s; expected < 2.5s")

    def test_specialist_agent_cancellation_before_and_during_run(self) -> None:
        """Specialist should stop turn loop and return cancelled AgentResult."""
        mock_engine = MagicMock()
        mock_engine.generate.return_value = {
            "content": "TOOL: command_exec\nINPUT: {\"command\": \"pwd\"}",
            "cancelled": False,
        }

        specialist = TomCodingAgent(engine=mock_engine)
        token = CancellationToken()
        token.cancel("Stop now")

        res = specialist.run(task="Run unit tests", cancellation_token=token)
        self.assertTrue(res.metadata.get("cancelled"))
        self.assertIn("cancelled", res.content.lower())

    def test_orchestrator_direct_dialogue_cancellation(self) -> None:
        """Orchestrator direct dialogue should return 'Cancelled, boss.' on cancellation."""
        mock_engine = MagicMock()
        mock_engine.generate.return_value = {
            "content": "Partial generation...",
            "cancelled": True,
        }

        orch = TomOrchestrator(engine=mock_engine)
        token = CancellationToken()
        token.cancel("User interrupted")

        reply = orch.process_query("Tell me about the weather", is_voice=True, cancellation_token=token)
        self.assertEqual(reply, "Cancelled, boss.")

    def test_orchestrator_specialist_cancellation(self) -> None:
        """Orchestrator specialist delegation should acknowledge cancellation cleanly."""
        mock_engine = MagicMock()
        orch = TomOrchestrator(engine=mock_engine)

        token = CancellationToken()
        token.cancel("User cancel")

        reply = orch.process_query(
            "Inspect the source code in main.py and fix the bug",
            is_voice=True,
            cancellation_token=token,
        )
        self.assertTrue("cancelled" in reply.lower())
        self.assertTrue(reply.endswith("boss."))


if __name__ == "__main__":
    unittest.main()
