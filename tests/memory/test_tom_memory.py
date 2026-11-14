"""Comprehensive test suite for Tom's Phase 4 persistent long-term memory system."""

from __future__ import annotations

import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from openjarvis.memory import (
    CATEGORY_ACTIVE_CONTEXT,
    CATEGORY_EPISODIC,
    CATEGORY_PROJECT,
    CATEGORY_USER_PROFILE,
    MemoryItem,
    SensitiveMemoryError,
    TomMemory,
    get_tom_memory,
)


class TestTomMemory(unittest.TestCase):
    """Test suite for TomMemory SQLite + FTS5 memory manager."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.db_path = self.temp_dir / "tom_test_memory.db"
        self.mem = TomMemory(db_path=self.db_path)

    def tearDown(self) -> None:
        self.mem.close()
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    # 1. Four Core Memory Pillars
    def test_user_profile_memory(self) -> None:
        mem_id = self.mem.save_user_profile(
            key="communication_style",
            value="Boss prefers direct, concise responses without conversational filler.",
        )
        self.assertTrue(mem_id.startswith("mem_"))
        item = self.mem.get_memory(mem_id)
        self.assertIsNotNone(item)
        assert item is not None
        self.assertEqual(item.category, CATEGORY_USER_PROFILE)
        self.assertEqual(item.key, "communication_style")
        self.assertIn("concise responses", item.content)

        # Retrieve via FTS5
        results = self.mem.retrieve("how does boss like to communicate?")
        self.assertGreaterEqual(len(results), 1)
        self.assertEqual(results[0].category, CATEGORY_USER_PROFILE)
        self.assertIn("concise", results[0].content)

    def test_project_memory(self) -> None:
        mem_id = self.mem.save_project(
            name="Tom",
            objective="Local personal AI assistant and second brain",
            tech_stack="Python 3.13, Ollama (qwen2.5:3b), Faster-Whisper (tiny.en), Kokoro TTS",
            progress="Phase 1-3 completed, Phase 4 long-term memory in progress",
            decisions="Selected tiny.en for 2.2x STT speedup; Kokoro streaming TTS for sub-second TTFB",
            next_steps="Implement Phase 4 SQLite+FTS5 memory integration",
        )
        self.assertTrue(mem_id.startswith("mem_"))
        results = self.mem.retrieve("Continue my Tom project")
        self.assertGreaterEqual(len(results), 1)
        self.assertEqual(results[0].category, CATEGORY_PROJECT)
        self.assertIn("Faster-Whisper", results[0].content)
        self.assertIn("Kokoro", results[0].content)

    def test_episodic_memory(self) -> None:
        mem_id = self.mem.save_episode(
            title="Microphone PipeWire diagnostic",
            content="Diagnosed wake-word failure: PipeWire defaulted to suspended Bluetooth Airdopes instead of ALC3204 analog stereo microphone. Resolved by configuring source.",
            tags=["audio", "microphone", "pipewire", "troubleshooting"],
        )
        self.assertTrue(mem_id.startswith("mem_"))
        results = self.mem.retrieve("What was the problem with my microphone?")
        self.assertGreaterEqual(len(results), 1)
        self.assertEqual(results[0].category, CATEGORY_EPISODIC)
        self.assertIn("PipeWire", results[0].content)
        self.assertIn("Bluetooth", results[0].content)

    def test_active_context_memory(self) -> None:
        mem_id = self.mem.save_active_context(
            key="current_sprint",
            content="Currently working on Phase 4 persistent memory tests and verification.",
        )
        self.assertTrue(mem_id.startswith("mem_"))
        results = self.mem.retrieve("What are we currently working on?")
        self.assertGreaterEqual(len(results), 1)
        self.assertEqual(results[0].category, CATEGORY_ACTIVE_CONTEXT)
        self.assertIn("Phase 4 persistent memory", results[0].content)

    # 2. Persistence Across Restart
    def test_database_persistence_across_restart(self) -> None:
        # Write memories
        self.mem.save_user_profile("editor", "Boss prefers Neovim and VS Code.")
        self.mem.save_project("Jarvis", "Original openjarvis codebase", tech_stack="Rust, Python")
        self.mem.close()

        # Create a fresh TomMemory instance pointing to the exact same file
        restarted_mem = TomMemory(db_path=self.db_path)
        try:
            self.assertEqual(restarted_mem.count(), 2)
            self.assertEqual(restarted_mem.count(CATEGORY_USER_PROFILE), 1)
            self.assertEqual(restarted_mem.count(CATEGORY_PROJECT), 1)

            # Check FTS5 retrieval still functions
            results = restarted_mem.retrieve("What editor does boss use?")
            self.assertEqual(len(results), 1)
            self.assertIn("Neovim", results[0].content)
        finally:
            restarted_mem.close()

    # 3. FTS5 BM25 Ranking and Relevance
    def test_fts5_bm25_search_and_ranking(self) -> None:
        self.mem.add_memory("General note about operating systems and linux kernels.", key="os")
        self.mem.add_memory("Faster-Whisper model tiny.en provides fast transcription on CPU.", key="stt")
        self.mem.add_memory("Kokoro TTS provides local high quality speech synthesis.", key="tts")

        # Query specifically for transcription model
        results = self.mem.retrieve("Faster Whisper transcription model")
        self.assertGreaterEqual(len(results), 1)
        self.assertEqual(results[0].key, "stt")
        self.assertIn("Faster-Whisper", results[0].content)

    # 4. Deduplication and Upsert Semantics
    def test_deduplication_by_key(self) -> None:
        id1 = self.mem.save_user_profile("coffee", "Boss likes black coffee.")
        self.assertEqual(self.mem.count(), 1)

        # Upsert with same key
        id2 = self.mem.save_user_profile("coffee", "Boss likes black coffee with espresso shot.")
        self.assertEqual(id1, id2)
        self.assertEqual(self.mem.count(), 1)

        item = self.mem.get_memory(id1)
        self.assertIsNotNone(item)
        assert item is not None
        self.assertIn("espresso", item.content)

    def test_deduplication_by_exact_content(self) -> None:
        id1 = self.mem.add_memory("Identical fact stored without key", category=CATEGORY_ACTIVE_CONTEXT)
        id2 = self.mem.add_memory("Identical fact stored without key", category=CATEGORY_ACTIVE_CONTEXT)
        self.assertEqual(id1, id2)
        self.assertEqual(self.mem.count(), 1)

    # 5. CRUD Management (Update, Delete, Clear)
    def test_update_memory(self) -> None:
        mem_id = self.mem.add_memory("Initial draft content", category=CATEGORY_ACTIVE_CONTEXT, key="draft")
        self.assertTrue(self.mem.update_memory(mem_id, "Updated finalized content"))
        item = self.mem.get_memory(mem_id)
        self.assertIsNotNone(item)
        assert item is not None
        self.assertEqual(item.content, "Updated finalized content")

    def test_delete_memory(self) -> None:
        mem_id = self.mem.add_memory("Temporary task", category=CATEGORY_ACTIVE_CONTEXT)
        self.assertEqual(self.mem.count(), 1)
        self.assertTrue(self.mem.delete_memory(mem_id))
        self.assertEqual(self.mem.count(), 0)
        self.assertFalse(self.mem.delete_memory("non_existent_id"))

    def test_clear_all_memories_requires_confirmation(self) -> None:
        self.mem.add_memory("Fact 1")
        self.mem.add_memory("Fact 2")
        self.assertEqual(self.mem.count(), 2)

        with self.assertRaises(ValueError):
            self.mem.clear_all_memories(confirm=False)

        cleared = self.mem.clear_all_memories(confirm=True)
        self.assertEqual(cleared, 2)
        self.assertEqual(self.mem.count(), 0)

    # 6. Sensitive Credential Exclusion Gate
    def test_rejects_sensitive_api_keys(self) -> None:
        with self.assertRaises(SensitiveMemoryError):
            self.mem.add_memory("Here is my OpenAI key: sk-abcdef12345678901234567890abcdef")
        self.assertEqual(self.mem.count(), 0)

    def test_rejects_sensitive_aws_keys(self) -> None:
        with self.assertRaises(SensitiveMemoryError):
            self.mem.add_memory("AWS credentials: AKIAIOSFODNN7EXAMPLE")
        self.assertEqual(self.mem.count(), 0)

    def test_rejects_sensitive_passwords(self) -> None:
        with self.assertRaises(SensitiveMemoryError):
            self.mem.add_memory("My password = SuperSecret123!")
        self.assertEqual(self.mem.count(), 0)

    def test_rejects_sensitive_bearer_tokens(self) -> None:
        with self.assertRaises(SensitiveMemoryError):
            self.mem.add_memory("Auth header: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.e30.t-znd")
        self.assertEqual(self.mem.count(), 0)

    # 7. Specific Context Continuity Queries
    def test_context_retrieval_specific_scenarios(self) -> None:
        # Populate realistic history
        self.mem.save_project(
            name="Tom",
            objective="Personal local voice AI",
            tech_stack="Faster-Whisper, Kokoro, Ollama",
            decisions="We selected tiny.en model for Faster-Whisper to reduce latency on CPU.",
        )
        self.mem.save_episode(
            title="Microphone issue",
            content="Microphone input was failing because PipeWire selected suspended Bluetooth headset instead of built-in analog stereo.",
        )

        # Scenario 1: Continue project
        q1 = self.mem.retrieve("Continue my Tom project")
        self.assertGreaterEqual(len(q1), 1)
        self.assertIn("Faster-Whisper", q1[0].content)

        # Scenario 2: Model selection decision
        q2 = self.mem.retrieve("What model did we select?")
        self.assertGreaterEqual(len(q2), 1)
        self.assertIn("tiny.en", q2[0].content)

        # Scenario 3: Microphone troubleshooting
        q3 = self.mem.retrieve("What was the problem with my microphone?")
        self.assertGreaterEqual(len(q3), 1)
        self.assertIn("PipeWire", q3[0].content)

        # Scenario 4: Irrelevant query should not pull project decisions
        q4 = self.mem.retrieve("How do I make chocolate chip cookies?")
        self.assertEqual(len(q4), 0)

    # 8. Prompt Formatting and Token Ceiling
    def test_prompt_formatting_token_ceiling(self) -> None:
        self.mem.save_user_profile("pref1", "Prefers concise answers.")
        self.mem.save_user_profile("pref2", "Uses Linux Parrot OS.")
        mems = self.mem.list_memories()

        # Format with normal ceiling
        prompt_block = self.mem.format_for_prompt(mems, max_tokens=200)
        self.assertIn("Relevant Long-Term Memory", prompt_block)
        self.assertIn("User Profile", prompt_block)
        self.assertIn("concise answers", prompt_block)

        # Format with strict token ceiling
        tight_block = self.mem.format_for_prompt(mems, max_tokens=20)
        tokens = len(tight_block.split())
        self.assertLessEqual(tokens, 35)

    # 9. Voice State Machine Integration
    def test_voice_state_machine_memory_integration(self) -> None:
        from openjarvis.speech.audio_stream import AudioStreamManager
        from openjarvis.speech.state_machine import TomVoiceStateMachine
        from openjarvis.speech.wakeword import WakeWordDetector

        mock_audio = MagicMock(spec=AudioStreamManager)
        mock_audio.output_sample_rate = 24000
        mock_wake = MagicMock(spec=WakeWordDetector)
        mock_engine = MagicMock()
        mock_engine.generate.return_value = {"content": "Understood boss."}

        machine = TomVoiceStateMachine(
            audio_manager=mock_audio,
            wake_detector=mock_wake,
            engine=mock_engine,
            model_name="qwen2.5:3b",
        )
        # Point to our test memory
        machine.tom_memory = self.mem

        # Test explicit spoken remember command
        ack = machine.step_think("Tom, remember that I prefer Python 3.13")
        self.assertIn("remember", ack.lower())
        self.assertIn("boss", ack.lower())

        # Verify saved into memory
        mems = self.mem.retrieve("What version of Python does boss prefer?")
        self.assertGreaterEqual(len(mems), 1)
        self.assertIn("Python 3.13", mems[0].content)

        # Test pre-generation memory retrieval injection
        machine.step_think("What Python version should we use?")
        self.assertTrue(mock_engine.generate.called)
        sent_messages = mock_engine.generate.call_args[0][0]
        # First message should have memory context injected
        has_memory = any("Python 3.13" in m.content for m in sent_messages)
        self.assertTrue(has_memory)


class TestTomMemoryCLI(unittest.TestCase):
    """Test suite for 'jarvis memory' CLI commands with Tom's long-term memory."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.db_path = self.temp_dir / "tom_cli_test.db"
        self.mem = TomMemory(db_path=self.db_path)

        # Patch get_tom_memory in openjarvis.memory to use test instance
        self.patcher = patch("openjarvis.memory.get_tom_memory", return_value=self.mem)
        self.patcher.start()

    def tearDown(self) -> None:
        self.patcher.stop()
        self.mem.close()
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_cli_remember_and_list(self) -> None:
        from click.testing import CliRunner
        from openjarvis.cli import cli

        runner = CliRunner()
        # Remember
        res_rem = runner.invoke(
            cli,
            ["memory", "remember", "Boss prefers dark mode and Neovim", "-c", "user_profile", "-k", "editor_theme"],
        )
        self.assertEqual(res_rem.exit_code, 0)
        self.assertIn("Stored memory", res_rem.output)

        # List with wide terminal width to avoid column truncation in test runner
        res_list = runner.invoke(cli, ["memory", "list"], env={"COLUMNS": "120"})
        self.assertEqual(res_list.exit_code, 0)
        self.assertIn("dark mode and Neovim", res_list.output)

    def test_cli_search(self) -> None:
        from click.testing import CliRunner
        from openjarvis.cli import cli

        self.mem.save_project("TomVoice", "Continuous hands-free voice loop with Faster-Whisper and Kokoro")
        runner = CliRunner()
        res = runner.invoke(cli, ["memory", "search", "Faster-Whisper"], env={"COLUMNS": "120"})
        self.assertEqual(res.exit_code, 0)
        self.assertIn("Faster-Whisper", res.output)

    def test_cli_update_and_delete(self) -> None:
        from click.testing import CliRunner
        from openjarvis.cli import cli

        mem_id = self.mem.add_memory("Initial CLI note", category=CATEGORY_ACTIVE_CONTEXT)
        runner = CliRunner()

        # Update
        res_up = runner.invoke(cli, ["memory", "update", mem_id, "Updated CLI note"])
        self.assertEqual(res_up.exit_code, 0)
        self.assertIn("Updated memory", res_up.output)
        self.assertEqual(self.mem.get_memory(mem_id).content, "Updated CLI note")

        # Delete with confirmation skipped
        res_del = runner.invoke(cli, ["memory", "delete", mem_id, "--yes"])
        self.assertEqual(res_del.exit_code, 0)
        self.assertIn("Deleted memory", res_del.output)
        self.assertIsNone(self.mem.get_memory(mem_id))

    def test_cli_stats(self) -> None:
        from click.testing import CliRunner
        from openjarvis.cli import cli

        self.mem.save_user_profile("pref", "Some user preference")
        runner = CliRunner()
        res = runner.invoke(cli, ["memory", "stats"])
        self.assertEqual(res.exit_code, 0)
        self.assertIn("Tom Memories", res.output)


if __name__ == "__main__":
    unittest.main()
