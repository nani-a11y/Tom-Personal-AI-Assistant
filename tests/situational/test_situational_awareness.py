"""Comprehensive test suite for Phase 5: Situational Awareness & Temporal Context."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from openjarvis.memory import TomMemory
from openjarvis.situational import (
    DateTimeInfo,
    ProjectStatus,
    SituationalEngine,
    SystemHealth,
    TaskItem,
    TomProjectManager,
    TomTaskManager,
    check_network_connectivity,
    format_system_summary,
    format_time_difference,
    get_current_time,
    get_os_release_name,
    get_relative_date,
    get_situational_engine,
    get_system_health,
    get_temporal_context_summary,
    get_top_processes,
    parse_relative_date_query,
)


class TestTemporalAwareness(unittest.TestCase):
    """Tests for system clock, timezone, relative dates, and deadline tracking."""

    def test_current_time_retrieval(self) -> None:
        t = get_current_time()
        self.assertIsInstance(t, DateTimeInfo)
        self.assertIsNotNone(t.iso)
        self.assertRegex(t.date_str, r"^\d{4}-\d{2}-\d{2}$")
        self.assertRegex(t.time_str, r"^\d{2}:\d{2}:\d{2}$")
        self.assertIn(t.day_of_week, ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"))
        self.assertIsNotNone(t.timezone_name)
        self.assertTrue(t.utc_offset.startswith("UTC"))
        self.assertIn(t.day_of_week, t.formatted)

    def test_relative_dates(self) -> None:
        now = get_current_time()
        tom = get_relative_date(1)
        yest = get_relative_date(-1)
        next_week = get_relative_date(7)

        # Date string validation
        expected_tom_dt = now.dt + timedelta(days=1)
        expected_yest_dt = now.dt - timedelta(days=1)
        self.assertEqual(tom.date_str, expected_tom_dt.strftime("%Y-%m-%d"))
        self.assertEqual(yest.date_str, expected_yest_dt.strftime("%Y-%m-%d"))
        self.assertEqual(next_week.date_str, (now.dt + timedelta(days=7)).strftime("%Y-%m-%d"))

    def test_relative_date_query_parser(self) -> None:
        base = datetime(2026, 11, 3, 10, 0, 0, tzinfo=timezone.utc)  # A Tuesday
        p_tom = parse_relative_date_query("what do we have tomorrow?", base_dt=base)
        self.assertIsNotNone(p_tom)
        assert p_tom is not None
        self.assertEqual(p_tom.day, 4)

        p_yest = parse_relative_date_query("what happened yesterday?", base_dt=base)
        self.assertIsNotNone(p_yest)
        assert p_yest is not None
        self.assertEqual(p_yest.day, 2)

        p_in_3_days = parse_relative_date_query("deliver this in 3 days", base_dt=base)
        self.assertIsNotNone(p_in_3_days)
        assert p_in_3_days is not None
        self.assertEqual(p_in_3_days.day, 6)

        p_next_week = parse_relative_date_query("remind me next week", base_dt=base)
        self.assertIsNotNone(p_next_week)
        assert p_next_week is not None
        self.assertEqual(p_next_week.day, 10)

    def test_time_difference_formatting(self) -> None:
        base = datetime(2026, 11, 3, 12, 0, 0, tzinfo=timezone.utc)
        in_2_hours = base + timedelta(hours=2)
        past_3_hours = base - timedelta(hours=3)
        in_5_days = base + timedelta(days=5, hours=2)

        self.assertIn("in 2 hours", format_time_difference(in_2_hours, base_dt=base))
        self.assertIn("3 hours ago (overdue)", format_time_difference(past_3_hours, base_dt=base))
        self.assertIn("in 5 days", format_time_difference(in_5_days, base_dt=base))

    def test_invalid_timezone_fallback(self) -> None:
        # Invalid timezone should fall back gracefully to local/UTC without crash
        t = get_current_time(tz="Invalid/Imaginary_Zone")
        self.assertIsInstance(t, DateTimeInfo)

    def test_temporal_context_summary(self) -> None:
        summary = get_temporal_context_summary()
        self.assertIn("Current Time:", summary)
        self.assertIn("Today is", summary)
        self.assertIn("Tomorrow is", summary)


class TestSystemAwareness(unittest.TestCase):
    """Tests for safe read-only local system metrics and process inspection."""

    def test_system_health_metrics(self) -> None:
        h = get_system_health()
        self.assertIsInstance(h, SystemHealth)
        self.assertGreater(h.cpu_count, 0)
        self.assertGreaterEqual(h.cpu_percent, 0.0)
        self.assertGreater(h.ram_total_gb, 0.0)
        self.assertGreater(h.ram_used_gb, 0.0)
        self.assertGreaterEqual(h.ram_percent, 0.0)
        self.assertLessEqual(h.ram_percent, 100.0)
        self.assertGreater(h.disk_total_gb, 0.0)
        self.assertIsInstance(h.network_connected, bool)
        self.assertIsNotNone(h.os_name)

    def test_format_system_summary(self) -> None:
        summary = format_system_summary()
        self.assertIn("System State:", summary)
        self.assertIn("CPU:", summary)
        self.assertIn("RAM:", summary)
        self.assertIn("Disk:", summary)
        self.assertIn("Network:", summary)

    def test_top_processes_safety(self) -> None:
        procs = get_top_processes(limit=3)
        self.assertLessEqual(len(procs), 3)
        for p in procs:
            self.assertIn("pid", p)
            self.assertIn("name", p)
            self.assertIn("cpu_percent", p)
            self.assertIn("memory_percent", p)
            # CRITICAL SECURITY: Never expose cmdline or environ
            self.assertNotIn("cmdline", p)
            self.assertNotIn("environ", p)


class TestTaskAndDeadlineAwareness(unittest.TestCase):
    """Tests for SchedulerStore task integration and deadline tracking."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.db_path = self.temp_dir / "test_scheduler.db"
        self.task_mgr = TomTaskManager(db_path=self.db_path)

    def tearDown(self) -> None:
        self.task_mgr.close()
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_task_creation_and_listing(self) -> None:
        tid = self.task_mgr.create_task("Fix pipewire microphone", priority="high")
        self.assertTrue(tid.startswith("task_"))

        tasks = self.task_mgr.list_tasks()
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0].prompt, "Fix pipewire microphone")
        self.assertEqual(tasks[0].priority, "high")
        self.assertEqual(tasks[0].status, "active")

    def test_deadline_and_overdue_detection(self) -> None:
        now = datetime.now().astimezone()
        past_dl = (now - timedelta(hours=2)).isoformat()
        future_dl = (now + timedelta(days=2)).isoformat()

        self.task_mgr.create_task("Overdue audio fix", deadline=past_dl, priority="high")
        self.task_mgr.create_task("Future release", deadline=future_dl, priority="medium")
        self.task_mgr.create_task("Undated chore", priority="low")

        pending = self.task_mgr.get_pending_tasks()
        self.assertEqual(len(pending), 3)

        overdue = self.task_mgr.get_overdue_tasks()
        self.assertEqual(len(overdue), 1)
        self.assertEqual(overdue[0].prompt, "Overdue audio fix")
        self.assertTrue(overdue[0].is_overdue)

    def test_upcoming_tasks(self) -> None:
        now = datetime.now().astimezone()
        self.task_mgr.create_task("Task in 2 days", deadline=(now + timedelta(days=2)).isoformat())
        self.task_mgr.create_task("Task in 20 days", deadline=(now + timedelta(days=20)).isoformat())

        upcoming = self.task_mgr.get_upcoming_tasks(days=7)
        self.assertEqual(len(upcoming), 1)
        self.assertEqual(upcoming[0].prompt, "Task in 2 days")

    def test_task_completion_and_deletion(self) -> None:
        tid = self.task_mgr.create_task("Temporary task")
        self.assertEqual(len(self.task_mgr.get_pending_tasks()), 1)

        self.assertTrue(self.task_mgr.complete_task(tid))
        self.assertEqual(len(self.task_mgr.get_pending_tasks()), 0)
        self.assertEqual(len(self.task_mgr.list_tasks(include_completed=True)), 1)

        self.assertTrue(self.task_mgr.delete_task(tid))
        self.assertEqual(len(self.task_mgr.list_tasks(include_completed=True)), 0)

    def test_format_tasks_summary(self) -> None:
        now = datetime.now().astimezone()
        self.task_mgr.create_task("Critical server patch", priority="high", deadline=(now - timedelta(hours=1)).isoformat())
        summary = self.task_mgr.format_tasks_summary()
        self.assertIn("1 pending", summary)
        self.assertIn("OVERDUE", summary)
        self.assertIn("Critical server patch", summary)


class TestProjectAndActivityAwareness(unittest.TestCase):
    """Tests for persistent project continuity and next step tracking."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.db_path = self.temp_dir / "test_tom_memory.db"
        self.memory = TomMemory(db_path=self.db_path)
        self.proj_mgr = TomProjectManager(memory=self.memory)

    def tearDown(self) -> None:
        self.memory.close()
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_project_status_tracking(self) -> None:
        self.proj_mgr.update_project(
            name="Tom",
            objective="Local personal AI companion",
            tech_stack="Python 3.13, Ollama, Faster-Whisper, Kokoro TTS",
            progress="Phase 4 completed, Phase 5 underway",
            decisions="Use tiny.en for 2.2x speedup",
            blockers="None",
            next_steps="Implement Phase 5 situational awareness",
        )
        p = self.proj_mgr.get_project("Tom")
        self.assertIsNotNone(p)
        assert p is not None
        self.assertEqual(p.name, "Tom")
        self.assertIn("Phase 4 completed", p.progress)
        self.assertIn("tiny.en", p.decisions)
        self.assertIn("Implement Phase 5", p.next_steps)

    def test_answer_where_we_stopped(self) -> None:
        self.proj_mgr.update_project(
            name="Tom",
            progress="Phase 4 long-term memory completed",
            next_steps="Begin Phase 5 situational awareness",
        )
        answer = self.proj_mgr.answer_where_we_stopped("Tom")
        self.assertIn("stand on Tom, boss", answer)
        self.assertIn("Phase 4 long-term memory completed", answer)
        self.assertIn("Begin Phase 5", answer)


class TestUnifiedSituationalEngine(unittest.TestCase):
    """Tests for the central SituationalEngine and situational reasoning."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.mem_db = self.temp_dir / "situational_mem.db"
        self.sched_db = self.temp_dir / "situational_sched.db"
        self.memory = TomMemory(db_path=self.mem_db)
        self.task_mgr = TomTaskManager(db_path=self.sched_db)
        self.proj_mgr = TomProjectManager(memory=self.memory)
        self.engine = SituationalEngine(
            memory=self.memory,
            task_manager=self.task_mgr,
            project_manager=self.proj_mgr,
        )

    def tearDown(self) -> None:
        self.engine.close()
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_build_situational_context_budget(self) -> None:
        ctx = self.engine.build_situational_context()
        self.assertIn("Current Situational Context", ctx)
        self.assertIn("Time & Date:", ctx)
        self.assertIn("Temporal Anchors:", ctx)
        self.assertIn("System State:", ctx)
        # Token ceiling check (<250 words)
        words = len(ctx.split())
        self.assertLess(words, 250)

    def test_deterministic_situational_queries(self) -> None:
        # Time queries
        time_ans = self.engine.answer_situational_query("What time is it?")
        self.assertIsNotNone(time_ans)
        assert time_ans is not None
        self.assertIn("boss", time_ans.lower())
        self.assertIn(":", time_ans)

        # Date queries
        date_ans = self.engine.answer_situational_query("What is today's date?")
        self.assertIsNotNone(date_ans)
        assert date_ans is not None
        self.assertIn("boss", date_ans.lower())

        # Relative date queries
        tom_ans = self.engine.answer_situational_query("What day is tomorrow?")
        self.assertIsNotNone(tom_ans)
        assert tom_ans is not None
        self.assertIn("Tomorrow is", tom_ans)

        # "Where did we stop with Tom?"
        stop_ans = self.engine.answer_situational_query("Where did we stop with Tom?")
        self.assertIsNotNone(stop_ans)
        assert stop_ans is not None
        self.assertIn("boss", stop_ans.lower())

        # "What should I work on next?"
        next_ans = self.engine.answer_situational_query("What should I work on next?")
        self.assertIsNotNone(next_ans)
        assert next_ans is not None
        self.assertIn("boss", next_ans.lower())

        # "What is happening tomorrow?" with zero commitments
        tomorrow_sched = self.engine.answer_situational_query("What is happening tomorrow?")
        self.assertIsNotNone(tomorrow_sched)
        assert tomorrow_sched is not None
        self.assertIn("no scheduled tasks", tomorrow_sched.lower())

        # System health queries
        sys_ans = self.engine.answer_situational_query("How is my system doing?")
        self.assertIsNotNone(sys_ans)
        assert sys_ans is not None
        self.assertIn("CPU:", sys_ans)
        self.assertIn("Memory:", sys_ans)

        # Non-situational queries return None (deferred to LLM)
        unrelated = self.engine.answer_situational_query("Tell me a fictional story about a dragon")
        self.assertIsNone(unrelated)


class TestVoiceStateMachineSituationalIntegration(unittest.TestCase):
    """Test situational queries in hands-free continuous voice state machine."""

    def setUp(self) -> None:
        from openjarvis.speech.audio_stream import AudioStreamManager
        from openjarvis.speech.state_machine import TomVoiceStateMachine
        from openjarvis.speech.wakeword import WakeWordDetector

        mock_audio = MagicMock(spec=AudioStreamManager)
        mock_audio.output_sample_rate = 24000
        mock_wake = MagicMock(spec=WakeWordDetector)
        mock_engine = MagicMock()
        mock_engine.generate.return_value = {"content": "General response, boss."}

        self.machine = TomVoiceStateMachine(
            audio_manager=mock_audio,
            wake_detector=mock_wake,
            engine=mock_engine,
            model_name="qwen2.5:3b",
        )

    def test_voice_answers_time_query(self) -> None:
        resp = self.machine.step_think("Tom, what time is it?")
        self.assertIsNotNone(resp)
        assert resp is not None
        self.assertIn("boss", resp.lower())
        self.assertIn(":", resp)

    def test_voice_answers_where_we_stopped(self) -> None:
        resp = self.machine.step_think("Where did we stop with Tom?")
        self.assertIsNotNone(resp)
        assert resp is not None
        self.assertIn("stand on Tom, boss", resp)

    def test_voice_answers_system_health(self) -> None:
        resp = self.machine.step_think("How is my system doing?")
        self.assertIsNotNone(resp)
        assert resp is not None
        self.assertIn("CPU:", resp)
        self.assertIn("Memory:", resp)


if __name__ == "__main__":
    unittest.main()
