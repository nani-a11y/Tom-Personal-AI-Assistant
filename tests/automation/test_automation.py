"""Unit test suite for Tom Phase 6: Task Execution & Local Automation.

Covers:
- Reminders: One-time, interval, daily recurring, restart persistence, missed recovery, duplicate prevention.
- Tasks: CRUD, priority/deadline preservation, update, cancel, execution, error logs in SQLite.
- File Operations: Permitted boundaries, path traversal protection, sensitive credential blocking, overwrite protection, deletion confirmation.
- Terminal Execution: Allowlist enforcement, dangerous pattern rejection, timeout handling, confirmation gate, no root.
- Permissions: Action tiers (READ_ONLY, REVERSIBLE, DESTRUCTIVE), human explanation, denied actions stay denied.
- Natural Language & Parity: Ambiguity detection, intent parsing, voice/text parity with Tom persona ("boss").
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from openjarvis.automation.file_ops import FileOperationResult, SafeFileOperations
from openjarvis.automation.intent import AutomationEngine, AutomationIntentParser, get_automation_engine
from openjarvis.automation.permissions import (
    ActionTier,
    ActionType,
    PermissionDecision,
    PermissionManager,
)
from openjarvis.automation.reminders import Notification, ReminderItem, TomReminderService
from openjarvis.automation.task_executor import TaskExecutionResult, TomTaskExecutor
from openjarvis.automation.terminal import CommandExecutor, CommandResult
from openjarvis.scheduler.store import SchedulerStore
from tests.test_token_helper import create_test_confirmation_callback


class TestPermissions(unittest.TestCase):
    """Test permission tiers, authorization, and confirmation gates."""

    def setUp(self) -> None:
        self.pm = PermissionManager()

    def test_read_only_tier_auto_permitted(self) -> None:
        dec = self.pm.evaluate(ActionType.FILE_READ, "/home/kowshik/test.txt")
        self.assertEqual(dec.tier, ActionTier.READ_ONLY)
        self.assertTrue(dec.allowed)
        self.assertFalse(dec.needs_confirmation)
        self.assertTrue(self.pm.authorize(dec))

    def test_reversible_tier_auto_permitted(self) -> None:
        dec = self.pm.evaluate(ActionType.DIR_CREATE, "/home/kowshik/Projects")
        self.assertEqual(dec.tier, ActionTier.REVERSIBLE)
        self.assertTrue(dec.allowed)
        self.assertFalse(dec.needs_confirmation)
        self.assertTrue(self.pm.authorize(dec))

    def test_destructive_action_requires_confirmation(self) -> None:
        dec = self.pm.evaluate(ActionType.FILE_DELETE, "/home/kowshik/old.txt")
        self.assertEqual(dec.tier, ActionTier.DESTRUCTIVE)
        self.assertTrue(dec.allowed)
        self.assertTrue(dec.needs_confirmation)
        self.assertIn("Permanently delete", dec.explanation)

        # Denied without confirm callback or flag
        self.assertFalse(self.pm.authorize(dec))

        # Denied if callback returns False
        self.assertFalse(self.pm.authorize(dec, confirm_callback=lambda _: False))

        # Denied if callback returns bare boolean True (arbitrary callbacks cannot authorize destructive actions)
        self.assertFalse(self.pm.authorize(dec, confirm_callback=lambda _: True))

        # Denied if unauthenticated explicit_confirm=True is passed
        self.assertFalse(self.pm.authorize(dec, explicit_confirm=True))

        # Approved if a valid HumanInteractiveToken callback is supplied
        test_cb = create_test_confirmation_callback(self.pm)
        self.assertTrue(self.pm.authorize(dec, confirm_callback=test_cb))

        # Replay attempt on already executed action is strictly rejected even with a valid token
        replay_cb = create_test_confirmation_callback(self.pm)
        self.assertFalse(self.pm.authorize(dec, confirm_callback=replay_cb))

    def test_file_write_overwrite_becomes_destructive(self) -> None:
        dec_new = self.pm.evaluate(ActionType.FILE_WRITE, "/tmp/new.txt", details={"overwrite": False, "target_exists": False})
        self.assertEqual(dec_new.tier, ActionTier.REVERSIBLE)
        self.assertFalse(dec_new.needs_confirmation)

        dec_overwrite = self.pm.evaluate(ActionType.FILE_WRITE, "/tmp/exist.txt", details={"overwrite": True, "target_exists": True})
        self.assertEqual(dec_overwrite.tier, ActionTier.DESTRUCTIVE)
        self.assertTrue(dec_overwrite.needs_confirmation)


class TestSafeFileOperations(unittest.TestCase):
    """Test safe file operations, path traversal, sensitive file protection, and confirmations."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="tom_file_test_")
        self.pm = PermissionManager()
        self.ops = SafeFileOperations(allowed_dirs=[self.temp_dir], permission_manager=self.pm)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_list_and_create_directory(self) -> None:
        sub_dir = Path(self.temp_dir) / "test_folder"
        res_mkdir = self.ops.create_directory(sub_dir)
        self.assertTrue(res_mkdir.success)
        self.assertTrue(sub_dir.exists())

        res_list = self.ops.list_directory(self.temp_dir)
        self.assertTrue(res_list.success)
        names = [e["name"] for e in res_list.entries]
        self.assertIn("test_folder", names)

    def test_read_write_file(self) -> None:
        fpath = Path(self.temp_dir) / "note.txt"
        res_write = self.ops.write_file(fpath, "Hello Boss!")
        self.assertTrue(res_write.success)

        res_read = self.ops.read_file(fpath)
        self.assertTrue(res_read.success)
        self.assertEqual(res_read.content, "Hello Boss!")

    def test_overwrite_protection(self) -> None:
        fpath = Path(self.temp_dir) / "important.txt"
        self.ops.write_file(fpath, "Version 1")

        # Overwrite without flag fails
        res_fail = self.ops.write_file(fpath, "Version 2", overwrite=False)
        self.assertFalse(res_fail.success)
        self.assertIn("already exists", res_fail.error)
        self.assertEqual(self.ops.read_file(fpath).content, "Version 1")

        # Overwrite with flag but without interactive token fails (destructive action requires token)
        res_fail_unconfirmed = self.ops.write_file(fpath, "Version 2", overwrite=True)
        self.assertFalse(res_fail_unconfirmed.success)

        # Overwrite with flag and authenticated HumanInteractiveToken callback succeeds
        test_cb = create_test_confirmation_callback(self.pm)
        res_ok = self.ops.write_file(fpath, "Version 2", overwrite=True, confirm_callback=test_cb)
        self.assertTrue(res_ok.success)
        self.assertEqual(self.ops.read_file(fpath).content, "Version 2")

    def test_path_traversal_blocked(self) -> None:
        traversal = Path(self.temp_dir) / "../../../etc/passwd"
        res = self.ops.read_file(traversal)
        self.assertFalse(res.success)
        self.assertIn("Access denied", res.error)

    def test_forbidden_system_root_blocked(self) -> None:
        res = self.ops.read_file("/etc/shadow")
        self.assertFalse(res.success)
        self.assertIn("Access denied", res.error)

    def test_sensitive_file_blocked(self) -> None:
        # File matching .env in allowed directory
        env_file = Path(self.temp_dir) / ".env"
        # Attempt to write sensitive file
        res = self.ops.write_file(env_file, "SECRET_KEY=12345")
        self.assertFalse(res.success)
        self.assertIn("sensitive", res.error)

    def test_delete_file_requires_confirmation(self) -> None:
        fpath = Path(self.temp_dir) / "scratch.txt"
        self.ops.write_file(fpath, "temp content")

        # Deletion without confirm flag fails
        res_no_confirm = self.ops.delete_file(fpath, confirm=False)
        self.assertFalse(res_no_confirm.success)
        self.assertTrue(fpath.exists())

        # Deletion with unauthenticated confirm=True is denied
        res_unauth = self.ops.delete_file(fpath, confirm=True)
        self.assertFalse(res_unauth.success)
        self.assertTrue(fpath.exists())

        # Deletion with authenticated HumanInteractiveToken callback succeeds
        test_cb = create_test_confirmation_callback(self.pm)
        res_confirm = self.ops.delete_file(fpath, confirm_callback=test_cb)
        self.assertTrue(res_confirm.success)
        self.assertFalse(fpath.exists())


class TestControlledTerminal(unittest.TestCase):
    """Test terminal command execution, allowlist, dangerous command rejection, and timeouts."""

    def setUp(self) -> None:
        self.pm = PermissionManager()
        self.executor = CommandExecutor(permission_manager=self.pm)

    def test_allowed_command_execution(self) -> None:
        res = self.executor.execute("echo 'Hello Tom'")
        self.assertTrue(res.success)
        self.assertIn("Hello Tom", res.stdout)
        self.assertEqual(res.returncode, 0)

    def test_unauthorized_binary_rejected(self) -> None:
        res = self.executor.execute("unknown_malicious_binary_xyz --test")
        self.assertFalse(res.success)
        self.assertIn("not in the permitted allowlist", res.error)

    def test_sudo_and_privilege_escalation_rejected(self) -> None:
        res_sudo = self.executor.execute("sudo ls /root")
        self.assertFalse(res_sudo.success)
        self.assertIn("Rejected dangerous or privileged pattern", res_sudo.error)

        res_su = self.executor.execute("su root -c whoami")
        self.assertFalse(res_su.success)
        self.assertIn("Rejected dangerous or privileged pattern", res_su.error)

    def test_fork_bomb_and_shell_pipe_rejected(self) -> None:
        res_fork = self.executor.execute(":(){ :|:& };:")
        self.assertFalse(res_fork.success)

        res_pipe = self.executor.execute("echo 'rm -rf /' | sh")
        self.assertFalse(res_pipe.success)
        self.assertIn("Rejected dangerous", res_pipe.error)

    def test_rm_rf_root_rejected(self) -> None:
        res = self.executor.execute("rm -rf /")
        self.assertFalse(res.success)

    def test_destructive_command_requires_confirmation(self) -> None:
        temp_f = tempfile.NamedTemporaryFile(delete=False)
        temp_f.close()
        try:
            # 1. By default, rm is rejected as disallowed; deletions must use SafeFileOperations
            res_rm_disallowed = self.executor.execute(f"rm {temp_f.name}", confirm=False)
            self.assertFalse(res_rm_disallowed.success)
            self.assertIn("disallowed", res_rm_disallowed.error)
            self.assertTrue(os.path.exists(temp_f.name))

            # 2. When configured with a destructive command, confirmation is strictly enforced
            exec_destructive = CommandExecutor(allowed_commands={"rm"}, permission_manager=self.pm)
            res_denied = exec_destructive.execute(f"rm {temp_f.name}", confirm=False)
            self.assertFalse(res_denied.success)
            self.assertTrue(os.path.exists(temp_f.name))

            # Unauthenticated confirm=True is denied
            res_unauth = exec_destructive.execute(f"rm {temp_f.name}", confirm=True)
            self.assertFalse(res_unauth.success)
            self.assertTrue(os.path.exists(temp_f.name))

            # With authenticated HumanInteractiveToken callback: approved
            test_cb = create_test_confirmation_callback(self.pm)
            res_approved = exec_destructive.execute(f"rm {temp_f.name}", confirm_callback=test_cb)
            self.assertTrue(res_approved.success)
            self.assertFalse(os.path.exists(temp_f.name))
        finally:
            if os.path.exists(temp_f.name):
                os.remove(temp_f.name)

    def test_timeout_handling(self) -> None:
        # Long-running command with timeout set to 1 second
        executor = CommandExecutor(allowed_dirs=["/"])
        cmd = "find / -name non_existent_test_12345"
        res = executor.execute(cmd, timeout=1)
        self.assertFalse(res.success)
        self.assertTrue(res.timed_out)
        self.assertIn("timed out", res.error)


class TestTaskExecution(unittest.TestCase):
    """Test task execution, status tracking, run logs in SQLite, and priority."""

    def setUp(self) -> None:
        self.temp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.temp_db.close()
        self.store = SchedulerStore(self.temp_db.name)
        self.executor = TomTaskExecutor(store=self.store)

    def tearDown(self) -> None:
        self.executor.close()
        if os.path.exists(self.temp_db.name):
            os.remove(self.temp_db.name)

    def test_task_crud_lifecycle(self) -> None:
        dl = (datetime.now(timezone.utc) + timedelta(days=2)).isoformat()
        tid = self.executor.create_task(
            prompt="Refactor database indexes",
            priority="high",
            deadline=dl,
        )
        self.assertTrue(tid.startswith("task_"))

        task = self.executor.get_task(tid)
        self.assertIsNotNone(task)
        self.assertEqual(task["prompt"], "Refactor database indexes")
        self.assertEqual(task["metadata"]["priority"], "high")
        self.assertEqual(task["status"], "active")

        # Update task
        updated = self.executor.update_task(tid, prompt="Refactor database tables", priority="medium")
        self.assertTrue(updated)
        t_updated = self.executor.get_task(tid)
        self.assertEqual(t_updated["prompt"], "Refactor database tables")
        self.assertEqual(t_updated["metadata"]["priority"], "medium")

        # Cancel task
        cancelled = self.executor.cancel_task(tid, reason="No longer needed")
        self.assertTrue(cancelled)
        self.assertEqual(self.executor.get_task(tid)["status"], "cancelled")

    def test_task_execution_logging(self) -> None:
        # Create a command task
        tid = self.executor.create_task(
            prompt="run: echo 'automation task test'",
            priority="high",
        )
        res: TaskExecutionResult = self.executor.execute_task(tid)
        self.assertTrue(res.success)
        self.assertIn("automation task test", res.result)
        self.assertGreaterEqual(res.duration_seconds, 0.0)

        # Verify run logged in task_run_logs
        logs = self.executor.get_task_logs(tid)
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["success"], 1)
        self.assertIn("automation task test", logs[0]["result"])

        # Verify task marked completed
        task = self.executor.get_task(tid)
        self.assertEqual(task["status"], "completed")

    def test_failed_task_execution_logging(self) -> None:
        # Create a task that attempts an unauthorized command
        tid = self.executor.create_task(prompt="run: sudo rm -rf /root")
        res = self.executor.execute_task(tid)
        self.assertFalse(res.success)
        self.assertIn("Rejected", res.error)

        logs = self.executor.get_task_logs(tid)
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["success"], 0)
        self.assertIn("Rejected", logs[0]["error"])


class TestReminders(unittest.TestCase):
    """Test persistent reminders, recurring calculations, missed recovery, and duplicate suppression."""

    def setUp(self) -> None:
        self.temp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.temp_db.close()
        self.store = SchedulerStore(self.temp_db.name)
        self.svc = TomReminderService(store=self.store, poll_interval_seconds=0.2)

    def tearDown(self) -> None:
        self.svc.close()
        if os.path.exists(self.temp_db.name):
            os.remove(self.temp_db.name)

    def test_one_time_reminder_creation_and_delivery(self) -> None:
        due_iso = (datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat()
        item = self.svc.create_reminder(
            message="Take medicine",
            schedule_type="once",
            schedule_value=due_iso,
        )
        self.assertEqual(item.message, "Take medicine")
        self.assertEqual(item.status, "active")

        # Before due time: no notifications
        past_now = datetime.fromisoformat(due_iso) - timedelta(seconds=5)
        notifs_early = self.svc.check_due_reminders(now=past_now)
        self.assertEqual(len(notifs_early), 0)

        # At/after due time: notification delivered
        after_now = datetime.fromisoformat(due_iso) + timedelta(seconds=1)
        delivered = self.svc.check_due_reminders(now=after_now)
        self.assertEqual(len(delivered), 1)
        self.assertEqual(delivered[0].message, "Take medicine")
        self.assertFalse(delivered[0].is_missed)

        # Duplicate suppression: calling check_due_reminders again yields 0
        duplicate = self.svc.check_due_reminders(now=after_now)
        self.assertEqual(len(duplicate), 0)

    def test_restart_persistence(self) -> None:
        due_iso = (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat()
        self.svc.create_reminder("Review pull request", "once", due_iso)

        # Simulate service restart with new instance sharing database
        new_svc = TomReminderService(store=self.store)
        try:
            rems = new_svc.list_reminders()
            self.assertEqual(len(rems), 1)
            self.assertEqual(rems[0].message, "Review pull request")
        finally:
            new_svc.close()

    def test_interval_reminder_recurrence(self) -> None:
        # Every 60 seconds
        item = self.svc.create_reminder("Drink water", "interval", "60")
        self.assertEqual(item.schedule_type, "interval")

        # First trigger
        now1 = datetime.now(timezone.utc) + timedelta(seconds=65)
        notifs = self.svc.check_due_reminders(now=now1)
        self.assertEqual(len(notifs), 1)

        # Task remains active with updated next_run in the future
        rem_updated = self.svc.list_reminders()[0]
        self.assertEqual(rem_updated.status, "active")
        self.assertIsNotNone(rem_updated.remind_at_iso)

    def test_missed_reminder_recovery_after_downtime(self) -> None:
        # Create a reminder in the past (simulating downtime when Tom was closed)
        past_time = (datetime.now(timezone.utc) - timedelta(minutes=15)).isoformat()
        self.store.save_task({
            "id": "rem_downtime",
            "prompt": "Call vendor",
            "schedule_type": "once",
            "schedule_value": past_time,
            "status": "active",
            "next_run": past_time,
            "metadata": {"is_reminder": True},
        })

        # Start a new service instance: should detect missed reminder
        recovery_svc = TomReminderService(store=self.store)
        try:
            missed = recovery_svc.missed_notifications
            self.assertEqual(len(missed), 1)
            self.assertEqual(missed[0].message, "Call vendor")
            self.assertTrue(missed[0].is_missed)
            self.assertIn("Missed Reminder", missed[0].formatted_text())
        finally:
            recovery_svc.close()


class TestIntentParsingAndVoiceTextParity(unittest.TestCase):
    """Test natural language intent parsing, ambiguity detection, and Tom responses."""

    def test_reminder_intents(self) -> None:
        # "remind me in 30 minutes to call Ravi"
        intent = AutomationIntentParser.parse("Tom, remind me in 30 minutes to call Ravi")
        self.assertIsNotNone(intent)
        self.assertEqual(intent.action_type, "reminder_create")
        self.assertEqual(intent.target, "call Ravi")
        self.assertEqual(intent.params["schedule_type"], "once")

        # "remind me every day at 8 AM to stretch"
        intent_daily = AutomationIntentParser.parse("remind me every day at 8 AM to stretch")
        self.assertIsNotNone(intent_daily)
        self.assertEqual(intent_daily.action_type, "reminder_create")
        self.assertEqual(intent_daily.params["schedule_type"], "daily")
        self.assertEqual(intent_daily.params["schedule_value"], "08:00")

    def test_file_and_task_intents(self) -> None:
        intent_mkdir = AutomationIntentParser.parse("Tom, create a folder called ProjectArchive")
        self.assertIsNotNone(intent_mkdir)
        self.assertEqual(intent_mkdir.action_type, "dir_create")
        self.assertEqual(intent_mkdir.target, "ProjectArchive")

        intent_tasks = AutomationIntentParser.parse("Tom, show my pending tasks")
        self.assertIsNotNone(intent_tasks)
        self.assertEqual(intent_tasks.action_type, "task_list")

    def test_ambiguity_detection(self) -> None:
        # "delete that file" without specifics
        intent_amb = AutomationIntentParser.parse("Tom, delete that file")
        self.assertIsNotNone(intent_amb)
        self.assertTrue(intent_amb.is_ambiguous)
        self.assertIn("Which file would you like me to delete, boss?", intent_amb.clarification_question)

        # "remind me later" without details
        intent_rem_amb = AutomationIntentParser.parse("remind me later")
        self.assertIsNotNone(intent_rem_amb)
        self.assertTrue(intent_rem_amb.is_ambiguous)
        self.assertIn("What would you like me to remind you about, and when, boss?", intent_rem_amb.clarification_question)

    def test_engine_process_query_response(self) -> None:
        engine = get_automation_engine()
        # Direct answer addresses user as "boss"
        resp = engine.process_query("Tom, delete that file")
        self.assertIsNotNone(resp)
        self.assertIn("boss", resp.lower())


if __name__ == "__main__":
    unittest.main()
