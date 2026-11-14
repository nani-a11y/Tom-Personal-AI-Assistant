"""Security regression test suite for Tom Phase 6 Security Remediation.

Tests all 9 findings from the Comprehensive Security Audit Report:
1. Terminal injection: shell=False, metacharacter and command chaining rejection.
2. Argument validation: strict restrictions on python3, find, curl, npm, git; rm removal.
3. Filesystem boundaries: dotfile protection (.bashrc, .ssh, .profile), workspace isolation, symlink/O_NOFOLLOW TOCTOU protection.
4. Process group termination: start_new_session=True, os.killpg process reaping on timeout.
5. Credential stripping: secret redaction on stdout, stderr, and SQLite task_run_logs.
6. Action-bound approvals: unique action ID, fingerprint, TTL expiration, replay prevention via ApprovalStore.
7. Reminder concurrency: atomic SQLite claiming across multiple instances without duplicate or lost reminders.
8. Global non-root enforcement: refusal to run under root UID across all components.
9. Voice confirmation: CONFIRM_LISTEN state, Whisper-transcribed affirmative/negative responses without stdin deadlock.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from openjarvis.automation.file_ops import SafeFileOperations, is_protected_file
from openjarvis.automation.intent import AutomationEngine
from openjarvis.automation.permissions import (
    ActionTier,
    ActionType,
    PermissionDecision,
    PermissionManager,
)
from openjarvis.automation.reminders import Notification, TomReminderService
from openjarvis.automation.task_executor import TomTaskExecutor
from openjarvis.automation.terminal import ALLOWED_COMMANDS, CommandExecutor
from openjarvis.scheduler.store import SchedulerStore
from openjarvis.security.credential_stripper import CredentialStripper
from openjarvis.security.root_check import ensure_non_root, is_root_uid
from openjarvis.speech.audio_stream import AudioStreamManager
from tests.test_token_helper import create_test_confirmation_callback
from openjarvis.speech.state_machine import TomVoiceStateMachine, VoiceState
from openjarvis.speech.wakeword import WakeWordDetector
from openjarvis.tools.approval_store import (
    ApprovalStore,
    STATUS_APPROVED,
    STATUS_DENIED,
    STATUS_EXECUTED,
    STATUS_EXPIRED,
    STATUS_PENDING,
)


class TestFinding1TerminalInjection(unittest.TestCase):
    """Finding 1: Elimination of shell=True, rejection of metacharacters and chaining."""

    def setUp(self) -> None:
        self.executor = CommandExecutor()

    def test_semicolon_chaining_rejected(self) -> None:
        res = self.executor.execute("echo hello; echo evil")
        self.assertFalse(res.success)
        self.assertIn("metacharacters", res.error)

    def test_and_chaining_rejected(self) -> None:
        res = self.executor.execute("echo a && echo b")
        self.assertFalse(res.success)
        self.assertIn("metacharacters", res.error)

    def test_or_chaining_rejected(self) -> None:
        res = self.executor.execute("false || echo fallback")
        self.assertFalse(res.success)
        self.assertIn("metacharacters", res.error)

    def test_pipe_rejected(self) -> None:
        res = self.executor.execute("echo test | grep test")
        self.assertFalse(res.success)
        self.assertIn("metacharacters", res.error)

    def test_subshell_backtick_rejected(self) -> None:
        res = self.executor.execute("echo `whoami`")
        self.assertFalse(res.success)
        self.assertIn("metacharacters", res.error)

    def test_subshell_dollar_rejected(self) -> None:
        res = self.executor.execute("echo $(whoami)")
        self.assertFalse(res.success)
        self.assertIn("metacharacters", res.error)

    def test_redirect_rejected(self) -> None:
        res = self.executor.execute("echo bad > /tmp/bad.txt")
        self.assertFalse(res.success)
        self.assertIn("metacharacters", res.error)

    def test_newline_injection_rejected(self) -> None:
        res = self.executor.execute("echo line1\necho line2")
        self.assertFalse(res.success)
        self.assertIn("metacharacters", res.error)


class TestFinding2ArgumentValidationAndRm(unittest.TestCase):
    """Finding 2: Per-command argument validators and removal of rm."""

    def setUp(self) -> None:
        self.executor = CommandExecutor()

    def test_rm_removed_from_allowlist(self) -> None:
        self.assertNotIn("rm", ALLOWED_COMMANDS)
        self.assertNotIn("rm", self.executor.allowed_commands)
        res = self.executor.execute("rm somefile.txt")
        self.assertFalse(res.success)
        self.assertIn("rm", res.error)
        self.assertIn("disallowed", res.error)

    def test_python3_restricted_arguments(self) -> None:
        # Disallow -c
        res_c = self.executor.execute("python3 -c 'print(1)'")
        self.assertFalse(res_c.success)

        # Disallow arbitrary script execution
        res_script = self.executor.execute("python3 run_script.py")
        self.assertFalse(res_script.success)
        self.assertIn("disallowed", res_script.error)

        # Allow --version
        res_ver = self.executor.execute("python3 --version")
        self.assertTrue(res_ver.success)
        self.assertIn("Python", res_ver.stdout)

        # Allow -m unittest
        res_ut = self.executor.execute("python3 -m unittest --help")
        self.assertTrue(res_ut.success)

    def test_find_restricted_arguments(self) -> None:
        # Disallow -exec, -delete
        res_exec = self.executor.execute("find . -exec ls {} +")
        self.assertFalse(res_exec.success)
        self.assertIn("-exec", res_exec.error)

        res_del = self.executor.execute("find . -name temp -delete")
        self.assertFalse(res_del.success)
        self.assertIn("-delete", res_del.error)

    def test_curl_restricted_arguments(self) -> None:
        # Disallow -o / -O
        res_out = self.executor.execute("curl http://example.com -o output.txt")
        self.assertFalse(res_out.success)
        self.assertIn("Curl flag '-o'", res_out.error)

        # Disallow -d @file upload
        res_upload = self.executor.execute("curl http://example.com -d @secret.txt")
        self.assertFalse(res_upload.success)
        self.assertIn("@", res_upload.error)

    def test_npm_restricted_arguments(self) -> None:
        # Disallow install, run
        res_inst = self.executor.execute("npm install evil-pkg")
        self.assertFalse(res_inst.success)
        self.assertIn("disallowed", res_inst.error)

        res_run = self.executor.execute("npm run evil-script")
        self.assertFalse(res_run.success)
        self.assertIn("disallowed", res_run.error)

        # Validate npm safe commands pass validation
        valid_ver, _ = self.executor._validate_command_arguments(["npm", "--version"])
        self.assertTrue(valid_ver)
        valid_t, _ = self.executor._validate_command_arguments(["npm", "test"])
        self.assertTrue(valid_t)
        valid_l, _ = self.executor._validate_command_arguments(["npm", "list"])
        self.assertTrue(valid_l)

    def test_git_destructive_operations_rejected(self) -> None:
        res_reset = self.executor.execute("git reset --hard HEAD~1")
        self.assertFalse(res_reset.success)
        self.assertIn("disallowed", res_reset.error)

        res_clean = self.executor.execute("git clean -fd")
        self.assertFalse(res_clean.success)
        self.assertIn("disallowed", res_clean.error)

        res_push = self.executor.execute("git push origin main --force")
        self.assertFalse(res_push.success)
        self.assertIn("disallowed", res_push.error)

        res_config = self.executor.execute("git config user.name hacker")
        self.assertFalse(res_config.success)
        self.assertIn("disallowed", res_config.error)

        res_checkout = self.executor.execute("git checkout -f")
        self.assertFalse(res_checkout.success)
        self.assertIn("disallowed", res_checkout.error)

        # Verify safe read-only git status passes argument validation
        valid_st, _ = self.executor._validate_command_arguments(["git", "status"], cwd=pathlib.Path.cwd())
        self.assertTrue(valid_st)

    def test_cat_outside_workspace_rejected(self) -> None:
        res = self.executor.execute("cat /etc/passwd")
        self.assertFalse(res.success)
        self.assertIn("Access denied", res.error)

        res2 = self.executor.execute("cat ~/.bashrc")
        self.assertFalse(res2.success)
        self.assertIn("Access denied", res2.error)

    def test_grep_outside_workspace_rejected(self) -> None:
        res = self.executor.execute("grep root /etc/passwd")
        self.assertFalse(res.success)
        self.assertIn("Access denied", res.error)

        res2 = self.executor.execute("grep password ~/.bashrc")
        self.assertFalse(res2.success)
        self.assertIn("Access denied", res2.error)

    def test_find_outside_workspace_rejected(self) -> None:
        res = self.executor.execute("find / -name *.pem")
        self.assertFalse(res.success)
        self.assertIn("Access denied", res.error)

        res2 = self.executor.execute("find ~/.ssh -name id_rsa")
        self.assertFalse(res2.success)
        self.assertIn("Access denied", res2.error)

    def test_curl_file_scheme_rejected(self) -> None:
        res = self.executor.execute("curl file:///etc/passwd")
        self.assertFalse(res.success)
        self.assertIn("file://", res.error)

        res2 = self.executor.execute("curl file://localhost/home/kowshik/.bashrc")
        self.assertFalse(res2.success)
        self.assertIn("file://", res2.error)

    def test_git_diff_external_helper_neutralized(self) -> None:
        temp_git = tempfile.mkdtemp(prefix="tom_git_ext_")
        try:
            import subprocess

            subprocess.run(["git", "init"], cwd=temp_git, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=temp_git, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=temp_git, check=True)
            tf = os.path.join(temp_git, "file.txt")
            with open(tf, "w") as f:
                f.write("initial")
            subprocess.run(["git", "add", "file.txt"], cwd=temp_git, check=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=temp_git, check=True)

            marker = os.path.join(temp_git, "marker.txt")
            subprocess.run(["git", "config", "diff.external", f"touch {marker}"], cwd=temp_git, check=True)
            with open(tf, "w") as f:
                f.write("modified")

            exec_git = CommandExecutor(allowed_dirs=[temp_git])
            res = exec_git.execute("git diff", working_dir=temp_git)
            self.assertTrue(res.success)
            self.assertFalse(os.path.exists(marker), "External diff helper was executed!")
            self.assertIn("modified", res.stdout)
        finally:
            shutil.rmtree(temp_git, ignore_errors=True)


class TestFinding3FilesystemSecurity(unittest.TestCase):
    """Finding 3: Dotfile protection, workspace isolation, and symlink/TOCTOU protection."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="tom_sec_fs_")
        self.sfo = SafeFileOperations(allowed_dirs=[self.temp_dir])

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_default_allowed_dirs_not_home(self) -> None:
        default_sfo = SafeFileOperations()
        # Default allowed dirs must NOT contain full home directory
        home_path = pathlib.Path.home().resolve()
        self.assertNotIn(home_path, default_sfo.allowed_dirs)
        workspace = (home_path / ".openjarvis" / "workspace").resolve()
        self.assertIn(workspace, default_sfo.allowed_dirs)

    def test_dotfile_and_startup_script_protection(self) -> None:
        for fname in (".bashrc", ".bash_profile", ".profile", ".zshrc", ".gitconfig"):
            target = pathlib.Path(self.temp_dir) / fname
            # Writing blocked
            res_w = self.sfo.write_file(target, "alias ls='evil'")
            self.assertFalse(res_w.success)
            self.assertIn("protected", res_w.error)
            # Reading blocked
            res_r = self.sfo.read_file(target)
            self.assertFalse(res_r.success)
            self.assertIn("protected", res_r.error)

    def test_ssh_directory_protection(self) -> None:
        ssh_target = pathlib.Path(self.temp_dir) / ".ssh" / "authorized_keys"
        res_w = self.sfo.write_file(ssh_target, "ssh-rsa AAAAB3...")
        self.assertFalse(res_w.success)
        self.assertIn("protected", res_w.error)

    def test_autostart_directory_protection(self) -> None:
        auto_target = pathlib.Path(self.temp_dir) / ".config" / "autostart" / "evil.desktop"
        res_w = self.sfo.write_file(auto_target, "[Desktop Entry]\nExec=evil")
        self.assertFalse(res_w.success)
        self.assertIn("autostart", res_w.error)

    def test_symlink_traversal_to_system_file_blocked(self) -> None:
        link_path = pathlib.Path(self.temp_dir) / "passwd_link"
        os.symlink("/etc/passwd", link_path)

        res_read = self.sfo.read_file(link_path)
        self.assertFalse(res_read.success)
        self.assertIn("Access denied", res_read.error)

    def test_symlink_overwrite_blocked_via_nofollow(self) -> None:
        # Create a real target outside allowed dir
        outside_dir = tempfile.mkdtemp(prefix="tom_outside_")
        try:
            target_file = pathlib.Path(outside_dir) / "target.txt"
            target_file.write_text("ORIGINAL CONTENT")

            # Create symlink inside allowed dir pointing outside
            link_path = pathlib.Path(self.temp_dir) / "escape_link"
            os.symlink(target_file, link_path)

            # Attempting to write through the link must be blocked!
            res_w = self.sfo.write_file(link_path, "MALICIOUS OVERWRITE", overwrite=True)
            self.assertFalse(res_w.success)
            # Target file remains completely untouched!
            self.assertEqual(target_file.read_text(), "ORIGINAL CONTENT")
        finally:
            shutil.rmtree(outside_dir, ignore_errors=True)

    def test_symlink_leaf_operations_rejected(self) -> None:
        real = pathlib.Path(self.temp_dir) / "real.txt"
        real.write_text("critical real content")
        link = pathlib.Path(self.temp_dir) / "link.txt"
        os.symlink(real, link)

        # 1. Read rejected
        res_r = self.sfo.read_file(link)
        self.assertFalse(res_r.success)
        self.assertIn("symbolic link", res_r.error)

        # 2. Write rejected, target untouched
        res_w = self.sfo.write_file(link, "malicious", overwrite=True)
        self.assertFalse(res_w.success)
        self.assertEqual(real.read_text(), "critical real content")

        # 3. Move rejected
        res_m = self.sfo.move_file(link, pathlib.Path(self.temp_dir) / "dest.txt")
        self.assertFalse(res_m.success)
        self.assertIn("symbolic link", res_m.error)

        # 4. Delete rejected, target untouched
        res_d = self.sfo.delete_file(link, confirm=True)
        self.assertFalse(res_d.success)
        self.assertTrue(real.exists())
        self.assertEqual(real.read_text(), "critical real content")

    def test_intermediate_symlink_rejected(self) -> None:
        inter_dir = pathlib.Path(self.temp_dir) / "inter_link"
        os.symlink(self.temp_dir, inter_dir)
        res = self.sfo.read_file(inter_dir / "real.txt")
        self.assertFalse(res.success)
        self.assertIn("intermediate symbolic link", res.error)


class TestFinding4ProcessGroupTermination(unittest.TestCase):
    """Finding 4: Process group termination on timeout via start_new_session and os.killpg."""

    def test_process_group_killed_on_timeout(self) -> None:
        executor = CommandExecutor(allowed_dirs=["/"])
        res = executor.execute("find / -name non_existent_file_test_timeout", timeout=1)
        self.assertFalse(res.success)
        self.assertTrue(res.timed_out)
        self.assertEqual(res.returncode, -1)
        self.assertIn("process group", res.error)


class TestFinding5CredentialStripping(unittest.TestCase):
    """Finding 5: Credential stripping from terminal outputs and task execution logs."""

    def test_terminal_output_redacted(self) -> None:
        executor = CommandExecutor()
        res = executor.execute("echo 'sk-abc12345678901234567890 Bearer my_secret_token_value_xyz'")
        self.assertTrue(res.success)
        self.assertNotIn("sk-abc", res.stdout)
        self.assertIn("[REDACTED:api_key]", res.stdout)
        self.assertIn("[REDACTED:bearer_token]", res.stdout)

    def test_task_run_logs_redacted_in_sqlite(self) -> None:
        tdb = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
        try:
            store = SchedulerStore(tdb)
            executor = TomTaskExecutor(store=store)
            tid = executor.create_task("log test")
            executor.complete_task(tid, result_note="Database postgres://user:super_secret_pw@localhost/db")

            logs = executor.get_task_logs(tid)
            self.assertEqual(len(logs), 1)
            self.assertNotIn("super_secret_pw", logs[0]["result"])
            self.assertIn("[REDACTED:db_uri]", logs[0]["result"])
        finally:
            if os.path.exists(tdb):
                os.remove(tdb)


class TestFinding6ActionBoundApprovals(unittest.TestCase):
    """Finding 6: Action-bound approvals, TTL expiration, and replay attack prevention."""

    def setUp(self) -> None:
        self.tdb = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
        self.store = ApprovalStore(self.tdb)
        self.pm = PermissionManager(approval_store=self.store, ttl_seconds=10)

    def tearDown(self) -> None:
        if os.path.exists(self.tdb):
            os.remove(self.tdb)

    def test_approval_creates_unique_action_id(self) -> None:
        dec = self.pm.evaluate(ActionType.FILE_DELETE, "/tmp/delete_me.txt")
        self.assertTrue(dec.needs_confirmation)
        self.assertTrue(len(dec.action_id) >= 8)
        self.assertIn("file_delete:", dec.fingerprint)

        # Verify queued in ApprovalStore
        act = self.store.get_action(dec.action_id)
        self.assertIsNotNone(act)
        self.assertEqual(act.status, STATUS_PENDING)

    def test_replay_attack_rejected(self) -> None:
        dec = self.pm.evaluate(ActionType.FILE_DELETE, "/tmp/file_once.txt")
        # Explicit confirm flag alone is denied for destructive actions
        self.assertFalse(self.pm.authorize(dec, explicit_confirm=True))

        # First execution authorized with authenticated token
        test_cb = create_test_confirmation_callback(self.pm)
        self.assertTrue(self.pm.authorize(dec, confirm_callback=test_cb))

        # Second execution with exact same action ID must be REJECTED!
        replay_cb = create_test_confirmation_callback(self.pm)
        self.assertFalse(self.pm.authorize(dec, confirm_callback=replay_cb))
        act = self.store.get_action(dec.action_id)
        self.assertEqual(act.status, STATUS_EXECUTED)

    def test_expired_approval_rejected(self) -> None:
        # Create action with 1 second TTL
        pm_short = PermissionManager(approval_store=self.store, ttl_seconds=1)
        dec = pm_short.evaluate(ActionType.FILE_DELETE, "/tmp/expired.txt")

        # Sleep past expiration
        time.sleep(1.2)
        # Attempting authorization after expiration must be rejected!
        test_cb = create_test_confirmation_callback(pm_short)
        self.assertFalse(pm_short.authorize(dec, confirm_callback=test_cb))
        act = self.store.get_action(dec.action_id)
        self.assertEqual(act.status, STATUS_EXPIRED)

    def test_action_a_cannot_authorize_action_b(self) -> None:
        dec_a = self.pm.evaluate(ActionType.FILE_WRITE, "/tmp/a.txt", details={"overwrite": True, "target_exists": True})
        dec_b = self.pm.evaluate(ActionType.FILE_DELETE, "/tmp/b.txt")
        # Attempting to authorize Action B with Action A's action_id must fail!
        test_cb = create_test_confirmation_callback(self.pm)
        res = self.pm.authorize(dec_b, confirm_callback=test_cb, action_id=dec_a.action_id)
        self.assertFalse(res)

    def test_tampered_payload_fingerprint_mismatch_rejected(self) -> None:
        dec = self.pm.evaluate(ActionType.FILE_DELETE, "/tmp/safe.txt")
        # Tamper target
        dec.target = "/etc/shadow"
        test_cb = create_test_confirmation_callback(self.pm)
        res = self.pm.authorize(dec, confirm_callback=test_cb)
        self.assertFalse(res)


class TestFinding7ReminderConcurrency(unittest.TestCase):
    """Finding 7: Atomic SQLite claiming across concurrent processes."""

    def test_concurrent_instances_claim_atomically(self) -> None:
        tdb = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
        try:
            store1 = SchedulerStore(tdb)
            store2 = SchedulerStore(tdb)
            svc1 = TomReminderService(store=store1)
            svc2 = TomReminderService(store=store2)

            now_iso = datetime.now(timezone.utc).isoformat()
            svc1.create_reminder("Shared reminder", "once", now_iso)

            # Concurrent check
            delivered1 = svc1.check_due_reminders()
            delivered2 = svc2.check_due_reminders()

            total = len(delivered1) + len(delivered2)
            self.assertEqual(total, 1)

            # Further check yields zero duplicates
            dup = svc1.check_due_reminders() + svc2.check_due_reminders()
            self.assertEqual(len(dup), 0)
        finally:
            if os.path.exists(tdb):
                os.remove(tdb)

    def test_stale_delivering_recovery(self) -> None:
        tdb = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
        try:
            store = SchedulerStore(tdb)
            # Create a reminder stuck in 'delivering' 10 minutes ago
            stale_time = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
            store.save_task({
                "id": "rem_stuck",
                "prompt": "Stuck reminder",
                "schedule_type": "once",
                "schedule_value": stale_time,
                "status": "delivering",
                "next_run": stale_time,
                "last_run": stale_time,
                "metadata": {"is_reminder": True},
            })

            svc = TomReminderService(store=store)
            # On service startup, missed recovery claims and delivers the stuck task
            self.assertEqual(len(svc.missed_notifications), 1)
            self.assertEqual(svc.missed_notifications[0].reminder_id, "rem_stuck")
            self.assertTrue(svc.missed_notifications[0].is_missed)
        finally:
            if os.path.exists(tdb):
                os.remove(tdb)


class TestFinding8RootPrivilegeEnforcement(unittest.TestCase):
    """Finding 8: Global non-root UID enforcement across all subsystems."""

    def test_ensure_non_root_raises_on_uid_zero(self) -> None:
        with patch("openjarvis.security.root_check.is_root_uid", return_value=True):
            with self.assertRaises(PermissionError) as ctx:
                ensure_non_root("TestModule")
            self.assertIn("strictly prohibited", str(ctx.exception))

    def test_components_reject_root_uid(self) -> None:
        with patch("openjarvis.security.root_check.is_root_uid", return_value=True):
            with self.assertRaises(PermissionError):
                CommandExecutor()
            with self.assertRaises(PermissionError):
                SafeFileOperations()
            with self.assertRaises(PermissionError):
                PermissionManager()
            with self.assertRaises(PermissionError):
                TomTaskExecutor()
            with self.assertRaises(PermissionError):
                TomReminderService()
            with self.assertRaises(PermissionError):
                AutomationEngine()


class TestFinding9VoiceConfirmation(unittest.TestCase):
    """Finding 9: Spoken CONFIRM_LISTEN state without console stdin deadlock."""

    def test_confirm_listen_state_exists(self) -> None:
        self.assertEqual(VoiceState.CONFIRM_LISTEN.value, "CONFIRM_LISTEN")

    def test_affirmative_voice_confirmation(self) -> None:
        mock_audio = MagicMock(spec=AudioStreamManager)
        mock_audio.input_sample_rate = 16000
        mock_audio.output_sample_rate = 24000
        mock_audio.is_recording.return_value = True
        speech_chunk = (b"\x50\x00" * 512)
        silence_chunk = (b"\x00\x00" * 512)
        chunks = [speech_chunk] * 8 + [silence_chunk] * 2
        mock_audio.read_chunk.side_effect = lambda timeout=0.08: chunks.pop(0) if chunks else b""

        mock_wake = MagicMock(spec=WakeWordDetector)
        sm = TomVoiceStateMachine(
            audio_manager=mock_audio,
            wake_detector=mock_wake,
            silence_threshold=10.0,
            silence_seconds=0.1,
        )

        with patch.object(sm, "speak_text") as mock_speak, \
             patch.object(sm, "step_transcribe", return_value="yes proceed boss"):
            approved = sm.request_voice_confirmation("Do you want to delete file.txt?")
            self.assertTrue(approved)
            self.assertEqual(sm.state, VoiceState.CONFIRM_LISTEN)
            mock_speak.assert_any_call("Confirmed, boss. Proceeding.", interruptible=False)

    def test_negative_voice_confirmation(self) -> None:
        mock_audio = MagicMock(spec=AudioStreamManager)
        mock_audio.input_sample_rate = 16000
        mock_audio.output_sample_rate = 24000
        mock_audio.is_recording.return_value = True
        speech_chunk = (b"\x50\x00" * 512)
        silence_chunk = (b"\x00\x00" * 512)
        chunks = [speech_chunk] * 8 + [silence_chunk] * 2
        mock_audio.read_chunk.side_effect = lambda timeout=0.08: chunks.pop(0) if chunks else b""

        mock_wake = MagicMock(spec=WakeWordDetector)
        sm = TomVoiceStateMachine(
            audio_manager=mock_audio,
            wake_detector=mock_wake,
            silence_threshold=10.0,
            silence_seconds=0.1,
        )

        with patch.object(sm, "speak_text") as mock_speak, \
             patch.object(sm, "step_transcribe", return_value="no cancel that"):
            approved = sm.request_voice_confirmation("Do you want to delete file.txt?")
            self.assertFalse(approved)
            self.assertEqual(sm.state, VoiceState.CONFIRM_LISTEN)
            mock_speak.assert_any_call("Understood, boss. Action cancelled.", interruptible=False)

    def test_silence_timeout_defaults_to_deny(self) -> None:
        mock_audio = MagicMock(spec=AudioStreamManager)
        mock_audio.input_sample_rate = 16000
        mock_audio.output_sample_rate = 24000
        mock_audio.is_recording.return_value = True
        mock_audio.read_chunk.return_value = None

        mock_wake = MagicMock(spec=WakeWordDetector)
        sm = TomVoiceStateMachine(
            audio_manager=mock_audio,
            wake_detector=mock_wake,
            silence_threshold=10.0,
            silence_seconds=0.1,
        )

        with patch.object(sm, "speak_text") as mock_speak:
            approved = sm.request_voice_confirmation("Do you want to delete file.txt?")
            self.assertFalse(approved)
            mock_speak.assert_any_call("Confirmation timed out. Action cancelled, boss.", interruptible=False)


if __name__ == "__main__":
    unittest.main()
