"""Phase 8.3 tests for isolated MCP personal task creation (tom_create_task)."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import stat
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from openjarvis.mcp import personal_tasks as ptask_mod
from openjarvis.mcp import tom_server
from openjarvis.mcp.personal_tasks import (
    MAX_PERSONAL_TASK_DESC_BYTES,
    MAX_PERSONAL_TASK_DESC_CHARS,
    MAX_PERSONAL_TASK_TAG_CHARS,
    MAX_PERSONAL_TASK_TAGS,
    MAX_PERSONAL_TASK_TITLE_CHARS,
    PersonalTaskStore,
)
from openjarvis.mcp.tom_server import (
    TOOL_CAPABILITIES,
    TomCreateTaskInput,
    TomCreateTaskOutput,
    TomMCPError,
    TomMCPSecurityContext,
    build_tom_mcp_server,
    run_tom_create_task,
    run_tom_list_tasks,
)
from openjarvis.scheduler.store import SchedulerStore
from openjarvis.security.boundary import BoundaryGuard
from openjarvis.security.capabilities import (
    MCP_EXPLICIT_DENIES,
    Capability,
    CapabilityPolicy,
)


def _call_server(server, name: str, arguments):
    async def _inner():
        if hasattr(server, "get_request_handler"):
            entry = server.get_request_handler("tools/call")
            handler = getattr(entry, "handler", entry)
            return await handler(None, SimpleNamespace(name=name, arguments=arguments))
        from mcp.types import CallToolRequest, CallToolRequestParams

        handler = server.request_handlers[CallToolRequest]
        req = CallToolRequest(
            params=CallToolRequestParams(name=name, arguments=arguments)
        )
        return (await handler(req)).root

    return asyncio.run(_inner())


class TestTomCreateTaskContract:
    """Strict input/output contract, schema validation, and defaults."""

    def test_valid_task_creation_and_permissions(self, tmp_path: Path):
        db_path = tmp_path / ".openjarvis" / "personal_tasks.db"
        out = run_tom_create_task(
            title="Review PR #31",
            description="Check security invariants and tests.\nCafé UTF-8.",
            priority="high",
            due_date="2027-01-15",
            tags=["mcp", "review", "mcp"],
            personal_tasks_db_path=db_path,
        )
        parsed = TomCreateTaskOutput.model_validate(out)
        assert parsed.success is True
        assert parsed.task_id.startswith("ptask_")
        assert parsed.title == "Review PR #31"
        assert parsed.priority == "high"
        assert parsed.due_date == "2027-01-15"
        assert parsed.tags == ["mcp", "review"]
        assert parsed.status == "open"
        assert str(tmp_path) not in json.dumps(out)

        assert db_path.is_file()
        assert stat.S_IMODE(os.stat(db_path.parent).st_mode) == 0o700
        assert stat.S_IMODE(os.stat(db_path).st_mode) == 0o600

    def test_defaults_optional_fields(self, tmp_path: Path):
        db_path = tmp_path / "personal_tasks.db"
        out = run_tom_create_task(
            title="Minimal task",
            personal_tasks_db_path=db_path,
        )
        parsed = TomCreateTaskOutput.model_validate(out)
        assert parsed.priority == "normal"
        assert parsed.due_date is None
        assert parsed.tags == []
        assert parsed.status == "open"

    @pytest.mark.parametrize(
        "bad_args",
        [
            {"title": "   "},
            {"title": "bad\ntitle"},
            {"title": "bad\x00title"},
            {"title": "a" * (MAX_PERSONAL_TASK_TITLE_CHARS + 1)},
            {"title": "ok", "description": "bad\x00desc"},
            {"title": "ok", "description": "x" * (MAX_PERSONAL_TASK_DESC_CHARS + 1)},
            {
                "title": "ok",
                "description": "é" * (MAX_PERSONAL_TASK_DESC_BYTES // 2 + 1),
            },
            {"title": "ok", "priority": "urgent"},
            {"title": "ok", "priority": "medium"},
            {"title": "ok", "due_date": "2027-01-15T10:00:00Z"},
            {"title": "ok", "due_date": "2027-02-30"},
            {"title": "ok", "due_date": "not-a-date"},
            {"title": "ok", "tags": [" "]},
            {"title": "ok", "tags": ["bad\ntag"]},
            {"title": "ok", "tags": ["t" * (MAX_PERSONAL_TASK_TAG_CHARS + 1)]},
            {
                "title": "ok",
                "tags": [f"t{i}" for i in range(MAX_PERSONAL_TASK_TAGS + 1)],
            },
            {"title": "ok", "status": "active"},
            {"title": "ok", "command": "echo hi"},
            {"title": "ok", "schedule_type": "cron"},
            {"title": "ok", "cron": "* * * * *"},
            {"title": "ok", "tools": "shell"},
            {"title": "ok", "webhook": "https://example.com"},
            {"title": "ok", "metadata": {"kind": "scheduler"}},
        ],
    )
    def test_invalid_inputs_and_unknown_fields_rejected(
        self, tmp_path: Path, bad_args: dict
    ):
        db_path = tmp_path / "personal_tasks.db"
        server = build_tom_mcp_server(personal_tasks_db_path=db_path)
        res = _call_server(server, "tom_create_task", bad_args)
        is_err = getattr(res, "is_error", None)
        if is_err is None:
            is_err = getattr(res, "isError", False)
        assert is_err is True
        assert json.loads(res.content[0].text)["error"]["code"] == "VALIDATION_ERROR"
        assert not db_path.exists()

    def test_invalid_unicode_surrogate_rejected(self, tmp_path: Path):
        db_path = tmp_path / "personal_tasks.db"
        with pytest.raises(TomMCPError) as exc_info:
            run_tom_create_task(
                title="bad",
                description="surrogate \ud800 here",
                personal_tasks_db_path=db_path,
            )
        assert exc_info.value.code == "VALIDATION_ERROR"
        assert not db_path.exists()

    def test_input_schema_forbids_extra_fields(self):
        schema = TomCreateTaskInput.model_json_schema()
        assert schema.get("additionalProperties") is False
        for forbidden in ("command", "cron", "schedule_type", "tools", "status"):
            assert forbidden not in schema.get("properties", {})


class TestTomCreateTaskAuthorization:
    """Dedicated tasks:write capability and isolation checks."""

    def test_missing_tasks_write_creates_no_db(self, tmp_path: Path):
        db_path = tmp_path / ".openjarvis" / "personal_tasks.db"
        policy = CapabilityPolicy(default_deny=True)
        policy.deny("mcp", Capability.TASKS_WRITE.value)
        ctx = TomMCPSecurityContext(policy=policy)

        with pytest.raises(TomMCPError) as exc_info:
            run_tom_create_task(
                title="Denied",
                ctx=ctx,
                personal_tasks_db_path=db_path,
            )
        assert exc_info.value.code == "PERMISSION_DENIED"
        assert not db_path.exists()
        assert not db_path.parent.exists()

    def test_authorize_before_validation(self, tmp_path: Path):
        db_path = tmp_path / "personal_tasks.db"
        policy = CapabilityPolicy(default_deny=True)
        ctx = TomMCPSecurityContext(policy=policy)
        server = build_tom_mcp_server(ctx=ctx, personal_tasks_db_path=db_path)
        res = _call_server(server, "tom_create_task", "not-a-dict")
        assert json.loads(res.content[0].text)["error"]["code"] == "PERMISSION_DENIED"
        assert not db_path.exists()

    def test_capabilities_isolated_from_default_and_other_agents(self):
        assert TOOL_CAPABILITIES["tom_create_task"] == Capability.TASKS_WRITE
        policy = TomMCPSecurityContext().policy
        assert policy.check("mcp", Capability.TASKS_WRITE.value)
        for denied in MCP_EXPLICIT_DENIES:
            assert not policy.check("mcp", denied)
        assert not policy.check("mcp", Capability.SCHEDULE_CREATE.value)
        assert not policy.check("mcp", Capability.FILE_WRITE.value)
        assert not policy.check("other_agent", Capability.TASKS_WRITE.value)


class TestTomCreateTaskSchedulerIsolation:
    """Personal tasks are invisible to SchedulerStore/TaskScheduler/TomTaskExecutor."""

    def test_personal_task_never_enters_scheduler_db_and_visible_in_list_tasks(
        self, tmp_path: Path
    ):
        personal_db = tmp_path / "personal_tasks.db"
        sched_db = tmp_path / "scheduler.db"

        # Seed an existing scheduler DB with zero user tasks and one cron job.
        sched_store = SchedulerStore(sched_db)
        sched_store.save_task(
            {
                "id": "cron_job_1",
                "prompt": "Automated nightly job",
                "schedule_type": "cron",
                "schedule_value": "0 2 * * *",
                "status": "active",
                "agent": "simple",
                "tools": "",
                "metadata": {},
            }
        )

        try:
            created = run_tom_create_task(
                title="Plan weekend hike",
                description="Pack water and map",
                priority="high",
                due_date="2027-01-20",
                tags=["personal"],
                personal_tasks_db_path=personal_db,
            )

            # SchedulerStore must have NO personal task and NO new rows.
            sched_tasks = sched_store.list_tasks()
            assert [t["id"] for t in sched_tasks] == ["cron_job_1"]
            assert sched_store.get_task(created["task_id"]) is None
            assert sched_store.get_due_tasks("2099-01-01T00:00:00Z") == []

            # tom_list_tasks returns the personal task (and NOT the cron job).
            from openjarvis.situational.tasks import TomTaskManager

            mgr = TomTaskManager(store=sched_store)
            listed = run_tom_list_tasks(
                limit=10,
                task_manager_getter=lambda: mgr,
                personal_tasks_db_path=personal_db,
            )
            assert listed["count"] == 1
            item = listed["tasks"][0]
            assert item["id"] == created["task_id"]
            assert item["status"] == "open"
            assert item["priority"] == "high"
            assert item["deadline"] == "2027-01-20"
            assert "Plan weekend hike" in item["prompt_wrapped"]
            assert "Automated nightly job" not in json.dumps(listed)
            assert item["prompt_wrapped"].startswith(
                '<untrusted_content source="tom_personal_tasks" type="task">'
            )
        finally:
            sched_store.close()


class TestTomCreateTaskStorageAndLifecycle:
    """Read-only behavior, symlink rejection, rollback, concurrency, ownership."""

    def test_missing_personal_task_db_not_created_by_list_tasks(self, tmp_path: Path):
        missing = tmp_path / "missing_dir" / "personal_tasks.db"
        out = run_tom_list_tasks(
            limit=10,
            task_manager_getter=lambda: None,
            personal_tasks_db_path=missing,
        )
        assert out["count"] == 0
        assert out["tasks"] == []
        assert not missing.exists()
        assert not missing.parent.exists()

    def test_readonly_rejects_write_and_symlink_rejected(self, tmp_path: Path):
        db_path = tmp_path / "personal_tasks.db"
        with PersonalTaskStore(db_path=db_path) as writer:
            writer.create_task(title="Existing")

        with PersonalTaskStore(db_path=db_path, read_only=True) as reader:
            with pytest.raises(sqlite3.OperationalError):
                reader.create_task(title="Should fail")
            assert len(reader.list_tasks()) == 1

        sym_db = tmp_path / "symlink_tasks.db"
        sym_db.symlink_to(db_path)
        with pytest.raises(OSError):
            PersonalTaskStore(db_path=sym_db, read_only=False)

    def test_corrupt_db_returns_sanitized_internal_error(self, tmp_path: Path):
        corrupt = tmp_path / "corrupt.db"
        corrupt.write_bytes(b"NOT A SQLITE DB")
        with pytest.raises(TomMCPError) as exc_info:
            run_tom_create_task(title="Oops", personal_tasks_db_path=corrupt)
        assert exc_info.value.code == "INTERNAL_ERROR"
        assert str(corrupt) not in exc_info.value.message
        assert "sqlite" not in exc_info.value.message.lower()

    def test_concurrent_task_creation_produces_unique_ids(self, tmp_path: Path):
        db_path = tmp_path / "personal_tasks.db"
        # Pre-initialize schema so threads race on INSERT transactions.
        with PersonalTaskStore(db_path=db_path):
            pass

        barrier = threading.Barrier(4)
        results: list = []
        errors: list = []
        lock = threading.Lock()

        def _worker(idx: int):
            try:
                barrier.wait(timeout=5.0)
                with PersonalTaskStore(db_path=db_path) as store:
                    task = store.create_task(title=f"Concurrent {idx}")
                with lock:
                    results.append(task)
            except Exception as exc:
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        assert not errors
        assert len(results) == 4
        assert len({t.id for t in results}) == 4

    def test_ownership_cleanup_default_vs_injected(self, monkeypatch):
        class _SpyStore:
            def __init__(self, *, fail: bool = False):
                self.fail = fail
                self.closed = 0

            def create_task(self, **_kwargs):
                if self.fail:
                    raise sqlite3.OperationalError("boom")
                return ptask_mod.PersonalTask(
                    id="ptask_1234567890ab",
                    title="t",
                    description="",
                    priority="normal",
                    due_date=None,
                    tags=[],
                    status="open",
                    created_at="2027-01-01T00:00:00+00:00",
                )

            def close(self):
                self.closed += 1

        for fail in (False, True):
            spy = _SpyStore(fail=fail)
            monkeypatch.setattr(
                tom_server, "_get_default_personal_task_store", lambda s=spy, **_: s
            )
            if fail:
                with pytest.raises(TomMCPError):
                    run_tom_create_task(title="t")
            else:
                assert run_tom_create_task(title="t")["success"] is True
            assert spy.closed == 1

            injected = _SpyStore(fail=fail)
            if fail:
                with pytest.raises(TomMCPError):
                    run_tom_create_task(
                        title="t", personal_task_store_getter=lambda s=injected: s
                    )
            else:
                assert (
                    run_tom_create_task(
                        title="t", personal_task_store_getter=lambda s=injected: s
                    )["success"]
                    is True
                )
            assert injected.closed == 0


class TestTomCreateTaskContentSecurityAndRateLimit:
    """Fail-closed secret blocking and shared write rate limit."""

    def test_credential_blocked_without_creating_db_or_leaking(
        self, tmp_path: Path, caplog
    ):
        db_path = tmp_path / "personal_tasks.db"
        secret = "sk-1234567890abcdefghijklmnopqrstuvwxyz"
        with pytest.raises(TomMCPError) as exc_info:
            run_tom_create_task(
                title="Secret task",
                description=f"Use key {secret}",
                personal_tasks_db_path=db_path,
            )
        assert exc_info.value.code == "SECURITY_BLOCKED"
        assert secret not in exc_info.value.message
        assert secret not in caplog.text
        assert not db_path.exists()

    def test_scanner_failure_blocks_persistence(self, tmp_path: Path):
        db_path = tmp_path / "personal_tasks.db"

        class _BrokenGuard(BoundaryGuard):
            def scan_outbound(self, content: str, destination: str) -> str:
                raise RuntimeError("scanner crashed")

        ctx = TomMCPSecurityContext(block_guard=_BrokenGuard(mode="block"))
        with pytest.raises(TomMCPError) as exc_info:
            run_tom_create_task(
                title="Safe title",
                ctx=ctx,
                personal_tasks_db_path=db_path,
            )
        assert exc_info.value.code == "SECURITY_BLOCKED"
        assert not db_path.exists()

    def test_write_rate_limit_enforced_and_independent_of_reads(self, tmp_path: Path):
        db_path = tmp_path / "personal_tasks.db"
        ctx = TomMCPSecurityContext()
        run_tom_create_task(title="T1", ctx=ctx, personal_tasks_db_path=db_path)
        run_tom_create_task(title="T2", ctx=ctx, personal_tasks_db_path=db_path)
        with pytest.raises(TomMCPError) as exc_info:
            run_tom_create_task(title="T3", ctx=ctx, personal_tasks_db_path=db_path)
        assert exc_info.value.code == "RATE_LIMITED"
        ctx.authorize("tom_status", Capability.TOOL_INVOKE)

    def test_write_rate_limit_bucket_shared_across_note_and_task(self):
        ctx = TomMCPSecurityContext()
        ctx.authorize("tom_create_note", Capability.NOTES_WRITE)
        ctx.authorize("tom_create_task", Capability.TASKS_WRITE)
        with pytest.raises(TomMCPError) as exc_info:
            ctx.authorize("tom_create_task", Capability.TASKS_WRITE)
        assert exc_info.value.code == "RATE_LIMITED"
        with pytest.raises(TomMCPError) as note_exc:
            ctx.authorize("tom_create_note", Capability.NOTES_WRITE)
        assert note_exc.value.code == "RATE_LIMITED"
