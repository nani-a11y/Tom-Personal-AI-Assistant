"""Phase 8.5 tests for isolated MCP personal task editing (tom_update_task)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from openjarvis.mcp import tom_server
from openjarvis.mcp.personal_tasks import PersonalTaskStore
from openjarvis.mcp.tom_server import (
    TOOL_CAPABILITIES,
    TomMCPError,
    TomMCPSecurityContext,
    TomUpdateTaskInput,
    TomUpdateTaskOutput,
    build_tom_mcp_server,
    run_tom_complete_task,
    run_tom_create_task,
    run_tom_update_task,
)
from openjarvis.security.boundary import BoundaryGuard
from openjarvis.security.capabilities import (
    Capability,
    CapabilityPolicy,
    build_mcp_capability_policy,
)


def _call_server(server, name: str, arguments):
    """Invoke a tool through the built MCP server handler (v1 or v2)."""

    async def _run():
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

    return asyncio.run(_run())


def _is_error(res) -> bool:
    if hasattr(res, "root"):
        res = res.root
    return bool(getattr(res, "is_error", getattr(res, "isError", False)))


def _payload(res) -> dict:
    if hasattr(res, "root"):
        res = res.root
    content = getattr(res, "content", [])
    assert content
    return json.loads(content[0].text)


class TestTomUpdateTaskContract:
    """Field updates, omission vs null semantics, and strict schema validation."""

    def test_update_each_field_and_preserve_omitted_fields(self, tmp_path: Path):
        db_path = tmp_path / "personal_tasks.db"
        created = run_tom_create_task(
            title="Original title",
            description="Original description",
            priority="low",
            due_date="2027-01-15",
            tags=["alpha", "beta"],
            personal_tasks_db_path=db_path,
        )
        task_id = created["task_id"]
        created_at = created["created_at"]

        # Update title only.
        out = run_tom_update_task(
            task_id=task_id,
            title="Updated title",
            personal_tasks_db_path=db_path,
        )
        parsed = TomUpdateTaskOutput.model_validate(out)
        assert parsed.task_id == task_id
        assert parsed.created_at == created_at
        assert parsed.title == "Updated title"
        assert parsed.description == "Original description"
        assert parsed.priority == "low"
        assert parsed.due_date == "2027-01-15"
        assert parsed.tags == ["alpha", "beta"]
        assert parsed.status == "open"

        # Update description only.
        out = run_tom_update_task(
            task_id=task_id,
            description="Updated description",
            personal_tasks_db_path=db_path,
        )
        assert out["title"] == "Updated title"
        assert out["description"] == "Updated description"

        # Update priority only.
        out = run_tom_update_task(
            task_id=task_id, priority="high", personal_tasks_db_path=db_path
        )
        assert out["priority"] == "high"
        assert out["description"] == "Updated description"

        # Update due_date only.
        out = run_tom_update_task(
            task_id=task_id, due_date="2027-06-30", personal_tasks_db_path=db_path
        )
        assert out["due_date"] == "2027-06-30"

        # Explicit due_date=None clears due_date without affecting other fields.
        out = run_tom_update_task(
            task_id=task_id, due_date=None, personal_tasks_db_path=db_path
        )
        assert out["due_date"] is None
        assert out["title"] == "Updated title"

        # Update tags only (deduplicates).
        out = run_tom_update_task(
            task_id=task_id,
            tags=["work", "work", "focus"],
            personal_tasks_db_path=db_path,
        )
        assert out["tags"] == ["work", "focus"]
        assert out["created_at"] == created_at

    def test_update_multiple_fields_atomically(self, tmp_path: Path):
        db_path = tmp_path / "personal_tasks.db"
        created = run_tom_create_task(
            title="Old",
            description="Old desc",
            priority="normal",
            personal_tasks_db_path=db_path,
        )
        out = run_tom_update_task(
            task_id=created["task_id"],
            title="New",
            description="New desc",
            priority="high",
            due_date="2027-05-01",
            tags=["urgent"],
            personal_tasks_db_path=db_path,
        )
        assert out["task_id"] == created["task_id"]
        assert out["created_at"] == created["created_at"]
        assert out["title"] == "New"
        assert out["description"] == "New desc"
        assert out["priority"] == "high"
        assert out["due_date"] == "2027-05-01"
        assert out["tags"] == ["urgent"]

    def test_empty_update_and_non_nullable_nulls_rejected(self, tmp_path: Path):
        db_path = tmp_path / "personal_tasks.db"
        created = run_tom_create_task(title="Keep me", personal_tasks_db_path=db_path)
        task_id = created["task_id"]

        with pytest.raises(TomMCPError) as exc_info:
            run_tom_update_task(task_id=task_id, personal_tasks_db_path=db_path)
        assert exc_info.value.code == "VALIDATION_ERROR"

        for field_name in ("title", "description", "priority", "tags"):
            with pytest.raises(TomMCPError) as exc_info:
                run_tom_update_task(
                    task_id=task_id,
                    personal_tasks_db_path=db_path,
                    **{field_name: None},
                )
            assert exc_info.value.code == "VALIDATION_ERROR"

    @pytest.mark.parametrize(
        "bad_args",
        [
            {"task_id": "ptask_0123456789ab", "title": "x", "status": "completed"},
            {
                "task_id": "ptask_0123456789ab",
                "title": "x",
                "completed_at": "2027-01-01T00:00:00Z",
            },
            {"task_id": "ptask_0123456789ab", "title": "x", "db_path": "/tmp/a.db"},
            {"task_id": "ptask_0123456789ab", "title": "x", "command": "rm -rf /"},
            {"task_id": "ptask_0123456789ab", "title": "   "},
            {"task_id": "ptask_0123456789ab", "title": "bad\ntitle"},
            {"task_id": "ptask_0123456789ab", "title": "x" * 161},
            {"task_id": "ptask_0123456789ab", "description": "x" * 4001},
            {"task_id": "ptask_0123456789ab", "priority": "urgent"},
            {"task_id": "ptask_0123456789ab", "due_date": "2027-02-30"},
            {"task_id": "ptask_0123456789ab", "due_date": "2027-02-01T10:00:00Z"},
            {"task_id": "ptask_0123456789ab", "tags": ["ok"] * 11},
            {"task_id": "ptask_0123456789ab", "tags": ["bad\ntag"]},
            {"task_id": "ptask_0123456789ab' OR '1'='1", "title": "x"},
        ],
    )
    def test_invalid_and_forbidden_inputs_rejected_via_mcp(
        self, bad_args, tmp_path: Path
    ):
        db_path = tmp_path / "personal_tasks.db"
        server = build_tom_mcp_server(personal_tasks_db_path=db_path)
        res = _call_server(server, "tom_update_task", bad_args)
        assert _is_error(res)
        assert _payload(res)["error"]["code"] == "VALIDATION_ERROR"
        assert not db_path.exists()

    def test_input_schema_has_additional_properties_false(self):
        schema = TomUpdateTaskInput.model_json_schema()
        assert schema.get("additionalProperties") is False
        assert schema["required"] == ["task_id"]


class TestTomUpdateTaskLifecycleAndConcurrency:
    """Not-found, completed immutability, concurrency, and indexes."""

    def test_missing_task_returns_not_found_without_creating_db(self, tmp_path: Path):
        db_path = tmp_path / "missing_personal_tasks.db"
        with pytest.raises(TomMCPError) as exc_info:
            run_tom_update_task(
                task_id="ptask_0123456789ab",
                title="Nope",
                personal_tasks_db_path=db_path,
            )
        assert exc_info.value.code == "NOT_FOUND"
        assert str(db_path) not in exc_info.value.message
        assert not db_path.exists()

    def test_completed_task_cannot_be_edited(self, tmp_path: Path):
        db_path = tmp_path / "personal_tasks.db"
        created = run_tom_create_task(title="Done soon", personal_tasks_db_path=db_path)
        run_tom_complete_task(
            task_id=created["task_id"], personal_tasks_db_path=db_path
        )

        with pytest.raises(TomMCPError) as exc_info:
            run_tom_update_task(
                task_id=created["task_id"],
                title="Try edit",
                personal_tasks_db_path=db_path,
            )
        assert exc_info.value.code == "TASK_COMPLETED"
        assert str(db_path) not in exc_info.value.message

        with PersonalTaskStore(db_path=db_path, read_only=True) as store:
            item = store.list_tasks(include_completed=True)[0]
            assert item.title == "Done soon"
            assert item.status == "completed"

    def test_concurrent_updates_do_not_corrupt_data_or_indexes(self, tmp_path: Path):
        db_path = tmp_path / "personal_tasks.db"
        created = run_tom_create_task(title="Initial", personal_tasks_db_path=db_path)
        other = run_tom_create_task(title="Untouched", personal_tasks_db_path=db_path)

        def _update(idx: int):
            with PersonalTaskStore(db_path=db_path) as store:
                return store.update_task(
                    task_id=created["task_id"],
                    title=f"Title {idx}",
                    description=f"Desc {idx}",
                )

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_update, range(6)))

        assert len(results) == 6
        with PersonalTaskStore(db_path=db_path, read_only=True) as store:
            by_id = {t.id: t for t in store.list_tasks(include_completed=True)}
            assert by_id[other["task_id"]].title == "Untouched"
            assert by_id[created["task_id"]].title.startswith("Title ")
            assert by_id[created["task_id"]].created_at == created["created_at"]

        conn = sqlite3.connect(str(db_path))
        try:
            indexes = {r[1] for r in conn.execute("PRAGMA index_list(personal_tasks)")}
            assert "idx_personal_tasks_created_at" in indexes
            assert "idx_personal_tasks_priority" in indexes
            assert "idx_personal_tasks_status" in indexes
        finally:
            conn.close()


class TestTomUpdateTaskSecurityAndRateLimit:
    """Content blocking, scanner failure, authz, symlink, cancel, rate limit."""

    def test_secret_and_scanner_failure_block_update(self, tmp_path: Path):
        db_path = tmp_path / "personal_tasks.db"
        created = run_tom_create_task(title="Safe", personal_tasks_db_path=db_path)
        secret = "sk-1234567890abcdefghijklmnopqrstuvwxyz"

        with pytest.raises(TomMCPError) as exc_info:
            run_tom_update_task(
                task_id=created["task_id"],
                description=f"Key: {secret}",
                personal_tasks_db_path=db_path,
            )
        assert exc_info.value.code == "SECURITY_BLOCKED"
        assert secret not in exc_info.value.message

        class _BrokenGuard(BoundaryGuard):
            def scan_outbound(self, content: str, destination: str) -> str:
                raise RuntimeError("scanner crashed")

        ctx = TomMCPSecurityContext(block_guard=_BrokenGuard(mode="block"))
        with pytest.raises(TomMCPError) as exc_info:
            run_tom_update_task(
                task_id=created["task_id"],
                title="New safe title",
                ctx=ctx,
                personal_tasks_db_path=db_path,
            )
        assert exc_info.value.code == "SECURITY_BLOCKED"

        with PersonalTaskStore(db_path=db_path, read_only=True) as store:
            item = store.list_tasks()[0]
            assert item.title == "Safe"
            assert item.description == ""

    def test_authz_and_other_principals_isolated(self, tmp_path: Path):
        assert TOOL_CAPABILITIES["tom_update_task"] == Capability.TASKS_WRITE
        default_policy = build_mcp_capability_policy()
        assert not default_policy.check("_default", "tasks:write")
        assert not default_policy.check("other-agent", "tasks:write")

        db_path = tmp_path / "personal_tasks.db"
        created = run_tom_create_task(title="Protected", personal_tasks_db_path=db_path)
        denied_ctx = TomMCPSecurityContext(policy=CapabilityPolicy(default_deny=True))
        with pytest.raises(TomMCPError) as exc_info:
            run_tom_update_task(
                task_id=created["task_id"],
                title="Hacked",
                ctx=denied_ctx,
                personal_tasks_db_path=db_path,
            )
        assert exc_info.value.code == "PERMISSION_DENIED"

    def test_symlink_rejected_and_cancel_blocks_write(self, tmp_path: Path):
        real_db = tmp_path / "real.db"
        created = run_tom_create_task(title="Real", personal_tasks_db_path=real_db)
        link_db = tmp_path / "link.db"
        link_db.symlink_to(real_db)

        with pytest.raises(TomMCPError) as exc_info:
            run_tom_update_task(
                task_id=created["task_id"],
                title="Via symlink",
                personal_tasks_db_path=link_db,
            )
        assert exc_info.value.code == "INTERNAL_ERROR"
        assert str(real_db) not in exc_info.value.message

        ev = threading.Event()
        ev.set()
        with PersonalTaskStore(db_path=real_db) as store:
            with pytest.raises(RuntimeError, match="cancelled"):
                store.update_task(
                    task_id=created["task_id"], title="Cancelled", cancel_event=ev
                )
        with PersonalTaskStore(db_path=real_db, read_only=True) as store:
            assert store.list_tasks()[0].title == "Real"

    def test_shared_write_rate_limit_across_all_write_tools(self):
        ctx = TomMCPSecurityContext()
        ctx.authorize("tom_create_note", Capability.NOTES_WRITE)
        ctx.authorize("tom_update_task", Capability.TASKS_WRITE)
        for tool_name, cap in (
            ("tom_create_task", Capability.TASKS_WRITE),
            ("tom_update_task", Capability.TASKS_WRITE),
            ("tom_complete_task", Capability.TASKS_WRITE),
            ("tom_create_note", Capability.NOTES_WRITE),
        ):
            with pytest.raises(TomMCPError) as exc_info:
                ctx.authorize(tool_name, cap)
            assert exc_info.value.code == "RATE_LIMITED"

    def test_owned_store_closed_and_injected_store_preserved(self, monkeypatch):
        class _SpyStore:
            def __init__(self):
                self.closed = 0

            def update_task(self, **kwargs):
                from openjarvis.mcp.personal_tasks import PersonalTask

                return PersonalTask(
                    id=kwargs["task_id"],
                    title="Updated",
                    description="",
                    priority="normal",
                    due_date=None,
                    tags=[],
                    status="open",
                    created_at="2026-12-27T09:00:00+00:00",
                )

            def close(self):
                self.closed += 1

        fake_db = Path(__file__)
        spy = _SpyStore()
        monkeypatch.setattr(
            tom_server, "_get_default_personal_task_store", lambda **_: spy
        )
        assert (
            run_tom_update_task(
                task_id="ptask_0123456789ab",
                title="Updated",
                personal_tasks_db_path=fake_db,
            )["success"]
            is True
        )
        assert spy.closed == 1

        injected = _SpyStore()
        assert (
            run_tom_update_task(
                task_id="ptask_0123456789ab",
                title="Updated",
                personal_task_store_getter=lambda: injected,
            )["success"]
            is True
        )
        assert injected.closed == 0
