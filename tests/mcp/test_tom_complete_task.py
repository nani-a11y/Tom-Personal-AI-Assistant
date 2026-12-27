"""Phase 8.4 tests for isolated MCP personal task completion (tom_complete_task)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from openjarvis.mcp import tom_server
from openjarvis.mcp.personal_tasks import (
    PERSONAL_TASK_ID_RE,
    PersonalTaskStore,
)
from openjarvis.mcp.tom_server import (
    TOOL_CAPABILITIES,
    TomCompleteTaskInput,
    TomCompleteTaskOutput,
    TomMCPError,
    TomMCPSecurityContext,
    build_tom_mcp_server,
    run_tom_complete_task,
    run_tom_create_task,
    run_tom_list_tasks,
)
from openjarvis.security.capabilities import (
    Capability,
    CapabilityPolicy,
    build_mcp_capability_policy,
)

_LEGACY_V1_SCHEMA_SQL = """\
CREATE TABLE personal_tasks (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    priority TEXT NOT NULL DEFAULT 'normal'
        CHECK (priority IN ('low', 'normal', 'high')),
    due_date TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'open' CHECK (status = 'open'),
    source TEXT NOT NULL DEFAULT 'mcp',
    created_at TEXT NOT NULL
);
CREATE INDEX idx_personal_tasks_created_at
    ON personal_tasks (created_at DESC);
CREATE INDEX idx_personal_tasks_priority
    ON personal_tasks (priority);
"""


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


def _create_legacy_v1_db(db_path: Path) -> str:
    """Create a Phase 8.3 v1 personal_tasks.db with one open task."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(_LEGACY_V1_SCHEMA_SQL)
        task_id = "ptask_0123456789ab"
        conn.execute(
            """
            INSERT INTO personal_tasks (
                id, title, description, priority, due_date,
                tags_json, status, source, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'open', 'mcp', ?)
            """,
            (
                task_id,
                "Legacy task",
                "Keep all fields intact",
                "high",
                "2027-02-01",
                json.dumps(["legacy", "v1"]),
                "2026-12-27T08:00:00+00:00",
            ),
        )
        conn.commit()
        return task_id
    finally:
        conn.close()


class TestTomCompleteTaskContract:
    """Strict input/output schema validation for tom_complete_task."""

    def test_valid_task_id_schema_and_output_contract(self, tmp_path: Path):
        db_path = tmp_path / "personal_tasks.db"
        created = run_tom_create_task(
            title="Finish report",
            description="Write final notes",
            priority="high",
            due_date="2027-03-10",
            tags=["work"],
            personal_tasks_db_path=db_path,
        )
        task_id = created["task_id"]
        assert PERSONAL_TASK_ID_RE.fullmatch(task_id)

        out = run_tom_complete_task(task_id=task_id, personal_tasks_db_path=db_path)
        parsed = TomCompleteTaskOutput.model_validate(out)
        assert parsed.success is True
        assert parsed.task_id == task_id
        assert parsed.status == "completed"
        assert parsed.already_completed is False
        assert set(out.keys()) == {
            "success",
            "task_id",
            "status",
            "completed_at",
            "already_completed",
        }
        dt = datetime.fromisoformat(parsed.completed_at)
        assert dt.tzinfo is not None

        in_schema = TomCompleteTaskInput.model_json_schema()
        assert in_schema.get("additionalProperties") is False
        assert in_schema["required"] == ["task_id"]

    @pytest.mark.parametrize(
        "bad_id",
        [
            "",
            "ptask_",
            "ptask_12345",
            "ptask_0123456789abcdef",
            "ptask_0123456789AB",
            "ptask_0123456789az",
            "task_0123456789ab",
            "ptask_0123456789ab' OR '1'='1",
            "../personal_tasks.db",
            "ptask_0123456789ab\n",
            12345,
            None,
            ["ptask_0123456789ab"],
        ],
    )
    def test_invalid_and_malformed_task_ids_rejected(self, bad_id, tmp_path: Path):
        db_path = tmp_path / "personal_tasks.db"
        with pytest.raises(TomMCPError) as exc_info:
            run_tom_complete_task(task_id=bad_id, personal_tasks_db_path=db_path)
        assert exc_info.value.code == "VALIDATION_ERROR"
        assert not db_path.exists()

    @pytest.mark.parametrize(
        "bad_args",
        [
            {"task_id": "ptask_0123456789ab", "status": "completed"},
            {"task_id": "ptask_0123456789ab", "completed_at": "2020-01-01T00:00:00Z"},
            {"task_id": "ptask_0123456789ab", "db_path": "/tmp/x.db"},
            {"task_id": "ptask_0123456789ab", "extra": True},
        ],
    )
    def test_extra_fields_rejected_via_mcp_dispatch(self, bad_args, tmp_path: Path):
        db_path = tmp_path / "personal_tasks.db"
        server = build_tom_mcp_server(personal_tasks_db_path=db_path)
        res = _call_server(server, "tom_complete_task", bad_args)
        assert _is_error(res)
        assert _payload(res)["error"]["code"] == "VALIDATION_ERROR"
        assert not db_path.exists()


class TestTomCompleteTaskLifecycleAndConcurrency:
    """Lifecycle transitions, idempotency, not-found, and concurrent writes."""

    def test_idempotent_completion_preserves_original_timestamp_and_fields(
        self, tmp_path: Path
    ):
        db_path = tmp_path / "personal_tasks.db"
        created = run_tom_create_task(
            title="Buy milk",
            description="Organic",
            priority="high",
            due_date="2027-04-01",
            tags=["home", "groceries"],
            personal_tasks_db_path=db_path,
        )
        task_id = created["task_id"]

        first = run_tom_complete_task(task_id=task_id, personal_tasks_db_path=db_path)
        assert first["already_completed"] is False
        first_ts = first["completed_at"]

        time.sleep(0.01)
        second = run_tom_complete_task(task_id=task_id, personal_tasks_db_path=db_path)
        assert second["already_completed"] is True
        assert second["status"] == "completed"
        assert second["completed_at"] == first_ts

        # Verify all original columns remained intact.
        store = PersonalTaskStore(db_path=db_path, read_only=True)
        try:
            items = store.list_tasks(include_completed=True)
            assert len(items) == 1
            item = items[0]
            assert item.id == task_id
            assert item.title == "Buy milk"
            assert item.description == "Organic"
            assert item.priority == "high"
            assert item.due_date == "2027-04-01"
            assert item.tags == ["home", "groceries"]
            assert item.status == "completed"
            assert item.created_at == created["created_at"]
            assert item.completed_at == first_ts
        finally:
            store.close()

    def test_missing_task_returns_sanitized_not_found_without_creating_db(
        self, tmp_path: Path
    ):
        db_path = tmp_path / "nonexistent_personal_tasks.db"
        with pytest.raises(TomMCPError) as exc_info:
            run_tom_complete_task(
                task_id="ptask_abcdef123456",
                personal_tasks_db_path=db_path,
            )
        assert exc_info.value.code == "NOT_FOUND"
        assert str(db_path) not in exc_info.value.message
        assert not db_path.exists()

    def test_missing_task_in_existing_db_returns_not_found(self, tmp_path: Path):
        db_path = tmp_path / "personal_tasks.db"
        run_tom_create_task(title="Other", personal_tasks_db_path=db_path)
        with pytest.raises(TomMCPError) as exc_info:
            run_tom_complete_task(
                task_id="ptask_abcdef123456",
                personal_tasks_db_path=db_path,
            )
        assert exc_info.value.code == "NOT_FOUND"
        assert str(db_path) not in exc_info.value.message

    def test_concurrent_completion_attempts_are_consistent(self, tmp_path: Path):
        db_path = tmp_path / "personal_tasks.db"
        created = run_tom_create_task(title="Race me", personal_tasks_db_path=db_path)
        task_id = created["task_id"]

        def _complete(_idx: int):
            store = PersonalTaskStore(db_path=db_path)
            try:
                return store.complete_task(task_id=task_id)
            finally:
                store.close()

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_complete, range(6)))

        timestamps = {r.completed_at for r in results}
        assert len(timestamps) == 1
        assert sum(1 for r in results if not r.already_completed) == 1
        assert sum(1 for r in results if r.already_completed) == 5


class TestPersonalTaskSchemaMigration:
    """Safe, idempotent, fail-closed v1 -> v2 schema migration."""

    def test_legacy_v1_db_migrates_preserving_data_and_indexes(self, tmp_path: Path):
        db_path = tmp_path / "personal_tasks.db"
        task_id = _create_legacy_v1_db(db_path)

        # Read-only access BEFORE migration must not migrate or fail.
        ro = PersonalTaskStore(db_path=db_path, read_only=True)
        try:
            items = ro.list_tasks(include_completed=True)
            assert len(items) == 1
            assert items[0].id == task_id
            assert items[0].completed_at is None
        finally:
            ro.close()

        # Verify schema is still v1 after read-only access.
        conn = sqlite3.connect(str(db_path))
        try:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(personal_tasks)")}
            assert "completed_at" not in cols
        finally:
            conn.close()

        # Now open writable and complete the legacy task.
        out = run_tom_complete_task(task_id=task_id, personal_tasks_db_path=db_path)
        assert out["success"] is True
        assert out["status"] == "completed"
        assert out["already_completed"] is False

        # Re-open multiple times to confirm idempotency & preserved constraints/indexes.
        for _ in range(2):
            with PersonalTaskStore(db_path=db_path) as store:
                items = store.list_tasks(include_completed=True)
                assert len(items) == 1
                assert items[0].id == task_id
                assert items[0].title == "Legacy task"
                assert items[0].description == "Keep all fields intact"
                assert items[0].priority == "high"
                assert items[0].due_date == "2027-02-01"
                assert items[0].tags == ["legacy", "v1"]
                assert items[0].created_at == "2026-12-27T08:00:00+00:00"
                assert items[0].status == "completed"
                assert items[0].completed_at == out["completed_at"]

        conn = sqlite3.connect(str(db_path))
        try:
            indexes = {
                r[1]
                for r in conn.execute("PRAGMA index_list(personal_tasks)").fetchall()
            }
            assert "idx_personal_tasks_created_at" in indexes
            assert "idx_personal_tasks_priority" in indexes
            assert "idx_personal_tasks_status" in indexes
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "UPDATE personal_tasks SET status = 'invalid' WHERE id = ?",
                    (task_id,),
                )
        finally:
            conn.close()

    def test_unsupported_schema_fails_closed_preserving_original_db(
        self, tmp_path: Path
    ):
        db_path = tmp_path / "personal_tasks.db"
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("CREATE TABLE personal_tasks (id TEXT PRIMARY KEY, foo TEXT)")
            conn.execute("INSERT INTO personal_tasks VALUES ('x', 'keep')")
            conn.commit()
        finally:
            conn.close()

        with pytest.raises(sqlite3.DatabaseError):
            PersonalTaskStore(db_path=db_path)

        conn = sqlite3.connect(str(db_path))
        try:
            rows = conn.execute("SELECT id, foo FROM personal_tasks").fetchall()
            assert rows == [("x", "keep")]
        finally:
            conn.close()

    def test_concurrent_migration_is_safe(self, tmp_path: Path):
        db_path = tmp_path / "personal_tasks.db"
        task_id = _create_legacy_v1_db(db_path)

        def _open(_idx: int):
            with PersonalTaskStore(db_path=db_path) as store:
                return len(store.list_tasks(include_completed=True))

        with ThreadPoolExecutor(max_workers=6) as pool:
            counts = list(pool.map(_open, range(6)))

        assert all(c == 1 for c in counts)
        with PersonalTaskStore(db_path=db_path, read_only=True) as store:
            assert store.list_tasks(include_completed=True)[0].id == task_id


class TestTomCompleteTaskSecurityAndIntegration:
    """Authorization, rate limiting, cancellation, list_tasks, and isolation."""

    def test_reuses_tasks_write_and_denies_unauthorized_principal(self, tmp_path: Path):
        assert TOOL_CAPABILITIES["tom_complete_task"] == Capability.TASKS_WRITE
        default_policy = build_mcp_capability_policy()
        assert not default_policy.check("_default", "tasks:write")
        assert not default_policy.check("other-agent", "tasks:write")

        db_path = tmp_path / "personal_tasks.db"
        created = run_tom_create_task(title="Protected", personal_tasks_db_path=db_path)
        denied_policy = CapabilityPolicy(default_deny=True)
        ctx = TomMCPSecurityContext(policy=denied_policy)
        with pytest.raises(TomMCPError) as exc_info:
            run_tom_complete_task(
                task_id=created["task_id"],
                ctx=ctx,
                personal_tasks_db_path=db_path,
            )
        assert exc_info.value.code == "PERMISSION_DENIED"
        with PersonalTaskStore(db_path=db_path, read_only=True) as store:
            assert store.list_tasks()[0].status == "open"

    def test_symlink_db_rejected_on_complete(self, tmp_path: Path):
        real_db = tmp_path / "real.db"
        created = run_tom_create_task(title="Real", personal_tasks_db_path=real_db)
        link_db = tmp_path / "link.db"
        link_db.symlink_to(real_db)

        with pytest.raises(TomMCPError) as exc_info:
            run_tom_complete_task(
                task_id=created["task_id"],
                personal_tasks_db_path=link_db,
            )
        assert exc_info.value.code == "INTERNAL_ERROR"
        assert str(real_db) not in exc_info.value.message

    def test_shared_write_rate_limit_across_note_create_and_complete(self):
        ctx = TomMCPSecurityContext()
        ctx.authorize("tom_create_note", Capability.NOTES_WRITE)
        ctx.authorize("tom_complete_task", Capability.TASKS_WRITE)
        with pytest.raises(TomMCPError) as exc_info:
            ctx.authorize("tom_create_task", Capability.TASKS_WRITE)
        assert exc_info.value.code == "RATE_LIMITED"
        with pytest.raises(TomMCPError) as comp_exc:
            ctx.authorize("tom_complete_task", Capability.TASKS_WRITE)
        assert comp_exc.value.code == "RATE_LIMITED"

    def test_cancel_event_blocks_mutation(self, tmp_path: Path):
        db_path = tmp_path / "personal_tasks.db"
        created = run_tom_create_task(title="Stay open", personal_tasks_db_path=db_path)
        ev = threading.Event()
        ev.set()
        with PersonalTaskStore(db_path=db_path) as store:
            with pytest.raises(RuntimeError, match="cancelled"):
                store.complete_task(task_id=created["task_id"], cancel_event=ev)
        with PersonalTaskStore(db_path=db_path, read_only=True) as store:
            assert store.list_tasks()[0].status == "open"

    def test_owned_store_closed_and_injected_store_preserved(self, monkeypatch):
        class _SpyStore:
            def __init__(self, *, missing: bool = False):
                self.missing = missing
                self.closed = 0

            def complete_task(self, *, task_id: str, cancel_event=None):
                if self.missing:
                    raise KeyError("not found")
                from openjarvis.mcp.personal_tasks import PersonalTaskCompletion

                return PersonalTaskCompletion(
                    task_id=task_id,
                    status="completed",
                    completed_at="2026-12-27T09:00:00+00:00",
                    already_completed=False,
                )

            def close(self):
                self.closed += 1

        fake_db = Path(__file__)
        for missing in (False, True):
            spy = _SpyStore(missing=missing)
            monkeypatch.setattr(
                tom_server, "_get_default_personal_task_store", lambda s=spy, **_: s
            )
            if missing:
                with pytest.raises(TomMCPError) as exc_info:
                    run_tom_complete_task(
                        task_id="ptask_0123456789ab",
                        personal_tasks_db_path=fake_db,
                    )
                assert exc_info.value.code == "NOT_FOUND"
            else:
                assert (
                    run_tom_complete_task(
                        task_id="ptask_0123456789ab",
                        personal_tasks_db_path=fake_db,
                    )["success"]
                    is True
                )
            assert spy.closed == 1

            injected = _SpyStore(missing=missing)
            if missing:
                with pytest.raises(TomMCPError):
                    run_tom_complete_task(
                        task_id="ptask_0123456789ab",
                        personal_task_store_getter=lambda s=injected: s,
                    )
            else:
                assert (
                    run_tom_complete_task(
                        task_id="ptask_0123456789ab",
                        personal_task_store_getter=lambda s=injected: s,
                    )["success"]
                    is True
                )
            assert injected.closed == 0

    def test_tom_list_tasks_respects_include_completed_and_scheduler_isolation(
        self, tmp_path: Path
    ):
        db_path = tmp_path / "personal_tasks.db"
        open_task = run_tom_create_task(
            title="Open task", priority="high", personal_tasks_db_path=db_path
        )
        done_task = run_tom_create_task(
            title="Done task",
            priority="high",
            due_date="2020-01-01",
            personal_tasks_db_path=db_path,
        )
        run_tom_complete_task(
            task_id=done_task["task_id"], personal_tasks_db_path=db_path
        )

        # Default (include_completed=False) excludes completed personal task.
        default_list = run_tom_list_tasks(
            task_manager_getter=lambda: None,
            personal_tasks_db_path=db_path,
        )
        ids = [t["id"] for t in default_list["tasks"]]
        assert open_task["task_id"] in ids
        assert done_task["task_id"] not in ids

        # include_completed=True surfaces completed task with is_overdue=False.
        full_list = run_tom_list_tasks(
            include_completed=True,
            priority="high",
            task_manager_getter=lambda: None,
            personal_tasks_db_path=db_path,
        )
        by_id = {t["id"]: t for t in full_list["tasks"]}
        assert by_id[done_task["task_id"]]["status"] == "completed"
        assert by_id[done_task["task_id"]]["is_overdue"] is False
        assert by_id[done_task["task_id"]]["due_relative"] == "Completed"
        assert "<untrusted_content" in by_id[done_task["task_id"]]["prompt_wrapped"]
