"""Phase 8.2 tests for secure local MCP Markdown note creation."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from openjarvis.mcp import notes as notes_mod
from openjarvis.mcp import tom_server
from openjarvis.mcp.notes import (
    MAX_NOTE_CONTENT_BYTES,
    MAX_NOTE_CONTENT_CHARS,
    MAX_NOTE_TAG_CHARS,
    MAX_NOTE_TAGS,
    MAX_NOTE_TITLE_CHARS,
    NOTE_FILE_MODE,
    NOTES_DIR_MODE,
    NoteStorageError,
    create_markdown_note,
)
from openjarvis.mcp.tom_server import (
    TOOL_CAPABILITIES,
    TomCreateNoteInput,
    TomCreateNoteOutput,
    TomMCPError,
    TomMCPSecurityContext,
    build_tom_mcp_server,
    run_tom_create_note,
)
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


class TestTomCreateNoteContract:
    """Strict input/output contract and validation tests."""

    def test_valid_note_creation_metadata_and_permissions(self, tmp_path: Path):
        notes_root = tmp_path / ".openjarvis" / "notes"
        out = run_tom_create_note(
            title="Architecture Meeting — Q1",
            content="# Decisions\n\nKeep MCP local-only.\nCafé UTF-8.",
            tags=["architecture", "mcp", "architecture"],
            notes_root=notes_root,
        )
        parsed = TomCreateNoteOutput.model_validate(out)
        assert parsed.success is True
        assert parsed.note_id.startswith("note_")
        assert parsed.title == "Architecture Meeting — Q1"
        assert parsed.tags == ["architecture", "mcp"]
        assert parsed.relative_path.endswith(".md")
        assert "/" not in parsed.relative_path
        assert "\\" not in parsed.relative_path
        assert str(tmp_path) not in json.dumps(out)

        created_file = notes_root / parsed.relative_path
        assert created_file.is_file()
        assert stat.S_IMODE(os.stat(notes_root).st_mode) == NOTES_DIR_MODE
        assert stat.S_IMODE(os.stat(created_file).st_mode) == NOTE_FILE_MODE

        text = created_file.read_text(encoding="utf-8")
        assert "# Decisions\n\nKeep MCP local-only.\nCafé UTF-8." in text
        assert f"id: {parsed.note_id}" in text
        assert "source: mcp" in text

    @pytest.mark.parametrize(
        "bad_args",
        [
            {"title": "   ", "content": "ok"},
            {"title": "bad\ntitle", "content": "ok"},
            {"title": "bad\x00title", "content": "ok"},
            {"title": "a" * (MAX_NOTE_TITLE_CHARS + 1), "content": "ok"},
            {"title": "ok", "content": "   "},
            {"title": "ok", "content": "bad\x00body"},
            {"title": "ok", "content": "x" * (MAX_NOTE_CONTENT_CHARS + 1)},
            {"title": "ok", "content": "é" * (MAX_NOTE_CONTENT_BYTES // 2 + 1)},
            {"title": "ok", "content": "ok", "tags": [" "]},
            {"title": "ok", "content": "ok", "tags": ["bad\ntag"]},
            {"title": "ok", "content": "ok", "tags": ["t" * (MAX_NOTE_TAG_CHARS + 1)]},
            {
                "title": "ok",
                "content": "ok",
                "tags": [f"t{i}" for i in range(MAX_NOTE_TAGS + 1)],
            },
            {"title": "ok", "content": "ok", "filename": "../escape.md"},
            {"title": "ok", "content": "ok", "directory": "/tmp"},
        ],
    )
    def test_invalid_inputs_and_unknown_fields_rejected(
        self, tmp_path: Path, bad_args: dict
    ):
        notes_root = tmp_path / ".openjarvis" / "notes"
        server = build_tom_mcp_server(notes_root=notes_root)
        res = _call_server(server, "tom_create_note", bad_args)
        is_err = getattr(res, "is_error", None)
        if is_err is None:
            is_err = getattr(res, "isError", False)
        assert is_err is True
        payload = json.loads(res.content[0].text)
        assert payload["error"]["code"] == "VALIDATION_ERROR"
        assert not notes_root.exists()

    def test_invalid_unicode_surrogate_rejected(self, tmp_path: Path):
        notes_root = tmp_path / ".openjarvis" / "notes"
        with pytest.raises(TomMCPError) as exc_info:
            run_tom_create_note(
                title="bad",
                content="surrogate \ud800 here",
                notes_root=notes_root,
            )
        assert exc_info.value.code == "VALIDATION_ERROR"
        assert not notes_root.exists()

    def test_input_schema_forbids_extra_fields(self):
        schema = TomCreateNoteInput.model_json_schema()
        assert schema.get("additionalProperties") is False
        assert "filename" not in schema.get("properties", {})
        assert "path" not in schema.get("properties", {})
        assert "directory" not in schema.get("properties", {})


class TestTomCreateNoteAuthorization:
    """Dedicated notes:write permission and auth-before-filesystem checks."""

    def test_missing_notes_write_creates_no_dir_or_file(self, tmp_path: Path):
        notes_root = tmp_path / ".openjarvis" / "notes"
        policy = CapabilityPolicy(default_deny=True)
        policy.deny("mcp", Capability.NOTES_WRITE.value)
        ctx = TomMCPSecurityContext(policy=policy)

        with pytest.raises(TomMCPError) as exc_info:
            run_tom_create_note(
                title="Denied",
                content="Should never be created",
                ctx=ctx,
                notes_root=notes_root,
            )
        assert exc_info.value.code == "PERMISSION_DENIED"
        assert not notes_root.exists()
        assert not (tmp_path / ".openjarvis").exists()

    def test_authorize_runs_before_validation_and_filesystem(self, tmp_path: Path):
        notes_root = tmp_path / ".openjarvis" / "notes"
        policy = CapabilityPolicy(default_deny=True)
        ctx = TomMCPSecurityContext(policy=policy)
        server = build_tom_mcp_server(ctx=ctx, notes_root=notes_root)
        res = _call_server(server, "tom_create_note", "not-a-dict")
        payload = json.loads(res.content[0].text)
        assert payload["error"]["code"] == "PERMISSION_DENIED"
        assert not notes_root.exists()

    def test_tool_capability_and_other_principals_isolated(self):
        assert TOOL_CAPABILITIES["tom_create_note"] == Capability.NOTES_WRITE
        policy = TomMCPSecurityContext().policy
        assert policy.check("mcp", Capability.NOTES_WRITE.value)
        for denied in MCP_EXPLICIT_DENIES:
            assert not policy.check("mcp", denied)
        assert not policy.check("mcp", Capability.FILE_WRITE.value)
        assert not policy.check("other_agent", Capability.NOTES_WRITE.value)


class TestTomCreateNoteFilesystemSecurity:
    """Symlink resistance, atomic exclusive creation, and cleanup."""

    def test_symlinked_notes_root_rejected(self, tmp_path: Path):
        real_dir = tmp_path / "real_target"
        real_dir.mkdir()
        oj_dir = tmp_path / ".openjarvis"
        oj_dir.mkdir()
        symlink_notes = oj_dir / "notes"
        symlink_notes.symlink_to(real_dir)

        with pytest.raises(NoteStorageError):
            create_markdown_note(
                title="Symlink test",
                content="must fail",
                notes_root=symlink_notes,
            )
        assert list(real_dir.iterdir()) == []

    def test_symlinked_parent_dir_rejected(self, tmp_path: Path):
        real_dir = tmp_path / "real_parent"
        real_dir.mkdir()
        symlink_parent = tmp_path / ".openjarvis"
        symlink_parent.symlink_to(real_dir)

        with pytest.raises(NoteStorageError):
            create_markdown_note(
                title="Symlink parent test",
                content="must fail",
                notes_root=symlink_parent / "notes",
            )
        assert list(real_dir.iterdir()) == []

    def test_existing_file_collision_never_overwritten(
        self, tmp_path: Path, monkeypatch
    ):
        notes_root = tmp_path / ".openjarvis" / "notes"
        notes_root.mkdir(parents=True)
        existing = notes_root / "collision-deadbeef.md"
        existing.write_text("ORIGINAL CONTENT", encoding="utf-8")

        monkeypatch.setattr(
            notes_mod.uuid,
            "uuid4",
            lambda: SimpleNamespace(hex="deadbeef" + "0" * 24),
        )
        with pytest.raises(NoteStorageError, match="refusing to overwrite"):
            create_markdown_note(
                title="Collision",
                content="ATTACKER OVERWRITE",
                notes_root=notes_root,
            )
        assert existing.read_text(encoding="utf-8") == "ORIGINAL CONTENT"

    def test_concurrent_same_title_notes_create_unique_files(self, tmp_path: Path):
        notes_root = tmp_path / ".openjarvis" / "notes"
        barrier = threading.Barrier(4)
        results: list = []
        errors: list = []
        lock = threading.Lock()

        def _worker(i: int):
            try:
                barrier.wait(timeout=5.0)
                created = create_markdown_note(
                    title="Same Title",
                    content=f"Body {i}",
                    notes_root=notes_root,
                )
                with lock:
                    results.append(created)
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
        assert len({r.relative_path for r in results}) == 4
        assert len(list(notes_root.glob("*.md"))) == 4

    def test_partial_file_cleaned_up_on_write_failure(
        self, tmp_path: Path, monkeypatch
    ):
        notes_root = tmp_path / ".openjarvis" / "notes"

        def _boom(_fd, _data):
            raise OSError("disk full")

        monkeypatch.setattr(os, "write", _boom)
        with pytest.raises(NoteStorageError):
            create_markdown_note(
                title="Write failure",
                content="content",
                notes_root=notes_root,
            )
        assert list(notes_root.glob("*.md")) == []


class TestTomCreateNoteContentSecurity:
    """Fail-closed credential/PII blocking without silent modification."""

    def test_credential_in_content_blocked_no_file_or_leak(
        self, tmp_path: Path, caplog
    ):
        notes_root = tmp_path / ".openjarvis" / "notes"
        secret = "sk-1234567890abcdefghijklmnopqrstuvwxyz"
        with pytest.raises(TomMCPError) as exc_info:
            run_tom_create_note(
                title="Secret note",
                content=f"My key is {secret}",
                notes_root=notes_root,
            )
        assert exc_info.value.code == "SECURITY_BLOCKED"
        assert secret not in exc_info.value.message
        assert secret not in caplog.text
        assert not notes_root.exists()

    def test_scanner_failure_blocks_persistence(self, tmp_path: Path):
        notes_root = tmp_path / ".openjarvis" / "notes"

        class _BrokenGuard(BoundaryGuard):
            def scan_outbound(self, content: str, destination: str) -> str:
                raise RuntimeError("scanner crashed")

        ctx = TomMCPSecurityContext(block_guard=_BrokenGuard(mode="block"))
        with pytest.raises(TomMCPError) as exc_info:
            run_tom_create_note(
                title="Safe title",
                content="Safe content",
                ctx=ctx,
                notes_root=notes_root,
            )
        assert exc_info.value.code == "SECURITY_BLOCKED"
        assert not notes_root.exists()


class TestTomCreateNoteRateLimitAndConcurrency:
    """Dedicated write rate limit, write semaphore, and timeout safety."""

    def test_write_rate_limit_independent_of_read_limit(self, tmp_path: Path):
        notes_root = tmp_path / ".openjarvis" / "notes"
        ctx = TomMCPSecurityContext()
        # Write burst defaults to 2: first two succeed, third is RATE_LIMITED.
        run_tom_create_note(title="N1", content="C1", ctx=ctx, notes_root=notes_root)
        run_tom_create_note(title="N2", content="C2", ctx=ctx, notes_root=notes_root)
        with pytest.raises(TomMCPError) as exc_info:
            run_tom_create_note(
                title="N3", content="C3", ctx=ctx, notes_root=notes_root
            )
        assert exc_info.value.code == "RATE_LIMITED"
        # Read-tool limiter remains completely unaffected.
        ctx.authorize("tom_status", Capability.TOOL_INVOKE)

    def test_timeout_cancels_note_write_and_holds_permit(
        self, tmp_path: Path, monkeypatch
    ):
        notes_root = tmp_path / ".openjarvis" / "notes"
        monkeypatch.setattr(tom_server, "NOTES_TIMEOUT_SECONDS", 0.08)
        monkeypatch.setattr(tom_server, "MAX_CONCURRENT_WRITES", 1)

        entered = threading.Event()
        release = threading.Event()
        finished = threading.Event()

        real_create = notes_mod.create_markdown_note

        def _slow_create(**kwargs):
            entered.set()
            release.wait(timeout=5.0)
            finished.set()
            return real_create(**kwargs)

        monkeypatch.setattr(notes_mod, "create_markdown_note", _slow_create)
        ctx = TomMCPSecurityContext(write_rpm=60, write_burst=10)
        server = build_tom_mcp_server(ctx=ctx, notes_root=notes_root)

        async def _invoke(payload: dict):
            if hasattr(server, "get_request_handler"):
                entry = server.get_request_handler("tools/call")
                handler = getattr(entry, "handler", entry)
                return await handler(
                    None, SimpleNamespace(name="tom_create_note", arguments=payload)
                )
            from mcp.types import CallToolRequest, CallToolRequestParams

            handler = server.request_handlers[CallToolRequest]
            req = CallToolRequest(
                params=CallToolRequestParams(name="tom_create_note", arguments=payload)
            )
            return (await handler(req)).root

        async def _run():
            res1 = await _invoke(
                {"title": "Slow Note", "content": "Should be cancelled"}
            )
            assert entered.is_set()
            assert not finished.is_set()
            assert json.loads(res1.content[0].text)["error"]["code"] == "TIMEOUT"

            # Second write cannot acquire permit while worker #1 is still blocked.
            res2 = await _invoke(
                {"title": "Blocked Note", "content": "Blocked by permit"}
            )
            assert json.loads(res2.content[0].text)["error"]["code"] == "TIMEOUT"

            # Release worker #1; cancel_event prevents file creation after timeout.
            release.set()
            assert finished.wait(timeout=5.0)
            assert not notes_root.exists()

            # Wait briefly for loop done-callback to release the permit.
            await asyncio.sleep(0.05)

            # A subsequent write succeeds once the permit is returned.
            monkeypatch.setattr(tom_server, "NOTES_TIMEOUT_SECONDS", 5.0)
            monkeypatch.setattr(notes_mod, "create_markdown_note", real_create)
            res3 = await _invoke({"title": "After Release", "content": "OK"})
            is_err = getattr(res3, "is_error", None)
            if is_err is None:
                is_err = getattr(res3, "isError", False)
            assert is_err is False
            assert json.loads(res3.content[0].text)["success"] is True

        asyncio.run(_run())
