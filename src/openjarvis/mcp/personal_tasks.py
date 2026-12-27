"""Isolated SQLite store for non-executable personal tasks created via MCP.

Personal tasks are intentionally stored in ``~/.openjarvis/personal_tasks.db``,
completely separate from ``~/.openjarvis/scheduler.db``. Neither
``TaskScheduler`` nor ``TomTaskExecutor`` ever opens, polls, claims, or
executes records from this database.

Security invariants:
- Read-only mode (``read_only=True``) never creates files or parent
  directories, runs no DDL/migrations/commits, uses properly escaped SQLite
  ``mode=ro`` URIs, and sets ``PRAGMA query_only=ON``.
- Write mode creates the parent directory (``0700``) and database (``0600``)
  only via ``secure_create()``.
- All SQL statements are parameterized and transactional (explicit rollback
  on error).
- Server controls ``id`` (``ptask_<12hex>``), ``status`` (``"open"``),
  ``source`` (``"mcp"``), and ``created_at`` (ISO-8601 UTC).
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import List, Optional, Union

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

MAX_PERSONAL_TASK_TITLE_CHARS = 160
MAX_PERSONAL_TASK_DESC_CHARS = 4_000
MAX_PERSONAL_TASK_DESC_BYTES = 16_000
MAX_PERSONAL_TASK_TAGS = 10
MAX_PERSONAL_TASK_TAG_CHARS = 40

VALID_PERSONAL_TASK_PRIORITIES = frozenset({"low", "normal", "high"})

_CREATE_TABLE_SQL = """\
CREATE TABLE IF NOT EXISTS personal_tasks (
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
)
"""
_CREATE_CREATED_IDX_SQL = """\
CREATE INDEX IF NOT EXISTS idx_personal_tasks_created_at
    ON personal_tasks (created_at DESC)
"""
_CREATE_PRIORITY_IDX_SQL = """\
CREATE INDEX IF NOT EXISTS idx_personal_tasks_priority
    ON personal_tasks (priority)
"""


@dataclass(frozen=True, slots=True)
class PersonalTask:
    """A non-executable personal task record."""

    id: str
    title: str
    description: str
    priority: str
    due_date: Optional[str]
    tags: List[str]
    status: str
    created_at: str


class PersonalTaskStore:
    """Dedicated SQLite store for non-executable MCP personal tasks."""

    def __init__(
        self,
        db_path: Union[str, Path] = "",
        *,
        read_only: bool = False,
    ) -> None:
        if not db_path:
            from openjarvis.core.config import DEFAULT_CONFIG_DIR

            db_path = DEFAULT_CONFIG_DIR / "personal_tasks.db"

        self._db_path = str(db_path)
        self._read_only = read_only

        if read_only:
            if self._db_path == ":memory:":
                raise ValueError("Cannot open :memory: database in read-only mode.")
            path_obj = Path(self._db_path)
            if not path_obj.is_file():
                raise FileNotFoundError(
                    f"Personal task database does not exist: {self._db_path}"
                )
            uri = f"{path_obj.resolve().as_uri()}?mode=ro"
            self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            try:
                self._conn.row_factory = sqlite3.Row
                self._conn.execute("PRAGMA query_only=ON;")
            except Exception:
                self.close()
                raise
            return

        if self._db_path != ":memory:":
            from openjarvis.security.file_utils import secure_create

            path_obj = Path(self._db_path)
            if path_obj.is_symlink() or path_obj.parent.is_symlink():
                raise OSError("Symlinked personal task database path rejected.")
            secure_create(path_obj, mode=0o600)

        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        try:
            self._conn.row_factory = sqlite3.Row
            self._conn.execute(_CREATE_TABLE_SQL)
            self._conn.execute(_CREATE_CREATED_IDX_SQL)
            self._conn.execute(_CREATE_PRIORITY_IDX_SQL)
            self._conn.commit()
        except Exception:
            self.close()
            raise

    def __enter__(self) -> "PersonalTaskStore":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def create_task(
        self,
        *,
        title: str,
        description: str = "",
        priority: str = "normal",
        due_date: Optional[str] = None,
        tags: Optional[List[str]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> PersonalTask:
        """Persist a new non-executable personal task transactionally."""
        if self._read_only:
            raise sqlite3.OperationalError("Cannot write to a read-only task store.")
        if priority not in VALID_PERSONAL_TASK_PRIORITIES:
            raise ValueError(f"Unsupported priority: {priority}")
        if due_date is not None:
            # Ensure calendar date only (YYYY-MM-DD), never an execution timestamp.
            if not _ISO_DATE_RE.match(due_date):
                raise ValueError(
                    f"Invalid due_date format (expected YYYY-MM-DD): {due_date!r}"
                )
            date.fromisoformat(due_date)
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Task creation cancelled before write.")

        clean_tags = list(tags) if tags else []
        tags_json = json.dumps(clean_tags, ensure_ascii=False)
        task_id = f"ptask_{uuid.uuid4().hex[:12]}"
        created_at = datetime.now(timezone.utc).isoformat()

        try:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Task creation cancelled before write.")
            self._conn.execute("BEGIN IMMEDIATE")
            self._conn.execute(
                """
                INSERT INTO personal_tasks (
                    id, title, description, priority, due_date,
                    tags_json, status, source, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'open', 'mcp', ?)
                """,
                (
                    task_id,
                    title,
                    description,
                    priority,
                    due_date,
                    tags_json,
                    created_at,
                ),
            )
            self._conn.commit()
        except Exception:
            try:
                self._conn.rollback()
            except Exception:
                pass
            raise

        return PersonalTask(
            id=task_id,
            title=title,
            description=description,
            priority=priority,
            due_date=due_date,
            tags=clean_tags,
            status="open",
            created_at=created_at,
        )

    def list_tasks(
        self,
        *,
        priority: Optional[str] = None,
        limit: int = 25,
    ) -> List[PersonalTask]:
        """Return personal tasks ordered newest-first using parameterized SQL."""
        if priority is not None:
            rows = self._conn.execute(
                """
                SELECT id, title, description, priority, due_date,
                       tags_json, status, created_at
                FROM personal_tasks
                WHERE priority = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (priority, int(limit)),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT id, title, description, priority, due_date,
                       tags_json, status, created_at
                FROM personal_tasks
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()

        results: List[PersonalTask] = []
        for row in rows:
            raw_tags = row["tags_json"]
            tags_list: List[str] = []
            if isinstance(raw_tags, str):
                try:
                    parsed = json.loads(raw_tags)
                    if isinstance(parsed, list):
                        tags_list = [str(t) for t in parsed]
                except (json.JSONDecodeError, TypeError):
                    tags_list = []
            results.append(
                PersonalTask(
                    id=str(row["id"]),
                    title=str(row["title"]),
                    description=str(row["description"]),
                    priority=str(row["priority"]),
                    due_date=str(row["due_date"])
                    if row["due_date"] is not None
                    else None,
                    tags=tags_list,
                    status=str(row["status"]),
                    created_at=str(row["created_at"]),
                )
            )
        return results

    def close(self) -> None:
        """Close the underlying SQLite connection safely (double-close safe)."""
        try:
            self._conn.close()
        except Exception:
            pass


__all__ = [
    "MAX_PERSONAL_TASK_DESC_BYTES",
    "MAX_PERSONAL_TASK_DESC_CHARS",
    "MAX_PERSONAL_TASK_TAGS",
    "MAX_PERSONAL_TASK_TAG_CHARS",
    "MAX_PERSONAL_TASK_TITLE_CHARS",
    "PersonalTask",
    "PersonalTaskStore",
    "VALID_PERSONAL_TASK_PRIORITIES",
]
