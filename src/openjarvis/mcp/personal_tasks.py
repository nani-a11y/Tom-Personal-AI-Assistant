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
- Server controls ``id`` (``ptask_<12hex>``), ``status`` (``"open"`` or
  ``"completed"``), ``source`` (``"mcp"``), ``created_at`` (ISO-8601 UTC), and
  ``completed_at`` (server-generated ISO-8601 UTC on ``open -> completed``).
- Schema migration from legacy v1 (``CHECK (status = 'open')``, no
  ``completed_at``) runs transactionally inside ``BEGIN IMMEDIATE`` in write
  mode only; read-only mode never migrates or creates files.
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
PERSONAL_TASK_ID_RE = re.compile(r"^ptask_[0-9a-f]{12}$")

MAX_PERSONAL_TASK_TITLE_CHARS = 160
MAX_PERSONAL_TASK_DESC_CHARS = 4_000
MAX_PERSONAL_TASK_DESC_BYTES = 16_000
MAX_PERSONAL_TASK_TAGS = 10
MAX_PERSONAL_TASK_TAG_CHARS = 40

VALID_PERSONAL_TASK_PRIORITIES = frozenset({"low", "normal", "high"})
VALID_PERSONAL_TASK_STATUSES = frozenset({"open", "completed"})

_UNSET: object = object()
_SQLITE_BUSY_TIMEOUT_MS = 5_000


class TaskNotEditableError(Exception):
    """Raised when attempting to edit a personal task that is no longer open."""


_CREATE_TABLE_SQL = """\
CREATE TABLE IF NOT EXISTS personal_tasks (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    priority TEXT NOT NULL DEFAULT 'normal'
        CHECK (priority IN ('low', 'normal', 'high')),
    due_date TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'open'
        CHECK (status IN ('open', 'completed')),
    source TEXT NOT NULL DEFAULT 'mcp',
    created_at TEXT NOT NULL,
    completed_at TEXT
)
"""
_CREATE_MIGRATION_TABLE_SQL = """\
CREATE TABLE personal_tasks_new (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    priority TEXT NOT NULL DEFAULT 'normal'
        CHECK (priority IN ('low', 'normal', 'high')),
    due_date TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'open'
        CHECK (status IN ('open', 'completed')),
    source TEXT NOT NULL DEFAULT 'mcp',
    created_at TEXT NOT NULL,
    completed_at TEXT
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
_CREATE_STATUS_IDX_SQL = """\
CREATE INDEX IF NOT EXISTS idx_personal_tasks_status
    ON personal_tasks (status)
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
    completed_at: Optional[str] = None


@dataclass(frozen=True, slots=True)
class PersonalTaskCompletion:
    """Result of an idempotent ``open -> completed`` personal task transition."""

    task_id: str
    status: str
    completed_at: str
    already_completed: bool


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

        self._conn = sqlite3.connect(
            self._db_path, timeout=5.0, check_same_thread=False
        )
        try:
            self._conn.row_factory = sqlite3.Row
            self._conn.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_TIMEOUT_MS};")
            self._migrate_schema_if_needed()
        except Exception:
            self.close()
            raise

    def _migrate_schema_if_needed(self) -> None:
        """Create or safely upgrade ``personal_tasks`` inside BEGIN IMMEDIATE.

        Preserves every existing record, ID, constraint, and index. Fails
        closed via rollback on any error without replacing or truncating the
        database. Never called in read-only mode.
        """
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            table_row = self._conn.execute(
                "SELECT sql FROM sqlite_master "
                "WHERE type = 'table' AND name = 'personal_tasks'"
            ).fetchone()
            if table_row is None:
                self._conn.execute(_CREATE_TABLE_SQL)
                self._conn.execute(_CREATE_CREATED_IDX_SQL)
                self._conn.execute(_CREATE_PRIORITY_IDX_SQL)
                self._conn.execute(_CREATE_STATUS_IDX_SQL)
                self._conn.commit()
                return

            table_sql = str(table_row["sql"] or "")
            cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(personal_tasks)")
            }
            has_completed_at = "completed_at" in cols
            allows_completed = "'completed'" in table_sql.lower()

            if not (has_completed_at and allows_completed):
                required_cols = {
                    "id",
                    "title",
                    "description",
                    "priority",
                    "due_date",
                    "tags_json",
                    "status",
                    "source",
                    "created_at",
                }
                if not required_cols.issubset(cols):
                    raise sqlite3.DatabaseError(
                        "Unsupported personal_tasks schema; cannot migrate safely."
                    )
                old_count_row = self._conn.execute(
                    "SELECT COUNT(*) FROM personal_tasks"
                ).fetchone()
                old_count = int(old_count_row[0])
                self._conn.execute("DROP TABLE IF EXISTS personal_tasks_new")
                self._conn.execute(_CREATE_MIGRATION_TABLE_SQL)
                completed_expr = "completed_at" if has_completed_at else "NULL"
                self._conn.execute(
                    f"""
                    INSERT INTO personal_tasks_new (
                        id, title, description, priority, due_date,
                        tags_json, status, source, created_at, completed_at
                    )
                    SELECT
                        id, title, description, priority, due_date,
                        tags_json, status, source, created_at, {completed_expr}
                    FROM personal_tasks
                    """
                )
                new_count = int(
                    self._conn.execute(
                        "SELECT COUNT(*) FROM personal_tasks_new"
                    ).fetchone()[0]
                )
                if new_count != old_count:
                    raise sqlite3.DatabaseError(
                        "Migration row-count verification failed."
                    )
                self._conn.execute("DROP TABLE personal_tasks")
                self._conn.execute(
                    "ALTER TABLE personal_tasks_new RENAME TO personal_tasks"
                )

            self._conn.execute(_CREATE_CREATED_IDX_SQL)
            self._conn.execute(_CREATE_PRIORITY_IDX_SQL)
            self._conn.execute(_CREATE_STATUS_IDX_SQL)
            self._conn.commit()
        except Exception:
            try:
                self._conn.rollback()
            except Exception:
                pass
            raise

    def _has_completed_at_column(self) -> bool:
        """Check whether ``completed_at`` exists without mutating the DB."""
        cols = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(personal_tasks)")
        }
        return "completed_at" in cols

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
                    tags_json, status, source, created_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'open', 'mcp', ?, NULL)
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

    def update_task(
        self,
        *,
        task_id: str,
        title: object = _UNSET,
        description: object = _UNSET,
        priority: object = _UNSET,
        due_date: object = _UNSET,
        tags: object = _UNSET,
        cancel_event: Optional[threading.Event] = None,
    ) -> PersonalTask:
        """Atomically update editable fields of an ``open`` personal task.

        Omitted fields (``_UNSET``) are left unchanged. Explicit ``due_date=None``
        clears ``due_date`` to ``NULL``. Non-nullable fields reject ``None``.
        Completed tasks raise ``TaskNotEditableError`` and missing IDs raise
        ``KeyError``. Never alters ``id``, ``status``, ``source``,
        ``created_at``, or ``completed_at``.
        """
        if self._read_only:
            raise sqlite3.OperationalError("Cannot write to a read-only task store.")
        if not isinstance(task_id, str) or not PERSONAL_TASK_ID_RE.fullmatch(task_id):
            raise ValueError(f"Invalid personal task ID format: {task_id!r}")

        updates: List[str] = []
        params: List[object] = []

        if title is not _UNSET:
            if not isinstance(title, str) or not title.strip():
                raise ValueError("title must be a non-empty string.")
            updates.append("title = ?")
            params.append(title)
        if description is not _UNSET:
            if not isinstance(description, str):
                raise ValueError("description must be a string.")
            updates.append("description = ?")
            params.append(description)
        if priority is not _UNSET:
            if (
                not isinstance(priority, str)
                or priority not in VALID_PERSONAL_TASK_PRIORITIES
            ):
                raise ValueError(f"Unsupported priority: {priority!r}")
            updates.append("priority = ?")
            params.append(priority)
        if due_date is not _UNSET:
            if due_date is not None:
                if not isinstance(due_date, str) or not _ISO_DATE_RE.fullmatch(
                    due_date
                ):
                    raise ValueError(
                        f"Invalid due_date format (expected YYYY-MM-DD): {due_date!r}"
                    )
                date.fromisoformat(due_date)
            updates.append("due_date = ?")
            params.append(due_date)
        if tags is not _UNSET:
            if not isinstance(tags, list):
                raise ValueError("tags must be a list of strings.")
            clean_tags = [str(t) for t in tags]
            updates.append("tags_json = ?")
            params.append(json.dumps(clean_tags, ensure_ascii=False))

        if not updates:
            raise ValueError("At least one field must be provided to update.")
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Task update cancelled before write.")

        try:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Task update cancelled before write.")
            self._conn.execute("BEGIN IMMEDIATE")
            has_completed_at = self._has_completed_at_column()
            completed_col = (
                "completed_at" if has_completed_at else "NULL AS completed_at"
            )
            row = self._conn.execute(
                f"""
                SELECT id, title, description, priority, due_date,
                       tags_json, status, created_at, {completed_col}
                FROM personal_tasks
                WHERE id = ?
                """,
                (task_id,),
            ).fetchone()
            if row is None:
                self._conn.rollback()
                raise KeyError("Personal task not found.")

            current_status = str(row["status"])
            if current_status != "open":
                self._conn.rollback()
                raise TaskNotEditableError("Completed personal tasks cannot be edited.")
            if cancel_event is not None and cancel_event.is_set():
                self._conn.rollback()
                raise RuntimeError("Task update cancelled before write.")

            update_sql = (
                f"UPDATE personal_tasks SET {', '.join(updates)} "
                "WHERE id = ? AND status = 'open'"
            )
            cur = self._conn.execute(update_sql, (*params, task_id))
            if cur.rowcount != 1:
                self._conn.rollback()
                raise sqlite3.IntegrityError("Concurrent task update conflict.")

            updated_row = self._conn.execute(
                f"""
                SELECT id, title, description, priority, due_date,
                       tags_json, status, created_at, {completed_col}
                FROM personal_tasks
                WHERE id = ?
                """,
                (task_id,),
            ).fetchone()
            self._conn.commit()
        except Exception:
            try:
                if self._conn.in_transaction:
                    self._conn.rollback()
            except Exception:
                pass
            raise

        raw_tags = updated_row["tags_json"]
        tags_list: List[str] = []
        if isinstance(raw_tags, str):
            try:
                parsed = json.loads(raw_tags)
                if isinstance(parsed, list):
                    tags_list = [str(t) for t in parsed]
            except (json.JSONDecodeError, TypeError):
                tags_list = []

        return PersonalTask(
            id=str(updated_row["id"]),
            title=str(updated_row["title"]),
            description=str(updated_row["description"]),
            priority=str(updated_row["priority"]),
            due_date=(
                str(updated_row["due_date"])
                if updated_row["due_date"] is not None
                else None
            ),
            tags=tags_list,
            status=str(updated_row["status"]),
            created_at=str(updated_row["created_at"]),
            completed_at=(
                str(updated_row["completed_at"])
                if updated_row["completed_at"] is not None
                else None
            ),
        )

    def complete_task(
        self,
        *,
        task_id: str,
        cancel_event: Optional[threading.Event] = None,
    ) -> PersonalTaskCompletion:
        """Atomically transition an ``open`` personal task to ``completed``.

        Idempotent for already-completed tasks (preserves original
        ``completed_at``). Raises ``KeyError`` if the task ID does not exist.
        """
        if self._read_only:
            raise sqlite3.OperationalError("Cannot write to a read-only task store.")
        if not isinstance(task_id, str) or not PERSONAL_TASK_ID_RE.fullmatch(task_id):
            raise ValueError(f"Invalid personal task ID format: {task_id!r}")
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Task completion cancelled before write.")

        try:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Task completion cancelled before write.")
            self._conn.execute("BEGIN IMMEDIATE")
            row = self._conn.execute(
                "SELECT id, status, completed_at FROM personal_tasks WHERE id = ?",
                (task_id,),
            ).fetchone()
            if row is None:
                self._conn.rollback()
                raise KeyError("Personal task not found.")

            current_status = str(row["status"])
            if current_status == "completed":
                existing_ts = (
                    str(row["completed_at"]) if row["completed_at"] is not None else ""
                )
                self._conn.commit()
                return PersonalTaskCompletion(
                    task_id=task_id,
                    status="completed",
                    completed_at=existing_ts,
                    already_completed=True,
                )
            if current_status != "open":
                self._conn.rollback()
                raise sqlite3.IntegrityError(
                    f"Unsupported task status transition from {current_status!r}."
                )
            if cancel_event is not None and cancel_event.is_set():
                self._conn.rollback()
                raise RuntimeError("Task completion cancelled before write.")

            completed_at = datetime.now(timezone.utc).isoformat()
            cur = self._conn.execute(
                """
                UPDATE personal_tasks
                SET status = 'completed', completed_at = ?
                WHERE id = ? AND status = 'open'
                """,
                (completed_at, task_id),
            )
            if cur.rowcount != 1:
                self._conn.rollback()
                raise sqlite3.IntegrityError("Concurrent task completion conflict.")
            self._conn.commit()
        except Exception:
            try:
                if self._conn.in_transaction:
                    self._conn.rollback()
            except Exception:
                pass
            raise

        return PersonalTaskCompletion(
            task_id=task_id,
            status="completed",
            completed_at=completed_at,
            already_completed=False,
        )

    def list_tasks(
        self,
        *,
        include_completed: bool = False,
        priority: Optional[str] = None,
        limit: int = 25,
    ) -> List[PersonalTask]:
        """Return personal tasks ordered newest-first using parameterized SQL."""
        has_completed_at = self._has_completed_at_column()
        completed_col = "completed_at" if has_completed_at else "NULL AS completed_at"

        clauses: List[str] = []
        params: List[object] = []
        if not include_completed:
            clauses.append("status = 'open'")
        if priority is not None:
            clauses.append("priority = ?")
            params.append(priority)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))

        rows = self._conn.execute(
            f"""
            SELECT id, title, description, priority, due_date,
                   tags_json, status, created_at, {completed_col}
            FROM personal_tasks
            {where_sql}
            ORDER BY created_at DESC
            LIMIT ?
            """,
            tuple(params),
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
                    completed_at=(
                        str(row["completed_at"])
                        if row["completed_at"] is not None
                        else None
                    ),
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
    "PERSONAL_TASK_ID_RE",
    "PersonalTask",
    "PersonalTaskCompletion",
    "PersonalTaskStore",
    "TaskNotEditableError",
    "VALID_PERSONAL_TASK_PRIORITIES",
    "VALID_PERSONAL_TASK_STATUSES",
    "_UNSET",
]
