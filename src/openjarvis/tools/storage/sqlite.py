"""SQLite/FTS5 memory backend — zero-dependency default."""

from __future__ import annotations

import json
import logging
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from openjarvis.core.events import EventType, get_event_bus
from openjarvis.core.registry import MemoryRegistry
from openjarvis.memory.tom_memory import sanitize_fts5_query
from openjarvis.tools.storage._stubs import (
    MemoryBackend,
    RetrievalResult,
)

logger = logging.getLogger(__name__)


def _check_fts5(conn: sqlite3.Connection) -> bool:
    """Return True if the SQLite build includes FTS5."""
    try:
        opts = conn.execute("PRAGMA compile_options").fetchall()
        return any("FTS5" in o[0].upper() for o in opts)
    except sqlite3.Error:
        return False


@MemoryRegistry.register("sqlite")
class SQLiteMemory(MemoryBackend):
    """Full-text search memory backend using SQLite FTS5.

    Uses the built-in ``sqlite3`` module — no extra dependencies.
    Falls back gracefully to pure Python SQLite when the native
    Rust extension is not compiled into the current environment.
    """

    backend_id: str = "sqlite"

    def __init__(self, db_path: str | Path = "") -> None:
        if not db_path:
            from openjarvis.core.config import DEFAULT_CONFIG_DIR

            db_path = str(DEFAULT_CONFIG_DIR / "memory.db")

        self._db_path = str(db_path)
        self._is_rust = False
        self._rust_impl = None
        self._conn: Optional[sqlite3.Connection] = None

        try:
            from openjarvis._rust_bridge import get_rust_module
            _rust = get_rust_module()
            self._rust_impl = _rust.SQLiteMemory(self._db_path)
            self._is_rust = True
        except ImportError:
            # Native rust extension unavailable in current venv; use pure-Python SQLite FTS5 fallback
            logger.debug("Native openjarvis_rust unavailable; using pure-Python SQLite FTS5 backend")
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._create_tables()

    def _create_tables(self) -> None:
        if self._conn is None:
            return
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS documents (
                id       TEXT PRIMARY KEY,
                content  TEXT NOT NULL,
                source   TEXT NOT NULL DEFAULT '',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at REAL NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts
            USING fts5(
                content,
                source,
                content='documents',
                content_rowid='rowid',
                tokenize='porter unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS documents_ai AFTER INSERT ON documents BEGIN
                INSERT INTO documents_fts(rowid, content, source)
                VALUES (new.rowid, new.content, new.source);
            END;

            CREATE TRIGGER IF NOT EXISTS documents_ad AFTER DELETE ON documents BEGIN
                INSERT INTO documents_fts(documents_fts, rowid, content, source)
                VALUES('delete', old.rowid, old.content, old.source);
            END;

            CREATE TRIGGER IF NOT EXISTS documents_au AFTER UPDATE ON documents BEGIN
                INSERT INTO documents_fts(documents_fts, rowid, content, source)
                VALUES('delete', old.rowid, old.content, old.source);
                INSERT INTO documents_fts(rowid, content, source)
                VALUES (new.rowid, new.content, new.source);
            END;
        """)

    def store(
        self,
        content: str,
        *,
        source: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Persist *content* and return a unique document id."""
        if self._is_rust and self._rust_impl is not None:
            meta_json = json.dumps(metadata) if metadata else None
            doc_id = self._rust_impl.store(content, source, meta_json)
        else:
            doc_id = str(uuid.uuid4())
            meta_json = json.dumps(metadata) if metadata else "{}"
            assert self._conn is not None
            with self._conn:
                self._conn.execute(
                    "INSERT INTO documents (id, content, source, metadata, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (doc_id, content, source, meta_json, time.time()),
                )

        bus = get_event_bus()
        bus.publish(
            EventType.MEMORY_STORE,
            {
                "backend": self.backend_id,
                "doc_id": doc_id,
                "source": source,
            },
        )
        return doc_id

    def replace_source(
        self,
        source: str,
        documents: List[tuple[str, Optional[Dict[str, Any]]]],
    ) -> List[str]:
        """Atomically replace all documents associated with *source*."""
        if self._is_rust and self._rust_impl is not None:
            payload = [
                (content, json.dumps(metadata) if metadata else None)
                for content, metadata in documents
            ]
            doc_ids = self._rust_impl.replace_source(source, payload)
        else:
            assert self._conn is not None
            doc_ids = []
            with self._conn:
                self._conn.execute("DELETE FROM documents WHERE source = ?", (source,))
                for content, meta in documents:
                    doc_id = str(uuid.uuid4())
                    meta_json = json.dumps(meta) if meta else "{}"
                    self._conn.execute(
                        "INSERT INTO documents (id, content, source, metadata, created_at) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (doc_id, content, source, meta_json, time.time()),
                    )
                    doc_ids.append(doc_id)

        bus = get_event_bus()
        for doc_id in doc_ids:
            bus.publish(
                EventType.MEMORY_STORE,
                {
                    "backend": self.backend_id,
                    "doc_id": doc_id,
                    "source": source,
                },
            )
        return doc_ids

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        **kwargs: Any,
    ) -> List[RetrievalResult]:
        """Search via FTS5 MATCH with BM25 ranking."""
        if not query.strip():
            return []

        if self._is_rust and self._rust_impl is not None:
            from openjarvis._rust_bridge import retrieval_results_from_json

            results = retrieval_results_from_json(
                self._rust_impl.retrieve(query, top_k),
            )
        else:
            assert self._conn is not None
            fts_query = sanitize_fts5_query(query)
            results = []
            if fts_query:
                try:
                    cursor = self._conn.execute(
                        """
                        SELECT d.content, d.source, d.metadata, bm25(documents_fts) AS rank
                        FROM documents_fts f
                        JOIN documents d ON d.rowid = f.rowid
                        WHERE documents_fts MATCH ?
                        ORDER BY rank ASC
                        LIMIT ?
                        """,
                        (fts_query, top_k),
                    )
                    for row in cursor.fetchall():
                        meta = {}
                        if row["metadata"]:
                            try:
                                meta = json.loads(row["metadata"])
                            except Exception:
                                pass
                        results.append(
                            RetrievalResult(
                                content=row["content"],
                                score=abs(float(row["rank"])),
                                source=row["source"] or "",
                                metadata=meta,
                            )
                        )
                except sqlite3.OperationalError:
                    pass

            if not results:
                # Fallback to LIKE matching
                cursor = self._conn.execute(
                    """
                    SELECT content, source, metadata
                    FROM documents
                    WHERE content LIKE ?
                    LIMIT ?
                    """,
                    (f"%{query.strip()}%", top_k),
                )
                for row in cursor.fetchall():
                    meta = {}
                    if row["metadata"]:
                        try:
                            meta = json.loads(row["metadata"])
                        except Exception:
                            pass
                    results.append(
                        RetrievalResult(
                            content=row["content"],
                            score=1.0,
                            source=row["source"] or "",
                            metadata=meta,
                        )
                    )

        bus = get_event_bus()
        bus.publish(
            EventType.MEMORY_RETRIEVE,
            {
                "backend": self.backend_id,
                "query": query,
                "num_results": len(results),
            },
        )
        return results

    def delete(self, doc_id: str) -> bool:
        """Delete a document by id."""
        if self._is_rust and self._rust_impl is not None:
            return self._rust_impl.delete(doc_id)
        assert self._conn is not None
        with self._conn:
            cur = self._conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            return cur.rowcount > 0

    def clear(self) -> None:
        """Remove all stored documents."""
        if self._is_rust and self._rust_impl is not None:
            self._rust_impl.clear()
            return
        assert self._conn is not None
        with self._conn:
            self._conn.execute("DELETE FROM documents")

    def count(self) -> int:
        """Return the number of stored documents."""
        if self._is_rust and self._rust_impl is not None:
            return self._rust_impl.count()
        assert self._conn is not None
        cur = self._conn.execute("SELECT COUNT(*) FROM documents")
        row = cur.fetchone()
        return row[0] if row else 0

    def close(self) -> None:
        """Close the database connection."""
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None


__all__ = ["SQLiteMemory"]
