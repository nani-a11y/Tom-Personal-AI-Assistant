"""Storage primitive — persistent searchable storage."""

from __future__ import annotations

# Always-available backend
import openjarvis.tools.storage.sqlite  # noqa: F401

# Optional backends — import to trigger registration
try:
    import openjarvis.tools.storage.bm25  # noqa: F401
except ImportError:
    pass

try:
    import openjarvis.tools.storage.faiss_backend  # noqa: F401
except ImportError:
    pass

try:
    import openjarvis.tools.storage.colbert_backend  # noqa: F401
except ImportError:
    pass

try:
    import openjarvis.tools.storage.hybrid  # noqa: F401
except ImportError:
    pass

try:
    import openjarvis.tools.storage.dense  # noqa: F401
except ImportError:
    pass

def register_builtin_storage_backends() -> None:
    """Ensure standard built-in storage backends are registered in ``MemoryRegistry``.

    Can be safely called after registry resets or whenever storage backends are needed.
    """
    from openjarvis.core.registry import MemoryRegistry
    from openjarvis.tools.storage.sqlite import SQLiteMemory

    if not MemoryRegistry.contains("sqlite"):
        MemoryRegistry.register_value("sqlite", SQLiteMemory)

    for mod_name, key in [
        ("openjarvis.tools.storage.bm25", "bm25"),
        ("openjarvis.tools.storage.faiss_backend", "faiss"),
        ("openjarvis.tools.storage.colbert_backend", "colbert"),
        ("openjarvis.tools.storage.hybrid", "hybrid"),
        ("openjarvis.tools.storage.dense", "dense"),
    ]:
        try:
            mod = __import__(mod_name, fromlist=[key])
            for attr in dir(mod):
                cls = getattr(mod, attr)
                if isinstance(cls, type) and getattr(cls, "backend_id", None) == key:
                    if not MemoryRegistry.contains(key):
                        MemoryRegistry.register_value(key, cls)
        except (ImportError, Exception):
            pass


from openjarvis.tools.storage._stubs import MemoryBackend, RetrievalResult
from openjarvis.tools.storage.chunking import Chunk, ChunkConfig, chunk_text
from openjarvis.tools.storage.context import ContextConfig, inject_context
from openjarvis.tools.storage.ingest import ingest_path, read_document

__all__ = [
    "Chunk",
    "ChunkConfig",
    "ContextConfig",
    "MemoryBackend",
    "RetrievalResult",
    "chunk_text",
    "inject_context",
    "ingest_path",
    "read_document",
    "register_builtin_storage_backends",
]
