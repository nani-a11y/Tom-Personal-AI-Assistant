"""Native persistent long-term memory for OpenJarvis.

This package provides the automatic memory service that extracts durable facts
from conversations in the background and persists them across sessions. It is
started and stopped as part of the ``jarvis serve`` / ``jarvis chat`` lifecycle
and configured via the ``[memory]`` section of ``config.toml``.
"""

from __future__ import annotations

from openjarvis.memory.extractor import FactExtractor
from openjarvis.memory.service import (
    MemoryService,
    build_memory_service,
    publish_completed_exchange,
)
from openjarvis.memory.store import (
    Fact,
    FactStore,
    LocalFactStore,
    create_fact_store,
    load_configured_facts,
)
from openjarvis.memory.tom_memory import (
    CATEGORY_ACTIVE_CONTEXT,
    CATEGORY_EPISODIC,
    CATEGORY_PROJECT,
    CATEGORY_USER_PROFILE,
    MemoryItem,
    SensitiveMemoryError,
    TomMemory,
    get_tom_memory,
)

__all__ = [
    "Fact",
    "FactStore",
    "FactExtractor",
    "LocalFactStore",
    "MemoryService",
    "build_memory_service",
    "create_fact_store",
    "load_configured_facts",
    "publish_completed_exchange",
    "TomMemory",
    "get_tom_memory",
    "MemoryItem",
    "SensitiveMemoryError",
    "CATEGORY_USER_PROFILE",
    "CATEGORY_PROJECT",
    "CATEGORY_EPISODIC",
    "CATEGORY_ACTIVE_CONTEXT",
]
