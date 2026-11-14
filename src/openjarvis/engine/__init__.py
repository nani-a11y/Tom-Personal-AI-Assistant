"""Inference Engine primitive — LLM runtime management."""

from __future__ import annotations

import importlib
import logging

# Import engine modules to trigger @EngineRegistry.register() decorators
import openjarvis.engine.nim  # noqa: F401
import openjarvis.engine.ollama  # noqa: F401
import openjarvis.engine.openai_compat_engines  # noqa: F401
from openjarvis.engine._base import (
    EngineConnectionError,
    EngineContextLengthError,
    InferenceEngine,
    looks_like_context_length_error,
    messages_to_dicts,
)
from openjarvis.engine._discovery import discover_engines, discover_models, get_engine

logger = logging.getLogger(__name__)


def _register_optional_engines() -> None:
    """Register available optional engines and retain import diagnostics."""

    # OSError is caught alongside ImportError for apple_fm: its Swift bindings
    # load at import time and raise OSError, not ImportError, on a host whose
    # macOS or Xcode is too old. Letting that escape would take down every
    # other engine too.
    for optional in ("cloud", "litellm", "gemma_cpp", "apple_fm"):
        try:
            importlib.import_module(f".{optional}", __name__)
        except (ImportError, OSError) as exc:
            logger.debug("Optional engine %r unavailable: %s", optional, exc)


# Optional engines — only register if their SDK deps are present
_register_optional_engines()


def register_builtin_engines() -> None:
    """Ensure standard built-in engines are registered in ``EngineRegistry``.

    This can be called safely at any time, including after registry resets in test runners.
    """
    from openjarvis.core.registry import EngineRegistry
    from openjarvis.engine.ollama import OllamaEngine
    from openjarvis.engine.nim import NIMEngine
    from openjarvis.engine.openai_compat_engines import (
        ExoEngine,
        LemonadeEngine,
        LlamaCppEngine,
        LMStudioEngine,
        MLXEngine,
        NexaEngine,
        SGLangEngine,
        UzuEngine,
        VLLMEngine,
    )

    standard_engines = [
        ("ollama", OllamaEngine),
        ("nim", NIMEngine),
        ("vllm", VLLMEngine),
        ("sglang", SGLangEngine),
        ("llamacpp", LlamaCppEngine),
        ("mlx", MLXEngine),
        ("lmstudio", LMStudioEngine),
        ("exo", ExoEngine),
        ("nexa", NexaEngine),
        ("uzu", UzuEngine),
        ("lemonade", LemonadeEngine),
    ]
    for key, cls in standard_engines:
        if not EngineRegistry.contains(key):
            EngineRegistry.register_value(key, cls)

    _register_optional_engines()


__all__ = [
    "EngineConnectionError",
    "EngineContextLengthError",
    "InferenceEngine",
    "discover_engines",
    "discover_models",
    "get_engine",
    "looks_like_context_length_error",
    "messages_to_dicts",
    "register_builtin_engines",
]
