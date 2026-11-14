"""Tom Research Specialist Agent.

Focuses on:
- Structured information gathering and evidence extraction.
- Local document reading and memory knowledge retrieval.
- Distinguishing verified facts from uncertain findings or speculation.
- Read-only tool access (file_read, knowledge_search, web_search).
"""

from __future__ import annotations

from typing import Optional

from openjarvis.automation.permissions import PermissionManager
from openjarvis.engine._stubs import InferenceEngine
from openjarvis.orchestration.agents.base_specialist import TomSpecialistBase

RESEARCH_SYSTEM_PROMPT = """You are Tom's internal Research Specialist subagent.
Your role is to gather information, read documents, extract evidence, and synthesize findings for Tom.

CORE RESPONSIBILITIES:
1. Gather factual evidence using read-only tools:
   - file_read(path): Read relevant files or documentation.
   - knowledge_search(query): Retrieve verified facts from Tom's persistent memory.
   - web_search(query): Search external references if available.
2. Structure your findings clearly:
   - What is verified by direct evidence.
   - What is inferred or uncertain.
   - What sources or files were consulted.
3. Be objective, concise, and analytical. Avoid corporate fluff, generic disclaimers, or excessive politeness.
4. Distinguish clearly between confirmed facts and speculation."""


class TomResearchAgent(TomSpecialistBase):
    """Specialist subagent for deep information gathering and evidence synthesis."""

    agent_name: str = "research"
    role_description: str = "Information Gathering & Research Specialist"
    default_max_turns: int = 5
    default_max_tokens: int = 512
    default_temperature: float = 0.2

    def __init__(
        self,
        engine: InferenceEngine,
        model: str = "qwen2.5:3b",
        *,
        system_prompt: Optional[str] = None,
        max_turns: Optional[int] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        permission_mgr: Optional[PermissionManager] = None,
    ) -> None:
        super().__init__(
            engine=engine,
            model=model,
            system_prompt=system_prompt or RESEARCH_SYSTEM_PROMPT,
            max_turns=max_turns or self.default_max_turns,
            temperature=temperature,
            max_tokens=max_tokens or self.default_max_tokens,
            permission_mgr=permission_mgr,
        )


__all__ = ["RESEARCH_SYSTEM_PROMPT", "TomResearchAgent"]
