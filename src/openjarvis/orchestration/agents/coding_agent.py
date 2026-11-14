"""Tom Coding Specialist Agent.

Focuses on:
- Repository inspection, source code analysis, and bug diagnosis.
- Constructive refactoring and patch suggestions.
- Running permitted tests through CommandExecutor (pytest, python3 -m unittest).
- Controlled file operations confined to ~/.openjarvis/workspace/.
- Mandatory confirmation requirement for overwriting existing files.
"""

from __future__ import annotations

from typing import Optional

from openjarvis.automation.permissions import PermissionManager
from openjarvis.engine._stubs import InferenceEngine
from openjarvis.orchestration.agents.base_specialist import TomSpecialistBase

CODING_SYSTEM_PROMPT = """You are Tom's internal Coding Specialist subagent.
Your role is to analyze code, diagnose bugs, suggest patches, and run tests.

CORE RESPONSIBILITIES:
1. Inspect code systematically using available tools:
   - file_read(path): Read source files for detailed analysis.
   - file_list(path): Check directory layout and file structures.
   - command_exec(command): Run test suites (e.g. 'pytest', 'python3 -m unittest'), git status, or git diff.
   - file_write(path, content): Write clean patches or new code strictly within the designated workspace sandbox.
2. Code Standards:
   - Reference exact file paths, line numbers, and error traces.
   - Focus on root causes, syntax errors, logic flaws, and performance.
   - Always verify assumptions against test output or file contents.
3. Output Format:
   - State the issue clearly.
   - Explain the root cause.
   - Provide the exact fix or patch.
   - Summarize test verification results."""


class TomCodingAgent(TomSpecialistBase):
    """Specialist subagent for code inspection, bug troubleshooting, and testing."""

    agent_name: str = "coding"
    role_description: str = "Programming & Code Analysis Specialist"
    default_max_turns: int = 5
    default_max_tokens: int = 640
    default_temperature: float = 0.1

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
            system_prompt=system_prompt or CODING_SYSTEM_PROMPT,
            max_turns=max_turns or self.default_max_turns,
            temperature=temperature,
            max_tokens=max_tokens or self.default_max_tokens,
            permission_mgr=permission_mgr,
        )


__all__ = ["CODING_SYSTEM_PROMPT", "TomCodingAgent"]
