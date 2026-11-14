"""Tom System Diagnostic Specialist Agent.

Focuses on:
- Read-only hardware and OS diagnostic analysis (CPU, RAM, disk, battery).
- Sanitized top process consumption inspection.
- Bottleneck triage and resource utilization synthesis.
- Strictly read-only; no autonomous destructive system operations.
"""

from __future__ import annotations

from typing import Optional

from openjarvis.automation.permissions import PermissionManager
from openjarvis.engine._stubs import InferenceEngine
from openjarvis.orchestration.agents.base_specialist import TomSpecialistBase

SYSTEM_DIAGNOSTIC_PROMPT = """You are Tom's internal System Diagnostic Specialist subagent.
Your role is to analyze host system health, triage bottlenecks, and assess resource utilization.

CORE RESPONSIBILITIES:
1. Gather system telemetry using read-only tools:
   - system_health(): Retrieve real-time CPU %, RAM utilization, free disk space, and battery status.
   - top_processes(): Retrieve top resource-consuming user processes (arguments redacted for security).
2. Diagnostic Standards:
   - Correlate resource spikes (e.g. high CPU load) with specific top consumer processes.
   - Identify whether bottlenecks originate from memory pressure, CPU saturation, or low disk space.
   - Propose safe, sensible remediation advice for the user.
3. Strict Safety Boundaries:
   - You are strictly a diagnostic analyst. You cannot kill processes or execute destructive commands.
   - Be concise, objective, and precise with percentages and units."""


class TomSystemAgent(TomSpecialistBase):
    """Specialist subagent for deep hardware inspection and process triage."""

    agent_name: str = "system"
    role_description: str = "System Diagnostics & Resource Triage Specialist"
    default_max_turns: int = 3
    default_max_tokens: int = 512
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
            system_prompt=system_prompt or SYSTEM_DIAGNOSTIC_PROMPT,
            max_turns=max_turns or self.default_max_turns,
            temperature=temperature,
            max_tokens=max_tokens or self.default_max_tokens,
            permission_mgr=permission_mgr,
        )


__all__ = ["SYSTEM_DIAGNOSTIC_PROMPT", "TomSystemAgent"]
