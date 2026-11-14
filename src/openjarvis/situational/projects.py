"""Project and activity awareness module for Tom.

Inspects persistent project memories to understand:
- Which projects are ongoing
- Latest recorded project progress
- Current blockers
- Architectural decisions
- Next logical development step
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from openjarvis.memory import CATEGORY_PROJECT, MemoryItem, TomMemory, get_tom_memory

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ProjectStatus:
    """Active project status and development continuity record."""

    name: str
    objective: str
    tech_stack: str
    progress: str
    decisions: str
    blockers: str
    next_steps: str
    updated_at: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "objective": self.objective,
            "tech_stack": self.tech_stack,
            "progress": self.progress,
            "decisions": self.decisions,
            "blockers": self.blockers,
            "next_steps": self.next_steps,
            "updated_at": self.updated_at,
        }


class TomProjectManager:
    """Manager for Tom's project and development awareness."""

    def __init__(self, memory: Optional[TomMemory] = None) -> None:
        self._memory = memory or get_tom_memory()

    def get_project(self, name: str = "tom") -> Optional[ProjectStatus]:
        """Retrieve project status from persistent memory by name."""
        mems = self._memory.list_memories(category=CATEGORY_PROJECT, limit=50)
        target = name.strip().lower()
        for m in mems:
            if m.key.lower() == target or m.metadata.get("project_name", "").lower() == target:
                return self._mem_to_status(m)

        # Fallback to search query
        res = self._memory.retrieve(name, category=CATEGORY_PROJECT, top_k=1)
        if res:
            return self._mem_to_status(res[0])
        return None

    def list_projects(self) -> List[ProjectStatus]:
        """List all ongoing projects recorded in memory."""
        mems = self._memory.list_memories(category=CATEGORY_PROJECT, limit=50)
        return [self._mem_to_status(m) for m in mems]

    def update_project(
        self,
        name: str,
        objective: Optional[str] = None,
        tech_stack: Optional[str] = None,
        progress: Optional[str] = None,
        decisions: Optional[str] = None,
        blockers: Optional[str] = None,
        next_steps: Optional[str] = None,
    ) -> str:
        """Update or create project status in persistent memory."""
        curr = self.get_project(name)
        obj = objective if objective is not None else (curr.objective if curr else f"Project {name}")
        stack = tech_stack if tech_stack is not None else (curr.tech_stack if curr else "")
        prog = progress if progress is not None else (curr.progress if curr else "")
        decs = decisions if decisions is not None else (curr.decisions if curr else "")
        blks = blockers if blockers is not None else (curr.blockers if curr else "")
        nxt = next_steps if next_steps is not None else (curr.next_steps if curr else "")

        return self._memory.save_project(
            name=name,
            objective=obj,
            tech_stack=stack,
            progress=prog,
            decisions=decs,
            blockers=blks,
            next_steps=nxt,
        )

    def format_projects_summary(self) -> str:
        """Format ongoing projects into a compact single-line briefing."""
        projs = self.list_projects()
        if not projs:
            return "Active Projects: None registered."

        parts = []
        for p in projs[:2]:
            nxt_part = f" Next step: {p.next_steps}" if p.next_steps else ""
            prog_part = f" Progress: {p.progress}" if p.progress else ""
            parts.append(f"{p.name} ({p.objective}.{prog_part}.{nxt_part})")

        return f"Ongoing Projects: {'; '.join(parts)}"

    def answer_where_we_stopped(self, name: str = "tom") -> str:
        """Answer 'Where did we stop?' based on latest project memory."""
        p = self.get_project(name)
        if not p:
            return (
                f"We haven't recorded active status for project '{name}' yet, boss. "
                "Let me know our current progress and I'll log it."
            )

        resp = [f"Here is where we stand on {p.name}, boss:"]
        if p.progress:
            resp.append(f"- Latest Progress: {p.progress}")
        if p.decisions:
            resp.append(f"- Key Decisions: {p.decisions}")
        if p.blockers:
            resp.append(f"- Current Blockers: {p.blockers}")
        else:
            resp.append("- Blockers: None currently logged.")
        if p.next_steps:
            resp.append(f"- Next Step: {p.next_steps}")

        return "\n".join(resp)

    def _mem_to_status(self, m: MemoryItem) -> ProjectStatus:
        meta = m.metadata or {}
        name = meta.get("project_name") or m.key.capitalize() or "Project"
        obj = meta.get("objective", "")
        stack = meta.get("tech_stack", "")
        prog = meta.get("progress", "")
        decs = meta.get("decisions", "")
        blks = meta.get("blockers", "")
        nxt = meta.get("next_steps", "")

        # Fallback parse from raw content if metadata was empty
        if not prog and "Progress:" in m.content:
            parts = m.content.split("Progress:")
            if len(parts) > 1:
                prog = parts[1].split(".")[0].strip()

        return ProjectStatus(
            name=name,
            objective=obj,
            tech_stack=stack,
            progress=prog,
            decisions=decs,
            blockers=blks,
            next_steps=nxt,
            updated_at=m.updated_at,
        )


__all__ = [
    "ProjectStatus",
    "TomProjectManager",
]
