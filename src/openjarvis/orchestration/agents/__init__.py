"""Tom specialist subagent implementations."""

from __future__ import annotations

from openjarvis.orchestration.agents.base_specialist import TomSpecialistBase
from openjarvis.orchestration.agents.coding_agent import TomCodingAgent
from openjarvis.orchestration.agents.desktop_agent import TomDesktopAgent
from openjarvis.orchestration.agents.environment_agent import TomEnvironmentAgent
from openjarvis.orchestration.agents.navigation_agent import TomNavigationAgent
from openjarvis.orchestration.agents.research_agent import TomResearchAgent
from openjarvis.orchestration.agents.routine_agent import TomRoutineAgent
from openjarvis.orchestration.agents.scheduling_agent import TomSchedulingAgent
from openjarvis.orchestration.agents.security_agent import TomSecurityAgent
from openjarvis.orchestration.agents.system_agent import TomSystemAgent
from openjarvis.orchestration.agents.vision_agent import TomVisionAgent

__all__ = [
    "TomCodingAgent",
    "TomDesktopAgent",
    "TomEnvironmentAgent",
    "TomNavigationAgent",
    "TomResearchAgent",
    "TomRoutineAgent",
    "TomSchedulingAgent",
    "TomSecurityAgent",
    "TomSpecialistBase",
    "TomSystemAgent",
    "TomVisionAgent",
]
