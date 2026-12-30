"""Agent implementations for baseline vs. hardened comparisons."""

from agent_workbench.agents.v0_demo import V0_SYSTEM_PROMPT, V0DemoAgent
from agent_workbench.agents.v1_hardened import (
    V1_REPAIR_SYSTEM_PROMPT,
    V1_SYSTEM_PROMPT,
    V1HardenedAgent,
)

__all__ = [
    "V0_SYSTEM_PROMPT",
    "V0DemoAgent",
    "V1_REPAIR_SYSTEM_PROMPT",
    "V1_SYSTEM_PROMPT",
    "V1HardenedAgent",
]
