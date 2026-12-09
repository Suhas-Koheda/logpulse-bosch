"""Small, inspectable tool registry shared by the deterministic Day 2 agents.

These Python tools are called by their owning agent. They are not exposed to the
LLM advisor; only the read-only evidence tools in graph.py are model-callable.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class AgentTool:
    name: str
    description: str
    handler: Callable


class ToolRegistry:
    def __init__(self, agent: str):
        self.agent = agent
        self._tools: dict[str, AgentTool] = {}

    def register(self, name: str, description: str, handler: Callable) -> None:
        if name in self._tools:
            raise ValueError(f"duplicate tool {name!r} for agent {self.agent}")
        self._tools[name] = AgentTool(name, description, handler)

    def invoke(self, name: str, *args, **kwargs):
        try:
            tool = self._tools[name]
        except KeyError:
            raise KeyError(f"unknown {self.agent} tool: {name}") from None
        return tool.handler(*args, **kwargs)

    def describe(self) -> list[dict[str, str]]:
        return [
            {"agent": self.agent, "name": tool.name, "description": tool.description} for tool in self._tools.values()
        ]
