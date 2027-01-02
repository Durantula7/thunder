"""M6 Multi-Agent orchestration and enterprise 4-tier persistent memory."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .supervisor_graph import MultiAgentEngine

__all__ = ["MultiAgentEngine"]


def __getattr__(name: str):
    if name == "MultiAgentEngine":
        from .supervisor_graph import MultiAgentEngine

        return MultiAgentEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
