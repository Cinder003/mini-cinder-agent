from __future__ import annotations

from typing import Any

__all__ = ["run_agent_turn", "build_system_prompt", "apply_patch", "TOOL_DEFINITIONS"]


def __getattr__(name: str) -> Any:
    if name == "run_agent_turn":
        from .agent import run_agent_turn

        return run_agent_turn
    if name == "build_system_prompt":
        from .prompts import build_system_prompt

        return build_system_prompt
    if name == "apply_patch":
        from .patch import apply_patch

        return apply_patch
    if name == "TOOL_DEFINITIONS":
        from .tools import TOOL_DEFINITIONS

        return TOOL_DEFINITIONS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
