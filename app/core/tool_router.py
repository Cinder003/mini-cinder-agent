from __future__ import annotations

"""
Plan-driven tool routing for the Python agent runtime.

This module mirrors the role of cinder-rs tool handler routing at a simplified
Python level: given a tool name and a registry plan, resolve a handler kind and
dispatch to the corresponding executor.
"""

from typing import Any, Awaitable, Callable

from .tool_registry_plan import ToolHandlerKind, ToolRegistryPlan

ToolExecutor = Callable[[str, dict[str, Any]], Awaitable[str]]


def resolve_handler_kind(plan: ToolRegistryPlan, tool_name: str) -> ToolHandlerKind:
    for handler in plan.handlers:
        if handler.name == tool_name:
            return handler.kind
    return ToolHandlerKind.UNKNOWN


async def dispatch_tool_call(
    *,
    plan: ToolRegistryPlan,
    tool_name: str,
    tool_id: str,
    tool_input: dict[str, Any],
    executors: dict[ToolHandlerKind, ToolExecutor],
) -> str:
    kind = resolve_handler_kind(plan, tool_name)
    executor = executors.get(kind)
    if executor is None:
        fallback = executors.get(ToolHandlerKind.UNKNOWN)
        if fallback is None:
            return f"Unknown tool: {tool_name}"
        return await fallback(tool_id, tool_input)
    return await executor(tool_id, tool_input)
