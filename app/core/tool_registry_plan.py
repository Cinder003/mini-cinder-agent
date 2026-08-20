from __future__ import annotations

"""
Tool registry planning for the Python runtime.

Purpose:
- Mirror cinder-rs/tools/src/tool_registry_plan.rs at a Python level.
- Build one deterministic "plan" object that decides which tool specs are
  exposed to the model and how each tool name maps to a runtime handler kind.

This module is intentionally runtime-only and does not include OS sandboxing or
database concerns.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .tools import TOOL_DEFINITIONS


class ToolHandlerKind(str, Enum):
    SHELL = "shell"
    APPLY_PATCH = "apply_patch"
    PLAN = "plan"
    REQUEST_USER_INPUT = "request_user_input"
    SPAWN_AGENT = "spawn_agent"
    WAIT_AGENT = "wait_agent"
    SEND_MESSAGE = "send_message"
    RESUME_AGENT = "resume_agent"
    FOLLOWUP_TASK = "followup_task"
    LIST_AGENTS = "list_agents"
    CLOSE_AGENT = "close_agent"
    LIST_DIR = "list_dir"
    TOOL_SEARCH = "tool_search"
    TOOL_SUGGEST = "tool_suggest"
    VIEW_IMAGE = "view_image"
    JS_REPL = "js_repl"
    JS_REPL_RESET = "js_repl_reset"
    DYNAMIC = "dynamic"
    AGENT_JOBS = "agent_jobs"
    MCP = "mcp"
    MCP_RESOURCE = "mcp_resource"
    MCP_PROMPT = "mcp_prompt"
    WEB_SEARCH = "web_search"
    UNKNOWN = "unknown"


@dataclass(slots=True)
class ConfiguredToolSpec:
    spec: dict[str, Any]
    supports_parallel_tool_calls: bool = False


@dataclass(slots=True)
class ToolHandlerSpec:
    name: str
    kind: ToolHandlerKind


@dataclass(slots=True)
class ToolRegistryPlan:
    specs: list[ConfiguredToolSpec] = field(default_factory=list)
    handlers: list[ToolHandlerSpec] = field(default_factory=list)

    def push_spec(
        self,
        spec: dict[str, Any],
        *,
        supports_parallel_tool_calls: bool,
    ) -> None:
        self.specs.append(
            ConfiguredToolSpec(
                spec=spec,
                supports_parallel_tool_calls=supports_parallel_tool_calls,
            )
        )

    def register_handler(self, name: str, kind: ToolHandlerKind) -> None:
        self.handlers.append(ToolHandlerSpec(name=name, kind=kind))


def _kind_for_tool_name(name: str, dynamic_names: set[str] | None = None) -> ToolHandlerKind:
    if name in ("shell", "container.exec", "local_shell", "shell_command", "exec_command"):
        return ToolHandlerKind.SHELL
    if name == "apply_patch":
        return ToolHandlerKind.APPLY_PATCH
    if name == "update_plan":
        return ToolHandlerKind.PLAN
    if name == "request_user_input":
        return ToolHandlerKind.REQUEST_USER_INPUT
    if name == "spawn_agent":
        return ToolHandlerKind.SPAWN_AGENT
    if name in ("wait_for_agent", "wait_agent"):
        return ToolHandlerKind.WAIT_AGENT
    if name in ("send_message", "send_input"):
        return ToolHandlerKind.SEND_MESSAGE
    if name == "resume_agent":
        return ToolHandlerKind.RESUME_AGENT
    if name == "followup_task":
        return ToolHandlerKind.FOLLOWUP_TASK
    if name == "list_agents":
        return ToolHandlerKind.LIST_AGENTS
    if name == "close_agent":
        return ToolHandlerKind.CLOSE_AGENT
    if name == "list_dir":
        return ToolHandlerKind.LIST_DIR
    if name == "tool_search":
        return ToolHandlerKind.TOOL_SEARCH
    if name == "tool_suggest":
        return ToolHandlerKind.TOOL_SUGGEST
    if name == "view_image":
        return ToolHandlerKind.VIEW_IMAGE
    if name == "js_repl":
        return ToolHandlerKind.JS_REPL
    if name == "js_repl_reset":
        return ToolHandlerKind.JS_REPL_RESET
    if name in ("spawn_agents_on_csv", "report_agent_job_result"):
        return ToolHandlerKind.AGENT_JOBS
    if name.startswith("mcp__"):
        return ToolHandlerKind.MCP
    if name in ("list_mcp_resources", "list_mcp_resource_templates", "read_mcp_resource"):
        return ToolHandlerKind.MCP_RESOURCE
    if name in ("list_mcp_prompts", "get_mcp_prompt"):
        return ToolHandlerKind.MCP_PROMPT
    if name == "web_search":
        return ToolHandlerKind.WEB_SEARCH
    if dynamic_names and name in dynamic_names:
        return ToolHandlerKind.DYNAMIC
    return ToolHandlerKind.UNKNOWN


def _is_parallel_tool(name: str) -> bool:
    # Keep parity intent from Rust planner: shell-like/read-only tools are
    # generally parallelizable while stateful mutation tools remain serial.
    return name in {
        "shell",
        "container.exec",
        "local_shell",
        "shell_command",
    } or name.startswith("mcp__")


def build_tool_registry_plan(
    *,
    has_environment: bool,
    mcp_tools: list[dict[str, Any]] | None = None,
    dynamic_tools: list[dict[str, Any]] | None = None,
    collab_tools: bool = True,
    agent_jobs_tools: bool = True,
    mcp_resource_tools: bool = True,
    mcp_prompt_tools: bool = True,
) -> ToolRegistryPlan:
    """
    Build a runtime tool registry plan from feature toggles.

    Parameters are intentionally minimal now; this is a stepping stone toward
    full cinder-rs ToolsConfig parity.
    """
    plan = ToolRegistryPlan()

    enabled_names: set[str] = set()

    for spec in TOOL_DEFINITIONS:
        name = str(spec.get("name", "")).strip()
        if not name:
            continue

        # Environment-dependent tools
        if not has_environment and name in {"shell", "apply_patch"}:
            continue

        # Collaboration tools
        if not collab_tools and name in {
            "spawn_agent",
            "wait_for_agent",
            "send_message",
            "resume_agent",
            "followup_task",
            "list_agents",
            "close_agent",
        }:
            continue

        # Agent jobs tools
        if not agent_jobs_tools and name in {"spawn_agents_on_csv", "report_agent_job_result"}:
            continue
        if not mcp_resource_tools and name in {
            "list_mcp_resources",
            "list_mcp_resource_templates",
            "read_mcp_resource",
        }:
            continue
        if not mcp_prompt_tools and name in {"list_mcp_prompts", "get_mcp_prompt"}:
            continue

        plan.push_spec(spec, supports_parallel_tool_calls=_is_parallel_tool(name))
        plan.register_handler(name, _kind_for_tool_name(name))
        enabled_names.add(name)

    for mcp_spec in mcp_tools or []:
        name = str(mcp_spec.get("name", "")).strip()
        if not name:
            continue
        plan.push_spec(mcp_spec, supports_parallel_tool_calls=True)
        plan.register_handler(name, _kind_for_tool_name(name))
        enabled_names.add(name)

    dynamic_names: set[str] = set()
    for dynamic_spec in dynamic_tools or []:
        name = str(dynamic_spec.get("name", "")).strip()
        if not name:
            continue
        dynamic_names.add(name)
        plan.push_spec(dynamic_spec, supports_parallel_tool_calls=False)
        plan.register_handler(name, _kind_for_tool_name(name, dynamic_names))
        enabled_names.add(name)

    # MCP resource helpers are routed in the Rust planner whenever MCP is
    # available. Keep handler parity markers even if not exposed as specs yet.
    if mcp_tools:
        for resource_name in (
            "list_mcp_resources",
            "list_mcp_resource_templates",
            "read_mcp_resource",
        ):
            if resource_name not in enabled_names:
                plan.register_handler(resource_name, ToolHandlerKind.MCP_RESOURCE)

    return plan
