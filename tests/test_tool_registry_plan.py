from __future__ import annotations

import unittest

from app.core.tool_registry_plan import (
    ToolHandlerKind,
    build_tool_registry_plan,
)


class ToolRegistryPlanTests(unittest.TestCase):
    def test_collab_tools_can_be_disabled(self) -> None:
        plan = build_tool_registry_plan(
            has_environment=True,
            mcp_tools=[],
            collab_tools=False,
            agent_jobs_tools=True,
        )
        handler_names = {h.name for h in plan.handlers}
        self.assertNotIn("spawn_agent", handler_names)
        self.assertNotIn("wait_for_agent", handler_names)
        self.assertNotIn("send_message", handler_names)
        self.assertNotIn("resume_agent", handler_names)
        self.assertNotIn("followup_task", handler_names)
        self.assertNotIn("list_agents", handler_names)
        self.assertNotIn("close_agent", handler_names)

    def test_agent_jobs_tools_can_be_disabled(self) -> None:
        plan = build_tool_registry_plan(
            has_environment=True,
            mcp_tools=[],
            collab_tools=True,
            agent_jobs_tools=False,
        )
        handler_names = {h.name for h in plan.handlers}
        self.assertNotIn("spawn_agents_on_csv", handler_names)
        self.assertNotIn("report_agent_job_result", handler_names)

    def test_mcp_tools_are_registered_as_mcp_kind(self) -> None:
        plan = build_tool_registry_plan(
            has_environment=True,
            mcp_tools=[
                {
                    "name": "mcp__github__search_issues",
                    "description": "Search issues",
                    "input_schema": {"type": "object", "properties": {}},
                }
            ],
            collab_tools=True,
            agent_jobs_tools=True,
        )
        kinds = {h.name: h.kind for h in plan.handlers}
        self.assertEqual(kinds["mcp__github__search_issues"], ToolHandlerKind.MCP)

    def test_mcp_resource_and_prompt_helpers_can_be_disabled(self) -> None:
        plan = build_tool_registry_plan(
            has_environment=True,
            mcp_tools=[],
            collab_tools=True,
            agent_jobs_tools=True,
            mcp_resource_tools=False,
            mcp_prompt_tools=False,
        )
        handler_names = {h.name for h in plan.handlers}
        self.assertNotIn("list_mcp_resources", handler_names)
        self.assertNotIn("list_mcp_resource_templates", handler_names)
        self.assertNotIn("read_mcp_resource", handler_names)
        self.assertNotIn("list_mcp_prompts", handler_names)
        self.assertNotIn("get_mcp_prompt", handler_names)

    def test_collab_aliases_map_to_expected_handler_kinds(self) -> None:
        plan = build_tool_registry_plan(
            has_environment=True,
            mcp_tools=[],
            collab_tools=True,
            agent_jobs_tools=True,
        )
        kinds = {h.name: h.kind for h in plan.handlers}
        self.assertEqual(kinds["wait_agent"], ToolHandlerKind.WAIT_AGENT)
        self.assertEqual(kinds["send_input"], ToolHandlerKind.SEND_MESSAGE)

    def test_js_repl_tools_are_mapped(self) -> None:
        plan = build_tool_registry_plan(
            has_environment=True,
            mcp_tools=[],
            collab_tools=True,
            agent_jobs_tools=True,
        )
        kinds = {h.name: h.kind for h in plan.handlers}
        self.assertEqual(kinds["js_repl"], ToolHandlerKind.JS_REPL)
        self.assertEqual(kinds["js_repl_reset"], ToolHandlerKind.JS_REPL_RESET)


if __name__ == "__main__":
    unittest.main()
