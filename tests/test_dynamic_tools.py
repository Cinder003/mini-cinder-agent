from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from app.core.dynamic_tools import DynamicToolsManager
from app.core.tool_registry_plan import ToolHandlerKind, build_tool_registry_plan


class DynamicToolsTests(unittest.IsolatedAsyncioTestCase):
    async def test_dynamic_tool_from_env_loads_and_executes_response_template(self) -> None:
        manager = DynamicToolsManager()
        raw = json.dumps(
            [
                {
                    "name": "echo_dynamic",
                    "description": "Echo template",
                    "input_schema": {"type": "object", "properties": {"name": {"type": "string"}}},
                    "response_text": "Hello {name}",
                }
            ]
        )
        with patch.dict("os.environ", {"CINDER_DYNAMIC_TOOLS_JSON": raw}, clear=False):
            defs = manager.get_tool_definitions(".")
            self.assertEqual(defs[0]["name"], "echo_dynamic")
            out = await manager.execute_tool("echo_dynamic", {"name": "World"}, ".")
            self.assertEqual(out, "Hello World")

    async def test_dynamic_tool_command_path_uses_shell_adapter(self) -> None:
        manager = DynamicToolsManager()
        raw = json.dumps(
            {
                "name": "run_cmd",
                "description": "Run command",
                "input_schema": {"type": "object", "properties": {"x": {"type": "string"}}},
                "command": "echo {x}",
            }
        )
        with patch.dict("os.environ", {"CINDER_DYNAMIC_TOOLS_JSON": raw}, clear=False), patch(
            "app.core.dynamic_tools.execute_shell",
            return_value=(0, "ok\n", ""),
        ):
            manager.get_tool_definitions(".")
            out = await manager.execute_tool("run_cmd", {"x": "abc"}, ".")
            payload = json.loads(out)
            self.assertEqual(payload["exit_code"], 0)
            self.assertIn("ok", payload["stdout"])

    def test_dynamic_tools_are_registered_as_dynamic_handler_kind(self) -> None:
        plan = build_tool_registry_plan(
            has_environment=True,
            mcp_tools=[],
            dynamic_tools=[
                {
                    "name": "dyn_one",
                    "description": "d",
                    "input_schema": {"type": "object", "properties": {}},
                }
            ],
            collab_tools=True,
            agent_jobs_tools=True,
        )
        kinds = {h.name: h.kind for h in plan.handlers}
        self.assertEqual(kinds["dyn_one"], ToolHandlerKind.DYNAMIC)


if __name__ == "__main__":
    unittest.main()

