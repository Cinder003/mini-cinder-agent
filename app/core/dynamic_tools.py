from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any

from .tools import execute_shell

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class DynamicToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    command: str | None = None
    response_text: str | None = None

    def as_tool_definition(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


def _safe_format(template: str, data: dict[str, Any]) -> str:
    # Conservative formatter: only flat scalar substitutions.
    rendered = template
    for key, value in data.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            rendered = rendered.replace("{" + key + "}", str(value))
    return rendered


class DynamicToolsManager:
    def __init__(self) -> None:
        self._tools: dict[str, DynamicToolSpec] = {}

    def _load_from_file(self, cwd: str) -> list[dict[str, Any]]:
        path = os.path.join(cwd, ".cinder", "dynamic_tools.json")
        if not os.path.isfile(path):
            return []
        try:
            with open(path, "r", encoding="utf-8") as f:
                parsed = json.load(f)
            if isinstance(parsed, list):
                return [x for x in parsed if isinstance(x, dict)]
        except Exception as exc:
            logger.warning("Failed to parse dynamic tool file %s: %s", path, exc)
        return []

    def _load_from_env(self) -> list[dict[str, Any]]:
        raw = os.environ.get("CINDER_DYNAMIC_TOOLS_JSON", "").strip()
        if not raw:
            return []
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return [parsed]
            if isinstance(parsed, list):
                return [x for x in parsed if isinstance(x, dict)]
        except Exception as exc:
            logger.warning("Failed to parse CINDER_DYNAMIC_TOOLS_JSON: %s", exc)
        return []

    def _coerce_spec(self, raw: dict[str, Any]) -> DynamicToolSpec | None:
        name = str(raw.get("name", "") or "").strip()
        if not name:
            return None
        description = str(raw.get("description", "") or "Dynamic tool")
        input_schema = raw.get("input_schema")
        if not isinstance(input_schema, dict):
            input_schema = {"type": "object", "properties": {}}
        command = raw.get("command")
        response_text = raw.get("response_text")
        if command is not None:
            command = str(command)
        if response_text is not None:
            response_text = str(response_text)
        return DynamicToolSpec(
            name=name,
            description=description,
            input_schema=input_schema,
            command=command,
            response_text=response_text,
        )

    def load(self, cwd: str) -> None:
        merged = self._load_from_file(cwd) + self._load_from_env()
        tools: dict[str, DynamicToolSpec] = {}
        for raw in merged:
            spec = self._coerce_spec(raw)
            if spec is not None:
                tools[spec.name] = spec
        self._tools = tools

    def get_tool_definitions(self, cwd: str) -> list[dict[str, Any]]:
        self.load(cwd)
        return [spec.as_tool_definition() for spec in self._tools.values()]

    async def execute_tool(self, name: str, tool_input: dict[str, Any], cwd: str) -> str:
        spec = self._tools.get(name)
        if spec is None:
            return json.dumps({"error": f"Unknown dynamic tool: {name}"}, ensure_ascii=True)
        if spec.command:
            command = _safe_format(spec.command, tool_input)
            rc, out, err = await execute_shell(command=command, cwd=cwd, timeout=120.0)
            payload = {
                "exit_code": rc,
                "stdout": out,
                "stderr": err,
            }
            return json.dumps(payload, ensure_ascii=True)
        if spec.response_text:
            return _safe_format(spec.response_text, tool_input)
        return json.dumps({"ok": True, "input": tool_input}, ensure_ascii=True)


dynamic_tools_manager = DynamicToolsManager()

