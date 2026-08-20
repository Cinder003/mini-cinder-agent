from __future__ import annotations

"""
Self-Extension: ToolFactory — generate_and_register().

When the agent detects a capability gap (Stage 2 / Stage 3), it calls this
factory.  The factory:
  1. Asks the LLM to write a complete Python function + tool schema JSON.
  2. Validates syntax (ast.parse) and runs a static safety scan.
  3. Persists the file to app/core/tools/generated/{tool_name}.py.
  4. Dynamically imports the module (importlib) — no restart needed.
  5. Registers the executor in the live tool dict.
  6. Catalogs the tool in tool_catalog.json.

Safety constraints (enforced by the scanner):
  - No subprocess / os.system calls
  - No outbound network requests
  - No writes outside GENERATED_DIR
  - Cannot overwrite existing tools
"""

import ast
import importlib
import json
import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

GENERATED_DIR = Path(__file__).parent / "generated"
CATALOG_PATH = Path(__file__).parent / "tool_catalog.json"

# Patterns that indicate dangerous code
_DANGER_PATTERNS = [
    r"\bsubprocess\b",
    r"\bos\.system\b",
    r"\bos\.popen\b",
    r"\bexec\s*\(",
    r"\beval\s*\(",
    r"\b__import__\s*\(",
    r"\burllib\.request\b",
    r"\bhttpx\b",
    r"\brequests\b",
    r"\baiohttp\b",
    r"open\s*\(.*[\"']w",           # file writes (except controlled)
]

_GENERATION_PROMPT = """\
You are writing a Python tool function for an autonomous AI agent.

Capability needed: {description}

Write a complete, self-contained Python module that:
1. Defines exactly ONE async Python function named `{tool_name}` with full type hints.
2. The function must accept only JSON-serialisable keyword arguments.
3. Must return a string result.
4. Must include docstring + error handling.
5. Must NOT import subprocess, os.system, requests, httpx, aiohttp, urllib.
6. Must NOT write files outside its own scope.

After the function, output a JSON block (delimited by ```json ... ```) with:
{{
  "name": "{tool_name}",
  "description": "{description}",
  "input_schema": {{
    "type": "object",
    "properties": {{ ... }},
    "required": [...]
  }}
}}

Format:
```python
<function code here>
```
```json
<schema JSON here>
```
"""


# Live registry — populated at startup from existing generated tools and updated at runtime
_live_registry: dict[str, Callable] = {}


def register_tool(name: str, executor: Callable) -> None:
    """Register an executor in the live dict used by agent.py."""
    _live_registry[name] = executor
    logger.info("Registered tool: %s", name)


def get_registered_tools() -> dict[str, Callable]:
    return dict(_live_registry)


def tool_exists(name: str) -> bool:
    return name in _live_registry


class SafetyViolationError(Exception):
    pass


class ToolFactory:
    """
    Generates, validates, persists, and dynamically loads new tool functions.

    Usage:
        factory = ToolFactory(provider, model)
        tool_name = await factory.generate_and_register("parse CSV and return row count")
    """

    def __init__(self, provider: Any, model: str) -> None:
        self._provider = provider
        self._model = model

    async def generate_and_register(self, capability_description: str) -> str:
        """Full pipeline: generate → validate → persist → import → register → catalog."""
        tool_name = self._make_tool_name(capability_description)

        if tool_exists(tool_name):
            logger.info("Tool '%s' already registered, skipping generation", tool_name)
            return tool_name

        # 1. Generate
        code, schema = await self._generate_tool_code(capability_description, tool_name)

        # 2. Validate
        self._validate_syntax(code)
        self._safety_scan(code)

        # 3. Persist
        tool_path = GENERATED_DIR / f"{tool_name}.py"
        if tool_path.exists():
            raise FileExistsError(f"Generated tool file already exists: {tool_path}")
        tool_path.write_text(code, encoding="utf-8")
        logger.info("Generated tool written to: %s", tool_path)

        # 4. Dynamic import
        module_path = f"app.core.tools.generated.{tool_name}"
        try:
            module = importlib.import_module(module_path)
        except ModuleNotFoundError:
            # Fallback: try relative import
            import importlib.util
            spec = importlib.util.spec_from_file_location(tool_name, tool_path)
            module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
            spec.loader.exec_module(module)  # type: ignore[union-attr]

        executor = getattr(module, tool_name, None)
        if executor is None:
            raise AttributeError(f"Module {tool_name} has no function named '{tool_name}'")

        # 5. Register
        register_tool(tool_name, executor)

        # 6. Catalog
        await self._catalog(tool_name, capability_description, schema)

        return tool_name

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    async def _generate_tool_code(self, description: str, tool_name: str) -> tuple[str, dict]:
        prompt = _GENERATION_PROMPT.format(description=description, tool_name=tool_name)
        messages = [{"role": "user", "content": prompt}]

        async with self._provider.stream_messages(
            model=self._model,
            system="You write safe, correct Python. Return only the requested code and JSON.",
            messages=messages,
            tools=[],
            max_tokens=2048,
        ) as stream:
            chunks: list[str] = []
            async for event in stream:
                etype = getattr(event, "type", None)
                if etype == "content_block_delta":
                    delta = event.delta  # type: ignore[attr-defined]
                    if getattr(delta, "type", None) == "text_delta":
                        chunks.append(delta.text)

        raw = "".join(chunks)
        code, schema = self._extract_code_and_schema(raw)
        return code, schema

    def _extract_code_and_schema(self, raw: str) -> tuple[str, dict]:
        py_match = re.search(r"```python\s*(.*?)```", raw, re.DOTALL)
        json_match = re.search(r"```json\s*(.*?)```", raw, re.DOTALL)

        code = py_match.group(1).strip() if py_match else raw.strip()
        schema: dict = {}
        if json_match:
            try:
                schema = json.loads(json_match.group(1).strip())
            except json.JSONDecodeError:
                pass
        return code, schema

    def _validate_syntax(self, code: str) -> None:
        try:
            ast.parse(code)
        except SyntaxError as exc:
            raise SyntaxError(f"Generated tool has syntax errors: {exc}") from exc

    def _safety_scan(self, code: str) -> None:
        for pattern in _DANGER_PATTERNS:
            if re.search(pattern, code):
                raise SafetyViolationError(
                    f"Generated code contains disallowed pattern: {pattern!r}"
                )

    def _make_tool_name(self, description: str) -> str:
        words = re.sub(r"[^a-z0-9\s]", "", description.lower()).split()
        name = "_".join(words[:5])
        name = re.sub(r"[^a-z0-9_]", "", name)
        # Ensure uniqueness with a short suffix
        suffix = str(uuid.uuid4())[:6]
        return f"{name}_{suffix}" if name else f"tool_{suffix}"

    async def _catalog(self, tool_name: str, description: str, schema: dict) -> None:
        try:
            if CATALOG_PATH.exists():
                catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
            else:
                catalog = {"tools": [], "_schema": "1.0"}

            catalog["tools"].append({
                "name": tool_name,
                "description": description,
                "schema": schema,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "usage_count": 0,
                "success_rate": None,
            })
            CATALOG_PATH.write_text(
                json.dumps(catalog, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("Failed to update tool catalog: %s", exc)

    def increment_usage(self, tool_name: str, success: bool) -> None:
        """Update usage stats in the catalog (best-effort)."""
        try:
            catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
            for entry in catalog.get("tools", []):
                if entry["name"] == tool_name:
                    entry["usage_count"] = entry.get("usage_count", 0) + 1
                    prev_rate = entry.get("success_rate") or 0.0
                    count = entry["usage_count"]
                    entry["success_rate"] = round(
                        (prev_rate * (count - 1) + (1.0 if success else 0.0)) / count, 3
                    )
                    break
            CATALOG_PATH.write_text(
                json.dumps(catalog, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass


def load_generated_tools() -> None:
    """
    Called at startup to import all previously-generated tools and register them.
    This makes persisted tools available without regenerating them each session.
    """
    if not GENERATED_DIR.exists():
        return
    for path in GENERATED_DIR.glob("*.py"):
        if path.name.startswith("_"):
            continue
        tool_name = path.stem
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location(tool_name, path)
            if spec is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            executor = getattr(module, tool_name, None)
            if executor:
                register_tool(tool_name, executor)
        except Exception as exc:
            logger.warning("Could not load generated tool '%s': %s", tool_name, exc)
