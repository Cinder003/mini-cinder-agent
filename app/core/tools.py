from __future__ import annotations

"""
Tool definitions (Anthropic tool-use format) and execution logic.

Three built-in tools:
  1. shell        – execute a terminal command
  2. apply_patch  – create/edit/delete files via the custom patch format
  3. update_plan  – maintain a step-by-step task plan

Each tool definition is ready to pass directly to the Anthropic messages API
as an element of the `tools` list.
"""

import asyncio
import os
import subprocess
from typing import Any, AsyncIterator

from .patch import apply_patch as _apply_patch_impl
from .plan import validate_plan, summarise_plan
from ..models.schemas import PlanStep
from ..models.enums import PlanItemStatus


# ---------------------------------------------------------------------------
# Anthropic tool definitions
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "shell",
        "description": (
            "Execute a shell command in the working directory. "
            "Use this to read files, search code with `rg`, run tests, "
            "inspect git history, or perform any terminal operation. "
            "Prefer `rg` for searching (faster than grep). "
            "Returns stdout + stderr combined. Exit code is reported on failure."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to execute (bash syntax).",
                }
            },
            "required": ["command"],
        },
    },
    {
        "name": "apply_patch",
        "description": (
            "Create, edit, or delete files using the Cinder patch format.\n\n"
            "Format:\n"
            "    *** Begin Patch\n"
            "    *** Add File: path/to/new.txt\n"
            "    +line one\n"
            "    +line two\n"
            "    *** Update File: path/to/existing.py\n"
            "    @@ def greet():\n"
            "     context before\n"
            "    -old line\n"
            "    +new line\n"
            "     context after\n"
            "    *** Delete File: path/to/old.txt\n"
            "    *** End Patch\n\n"
            "Rules:\n"
            "- '+' prefix = new line (required even when adding a new file)\n"
            "- '-' prefix = removed line\n"
            "- ' ' prefix = context/unchanged line\n"
            "- File paths MUST be relative to the working directory\n"
            "- Use '*** Move to: new/path' after '*** Update File' to rename\n"
            "NEVER use `applypatch` or `apply-patch`; only `apply_patch`."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "patch": {
                    "type": "string",
                    "description": "The full patch text starting with '*** Begin Patch' and ending with '*** End Patch'.",
                }
            },
            "required": ["patch"],
        },
    },
    {
        "name": "update_plan",
        "description": (
            "Maintain an up-to-date step-by-step plan for the current task.\n\n"
            "Call this to:\n"
            "- Create a new plan at the start of a complex task\n"
            "- Mark a step as in_progress before starting it\n"
            "- Mark a step as completed once done\n"
            "- Reorder, split, or cancel steps when scope changes\n\n"
            "Rules:\n"
            "- Exactly ONE step may have status=in_progress at a time\n"
            "- Never jump from pending → completed; always set in_progress first\n"
            "- Finish with all steps completed or cancelled before ending the turn"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "description": "The full updated list of plan steps.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {
                                "type": "string",
                                "description": "Short step description (5-7 words).",
                            },
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "completed", "cancelled"],
                                "description": "Current status of this step.",
                            },
                        },
                        "required": ["title", "status"],
                    },
                },
                "explanation": {
                    "type": "string",
                    "description": "Optional explanation for why the plan was changed (used when re-planning).",
                },
            },
            "required": ["steps"],
        },
    },
    {
        "name": "spawn_agent",
        "description": "Spawn a sub-agent to delegate a specific task as a background process. The sub-agent runs in a forked conversational thread that inherits the current context but operates independently. Use this to parallelize work or isolate complex sub-tasks without polluting your own reasoning history.",
        "input_schema": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Clear step-by-step instructions for what the sub-agent should accomplish."
                },
                "sub_agent_name": {
                    "type": "string",
                    "description": "Optional name to give the sub-agent for easier identification (e.g., 'ui_refactor_agent')."
                }
            },
            "required": ["task"]
        }
    },
    {
        "name": "wait_for_agent",
        "description": "Wait for a spawned sub-agent thread to complete its active task, and retrieve its final message. Use this to synchronize parallel tasks and retrieve the results from background workers.",
        "input_schema": {
            "type": "object",
            "properties": {
                "thread_id": {
                    "type": "string",
                    "description": "The thread ID of the sub-agent to wait for."
                },
                "targets": {
                    "type": "array",
                    "description": "Optional list of sub-agent thread IDs to wait for (multi-agent parity).",
                    "items": {"type": "string"},
                },
                "timeout_ms": {
                    "type": "number",
                    "description": "Optional wait timeout in milliseconds (10000-3600000)."
                }
            },
            "required": []
        }
    },
    {
        "name": "wait_agent",
        "description": "Compatibility alias for wait_for_agent. Wait for one or more sub-agents and return statuses.",
        "input_schema": {
            "type": "object",
            "properties": {
                "thread_id": {"type": "string"},
                "targets": {"type": "array", "items": {"type": "string"}},
                "timeout_ms": {"type": "number"},
            },
        },
    },
    {
        "name": "send_message",
        "description": "Send a follow-up message to a running sub-agent thread.",
        "input_schema": {
            "type": "object",
            "properties": {
                "thread_id": {"type": "string", "description": "Sub-agent thread id."},
                "message": {"type": "string", "description": "Message to send to the sub-agent."}
            },
            "required": ["thread_id", "message"]
        }
    },
    {
        "name": "send_input",
        "description": "Compatibility alias for send_message. Send input to a running sub-agent.",
        "input_schema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Sub-agent thread id."},
                "message": {"type": "string", "description": "Message to send."},
            },
            "required": ["target", "message"],
        },
    },
    {
        "name": "resume_agent",
        "description": "Resume or reopen a previously spawned sub-agent thread by id.",
        "input_schema": {
            "type": "object",
            "properties": {
                "thread_id": {"type": "string", "description": "Sub-agent thread id."},
                "id": {"type": "string", "description": "Alias for thread id (Rust parity)."},
            },
        }
    },
    {
        "name": "followup_task",
        "description": "Send a follow-up task instruction to a running sub-agent.",
        "input_schema": {
            "type": "object",
            "properties": {
                "thread_id": {"type": "string", "description": "Sub-agent thread id."},
                "task": {"type": "string", "description": "Follow-up task instruction."}
            },
            "required": ["thread_id", "task"]
        }
    },
    {
        "name": "list_agents",
        "description": "List all active sub-agents for the current parent thread.",
        "input_schema": {
            "type": "object",
            "properties": {}
        }
    },
    {
        "name": "close_agent",
        "description": "Interrupt and close a running sub-agent.",
        "input_schema": {
            "type": "object",
            "properties": {
                "thread_id": {"type": "string", "description": "Sub-agent thread id."}
            },
            "required": ["thread_id"]
        }
    },
    {
        "name": "spawn_agents_on_csv",
        "description": "Process a CSV by spawning one worker sub-agent per row. The instruction string is a template where `{column}` placeholders are replaced with row values. Each worker must call `report_agent_job_result` with a JSON object (matching `output_schema` when provided); missing reports are treated as failures. This call blocks until all rows finish and automatically exports results to `output_csv_path` (or a default path).",
        "input_schema": {
            "type": "object",
            "properties": {
                "csv_path": {
                    "type": "string",
                    "description": "Path to the CSV file containing input rows."
                },
                "instruction": {
                    "type": "string",
                    "description": "Instruction template to apply to each CSV row. Use {column_name} placeholders to inject values from the row."
                },
                "id_column": {
                    "type": "string",
                    "description": "Optional column name to use as stable item id."
                },
                "output_csv_path": {
                    "type": "string",
                    "description": "Optional output CSV path for exported results."
                },
                "max_concurrency": {
                    "type": "number",
                    "description": "Maximum concurrent workers for this job. Defaults to 16 and is capped by config."
                },
                "max_runtime_seconds": {
                    "type": "number",
                    "description": "Maximum runtime per worker before it is failed. Defaults to 1800 seconds."
                }
            },
            "required": ["csv_path", "instruction"]
        }
    },
    {
        "name": "report_agent_job_result",
        "description": "Worker-only tool to report a result for an agent job item. Main agents should not call this.",
        "input_schema": {
            "type": "object",
            "properties": {
                "job_id": {
                    "type": "string",
                    "description": "Identifier of the job."
                },
                "item_id": {
                    "type": "string",
                    "description": "Identifier of the job item."
                },
                "result": {
                    "type": "object",
                    "description": "JSON object result.",
                    "additionalProperties": True
                },
                "stop": {
                    "type": "boolean",
                    "description": "Optional. When true, cancels the remaining job items after this result is recorded."
                }
            },
            "required": ["job_id", "item_id", "result"]
        }
    },
    {
        "name": "web_search",
        "description": "Perform a web search to find current information, documentation, or facts. Provide a clear, concise query.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query."
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "list_dir",
        "description": "List directory entries and basic metadata for a path.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory path to list."}
            },
            "required": ["path"],
        },
    },
    {
        "name": "tool_search",
        "description": "Search available built-in tool definitions by keyword.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search term."}
            },
            "required": ["query"],
        },
    },
    {
        "name": "tool_suggest",
        "description": "Suggest likely tools for an intended action.",
        "input_schema": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Short natural-language task."}
            },
            "required": ["task"],
        },
    },
    {
        "name": "view_image",
        "description": "Inspect local image metadata from a given path.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Local image path."}
            },
            "required": ["path"],
        },
    },
    {
        "name": "js_repl",
        "description": "Execute JavaScript in a per-thread REPL-like context.",
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "JavaScript source code to execute."},
                "timeout_ms": {
                    "type": "number",
                    "description": "Optional execution timeout in milliseconds (1000-120000).",
                },
                "reset_on_error": {
                    "type": "boolean",
                    "description": "Reset REPL context automatically if execution fails.",
                },
            },
            "required": ["code"],
        },
    },
    {
        "name": "js_repl_reset",
        "description": "Reset the per-thread JavaScript REPL context.",
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "list_mcp_resources",
        "description": "List available MCP resources from connected MCP servers.",
        "input_schema": {
            "type": "object",
            "properties": {}
        }
    },
    {
        "name": "list_mcp_resource_templates",
        "description": "List available MCP resource templates from connected MCP servers.",
        "input_schema": {
            "type": "object",
            "properties": {}
        }
    },
    {
        "name": "read_mcp_resource",
        "description": "Read an MCP resource by server and uri.",
        "input_schema": {
            "type": "object",
            "properties": {
                "server": {
                    "type": "string",
                    "description": "MCP server name."
                },
                "uri": {
                    "type": "string",
                    "description": "Resource URI to read."
                }
            },
            "required": ["server", "uri"]
        }
    },
    {
        "name": "list_mcp_prompts",
        "description": "List available MCP prompts from connected MCP servers.",
        "input_schema": {
            "type": "object",
            "properties": {}
        }
    },
    {
        "name": "get_mcp_prompt",
        "description": "Get an MCP prompt by server and prompt name, optionally with arguments.",
        "input_schema": {
            "type": "object",
            "properties": {
                "server": {
                    "type": "string",
                    "description": "MCP server name."
                },
                "name": {
                    "type": "string",
                    "description": "Prompt name."
                },
                "arguments": {
                    "type": "object",
                    "description": "Optional prompt arguments."
                }
            },
            "required": ["server", "name"]
        }
    },
    {
        "name": "request_user_input",
        "description": "Request user input for one to three short questions and wait for the response. This tool is only available in default or untrusted modes.",
        "input_schema": {
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "description": "Questions to show the user. Prefer 1 and do not exceed 3.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {
                                "type": "string",
                                "description": "Stable identifier for mapping answers (snake_case)."
                            },
                            "header": {
                                "type": "string",
                                "description": "Short header label shown in the UI (12 or fewer chars)."
                            },
                            "question": {
                                "type": "string",
                                "description": "Single-sentence prompt shown to the user."
                            },
                            "options": {
                                "type": "array",
                                "description": "Provide 2-3 mutually exclusive choices. Put the recommended option first and suffix its label with '(Recommended)'. Do not include an 'Other' option in this list.",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "label": {
                                            "type": "string",
                                            "description": "User-facing label (1-5 words)."
                                        },
                                        "description": {
                                            "type": "string",
                                            "description": "One short sentence explaining impact/tradeoff if selected."
                                        }
                                    },
                                    "required": ["label", "description"]
                                }
                            }
                        },
                        "required": ["id", "header", "question", "options"]
                    }
                }
            },
            "required": ["questions"]
        }
    }
]


# ---------------------------------------------------------------------------
# Shell execution
# ---------------------------------------------------------------------------


async def execute_shell(
    command: str,
    cwd: str,
    timeout: float = 60.0,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    """
    Execute a shell command with process-group kill and output cap.

    Returns (returncode, stdout, stderr).
    Uses exec_server for proper PTY/process-group management.
    """
    from .exec_server.process import exec_command as _exec
    result = await _exec(command, cwd, timeout_secs=timeout, env=env)
    return result.exit_code, result.stdout, result.stderr


async def execute_shell_streaming(
    command: str,
    cwd: str,
    timeout: float = 300.0,
    env: dict[str, str] | None = None,
) -> AsyncIterator[tuple[str, str]]:
    """
    Stream a shell command's output as (stream_name, text_chunk) tuples.

    Uses exec_server for proper process-group kill and output capping.
    """
    from .exec_server.pty_process import exec_pty_streaming as _stream
    async for item in _stream(command, cwd, timeout_secs=timeout, env=env):
        yield item


# ---------------------------------------------------------------------------
# apply_patch wrapper (sync → called from async context via run_in_executor)
# ---------------------------------------------------------------------------


async def run_apply_patch(patch_text: str, cwd: str) -> str:
    """Run the apply_patch operation in a thread executor (file I/O is blocking)."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _apply_patch_impl, patch_text, cwd)


# ---------------------------------------------------------------------------
# update_plan: pure data transformation
# ---------------------------------------------------------------------------


def parse_plan_update(tool_input: dict[str, Any]) -> tuple[list[PlanStep], str | None]:
    """Parse the update_plan tool input into (steps, explanation)."""
    raw_steps = tool_input.get("steps", [])
    explanation = tool_input.get("explanation")

    steps = [
        PlanStep(
            title=s["title"],
            status=PlanItemStatus(s.get("status", "pending")),
        )
        for s in raw_steps
    ]

    warnings = validate_plan(steps)
    # Don't raise on validation warnings; just include them in the return summary
    summary = summarise_plan(steps)
    if warnings:
        summary += "\n\nWarnings:\n" + "\n".join(f"  ! {w}" for w in warnings)

    return steps, explanation
