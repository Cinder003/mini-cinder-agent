from __future__ import annotations

"""
Core autonomous agent loop.

Flow per turn:
  1. Build LLM messages from conversation history + new user input.
  2. Call the configured model provider with streaming enabled and tool definitions.
  3. For each streamed content block:
       - text blocks  → emit item/agentMessage/delta events
       - tool_use     → execute the tool, emit result events, add to messages
  4. After each model response, if stop_reason == "tool_use", loop back to step 2.
  5. When stop_reason == "end_turn", emit turn/completed and exit.

The loop publishes SSE events via storage.store.publish_event() so the
/stream endpoint can forward them to connected clients in real time.
"""

import asyncio
import imghdr
import json
import logging
import os
import tempfile
import time
import uuid
import traceback
from typing import Any

from .prompts import build_system_prompt
from .project_doc import inject_project_doc
from .mcp import mcp_manager
from .dynamic_tools import dynamic_tools_manager
from .config import load_config
from .model_providers import get_model_provider
from .tool_registry_plan import build_tool_registry_plan, ToolHandlerKind
from .tool_router import dispatch_tool_call, resolve_handler_kind
from .tools import (
    execute_shell,
    execute_shell_streaming,
    run_apply_patch,
    parse_plan_update,
    TOOL_DEFINITIONS,
)
from .git_utils import create_ghost_commit
from .hooks import run_pre_tool_hooks, run_post_tool_hooks
from .request_user_input_utils import normalize_request_user_input_questions
from .sandboxing import enforce_sandbox_policy
from .exec_policy import build_exec_policy, RiskLevel as _RiskLevel
from .message_history import MessageHistory, build_history_from_rollout
from .agents_md import inject_project_instructions
from ..service.user_input_service import user_input_service
from ..service.approval_service import approval_service
from ..config import get_settings
from ..errors import AgentLoopError, ShellError
from ..models.schemas import (
    AgentMessageItem,
    CommandExecutionItem,
    FileChangeItem,
    PlanItem,
    ReasoningItem,
    TokenUsage,
)
from ..models.enums import (
    CommandExecOutputStream,
    ItemType,
    MessagePhase,
    TurnStatus,
)
from ..models.events import (
    AgentMessageDeltaEvent,
    AgentMessageDeltaParams,
    CommandExecutionApprovalEvent,
    CommandExecutionApprovalParams,
    CommandOutputDeltaEvent,
    CommandOutputDeltaParams,
    FileChangeApprovalEvent,
    FileChangeApprovalParams,
    FileChangeOutputDeltaEvent,
    FileChangeOutputDeltaParams,
    ItemCompletedEvent,
    ItemCompletedParams,
    ItemStartedEvent,
    ItemStartedParams,
    PlanDeltaEvent,
    PlanDeltaParams,
    RequestUserInputEvent,
    RequestUserInputParams,
    RequestUserInputQuestion,
    RequestUserInputOption,
    SubAgentStatusEvent,
    SubAgentStatusParams,
    SubAgentSpawnBeginEvent,
    SubAgentSpawnEndEvent,
    SubAgentInteractionBeginEvent,
    SubAgentInteractionEndEvent,
    SubAgentWaitingBeginEvent,
    SubAgentWaitingEndEvent,
    SubAgentCloseBeginEvent,
    SubAgentCloseEndEvent,
    SubAgentResumeBeginEvent,
    SubAgentResumeEndEvent,
    SubAgentLifecycleParams,
    ReasoningTextDeltaEvent,
    ReasoningTextDeltaParams,
    TokenUsageUpdatedEvent,
    TokenUsageUpdatedParams,
    TurnCompletedEvent,
    TurnCompletedParams,
    TurnStartedEvent,
    TurnStartedParams,
    ErrorEvent,
    ErrorParams,
)
from ..storage.memory import store, ConversationMessage

logger = logging.getLogger(__name__)
_js_repl_state: dict[str, list[str]] = {}
_JS_REPL_MIN_TIMEOUT_MS = 1_000
_JS_REPL_MAX_TIMEOUT_MS = 120_000
_JS_REPL_DEFAULT_TIMEOUT_MS = 60_000

# ---------------------------------------------------------------------------
# Cognitive pipeline — lazy imports to avoid circular deps at module load
# ---------------------------------------------------------------------------


def _classify_complexity(text: str) -> str:
    """Heuristic task complexity classifier: simple | medium | complex | ambiguous."""
    text_lower = text.lower()
    word_count = len(text.split())
    if word_count < 15:
        return "simple"
    complex_kw = {
        "architect", "design", "system", "refactor", "multiple", "all files",
        "implement", "build", "create", "integrate", "pipeline", "migrate",
        "end-to-end", "full", "complete", "everything",
    }
    if any(kw in text_lower for kw in complex_kw) or word_count > 60:
        return "complex"
    ambiguous_kw = {"should", "maybe", "or", "either", "which", "unclear", "not sure"}
    if any(kw in text_lower for kw in ambiguous_kw):
        return "ambiguous"
    return "medium"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _new_id() -> str:
    return str(uuid.uuid4())


async def _emit(turn_id: str, event) -> None:
    """Serialise an event model to JSON, persist to SQLite, and push onto the SSE queue.

    SQLite persistence (adapted from OpenClaw's event-ledger) enables durable
    replay via Last-Event-ID on client reconnect.  If the DB is unavailable the
    event is still published in-process with a monotonic fallback seq so the
    live stream is never blocked.
    """
    payload = json.dumps(event.model_dump(mode="json"))
    seq = 0
    try:
        from ..state.event_store import event_store
        seq = await event_store.append(turn_id, payload)
    except Exception:
        seq = store.next_event_seq(turn_id)
    await store.publish_event(turn_id, payload, seq)


def _wire_input_to_text(input_items) -> str:
    """Convert wire-format input items to plain text for the LLM user message."""
    if isinstance(input_items, str):
        return input_items
    parts: list[str] = []
    for item in input_items:
        if isinstance(item, dict):
            if item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif item.get("type") == "image":
                parts.append(f"[Image: {item.get('url', '')}]")
            elif item.get("type") == "localImage":
                parts.append(f"[Local Image: {item.get('path', '')}]")
            elif item.get("type") == "skill":
                parts.append(f"[Skill: {item.get('name', '')} @ {item.get('path', '')}]")
            elif item.get("type") == "mention":
                parts.append(f"[Mention: {item.get('name', '')} @ {item.get('path', '')}]")
        elif hasattr(item, "text"):
            parts.append(item.text)
    return "\n".join(parts)


def _build_user_message(input_items) -> ConversationMessage:
    text = _wire_input_to_text(input_items)
    return {"role": "user", "content": text}


def _assistant_content_to_text(blocks: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for blk in blocks:
        if blk.get("type") == "text":
            parts.append(str(blk.get("text", "")))
    return "".join(parts).strip()


def _validate_output_schema(text: str, output_schema: dict[str, Any]) -> tuple[bool, str | None]:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return False, "Final answer must be valid JSON."

    if not isinstance(parsed, dict):
        return False, "Final answer JSON must be an object."

    required = output_schema.get("required", [])
    if isinstance(required, list):
        for key in required:
            if key not in parsed:
                return False, f"Missing required field: {key}"

    properties = output_schema.get("properties", {})
    if isinstance(properties, dict):
        type_map = {
            "string": str,
            "number": (int, float),
            "integer": int,
            "boolean": bool,
            "object": dict,
            "array": list,
        }
        for key, schema in properties.items():
            if key not in parsed or not isinstance(schema, dict):
                continue
            expected_type = schema.get("type")
            py_type = type_map.get(expected_type)
            if py_type is None:
                continue
            value = parsed[key]
            if expected_type in ("integer", "number") and isinstance(value, bool):
                return False, f"Field {key} must be {expected_type}."
            if not isinstance(value, py_type):
                return False, f"Field {key} must be {expected_type}."

    return True, None


def _extract_final_stop_reason(final_message: Any) -> str | None:
    def _normalize(value: Any) -> str | None:
        if not isinstance(value, str) or not value:
            return None
        raw = value.strip().lower()
        if raw in ("end_turn", "endturn", "stop"):
            return "end_turn"
        if raw in ("tool_use", "tooluse", "tool_calls", "toolcalls"):
            return "tool_use"
        if raw in ("max_tokens", "length", "token_limit"):
            return "max_tokens"
        if raw == "steer":
            return "steer"
        return raw

    if final_message is None:
        return None
    value = _normalize(getattr(final_message, "stop_reason", None))
    if value:
        return value
    if isinstance(final_message, dict):
        value = _normalize(final_message.get("stop_reason"))
        if value:
            return value
    # Some providers expose finish_reason instead of stop_reason.
    value = _normalize(getattr(final_message, "finish_reason", None))
    if value:
        return value
    if isinstance(final_message, dict):
        value = _normalize(final_message.get("finish_reason"))
        if value:
            return value
    return None


def _extract_final_usage(final_message: Any) -> TokenUsage | None:
    if final_message is None:
        return None
    usage = getattr(final_message, "usage", None)
    if usage is None and isinstance(final_message, dict):
        usage = final_message.get("usage")
    if usage is None:
        return None
    return TokenUsage(
        input_tokens=int(getattr(usage, "input_tokens", getattr(usage, "prompt_tokens", 0)) or 0),
        output_tokens=int(getattr(usage, "output_tokens", getattr(usage, "completion_tokens", 0)) or 0),
        cache_read_input_tokens=int(getattr(usage, "cache_read_input_tokens", 0) or 0),
        cache_creation_input_tokens=int(getattr(usage, "cache_creation_input_tokens", 0) or 0),
    )


# ---------------------------------------------------------------------------
# Agent intelligence helpers  (implements the "Claude-like" reasoning patterns)
# ---------------------------------------------------------------------------

import ast as _ast_module
import re as _re_module

# Read-command prefixes: shell commands that consume file content into a result.
_READ_CMD_RE = _re_module.compile(
    r'^\s*(?:cat|head|tail|less|bat|grep|rg|sed|awk|python3?\s+-c\s+"[^"]*open)'
)

# File-path extraction from shell output (lines that look like paths).
_FILE_PATH_RE = _re_module.compile(r'(?:^|[\s\'"])(/[\w./\-]+\.\w+|[\w./\-]+\.\w+)')

# Patch header line patterns — extract file paths from patch text.
_PATCH_FILE_RE = _re_module.compile(
    r'^\*\*\*\s+(?:Update|Add|Delete)\s+File:\s+(.+)$', _re_module.MULTILINE
)

# Failure pattern → suggested corrective action
_FAIL_TRIAGE: list[tuple[_re_module.Pattern, str]] = [
    (_re_module.compile(r'FileNotFoundError|No such file or directory'), "Verify the path exists with list_dir before referencing it."),
    (_re_module.compile(r'PermissionError|Permission denied'), "Check file/directory permissions or run with appropriate access."),
    (_re_module.compile(r'JSONDecodeError|json\.decoder'), "Tool input JSON is malformed — check argument formatting."),
    (_re_module.compile(r'SyntaxError'), "Syntax error in generated code — review the change carefully before applying."),
    (_re_module.compile(r'ModuleNotFoundError|ImportError'), "Python import failed — ensure the package is installed in the environment."),
    (_re_module.compile(r'ConnectionError|TimeoutError|urllib\.error'), "Network request failed — check connectivity or retry."),
    (_re_module.compile(r'KeyError|AttributeError|TypeError'), "Type or attribute mismatch — verify the input matches the expected schema."),
    (_re_module.compile(r'PatchError|hunk.*failed|patch.*failed'), "Patch application failed — re-read the file to get the current content before patching."),
    (_re_module.compile(r'exit code: [1-9]'), "Command exited non-zero — review stderr output for the root cause."),
]


def _triage_failure(tool_name: str, error: str) -> str:
    """Return a one-sentence suggested corrective action for a tool failure."""
    for pattern, suggestion in _FAIL_TRIAGE:
        if pattern.search(error):
            return suggestion
    return "Review the error and try a different approach or tool."


def _extract_shell_file_refs(command: str, result: str) -> set[str]:
    """
    Extract file paths that a shell command likely read.

    Heuristic: if the command looks like a read command (cat, head, grep, …),
    extract the first path-like token from the command itself.
    """
    seen: set[str] = set()
    if _READ_CMD_RE.match(command):
        # Pull path-like tokens from the command string
        for m in _FILE_PATH_RE.finditer(command):
            p = m.group(1).strip("'\"")
            if "." in p:
                seen.add(p)
    # Also scan result text for path-like lines (e.g. from list_dir)
    for m in _FILE_PATH_RE.finditer(result[:2000]):
        p = m.group(1)
        if "." in p and len(p) > 2:
            seen.add(p)
    return seen


def _extract_patch_paths(patch_text: str) -> list[str]:
    """Return the file paths targeted by a Cinder-format patch."""
    return [m.group(1).strip() for m in _PATCH_FILE_RE.finditer(patch_text)]


def _verify_python_syntax(file_path: str, cwd: str) -> str | None:
    """
    Check Python syntax of a file after it was patched.

    Returns an error string if syntax is bad, None if clean.
    Reads the file directly from disk — only call after apply_patch succeeds.
    """
    abs_path = file_path if os.path.isabs(file_path) else os.path.join(cwd, file_path)
    try:
        with open(abs_path, "r", encoding="utf-8", errors="replace") as fh:
            src = fh.read()
        _ast_module.parse(src, filename=abs_path)
        return None  # syntax OK
    except SyntaxError as se:
        return f"line {se.lineno}: {se.msg}"
    except Exception:
        return None  # can't read → skip silently


# Shell redirection target: detects `cmd > file` or `cmd >> file`
_SHELL_WRITE_RE = _re_module.compile(r'>+\s*([\w./\-]+\.\w+)')


# ---------------------------------------------------------------------------
# Approval gate
# ---------------------------------------------------------------------------


async def _check_approval(
    turn_id: str,
    thread_id: str,
    item_id: str,
    action_type: str,
    event,
    auto_approve: bool,
) -> str:
    """
    Emit an approval-request event and either auto-approve or wait for the
    client to POST a decision.

    Guardian Approval Flow: if this thread is a sub-agent, bubble the
    approval event to the parent thread's active turn as well.
    """
    await _emit(turn_id, event)

    # Guardian: bubble to parent if applicable
    from .agent_control import _registry
    agent_info = _registry.get(thread_id)
    key = f"{turn_id}:{item_id}"
    if agent_info and agent_info.parent_thread_id:
        parent_turn_id = store.get_active_turn(agent_info.parent_thread_id)
        if parent_turn_id:
            await _emit(parent_turn_id, event)
            approval_service.link_alias(f"{parent_turn_id}:{item_id}", key)

    if auto_approve:
        return "accept"

    event_params = getattr(event, "params", None)
    command_or_patch = ""
    if event_params is not None:
        command_or_patch = (
            getattr(event_params, "command", None)
            or getattr(event_params, "patch", None)
            or ""
        )
    return await approval_service.request_approval(
        key=key,
        turn_id=turn_id,
        thread_id=thread_id,
        item_id=item_id,
        action_type=action_type,
        command_or_patch=command_or_patch,
        risk_level="low",
        timeout=120.0,
    )


# ---------------------------------------------------------------------------
# Tool dispatch
# ---------------------------------------------------------------------------


async def _run_shell_tool(
    tool_use_id: str,
    tool_input: dict[str, Any],
    turn_id: str,
    thread_id: str,
    cwd: str,
    approval_policy: str,
) -> tuple[CommandExecutionItem, str]:
    """Execute the shell tool and return (item, tool_result_text)."""
    command = tool_input.get("command", "")
    item_id = _new_id()

    item = CommandExecutionItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        command=command,
    )

    # Emit item/started
    await _emit(turn_id, ItemStartedEvent(params=ItemStartedParams(item=item)))

    # Sandbox enforcement (OS-level + path policy) — hard block regardless of approval mode
    try:
        enforce_sandbox_policy(command)
    except ShellError as e:
        item = item.model_copy(update={"exit_code": -1, "stderr": str(e)})
        store.append_turn_item(turn_id, item)
        await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))
        return item, str(e)

    # ExecPolicy: map approval_policy string + command risk → allow / ask / reject
    # This is the canonical decision point (replaces the raw auto_approve bool).
    policy_result = build_exec_policy(approval_policy).evaluate(command)

    if policy_result.rejected:
        reason = policy_result.reason or f"Blocked by exec policy (risk={policy_result.risk_level.value})"
        item = item.model_copy(update={"exit_code": -1, "stderr": reason})
        store.append_turn_item(turn_id, item)
        await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))
        return item, reason

    # Approval gate — auto-approve if policy says allowed, otherwise prompt user
    approval_event = CommandExecutionApprovalEvent(
        params=CommandExecutionApprovalParams(
            turn_id=turn_id,
            item_id=item_id,
            thread_id=thread_id,
            command=command,
        )
    )
    gate_decision = await _check_approval(
        turn_id, thread_id, item_id, "shell", approval_event,
        auto_approve=policy_result.allowed,
    )

    if gate_decision == "reject":
        item = item.model_copy(update={"exit_code": -1, "stderr": "Rejected by user."})
        store.append_turn_item(turn_id, item)
        await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))
        return item, f"Command rejected by user: {command}"

    item = item.model_copy(update={"approved": True})

    # Run pre hooks
    await run_pre_tool_hooks("shell", tool_input, cwd)

    # Execute streaming
    stdout, stderr = "", ""
    try:
        async for stream_type, chunk in execute_shell_streaming(command, cwd):
            if stream_type == "stdout":
                stdout += chunk
                await _emit(
                    turn_id,
                    CommandOutputDeltaEvent(
                        params=CommandOutputDeltaParams(
                            turn_id=turn_id,
                            item_id=item_id,
                            thread_id=thread_id,
                            stream=CommandExecOutputStream.stdout,
                            delta=chunk,
                        )
                    ),
                )
            else:
                stderr += chunk
                await _emit(
                    turn_id,
                    CommandOutputDeltaEvent(
                        params=CommandOutputDeltaParams(
                            turn_id=turn_id,
                            item_id=item_id,
                            thread_id=thread_id,
                            stream=CommandExecOutputStream.stderr,
                            delta=chunk,
                        )
                    ),
                )
        returncode = 0  # To properly report return code `execute_shell_streaming` needs to yield it.
    except Exception as e:
        stderr += f"\nError: {e}"
        returncode = -1

    item = item.model_copy(update={"exit_code": returncode, "stdout": stdout, "stderr": stderr})
    store.append_turn_item(turn_id, item)
    await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))

    # Build tool result text
    output_parts: list[str] = []
    if stdout:
        output_parts.append(stdout)
    if stderr:
        output_parts.append(f"[stderr]\n{stderr}")
    if returncode != 0:
        output_parts.append(f"[exit code: {returncode}]")

    result_text = "\n".join(output_parts).strip() or "(no output)"
    
    # Run post hooks
    await run_post_tool_hooks("shell", tool_input, result_text, cwd)

    return item, result_text


async def _run_apply_patch_tool(
    tool_use_id: str,
    tool_input: dict[str, Any],
    turn_id: str,
    thread_id: str,
    cwd: str,
    auto_approve: bool,
) -> tuple[FileChangeItem, str]:
    """Execute the apply_patch tool and return (item, tool_result_text)."""
    patch_text = tool_input.get("patch", "")
    item_id = _new_id()

    item = FileChangeItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        patch=patch_text,
    )

    # Emit item/started
    await _emit(turn_id, ItemStartedEvent(params=ItemStartedParams(item=item)))

    # Approval gate
    approval_event = FileChangeApprovalEvent(
        params=FileChangeApprovalParams(
            turn_id=turn_id,
            item_id=item_id,
            thread_id=thread_id,
            patch=patch_text,
        )
    )
    decision = await _check_approval(
        turn_id, thread_id, item_id, "file_change", approval_event, auto_approve
    )

    if decision == "reject":
        item = item.model_copy(update={"result": "Rejected by user."})
        store.append_turn_item(turn_id, item)
        await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))
        return item, "Patch rejected by user."

    item = item.model_copy(update={"approved": True})

    # Apply patch
    try:
        result = await run_apply_patch(patch_text, cwd)
    except Exception as exc:
        error_msg = f"apply_patch failed: {exc}"
        item = item.model_copy(update={"result": error_msg})
        await _emit(
            turn_id,
            FileChangeOutputDeltaEvent(
                params=FileChangeOutputDeltaParams(
                    turn_id=turn_id, item_id=item_id, thread_id=thread_id, delta=error_msg
                )
            ),
        )
        store.append_turn_item(turn_id, item)
        await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))
        return item, error_msg

    # Stream result delta
    await _emit(
        turn_id,
        FileChangeOutputDeltaEvent(
            params=FileChangeOutputDeltaParams(
                turn_id=turn_id, item_id=item_id, thread_id=thread_id, delta=result
            )
        ),
    )

    item = item.model_copy(update={"result": result})
    store.append_turn_item(turn_id, item)
    await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))

    return item, result


async def _run_update_plan_tool(
    tool_use_id: str,
    tool_input: dict[str, Any],
    turn_id: str,
    thread_id: str,
) -> tuple[PlanItem, str]:
    """Execute the update_plan tool and return (item, tool_result_text)."""
    item_id = _new_id()
    steps, explanation = parse_plan_update(tool_input)

    item = PlanItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        steps=steps,
        explanation=explanation,
    )

    await _emit(turn_id, ItemStartedEvent(params=ItemStartedParams(item=item)))

    await _emit(
        turn_id,
        PlanDeltaEvent(
            params=PlanDeltaParams(
                turn_id=turn_id,
                item_id=item_id,
                thread_id=thread_id,
                steps=steps,
                explanation=explanation,
            )
        ),
    )

    store.append_turn_item(turn_id, item)
    await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))

    from .plan import summarise_plan
    summary = summarise_plan(steps)
    return item, f"Plan updated.\n{summary}"


async def _run_spawn_agent_tool(
    tool_use_id: str,
    tool_input: dict[str, Any],
    turn_id: str,
    thread_id: str,
    subagent_depth: int = 0,
) -> tuple[CommandExecutionItem, str]:
    """Execute the spawn_agent tool and return (item, tool_result_text)."""
    from .agent_control import get_agent_control
    item_id = _new_id()
    pending_item = CommandExecutionItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        command="spawn_agent",
    )
    await _emit(turn_id, ItemStartedEvent(params=ItemStartedParams(item=pending_item)))
    task = tool_input.get("task", "")
    name = tool_input.get("sub_agent_name", "sub_agent")
    model_hint = str(tool_input.get("model", "") or "")
    effort_hint = str(tool_input.get("reasoning_effort", "") or "")
    await _emit(
        turn_id,
        SubAgentSpawnBeginEvent(
            params=SubAgentLifecycleParams(
                turn_id=turn_id,
                thread_id=thread_id,
                sub_agent_thread_id="",
                call_id=tool_use_id,
                sender_thread_id=thread_id,
                prompt=task,
                model=model_hint,
                reasoning_effort=effort_hint,
                message=f"Spawning sub-agent '{name}'",
            )
        ),
    )
    control = get_agent_control(thread_id)
    try:
        spawned_thread_id = await control.spawn(
            role=name,
            instructions=task,
            subagent_depth=subagent_depth,
        )
    except Exception as exc:
        result_text = f"spawn_agent failed: {exc}"
        item = CommandExecutionItem(
            id=item_id,
            turn_id=turn_id,
            thread_id=thread_id,
            command=f"spawn_agent {name}",
            stdout=result_text,
            exit_code=1,
            approved=True,
        )
        store.append_turn_item(turn_id, item)
        await _emit(
            turn_id,
            ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)),
        )
        await _emit(
            turn_id,
            SubAgentStatusEvent(
                params=SubAgentStatusParams(
                    turn_id=turn_id,
                    thread_id=thread_id,
                    sub_agent_thread_id="",
                    status="failed",
                    message=result_text,
                )
            ),
        )
        await _emit(
            turn_id,
            SubAgentSpawnEndEvent(
                params=SubAgentLifecycleParams(
                    turn_id=turn_id,
                    thread_id=thread_id,
                    sub_agent_thread_id="",
                    call_id=tool_use_id,
                    sender_thread_id=thread_id,
                    prompt=task,
                    model=model_hint,
                    reasoning_effort=effort_hint,
                    status="failed",
                    message=result_text,
                )
            ),
        )
        return item, result_text
    
    item = CommandExecutionItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        command=f"spawn_agent {name}",
        stdout=f"Spawned sub-agent '{name}' with thread ID: {spawned_thread_id}",
        exit_code=0,
        approved=True,
    )
    store.append_turn_item(turn_id, item)
    await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))
    await _emit(
        turn_id,
        SubAgentSpawnEndEvent(
            params=SubAgentLifecycleParams(
                turn_id=turn_id,
                thread_id=thread_id,
                sub_agent_thread_id=spawned_thread_id,
                call_id=tool_use_id,
                sender_thread_id=thread_id,
                new_thread_id=spawned_thread_id,
                new_agent_nickname=name,
                new_agent_role=name,
                prompt=task,
                model=model_hint,
                reasoning_effort=effort_hint,
                status="running",
                message=f"Sub-agent '{name}' spawned",
            )
        ),
    )
    await _emit(
        turn_id,
        SubAgentStatusEvent(
            params=SubAgentStatusParams(
                turn_id=turn_id,
                thread_id=thread_id,
                sub_agent_thread_id=spawned_thread_id,
                status="running",
                message=f"Sub-agent '{name}' spawned",
            )
        ),
    )

    result_text = f"Sub-agent '{name}' started in background thread {spawned_thread_id}. Note: it runs asynchronously."
    return item, result_text


async def _run_wait_for_agent_tool(
    tool_use_id: str,
    tool_input: dict[str, Any],
    turn_id: str,
    thread_id: str,
) -> tuple[CommandExecutionItem, str]:
    """Wait for sub-agent to complete and get its last message."""
    from .agent_control import get_agent_control, DEFAULT_WAIT_TIMEOUT_MS
    item_id = _new_id()
    pending_item = CommandExecutionItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        command="wait_for_agent",
    )
    await _emit(turn_id, ItemStartedEvent(params=ItemStartedParams(item=pending_item)))

    targets_raw = tool_input.get("targets")
    target_thread_id = str(tool_input.get("thread_id", "") or "")
    target_thread_ids: list[str] = []
    if isinstance(targets_raw, list):
        for t in targets_raw:
            tt = str(t or "").strip()
            if tt:
                target_thread_ids.append(tt)
    if target_thread_id and target_thread_id not in target_thread_ids:
        target_thread_ids.append(target_thread_id)
    if not target_thread_ids:
        result_text = "wait_for_agent failed: provide thread_id or targets"
        item = CommandExecutionItem(
            id=item_id,
            turn_id=turn_id,
            thread_id=thread_id,
            command="wait_for_agent",
            stdout=result_text,
            exit_code=1,
            approved=True,
        )
        store.append_turn_item(turn_id, item)
        await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))
        return item, result_text
    await _emit(
        turn_id,
        SubAgentWaitingBeginEvent(
            params=SubAgentLifecycleParams(
                turn_id=turn_id,
                thread_id=thread_id,
                sub_agent_thread_id=target_thread_ids[0],
                call_id=tool_use_id,
                sender_thread_id=thread_id,
                receiver_thread_ids=target_thread_ids,
                message="Waiting for sub-agent",
            )
        ),
    )
    timeout_ms = int(tool_input.get("timeout_ms", DEFAULT_WAIT_TIMEOUT_MS) or DEFAULT_WAIT_TIMEOUT_MS)
    if timeout_ms <= 0:
        result_text = "wait_for_agent failed: timeout_ms must be greater than zero"
        item = CommandExecutionItem(
            id=item_id,
            turn_id=turn_id,
            thread_id=thread_id,
            command="wait_for_agent",
            stdout=result_text,
            exit_code=1,
            approved=True,
        )
        store.append_turn_item(turn_id, item)
        await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))
        return item, result_text
    timeout_ms = max(10_000, min(3_600_000, timeout_ms))
    control = get_agent_control(thread_id)
    statuses: dict[str, str] = {}
    outputs: dict[str, str] = {}
    timed_out = False

    async def _wait_one(target: str) -> None:
        nonlocal timed_out
        try:
            result = await control.wait_checked(target, timeout=timeout_ms / 1000.0)
            statuses[target] = "completed"
            outputs[target] = result or ""
        except TimeoutError:
            statuses[target] = "running"
            timed_out = True
        except Exception as exc:
            msg = str(exc).lower()
            if "interrupted" in msg:
                statuses[target] = "interrupted"
            elif "closed" in msg:
                statuses[target] = "closed"
            elif "not found" in msg:
                statuses[target] = "not_found"
            else:
                statuses[target] = "failed"
            outputs[target] = str(exc)

    await asyncio.gather(*(_wait_one(target) for target in target_thread_ids))
    failures = [s for s in statuses.values() if s in {"failed", "interrupted", "closed", "not_found"}]
    exit_code = 1 if failures else 0
    if len(target_thread_ids) == 1:
        only = target_thread_ids[0]
        state = statuses.get(only, "failed")
        lifecycle_status = state
        if state == "completed":
            out = outputs.get(only, "")
            if out:
                result_text = f"Sub-agent Thread {only} completed.\nFinal Message:\n{out}"
            else:
                result_text = f"Sub-agent Thread {only} completed, but had no output."
        elif state == "running":
            result_text = f"Sub-agent Thread {only} is still running (timeout after {timeout_ms} ms)."
        else:
            result_text = f"wait_for_agent failed: {outputs.get(only, state)}"
    else:
        lifecycle_status = "running" if timed_out and not failures else ("failed" if failures else "completed")
        result_text = json.dumps(
            {"statuses": statuses, "timed_out": timed_out, "outputs": outputs},
            ensure_ascii=True,
        )
        
    item = CommandExecutionItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        command=f"wait_for_agent {','.join(target_thread_ids)}",
        stdout=result_text,
        exit_code=exit_code,
        approved=True,
    )
    store.append_turn_item(turn_id, item)
    await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))
    await _emit(
        turn_id,
        SubAgentWaitingEndEvent(
            params=SubAgentLifecycleParams(
                turn_id=turn_id,
                thread_id=thread_id,
                sub_agent_thread_id=target_thread_ids[0],
                call_id=tool_use_id,
                sender_thread_id=thread_id,
                receiver_thread_ids=target_thread_ids,
                statuses=statuses,
                status=lifecycle_status,
                message=result_text,
            )
        ),
    )
    await _emit(
        turn_id,
        SubAgentStatusEvent(
            params=SubAgentStatusParams(
                turn_id=turn_id,
                thread_id=thread_id,
                sub_agent_thread_id=target_thread_ids[0],
                status=lifecycle_status,
                message=result_text,
            )
        ),
    )

    return item, result_text


async def _run_send_message_tool(
    tool_use_id: str,
    tool_input: dict[str, Any],
    turn_id: str,
    thread_id: str,
) -> tuple[CommandExecutionItem, str]:
    from .agent_control import get_agent_control
    item_id = _new_id()
    pending_item = CommandExecutionItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        command="send_message",
    )
    await _emit(turn_id, ItemStartedEvent(params=ItemStartedParams(item=pending_item)))

    target_thread_id = str(tool_input.get("thread_id") or tool_input.get("target") or "")
    message = str(tool_input.get("message", "") or "")
    await _emit(
        turn_id,
        SubAgentInteractionBeginEvent(
            params=SubAgentLifecycleParams(
                turn_id=turn_id,
                thread_id=thread_id,
                sub_agent_thread_id=target_thread_id,
                call_id=tool_use_id,
                sender_thread_id=thread_id,
                receiver_thread_id=target_thread_id,
                prompt=message,
                message=message,
            )
        ),
    )
    control = get_agent_control(thread_id)
    receiver_nickname = None
    receiver_role = None
    for agent_info in control.list_sub_agents():
        if agent_info.get("thread_id") == target_thread_id:
            receiver_role = agent_info.get("role")
            break
    try:
        await control.send_message_checked(target_thread_id, message)
        ok = True
        result_text = f"Sent message to sub-agent {target_thread_id}."
    except Exception as exc:
        ok = False
        result_text = f"send_message failed: {exc}"
    item = CommandExecutionItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        command=f"send_message {target_thread_id}",
        stdout=result_text,
        exit_code=0 if ok else 1,
        approved=True,
    )
    store.append_turn_item(turn_id, item)
    await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))
    await _emit(
        turn_id,
        SubAgentInteractionEndEvent(
            params=SubAgentLifecycleParams(
                turn_id=turn_id,
                thread_id=thread_id,
                sub_agent_thread_id=target_thread_id,
                call_id=tool_use_id,
                sender_thread_id=thread_id,
                receiver_thread_id=target_thread_id,
                receiver_agent_nickname=receiver_nickname,
                receiver_agent_role=receiver_role,
                prompt=message,
                status="running" if ok else "failed",
                message=result_text,
            )
        ),
    )
    return item, result_text


async def _run_list_dir_tool(
    tool_use_id: str,
    tool_input: dict[str, Any],
    turn_id: str,
    thread_id: str,
) -> tuple[CommandExecutionItem, str]:
    item_id = _new_id()
    pending_item = CommandExecutionItem(
        id=item_id, turn_id=turn_id, thread_id=thread_id, command="list_dir"
    )
    await _emit(turn_id, ItemStartedEvent(params=ItemStartedParams(item=pending_item)))
    path = str(tool_input.get("path", "") or "")
    if not path:
        result_text = "list_dir failed: path is required"
        exit_code = 1
    else:
        try:
            entries: list[dict[str, Any]] = []
            for name in sorted(os.listdir(path)):
                full = os.path.join(path, name)
                entries.append(
                    {
                        "name": name,
                        "is_dir": os.path.isdir(full),
                        "size": os.path.getsize(full) if os.path.isfile(full) else None,
                    }
                )
            result_text = json.dumps({"path": path, "entries": entries}, ensure_ascii=True)
            exit_code = 0
        except Exception as exc:
            result_text = f"list_dir failed: {exc}"
            exit_code = 1
    item = CommandExecutionItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        command=f"list_dir {path}",
        stdout=result_text,
        exit_code=exit_code,
        approved=True,
    )
    store.append_turn_item(turn_id, item)
    await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))
    return item, result_text


async def _run_tool_search_tool(
    tool_use_id: str,
    tool_input: dict[str, Any],
    turn_id: str,
    thread_id: str,
) -> tuple[CommandExecutionItem, str]:
    item_id = _new_id()
    pending_item = CommandExecutionItem(
        id=item_id, turn_id=turn_id, thread_id=thread_id, command="tool_search"
    )
    await _emit(turn_id, ItemStartedEvent(params=ItemStartedParams(item=pending_item)))
    query = str(tool_input.get("query", "") or "").strip().lower()
    matches: list[dict[str, str]] = []
    if query:
        for spec in TOOL_DEFINITIONS:
            name = str(spec.get("name", ""))
            desc = str(spec.get("description", ""))
            if query in name.lower() or query in desc.lower():
                matches.append({"name": name, "description": desc[:200]})
    result_text = json.dumps({"query": query, "matches": matches[:25]}, ensure_ascii=True)
    item = CommandExecutionItem(
        id=item_id, turn_id=turn_id, thread_id=thread_id,
        command=f"tool_search {query}", stdout=result_text, exit_code=0, approved=True
    )
    store.append_turn_item(turn_id, item)
    await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))
    return item, result_text


async def _run_tool_suggest_tool(
    tool_use_id: str,
    tool_input: dict[str, Any],
    turn_id: str,
    thread_id: str,
) -> tuple[CommandExecutionItem, str]:
    adapted = {"query": str(tool_input.get("task", "") or "")}
    item, search_text = await _run_tool_search_tool(tool_use_id, adapted, turn_id, thread_id)
    return item, search_text


async def _run_view_image_tool(
    tool_use_id: str,
    tool_input: dict[str, Any],
    turn_id: str,
    thread_id: str,
) -> tuple[CommandExecutionItem, str]:
    item_id = _new_id()
    pending_item = CommandExecutionItem(
        id=item_id, turn_id=turn_id, thread_id=thread_id, command="view_image"
    )
    await _emit(turn_id, ItemStartedEvent(params=ItemStartedParams(item=pending_item)))
    path = str(tool_input.get("path", "") or "")
    if not path:
        result_text = "view_image failed: path is required"
        exit_code = 1
    else:
        try:
            size = os.path.getsize(path)
            kind = imghdr.what(path) or "unknown"
            result_text = json.dumps(
                {"path": path, "format": kind, "size_bytes": size},
                ensure_ascii=True,
            )
            exit_code = 0
        except Exception as exc:
            result_text = f"view_image failed: {exc}"
            exit_code = 1
    item = CommandExecutionItem(
        id=item_id, turn_id=turn_id, thread_id=thread_id,
        command=f"view_image {path}", stdout=result_text, exit_code=exit_code, approved=True
    )
    store.append_turn_item(turn_id, item)
    await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))
    return item, result_text


async def _run_js_repl_tool(
    tool_use_id: str,
    tool_input: dict[str, Any],
    turn_id: str,
    thread_id: str,
    cwd: str,
) -> tuple[CommandExecutionItem, str]:
    item_id = _new_id()
    pending_item = CommandExecutionItem(
        id=item_id, turn_id=turn_id, thread_id=thread_id, command="js_repl"
    )
    await _emit(turn_id, ItemStartedEvent(params=ItemStartedParams(item=pending_item)))
    code = str(tool_input.get("code", "") or "")
    timeout_ms = int(tool_input.get("timeout_ms", _JS_REPL_DEFAULT_TIMEOUT_MS) or _JS_REPL_DEFAULT_TIMEOUT_MS)
    timeout_ms = max(_JS_REPL_MIN_TIMEOUT_MS, min(_JS_REPL_MAX_TIMEOUT_MS, timeout_ms))
    reset_on_error = bool(tool_input.get("reset_on_error", True))
    if not code.strip():
        result_text = "js_repl failed: code is required"
        exit_code = 1
    else:
        snippets = _js_repl_state.setdefault(thread_id, [])
        composite = "\n".join(snippets + [code])
        temp_path = ""
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".js", delete=False, encoding="utf-8"
            ) as f:
                temp_path = f.name
                f.write(composite)
            rc, stdout, stderr = await execute_shell(
                command=f'node "{temp_path}"',
                cwd=cwd,
                timeout=timeout_ms / 1000.0,
            )
            exit_code = rc
            if rc == 0:
                snippets.append(code)
                result_text = (stdout or "").strip() or "(no output)"
            else:
                if reset_on_error:
                    _js_repl_state.pop(thread_id, None)
                result_text = f"js_repl failed: {(stderr or stdout or '').strip()}"
        except Exception as exc:
            exit_code = 1
            if reset_on_error:
                _js_repl_state.pop(thread_id, None)
            result_text = f"js_repl failed: {exc}"
        finally:
            if temp_path:
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
    item = CommandExecutionItem(
        id=item_id, turn_id=turn_id, thread_id=thread_id,
        command="js_repl", stdout=result_text, exit_code=exit_code, approved=True
    )
    store.append_turn_item(turn_id, item)
    await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))
    return item, result_text


async def _run_js_repl_reset_tool(
    tool_use_id: str,
    tool_input: dict[str, Any],
    turn_id: str,
    thread_id: str,
) -> tuple[CommandExecutionItem, str]:
    item_id = _new_id()
    pending_item = CommandExecutionItem(
        id=item_id, turn_id=turn_id, thread_id=thread_id, command="js_repl_reset"
    )
    await _emit(turn_id, ItemStartedEvent(params=ItemStartedParams(item=pending_item)))
    _js_repl_state.pop(thread_id, None)
    result_text = "js_repl context reset"
    item = CommandExecutionItem(
        id=item_id, turn_id=turn_id, thread_id=thread_id,
        command="js_repl_reset", stdout=result_text, exit_code=0, approved=True
    )
    store.append_turn_item(turn_id, item)
    await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))
    return item, result_text


async def _run_followup_task_tool(
    tool_use_id: str,
    tool_input: dict[str, Any],
    turn_id: str,
    thread_id: str,
) -> tuple[CommandExecutionItem, str]:
    adapted = {
        "thread_id": tool_input.get("thread_id", ""),
        "message": f"[Follow-up task]\n{tool_input.get('task', '')}",
    }
    return await _run_send_message_tool(tool_use_id, adapted, turn_id, thread_id)


async def _run_resume_agent_tool(
    tool_use_id: str,
    tool_input: dict[str, Any],
    turn_id: str,
    thread_id: str,
) -> tuple[CommandExecutionItem, str]:
    from .agent_control import get_agent_control

    item_id = _new_id()
    pending_item = CommandExecutionItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        command="resume_agent",
    )
    await _emit(turn_id, ItemStartedEvent(params=ItemStartedParams(item=pending_item)))

    target_thread_id = str(tool_input.get("thread_id") or tool_input.get("id") or "")
    await _emit(
        turn_id,
        SubAgentResumeBeginEvent(
            params=SubAgentLifecycleParams(
                turn_id=turn_id,
                thread_id=thread_id,
                sub_agent_thread_id=target_thread_id,
                call_id=tool_use_id,
                sender_thread_id=thread_id,
                receiver_thread_id=target_thread_id,
                message="Resuming sub-agent",
            )
        ),
    )
    control = get_agent_control(thread_id)
    receiver_nickname = None
    receiver_role = None
    for agent_info in control.list_sub_agents():
        if agent_info.get("thread_id") == target_thread_id:
            receiver_role = agent_info.get("role")
            break
    try:
        status = await control.resume_sub_agent_checked(target_thread_id)
        ok = True
        result_text = json.dumps(
            {"status": status.value, "thread_id": target_thread_id},
            ensure_ascii=True,
        )
        lifecycle_status = status.value
    except Exception as exc:
        ok = False
        result_text = f"resume_agent failed: {exc}"
        lifecycle_status = "failed"
    item = CommandExecutionItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        command=f"resume_agent {target_thread_id}",
        stdout=result_text,
        exit_code=0 if ok else 1,
        approved=True,
    )
    store.append_turn_item(turn_id, item)
    await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))
    await _emit(
        turn_id,
        SubAgentResumeEndEvent(
            params=SubAgentLifecycleParams(
                turn_id=turn_id,
                thread_id=thread_id,
                sub_agent_thread_id=target_thread_id,
                call_id=tool_use_id,
                sender_thread_id=thread_id,
                receiver_thread_id=target_thread_id,
                receiver_agent_nickname=receiver_nickname,
                receiver_agent_role=receiver_role,
                status=lifecycle_status,
                message=result_text,
            )
        ),
    )
    await _emit(
        turn_id,
        SubAgentStatusEvent(
            params=SubAgentStatusParams(
                turn_id=turn_id,
                thread_id=thread_id,
                sub_agent_thread_id=target_thread_id,
                status=lifecycle_status,
                message=result_text,
            )
        ),
    )
    return item, result_text


async def _run_list_agents_tool(
    tool_use_id: str,
    tool_input: dict[str, Any],
    turn_id: str,
    thread_id: str,
) -> tuple[CommandExecutionItem, str]:
    from .agent_control import get_agent_control
    item_id = _new_id()
    pending_item = CommandExecutionItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        command="list_agents",
    )
    await _emit(turn_id, ItemStartedEvent(params=ItemStartedParams(item=pending_item)))

    control = get_agent_control(thread_id)
    agents = control.list_sub_agents()
    result_text = json.dumps({"agents": agents}, ensure_ascii=True)
    item = CommandExecutionItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        command="list_agents",
        stdout=result_text,
        exit_code=0,
        approved=True,
    )
    store.append_turn_item(turn_id, item)
    await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))
    return item, result_text


async def _run_close_agent_tool(
    tool_use_id: str,
    tool_input: dict[str, Any],
    turn_id: str,
    thread_id: str,
) -> tuple[CommandExecutionItem, str]:
    from .agent_control import get_agent_control
    item_id = _new_id()
    pending_item = CommandExecutionItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        command="close_agent",
    )
    await _emit(turn_id, ItemStartedEvent(params=ItemStartedParams(item=pending_item)))

    target_thread_id = tool_input.get("thread_id", "")
    await _emit(
        turn_id,
        SubAgentCloseBeginEvent(
            params=SubAgentLifecycleParams(
                turn_id=turn_id,
                thread_id=thread_id,
                sub_agent_thread_id=target_thread_id,
                call_id=tool_use_id,
                sender_thread_id=thread_id,
                receiver_thread_id=target_thread_id,
                message="Closing sub-agent",
            )
        ),
    )
    control = get_agent_control(thread_id)
    receiver_nickname = None
    receiver_role = None
    for agent_info in control.list_sub_agents():
        if agent_info.get("thread_id") == target_thread_id:
            receiver_role = agent_info.get("role")
            break
    try:
        await control.close_sub_agent_checked(target_thread_id)
        ok = True
        result_text = f"Closed sub-agent {target_thread_id}."
        lifecycle_status = "closed"
    except Exception as exc:
        ok = False
        result_text = f"close_agent failed: {exc}"
        lifecycle_status = "failed"
    item = CommandExecutionItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        command=f"close_agent {target_thread_id}",
        stdout=result_text,
        exit_code=0 if ok else 1,
        approved=True,
    )
    store.append_turn_item(turn_id, item)
    await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))
    await _emit(
        turn_id,
        SubAgentCloseEndEvent(
            params=SubAgentLifecycleParams(
                turn_id=turn_id,
                thread_id=thread_id,
                sub_agent_thread_id=target_thread_id,
                call_id=tool_use_id,
                sender_thread_id=thread_id,
                receiver_thread_id=target_thread_id,
                receiver_agent_nickname=receiver_nickname,
                receiver_agent_role=receiver_role,
                status=lifecycle_status,
                message=result_text,
            )
        ),
    )
    await _emit(
        turn_id,
        SubAgentStatusEvent(
            params=SubAgentStatusParams(
                turn_id=turn_id,
                thread_id=thread_id,
                sub_agent_thread_id=target_thread_id,
                status=lifecycle_status,
                message=result_text,
            )
        ),
    )
    return item, result_text


async def _run_mcp_resource_tool(
    tool_name: str,
    tool_input: dict[str, Any],
    turn_id: str,
    thread_id: str,
) -> tuple[CommandExecutionItem, str]:
    item_id = _new_id()
    pending_item = CommandExecutionItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        command=tool_name,
    )
    await _emit(turn_id, ItemStartedEvent(params=ItemStartedParams(item=pending_item)))
    if tool_name == "list_mcp_resources":
        result_payload = await mcp_manager.list_resources()
    elif tool_name == "list_mcp_resource_templates":
        result_payload = await mcp_manager.list_resource_templates()
    elif tool_name == "read_mcp_resource":
        server = str(tool_input.get("server", "")).strip()
        uri = str(tool_input.get("uri", "") or tool_input.get("resource_uri", "")).strip()
        if not server or not uri:
            result_payload = {"error": "read_mcp_resource requires non-empty server and uri"}
        else:
            result_payload = await mcp_manager.read_resource(server, uri)
    else:
        result_payload = {"error": f"Unknown MCP resource tool: {tool_name}"}

    result_text = json.dumps(result_payload, ensure_ascii=True)
    item = CommandExecutionItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        command=tool_name,
        stdout=result_text,
        exit_code=0,
        approved=True,
    )
    store.append_turn_item(turn_id, item)
    await _emit(
        turn_id,
        ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)),
    )
    return item, result_text


async def _run_mcp_prompt_tool(
    tool_name: str,
    tool_input: dict[str, Any],
    turn_id: str,
    thread_id: str,
) -> tuple[CommandExecutionItem, str]:
    item_id = _new_id()
    pending_item = CommandExecutionItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        command=tool_name,
    )
    await _emit(turn_id, ItemStartedEvent(params=ItemStartedParams(item=pending_item)))
    if tool_name == "list_mcp_prompts":
        result_payload = await mcp_manager.list_prompts()
    elif tool_name == "get_mcp_prompt":
        server = str(tool_input.get("server", "")).strip()
        name = str(tool_input.get("name", "") or tool_input.get("prompt", "")).strip()
        arguments = tool_input.get("arguments")
        if not server or not name:
            result_payload = {"error": "get_mcp_prompt requires non-empty server and name"}
        elif arguments is not None and not isinstance(arguments, dict):
            result_payload = {"error": "get_mcp_prompt arguments must be an object"}
        else:
            result_payload = await mcp_manager.get_prompt(
                server,
                name,
                arguments=arguments if isinstance(arguments, dict) else None,
            )
    else:
        result_payload = {"error": f"Unknown MCP prompt tool: {tool_name}"}

    result_text = json.dumps(result_payload, ensure_ascii=True)
    item = CommandExecutionItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        command=tool_name,
        stdout=result_text,
        exit_code=0,
        approved=True,
    )
    store.append_turn_item(turn_id, item)
    await _emit(
        turn_id,
        ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)),
    )
    return item, result_text


async def _run_request_user_input_tool(
    tool_use_id: str,
    tool_input: dict[str, Any],
    turn_id: str,
    thread_id: str,
    approval_policy: str,
    default_mode_request_user_input: bool,
) -> tuple[CommandExecutionItem, str]:
    from ..state.thread_store import thread_store
    thread = await thread_store.get(thread_id)
    if thread.parent_thread_id:
        raise RuntimeError("request_user_input can only be used by the root thread")

    is_untrusted = approval_policy == "untrusted"
    if not (default_mode_request_user_input or is_untrusted):
        raise RuntimeError("request_user_input is unavailable in the current mode")

    item_id = _new_id()
    item = CommandExecutionItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        command="request_user_input",
        approved=True,
    )
    await _emit(turn_id, ItemStartedEvent(params=ItemStartedParams(item=item)))

    questions = normalize_request_user_input_questions(tool_input)
    event_questions = [
        RequestUserInputQuestion(
            id=q["id"],
            header=q["header"],
            question=q["question"],
            options=[RequestUserInputOption(label=o["label"], description=o["description"]) for o in q["options"]],
        )
        for q in questions
    ]
    await _emit(
        turn_id,
        RequestUserInputEvent(
            params=RequestUserInputParams(
                turn_id=turn_id,
                item_id=item_id,
                thread_id=thread_id,
                questions=event_questions,
            )
        ),
    )

    key = f"{turn_id}:{item_id}"
    answers = await user_input_service.request_input(
        key=key,
        turn_id=turn_id,
        thread_id=thread_id,
        item_id=item_id,
        questions=questions,
    )
    result_text = json.dumps({"answers": answers}, ensure_ascii=True)
    item = item.model_copy(update={"stdout": result_text, "exit_code": 0})
    store.append_turn_item(turn_id, item)
    await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))
    return item, result_text


async def _run_web_search_tool(
    tool_id: str,
    tool_input: dict[str, Any],
    turn_id: str,
    thread_id: str,
) -> tuple[CommandExecutionItem, str]:
    query = tool_input.get("query", "")
    item_id = _new_id()
    pending_item = CommandExecutionItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        command="web_search",
    )
    await _emit(turn_id, ItemStartedEvent(params=ItemStartedParams(item=pending_item)))

    try:
        import urllib.request
        import urllib.parse
        import json
        
        # Simple DDG lite fallback implementation for now
        url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(query)
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=10) as response:
            html = response.read().decode('utf-8')
            
        # Very basic parsing to extract text snippets from ddg HTML
        snippets = []
        parts = html.split('class="result__snippet')
        for p in parts[1:6]:  # top 5 results
            text_part = p.split('">', 1)[-1].split('</a>', 1)[0].replace('<b>', '').replace('</b>', '').strip()
            if text_part:
                snippets.append(text_part)

        result_payload = {"query": query, "results": snippets}
        result_text = json.dumps(result_payload, ensure_ascii=True)
        ok = True
    except Exception as exc:
        result_text = f"Web search failed: {exc}"
        ok = False

    item = CommandExecutionItem(
        id=item_id,
        turn_id=turn_id,
        thread_id=thread_id,
        command=f"web_search {query}",
        stdout=result_text,
        exit_code=0 if ok else 1,
        approved=True,
    )
    store.append_turn_item(turn_id, item)
    await _emit(turn_id, ItemCompletedEvent(params=ItemCompletedParams(turn_id=turn_id, item=item)))
    return item, result_text


# ---------------------------------------------------------------------------
# Main agent loop
# ---------------------------------------------------------------------------


async def run_agent_turn(
    turn_id: str,
    thread_id: str,
    input_items: list[dict] | str,
    *,
    cwd: str,
    model: str,
    model_provider: str | None = None,
    max_tokens: int,
    personality: str | None,
    base_instructions: str | None,
    developer_instructions: str | None,
    approval_policy: str,
    max_loop_iterations: int,
    effort: str | None = None,
    output_schema: dict[str, Any] | None = None,
    subagent_depth: int = 0,
) -> None:
    """
    Run the full autonomous agent loop for a single turn.

    This function is designed to run as a background asyncio task.
    It reads/writes conversation history from the store and emits SSE
    events for all activity.
    """
    # Codex port: turn_timing.rs — perf_counter timestamps at each phase so
    # latency breakdown is visible in logs without external tracing infra.
    _t_turn_start = time.perf_counter()

    settings = get_settings()
    runtime_cfg = load_config(cwd)
    auto_approve = (approval_policy in ("auto_approve", "never"))
    resolved_model_provider = model_provider or settings.cinder_model_provider
    provider = get_model_provider(resolved_model_provider)

    system_prompt = build_system_prompt(
        personality=personality,
        base_instructions=base_instructions,
        developer_instructions=developer_instructions,
    )
    system_prompt = inject_project_doc(system_prompt, cwd)

    # Retrieve or initialise conversation history using bounded MessageHistory
    raw_conversation: list[ConversationMessage] = store.get_conversation(thread_id)
    history = build_history_from_rollout(raw_conversation) if raw_conversation else MessageHistory()

    # Inject AGENTS.md / CLAUDE.md project instructions on first turn
    # (mirrors Rust: build_initial_context → inject DeveloperInstructions)
    if not raw_conversation and cwd:
        project_msgs = inject_project_instructions([], cwd)
        for pm in project_msgs:
            history.record(pm)
            store.append_message(thread_id, pm)

        # session_start hooks: fired once when a new thread begins
        # (mirrors Rust: run_pending_session_start_hooks from hook_runtime.rs)
        from .hooks import run_session_start_hooks
        session_hook_contexts = await run_session_start_hooks(thread_id, cwd)
        for ctx_text in session_hook_contexts:
            ctx_msg: ConversationMessage = {"role": "developer", "content": ctx_text}
            history.record(ctx_msg)
            store.append_message(thread_id, ctx_msg)

        # Inject git repo context (branch, commit, status) on session start
        # (mirrors Rust: git_info.rs → build_initial_context injection)
        from .git_utils import build_git_context_block
        git_ctx = await build_git_context_block(cwd)
        if git_ctx:
            git_ctx_msg: ConversationMessage = {"role": "developer", "content": git_ctx}
            history.record(git_ctx_msg)
            store.append_message(thread_id, git_ctx_msg)
    turn_record = store.get_turn(turn_id)
    await _emit(turn_id, TurnStartedEvent(params=TurnStartedParams(turn=turn_record)))

    # Take a safety snapshot via ghost commit
    if cwd:
        await create_ghost_commit(cwd, f"cinder snapshot before turn {turn_id}")

    # Add the user message to history
    user_msg = _build_user_message(input_items)
    history.record(user_msg)
    store.append_message(thread_id, user_msg)

    # user_prompt_submit hooks: fired every turn after the user message lands
    # (mirrors Rust: run_user_prompt_submit_hooks from hook_runtime.rs)
    if cwd:
        from .hooks import run_user_prompt_submit_hooks
        user_text_for_hook = _wire_input_to_text(input_items)
        prompt_hook_contexts = await run_user_prompt_submit_hooks(
            thread_id, turn_id, user_text_for_hook, cwd
        )
        for ctx_text in prompt_hook_contexts:
            ctx_msg = {"role": "developer", "content": ctx_text}
            history.record(ctx_msg)
            store.append_message(thread_id, ctx_msg)
            
        # Skill explicit injection: (mirrors Rust: build_skill_injections from injection.rs)
        from .services import services
        skill_injections = services.skills_manager.resolve_explicit_mentions(user_text_for_hook)
        for skill in skill_injections:
            # Format the injection message (mirrors Rust: injection.rs)
            skill_ctx_msg: ConversationMessage = {
                "role": "developer",
                "content": f"=== Injected Skill: {skill.name} ===\n{skill.contents}"
            }
            history.record(skill_ctx_msg)
            store.append_message(thread_id, skill_ctx_msg)

        # Check if injected skills have MCP server dependencies that aren't connected
        # (mirrors Rust: mcp_skill_dependencies.rs / check_skill_mcp_dependencies)
        if skill_injections:
            mcp_warnings = mcp_manager.check_skill_mcp_dependencies(skill_injections)
            if mcp_warnings:
                warn_msg: ConversationMessage = {
                    "role": "developer",
                    "content": "⚠️ MCP Dependency Warnings:\n" + "\n".join(f"- {w}" for w in mcp_warnings),
                }
                history.record(warn_msg)
                store.append_message(thread_id, warn_msg)

    # Accumulated token usage across all loop iterations
    total_usage = TokenUsage()

    # Current agent message item being streamed (if any)
    current_msg_item: AgentMessageItem | None = None
    current_msg_text: str = ""

    # Safety iteration cap
    iteration = 0

    # Intelligence: files the agent has read or confirmed this turn.
    # Used by the blind-write guard to prevent patching unseen files.
    _files_seen_this_turn: set[str] = set()

    # WorldModel context injection: track the last injected summary so we only
    # re-inject when beliefs change materially (avoids noisy repetition).
    _prev_beliefs_ctx: str = ""

    # Output Auditor: accumulate all tool execution records across every
    # iteration so the auditor can cross-reference claims at turn close.
    # _audit_correction_done caps correction passes at 1 to prevent loops.
    _turn_tool_records: list[dict[str, Any]] = []
    _audit_correction_done: bool = False

    # ── Cognitive pipeline initialisation ─────────────────────────────────
    from .metacognition import MetaCognitiveState, PlanStatus as _PlanStatus
    from .bdi.beliefs import WorldModel
    from .bdi.desires import Goal, GoalQueue, SuccessCriteria
    from .bdi.intentions import ActivePlan
    from .reflector import Reflector
    from .tools.tool_factory import load_generated_tools

    load_generated_tools()

    _beliefs = WorldModel()
    _desires = GoalQueue()
    _intentions = ActivePlan()
    _meta = MetaCognitiveState()
    _reflector = Reflector(provider, model)

    # Stage 1: Perceive — classify complexity, update beliefs from input
    _user_text = _wire_input_to_text(input_items)
    _complexity = _classify_complexity(_user_text)
    _beliefs.update_from_user_message(_user_text)
    for _tool_entry in TOOL_DEFINITIONS:
        _beliefs.note_tool_available(str(_tool_entry.get("name", "")))

    # Stage 2: Plan — decompose goal into a DAG (skip for simple tasks)
    try:
        from .planner import Planner, TaskSpec
        from .reasoner import Reasoner, select_reasoning_mode

        _task_spec = TaskSpec(
            goal=_user_text,
            complexity=_complexity,
        )
        if _complexity != "simple":
            _planner = Planner(provider, model)
            _plan = await _planner.decompose(_task_spec)
            _intentions.set_plan(_plan, goal_id=None)

            # Inject the plan into the conversation so the LLM sees it
            _plan_summary = _plan.summary()
            if _plan_summary:
                _plan_ctx: ConversationMessage = {
                    "role": "developer",
                    "content": f"[Cognitive Plan — Stage 2]\n{_plan_summary}",
                }
                history.record(_plan_ctx)
                store.append_message(thread_id, _plan_ctx)
    except Exception as _plan_exc:
        logger.warning("Cognitive planner failed (%s), proceeding without plan", _plan_exc)

    # ── Stage 2.5: Hypothesize — form testable hypotheses before acting ───────
    # For medium/complex tasks: generate hypotheses about root cause / approach
    # so the model designs targeted tests rather than guessing blindly.
    _hypothesis_engine = None
    _active_hypotheses: list[Any] = []
    if _complexity in ("medium", "complex"):
        try:
            from .hypothesis import HypothesisEngine
            _hypothesis_engine = HypothesisEngine(provider, model)
            _active_hypotheses = await _hypothesis_engine.generate(_user_text)
            if _active_hypotheses:
                _hyp_lines = "\n".join(
                    f"H{i+1}: {h.statement}" for i, h in enumerate(_active_hypotheses)
                )
                _hyp_ctx: ConversationMessage = {
                    "role": "developer",
                    "content": (
                        "[Hypothesis Generation — Stage 2.5]\n"
                        "Working hypotheses for this task:\n"
                        f"{_hyp_lines}\n\n"
                        "Design your tool calls to test these hypotheses efficiently. "
                        "Look for evidence that confirms or refutes each one."
                    ),
                }
                history.record(_hyp_ctx)
                store.append_message(thread_id, _hyp_ctx)
                logger.info(
                    "turn=%s generated %d hypotheses", turn_id[:8], len(_active_hypotheses)
                )
        except Exception as _hyp_exc:
            logger.debug("Hypothesis generation failed (%s), proceeding without", _hyp_exc)

    # ── End cognitive init ─────────────────────────────────────────────────

    final_stop_reason: str | None = None
    try:
        output_schema_retry_count = 0
        while iteration < max_loop_iterations:
            iteration += 1

            # Token budget guard: stop before the next inference call if the
            # per-turn token cap has already been exceeded.
            _max_turn_tok = getattr(runtime_cfg, "max_turn_tokens", 0)
            if _max_turn_tok > 0:
                _used_tok = total_usage.input_tokens + total_usage.output_tokens
                if _used_tok >= _max_turn_tok:
                    _budget_ctx: ConversationMessage = {
                        "role": "developer",
                        "content": (
                            f"[Token Budget Exceeded]\n"
                            f"This turn has consumed {_used_tok:,} tokens "
                            f"(budget: {_max_turn_tok:,}). "
                            "Summarise what you have accomplished and stop here."
                        ),
                    }
                    history.record(_budget_ctx)
                    store.append_message(thread_id, _budget_ctx)
                    logger.info(
                        "turn=%s token budget exceeded used=%d budget=%d",
                        turn_id[:8], _used_tok, _max_turn_tok,
                    )
                    break

            # Value-of-Information gate: check whether the agent already has
            # sufficient information and should conclude rather than gather more.
            # Fires only after min_iter iterations so the first action is never blocked.
            if iteration >= 2:
                try:
                    from .voi import assess_sufficiency as _assess_voi
                    _voi = _assess_voi(
                        meta=_meta,
                        hypotheses=_active_hypotheses,
                        beliefs=_beliefs,
                        iteration=iteration,
                    )
                    if _voi.should_conclude:
                        _voi_ctx: ConversationMessage = {
                            "role": "developer",
                            "content": (
                                f"[Value-of-Information Gate  "
                                f"sufficiency={_voi.sufficiency:.2f}]\n"
                                f"Reason: {_voi.reason}\n"
                                f"Signals: "
                                + ", ".join(f"{k}={v:.2f}" for k, v in _voi.signals.items())
                                + "\n\nYou have gathered sufficient information. "
                                "The expected value of additional tool calls is now "
                                "lower than their token cost. Synthesise your findings "
                                "and provide a conclusion rather than calling more tools."
                            ),
                        }
                        history.record(_voi_ctx)
                        store.append_message(thread_id, _voi_ctx)
                        logger.info(
                            "turn=%s iter=%d VoI gate fired sufficiency=%.2f signals=%s",
                            turn_id[:8], iteration, _voi.sufficiency,
                            {k: round(v, 2) for k, v in _voi.signals.items()},
                        )
                except Exception as _voi_exc:
                    logger.debug("VoI gate error: %s", _voi_exc)

            # Reset per-iteration message accumulation
            current_msg_item = None
            current_msg_text = ""

            # --- Stream from the configured model provider ---
            # We use a streaming call so we can forward text deltas in real time.
            # Tool calls arrive as streamed input_json_delta blocks.

            accumulated_blocks: list[dict[str, Any]] = []
            stop_reason: str | None = None
            iteration_usage_seen = False

            # Build tool exposure/handler plan (parity direction: cinder-rs ToolRegistryPlan)
            tool_plan = build_tool_registry_plan(
                has_environment=bool(cwd),
                mcp_tools=mcp_manager.get_mcp_tool_definitions(),
                dynamic_tools=dynamic_tools_manager.get_tool_definitions(cwd),
                collab_tools=runtime_cfg.collab_tools_enabled,
                agent_jobs_tools=runtime_cfg.agent_jobs_tools_enabled,
                mcp_resource_tools=runtime_cfg.mcp_resource_tools_enabled,
                mcp_prompt_tools=runtime_cfg.mcp_prompt_tools_enabled,
            )
            # Soft-prune old tool outputs to stay within token budget
            # (mirrors Rust: ThreadRolloutTruncation before each API call)
            history.prune_if_needed()

            # Reflection-in-action: every 3 iterations when the agent is not
            # on-track, inject a metacognitive nudge before the next inference
            # so the model can reassess before generating its next response.
            if iteration % 3 == 0 and _meta.plan_status in (
                _PlanStatus.stuck, _PlanStatus.replanning, _PlanStatus.diverging
            ):
                _ria_ctx: ConversationMessage = {
                    "role": "developer",
                    "content": (
                        "[Metacognitive Check — Reflection-in-Action]\n"
                        f"Status: {_meta.plan_status.value} | "
                        f"Confidence: {_meta.confidence:.2f} | "
                        f"Failed attempts: {_meta.failure_count()}\n"
                        "Reassess your approach: (1) try a fundamentally different "
                        "strategy, (2) ask the user for clarification, or (3) make "
                        "partial progress on a sub-goal instead of the full objective."
                    ),
                }
                history.record(_ria_ctx)
                store.append_message(thread_id, _ria_ctx)
                logger.info(
                    "turn=%s iter=%d reflection-in-action injected status=%s confidence=%.2f",
                    turn_id[:8], iteration, _meta.plan_status.value, _meta.confidence,
                )

            # Take reference snapshot just before each API call so we can
            # diff what changed next iteration (Codex history.rs).
            history.take_reference_snapshot()

            # Adaptive tool focus: select a complexity-appropriate subset of
            # tool specs so the model sees only relevant definitions each call.
            # Falls back to the full list if the selector raises for any reason.
            _plan_hints_now: list[str] = []
            if _intentions.dag:
                for _rn in _intentions.ready_nodes():
                    _plan_hints_now.extend(_rn.tool_hints)
            try:
                from .tool_selector import select_tools as _select_tools
                current_tools = _select_tools(
                    [entry.spec for entry in tool_plan.specs],
                    complexity=_complexity,
                    plan_hints=_plan_hints_now,
                    tool_reliability=_beliefs.get_tool_reliability_scores(),
                )
            except Exception as _sel_exc:
                logger.debug("Tool selector failed (%s), using full list", _sel_exc)
                current_tools = [entry.spec for entry in tool_plan.specs][:60]

            _t_inference_start = time.perf_counter()
            async with provider.stream_messages(
                model=model,
                system=system_prompt,
                messages=history.messages(),
                tools=current_tools,
                max_tokens=max_tokens,
                effort=effort,
            ) as stream:
                steer_queue = store.get_steer_queue(turn_id)
                
                # Process streamed events
                async for event in stream:
                    if steer_queue is not None:
                        try:
                            steer_msg = steer_queue.get_nowait()
                            stop_reason = "steer"
                            # We break early, add the steer message, and next iteration handle it
                            break
                        except asyncio.QueueEmpty:
                            pass
                    
                    etype = event.type  # type: ignore[attr-defined]

                    # ---- Content block start ----
                    if etype == "content_block_start":
                        block = event.content_block  # type: ignore[attr-defined]

                        if block.type == "text":
                            current_msg_item = AgentMessageItem(
                                id=_new_id(),
                                turn_id=turn_id,
                                thread_id=thread_id,
                                text="",
                                phase=MessagePhase.final_answer,
                            )
                            current_msg_text = ""
                            await _emit(
                                turn_id,
                                ItemStartedEvent(params=ItemStartedParams(item=current_msg_item)),
                            )
                            accumulated_blocks.append(
                                {"type": "text", "text": "", "_item_id": current_msg_item.id}
                            )

                        elif block.type == "tool_use":
                            accumulated_blocks.append(
                                {
                                    "type": "tool_use",
                                    "id": block.id,
                                    "name": block.name,
                                    "input": {},
                                    "_input_json": "",
                                }
                            )

                        elif block.type == "thinking":
                            # Extended thinking block
                            thinking_item = ReasoningItem(
                                id=_new_id(),
                                turn_id=turn_id,
                                thread_id=thread_id,
                                text="",
                            )
                            await _emit(
                                turn_id,
                                ItemStartedEvent(params=ItemStartedParams(item=thinking_item)),
                            )
                            accumulated_blocks.append(
                                {"type": "thinking", "thinking": "", "_item_id": thinking_item.id}
                            )

                    # ---- Content block delta ----
                    elif etype == "content_block_delta":
                        delta = event.delta  # type: ignore[attr-defined]
                        if not accumulated_blocks:
                            continue
                        blk = accumulated_blocks[-1]

                        if delta.type == "text_delta":
                            blk["text"] += delta.text
                            current_msg_text += delta.text

                            if current_msg_item:
                                await _emit(
                                    turn_id,
                                    AgentMessageDeltaEvent(
                                        params=AgentMessageDeltaParams(
                                            turn_id=turn_id,
                                            item_id=current_msg_item.id,
                                            thread_id=thread_id,
                                            delta=delta.text,
                                        )
                                    ),
                                )

                        elif delta.type == "input_json_delta":
                            blk["_input_json"] = blk.get("_input_json", "") + delta.partial_json

                        elif delta.type == "thinking_delta":
                            blk["thinking"] += delta.thinking
                            thinking_item_id = blk.get("_item_id", _new_id())
                            await _emit(
                                turn_id,
                                ReasoningTextDeltaEvent(
                                    params=ReasoningTextDeltaParams(
                                        turn_id=turn_id,
                                        item_id=thinking_item_id,
                                        thread_id=thread_id,
                                        delta=delta.thinking,
                                    )
                                ),
                            )

                    # ---- Content block stop ----
                    elif etype == "content_block_stop":
                        if not accumulated_blocks:
                            continue
                        blk = accumulated_blocks[-1]

                        if blk["type"] == "text" and current_msg_item:
                            # Finalise agent message item
                            final_item = current_msg_item.model_copy(
                                update={"text": current_msg_text}
                            )
                            store.append_turn_item(turn_id, final_item)
                            await _emit(
                                turn_id,
                                ItemCompletedEvent(
                                    params=ItemCompletedParams(turn_id=turn_id, item=final_item)
                                ),
                            )
                            current_msg_item = None
                            current_msg_text = ""

                        elif blk["type"] == "tool_use":
                            # Parse the accumulated JSON input; warn on malformed delta
                            raw_json = blk.get("_input_json", "")
                            try:
                                blk["input"] = json.loads(raw_json) if raw_json else {}
                            except json.JSONDecodeError as _je:
                                blk["input"] = {}
                                logger.warning(
                                    "turn=%s tool=%s malformed input_json (%s); "
                                    "falling back to empty input. raw=%.200r",
                                    turn_id[:8], blk.get("name", "?"), _je, raw_json,
                                )
                        elif blk["type"] == "thinking":
                            final_item = ReasoningItem(
                                id=blk.get("_item_id", _new_id()),
                                turn_id=turn_id,
                                thread_id=thread_id,
                                text=blk.get("thinking", ""),
                            )
                            store.append_turn_item(turn_id, final_item)
                            await _emit(
                                turn_id,
                                ItemCompletedEvent(
                                    params=ItemCompletedParams(turn_id=turn_id, item=final_item)
                                ),
                            )

                    # ---- Message delta (stop reason + usage) ----
                    elif etype == "message_delta":
                        delta = event.delta  # type: ignore[attr-defined]
                        usage = getattr(event, "usage", None)
                        stop_reason = getattr(delta, "stop_reason", None)
                        if stop_reason:
                            final_stop_reason = stop_reason

                        if usage:
                            iteration_usage_seen = True
                            total_usage = TokenUsage(
                                input_tokens=total_usage.input_tokens + getattr(usage, "input_tokens", 0),
                                output_tokens=total_usage.output_tokens + getattr(usage, "output_tokens", 0),
                                cache_read_input_tokens=total_usage.cache_read_input_tokens + getattr(usage, "cache_read_input_tokens", 0),
                                cache_creation_input_tokens=total_usage.cache_creation_input_tokens + getattr(usage, "cache_creation_input_tokens", 0),
                            )
                            await _emit(
                                turn_id,
                                TokenUsageUpdatedEvent(
                                    params=TokenUsageUpdatedParams(
                                        turn_id=turn_id, token_usage=total_usage
                                    )
                                ),
                            )

                # Let adapters finish provider-specific stream bookkeeping and use
                # final payload as metadata fallback when stream deltas are sparse.
                final_message = await stream.get_final_message()
                if stop_reason is None:
                    final_sr = _extract_final_stop_reason(final_message)
                    if final_sr:
                        stop_reason = final_sr
                        final_stop_reason = final_sr
                if not iteration_usage_seen:
                    final_usage = _extract_final_usage(final_message)
                    if final_usage is not None:
                        total_usage = TokenUsage(
                            input_tokens=total_usage.input_tokens + final_usage.input_tokens,
                            output_tokens=total_usage.output_tokens + final_usage.output_tokens,
                            cache_read_input_tokens=(
                                total_usage.cache_read_input_tokens + final_usage.cache_read_input_tokens
                            ),
                            cache_creation_input_tokens=(
                                total_usage.cache_creation_input_tokens + final_usage.cache_creation_input_tokens
                            ),
                        )
                        await _emit(
                            turn_id,
                            TokenUsageUpdatedEvent(
                                params=TokenUsageUpdatedParams(
                                    turn_id=turn_id, token_usage=total_usage
                                )
                            ),
                        )

            # Log inference latency for this loop iteration (Codex turn_timing.rs)
            _t_inference_end = time.perf_counter()
            logger.info(
                "turn=%s iter=%d inference_ms=%.0f history_version=%d",
                turn_id[:8],
                iteration,
                (_t_inference_end - _t_inference_start) * 1000,
                history.version,
            )

            # Build the assistant message for conversation history
            assistant_content: list[dict[str, Any]] = []
            for blk in accumulated_blocks:
                if blk["type"] == "text":
                    assistant_content.append({"type": "text", "text": blk.get("text", "")})
                elif blk["type"] == "tool_use":
                    assistant_content.append(
                        {
                            "type": "tool_use",
                            "id": blk["id"],
                            "name": blk["name"],
                            "input": blk.get("input", {}),
                        }
                    )
                elif blk["type"] == "thinking":
                    assistant_content.append({"type": "thinking", "thinking": blk.get("thinking", "")})

            assistant_msg = {"role": "assistant", "content": assistant_content}
            store.append_message(thread_id, assistant_msg)
            history.record(assistant_msg)

            # --- Determine if done ---
            if stop_reason == "steer":
                final_stop_reason = "steer"
                steer_msg_dict = {"role": "user", "content": f"[System: User provided mid-turn steering input]\n{steer_msg}"}
                store.append_message(thread_id, steer_msg_dict)
                history.record(steer_msg_dict)
                continue

            if stop_reason == "end_turn" or stop_reason is None:
                if output_schema:
                    assistant_text = _assistant_content_to_text(assistant_content)
                    ok, err = _validate_output_schema(assistant_text, output_schema)
                    if not ok and output_schema_retry_count < 2:
                        output_schema_retry_count += 1
                        retry_msg = {
                            "role": "user",
                            "content": (
                                "Your previous final answer did not satisfy output_schema. "
                                f"{err} Return ONLY JSON matching the required schema."
                            ),
                        }
                        store.append_message(thread_id, retry_msg)
                        history.record(retry_msg)
                        continue

                # Output Auditor: cross-reference completion claims in the
                # final message against the turn's actual tool execution record.
                # At most one correction pass — _audit_correction_done prevents
                # a false positive from causing an infinite correction loop.
                if not _audit_correction_done:
                    try:
                        from .output_auditor import audit_completion as _audit_fn
                        _audit_text = _assistant_content_to_text(assistant_content)
                        _audit_warn = _audit_fn(_audit_text, _turn_tool_records)
                        if _audit_warn:
                            _audit_correction_done = True
                            _audit_ctx: ConversationMessage = {
                                "role": "developer",
                                "content": (
                                    f"[Output Audit — Unverified Claim]\n"
                                    f"Your response states: \"{_audit_warn.matched_phrase}\"\n"
                                    f"No {_audit_warn.expected_evidence} was found in "
                                    "this turn's tool record.\n"
                                    "Verify your claim against the actual tool results above, "
                                    "or correct your response to reflect what was actually done."
                                ),
                            }
                            history.record(_audit_ctx)
                            store.append_message(thread_id, _audit_ctx)
                            logger.info(
                                "turn=%s output auditor fired claim_type=%s phrase=%.60r",
                                turn_id[:8],
                                _audit_warn.claim_type,
                                _audit_warn.matched_phrase,
                            )
                            continue  # one correction pass
                    except Exception as _audit_exc:
                        logger.debug("Output auditor skipped: %s", _audit_exc)

                break

            if stop_reason == "max_tokens":
                continue_msg = {"role": "user", "content": "Continue."}
                store.append_message(thread_id, continue_msg)
                history.record(continue_msg)
                continue

            if stop_reason != "tool_use":
                # Unexpected stop reason; exit loop
                break

            # --- Process tool calls ---
            tool_result_content: list[dict[str, Any]] = []

            async def _exec_shell(tool_id: str, tool_input: dict[str, Any]) -> str:
                _, text = await _run_shell_tool(
                    tool_id, tool_input, turn_id, thread_id, cwd, approval_policy
                )
                return text

            async def _exec_apply_patch(tool_id: str, tool_input: dict[str, Any]) -> str:
                _, text = await _run_apply_patch_tool(
                    tool_id, tool_input, turn_id, thread_id, cwd, auto_approve
                )
                return text

            async def _exec_plan(tool_id: str, tool_input: dict[str, Any]) -> str:
                _, text = await _run_update_plan_tool(tool_id, tool_input, turn_id, thread_id)
                return text

            async def _exec_spawn_agent(tool_id: str, tool_input: dict[str, Any]) -> str:
                # Depth/fan-out guard adapted from OpenClaw's subagent policy checks.
                # Fast in-process check before the expensive DB depth walk in spawn().
                _cfg = get_settings()
                _max_depth = _cfg.cinder_max_subagent_depth
                _max_children = _cfg.cinder_max_subagent_children
                if subagent_depth >= _max_depth:
                    return (
                        f"spawn_agent rejected: subagent depth limit ({_max_depth}) reached. "
                        "Return your result directly instead of spawning further agents."
                    )
                from .agent_control import get_agent_control as _get_ctrl
                _ctrl = _get_ctrl(thread_id)
                _active = sum(
                    1 for _a in _ctrl.list_sub_agents()
                    if _a.get("status") in ("pending", "running")
                )
                if _active >= _max_children:
                    return (
                        f"spawn_agent rejected: max concurrent subagents ({_max_children}) reached. "
                        "Wait for an existing subagent to finish before spawning another."
                    )
                _, text = await _run_spawn_agent_tool(
                    tool_id, tool_input, turn_id, thread_id,
                    subagent_depth=subagent_depth + 1,
                )
                return text

            async def _exec_wait_agent(tool_id: str, tool_input: dict[str, Any]) -> str:
                _, text = await _run_wait_for_agent_tool(tool_id, tool_input, turn_id, thread_id)
                return text

            async def _exec_send_message(tool_id: str, tool_input: dict[str, Any]) -> str:
                _, text = await _run_send_message_tool(tool_id, tool_input, turn_id, thread_id)
                return text

            async def _exec_followup_task(tool_id: str, tool_input: dict[str, Any]) -> str:
                _, text = await _run_followup_task_tool(tool_id, tool_input, turn_id, thread_id)
                return text

            async def _exec_resume_agent(tool_id: str, tool_input: dict[str, Any]) -> str:
                _, text = await _run_resume_agent_tool(tool_id, tool_input, turn_id, thread_id)
                return text

            async def _exec_list_agents(tool_id: str, tool_input: dict[str, Any]) -> str:
                _, text = await _run_list_agents_tool(tool_id, tool_input, turn_id, thread_id)
                return text

            async def _exec_close_agent(tool_id: str, tool_input: dict[str, Any]) -> str:
                _, text = await _run_close_agent_tool(tool_id, tool_input, turn_id, thread_id)
                return text

            async def _exec_list_dir(tool_id: str, tool_input: dict[str, Any]) -> str:
                _, text = await _run_list_dir_tool(tool_id, tool_input, turn_id, thread_id)
                return text

            async def _exec_tool_search(tool_id: str, tool_input: dict[str, Any]) -> str:
                _, text = await _run_tool_search_tool(tool_id, tool_input, turn_id, thread_id)
                return text

            async def _exec_tool_suggest(tool_id: str, tool_input: dict[str, Any]) -> str:
                _, text = await _run_tool_suggest_tool(tool_id, tool_input, turn_id, thread_id)
                return text

            async def _exec_view_image(tool_id: str, tool_input: dict[str, Any]) -> str:
                _, text = await _run_view_image_tool(tool_id, tool_input, turn_id, thread_id)
                return text

            async def _exec_js_repl(tool_id: str, tool_input: dict[str, Any]) -> str:
                _, text = await _run_js_repl_tool(tool_id, tool_input, turn_id, thread_id, cwd)
                return text

            async def _exec_js_repl_reset(tool_id: str, tool_input: dict[str, Any]) -> str:
                _, text = await _run_js_repl_reset_tool(tool_id, tool_input, turn_id, thread_id)
                return text

            async def _exec_request_user_input(tool_id: str, tool_input: dict[str, Any]) -> str:
                _, text = await _run_request_user_input_tool(
                    tool_id,
                    tool_input,
                    turn_id,
                    thread_id,
                    approval_policy,
                    runtime_cfg.default_mode_request_user_input,
                )
                return text

            async def _exec_agent_jobs(_: str, tool_input: dict[str, Any]) -> str:
                if "csv_path" in tool_input:
                    return (
                        f"Spawned batch jobs on CSV {tool_input.get('csv_path')}. "
                        "Batch results will be returned once all items complete."
                    )
                return f"Logged agent job result for {tool_input.get('item_id')}."

            async def _exec_mcp(_: str, tool_input: dict[str, Any], *, name: str) -> str:
                return await mcp_manager.execute_tool(name, tool_input)

            async def _exec_mcp_resource(_: str, tool_input: dict[str, Any], *, name: str) -> str:
                _, text = await _run_mcp_resource_tool(name, tool_input, turn_id, thread_id)
                return text

            async def _exec_mcp_prompt(_: str, tool_input: dict[str, Any], *, name: str) -> str:
                _, text = await _run_mcp_prompt_tool(name, tool_input, turn_id, thread_id)
                return text

            async def _exec_unknown(_: str, __: dict[str, Any], *, name: str) -> str:
                return f"Unknown tool: {name}"

            async def _exec_dynamic(_: str, tool_input: dict[str, Any], *, name: str) -> str:
                return await dynamic_tools_manager.execute_tool(name, tool_input, cwd)

            # Read-only handler kinds: safe to run concurrently within a batch.
            # Mutating kinds (shell, patch, spawn, JS REPL, etc.) always run serially.
            _PARALLEL_SAFE_KINDS: frozenset[ToolHandlerKind] = frozenset({
                ToolHandlerKind.LIST_DIR,
                ToolHandlerKind.TOOL_SEARCH,
                ToolHandlerKind.TOOL_SUGGEST,
                ToolHandlerKind.WEB_SEARCH,
                ToolHandlerKind.VIEW_IMAGE,
                ToolHandlerKind.MCP_RESOURCE,
                ToolHandlerKind.MCP_PROMPT,
            })

            async def _run_one_tool(blk: dict) -> tuple[str, str, dict, Exception | None]:
                """Execute a single tool block; returns (tool_id, result_text, tool_input, exc|None).

                Builds per-call adapters for closures that capture the tool name so
                asyncio.gather() coroutines each bind the correct name at creation time.
                """
                _bname: str = blk["name"]
                _bid: str = blk["id"]
                _binput: dict[str, Any] = blk.get("input", {})

                async def _mcp_adp(tid: str, ti: dict) -> str:
                    return await _exec_mcp(tid, ti, name=_bname)

                async def _unknown_adp(tid: str, ti: dict) -> str:
                    return await _exec_unknown(tid, ti, name=_bname)

                async def _mcp_res_adp(tid: str, ti: dict) -> str:
                    return await _exec_mcp_resource(tid, ti, name=_bname)

                async def _mcp_prm_adp(tid: str, ti: dict) -> str:
                    return await _exec_mcp_prompt(tid, ti, name=_bname)

                async def _dyn_adp(tid: str, ti: dict) -> str:
                    return await _exec_dynamic(tid, ti, name=_bname)

                async def _web_adp(tid: str, ti: dict) -> str:
                    _, text = await _run_web_search_tool(tid, ti, turn_id, thread_id)
                    return text

                _execs: dict[ToolHandlerKind, Any] = {
                    ToolHandlerKind.SHELL: _exec_shell,
                    ToolHandlerKind.APPLY_PATCH: _exec_apply_patch,
                    ToolHandlerKind.PLAN: _exec_plan,
                    ToolHandlerKind.SPAWN_AGENT: _exec_spawn_agent,
                    ToolHandlerKind.WAIT_AGENT: _exec_wait_agent,
                    ToolHandlerKind.SEND_MESSAGE: _exec_send_message,
                    ToolHandlerKind.RESUME_AGENT: _exec_resume_agent,
                    ToolHandlerKind.FOLLOWUP_TASK: _exec_followup_task,
                    ToolHandlerKind.LIST_AGENTS: _exec_list_agents,
                    ToolHandlerKind.CLOSE_AGENT: _exec_close_agent,
                    ToolHandlerKind.LIST_DIR: _exec_list_dir,
                    ToolHandlerKind.TOOL_SEARCH: _exec_tool_search,
                    ToolHandlerKind.TOOL_SUGGEST: _exec_tool_suggest,
                    ToolHandlerKind.VIEW_IMAGE: _exec_view_image,
                    ToolHandlerKind.JS_REPL: _exec_js_repl,
                    ToolHandlerKind.JS_REPL_RESET: _exec_js_repl_reset,
                    ToolHandlerKind.REQUEST_USER_INPUT: _exec_request_user_input,
                    ToolHandlerKind.AGENT_JOBS: _exec_agent_jobs,
                    ToolHandlerKind.MCP: _mcp_adp,
                    ToolHandlerKind.MCP_RESOURCE: _mcp_res_adp,
                    ToolHandlerKind.MCP_PROMPT: _mcp_prm_adp,
                    ToolHandlerKind.WEB_SEARCH: _web_adp,
                    ToolHandlerKind.DYNAMIC: _dyn_adp,
                    ToolHandlerKind.UNKNOWN: _unknown_adp,
                }
                try:
                    _res = await dispatch_tool_call(
                        plan=tool_plan,
                        tool_name=_bname,
                        tool_id=_bid,
                        tool_input=_binput,
                        executors=_execs,
                    )
                    return _bid, _res, _binput, None
                except Exception as _exc:
                    return _bid, f"Tool execution error ({_bname}): {_exc}", _binput, _exc

            # Partition tool blocks into ordered serial/parallel dispatch groups.
            # Consecutive parallel-safe tools become one asyncio.gather() batch;
            # mutating tools execute alone in insertion order.
            tool_use_blocks = [b for b in accumulated_blocks if b["type"] == "tool_use"]
            _dispatch_groups: list[tuple[bool, list[dict]]] = []
            _di = 0
            while _di < len(tool_use_blocks):
                _blk = tool_use_blocks[_di]
                _kind = resolve_handler_kind(tool_plan, _blk["name"])
                if _kind in _PARALLEL_SAFE_KINDS:
                    _batch: list[dict] = []
                    while _di < len(tool_use_blocks) and resolve_handler_kind(
                        tool_plan, tool_use_blocks[_di]["name"]
                    ) in _PARALLEL_SAFE_KINDS:
                        _batch.append(tool_use_blocks[_di])
                        _di += 1
                    _dispatch_groups.append((True, _batch))
                else:
                    _dispatch_groups.append((False, [_blk]))
                    _di += 1

            # Map tool_id → tool_name for post-processing
            _id_to_name: dict[str, str] = {b["id"]: b["name"] for b in tool_use_blocks}

            for _is_parallel, _group in _dispatch_groups:

                # ── Pre-dispatch intelligence checks ──────────────────────────
                for _pre_blk in _group:
                    _pre_name = _pre_blk["name"]
                    _pre_input = _pre_blk.get("input", {})

                    # Blind-write guard: warn if apply_patch targets files that
                    # haven't been read this turn (mirrors "read before edit" discipline).
                    if resolve_handler_kind(tool_plan, _pre_name) == ToolHandlerKind.APPLY_PATCH:
                        _patch_text = _pre_input.get("patch", "")
                        _blind_targets = [
                            p for p in _extract_patch_paths(_patch_text)
                            if p.endswith(".py") or p.endswith(".ts") or p.endswith(".js")
                            if not any(p in seen for seen in _files_seen_this_turn)
                        ]
                        if _blind_targets:
                            _blind_msg: ConversationMessage = {
                                "role": "developer",
                                "content": (
                                    "[Read-Before-Write Warning]\n"
                                    f"The following file(s) have not been read this turn: "
                                    f"{', '.join(_blind_targets)}\n"
                                    "Patching without reading the current content risks "
                                    "applying a stale diff. Proceed only if you are certain "
                                    "the patch context still matches the current file state."
                                ),
                            }
                            history.record(_blind_msg)
                            store.append_message(thread_id, _blind_msg)
                            logger.info(
                                "turn=%s blind-write guard triggered for %s",
                                turn_id[:8], _blind_targets,
                            )

                    # Pre-HIGH-risk shell reasoning check: if the command is high-risk
                    # and the most recent assistant turn had no explanatory text (only
                    # tool calls), nudge the model to reason explicitly before acting.
                    if resolve_handler_kind(tool_plan, _pre_name) == ToolHandlerKind.SHELL:
                        _shell_cmd = _pre_input.get("command", "")
                        from .exec_policy import assess_risk, RiskLevel as _RL
                        if assess_risk(_shell_cmd) in (_RL.HIGH, _RL.CRITICAL):
                            # Check if the last assistant message has any text content
                            _last_text = ""
                            for _hm in reversed(history.messages()):
                                if _hm.get("role") == "assistant":
                                    _c = _hm.get("content", [])
                                    if isinstance(_c, list):
                                        _last_text = " ".join(
                                            b.get("text", "") for b in _c if b.get("type") == "text"
                                        ).strip()
                                    else:
                                        _last_text = str(_c).strip()
                                    break
                            if not _last_text:
                                _hrisk_msg: ConversationMessage = {
                                    "role": "developer",
                                    "content": (
                                        f"[High-Risk Command Detected]\n"
                                        f"Command: `{_shell_cmd[:200]}`\n"
                                        "This is a high-risk operation. Before proceeding, confirm: "
                                        "(1) what you expect to happen, (2) whether this is reversible, "
                                        "(3) whether you have read all affected files."
                                    ),
                                }
                                history.record(_hrisk_msg)
                                store.append_message(thread_id, _hrisk_msg)

                # ── Execute the group ─────────────────────────────────────────
                if _is_parallel and len(_group) > 1:
                    _raw = await asyncio.gather(*(_run_one_tool(b) for b in _group))
                else:
                    _raw = [await _run_one_tool(_group[0])]

                # ── Post-execution intelligence ───────────────────────────────
                for _tool_id, result_text, _tool_input, _exc in _raw:
                    tool_name = _id_to_name.get(_tool_id, "unknown")

                    if _exc is not None:
                        _meta.record_failure(tool_name, str(_exc), _tool_input)
                        _beliefs.update_from_tool_result(tool_name, str(_exc), success=False)

                        # Structured failure triage: immediate per-failure diagnosis
                        # injected as developer message so the model gets actionable
                        # context on the very next iteration (not just at stuck threshold).
                        _suggestion = _triage_failure(tool_name, result_text)
                        _triage_msg: ConversationMessage = {
                            "role": "developer",
                            "content": (
                                f"[Tool Failure Analysis]\n"
                                f"Tool: {tool_name}\n"
                                f"Error: {result_text[:300]}\n"
                                f"Suggested fix: {_suggestion}"
                            ),
                        }
                        history.record(_triage_msg)
                        store.append_message(thread_id, _triage_msg)

                    else:
                        _beliefs.update_from_tool_result(tool_name, result_text, success=True)
                        if _intentions.dag:
                            ready = _intentions.ready_nodes()
                            for _node in ready:
                                if tool_name in _node.tool_hints or _node.status.value == "running":
                                    _node.mark_done(result_text[:200])

                        # Tool output validation: heuristic checks on "successful"
                        # results — catches silent errors, empty outputs, leaked JSON.
                        _kind_now = resolve_handler_kind(tool_plan, tool_name)
                        try:
                            from .tool_validation import validate_tool_output as _vto
                            _vwarns = _vto(tool_name, _kind_now, result_text, _tool_input, None)
                            for _vw in _vwarns:
                                _vwarn_msg: ConversationMessage = {
                                    "role": "developer",
                                    "content": f"[Output Validation Warning]\n{_vw}",
                                }
                                history.record(_vwarn_msg)
                                store.append_message(thread_id, _vwarn_msg)
                                logger.warning(
                                    "turn=%s tool=%s validation=%s", turn_id[:8], tool_name, _vw.code
                                )
                        except Exception as _vexc:
                            logger.debug("Tool output validation error: %s", _vexc)

                        # Update file-seen tracker from shell results (_kind_now already set above)
                        if _kind_now == ToolHandlerKind.SHELL:
                            _cmd_now = _tool_input.get("command", "")
                            _files_seen_this_turn.update(
                                _extract_shell_file_refs(_cmd_now, result_text)
                            )
                        elif _kind_now == ToolHandlerKind.LIST_DIR:
                            # list_dir result text contains file paths — harvest them
                            _files_seen_this_turn.update(
                                m.group(1) for m in _FILE_PATH_RE.finditer(result_text[:3000])
                                if "." in m.group(1)
                            )

                        # Hypothesis evaluation: update active hypotheses against
                        # this tool result (hypothesis-driven execution, Gap #1).
                        if _hypothesis_engine and _active_hypotheses:
                            from .hypothesis import HypothesisStatus as _HS
                            for _hyp in _active_hypotheses:
                                if _hyp.status != _HS.pending:
                                    continue
                                _new_status = _hypothesis_engine.evaluate_against(
                                    _hyp, result_text
                                )
                                if _new_status == _HS.confirmed:
                                    _hyp_ev_ctx: ConversationMessage = {
                                        "role": "developer",
                                        "content": (
                                            f"[Hypothesis Confirmed  conf={_hyp.confidence:.2f}]\n"
                                            f"{_hyp.statement}\n"
                                            "This hypothesis is supported by the evidence above. "
                                            "Proceed with this understanding."
                                        ),
                                    }
                                    history.record(_hyp_ev_ctx)
                                    store.append_message(thread_id, _hyp_ev_ctx)
                                    logger.info(
                                        "turn=%s hypothesis confirmed: %.60s",
                                        turn_id[:8], _hyp.statement,
                                    )
                                elif _new_status == _HS.refuted:
                                    _hyp_ev_ctx2: ConversationMessage = {
                                        "role": "developer",
                                        "content": (
                                            f"[Hypothesis Refuted  conf={_hyp.confidence:.2f}]\n"
                                            f"{_hyp.statement}\n"
                                            "The evidence above contradicts this hypothesis. "
                                            "Update your approach accordingly."
                                        ),
                                    }
                                    history.record(_hyp_ev_ctx2)
                                    store.append_message(thread_id, _hyp_ev_ctx2)
                                    logger.info(
                                        "turn=%s hypothesis refuted: %.60s",
                                        turn_id[:8], _hyp.statement,
                                    )

                        # Post-patch syntax verification: auto-check Python files
                        # immediately after apply_patch succeeds — mirrors "verify writes".
                        if _kind_now == ToolHandlerKind.APPLY_PATCH:
                            _patch_now = _tool_input.get("patch", "")
                            for _patched_path in _extract_patch_paths(_patch_now):
                                _files_seen_this_turn.add(_patched_path)
                                if _patched_path.endswith(".py"):
                                    _syn_err = _verify_python_syntax(_patched_path, cwd or ".")
                                    if _syn_err:
                                        _verify_msg: ConversationMessage = {
                                            "role": "developer",
                                            "content": (
                                                f"[Auto-Verification: SYNTAX ERROR]\n"
                                                f"File: {_patched_path}\n"
                                                f"Error: {_syn_err}\n"
                                                "Fix the syntax error before continuing."
                                            ),
                                        }
                                        history.record(_verify_msg)
                                        store.append_message(thread_id, _verify_msg)
                                        logger.warning(
                                            "turn=%s syntax error in patched file %s: %s",
                                            turn_id[:8], _patched_path, _syn_err,
                                        )
                                    else:
                                        logger.debug(
                                            "turn=%s syntax OK: %s", turn_id[:8], _patched_path
                                        )

                    # Reflexion: failure threshold crossed → generate critique and inject
                    if _meta.plan_status.value == "stuck":
                        try:
                            _critique = await _reflector.critique([
                                f"Tool '{tool_name}' failed: {result_text[:300]}"
                            ])
                            if _critique:
                                _crit_ctx: ConversationMessage = {
                                    "role": "developer",
                                    "content": f"[Reflexion Critique — Stage 4]\n{_critique}",
                                }
                                history.record(_crit_ctx)
                                store.append_message(thread_id, _crit_ctx)
                                _meta.mark_replanning()
                        except Exception as _crit_exc:
                            logger.debug("Reflexion critique generation failed: %s", _crit_exc)

                    tool_result_content.append({
                        "type": "tool_result",
                        "tool_use_id": _tool_id,
                        "content": result_text[:50_000],
                    })

                    # Accumulate execution record for the Output Auditor.
                    _turn_tool_records.append({
                        "tool_name": tool_name,
                        "tool_input": _tool_input,
                        "result_text": result_text[:500],
                        "success": _exc is None,
                    })

            # Add tool results to conversation history and continue
            if tool_result_content:
                tool_result_msg = {"role": "user", "content": tool_result_content}
                store.append_message(thread_id, tool_result_msg)
                history.record(tool_result_msg)

                # WorldModel context injection (#6 tool bandit + beliefs surfacing):
                # Inject the updated knowledge state when beliefs change materially so
                # the model can use tool reliability and uncertainty info on the next call.
                # Only fires when there is actionable content (not the empty default) and
                # only when the summary changed — no noisy repetition of stable knowledge.
                _new_beliefs_ctx = _beliefs.context_summary()
                if (
                    _new_beliefs_ctx != "No structured beliefs yet."
                    and _new_beliefs_ctx != _prev_beliefs_ctx
                ):
                    _prev_beliefs_ctx = _new_beliefs_ctx
                    _bctx_msg: ConversationMessage = {
                        "role": "developer",
                        "content": f"[Agent Knowledge State]\n{_new_beliefs_ctx}",
                    }
                    history.record(_bctx_msg)
                    store.append_message(thread_id, _bctx_msg)

        # ── Stage 4: Reflect — self-evaluate outputs against plan criteria ──
        try:
            _eval_criteria = _task_spec.success_criteria if "_task_spec" in dir() else []
            _outputs = _intentions.outputs() if _intentions.dag else []
            _eval_result = await _reflector.evaluate(
                outputs=_outputs,
                success_criteria=_eval_criteria,
                goal=_user_text if "_user_text" in dir() else "",
            )
            _meta.update_confidence(_eval_result.score)
            if not _eval_result.succeeded and _eval_result.failed:
                logger.info(
                    "Stage 4 Reflect: confidence=%.2f failures=%s",
                    _eval_result.score,
                    _eval_result.failed,
                )
        except Exception as _eval_exc:
            logger.debug("Stage 4 Reflect failed: %s", _eval_exc)

        # ── Stage 5: Learn — store Reflexion critiques in memory ─────────
        try:
            if _reflector.critique_buffer:
                _learnings = "\n".join(
                    f"[{i+1}] {c}" for i, c in enumerate(_reflector.critique_buffer)
                )
                _learn_ctx: ConversationMessage = {
                    "role": "developer",
                    "content": f"[Session Learnings — Stage 5]\n{_learnings}",
                }
                store.append_message(thread_id, _learn_ctx)
        except Exception as _learn_exc:
            logger.debug("Stage 5 Learn failed: %s", _learn_exc)

        # ------------------------------------------------------------------ #
        # Turn complete
        # ------------------------------------------------------------------ #
        if final_stop_reason is None:
            final_stop_reason = "end_turn"
        final_turn = store.mark_turn_completed(
            turn_id,
            usage=total_usage,
            stop_reason=final_stop_reason,
        )
        store.add_thread_tokens(thread_id, total_usage)
        
        # Check compaction against live context size, not cumulative thread tokens
        if history.approx_tokens() > settings.cinder_context_window * settings.cinder_compaction_trigger:
            from .compact import run_compaction
            logger.info("Context window threshold exceeded, running compaction for thread %s", thread_id)
            compacted_msgs = await run_compaction(
                history.messages(),
                model=model,
                model_provider=resolved_model_provider,
            )
            store.replace_conversation(thread_id, compacted_msgs)
            logger.info("Compaction finished for thread %s", thread_id)

        _t_turn_end = time.perf_counter()
        logger.info(
            "turn=%s completed iterations=%d total_ms=%.0f tokens_in=%d tokens_out=%d",
            turn_id[:8],
            iteration,
            (_t_turn_end - _t_turn_start) * 1000,
            total_usage.input_tokens,
            total_usage.output_tokens,
        )
        await _emit(
            turn_id,
            TurnCompletedEvent(params=TurnCompletedParams(turn=final_turn)),
        )

    except asyncio.CancelledError:
        # Turn was interrupted
        final_turn = store.mark_turn_interrupted(turn_id)
        await _emit(
            turn_id,
            TurnCompletedEvent(params=TurnCompletedParams(turn=final_turn)),
        )
        raise

    except Exception as exc:
        tb = traceback.format_exc()
        error_msg = f"Agent loop error: {exc}\n{tb}"
        await _emit(
            turn_id,
            ErrorEvent(params=ErrorParams(message=error_msg, turn_id=turn_id)),
        )
        final_turn = store.mark_turn_failed(turn_id, str(exc))
        await _emit(
            turn_id,
            TurnCompletedEvent(params=TurnCompletedParams(turn=final_turn)),
        )

    finally:
        store.clear_active_turn(thread_id)
        await store.close_event_queue(turn_id)
