from __future__ import annotations

"""
Hook runtime — mirrors cinder-rs/core/src/hooks.rs.

Hooks allow users to run custom scripts at specific lifecycle points.
The output of hooks is returned as context to the agent.

Hook event types (matching Rust Cinder):
  session_start        — fired once when a new thread/turn begins
  user_prompt_submit   — fired each time the user submits a turn
  pre_tool_use         — fired before each tool call; can block the call
  post_tool_use        — fired after each tool call; output injected as context

Hook scripts receive context via environment variables:
  CINDER_HOOK_EVENT     — event type name
  CINDER_TOOL_NAME      — tool name (pre/post_tool_use only)
  CINDER_TOOL_INPUT     — JSON-encoded tool input (pre_tool_use only)
  CINDER_TOOL_RESULT    — tool result text (post_tool_use only)
  CINDER_THREAD_ID      — current thread ID
  CINDER_TURN_ID        — current turn ID (if available)
  CINDER_CWD            — working directory

A hook script may:
  - Exit 0: success; stdout is captured and injected as context
  - Exit non-zero: warning logged, turn continues unless is_blocking=True
  - Print "CINDER_BLOCK: <reason>" to stdout: blocks the tool call (pre_tool_use only)

Hook config format (from .cinder/config.toml):
  [[hooks]]
  event = "session_start"
  command = "bash .cinder/hooks/on_session_start.sh"

  [[hooks]]
  event = "pre_tool_use"
  command = "python .cinder/hooks/check_tool.py"
  tools = ["shell"]          # optional: only fire for these tools
  blocking = true            # exit non-zero → block tool call
"""

import asyncio
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)

# Max output captured from a hook (prevents runaway scripts)
_MAX_HOOK_OUTPUT_BYTES = 32_768  # 32 KiB


# ---------------------------------------------------------------------------
# Hook config
# ---------------------------------------------------------------------------


class HookEvent(str, Enum):
    SESSION_START = "session_start"
    USER_PROMPT_SUBMIT = "user_prompt_submit"
    PRE_TOOL_USE = "pre_tool_use"
    POST_TOOL_USE = "post_tool_use"


@dataclass
class HookConfig:
    event: HookEvent
    command: str
    tools: list[str] = field(default_factory=list)  # empty = all tools
    blocking: bool = False                           # only meaningful for pre_tool_use
    timeout: float = 30.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HookConfig":
        return cls(
            event=HookEvent(data["event"]),
            command=data["command"],
            tools=data.get("tools", []),
            blocking=bool(data.get("blocking", False)),
            timeout=float(data.get("timeout", 30.0)),
        )


# ---------------------------------------------------------------------------
# Hook result
# ---------------------------------------------------------------------------


@dataclass
class HookResult:
    event: HookEvent
    command: str
    exit_code: int
    stdout: str
    stderr: str
    blocked: bool = False        # hook requested a block
    block_reason: str = ""
    injected_context: str = ""   # text to inject back into agent context


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


async def _run_hook(
    hook: HookConfig,
    env_extra: dict[str, str],
    cwd: str,
) -> HookResult:
    """Execute one hook script and capture its output."""
    env = {**os.environ, **env_extra, "CINDER_HOOK_EVENT": hook.event.value}

    try:
        proc = await asyncio.create_subprocess_shell(
            hook.command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            cwd=cwd,
            **({"start_new_session": True} if sys.platform != "win32" else {}),
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=hook.timeout
            )
        except asyncio.TimeoutError:
            try:
                proc.kill()
            except Exception:
                pass
            logger.warning("Hook '%s' timed out after %.0fs", hook.command, hook.timeout)
            return HookResult(
                event=hook.event,
                command=hook.command,
                exit_code=-1,
                stdout="",
                stderr="[hook timed out]",
            )

        stdout = stdout_b[:_MAX_HOOK_OUTPUT_BYTES].decode(errors="replace")
        stderr = stderr_b[:_MAX_HOOK_OUTPUT_BYTES].decode(errors="replace")
        exit_code = proc.returncode or 0

    except Exception as exc:
        logger.warning("Hook '%s' failed to start: %s", hook.command, exc)
        return HookResult(
            event=hook.event,
            command=hook.command,
            exit_code=-1,
            stdout="",
            stderr=str(exc),
        )

    # Check for block signal in stdout
    blocked = False
    block_reason = ""
    injected_lines: list[str] = []

    for line in stdout.splitlines():
        if line.startswith("CINDER_BLOCK:"):
            blocked = True
            block_reason = line[len("CINDER_BLOCK:"):].strip()
        else:
            injected_lines.append(line)

    injected_context = "\n".join(injected_lines).strip()

    return HookResult(
        event=hook.event,
        command=hook.command,
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        blocked=blocked,
        block_reason=block_reason,
        injected_context=injected_context,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


_EVENT_FIELD_MAP: dict[HookEvent, str] = {
    HookEvent.SESSION_START: "session_start_hooks",
    HookEvent.USER_PROMPT_SUBMIT: "user_prompt_submit_hooks",
    HookEvent.PRE_TOOL_USE: "pre_tool_use_hooks",
    HookEvent.POST_TOOL_USE: "post_tool_use_hooks",
}


def _get_hooks(event: HookEvent, tool_name: str | None = None) -> list[HookConfig]:
    """Load hooks for a given event from the layered config."""
    hooks: list[HookConfig] = []

    # Load from layered config (.cinder/config.toml)
    try:
        from .config.loader import load_config
        from ..config import get_settings
        cfg = load_config(get_settings().cinder_default_cwd)

        # event-specific list (strings or dicts)
        field_name = _EVENT_FIELD_MAP.get(event)
        if field_name:
            raw = getattr(cfg, field_name, [])
            for item in raw:
                if isinstance(item, str):
                    hooks.append(HookConfig(event=event, command=item))
                elif isinstance(item, dict):
                    try:
                        hooks.append(HookConfig.from_dict({**item, "event": event.value}))
                    except Exception as exc:
                        logger.debug("Skipping invalid hook entry: %s", exc)

        # Generic `hooks` list (full HookConfig dicts with explicit event field)
        for item in getattr(cfg, "_raw", {}).get("hooks", []):
            if not isinstance(item, dict):
                continue
            try:
                h = HookConfig.from_dict(item)
                if h.event == event:
                    hooks.append(h)
            except Exception as exc:
                logger.debug("Skipping invalid hook config: %s", exc)
    except Exception as exc:
        logger.debug("Could not load hooks from config: %s", exc)

    # Legacy flat list from settings (applies to all events)
    try:
        from ..config import get_settings
        settings = get_settings()
        for cmd in settings.cinder_hooks:
            if isinstance(cmd, str):
                hooks.append(HookConfig(event=event, command=cmd))
    except Exception:
        pass

    # Filter by tool name if specified
    if tool_name is not None:
        hooks = [
            h for h in hooks
            if not h.tools or tool_name in h.tools
        ]

    return hooks


async def run_session_start_hooks(
    thread_id: str,
    cwd: str,
) -> list[str]:
    """
    Run session_start hooks and return injected context strings.
    Called once at the beginning of a turn before the first model call.
    """
    hooks = _get_hooks(HookEvent.SESSION_START)
    if not hooks:
        return []

    env_extra = {"CINDER_THREAD_ID": thread_id, "CINDER_CWD": cwd}
    context_parts: list[str] = []

    for hook in hooks:
        result = await _run_hook(hook, env_extra, cwd)
        if result.exit_code != 0:
            logger.warning(
                "session_start hook '%s' exited %d: %s",
                hook.command, result.exit_code, result.stderr[:200],
            )
        if result.injected_context:
            context_parts.append(
                f"[Hook output from '{hook.command}']\n{result.injected_context}"
            )

    return context_parts


async def run_user_prompt_submit_hooks(
    thread_id: str,
    turn_id: str,
    user_input: str,
    cwd: str,
) -> list[str]:
    """
    Run user_prompt_submit hooks.
    Called after the user sends a message but before the model processes it.
    Returns additional context strings to inject.
    """
    hooks = _get_hooks(HookEvent.USER_PROMPT_SUBMIT)
    if not hooks:
        return []

    env_extra = {
        "CINDER_THREAD_ID": thread_id,
        "CINDER_TURN_ID": turn_id,
        "CINDER_USER_INPUT": user_input[:4096],  # cap to avoid huge env vars
        "CINDER_CWD": cwd,
    }
    context_parts: list[str] = []

    for hook in hooks:
        result = await _run_hook(hook, env_extra, cwd)
        if result.exit_code != 0:
            logger.warning(
                "user_prompt_submit hook '%s' exited %d",
                hook.command, result.exit_code,
            )
        if result.injected_context:
            context_parts.append(
                f"[Hook output from '{hook.command}']\n{result.injected_context}"
            )

    return context_parts


async def run_pre_tool_hooks(
    tool_name: str,
    tool_input: dict[str, Any],
    cwd: str,
    thread_id: str = "",
    turn_id: str = "",
) -> tuple[bool, str, list[str]]:
    """
    Run pre_tool_use hooks.

    Returns (blocked, block_reason, injected_context_parts).
    If blocked=True, the tool call should NOT be executed.
    """
    hooks = _get_hooks(HookEvent.PRE_TOOL_USE, tool_name)
    if not hooks:
        return False, "", []

    env_extra = {
        "CINDER_THREAD_ID": thread_id,
        "CINDER_TURN_ID": turn_id,
        "CINDER_TOOL_NAME": tool_name,
        "CINDER_TOOL_INPUT": json.dumps(tool_input)[:8192],
        "CINDER_CWD": cwd,
    }
    context_parts: list[str] = []

    for hook in hooks:
        result = await _run_hook(hook, env_extra, cwd)

        # Hook requested a block
        if result.blocked:
            logger.info(
                "pre_tool_use hook '%s' blocked tool '%s': %s",
                hook.command, tool_name, result.block_reason,
            )
            return True, result.block_reason, context_parts

        # Non-zero exit on a blocking hook also stops the tool call
        if result.exit_code != 0 and hook.blocking:
            reason = result.stderr.strip() or f"Hook exited with code {result.exit_code}"
            logger.info("Blocking pre_tool_use hook '%s' failed, blocking tool", hook.command)
            return True, reason, context_parts

        if result.injected_context:
            context_parts.append(
                f"[Pre-hook output from '{hook.command}']\n{result.injected_context}"
            )

    return False, "", context_parts


async def run_post_tool_hooks(
    tool_name: str,
    tool_input: dict[str, Any],
    result: str,
    cwd: str,
    thread_id: str = "",
    turn_id: str = "",
) -> list[str]:
    """
    Run post_tool_use hooks.
    Returns additional context strings to inject after the tool result.
    """
    hooks = _get_hooks(HookEvent.POST_TOOL_USE, tool_name)
    if not hooks:
        return []

    env_extra = {
        "CINDER_THREAD_ID": thread_id,
        "CINDER_TURN_ID": turn_id,
        "CINDER_TOOL_NAME": tool_name,
        "CINDER_TOOL_INPUT": json.dumps(tool_input)[:8192],
        "CINDER_TOOL_RESULT": result[:8192],
        "CINDER_CWD": cwd,
    }
    context_parts: list[str] = []

    for hook in hooks:
        hook_result = await _run_hook(hook, env_extra, cwd)
        if hook_result.exit_code != 0:
            logger.warning(
                "post_tool_use hook '%s' exited %d",
                hook.command, hook_result.exit_code,
            )
        if hook_result.injected_context:
            context_parts.append(
                f"[Post-hook output from '{hook.command}']\n{hook_result.injected_context}"
            )

    return context_parts
