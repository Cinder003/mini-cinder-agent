from __future__ import annotations

"""
Context compaction: summarises the conversation history when the context window
is nearing its limit, replacing old messages with a compact summary.

Mirrors cinder-rs/core/src/compact.rs and templates/compact/prompt.md.

The compaction call itself is a separate, lightweight model call that asks the
model to summarise what has happened so far. The result replaces all
messages except the most-recent user message, so the agent can continue
operating with a fresh context.
"""

import asyncio
import logging
from typing import Any

from .context_manager import ConversationMessage, normalize_messages, approx_history_tokens
from .model_providers import get_model_provider
from ..config import get_settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompts (verbatim from cinder-rs/core/templates/compact/prompt.md)
# ---------------------------------------------------------------------------

COMPACTION_SYSTEM_PROMPT = """\
You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff summary for another LLM that will resume the task.

Include:
- Current progress and key decisions made
- Important context, constraints, or user preferences
- What remains to be done (clear next steps)
- Any critical data, examples, or references needed to continue

Be concise, structured, and focused on helping the next LLM seamlessly continue the work.\
"""

COMPACTION_USER_PROMPT = """\
Please create a context compaction summary of the conversation above.

This summary will replace the full conversation history to keep the context
window manageable.  The next assistant turn will read ONLY this summary plus
the most-recent user message.

The summary must:
1. Capture every significant decision, code change, error encountered, and fix applied.
2. List exactly which files were created, modified, or deleted (include file paths).
3. State the current status: what is done, what is in progress, what remains.
4. Preserve any constraints or preferences the user has expressed.
5. Be written in the third person (e.g. "The agent has ...").
6. Be compact — aim for 400-800 words.\
"""

SUMMARY_PREFIX = "This is a context compaction summary of the conversation so far:\n\n"

# Maximum tokens to include from user messages when building the compaction input
_COMPACT_USER_MESSAGE_MAX_TOKENS: int = 20_000
_COMPACT_USER_MESSAGE_MAX_CHARS: int = _COMPACT_USER_MESSAGE_MAX_TOKENS * 4


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def run_compaction(
    messages: list[ConversationMessage],
    *,
    model: str,
    model_provider: str | None = None,
    api_key: str | None = None,
) -> list[ConversationMessage]:
    """
    Summarise ``messages`` and return a new, compact message list.

    The returned list contains:
      1. A single assistant message with the compaction summary (prefixed with
         ``SUMMARY_PREFIX``).
      2. The last user message from the original conversation (so the agent
         can immediately continue).

    If the compaction API call fails, the original messages are returned
    unchanged to avoid losing context.
    """
    if not messages:
        return messages

    # We will try to compact, and if the transcript is too large, drop oldest messages and retry
    summary = None
    attempt_messages = list(messages)
    
    # 1. Loop to handle ContextWindowExceeded during compaction
    for attempt in range(5):
        transcript = _build_transcript_for_compaction(attempt_messages)
        try:
            summary = await _call_compaction_model(
                transcript,
                model=model,
                model_provider=model_provider,
            )
            break
        except Exception as exc:
            err_str = str(exc).lower()
            if "context_length_exceeded" in err_str or "max_tokens" in err_str or "too long" in err_str:
                if len(attempt_messages) > 2:
                    logger.warning("Compaction transcript too long, dropping oldest 2 messages and retrying...")
                    attempt_messages = attempt_messages[2:]
                    continue
            logger.warning("Context compaction failed: %s — keeping original history", exc)
            return messages

    if not summary:
        return messages

    # 2. Collect verbatim user messages (excluding past summaries)
    all_user_texts: list[str] = []
    for msg in attempt_messages:
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, list):
                text_parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
                msg_text = "\n".join(text_parts)
            else:
                msg_text = str(content)
                
            if not msg_text.lstrip().startswith(SUMMARY_PREFIX.strip()):
                all_user_texts.append(msg_text)

    last_user_text = all_user_texts.pop() if all_user_texts else ""
    
    # Limit past user instructions length roughly to 20k tokens (~80k chars)
    merged_older = "\n\n---\n\n".join(all_user_texts)
    if len(merged_older) > _COMPACT_USER_MESSAGE_MAX_CHARS:
        merged_older = "...\n" + merged_older[-_COMPACT_USER_MESSAGE_MAX_CHARS:]

    # 3. Build the new history (must safely alternate roles for Anthropic)
    compacted: list[ConversationMessage] = []
    if merged_older:
        compacted.append({"role": "user", "content": f"Previous constraints and instructions:\n{merged_older}"})
        
    compacted.append({
        "role": "assistant",
        "content": SUMMARY_PREFIX + summary,
    })
    
    if last_user_text:
        compacted.append({"role": "user", "content": last_user_text})
    elif not merged_older:
        # Fallback to keep API valid (user message required)
        compacted.insert(0, {"role": "user", "content": "Begin session."})

    logger.info(
        "Context compacted: %d msgs → %d msgs (summary: %d chars)",
        len(messages),
        len(compacted),
        len(summary),
    )
    return compacted


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_transcript_for_compaction(
    messages: list[ConversationMessage],
) -> str:
    """
    Convert the conversation history to a plain-text transcript suitable for
    the compaction model.
    """
    parts: list[str] = []
    for msg in messages:
        role = msg.get("role", "unknown").upper()
        content = msg.get("content", "")

        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            # Flatten list content blocks to text
            text_parts: list[str] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type", "")
                if btype == "text":
                    text_parts.append(block.get("text", ""))
                elif btype == "tool_use":
                    name = block.get("name", "tool")
                    inp = block.get("input", {})
                    # Truncate large inputs
                    inp_str = str(inp)
                    if len(inp_str) > 500:
                        inp_str = inp_str[:500] + "..."
                    text_parts.append(f"[Tool call: {name}({inp_str})]")
                elif btype == "tool_result":
                    res = block.get("content", "")
                    if isinstance(res, str) and len(res) > 800:
                        res = res[:800] + "..."
                    text_parts.append(f"[Tool result: {res}]")
                elif btype == "thinking":
                    text_parts.append(f"[Thinking: {block.get('thinking', '')[:300]}]")
            text = "\n".join(text_parts)
        else:
            text = str(content)

        # Truncate very long messages
        if len(text) > _COMPACT_USER_MESSAGE_MAX_CHARS:
            text = text[:_COMPACT_USER_MESSAGE_MAX_CHARS] + "\n[... truncated ...]"

        parts.append(f"### {role}\n{text}")

    return "\n\n".join(parts)


async def _call_compaction_model(
    transcript: str,
    *,
    model: str,
    model_provider: str | None = None,
) -> str:
    """
    Call the configured model provider to produce the compaction summary.

    Uses a non-streaming call since this is a one-shot summarization.
    """
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": transcript},
        {"role": "assistant", "content": SUMMARY_PREFIX},  # prime the assistant to continue
        {"role": "user", "content": COMPACTION_USER_PROMPT},
    ]

    provider = get_model_provider(model_provider or get_settings().cinder_model_provider)
    summary = await provider.complete_message(
        model=model,
        system=COMPACTION_SYSTEM_PROMPT,
        messages=messages,
        max_tokens=2048,
    )
    return SUMMARY_PREFIX + summary


def _last_user_message(
    messages: list[ConversationMessage],
) -> ConversationMessage | None:
    """Return the last user-role message in the conversation."""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return msg
    return None
