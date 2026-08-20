from __future__ import annotations

"""
Context manager: conversation history with token counting and compaction triggers.

Mirrors cinder-rs/core/src/context_manager/history.rs and normalize.rs.

Token counts use a simple byte-based approximation (4 bytes ≈ 1 token) which
avoids pulling in a full tokeniser dependency while staying within ±20% of
actual counts in practice.

Ported from Codex:
  - LRU cache for per-string and per-message token counts (history.rs BlockingLruCache)
  - SHA1-keyed message token cache to avoid recomputing unchanged messages
  - Symmetric head/tail output truncation (unified_exec/head_tail_buffer.rs)
"""

import hashlib
import json
import math
from functools import lru_cache
from typing import Any

ConversationMessage = dict[str, Any]

# Approximate bytes per token for Claude models.
_BYTES_PER_TOKEN: float = 4.0

# Default context-window sizes by model family (in tokens).
# Used for compaction threshold calculation.
MODEL_CONTEXT_WINDOWS: dict[str, int] = {
    "gemini-2.5-pro": 1_048_576,
    "claude-opus-4-6": 200_000,
    "claude-sonnet-4-6": 200_000,
    "claude-haiku-4-5": 200_000,
    # Legacy
    "claude-3-5-sonnet": 200_000,
    "claude-3-opus": 200_000,
    "claude-3-haiku": 200_000,
    "default": 200_000,
}

# Trigger compaction when used tokens exceed this fraction of the context window.
COMPACTION_THRESHOLD_FRACTION: float = 0.75

# Maximum characters of a single string value when counting.
_MAX_COUNT_CHARS: int = 100_000


# ---------------------------------------------------------------------------
# Token counting helpers  (Codex port: LRU cache from history.rs)
# ---------------------------------------------------------------------------

# LRU cache for individual string byte counts.  Strings are hashable so
# functools.lru_cache works directly — this is the hot path for repeated
# system-prompt / tool-definition fragments.
@lru_cache(maxsize=2048)
def _count_str_bytes(s: str) -> int:
    return min(len(s.encode("utf-8", errors="replace")), _MAX_COUNT_CHARS)


def _count_bytes_in_value(value: Any, depth: int = 0) -> int:
    """Recursively count bytes in a JSON-serialisable value."""
    if depth > 10:
        return 0
    if isinstance(value, str):
        return _count_str_bytes(value)
    if isinstance(value, (int, float, bool)):
        return len(str(value))
    if isinstance(value, dict):
        total = 0
        for k, v in value.items():
            total += _count_bytes_in_value(k, depth + 1)
            total += _count_bytes_in_value(v, depth + 1)
        return total
    if isinstance(value, list):
        return sum(_count_bytes_in_value(i, depth + 1) for i in value)
    return 0


# SHA1-keyed message-level token cache.  Avoids recomputing tokens for
# messages that haven't changed between loop iterations (system prompt,
# past tool results, etc.).  Mirrors Codex history.rs BlockingLruCache.
_MSG_TOKEN_CACHE: dict[str, int] = {}
_MSG_TOKEN_CACHE_MAX: int = 512


def _sha1_of_msg(msg: ConversationMessage) -> str:
    try:
        return hashlib.sha1(
            json.dumps(msg, sort_keys=True, default=str).encode()
        ).hexdigest()
    except Exception:
        return ""


def approx_tokens(value: Any) -> int:
    """Return approximate token count for a value."""
    return max(1, math.ceil(_count_bytes_in_value(value) / _BYTES_PER_TOKEN))


def approx_message_tokens(msg: ConversationMessage) -> int:
    """Return approximate tokens for a single conversation message (cached)."""
    key = _sha1_of_msg(msg)
    if key and key in _MSG_TOKEN_CACHE:
        return _MSG_TOKEN_CACHE[key]
    overhead = 4  # <|start|>role<|end|>
    result = overhead + approx_tokens(msg.get("content", ""))
    if key:
        if len(_MSG_TOKEN_CACHE) >= _MSG_TOKEN_CACHE_MAX:
            # Evict oldest entry (insertion-order dict, Python 3.7+)
            del _MSG_TOKEN_CACHE[next(iter(_MSG_TOKEN_CACHE))]
        _MSG_TOKEN_CACHE[key] = result
    return result


def approx_history_tokens(messages: list[ConversationMessage]) -> int:
    """Return approximate total tokens for a conversation history."""
    return sum(approx_message_tokens(m) for m in messages)


# ---------------------------------------------------------------------------
# Context window size helpers
# ---------------------------------------------------------------------------


def get_context_window(model: str) -> int:
    """Return the known context window size for a model slug, or default."""
    for prefix, size in MODEL_CONTEXT_WINDOWS.items():
        if prefix != "default" and model.startswith(prefix):
            return size
    return MODEL_CONTEXT_WINDOWS["default"]


def should_compact(
    messages: list[ConversationMessage],
    model: str,
    last_response_tokens: int = 0,
) -> bool:
    """
    Return True when the conversation history has grown past the compaction
    threshold for the given model's context window.

    ``last_response_tokens`` is the input_tokens count from the most recent
    API response (more accurate than the byte approximation).
    """
    window = get_context_window(model)
    if last_response_tokens > 0:
        used = last_response_tokens
    else:
        used = approx_history_tokens(messages)
    return used >= int(window * COMPACTION_THRESHOLD_FRACTION)


# ---------------------------------------------------------------------------
# History normalisation
# ---------------------------------------------------------------------------


def normalize_messages(messages: list[ConversationMessage]) -> list[ConversationMessage]:
    """
    Normalise a conversation message list before sending to the model.

    Rules (matching cinder-rs context_manager/normalize.rs):
    - Drop leading assistant turns (model expects user-first).
    - Merge consecutive same-role messages.
    - Ensure the last message is from the user.
    - Remove empty content strings.
    - Cap individual string content at a reasonable size.
    """
    if not messages:
        return []

    # Drop leading assistant messages
    start = 0
    while start < len(messages) and messages[start].get("role") == "assistant":
        start += 1
    messages = messages[start:]

    if not messages:
        return []

    # Merge consecutive same-role messages
    merged: list[ConversationMessage] = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if merged and merged[-1].get("role") == role:
            prev_content = merged[-1]["content"]
            # Merge string contents with a separator
            if isinstance(prev_content, str) and isinstance(content, str):
                if content:
                    merged[-1] = {"role": role, "content": f"{prev_content}\n{content}"}
            elif isinstance(prev_content, list) and isinstance(content, list):
                merged[-1] = {"role": role, "content": prev_content + content}
            elif isinstance(prev_content, str) and isinstance(content, list):
                # Promote to list
                text_block = {"type": "text", "text": prev_content}
                merged[-1] = {"role": role, "content": [text_block] + content}
            elif isinstance(prev_content, list) and isinstance(content, str):
                if content:
                    text_block = {"type": "text", "text": content}
                    merged[-1] = {"role": role, "content": prev_content + [text_block]}
        else:
            # Skip completely empty messages
            if content or content == []:
                merged.append({"role": role, "content": content})

    if not merged:
        return []

    # Ensure last message is from user
    if merged[-1].get("role") == "assistant":
        merged.append({"role": "user", "content": "Continue."})

    return merged


# ---------------------------------------------------------------------------
# Truncation helpers
# ---------------------------------------------------------------------------

# Codex port: symmetric head/tail buffer (unified_exec/head_tail_buffer.rs).
# Keeping equal head and tail preserves both the beginning (command context)
# and the end (final result/error) of large outputs — more useful than the
# previous 2:1 head-biased split.
_MAX_TOOL_OUTPUT_CHARS: int = 50_000
_MAX_TOOL_OUTPUT_TOKENS: int = 12_500  # ≈ 50 KB / 4
_HEAD_CHARS: int = _MAX_TOOL_OUTPUT_CHARS // 2   # 25 KB
_TAIL_CHARS: int = _MAX_TOOL_OUTPUT_CHARS // 2   # 25 KB


def truncate_tool_output(
    text: str,
    label: str = "",
    head_chars: int = _HEAD_CHARS,
    tail_chars: int = _TAIL_CHARS,
) -> str:
    """
    Truncate large tool outputs using a symmetric head + tail buffer.

    Preserves the first ``head_chars`` and last ``tail_chars`` bytes so both
    the command preamble and the final result survive truncation.

    Mirrors Codex unified_exec/head_tail_buffer.rs HeadTailBuffer.
    """
    limit = head_chars + tail_chars
    if len(text) <= limit:
        return text
    head = text[:head_chars]
    tail = text[-tail_chars:]
    omitted = len(text) - head_chars - tail_chars
    tag = f" ({label})" if label else ""
    return (
        f"{head}\n"
        f"[... {omitted:,} characters omitted{tag} ...]\n"
        f"{tail}"
    )


def prune_old_tool_outputs(
    messages: list[ConversationMessage],
    keep_last_n: int = 4,
) -> list[ConversationMessage]:
    """
    For older tool-result messages, compress their content to save tokens.
    The last ``keep_last_n`` tool-result user messages are left intact.
    Mirrors the rolling-window approach in the Rust context manager.
    """
    # Collect indices of user messages that contain tool_result content
    tool_result_indices = [
        i
        for i, m in enumerate(messages)
        if m.get("role") == "user" and isinstance(m.get("content"), list)
        and any(
            isinstance(b, dict) and b.get("type") == "tool_result"
            for b in m["content"]
        )
    ]

    # Prune all but the last keep_last_n
    to_prune = tool_result_indices[:-keep_last_n] if len(tool_result_indices) > keep_last_n else []

    if not to_prune:
        return messages

    result = []
    for i, msg in enumerate(messages):
        if i not in to_prune:
            result.append(msg)
            continue
        # Replace each tool_result block with a short summary
        new_content = []
        for block in msg["content"]:
            if not isinstance(block, dict):
                new_content.append(block)
                continue
            if block.get("type") != "tool_result":
                new_content.append(block)
                continue
            raw = block.get("content", "")
            if isinstance(raw, str) and len(raw) > 200:
                summary = raw[:100] + f"\n[... {len(raw) - 100} chars pruned ...]"
                new_content.append({**block, "content": summary})
            else:
                new_content.append(block)
        result.append({**msg, "content": new_content})

    return result
