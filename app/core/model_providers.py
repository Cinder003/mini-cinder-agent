from __future__ import annotations

"""
Model provider abstraction layer.

The agent loop is provider-agnostic.  All provider-specific logic lives here.
Each provider adapter normalises its stream into ModelStreamEvent objects.

Supported providers:
  anthropic          — Anthropic Messages API (claude-*)
  openai             — OpenAI Responses / Chat Completions API
  openai-compatible  — Any OpenAI-compatible server (Ollama, LM Studio, vLLM, etc.)
  ollama             — Ollama local server (convenience alias)
  lmstudio           — LM Studio local server (convenience alias)
  fake               — Deterministic in-process provider for tests
"""

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

logger = logging.getLogger(__name__)

JsonObject = dict[str, Any]
_LITELLM_EMPTY_USER_FALLBACK = "Please continue..."
_LITELLM_RETRYABLE_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504}


def _uget(obj: Any, key: str, default: Any = 0) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


# ---------------------------------------------------------------------------
# Normalised stream event types
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ModelContentBlock:
    type: str                  # "text" | "tool_use" | "thinking"
    id: str | None = None      # tool_use block id
    name: str | None = None    # tool name


@dataclass(slots=True)
class ModelDelta:
    type: str                  # "text_delta" | "input_json_delta" | "thinking_delta" | "message_delta"
    text: str = ""
    partial_json: str = ""
    thinking: str = ""
    stop_reason: str | None = None   # "end_turn" | "tool_use" | "max_tokens"


@dataclass(slots=True)
class ModelUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


@dataclass(slots=True)
class ModelStreamEvent:
    type: str
    content_block: ModelContentBlock | None = None
    delta: ModelDelta | None = None
    usage: ModelUsage | None = None


# ---------------------------------------------------------------------------
# Provider Protocol
# ---------------------------------------------------------------------------


class ModelStream(Protocol):
    async def __aenter__(self) -> "ModelStream": ...
    async def __aexit__(self, exc_type, exc, tb) -> None: ...
    def __aiter__(self): ...
    async def __anext__(self) -> ModelStreamEvent: ...
    async def get_final_message(self) -> Any: ...


class ModelProvider(Protocol):
    def stream_messages(
        self,
        *,
        model: str,
        system: str,
        messages: list[JsonObject],
        tools: list[JsonObject],
        max_tokens: int,
        effort: str | None = None,
    ) -> ModelStream: ...

    async def complete_message(
        self,
        *,
        model: str,
        system: str,
        messages: list[JsonObject],
        max_tokens: int,
    ) -> str: ...


# ---------------------------------------------------------------------------
# Anthropic provider
# ---------------------------------------------------------------------------


class AnthropicProvider:
    """Anthropic Messages API — supports claude-* models including extended thinking."""

    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is required for provider=anthropic")
        import anthropic as _anthropic
        self._client = _anthropic.AsyncAnthropic(api_key=api_key)
        self._anthropic = _anthropic

    def stream_messages(
        self,
        *,
        model: str,
        system: str,
        messages: list[JsonObject],
        tools: list[JsonObject],
        max_tokens: int,
        effort: str | None = None,
    ) -> ModelStream:
        thinking = self._thinking_config(model, effort)
        kwargs: dict[str, Any] = dict(
            model=model,
            system=system,
            messages=messages,  # type: ignore[arg-type]
            tools=tools,        # type: ignore[arg-type]
            max_tokens=max_tokens,
        )
        if thinking is not None:
            kwargs["thinking"] = thinking
        return _AnthropicStream(self._client.messages.stream(**kwargs))

    async def complete_message(
        self,
        *,
        model: str,
        system: str,
        messages: list[JsonObject],
        max_tokens: int,
    ) -> str:
        response = await self._client.messages.create(
            model=model,
            system=system,
            messages=messages,  # type: ignore[arg-type]
            max_tokens=max_tokens,
        )
        return "\n".join(b.text for b in response.content if hasattr(b, "text"))

    def _thinking_config(self, model: str, effort: str | None) -> Any:
        # Extended thinking for claude-3-7+ and claude-sonnet-4-6+
        thinking_models = ("claude-3-7", "claude-opus-4", "claude-sonnet-4")
        if effort and any(m in model.lower() for m in thinking_models):
            budget = {"high": 16384, "medium": 8192, "low": 4096}.get(effort, 8192)
            return {"type": "enabled", "budget_tokens": budget}
        return None


class _AnthropicStream:
    def __init__(self, mgr: Any) -> None:
        self._mgr = mgr
        self._stream: Any = None

    async def __aenter__(self) -> "_AnthropicStream":
        self._stream = await self._mgr.__aenter__()
        self._iter = self._stream.__aiter__()
        return self

    async def __aexit__(self, *args) -> None:
        await self._mgr.__aexit__(*args)

    def __aiter__(self): return self

    async def __anext__(self) -> ModelStreamEvent:
        return _norm_anthropic(await self._iter.__anext__())

    async def get_final_message(self) -> Any:
        return await self._stream.get_final_message() if self._stream else None


def _norm_anthropic(ev: Any) -> ModelStreamEvent:
    t = getattr(ev, "type", "")
    if t == "content_block_start":
        b = getattr(ev, "content_block", None)
        return ModelStreamEvent(
            type=t,
            content_block=ModelContentBlock(
                type=getattr(b, "type", ""),
                id=getattr(b, "id", None),
                name=getattr(b, "name", None),
            ),
        )
    if t == "content_block_delta":
        d = getattr(ev, "delta", None)
        return ModelStreamEvent(
            type=t,
            delta=ModelDelta(
                type=getattr(d, "type", ""),
                text=getattr(d, "text", ""),
                partial_json=getattr(d, "partial_json", ""),
                thinking=getattr(d, "thinking", ""),
            ),
        )
    if t == "message_delta":
        d = getattr(ev, "delta", None)
        u = getattr(ev, "usage", None)
        return ModelStreamEvent(
            type=t,
            delta=ModelDelta(type="message_delta", stop_reason=getattr(d, "stop_reason", None)),
            usage=ModelUsage(
                input_tokens=getattr(u, "input_tokens", 0),
                output_tokens=getattr(u, "output_tokens", 0),
                cache_read_input_tokens=getattr(u, "cache_read_input_tokens", 0),
                cache_creation_input_tokens=getattr(u, "cache_creation_input_tokens", 0),
            ) if u else None,
        )
    return ModelStreamEvent(type=t)


# ---------------------------------------------------------------------------
# OpenAI / OpenAI-compatible provider
# ---------------------------------------------------------------------------


class OpenAIProvider:
    """
    OpenAI Chat Completions API adapter.

    Also works with any OpenAI-compatible server: Ollama, LM Studio, vLLM,
    LocalAI, etc. — just set base_url to the server's /v1 endpoint.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str | None = None,
        *,
        api_mode: str = "chat_completions",
    ) -> None:
        try:
            from openai import AsyncOpenAI
        except ImportError:
            raise RuntimeError("openai package required: pip install openai")
        self._client = AsyncOpenAI(
            api_key=api_key or "ollama",  # ollama/lmstudio don't need a real key
            base_url=base_url or "https://api.openai.com/v1",
        )
        self._api_mode = (api_mode or "chat_completions").strip().lower()

    def stream_messages(
        self,
        *,
        model: str,
        system: str,
        messages: list[JsonObject],
        tools: list[JsonObject],
        max_tokens: int,
        effort: str | None = None,
    ) -> ModelStream:
        oai_messages = _to_oai_messages(system, messages)
        oai_tools = [_to_oai_tool(t) for t in tools] if tools else None
        if self._api_mode == "responses":
            return _OpenAIResponsesStream(
                self._client,
                model=model,
                messages=oai_messages,
                tools=oai_tools,
                max_tokens=max_tokens,
            )
        return _OpenAIStream(
            self._client,
            model=model,
            messages=oai_messages,
            tools=oai_tools,
            max_tokens=max_tokens,
        )

    async def complete_message(
        self,
        *,
        model: str,
        system: str,
        messages: list[JsonObject],
        max_tokens: int,
    ) -> str:
        oai_messages = _to_oai_messages(system, messages)
        response = await self._client.chat.completions.create(
            model=model,
            messages=oai_messages,  # type: ignore[arg-type]
            max_tokens=max_tokens,
        )
        message = response.choices[0].message if response.choices else None
        return _extract_oai_content_text(_uget(message, "content", ""))


def _to_oai_messages(system: str, messages: list[JsonObject]) -> list[JsonObject]:
    """
    Convert the internal Anthropic-compatible conversation shape into OpenAI
    chat-completions messages.

    The agent stores assistant turns as content blocks:
    text/tool_use/thinking. Tool results are stored as user content blocks.
    OpenAI-compatible APIs expect assistant tool_calls followed by tool-role
    result messages, so this adapter performs that translation at the boundary.
    """
    converted: list[JsonObject] = []
    if system:
        converted.append({"role": "system", "content": system})

    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")

        if isinstance(content, str):
            converted.append({"role": role, "content": content})
            continue

        if not isinstance(content, list):
            converted.append({"role": role, "content": _stringify_content(content)})
            continue

        if role == "assistant":
            assistant_msg = _assistant_blocks_to_oai(content)
            if assistant_msg:
                converted.append(assistant_msg)
            continue

        if role == "user":
            converted.extend(_user_blocks_to_oai(content))
            continue

        converted.append({"role": role, "content": _blocks_to_text(content)})

    return converted


def _assistant_blocks_to_oai(blocks: list[Any]) -> JsonObject:
    text_parts: list[str] = []
    tool_calls: list[JsonObject] = []

    for block in blocks:
        if not isinstance(block, dict):
            text_parts.append(_stringify_content(block))
            continue

        btype = block.get("type")
        if btype == "text":
            text = block.get("text", "")
            if text:
                text_parts.append(str(text))
        elif btype == "thinking":
            thinking = block.get("thinking", "")
            if thinking:
                text_parts.append(f"[Reasoning]\n{thinking}")
        elif btype == "tool_use":
            tool_id = block.get("id") or f"tool-{len(tool_calls)}"
            tool_calls.append({
                "id": tool_id,
                "type": "function",
                "function": {
                    "name": block.get("name", ""),
                    "arguments": json.dumps(block.get("input", {}) or {}),
                },
            })

    msg: JsonObject = {"role": "assistant", "content": "\n".join(text_parts) or None}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg


def _user_blocks_to_oai(blocks: list[Any]) -> list[JsonObject]:
    messages: list[JsonObject] = []
    text_parts: list[str] = []

    for block in blocks:
        if not isinstance(block, dict):
            text_parts.append(_stringify_content(block))
            continue

        btype = block.get("type")
        if btype == "tool_result":
            if text_parts:
                messages.append({"role": "user", "content": "\n".join(text_parts)})
                text_parts = []
            messages.append({
                "role": "tool",
                "tool_call_id": block.get("tool_use_id", ""),
                "content": _stringify_content(block.get("content", "")),
            })
        elif btype == "text":
            text = block.get("text", "")
            if text:
                text_parts.append(str(text))
        else:
            text_parts.append(_stringify_content(block))

    if text_parts:
        messages.append({"role": "user", "content": "\n".join(text_parts)})
    return messages


def _blocks_to_text(blocks: list[Any]) -> str:
    parts: list[str] = []
    for block in blocks:
        if isinstance(block, dict):
            btype = block.get("type")
            if btype == "text":
                parts.append(str(block.get("text", "")))
            elif btype == "tool_result":
                parts.append(_stringify_content(block.get("content", "")))
            elif btype == "tool_use":
                parts.append(f"[Tool call: {block.get('name', '')} {json.dumps(block.get('input', {}) or {})}]")
            elif btype == "thinking":
                parts.append(f"[Reasoning]\n{block.get('thinking', '')}")
            else:
                parts.append(_stringify_content(block))
        else:
            parts.append(_stringify_content(block))
    return "\n".join(p for p in parts if p)


def _stringify_content(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False)
    except TypeError:
        return str(value)


def _to_oai_tool(t: JsonObject) -> JsonObject:
    """Convert Anthropic tool format to OpenAI function format."""
    return {
        "type": "function",
        "function": {
            "name": t.get("name", ""),
            "description": t.get("description", ""),
            "parameters": t.get("input_schema", {}),
        },
    }


def _extract_oai_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                ptype = str(part.get("type", ""))
                if ptype in ("text", "output_text"):
                    text_value = part.get("text", "")
                    if isinstance(text_value, dict):
                        parts.append(str(text_value.get("value", "")))
                    elif text_value:
                        parts.append(str(text_value))
                elif "content" in part:
                    parts.append(_stringify_content(part.get("content")))
            else:
                parts.append(_stringify_content(part))
        return "".join(parts)
    return _stringify_content(content)


def _normalize_litellm_messages(messages: list[JsonObject]) -> list[JsonObject]:
    normalized: list[JsonObject] = []
    for message in messages:
        cloned = dict(message)
        if cloned.get("role") == "user":
            content = cloned.get("content", "")
            if isinstance(content, str):
                safe_content = content.strip()
                cloned["content"] = safe_content if safe_content else _LITELLM_EMPTY_USER_FALLBACK
        normalized.append(cloned)
    return normalized


def _build_litellm_chat_body(
    *,
    model: str,
    messages: list[JsonObject],
    tools: list[JsonObject] | None,
    max_tokens: int,
    stream: bool,
) -> JsonObject:
    body: JsonObject = {
        "model": model,
        "messages": _normalize_litellm_messages(messages),
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    if stream:
        body["stream_options"] = {"include_usage": True}
    return body


def _is_retryable_litellm_exception(exc: Exception) -> bool:
    try:
        import httpx  # type: ignore[import]
    except ImportError:
        return False

    if isinstance(exc, (httpx.TimeoutException, httpx.NetworkError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _LITELLM_RETRYABLE_STATUS_CODES
    return False


class _OpenAIStream:
    def __init__(self, client: Any, *, model: str, messages: list, tools: list | None, max_tokens: int) -> None:
        self._client = client
        self._model = model
        self._messages = messages
        self._tools = tools
        self._max_tokens = max_tokens
        self._events: list[ModelStreamEvent] = []
        self._idx = 0
        self._final: Any = None

    async def __aenter__(self) -> "_OpenAIStream":
        kwargs: dict[str, Any] = dict(
            model=self._model,
            messages=self._messages,
            max_tokens=self._max_tokens,
            stream=True,   # ← true streaming now
        )
        if self._tools:
            kwargs["tools"] = self._tools
            kwargs["tool_choice"] = "auto"
        
        # Collect streaming chunks and normalise to our event format
        # OpenAI streaming sends incremental text + tool_call argument fragments
        accumulated_text: dict[int, str] = {}   # index → text
        accumulated_tool_calls: dict[int, dict] = {}  # index → partial tool_call
        block_order: list[tuple[str, int]] = []
        finish_reason = None
        usage = None

        async with await self._client.chat.completions.create(**kwargs) as stream:
            async for chunk in stream:
                if not chunk.choices:
                    # Usage-only chunk (openai sends it last)
                    usage = getattr(chunk, "usage", None)
                    continue
                choice = chunk.choices[0]
                finish_reason = choice.finish_reason or finish_reason
                delta = choice.delta
                usage = getattr(chunk, "usage", usage)

                # Text delta
                if getattr(delta, "content", None):
                    idx = 0
                    if idx not in accumulated_text:
                        accumulated_text[idx] = ""
                        block_order.append(("text", idx))
                        self._events.append(ModelStreamEvent(
                            type="content_block_start",
                            content_block=ModelContentBlock(type="text", id=f"text-{idx}"),
                        ))
                    accumulated_text[idx] += delta.content
                    self._events.append(ModelStreamEvent(
                        type="content_block_delta",
                        delta=ModelDelta(type="text_delta", text=delta.content),
                    ))

                # Tool call deltas
                for tc_delta in (getattr(delta, "tool_calls", None) or []):
                    tc_idx = tc_delta.index
                    if tc_idx not in accumulated_tool_calls:
                        fn = getattr(tc_delta, "function", None)
                        tc_id = tc_delta.id or f"tc-{tc_idx}"
                        tc_name = getattr(fn, "name", "") if fn else ""
                        accumulated_tool_calls[tc_idx] = {
                            "id": tc_id,
                            "name": tc_name,
                            "args": "",
                        }
                        block_order.append(("tool_use", tc_idx))
                        self._events.append(ModelStreamEvent(
                            type="content_block_start",
                            content_block=ModelContentBlock(
                                type="tool_use",
                                id=tc_id,
                                name=tc_name,
                            ),
                        ))
                    else:
                        # LiteLLM/OpenAI-compatible proxies may send id/name in
                        # a later chunk; keep canonical tool metadata updated.
                        fn = getattr(tc_delta, "function", None)
                        existing = accumulated_tool_calls[tc_idx]
                        tc_id = tc_delta.id or ""
                        tc_name = getattr(fn, "name", "") if fn else ""
                        if tc_id and existing.get("id", "").startswith("tc-"):
                            old_id = existing["id"]
                            existing["id"] = tc_id
                            for ev in self._events:
                                if (
                                    ev.type == "content_block_start"
                                    and ev.content_block is not None
                                    and ev.content_block.type == "tool_use"
                                    and ev.content_block.id == old_id
                                ):
                                    ev.content_block.id = tc_id
                                    break
                        if tc_name and not existing.get("name"):
                            existing["name"] = tc_name
                            for ev in self._events:
                                if (
                                    ev.type == "content_block_start"
                                    and ev.content_block is not None
                                    and ev.content_block.type == "tool_use"
                                    and ev.content_block.id == existing["id"]
                                ):
                                    ev.content_block.name = tc_name
                                    break
                    fn = getattr(tc_delta, "function", None)
                    args_chunk = getattr(fn, "arguments", "") if fn else ""
                    if args_chunk:
                        accumulated_tool_calls[tc_idx]["args"] += args_chunk
                        self._events.append(ModelStreamEvent(
                            type="content_block_delta",
                            delta=ModelDelta(type="input_json_delta", partial_json=args_chunk),
                        ))

        # Emit stop events in the same order blocks were opened.
        for _block_type, _idx in block_order:
            self._events.append(ModelStreamEvent(type="content_block_stop"))

        # Stop reason + usage
        if finish_reason == "tool_calls" or (
            accumulated_tool_calls and finish_reason in (None, "", "stop")
        ):
            stop_reason = "tool_use"
        elif finish_reason == "length":
            stop_reason = "max_tokens"
        else:
            stop_reason = "end_turn"
        self._events.append(ModelStreamEvent(
            type="message_delta",
            delta=ModelDelta(type="message_delta", stop_reason=stop_reason),
            usage=ModelUsage(
                input_tokens=int(_uget(usage, "prompt_tokens", 0) or 0),
                output_tokens=int(_uget(usage, "completion_tokens", 0) or 0),
            ) if usage else None,
        ))
        self._final = {
            "finish_reason": finish_reason,
            "stop_reason": stop_reason,
            "usage": usage,
        }
        return self

    async def __aexit__(self, *args) -> None:
        pass

    def __aiter__(self): return self

    async def __anext__(self) -> ModelStreamEvent:
        if self._idx >= len(self._events):
            raise StopAsyncIteration
        ev = self._events[self._idx]
        self._idx += 1
        return ev

    async def get_final_message(self) -> Any:
        return self._final


class _OpenAIResponsesStream:
    """
    OpenAI Responses API streaming adapter.

    Falls back to a synthetic terminal event if provider events are sparse.
    """

    def __init__(self, client: Any, *, model: str, messages: list, tools: list | None, max_tokens: int) -> None:
        self._client = client
        self._model = model
        self._messages = messages
        self._tools = tools
        self._max_tokens = max_tokens
        self._events: list[ModelStreamEvent] = []
        self._idx = 0
        self._final: Any = None

    async def __aenter__(self) -> "_OpenAIResponsesStream":
        try:
            stream = await self._client.responses.create(
                model=self._model,
                input=self._messages,
                tools=self._tools,
                max_output_tokens=self._max_tokens,
                stream=True,
            )
        except Exception:
            # If Responses API is unavailable on this backend, degrade gracefully
            # to chat-completions semantics.
            fallback = _OpenAIStream(
                self._client,
                model=self._model,
                messages=self._messages,
                tools=self._tools,
                max_tokens=self._max_tokens,
            )
            await fallback.__aenter__()
            self._events = fallback._events  # type: ignore[attr-defined]
            self._final = await fallback.get_final_message()
            return self

        text_block_open = False
        tool_blocks_open: set[str] = set()
        usage = None
        finish_reason = None

        async for ev in stream:
            norm = _norm_oai_responses_event(ev)
            if norm is None:
                continue
            if norm.type == "content_block_start" and norm.content_block is not None:
                if norm.content_block.type == "text":
                    text_block_open = True
                elif norm.content_block.type == "tool_use":
                    tool_blocks_open.add(norm.content_block.id or "")
            self._events.append(norm)

            if norm.type == "message_delta" and norm.delta is not None:
                finish_reason = norm.delta.stop_reason
            if norm.usage is not None:
                usage = norm.usage

        if text_block_open:
            self._events.append(ModelStreamEvent(type="content_block_stop"))
        for _ in tool_blocks_open:
            self._events.append(ModelStreamEvent(type="content_block_stop"))
        if not any(e.type == "message_delta" for e in self._events):
            self._events.append(
                ModelStreamEvent(
                    type="message_delta",
                    delta=ModelDelta(type="message_delta", stop_reason=finish_reason or "end_turn"),
                    usage=usage,
                )
            )
        self._final = {
            "stop_reason": finish_reason or "end_turn",
            "usage": usage,
            "finish_reason": finish_reason or "stop",
        }
        return self

    async def __aexit__(self, *args) -> None:
        return None

    def __aiter__(self):
        return self

    async def __anext__(self) -> ModelStreamEvent:
        if self._idx >= len(self._events):
            raise StopAsyncIteration
        ev = self._events[self._idx]
        self._idx += 1
        return ev

    async def get_final_message(self) -> Any:
        return self._final


def _norm_oai_responses_event(ev: Any) -> ModelStreamEvent | None:
    et = _uget(ev, "type", "")
    if et in ("response.output_text.delta", "response.output_text.stream"):
        text = str(_uget(ev, "delta", "") or _uget(ev, "text", ""))
        if not text:
            return None
        return ModelStreamEvent(
            type="content_block_delta",
            delta=ModelDelta(type="text_delta", text=text),
        )
    if et in ("response.output_item.added", "response.output_text.added"):
        item = _uget(ev, "item", {})
        if _uget(item, "type", "") in ("message", "output_text", "text"):
            return ModelStreamEvent(
                type="content_block_start",
                content_block=ModelContentBlock(type="text", id=str(_uget(item, "id", "text-0"))),
            )
        if _uget(item, "type", "") in ("function_call", "tool_call"):
            return ModelStreamEvent(
                type="content_block_start",
                content_block=ModelContentBlock(
                    type="tool_use",
                    id=str(_uget(item, "call_id", _uget(item, "id", "tc-0"))),
                    name=str(_uget(item, "name", "")),
                ),
            )
    if et in ("response.function_call_arguments.delta",):
        delta = str(_uget(ev, "delta", ""))
        if not delta:
            return None
        return ModelStreamEvent(
            type="content_block_delta",
            delta=ModelDelta(type="input_json_delta", partial_json=delta),
        )
    if et in ("response.completed",):
        response = _uget(ev, "response", {})
        usage = _uget(response, "usage", None)
        finish_reason = str(_uget(response, "status", "") or "completed")
        stop_reason = "end_turn"
        if finish_reason in ("max_output_tokens", "incomplete"):
            stop_reason = "max_tokens"
        return ModelStreamEvent(
            type="message_delta",
            delta=ModelDelta(type="message_delta", stop_reason=stop_reason),
            usage=ModelUsage(
                input_tokens=int(_uget(usage, "input_tokens", 0) or 0),
                output_tokens=int(_uget(usage, "output_tokens", 0) or 0),
            ) if usage else None,
        )
    return None


def _oai_completion_to_events(completion: Any) -> list[ModelStreamEvent]:
    """Convert an OpenAI ChatCompletion into normalised ModelStreamEvents."""
    events: list[ModelStreamEvent] = []
    choices = _uget(completion, "choices", []) or []
    choice = choices[0] if choices else None
    if not choice:
        return events

    msg = _uget(choice, "message", {}) or {}
    usage = _uget(completion, "usage", None)

    # Text content
    msg_content = _extract_oai_content_text(_uget(msg, "content", ""))
    if msg_content:
        text_id = "text-0"
        events.append(ModelStreamEvent(
            type="content_block_start",
            content_block=ModelContentBlock(type="text", id=text_id),
        ))
        events.append(ModelStreamEvent(
            type="content_block_delta",
            delta=ModelDelta(type="text_delta", text=_stringify_content(msg_content)),
        ))
        events.append(ModelStreamEvent(type="content_block_stop"))

    # Tool calls
    for tc in (_uget(msg, "tool_calls", None) or []):
        fn = _uget(tc, "function", None)
        if not fn:
            continue
        tool_input_raw = _uget(fn, "arguments", "") or "{}"
        events.append(ModelStreamEvent(
            type="content_block_start",
            content_block=ModelContentBlock(
                type="tool_use",
                id=str(_uget(tc, "id", "")),
                name=str(_uget(fn, "name", "")),
            ),
        ))
        events.append(ModelStreamEvent(
            type="content_block_delta",
            delta=ModelDelta(type="input_json_delta", partial_json=tool_input_raw),
        ))
        events.append(ModelStreamEvent(type="content_block_stop"))

    # Stop reason + usage
    finish_reason = _uget(choice, "finish_reason", "stop") or "stop"
    if finish_reason == "tool_calls":
        stop_reason = "tool_use"
    elif finish_reason == "length":
        stop_reason = "max_tokens"
    else:
        stop_reason = "end_turn"
    events.append(ModelStreamEvent(
        type="message_delta",
        delta=ModelDelta(type="message_delta", stop_reason=stop_reason),
        usage=ModelUsage(
            input_tokens=int(_uget(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(_uget(usage, "completion_tokens", 0) or 0),
        ) if usage else None,
    ))
    return events


# ---------------------------------------------------------------------------
# LiteLLM gateway provider
# ---------------------------------------------------------------------------


class LiteLLMProvider:
    """
    Dedicated LiteLLM gateway adapter.

    Unlike the generic OpenAI-compatible adapter, this path treats LiteLLM as a
    first-class proxy with centralized timeout, retries, safe-input
    normalization, and streaming fallback to non-streaming completion.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str | None = None,
        *,
        timeout: float = 900.0,
        max_retries: int = 3,
        client_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._api_key = api_key or "sk-litellm"
        self._base_url = (base_url or "http://localhost:4000/v1").rstrip("/")
        self._timeout = float(timeout)
        self._max_retries = max(0, int(max_retries))
        self._client_factory = client_factory

    def stream_messages(
        self,
        *,
        model: str,
        system: str,
        messages: list[JsonObject],
        tools: list[JsonObject],
        max_tokens: int,
        effort: str | None = None,
    ) -> ModelStream:
        oai_messages = _to_oai_messages(system, messages)
        oai_tools = [_to_oai_tool(t) for t in tools] if tools else None
        return _LiteLLMStream(
            self,
            model=model,
            messages=oai_messages,
            tools=oai_tools,
            max_tokens=max_tokens,
        )

    async def complete_message(
        self,
        *,
        model: str,
        system: str,
        messages: list[JsonObject],
        max_tokens: int,
    ) -> str:
        oai_messages = _to_oai_messages(system, messages)
        payload = await self._chat_completion_request(
            _build_litellm_chat_body(
                model=model,
                messages=oai_messages,
                tools=None,
                max_tokens=max_tokens,
                stream=False,
            )
        )
        choices = _uget(payload, "choices", []) or []
        choice = choices[0] if choices else {}
        message = _uget(choice, "message", {}) or {}
        return _extract_oai_content_text(_uget(message, "content", ""))

    async def _chat_completion_request(self, body: JsonObject) -> JsonObject:
        url = f"{self._base_url}/chat/completions"
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                async with self._make_client() as client:
                    response = await client.post(url, headers=self._headers(), json=body)
                    response.raise_for_status()
                    return response.json()
            except Exception as exc:
                last_exc = exc
                if attempt >= self._max_retries or not _is_retryable_litellm_exception(exc):
                    raise
                await asyncio.sleep(1.5 * (attempt + 1))
        raise RuntimeError("LiteLLM completion failed without an exception") from last_exc

    async def _stream_chat_completion(self, body: JsonObject) -> tuple[list[ModelStreamEvent], dict[str, Any]]:
        url = f"{self._base_url}/chat/completions"
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                async with self._make_client() as client:
                    async with client.stream("POST", url, headers=self._headers(), json=body) as response:
                        response.raise_for_status()
                        chunks: list[JsonObject] = []
                        async for line in response.aiter_lines():
                            if not line:
                                continue
                            stripped = line.strip()
                            if not stripped or stripped.startswith(":") or not stripped.startswith("data:"):
                                continue
                            data = stripped[5:].strip()
                            if not data:
                                continue
                            if data == "[DONE]":
                                break
                            try:
                                chunks.append(json.loads(data))
                            except json.JSONDecodeError:
                                logger.warning("Ignoring malformed LiteLLM stream chunk: %s", data[:200])
                        return _litellm_chunks_to_events(chunks)
            except Exception as exc:
                last_exc = exc
                if attempt >= self._max_retries or not _is_retryable_litellm_exception(exc):
                    raise
                await asyncio.sleep(1.5 * (attempt + 1))
        raise RuntimeError("LiteLLM streaming failed without an exception") from last_exc

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _make_client(self) -> Any:
        if self._client_factory is not None:
            return self._client_factory()
        try:
            import httpx  # type: ignore[import]
        except ImportError:
            raise RuntimeError("httpx is required for LiteLLM gateway integration: pip install httpx")
        return httpx.AsyncClient(timeout=self._timeout)


class _LiteLLMStream:
    def __init__(self, provider: LiteLLMProvider, *, model: str, messages: list, tools: list | None, max_tokens: int) -> None:
        self._provider = provider
        self._model = model
        self._messages = messages
        self._tools = tools
        self._max_tokens = max_tokens
        self._events: list[ModelStreamEvent] = []
        self._idx = 0
        self._final: Any = None

    async def __aenter__(self) -> "_LiteLLMStream":
        body = _build_litellm_chat_body(
            model=self._model,
            messages=self._messages,
            tools=self._tools,
            max_tokens=self._max_tokens,
            stream=True,
        )
        try:
            self._events, self._final = await self._provider._stream_chat_completion(body)
        except Exception as exc:
            logger.warning("LiteLLM streaming failed; falling back to non-streaming completion: %s", exc)
            payload = await self._provider._chat_completion_request(
                _build_litellm_chat_body(
                    model=self._model,
                    messages=self._messages,
                    tools=self._tools,
                    max_tokens=self._max_tokens,
                    stream=False,
                )
            )
            self._events = _oai_completion_to_events(payload)
            choices = _uget(payload, "choices", []) or []
            choice = choices[0] if choices else {}
            final_stop_reason = "end_turn"
            if self._events and self._events[-1].delta is not None:
                final_stop_reason = self._events[-1].delta.stop_reason or "end_turn"
            self._final = {
                "finish_reason": _uget(choice, "finish_reason", "stop") or "stop",
                "stop_reason": final_stop_reason,
                "usage": _uget(payload, "usage", None),
            }
        return self

    async def __aexit__(self, *args) -> None:
        return None

    def __aiter__(self):
        return self

    async def __anext__(self) -> ModelStreamEvent:
        if self._idx >= len(self._events):
            raise StopAsyncIteration
        ev = self._events[self._idx]
        self._idx += 1
        return ev

    async def get_final_message(self) -> Any:
        return self._final


def _litellm_chunks_to_events(chunks: list[JsonObject]) -> tuple[list[ModelStreamEvent], dict[str, Any]]:
    events: list[ModelStreamEvent] = []
    accumulated_text: dict[int, str] = {}
    accumulated_tool_calls: dict[int, dict[str, str]] = {}
    block_order: list[tuple[str, int]] = []
    finish_reason = None
    usage = None

    for chunk in chunks:
        choices = _uget(chunk, "choices", []) or []
        if not choices:
            usage = _uget(chunk, "usage", None) or usage
            continue
        choice = choices[0]
        finish_reason = _uget(choice, "finish_reason", None) or finish_reason
        delta = _uget(choice, "delta", {}) or {}
        usage = _uget(chunk, "usage", None) or usage

        content = _uget(delta, "content", None)
        if content:
            idx = 0
            if idx not in accumulated_text:
                accumulated_text[idx] = ""
                block_order.append(("text", idx))
                events.append(ModelStreamEvent(
                    type="content_block_start",
                    content_block=ModelContentBlock(type="text", id=f"text-{idx}"),
                ))
            accumulated_text[idx] += str(content)
            events.append(ModelStreamEvent(
                type="content_block_delta",
                delta=ModelDelta(type="text_delta", text=str(content)),
            ))

        for tc_delta in (_uget(delta, "tool_calls", None) or []):
            tc_idx = int(_uget(tc_delta, "index", 0) or 0)
            fn = _uget(tc_delta, "function", {}) or {}
            existing = accumulated_tool_calls.get(tc_idx)
            tc_id = str(_uget(tc_delta, "id", "") or (existing["id"] if existing else f"tc-{tc_idx}"))
            tc_name = str(_uget(fn, "name", "") or (existing["name"] if existing else ""))
            if existing is None:
                accumulated_tool_calls[tc_idx] = {"id": tc_id, "name": tc_name, "args": ""}
                block_order.append(("tool_use", tc_idx))
                events.append(ModelStreamEvent(
                    type="content_block_start",
                    content_block=ModelContentBlock(type="tool_use", id=tc_id, name=tc_name),
                ))
            else:
                old_id = existing["id"]
                if tc_id and tc_id != old_id:
                    existing["id"] = tc_id
                    for ev in events:
                        if (
                            ev.type == "content_block_start"
                            and ev.content_block is not None
                            and ev.content_block.type == "tool_use"
                            and ev.content_block.id == old_id
                        ):
                            ev.content_block.id = tc_id
                            break
                if tc_name and tc_name != existing["name"]:
                    existing["name"] = tc_name
                    for ev in events:
                        if (
                            ev.type == "content_block_start"
                            and ev.content_block is not None
                            and ev.content_block.type == "tool_use"
                            and ev.content_block.id == existing["id"]
                        ):
                            ev.content_block.name = tc_name
                            break
            args_chunk = str(_uget(fn, "arguments", "") or "")
            if args_chunk:
                accumulated_tool_calls[tc_idx]["args"] += args_chunk
                events.append(ModelStreamEvent(
                    type="content_block_delta",
                    delta=ModelDelta(type="input_json_delta", partial_json=args_chunk),
                ))

    for _block_type, _idx in block_order:
        events.append(ModelStreamEvent(type="content_block_stop"))

    if finish_reason == "tool_calls" or (
        accumulated_tool_calls and finish_reason in (None, "", "stop")
    ):
        stop_reason = "tool_use"
    elif finish_reason == "length":
        stop_reason = "max_tokens"
    else:
        stop_reason = "end_turn"

    events.append(ModelStreamEvent(
        type="message_delta",
        delta=ModelDelta(type="message_delta", stop_reason=stop_reason),
        usage=ModelUsage(
            input_tokens=int(_uget(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(_uget(usage, "completion_tokens", 0) or 0),
        ) if usage else None,
    ))

    final = {
        "finish_reason": finish_reason,
        "stop_reason": stop_reason,
        "usage": usage,
    }
    return events, final


# ---------------------------------------------------------------------------
# Fake / deterministic provider (for tests)
# ---------------------------------------------------------------------------


@dataclass
class FakeTurn:
    """One scripted model response for the fake provider."""
    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str = "end_turn"


class FakeProvider:
    """
    Deterministic in-process provider for tests.

    Usage::

        provider = FakeProvider([
            FakeTurn(text="Hello!"),
            FakeTurn(tool_calls=[{"name": "shell", "id": "tc1", "input": {"command": "ls"}}]),
            FakeTurn(text="Done."),
        ])
        # Pass to agent loop or test harness
    """

    def __init__(self, turns: list[FakeTurn]) -> None:
        self._turns = list(turns)
        self._index = 0
        self.calls: list[dict[str, Any]] = []  # recorded calls for assertions

    def stream_messages(
        self,
        *,
        model: str,
        system: str,
        messages: list[JsonObject],
        tools: list[JsonObject],
        max_tokens: int,
        effort: str | None = None,
    ) -> ModelStream:
        turn = self._turns[self._index] if self._index < len(self._turns) else FakeTurn(text="[Fake: no more turns]")
        self._index += 1
        self.calls.append({"model": model, "messages": messages, "tools": tools})
        return _FakeStream(turn)

    async def complete_message(
        self,
        *,
        model: str,
        system: str,
        messages: list[JsonObject],
        max_tokens: int,
    ) -> str:
        turn = self._turns[self._index] if self._index < len(self._turns) else FakeTurn(text="")
        self._index += 1
        return turn.text

    def reset(self) -> None:
        self._index = 0
        self.calls.clear()


class _FakeStream:
    def __init__(self, turn: FakeTurn) -> None:
        self._events = list(_fake_turn_to_events(turn))
        self._idx = 0
        self._turn = turn

    async def __aenter__(self) -> "_FakeStream":
        return self

    async def __aexit__(self, *args) -> None:
        pass

    def __aiter__(self): return self

    async def __anext__(self) -> ModelStreamEvent:
        if self._idx >= len(self._events):
            raise StopAsyncIteration
        ev = self._events[self._idx]
        self._idx += 1
        await asyncio.sleep(0)  # yield to event loop
        return ev

    async def get_final_message(self) -> Any:
        return self._turn


def _fake_turn_to_events(turn: FakeTurn) -> list[ModelStreamEvent]:
    events: list[ModelStreamEvent] = []
    if turn.text:
        events.append(ModelStreamEvent(
            type="content_block_start",
            content_block=ModelContentBlock(type="text"),
        ))
        events.append(ModelStreamEvent(
            type="content_block_delta",
            delta=ModelDelta(type="text_delta", text=turn.text),
        ))
        events.append(ModelStreamEvent(type="content_block_stop"))
    for tc in turn.tool_calls:
        events.append(ModelStreamEvent(
            type="content_block_start",
            content_block=ModelContentBlock(type="tool_use", id=tc.get("id", "fake-id"), name=tc.get("name", "")),
        ))
        events.append(ModelStreamEvent(
            type="content_block_delta",
            delta=ModelDelta(type="input_json_delta", partial_json=json.dumps(tc.get("input", {}))),
        ))
        events.append(ModelStreamEvent(type="content_block_stop"))
    events.append(ModelStreamEvent(
        type="message_delta",
        delta=ModelDelta(type="message_delta", stop_reason=turn.stop_reason),
        usage=ModelUsage(input_tokens=100, output_tokens=50),
    ))
    return events


# ---------------------------------------------------------------------------
# Unsupported placeholder
# ---------------------------------------------------------------------------


class UnsupportedProvider:
    def __init__(self, name: str) -> None:
        self._name = name

    def stream_messages(self, **_) -> ModelStream:  # type: ignore[override]
        raise RuntimeError(f"Provider {self._name!r} is not implemented. Add an adapter in model_providers.py.")

    async def complete_message(self, **_) -> str:  # type: ignore[override]
        raise RuntimeError(f"Provider {self._name!r} is not implemented.")


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def get_model_provider(name: str | None = None) -> Any:
    from ..config import get_settings
    settings = get_settings()
    provider_name = (name or settings.cinder_model_provider).strip().lower()

    if provider_name == "anthropic":
        return AnthropicProvider(settings.anthropic_api_key)

    if provider_name in ("openai",):
        return OpenAIProvider(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            api_mode=getattr(settings, "openai_api_mode", "chat_completions"),
        )

    if provider_name in ("openai-compatible", "openai_compatible"):
        return OpenAIProvider(
            api_key=settings.openai_api_key or "local",
            base_url=settings.openai_base_url,
            api_mode=getattr(settings, "openai_api_mode", "chat_completions"),
        )

    if provider_name == "ollama":
        return OpenAIProvider(
            api_key="ollama",
            base_url=getattr(settings, "ollama_base_url", None) or "http://localhost:11434/v1",
            api_mode=getattr(settings, "openai_api_mode", "chat_completions"),
        )

    if provider_name == "lmstudio":
        return OpenAIProvider(
            api_key="lmstudio",
            base_url=getattr(settings, "lmstudio_base_url", None) or "http://localhost:1234/v1",
            api_mode=getattr(settings, "openai_api_mode", "chat_completions"),
        )

    if provider_name in ("litellm", "litellm-proxy", "litellm_proxy"):
        api_mode = getattr(settings, "litellm_api_mode", "chat_completions")
        if (api_mode or "chat_completions").strip().lower() != "chat_completions":
            logger.warning(
                "LiteLLM gateway documentation is aligned to chat_completions; "
                "falling back to the generic OpenAI-compatible client for api_mode=%s",
                api_mode,
            )
            return OpenAIProvider(
                api_key=getattr(settings, "litellm_api_key", None) or "sk-litellm",
                base_url=getattr(settings, "litellm_base_url", None) or "http://localhost:4000/v1",
                api_mode=api_mode,
            )
        return LiteLLMProvider(
            api_key=getattr(settings, "litellm_api_key", None) or "sk-litellm",
            base_url=getattr(settings, "litellm_base_url", None) or "http://localhost:4000/v1",
            timeout=float(getattr(settings, "litellm_timeout", 900.0) or 900.0),
            max_retries=int(getattr(settings, "litellm_max_retries", 3) or 3),
        )

    if provider_name == "fake":
        tool_calls = _configured_fake_tool_calls(getattr(settings, "cinder_fake_tool_json", ""))
        return FakeProvider([
            FakeTurn(
                text=getattr(settings, "cinder_fake_response_text", "[Fake provider: no turns configured]"),
                tool_calls=tool_calls,
                stop_reason="tool_use" if tool_calls else "end_turn",
            )
        ])

    return UnsupportedProvider(provider_name)


def _configured_fake_tool_calls(raw: str) -> list[dict[str, Any]]:
    if not raw.strip():
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.warning("Invalid CINDER_FAKE_TOOL_JSON: %s", exc)
        return []
    if isinstance(parsed, dict):
        return [parsed]
    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, dict)]
    logger.warning("CINDER_FAKE_TOOL_JSON must be a JSON object or array of objects")
    return []
