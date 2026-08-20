from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from app.core.model_providers import (
    FakeProvider,
    FakeTurn,
    LiteLLMProvider,
    _OpenAIStream,
    _norm_oai_responses_event,
    _configured_fake_tool_calls,
    _to_oai_messages,
)


class OpenAIMessageConversionTests(unittest.TestCase):
    def test_converts_tool_call_and_tool_result_blocks(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "I will inspect the repo."},
                    {
                        "type": "tool_use",
                        "id": "call-1",
                        "name": "shell",
                        "input": {"command": "pwd"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call-1",
                        "content": "D:/repo",
                    }
                ],
            },
        ]

        converted = _to_oai_messages("system prompt", messages)

        self.assertEqual(converted[0], {"role": "system", "content": "system prompt"})
        self.assertEqual(converted[1]["role"], "assistant")
        self.assertEqual(converted[1]["tool_calls"][0]["id"], "call-1")
        self.assertEqual(converted[1]["tool_calls"][0]["function"]["name"], "shell")
        self.assertEqual(converted[2], {
            "role": "tool",
            "tool_call_id": "call-1",
            "content": "D:/repo",
        })


class FakeProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_fake_provider_streams_text_and_tool_call(self) -> None:
        provider = FakeProvider([
            FakeTurn(
                text="Checking.",
                tool_calls=[{
                    "id": "fake-shell",
                    "name": "shell",
                    "input": {"command": "pwd"},
                }],
                stop_reason="tool_use",
            )
        ])

        async with provider.stream_messages(
            model="fake",
            system="",
            messages=[],
            tools=[],
            max_tokens=100,
        ) as stream:
            events = [event async for event in stream]

        self.assertEqual(events[0].type, "content_block_start")
        self.assertEqual(events[1].delta.text, "Checking.")
        self.assertEqual(events[3].content_block.type, "tool_use")
        self.assertEqual(events[-1].delta.stop_reason, "tool_use")

    async def test_fake_provider_golden_event_sequence_for_text_and_two_tools(self) -> None:
        provider = FakeProvider([
            FakeTurn(
                text="A",
                tool_calls=[
                    {"id": "tc-1", "name": "shell", "input": {"command": "pwd"}},
                    {"id": "tc-2", "name": "apply_patch", "input": {"patch": "*** Begin Patch\n*** End Patch"}},
                ],
                stop_reason="tool_use",
            )
        ])
        async with provider.stream_messages(
            model="fake",
            system="",
            messages=[],
            tools=[],
            max_tokens=100,
        ) as stream:
            events = [event async for event in stream]
            final = await stream.get_final_message()

        self.assertEqual(
            [e.type for e in events],
            [
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
            ],
        )
        self.assertEqual(final.stop_reason, "tool_use")

    async def test_fake_provider_preserves_nonstandard_stop_reason(self) -> None:
        provider = FakeProvider([FakeTurn(text="done", stop_reason="stop")])
        async with provider.stream_messages(
            model="fake",
            system="",
            messages=[],
            tools=[],
            max_tokens=100,
        ) as stream:
            events = [event async for event in stream]
        self.assertEqual(events[-1].delta.stop_reason, "stop")


class OpenAIStreamingParityTests(unittest.IsolatedAsyncioTestCase):
    async def test_openai_stream_preserves_block_open_order_for_stops(self) -> None:
        class _Fn:
            def __init__(self, name: str = "", arguments: str = "") -> None:
                self.name = name
                self.arguments = arguments

        class _ToolCallDelta:
            def __init__(self, index: int, tc_id: str, name: str, args: str) -> None:
                self.index = index
                self.id = tc_id
                self.function = _Fn(name=name, arguments=args)

        class _Delta:
            def __init__(self, content: str | None = None, tool_calls: list | None = None) -> None:
                self.content = content
                self.tool_calls = tool_calls or []

        class _Choice:
            def __init__(self, delta, finish_reason=None) -> None:
                self.delta = delta
                self.finish_reason = finish_reason

        class _Usage:
            prompt_tokens = 5
            completion_tokens = 7

        class _Chunk:
            def __init__(self, choices, usage=None) -> None:
                self.choices = choices
                self.usage = usage

        class _FakeStreamCtx:
            def __init__(self, chunks) -> None:
                self._chunks = chunks

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return None

            def __aiter__(self):
                self._i = 0
                return self

            async def __anext__(self):
                if self._i >= len(self._chunks):
                    raise StopAsyncIteration
                c = self._chunks[self._i]
                self._i += 1
                return c

        class _FakeClient:
            class _Chat:
                class _Completions:
                    def __init__(self, chunks) -> None:
                        self._chunks = chunks

                    async def create(self, **kwargs):
                        return _FakeStreamCtx(self._chunks)

                def __init__(self, chunks) -> None:
                    self.completions = self._Completions(chunks)

            def __init__(self, chunks) -> None:
                self.chat = self._Chat(chunks)

        chunks = [
            _Chunk([_Choice(_Delta(content="Hello"))]),
            _Chunk([_Choice(_Delta(tool_calls=[_ToolCallDelta(0, "tc-1", "shell", '{"command":"pwd"}')]))]),
            _Chunk([_Choice(_Delta(), finish_reason="tool_calls")], usage=_Usage()),
        ]
        stream = _OpenAIStream(
            _FakeClient(chunks),
            model="gpt-test",
            messages=[],
            tools=[],
            max_tokens=128,
        )
        async with stream as s:
            events = [event async for event in s]
            final = await s.get_final_message()

        # text start then tool start => stop order must match open order
        event_types = [e.type for e in events]
        self.assertEqual(
            event_types,
            [
                "content_block_start",
                "content_block_delta",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_stop",
                "message_delta",
            ],
        )
        self.assertEqual(final["stop_reason"], "tool_use")
        self.assertEqual(final["finish_reason"], "tool_calls")

    async def test_openai_stream_late_tool_metadata_from_proxy(self) -> None:
        class _Fn:
            def __init__(self, name: str = "", arguments: str = "") -> None:
                self.name = name
                self.arguments = arguments

        class _ToolCallDelta:
            def __init__(self, index: int, tc_id: str | None, name: str, args: str) -> None:
                self.index = index
                self.id = tc_id
                self.function = _Fn(name=name, arguments=args)

        class _Delta:
            def __init__(self, content=None, tool_calls=None) -> None:
                self.content = content
                self.tool_calls = tool_calls or []

        class _Choice:
            def __init__(self, delta, finish_reason=None) -> None:
                self.delta = delta
                self.finish_reason = finish_reason

        class _Chunk:
            def __init__(self, choices, usage=None) -> None:
                self.choices = choices
                self.usage = usage

        class _FakeStreamCtx:
            def __init__(self, chunks) -> None:
                self._chunks = chunks

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return None

            def __aiter__(self):
                self._i = 0
                return self

            async def __anext__(self):
                if self._i >= len(self._chunks):
                    raise StopAsyncIteration
                c = self._chunks[self._i]
                self._i += 1
                return c

        class _FakeClient:
            class _Chat:
                class _Completions:
                    def __init__(self, chunks) -> None:
                        self._chunks = chunks

                    async def create(self, **kwargs):
                        return _FakeStreamCtx(self._chunks)

                def __init__(self, chunks) -> None:
                    self.completions = self._Completions(chunks)

            def __init__(self, chunks) -> None:
                self.chat = self._Chat(chunks)

        # Emulates LiteLLM-like delayed id/name arrival.
        chunks = [
            _Chunk([_Choice(_Delta(tool_calls=[_ToolCallDelta(0, None, "", "")]))]),
            _Chunk([_Choice(_Delta(tool_calls=[_ToolCallDelta(0, "call-real", "shell", '{"command":"pwd"}')]))]),
            _Chunk([_Choice(_Delta(), finish_reason="stop")]),
        ]
        stream = _OpenAIStream(
            _FakeClient(chunks),
            model="gpt-test",
            messages=[],
            tools=[],
            max_tokens=128,
        )
        async with stream as s:
            events = [event async for event in s]
            final = await s.get_final_message()

        starts = [e for e in events if e.type == "content_block_start"]
        self.assertEqual(starts[0].content_block.id, "call-real")
        self.assertEqual(starts[0].content_block.name, "shell")
        self.assertEqual(final["stop_reason"], "tool_use")

    async def test_openai_stream_usage_only_trailing_chunk_with_dict_usage(self) -> None:
        class _Delta:
            def __init__(self, content=None, tool_calls=None) -> None:
                self.content = content
                self.tool_calls = tool_calls or []

        class _Choice:
            def __init__(self, delta, finish_reason=None) -> None:
                self.delta = delta
                self.finish_reason = finish_reason

        class _Chunk:
            def __init__(self, choices, usage=None) -> None:
                self.choices = choices
                self.usage = usage

        class _FakeStreamCtx:
            def __init__(self, chunks) -> None:
                self._chunks = chunks

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return None

            def __aiter__(self):
                self._i = 0
                return self

            async def __anext__(self):
                if self._i >= len(self._chunks):
                    raise StopAsyncIteration
                c = self._chunks[self._i]
                self._i += 1
                return c

        class _FakeClient:
            class _Chat:
                class _Completions:
                    def __init__(self, chunks) -> None:
                        self._chunks = chunks

                    async def create(self, **kwargs):
                        return _FakeStreamCtx(self._chunks)

                def __init__(self, chunks) -> None:
                    self.completions = self._Completions(chunks)

            def __init__(self, chunks) -> None:
                self.chat = self._Chat(chunks)

        chunks = [
            _Chunk([_Choice(_Delta(content="ok"), finish_reason="stop")]),
            _Chunk([], usage={"prompt_tokens": 11, "completion_tokens": 13}),
        ]
        stream = _OpenAIStream(
            _FakeClient(chunks),
            model="gpt-test",
            messages=[],
            tools=[],
            max_tokens=128,
        )
        async with stream as s:
            events = [event async for event in s]

        self.assertEqual(events[-1].type, "message_delta")
        self.assertEqual(events[-1].delta.stop_reason, "end_turn")
        self.assertEqual(events[-1].usage.input_tokens, 11)
        self.assertEqual(events[-1].usage.output_tokens, 13)

    async def test_openai_stream_empty_deltas_and_length_finish_reason(self) -> None:
        class _Delta:
            def __init__(self, content=None, tool_calls=None) -> None:
                self.content = content
                self.tool_calls = tool_calls or []

        class _Choice:
            def __init__(self, delta, finish_reason=None) -> None:
                self.delta = delta
                self.finish_reason = finish_reason

        class _Chunk:
            def __init__(self, choices, usage=None) -> None:
                self.choices = choices
                self.usage = usage

        class _Usage:
            prompt_tokens = 2
            completion_tokens = 0

        class _FakeStreamCtx:
            def __init__(self, chunks) -> None:
                self._chunks = chunks

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return None

            def __aiter__(self):
                self._i = 0
                return self

            async def __anext__(self):
                if self._i >= len(self._chunks):
                    raise StopAsyncIteration
                c = self._chunks[self._i]
                self._i += 1
                return c

        class _FakeClient:
            class _Chat:
                class _Completions:
                    def __init__(self, chunks) -> None:
                        self._chunks = chunks

                    async def create(self, **kwargs):
                        return _FakeStreamCtx(self._chunks)

                def __init__(self, chunks) -> None:
                    self.completions = self._Completions(chunks)

            def __init__(self, chunks) -> None:
                self.chat = self._Chat(chunks)

        chunks = [
            _Chunk([_Choice(_Delta(content=None, tool_calls=[]), finish_reason=None)]),
            _Chunk([_Choice(_Delta(content=None, tool_calls=[]), finish_reason="length")], usage=_Usage()),
        ]
        stream = _OpenAIStream(
            _FakeClient(chunks),
            model="gpt-test",
            messages=[],
            tools=[],
            max_tokens=1,
        )
        async with stream as s:
            events = [event async for event in s]
            final = await s.get_final_message()

        # No content/tool blocks expected; still must produce terminal message delta.
        self.assertEqual([e.type for e in events], ["message_delta"])
        self.assertEqual(events[-1].delta.stop_reason, "max_tokens")
        self.assertEqual(events[-1].usage.input_tokens, 2)
        self.assertEqual(events[-1].usage.output_tokens, 0)
        self.assertEqual(final["finish_reason"], "length")

    def test_responses_event_normalizer_text_and_tool_and_completed(self) -> None:
        text_added = {"type": "response.output_item.added", "item": {"type": "message", "id": "m1"}}
        text_delta = {"type": "response.output_text.delta", "delta": "hello"}
        tool_added = {
            "type": "response.output_item.added",
            "item": {"type": "function_call", "call_id": "c1", "name": "shell"},
        }
        tool_delta = {"type": "response.function_call_arguments.delta", "delta": '{"command":"pwd"}'}
        completed = {
            "type": "response.completed",
            "response": {"status": "completed", "usage": {"input_tokens": 3, "output_tokens": 5}},
        }
        ev1 = _norm_oai_responses_event(text_added)
        ev2 = _norm_oai_responses_event(text_delta)
        ev3 = _norm_oai_responses_event(tool_added)
        ev4 = _norm_oai_responses_event(tool_delta)
        ev5 = _norm_oai_responses_event(completed)
        self.assertEqual(ev1.type, "content_block_start")
        self.assertEqual(ev2.delta.text, "hello")
        self.assertEqual(ev3.content_block.type, "tool_use")
        self.assertEqual(ev4.delta.partial_json, '{"command":"pwd"}')
        self.assertEqual(ev5.type, "message_delta")
        self.assertEqual(ev5.usage.input_tokens, 3)
        self.assertEqual(ev5.usage.output_tokens, 5)

    def test_configured_fake_tool_json_accepts_object_or_array(self) -> None:
        one = _configured_fake_tool_calls('{"name":"shell","input":{"command":"pwd"}}')
        many = _configured_fake_tool_calls('[{"name":"shell"},{"name":"apply_patch"}]')
        with self.assertLogs("app.core.model_providers", level="WARNING"):
            invalid = _configured_fake_tool_calls('not json')

        self.assertEqual(one[0]["name"], "shell")
        self.assertEqual([item["name"] for item in many], ["shell", "apply_patch"])
        self.assertEqual(invalid, [])


class LiteLLMProviderTests(unittest.IsolatedAsyncioTestCase):
    class _TransientGatewayError(Exception):
        pass

    class _FakeResponse:
        def __init__(self, *, status_code: int = 200, json_data=None, raise_error: Exception | None = None):
            self.status_code = status_code
            self._json_data = json_data or {}
            self._raise_error = raise_error

        def raise_for_status(self) -> None:
            if self._raise_error is not None:
                raise self._raise_error

        def json(self):
            return self._json_data

    class _FakeStreamResponse:
        def __init__(self, *, lines=None, raise_on_enter: Exception | None = None):
            self._lines = list(lines or [])
            self._raise_on_enter = raise_on_enter

        async def __aenter__(self):
            if self._raise_on_enter is not None:
                raise self._raise_on_enter
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        def raise_for_status(self) -> None:
            return None

        async def aiter_lines(self):
            for line in self._lines:
                yield line

    class _FakeClient:
        def __init__(self, *, post_responses=None, stream_responses=None) -> None:
            self.post_responses = list(post_responses or [])
            self.stream_responses = list(stream_responses or [])
            self.post_calls = []
            self.stream_calls = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        async def post(self, url, *, headers=None, json=None):
            self.post_calls.append({"url": url, "headers": headers, "json": json})
            response = self.post_responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response

        def stream(self, method, url, *, headers=None, json=None):
            self.stream_calls.append({"method": method, "url": url, "headers": headers, "json": json})
            response = self.stream_responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response

    async def test_complete_message_retries_transient_gateway_errors(self) -> None:
        client = self._FakeClient(
            post_responses=[
                self._FakeResponse(raise_error=self._TransientGatewayError("retry me")),
                self._FakeResponse(
                    json_data={
                        "choices": [
                            {"message": {"content": "all good"}}
                        ]
                    }
                ),
            ]
        )
        provider = LiteLLMProvider(
            api_key="sk-test",
            base_url="http://litellm.test/v1",
            timeout=1,
            max_retries=1,
            client_factory=lambda: client,
        )

        with (
            patch("app.core.model_providers.asyncio.sleep", new=AsyncMock()) as sleep_mock,
            patch(
                "app.core.model_providers._is_retryable_litellm_exception",
                side_effect=lambda exc: isinstance(exc, self._TransientGatewayError),
            ),
        ):
            text = await provider.complete_message(
                model="gateway-model",
                system="",
                messages=[{"role": "user", "content": "hello"}],
                max_tokens=128,
            )

        self.assertEqual(text, "all good")
        self.assertEqual(len(client.post_calls), 2)
        sleep_mock.assert_awaited_once()

    async def test_complete_message_normalizes_blank_user_input(self) -> None:
        client = self._FakeClient(
            post_responses=[
                self._FakeResponse(
                    json_data={
                        "choices": [
                            {"message": {"content": "normalized"}}
                        ]
                    }
                )
            ]
        )
        provider = LiteLLMProvider(
            api_key="sk-test",
            base_url="http://litellm.test/v1",
            client_factory=lambda: client,
        )

        await provider.complete_message(
            model="gateway-model",
            system="",
            messages=[{"role": "user", "content": "   "}],
            max_tokens=32,
        )

        sent_messages = client.post_calls[0]["json"]["messages"]
        self.assertEqual(sent_messages[0]["role"], "user")
        self.assertEqual(sent_messages[0]["content"], "Please continue...")

    async def test_stream_messages_falls_back_to_non_streaming_completion(self) -> None:
        client = self._FakeClient(
            stream_responses=[
                self._FakeStreamResponse(
                    raise_on_enter=OSError("proxy unavailable")
                )
            ],
            post_responses=[
                self._FakeResponse(
                    json_data={
                        "choices": [
                            {
                                "message": {"content": "fallback answer"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 4, "completion_tokens": 6},
                    }
                )
            ],
        )
        provider = LiteLLMProvider(
            api_key="sk-test",
            base_url="http://litellm.test/v1",
            client_factory=lambda: client,
        )

        async with provider.stream_messages(
            model="gateway-model",
            system="",
            messages=[{"role": "user", "content": "hello"}],
            tools=[],
            max_tokens=64,
        ) as stream:
            events = [event async for event in stream]
            final = await stream.get_final_message()

        self.assertEqual(
            [event.type for event in events],
            [
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
            ],
        )
        self.assertEqual(events[1].delta.text, "fallback answer")
        self.assertEqual(events[-1].usage.input_tokens, 4)
        self.assertEqual(events[-1].usage.output_tokens, 6)
        self.assertEqual(final["stop_reason"], "end_turn")
        self.assertEqual(len(client.stream_calls), 1)
        self.assertEqual(len(client.post_calls), 1)


if __name__ == "__main__":
    unittest.main()
