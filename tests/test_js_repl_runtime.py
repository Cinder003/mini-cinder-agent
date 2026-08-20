from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from app.core.agent import (
    _js_repl_state,
    _run_js_repl_reset_tool,
    _run_js_repl_tool,
)
from app.storage.memory import store


class JsReplRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        _js_repl_state.clear()
        store._turn_queues.clear()  # type: ignore[attr-defined]
        store._turns.clear()  # type: ignore[attr-defined]

    async def test_js_repl_persists_state_after_success(self) -> None:
        thread = store.create_thread(
            model="fake",
            model_provider="fake",
            cwd=".",
            approval_policy="never",
        )
        turn = store.create_turn(thread.id)
        turn_id = turn.id
        thread_id = thread.id
        store.create_event_queue(turn.id)
        with patch("app.core.agent.execute_shell", new=AsyncMock(return_value=(0, "ok", ""))):
            await _run_js_repl_tool("tool-1", {"code": "const a = 1;"}, turn_id, thread_id, ".")
            await _run_js_repl_tool("tool-2", {"code": "console.log(a);"}, turn_id, thread_id, ".")
        self.assertEqual(len(_js_repl_state.get(thread_id, [])), 2)

    async def test_js_repl_resets_on_error_by_default(self) -> None:
        thread = store.create_thread(
            model="fake",
            model_provider="fake",
            cwd=".",
            approval_policy="never",
        )
        turn = store.create_turn(thread.id)
        turn_id = turn.id
        thread_id = thread.id
        store.create_event_queue(turn.id)
        _js_repl_state[thread_id] = ["const x = 1;"]
        with patch("app.core.agent.execute_shell", new=AsyncMock(return_value=(1, "", "boom"))):
            await _run_js_repl_tool("tool-1", {"code": "bad()"}, turn_id, thread_id, ".")
        self.assertNotIn(thread_id, _js_repl_state)

    async def test_js_repl_reset_tool_clears_context(self) -> None:
        thread = store.create_thread(
            model="fake",
            model_provider="fake",
            cwd=".",
            approval_policy="never",
        )
        turn = store.create_turn(thread.id)
        turn_id = turn.id
        thread_id = thread.id
        store.create_event_queue(turn.id)
        _js_repl_state[thread_id] = ["const y = 2;"]
        await _run_js_repl_reset_tool("tool-r", {}, turn_id, thread_id)
        self.assertNotIn(thread_id, _js_repl_state)


if __name__ == "__main__":
    unittest.main()

