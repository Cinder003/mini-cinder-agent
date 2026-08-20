from __future__ import annotations

import json
import unittest
from unittest.mock import AsyncMock, patch

from app.core.agent import run_agent_turn
from app.core.agent_control import AgentStatus
from app.core.model_providers import FakeProvider, FakeTurn
from app.storage.memory import store


class AgentTurnGoldenTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        # Isolate singleton store state between tests.
        store._threads.clear()  # type: ignore[attr-defined]
        store._turns.clear()  # type: ignore[attr-defined]
        store._conversations.clear()  # type: ignore[attr-defined]
        store._turn_queues.clear()  # type: ignore[attr-defined]
        store._approval_events.clear()  # type: ignore[attr-defined]
        store._approval_decisions.clear()  # type: ignore[attr-defined]
        store._active_turn.clear()  # type: ignore[attr-defined]
        store._steer_queues.clear()  # type: ignore[attr-defined]
        store._thread_tokens.clear()  # type: ignore[attr-defined]

    async def _collect_methods(self, turn_id: str) -> list[str]:
        q = store.get_event_queue(turn_id)
        self.assertIsNotNone(q)
        methods: list[str] = []
        while True:
            payload = await q.get()  # type: ignore[union-attr]
            if payload is None:
                break
            methods.append(json.loads(payload).get("method", ""))
        return methods

    async def _collect_events(self, turn_id: str) -> list[dict[str, object]]:
        q = store.get_event_queue(turn_id)
        self.assertIsNotNone(q)
        events: list[dict[str, object]] = []
        while True:
            payload = await q.get()  # type: ignore[union-attr]
            if payload is None:
                break
            events.append(json.loads(payload))
        return events

    async def test_golden_text_only_turn_event_order(self) -> None:
        thread = store.create_thread(
            model="fake",
            model_provider="fake",
            cwd=".",
            approval_policy="never",
        )
        turn = store.create_turn(thread.id)
        store.create_event_queue(turn.id)
        store.create_steer_queue(turn.id)
        store.set_active_turn(thread.id, turn.id)

        provider = FakeProvider([FakeTurn(text="hello", stop_reason="end_turn")])
        with patch("app.core.agent.get_model_provider", return_value=provider), patch(
            "app.core.agent.create_ghost_commit", new=AsyncMock(return_value=None)
        ):
            await run_agent_turn(
                turn_id=turn.id,
                thread_id=thread.id,
                input_items=[{"type": "text", "text": "say hello"}],
                cwd=".",
                model="fake",
                model_provider="fake",
                max_tokens=256,
                personality=None,
                base_instructions=None,
                developer_instructions=None,
                approval_policy="never",
                max_loop_iterations=4,
            )

        methods = await self._collect_methods(turn.id)
        self.assertIn("turn/started", methods)
        self.assertIn("item/agentMessage/delta", methods)
        self.assertIn("turn/completed", methods)
        started_idx = methods.index("item/started")
        completed_idx = methods.index("item/completed")
        self.assertLess(started_idx, completed_idx)

    async def test_golden_tool_then_final_text_turn(self) -> None:
        thread = store.create_thread(
            model="fake",
            model_provider="fake",
            cwd=".",
            approval_policy="never",
        )
        turn = store.create_turn(thread.id)
        store.create_event_queue(turn.id)
        store.create_steer_queue(turn.id)
        store.set_active_turn(thread.id, turn.id)

        provider = FakeProvider(
            [
                FakeTurn(
                    tool_calls=[{"id": "tc-1", "name": "list_dir", "input": {"path": "."}}],
                    stop_reason="tool_use",
                ),
                FakeTurn(text="done", stop_reason="end_turn"),
            ]
        )
        with patch("app.core.agent.get_model_provider", return_value=provider), patch(
            "app.core.agent.create_ghost_commit", new=AsyncMock(return_value=None)
        ):
            await run_agent_turn(
                turn_id=turn.id,
                thread_id=thread.id,
                input_items=[{"type": "text", "text": "list files then finish"}],
                cwd=".",
                model="fake",
                model_provider="fake",
                max_tokens=256,
                personality=None,
                base_instructions=None,
                developer_instructions=None,
                approval_policy="never",
                max_loop_iterations=6,
            )

        methods = await self._collect_methods(turn.id)
        self.assertIn("turn/started", methods)
        self.assertIn("item/completed", methods)
        self.assertIn("turn/completed", methods)
        # Ensure at least one command execution item lifecycle happened.
        item_started_count = sum(1 for m in methods if m == "item/started")
        item_completed_count = sum(1 for m in methods if m == "item/completed")
        self.assertGreaterEqual(item_started_count, 2)  # tool + final text
        self.assertGreaterEqual(item_completed_count, 2)

    async def test_golden_max_tokens_continuation_adds_followup_user_message(self) -> None:
        thread = store.create_thread(
            model="fake",
            model_provider="fake",
            cwd=".",
            approval_policy="never",
        )
        turn = store.create_turn(thread.id)
        store.create_event_queue(turn.id)
        store.create_steer_queue(turn.id)
        store.set_active_turn(thread.id, turn.id)

        provider = FakeProvider(
            [
                FakeTurn(text="partial", stop_reason="max_tokens"),
                FakeTurn(text="final", stop_reason="end_turn"),
            ]
        )
        with patch("app.core.agent.get_model_provider", return_value=provider), patch(
            "app.core.agent.create_ghost_commit", new=AsyncMock(return_value=None)
        ):
            await run_agent_turn(
                turn_id=turn.id,
                thread_id=thread.id,
                input_items=[{"type": "text", "text": "generate long output"}],
                cwd=".",
                model="fake",
                model_provider="fake",
                max_tokens=4,
                personality=None,
                base_instructions=None,
                developer_instructions=None,
                approval_policy="never",
                max_loop_iterations=6,
            )

        conv = store.get_conversation(thread.id)
        # The loop should inject a continuation user message on max_tokens.
        self.assertTrue(
            any(
                m.get("role") == "user" and m.get("content") == "Continue."
                for m in conv
            )
        )

    async def test_golden_collab_lifecycle_events_for_multi_tool_turn(self) -> None:
        thread = store.create_thread(
            model="fake",
            model_provider="fake",
            cwd=".",
            approval_policy="never",
        )
        turn = store.create_turn(thread.id)
        store.create_event_queue(turn.id)
        store.create_steer_queue(turn.id)
        store.set_active_turn(thread.id, turn.id)

        provider = FakeProvider(
            [
                FakeTurn(
                    tool_calls=[
                        {
                            "id": "tc-spawn",
                            "name": "spawn_agent",
                            "input": {"task": "do work", "sub_agent_name": "coder"},
                        },
                        {
                            "id": "tc-send",
                            "name": "send_message",
                            "input": {"thread_id": "child-1", "message": "progress?"},
                        },
                        {
                            "id": "tc-wait",
                            "name": "wait_for_agent",
                            "input": {"targets": ["child-1"]},
                        },
                        {
                            "id": "tc-resume",
                            "name": "resume_agent",
                            "input": {"thread_id": "child-1"},
                        },
                        {
                            "id": "tc-close",
                            "name": "close_agent",
                            "input": {"thread_id": "child-1"},
                        },
                    ],
                    stop_reason="tool_use",
                ),
                FakeTurn(text="done", stop_reason="end_turn"),
            ]
        )

        class _DummyControl:
            async def spawn(self, role: str, instructions: str) -> str:
                return "child-1"

            def list_sub_agents(self) -> list[dict[str, str]]:
                return [{"thread_id": "child-1", "role": "coder"}]

            async def send_message_checked(self, sub_agent_thread_id: str, message: str) -> None:
                return None

            async def wait_checked(self, sub_agent_thread_id: str, timeout: float) -> str:
                return "child finished"

            async def close_sub_agent_checked(self, sub_agent_thread_id: str) -> None:
                return None

            async def resume_sub_agent_checked(self, sub_agent_thread_id: str) -> AgentStatus:
                return AgentStatus.RUNNING

        with patch("app.core.agent.get_model_provider", return_value=provider), patch(
            "app.core.agent.create_ghost_commit", new=AsyncMock(return_value=None)
        ), patch("app.core.agent_control.get_agent_control", return_value=_DummyControl()):
            await run_agent_turn(
                turn_id=turn.id,
                thread_id=thread.id,
                input_items=[{"type": "text", "text": "run collaboration flow"}],
                cwd=".",
                model="fake",
                model_provider="fake",
                max_tokens=256,
                personality=None,
                base_instructions=None,
                developer_instructions=None,
                approval_policy="never",
                max_loop_iterations=8,
            )

        events = await self._collect_events(turn.id)
        methods = [str(e.get("method", "")) for e in events]
        self.assertIn("item/subAgent/spawnBegin", methods)
        self.assertIn("item/subAgent/spawnEnd", methods)
        self.assertIn("item/subAgent/interactionBegin", methods)
        self.assertIn("item/subAgent/interactionEnd", methods)
        self.assertIn("item/subAgent/waitingBegin", methods)
        self.assertIn("item/subAgent/waitingEnd", methods)
        self.assertIn("item/subAgent/resumeBegin", methods)
        self.assertIn("item/subAgent/resumeEnd", methods)
        self.assertIn("item/subAgent/closeBegin", methods)
        self.assertIn("item/subAgent/closeEnd", methods)

        self.assertLess(methods.index("item/subAgent/spawnBegin"), methods.index("item/subAgent/spawnEnd"))
        self.assertLess(methods.index("item/subAgent/interactionBegin"), methods.index("item/subAgent/interactionEnd"))
        self.assertLess(methods.index("item/subAgent/waitingBegin"), methods.index("item/subAgent/waitingEnd"))
        self.assertLess(methods.index("item/subAgent/resumeBegin"), methods.index("item/subAgent/resumeEnd"))
        self.assertLess(methods.index("item/subAgent/closeBegin"), methods.index("item/subAgent/closeEnd"))

        status_events = [e for e in events if e.get("method") == "item/subAgent/status"]
        statuses = [str((e.get("params") or {}).get("status", "")) for e in status_events]
        self.assertIn("running", statuses)
        self.assertIn("completed", statuses)
        self.assertIn("closed", statuses)

    async def test_golden_wait_for_agent_multi_target_timeout_semantics(self) -> None:
        thread = store.create_thread(
            model="fake",
            model_provider="fake",
            cwd=".",
            approval_policy="never",
        )
        turn = store.create_turn(thread.id)
        store.create_event_queue(turn.id)
        store.create_steer_queue(turn.id)
        store.set_active_turn(thread.id, turn.id)

        provider = FakeProvider(
            [
                FakeTurn(
                    tool_calls=[
                        {
                            "id": "tc-wait",
                            "name": "wait_for_agent",
                            "input": {"targets": ["child-1", "child-2"], "timeout_ms": 10000},
                        }
                    ],
                    stop_reason="tool_use",
                ),
                FakeTurn(text="done", stop_reason="end_turn"),
            ]
        )

        class _DummyControl:
            async def wait_checked(self, sub_agent_thread_id: str, timeout: float) -> str:
                if sub_agent_thread_id == "child-2":
                    raise TimeoutError("timed out")
                return "child-1 finished"

        with patch("app.core.agent.get_model_provider", return_value=provider), patch(
            "app.core.agent.create_ghost_commit", new=AsyncMock(return_value=None)
        ), patch("app.core.agent_control.get_agent_control", return_value=_DummyControl()):
            await run_agent_turn(
                turn_id=turn.id,
                thread_id=thread.id,
                input_items=[{"type": "text", "text": "wait for two children"}],
                cwd=".",
                model="fake",
                model_provider="fake",
                max_tokens=256,
                personality=None,
                base_instructions=None,
                developer_instructions=None,
                approval_policy="never",
                max_loop_iterations=6,
            )

        events = await self._collect_events(turn.id)
        waiting_end = next(e for e in events if e.get("method") == "item/subAgent/waitingEnd")
        params = waiting_end.get("params") or {}
        self.assertEqual(params.get("status"), "running")
        self.assertEqual((params.get("statuses") or {}).get("child-1"), "completed")
        self.assertEqual((params.get("statuses") or {}).get("child-2"), "running")

    async def test_golden_wait_for_agent_multi_target_failure_semantics(self) -> None:
        thread = store.create_thread(
            model="fake",
            model_provider="fake",
            cwd=".",
            approval_policy="never",
        )
        turn = store.create_turn(thread.id)
        store.create_event_queue(turn.id)
        store.create_steer_queue(turn.id)
        store.set_active_turn(thread.id, turn.id)

        provider = FakeProvider(
            [
                FakeTurn(
                    tool_calls=[
                        {
                            "id": "tc-wait",
                            "name": "wait_for_agent",
                            "input": {"targets": ["child-ok", "child-missing"], "timeout_ms": 10000},
                        }
                    ],
                    stop_reason="tool_use",
                ),
                FakeTurn(text="done", stop_reason="end_turn"),
            ]
        )

        class _DummyControl:
            async def wait_checked(self, sub_agent_thread_id: str, timeout: float) -> str:
                if sub_agent_thread_id == "child-missing":
                    raise RuntimeError("sub-agent not found: child-missing")
                return "ok"

        with patch("app.core.agent.get_model_provider", return_value=provider), patch(
            "app.core.agent.create_ghost_commit", new=AsyncMock(return_value=None)
        ), patch("app.core.agent_control.get_agent_control", return_value=_DummyControl()):
            await run_agent_turn(
                turn_id=turn.id,
                thread_id=thread.id,
                input_items=[{"type": "text", "text": "wait with a missing child"}],
                cwd=".",
                model="fake",
                model_provider="fake",
                max_tokens=256,
                personality=None,
                base_instructions=None,
                developer_instructions=None,
                approval_policy="never",
                max_loop_iterations=6,
            )

        events = await self._collect_events(turn.id)
        waiting_end = next(e for e in events if e.get("method") == "item/subAgent/waitingEnd")
        params = waiting_end.get("params") or {}
        self.assertEqual(params.get("status"), "failed")
        self.assertEqual((params.get("statuses") or {}).get("child-ok"), "completed")
        self.assertEqual((params.get("statuses") or {}).get("child-missing"), "not_found")

    async def test_golden_wait_for_agent_interrupted_status_mapping(self) -> None:
        thread = store.create_thread(
            model="fake",
            model_provider="fake",
            cwd=".",
            approval_policy="never",
        )
        turn = store.create_turn(thread.id)
        store.create_event_queue(turn.id)
        store.create_steer_queue(turn.id)
        store.set_active_turn(thread.id, turn.id)

        provider = FakeProvider(
            [
                FakeTurn(
                    tool_calls=[
                        {
                            "id": "tc-wait",
                            "name": "wait_for_agent",
                            "input": {"targets": ["child-interrupted"], "timeout_ms": 10000},
                        }
                    ],
                    stop_reason="tool_use",
                ),
                FakeTurn(text="done", stop_reason="end_turn"),
            ]
        )

        class _DummyControl:
            async def wait_checked(self, sub_agent_thread_id: str, timeout: float) -> str:
                raise RuntimeError("sub-agent interrupted by parent")

        with patch("app.core.agent.get_model_provider", return_value=provider), patch(
            "app.core.agent.create_ghost_commit", new=AsyncMock(return_value=None)
        ), patch("app.core.agent_control.get_agent_control", return_value=_DummyControl()):
            await run_agent_turn(
                turn_id=turn.id,
                thread_id=thread.id,
                input_items=[{"type": "text", "text": "wait interrupted case"}],
                cwd=".",
                model="fake",
                model_provider="fake",
                max_tokens=256,
                personality=None,
                base_instructions=None,
                developer_instructions=None,
                approval_policy="never",
                max_loop_iterations=6,
            )

        events = await self._collect_events(turn.id)
        waiting_end = next(e for e in events if e.get("method") == "item/subAgent/waitingEnd")
        params = waiting_end.get("params") or {}
        self.assertEqual(params.get("status"), "interrupted")
        self.assertEqual((params.get("statuses") or {}).get("child-interrupted"), "interrupted")

    async def test_golden_wait_for_agent_closed_status_mapping(self) -> None:
        thread = store.create_thread(
            model="fake",
            model_provider="fake",
            cwd=".",
            approval_policy="never",
        )
        turn = store.create_turn(thread.id)
        store.create_event_queue(turn.id)
        store.create_steer_queue(turn.id)
        store.set_active_turn(thread.id, turn.id)

        provider = FakeProvider(
            [
                FakeTurn(
                    tool_calls=[
                        {
                            "id": "tc-wait",
                            "name": "wait_for_agent",
                            "input": {"targets": ["child-closed"], "timeout_ms": 10000},
                        }
                    ],
                    stop_reason="tool_use",
                ),
                FakeTurn(text="done", stop_reason="end_turn"),
            ]
        )

        class _DummyControl:
            async def wait_checked(self, sub_agent_thread_id: str, timeout: float) -> str:
                raise RuntimeError("sub-agent already closed")

        with patch("app.core.agent.get_model_provider", return_value=provider), patch(
            "app.core.agent.create_ghost_commit", new=AsyncMock(return_value=None)
        ), patch("app.core.agent_control.get_agent_control", return_value=_DummyControl()):
            await run_agent_turn(
                turn_id=turn.id,
                thread_id=thread.id,
                input_items=[{"type": "text", "text": "wait closed case"}],
                cwd=".",
                model="fake",
                model_provider="fake",
                max_tokens=256,
                personality=None,
                base_instructions=None,
                developer_instructions=None,
                approval_policy="never",
                max_loop_iterations=6,
            )

        events = await self._collect_events(turn.id)
        waiting_end = next(e for e in events if e.get("method") == "item/subAgent/waitingEnd")
        params = waiting_end.get("params") or {}
        self.assertEqual(params.get("status"), "closed")
        self.assertEqual((params.get("statuses") or {}).get("child-closed"), "closed")


if __name__ == "__main__":
    unittest.main()

