from __future__ import annotations

import asyncio
import unittest

from app.core.request_user_input_utils import normalize_request_user_input_questions
from app.core.agent_control import (
    AgentControl,
    AgentRole,
    AgentStatus,
    SubAgent,
    _registry,
)


class RequestUserInputNormalizationTests(unittest.TestCase):
    def test_normalizes_valid_questions(self) -> None:
        questions = normalize_request_user_input_questions(
            {
                "questions": [
                    {
                        "id": "pick_mode",
                        "header": "Mode",
                        "question": "Choose mode",
                        "options": [
                            {"label": "Fast", "description": "Lower latency"},
                            {"label": "Deep", "description": "Higher quality"},
                        ],
                    }
                ]
            }
        )
        self.assertEqual(questions[0]["id"], "pick_mode")
        self.assertEqual(len(questions[0]["options"]), 2)

    def test_rejects_empty_or_missing_options(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires at least 2 options"):
            normalize_request_user_input_questions(
                {
                    "questions": [
                        {
                            "id": "q1",
                            "header": "Hdr",
                            "question": "Pick one",
                            "options": [],
                        }
                    ]
                }
            )


class AgentControlCheckedTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        # Keep registry isolated between tests.
        _registry._agents.clear()  # type: ignore[attr-defined]

    async def asyncTearDown(self) -> None:
        _registry._agents.clear()  # type: ignore[attr-defined]

    async def test_send_message_checked_rejects_not_owned_agent(self) -> None:
        sub = SubAgent(
            thread_id="child-1",
            role=AgentRole.CODER,
            role_name="coder",
            parent_thread_id="parent-B",
            status=AgentStatus.RUNNING,
        )
        _registry.register(sub)
        control = AgentControl("parent-A")

        with self.assertRaisesRegex(RuntimeError, "not owned"):
            await control.send_message_checked("child-1", "hello")

    async def test_send_message_checked_rejects_empty_message_before_runtime_imports(self) -> None:
        sub = SubAgent(
            thread_id="child-2",
            role=AgentRole.CODER,
            role_name="coder",
            parent_thread_id="parent-A",
            status=AgentStatus.RUNNING,
        )
        _registry.register(sub)
        control = AgentControl("parent-A")

        with self.assertRaisesRegex(RuntimeError, "message cannot be empty"):
            await control.send_message_checked("child-2", "   ")

    async def test_wait_checked_rejects_too_small_timeout(self) -> None:
        task = asyncio.create_task(asyncio.sleep(60))
        sub = SubAgent(
            thread_id="child-3",
            role=AgentRole.CODER,
            role_name="coder",
            parent_thread_id="parent-A",
            status=AgentStatus.RUNNING,
            task=task,
        )
        _registry.register(sub)
        control = AgentControl("parent-A")

        with self.assertRaisesRegex(RuntimeError, "at least"):
            await control.wait_checked("child-3", timeout=0.01)
        task.cancel()

    async def test_list_sub_agents_includes_terminal_status_and_error(self) -> None:
        sub = SubAgent(
            thread_id="child-4",
            role=AgentRole.CODER,
            role_name="coder",
            parent_thread_id="parent-A",
            status=AgentStatus.FAILED,
            error="boom",
        )
        _registry.register(sub)
        control = AgentControl("parent-A")

        agents = control.list_sub_agents()
        self.assertEqual(agents[0]["status"], "failed")
        self.assertEqual(agents[0]["error"], "boom")

    async def test_close_sub_agent_checked_rejects_already_closed(self) -> None:
        sub = SubAgent(
            thread_id="child-5",
            role=AgentRole.CODER,
            role_name="coder",
            parent_thread_id="parent-A",
            status=AgentStatus.CLOSED,
        )
        _registry.register(sub)
        control = AgentControl("parent-A")

        with self.assertRaisesRegex(RuntimeError, "already closed"):
            await control.close_sub_agent_checked("child-5")

    async def test_resume_sub_agent_checked_rejects_missing_agent(self) -> None:
        control = AgentControl("parent-A")
        with self.assertRaisesRegex(RuntimeError, "not found"):
            await control.resume_sub_agent_checked("missing-child")

    async def test_resume_sub_agent_checked_noops_for_active_agent(self) -> None:
        sub = SubAgent(
            thread_id="child-6",
            role=AgentRole.CODER,
            role_name="coder",
            parent_thread_id="parent-A",
            status=AgentStatus.RUNNING,
        )
        _registry.register(sub)
        control = AgentControl("parent-A")
        status = await control.resume_sub_agent_checked("child-6")
        self.assertEqual(status, AgentStatus.RUNNING)

    async def test_resume_sub_agent_checked_rejects_when_shutdown_race_in_progress(self) -> None:
        task = asyncio.create_task(asyncio.sleep(60))
        sub = SubAgent(
            thread_id="child-7",
            role=AgentRole.CODER,
            role_name="coder",
            parent_thread_id="parent-A",
            status=AgentStatus.CLOSED,
            task=task,
        )
        _registry.register(sub)
        control = AgentControl("parent-A")
        with self.assertRaisesRegex(RuntimeError, "shutdown still in progress"):
            await control.resume_sub_agent_checked("child-7")
        task.cancel()


if __name__ == "__main__":
    unittest.main()
