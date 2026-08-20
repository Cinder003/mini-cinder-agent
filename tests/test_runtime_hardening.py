from __future__ import annotations

import unittest
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from app.core.compact import _call_compaction_model
from app.core.git_utils import build_git_context_block, create_ghost_commit, ensure_git_repository
from app.core.memories.consolidation import _call_consolidation_model
from app.core.memories.stage_one import _call_memory_model

sys.modules.setdefault("aiosqlite", MagicMock())
from app.service.turn_runner import TurnRunner
from app.storage.memory import store


class GitHardeningTests(unittest.IsolatedAsyncioTestCase):
    async def test_git_bootstrap_fails_open_when_subprocess_cannot_start(self) -> None:
        with patch(
            "app.core.git_utils.asyncio.create_subprocess_exec",
            side_effect=PermissionError("Access is denied"),
        ):
            self.assertFalse(await ensure_git_repository("."))
            self.assertIsNone(await build_git_context_block("."))
            self.assertEqual(await create_ghost_commit(".", "snapshot"), "")


class ProviderRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_stage_one_memory_uses_explicit_model_provider(self) -> None:
        provider = AsyncMock()
        provider.complete_message = AsyncMock(
            return_value='{"rollout_summary":"ok","rollout_slug":"ok","raw_memory":"ok"}'
        )

        with patch("app.core.model_providers.get_model_provider", return_value=provider) as get_provider:
            result = await _call_memory_model(
                "transcript",
                model="gateway-model",
                model_provider="litellm",
            )

        get_provider.assert_called_once_with("litellm")
        self.assertEqual(result["rollout_summary"], "ok")

    async def test_consolidation_uses_explicit_model_provider(self) -> None:
        provider = AsyncMock()
        provider.complete_message = AsyncMock(return_value='["[WORKFLOW] Use the gateway"]')

        with patch(
            "app.core.model_providers.get_model_provider",
            return_value=provider,
        ) as get_provider:
            result = await _call_consolidation_model(
                ["[WORKFLOW] Use the proxy gateway"],
                model="gateway-model",
                model_provider="litellm",
            )

        get_provider.assert_called_once_with("litellm")
        self.assertEqual(result, ["[WORKFLOW] Use the gateway"])

    async def test_compaction_uses_explicit_model_provider(self) -> None:
        provider = AsyncMock()
        provider.complete_message = AsyncMock(return_value="handoff summary")

        with patch("app.core.compact.get_model_provider", return_value=provider) as get_provider:
            result = await _call_compaction_model(
                "transcript",
                model="gateway-model",
                model_provider="litellm",
            )

        get_provider.assert_called_once_with("litellm")
        self.assertTrue(result.startswith("This is a context compaction summary"))


class TurnRunnerMemoryPipelineTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        store._threads.clear()  # type: ignore[attr-defined]
        store._turns.clear()  # type: ignore[attr-defined]
        store._conversations.clear()  # type: ignore[attr-defined]
        store._turn_queues.clear()  # type: ignore[attr-defined]
        store._approval_events.clear()  # type: ignore[attr-defined]
        store._approval_decisions.clear()  # type: ignore[attr-defined]
        store._active_turn.clear()  # type: ignore[attr-defined]
        store._steer_queues.clear()  # type: ignore[attr-defined]
        store._thread_tokens.clear()  # type: ignore[attr-defined]

    async def test_memory_pipeline_uses_turn_provider(self) -> None:
        thread = store.create_thread(
            model="gateway-model",
            model_provider="litellm",
            cwd=".",
            approval_policy="never",
        )
        turn = store.create_turn(thread.id)
        store.mark_turn_completed(turn.id)

        runner = TurnRunner()
        stage_one = AsyncMock(return_value={})
        phase_two = AsyncMock(return_value=[])

        with patch(
            "app.service.turn_runner.rollout_store.get_messages",
            new=AsyncMock(return_value=[]),
        ), patch(
            "app.service.turn_runner.get_settings",
            return_value=SimpleNamespace(cinder_enable_memory=True),
        ):
            await runner._run_memory_pipeline(
                thread_id=thread.id,
                turn_id=turn.id,
                model="gateway-model",
                model_provider="litellm",
                run_stage_one_memory=stage_one,
                run_phase_two_memory=phase_two,
            )

        stage_one.assert_awaited_once_with(
            thread_id=thread.id,
            turn_id=turn.id,
            messages=[],
            model="gateway-model",
            model_provider="litellm",
        )
        phase_two.assert_awaited_once_with(
            thread_id=thread.id,
            messages=[],
            model="gateway-model",
            model_provider="litellm",
        )


if __name__ == "__main__":
    unittest.main()
