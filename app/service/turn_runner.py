from __future__ import annotations

"""
Turn state-machine runner.

Mirrors cinder-rs app-server thread_state.rs + cinder_message_processor.rs.

Responsibilities:
- Create a TurnRecord in SQLite and set it as the active turn for the thread.
- Spin up the agent loop as a background asyncio.Task.
- Track the Task so it can be cancelled on interrupt/steer.
- On completion (success, failure, interrupt) update both the SQLite turn
  record and the in-process SSE store.
- Expose a steer() method that injects a mid-turn user message.
"""

import asyncio
import logging
from typing import Any

from ..state.turn_store import turn_store
from ..state.rollout_store import rollout_store
from ..storage.memory import store as sse_store
from ..models.schemas import TurnRecord, TokenUsage
from ..models.enums import TurnStatus
from ..errors import TurnNotFoundError, TurnAlreadyActiveError, TurnRateLimitedError
from ..config import get_settings
from .rate_limiter import rate_limiter

logger = logging.getLogger(__name__)

# background task registry: turn_id → asyncio.Task
_tasks: dict[str, asyncio.Task] = {}


class TurnRunner:

    def __init__(self) -> None:
        # conversation length snapshots taken at turn-start, keyed by thread_id.
        # On interrupt/cancel we roll the conversation back to this checkpoint
        # so a cancelled run never leaves partial tool results in history.
        # Adapted from OpenClaw's AbortController + clean run lifecycle pattern.
        self._conversation_checkpoints: dict[str, int] = {}

    # ------------------------------------------------------------------ #
    # Start
    # ------------------------------------------------------------------ #

    async def start(
        self,
        thread_id: str,
        input_items: list[dict] | str,
        *,
        model: str,
        model_provider: str,
        cwd: str,
        approval_policy: str,
        personality: str | None,
        base_instructions: str | None,
        developer_instructions: str | None,
        max_tokens: int,
        max_loop_iterations: int,
        effort: str | None = None,
        output_schema: dict | None = None,
        subagent_depth: int = 0,
        subagent: bool = False,
    ) -> TurnRecord:
        """
        Create a turn record, launch the agent loop, return the (pending) record.

        subagent=True skips the per-thread rate limit check (internal spawns
        are governed by the depth/fan-out cap in agent.py instead).
        """
        # Rate limit check (adapted from OpenClaw session rate limiter).
        # Only enforced for user-facing turns, not internal subagent spawns.
        if not subagent:
            settings = get_settings()
            rate_limiter._max = settings.cinder_rate_limit_turns
            rate_limiter._window = settings.cinder_rate_limit_window_seconds
            allowed, retry_after = await rate_limiter.check(thread_id)
            if not allowed:
                raise TurnRateLimitedError(thread_id, retry_after)

        await self._load_rollout_cache(thread_id)

        # Snapshot conversation length before the turn appends anything.
        # Used to roll back partial history if the turn is cancelled.
        conv_before = sse_store.get_conversation(thread_id)
        self._conversation_checkpoints[thread_id] = len(conv_before)

        # Create durable record
        turn = await turn_store.create(thread_id)
        await turn_store.mark_running(turn.id)

        # Register in the in-process SSE layer
        sse_store.set_active_turn(thread_id, turn.id)
        sse_store.create_event_queue(turn.id)
        sse_store.create_steer_queue(turn.id)  # enable mid-turn steering (mirrors Rust steer channel)

        # Also mirror the turn in the in-memory turn cache so GET /turns/{id} works
        # even before the first DB read
        sse_store._turns[turn.id] = turn

        # Launch agent loop
        task = asyncio.create_task(
            self._run(
                turn_id=turn.id,
                thread_id=thread_id,
                input_items=input_items,
                model=model,
                model_provider=model_provider,
                cwd=cwd,
                approval_policy=approval_policy,
                personality=personality,
                base_instructions=base_instructions,
                developer_instructions=developer_instructions,
                max_tokens=max_tokens,
                max_loop_iterations=max_loop_iterations,
                effort=effort,
                output_schema=output_schema,
                subagent_depth=subagent_depth,
            ),
            name=f"turn-{turn.id}",
        )
        _tasks[turn.id] = task
        task.add_done_callback(lambda t: _tasks.pop(turn.id, None))

        logger.info("Turn %s started on thread %s", turn.id, thread_id)
        return turn

    # ------------------------------------------------------------------ #
    # Interrupt
    # ------------------------------------------------------------------ #

    async def interrupt(self, turn_id: str) -> TurnRecord:
        # Resolve the thread so we can roll back its conversation history.
        thread_id: str | None = None
        try:
            _t = await turn_store.get(turn_id)
            thread_id = _t.thread_id
        except TurnNotFoundError:
            try:
                _t = sse_store.get_turn(turn_id)
                thread_id = _t.thread_id
            except Exception:
                pass

        task = _tasks.get(turn_id)
        if task and not task.done():
            task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=3.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass

        # Roll back conversation to pre-turn checkpoint so cancelled turns
        # never leave partial tool results in history (OpenClaw run lifecycle).
        if thread_id is not None:
            checkpoint = self._conversation_checkpoints.pop(thread_id, None)
            if checkpoint is not None:
                current = sse_store.get_conversation(thread_id)
                if len(current) > checkpoint:
                    sse_store.replace_conversation(thread_id, current[:checkpoint])
            sse_store.clear_active_turn(thread_id)

        # Ensure the turn is marked interrupted in both layers
        try:
            turn = await turn_store.mark_interrupted(turn_id)
        except TurnNotFoundError:
            turn = sse_store.mark_turn_interrupted(turn_id)
        return turn

    # ------------------------------------------------------------------ #
    # Steer
    # ------------------------------------------------------------------ #

    async def steer(
        self,
        thread_id: str,
        turn_id: str,
        input_items: list[dict] | str,
        expected_turn_id: str,
    ) -> TurnRecord:
        """
        Inject a mid-turn user message into the running agent loop.

        Mirrors cinder-rs CinderMessageProcessor steer injection:
        pushes the message onto the live steer_queue so the agent loop
        receives it at its next stream-event poll cycle, then also persists it
        to the rollout store for durability.
        """
        if expected_turn_id != turn_id:
            raise ValueError(
                f"expected_turn_id {expected_turn_id!r} does not match active turn {turn_id!r}"
            )

        if isinstance(input_items, str):
            text = input_items
        else:
            parts = []
            for item in input_items:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(item.get("text", ""))
                elif hasattr(item, "text") and item.text:
                    parts.append(item.text)
            text = " ".join(parts)

        steer_msg_text = f"[User steered]: {text}"

        # Push onto the live steer queue so the agent loop breaks its current
        # stream iteration and injects this as a mid-turn user message.
        steer_q = sse_store.get_steer_queue(turn_id)
        if steer_q is not None:
            await steer_q.put(steer_msg_text)
        else:
            # If the turn is not running (no queue), fall back to appending
            steer_msg = {"role": "user", "content": steer_msg_text}
            sse_store.append_message(thread_id, steer_msg)
            await rollout_store.append_message(thread_id, steer_msg)

        try:
            return await turn_store.get(turn_id)
        except TurnNotFoundError:
            return sse_store.get_turn(turn_id)

    # ------------------------------------------------------------------ #
    # Read
    # ------------------------------------------------------------------ #

    async def get_turn(self, turn_id: str) -> TurnRecord:
        try:
            return await turn_store.get(turn_id)
        except TurnNotFoundError:
            return sse_store.get_turn(turn_id)

    # ------------------------------------------------------------------ #
    # Agent loop wrapper
    # ------------------------------------------------------------------ #

    async def _run(
        self,
        turn_id: str,
        thread_id: str,
        input_items: list[dict] | str,
        model: str,
        model_provider: str,
        cwd: str,
        approval_policy: str,
        personality: str | None,
        base_instructions: str | None,
        developer_instructions: str | None,
        max_tokens: int,
        max_loop_iterations: int,
        effort: str | None = None,
        output_schema: dict | None = None,
        subagent_depth: int = 0,
    ) -> None:
        """Wraps run_agent_turn to also persist results to SQLite."""
        from ..core.agent import run_agent_turn
        from ..core.memories import run_stage_one_memory, run_phase_two_memory

        try:
            timeout_s = float(get_settings().cinder_turn_timeout_seconds)
            await asyncio.wait_for(
                run_agent_turn(
                    turn_id=turn_id,
                    thread_id=thread_id,
                    input_items=input_items,
                    cwd=cwd,
                    model=model,
                    model_provider=model_provider,
                    max_tokens=max_tokens,
                    personality=personality,
                    base_instructions=base_instructions,
                    developer_instructions=developer_instructions,
                    approval_policy=approval_policy,
                    max_loop_iterations=max_loop_iterations,
                    effort=effort,
                    output_schema=output_schema,
                    subagent_depth=subagent_depth,
                ),
                timeout=timeout_s,
            )
        finally:
            # Checkpoint is consumed on success too — clear it so it doesn't
            # linger and accidentally roll back a future turn on the same thread.
            self._conversation_checkpoints.pop(thread_id, None)
            # Sync final state from in-process store → SQLite
            await self._sync_turn_to_db(turn_id)
            await self._sync_rollout_to_db(thread_id)
            await self._run_memory_pipeline(
                thread_id=thread_id,
                turn_id=turn_id,
                model=model,
                model_provider=model_provider,
                run_stage_one_memory=run_stage_one_memory,
                run_phase_two_memory=run_phase_two_memory,
            )
            sse_store.remove_steer_queue(turn_id)

    async def _run_memory_pipeline(
        self,
        *,
        thread_id: str,
        turn_id: str,
        model: str,
        model_provider: str,
        run_stage_one_memory,
        run_phase_two_memory,
    ) -> None:
        if not get_settings().cinder_enable_memory:
            return
        try:
            turn = sse_store.get_turn(turn_id)
        except Exception:
            return
        if turn.status != TurnStatus.completed:
            return
        try:
            messages = await rollout_store.get_messages(thread_id)
            await run_stage_one_memory(
                thread_id=thread_id,
                turn_id=turn_id,
                messages=messages,
                model=model,
                model_provider=model_provider,
            )
            await run_phase_two_memory(
                thread_id=thread_id,
                messages=messages,
                model=model,
                model_provider=model_provider,
            )
        except Exception as exc:
            logger.warning(
                "Memory pipeline failed for thread %s turn %s: %s",
                thread_id,
                turn_id,
                exc,
            )

    async def _load_rollout_cache(self, thread_id: str) -> None:
        """
        Load persisted conversation into the live in-process cache before a turn.

        The agent loop reads from storage.memory synchronously while it runs.
        Without this preload, a resumed thread after process restart would start
        from an empty conversation even though SQLite still had the rollout.
        """
        cached = sse_store.get_conversation(thread_id)
        if cached:
            return
        messages = await rollout_store.get_messages(thread_id)
        if messages:
            sse_store.append_messages(thread_id, messages)

    async def _sync_turn_to_db(self, turn_id: str) -> None:
        """Persist the final in-process turn state to SQLite."""
        try:
            in_proc = sse_store.get_turn(turn_id)
        except Exception:
            return

        # Sync status / usage
        kwargs: dict[str, Any] = {}
        if in_proc.status == TurnStatus.completed:
            kwargs["completed_at"] = in_proc.completed_at or int(__import__("time").time())
            if in_proc.stop_reason is not None:
                kwargs["stop_reason"] = in_proc.stop_reason
            if in_proc.usage:
                import json
                kwargs["usage_json"] = json.dumps(in_proc.usage.model_dump())
        elif in_proc.status == TurnStatus.failed:
            if in_proc.error:
                import json
                kwargs["error_json"] = json.dumps(in_proc.error.model_dump())
            kwargs["completed_at"] = in_proc.completed_at
        elif in_proc.status == TurnStatus.interrupted:
            kwargs["completed_at"] = in_proc.completed_at

        if kwargs:
            try:
                await turn_store.update(turn_id, status=in_proc.status, **kwargs)
            except Exception as exc:
                logger.warning("Failed to sync turn %s to DB: %s", turn_id, exc)

        # Persist items
        for item in in_proc.items:
            try:
                await turn_store.append_item(turn_id, in_proc.thread_id, item)
            except Exception:
                pass  # item may already be persisted

    async def _sync_rollout_to_db(self, thread_id: str) -> None:
        """Persist in-process conversation messages to SQLite rollout store."""
        in_proc_msgs = sse_store.get_conversation(thread_id)
        db_count = await rollout_store.message_count(thread_id)
        if len(in_proc_msgs) < db_count:
            await rollout_store.replace_messages(thread_id, in_proc_msgs)
            return
        # Only append new messages (those added since last sync)
        new_msgs = in_proc_msgs[db_count:]
        if new_msgs:
            await rollout_store.append_messages(thread_id, new_msgs)


# Module-level singleton
turn_runner = TurnRunner()
