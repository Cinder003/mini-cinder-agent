from __future__ import annotations

"""
Thread lifecycle manager.

Mirrors cinder-rs/core/src/thread_manager.rs

Responsibilities:
- Create / fork / resume / archive / unarchive / rename threads.
- Load the persisted rollout (conversation history) back into the in-process
  SSE queue cache on first access.
- Enforce one-active-turn-per-thread invariant.
- Compact a thread's context on demand.

This is the single place that coordinates state/, storage/, and core/ for
thread-level operations.  The API layer calls only this class.
"""

import asyncio
import logging
import time
from typing import Any

from ..state.thread_store import thread_store
from ..state.turn_store import turn_store
from ..state.rollout_store import rollout_store
from ..state.memory_store import memory_store
from ..storage.memory import store as sse_store
from ..models.schemas import ThreadRecord, TurnRecord
from ..models.enums import ThreadStatus, TurnStatus
from ..errors import ThreadNotFoundError, TurnAlreadyActiveError
from ..config import get_settings

logger = logging.getLogger(__name__)


def _is_tool_use_message(message: dict[str, Any]) -> bool:
    content = message.get("content", "")
    if not isinstance(content, list):
        return False
    return any(
        isinstance(block, dict) and block.get("type") == "tool_use" for block in content
    )


def _is_mid_turn_snapshot(messages: list[dict[str, Any]]) -> bool:
    """
    Approximate Cinder mid-turn detection for message-only rollouts.

    In Rust this is derived from explicit turn lifecycle events. The Python
    rollout persists only role/content messages, so we infer "unfinished turn"
    when history ends right after a tool_use response or on a raw user message.
    """
    if not messages:
        return False
    last = messages[-1]
    role = last.get("role")
    if role == "user":
        return True
    if role == "assistant" and _is_tool_use_message(last):
        return True
    return False


def _truncate_before_nth_user_message(
    messages: list[dict[str, Any]],
    nth_user_message: int,
) -> list[dict[str, Any]]:
    user_positions = [
        idx for idx, msg in enumerate(messages) if msg.get("role") == "user"
    ]
    if nth_user_message < 0:
        return messages
    if nth_user_message < len(user_positions):
        cut_idx = user_positions[nth_user_message]
        return messages[:cut_idx]
    return messages


def _build_fork_snapshot(
    messages: list[dict[str, Any]],
    snapshot_mode: str,
    truncate_before_user_message: int | None,
) -> list[dict[str, Any]]:
    if not messages:
        return []

    mode = (snapshot_mode or "truncate_before_nth_user_message").strip().lower()
    if mode == "interrupted":
        if _is_mid_turn_snapshot(messages):
            return messages + [
                {
                    "role": "assistant",
                    "content": "[System] The source thread was interrupted for fork snapshot.",
                }
            ]
        return list(messages)

    # Default behavior mirrors ForkSnapshot::TruncateBeforeNthUserMessage(n)
    nth = truncate_before_user_message if truncate_before_user_message is not None else 0
    return _truncate_before_nth_user_message(messages, nth)


class ThreadManager:
    """Coordinates thread CRUD and lifecycle across the state and SSE layers."""

    # ------------------------------------------------------------------ #
    # Thread CRUD (delegated to state layer)
    # ------------------------------------------------------------------ #

    async def create_thread(self, **kwargs: Any) -> ThreadRecord:
        thread = await thread_store.create(**kwargs)
        logger.debug("Thread created: %s", thread.id)
        return thread

    async def get_thread(self, thread_id: str) -> ThreadRecord:
        return await thread_store.get(thread_id)

    async def list_threads(
        self,
        *,
        archived: bool | None = None,
        limit: int = 50,
        cursor: str | None = None,
    ) -> tuple[list[ThreadRecord], str | None]:
        return await thread_store.list(archived=archived, limit=limit, cursor=cursor)

    async def rename_thread(self, thread_id: str, name: str) -> ThreadRecord:
        return await thread_store.update(thread_id, name=name)

    async def archive_thread(self, thread_id: str) -> ThreadRecord:
        return await thread_store.archive(thread_id)

    async def unarchive_thread(self, thread_id: str) -> ThreadRecord:
        return await thread_store.unarchive(thread_id)

    async def delete_thread(self, thread_id: str) -> None:
        """
        Permanently delete a thread and all its associated data.

        Mirrors cinder-rs thread_manager.rs delete_thread: removes the thread
        record, all turn records, and purges the conversation rollout.
        Also clears the in-process SSE cache for the thread.
        """
        # Cancel any running turn before deletion
        active_turn_id = sse_store.get_active_turn(thread_id)
        if active_turn_id:
            from ..service.turn_runner import _tasks
            task = _tasks.get(active_turn_id)
            if task and not task.done():
                task.cancel()

        # Purge from state layer (DB stores; no-op if already not present)
        try:
            await thread_store.delete(thread_id)
        except Exception:
            pass
        try:
            await rollout_store.delete_thread(thread_id)
        except Exception:
            pass

        # Purge from in-process SSE cache
        sse_store.purge_thread(thread_id)
        logger.debug("Thread deleted: %s", thread_id)

    async def fork_thread(
        self,
        source_id: str,
        *,
        snapshot_mode: str | None = None,
        truncate_before_user_message: int | None = None,
        **overrides: Any,
    ) -> ThreadRecord:
        messages = await rollout_store.get_messages(source_id)
        snapshot_messages = _build_fork_snapshot(
            messages=messages,
            snapshot_mode=snapshot_mode or "truncate_before_nth_user_message",
            truncate_before_user_message=truncate_before_user_message,
        )
        overrides["parent_thread_id"] = source_id
        forked = await thread_store.fork(
            source_id,
            snapshot_messages=snapshot_messages,
            **overrides,
        )
        logger.debug("Thread forked: %s → %s", source_id, forked.id)
        return forked

    async def get_thread_children(self, thread_id: str) -> list[ThreadRecord]:
        return await thread_store.get_children(thread_id)

    async def get_thread_with_turns(self, thread_id: str) -> tuple[ThreadRecord, list[TurnRecord]]:
        thread = await thread_store.get(thread_id)
        turns = await turn_store.list_for_thread(thread_id)
        return thread, turns

    # ------------------------------------------------------------------ #
    # Compact (manual or triggered from API)
    # ------------------------------------------------------------------ #

    async def compact_thread(self, thread_id: str) -> ThreadRecord:
        """
        Manually trigger context compaction on a thread.

        Loads the full conversation rollout, runs the compaction model,
        and replaces the stored rollout with the summary.
        """
        from ..core.compact import run_compaction
        from ..config import get_settings

        settings = get_settings()
        thread = await thread_store.get(thread_id)
        model = thread.model or settings.cinder_model
        model_provider = thread.model_provider or settings.cinder_model_provider
        messages = await rollout_store.get_messages(thread_id)

        if not messages:
            return thread

        compacted = await run_compaction(
            messages,
            model=model,
            model_provider=model_provider,
        )
        await rollout_store.replace_messages(thread_id, compacted)

        # Also update the in-memory SSE store conversation cache so the
        # currently-running agent (if any) sees the compacted history.
        sse_store._conversations[thread_id] = list(compacted)

        logger.info("Thread %s compacted: %d → %d messages", thread_id, len(messages), len(compacted))
        return thread

    # ------------------------------------------------------------------ #
    # Active-turn gate (one turn at a time per thread)
    # ------------------------------------------------------------------ #

    async def assert_no_active_turn(self, thread_id: str) -> None:
        """Raise TurnAlreadyActiveError if a running turn exists on this thread."""
        active_turn_id = sse_store.get_active_turn(thread_id)
        if active_turn_id is None:
            return
        try:
            turn = await turn_store.get(active_turn_id)
            if turn.status in (TurnStatus.pending, TurnStatus.running):
                raise TurnAlreadyActiveError(
                    f"Thread {thread_id} already has an active turn: {active_turn_id}"
                )
        except Exception as exc:
            if "TurnAlreadyActiveError" in type(exc).__name__:
                raise
            # Turn record not found — clear the stale active-turn pointer
            sse_store.clear_active_turn(thread_id)

    # ------------------------------------------------------------------ #
    # Conversation rollout
    # ------------------------------------------------------------------ #

    async def load_conversation(self, thread_id: str) -> list[dict]:
        """
        Return the live conversation for a thread.

        Priority:
          1. In-process SSE store cache (fastest, already loaded).
          2. SQLite rollout store (on first access or after restart).
        """
        cached = sse_store.get_conversation(thread_id)
        if cached:
            return cached

        # Load from SQLite and populate the cache
        messages = await rollout_store.get_messages(thread_id)
        if messages:
            for msg in messages:
                sse_store.append_message(thread_id, msg)
        return sse_store.get_conversation(thread_id)


# Module-level singleton
thread_manager = ThreadManager()
