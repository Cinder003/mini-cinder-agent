from __future__ import annotations

"""
In-memory store for threads, turns, conversation histories, and SSE queues.

All state lives in process memory.  For a production deployment replace this
module with a Redis / Postgres backed equivalent that satisfies the same
interface.
"""

import asyncio
import time
import uuid
from collections import defaultdict, deque
from typing import Any

from ..models.schemas import (
    ThreadRecord,
    TurnRecord,
    ThreadItem,
    TokenUsage,
)
from ..models.enums import ThreadStatus, TurnStatus
from ..errors import ThreadNotFoundError, TurnNotFoundError


# ---------------------------------------------------------------------------
# Conversation history entry (LLM messages format)
# ---------------------------------------------------------------------------

ConversationMessage = dict[str, Any]


class Store:
    """Singleton in-process state store."""

    def __init__(self) -> None:
        self._threads: dict[str, ThreadRecord] = {}
        self._turns: dict[str, TurnRecord] = {}

        # Ordered conversation messages per thread (LLM format)
        self._conversations: dict[str, list[ConversationMessage]] = defaultdict(list)

        # Active SSE queues: turn_id -> asyncio.Queue[(seq, event_json) | None]
        # None sentinel signals the stream to close.
        # seq is the SQLite rowid assigned by event_store (or a fallback
        # monotonic counter when SQLite is unavailable).  It is forwarded as
        # the SSE `id` field so clients can send Last-Event-ID on reconnect.
        self._turn_queues: dict[str, asyncio.Queue[tuple[int, str] | None]] = {}

        # Bounded ring buffer per turn for reconnect replay (max 200 events).
        # Populated alongside the live queue so late-joining clients can
        # drain past events before tailing the live queue.
        _SSE_BUFFER_SIZE = 200
        self._event_buffers: dict[str, deque[tuple[int, str]]] = {}
        self._SSE_BUFFER_SIZE = _SSE_BUFFER_SIZE

        # Monotonic per-turn sequence counter: used as fallback when the
        # SQLite event_store is unavailable (e.g. unit tests without DB init).
        self._turn_event_seqs: dict[str, int] = {}

        # Pending approval gates: turn_id + item_id -> asyncio.Event
        self._approval_events: dict[str, asyncio.Event] = {}
        self._approval_decisions: dict[str, str] = {}  # "accept" | "reject"

        # Active turn per thread (only one at a time)
        self._active_turn: dict[str, str] = {}  # thread_id -> turn_id

        # Steer queues: turn_id -> asyncio.Queue[str]
        self._steer_queues: dict[str, asyncio.Queue[str]] = {}

        # Token tracking per thread
        self._thread_tokens: dict[str, TokenUsage] = {}

    # ------------------------------------------------------------------ #
    # Thread CRUD
    # ------------------------------------------------------------------ #

    def create_thread(self, **kwargs) -> ThreadRecord:
        thread_id = str(uuid.uuid4())
        record = ThreadRecord(id=thread_id, **kwargs)
        self._threads[thread_id] = record
        return record

    def get_thread(self, thread_id: str) -> ThreadRecord:
        thread = self._threads.get(thread_id)
        if thread is None:
            raise ThreadNotFoundError(thread_id)
        return thread

    def list_threads(
        self,
        *,
        archived: bool | None = None,
        limit: int = 50,
        cursor: str | None = None,
    ) -> tuple[list[ThreadRecord], str | None]:
        threads = list(self._threads.values())
        if archived is not None:
            if archived:
                threads = [t for t in threads if t.status == ThreadStatus.archived]
            else:
                threads = [t for t in threads if t.status != ThreadStatus.archived]

        # Simple cursor: index-based offset encoded as string
        start = 0
        if cursor:
            try:
                start = int(cursor)
            except ValueError:
                start = 0

        page = threads[start : start + limit]
        next_cursor = str(start + limit) if start + limit < len(threads) else None
        return page, next_cursor

    def update_thread(self, thread_id: str, **kwargs) -> ThreadRecord:
        thread = self.get_thread(thread_id)
        updated = thread.model_copy(update={**kwargs, "updated_at": int(time.time())})
        self._threads[thread_id] = updated
        return updated

    def archive_thread(self, thread_id: str) -> ThreadRecord:
        return self.update_thread(
            thread_id,
            status=ThreadStatus.archived,
            archived_at=int(time.time()),
        )

    def unarchive_thread(self, thread_id: str) -> ThreadRecord:
        return self.update_thread(thread_id, status=ThreadStatus.active, archived_at=None)

    def fork_thread(self, source_thread_id: str, **overrides) -> ThreadRecord:
        source = self.get_thread(source_thread_id)
        # Copy thread config, reset turn list
        data = source.model_dump()
        data.update({"id": str(uuid.uuid4()), "turn_ids": [], "created_at": int(time.time()), "updated_at": int(time.time())})
        data.update(overrides)
        forked = ThreadRecord(**data)
        self._threads[forked.id] = forked
        # Copy conversation history so the fork starts with the same context
        self._conversations[forked.id] = list(self._conversations[source_thread_id])
        return forked

    # ------------------------------------------------------------------ #
    # Turn CRUD
    # ------------------------------------------------------------------ #

    def create_turn(self, thread_id: str) -> TurnRecord:
        self.get_thread(thread_id)  # ensure thread exists
        turn_id = str(uuid.uuid4())
        record = TurnRecord(id=turn_id, thread_id=thread_id)
        self._turns[turn_id] = record
        # Register on thread
        thread = self._threads[thread_id]
        self._threads[thread_id] = thread.model_copy(
            update={"turn_ids": [*thread.turn_ids, turn_id], "updated_at": int(time.time())}
        )
        return record

    def get_turn(self, turn_id: str) -> TurnRecord:
        turn = self._turns.get(turn_id)
        if turn is None:
            raise TurnNotFoundError(turn_id)
        return turn

    def update_turn(self, turn_id: str, **kwargs) -> TurnRecord:
        turn = self.get_turn(turn_id)
        updated = turn.model_copy(update=kwargs)
        self._turns[turn_id] = updated
        return updated

    def mark_turn_running(self, turn_id: str) -> TurnRecord:
        return self.update_turn(turn_id, status=TurnStatus.running)

    def mark_turn_completed(
        self,
        turn_id: str,
        usage: TokenUsage | None = None,
        items: list[ThreadItem] | None = None,
        stop_reason: str | None = None,
    ) -> TurnRecord:
        kwargs: dict = {"status": TurnStatus.completed, "completed_at": int(time.time())}
        if usage is not None:
            kwargs["usage"] = usage
        if items is not None:
            kwargs["items"] = items
        if stop_reason is not None:
            kwargs["stop_reason"] = stop_reason
        return self.update_turn(turn_id, **kwargs)

    def mark_turn_failed(self, turn_id: str, message: str) -> TurnRecord:
        from ..models.schemas import Error
        return self.update_turn(
            turn_id,
            status=TurnStatus.failed,
            completed_at=int(time.time()),
            error=Error(message=message),
        )

    def mark_turn_interrupted(self, turn_id: str) -> TurnRecord:
        return self.update_turn(turn_id, status=TurnStatus.interrupted, completed_at=int(time.time()))

    def append_turn_item(self, turn_id: str, item: ThreadItem) -> None:
        turn = self.get_turn(turn_id)
        self._turns[turn_id] = turn.model_copy(update={"items": [*turn.items, item]})

    # ------------------------------------------------------------------ #
    # Active turn management (one per thread)
    # ------------------------------------------------------------------ #

    def set_active_turn(self, thread_id: str, turn_id: str) -> None:
        self._active_turn[thread_id] = turn_id

    def get_active_turn(self, thread_id: str) -> str | None:
        return self._active_turn.get(thread_id)

    def clear_active_turn(self, thread_id: str) -> None:
        self._active_turn.pop(thread_id, None)

    # ------------------------------------------------------------------ #
    # Conversation history (LLM messages)
    # ------------------------------------------------------------------ #

    def get_conversation(self, thread_id: str) -> list[ConversationMessage]:
        return self._conversations[thread_id]

    def append_message(self, thread_id: str, message: ConversationMessage) -> None:
        self._conversations[thread_id].append(message)

    def append_messages(self, thread_id: str, messages: list[ConversationMessage]) -> None:
        self._conversations[thread_id].extend(messages)

    def prune_conversation(self, thread_id: str, keep_last_n: int = 10) -> None:
        """Fallback fast-prune logic in case compaction model fails."""
        conv = self._conversations.get(thread_id, [])
        if len(conv) <= keep_last_n + 1:
            return
        
        # Always keep the first message (usually system prompt/initial context)
        first_msg = conv[0]
        # Keep the last N messages
        recent_msgs = conv[-keep_last_n:]
        
        self._conversations[thread_id] = [first_msg] + recent_msgs

    def replace_conversation(self, thread_id: str, new_messages: list[ConversationMessage]) -> None:
        """Replace the entire conversation history (e.g., after compaction)."""
        self._conversations[thread_id] = new_messages

    # ------------------------------------------------------------------ #
    # Token Tracking
    # ------------------------------------------------------------------ #

    def add_thread_tokens(self, thread_id: str, usage: TokenUsage) -> None:
        current = self._thread_tokens.get(thread_id, TokenUsage())
        current.input_tokens += usage.input_tokens
        current.output_tokens += usage.output_tokens
        current.cache_read_input_tokens += usage.cache_read_input_tokens
        current.cache_creation_input_tokens += usage.cache_creation_input_tokens
        self._thread_tokens[thread_id] = current
        
    def get_thread_tokens(self, thread_id: str) -> TokenUsage:
        return self._thread_tokens.get(thread_id, TokenUsage())

    # ------------------------------------------------------------------ #
    # Steer Queue
    # ------------------------------------------------------------------ #

    def create_steer_queue(self, turn_id: str) -> asyncio.Queue[str]:
        q: asyncio.Queue[str] = asyncio.Queue()
        self._steer_queues[turn_id] = q
        return q

    def get_steer_queue(self, turn_id: str) -> asyncio.Queue[str] | None:
        return self._steer_queues.get(turn_id)

    async def push_steer_message(self, turn_id: str, message: str) -> None:
        queue = self._steer_queues.get(turn_id)
        if queue is not None:
            await queue.put(message)

    def remove_steer_queue(self, turn_id: str) -> None:
        self._steer_queues.pop(turn_id, None)

    # ------------------------------------------------------------------ #
    # SSE event queues
    # ------------------------------------------------------------------ #

    def create_event_queue(self, turn_id: str) -> asyncio.Queue[tuple[int, str] | None]:
        q: asyncio.Queue[tuple[int, str] | None] = asyncio.Queue()
        self._turn_queues[turn_id] = q
        self._event_buffers[turn_id] = deque(maxlen=self._SSE_BUFFER_SIZE)
        self._turn_event_seqs[turn_id] = 0
        return q

    def get_event_queue(self, turn_id: str) -> asyncio.Queue[tuple[int, str] | None] | None:
        return self._turn_queues.get(turn_id)

    def get_event_buffer(self, turn_id: str) -> list[tuple[int, str]]:
        """Return (seq, event_json) pairs for replay on client reconnect."""
        buf = self._event_buffers.get(turn_id)
        return list(buf) if buf is not None else []

    def next_event_seq(self, turn_id: str) -> int:
        """Increment and return the in-process monotonic seq for a turn."""
        seq = self._turn_event_seqs.get(turn_id, 0) + 1
        self._turn_event_seqs[turn_id] = seq
        return seq

    async def publish_event(self, turn_id: str, event_json: str, seq: int = 0) -> None:
        item: tuple[int, str] = (seq, event_json)
        queue = self._turn_queues.get(turn_id)
        if queue is not None:
            await queue.put(item)
        buf = self._event_buffers.get(turn_id)
        if buf is not None:
            buf.append(item)

    async def close_event_queue(self, turn_id: str) -> None:
        queue = self._turn_queues.get(turn_id)
        if queue is not None:
            await queue.put(None)  # sentinel

    def remove_event_queue(self, turn_id: str) -> None:
        self._turn_queues.pop(turn_id, None)
        self._turn_event_seqs.pop(turn_id, None)
        # Keep _event_buffers alive so reconnecting clients can still replay events.
        # Buffer is only purged in purge_thread() when the thread is deleted.

    # ------------------------------------------------------------------ #
    # Approval gate
    # ------------------------------------------------------------------ #

    def create_approval_gate(self, key: str) -> asyncio.Event:
        event = asyncio.Event()
        self._approval_events[key] = event
        return event

    async def wait_for_approval(self, key: str, timeout: float = 120.0) -> str:
        event = self._approval_events.get(key)
        if event is None:
            return "accept"
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout)
            return self._approval_decisions.get(key, "accept")
        except asyncio.TimeoutError:
            return "accept"  # auto-approve on timeout
        finally:
            self._approval_events.pop(key, None)
            self._approval_decisions.pop(key, None)

    def resolve_approval(self, key: str, decision: str) -> None:
        self._approval_decisions[key] = decision
        event = self._approval_events.get(key)
        if event:
            event.set()

    # ------------------------------------------------------------------ #
    # Thread purge (delete_thread)
    # ------------------------------------------------------------------ #

    def purge_thread(self, thread_id: str) -> None:
        """
        Remove all in-process state for a thread (conversation, turns, active
        turn pointer, token usage). Called during thread deletion to prevent
        stale data from being served after the thread record is removed from DB.
        """
        self._conversations.pop(thread_id, None)
        self._active_turns.pop(thread_id, None)
        self._thread_tokens.pop(thread_id, None)

        # Remove all turns belonging to this thread
        turn_ids_to_remove = [
            tid for tid, turn in list(self._turns.items())
            if getattr(turn, "thread_id", None) == thread_id
        ]
        for tid in turn_ids_to_remove:
            self._turns.pop(tid, None)
            self._turn_queues.pop(tid, None)
            self._event_buffers.pop(tid, None)
            self._steer_queues.pop(tid, None)
            # Clean up any pending approval gates for this turn
            keys_to_remove = [k for k in self._approval_events if k.startswith(f"{tid}:")]
            for k in keys_to_remove:
                self._approval_events.pop(k, None)
                self._approval_decisions.pop(k, None)


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

store = Store()
