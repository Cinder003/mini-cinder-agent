from __future__ import annotations

"""
SSE streaming endpoint.

Clients connect to  GET /threads/{thread_id}/turns/{turn_id}/stream
and receive a newline-delimited stream of Server-Sent Events:

    id: 1
    data: {"method":"turn/started","params":{...}}

    id: 2
    data: {"method":"item/agentMessage/delta","params":{"delta":"Hello",...}}

    id: 42
    data: {"method":"turn/completed","params":{...}}

Each event carries an `id` field (the SQLite rowid / monotonic seq).  On
reconnect clients send `Last-Event-ID: <last-seen-id>` and the server replays
all persisted events with a higher id before resuming the live queue.

This durable-replay pattern is adapted from OpenClaw's event-ledger design.
"""

import asyncio
from typing import AsyncIterator

from fastapi import APIRouter, HTTPException, Request
from sse_starlette.sse import EventSourceResponse

from ..errors import ThreadNotFoundError, TurnNotFoundError
from ..storage.memory import store
from ..service.thread_manager import thread_manager
from ..service.turn_runner import turn_runner

router = APIRouter(tags=["stream"])

_HEARTBEAT_INTERVAL = 15.0
_POLL_TIMEOUT = 1.0


@router.get("/threads/{thread_id}/turns/{turn_id}/stream")
async def stream_turn_events(thread_id: str, turn_id: str, request: Request):
    """
    Open a Server-Sent Events stream for a specific turn.

    Each event is a JSON object:  {"method": "...", "params": {...}}

    The stream closes automatically when the turn completes or errors.

    On reconnect, send the `Last-Event-ID` header with the last received
    sequence number; all events after that point are replayed from SQLite
    before the live queue resumes.
    """
    try:
        await thread_manager.get_thread(thread_id)
    except ThreadNotFoundError:
        raise HTTPException(status_code=404, detail=f"Thread not found: {thread_id}")

    try:
        turn = await turn_runner.get_turn(turn_id)
    except TurnNotFoundError:
        raise HTTPException(status_code=404, detail=f"Turn not found: {turn_id}")

    if turn.thread_id != thread_id:
        raise HTTPException(
            status_code=404,
            detail=f"Turn {turn_id} does not belong to thread {thread_id}",
        )

    # Parse Last-Event-ID for reconnect replay
    raw_last_id = request.headers.get("Last-Event-ID", "").strip()
    after_seq = int(raw_last_id) if raw_last_id.isdigit() else 0

    # Determine replay source
    if after_seq > 0:
        # Reconnect path: replay from SQLite (durable, survives process restart)
        try:
            from ..state.event_store import event_store
            replay_events: list[tuple[int, str]] = await event_store.get_events_since(turn_id, after_seq)
        except Exception:
            replay_events = []
        buffered_events: list[tuple[int, str]] = []
    else:
        # Initial connect path: use in-memory ring buffer (fast, same process)
        replay_events = []
        buffered_events = store.get_event_buffer(turn_id)

    # Use existing live queue
    queue = store.get_event_queue(turn_id)
    if queue is None:
        # Turn completed before client connected; drain replay then close
        queue = asyncio.Queue()
        await queue.put(None)

    async def _event_generator() -> AsyncIterator[dict]:
        try:
            # 1. Replay missed events (from SQLite on reconnect, or in-memory buffer on first connect)
            for seq, event_json in (replay_events or buffered_events):
                id_str = str(seq) if seq else None
                yield {"id": id_str, "data": event_json}

            # 2. Tail the live queue
            while True:
                try:
                    payload = await asyncio.wait_for(queue.get(), timeout=_POLL_TIMEOUT)
                except asyncio.TimeoutError:
                    yield {"event": "ping", "data": ""}
                    continue

                if payload is None:
                    break

                seq, event_json = payload
                yield {"id": str(seq) if seq else None, "data": event_json}

        except asyncio.CancelledError:
            pass
        finally:
            store.remove_event_queue(turn_id)

    return EventSourceResponse(_event_generator())
