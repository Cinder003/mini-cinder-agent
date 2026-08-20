from __future__ import annotations

"""
Durable SSE event log backed by SQLite.

Adapted from OpenClaw's event-ledger pattern: every SSE event emitted during
a turn is persisted before delivery.  On client reconnect the endpoint reads
Last-Event-ID and replays all events with a higher sequence number, so no
events are lost on network drop.

The sequence number is the SQLite AUTOINCREMENT rowid, which is also sent as
the SSE `id` field.  Clients that do not support Last-Event-ID simply ignore
the id field; the fast in-memory ring-buffer path is unaffected.
"""

import logging
import time

logger = logging.getLogger(__name__)


class EventStore:
    """Write-through SQLite event log for durable SSE replay."""

    async def append(self, turn_id: str, event_json: str) -> int:
        """
        Persist an SSE event.  Returns the assigned sequence number (rowid).
        Raises RuntimeError if the database is not initialised — callers
        should catch and fall back to a monotonic in-process counter.
        """
        from .db import get_db
        db = get_db()
        async with db.transaction() as conn:
            cursor = await conn.execute(
                "INSERT INTO turn_events (turn_id, event_json, created_at) VALUES (?, ?, ?)",
                (turn_id, event_json, int(time.time())),
            )
            return cursor.lastrowid or 0

    async def get_events_since(self, turn_id: str, after_seq: int) -> list[tuple[int, str]]:
        """
        Return [(seq, event_json), ...] for all events whose seq > after_seq,
        ordered ascending.  Used by the stream endpoint to replay missed events.
        """
        from .db import get_db
        db = get_db()
        async with db.conn.execute(
            "SELECT id, event_json FROM turn_events WHERE turn_id = ? AND id > ? ORDER BY id",
            (turn_id, after_seq),
        ) as cursor:
            rows = await cursor.fetchall()
        return [(int(row["id"]), row["event_json"]) for row in rows]

    async def delete_for_turn(self, turn_id: str) -> None:
        """Purge all events for a turn (called when the thread is deleted)."""
        from .db import get_db
        db = get_db()
        async with db.transaction() as conn:
            await conn.execute(
                "DELETE FROM turn_events WHERE turn_id = ?", (turn_id,)
            )


event_store = EventStore()
