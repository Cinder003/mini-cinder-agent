from __future__ import annotations

"""
Conversation rollout storage — persists the full LLM message history per thread.

Mirrors cinder-rs state_db get/set conversation history (state_db_bridge.rs)
and the rollout reconstruction in cinder-rs/core/src/cinder/rollout_reconstruction.rs.

A "rollout" is the ordered sequence of {role, content} messages that forms
the context window sent to the model on each turn.  Persisting this allows
threads to survive server restarts and enables accurate fork/resume.
"""

import json
import time
from typing import Any

from .db import get_db

ConversationMessage = dict[str, Any]


class RolloutStore:
    """Persist and load per-thread conversation message history."""

    async def get_messages(self, thread_id: str) -> list[ConversationMessage]:
        """Load the full ordered conversation for a thread."""
        db = get_db()
        async with db.conn.execute(
            "SELECT role, content_json FROM rollout_messages WHERE thread_id = ? ORDER BY seq",
            (thread_id,),
        ) as cur:
            rows = await cur.fetchall()
        result: list[ConversationMessage] = []
        for row in rows:
            try:
                content = json.loads(row["content_json"])
            except (json.JSONDecodeError, TypeError):
                content = row["content_json"]
            result.append({"role": row["role"], "content": content})
        return result

    async def append_message(self, thread_id: str, message: ConversationMessage) -> None:
        """Append a single message to the end of the thread's rollout."""
        db = get_db()
        now = int(time.time())
        async with db.conn.execute(
            "SELECT COALESCE(MAX(seq), -1) as mx FROM rollout_messages WHERE thread_id = ?",
            (thread_id,),
        ) as cur:
            row = await cur.fetchone()
        seq = (row["mx"] + 1) if row else 0
        role = message.get("role", "user")
        content = message.get("content", "")
        async with db.transaction():
            await db.conn.execute(
                "INSERT INTO rollout_messages (thread_id, seq, role, content_json, created_at) VALUES (?,?,?,?,?)",
                (thread_id, seq, role, json.dumps(content), now),
            )

    async def append_messages(self, thread_id: str, messages: list[ConversationMessage]) -> None:
        """Append multiple messages in a single transaction."""
        if not messages:
            return
        db = get_db()
        now = int(time.time())
        async with db.conn.execute(
            "SELECT COALESCE(MAX(seq), -1) as mx FROM rollout_messages WHERE thread_id = ?",
            (thread_id,),
        ) as cur:
            row = await cur.fetchone()
        next_seq = (row["mx"] + 1) if row else 0

        async with db.transaction():
            for i, msg in enumerate(messages):
                role = msg.get("role", "user")
                content = msg.get("content", "")
                await db.conn.execute(
                    "INSERT INTO rollout_messages (thread_id, seq, role, content_json, created_at) VALUES (?,?,?,?,?)",
                    (thread_id, next_seq + i, role, json.dumps(content), now),
                )

    async def replace_messages(self, thread_id: str, messages: list[ConversationMessage]) -> None:
        """Replace the entire rollout for a thread (used after compaction)."""
        db = get_db()
        now = int(time.time())
        async with db.transaction():
            await db.conn.execute(
                "DELETE FROM rollout_messages WHERE thread_id = ?", (thread_id,)
            )
            for i, msg in enumerate(messages):
                role = msg.get("role", "user")
                content = msg.get("content", "")
                await db.conn.execute(
                    "INSERT INTO rollout_messages (thread_id, seq, role, content_json, created_at) VALUES (?,?,?,?,?)",
                    (thread_id, i, role, json.dumps(content), now),
                )

    async def clear(self, thread_id: str) -> None:
        """Delete all rollout messages for a thread."""
        db = get_db()
        async with db.transaction():
            await db.conn.execute(
                "DELETE FROM rollout_messages WHERE thread_id = ?", (thread_id,)
            )

    async def message_count(self, thread_id: str) -> int:
        """Return the number of persisted messages for a thread."""
        db = get_db()
        async with db.conn.execute(
            "SELECT COUNT(*) as cnt FROM rollout_messages WHERE thread_id = ?", (thread_id,)
        ) as cur:
            row = await cur.fetchone()
        return row["cnt"] if row else 0

    async def delete_thread(self, thread_id: str) -> None:
        """Alias for clear() called from delete_thread path for semantic clarity."""
        await self.clear(thread_id)


# Module-level singleton
rollout_store = RolloutStore()
