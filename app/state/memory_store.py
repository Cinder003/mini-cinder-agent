from __future__ import annotations

"""
Agent memory storage backed by SQLite.

Mirrors cinder-rs/core/src/memories/ — each thread accumulates memories
extracted from turn transcripts.  Memories are injected into the system
prompt on subsequent turns as "what I know so far about this project".
"""

import json
import time
import uuid
from dataclasses import dataclass
from typing import Any

from .db import get_db


@dataclass
class MemoryRecord:
    id: str
    thread_id: str
    turn_id: str
    content: str
    memory_type: str  # "raw" | "consolidated" | "rollout_summary"
    created_at: int
    memory_scope: str = "episodic"  # "episodic" (thread-local) | "semantic" (cross-thread domain knowledge)


def _row_to_record(r: Any) -> MemoryRecord:
    return MemoryRecord(
        id=r["id"],
        thread_id=r["thread_id"],
        turn_id=r["turn_id"],
        content=r["content"],
        memory_type=r["memory_type"],
        created_at=r["created_at"],
        memory_scope=r["memory_scope"] if "memory_scope" in r.keys() else "episodic",
    )


class MemoryStore:

    async def add(
        self,
        thread_id: str,
        turn_id: str,
        content: str,
        memory_type: str = "raw",
        memory_scope: str = "episodic",
    ) -> MemoryRecord:
        record = MemoryRecord(
            id=str(uuid.uuid4()),
            thread_id=thread_id,
            turn_id=turn_id,
            content=content,
            memory_type=memory_type,
            created_at=int(time.time()),
            memory_scope=memory_scope,
        )
        db = get_db()
        async with db.transaction():
            await db.conn.execute(
                "INSERT INTO memories (id, thread_id, turn_id, content, memory_type, created_at, memory_scope) "
                "VALUES (?,?,?,?,?,?,?)",
                (record.id, thread_id, turn_id, content, memory_type, record.created_at, memory_scope),
            )
        return record

    async def save(
        self,
        thread_id: str,
        turn_id: str,
        content: str,
        memory_type: str = "raw",
        memory_scope: str = "episodic",
    ) -> MemoryRecord:
        """
        Compatibility alias used by memory stage implementations.

        Rust uses storage-specific save helpers; in Python we route both
        save/add to the same DB insert path.
        """
        return await self.add(
            thread_id=thread_id,
            turn_id=turn_id,
            content=content,
            memory_type=memory_type,
            memory_scope=memory_scope,
        )

    async def get_for_thread(self, thread_id: str) -> list[MemoryRecord]:
        db = get_db()
        async with db.conn.execute(
            "SELECT * FROM memories WHERE thread_id = ? ORDER BY created_at",
            (thread_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_record(r) for r in rows]

    async def get_consolidated(self, thread_id: str) -> list[MemoryRecord]:
        """Return only consolidated memories (not raw per-turn ones)."""
        db = get_db()
        async with db.conn.execute(
            "SELECT * FROM memories WHERE thread_id = ? AND memory_type != 'raw' ORDER BY created_at",
            (thread_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_record(r) for r in rows]

    async def get_semantic_memories(self, limit: int = 20) -> list[MemoryRecord]:
        """Return semantic (cross-thread domain knowledge) memories, newest first."""
        db = get_db()
        async with db.conn.execute(
            "SELECT * FROM memories WHERE memory_scope = 'semantic' "
            "ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_record(r) for r in rows]

    async def clear_raw(self, thread_id: str) -> None:
        """Remove all raw memories for a thread (after consolidation)."""
        db = get_db()
        async with db.transaction():
            await db.conn.execute(
                "DELETE FROM memories WHERE thread_id = ? AND memory_type = 'raw'",
                (thread_id,),
            )

    async def record_usage(
        self,
        memory_id: str,
        *,
        citation: str | None = None,
    ) -> None:
        """
        Track memory usage metadata in agent_metadata.

        This adds lightweight phase-2 style usage accounting without introducing
        new DB tables while persistence backend remains intentionally undecided.
        """
        db = get_db()
        key = f"memory_usage:{memory_id}"
        now = int(time.time())
        usage: dict[str, Any] = {
            "use_count": 0,
            "last_used_at": None,
            "citations": [],
        }
        async with db.conn.execute(
            "SELECT value FROM agent_metadata WHERE key = ?",
            (key,),
        ) as cur:
            row = await cur.fetchone()
        if row:
            try:
                loaded = json.loads(row["value"])
                if isinstance(loaded, dict):
                    usage.update(loaded)
            except Exception:
                pass
        usage["use_count"] = int(usage.get("use_count", 0)) + 1
        usage["last_used_at"] = now
        if citation:
            citations = usage.get("citations", [])
            if not isinstance(citations, list):
                citations = []
            citations.append(str(citation)[:300])
            usage["citations"] = citations[-20:]
        async with db.transaction():
            await db.conn.execute(
                "INSERT OR REPLACE INTO agent_metadata (key, value) VALUES (?, ?)",
                (key, json.dumps(usage)),
            )

    async def get_usage(self, memory_id: str) -> dict[str, Any]:
        db = get_db()
        key = f"memory_usage:{memory_id}"
        async with db.conn.execute(
            "SELECT value FROM agent_metadata WHERE key = ?",
            (key,),
        ) as cur:
            row = await cur.fetchone()
        if not row:
            return {"use_count": 0, "last_used_at": None, "citations": []}
        try:
            loaded = json.loads(row["value"])
            if isinstance(loaded, dict):
                return loaded
        except Exception:
            pass
        return {"use_count": 0, "last_used_at": None, "citations": []}

    async def get_ranked_for_injection(self, thread_id: str, limit: int = 50) -> list[MemoryRecord]:
        """
        Return memories ranked by usage recency/frequency then creation time.
        """
        memories = await self.get_for_thread(thread_id)
        scored: list[tuple[int, int, int, MemoryRecord]] = []
        for m in memories:
            usage = await self.get_usage(m.id)
            use_count = int(usage.get("use_count", 0) or 0)
            last_used = int(usage.get("last_used_at", 0) or 0)
            scored.append((use_count, last_used, m.created_at, m))
        scored.sort(key=lambda s: (s[0], s[1], s[2]), reverse=True)
        return [m for _, _, _, m in scored[:limit]]

    async def format_for_injection(self, thread_id: str) -> str | None:
        """
        Return memories formatted for injection into the system prompt,
        or None if no memories exist.

        Combines two layers:
          - semantic: cross-thread domain facts and workflows (capped at 15)
          - episodic: this thread's ranked turn observations (capped at 40)
        """
        episodic = await self.get_ranked_for_injection(thread_id, limit=40)
        semantic = await self.get_semantic_memories(limit=15)
        # Deduplicate: exclude semantic records already in episodic (edge case)
        episodic_ids = {m.id for m in episodic}
        semantic = [m for m in semantic if m.id not in episodic_ids]

        if not episodic and not semantic:
            return None

        sections: list[str] = []
        if semantic:
            sections.append("## Project Knowledge")
            sections.extend(f"- {m.content}" for m in semantic)
        if episodic:
            sections.append("## This Session")
            sections.extend(f"- {m.content}" for m in episodic)

        return "# Agent Memory\n\nThings I have learned:\n\n" + "\n".join(sections)

    async def gc_stale_memories(
        self,
        thread_id: str,
        max_age_days: int = 30,
        max_count: int = 200,
    ) -> int:
        """
        Delete stale memories for a thread.

        Two passes:
          1. Age-based: remove records older than max_age_days.
          2. Count-based: if more than max_count records remain, drop the
             oldest ones (by created_at) until only max_count survive.

        Returns the total number of deleted records.
        """
        db = get_db()
        cutoff = int(time.time()) - max_age_days * 86_400
        deleted = 0

        async with db.transaction():
            # Pass 1 — age-based eviction (episodic only — semantic memories are domain
            # knowledge and survive thread-level GC)
            cur = await db.conn.execute(
                "DELETE FROM memories WHERE thread_id = ? AND created_at < ? "
                "AND memory_scope != 'semantic'",
                (thread_id, cutoff),
            )
            deleted += cur.rowcount

            # Pass 2 — count-based eviction (keep the newest max_count, episodic only)
            async with db.conn.execute(
                "SELECT COUNT(*) AS cnt FROM memories WHERE thread_id = ? "
                "AND memory_scope != 'semantic'",
                (thread_id,),
            ) as count_cur:
                row = await count_cur.fetchone()
            count = row["cnt"] if row else 0

            if count > max_count:
                excess = count - max_count
                cur2 = await db.conn.execute(
                    "DELETE FROM memories WHERE id IN ("
                    "  SELECT id FROM memories WHERE thread_id = ? "
                    "  AND memory_scope != 'semantic' "
                    "  ORDER BY created_at ASC LIMIT ?"
                    ")",
                    (thread_id, excess),
                )
                deleted += cur2.rowcount

        return deleted


memory_store = MemoryStore()
