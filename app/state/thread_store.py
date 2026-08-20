from __future__ import annotations

"""
Durable thread storage backed by SQLite.

Mirrors the thread lifecycle from cinder-rs/core/src/thread_manager.rs and
the rollout reconstruction in cinder-rs/core/src/cinder/rollout_reconstruction.rs.
"""

import json
import time
import uuid
from typing import Any

from .db import get_db
from ..models.schemas import ThreadRecord
from ..models.enums import ThreadStatus
from ..errors import ThreadNotFoundError


class ThreadStore:
    """All thread CRUD operations against SQLite."""

    # ------------------------------------------------------------------ #
    # Create
    # ------------------------------------------------------------------ #

    async def create(self, **kwargs: Any) -> ThreadRecord:
        thread_id = str(uuid.uuid4())
        now = int(time.time())
        record = ThreadRecord(id=thread_id, created_at=now, updated_at=now, **kwargs)
        db = get_db()
        async with db.transaction():
            await db.conn.execute(
                """
                INSERT INTO threads
                  (id, parent_thread_id, status, name, model, model_provider, cwd, personality,
                   approval_policy, base_instructions, developer_instructions,
                   config_json, sandbox, ephemeral, created_at, updated_at)
                VALUES
                  (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    record.id,
                    record.parent_thread_id,
                    record.status.value,
                    record.name,
                    record.model,
                    record.model_provider,
                    record.cwd,
                    record.personality.value if record.personality else None,
                    record.approval_policy.value if record.approval_policy else None,
                    record.base_instructions,
                    record.developer_instructions,
                    json.dumps(record.config) if record.config else None,
                    record.sandbox.value if record.sandbox else None,
                    1 if record.ephemeral else 0,
                    record.created_at,
                    record.updated_at,
                ),
            )
        return record

    # ------------------------------------------------------------------ #
    # Read
    # ------------------------------------------------------------------ #

    async def get(self, thread_id: str) -> ThreadRecord:
        db = get_db()
        async with db.conn.execute(
            "SELECT * FROM threads WHERE id = ?", (thread_id,)
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            raise ThreadNotFoundError(thread_id)
        return self._row_to_record(row, await self._get_turn_ids(thread_id))

    async def get_children(self, parent_thread_id: str) -> list[ThreadRecord]:
        db = get_db()
        async with db.conn.execute(
            "SELECT * FROM threads WHERE parent_thread_id = ? ORDER BY created_at DESC", (parent_thread_id,)
        ) as cur:
            rows = await cur.fetchall()
        
        records: list[ThreadRecord] = []
        for row in rows:
            turn_ids = await self._get_turn_ids(row["id"])
            records.append(self._row_to_record(row, turn_ids))
        return records

    async def list(
        self,
        *,
        archived: bool | None = None,
        limit: int = 50,
        cursor: str | None = None,
    ) -> tuple[list[ThreadRecord], str | None]:
        db = get_db()
        conditions = []
        params: list[Any] = []

        if archived is True:
            conditions.append("status = 'archived'")
        elif archived is False:
            conditions.append("status != 'archived'")

        offset = 0
        if cursor:
            try:
                offset = int(cursor)
            except ValueError:
                offset = 0

        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        query = f"""
            SELECT * FROM threads
            {where}
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
        """
        params.extend([limit + 1, offset])

        async with db.conn.execute(query, params) as cur:
            rows = await cur.fetchall()

        has_more = len(rows) > limit
        rows = rows[:limit]

        records: list[ThreadRecord] = []
        for row in rows:
            turn_ids = await self._get_turn_ids(row["id"])
            records.append(self._row_to_record(row, turn_ids))

        next_cursor = str(offset + limit) if has_more else None
        return records, next_cursor

    # ------------------------------------------------------------------ #
    # Update
    # ------------------------------------------------------------------ #

    async def update(self, thread_id: str, **kwargs: Any) -> ThreadRecord:
        await self.get(thread_id)  # ensure exists
        now = int(time.time())
        kwargs["updated_at"] = now

        # Map Python field names to column names
        col_map = {
            "status": "status",
            "name": "name",
            "model": "model",
            "model_provider": "model_provider",
            "cwd": "cwd",
            "personality": "personality",
            "approval_policy": "approval_policy",
            "base_instructions": "base_instructions",
            "developer_instructions": "developer_instructions",
            "config": "config_json",
            "sandbox": "sandbox",
            "ephemeral": "ephemeral",
            "updated_at": "updated_at",
            "archived_at": "archived_at",
        }

        sets = []
        values: list[Any] = []
        for k, v in kwargs.items():
            col = col_map.get(k)
            if col is None:
                continue
            # Serialise enum values
            if hasattr(v, "value"):
                v = v.value
            if k == "config":
                v = json.dumps(v) if v else None
            if k == "ephemeral":
                v = 1 if v else 0
            sets.append(f"{col} = ?")
            values.append(v)

        if not sets:
            return await self.get(thread_id)

        values.append(thread_id)
        db = get_db()
        async with db.transaction():
            await db.conn.execute(
                f"UPDATE threads SET {', '.join(sets)} WHERE id = ?", values
            )
        return await self.get(thread_id)

    async def archive(self, thread_id: str) -> ThreadRecord:
        return await self.update(
            thread_id,
            status=ThreadStatus.archived,
            archived_at=int(time.time()),
        )

    async def unarchive(self, thread_id: str) -> ThreadRecord:
        return await self.update(thread_id, status=ThreadStatus.active, archived_at=None)

    async def delete(self, thread_id: str) -> None:
        """
        Permanently delete a thread record and all its turn records from SQLite.
        Mirrors cinder-rs thread_manager.rs delete path.
        """
        db = get_db()
        async with db.transaction():
            # Cascade delete turns first (FK may not be enforced; delete explicitly)
            await db.conn.execute("DELETE FROM turns WHERE thread_id = ?", (thread_id,))
            await db.conn.execute("DELETE FROM turn_items WHERE thread_id = ?", (thread_id,))
            await db.conn.execute("DELETE FROM threads WHERE id = ?", (thread_id,))

    async def fork(
        self,
        source_id: str,
        *,
        snapshot_messages: list[dict[str, Any]] | None = None,
        **overrides: Any,
    ) -> ThreadRecord:
        source = await self.get(source_id)
        data = source.model_dump(exclude={"id", "turn_ids", "created_at", "updated_at"})
        data.update(overrides)
        forked = await self.create(**data)
        # Copy rollout messages (or persist a caller-provided snapshot).
        if snapshot_messages is not None:
            from .rollout_store import rollout_store

            await rollout_store.replace_messages(forked.id, snapshot_messages)
            return forked

        db = get_db()
        async with db.conn.execute(
            "SELECT * FROM rollout_messages WHERE thread_id = ? ORDER BY seq",
            (source_id,),
        ) as cur:
            rows = await cur.fetchall()
        if rows:
            now = int(time.time())
            async with db.transaction():
                for idx, row in enumerate(rows):
                    await db.conn.execute(
                        "INSERT INTO rollout_messages (thread_id, seq, role, content_json, created_at) VALUES (?,?,?,?,?)",
                        (forked.id, idx, row["role"], row["content_json"], now),
                    )
        return forked

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    async def _get_turn_ids(self, thread_id: str) -> list[str]:
        db = get_db()
        async with db.conn.execute(
            "SELECT id FROM turns WHERE thread_id = ? ORDER BY created_at", (thread_id,)
        ) as cur:
            rows = await cur.fetchall()
        return [r["id"] for r in rows]

    @staticmethod
    def _row_to_record(row: Any, turn_ids: list[str]) -> ThreadRecord:
        from ..models.enums import Personality, AskForApproval, SandboxMode

        def _enum(cls, val):
            try:
                return cls(val) if val else None
            except ValueError:
                return None

        return ThreadRecord(
            id=row["id"],
            parent_thread_id=row["parent_thread_id"] if "parent_thread_id" in row.keys() else None,
            status=ThreadStatus(row["status"]),
            name=row["name"],
            model=row["model"],
            model_provider=row["model_provider"],
            cwd=row["cwd"],
            personality=_enum(Personality, row["personality"]),
            approval_policy=_enum(AskForApproval, row["approval_policy"]),
            base_instructions=row["base_instructions"],
            developer_instructions=row["developer_instructions"],
            config=json.loads(row["config_json"]) if row["config_json"] else None,
            sandbox=_enum(SandboxMode, row["sandbox"]),
            ephemeral=bool(row["ephemeral"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            archived_at=row["archived_at"],
            turn_ids=turn_ids,
        )


# Module-level singleton
thread_store = ThreadStore()
