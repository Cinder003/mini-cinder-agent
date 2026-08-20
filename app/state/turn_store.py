from __future__ import annotations

"""
Durable turn + turn-item storage backed by SQLite.

Mirrors cinder-rs thread_state and the item/event persistence in the app-server.
"""

import json
import time
import uuid
from typing import Any

from .db import get_db
from ..models.schemas import TurnRecord, TokenUsage, Error, ThreadItem
from ..models.enums import TurnStatus
from ..errors import TurnNotFoundError


class TurnStore:

    # ------------------------------------------------------------------ #
    # Create
    # ------------------------------------------------------------------ #

    async def create(self, thread_id: str) -> TurnRecord:
        turn_id = str(uuid.uuid4())
        now = int(time.time())
        record = TurnRecord(id=turn_id, thread_id=thread_id, created_at=now)
        db = get_db()
        async with db.transaction():
            await db.conn.execute(
                "INSERT INTO turns (id, thread_id, status, created_at) VALUES (?,?,?,?)",
                (turn_id, thread_id, record.status.value, now),
            )
        return record

    # ------------------------------------------------------------------ #
    # Read
    # ------------------------------------------------------------------ #

    async def get(self, turn_id: str) -> TurnRecord:
        db = get_db()
        async with db.conn.execute("SELECT * FROM turns WHERE id = ?", (turn_id,)) as cur:
            row = await cur.fetchone()
        if row is None:
            raise TurnNotFoundError(turn_id)
        items = await self._get_items(turn_id)
        return self._row_to_record(row, items)

    async def list_for_thread(self, thread_id: str) -> list[TurnRecord]:
        db = get_db()
        async with db.conn.execute(
            "SELECT * FROM turns WHERE thread_id = ? ORDER BY created_at", (thread_id,)
        ) as cur:
            rows = await cur.fetchall()
        result = []
        for row in rows:
            items = await self._get_items(row["id"])
            result.append(self._row_to_record(row, items))
        return result

    # ------------------------------------------------------------------ #
    # Update status
    # ------------------------------------------------------------------ #

    async def update(self, turn_id: str, **kwargs: Any) -> TurnRecord:
        col_map = {
            "status": "status",
            "stop_reason": "stop_reason",
            "error_json": "error_json",
            "usage_json": "usage_json",
            "completed_at": "completed_at",
        }
        sets = []
        values: list[Any] = []
        for k, v in kwargs.items():
            col = col_map.get(k)
            if col is None:
                continue
            if hasattr(v, "value"):
                v = v.value
            sets.append(f"{col} = ?")
            values.append(v)
        if sets:
            values.append(turn_id)
            db = get_db()
            async with db.transaction():
                await db.conn.execute(
                    f"UPDATE turns SET {', '.join(sets)} WHERE id = ?", values
                )
        return await self.get(turn_id)

    async def mark_running(self, turn_id: str) -> TurnRecord:
        return await self.update(turn_id, status=TurnStatus.running)

    async def mark_completed(
        self,
        turn_id: str,
        usage: TokenUsage | None = None,
        stop_reason: str | None = None,
    ) -> TurnRecord:
        kwargs: dict[str, Any] = {
            "status": TurnStatus.completed,
            "completed_at": int(time.time()),
        }
        if stop_reason is not None:
            kwargs["stop_reason"] = stop_reason
        if usage:
            kwargs["usage_json"] = json.dumps(usage.model_dump())
        return await self.update(turn_id, **kwargs)

    async def mark_failed(self, turn_id: str, message: str) -> TurnRecord:
        error = Error(message=message)
        return await self.update(
            turn_id,
            status=TurnStatus.failed,
            error_json=json.dumps(error.model_dump()),
            completed_at=int(time.time()),
        )

    async def mark_interrupted(self, turn_id: str) -> TurnRecord:
        return await self.update(
            turn_id,
            status=TurnStatus.interrupted,
            completed_at=int(time.time()),
        )

    async def mark_incomplete_interrupted(self) -> int:
        """
        Mark turns left pending/running by a previous process as interrupted.

        Background asyncio tasks cannot survive a server restart. Persisted
        turns in these states are therefore stale runtime state, not live work.
        """
        db = get_db()
        now = int(time.time())
        async with db.transaction():
            cur = await db.conn.execute(
                """
                UPDATE turns
                   SET status = ?, completed_at = ?
                 WHERE status IN (?, ?)
                """,
                (
                    TurnStatus.interrupted.value,
                    now,
                    TurnStatus.pending.value,
                    TurnStatus.running.value,
                ),
            )
        return cur.rowcount or 0

    # ------------------------------------------------------------------ #
    # Items
    # ------------------------------------------------------------------ #

    async def append_item(self, turn_id: str, thread_id: str, item: ThreadItem) -> None:
        db = get_db()
        now = int(time.time())
        # Get current max seq
        async with db.conn.execute(
            "SELECT COALESCE(MAX(seq), -1) as mx FROM turn_items WHERE turn_id = ?",
            (turn_id,),
        ) as cur:
            row = await cur.fetchone()
        seq = (row["mx"] + 1) if row else 0

        async with db.transaction():
            await db.conn.execute(
                """INSERT INTO turn_items (id, turn_id, thread_id, seq, type, data_json, created_at)
                   VALUES (?,?,?,?,?,?,?)""",
                (
                    item.id,
                    turn_id,
                    thread_id,
                    seq,
                    item.type.value,
                    item.model_dump_json(),
                    now,
                ),
            )

    async def _get_items(self, turn_id: str) -> list[ThreadItem]:
        db = get_db()
        async with db.conn.execute(
            "SELECT type, data_json FROM turn_items WHERE turn_id = ? ORDER BY seq",
            (turn_id,),
        ) as cur:
            rows = await cur.fetchall()

        from ..models.schemas import (
            AgentMessageItem,
            CommandExecutionItem,
            FileChangeItem,
            PlanItem,
            ReasoningItem,
        )
        from ..models.enums import ItemType

        items: list[ThreadItem] = []
        _type_map = {
            ItemType.agent_message.value: AgentMessageItem,
            ItemType.command_execution.value: CommandExecutionItem,
            ItemType.file_change.value: FileChangeItem,
            ItemType.plan.value: PlanItem,
            ItemType.reasoning.value: ReasoningItem,
        }
        for row in rows:
            cls = _type_map.get(row["type"])
            if cls is None:
                continue
            try:
                items.append(cls.model_validate_json(row["data_json"]))
            except Exception:
                pass
        return items

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _row_to_record(row: Any, items: list[ThreadItem]) -> TurnRecord:
        usage = None
        if row["usage_json"]:
            try:
                usage = TokenUsage.model_validate_json(row["usage_json"])
            except Exception:
                pass
        error = None
        if row["error_json"]:
            try:
                error = Error.model_validate_json(row["error_json"])
            except Exception:
                pass
        return TurnRecord(
            id=row["id"],
            thread_id=row["thread_id"],
            status=TurnStatus(row["status"]),
            stop_reason=row["stop_reason"] if "stop_reason" in row.keys() else None,
            error=error,
            items=items,
            usage=usage,
            created_at=row["created_at"],
            completed_at=row["completed_at"],
        )


# Module-level singleton
turn_store = TurnStore()
