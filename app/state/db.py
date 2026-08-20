from __future__ import annotations

"""
SQLite database initialisation and connection pool.

Mirrors cinder-rs state_db (cinder-rs/core/src/state_db_bridge.rs).

Uses aiosqlite for async access.  A single WAL-mode database file stores
threads, turns, items, conversation rollouts, and agent memories.

The module exposes a process-level singleton via ``get_db()``.
Call ``init_db()`` once at application startup (lifespan event).
"""

import asyncio
import logging
import os
import pathlib
from contextlib import asynccontextmanager
from typing import AsyncIterator

import aiosqlite

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Schema DDL
# ---------------------------------------------------------------------------

_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS threads (
    id          TEXT PRIMARY KEY,
    parent_thread_id TEXT,
    status      TEXT NOT NULL DEFAULT 'active',
    name        TEXT,
    model       TEXT,
    model_provider TEXT,
    cwd         TEXT,
    personality TEXT,
    approval_policy TEXT,
    base_instructions TEXT,
    developer_instructions TEXT,
    config_json TEXT,
    sandbox     TEXT,
    ephemeral   INTEGER NOT NULL DEFAULT 0,
    created_at  INTEGER NOT NULL,
    updated_at  INTEGER NOT NULL,
    archived_at INTEGER
);

CREATE TABLE IF NOT EXISTS turns (
    id           TEXT PRIMARY KEY,
    thread_id    TEXT NOT NULL REFERENCES threads(id),
    status       TEXT NOT NULL DEFAULT 'pending',
    stop_reason  TEXT,
    error_json   TEXT,
    usage_json   TEXT,
    created_at   INTEGER NOT NULL,
    completed_at INTEGER
);

CREATE TABLE IF NOT EXISTS turn_items (
    id          TEXT PRIMARY KEY,
    turn_id     TEXT NOT NULL REFERENCES turns(id),
    thread_id   TEXT NOT NULL,
    seq         INTEGER NOT NULL,
    type        TEXT NOT NULL,
    data_json   TEXT NOT NULL,
    created_at  INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS rollout_messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id   TEXT NOT NULL REFERENCES threads(id),
    seq         INTEGER NOT NULL,
    role        TEXT NOT NULL,
    content_json TEXT NOT NULL,
    created_at  INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    id          TEXT PRIMARY KEY,
    thread_id   TEXT NOT NULL REFERENCES threads(id),
    turn_id     TEXT NOT NULL,
    content     TEXT NOT NULL,
    memory_type TEXT NOT NULL DEFAULT 'raw',
    created_at  INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_metadata (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Durable SSE event log: enables replay on client reconnect via Last-Event-ID.
-- seq is the AUTOINCREMENT rowid, used as the SSE event id.
CREATE TABLE IF NOT EXISTS turn_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id     TEXT NOT NULL,
    event_json  TEXT NOT NULL,
    created_at  INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_turns_thread     ON turns(thread_id);
CREATE INDEX IF NOT EXISTS idx_turn_items_turn  ON turn_items(turn_id, seq);
CREATE INDEX IF NOT EXISTS idx_rollout_thread   ON rollout_messages(thread_id, seq);
CREATE INDEX IF NOT EXISTS idx_memories_thread  ON memories(thread_id);
CREATE INDEX IF NOT EXISTS idx_turn_events_turn ON turn_events(turn_id, id);
"""

# ---------------------------------------------------------------------------
# DB path
# ---------------------------------------------------------------------------


def _default_db_path() -> pathlib.Path:
    data_dir = pathlib.Path(os.environ.get("CINDER_STATE_DIR", pathlib.Path.home() / ".cinder" / "state"))
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir / "cinder_fastapi.db"


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------


class _DB:
    """Thin wrapper around an aiosqlite connection held open for the process lifetime."""

    def __init__(self, path: pathlib.Path) -> None:
        self._path = path
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        async with self._lock:
            if self._conn is not None:
                return
            logger.info("Opening SQLite database at %s", self._path)
            conn = await aiosqlite.connect(str(self._path))
            conn.row_factory = aiosqlite.Row
            await conn.executescript(_SCHEMA)
            try:
                await conn.execute("ALTER TABLE threads ADD COLUMN parent_thread_id TEXT")
            except Exception:
                pass
            try:
                await conn.execute("ALTER TABLE turns ADD COLUMN stop_reason TEXT")
            except Exception:
                pass
            # #10 Semantic/episodic memory split: scope column differentiates
            # domain facts (semantic, global) from turn observations (episodic, thread-local).
            try:
                await conn.execute(
                    "ALTER TABLE memories ADD COLUMN memory_scope TEXT NOT NULL DEFAULT 'episodic'"
                )
            except Exception:
                pass
            await conn.commit()
            self._conn = conn
            logger.info("SQLite database ready")

    async def close(self) -> None:
        async with self._lock:
            if self._conn is not None:
                await self._conn.close()
                self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database not initialised — call init_db() first")
        return self._conn

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[aiosqlite.Connection]:
        """Context manager that commits on exit and rolls back on exception."""
        async with self._lock:
            try:
                yield self.conn
                await self.conn.commit()
            except Exception:
                await self.conn.rollback()
                raise


_db_instance: _DB | None = None
_db_path: pathlib.Path | None = None


def _get_db_path() -> pathlib.Path:
    global _db_path
    if _db_path is None:
        _db_path = _default_db_path()
    return _db_path


def configure_db_path(path: str | pathlib.Path) -> None:
    """Override the database path before calling init_db()."""
    global _db_path
    _db_path = pathlib.Path(path)


async def init_db() -> None:
    """Initialise the database.  Call once from the FastAPI lifespan."""
    global _db_instance
    if _db_instance is None:
        _db_instance = _DB(_get_db_path())
    await _db_instance.connect()


async def close_db() -> None:
    """Close the database connection.  Call from the FastAPI lifespan shutdown."""
    global _db_instance
    if _db_instance is not None:
        await _db_instance.close()
        _db_instance = None


def get_db() -> _DB:
    """Return the process-level DB singleton (raises if not initialised)."""
    if _db_instance is None:
        raise RuntimeError("Database not initialised — call await init_db() first")
    return _db_instance
