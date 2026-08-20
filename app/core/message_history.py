from __future__ import annotations

"""
Message history with rolling-window truncation.

Mirrors cinder-rs/core/src/message_history.rs and
             cinder-rs/core/src/thread_rollout_truncation.rs

Responsibilities:
- Maintain a capped, ordered history of conversation messages.
- Truncate oldest tool-result messages when the history grows too large.
- Provide remove_first_item() for context-window-exceeded recovery
  (used by compact.py retry loop — mirrors Rust compact.rs behaviour).
- Track ghost snapshots (git snapshot markers) separately so they are
  preserved across compaction events.
"""

import logging
from copy import deepcopy
from typing import Any

from .context_manager import (
    ConversationMessage,
    approx_history_tokens,
    approx_message_tokens,
    prune_old_tool_outputs,
)

logger = logging.getLogger(__name__)

# Maximum number of messages to keep in live history before forced truncation.
# Mirrors message_history.rs MAX_HISTORY_ITEMS
MAX_HISTORY_ITEMS: int = 200

# When truncating, keep at least this many recent messages intact.
# Mirrors thread_rollout_truncation.rs MIN_KEEP_RECENT
MIN_KEEP_RECENT: int = 10

# Soft token cap before prune_old_tool_outputs is invoked.
SOFT_TOKEN_CAP: int = 120_000


class MessageHistory:
    """
    Stateful, bounded conversation history.

    Mirrors the Rust History struct from context_manager/history.rs.
    It is owned by a single agent turn and is NOT shared across turns;
    a new instance is created (or cloned from the rollout) at each turn start.
    """

    def __init__(self, messages: list[ConversationMessage] | None = None) -> None:
        self._messages: list[ConversationMessage] = list(messages or [])
        # Ghost snapshots are preserved across compaction (git markers).
        self._ghost_snapshots: list[ConversationMessage] = []
        # Codex port: history versioning (context_manager/history.rs _version field).
        # Bumped on compaction and rollback so callers can detect stale references
        # without deep-comparing message lists.
        self._version: int = 0
        # Codex port: reference context snapshot (history.rs reference_context_item).
        # A snapshot of messages as they were at the last API call.  Used to diff
        # what actually changed so unchanged instructions aren't re-injected next turn.
        self._reference_snapshot: list[ConversationMessage] | None = None

    # ------------------------------------------------------------------ #
    # Mutation
    # ------------------------------------------------------------------ #

    def record(self, message: ConversationMessage) -> None:
        """Append a message and enforce the item cap."""
        self._messages.append(message)
        self._enforce_cap()

    def record_many(self, messages: list[ConversationMessage]) -> None:
        for msg in messages:
            self._messages.append(msg)
        self._enforce_cap()

    def record_ghost_snapshot(self, snapshot_msg: ConversationMessage) -> None:
        """Record a ghost snapshot marker (preserved separately across compaction)."""
        self._ghost_snapshots.append(snapshot_msg)

    def remove_first_item(self) -> bool:
        """
        Remove the oldest message to reduce context size.

        Mirrors compact.rs: `history.remove_first_item()`.
        Returns True if an item was removed, False if history was already empty.
        """
        if not self._messages:
            return False
        removed = self._messages.pop(0)
        self._version += 1
        self._reference_snapshot = None  # snapshot invalid after rollback
        logger.debug(
            "MessageHistory: removed oldest message (role=%s) to reduce context",
            removed.get("role", "?"),
        )
        return True

    def replace_with_compacted(self, compacted: list[ConversationMessage]) -> None:
        """
        Replace history with a compacted version.

        Mirrors Session::replace_compacted_history from Rust.
        Ghost snapshots are re-appended after replacement so they survive compaction.
        Bumps the version counter and clears the reference snapshot so the next
        turn re-injects full context (Codex history.rs: clear reference on compaction).
        """
        self._messages = list(compacted)
        for snap in self._ghost_snapshots:
            self._messages.append(snap)
        self._ghost_snapshots.clear()
        self._version += 1
        self._reference_snapshot = None

    # ------------------------------------------------------------------ #
    # Read
    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    # Versioning & reference snapshots  (Codex port: history.rs)
    # ------------------------------------------------------------------ #

    @property
    def version(self) -> int:
        """Monotonically increasing counter; bumped on compaction and rollback."""
        return self._version

    def take_reference_snapshot(self) -> None:
        """
        Capture the current message list as the reference baseline.

        Called just before each API request.  The snapshot lets the next turn
        diff what actually changed so unchanged system-prompt chunks don't need
        re-injection (mirrors Codex reference_context_item logic).
        """
        self._reference_snapshot = list(self._messages)

    def messages_since_snapshot(self) -> list[ConversationMessage]:
        """
        Return messages added after the last reference snapshot.

        If no snapshot exists, returns all messages (full context needed).
        """
        if self._reference_snapshot is None:
            return list(self._messages)
        snap_len = len(self._reference_snapshot)
        return list(self._messages[snap_len:])

    def snapshot_is_stale(self) -> bool:
        """True if history has grown or changed since the last snapshot."""
        if self._reference_snapshot is None:
            return True
        return self._messages != self._reference_snapshot

    def messages(self) -> list[ConversationMessage]:
        """Return a shallow copy of the current message list."""
        return list(self._messages)

    def raw(self) -> list[ConversationMessage]:
        """Return the internal list (no copy — caller must not mutate)."""
        return self._messages

    def __len__(self) -> int:
        return len(self._messages)

    def approx_tokens(self) -> int:
        return approx_history_tokens(self._messages)

    def clone(self) -> "MessageHistory":
        """Deep-clone for use in compaction (mirrors Rust sess.clone_history())."""
        h = MessageHistory(deepcopy(self._messages))
        h._ghost_snapshots = deepcopy(self._ghost_snapshots)
        return h

    # ------------------------------------------------------------------ #
    # Soft pruning (mirrors thread_rollout_truncation.rs)
    # ------------------------------------------------------------------ #

    def prune_if_needed(self) -> int:
        """
        Prune old tool outputs if the token count exceeds SOFT_TOKEN_CAP.

        Mirrors ThreadRolloutTruncation logic: compress old tool_result
        messages while keeping the most recent MIN_KEEP_RECENT ones intact.

        Returns the number of characters saved (approximation).
        """
        if self.approx_tokens() <= SOFT_TOKEN_CAP:
            return 0

        before = sum(approx_message_tokens(m) for m in self._messages)
        pruned = prune_old_tool_outputs(self._messages, keep_last_n=MIN_KEEP_RECENT)
        self._messages = pruned
        after = sum(approx_message_tokens(m) for m in self._messages)
        saved = (before - after) * 4  # tokens → approx chars
        if saved > 0:
            logger.debug("MessageHistory: pruned ~%d chars from old tool outputs", saved)
        return saved

    # ------------------------------------------------------------------ #
    # Hard cap enforcement
    # ------------------------------------------------------------------ #

    def _enforce_cap(self) -> None:
        """
        Drop the oldest messages when MAX_HISTORY_ITEMS is exceeded.

        Mirrors message_history.rs truncation: always keep the last
        MAX_HISTORY_ITEMS messages, never dropping below MIN_KEEP_RECENT.
        """
        if len(self._messages) <= MAX_HISTORY_ITEMS:
            return
        drop_count = len(self._messages) - MAX_HISTORY_ITEMS
        # Never drop so many that we go below MIN_KEEP_RECENT
        safe_drop = min(drop_count, len(self._messages) - MIN_KEEP_RECENT)
        if safe_drop <= 0:
            return
        self._messages = self._messages[safe_drop:]
        logger.debug("MessageHistory: hard-capped; dropped %d oldest messages", safe_drop)


# ---------------------------------------------------------------------------
# Rollout reconstruction (mirrors session/rollout_reconstruction.rs)
# ---------------------------------------------------------------------------


def build_history_from_rollout(
    rollout_messages: list[dict[str, Any]],
    *,
    max_tokens: int = SOFT_TOKEN_CAP,
) -> MessageHistory:
    """
    Reconstruct a MessageHistory from a persisted rollout.

    Mirrors rollout_reconstruction.rs: the rollout may be arbitrarily long
    (it was built across multiple server restarts).  We:
    1. Load all messages.
    2. Apply soft pruning.
    3. If still over budget, trim from the front.

    The intent is to give the agent the richest possible context without
    exceeding max_tokens.
    """
    history = MessageHistory(rollout_messages)

    # Step 1: soft prune (compress old tool results)
    history.prune_if_needed()

    # Step 2: hard trim from the front if still over budget
    trimmed = 0
    while history.approx_tokens() > max_tokens and len(history) > MIN_KEEP_RECENT:
        history.remove_first_item()
        trimmed += 1

    if trimmed:
        logger.info(
            "build_history_from_rollout: trimmed %d message(s) to fit %d-token budget",
            trimmed,
            max_tokens,
        )

    return history
