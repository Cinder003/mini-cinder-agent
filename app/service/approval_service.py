from __future__ import annotations

"""
Approval service: guardian-style approval gates.

Mirrors cinder-rs/core/src/guardian/approval_request.rs and review_session.rs.

Each tool call that requires approval goes through this service:
  1. Agent loop calls request_approval() → suspends waiting for a decision.
  2. Client POSTs to /approve with accept/reject.
  3. The agent loop resumes with the decision.

Features:
- Per-item asyncio.Event gates (fast path when decision arrives).
- Configurable timeout (default 120 s) → auto-approve on timeout.
- Risk-level metadata attached to each request so the UI can show context.
- Audit log (in-process; persisted to SQLite via turn_items on completion).
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_APPROVAL_TIMEOUT: float = 120.0


@dataclass
class ApprovalRequest:
    key: str                       # "{turn_id}:{item_id}"
    turn_id: str
    thread_id: str
    item_id: str
    action_type: str               # "shell" | "file_change" | "mcp_tool"
    command_or_patch: str          # what is being approved
    risk_level: str = "low"        # safe/low/medium/high/critical
    requested_at: float = field(default_factory=time.time)
    decision: str | None = None    # "accept" | "reject"
    reason: str | None = None
    decided_at: float | None = None


class ApprovalService:
    """Process-level approval gate registry."""

    def __init__(self) -> None:
        self._events: dict[str, asyncio.Event] = {}
        self._requests: dict[str, ApprovalRequest] = {}
        # Parent bubbled approval key -> canonical child approval key.
        self._aliases: dict[str, str] = {}

    # ------------------------------------------------------------------ #
    # Agent-side: request approval and wait
    # ------------------------------------------------------------------ #

    async def request_approval(
        self,
        key: str,
        turn_id: str,
        thread_id: str,
        item_id: str,
        action_type: str,
        command_or_patch: str,
        risk_level: str = "low",
        timeout: float = DEFAULT_APPROVAL_TIMEOUT,
    ) -> str:
        """
        Register an approval gate and wait for a decision.

        Returns "accept" or "reject".
        Auto-accepts after ``timeout`` seconds if no decision is posted.
        """
        req = ApprovalRequest(
            key=key,
            turn_id=turn_id,
            thread_id=thread_id,
            item_id=item_id,
            action_type=action_type,
            command_or_patch=command_or_patch,
            risk_level=risk_level,
        )
        event = asyncio.Event()
        self._events[key] = event
        self._requests[key] = req

        try:
            await asyncio.wait_for(event.wait(), timeout=timeout)
            decision = req.decision or "accept"
        except asyncio.TimeoutError:
            logger.warning("Approval timeout for %s — auto-accepting", key)
            decision = "accept"
        finally:
            self._events.pop(key, None)
            self._requests.pop(key, None)

        return decision

    def link_alias(self, alias_key: str, target_key: str) -> None:
        """Link a bubbled/alternate key to the canonical approval request key."""
        if alias_key and target_key and alias_key != target_key:
            self._aliases[alias_key] = target_key

    # ------------------------------------------------------------------ #
    # Client-side: post a decision
    # ------------------------------------------------------------------ #

    def resolve(self, key: str, decision: str, reason: str | None = None) -> bool:
        """
        Post a decision for an outstanding approval request.

        Returns True if the key existed, False if it was already resolved or
        unknown (e.g. already timed out).
        """
        canonical_key = self._aliases.get(key, key)
        req = self._requests.get(canonical_key)
        event = self._events.get(canonical_key)
        if req is None or event is None:
            return False
        req.decision = "reject" if str(decision).lower() == "reject" else "accept"
        req.reason = reason
        req.decided_at = time.time()
        event.set()
        # Clear alias once resolved.
        self._aliases = {k: v for k, v in self._aliases.items() if v != canonical_key}
        return True

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #

    def pending_requests(self) -> list[ApprovalRequest]:
        """Return all currently-pending approval requests."""
        return list(self._requests.values())

    def get_request(self, key: str) -> ApprovalRequest | None:
        return self._requests.get(key)

    def is_pending(self, key: str) -> bool:
        canonical_key = self._aliases.get(key, key)
        return canonical_key in self._requests

    # ------------------------------------------------------------------ #
    # Compatibility shims for the legacy storage.memory gate API
    # ------------------------------------------------------------------ #

    def create_gate(self, key: str) -> asyncio.Event:
        """Legacy API: create a gate event (used by agent.py directly)."""
        event = asyncio.Event()
        self._events[key] = event
        return event

    async def wait_gate(self, key: str, timeout: float = DEFAULT_APPROVAL_TIMEOUT) -> str:
        """Legacy API: wait for a gate decision."""
        event = self._events.get(key)
        if event is None:
            return "accept"
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout)
            req = self._requests.get(key)
            return (req.decision if req else None) or "accept"
        except asyncio.TimeoutError:
            return "accept"
        finally:
            self._events.pop(key, None)
            self._requests.pop(key, None)

    def resolve_gate(self, key: str, decision: str) -> None:
        """Legacy API: resolve a gate."""
        req = self._requests.get(key)
        if req:
            req.decision = decision
        event = self._events.get(key)
        if event:
            event.set()


# Module-level singleton
approval_service = ApprovalService()
