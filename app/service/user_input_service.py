from __future__ import annotations

"""
User input gate service for request_user_input tool calls.

This mirrors the approval-gate pattern: the agent emits a request event and
waits until the client posts structured answers.
"""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class UserInputRequest:
    key: str
    turn_id: str
    thread_id: str
    item_id: str
    questions: list[dict[str, Any]]
    requested_at: float = field(default_factory=time.time)
    answers: dict[str, Any] | None = None
    resolved_at: float | None = None


class UserInputService:
    def __init__(self) -> None:
        self._events: dict[str, asyncio.Event] = {}
        self._requests: dict[str, UserInputRequest] = {}

    async def request_input(
        self,
        *,
        key: str,
        turn_id: str,
        thread_id: str,
        item_id: str,
        questions: list[dict[str, Any]],
        timeout: float = 600.0,
    ) -> dict[str, Any]:
        event = asyncio.Event()
        self._events[key] = event
        self._requests[key] = UserInputRequest(
            key=key,
            turn_id=turn_id,
            thread_id=thread_id,
            item_id=item_id,
            questions=questions,
        )
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout)
            req = self._requests.get(key)
            if req and isinstance(req.answers, dict):
                return req.answers
            return {}
        except asyncio.TimeoutError:
            return {}
        finally:
            self._events.pop(key, None)
            self._requests.pop(key, None)

    def resolve_input(self, key: str, answers: dict[str, Any]) -> bool:
        req = self._requests.get(key)
        event = self._events.get(key)
        if req is None or event is None:
            return False
        req.answers = answers
        req.resolved_at = time.time()
        event.set()
        return True

    def get_request(self, key: str) -> UserInputRequest | None:
        return self._requests.get(key)


user_input_service = UserInputService()
