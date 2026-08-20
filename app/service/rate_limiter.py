from __future__ import annotations

"""
Per-thread fixed-window rate limiter for agent turns.

Adapted from OpenClaw's session-level rate limiter (translator.session-rate-limit.ts).
Prevents a single thread from hammering the model API with rapid-fire turns,
guarding against both accidental runaway loops and intentional abuse.

Only user-facing turns are rate-limited.  Internal subagent turns bypass the
check (controlled by the `subagent` flag in TurnRunner.start()).
"""

import asyncio
import time


class FixedWindowRateLimiter:
    """
    Token-bucket style fixed-window counter keyed by thread_id.

    Each window lasts `window_seconds`.  At most `max_requests` turns may
    start within a window.  When the limit is reached the caller receives a
    `retry_after` hint (seconds until the current window resets).
    """

    def __init__(self, max_requests: int = 20, window_seconds: int = 60) -> None:
        self._max = max_requests
        self._window = window_seconds
        # thread_id -> (count, window_start_timestamp)
        self._windows: dict[str, tuple[int, float]] = {}
        self._lock = asyncio.Lock()

    async def check(self, thread_id: str) -> tuple[bool, int]:
        """
        Attempt to consume one slot for `thread_id`.

        Returns (allowed, retry_after_seconds).
        retry_after_seconds is 0 when allowed is True.
        """
        async with self._lock:
            now = time.monotonic()
            count, window_start = self._windows.get(thread_id, (0, now))

            if now - window_start >= self._window:
                count = 0
                window_start = now

            if count >= self._max:
                retry_after = int(self._window - (now - window_start)) + 1
                return False, retry_after

            self._windows[thread_id] = (count + 1, window_start)
            return True, 0

    def reset(self, thread_id: str) -> None:
        """Clear rate-limit state for a thread (e.g. on thread deletion)."""
        self._windows.pop(thread_id, None)


rate_limiter = FixedWindowRateLimiter()
