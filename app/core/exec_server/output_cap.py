from __future__ import annotations

"""
Output byte-cap and truncation policy.

Mirrors cinder-rs DEFAULT_OUTPUT_BYTES_CAP and cinder_utils_output_truncation.

A runaway process must not OOM the server by emitting gigabytes of stdout.
We hard-cap the bytes we retain and truncate with a head+tail window so the
model still sees both the start and end of long outputs.
"""

# Hard cap on retained bytes (per stream).  Matches the Rust constant.
DEFAULT_OUTPUT_BYTES_CAP: int = 1_048_576  # 1 MiB

# How much of the cap to show at the head vs tail when truncating.
_HEAD_FRACTION: float = 0.5
_TAIL_FRACTION: float = 0.25


class OutputCap:
    """
    Accumulate bytes up to a cap then discard the middle, keeping head and tail.

    Usage::

        cap = OutputCap(max_bytes=DEFAULT_OUTPUT_BYTES_CAP)
        cap.feed(chunk)
        text = cap.decode()
    """

    def __init__(self, max_bytes: int = DEFAULT_OUTPUT_BYTES_CAP) -> None:
        self._max = max_bytes
        self._head_max = int(max_bytes * _HEAD_FRACTION)
        self._tail_max = int(max_bytes * _TAIL_FRACTION)
        self._head: bytearray = bytearray()
        self._tail: bytearray = bytearray()
        self._dropped: int = 0
        self._total: int = 0

    def feed(self, chunk: bytes) -> None:
        self._total += len(chunk)
        remaining = chunk

        # Fill head first
        if len(self._head) < self._head_max:
            space = self._head_max - len(self._head)
            self._head.extend(remaining[:space])
            remaining = remaining[space:]

        if not remaining:
            return

        # Accumulate into tail ring (keep last tail_max bytes)
        self._tail.extend(remaining)
        if len(self._tail) > self._tail_max:
            overflow = len(self._tail) - self._tail_max
            self._dropped += overflow
            del self._tail[:overflow]

    def decode(self, encoding: str = "utf-8") -> str:
        head_text = self._head.decode(encoding, errors="replace")
        if self._dropped == 0 and len(self._tail) == 0:
            return head_text
        if self._dropped > 0:
            omit_note = f"\n[... {self._dropped:,} bytes omitted ...]\n"
            tail_text = self._tail.decode(encoding, errors="replace")
            return head_text + omit_note + tail_text
        # Head + tail without gap
        tail_text = self._tail.decode(encoding, errors="replace")
        return head_text + tail_text

    @property
    def total_bytes(self) -> int:
        return self._total

    @property
    def was_capped(self) -> bool:
        return self._dropped > 0
