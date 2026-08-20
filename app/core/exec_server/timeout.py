from __future__ import annotations

"""
Exec timeout constants.

Mirrors cinder-rs/core/src/exec.rs DEFAULT_EXEC_COMMAND_TIMEOUT_MS and
IO_DRAIN_TIMEOUT_MS.
"""

from dataclasses import dataclass
from typing import Optional


DEFAULT_EXEC_TIMEOUT_SECS: float = 10.0       # 10 s — matches Rust DEFAULT_EXEC_COMMAND_TIMEOUT_MS
IO_DRAIN_TIMEOUT_SECS: float = 2.0            # 2 s — matches Rust IO_DRAIN_TIMEOUT_MS
BACKGROUND_EXEC_TIMEOUT_SECS: float = 120.0   # longer for user-initiated shell sessions


@dataclass
class ExecTimeout:
    """
    Configurable timeout for a single exec call.

    ``command_secs``: wall-clock limit for the command itself.
    ``drain_secs``:   how long to wait for stdout/stderr to drain after kill.
    """
    command_secs: float = DEFAULT_EXEC_TIMEOUT_SECS
    drain_secs: float = IO_DRAIN_TIMEOUT_SECS

    @classmethod
    def default(cls) -> "ExecTimeout":
        return cls()

    @classmethod
    def background(cls) -> "ExecTimeout":
        return cls(command_secs=BACKGROUND_EXEC_TIMEOUT_SECS)

    @classmethod
    def unlimited(cls) -> "ExecTimeout":
        return cls(command_secs=3600.0, drain_secs=5.0)
