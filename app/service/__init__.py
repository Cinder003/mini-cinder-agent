from __future__ import annotations

"""
Service package exports.

Keep this module import-light to avoid pulling optional runtime dependencies
(`aiosqlite`, etc.) during unit tests that only need isolated service modules.
"""

from importlib import import_module
from typing import Any

__all__ = [
    "ThreadManager",
    "thread_manager",
    "TurnRunner",
    "turn_runner",
    "ApprovalService",
    "approval_service",
]


def __getattr__(name: str) -> Any:
    if name in ("ThreadManager", "thread_manager"):
        m = import_module(".thread_manager", __name__)
        return getattr(m, name)
    if name in ("TurnRunner", "turn_runner"):
        m = import_module(".turn_runner", __name__)
        return getattr(m, name)
    if name in ("ApprovalService", "approval_service"):
        m = import_module(".approval_service", __name__)
        return getattr(m, name)
    raise AttributeError(name)
