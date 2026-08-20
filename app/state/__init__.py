from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = ["get_db", "init_db", "ThreadStore", "TurnStore", "RolloutStore"]


def __getattr__(name: str) -> Any:
    if name in ("get_db", "init_db"):
        m = import_module(".db", __name__)
        return getattr(m, name)
    if name == "ThreadStore":
        m = import_module(".thread_store", __name__)
        return getattr(m, name)
    if name == "TurnStore":
        m = import_module(".turn_store", __name__)
        return getattr(m, name)
    if name == "RolloutStore":
        m = import_module(".rollout_store", __name__)
        return getattr(m, name)
    raise AttributeError(name)
