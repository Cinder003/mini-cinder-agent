from __future__ import annotations

"""
Process-level runtime config overrides.

These overrides are applied on top of merged file/env config and are mutated by
the /config write endpoints. They are intentionally in-memory only.
"""

from typing import Any

_runtime_overrides: dict[str, Any] = {}


def _set_nested(obj: dict[str, Any], key_path: str, value: Any) -> None:
    parts = [p for p in key_path.split(".") if p]
    if not parts:
        raise ValueError("key_path must not be empty")
    cur = obj
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


def set_runtime_override(key_path: str, value: Any) -> None:
    _set_nested(_runtime_overrides, key_path, value)


def batch_set_runtime_overrides(edits: list[tuple[str, Any]]) -> None:
    for key_path, value in edits:
        set_runtime_override(key_path, value)


def get_runtime_overrides() -> dict[str, Any]:
    return dict(_runtime_overrides)


def clear_runtime_overrides() -> None:
    _runtime_overrides.clear()
