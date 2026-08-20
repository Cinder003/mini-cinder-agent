from __future__ import annotations

"""
AGENTS.md / CLAUDE.md / SKILL injection.

Mirrors cinder-rs/core/src/agents_md.rs

When the agent starts a turn, this module walks the working-directory
hierarchy looking for files named:
  AGENTS.md
  CLAUDE.md
  .cinder/instructions.md

Any found files are injected as developer-role messages into the
conversation history, giving the model project-specific context.

This mirrors the Rust `agents_md.rs` which does the same walk and
injects via `DeveloperInstructions`.

Priority (highest first):
  1. {cwd}/AGENTS.md
  2. {cwd}/CLAUDE.md
  3. {cwd}/.cinder/instructions.md
  4. Parent directories (up to repo root) — same 3 filenames each
  5. $HOME/.cinder/instructions.md  (global user instructions)
"""

import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# File names to look for, in priority order
_INSTRUCTION_FILENAMES: list[str] = [
    "AGENTS.md",
    "CLAUDE.md",
    "SKILLS.md",
]
_CINDER_SUBDIR_FILE: str = ".cinder/instructions.md"

# Maximum file size in bytes to inject (avoid injecting huge files)
_MAX_FILE_BYTES: int = 64 * 1024  # 64 KB

# Maximum number of parent directories to walk up
_MAX_PARENT_DEPTH: int = 10


def load_project_instructions(cwd: str) -> list[dict[str, Any]]:
    """
    Discover and return all project instruction files as developer messages.

    Mirrors Rust agents_md::collect_agents_md_instructions.
    Returns a list of {"role": "developer", "content": str} dicts
    ready to be injected before the first user message.
    """
    cwd_path = Path(cwd).resolve()
    seen: set[Path] = set()
    messages: list[dict[str, Any]] = []

    # Walk from cwd up to repo root (or up to _MAX_PARENT_DEPTH levels)
    search_dirs: list[Path] = []
    current = cwd_path
    for _ in range(_MAX_PARENT_DEPTH):
        search_dirs.append(current)
        parent = current.parent
        if parent == current:
            break
        current = parent
        # Stop at git root (mirrors Rust behaviour: walk to repo root)
        if (current / ".git").exists():
            search_dirs.append(current)
            break

    # Search from innermost (cwd) outward so innermost wins on dedup
    for search_dir in search_dirs:
        for fname in _INSTRUCTION_FILENAMES:
            candidate = (search_dir / fname).resolve()
            if candidate in seen:
                continue
            content = _try_read(candidate)
            if content:
                seen.add(candidate)
                messages.append(_make_developer_message(candidate, content))

        # Also check the .cinder/instructions.md path
        cinder_candidate = (search_dir / _CINDER_SUBDIR_FILE).resolve()
        if cinder_candidate not in seen:
            content = _try_read(cinder_candidate)
            if content:
                seen.add(cinder_candidate)
                messages.append(_make_developer_message(cinder_candidate, content))

    # Global user instructions (~/.cinder/instructions.md)
    home = Path.home()
    global_candidate = (home / ".cinder" / "instructions.md").resolve()
    if global_candidate not in seen:
        content = _try_read(global_candidate)
        if content:
            seen.add(global_candidate)
            messages.append(_make_developer_message(global_candidate, content))

    if messages:
        logger.info(
            "Injecting %d project instruction file(s) into context: %s",
            len(messages),
            [str(p) for p in seen],
        )

    return messages


def _try_read(path: Path) -> str | None:
    """Read the file and return its content, or None if missing/too large."""
    try:
        if not path.is_file():
            return None
        size = path.stat().st_size
        if size > _MAX_FILE_BYTES:
            logger.debug("Skipping %s: too large (%d bytes)", path, size)
            return None
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _make_developer_message(path: Path, content: str) -> dict[str, Any]:
    """Wrap a file's content in a developer-role message with a header."""
    header = f"[Project Instructions from {path.name}]\n"
    return {
        "role": "developer",
        "content": header + content,
    }


# ---------------------------------------------------------------------------
# Integration helper: inject into existing message list
# ---------------------------------------------------------------------------


def inject_project_instructions(
    messages: list[dict[str, Any]],
    cwd: str,
) -> list[dict[str, Any]]:
    """
    Prepend project instruction messages to an existing message list.

    Mirrors Rust: build_initial_context → inject before first user message.
    If instructions have already been injected (developer role at start),
    this is a no-op to avoid double-injection.
    """
    if messages and messages[0].get("role") == "developer":
        # Already injected
        return messages

    instructions = load_project_instructions(cwd)
    if not instructions:
        return messages

    return instructions + messages
