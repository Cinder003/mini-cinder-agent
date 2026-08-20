from __future__ import annotations

"""
Project documentation (AGENTS.md) reader.

Mirrors cinder-rs/core/src/project_doc.rs

AGENTS.md files provide per-directory instructions for the agent.  The spec:
  - Any directory in the repo may contain an AGENTS.md file.
  - Instructions apply to all files within the directory tree rooted at the
    file's location.
  - More-deeply-nested AGENTS.md files take precedence over parent ones.
  - The root-level and CWD-ancestor AGENTS.md files are automatically injected
    into the developer context at turn start.

This module:
  1. Discovers AGENTS.md files from a given working directory up to the
     filesystem root (or repo root).
  2. Returns their contents for injection into the system prompt.
"""

import os
import pathlib
from typing import Iterable

# Maximum characters to include from a single AGENTS.md file.
_MAX_FILE_CHARS: int = 16_000

# Maximum number of AGENTS.md files to include.
_MAX_FILES: int = 8

# File name to look for.
AGENTS_FILENAME: str = "AGENTS.md"


def find_agents_files(cwd: str, repo_root: str | None = None) -> list[pathlib.Path]:
    """
    Walk from ``cwd`` up toward the filesystem root (stopping at ``repo_root``
    if provided) and collect all AGENTS.md paths.

    Returns paths ordered from most-specific (deepest) to least-specific (root),
    which matches the precedence ordering: deeper files override shallower ones.
    """
    found: list[pathlib.Path] = []
    current = pathlib.Path(cwd).resolve()
    stop = pathlib.Path(repo_root).resolve() if repo_root else None

    while True:
        candidate = current / AGENTS_FILENAME
        if candidate.is_file():
            found.append(candidate)

        # Stop if we've reached the repo root or the filesystem root
        parent = current.parent
        if current == parent:
            break
        if stop is not None and current == stop:
            # Include this level's AGENTS.md before stopping
            break
        current = parent
        if len(found) >= _MAX_FILES:
            break

    return found


def read_agents_file(path: pathlib.Path) -> str:
    """Read a single AGENTS.md file, truncating if necessary."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        if len(text) > _MAX_FILE_CHARS:
            text = text[:_MAX_FILE_CHARS] + f"\n\n[... truncated at {_MAX_FILE_CHARS} chars ...]"
        return text.strip()
    except OSError:
        return ""


def build_agents_md_context(cwd: str, repo_root: str | None = None) -> str | None:
    """
    Discover and read all applicable AGENTS.md files for the given ``cwd``.

    Returns a formatted string suitable for injection into the developer
    instructions, or ``None`` if no AGENTS.md files were found.
    """
    paths = find_agents_files(cwd, repo_root)
    if not paths:
        return None

    sections: list[str] = []
    for path in paths:
        content = read_agents_file(path)
        if not content:
            continue
        # Format with a header showing the relative scope
        try:
            rel = path.parent.relative_to(pathlib.Path(cwd).resolve())
            scope = f"./{rel}" if str(rel) != "." else "."
        except ValueError:
            scope = str(path.parent)
        sections.append(f"## AGENTS.md ({scope})\n\n{content}")

    if not sections:
        return None

    return "\n\n---\n\n".join(sections)


def inject_agents_md_into_instructions(
    developer_instructions: str | None,
    cwd: str,
    repo_root: str | None = None,
) -> str | None:
    """
    Return updated developer_instructions with AGENTS.md content appended.

    If no AGENTS.md files exist, returns the original ``developer_instructions``
    unchanged.
    """
    agents_ctx = build_agents_md_context(cwd, repo_root)
    if agents_ctx is None:
        return developer_instructions

    header = "# Repository Agent Instructions (from AGENTS.md)\n\n"
    suffix = f"\n\n{header}{agents_ctx}"

    if developer_instructions:
        return developer_instructions + suffix
    return suffix.strip()


def inject_project_doc(system_prompt: str, cwd: str | None, repo_root: str | None = None) -> str:
    """
    Backwards-compatible helper used by the agent loop.

    Earlier code expected a single function that appends applicable AGENTS.md
    content to an already-built system prompt. Keep that boundary here so the
    rest of the runtime does not need to know about discovery details.
    """
    if not cwd:
        return system_prompt
    root = repo_root if repo_root is not None else detect_repo_root(cwd)
    return inject_agents_md_into_instructions(system_prompt, cwd, root) or system_prompt


def detect_repo_root(cwd: str) -> str | None:
    """
    Try to detect the repository root by looking for .git, pyproject.toml,
    package.json, Cargo.toml, or go.mod markers.
    """
    markers = {".git", "pyproject.toml", "package.json", "Cargo.toml", "go.mod"}
    current = pathlib.Path(cwd).resolve()

    while True:
        for marker in markers:
            if (current / marker).exists():
                return str(current)
        parent = current.parent
        if current == parent:
            break
        current = parent

    return None
