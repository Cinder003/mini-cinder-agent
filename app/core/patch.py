from __future__ import annotations

"""
apply_patch implementation.

Supports the custom patch format used by Cinder:

    *** Begin Patch
    *** Add File: path/to/new.txt
    +line one
    +line two
    *** Update File: path/to/existing.py
    *** Move to: path/to/renamed.py   (optional rename)
    @@ def some_function():
     context before
    -old line
    +new line
     context after
    *** Delete File: path/to/old.txt
    *** End Patch

Rules:
- Lines with '+' prefix  → added (prefix stripped)
- Lines with '-' prefix  → removed (prefix stripped)
- Lines with ' ' prefix  → context / unchanged (prefix stripped)
- '@@ ...' marks a new hunk; everything after @@ is an optional context hint
- '*** End of File'  → treat the hunk as reaching EOF
"""

import os
from dataclasses import dataclass, field
from typing import Sequence

from ..errors import PatchError


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class Hunk:
    header: str = ""          # text after '@@', e.g. 'def greet():'
    lines: list[str] = field(default_factory=list)  # raw hunk lines (with prefix)
    ends_at_eof: bool = False


@dataclass
class FileOperation:
    op: str                  # 'add' | 'update' | 'delete'
    path: str
    new_path: str | None = None
    add_lines: list[str] = field(default_factory=list)   # for 'add' ops
    hunks: list[Hunk] = field(default_factory=list)      # for 'update' ops


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def _parse_patch(patch_text: str) -> list[FileOperation]:
    """Parse patch text into a list of FileOperation objects."""
    lines = patch_text.splitlines()

    # Locate Begin / End markers
    start = None
    end = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped == "*** Begin Patch":
            start = i
        elif stripped == "*** End Patch":
            end = i
            break

    if start is None:
        raise PatchError("Patch is missing '*** Begin Patch' marker")
    if end is None:
        raise PatchError("Patch is missing '*** End Patch' marker")

    body = lines[start + 1 : end]

    operations: list[FileOperation] = []
    current_op: FileOperation | None = None
    current_hunk: Hunk | None = None

    for line in body:
        if line.startswith("*** Add File: "):
            current_hunk = None
            current_op = FileOperation(op="add", path=line[14:].strip())
            operations.append(current_op)

        elif line.startswith("*** Delete File: "):
            current_hunk = None
            current_op = FileOperation(op="delete", path=line[17:].strip())
            operations.append(current_op)

        elif line.startswith("*** Update File: "):
            current_hunk = None
            current_op = FileOperation(op="update", path=line[17:].strip())
            operations.append(current_op)

        elif line.startswith("*** Move to: "):
            if current_op and current_op.op == "update":
                current_op.new_path = line[13:].strip()

        elif line.strip() == "*** End of File":
            if current_hunk is not None:
                current_hunk.ends_at_eof = True

        elif line.startswith("@@"):
            if current_op and current_op.op == "update":
                current_hunk = Hunk(header=line[2:].strip())
                current_op.hunks.append(current_hunk)

        else:
            if current_op is None:
                continue
            if current_op.op == "add":
                # For add files every content line starts with '+'
                if line.startswith("+"):
                    current_op.add_lines.append(line[1:])
                else:
                    # Allow bare lines in add blocks (some variants omit the +)
                    current_op.add_lines.append(line)
            elif current_op.op == "update" and current_hunk is not None:
                current_hunk.lines.append(line)

    return operations


# ---------------------------------------------------------------------------
# Hunk application
# ---------------------------------------------------------------------------


def _apply_hunk(file_lines: list[str], hunk: Hunk) -> list[str]:
    """Apply a single hunk to a list of file lines, returning updated lines."""

    # Build the search pattern: context + removed lines (what we expect to find)
    search_pattern: list[str] = []
    # Build the replacement: context + added lines (what we write back)
    replacement: list[str] = []

    for raw in hunk.lines:
        if not raw:
            # Blank line in hunk → treat as empty context
            search_pattern.append("")
            replacement.append("")
            continue

        prefix = raw[0]
        rest = raw[1:]

        if prefix == " ":
            search_pattern.append(rest)
            replacement.append(rest)
        elif prefix == "-":
            search_pattern.append(rest)
            # Not added to replacement
        elif prefix == "+":
            # Not in search pattern
            replacement.append(rest)
        else:
            # Treat unrecognised prefix as context
            search_pattern.append(raw)
            replacement.append(raw)

    if not search_pattern:
        # Nothing to search for; append at end
        return file_lines + replacement

    # Search for the pattern in the file
    pat_len = len(search_pattern)
    for i in range(len(file_lines) - pat_len + 1):
        candidate = file_lines[i : i + pat_len]
        # Compare stripping trailing whitespace for robustness
        if [l.rstrip() for l in candidate] == [l.rstrip() for l in search_pattern]:
            return file_lines[:i] + replacement + file_lines[i + pat_len :]

    # Fuzzy fallback: ignore leading/trailing whitespace on each line
    for i in range(len(file_lines) - pat_len + 1):
        candidate = file_lines[i : i + pat_len]
        if [l.strip() for l in candidate] == [l.strip() for l in search_pattern]:
            return file_lines[:i] + replacement + file_lines[i + pat_len :]

    # If hunk ends at EOF, try matching from the end
    if hunk.ends_at_eof:
        tail = file_lines[-pat_len:]
        if len(tail) == pat_len:
            if [l.rstrip() for l in tail] == [l.rstrip() for l in search_pattern]:
                return file_lines[: len(file_lines) - pat_len] + replacement

    context_preview = "\n".join(f"  {l!r}" for l in search_pattern[:6])
    raise PatchError(
        f"Could not find hunk context in file.\n"
        f"Expected to find:\n{context_preview}"
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def apply_patch(patch_text: str, cwd: str) -> str:
    """
    Parse and apply a Cinder-format patch relative to `cwd`.

    Returns a human-readable summary of what was done.
    Raises PatchError on parse or application failure.
    """
    operations = _parse_patch(patch_text)

    if not operations:
        raise PatchError("Patch contains no file operations")

    results: list[str] = []

    for op in operations:
        path = os.path.normpath(os.path.join(cwd, op.path))
        # Safety: prevent escaping the cwd
        if not path.startswith(os.path.normpath(cwd)):
            raise PatchError(f"Path escapes working directory: {op.path}")

        if op.op == "add":
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            content = "\n".join(op.add_lines)
            # Preserve trailing newline if last add_line is empty or content is non-empty
            if op.add_lines and op.add_lines[-1] != "":
                content += "\n"
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(content)
            results.append(f"Added {op.path}")

        elif op.op == "delete":
            if os.path.exists(path):
                os.remove(path)
                results.append(f"Deleted {op.path}")
            else:
                results.append(f"Delete skipped (not found): {op.path}")

        elif op.op == "update":
            if not os.path.exists(path):
                raise PatchError(f"File to update does not exist: {op.path}")

            with open(path, "r", encoding="utf-8") as fh:
                raw = fh.read()

            file_lines = raw.splitlines()

            for hunk in op.hunks:
                file_lines = _apply_hunk(file_lines, hunk)

            new_content = "\n".join(file_lines)
            if file_lines:
                new_content += "\n"

            dest_path = path
            if op.new_path:
                dest_path = os.path.normpath(os.path.join(cwd, op.new_path))
                if not dest_path.startswith(os.path.normpath(cwd)):
                    raise PatchError(f"Move destination escapes working directory: {op.new_path}")

            os.makedirs(os.path.dirname(dest_path) or ".", exist_ok=True)
            with open(dest_path, "w", encoding="utf-8") as fh:
                fh.write(new_content)

            if op.new_path and dest_path != path:
                os.remove(path)
                results.append(f"Updated {op.path} → {op.new_path}")
            else:
                results.append(f"Updated {op.path}")

    return "\n".join(results) if results else "No changes applied"
