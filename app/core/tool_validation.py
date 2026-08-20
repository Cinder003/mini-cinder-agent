from __future__ import annotations

"""
Tool output validation — heuristic checks on tool results before they enter
conversation history.

Goal: catch common failure modes that the model would otherwise silently
accept as success — empty outputs, silent errors, malformed results, and
confused tool-chaining artifacts.

Design: pure functions, no LLM calls, no I/O.  Returns a list of
ValidationWarning objects; an empty list means everything looks fine.
"""

import re
from dataclasses import dataclass
from typing import Any

from .tool_registry_plan import ToolHandlerKind


# ---------------------------------------------------------------------------
# Warning type
# ---------------------------------------------------------------------------


@dataclass
class ValidationWarning:
    code: str
    message: str

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


# ---------------------------------------------------------------------------
# Compiled patterns
# ---------------------------------------------------------------------------

# Error-class keywords that indicate a silent failure in shell/patch output.
_ERROR_KW_RE = re.compile(
    r"\b(?:Error|Exception|Traceback \(most recent call last\)|FATAL|command not found"
    r"|No such file or directory|Permission denied|cannot open|Operation not permitted)\b",
    re.IGNORECASE,
)

# Looks like a raw tool-call JSON blob leaked into a result (model confusion).
_TOOL_CALL_LEAK_RE = re.compile(r'"type"\s*:\s*"tool_use"')

# Apply-patch failure phrases inside what should be a success result.
_PATCH_FAIL_RE = re.compile(r"\b(?:hunk failed|patch failed|does not match|rejected)\b", re.IGNORECASE)

# Commands whose output legitimately contains error-like text — skip silent-error check.
_BENIGN_CMDS_RE = re.compile(
    r"^\s*(?:grep|diff|test\s|rg\s|\[\s|echo\s|printf\s|python3?\s+-c\s+['\"](?:import\s+sys|print))"
)

# Shell output that looks like structured JSON (might indicate model confusion).
_JSON_BLOB_RE = re.compile(r'^\s*\{.*"(?:role|content|type)"\s*:', re.DOTALL)


# ---------------------------------------------------------------------------
# Tools that should always produce non-empty output
# ---------------------------------------------------------------------------

_CONTENT_PRODUCING_KINDS = frozenset({
    ToolHandlerKind.SHELL,
    ToolHandlerKind.LIST_DIR,
    ToolHandlerKind.WEB_SEARCH,
    ToolHandlerKind.MCP_RESOURCE,
})


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def validate_tool_output(
    tool_name: str,
    kind: ToolHandlerKind,
    result_text: str,
    tool_input: dict[str, Any],
    exc: Exception | None,
) -> list[ValidationWarning]:
    """
    Check a tool result for common failure modes.

    Parameters
    ----------
    tool_name:
        The tool's string name (for error messages).
    kind:
        The resolved ToolHandlerKind (used for rule selection).
    result_text:
        The full result text returned by the tool executor.
    tool_input:
        The tool's input dict (used to inspect the command, patch, etc.).
    exc:
        The exception raised during execution, or None if successful.

    Returns
    -------
    list[ValidationWarning]
        Empty list = all clear.  Non-empty = warnings to inject.
    """
    # Exceptions are handled as failures upstream; skip validation.
    if exc is not None:
        return []

    warnings: list[ValidationWarning] = []
    text = result_text.strip()
    head = text[:600]

    # ── Rule 1: Empty output from content-producing tools ──────────────────
    if not text and kind in _CONTENT_PRODUCING_KINDS:
        warnings.append(ValidationWarning(
            "EMPTY_OUTPUT",
            f"'{tool_name}' returned no output — the command may have "
            "produced nothing or failed silently. Verify the command is correct.",
        ))

    # ── Rule 2: Error keywords in shell output that claimed exit 0 ─────────
    if kind == ToolHandlerKind.SHELL and text:
        cmd = tool_input.get("command", "")
        # Exempt commands whose output legitimately contains error-like text
        if not _BENIGN_CMDS_RE.match(cmd):
            if _ERROR_KW_RE.search(head) and "[exit code:" not in text:
                warnings.append(ValidationWarning(
                    "SILENT_ERROR",
                    "Shell output contains error-class keywords but exit code was 0. "
                    "Inspect the output carefully before assuming success.",
                ))

    # ── Rule 3: apply_patch result contains failure phrases ─────────────────
    if kind == ToolHandlerKind.APPLY_PATCH and _PATCH_FAIL_RE.search(head):
        warnings.append(ValidationWarning(
            "PATCH_ANOMALY",
            f"apply_patch result contains failure indicators: {head[:120]!r}",
        ))

    # ── Rule 4: Tool-call JSON leaked into result (model chaining confusion) ─
    if _TOOL_CALL_LEAK_RE.search(head):
        warnings.append(ValidationWarning(
            "TOOL_CALL_LEAK",
            "Tool result contains a raw tool-call JSON structure — this likely "
            "indicates a model confusion issue where a response was mistakenly "
            "returned as a tool result. Ignore this content and continue.",
        ))

    # ── Rule 5: Conversation-message JSON leaked into result ─────────────────
    if _JSON_BLOB_RE.match(head):
        warnings.append(ValidationWarning(
            "MESSAGE_LEAK",
            "Tool result looks like a conversation message JSON blob. "
            "This may indicate incorrect tool routing or model confusion.",
        ))

    return warnings
