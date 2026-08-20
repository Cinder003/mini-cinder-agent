from __future__ import annotations

"""
Output Auditor — Claim-Evidence Verifier.

Before a turn closes (stop_reason=end_turn), cross-references the assistant's
final message against the turn's tool execution record. Fires when the response
contains an explicit completion claim that has no supporting tool evidence.

Addresses the most damaging agent failure mode: confidently claiming completion
without performing the required action. Common cases:

  - "I've fixed the bug"       — but no apply_patch ran this turn
  - "Tests are passing"        — but no test command ran with exit 0
  - "The file has been updated" — but only read/shell commands ran

Design principles
-----------------
- Conservative: fires only on explicit, unambiguous completion phrases.
  Natural-language observations ("the issue is X") never trigger it.
- Pure Python: no LLM calls, zero added latency.
- One correction pass: agent.py caps retries at 1 via _audit_correction_done
  so a false positive can't cause an infinite correction loop.
- Graceful: exceptions are silently swallowed and return None — the auditor
  never blocks turn completion.

Wire point
----------
Inside the ``if stop_reason == "end_turn"`` block in agent.py, after the
existing output_schema check and before the ``break``. Identical structure
to the schema validator already there:

    if not _audit_correction_done:
        _warn = audit_completion(text, _turn_tool_records)
        if _warn:
            _audit_correction_done = True
            history.record(warning_msg)
            continue   # one correction pass
    break
"""

import re
from dataclasses import dataclass
from typing import Any


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class AuditWarning:
    claim_type: str         # "mutation" | "test_verification"
    matched_phrase: str     # exact phrase that triggered the warning
    expected_evidence: str  # what tool action was expected but absent


# ---------------------------------------------------------------------------
# Mutation claim patterns
# Only explicit completion assertions — not observations or plans.
# ---------------------------------------------------------------------------

_MUTATION_PHRASES: list[re.Pattern[str]] = [
    re.compile(
        r"\bI(?:'ve| have) (?:successfully )?(?:fixed|patched|updated|modified|"
        r"edited|applied|implemented|created|written|added|removed|deleted)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bthe (?:fix|patch|change|update|edit) has been applied\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bthe file (?:has been|was) (?:updated|modified|edited|fixed|patched|created)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bchanges? (?:have been|were|has been) (?:made|applied|implemented)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:successfully|already) (?:fixed|patched|updated|applied|implemented)\b",
        re.IGNORECASE,
    ),
]

# ---------------------------------------------------------------------------
# Test-pass claim patterns
# ---------------------------------------------------------------------------

_TEST_PASS_PHRASES: list[re.Pattern[str]] = [
    re.compile(r"\btests? (?:are |is )?(?:now )?pass(?:ing|ed|es)?\b", re.IGNORECASE),
    re.compile(r"\ball tests? pass\b", re.IGNORECASE),
    re.compile(r"\btests? (?:should |will )?pass\b", re.IGNORECASE),
    re.compile(r"\bno (?:failing |failed )?tests?\b", re.IGNORECASE),
]

# ---------------------------------------------------------------------------
# Evidence classifiers
# ---------------------------------------------------------------------------

# Shell command substrings that constitute a file mutation
_WRITE_INDICATORS: frozenset[str] = frozenset({
    " > ", " >> ", "tee ", "cp ", "mv ", "touch ",
    "sed -i", "awk -i", "perl -i",
})

# Shell command substrings that indicate a test runner
_TEST_INDICATORS: frozenset[str] = frozenset({
    "pytest", "python -m pytest", "npm test", "npm run test",
    "jest", "cargo test", "go test", "mvn test", "gradle test",
    "make test", "yarn test", "vitest", "mocha", "rspec",
    "phpunit", "dotnet test",
})


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def audit_completion(
    assistant_text: str,
    turn_tool_records: list[dict[str, Any]],
) -> AuditWarning | None:
    """
    Check whether the final assistant message makes claims unsupported by
    the turn's tool execution record.

    Parameters
    ----------
    assistant_text:
        Full text of the assistant's final message this turn.
    turn_tool_records:
        Accumulated list of dicts recorded during tool dispatch:
        ``{"tool_name": str, "tool_input": dict, "result_text": str, "success": bool}``

    Returns
    -------
    ``AuditWarning`` describing the first detected mismatch, or ``None`` when
    the response is consistent with what was actually executed.
    """
    if not assistant_text.strip():
        return None

    # ── Build evidence flags ────────────────────────────────────────────────
    apply_patch_ran = any(
        r.get("tool_name") == "apply_patch" for r in turn_tool_records
    )

    shell_write_ran = False
    test_ran_ok = False
    for r in turn_tool_records:
        if r.get("tool_name") != "shell":
            continue
        cmd: str = str(r.get("tool_input", {}).get("command", ""))
        if not shell_write_ran and any(ind in cmd for ind in _WRITE_INDICATORS):
            shell_write_ran = True
        if not test_ran_ok and r.get("success", False):
            cmd_lower = cmd.lower()
            if any(ind in cmd_lower for ind in _TEST_INDICATORS):
                test_ran_ok = True

    # ── Mutation claim check ────────────────────────────────────────────────
    # Only fire when neither apply_patch nor a shell write command ran.
    # If any mutation tool ran this turn, we trust it did something.
    if not apply_patch_ran and not shell_write_ran:
        for pat in _MUTATION_PHRASES:
            m = pat.search(assistant_text)
            if m:
                return AuditWarning(
                    claim_type="mutation",
                    matched_phrase=m.group(0),
                    expected_evidence="apply_patch or a shell write command",
                )

    # ── Test-pass claim check ───────────────────────────────────────────────
    # Only fire when no test runner executed successfully this turn.
    if not test_ran_ok:
        for pat in _TEST_PASS_PHRASES:
            m = pat.search(assistant_text)
            if m:
                return AuditWarning(
                    claim_type="test_verification",
                    matched_phrase=m.group(0),
                    expected_evidence=(
                        "a successful test command (pytest, npm test, jest, etc.)"
                    ),
                )

    return None
