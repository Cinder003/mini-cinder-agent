from __future__ import annotations

"""
Adaptive Tool Focus — narrows the tool list exposed to the model per inference call.

For a "list files" request the model currently receives ~15 000 tokens of
irrelevant tool definitions (all 60 specs every call). This module selects a
focused subset based on:

  1. Task complexity   — simple(14) / medium(28) / complex(60)
  2. Plan tool_hints   — explicit hints from the current TaskNode get a score boost
  3. Tool reliability  — low-reliability tools are deprioritised, never excluded
  4. User-configured   — MCP / dynamic tools not in the known built-in set are
                         always included (user explicitly added them)

Safety guarantee
----------------
_FLOOR_TOOLS (shell, apply_patch, list_dir, tool_search) are always present.
tool_search lets the model discover any excluded tool in one extra call, so
no capability is permanently hidden.

The selector wraps cleanly around the existing tool_plan.specs list that is
already filtered by feature flags and availability — it only narrows, never
adds.
"""

from typing import Any

# ---------------------------------------------------------------------------
# Safety floor — always included regardless of budget, hints, or reliability
# ---------------------------------------------------------------------------

_FLOOR_TOOLS: frozenset[str] = frozenset({
    "shell",
    "apply_patch",
    "list_dir",
    "tool_search",
})

# Per-complexity tool budgets (number of tool specs exposed per inference call)
_BUDGET: dict[str, int] = {
    "simple":    14,
    "medium":    28,
    "complex":   60,
    "ambiguous": 35,
}

# Priority scores for standard built-in tools.
# Higher score → survives budget cuts first.
_PRIORITY: dict[str, int] = {
    "shell":                      100,
    "apply_patch":                 99,
    "list_dir":                    98,
    "tool_search":                 97,
    "tool_suggest":                85,
    "update_plan":                 80,
    "web_search":                  70,
    "view_image":                  60,
    "spawn_agent":                 55,
    "wait_for_agent":              54,
    "send_message":                53,
    "list_agents":                 52,
    "close_agent":                 51,
    "resume_agent":                50,
    "followup_task":               49,
    "request_user_input":          45,
    "js_repl":                     40,
    "js_repl_reset":               39,
    "read_mcp_resource":           35,
    "list_mcp_resources":          34,
    "list_mcp_resource_templates": 33,
    "list_mcp_prompts":            32,
    "get_mcp_prompt":              31,
}

# Union of all known built-in names; anything not here is user-configured
_KNOWN_BUILTINS: frozenset[str] = frozenset(_PRIORITY) | _FLOOR_TOOLS


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def select_tools(
    all_tools: list[dict[str, Any]],
    *,
    complexity: str,
    plan_hints: list[str] | None = None,
    tool_reliability: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """
    Return a focused tool subset for the current inference call.

    Parameters
    ----------
    all_tools:
        Full list of tool spec dicts already filtered by feature flags and
        availability (from ``[entry.spec for entry in tool_plan.specs]``).
    complexity:
        Task complexity string: ``simple`` | ``medium`` | ``complex`` | ``ambiguous``.
    plan_hints:
        Tool names from the current plan node's ``tool_hints`` list.
        These receive a score boost so they survive aggressive budget cuts.
    tool_reliability:
        ``tool_name → confidence [0, 1]`` from WorldModel Bayesian tracking.
        Tools with reliability < 0.5 are gently deprioritised (never removed).

    Returns
    -------
    A sublist of ``all_tools`` (original dicts preserved) guaranteed to
    contain every ``_FLOOR_TOOLS`` entry that appears in ``all_tools``.
    """
    budget = _BUDGET.get(complexity, 60)
    if budget >= len(all_tools):
        return all_tools

    hints: frozenset[str] = frozenset(plan_hints or [])
    reliability: dict[str, float] = tool_reliability or {}

    def _score(spec: dict[str, Any]) -> float:
        name: str = spec.get("name", "")

        # User-configured tools (MCP / dynamic) are not in the known built-in
        # set. Always include them — the user deliberately added them.
        if name not in _KNOWN_BUILTINS:
            return 500.0

        base = float(_PRIORITY.get(name, 0))

        # Floor tools always survive budget cuts
        if name in _FLOOR_TOOLS:
            base += 300.0

        # Plan-hinted tools are explicitly relevant to the current task node
        if name in hints:
            base += 80.0

        # Soft reliability penalty scaled to how far below 0.5 the tool is.
        # A tool at 0.0 reliability loses at most 15 points — never goes negative.
        rel = reliability.get(name, 1.0)
        if rel < 0.5:
            base = max(0.0, base - 15.0 * (0.5 - rel) / 0.5)

        return base

    ranked = sorted(all_tools, key=_score, reverse=True)
    return ranked[:budget]
