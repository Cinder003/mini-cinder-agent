from __future__ import annotations

"""
Plan management helpers.

A Plan is a list of steps each with a status:
  pending | in_progress | completed | cancelled

Rules (from the system prompt):
- Exactly one item in_progress at a time.
- Never jump from pending → completed; always set in_progress first.
- Do not batch-complete multiple items after the fact without setting in_progress first.
- Finish with all items completed or explicitly cancelled/deferred.
"""

from ..models.schemas import PlanStep
from ..models.enums import PlanItemStatus


def validate_plan(steps: list[PlanStep]) -> list[str]:
    """Return a list of validation warnings for the given plan state."""
    warnings: list[str] = []

    in_progress = [s for s in steps if s.status == PlanItemStatus.in_progress]
    if len(in_progress) > 1:
        warnings.append(
            f"Plan has {len(in_progress)} in_progress steps; only one is allowed at a time."
        )

    return warnings


def summarise_plan(steps: list[PlanStep]) -> str:
    """Return a short human-readable summary of the plan state."""
    total = len(steps)
    done = sum(1 for s in steps if s.status == PlanItemStatus.completed)
    active = next((s for s in steps if s.status == PlanItemStatus.in_progress), None)
    lines: list[str] = []
    for s in steps:
        icon = {
            PlanItemStatus.pending: "○",
            PlanItemStatus.in_progress: "→",
            PlanItemStatus.completed: "✓",
            PlanItemStatus.cancelled: "✗",
        }.get(s.status, "?")
        lines.append(f"  {icon} {s.title}")
    progress = f"[{done}/{total}]"
    current = f" — current: {active.title}" if active else ""
    return f"Plan {progress}{current}\n" + "\n".join(lines)
