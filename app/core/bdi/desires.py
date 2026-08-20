from __future__ import annotations

"""
BDI Desires — GoalQueue: "What I want to achieve."

Each Goal carries:
- description + priority
- success_criteria (list of observable conditions)
- deadline / timeout
- nesting (sub-goals)
- lifecycle: pending → active → succeeded / failed → reflected
"""

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class GoalStatus(str, Enum):
    pending = "pending"
    active = "active"
    succeeded = "succeeded"
    failed = "failed"
    reflected = "reflected"   # post-Reflexion state


@dataclass
class SuccessCriteria:
    description: str
    is_met: bool = False

    def to_dict(self) -> dict:
        return {"description": self.description, "is_met": self.is_met}


@dataclass
class Goal:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    description: str = ""
    priority: int = 5                        # 1 (highest) – 10 (lowest)
    success_criteria: list[SuccessCriteria] = field(default_factory=list)
    sub_goals: list[str] = field(default_factory=list)   # child goal ids
    parent_id: str | None = None
    assigned_to: str | None = None           # thread_id of specialist agent
    timeout_iterations: int = 50
    iterations_used: int = 0
    status: GoalStatus = GoalStatus.pending
    reflexion_critique: str | None = None

    def activate(self) -> None:
        self.status = GoalStatus.active

    def mark_succeeded(self) -> None:
        self.status = GoalStatus.succeeded

    def mark_failed(self, critique: str | None = None) -> None:
        self.status = GoalStatus.failed
        if critique:
            self.reflexion_critique = critique

    def mark_reflected(self) -> None:
        self.status = GoalStatus.reflected

    def tick(self) -> bool:
        """Advance iteration counter. Returns True if timed out."""
        self.iterations_used += 1
        return self.iterations_used >= self.timeout_iterations

    def criteria_as_strings(self) -> list[str]:
        return [c.description for c in self.success_criteria]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "priority": self.priority,
            "status": self.status.value,
            "success_criteria": [c.to_dict() for c in self.success_criteria],
            "sub_goals": self.sub_goals,
            "parent_id": self.parent_id,
            "assigned_to": self.assigned_to,
            "iterations_used": self.iterations_used,
            "timeout_iterations": self.timeout_iterations,
            "reflexion_critique": self.reflexion_critique,
        }


class GoalQueue:
    """
    Priority queue of goals.

    Goals are sorted by priority (lower value = higher priority).
    Multiple goals can be pending; at most one is active at a time.
    """

    def __init__(self) -> None:
        self._goals: dict[str, Goal] = {}

    def add(self, goal: Goal) -> None:
        self._goals[goal.id] = goal

    def get(self, goal_id: str) -> Goal | None:
        return self._goals.get(goal_id)

    def active_goal(self) -> Goal | None:
        for g in self._sorted():
            if g.status == GoalStatus.active:
                return g
        return None

    def next_pending(self) -> Goal | None:
        for g in self._sorted():
            if g.status == GoalStatus.pending:
                return g
        return None

    def activate_next(self) -> Goal | None:
        goal = self.next_pending()
        if goal:
            goal.activate()
        return goal

    def all_goals(self) -> list[Goal]:
        return list(self._goals.values())

    def pending_goals(self) -> list[Goal]:
        return [g for g in self._goals.values() if g.status == GoalStatus.pending]

    def failed_goals(self) -> list[Goal]:
        return [g for g in self._goals.values() if g.status == GoalStatus.failed]

    def is_empty(self) -> bool:
        return all(
            g.status in (GoalStatus.succeeded, GoalStatus.reflected)
            for g in self._goals.values()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "goals": [g.to_dict() for g in self._sorted()],
            "active_goal": (g := self.active_goal()) and g.id,
            "pending_count": len(self.pending_goals()),
        }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _sorted(self) -> list[Goal]:
        return sorted(self._goals.values(), key=lambda g: g.priority)
