from __future__ import annotations

"""
BDI Intentions — ActivePlan: "What I'm committed to doing."

Wraps PlanDAG from planner.py with BDI semantics:
- Commitment persists through distractions
- Abandoned if beliefs change enough
- Revised via replan_node() when a step fails (Reflexion → revision)
- Shared with sub-agents for delegation
- Persisted across turns in same session
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..planner import PlanDAG, TaskNode


class PlanStatus(str, Enum):
    idle = "idle"
    active = "active"
    completed = "completed"
    abandoned = "abandoned"
    replanning = "replanning"


# Re-export TaskNode alias so importers can use bdi.intentions.TaskNode
# without a direct circular dependency on planner.
try:
    from ..planner import TaskNode  # noqa: F401
except ImportError:
    TaskNode = None  # type: ignore[assignment,misc]


@dataclass
class ActivePlan:
    """
    The agent's currently committed intention — a thin BDI wrapper around PlanDAG.
    """

    dag: Any | None = None                       # PlanDAG instance
    goal_id: str | None = None                   # Owning Goal.id from Desires
    status: PlanStatus = PlanStatus.idle
    revision_count: int = 0
    delegation_map: dict[str, str] = field(default_factory=dict)  # node_id → thread_id

    def set_plan(self, dag: Any, goal_id: str | None = None) -> None:
        self.dag = dag
        self.goal_id = goal_id
        self.status = PlanStatus.active

    def abandon(self) -> None:
        self.status = PlanStatus.abandoned

    def mark_replanning(self) -> None:
        self.status = PlanStatus.replanning
        self.revision_count += 1

    def mark_active(self) -> None:
        self.status = PlanStatus.active

    def mark_completed(self) -> None:
        self.status = PlanStatus.completed

    # ------------------------------------------------------------------
    # DAG delegation helpers
    # ------------------------------------------------------------------

    def delegate_node(self, node_id: str, thread_id: str) -> None:
        """Assign a plan node to a specialist sub-agent."""
        self.delegation_map[node_id] = thread_id

    def delegated_to(self, node_id: str) -> str | None:
        return self.delegation_map.get(node_id)

    # ------------------------------------------------------------------
    # Plan revision (triggered by Reflexion)
    # ------------------------------------------------------------------

    def replan_node(self, node: Any, critique: str) -> None:
        """Reset a failed node so Stage 3 can retry it after Reflexion."""
        if self.dag:
            self.dag.replan_node(node, critique)
        self.mark_replanning()
        self.mark_active()

    # ------------------------------------------------------------------
    # Convenience pass-throughs to the underlying DAG
    # ------------------------------------------------------------------

    def ready_nodes(self) -> list[Any]:
        if self.dag is None:
            return []
        return self.dag.ready_nodes()

    def all_done(self) -> bool:
        if self.dag is None:
            return True
        return self.dag.all_done()

    def has_failures(self) -> bool:
        if self.dag is None:
            return False
        return self.dag.has_failures()

    def outputs(self) -> list[str]:
        if self.dag is None:
            return []
        return self.dag.outputs()

    def summary(self) -> str:
        if self.dag is None:
            return "No active plan."
        return self.dag.summary()

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "status": self.status.value,
            "revision_count": self.revision_count,
            "delegation_map": self.delegation_map,
            "dag": self.dag.to_dict() if self.dag else None,
        }
