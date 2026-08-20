from __future__ import annotations

"""
Stage 2: Planner — task decomposition DAG.

Receives a TaskSpec from Stage 1 (Perceive) and produces a PlanDAG before any
tools are called.  Each node carries: description, tool_hints, dependencies,
estimated_effort, risk_level, and live status tracking.

The plan is persisted as the agent's current Intention and drives Stage 3.
"""

import json
import logging
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


class TaskStatus(str, Enum):
    pending = "pending"
    running = "running"
    done = "done"
    failed = "failed"
    skipped = "skipped"


class RiskLevel(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class EffortEstimate(str, Enum):
    small = "small"      # < 1 LLM call
    medium = "medium"    # 1-3 LLM calls
    large = "large"      # 3+ LLM calls / multi-step


@dataclass
class TaskNode:
    id: str
    description: str
    tool_hints: list[str] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)  # list of node ids
    estimated_effort: EffortEstimate = EffortEstimate.medium
    risk_level: RiskLevel = RiskLevel.low
    status: TaskStatus = TaskStatus.pending
    result: str | None = None
    error: str | None = None
    success_criteria: str | None = None
    # Formal plan metadata — enables pre/post condition reasoning and cost awareness.
    # preconditions: world-state facts that must hold before this task can start.
    # effects: facts that become true once this task completes successfully.
    # token_cost_estimate: rough token budget for this task (informational only —
    #   never used to exclude tasks; exists so the planner can report expected cost).
    preconditions: list[str] = field(default_factory=list)
    effects: list[str] = field(default_factory=list)
    token_cost_estimate: int = 0

    def mark_running(self) -> None:
        self.status = TaskStatus.running

    def mark_done(self, result: str = "") -> None:
        self.status = TaskStatus.done
        self.result = result

    def mark_failed(self, error: str = "") -> None:
        self.status = TaskStatus.failed
        self.error = error

    @property
    def failed(self) -> bool:
        return self.status == TaskStatus.failed

    @property
    def is_ready(self) -> bool:
        """True when all dependency nodes are done."""
        return self.status == TaskStatus.pending

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "tool_hints": self.tool_hints,
            "dependencies": self.dependencies,
            "estimated_effort": self.estimated_effort.value,
            "risk_level": self.risk_level.value,
            "status": self.status.value,
            "result": self.result,
            "error": self.error,
            "success_criteria": self.success_criteria,
            "preconditions": self.preconditions,
            "effects": self.effects,
            "token_cost_estimate": self.token_cost_estimate,
        }


@dataclass
class TaskSpec:
    goal: str
    complexity: str = "simple"       # simple | medium | complex
    ambiguities: list[str] = field(default_factory=list)
    known_context: dict[str, Any] = field(default_factory=dict)
    success_criteria: list[str] = field(default_factory=list)


class PlanDAG:
    """Directed acyclic graph of TaskNodes representing the agent's Intention."""

    def __init__(self, goal: str) -> None:
        self.id = str(uuid.uuid4())
        self.goal = goal
        self._nodes: dict[str, TaskNode] = {}

    def add_node(self, node: TaskNode) -> None:
        self._nodes[node.id] = node

    def get_node(self, node_id: str) -> TaskNode | None:
        return self._nodes.get(node_id)

    def ready_nodes(self) -> list[TaskNode]:
        """Return nodes whose dependencies are all done and are still pending."""
        done_ids = {n.id for n in self._nodes.values() if n.status == TaskStatus.done}
        return [
            n for n in self._nodes.values()
            if n.status == TaskStatus.pending
            and all(dep in done_ids for dep in n.dependencies)
        ]

    def all_done(self) -> bool:
        return all(n.status in (TaskStatus.done, TaskStatus.skipped) for n in self._nodes.values())

    def has_failures(self) -> bool:
        return any(n.status == TaskStatus.failed for n in self._nodes.values())

    def failed_nodes(self) -> list[TaskNode]:
        return [n for n in self._nodes.values() if n.status == TaskStatus.failed]

    def outputs(self) -> list[str]:
        return [n.result for n in self._nodes.values() if n.result]

    def summary(self) -> str:
        lines = [f"Plan for: {self.goal}"]
        for n in self._nodes.values():
            lines.append(f"  [{n.status.value:8}] {n.description}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "goal": self.goal,
            "nodes": [n.to_dict() for n in self._nodes.values()],
        }

    def replan_node(self, node: TaskNode, critique: str) -> None:
        """Reset a failed node so it can be retried after Reflexion."""
        node.status = TaskStatus.pending
        node.error = None
        # Prepend the critique into the node description so the executor sees it
        node.description = f"[Retry after critique: {critique}]\n{node.description}"


# ---------------------------------------------------------------------------
# LLM-driven planner
# ---------------------------------------------------------------------------


_DECOMPOSITION_PROMPT = """\
You are a task planner for an autonomous AI agent. Decompose the following goal
into a structured, ordered list of concrete sub-tasks.

Goal: {goal}

Context: {context}

Return a JSON array of task objects with this schema:
{{
  "tasks": [
    {{
      "id": "t1",
      "description": "...",
      "tool_hints": ["shell", "apply_patch"],
      "dependencies": [],
      "estimated_effort": "small|medium|large",
      "risk_level": "low|medium|high",
      "success_criteria": "observable condition that proves this sub-task done",
      "preconditions": ["fact that must be true before this task starts"],
      "effects": ["fact that becomes true once this task completes"],
      "token_cost_estimate": 2
    }}
  ],
  "overall_success_criteria": "observable condition that proves the entire goal achieved"
}}

Rules:
- Use "dependencies": ["t1", "t2"] to express that this task requires those to finish first.
- Keep tasks atomic — one tool call or one cohesive action per task.
- Include a test/verification step at the end for any code generation goal.
- preconditions: list world-state facts required before this task (e.g. "file X exists", "tests pass").
- effects: list facts that become true after this task (e.g. "file X updated", "dependency installed").
- token_cost_estimate: rough token count — small=1, medium=3, large=8.
- Return ONLY the JSON object, no prose.
"""


class Planner:
    """
    Decomposes goals into PlanDAGs using the model provider.

    Usage:
        planner = Planner(provider, model)
        plan = await planner.decompose(task_spec)
    """

    def __init__(self, provider: Any, model: str) -> None:
        self._provider = provider
        self._model = model

    async def decompose(self, task_spec: TaskSpec) -> PlanDAG:
        """Call the LLM once to produce a structured task DAG."""
        context_str = json.dumps(task_spec.known_context, ensure_ascii=True) if task_spec.known_context else "{}"
        prompt = _DECOMPOSITION_PROMPT.format(goal=task_spec.goal, context=context_str)

        try:
            raw = await self._call_llm(prompt)
            data = self._parse_json(raw)
            plan = self._build_dag(task_spec.goal, data)
        except Exception as exc:
            logger.warning("Planner decomposition failed (%s), using single-node fallback", exc)
            plan = self._fallback_plan(task_spec)

        return plan

    async def _call_llm(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        # Non-streaming single call; provider must support this interface
        async with self._provider.stream_messages(
            model=self._model,
            system="You are a precise task planner. Return only valid JSON.",
            messages=messages,
            tools=[],
            max_tokens=2048,
        ) as stream:
            chunks: list[str] = []
            async for event in stream:
                etype = getattr(event, "type", None)
                if etype == "content_block_delta":
                    delta = event.delta  # type: ignore[attr-defined]
                    if getattr(delta, "type", None) == "text_delta":
                        chunks.append(delta.text)
            return "".join(chunks)

    def _parse_json(self, raw: str) -> dict[str, Any]:
        text = raw.strip()
        # Strip markdown code fences if present
        if text.startswith("```"):
            lines = text.splitlines()
            text = "\n".join(lines[1:-1]) if len(lines) > 2 else text
        return json.loads(text)

    def _build_dag(self, goal: str, data: dict[str, Any]) -> PlanDAG:
        plan = PlanDAG(goal=goal)
        for raw_node in data.get("tasks", []):
            effort_raw = raw_node.get("estimated_effort", "medium")
            risk_raw = raw_node.get("risk_level", "low")
            try:
                effort = EffortEstimate(effort_raw)
            except ValueError:
                effort = EffortEstimate.medium
            try:
                risk = RiskLevel(risk_raw)
            except ValueError:
                risk = RiskLevel.low

            node = TaskNode(
                id=str(raw_node.get("id", uuid.uuid4())),
                description=str(raw_node.get("description", "")),
                tool_hints=list(raw_node.get("tool_hints", [])),
                dependencies=list(raw_node.get("dependencies", [])),
                estimated_effort=effort,
                risk_level=risk,
                success_criteria=raw_node.get("success_criteria"),
                preconditions=[str(p) for p in raw_node.get("preconditions", []) if p],
                effects=[str(e) for e in raw_node.get("effects", []) if e],
                token_cost_estimate=int(raw_node.get("token_cost_estimate", 0) or 0),
            )
            plan.add_node(node)
        return plan

    def _fallback_plan(self, task_spec: TaskSpec) -> PlanDAG:
        """Single-node plan used when the LLM decomposition fails."""
        plan = PlanDAG(goal=task_spec.goal)
        node = TaskNode(
            id="t1",
            description=task_spec.goal,
            tool_hints=[],
            dependencies=[],
            estimated_effort=EffortEstimate.large,
            risk_level=RiskLevel.medium,
        )
        plan.add_node(node)
        return plan
