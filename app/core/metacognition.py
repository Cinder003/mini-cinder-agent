from __future__ import annotations

"""
Meta-Cognition — the agent's awareness of its own cognitive state.

Tracks four signals:
  1. confidence      — 0.0–1.0; drives whether to respond, caveat, ask, or refuse
  2. knowledge_gaps  — explicit list of things the agent detected it doesn't know
  3. plan_status     — on_track | stuck | replanning | diverging
  4. failed_attempts — tool calls + approaches already tried that failed

These signals gate escalation logic, Reflexion triggers, and replanning.
"""

from dataclasses import dataclass, field
from enum import Enum


class PlanStatus(str, Enum):
    on_track = "on_track"
    stuck = "stuck"
    replanning = "replanning"
    diverging = "diverging"


@dataclass
class FailedAttempt:
    tool: str
    args: dict
    reason: str


@dataclass
class MetaCognitiveState:
    confidence: float = 1.0
    knowledge_gaps: list[str] = field(default_factory=list)
    plan_status: PlanStatus = PlanStatus.on_track
    failed_attempts: list[FailedAttempt] = field(default_factory=list)
    uncertainty_reasons: list[str] = field(default_factory=list)

    # Thresholds
    STUCK_THRESHOLD: int = 2
    REPLAN_THRESHOLD: int = 3
    ESCALATE_THRESHOLD: int = 5
    CONFIDENCE_REFUSE: float = 0.3
    CONFIDENCE_ASK: float = 0.6
    CONFIDENCE_CAVEAT: float = 0.85

    def record_failure(self, tool: str, reason: str, args: dict | None = None) -> None:
        self.failed_attempts.append(FailedAttempt(tool=tool, args=args or {}, reason=reason))
        n = len(self.failed_attempts)
        if n >= self.REPLAN_THRESHOLD:
            self.plan_status = PlanStatus.replanning
        elif n >= self.STUCK_THRESHOLD:
            self.plan_status = PlanStatus.stuck

    def already_tried(self, tool: str, args: dict | None = None) -> bool:
        args = args or {}
        return any(
            a.tool == tool and a.args == args
            for a in self.failed_attempts
        )

    def record_gap(self, gap: str) -> None:
        if gap not in self.knowledge_gaps:
            self.knowledge_gaps.append(gap)

    def update_confidence(self, score: float) -> None:
        self.confidence = max(0.0, min(1.0, score))
        if self.confidence < self.CONFIDENCE_REFUSE:
            self.plan_status = PlanStatus.diverging

    def should_escalate(self) -> bool:
        return (
            len(self.failed_attempts) >= self.ESCALATE_THRESHOLD
            or self.confidence < self.CONFIDENCE_REFUSE
        )

    def should_ask_user(self) -> bool:
        return self.confidence < self.CONFIDENCE_ASK and not self.should_escalate()

    def should_add_caveats(self) -> bool:
        return self.CONFIDENCE_ASK <= self.confidence < self.CONFIDENCE_CAVEAT

    def response_posture(self) -> str:
        """Human-readable description of how the agent should respond."""
        if self.confidence > self.CONFIDENCE_CAVEAT:
            return "respond_directly"
        if self.confidence > self.CONFIDENCE_ASK:
            return "note_caveats"
        if self.confidence > self.CONFIDENCE_REFUSE:
            return "ask_or_escalate"
        return "refuse_and_explain"

    def mark_diverging(self) -> None:
        self.plan_status = PlanStatus.diverging

    def mark_replanning(self) -> None:
        self.plan_status = PlanStatus.replanning

    def mark_on_track(self) -> None:
        self.plan_status = PlanStatus.on_track

    def failure_count(self) -> int:
        return len(self.failed_attempts)

    def reset_for_retry(self) -> None:
        """Clear per-node failure state when a plan node is successfully retried."""
        if self.failed_attempts:
            self.failed_attempts.pop()
        if len(self.failed_attempts) < self.STUCK_THRESHOLD:
            self.plan_status = PlanStatus.on_track

    def to_dict(self) -> dict:
        return {
            "confidence": self.confidence,
            "knowledge_gaps": self.knowledge_gaps,
            "plan_status": self.plan_status.value,
            "failed_attempts": [
                {"tool": a.tool, "reason": a.reason} for a in self.failed_attempts
            ],
            "uncertainty_reasons": self.uncertainty_reasons,
            "response_posture": self.response_posture(),
        }
