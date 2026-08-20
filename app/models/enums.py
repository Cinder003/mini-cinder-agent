from __future__ import annotations

from enum import Enum


class TurnStatus(str, Enum):
    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"
    interrupted = "interrupted"


class ThreadStatus(str, Enum):
    active = "active"
    archived = "archived"


class Personality(str, Enum):
    default = "default"
    pragmatic = "pragmatic"
    cautious = "cautious"


class AskForApproval(str, Enum):
    untrusted = "untrusted"       # ask before any action
    on_failure = "on-failure"     # ask only when action fails
    on_request = "on-request"     # ask only when agent explicitly requests
    never = "never"               # auto-approve everything (default / safest for dev)


class SandboxMode(str, Enum):
    inherit = "inherit"
    disabled = "disabled"
    permissive = "permissive"
    standard = "standard"


class ReasoningEffort(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class ReasoningSummary(str, Enum):
    none = "none"
    concise = "concise"
    detailed = "detailed"


class ItemType(str, Enum):
    agent_message = "agentMessage"
    command_execution = "commandExecution"
    file_change = "fileChange"
    plan = "plan"
    reasoning = "reasoning"


class PlanItemStatus(str, Enum):
    pending = "pending"
    in_progress = "in_progress"
    completed = "completed"
    cancelled = "cancelled"


class CommandExecOutputStream(str, Enum):
    stdout = "stdout"
    stderr = "stderr"


class MessagePhase(str, Enum):
    thinking = "thinking"
    final_answer = "final_answer"
