from __future__ import annotations

"""
Event enum: all events emitted by the agent session.

Mirrors cinder-rs/protocol/src/protocol.rs Event enum and EventMsg variants.
"""

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel


class EventKind(str, Enum):
    # A turn lifecycle event
    Turn = "Turn"
    # An item within a turn has started streaming
    ItemStarted = "ItemStarted"
    # Raw model response item (internal)
    RawResponseItem = "RawResponseItem"
    # An item within a turn has completed
    ItemCompleted = "ItemCompleted"
    # A turn was aborted (interrupted, errored)
    TurnAborted = "TurnAborted"
    # Streaming delta for agent message text
    AgentMessageDelta = "AgentMessageDelta"
    # Streaming delta for reasoning/thinking
    ReasoningDelta = "ReasoningDelta"
    # Streaming delta for command stdout/stderr
    CommandOutputDelta = "CommandOutputDelta"
    # Streaming delta for file change result
    FileChangeOutputDelta = "FileChangeOutputDelta"
    # Plan updated
    PlanDelta = "PlanDelta"
    # Token usage snapshot
    TokenUsageUpdated = "TokenUsageUpdated"
    # Context compaction completed
    ContextCompacted = "ContextCompacted"
    # Error (non-fatal)
    Error = "Error"
    # Warning
    Warning = "Warning"
    # Hook lifecycle
    HookStarted = "HookStarted"
    HookCompleted = "HookCompleted"
    # MCP tool call
    McpToolCall = "McpToolCall"
    # Thread/turn approval request
    ApprovalRequested = "ApprovalRequested"


# ---------------------------------------------------------------------------
# Event payloads
# ---------------------------------------------------------------------------


class TurnStartedEvent(BaseModel):
    kind: Literal[EventKind.Turn] = EventKind.Turn
    phase: str = "started"
    turn_id: str
    thread_id: str
    model: str | None = None
    started_at: int | None = None


class TurnCompletedEvent(BaseModel):
    kind: Literal[EventKind.Turn] = EventKind.Turn
    phase: str = "completed"
    turn_id: str
    thread_id: str
    stop_reason: str | None = None
    usage: dict[str, Any] | None = None
    completed_at: int | None = None


class TurnAbortedEvent(BaseModel):
    kind: Literal[EventKind.TurnAborted] = EventKind.TurnAborted
    turn_id: str
    thread_id: str
    reason: str


class ItemStartedEvent(BaseModel):
    kind: Literal[EventKind.ItemStarted] = EventKind.ItemStarted
    item: dict[str, Any]


class ItemCompletedEvent(BaseModel):
    kind: Literal[EventKind.ItemCompleted] = EventKind.ItemCompleted
    item: dict[str, Any]


class AgentMessageDeltaEvent(BaseModel):
    kind: Literal[EventKind.AgentMessageDelta] = EventKind.AgentMessageDelta
    turn_id: str
    item_id: str
    thread_id: str
    delta: str


class ReasoningDeltaEvent(BaseModel):
    kind: Literal[EventKind.ReasoningDelta] = EventKind.ReasoningDelta
    turn_id: str
    item_id: str
    thread_id: str
    delta: str


class CommandOutputDeltaEvent(BaseModel):
    kind: Literal[EventKind.CommandOutputDelta] = EventKind.CommandOutputDelta
    turn_id: str
    item_id: str
    thread_id: str
    stream: str  # "stdout" | "stderr"
    delta: str


class FileChangeOutputDeltaEvent(BaseModel):
    kind: Literal[EventKind.FileChangeOutputDelta] = EventKind.FileChangeOutputDelta
    turn_id: str
    item_id: str
    thread_id: str
    delta: str


class PlanDeltaEvent(BaseModel):
    kind: Literal[EventKind.PlanDelta] = EventKind.PlanDelta
    turn_id: str
    item_id: str
    thread_id: str
    steps: list[dict[str, Any]]
    explanation: str | None = None


class TokenUsageUpdatedEvent(BaseModel):
    kind: Literal[EventKind.TokenUsageUpdated] = EventKind.TokenUsageUpdated
    turn_id: str
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


class ContextCompactedEvent(BaseModel):
    kind: Literal[EventKind.ContextCompacted] = EventKind.ContextCompacted
    turn_id: str
    thread_id: str
    messages_before: int
    messages_after: int


class ErrorEvent(BaseModel):
    kind: Literal[EventKind.Error] = EventKind.Error
    turn_id: str | None = None
    message: str
    code: str | None = None


class ApprovalRequestedEvent(BaseModel):
    kind: Literal[EventKind.ApprovalRequested] = EventKind.ApprovalRequested
    turn_id: str
    thread_id: str
    item_id: str
    action_type: str  # "shell" | "file_change" | "mcp_tool"
    command_or_patch: str
    risk_level: str = "low"


# Union type
Event = (
    TurnStartedEvent
    | TurnCompletedEvent
    | TurnAbortedEvent
    | ItemStartedEvent
    | ItemCompletedEvent
    | AgentMessageDeltaEvent
    | ReasoningDeltaEvent
    | CommandOutputDeltaEvent
    | FileChangeOutputDeltaEvent
    | PlanDeltaEvent
    | TokenUsageUpdatedEvent
    | ContextCompactedEvent
    | ErrorEvent
    | ApprovalRequestedEvent
)
