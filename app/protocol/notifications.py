from __future__ import annotations

"""
SSE notification models — what the /stream endpoint sends to clients.

Each notification wraps one of the Event types with an envelope that
matches the app-server v2 notification format.
"""

from typing import Any, Literal
from pydantic import BaseModel


class Notification(BaseModel):
    """Base SSE notification envelope."""
    type: str
    data: dict[str, Any]


class TurnStartedNotification(BaseModel):
    type: Literal["turn/started"] = "turn/started"
    turn_id: str
    thread_id: str
    model: str | None = None
    started_at: int | None = None


class TurnCompletedNotification(BaseModel):
    type: Literal["turn/completed"] = "turn/completed"
    turn_id: str
    thread_id: str
    stop_reason: str | None = None
    usage: dict[str, Any] | None = None
    completed_at: int | None = None


class ItemStartedNotification(BaseModel):
    type: Literal["item/started"] = "item/started"
    item: dict[str, Any]


class ItemCompletedNotification(BaseModel):
    type: Literal["item/completed"] = "item/completed"
    item: dict[str, Any]


class AgentMessageDeltaNotification(BaseModel):
    type: Literal["item/agentMessage/delta"] = "item/agentMessage/delta"
    turn_id: str
    item_id: str
    thread_id: str
    delta: str


class ReasoningDeltaNotification(BaseModel):
    type: Literal["item/reasoning/delta"] = "item/reasoning/delta"
    turn_id: str
    item_id: str
    thread_id: str
    delta: str


class CommandOutputDeltaNotification(BaseModel):
    type: Literal["item/commandExecution/outputDelta"] = "item/commandExecution/outputDelta"
    turn_id: str
    item_id: str
    thread_id: str
    stream: str
    delta: str


class ApprovalRequestedNotification(BaseModel):
    type: Literal["item/commandExecution/requestApproval"] = "item/commandExecution/requestApproval"
    turn_id: str
    item_id: str
    thread_id: str
    action_type: str
    command_or_patch: str
    risk_level: str = "low"


class ErrorNotification(BaseModel):
    type: Literal["error"] = "error"
    turn_id: str | None = None
    message: str
    code: str | None = None


class ContextCompactedNotification(BaseModel):
    type: Literal["context/compacted"] = "context/compacted"
    turn_id: str
    thread_id: str
    messages_before: int
    messages_after: int
