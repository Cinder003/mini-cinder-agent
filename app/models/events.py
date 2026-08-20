from __future__ import annotations

"""
SSE event models — mirror the exact notification method names from the
original Cinder app-server protocol so clients built against that protocol
work with minimal changes.
"""

from typing import Any, Literal

from pydantic import BaseModel

from .enums import CommandExecOutputStream, TurnStatus
from .schemas import (
    PlanStep,
    ThreadRecord,
    TurnRecord,
    TokenUsage,
    ThreadItem,
)


# ---------------------------------------------------------------------------
# Base wrapper – every SSE line is JSON: {"method": "...", "params": {...}}
# ---------------------------------------------------------------------------


class BaseEvent(BaseModel):
    method: str
    params: Any


# ---------------------------------------------------------------------------
# Turn lifecycle
# ---------------------------------------------------------------------------


class TurnStartedParams(BaseModel):
    turn: TurnRecord


class TurnStartedEvent(BaseModel):
    method: Literal["turn/started"] = "turn/started"
    params: TurnStartedParams


class TurnCompletedParams(BaseModel):
    turn: TurnRecord


class TurnCompletedEvent(BaseModel):
    method: Literal["turn/completed"] = "turn/completed"
    params: TurnCompletedParams


class TurnSteeredParams(BaseModel):
    turn_id: str
    thread_id: str
    message: str


class TurnSteeredEvent(BaseModel):
    method: Literal["turn/steered"] = "turn/steered"
    params: TurnSteeredParams


# ---------------------------------------------------------------------------
# Thread lifecycle
# ---------------------------------------------------------------------------


class ThreadStartedParams(BaseModel):
    thread: ThreadRecord


class ThreadStartedEvent(BaseModel):
    method: Literal["thread/started"] = "thread/started"
    params: ThreadStartedParams


# ---------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------


class ItemStartedParams(BaseModel):
    item: ThreadItem


class ItemStartedEvent(BaseModel):
    method: Literal["item/started"] = "item/started"
    params: ItemStartedParams


class ItemCompletedParams(BaseModel):
    turn_id: str
    item: ThreadItem


class ItemCompletedEvent(BaseModel):
    method: Literal["item/completed"] = "item/completed"
    params: ItemCompletedParams


# ---------------------------------------------------------------------------
# Agent message streaming
# ---------------------------------------------------------------------------


class AgentMessageDeltaParams(BaseModel):
    turn_id: str
    item_id: str
    thread_id: str
    delta: str


class AgentMessageDeltaEvent(BaseModel):
    method: Literal["item/agentMessage/delta"] = "item/agentMessage/delta"
    params: AgentMessageDeltaParams


# ---------------------------------------------------------------------------
# Reasoning streaming (optional, forwarded from model thinking blocks)
# ---------------------------------------------------------------------------


class ReasoningTextDeltaParams(BaseModel):
    turn_id: str
    item_id: str
    thread_id: str
    delta: str


class ReasoningTextDeltaEvent(BaseModel):
    method: Literal["item/reasoning/textDelta"] = "item/reasoning/textDelta"
    params: ReasoningTextDeltaParams


# ---------------------------------------------------------------------------
# Command execution
# ---------------------------------------------------------------------------


class CommandExecutionApprovalParams(BaseModel):
    turn_id: str
    item_id: str
    thread_id: str
    command: str


class CommandExecutionApprovalEvent(BaseModel):
    method: Literal["item/commandExecution/requestApproval"] = "item/commandExecution/requestApproval"
    params: CommandExecutionApprovalParams


class CommandOutputDeltaParams(BaseModel):
    turn_id: str
    item_id: str
    thread_id: str
    stream: CommandExecOutputStream
    delta: str


class CommandOutputDeltaEvent(BaseModel):
    method: Literal["item/commandExecution/outputDelta"] = "item/commandExecution/outputDelta"
    params: CommandOutputDeltaParams


# ---------------------------------------------------------------------------
# File change
# ---------------------------------------------------------------------------


class FileChangeApprovalParams(BaseModel):
    turn_id: str
    item_id: str
    thread_id: str
    patch: str


class FileChangeApprovalEvent(BaseModel):
    method: Literal["item/fileChange/requestApproval"] = "item/fileChange/requestApproval"
    params: FileChangeApprovalParams


class FileChangeOutputDeltaParams(BaseModel):
    turn_id: str
    item_id: str
    thread_id: str
    delta: str


class FileChangeOutputDeltaEvent(BaseModel):
    method: Literal["item/fileChange/outputDelta"] = "item/fileChange/outputDelta"
    params: FileChangeOutputDeltaParams


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


class PlanDeltaParams(BaseModel):
    turn_id: str
    item_id: str
    thread_id: str
    steps: list[PlanStep]
    explanation: str | None = None


class PlanDeltaEvent(BaseModel):
    method: Literal["item/plan/delta"] = "item/plan/delta"
    params: PlanDeltaParams


# ---------------------------------------------------------------------------
# Request user input
# ---------------------------------------------------------------------------


class RequestUserInputOption(BaseModel):
    label: str
    description: str


class RequestUserInputQuestion(BaseModel):
    id: str
    header: str
    question: str
    options: list[RequestUserInputOption]


class RequestUserInputParams(BaseModel):
    turn_id: str
    item_id: str
    thread_id: str
    questions: list[RequestUserInputQuestion]


class RequestUserInputEvent(BaseModel):
    method: Literal["item/requestUserInput"] = "item/requestUserInput"
    params: RequestUserInputParams


# ---------------------------------------------------------------------------
# Sub-agent lifecycle
# ---------------------------------------------------------------------------


class SubAgentStatusParams(BaseModel):
    turn_id: str
    thread_id: str
    sub_agent_thread_id: str
    status: str
    message: str | None = None


class SubAgentStatusEvent(BaseModel):
    method: Literal["item/subAgent/status"] = "item/subAgent/status"
    params: SubAgentStatusParams


class SubAgentLifecycleParams(BaseModel):
    turn_id: str
    thread_id: str
    sub_agent_thread_id: str
    call_id: str | None = None
    sender_thread_id: str | None = None
    receiver_thread_id: str | None = None
    receiver_thread_ids: list[str] | None = None
    receiver_agent_nickname: str | None = None
    receiver_agent_role: str | None = None
    prompt: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    new_thread_id: str | None = None
    new_agent_nickname: str | None = None
    new_agent_role: str | None = None
    agent_statuses: list[dict[str, str | None]] | None = None
    statuses: dict[str, str] | None = None
    status: str | None = None
    message: str | None = None


class SubAgentSpawnBeginEvent(BaseModel):
    method: Literal["item/subAgent/spawnBegin"] = "item/subAgent/spawnBegin"
    params: SubAgentLifecycleParams


class SubAgentSpawnEndEvent(BaseModel):
    method: Literal["item/subAgent/spawnEnd"] = "item/subAgent/spawnEnd"
    params: SubAgentLifecycleParams


class SubAgentInteractionBeginEvent(BaseModel):
    method: Literal["item/subAgent/interactionBegin"] = "item/subAgent/interactionBegin"
    params: SubAgentLifecycleParams


class SubAgentInteractionEndEvent(BaseModel):
    method: Literal["item/subAgent/interactionEnd"] = "item/subAgent/interactionEnd"
    params: SubAgentLifecycleParams


class SubAgentWaitingBeginEvent(BaseModel):
    method: Literal["item/subAgent/waitingBegin"] = "item/subAgent/waitingBegin"
    params: SubAgentLifecycleParams


class SubAgentWaitingEndEvent(BaseModel):
    method: Literal["item/subAgent/waitingEnd"] = "item/subAgent/waitingEnd"
    params: SubAgentLifecycleParams


class SubAgentCloseBeginEvent(BaseModel):
    method: Literal["item/subAgent/closeBegin"] = "item/subAgent/closeBegin"
    params: SubAgentLifecycleParams


class SubAgentCloseEndEvent(BaseModel):
    method: Literal["item/subAgent/closeEnd"] = "item/subAgent/closeEnd"
    params: SubAgentLifecycleParams


class SubAgentResumeBeginEvent(BaseModel):
    method: Literal["item/subAgent/resumeBegin"] = "item/subAgent/resumeBegin"
    params: SubAgentLifecycleParams


class SubAgentResumeEndEvent(BaseModel):
    method: Literal["item/subAgent/resumeEnd"] = "item/subAgent/resumeEnd"
    params: SubAgentLifecycleParams


# ---------------------------------------------------------------------------
# Token usage
# ---------------------------------------------------------------------------


class TokenUsageUpdatedParams(BaseModel):
    turn_id: str
    token_usage: TokenUsage


class TokenUsageUpdatedEvent(BaseModel):
    method: Literal["thread/tokenUsage/updated"] = "thread/tokenUsage/updated"
    params: TokenUsageUpdatedParams


# ---------------------------------------------------------------------------
# Error
# ---------------------------------------------------------------------------


class ErrorParams(BaseModel):
    message: str
    code: str | None = None
    turn_id: str | None = None


class ErrorEvent(BaseModel):
    method: Literal["error"] = "error"
    params: ErrorParams


# ---------------------------------------------------------------------------
# Union type for all events
# ---------------------------------------------------------------------------

AnyEvent = (
    TurnStartedEvent
    | TurnCompletedEvent
    | TurnSteeredEvent
    | ThreadStartedEvent
    | ItemStartedEvent
    | ItemCompletedEvent
    | AgentMessageDeltaEvent
    | ReasoningTextDeltaEvent
    | CommandExecutionApprovalEvent
    | CommandOutputDeltaEvent
    | FileChangeApprovalEvent
    | FileChangeOutputDeltaEvent
    | PlanDeltaEvent
    | RequestUserInputEvent
    | SubAgentStatusEvent
    | SubAgentSpawnBeginEvent
    | SubAgentSpawnEndEvent
    | SubAgentInteractionBeginEvent
    | SubAgentInteractionEndEvent
    | SubAgentWaitingBeginEvent
    | SubAgentWaitingEndEvent
    | SubAgentCloseBeginEvent
    | SubAgentCloseEndEvent
    | SubAgentResumeBeginEvent
    | SubAgentResumeEndEvent
    | TokenUsageUpdatedEvent
    | ErrorEvent
)
