from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field

from .enums import (
    AskForApproval,
    ItemType,
    MessagePhase,
    Personality,
    PlanItemStatus,
    ReasoningEffort,
    ReasoningSummary,
    SandboxMode,
    ThreadStatus,
    TurnStatus,
)

# ---------------------------------------------------------------------------
# Shared primitives
# ---------------------------------------------------------------------------

JsonObject = dict[str, Any]


class Error(BaseModel):
    code: str | None = None
    message: str | None = None


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


# ---------------------------------------------------------------------------
# Thread
# ---------------------------------------------------------------------------


class ThreadBase(BaseModel):
    parent_thread_id: str | None = None
    model: str | None = None
    model_provider: str | None = None
    cwd: str | None = None
    personality: Personality | None = None
    approval_policy: AskForApproval | None = None
    base_instructions: str | None = None
    developer_instructions: str | None = None
    config: JsonObject | None = None
    sandbox: SandboxMode | None = None
    ephemeral: bool | None = None


class ThreadCreateRequest(ThreadBase):
    pass


class ThreadResumeRequest(ThreadBase):
    pass


class ThreadForkRequest(ThreadBase):
    snapshot_mode: str | None = None
    truncate_before_user_message: int | None = None


class ThreadRecord(ThreadBase):
    id: str
    status: ThreadStatus = ThreadStatus.active
    name: str | None = None
    created_at: int = Field(default_factory=lambda: int(time.time()))
    updated_at: int = Field(default_factory=lambda: int(time.time()))
    archived_at: int | None = None
    turn_ids: list[str] = Field(default_factory=list)


class ThreadResponse(BaseModel):
    thread: ThreadRecord


class ThreadListResponse(BaseModel):
    threads: list[ThreadRecord]
    cursor: str | None = None


class ThreadReadResponse(BaseModel):
    thread: ThreadRecord
    turns: list[TurnRecord] | None = None


# ---------------------------------------------------------------------------
# Items  (sub-parts of a turn)
# ---------------------------------------------------------------------------


class PlanStep(BaseModel):
    title: str
    status: PlanItemStatus = PlanItemStatus.pending


class AgentMessageItem(BaseModel):
    type: ItemType = ItemType.agent_message
    id: str
    turn_id: str
    thread_id: str
    text: str = ""
    phase: MessagePhase | None = None


class CommandExecutionItem(BaseModel):
    type: ItemType = ItemType.command_execution
    id: str
    turn_id: str
    thread_id: str
    command: str
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    approved: bool = False


class FileChangeItem(BaseModel):
    type: ItemType = ItemType.file_change
    id: str
    turn_id: str
    thread_id: str
    patch: str
    result: str = ""
    approved: bool = False


class PlanItem(BaseModel):
    type: ItemType = ItemType.plan
    id: str
    turn_id: str
    thread_id: str
    steps: list[PlanStep] = Field(default_factory=list)
    explanation: str | None = None


class ReasoningItem(BaseModel):
    type: ItemType = ItemType.reasoning
    id: str
    turn_id: str
    thread_id: str
    text: str = ""


ThreadItem = AgentMessageItem | CommandExecutionItem | FileChangeItem | PlanItem | ReasoningItem


# ---------------------------------------------------------------------------
# Turn
# ---------------------------------------------------------------------------


class TurnInput(BaseModel):
    """Wire-format input item (matches the SDK's _to_wire_input output)."""
    type: str  # "text" | "image" | "localImage" | "skill" | "mention"
    text: str | None = None
    url: str | None = None
    path: str | None = None
    name: str | None = None


class TurnStartRequest(BaseModel):
    input: list[TurnInput] | str
    model: str | None = None
    model_provider: str | None = None
    approval_policy: AskForApproval | None = None
    cwd: str | None = None
    effort: ReasoningEffort | None = None
    output_schema: JsonObject | None = None
    personality: Personality | None = None
    sandbox_policy: JsonObject | None = None
    service_tier: str | None = None
    summary: ReasoningSummary | None = None


class TurnSteerRequest(BaseModel):
    input: list[TurnInput] | str
    expected_turn_id: str


class TurnRecord(BaseModel):
    id: str
    thread_id: str
    status: TurnStatus = TurnStatus.pending
    stop_reason: str | None = None
    error: Error | None = None
    items: list[ThreadItem] = Field(default_factory=list)
    usage: TokenUsage | None = None
    created_at: int = Field(default_factory=lambda: int(time.time()))
    completed_at: int | None = None


class TurnResponse(BaseModel):
    turn: TurnRecord


# Resolve forward references after all models are defined
ThreadReadResponse.model_rebuild()


# ---------------------------------------------------------------------------
# Model listing
# ---------------------------------------------------------------------------


class ModelInfo(BaseModel):
    id: str
    display_name: str
    provider: str = "anthropic"
    hidden: bool = False


class ModelListResponse(BaseModel):
    models: list[ModelInfo]


# ---------------------------------------------------------------------------
# Approval
# ---------------------------------------------------------------------------


class ApprovalDecision(BaseModel):
    decision: str  # "accept" | "reject"
    reason: str | None = None


class UserInputAnswerRequest(BaseModel):
    answers: dict[str, Any]
