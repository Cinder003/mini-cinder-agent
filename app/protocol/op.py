from __future__ import annotations

"""
Op enum: all operations that can be submitted to the agent session.

Mirrors cinder-rs/protocol/src/protocol.rs Op enum exactly.

Each variant maps to one JSON-RPC method or internal agent action.
"""

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Op kinds (mirrors Rust Op enum variants)
# ---------------------------------------------------------------------------


class OpKind(str, Enum):
    # User submits a new turn
    UserTurn = "UserTurn"
    # Mid-turn injection from the user (steer)
    UserInput = "UserInput"
    # Interrupt the current turn
    Interrupt = "Interrupt"
    # Approve / reject a shell command
    ExecApproval = "ExecApproval"
    # Approve / reject a file patch
    ApplyPatchApproval = "ApplyPatchApproval"
    # Parent agent sends message to sub-agent
    InterAgentCommunication = "InterAgentCommunication"
    # Override the turn context (used by resume/fork)
    OverrideTurnContext = "OverrideTurnContext"
    # Refresh MCP server tool list
    McpServerRefresh = "McpServerRefresh"
    # Graceful shutdown
    Shutdown = "Shutdown"
    # Conversation start params (used internally)
    ConversationStart = "ConversationStart"


# ---------------------------------------------------------------------------
# Op payloads
# ---------------------------------------------------------------------------


class UserTurnOp(BaseModel):
    kind: Literal[OpKind.UserTurn] = OpKind.UserTurn
    input: list[dict[str, Any]] | str
    model: str | None = None
    approval_policy: str | None = None
    cwd: str | None = None


class UserInputOp(BaseModel):
    kind: Literal[OpKind.UserInput] = OpKind.UserInput
    input: list[dict[str, Any]] | str


class InterruptOp(BaseModel):
    kind: Literal[OpKind.Interrupt] = OpKind.Interrupt


class ExecApprovalOp(BaseModel):
    kind: Literal[OpKind.ExecApproval] = OpKind.ExecApproval
    item_id: str
    decision: str  # "accept" | "reject"
    reason: str | None = None


class ApplyPatchApprovalOp(BaseModel):
    kind: Literal[OpKind.ApplyPatchApproval] = OpKind.ApplyPatchApproval
    item_id: str
    decision: str  # "accept" | "reject"
    reason: str | None = None


class InterAgentCommunicationOp(BaseModel):
    kind: Literal[OpKind.InterAgentCommunication] = OpKind.InterAgentCommunication
    sender_thread_id: str
    message: str


class McpServerRefreshOp(BaseModel):
    kind: Literal[OpKind.McpServerRefresh] = OpKind.McpServerRefresh
    server_name: str | None = None  # None = refresh all


class ShutdownOp(BaseModel):
    kind: Literal[OpKind.Shutdown] = OpKind.Shutdown


# Union type
Op = (
    UserTurnOp
    | UserInputOp
    | InterruptOp
    | ExecApprovalOp
    | ApplyPatchApprovalOp
    | InterAgentCommunicationOp
    | McpServerRefreshOp
    | ShutdownOp
)


# ---------------------------------------------------------------------------
# Submission wrapper (mirrors Rust Submission struct)
# ---------------------------------------------------------------------------


class Submission(BaseModel):
    """A Submission wraps an Op with a unique ID and optional trace context."""

    id: str
    op: dict[str, Any]  # serialised Op
    trace: dict[str, str] | None = None  # W3C trace context
