from __future__ import annotations

"""
JSON-RPC / HTTP request body models for the app-server v2 protocol.

Method names mirror cinder-rs/app-server exactly so any Cinder-compatible
client can talk to this server without modification.
"""

from typing import Any, Literal
from pydantic import BaseModel


class ThreadStartRequest(BaseModel):
    """POST /threads  (method: thread/start)"""
    model: str | None = None
    model_provider: str | None = None
    cwd: str | None = None
    personality: str | None = None
    approval_policy: str | None = None
    base_instructions: str | None = None
    developer_instructions: str | None = None
    config: dict[str, Any] | None = None
    sandbox: str | None = None
    ephemeral: bool | None = None


class TurnStartRequest(BaseModel):
    """POST /threads/{id}/turns  (method: turn/start)"""
    input: list[dict[str, Any]] | str
    model: str | None = None
    model_provider: str | None = None
    approval_policy: str | None = None
    cwd: str | None = None
    effort: str | None = None                # "low" | "medium" | "high"
    output_schema: dict[str, Any] | None = None
    personality: str | None = None
    sandbox_policy: dict[str, Any] | None = None
    service_tier: str | None = None
    summary: str | None = None


class TurnSteerRequest(BaseModel):
    """POST /threads/{id}/turns/{id}/steer  (method: turn/steer)"""
    input: list[dict[str, Any]] | str
    expected_turn_id: str


class TurnInterruptRequest(BaseModel):
    """POST /threads/{id}/turns/{id}/interrupt  (method: turn/interrupt)"""
    pass


class ExecApprovalRequest(BaseModel):
    """POST /threads/{id}/turns/{id}/items/{id}/approve  (exec variant)"""
    decision: Literal["accept", "reject"]
    reason: str | None = None


class PatchApprovalRequest(BaseModel):
    """POST /threads/{id}/turns/{id}/items/{id}/approve  (patch variant)"""
    decision: Literal["accept", "reject"]
    reason: str | None = None
