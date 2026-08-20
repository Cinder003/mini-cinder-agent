from __future__ import annotations

import json
from typing import Any, AsyncIterator

import asyncio
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from ..config import get_settings
from ..core.cinder_bridge import CinderBridgeError, bridge

router = APIRouter(prefix="/cinder", tags=["cinder bridge"])


class RpcRequest(BaseModel):
    method: str
    params: dict[str, Any] = Field(default_factory=dict)


class NotifyRequest(BaseModel):
    method: str
    params: dict[str, Any] = Field(default_factory=dict)


class ServerRequestResponse(BaseModel):
    response: dict[str, Any] = Field(default_factory=dict)


def _ensure_bridge_allowed() -> None:
    if not get_settings().cinder_bridge_enabled:
        raise HTTPException(
            status_code=409,
            detail=(
                "Cinder bridge is disabled. Set CINDER_BRIDGE_ENABLED=true to "
                "proxy the real Cinder app-server."
            ),
        )


def _bridge_error(exc: Exception) -> HTTPException:
    return HTTPException(status_code=502, detail=str(exc))


@router.get("/status")
def status() -> dict[str, Any]:
    """Return bridge runtime status."""
    return bridge.status()


@router.post("/start")
def start() -> dict[str, Any]:
    """Start and initialize the real Cinder app-server bridge."""
    _ensure_bridge_allowed()
    try:
        bridge.start()
    except CinderBridgeError as exc:
        raise _bridge_error(exc) from exc
    return bridge.status()


@router.post("/stop")
def stop() -> dict[str, Any]:
    """Stop the Cinder app-server bridge process."""
    bridge.stop()
    return bridge.status()


@router.post("/rpc")
def rpc(body: RpcRequest) -> dict[str, Any]:
    """
    Call any Cinder app-server JSON-RPC method.

    Examples: `thread/start`, `turn/start`, `model/list`, `fs/readFile`,
    `plugin/list`, `mcpServerStatus/list`.
    """
    _ensure_bridge_allowed()
    try:
        bridge.start()
        result = bridge.request(body.method, body.params)
    except CinderBridgeError as exc:
        raise _bridge_error(exc) from exc
    return {"result": result}


@router.post("/notify")
def notify(body: NotifyRequest) -> dict[str, str]:
    """Send a JSON-RPC notification to the real Cinder app-server."""
    _ensure_bridge_allowed()
    try:
        bridge.start()
        bridge.notify(body.method, body.params)
    except CinderBridgeError as exc:
        raise _bridge_error(exc) from exc
    return {"status": "sent"}


@router.get("/notifications/stream")
async def notification_stream():
    """Stream raw Cinder app-server notifications as SSE events."""
    _ensure_bridge_allowed()
    try:
        bridge.start()
    except CinderBridgeError as exc:
        raise _bridge_error(exc) from exc

    async def _events() -> AsyncIterator[dict[str, Any]]:
        while True:
            message = await asyncio.to_thread(bridge.next_notification, 1.0)
            if message is None:
                yield {"event": "ping", "data": ""}
                continue
            yield {"data": json.dumps(message, ensure_ascii=False)}

    return EventSourceResponse(_events())


@router.get("/server-requests")
def list_server_requests() -> dict[str, Any]:
    """List Cinder server-to-client requests waiting for an HTTP response."""
    _ensure_bridge_allowed()
    return {"requests": bridge.list_server_requests()}


@router.get("/server-requests/stream")
async def server_request_stream():
    """Stream Cinder server-to-client requests that need a client response."""
    _ensure_bridge_allowed()
    try:
        bridge.start()
    except CinderBridgeError as exc:
        raise _bridge_error(exc) from exc

    async def _events() -> AsyncIterator[dict[str, Any]]:
        while True:
            message = await asyncio.to_thread(bridge.next_server_request_notification, 1.0)
            if message is None:
                yield {"event": "ping", "data": ""}
                continue
            yield {"data": json.dumps(message, ensure_ascii=False)}

    return EventSourceResponse(_events())


@router.post("/server-requests/{request_id}/respond")
def respond_to_server_request(
    request_id: str,
    body: ServerRequestResponse,
) -> dict[str, str]:
    """Resolve a pending server-to-client request from the Cinder app-server."""
    _ensure_bridge_allowed()
    if not bridge.respond_to_server_request(request_id, body.response):
        raise HTTPException(status_code=404, detail=f"Server request not found: {request_id}")
    return {"status": "sent"}
