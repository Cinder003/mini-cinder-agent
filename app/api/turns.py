from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from ..config import get_settings
from ..errors import ThreadNotFoundError, TurnNotFoundError, TurnRateLimitedError
from ..models.schemas import (
    ApprovalDecision,
    TurnResponse,
    TurnStartRequest,
    TurnSteerRequest,
    UserInputAnswerRequest,
)
from ..service.thread_manager import thread_manager
from ..service.turn_runner import turn_runner
from ..service.approval_service import approval_service
from ..service.user_input_service import user_input_service

router = APIRouter(tags=["turns"])


def _404(resource: str, rid: str):
    raise HTTPException(status_code=404, detail=f"{resource} not found: {rid}")


def _409(msg: str):
    raise HTTPException(status_code=409, detail=msg)


def _429(msg: str, retry_after: int):
    raise HTTPException(
        status_code=429,
        detail=msg,
        headers={"Retry-After": str(retry_after)},
    )


# ------------------------------------------------------------------ #
# Start a turn
# ------------------------------------------------------------------ #


@router.post("/threads/{thread_id}/turns", response_model=TurnResponse, status_code=201)
async def start_turn(thread_id: str, body: TurnStartRequest) -> TurnResponse:
    """
    Start a new autonomous agent turn.

    The agent loop runs as a background asyncio task.
    Connect to `GET /threads/{thread_id}/turns/{turn_id}/stream` for events.
    """
    settings = get_settings()

    try:
        thread = await thread_manager.get_thread(thread_id)
    except ThreadNotFoundError:
        _404("Thread", thread_id)

    # Enforce one-active-turn-per-thread
    try:
        await thread_manager.assert_no_active_turn(thread_id)
    except Exception as exc:
        _409(str(exc))

    # Resolve parameters: request > thread > settings
    model = body.model or thread.model or settings.cinder_model
    model_provider = body.model_provider or thread.model_provider or settings.cinder_model_provider
    cwd = body.cwd or thread.cwd or settings.cinder_default_cwd
    approval_policy = (
        body.approval_policy.value if body.approval_policy
        else (thread.approval_policy.value if thread.approval_policy else settings.cinder_approval_policy)
    )
    personality = (
        body.personality.value if body.personality
        else (thread.personality.value if thread.personality else None)
    )

    # Normalise input
    if isinstance(body.input, str):
        input_items: list[dict] | str = [{"type": "text", "text": body.input}]
    else:
        input_items = [item.model_dump(exclude_none=True) for item in body.input]

    try:
        turn = await turn_runner.start(
            thread_id=thread_id,
            input_items=input_items,
            model=model,
            model_provider=model_provider,
            cwd=cwd,
            approval_policy=approval_policy,
            personality=personality,
            base_instructions=thread.base_instructions,
            developer_instructions=thread.developer_instructions,
            max_tokens=settings.cinder_max_tokens,
            max_loop_iterations=settings.cinder_max_loop_turns,
            effort=body.effort,
            output_schema=body.output_schema,
        )
    except TurnRateLimitedError as exc:
        _429(str(exc), exc.retry_after)
    return TurnResponse(turn=turn)


# ------------------------------------------------------------------ #
# Read a turn
# ------------------------------------------------------------------ #


@router.get("/threads/{thread_id}/turns/{turn_id}", response_model=TurnResponse)
async def get_turn(thread_id: str, turn_id: str) -> TurnResponse:
    try:
        await thread_manager.get_thread(thread_id)
    except ThreadNotFoundError:
        _404("Thread", thread_id)
    try:
        turn = await turn_runner.get_turn(turn_id)
    except TurnNotFoundError:
        _404("Turn", turn_id)
    return TurnResponse(turn=turn)


# ------------------------------------------------------------------ #
# Interrupt
# ------------------------------------------------------------------ #


@router.post("/threads/{thread_id}/turns/{turn_id}/interrupt", response_model=TurnResponse)
async def interrupt_turn(thread_id: str, turn_id: str) -> TurnResponse:
    """Cancel a running turn."""
    try:
        await thread_manager.get_thread(thread_id)
    except ThreadNotFoundError:
        _404("Thread", thread_id)

    turn = await turn_runner.interrupt(turn_id)
    return TurnResponse(turn=turn)


# ------------------------------------------------------------------ #
# Steer
# ------------------------------------------------------------------ #


@router.post("/threads/{thread_id}/turns/{turn_id}/steer", response_model=TurnResponse)
async def steer_turn(thread_id: str, turn_id: str, body: TurnSteerRequest) -> TurnResponse:
    """Inject additional user input into a running turn."""
    try:
        await thread_manager.get_thread(thread_id)
    except ThreadNotFoundError:
        _404("Thread", thread_id)

    if isinstance(body.input, str):
        input_items: list[dict] | str = body.input
    else:
        input_items = [item.model_dump(exclude_none=True) for item in body.input]

    try:
        turn = await turn_runner.steer(
            thread_id=thread_id,
            turn_id=turn_id,
            input_items=input_items,
            expected_turn_id=body.expected_turn_id,
        )
    except ValueError as exc:
        _409(str(exc))
    except TurnNotFoundError:
        _404("Turn", turn_id)

    return TurnResponse(turn=turn)


# ------------------------------------------------------------------ #
# Approve / reject a tool call
# ------------------------------------------------------------------ #


@router.post("/threads/{thread_id}/turns/{turn_id}/items/{item_id}/approve")
async def approve_item(
    thread_id: str,
    turn_id: str,
    item_id: str,
    body: ApprovalDecision,
) -> dict:
    """
    Post an approval decision for a pending tool-call (shell or file patch).

    decision: "accept" | "reject"
    """
    key = f"{turn_id}:{item_id}"

    # Try new approval_service first, then fall back to legacy sse_store gate
    resolved = approval_service.resolve(key, body.decision, body.reason)
    if not resolved:
        from ..storage.memory import store as sse_store
        sse_store.resolve_approval(key, body.decision)

    return {"status": "ok", "decision": body.decision, "item_id": item_id}


@router.post("/threads/{thread_id}/turns/{turn_id}/items/{item_id}/user-input")
async def resolve_user_input(
    thread_id: str,
    turn_id: str,
    item_id: str,
    body: UserInputAnswerRequest,
) -> dict:
    """
    Resolve a pending request_user_input tool call with structured answers.
    """
    key = f"{turn_id}:{item_id}"
    resolved = user_input_service.resolve_input(key, body.answers)
    if not resolved:
        raise HTTPException(status_code=404, detail=f"Pending user input not found: {key}")
    return {"status": "ok", "item_id": item_id}
