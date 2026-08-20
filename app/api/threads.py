from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from ..config import get_settings
from ..errors import ThreadNotFoundError
from ..models.schemas import (
    ThreadCreateRequest,
    ThreadForkRequest,
    ThreadListResponse,
    ThreadReadResponse,
    ThreadResumeRequest,
    ThreadResponse,
)
from ..service.thread_manager import thread_manager

router = APIRouter(prefix="/threads", tags=["threads"])


def _404(thread_id: str):
    raise HTTPException(status_code=404, detail=f"Thread not found: {thread_id}")


# ------------------------------------------------------------------ #
# Create
# ------------------------------------------------------------------ #


@router.post("", response_model=ThreadResponse, status_code=201)
async def create_thread(body: ThreadCreateRequest) -> ThreadResponse:
    """Start a new coding session thread."""
    settings = get_settings()
    record = await thread_manager.create_thread(
        model=body.model or settings.cinder_model,
        model_provider=body.model_provider,
        cwd=body.cwd or settings.cinder_default_cwd,
        personality=body.personality,
        approval_policy=body.approval_policy,
        base_instructions=body.base_instructions,
        developer_instructions=body.developer_instructions,
        config=body.config,
        sandbox=body.sandbox,
        ephemeral=body.ephemeral,
    )
    return ThreadResponse(thread=record)


# ------------------------------------------------------------------ #
# List
# ------------------------------------------------------------------ #


@router.get("", response_model=ThreadListResponse)
async def list_threads(
    archived: bool | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    cursor: str | None = Query(default=None),
) -> ThreadListResponse:
    threads, next_cursor = await thread_manager.list_threads(
        archived=archived, limit=limit, cursor=cursor
    )
    return ThreadListResponse(threads=threads, cursor=next_cursor)


# ------------------------------------------------------------------ #
# Read
# ------------------------------------------------------------------ #


@router.get("/{thread_id}", response_model=ThreadReadResponse)
async def read_thread(
    thread_id: str,
    include_turns: bool = Query(default=False),
) -> ThreadReadResponse:
    try:
        if include_turns:
            thread, turns = await thread_manager.get_thread_with_turns(thread_id)
        else:
            thread = await thread_manager.get_thread(thread_id)
            turns = None
    except ThreadNotFoundError:
        _404(thread_id)
    return ThreadReadResponse(thread=thread, turns=turns)


# ------------------------------------------------------------------ #
# Update name
# ------------------------------------------------------------------ #


@router.put("/{thread_id}/name", response_model=ThreadResponse)
async def set_thread_name(thread_id: str, body: dict) -> ThreadResponse:
    try:
        record = await thread_manager.rename_thread(thread_id, body.get("name", ""))
    except ThreadNotFoundError:
        _404(thread_id)
    return ThreadResponse(thread=record)


# ------------------------------------------------------------------ #
# Archive / Unarchive
# ------------------------------------------------------------------ #


@router.post("/{thread_id}/archive", response_model=ThreadResponse)
async def archive_thread(thread_id: str) -> ThreadResponse:
    try:
        record = await thread_manager.archive_thread(thread_id)
    except ThreadNotFoundError:
        _404(thread_id)
    return ThreadResponse(thread=record)


@router.post("/{thread_id}/unarchive", response_model=ThreadResponse)
async def unarchive_thread(thread_id: str) -> ThreadResponse:
    try:
        record = await thread_manager.unarchive_thread(thread_id)
    except ThreadNotFoundError:
        _404(thread_id)
    return ThreadResponse(thread=record)


# ------------------------------------------------------------------ #
# Resume (reconfigure without starting a turn)
# ------------------------------------------------------------------ #


@router.post("/{thread_id}/resume", response_model=ThreadResponse)
async def resume_thread(thread_id: str, body: ThreadResumeRequest) -> ThreadResponse:
    from ..state.thread_store import thread_store
    try:
        record = await thread_store.update(
            thread_id,
            **{k: v for k, v in body.model_dump(exclude_none=True).items()},
        )
    except ThreadNotFoundError:
        _404(thread_id)
    return ThreadResponse(thread=record)


# ------------------------------------------------------------------ #
# Fork
# ------------------------------------------------------------------ #


@router.post("/{thread_id}/fork", response_model=ThreadResponse, status_code=201)
async def fork_thread(thread_id: str, body: ThreadForkRequest) -> ThreadResponse:
    try:
        payload = body.model_dump(exclude_none=True)
        record = await thread_manager.fork_thread(
            thread_id,
            **payload,
        )
    except ThreadNotFoundError:
        _404(thread_id)
    return ThreadResponse(thread=record)


# ------------------------------------------------------------------ #
# Compact (manual context compaction)
# ------------------------------------------------------------------ #


@router.post("/{thread_id}/compact", response_model=ThreadResponse)
async def compact_thread(thread_id: str) -> ThreadResponse:
    """Compact the conversation history: replace with a summary to save tokens."""
    try:
        record = await thread_manager.compact_thread(thread_id)
    except ThreadNotFoundError:
        _404(thread_id)
    return ThreadResponse(thread=record)


# ------------------------------------------------------------------ #
# Context info
# ------------------------------------------------------------------ #


@router.get("/{thread_id}/context")
async def get_thread_context(thread_id: str) -> dict:
    """Return the current conversation length and token estimate."""
    try:
        await thread_manager.get_thread(thread_id)
    except ThreadNotFoundError:
        _404(thread_id)

    from ..state.rollout_store import rollout_store
    from ..core.context_manager import approx_history_tokens, get_context_window
    from ..config import get_settings

    settings = get_settings()
    messages = await rollout_store.get_messages(thread_id)
    estimated_tokens = approx_history_tokens(messages)
    window = get_context_window(settings.cinder_model)

    return {
        "message_count": len(messages),
        "estimated_tokens": estimated_tokens,
        "context_window": window,
        "percent_used": round(estimated_tokens / window * 100, 1) if window else 0,
    }


# ------------------------------------------------------------------ #
# Memories
# ------------------------------------------------------------------ #


@router.get("/{thread_id}/memories")
async def get_thread_memories(thread_id: str) -> dict:
    """Return agent memories accumulated for this thread."""
    try:
        await thread_manager.get_thread(thread_id)
    except ThreadNotFoundError:
        _404(thread_id)

    from ..state.memory_store import memory_store
    records = await memory_store.get_for_thread(thread_id)
    return {
        "thread_id": thread_id,
        "memories": [
            {"id": r.id, "type": r.memory_type, "content": r.content, "turn_id": r.turn_id}
            for r in records
        ],
    }


# ------------------------------------------------------------------ #
# Inject response items (advanced)
# ------------------------------------------------------------------ #


@router.post("/{thread_id}/injectResponseItems")
async def inject_response_items(thread_id: str, body: dict) -> dict:
    """Inject externally-generated items into the thread conversation context."""
    try:
        await thread_manager.get_thread(thread_id)
    except ThreadNotFoundError:
        _404(thread_id)

    items = body.get("items", [])
    if items:
        from ..storage.memory import store as sse_store
        from ..state.rollout_store import rollout_store
        msg = {"role": "user", "content": f"[Injected Context]\n{items}"}
        sse_store.append_message(thread_id, msg)
        await rollout_store.append_message(thread_id, msg)
    return {"status": "ok", "injected_count": len(items)}


# ------------------------------------------------------------------ #
# Flush rollout (sync in-process → DB)
# ------------------------------------------------------------------ #


@router.post("/{thread_id}/flushRollout")
async def flush_rollout(thread_id: str) -> dict:
    """Force-sync the in-process conversation history to the SQLite rollout store."""
    try:
        await thread_manager.get_thread(thread_id)
    except ThreadNotFoundError:
        _404(thread_id)

    from ..storage.memory import store as sse_store
    from ..state.rollout_store import rollout_store
    msgs = sse_store.get_conversation(thread_id)
    db_count = await rollout_store.message_count(thread_id)
    new_msgs = msgs[db_count:]
    if new_msgs:
        await rollout_store.append_messages(thread_id, new_msgs)
    return {"status": "flushed", "synced_messages": len(new_msgs)}
