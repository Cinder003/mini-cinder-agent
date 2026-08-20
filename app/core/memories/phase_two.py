from __future__ import annotations

"""
Memory Phase 2 (usage + citation-aware consolidation pass).

Mirrors the intent of cinder-rs/core/src/memories/phase2.rs:
- operate after stage-1 extraction
- consolidate retained raw memories
- track usage signals so injected memories can be ranked by usefulness
"""

import logging
from typing import Any

from .consolidation import consolidate_memories

logger = logging.getLogger(__name__)

# Keep citation scan local and bounded per turn.
_CITATION_SCAN_MESSAGES = 20


def _extract_plain_text(messages: list[dict[str, Any]]) -> str:
    chunks: list[str] = []
    for msg in messages[-_CITATION_SCAN_MESSAGES:]:
        content = msg.get("content", "")
        if isinstance(content, str):
            chunks.append(content)
            continue
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    chunks.append(str(block.get("text", "")))
    return "\n".join(chunks).lower()


async def run_phase_two_memory(
    thread_id: str,
    *,
    messages: list[dict[str, Any]],
    model: str | None = None,
    model_provider: str | None = None,
) -> list[str]:
    """
    Execute phase-2 memory pass for a thread.

    1) Consolidate raw memories when threshold is met.
    2) Record usage/citation hits for memories referenced by recent dialogue.
    Returns the final consolidated memories snapshot.
    """
    from ...state.memory_store import memory_store

    consolidated = await consolidate_memories(
        thread_id,
        model=model,
        model_provider=model_provider,
    )

    # Usage/citation tracking from the latest conversational window.
    recent_text = _extract_plain_text(messages)
    if not recent_text:
        return consolidated

    memories = await memory_store.get_for_thread(thread_id)
    for mem in memories:
        content = (mem.content or "").strip()
        if not content:
            continue
        # Simple citation heuristic: match significant memory fragments.
        probe = content.lower()
        if len(probe) > 80:
            probe = probe[:80]
        if probe and probe in recent_text:
            try:
                await memory_store.record_usage(mem.id, citation=content[:180])
            except Exception as exc:
                logger.debug("phase2 usage tracking skipped for %s: %s", mem.id, exc)

    return consolidated

