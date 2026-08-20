from __future__ import annotations

"""
Memory consolidation: de-duplicate and merge raw per-turn memories.

Mirrors cinder-rs/core/src/memories/consolidation.rs.

After accumulating several raw memory bullets across turns, consolidation:
  1. De-duplicates near-identical bullets.
  2. Merges related bullets into higher-level summaries.
  3. Caps the total memory to a manageable size.
  4. Replaces raw_memory records in the DB with the consolidated set.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)

# Max bullets to keep after consolidation
MAX_CONSOLIDATED_BULLETS: int = 30
# Min raw bullets before triggering consolidation
CONSOLIDATION_THRESHOLD: int = 10


async def consolidate_memories(
    thread_id: str,
    *,
    model: str | None = None,
    model_provider: str | None = None,
) -> list[str]:
    """
    Load all raw memories for a thread, consolidate them, persist the result.

    Returns the consolidated bullet list.
    """
    from ...state.memory_store import memory_store
    from ...config import get_settings

    settings = get_settings()
    use_model = model or settings.cinder_model

    raw_records = await memory_store.get_for_thread(thread_id)
    raw_bullets = [
        r.content
        for r in raw_records
        if r.memory_type == "raw" and r.content.strip()
    ]

    if len(raw_bullets) < CONSOLIDATION_THRESHOLD:
        # Not enough to consolidate yet
        return raw_bullets

    try:
        consolidated = await _call_consolidation_model(
            raw_bullets,
            model=use_model,
            model_provider=model_provider,
        )
    except Exception as exc:
        logger.warning("Memory consolidation failed: %s", exc)
        return raw_bullets

    # Persist consolidated memories and clear raw ones
    from ...state.memory_store import memory_store
    await memory_store.clear_raw(thread_id)
    for bullet in consolidated:
        await memory_store.add(
            thread_id=thread_id,
            turn_id="consolidated",
            content=bullet,
            memory_type="consolidated",
        )

    return consolidated


async def _call_consolidation_model(
    bullets: list[str],
    *,
    model: str,
    model_provider: str | None = None,
) -> list[str]:
    import json
    from ...core.model_providers import get_model_provider
    from ...config import get_settings

    settings = get_settings()
    provider = get_model_provider(model_provider or settings.cinder_model_provider)

    bullets_text = "\n".join(f"- {b}" for b in bullets)
    prompt = f"""\
Below are raw memory bullets extracted from agent turns.
Consolidate them into at most {MAX_CONSOLIDATED_BULLETS} high-quality bullets.

Rules:
- Merge near-duplicates into one.
- Drop anything generic or obvious.
- Keep the most specific and actionable items.
- Preserve category tags: [USER_PREF], [REPO_FACT], [WORKFLOW], [AVOID].
- Output ONLY a JSON array of strings, no other text.

Raw bullets:
{bullets_text}
"""

    raw = await provider.complete_message(
        model=model,
        system="You are a memory consolidation assistant. Output only JSON.",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=2048,
    )

    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1].lstrip("json").strip()

    try:
        result = json.loads(raw)
        if isinstance(result, list):
            return [str(b) for b in result[:MAX_CONSOLIDATED_BULLETS]]
    except json.JSONDecodeError:
        pass

    return bullets[:MAX_CONSOLIDATED_BULLETS]
