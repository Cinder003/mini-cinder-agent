from __future__ import annotations

"""
Memory Writing Agent — Phase 1.

Mirrors cinder-rs/core/src/memories/phase1.rs

After each turn completes, this agent analyses up to CONCURRENCY_LIMIT
rollouts in parallel, extracts raw memories, and persists the results to
SQLite via a job-claim / mark-complete pattern — exactly as the Rust
implementation does.

Key constants from Rust:
  CONCURRENCY_LIMIT = 8
  DEFAULT_ROLLOUT_TOKEN_LIMIT = 150_000  (chars ≈ 600k)
  JOB_LEASE_SECONDS = 3600
  JOB_RETRY_DELAY_SECONDS = 3600
  MAX_MEMORY_TOOL_SUMMARY_TOKENS = 5_000
"""

import asyncio
import json
import logging
import re
import time
from typing import Any

from ...config import get_settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants (mirroring Rust phase_one:: consts)
# ---------------------------------------------------------------------------

CONCURRENCY_LIMIT: int = 8           # phase_one::CONCURRENCY_LIMIT
JOB_LEASE_SECONDS: int = 3600        # phase_one::JOB_LEASE_SECONDS
JOB_RETRY_DELAY_SECONDS: int = 3600  # phase_one::JOB_RETRY_DELAY_SECONDS
THREAD_SCAN_LIMIT: int = 5_000       # phase_one::THREAD_SCAN_LIMIT
PRUNE_BATCH_SIZE: int = 200          # phase_one::PRUNE_BATCH_SIZE
_MAX_ROLLOUT_CHARS: int = 600_000    # 150k tokens * 4 chars/token
_MAX_SUMMARY_CHARS: int = 20_000     # 5k tokens * 4 chars/token
_TRANSCRIPT_WINDOW: int = 30         # last N messages in transcript

# Regex patterns for secret redaction (mirrors cinder-rs::cinder_secrets)
_SECRET_PATTERNS = [
    re.compile(r'(?:apikey|api_key|token|secret|password|passwd|auth|bearer)\s*[:=]\s*[\w\-\.]+', re.IGNORECASE),
    re.compile(r'sk-[A-Za-z0-9]{20,}'),
    re.compile(r'ghp_[A-Za-z0-9]{20,}'),
    re.compile(r'AKIA[A-Z0-9]{16}'),  # AWS access key
]

# ---------------------------------------------------------------------------
# System prompt (verbatim from stage_one_system.md key excerpt)
# ---------------------------------------------------------------------------

STAGE_ONE_SYSTEM_PROMPT = """\
## Memory Writing Agent: Phase 1 (Single Rollout)

You are a Memory Writing Agent.

Your job: convert raw agent rollouts into useful raw memories and rollout summaries.

The goal is to help future agents:
- deeply understand the user without requiring repetitive instructions,
- solve similar tasks with fewer tool calls and reasoning tokens,
- reuse proven workflows and verification checklists,
- avoid known landmines and failure modes.

============================================================
GLOBAL SAFETY RULES (STRICT)
============================================================

- Raw rollouts are immutable evidence. NEVER edit raw rollouts.
- Evidence-based only: do not invent facts.
- Redact secrets: replace tokens/keys/passwords with [REDACTED_SECRET].
- Avoid copying large tool outputs verbatim.
- No-op is allowed and preferred when there is no meaningful learning.

============================================================
NO-OP / MINIMUM SIGNAL GATE
============================================================

Before writing output, ask:
"Will a future agent plausibly act better because of what I write here?"

If the turn was mostly:
- one-off queries with no durable insight,
- generic status updates without takeaways,
- temporary facts that should be re-queried,
- obvious/common knowledge,
- no new artifacts or reusable steps,

then return:
{"rollout_summary":"","rollout_slug":"","raw_memory":""}

============================================================
OUTPUT FORMAT (JSON)
============================================================

Return a single JSON object with exactly these fields:

{
  "rollout_summary": "<1-3 sentence summary of what happened this turn, or empty>",
  "rollout_slug": "<5-10 word slug, lowercase hyphenated, or empty>",
  "raw_memory": "<bullet-point memories worth keeping, or empty>"
}

Rules for raw_memory:
- Each bullet starts with a category tag: [USER_PREF], [REPO_FACT], [WORKFLOW], or [AVOID].
- Maximum 5 bullets per turn.
- Each bullet ≤ 120 characters.
- Only include if it genuinely helps future agents.
"""

STAGE_ONE_USER_PROMPT = """\
Analyse the turn transcript below and extract memories.

Return ONLY the JSON object described in the system prompt, with no extra text.

<turn_transcript>
{transcript}
</turn_transcript>
"""

# JSON schema passed as output_schema to force structured model output
_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "rollout_summary": {"type": "string"},
        "rollout_slug": {"type": ["string", "null"]},
        "raw_memory": {"type": "string"},
    },
    "required": ["rollout_summary", "rollout_slug", "raw_memory"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Secret Redaction (mirrors cinder-rs::cinder_secrets::redact_secrets)
# ---------------------------------------------------------------------------

def _redact_secrets(text: str) -> str:
    """Replace secrets with [REDACTED_SECRET]."""
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub('[REDACTED_SECRET]', text)
    return text


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def run_stage_one_memory(
    thread_id: str,
    turn_id: str,
    messages: list[dict[str, Any]],
    *,
    model: str | None = None,
    model_provider: str | None = None,
) -> dict[str, str]:
    """
    Run the Memory Writing Agent on the conversation messages for one turn.

    Returns a dict with keys: rollout_summary, rollout_slug, raw_memory.
    If nothing is worth saving, all values will be empty strings.
    Also persists the result to SQLite (mirrors Rust job-claim/mark pattern).
    """
    settings = get_settings()
    use_model = model or settings.cinder_model

    # Enforce lease: check if this thread_id already has a recent job
    if not await _claim_job(thread_id, turn_id):
        logger.debug("Stage-1 memory: skipping thread %s (lease held or already processed)", thread_id)
        return {"rollout_summary": "", "rollout_slug": "", "raw_memory": ""}

    transcript = _build_transcript(messages)
    if not transcript.strip():
        await _mark_job_no_output(thread_id, turn_id)
        return {"rollout_summary": "", "rollout_slug": "", "raw_memory": ""}

    try:
        result = await _call_memory_model(
            transcript,
            model=use_model,
            model_provider=model_provider,
        )
    except Exception as exc:
        logger.warning("Stage-1 memory generation failed: %s", exc)
        await _mark_job_failed(thread_id, turn_id, str(exc))
        return {"rollout_summary": "", "rollout_slug": "", "raw_memory": ""}

    # Redact secrets from output (mirrors Rust redact_secrets)
    result["raw_memory"] = _redact_secrets(result["raw_memory"])
    result["rollout_summary"] = _redact_secrets(result["rollout_summary"])
    result["rollout_slug"] = _redact_secrets(result.get("rollout_slug") or "")

    if result["raw_memory"] or result["rollout_summary"]:
        await _mark_job_succeeded(thread_id, turn_id, result)
    else:
        await _mark_job_no_output(thread_id, turn_id)

    return result


async def run_stage_one_batch(
    jobs: list[dict[str, Any]],
    *,
    model: str | None = None,
    model_provider: str | None = None,
) -> list[dict[str, str]]:
    """
    Run phase-1 memory extraction on multiple thread rollouts in parallel.
    Mirrors the buffer_unordered(CONCURRENCY_LIMIT) pattern from Rust phase1.rs.
    """
    semaphore = asyncio.Semaphore(CONCURRENCY_LIMIT)

    async def _run_one(job: dict[str, Any]) -> dict[str, str]:
        async with semaphore:
            return await run_stage_one_memory(
                thread_id=job["thread_id"],
                turn_id=job["turn_id"],
                messages=job["messages"],
                model=model,
                model_provider=model_provider,
            )

    return list(await asyncio.gather(*[_run_one(j) for j in jobs]))


# ---------------------------------------------------------------------------
# SQLite job claim / mark helpers (mirrors Rust state_db claim pattern)
# ---------------------------------------------------------------------------

async def _claim_job(thread_id: str, turn_id: str) -> bool:
    """
    Attempt to claim a stage-1 job for this thread/turn.
    Returns True if the job should proceed (not already running or recently done).
    Uses SQLite agent_metadata as a simple lease table.
    """
    try:
        from ...state.db import get_db
        db = get_db()
        now = int(time.time())
        key = f"stage1_job:{thread_id}:{turn_id}"
        async with db.conn.execute(
            "SELECT value FROM agent_metadata WHERE key = ?", (key,)
        ) as cur:
            row = await cur.fetchone()
        if row:
            state = json.loads(row["value"])
            if state.get("status") in ("succeeded", "failed", "no_output"):
                return False
            # Retry if lease expired
            if now - state.get("leased_at", 0) < JOB_LEASE_SECONDS:
                return False
        # Claim the lease
        async with db.transaction():
            await db.conn.execute(
                "INSERT OR REPLACE INTO agent_metadata (key, value) VALUES (?, ?)",
                (key, json.dumps({"status": "running", "leased_at": now})),
            )
        return True
    except Exception as exc:
        logger.warning("Stage-1 job claim failed: %s", exc)
        return True  # fail-open so memory still runs


async def _mark_job_succeeded(thread_id: str, turn_id: str, result: dict[str, str]) -> None:
    try:
        from ...state.db import get_db
        db = get_db()
        key = f"stage1_job:{thread_id}:{turn_id}"
        async with db.transaction():
            await db.conn.execute(
                "INSERT OR REPLACE INTO agent_metadata (key, value) VALUES (?, ?)",
                (key, json.dumps({"status": "succeeded", "result": result, "completed_at": int(time.time())})),
            )
        # Write to memories table with scope-aware classification.
        # [REPO_FACT] and [WORKFLOW] bullets → semantic (cross-thread domain knowledge).
        # [USER_PREF] and [AVOID] bullets → episodic (thread-local observations).
        # Each bullet saved as its own record so scopes can differ within one extraction.
        raw_memory = result.get("raw_memory", "")
        if raw_memory:
            from ...state.memory_store import memory_store
            bullets = [
                line.strip().lstrip("- ").strip()
                for line in raw_memory.splitlines()
                if line.strip() and line.strip().startswith(("- [", "["))
            ]
            if bullets:
                for bullet in bullets:
                    scope = "semantic" if bullet.startswith(("[REPO_FACT]", "[WORKFLOW]")) else "episodic"
                    await memory_store.save(
                        thread_id, turn_id, bullet, memory_type="raw", memory_scope=scope
                    )
            else:
                # Fallback: save the whole block as episodic if bullets can't be parsed
                await memory_store.save(
                    thread_id, turn_id, raw_memory, memory_type="raw", memory_scope="episodic"
                )
    except Exception as exc:
        logger.warning("Stage-1 mark succeeded failed: %s", exc)


async def _mark_job_failed(thread_id: str, turn_id: str, reason: str) -> None:
    try:
        from ...state.db import get_db
        db = get_db()
        key = f"stage1_job:{thread_id}:{turn_id}"
        retry_at = int(time.time()) + JOB_RETRY_DELAY_SECONDS
        async with db.transaction():
            await db.conn.execute(
                "INSERT OR REPLACE INTO agent_metadata (key, value) VALUES (?, ?)",
                (key, json.dumps({"status": "failed", "reason": reason, "retry_at": retry_at})),
            )
    except Exception as exc:
        logger.warning("Stage-1 mark failed: %s", exc)


async def _mark_job_no_output(thread_id: str, turn_id: str) -> None:
    try:
        from ...state.db import get_db
        db = get_db()
        key = f"stage1_job:{thread_id}:{turn_id}"
        async with db.transaction():
            await db.conn.execute(
                "INSERT OR REPLACE INTO agent_metadata (key, value) VALUES (?, ?)",
                (key, json.dumps({"status": "no_output", "completed_at": int(time.time())})),
            )
    except Exception as exc:
        logger.warning("Stage-1 mark no_output failed: %s", exc)


# ---------------------------------------------------------------------------
# Model call
# ---------------------------------------------------------------------------


async def _call_memory_model(
    transcript: str,
    *,
    model: str,
    model_provider: str | None = None,
) -> dict[str, str]:
    from ..model_providers import get_model_provider
    settings = get_settings()

    provider = get_model_provider(model_provider or settings.cinder_model_provider)
    prompt = STAGE_ONE_USER_PROMPT.format(transcript=transcript[:_MAX_ROLLOUT_CHARS])

    raw = await provider.complete_message(
        model=model,
        system=STAGE_ONE_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1024,
    )

    # Parse JSON — be lenient about code fence wrapping
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1].lstrip("json").strip()

    try:
        data = json.loads(raw)
        return {
            "rollout_summary": str(data.get("rollout_summary", "")),
            "rollout_slug": str(data.get("rollout_slug") or ""),
            "raw_memory": str(data.get("raw_memory", "")),
        }
    except json.JSONDecodeError:
        return {"rollout_summary": "", "rollout_slug": "", "raw_memory": ""}


# ---------------------------------------------------------------------------
# Transcript builder
# ---------------------------------------------------------------------------


def _build_transcript(messages: list[dict[str, Any]]) -> str:
    """Convert conversation messages to a plain-text transcript.
    
    Mirrors serialize_filtered_rollout_response_items from Rust:
    - skips developer-role messages
    - truncates large tool outputs
    - caps at last TRANSCRIPT_WINDOW messages
    """
    parts: list[str] = []
    for msg in messages[-_TRANSCRIPT_WINDOW:]:
        role = msg.get("role", "").lower()
        # Skip developer-role messages (mirrors Rust sanitize_response_item_for_memories)
        if role == "developer":
            continue
        content = msg.get("content", "")
        if isinstance(content, str):
            text = content[:2000]
        elif isinstance(content, list):
            segments = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type", "")
                if btype == "text":
                    segments.append(block.get("text", "")[:500])
                elif btype == "tool_use":
                    inp = str(block.get("input", {}))[:200]
                    segments.append(f"[tool:{block.get('name')}({inp})]")
                elif btype == "tool_result":
                    res = block.get("content", "")
                    if isinstance(res, str):
                        segments.append(f"[result:{res[:300]}]")
                elif btype == "thinking":
                    t = block.get("thinking", "")[:150]
                    segments.append(f"[thinking:{t}]")
            text = " ".join(segments)
        else:
            text = str(content)[:500]
        parts.append(f"{role.upper()}: {text}")
    return "\n".join(parts)
