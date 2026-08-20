from __future__ import annotations

"""
Stage 2.5: Hypothesis Engine — hypothesis-driven execution.

This implements the cognitive shift from reactive tool-call looping to
deliberate scientific reasoning:

    Observe → Hypothesize → Design minimal test → Run → Update → Repeat

Rather than letting the LLM grope toward a solution through trial and
error, the engine:
  1. Generates explicit hypotheses about the root cause / correct approach.
  2. Injects them into the conversation so the model designs targeted tests.
  3. Evaluates each hypothesis against arriving tool results using lightweight
     keyword matching.
  4. Reports confirmation/refutation immediately so the model can pivot.

Design principles:
  - One LLM call at the start (cheap — 512 tokens max).
  - All per-result evaluation is pure Python (no LLM, no I/O).
  - Gracefully disabled for simple tasks that don't benefit from hypotheses.
  - Never blocks execution; failures fall back silently.
"""

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)

_MAX_HYPOTHESES = 3          # cap to avoid context bloat
_CONFIRM_THRESHOLD = 0.70    # confidence above this → confirmed
_REFUTE_THRESHOLD = 0.25     # confidence below this → refuted
_KEYWORD_MATCH_MIN = 0.55    # fraction of signal keywords required to fire


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


class HypothesisStatus(str, Enum):
    pending = "pending"
    confirmed = "confirmed"
    refuted = "refuted"


@dataclass
class Hypothesis:
    statement: str
    confirms_if: str       # natural language signal that confirms this hypothesis
    refutes_if: str        # natural language signal that refutes this hypothesis
    confidence: float = 0.5
    status: HypothesisStatus = HypothesisStatus.pending
    evidence: list[str] = field(default_factory=list)  # snippets that moved confidence

    def summary(self) -> str:
        return (
            f"[{self.status.value.upper()}  conf={self.confidence:.2f}] "
            f"{self.statement}"
        )


# ---------------------------------------------------------------------------
# LLM prompt
# ---------------------------------------------------------------------------


_GENERATE_PROMPT = """\
You are a scientific reasoning assistant for an AI coding agent.

The agent received this task or problem statement:
{goal}

Your job: generate up to {max_hyp} testable hypotheses about the root cause
or the correct approach.  Only generate hypotheses when the task involves
investigation, debugging, or understanding an unknown system.  For simple
"do X" requests, return an empty list.

For each hypothesis specify:
- statement   : a clear, falsifiable claim
- confirms_if : the key words or phrases that would appear in tool output
                if this hypothesis is CORRECT
- refutes_if  : the key words or phrases that would appear if it is WRONG
- initial_confidence : your prior probability (0.0–1.0)

Return ONLY a JSON object in this exact format:
{{
  "hypotheses": [
    {{
      "statement": "...",
      "confirms_if": "...",
      "refutes_if": "...",
      "initial_confidence": 0.5
    }}
  ]
}}
"""


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class HypothesisEngine:
    """
    Generate and track hypotheses over the course of a turn.

    Usage
    -----
    engine = HypothesisEngine(provider, model)
    hypotheses = await engine.generate(goal)
    # ... inside tool result loop:
    status = engine.evaluate_against(hyp, tool_result_text)
    """

    def __init__(self, provider: Any, model: str) -> None:
        self._provider = provider
        self._model = model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def generate(self, goal: str) -> list[Hypothesis]:
        """
        Generate hypotheses from the task goal via one LLM call.

        Returns an empty list (no error) if the task is simple or if the
        LLM call fails.
        """
        prompt = _GENERATE_PROMPT.format(goal=goal[:1200], max_hyp=_MAX_HYPOTHESES)
        try:
            raw = await self._call_llm(prompt)
            data = self._parse_json(raw)
            rows = data.get("hypotheses", [])
            result: list[Hypothesis] = []
            for row in rows[:_MAX_HYPOTHESES]:
                stmt = str(row.get("statement", "")).strip()
                if not stmt:
                    continue
                result.append(Hypothesis(
                    statement=stmt,
                    confirms_if=str(row.get("confirms_if", "")).strip(),
                    refutes_if=str(row.get("refutes_if", "")).strip(),
                    confidence=float(row.get("initial_confidence", 0.5)),
                ))
            return result
        except Exception as exc:
            logger.debug("Hypothesis generation skipped: %s", exc)
            return []

    def evaluate_against(self, hyp: Hypothesis, evidence: str) -> HypothesisStatus:
        """
        Update a hypothesis's confidence given new tool-result evidence.

        Uses keyword matching on the confirms_if / refutes_if signals.
        Updates hyp.confidence and hyp.status in place; returns the new status.
        """
        if hyp.status != HypothesisStatus.pending:
            return hyp.status

        ev = evidence[:3000].lower()

        confirm_score = self._keyword_score(hyp.confirms_if, ev)
        refute_score = self._keyword_score(hyp.refutes_if, ev)

        delta = 0.0
        if confirm_score >= _KEYWORD_MATCH_MIN:
            delta += confirm_score * 0.35
            hyp.evidence.append(f"confirms: {evidence[:120]}")
        if refute_score >= _KEYWORD_MATCH_MIN:
            delta -= refute_score * 0.40
            hyp.evidence.append(f"refutes: {evidence[:120]}")

        if delta != 0.0:
            hyp.confidence = round(max(0.0, min(1.0, hyp.confidence + delta)), 3)

        if hyp.confidence >= _CONFIRM_THRESHOLD:
            hyp.status = HypothesisStatus.confirmed
        elif hyp.confidence <= _REFUTE_THRESHOLD:
            hyp.status = HypothesisStatus.refuted

        return hyp.status

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _keyword_score(signal: str, evidence: str) -> float:
        """Fraction of meaningful signal words found in evidence."""
        words = [w for w in signal.lower().split() if len(w) > 3]
        if not words:
            return 0.0
        hits = sum(1 for w in words if w in evidence)
        return hits / len(words)

    async def _call_llm(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        async with self._provider.stream_messages(
            model=self._model,
            system="You are a precise reasoning engine. Return only valid JSON.",
            messages=messages,
            tools=[],
            max_tokens=512,
        ) as stream:
            chunks: list[str] = []
            async for event in stream:
                if getattr(event, "type", None) == "content_block_delta":
                    delta = event.delta  # type: ignore[attr-defined]
                    if getattr(delta, "type", None) == "text_delta":
                        chunks.append(delta.text)
        return "".join(chunks)

    def _parse_json(self, raw: str) -> dict[str, Any]:
        text = raw.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            text = "\n".join(lines[1:-1]) if len(lines) > 2 else text
        return json.loads(text)
