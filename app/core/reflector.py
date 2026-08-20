from __future__ import annotations

"""
Stage 4: Reflector — Reflexion-based self-evaluation and critique engine.

Two core methods:
  evaluate(outputs, success_criteria) → (score: float, failures: list[str])
  critique(failures)                  → str  (verbal self-critique)

The critique is injected into the next attempt's context.  Critiques accumulate
in a buffer (max 5) and are stored in Stage 5 (Learn) for cross-session learning.
"""

import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

_MAX_CRITIQUE_BUFFER = 5

_EVALUATION_PROMPT = """\
You are a strict quality evaluator for an AI agent's output.

Goal: {goal}
Success criteria:
{criteria}

Agent's output / actions taken:
{outputs}

Evaluate whether the success criteria were fully met.
Return a JSON object:
{{
  "score": 0.0,
  "passed": [],
  "failed": [],
  "summary": "one-sentence verdict"
}}
- score: 0.0 (complete failure) to 1.0 (all criteria met)
- passed: list of criteria that were satisfied
- failed: list of criteria that were NOT satisfied (empty if all passed)
Return ONLY the JSON object.
"""

_CRITIQUE_PROMPT = """\
You are a self-improvement critic for an AI agent.

The agent attempted a task and the following issues were identified:
{failures}

Prior critiques in this session:
{prior_critiques}

Generate a concise verbal self-critique that:
1. Explains the root cause of each failure
2. Proposes a specific corrective strategy
3. Notes what NOT to repeat

Return plain prose (2-4 sentences), no JSON.
"""


@dataclass
class EvaluationResult:
    score: float
    passed: list[str]
    failed: list[str]
    summary: str

    @property
    def succeeded(self) -> bool:
        return self.score >= 0.85 and not self.failed


class Reflector:
    """
    Self-evaluation and Reflexion critique engine.

    Usage:
        reflector = Reflector(provider, model)
        result = await reflector.evaluate(outputs, success_criteria, goal)
        if not result.succeeded:
            critique = await reflector.critique(result.failed)
            # inject critique into next attempt
    """

    def __init__(self, provider: Any, model: str) -> None:
        self._provider = provider
        self._model = model
        self.critique_buffer: list[str] = []

    async def evaluate(
        self,
        outputs: list[str],
        success_criteria: list[str],
        goal: str = "",
    ) -> EvaluationResult:
        """Score the agent's outputs against the goal's success criteria."""
        if not success_criteria:
            # No criteria defined — accept if there were any outputs
            score = 1.0 if outputs else 0.5
            return EvaluationResult(score=score, passed=[], failed=[], summary="No criteria defined.")

        outputs_text = "\n".join(f"- {o}" for o in outputs) if outputs else "(no output)"
        criteria_text = "\n".join(f"- {c}" for c in success_criteria)
        prompt = _EVALUATION_PROMPT.format(
            goal=goal or "complete the assigned task",
            criteria=criteria_text,
            outputs=outputs_text,
        )

        try:
            raw = await self._call_llm(prompt)
            import json
            data = self._parse_json(raw)
            return EvaluationResult(
                score=float(data.get("score", 0.5)),
                passed=list(data.get("passed", [])),
                failed=list(data.get("failed", [])),
                summary=str(data.get("summary", "")),
            )
        except Exception as exc:
            logger.warning("Reflector evaluation failed (%s), using heuristic", exc)
            return self._heuristic_eval(outputs, success_criteria)

    async def critique(self, failures: list[str]) -> str:
        """Generate a verbal self-critique explaining failures and corrective strategy."""
        if not failures:
            return ""

        failures_text = "\n".join(f"- {f}" for f in failures)
        prior_text = (
            "\n".join(f"[{i+1}] {c}" for i, c in enumerate(self.critique_buffer))
            if self.critique_buffer
            else "(none)"
        )
        prompt = _CRITIQUE_PROMPT.format(failures=failures_text, prior_critiques=prior_text)

        try:
            critique_text = await self._call_llm(prompt)
            critique_text = critique_text.strip()
        except Exception as exc:
            logger.warning("Critique generation failed (%s)", exc)
            critique_text = f"Failed because: {'; '.join(failures)}. Try a different approach."

        self._add_to_buffer(critique_text)
        return critique_text

    def record_failure(self, tool: str, reason: str) -> str:
        """Convenience: immediately critique a single tool failure."""
        failure_msg = f"Tool '{tool}' failed: {reason}"
        self._add_to_buffer(failure_msg)
        return failure_msg

    def latest_critique(self) -> str | None:
        return self.critique_buffer[-1] if self.critique_buffer else None

    def all_critiques(self) -> list[str]:
        return list(self.critique_buffer)

    def _add_to_buffer(self, critique: str) -> None:
        self.critique_buffer.append(critique)
        if len(self.critique_buffer) > _MAX_CRITIQUE_BUFFER:
            self.critique_buffer.pop(0)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _call_llm(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        async with self._provider.stream_messages(
            model=self._model,
            system="You are a precise evaluator. Follow instructions exactly.",
            messages=messages,
            tools=[],
            max_tokens=1024,
        ) as stream:
            chunks: list[str] = []
            async for event in stream:
                etype = getattr(event, "type", None)
                if etype == "content_block_delta":
                    delta = event.delta  # type: ignore[attr-defined]
                    if getattr(delta, "type", None) == "text_delta":
                        chunks.append(delta.text)
            return "".join(chunks)

    def _parse_json(self, raw: str) -> dict[str, Any]:
        import json
        text = raw.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            text = "\n".join(lines[1:-1]) if len(lines) > 2 else text
        return json.loads(text)

    def _heuristic_eval(self, outputs: list[str], criteria: list[str]) -> EvaluationResult:
        """Fallback: keyword match between outputs and criteria."""
        outputs_combined = " ".join(outputs).lower()
        passed, failed = [], []
        for c in criteria:
            keywords = [w for w in c.lower().split() if len(w) > 4]
            if any(kw in outputs_combined for kw in keywords):
                passed.append(c)
            else:
                failed.append(c)
        score = len(passed) / len(criteria) if criteria else 1.0
        return EvaluationResult(
            score=round(score, 2),
            passed=passed,
            failed=failed,
            summary=f"Heuristic: {len(passed)}/{len(criteria)} criteria matched.",
        )
