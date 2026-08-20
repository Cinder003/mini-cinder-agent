from __future__ import annotations

"""
Stage 1 (Perceive) support: Reasoner — multi-path reasoning engine.

Exposes three modes selected by task complexity:
  chain_of_thought(prompt)        → str   (structured step-by-step reasoning)
  self_consistency(prompt, n)     → str   (majority-vote over N samples)
  tree_of_thoughts(prompt, k, d)  → str   (BFS/DFS over a thought tree)

The planner or perceive stage selects the right mode; the caller receives a
reasoning conclusion that is then injected into the action context.
"""

import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class ReasoningMode(str, Enum):
    react = "react"                # baseline — no additional reasoning
    chain_of_thought = "cot"       # medium complexity
    self_consistency = "sc"        # high-stakes, ambiguous
    tree_of_thoughts = "tot"       # hard multi-step decisions


def select_reasoning_mode(complexity: str) -> ReasoningMode:
    """Map task complexity label to the appropriate reasoning mode."""
    mapping = {
        "simple": ReasoningMode.react,
        "medium": ReasoningMode.chain_of_thought,
        "complex": ReasoningMode.tree_of_thoughts,
        "ambiguous": ReasoningMode.self_consistency,
        "high_stakes": ReasoningMode.self_consistency,
    }
    return mapping.get(complexity, ReasoningMode.chain_of_thought)


# ---------------------------------------------------------------------------
# Thought node (for ToT)
# ---------------------------------------------------------------------------


@dataclass
class ThoughtNode:
    content: str
    score: float = 0.0
    depth: int = 0
    children: list[ThoughtNode] = field(default_factory=list)
    terminal: bool = False

    def is_promising(self, threshold: float = 0.4) -> bool:
        return self.score >= threshold


# ---------------------------------------------------------------------------
# Reasoner
# ---------------------------------------------------------------------------

_COT_PROMPT = """\
Solve the following step by step. Think carefully before giving a final answer.

Problem: {problem}

Think step by step:
1.
"""

_TOT_BRANCH_PROMPT = """\
You are exploring a tree of possible reasoning paths.

Problem: {problem}
Reasoning so far: {path}

Generate {k} distinct next reasoning steps (one per line, numbered):
"""

_TOT_EVAL_PROMPT = """\
Rate the following reasoning step on a scale of 0.0 to 1.0.
0.0 = completely wrong or irrelevant.
1.0 = clearly correct and highly promising.

Problem: {problem}
Reasoning step: {thought}

Return only a JSON object: {{"score": 0.0, "reason": "..."}}
"""

_SC_PROMPT = """\
{problem}

Think step by step and provide your final answer on the last line.
"""


class Reasoner:
    """
    Multi-path reasoning engine.

    Usage:
        reasoner = Reasoner(provider, model)
        conclusion = await reasoner.chain_of_thought("What approach to take?")
        conclusion = await reasoner.tree_of_thoughts("Architect this system", k=3, depth=2)
        conclusion = await reasoner.self_consistency("Should we use X or Y?", n=5)
    """

    def __init__(self, provider: Any, model: str) -> None:
        self._provider = provider
        self._model = model

    async def reason(self, problem: str, mode: ReasoningMode) -> str:
        """Dispatch to the appropriate reasoning algorithm."""
        if mode == ReasoningMode.react:
            return problem   # baseline — no augmentation
        if mode == ReasoningMode.chain_of_thought:
            return await self.chain_of_thought(problem)
        if mode == ReasoningMode.self_consistency:
            return await self.self_consistency(problem, n=5)
        if mode == ReasoningMode.tree_of_thoughts:
            return await self.tree_of_thoughts(problem, k=3, depth=2)
        return problem

    # ------------------------------------------------------------------
    # Chain-of-Thought
    # ------------------------------------------------------------------

    async def chain_of_thought(self, problem: str) -> str:
        """Force step-by-step reasoning before committing to an answer."""
        prompt = _COT_PROMPT.format(problem=problem)
        return await self._call_llm(prompt, max_tokens=1024)

    # ------------------------------------------------------------------
    # Self-Consistency (majority vote over N independent samples)
    # ------------------------------------------------------------------

    async def self_consistency(self, problem: str, n: int = 5) -> str:
        """Sample N independent reasoning paths; return the most common conclusion."""
        import asyncio

        prompt = _SC_PROMPT.format(problem=problem)

        async def _sample() -> str:
            return await self._call_llm(prompt, max_tokens=512, temperature=0.8)

        samples = await asyncio.gather(*[_sample() for _ in range(n)])

        # Extract last line of each sample as the "conclusion"
        conclusions = [s.strip().splitlines()[-1] if s.strip() else "" for s in samples]

        # Majority vote via most common conclusion (case-insensitive)
        normalised = [c.lower().strip() for c in conclusions]
        most_common = Counter(normalised).most_common(1)
        if most_common:
            best = most_common[0][0]
            # Return the first sample whose conclusion matches
            for orig, norm in zip(conclusions, normalised):
                if norm == best:
                    # Return full reasoning of the winning sample
                    idx = conclusions.index(orig)
                    return samples[idx]

        return samples[0] if samples else problem

    # ------------------------------------------------------------------
    # Tree of Thoughts (BFS over thought tree with LLM-as-judge scoring)
    # ------------------------------------------------------------------

    async def tree_of_thoughts(
        self,
        problem: str,
        k: int = 3,
        depth: int = 2,
        beam_width: int = 2,
    ) -> str:
        """
        BFS exploration of k branches per node, up to `depth` levels.
        Scores each node with an LLM evaluator.
        Returns the text of the best terminal node.
        """
        root = ThoughtNode(content=problem, depth=0)
        frontier: list[ThoughtNode] = [root]

        for _ in range(depth):
            next_frontier: list[ThoughtNode] = []
            for node in frontier:
                children = await self._expand_node(problem, node, k)
                for child in children:
                    child.score = await self._score_thought(problem, child.content)
                node.children.extend(children)
                next_frontier.extend(children)

            # Prune: keep top beam_width nodes
            next_frontier.sort(key=lambda n: n.score, reverse=True)
            frontier = next_frontier[:beam_width]
            if not frontier:
                break

        # Return the best leaf
        best = max(frontier, key=lambda n: n.score) if frontier else root
        return best.content

    async def _expand_node(self, problem: str, node: ThoughtNode, k: int) -> list[ThoughtNode]:
        path = node.content if node.depth == 0 else f"Original: {problem}\nCurrent: {node.content}"
        prompt = _TOT_BRANCH_PROMPT.format(problem=problem, path=path, k=k)
        raw = await self._call_llm(prompt, max_tokens=512)
        thoughts: list[ThoughtNode] = []
        for line in raw.splitlines():
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith("-")):
                # Strip leading "1. " or "- "
                text = line.lstrip("0123456789.-) ").strip()
                if text:
                    thoughts.append(ThoughtNode(content=text, depth=node.depth + 1))
        return thoughts[:k]

    async def _score_thought(self, problem: str, thought: str) -> float:
        prompt = _TOT_EVAL_PROMPT.format(problem=problem, thought=thought)
        try:
            raw = await self._call_llm(prompt, max_tokens=128)
            raw = raw.strip()
            if raw.startswith("```"):
                lines = raw.splitlines()
                raw = "\n".join(lines[1:-1]) if len(lines) > 2 else raw
            data = json.loads(raw)
            return float(data.get("score", 0.5))
        except Exception:
            return 0.5

    # ------------------------------------------------------------------
    # Internal LLM call
    # ------------------------------------------------------------------

    async def _call_llm(
        self,
        prompt: str,
        max_tokens: int = 1024,
        temperature: float | None = None,
    ) -> str:
        messages = [{"role": "user", "content": prompt}]
        kwargs: dict[str, Any] = {
            "model": self._model,
            "system": "You are a precise analytical reasoner.",
            "messages": messages,
            "tools": [],
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature

        async with self._provider.stream_messages(**kwargs) as stream:
            chunks: list[str] = []
            async for event in stream:
                etype = getattr(event, "type", None)
                if etype == "content_block_delta":
                    delta = event.delta  # type: ignore[attr-defined]
                    if getattr(delta, "type", None) == "text_delta":
                        chunks.append(delta.text)
            return "".join(chunks)
