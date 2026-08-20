from __future__ import annotations

"""
Value-of-Information (VoI) Gate — Batch 3 Gap #2.

Answers the question every cognitive agent must ask before each action:
"Is gathering more information worth the cost, or do I know enough to act?"

Two failure modes this prevents:
  - Analysis paralysis: endless tool calls when confidence is already high
  - Premature action: concluding before key questions are answered

The gate scores four signals from the agent's current cognitive state and
produces a sufficiency score in [0, 1]. When the score exceeds the threshold
AND a minimum number of iterations have passed, it recommends concluding.

Signals
-------
1. Hypothesis resolution  — what fraction of formed hypotheses are settled?
   (confirmed or refuted — either is resolved; pending is not)
2. Belief confidence      — mean Bayesian confidence across the WorldModel
3. Knowledge gap penalty  — explicitly recorded gaps lower sufficiency
4. Iteration returns      — diminishing marginal returns as iteration grows

Design
------
- Pure Python, no I/O, no LLM calls — called once per loop iteration.
- Gracefully handles missing hypotheses (simple tasks with no hypotheses
  get a flat 0.5 hypothesis_resolution score).
- Threshold is deliberately conservative (0.78) to avoid false positives.
  It fires only when multiple signals converge, not on a single high score.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .bdi.beliefs import WorldModel
    from .metacognition import MetaCognitiveState


# ---------------------------------------------------------------------------
# Tuning constants
# ---------------------------------------------------------------------------

# Sufficiency threshold: above this, VoI of next action < its token cost.
_SUFFICIENCY_THRESHOLD: float = 0.78

# Gate never fires before this many completed iterations.
_MIN_ITERATIONS: int = 2

# Maximum iterations before the gate becomes more aggressive (prevents infinite loops).
_ESCALATION_ITERATIONS: int = 8

# Signal weights (must sum to 1.0)
_W_HYPOTHESIS: float = 0.35
_W_BELIEF: float = 0.30
_W_GAPS: float = 0.20
_W_ITERATION: float = 0.15


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class VoIAssessment:
    sufficiency: float        # composite score in [0, 1]
    should_conclude: bool     # True when gate recommends concluding
    signals: dict[str, float] # per-signal breakdown for observability
    reason: str               # human-readable justification


# ---------------------------------------------------------------------------
# Core function
# ---------------------------------------------------------------------------


def assess_sufficiency(
    meta: Any,
    hypotheses: list[Any],
    beliefs: Any,
    iteration: int,
    threshold: float = _SUFFICIENCY_THRESHOLD,
    min_iter: int = _MIN_ITERATIONS,
) -> VoIAssessment:
    """
    Compute the agent's information sufficiency for the current turn.

    Parameters
    ----------
    meta:
        MetaCognitiveState — confidence and knowledge_gaps used.
    hypotheses:
        Active list of Hypothesis objects (may be empty for simple tasks).
    beliefs:
        WorldModel — mean_confidence() is read.
    iteration:
        Current loop iteration count (1-based).
    threshold:
        Sufficiency level at which the gate fires (default 0.78).
    min_iter:
        Minimum iterations before the gate is allowed to fire (default 2).

    Returns
    -------
    VoIAssessment with sufficiency, should_conclude flag, signal breakdown,
    and a human-readable reason string.
    """
    signals: dict[str, float] = {}

    # ── Signal 1: Hypothesis resolution ────────────────────────────────────
    if hypotheses:
        try:
            from .hypothesis import HypothesisStatus
            resolved = sum(
                1 for h in hypotheses
                if h.status != HypothesisStatus.pending
            )
            hyp_score = resolved / len(hypotheses)
        except Exception:
            hyp_score = 0.5
    else:
        # No hypotheses means this is a simple task — assume moderate resolution.
        hyp_score = 0.5
    signals["hypothesis_resolution"] = round(hyp_score, 3)

    # ── Signal 2: Bayesian belief confidence ────────────────────────────────
    try:
        belief_score = beliefs.mean_confidence()
    except Exception:
        belief_score = getattr(meta, "confidence", 0.5)
    signals["belief_confidence"] = round(belief_score, 3)

    # ── Signal 3: Knowledge gap penalty ────────────────────────────────────
    gap_count = len(getattr(meta, "knowledge_gaps", []))
    # Each explicit gap reduces sufficiency by 0.2, floored at 0.
    gap_score = max(0.0, 1.0 - gap_count * 0.2)
    signals["gap_penalty"] = round(gap_score, 3)

    # ── Signal 4: Iteration diminishing returns ─────────────────────────────
    # The marginal value of each additional iteration decays exponentially.
    # After 5 iterations: ~0.67; after 8: ~0.83; approaches 1.0 asymptotically.
    effective_iter = max(0, iteration - 1)
    iter_score = 1.0 - 0.85 ** effective_iter
    # Escalation boost: after _ESCALATION_ITERATIONS, gate becomes more aggressive.
    if iteration >= _ESCALATION_ITERATIONS:
        iter_score = min(1.0, iter_score * 1.25)
    signals["iteration_returns"] = round(iter_score, 3)

    # ── Weighted composite ──────────────────────────────────────────────────
    sufficiency = (
        _W_HYPOTHESIS * hyp_score
        + _W_BELIEF * belief_score
        + _W_GAPS * gap_score
        + _W_ITERATION * iter_score
    )
    sufficiency = round(min(1.0, sufficiency), 3)

    # ── Decision ────────────────────────────────────────────────────────────
    should_conclude = sufficiency >= threshold and iteration >= min_iter

    # ── Human-readable justification ────────────────────────────────────────
    reason_parts: list[str] = []
    if hyp_score >= 0.75:
        n_resolved = int(hyp_score * len(hypotheses)) if hypotheses else 0
        reason_parts.append(
            f"{n_resolved}/{len(hypotheses)} hypotheses resolved"
            if hypotheses else "no hypotheses (simple task)"
        )
    if belief_score >= 0.72:
        reason_parts.append(f"belief confidence {belief_score:.2f}")
    if gap_count == 0:
        reason_parts.append("no knowledge gaps")
    if iteration >= _ESCALATION_ITERATIONS:
        reason_parts.append(f"iteration {iteration} — diminishing returns")
    reason = "; ".join(reason_parts) if reason_parts else "sufficiency threshold reached"

    return VoIAssessment(
        sufficiency=sufficiency,
        should_conclude=should_conclude,
        signals=signals,
        reason=reason,
    )
