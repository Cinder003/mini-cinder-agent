from __future__ import annotations

"""
BDI Beliefs — WorldModel: "What I know about the world."

Stores and updates the agent's structured model of:
- codebase state (files known, recent edits)
- tool availability
- past failed approaches (within a turn)
- user-provided facts
- own capability limits / detected gaps
"""

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class BeliefState:
    """A single named belief with an optional confidence."""
    key: str
    value: Any
    confidence: float = 1.0
    source: str = "observation"  # observation | user | inference

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "value": self.value,
            "confidence": self.confidence,
            "source": self.source,
        }


class WorldModel:
    """
    The agent's complete belief state about the current world.

    Backed by a dict of BeliefState objects, keyed by belief name.
    Updated via update_from_observation() after each tool result.
    """

    def __init__(self) -> None:
        self._beliefs: dict[str, BeliefState] = {}
        self.known_files: list[str] = []
        self.available_tools: list[str] = []
        self.failed_tools: list[str] = []
        self.user_facts: list[str] = []
        self.codebase_notes: list[str] = []
        self.capability_limits: list[str] = []

    # ------------------------------------------------------------------
    # Core belief operations
    # ------------------------------------------------------------------

    def set(self, key: str, value: Any, confidence: float = 1.0, source: str = "observation") -> None:
        self._beliefs[key] = BeliefState(key=key, value=value, confidence=confidence, source=source)

    def get(self, key: str, default: Any = None) -> Any:
        belief = self._beliefs.get(key)
        return belief.value if belief else default

    def has(self, key: str) -> bool:
        return key in self._beliefs

    def remove(self, key: str) -> None:
        self._beliefs.pop(key, None)

    def bayesian_update(
        self,
        key: str,
        value: Any,
        likelihood: float = 0.8,
        source: str = "observation",
    ) -> None:
        """
        Update a belief's confidence using the log-odds form of Bayes' rule.

        P(H|E) is computed from:
          - prior P(H) = existing confidence
          - likelihood ratio:  P(E|H) / P(E|¬H)
            = likelihood / (1 − likelihood)   when evidence confirms the belief
            = (1 − likelihood) / likelihood   when evidence contradicts it

        Confirming evidence (same value) raises confidence toward 1.
        Contradicting evidence lowers confidence; if it falls below 0.3 the
        stored value flips to the new value with the complementary confidence.
        """
        existing = self._beliefs.get(key)
        if existing is None:
            self.set(key, value, confidence=max(0.01, min(0.99, likelihood)), source=source)
            return

        prior = max(0.01, min(0.99, existing.confidence))

        if value == existing.value:
            # Confirming evidence
            lr = likelihood / (1.0 - likelihood)
        else:
            # Contradicting evidence
            lr = (1.0 - likelihood) / likelihood

        log_odds_post = math.log(prior / (1.0 - prior)) + math.log(max(1e-6, lr))
        posterior = round(1.0 / (1.0 + math.exp(-log_odds_post)), 3)

        if value != existing.value and posterior < 0.30:
            # Belief has flipped — adopt the new value
            existing.value = value
            existing.confidence = round(1.0 - posterior, 3)
            existing.source = source
        else:
            existing.confidence = posterior

    # ------------------------------------------------------------------
    # Structured updates from tool results
    # ------------------------------------------------------------------

    def update_from_tool_result(self, tool_name: str, result: str, success: bool = True) -> None:
        """Update beliefs from a tool result using Bayesian confidence updates."""
        # Track per-tool reliability as a belief
        self.bayesian_update(
            f"tool_reliable:{tool_name}",
            value=True,
            likelihood=0.85 if success else 0.20,
            source="observation",
        )

        if not success:
            if tool_name not in self.failed_tools:
                self.failed_tools.append(tool_name)
            return

        # Remove from failed list on success
        if tool_name in self.failed_tools:
            self.failed_tools.remove(tool_name)

        # Extract file paths mentioned in shell / apply_patch results
        if tool_name in ("shell", "apply_patch"):
            self._extract_file_references(result)

    def update_from_user_message(self, message: str) -> None:
        """Extract facts stated directly by the user."""
        self.user_facts.append(message[:500])

    def note_file(self, path: str) -> None:
        if path and path not in self.known_files:
            self.known_files.append(path)

    def note_tool_available(self, tool_name: str) -> None:
        if tool_name not in self.available_tools:
            self.available_tools.append(tool_name)

    def note_capability_limit(self, description: str) -> None:
        if description not in self.capability_limits:
            self.capability_limits.append(description)

    def note_codebase(self, observation: str) -> None:
        self.codebase_notes.append(observation[:300])

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "beliefs": {k: v.to_dict() for k, v in self._beliefs.items()},
            "known_files": self.known_files[-20:],  # cap for readability
            "available_tools": self.available_tools,
            "failed_tools": self.failed_tools,
            "user_facts": self.user_facts[-5:],
            "codebase_notes": self.codebase_notes[-10:],
            "capability_limits": self.capability_limits,
        }

    def mean_confidence(self) -> float:
        """Return the mean confidence across all named beliefs (0–1)."""
        confs = [b.confidence for b in self._beliefs.values()]
        return round(sum(confs) / len(confs), 3) if confs else 0.5

    def get_tool_reliability_scores(self) -> dict[str, float]:
        """Return per-tool reliability scores derived from Bayesian tracking.

        Used by the adaptive tool selector to deprioritise tools that have been
        consistently unreliable this turn.
        """
        prefix = "tool_reliable:"
        return {
            k[len(prefix):]: v.confidence
            for k, v in self._beliefs.items()
            if k.startswith(prefix)
        }

    def context_summary(self) -> str:
        """Compact text summary suitable for injection into LLM context."""
        parts: list[str] = []
        if self.known_files:
            parts.append(f"Known files: {', '.join(self.known_files[-10:])}")
        if self.codebase_notes:
            parts.append("Codebase observations: " + "; ".join(self.codebase_notes[-5:]))
        if self.failed_tools:
            parts.append(f"Tools that failed: {', '.join(self.failed_tools)}")
        if self.user_facts:
            parts.append("User stated: " + "; ".join(self.user_facts[-3:]))
        if self.capability_limits:
            parts.append("Known limits: " + "; ".join(self.capability_limits))
        # Surface low-confidence beliefs so the model knows what it's uncertain about
        low_conf = [
            f"{b.key}={b.confidence:.2f}"
            for b in self._beliefs.values()
            if b.confidence < 0.45 and not b.key.startswith("tool_reliable:")
        ]
        if low_conf:
            parts.append(f"Uncertain beliefs: {', '.join(low_conf[:5])}")
        return "\n".join(parts) if parts else "No structured beliefs yet."

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _extract_file_references(self, text: str) -> None:
        import re
        # Match common file extensions in output
        matches = re.findall(r'[\w./\-]+\.(?:py|ts|js|json|yaml|yml|md|txt|toml|env)\b', text)
        for m in matches:
            self.note_file(m)
