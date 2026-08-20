from __future__ import annotations

"""
Multi-agent control: spawn sub-agents, registry, mailbox.

Mirrors cinder-rs/core/src/agent/control.rs, registry.rs, mailbox.rs, role.rs.

The orchestrator agent can spawn sub-agents, each running as a separate
asyncio task with its own thread context.  The parent can:
  - spawn(role, instructions) → sub-agent thread_id
  - send_message(thread_id, text) → inject a message into a running sub-agent
  - wait(thread_id) → await sub-agent completion and get its result
  - list() → see all active sub-agents

Each sub-agent has a role (e.g. "researcher", "coder", "reviewer") and a
mailbox for inter-agent messages.
"""

import asyncio
import itertools
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)
MAX_SUBAGENT_DEPTH = 8

# ---------------------------------------------------------------------------
# Fork modes  (Codex port: agent/control.rs SpawnAgentForkMode)
# ---------------------------------------------------------------------------


class SpawnForkMode(str, Enum):
    """Controls what conversation history a spawned sub-agent inherits.

    FULL_HISTORY  — sub-agent receives the parent's entire conversation as
                    context prepended to its instructions.
    LAST_N_TURNS  — sub-agent receives only the most recent N assistant+user
                    message pairs, keeping its context window small.
    NONE          — sub-agent starts with a clean slate (current default).
    """
    FULL_HISTORY = "full_history"
    LAST_N_TURNS = "last_n_turns"
    NONE = "none"
MIN_WAIT_TIMEOUT_MS = 10_000
DEFAULT_WAIT_TIMEOUT_MS = 30_000
MAX_WAIT_TIMEOUT_MS = 3_600_000


class AgentRole(str, Enum):
    ORCHESTRATOR = "orchestrator"
    RESEARCHER = "researcher"
    CODER = "coder"
    REVIEWER = "reviewer"
    TESTER = "tester"
    CUSTOM = "custom"


class AgentStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    CLOSED = "closed"


@dataclass
class MailboxMessage:
    """A sequenced inter-agent message.

    Codex port: agent/mailbox.rs — monotonic seq prevents reordering when
    multiple senders race to deliver messages to the same sub-agent.
    """
    seq: int
    text: str
    sender_thread_id: str


@dataclass
class SubAgent:
    thread_id: str
    role: AgentRole
    role_name: str
    parent_thread_id: str
    status: AgentStatus = AgentStatus.PENDING
    result: str | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    completed_at: float | None = None
    closed_at: float | None = None
    current_turn_id: str | None = None
    mailbox: asyncio.Queue = field(default_factory=asyncio.Queue)
    task: asyncio.Task | None = None
    # Codex port: agent/mailbox.rs monotonic seq counter per agent mailbox
    _mailbox_seq: itertools.count = field(default_factory=itertools.count)


class AgentRegistry:
    """Process-level registry of all active sub-agents."""

    def __init__(self) -> None:
        self._agents: dict[str, SubAgent] = {}  # thread_id → SubAgent

    def register(self, agent: SubAgent) -> None:
        self._agents[agent.thread_id] = agent

    def get(self, thread_id: str) -> SubAgent | None:
        return self._agents.get(thread_id)

    def list_for_parent(self, parent_thread_id: str) -> list[SubAgent]:
        return [a for a in self._agents.values() if a.parent_thread_id == parent_thread_id]

    def remove(self, thread_id: str) -> None:
        self._agents.pop(thread_id, None)

    def all_active(self) -> list[SubAgent]:
        return [
            a for a in self._agents.values()
            if a.status in (AgentStatus.PENDING, AgentStatus.RUNNING)
        ]

    def close(self, thread_id: str) -> bool:
        agent = self._agents.get(thread_id)
        if agent is None:
            return False
        agent.status = AgentStatus.CLOSED
        agent.closed_at = time.time()
        return True


# Process-level singleton
_registry = AgentRegistry()


class AgentControl:
    """
    API for the orchestrator agent to manage sub-agents.

    Each Cinder session has one AgentControl instance, bound to its thread_id.
    """

    def __init__(self, parent_thread_id: str) -> None:
        self.parent_thread_id = parent_thread_id

    async def spawn(
        self,
        role: str,
        instructions: str,
        *,
        model: str | None = None,
        cwd: str | None = None,
        approval_policy: str = "auto_approve",
        subagent_depth: int = 0,
        fork_mode: SpawnForkMode = SpawnForkMode.NONE,
        fork_n_turns: int = 5,
    ) -> str:
        """
        Spawn a sub-agent.  Returns the sub-agent's thread_id.

        The sub-agent runs as an independent asyncio task with its own
        thread record and conversation history.
        """
        from ..service.thread_manager import thread_manager
        from ..service.turn_runner import turn_runner
        from ..config import get_settings
        from ..state.thread_store import thread_store

        if not instructions or not instructions.strip():
            raise RuntimeError("sub-agent task instructions cannot be empty")

        # Guard against unbounded recursive delegation chains.
        depth = 0
        cursor = self.parent_thread_id
        seen: set[str] = set()
        while cursor:
            if cursor in seen:
                break
            seen.add(cursor)
            parent = await thread_store.get(cursor)
            depth += 1
            if depth >= MAX_SUBAGENT_DEPTH:
                raise RuntimeError(
                    f"sub-agent depth limit reached ({MAX_SUBAGENT_DEPTH})"
                )
            cursor = parent.parent_thread_id or ""

        settings = get_settings()
        use_model = model or settings.cinder_model
        use_cwd = cwd or settings.cinder_default_cwd

        # Codex port: SpawnAgentForkMode — optionally prepend parent history.
        context_prefix = await self._build_fork_context(fork_mode, fork_n_turns)
        full_instructions = context_prefix + instructions if context_prefix else instructions

        # Create a new thread for the sub-agent
        thread = await thread_manager.create_thread(
            parent_thread_id=self.parent_thread_id,
            model=use_model,
            cwd=use_cwd,
            approval_policy=approval_policy,
            base_instructions=f"You are a {role} sub-agent.\n\n{full_instructions}",
            developer_instructions=f"Parent thread: {self.parent_thread_id}",
        )

        # Determine role enum
        try:
            agent_role = AgentRole(role.lower())
        except ValueError:
            agent_role = AgentRole.CUSTOM

        agent = SubAgent(
            thread_id=thread.id,
            role=agent_role,
            role_name=role,
            parent_thread_id=self.parent_thread_id,
            status=AgentStatus.PENDING,
        )
        _registry.register(agent)

        # Start the sub-agent turn
        task = asyncio.create_task(
            self._run_subagent(agent, full_instructions, use_model, use_cwd, approval_policy, subagent_depth),
            name=f"subagent-{thread.id[:8]}",
        )
        agent.task = task
        agent.status = AgentStatus.RUNNING
        agent.started_at = time.time()

        logger.info(
            "Sub-agent spawned: thread=%s role=%s parent=%s",
            thread.id, role, self.parent_thread_id,
        )
        return thread.id

    async def send_message(self, sub_agent_thread_id: str, message: str) -> bool:
        """
        Send a sequenced message to a running sub-agent turn.
        Returns True if the agent was found.

        Codex port: agent/mailbox.rs — messages are tagged with a monotonic
        sequence number so ordering is preserved across concurrent senders.
        """
        from ..service.turn_runner import turn_runner
        from ..storage.memory import store as sse_store

        agent = _registry.get(sub_agent_thread_id)
        if agent is None:
            return False
        active_turn_id = sse_store.get_active_turn(sub_agent_thread_id)
        if not active_turn_id:
            return False
        seq = next(agent._mailbox_seq)
        tagged = f"[Inter-agent message #{seq}]: {message}"
        await turn_runner.steer(
            thread_id=sub_agent_thread_id,
            turn_id=active_turn_id,
            input_items=[{"type": "text", "text": tagged}],
            expected_turn_id=active_turn_id,
        )
        return True

    async def send_message_checked(self, sub_agent_thread_id: str, message: str) -> None:
        if not message or not message.strip():
            raise RuntimeError("message cannot be empty")
        agent = _registry.get(sub_agent_thread_id)
        if agent is None:
            raise RuntimeError(f"sub-agent not found: {sub_agent_thread_id}")
        if agent.parent_thread_id != self.parent_thread_id:
            raise RuntimeError(f"sub-agent is not owned by thread {self.parent_thread_id}")
        if agent.status not in (AgentStatus.PENDING, AgentStatus.RUNNING):
            raise RuntimeError(f"sub-agent is not active: {sub_agent_thread_id} ({agent.status.value})")
        from ..service.turn_runner import turn_runner
        from ..storage.memory import store as sse_store
        active_turn_id = sse_store.get_active_turn(sub_agent_thread_id)
        if not active_turn_id:
            raise RuntimeError(f"sub-agent has no active turn: {sub_agent_thread_id}")
        seq = next(agent._mailbox_seq)
        tagged = f"[Inter-agent message #{seq}]: {message}"
        await turn_runner.steer(
            thread_id=sub_agent_thread_id,
            turn_id=active_turn_id,
            input_items=[{"type": "text", "text": tagged}],
            expected_turn_id=active_turn_id,
        )

    async def wait(self, sub_agent_thread_id: str, timeout: float = 300.0) -> str | None:
        """
        Wait for a sub-agent to complete.  Returns its result text or None on timeout.
        """
        agent = _registry.get(sub_agent_thread_id)
        if agent is None:
            return None
        if agent.task is None:
            return agent.result

        try:
            await asyncio.wait_for(asyncio.shield(agent.task), timeout=timeout)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            pass

        return agent.result

    async def wait_checked(self, sub_agent_thread_id: str, timeout: float = 300.0) -> str | None:
        agent = _registry.get(sub_agent_thread_id)
        if agent is None:
            raise RuntimeError(f"sub-agent not found: {sub_agent_thread_id}")
        if agent.parent_thread_id != self.parent_thread_id:
            raise RuntimeError(f"sub-agent is not owned by thread {self.parent_thread_id}")
        timeout_ms = int(timeout * 1000)
        if timeout_ms < MIN_WAIT_TIMEOUT_MS:
            raise RuntimeError(
                f"wait timeout must be at least {MIN_WAIT_TIMEOUT_MS} ms"
            )
        if timeout_ms > MAX_WAIT_TIMEOUT_MS:
            raise RuntimeError(
                f"wait timeout must be <= {MAX_WAIT_TIMEOUT_MS} ms"
            )
        if agent.status == AgentStatus.FAILED:
            raise RuntimeError(f"sub-agent failed: {agent.error or 'unknown error'}")
        if agent.status == AgentStatus.INTERRUPTED:
            raise RuntimeError("sub-agent was interrupted")
        if agent.status == AgentStatus.CLOSED:
            raise RuntimeError("sub-agent is closed")
        if agent.task is None:
            return agent.result
        try:
            await asyncio.wait_for(asyncio.shield(agent.task), timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise TimeoutError(f"timed out waiting for sub-agent {sub_agent_thread_id}") from exc
        except asyncio.CancelledError:
            raise
        if agent.status == AgentStatus.FAILED:
            raise RuntimeError(f"sub-agent failed: {agent.error or 'unknown error'}")
        if agent.status == AgentStatus.INTERRUPTED:
            raise RuntimeError("sub-agent was interrupted")
        if agent.status == AgentStatus.CLOSED:
            raise RuntimeError("sub-agent is closed")
        return agent.result

    def list_sub_agents(self) -> list[dict[str, Any]]:
        """Return info about all sub-agents for this parent."""
        agents = _registry.list_for_parent(self.parent_thread_id)
        return [
            {
                "thread_id": a.thread_id,
                "current_turn_id": a.current_turn_id,
                "role": a.role_name,
                "status": a.status.value,
                "result_preview": (a.result or "")[:200] if a.result else None,
                "error": a.error,
                "created_at": a.created_at,
                "started_at": a.started_at,
                "completed_at": a.completed_at,
                "closed_at": a.closed_at,
            }
            for a in agents
        ]

    async def interrupt_sub_agent(self, sub_agent_thread_id: str) -> bool:
        agent = _registry.get(sub_agent_thread_id)
        if agent is None:
            return False
        if agent.task and not agent.task.done():
            agent.task.cancel()
            agent.status = AgentStatus.INTERRUPTED
            agent.completed_at = time.time()
        return True

    async def interrupt_sub_agent_checked(self, sub_agent_thread_id: str) -> None:
        agent = _registry.get(sub_agent_thread_id)
        if agent is None:
            raise RuntimeError(f"sub-agent not found: {sub_agent_thread_id}")
        if agent.parent_thread_id != self.parent_thread_id:
            raise RuntimeError(f"sub-agent is not owned by thread {self.parent_thread_id}")
        from ..service.turn_runner import turn_runner
        if agent.current_turn_id:
            try:
                await turn_runner.interrupt(agent.current_turn_id)
            except Exception:
                pass
        if agent.task and not agent.task.done():
            agent.task.cancel()
            agent.status = AgentStatus.INTERRUPTED
            agent.completed_at = time.time()

    async def close_sub_agent_checked(self, sub_agent_thread_id: str) -> None:
        agent = _registry.get(sub_agent_thread_id)
        if agent is None:
            raise RuntimeError(f"sub-agent not found: {sub_agent_thread_id}")
        if agent.parent_thread_id != self.parent_thread_id:
            raise RuntimeError(f"sub-agent is not owned by thread {self.parent_thread_id}")
        if agent.status == AgentStatus.CLOSED:
            raise RuntimeError(f"sub-agent already closed: {sub_agent_thread_id}")
        from ..service.turn_runner import turn_runner
        if agent.current_turn_id:
            try:
                await turn_runner.interrupt(agent.current_turn_id)
            except Exception:
                pass
        if agent.task and not agent.task.done():
            agent.task.cancel()
            agent.status = AgentStatus.INTERRUPTED
            agent.completed_at = time.time()
        _registry.close(sub_agent_thread_id)

    async def resume_sub_agent_checked(self, sub_agent_thread_id: str) -> AgentStatus:
        """
        Resume/reopen a known sub-agent.

        Parity intent with Rust resume_agent:
        - active agent: no-op success
        - unknown id: explicit failure
        - terminal agent: restart a live turn wrapper for follow-up messaging
        """
        agent = _registry.get(sub_agent_thread_id)
        if agent is None:
            raise RuntimeError(f"agent with id {sub_agent_thread_id} not found")
        if agent.parent_thread_id != self.parent_thread_id:
            raise RuntimeError(f"sub-agent is not owned by thread {self.parent_thread_id}")
        if agent.status in (AgentStatus.PENDING, AgentStatus.RUNNING):
            return agent.status
        if agent.task and not agent.task.done():
            raise RuntimeError("sub-agent shutdown still in progress; try resume again")

        # Ensure thread still exists before reopening runtime wrapper.
        from ..state.thread_store import thread_store
        from ..config import get_settings
        thread = await thread_store.get(sub_agent_thread_id)
        if thread is None:
            raise RuntimeError(f"agent with id {sub_agent_thread_id} not found")

        settings = get_settings()
        agent.result = None
        agent.error = None
        agent.closed_at = None
        agent.completed_at = None
        agent.status = AgentStatus.RUNNING
        agent.started_at = time.time()

        task = asyncio.create_task(
            self._run_subagent(
                agent,
                (
                    "Resumed by parent. Continue working contextually and stay available "
                    "for follow-up instructions."
                ),
                thread.model or settings.cinder_model,
                thread.cwd or settings.cinder_default_cwd,
                thread.approval_policy,
                subagent_depth=0,  # depth not tracked across resume; re-evaluated at next spawn
            ),
            name=f"subagent-resume-{sub_agent_thread_id[:8]}",
        )
        agent.task = task
        return agent.status

    # ------------------------------------------------------------------ #
    # Internal: fork context builder  (Codex port: SpawnAgentForkMode)
    # ------------------------------------------------------------------ #

    async def _build_fork_context(
        self,
        fork_mode: SpawnForkMode,
        fork_n_turns: int,
    ) -> str:
        """
        Build a context preamble from the parent's conversation history.

        FULL_HISTORY  — serialises all parent messages as a readable transcript.
        LAST_N_TURNS  — serialises only the last fork_n_turns assistant+user pairs.
        NONE          — returns empty string (no inherited context).
        """
        if fork_mode == SpawnForkMode.NONE:
            return ""
        from ..storage.memory import store as sse_store
        raw = sse_store.get_conversation(self.parent_thread_id)
        if not raw:
            return ""
        if fork_mode == SpawnForkMode.LAST_N_TURNS:
            # Keep last N assistant/user pairs (2*N messages)
            raw = raw[-(fork_n_turns * 2):]
        lines: list[str] = ["=== Parent conversation context ==="]
        for msg in raw:
            role = msg.get("role", "?")
            content = msg.get("content", "")
            if isinstance(content, list):
                text_parts = [
                    b.get("text", "") for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                ]
                content = " ".join(text_parts)
            if content:
                lines.append(f"[{role}]: {str(content)[:500]}")
        lines.append("=== End of parent context — your task follows ===\n")
        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------------ #
    # Internal: run a sub-agent turn
    # ------------------------------------------------------------------ #

    async def _run_subagent(
        self,
        agent: SubAgent,
        instructions: str,
        model: str,
        cwd: str,
        approval_policy: str,
        subagent_depth: int = 0,
    ) -> None:
        from ..service.turn_runner import turn_runner, _tasks
        from ..config import get_settings

        settings = get_settings()

        try:
            turn = await turn_runner.start(
                thread_id=agent.thread_id,
                input_items=[{"type": "text", "text": instructions}],
                model=model,
                model_provider=settings.cinder_model_provider,
                cwd=cwd,
                approval_policy=approval_policy,
                max_tokens=settings.cinder_max_tokens,
                personality=None,
                base_instructions=f"You are a {agent.role_name} sub-agent.\n\n{instructions}",
                developer_instructions=f"Parent thread: {self.parent_thread_id}",
                max_loop_iterations=settings.cinder_max_loop_turns,
                subagent_depth=subagent_depth,
                subagent=True,
                effort=None,
                output_schema=None,
            )
            agent.current_turn_id = turn.id
            run_task = _tasks.get(turn.id)
            if run_task is not None:
                await asyncio.shield(run_task)

            final_turn = await turn_runner.get_turn(turn.id)
            if final_turn.items:
                for item in reversed(final_turn.items):
                    text = getattr(item, "text", None)
                    if isinstance(text, str) and text.strip():
                        agent.result = text[:2000]
                        break

            # Preserve explicit close semantics if close won the race.
            if agent.status != AgentStatus.CLOSED:
                if final_turn.status.value == "completed":
                    agent.status = AgentStatus.COMPLETED
                elif final_turn.status.value == "failed":
                    agent.status = AgentStatus.FAILED
                    if final_turn.error and final_turn.error.message:
                        agent.error = final_turn.error.message
                elif final_turn.status.value == "interrupted":
                    agent.status = AgentStatus.INTERRUPTED
            agent.completed_at = time.time()
            agent.current_turn_id = None

        except asyncio.CancelledError:
            if agent.status != AgentStatus.CLOSED:
                agent.status = AgentStatus.INTERRUPTED
            agent.completed_at = time.time()
            agent.current_turn_id = None
        except Exception as exc:
            agent.error = str(exc)
            if agent.status != AgentStatus.CLOSED:
                agent.status = AgentStatus.FAILED
            agent.completed_at = time.time()
            agent.current_turn_id = None
            logger.error("Sub-agent %s failed: %s", agent.thread_id, exc)


def get_agent_control(parent_thread_id: str) -> AgentControl:
    """Get or create an AgentControl for the given parent thread."""
    return AgentControl(parent_thread_id)
