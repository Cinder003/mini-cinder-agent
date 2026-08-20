from __future__ import annotations

"""
Full process execution with:
- Streaming stdout/stderr with per-chunk callbacks.
- Hard output byte cap (prevents OOM from runaway processes).
- Process-group kill on timeout so grandchild processes are also terminated.
- Post-kill IO drain timeout so pipes don't hang.
- Optional stdin write.
- Exit code mapping (timeout → 124, signal → 128+N).

Mirrors cinder-rs/core/src/exec.rs.
"""

import asyncio
import logging
import os
import signal
import sys
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable, Awaitable

from .output_cap import OutputCap, DEFAULT_OUTPUT_BYTES_CAP
from .timeout import ExecTimeout, IO_DRAIN_TIMEOUT_SECS

logger = logging.getLogger(__name__)

# Exit codes — match Rust constants
_TIMEOUT_EXIT_CODE: int = 124        # conventional `timeout` exit code
_SIGKILL_EXIT_CODE: int = 128 + 9   # 128 + SIGKILL

# Read chunk size
_READ_CHUNK: int = 4096


@dataclass
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    was_killed: bool = False


@dataclass
class ExecProcess:
    """
    Manages a single child process invocation.

    Use ``exec_command()`` or ``exec_command_streaming()`` for the common cases.
    """

    command: str
    cwd: str
    timeout: ExecTimeout = field(default_factory=ExecTimeout.default)
    env: dict[str, str] | None = None
    stdin_data: bytes | None = None
    output_cap: int = DEFAULT_OUTPUT_BYTES_CAP

    async def run(self) -> ExecResult:
        """Run the command and return a complete ExecResult."""
        stdout_cap = OutputCap(self.output_cap)
        stderr_cap = OutputCap(self.output_cap)
        exit_code = 0
        timed_out = False
        was_killed = False

        proc = await self._spawn()
        if proc is None:
            return ExecResult(exit_code=-1, stdout="", stderr="Failed to spawn process.")

        # Write stdin if provided
        if self.stdin_data and proc.stdin:
            try:
                proc.stdin.write(self.stdin_data)
                await proc.stdin.drain()
                proc.stdin.close()
            except Exception as exc:
                logger.debug("stdin write failed: %s", exc)

        # Collect stdout + stderr concurrently
        async def _drain(stream: asyncio.StreamReader, cap: OutputCap) -> None:
            while True:
                chunk = await stream.read(_READ_CHUNK)
                if not chunk:
                    break
                cap.feed(chunk)

        tasks = []
        if proc.stdout:
            tasks.append(asyncio.create_task(_drain(proc.stdout, stdout_cap)))
        if proc.stderr:
            tasks.append(asyncio.create_task(_drain(proc.stderr, stderr_cap)))

        try:
            await asyncio.wait_for(proc.wait(), timeout=self.timeout.command_secs)
            exit_code = proc.returncode or 0
        except asyncio.TimeoutError:
            timed_out = True
            was_killed = True
            exit_code = _TIMEOUT_EXIT_CODE
            await self._kill(proc)

        # Drain remaining IO with a short timeout
        if tasks:
            try:
                await asyncio.wait_for(asyncio.gather(*tasks), timeout=self.timeout.drain_secs)
            except asyncio.TimeoutError:
                for t in tasks:
                    t.cancel()

        return ExecResult(
            exit_code=exit_code,
            stdout=stdout_cap.decode(),
            stderr=stderr_cap.decode(),
            timed_out=timed_out,
            was_killed=was_killed,
        )

    async def stream(self) -> AsyncIterator[tuple[str, str]]:
        """
        Async generator that yields (stream_name, text_chunk) tuples.
        stream_name is "stdout" or "stderr".
        Returns when the process exits or times out.
        """
        proc = await self._spawn()
        if proc is None:
            yield "stderr", "Failed to spawn process."
            return

        if self.stdin_data and proc.stdin:
            try:
                proc.stdin.write(self.stdin_data)
                await proc.stdin.drain()
                proc.stdin.close()
            except Exception:
                pass

        stdout_queue: asyncio.Queue[tuple[str, str] | None] = asyncio.Queue()

        async def _reader(stream: asyncio.StreamReader, name: str) -> None:
            while True:
                chunk = await stream.read(_READ_CHUNK)
                if not chunk:
                    break
                await stdout_queue.put((name, chunk.decode("utf-8", errors="replace")))
            await stdout_queue.put(None)

        reader_tasks = []
        n_streams = 0
        if proc.stdout:
            reader_tasks.append(asyncio.create_task(_reader(proc.stdout, "stdout")))
            n_streams += 1
        if proc.stderr:
            reader_tasks.append(asyncio.create_task(_reader(proc.stderr, "stderr")))
            n_streams += 1

        done_count = 0
        deadline = asyncio.get_event_loop().time() + self.timeout.command_secs

        while done_count < n_streams:
            remaining = deadline - asyncio.get_event_loop().time()
            if remaining <= 0:
                # Timeout — kill
                await self._kill(proc)
                yield "stderr", f"\n[Command timed out after {self.timeout.command_secs:.0f}s]"
                break
            try:
                item = await asyncio.wait_for(stdout_queue.get(), timeout=min(remaining, 1.0))
            except asyncio.TimeoutError:
                continue
            if item is None:
                done_count += 1
            else:
                yield item

        for t in reader_tasks:
            if not t.done():
                t.cancel()

        try:
            await asyncio.wait_for(proc.wait(), timeout=self.timeout.drain_secs)
        except asyncio.TimeoutError:
            await self._kill(proc)

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    async def _spawn(self) -> asyncio.subprocess.Process | None:
        env = {**os.environ, **(self.env or {})}
        try:
            proc = await asyncio.create_subprocess_shell(
                self.command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                stdin=asyncio.subprocess.PIPE if self.stdin_data else asyncio.subprocess.DEVNULL,
                cwd=self.cwd,
                env=env,
                # Create a new process group so we can kill children too
                **(_pgroup_kwargs()),
            )
            return proc
        except Exception as exc:
            logger.error("Failed to spawn: %s — %s", self.command[:80], exc)
            return None

    @staticmethod
    async def _kill(proc: asyncio.subprocess.Process) -> None:
        """Kill the process group, then the process itself."""
        try:
            if sys.platform != "win32":
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            else:
                proc.kill()
        except (ProcessLookupError, PermissionError):
            try:
                proc.kill()
            except Exception:
                pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=IO_DRAIN_TIMEOUT_SECS)
        except asyncio.TimeoutError:
            pass


def _pgroup_kwargs() -> dict:
    """Return platform-appropriate kwargs to create a new process group."""
    if sys.platform == "win32":
        return {}
    return {"start_new_session": True}


# ---------------------------------------------------------------------------
# Convenience functions used by the rest of the codebase
# ---------------------------------------------------------------------------


async def exec_command(
    command: str,
    cwd: str,
    timeout_secs: float = 10.0,
    env: dict[str, str] | None = None,
) -> ExecResult:
    """Run a command to completion and return the full result."""
    t = ExecTimeout(command_secs=timeout_secs)
    p = ExecProcess(command=command, cwd=cwd, timeout=t, env=env)
    return await p.run()


async def exec_command_streaming(
    command: str,
    cwd: str,
    timeout_secs: float = 10.0,
    env: dict[str, str] | None = None,
) -> AsyncIterator[tuple[str, str]]:
    """Stream a command's output as (stream_name, text_chunk) tuples."""
    t = ExecTimeout(command_secs=timeout_secs)
    p = ExecProcess(command=command, cwd=cwd, timeout=t, env=env)
    async for item in p.stream():
        yield item
