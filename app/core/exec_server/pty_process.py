import asyncio
import os
import sys
import logging
import signal
from typing import AsyncIterator
from .output_cap import OutputCap, DEFAULT_OUTPUT_BYTES_CAP
from .timeout import ExecTimeout, IO_DRAIN_TIMEOUT_SECS
from .process import ExecResult

logger = logging.getLogger(__name__)

_READ_CHUNK: int = 4096
_TIMEOUT_EXIT_CODE: int = 124

class PtyProcess:
    """
    Manages a child process invocation using a pseudo-terminal (PTY) where available.
    On Unix, this uses the built-in `pty` module to allocate a pseudo-terminal,
    forcing child processes to flush their output immediately and behave interactively.
    On Windows, it falls back to standard subprocess pipes, as native PTY requires
    complex third-party dependencies (like pywinpty) not included by default.
    """
    def __init__(
        self,
        command: str,
        cwd: str,
        timeout: ExecTimeout,
        env: dict[str, str] | None = None,
        output_cap: int = DEFAULT_OUTPUT_BYTES_CAP
    ):
        self.command = command
        self.cwd = cwd
        self.timeout = timeout
        self.env = env or {}
        self.output_cap = output_cap

    async def stream(self) -> AsyncIterator[tuple[str, str]]:
        env = {**os.environ, **self.env}
        
        if sys.platform != "win32":
            # Unix: Use real PTY
            import pty
            import termios
            import tty
            import fcntl
            import struct
            
            master_fd, slave_fd = pty.openpty()
            
            # Create a process group so we can terminate it cleanly
            def preexec():
                os.setsid()
                
            try:
                proc = await asyncio.create_subprocess_shell(
                    self.command,
                    stdin=slave_fd,
                    stdout=slave_fd,
                    stderr=slave_fd,
                    cwd=self.cwd,
                    env=env,
                    preexec_fn=preexec,
                )
            except Exception as exc:
                os.close(slave_fd)
                os.close(master_fd)
                logger.error("Failed to spawn PTY: %s", exc)
                yield "stderr", f"Failed to spawn process: {exc}"
                return
                
            os.close(slave_fd)  # Close slave in parent
            
            stdout_queue: asyncio.Queue[tuple[str, str] | None] = asyncio.Queue()
            
            async def _reader():
                # We read from master_fd which contains both stdout and stderr intermixed
                loop = asyncio.get_running_loop()
                while True:
                    try:
                        chunk = await loop.run_in_executor(None, os.read, master_fd, _READ_CHUNK)
                        if not chunk:
                            break
                        await stdout_queue.put(("stdout", chunk.decode("utf-8", errors="replace")))
                    except OSError:
                        # EIO means EOF on some systems when slave closes
                        break
                await stdout_queue.put(None)
                
            reader_task = asyncio.create_task(_reader())
            deadline = asyncio.get_running_loop().time() + self.timeout.command_secs
            
            while True:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    await self._kill_unix(proc)
                    yield "stdout", f"\n[Command timed out after {self.timeout.command_secs:.0f}s]"
                    break
                    
                try:
                    item = await asyncio.wait_for(stdout_queue.get(), timeout=min(remaining, 1.0))
                except asyncio.TimeoutError:
                    continue
                    
                if item is None:
                    break
                else:
                    yield item
                    
            if not reader_task.done():
                reader_task.cancel()
                
            try:
                await asyncio.wait_for(proc.wait(), timeout=self.timeout.drain_secs)
            except asyncio.TimeoutError:
                await self._kill_unix(proc)
                
            try:
                os.close(master_fd)
            except OSError:
                pass

        else:
            # Windows fallback: Use standard pipes
            from .process import ExecProcess
            p = ExecProcess(
                command=self.command,
                cwd=self.cwd,
                timeout=self.timeout,
                env=env,
                output_cap=self.output_cap
            )
            async for item in p.stream():
                yield item

    async def _kill_unix(self, proc: asyncio.subprocess.Process) -> None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            try:
                proc.kill()
            except Exception:
                pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=IO_DRAIN_TIMEOUT_SECS)
        except asyncio.TimeoutError:
            pass

async def exec_pty_streaming(
    command: str,
    cwd: str,
    timeout_secs: float = 300.0,
    env: dict[str, str] | None = None,
) -> AsyncIterator[tuple[str, str]]:
    t = ExecTimeout(command_secs=timeout_secs)
    p = PtyProcess(command=command, cwd=cwd, timeout=t, env=env)
    async for item in p.stream():
        yield item
