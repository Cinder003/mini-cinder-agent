from __future__ import annotations

"""
Skills-specific watcher.

Mirrors cinder-rs/core/src/skills_watcher.rs.

Watches configured skill roots and notifies when any SKILL.md or associated
metadata changes, triggering a SkillsManager reload.
"""

import asyncio
import logging
from pathlib import Path
from typing import List, Optional, Callable, Awaitable
from .file_watcher import FileWatcher, WatchPath, ThrottledReceiver, FileWatcherEvent
from .skills import SkillsManager, SkillScope

logger = logging.getLogger(__name__)

class SkillsWatcher:
    """
    Watches skill roots and manages reloading of SkillsManager.
    """
    
    def __init__(self, file_watcher: FileWatcher, manager: SkillsManager) -> None:
        self.file_watcher = file_watcher
        self.manager = manager
        self._sid: Optional[int] = None
        self._receiver: Optional[ThrottledReceiver] = None
        self._watch_task: Optional[asyncio.Task] = None
        self._on_change_callbacks: List[Callable[[], Awaitable[None]]] = []

    async def start(self, cwd: Optional[str] = None) -> None:
        """Start watching skill roots."""
        if self._sid is not None:
            return
            
        sid, queue = await self.file_watcher.add_subscriber()
        self._sid = sid
        self._receiver = ThrottledReceiver(queue, interval=2.0) # 2s throttle
        
        # Register roots
        roots = self.manager._get_effective_roots(cwd)
        watch_paths = [WatchPath(path=r, recursive=True) for r, _ in roots if r.is_dir()]
        
        if watch_paths:
            await self.file_watcher.register_paths(sid, watch_paths)
            logger.info(f"SkillsWatcher registered {len(watch_paths)} roots")
        
        self._watch_task = asyncio.create_task(self._run_loop())

    async def stop(self) -> None:
        """Stop watching."""
        if self._watch_task:
            self._watch_task.cancel()
            try:
                await self._watch_task
            except asyncio.CancelledError:
                pass
        
        if self._sid is not None:
            await self.file_watcher.remove_subscriber(self._sid)
            self._sid = None

    def on_change(self, callback: Callable[[], Awaitable[None]]) -> None:
        """Register a callback for when skills change."""
        self._on_change_callbacks.append(callback)

    async def _run_loop(self) -> None:
        """Background loop to process changes."""
        if not self._receiver:
            return
            
        while True:
            try:
                event = await self._receiver.recv()
                # Check if any changed path is relevant (SKILL.md or agents/*.yaml)
                relevant = False
                for p in event.paths:
                    if p.name == "SKILL.md" or p.name == "openai.yaml" or p.parent.name == "agents":
                        relevant = True
                        break
                
                if relevant:
                    logger.info("Skills changed, reloading manager...")
                    # Note: we might want to pass CWD here if we tracked it
                    await self.manager.reload()
                    
                    # Notify callbacks
                    for cb in self._on_change_callbacks:
                        try:
                            await cb()
                        except Exception as e:
                            logger.error(f"Error in SkillsWatcher callback: {e}")
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in SkillsWatcher loop: {e}")
                await asyncio.sleep(5)
