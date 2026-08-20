from __future__ import annotations

"""
Global services container.

Mirrors cinder-rs/core/src/services.rs.
Holds long-lived singletons like SkillsWatcher, FileWatcher, and McpManager.
"""

from typing import Optional
from .file_watcher import FileWatcher
from .skills import _manager as skills_manager
from .skills_watcher import SkillsWatcher
from .mcp import mcp_manager

class CinderServices:
    def __init__(self) -> None:
        self.file_watcher = FileWatcher()
        self.skills_manager = skills_manager
        self.skills_watcher = SkillsWatcher(self.file_watcher, self.skills_manager)
        self.mcp_manager = mcp_manager

    async def start(self, cwd: Optional[str] = None) -> None:
        """Start all background services."""
        await self.skills_manager.reload(cwd)
        await self.skills_watcher.start(cwd)
        # McpManager usually starts lazily or via config, but we can init here
        # await self.mcp_manager.initialize()

    async def stop(self) -> None:
        """Stop all background services."""
        await self.skills_watcher.stop()
        self.file_watcher.stop()
        await self.mcp_manager.shutdown()

# Singleton instance
services = CinderServices()
