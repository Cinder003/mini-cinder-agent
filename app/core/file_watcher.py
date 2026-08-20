from __future__ import annotations

"""
Async File Watcher service built on top of watchdog.

Mirrors cinder-rs/core/src/file_watcher.rs.

Features:
- Multi-subscriber support via asyncio.Queue.
- Coalescing of events.
- Recursive and non-recursive watching.
- Throttled emission.
"""

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Set, Optional, Callable, Awaitable
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler, FileSystemEvent

logger = logging.getLogger(__name__)

@dataclass
class FileWatcherEvent:
    """Coalesced file change notification."""
    paths: List[Path]

class WatchPath:
    """Path subscription configuration."""
    def __init__(self, path: Path, recursive: bool = True) -> None:
        self.path = path
        self.recursive = recursive

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, WatchPath):
            return False
        return self.path == other.path and self.recursive == other.recursive

    def __hash__(self) -> int:
        return hash((self.path, self.recursive))

class AsyncFileWatcherHandler(FileSystemEventHandler):
    """Bridge watchdog callback events into asyncio."""
    def __init__(self, callback: Callable[[Path], None]) -> None:
        self.callback = callback

    def on_any_event(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        # notify subscribers of the changed file
        self.callback(Path(event.src_path))

class FileWatcher:
    """
    Multi-subscriber file watcher.
    
    Subscribers receive coalesced events via an async receiver.
    """
    
    def __init__(self) -> None:
        self._observer = Observer()
        self._loop = asyncio.get_running_loop()
        self._subscribers: Dict[int, asyncio.Queue[FileWatcherEvent]] = {}
        self._subscriber_paths: Dict[int, Set[WatchPath]] = {}
        self._next_id = 1
        self._lock = asyncio.Lock()
        
        # Mapping from path -> watchdog watch handle
        self._active_watches: Dict[Path, Any] = {}
        # Mapping from path -> set of subscriber IDs watching it
        self._path_ref_counts: Dict[Path, int] = {}
        
        self._observer.start()

    def stop(self) -> None:
        self._observer.stop()
        self._observer.join()

    async def add_subscriber(self) -> tuple[int, asyncio.Queue[FileWatcherEvent]]:
        """Add a new subscriber and return its ID and receiver queue."""
        async with self._lock:
            sid = self._next_id
            self._next_id += 1
            queue = asyncio.Queue()
            self._subscribers[sid] = queue
            self._subscriber_paths[sid] = set()
            return sid, queue

    async def remove_subscriber(self, sid: int) -> None:
        """Remove a subscriber and cleanup its watches."""
        async with self._lock:
            if sid in self._subscriber_paths:
                paths_to_cleanup = list(self._subscriber_paths[sid])
                for wp in paths_to_cleanup:
                    await self._unregister_path_locked(sid, wp)
                
                del self._subscribers[sid]
                del self._subscriber_paths[sid]

    async def register_paths(self, sid: int, watch_paths: List[WatchPath]) -> None:
        """Register multiple paths for a subscriber."""
        async with self._lock:
            if sid not in self._subscribers:
                return
            for wp in watch_paths:
                await self._register_path_locked(sid, wp)

    async def _register_path_locked(self, sid: int, wp: WatchPath) -> None:
        if wp in self._subscriber_paths[sid]:
            return
            
        self._subscriber_paths[sid].add(wp)
        
        path = wp.path.resolve()
        self._path_ref_counts[path] = self._path_ref_counts.get(path, 0) + 1
        
        if self._path_ref_counts[path] == 1:
            # First time watching this path, start a watchdog watch
            handler = AsyncFileWatcherHandler(lambda p: self._handle_event(p))
            try:
                # We watch the parent if it's a file, or the path itself if it's a dir
                watch_target = path if path.is_dir() else path.parent
                w = self._observer.schedule(handler, str(watch_target), recursive=wp.recursive)
                self._active_watches[path] = w
            except Exception as e:
                logger.warning(f"Failed to start watch for {path}: {e}")

    async def _unregister_path_locked(self, sid: int, wp: WatchPath) -> None:
        if sid not in self._subscriber_paths or wp not in self._subscriber_paths[sid]:
            return
            
        self._subscriber_paths[sid].remove(wp)
        path = wp.path.resolve()
        self._path_ref_counts[path] -= 1
        
        if self._path_ref_counts[path] == 0:
            # No one watching this anymore
            w = self._active_watches.pop(path, None)
            if w:
                self._observer.unschedule(w)
            del self._path_ref_counts[path]

    def _handle_event(self, changed_path: Path) -> None:
        """Called by watchdog thread."""
        # Use call_soon_threadsafe to interact with asyncio
        self._loop.call_soon_threadsafe(
            lambda: asyncio.create_task(self._dispatch_event(changed_path))
        )

    async def _dispatch_event(self, changed_path: Path) -> None:
        """Dispatch event to all interested subscribers."""
        async with self._lock:
            for sid, paths in self._subscriber_paths.items():
                match = False
                for wp in paths:
                    if wp.recursive:
                        if changed_path.is_relative_to(wp.path):
                            match = True
                            break
                    else:
                        if changed_path.parent == wp.path or changed_path == wp.path:
                            match = True
                            break
                
                if match:
                    # Put event into queue (or coalesce if we want to be fancy)
                    # For now, just send the single path
                    q = self._subscribers.get(sid)
                    if q:
                        # We use a small delay or coalesce window in the receiver/watcher layer
                        await q.put(FileWatcherEvent(paths=[changed_path]))

class ThrottledReceiver:
    """Coalesces events over an interval."""
    def __init__(self, queue: asyncio.Queue[FileWatcherEvent], interval: float = 2.0) -> None:
        self.queue = queue
        self.interval = interval
        self._pending_paths: Set[Path] = set()
        self._timer_task: Optional[asyncio.Task] = None

    async def recv(self) -> FileWatcherEvent:
        """Wait for the next coalesced event batch."""
        # Wait for the first event
        first_event = await self.queue.get()
        self._pending_paths.update(first_event.paths)
        
        # Wait for the interval to collect more bursts
        await asyncio.sleep(self.interval)
        
        # Drain the queue of any other events that arrived during sleep
        while not self.queue.empty():
            try:
                ev = self.queue.get_nowait()
                self._pending_paths.update(ev.paths)
            except asyncio.QueueEmpty:
                break
        
        batch = sorted(self._pending_paths)
        self._pending_paths.clear()
        return FileWatcherEvent(paths=batch)
