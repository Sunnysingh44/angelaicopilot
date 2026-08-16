"""Watch a directory tree for newly added supported documents.
Detects documents that are *created in* or *moved into* the watched
directory (recursively) and hands each one to the callback exactly once,
after the file has finished being written.
Behaviour notes
---------------
* Duplicate creation events are filtered with a bounded LRU cache. When a
  file is deleted or moved away its path is forgotten, so a re-created
  file with the same name is reported again.
* A file is only reported once its size has stopped changing, so partial
  copies and in-progress downloads never reach the callback.
* Event handling is exception-safe: a malformed event can never kill the
  observer's emitter thread, and callbacks run on a worker thread, so a
  slow callback cannot stall filesystem event delivery.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Callable

from watchdog.events import (
    FileCreatedEvent,
    FileDeletedEvent,
    FileMovedEvent,
    FileSystemEventHandler,
)
from watchdog.observers import Observer

logger = logging.getLogger(__name__)

#: Supported extensions, compared case-insensitively.
SUPPORTED_EXTENSIONS = frozenset({".pdf", ".docx", ".pptx", ".xlsx"})

#: Filenames ending in these are still being written by browsers or tools.
TEMPORARY_ENDINGS = (".tmp", ".part", ".crdownload")

#: Filename prefixes we never report: dotfiles, and the lock files that
#: Word/Excel create while a document is open ("~$Report.docx").
IGNORED_PREFIXES = (".", "~$")

#: Deduplication cache size; the oldest entry is evicted beyond this.
_SEEN_CACHE_LIMIT = 4096

#: A file is "done" once its size survives this many consecutive polls.
_STABLE_POLLS = 2
_POLL_INTERVAL = 0.25  # seconds between size checks
_STABILISE_TIMEOUT = 60.0  # give up on files that never settle

_NEW = "new"
_FORGET = "forget"


class DocumentWatcher:
    """Watch a directory for new supported documents.
    Only filesystem events are detected -- reading or processing the
    documents is the callback's responsibility.
    Can be used as a context manager::
        with DocumentWatcher(Path("./inbox"), handle_document) as watcher:
            watcher.wait()  # blocks until the watcher is stopped
    """

    def __init__(
        self,
        watch_directory: Path,
        callback: Callable[[Path], None],
    ) -> None:
        """Initialise the watcher.
        Args:
            watch_directory: Directory to watch (recursively).
            callback: Called once per newly detected document.
        Raises:
            ValueError: If *watch_directory* is missing or not a directory.
        """
        watch_directory = Path(watch_directory)
        if not watch_directory.exists():
            raise ValueError(f"Watch directory does not exist: {watch_directory}")
        if not watch_directory.is_dir():
            raise ValueError(f"Watch directory is not a directory: {watch_directory}")

        self.watch_directory = watch_directory
        self.callback = callback

        self._events: queue.Queue[tuple[str, Path] | None] = queue.Queue()
        self._worker = threading.Thread(
            target=self._process_events,
            name="document-watcher-worker",
            daemon=True,
        )
        self._observer = Observer()
        self._observer.schedule(
            _DocumentWatchHandler(self._events, watch_directory),
            str(watch_directory),
            recursive=True,
        )

        self._lock = threading.Lock()
        self._running = False

    # -- lifecycle -------------------------------------------------------

    def start(self) -> None:
        """Start watching. Safe to call when already running."""
        with self._lock:
            if self._running:
                return
            logger.info("Starting watcher for directory: %s", self.watch_directory)
            self._worker.start()
            self._observer.start()
            self._running = True
            logger.info("Watcher started")

    def stop(self) -> None:
        """Stop watching and wait for both threads to finish.
        Safe to call when already stopped. A stopped watcher cannot be
        restarted (an Observer is a one-shot thread); create a new
        DocumentWatcher instead.
        """
        with self._lock:
            if not self._running:
                return
            self._running = False

        logger.info("Stopping watcher")
        self._events.put(None)  # sentinel: worker drains, then exits
        self._worker.join()
        self._observer.stop()
        self._observer.join()
        logger.info("Watcher stopped")

    def wait(self) -> None:
        """Block while the watcher is running."""
        if self._running:
            self._observer.join()

    def __enter__(self) -> DocumentWatcher:
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()

    # -- worker thread -----------------------------------------------------

    def _process_events(self) -> None:
        """Consume candidate paths: deduplicate, stabilise, deliver."""
        seen: OrderedDict[Path, None] = OrderedDict()

        while True:
            item = self._events.get()
            if item is None:
                return
            kind, path = item

            if kind == _FORGET:
                seen.pop(path, None)
                continue

            try:
                self._deliver(path, seen)
            except Exception:
                logger.exception("Unhandled error while processing %s", path)

    def _deliver(self, path: Path, seen: OrderedDict[Path, None]) -> None:
        """Hand one fully written document to the callback."""
        if path in seen:
            return
        if not self._wait_until_stable(path):
            logger.debug("Skipping vanished or never-stable file: %s", path)
            return

        seen[path] = None
        if len(seen) > _SEEN_CACHE_LIMIT:
            seen.popitem(last=False)  # evict oldest: cache stays bounded

        logger.info("Supported document detected: %s", path)
        try:
            self.callback(path)
        except Exception:
            logger.exception("Error in callback for file %s", path)

    @staticmethod
    def _wait_until_stable(path: Path) -> bool:
        """Wait until the file's size stops changing.
        Returns False if the file vanishes (deleted mid-copy) or is still
        growing when the timeout expires.
        """
        deadline = time.monotonic() + _STABILISE_TIMEOUT
        previous_size = -1
        stable_polls = 0

        while time.monotonic() < deadline:
            try:
                size = path.stat().st_size
            except OSError:
                return False  # deleted (or replaced) mid-copy
            if size == previous_size:
                stable_polls += 1
                if stable_polls >= _STABLE_POLLS:
                    return True
            else:
                stable_polls = 0
            previous_size = size
            time.sleep(_POLL_INTERVAL)

        return False


class _DocumentWatchHandler(FileSystemEventHandler):
    """Filter raw filesystem events down to candidate document paths.
    Runs on the observer's emitter thread, so every hook must be cheap
    and exception-safe; anything slow happens on the worker thread.
    """

    def __init__(self, events: queue.Queue, watch_root: Path) -> None:
        super().__init__()
        self._events = events
        self._watch_root = watch_root

    # -- watchdog hooks ----------------------------------------------------

    def on_created(self, event: FileCreatedEvent) -> None:
        """Handle file-creation events."""
        if not event.is_directory:
            self._enqueue(_NEW, event.src_path)

    def on_moved(self, event: FileMovedEvent) -> None:
        """Handle move/rename events; a move *in* counts as a new file."""
        if event.is_directory:
            return
        self._enqueue(_FORGET, event.src_path)  # moved away: forget it
        self._enqueue(_NEW, event.dest_path)  # moved in: candidate

    def on_deleted(self, event: FileDeletedEvent) -> None:
        """Forget deleted paths so a re-created file is reported again."""
        if not event.is_directory:
            self._enqueue(_FORGET, event.src_path)

    # -- helpers -------------------------------------------------------------

    def _enqueue(self, kind: str, raw_path: str | bytes) -> None:
        try:
            # Older watchdog releases pass bytes on some platforms.
            path = Path(os.fsdecode(raw_path))
            if kind == _NEW and not self._is_candidate(path):
                return
            self._events.put((kind, path))
        except Exception:
            logger.exception("Dropping malformed event for %r", raw_path)

    def _is_candidate(self, path: Path) -> bool:
        """Cheap emitter-thread filter: temp files, hidden files, extension."""
        if path.name.lower().endswith(TEMPORARY_ENDINGS):
            logger.debug("Ignoring temporary file: %s", path)
            return False
        if self._is_hidden(path):
            logger.debug("Ignoring hidden file: %s", path)
            return False
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            logger.debug("Ignoring unsupported file: %s", path)
            return False
        return True

    def _is_hidden(self, path: Path) -> bool:
        """Hidden = dotfile, lock file, or a file inside a hidden folder."""
        try:
            parts = path.relative_to(self._watch_root).parts
        except ValueError:
            parts = path.parts
        return any(part.startswith(IGNORED_PREFIXES) for part in parts)


__all__ = ["DocumentWatcher", "SUPPORTED_EXTENSIONS", "TEMPORARY_ENDINGS"]
