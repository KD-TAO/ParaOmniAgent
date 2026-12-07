"""Byte and entry budgets for the demo's working directory.

The working directory holds two pools, one for runs and one for replays, each
with a byte limit and an entry limit, so the demo never keeps more on disk
than the two byte limits together. Work reserves its room before any of it is
written. An entry is live while it is uploaded, unpacked or run, and counts
its whole reservation; a finished entry counts the bytes it actually kept. To
make room for new work, finished entries are evicted, oldest first; live
entries never are. Work that cannot fit even then is refused.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

logger = logging.getLogger(__name__)


class StorageFull(Exception):
    """There is no room for new work until running work ends."""


@dataclass
class _Entry:
    reserved: int
    # Called, outside the pool's lock, once a finished entry is evicted or expires.
    evict: Callable[[], None]
    finished: float | None = None
    size: int = 0

    @property
    def held(self) -> int:
        return self.reserved if self.finished is None else self.size


class StoragePool:
    def __init__(self, max_bytes: int, max_entries: int):
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self._entries: dict[str, _Entry] = {}
        self._lock = threading.Lock()

    def reserve(self, key: str, nbytes: int, evict: Callable[[], None]) -> None:
        """Add a live entry holding `nbytes`; raises StorageFull if it cannot fit."""
        with self._lock:
            if not self._fits(nbytes, 1):
                raise StorageFull
            self._entries[key] = _Entry(nbytes, evict)
            evicted = self._evict()
        _call(evicted)

    def resize(self, key: str, nbytes: int) -> None:
        """Change a live entry's reservation; raises StorageFull if it cannot grow."""
        with self._lock:
            entry = self._entries[key]
            if not self._fits(nbytes - entry.reserved, 0):
                raise StorageFull
            entry.reserved = nbytes
            evicted = self._evict()
        _call(evicted)

    def finish(self, key: str, size: int) -> None:
        """The entry's work ended; from now on it holds the `size` bytes it kept.

        Finished entries, this one included, are evicted until the pool is within
        its limits again.
        """
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return
            entry.finished, entry.size = time.monotonic(), size
            evicted = self._evict()
        _call(evicted)

    def reopen(self, key: str, nbytes: int) -> bool:
        """Mark a finished entry live again holding `nbytes`.

        Returns False if the entry is missing or already live; raises StorageFull
        if making it live cannot fit even after evicting other finished entries.
        """
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry.finished is None:
                return False
            if not self._fits(nbytes, 1):
                raise StorageFull
            entry.finished = None
            entry.reserved = nbytes
            evicted = self._evict()
        _call(evicted)
        return True

    def remove(self, key: str) -> None:
        """Forget an entry whose files are gone or about to be removed by its owner."""
        with self._lock:
            self._entries.pop(key, None)

    def sweep(self, ttl: float, now: float | None = None) -> None:
        """Evict finished entries older than `ttl` seconds."""
        now = time.monotonic() if now is None else now
        with self._lock:
            expired = [
                key
                for key, entry in self._entries.items()
                if entry.finished is not None and now - entry.finished > ttl
            ]
            evicted = [self._entries.pop(key).evict for key in expired]
        _call(evicted)

    def usage(self) -> tuple[int, int]:
        """Bytes and entries currently held."""
        with self._lock:
            return sum(e.held for e in self._entries.values()), len(self._entries)

    def _fits(self, extra_bytes: int, extra_entries: int) -> bool:
        """Whether the live entries leave room, once every finished entry is evicted."""
        live = [e for e in self._entries.values() if e.finished is None]
        return (
            sum(e.reserved for e in live) + extra_bytes <= self.max_bytes
            and len(live) + extra_entries <= self.max_entries
        )

    def _evict(self) -> list[Callable[[], None]]:
        """Remove the oldest finished entries until the pool is within its limits."""
        held = sum(e.held for e in self._entries.values())
        finished = sorted(
            (e.finished, key) for key, e in self._entries.items() if e.finished is not None
        )
        evicted = []
        for _, key in finished:
            if held <= self.max_bytes and len(self._entries) <= self.max_entries:
                break
            entry = self._entries.pop(key)
            held -= entry.held
            evicted.append(entry.evict)
        return evicted


def _call(callbacks: list[Callable[[], None]]) -> None:
    for callback in callbacks:
        try:
            callback()
        except Exception as exc:
            logger.warning("demo: evicting stored work failed: %s", type(exc).__name__)
