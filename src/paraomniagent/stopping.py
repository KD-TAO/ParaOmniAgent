"""Stopping a run: a stop flag set by the caller and an optional deadline.

Everything a run starts (model requests and their retries, media extraction
and uploads, sub-agents) checks the same StopToken before starting new work
and sleeps on it, so a stopped run never starts another request. A response
being received is abandoned at its next chunk and a running ffmpeg is killed;
whatever else is in flight finishes, and its result is discarded.
"""

from __future__ import annotations

import threading
import time

# Why a run stopped. A stop requested by the caller wins over the deadline.
CANCELLED = "cancelled"
TIME_LIMIT = "time_limit"


class Cancelled(Exception):
    """Raised where a stopped run would otherwise start new work."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class StopToken:
    def __init__(self, event: threading.Event | None = None, deadline: float | None = None):
        self.event = event
        # A time.monotonic() value.
        self.deadline = deadline

    @property
    def reason(self) -> str | None:
        if self.event is not None and self.event.is_set():
            return CANCELLED
        if self.deadline is not None and time.monotonic() >= self.deadline:
            return TIME_LIMIT
        return None

    def is_set(self) -> bool:
        return self.reason is not None

    def check(self) -> None:
        reason = self.reason
        if reason is not None:
            raise Cancelled(reason)

    def remaining(self) -> float | None:
        if self.deadline is None:
            return None
        return max(0.0, self.deadline - time.monotonic())

    def bound(self, seconds: float) -> float:
        """`seconds`, shortened so that it ends by the deadline (at least 0.1 s)."""
        remaining = self.remaining()
        return seconds if remaining is None else max(0.1, min(seconds, remaining))

    def sleep(self, seconds: float) -> None:
        """Wait `seconds`, waking early when the run stops; raises Cancelled if it did."""
        self.check()
        seconds = self.bound(seconds)
        if self.event is not None:
            self.event.wait(seconds)
        else:
            time.sleep(seconds)
        self.check()
