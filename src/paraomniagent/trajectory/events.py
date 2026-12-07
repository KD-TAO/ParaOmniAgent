"""Progress events emitted while the agent runs.

Every event is a dict with a `type` and `t` (seconds since the run started):

  meta          video facts and the question, once at the start
  think         the model's reasoning for a round
  tool_start    a direct tool is about to run (range, params)
  tool_result   its media is ready (media: the files, and for sample_frames
                n_frames and the timestamp of each frame)
  tool_blocked  a call was refused by a rule (e.g. audio on a silent video)
  turn_rejected no tool of the turn ran because it broke the turn rules
  agent_start   a batch of parallel sub-agents is dispatched
  agent_done    one sub-agent reported back (its final text, media, and why the
                report is incomplete if it is)
  round         the complete record of a finished round
  answer        the final answer
  cancelled     the run was stopped (reason: "cancelled" on request, or "time_limit")
  error         the run stopped on an error
  done          the final run record, sent once, after the trajectory is written
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable

logger = logging.getLogger(__name__)

Listener = Callable[[dict], None]


class EventLog:
    """Records events and forwards them to listeners; a failing listener never stops a run.

    `redact`, when given, is applied to every event before it is stored or sent,
    so listeners and the trajectory only ever see the redacted copy.
    """

    def __init__(
        self, listeners: Iterable[Listener] = (), redact: Callable[[dict], dict] | None = None
    ):
        self.events: list[dict] = []
        self._listeners = list(listeners)
        self._redact = redact
        self._start = time.monotonic()
        self._lock = threading.Lock()

    def prepare(self, type: str, **fields) -> dict:
        """An event that is neither stored nor sent yet (see publish)."""
        event = {"type": type, "t": round(time.monotonic() - self._start, 3), **fields}
        return self._redact(event) if self._redact is not None else event

    def publish(self, event: dict) -> dict:
        with self._lock:
            self.events.append(event)
        for listener in self._listeners:
            try:
                listener(event)
            except Exception:
                logger.debug("event listener raised", exc_info=True)
        return event

    def emit(self, type: str, **fields) -> dict:
        return self.publish(self.prepare(type, **fields))
