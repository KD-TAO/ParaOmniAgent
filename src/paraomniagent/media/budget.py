"""A limit on the bytes one run writes: its media and its trajectory.

Work reserves its worst case before it writes, and settles to what it actually
wrote afterwards, so parallel sub-agents can never together go over the limit.
"""

from __future__ import annotations

import logging
import threading

logger = logging.getLogger(__name__)


class BudgetExceeded(OSError):
    """There is not enough of the run's output budget left for what it was about to write."""


class OutputBudget:
    def __init__(self, total: int):
        self.total = total
        # Reserved by work in progress plus written by work that ended.
        self._used = 0
        self._lock = threading.Lock()

    def available(self) -> int:
        with self._lock:
            return max(0, self.total - self._used)

    def reserve(self, nbytes: int, what: str = "output") -> int:
        """Take `nbytes`; raises BudgetExceeded if they are not left."""
        with self._lock:
            left = self.total - self._used
            if nbytes > left:
                raise BudgetExceeded(
                    f"the run's storage limit leaves no room for {what} "
                    f"({nbytes / 2**20:.1f} MB needed, {max(0, left) / 2**20:.1f} MB left)"
                )
            self._used += nbytes
        return nbytes

    def settle(self, reserved: int, written: int) -> None:
        """Replace a reservation by the bytes actually written.

        Writers are held to their reservation (see MediaExtractor), so `written`
        should never exceed it; if it does, the excess is still counted, which
        leaves that much less for later work, and it is logged.
        """
        if written > reserved:
            logger.warning("output went %d bytes over its reservation", written - reserved)
        with self._lock:
            self._used += written - reserved
