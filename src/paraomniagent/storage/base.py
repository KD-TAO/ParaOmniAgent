"""Where extracted media goes so that the model endpoint can read it."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

from ..stopping import StopToken


class MediaStore(Protocol):
    """Turns a local media file into a URL the model endpoint can fetch.

    `stop` is the run's StopToken (None outside a run): a store must not start
    an upload once it is set, and raises stopping.Cancelled instead.
    """

    def put(self, path: str, stop: StopToken | None = None) -> str: ...

    def put_many(self, paths: Sequence[str], stop: StopToken | None = None) -> list[str]: ...


class ParallelPutMixin:
    """put_many() in terms of put(), preserving input order.

    Uploads waiting for a worker check `stop` before they start, so none starts
    after the run stops.
    """

    max_workers: int = 8

    def put(self, path: str, stop: StopToken | None = None) -> str:  # pragma: no cover
        raise NotImplementedError

    def put_many(self, paths: Sequence[str], stop: StopToken | None = None) -> list[str]:
        def put(path: str) -> str:
            if stop is not None:
                stop.check()
            return self.put(path, stop=stop)

        if len(paths) <= 1:
            return [put(p) for p in paths]
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(paths))) as pool:
            return list(pool.map(put, paths))
