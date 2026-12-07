"""Run the three perception tools: extract media locally, upload it, build content parts."""

from __future__ import annotations

import inspect
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..config import ToolLimits
from ..media.budget import BudgetExceeded
from ..media.extract import ExtractionError, MediaExtractor
from ..media.resolution import DEFAULT_RESOLUTION, RESOLUTION_PIXELS, pixel_budget
from ..redact import Redactor
from ..stopping import Cancelled, StopToken
from ..storage.base import MediaStore
from ..timecode import format_timecode, parse_timecode
from .results import audio_part, frame_parts, video_part

logger = logging.getLogger(__name__)

DEFAULT_FPS = 1.0
# Frame rates the endpoint accepts for video input.
API_FPS_RANGE = (0.1, 10.0)


class ToolFailure(RuntimeError):
    """A tool could not produce media after all retries."""


@dataclass
class Window:
    start: float
    end: float

    @property
    def seconds(self) -> float:
        return self.end - self.start

    @property
    def label(self) -> str:
        return f"{format_timecode(self.start)}-{format_timecode(self.end)}"


def resolve_window(tool: str, args: dict, duration: float, limits: ToolLimits) -> Window:
    """Clamp the requested range to the video and to the tool's limits."""
    start = parse_timecode(str(args.get("start", "0:00:00")))
    end = parse_timecode(str(args["end"])) if "end" in args else duration
    start = max(0.0, min(start, max(0.0, duration - 1.0)))
    end = max(start + 1.0, min(end, duration))
    if tool == "get_clip" and end - start < limits.min_clip_seconds:
        end = min(start + limits.min_clip_seconds, duration)
    if tool == "get_audio":
        end = min(end, start + limits.max_audio_seconds)
    elif tool == "get_clip":
        end = min(end, start + limits.max_clip_seconds)
    return Window(start, end)


def visual_params(args: dict) -> tuple[float, str]:
    fps = float(args.get("fps", DEFAULT_FPS))
    resolution = args.get("resolution") or DEFAULT_RESOLUTION
    if resolution not in RESOLUTION_PIXELS:
        resolution = DEFAULT_RESOLUTION
    return fps, resolution


@dataclass
class Perception:
    """Media handed to the model for one tool invocation."""

    tool: str
    window: Window
    parts: list[dict]
    record: dict = field(default_factory=dict)


class ToolExecutor:
    def __init__(
        self,
        extractor: MediaExtractor,
        store: MediaStore,
        limits: ToolLimits,
        run_dir: str | Path,
        retries: int = 3,
        stop: StopToken | None = None,
        redactor: Redactor | None = None,
    ):
        self.extractor = extractor
        self.store = store
        self.limits = limits
        self.run_dir = Path(run_dir)
        self.retries = max(1, retries)
        self.stop = stop
        self.redactor = redactor or Redactor()
        # Stores written before `stop` existed are still accepted; they are only
        # handed uploads after a check (see _put).
        self._store_stops = _accepts_stop(store.put) and _accepts_stop(store.put_many)

    @property
    def duration(self) -> float:
        return self.extractor.info.duration

    def window(self, tool: str, args: dict) -> Window:
        return resolve_window(tool, args, self.duration, self.limits)

    def perceive(
        self,
        tool: str,
        args: dict,
        round_number: int,
        label: str = "",
        window: Window | None = None,
    ) -> Perception:
        """Extract and upload the media for `tool`, retrying transient failures.

        Raises stopping.Cancelled instead of starting an attempt once the run stops.
        """
        window = window or self.window(tool, args)
        last_error: Exception | None = None
        for attempt in range(self.retries):
            if self.stop is not None:
                self.stop.check()
            try:
                return self._perceive_once(tool, args, window, round_number, label)
            except Cancelled:
                raise
            except BudgetExceeded as exc:
                # Trying again cannot make room.
                raise ToolFailure(f"{tool} failed: {exc}") from exc
            except Exception as exc:  # extraction and upload failures alike
                last_error = exc
                log = logger.info if attempt < self.retries - 1 else logger.warning
                log(
                    "%s %s attempt %d/%d failed: %s",
                    tool,
                    window.label,
                    attempt + 1,
                    self.retries,
                    self.redactor.text(str(exc)),
                )
                if attempt < self.retries - 1:
                    if self.stop is None:
                        time.sleep(2.0)
                    else:
                        self.stop.sleep(2.0)
        raise ToolFailure(f"{tool} failed after {self.retries} attempts: {last_error}")

    def _perceive_once(
        self, tool: str, args: dict, window: Window, round_number: int, label: str
    ) -> Perception:
        out_dir = self.extractor.call_dir(round_number, label or tool)
        record: dict = {"kind": tool, "seconds": round(window.seconds, 1)}
        if tool == "sample_frames":
            fps, resolution = visual_params(args)
            frames = self.extractor.sample_frames(
                window.start, window.end, fps, resolution, out_dir
            )
            urls = self._put(self.store.put_many, [f.path for f in frames])
            parts = frame_parts(frames, urls)
            record.update(
                frames=len(frames),
                fps=fps,
                resolution=resolution,
                timestamps=[round(f.seconds, 1) for f in frames],
            )
            files = [f.path for f in frames]
        elif tool == "get_audio":
            path = self.extractor.get_audio(window.start, window.end, out_dir)
            parts = [audio_part(self._put(self.store.put, path))]
            files = [path]
        elif tool == "get_clip":
            fps, resolution = visual_params(args)
            fps = min(max(fps, API_FPS_RANGE[0]), API_FPS_RANGE[1])
            path = self.extractor.get_clip(window.start, window.end, fps, resolution, out_dir)
            # Frame sampling and the per-frame pixel cap are applied by the
            # endpoint. max_pixels is needed even though the clip is already
            # resized: the endpoint's default cap is below the "high" tier.
            params = {
                "fps": fps,
                "max_frames": self.limits.max_frames,
                "max_pixels": pixel_budget(resolution),
                "total_pixels": self.limits.clip_total_pixels,
            }
            parts = [video_part(self._put(self.store.put, path), **params)]
            record.update(resolution=resolution, request={k: v for k, v in params.items() if v})
            files = [path]
        else:
            raise ExtractionError(f"not a perception tool: {tool}")
        record["files"] = [os.path.relpath(p, self.run_dir) for p in files]
        return Perception(tool, window, parts, record)

    def _put(self, put: Callable, files):
        """Upload what was extracted; nothing is uploaded once the run has stopped."""
        if self.stop is not None:
            self.stop.check()
            if self._store_stops:
                return put(files, stop=self.stop)
        return put(files)


def _accepts_stop(method: Callable) -> bool:
    try:
        parameters = inspect.signature(method).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "stop" or p.kind is p.VAR_KEYWORD for p in parameters)
