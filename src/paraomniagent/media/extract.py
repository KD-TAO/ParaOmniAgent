"""Cut frames, audio and clips out of the source video with ffmpeg.

Every call writes into its own directory under the run's media folder, so
parallel sub-agents never share files and the run keeps a complete record of
what the model was shown.
"""

from __future__ import annotations

import contextlib
import itertools
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from ..stopping import Cancelled, StopToken
from .budget import BudgetExceeded, OutputBudget
from .probe import VideoInfo
from .resolution import target_size

logger = logging.getLogger(__name__)

# Lower bound on a clip's own frame rate, so even a short clip sampled at a low
# rate holds enough frames for the endpoint's minimum frame count.
MIN_CLIP_CONTAINER_FPS = 2.0
# How often a running ffmpeg is checked against the run's stop.
_POLL_SECONDS = 0.1
# With an output budget: room reserved per frame beyond 4 bytes a pixel, and what
# ffmpeg may write past a clip's -fs limit. Neither is trusted on its own: ffmpeg
# then runs with a file size limit (RLIMIT_FSIZE) of what was reserved per file.
_FRAME_OVERHEAD = 4096
_FS_MARGIN = 1 << 20
# Sets the file size limit and ignores SIGXFSZ (a write past it fails instead),
# then becomes the command.
_LIMITED = (
    "import os, resource, signal, sys; limit = int(sys.argv[1]); "
    "signal.signal(signal.SIGXFSZ, signal.SIG_IGN); "
    "hard = resource.getrlimit(resource.RLIMIT_FSIZE)[1]; "
    "resource.setrlimit(resource.RLIMIT_FSIZE, (limit, hard)); "
    "os.execvp(sys.argv[2], sys.argv[2:])"
)


@dataclass
class Frame:
    path: str
    seconds: float


class ExtractionError(RuntimeError):
    pass


class MediaExtractor:
    """Runs ffmpeg for each tool call; a stopped run kills the ffmpeg it is waiting for."""

    def __init__(
        self,
        video_path: str,
        info: VideoInfo,
        media_dir: str | Path,
        max_frames: int = 128,
        stop: StopToken | None = None,
        budget: OutputBudget | None = None,
    ):
        self.video_path = video_path
        self.info = info
        self.media_dir = Path(media_dir)
        self.max_frames = max_frames
        self.stop = stop
        # When given, each call reserves the most it can write before ffmpeg runs.
        self.budget = budget
        self._counter = itertools.count(1)
        self._lock = threading.Lock()

    def call_dir(self, round_number: int, label: str) -> Path:
        """A fresh directory for one tool invocation."""
        with self._lock:
            n = next(self._counter)
        directory = self.media_dir / f"round_{round_number:03d}" / f"{n:03d}_{label}"
        directory.mkdir(parents=True, exist_ok=False)
        return directory

    def sample_frames(
        self, start: float, end: float, fps: float, resolution: str, out_dir: Path
    ) -> list[Frame]:
        """Evenly sample min(fps * duration, max_frames) frames over [start, end]."""
        duration = end - start
        if duration <= 0:
            raise ExtractionError(f"empty range {start:.1f}-{end:.1f}s")
        # Cap before converting: fps * duration may overflow to inf for a huge fps.
        num = max(1, int(min(fps * duration, self.max_frames)))
        # Spread `num` frames over the whole window rather than sampling at the
        # requested fps; otherwise a capped request would cover only its start.
        step = duration / num
        width, height = target_size(self.info.width, self.info.height, resolution)
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", self.video_path,
            "-vf", f"fps={num}/{duration:.3f},scale={width}:{height}",
            "-fps_mode", "vfr", "-frames:v", str(num), "-q:v", "2",
            str(out_dir / "f%03d.jpg"),
        ]  # fmt: skip
        # The fps filter decodes the whole window, so time scales with its length.
        timeout = max(300, int(duration * 0.5) + 180)
        per_frame = width * height * 4 + _FRAME_OVERHEAD
        with self._writing(out_dir, num * per_frame, "the frames"):
            try:
                self._run(cmd, timeout=timeout, file_limit=per_frame)
            except ExtractionError as exc:
                if "Unrecognized option 'fps_mode'" not in str(exc):
                    raise
                for entry in out_dir.iterdir():
                    if entry.is_file():
                        entry.unlink(missing_ok=True)
                legacy_cmd = ["-vsync" if arg == "-fps_mode" else arg for arg in cmd]
                self._run(legacy_cmd, timeout=timeout, file_limit=per_frame)

        frames = []
        for i in range(num):
            path = out_dir / f"f{i + 1:03d}.jpg"
            if not path.exists():
                break
            if not _is_jpeg(path):
                logger.warning("skipping corrupt frame %s", path)
                continue
            frames.append(Frame(str(path), start + i * step))
        if not frames:
            raise ExtractionError(f"no frames extracted from {start:.1f}-{end:.1f}s")
        return frames

    def get_audio(self, start: float, end: float, out_dir: Path) -> str:
        """16 kHz mono PCM WAV of [start, end]."""
        duration = end - start
        if duration <= 0:
            raise ExtractionError(f"empty range {start:.1f}-{end:.1f}s")
        out = out_dir / "audio.wav"
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", self.video_path,
            "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
            str(out),
        ]  # fmt: skip
        # 16-bit mono at 16 kHz.
        bound = int(duration * 32000) + 65536
        with self._writing(out_dir, bound, "the audio"):
            self._run(cmd, timeout=max(120, int(duration * 0.6) + 60), file_limit=bound)
        if not out.exists() or out.stat().st_size <= 44:  # 44 bytes = WAV header only
            raise ExtractionError("audio output missing or empty")
        return str(out)

    def get_clip(self, start: float, end: float, fps: float, resolution: str, out_dir: Path) -> str:
        """H.264/AAC clip of [start, end], resized to the resolution tier.

        The endpoint samples frames from the clip itself (it receives `fps`
        and `max_frames`). The clip is only thinned to `container_fps(fps)`
        to keep uploads small, which never drops frames the endpoint would sample.
        """
        duration = end - start
        if duration <= 0:
            raise ExtractionError(f"empty range {start:.1f}-{end:.1f}s")
        out = out_dir / "clip.mp4"
        width, height = target_size(self.info.width, self.info.height, resolution)
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", self.video_path,
            "-vf", f"fps={self.container_fps(fps):.4f},scale={width}:{height}",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
            str(out),
        ]  # fmt: skip
        allowance = None
        if self.budget is not None:
            # Encoded size is not known in advance: the clip gets a share of the
            # budget (generous for these encoder settings), and ffmpeg's -fs stops
            # writing within it.
            estimate = duration * (width * height * self.container_fps(fps) * 0.5 + 32000)
            allowance = min(self.budget.available(), int(estimate) + 2 * _FS_MARGIN)
            if allowance <= 2 * _FS_MARGIN:
                raise BudgetExceeded("the run's storage limit leaves no room for the clip")
            cmd[-1:-1] = ["-fs", str(allowance - _FS_MARGIN)]
        with self._writing(out_dir, allowance or 0, "the clip"):
            self._run(cmd, timeout=max(180, int(duration * 1.5) + 120), file_limit=allowance)
        if not out.exists() or out.stat().st_size == 0:
            raise ExtractionError("clip output missing or empty")
        return str(out)

    @contextlib.contextmanager
    def _writing(self, out_dir: Path, bound: int, what: str) -> Iterator[None]:
        """Reserve `bound` bytes for what ffmpeg writes into `out_dir`, then settle to
        what it wrote."""
        if self.budget is None:
            yield
            return
        reserved = self.budget.reserve(bound, what)
        try:
            yield
        finally:
            self.budget.settle(reserved, _dir_bytes(out_dir))

    def container_fps(self, fps: float) -> float:
        """Frame rate of an encoded clip: at least `fps` and 2 fps, at most the source's."""
        rate = max(fps, MIN_CLIP_CONTAINER_FPS)
        return min(rate, self.info.fps) if self.info.fps else rate

    def _run(self, cmd: list[str], timeout: int, file_limit: int | None = None) -> None:
        """Run ffmpeg; raises stopping.Cancelled, after killing it, once the run stops.

        With a budget, no file it writes may exceed `file_limit` bytes.
        """
        if self.budget is not None and file_limit is not None:
            cmd = [sys.executable, "-I", "-S", "-c", _LIMITED, str(file_limit), *cmd]
        try:
            proc = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
            )
        except OSError as exc:
            raise ExtractionError(f"ffmpeg failed: {exc}") from exc
        ends = time.monotonic() + timeout
        try:
            while True:
                try:
                    _, stderr = proc.communicate(timeout=_POLL_SECONDS)
                    break
                except subprocess.TimeoutExpired:
                    if self.stop is not None and self.stop.reason is not None:
                        raise Cancelled(self.stop.reason) from None
                    if time.monotonic() > ends:
                        raise ExtractionError(f"ffmpeg timed out after {timeout} s") from None
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
                # Not communicate(): a process ffmpeg left behind may hold the pipe open.
                if proc.stderr is not None:
                    proc.stderr.close()
        if proc.returncode:
            message = stderr.decode("utf-8", errors="replace").strip()[-500:]
            raise ExtractionError(f"ffmpeg failed: {message or f'exit status {proc.returncode}'}")


def _dir_bytes(directory: Path) -> int:
    total = 0
    for entry in os.scandir(directory):
        with contextlib.suppress(OSError):
            if entry.is_file(follow_symlinks=False):
                total += entry.stat(follow_symlinks=False).st_size
    return total


def _is_jpeg(path: Path) -> bool:
    if path.stat().st_size < 100:
        return False
    with open(path, "rb") as fh:
        return fh.read(2) == b"\xff\xd8"
