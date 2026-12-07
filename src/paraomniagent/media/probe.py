"""Read basic facts about a video with ffprobe."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass


@dataclass
class VideoInfo:
    duration: float
    # None when the probe failed: unknown audio must never be treated as silence.
    has_audio: bool | None
    width: int = 0
    height: int = 0
    # Average frame rate of the video stream; 0 when unknown.
    fps: float = 0.0


class ProbeError(RuntimeError):
    pass


def probe_command(path: str) -> list[str]:
    return [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,width,height,avg_frame_rate",
        "-of",
        "json",
        path,
    ]


def probe_video(path: str) -> VideoInfo:
    try:
        result = subprocess.run(
            probe_command(path), capture_output=True, text=True, timeout=60, check=True
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ProbeError(f"ffprobe failed on {path}: {exc}") from exc
    return parse_probe(result.stdout, path)


def parse_probe(output: str, path: str) -> VideoInfo:
    """VideoInfo from ffprobe's JSON output for `path`."""
    try:
        info = json.loads(output or "{}")
    except json.JSONDecodeError as exc:
        raise ProbeError(f"ffprobe failed on {path}: {exc}") from exc
    try:
        duration = float(info["format"]["duration"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ProbeError(f"cannot read the duration of {path}") from exc
    if not isinstance(info, dict):
        raise ProbeError(f"cannot read the duration of {path}")

    streams = info.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    return VideoInfo(
        duration=duration,
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
        width=int(video.get("width") or 0),
        height=int(video.get("height") or 0),
        fps=_frame_rate(video.get("avg_frame_rate")),
    )


def _frame_rate(value: str | None) -> float:
    """Parse ffprobe's "30000/1001" form."""
    try:
        num, _, den = (value or "").partition("/")
        rate = float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        return 0.0
    return rate if rate > 0 else 0.0
