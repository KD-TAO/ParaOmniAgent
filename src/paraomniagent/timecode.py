"""Conversions between seconds and the H:MM:SS strings the agent speaks."""

from __future__ import annotations

import re

# H:MM:SS, HH:MM:SS or M:SS, optionally with fractional seconds.
_TIMECODE_RE = re.compile(r"^\d+(?::\d{1,2}){1,2}(?:\.\d+)?$")


def is_timecode(value: str) -> bool:
    """Whether `value` is a well-formed M:SS or H:MM:SS timestamp."""
    return bool(_TIMECODE_RE.match(value.strip()))


def parse_timecode(value: str) -> float:
    """Parse M:SS or H:MM:SS into seconds. Raises ValueError on malformed input."""
    text = value.strip()
    if not is_timecode(text):
        raise ValueError(f"invalid timestamp: {value!r}")
    parts = text.split(":")
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])


def format_timecode(seconds: float) -> str:
    """Format seconds as H:MM:SS, the form used throughout the prompts."""
    total = int(seconds)
    return f"{total // 3600}:{(total % 3600) // 60:02d}:{total % 60:02d}"
