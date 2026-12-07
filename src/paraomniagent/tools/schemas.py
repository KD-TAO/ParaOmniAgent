"""Tool names and argument validation.

The model receives the schemas through the API, but nothing guarantees it
follows them. A call that fails validation is treated as a malformed turn and
re-requested, rather than executed with guessed arguments. Arguments are
checked against the schemas the model was given: required parameters, types
and enums.
"""

from __future__ import annotations

import math
from functools import cache

from ..llm.types import ToolCall
from ..prompts import tool_schemas
from ..timecode import parse_timecode

DIRECT_TOOLS = ("sample_frames", "get_audio", "get_clip")
AGENT_TOOL = "agent"
TOOL_NAMES = (*DIRECT_TOOLS, AGENT_TOOL)

# Structured parameters must be a single clean value.
_SINGLE_LINE = ("start", "end", "fps", "resolution", "subagent_type")


@cache
def _parameters() -> dict[str, dict]:
    """JSON schema of each tool's arguments, as sent to the model."""
    return {tool["function"]["name"]: tool["function"]["parameters"] for tool in tool_schemas()}


def validate_call(call: ToolCall) -> str | None:
    """Return an error message, or None if the call can be executed.

    Numeric strings for `fps` are converted in place, since models often quote numbers.
    """
    if call.parse_error:
        return f"{call.name or '<unnamed>'}: {call.parse_error}"
    if call.name not in TOOL_NAMES:
        return f"unknown tool: {call.name!r}"
    args = call.arguments
    schema = _parameters()[call.name]
    for key in schema.get("required", ()):
        if key not in args:
            return f"{call.name}: missing required parameter {key!r}"
    for key, spec in schema["properties"].items():
        if key not in args:
            continue
        value = args[key]
        if spec.get("type") == "string" and not isinstance(value, str):
            return f"{call.name}: parameter {key!r} must be a string, got {value!r}"
        if "enum" in spec and value not in spec["enum"]:
            return f"{call.name}: invalid {key} {value!r}, expected one of {spec['enum']}"
    for key in _SINGLE_LINE:
        if key in args and "\n" in str(args[key]):
            return f"{call.name}: parameter {key!r} must be a single line"
    for key in ("start", "end"):
        if key in args and _seconds(args[key]) is None:
            return f"{call.name}: invalid {key} {args[key]!r}, expected H:MM:SS"
    if "fps" in args:
        fps = _number(args["fps"])
        if fps is None:
            return f"{call.name}: invalid fps {args['fps']!r}"
        if not math.isfinite(fps) or fps <= 0:
            return f"{call.name}: fps must be a positive number, got {args['fps']!r}"
        args["fps"] = fps
    return None


def _seconds(value: str) -> float | None:
    """A timestamp as finite seconds; None if malformed or too large to convert."""
    try:
        seconds = parse_timecode(value)
    except (ValueError, OverflowError):  # ValueError also for an over-long hours field
        return None
    return seconds if math.isfinite(seconds) else None


def _number(value: object) -> float | None:
    """A JSON number or numeric string as float; None for anything else."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float, str)):
        try:
            return float(value)
        except (ValueError, OverflowError):  # OverflowError: an int beyond float range
            return None
    return None
