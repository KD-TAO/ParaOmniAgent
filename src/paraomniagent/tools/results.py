"""Turn extracted media into Chat Completions content parts.

Layout follows the training format: a bracketed header such as
`[sample_frames: 0:01:00-0:02:00 | 32 frames]`, then the media. Each frame is
preceded by its absolute timestamp in the `<X.X seconds>` form. The endpoint's
chat template wraps tool messages in `<tool_response>` tags, so tool message
content does not include them. Media carried in a user message is wrapped
explicitly (see `turn_messages`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from ..media.extract import Frame
from ..timecode import format_timecode


def text_part(text: str) -> dict:
    return {"type": "text", "text": text}


def image_part(url: str) -> dict:
    return {"type": "image_url", "image_url": {"url": url}}


def audio_part(url: str, fmt: str = "wav") -> dict:
    return {"type": "input_audio", "input_audio": {"data": url, "format": fmt}}


def video_part(url: str, **params: float | int | None) -> dict:
    """A video file part. Processing parameters (fps, max_frames, max_pixels,
    total_pixels) go next to `video_url`; inside it they are ignored."""
    part: dict = {"type": "video_url", "video_url": {"url": url}}
    part.update({k: v for k, v in params.items() if v is not None})
    return part


def frame_parts(frames: Sequence[Frame], urls: Sequence[str]) -> list[dict]:
    parts: list[dict] = []
    for frame, url in zip(frames, urls, strict=True):
        parts.append(text_part(f"<{frame.seconds:.1f} seconds>"))
        parts.append(image_part(url))
    return parts


def merge_text(parts: Sequence[dict]) -> list[dict]:
    """Join adjacent text parts, so headers and timestamps form one block."""
    merged: list[dict] = []
    for part in parts:
        if part["type"] == "text" and merged and merged[-1]["type"] == "text":
            merged[-1] = text_part(merged[-1]["text"] + part["text"])
        else:
            merged.append(part)
    return merged


def window_label(tool: str, start: float, end: float) -> str:
    return f"{tool}: {format_timecode(start)}-{format_timecode(end)}"


@dataclass
class ToolResult:
    """What one tool call returns to the model."""

    header: str
    parts: list[dict] = field(default_factory=list)

    def content(self) -> str | list[dict]:
        if not self.parts:
            return self.header
        return merge_text([text_part(self.header + "\n"), *self.parts])


def frames_result(start: float, end: float, parts: list[dict], n_frames: int) -> ToolResult:
    return ToolResult(f"[{window_label('sample_frames', start, end)} | {n_frames} frames]", parts)


def audio_result(start: float, end: float, parts: list[dict]) -> ToolResult:
    return ToolResult(f"[{window_label('get_audio', start, end)}]", parts)


def clip_result(start: float, end: float, parts: list[dict]) -> ToolResult:
    return ToolResult(f"[{window_label('get_clip', start, end)}]", parts)


def subagent_result(
    index: int, subagent_type: str, start: str, end: str, report: str
) -> ToolResult:
    return ToolResult(f"[Sub-agent {index} {subagent_type} {start}-{end}]:\n{report}")


def notice_result(message: str) -> ToolResult:
    return ToolResult(message)


# Part types that keep their meaning inside a role="tool" message. A video
# file there is still billed for its frames, but its audio track is dropped.
TOOL_MESSAGE_PART_TYPES = {"text", "image_url", "input_audio"}


def turn_messages(results: Sequence[tuple[str, ToolResult]], layout: str) -> list[dict]:
    """Messages answering every tool call of one assistant turn.

    The API requires one role="tool" message per tool_call_id, directly after
    the assistant turn. Media that cannot live in a tool message (video files
    under the "tool" layout, all media under "tool+user") follows in user
    messages after all tool messages.

    Such a user message is wrapped in <tool_response> tags, as in the training
    format. Without them the chat template treats it as a new query and drops
    the reasoning of every earlier round from the context.
    """
    messages: list[dict] = []
    deferred: list[dict] = []
    for call_id, result in results:
        allowed = TOOL_MESSAGE_PART_TYPES if layout == "tool" else {"text"}
        if all(part["type"] in allowed for part in result.parts):
            messages.append({"role": "tool", "tool_call_id": call_id, "content": result.content()})
            continue
        messages.append({"role": "tool", "tool_call_id": call_id, "content": result.header})
        wrapped = [
            text_part(f"<tool_response>\n{result.header}\n"),
            *result.parts,
            text_part("\n</tool_response>"),
        ]
        deferred.append({"role": "user", "content": merge_text(wrapped)})
    return messages + deferred
