"""Model-agnostic types exchanged between the agent loop and an LLM client."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    """One structured function call returned by the model."""

    id: str
    name: str
    raw_arguments: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    # Set when raw_arguments is not a JSON object.
    parse_error: str | None = None

    @classmethod
    def from_raw(cls, id: str, name: str, raw_arguments: str) -> ToolCall:
        call = cls(id=id, name=name, raw_arguments=raw_arguments or "")
        try:
            parsed = json.loads(call.raw_arguments or "{}")
        except json.JSONDecodeError as exc:
            call.parse_error = f"arguments are not valid JSON: {exc.msg}"
            return call
        except ValueError:  # an integer literal too long to convert
            call.parse_error = "arguments are not valid JSON: number too long"
            return call
        if not isinstance(parsed, dict):
            call.parse_error = "arguments must be a JSON object"
            return call
        call.arguments = parsed
        return call

    def to_message_part(self) -> dict:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.raw_arguments},
        }


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    # Per-modality input tokens as reported, e.g. text/image/audio/video_tokens.
    prompt_details: dict[str, int] = field(default_factory=dict)
    reported: bool = False


@dataclass
class ChatResult:
    """A complete (streamed) assistant turn."""

    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: Usage = field(default_factory=Usage)

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"

    def to_assistant_message(self, keep_reasoning: bool = True) -> dict:
        message: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [call.to_message_part() for call in self.tool_calls]
        if keep_reasoning and self.reasoning:
            message["reasoning_content"] = self.reasoning
        return message


class APIError(RuntimeError):
    """A request failed and should not be retried (e.g. 400 or context overflow)."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class ChatClient(Protocol):
    """What the agent loop needs from a model endpoint.

    `stop`, when given, is a StopToken: a client must not start a request or a
    retry once it is set, and raises stopping.Cancelled instead.
    """

    def chat(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        stop: Any = None,
    ) -> ChatResult: ...
