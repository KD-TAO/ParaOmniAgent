"""Client for DashScope's OpenAI-compatible Chat Completions endpoint.

Uses plain httpx with server-sent events rather than the OpenAI SDK so that
the request carries the `X-DashScope-OssResourceResolve` header that makes
temporary `oss://` media URLs resolvable.
"""

from __future__ import annotations

import json
import logging
import random
import time
from typing import Any

import httpx

from ..config import ModelConfig
from ..redact import REDACTED
from ..stopping import StopToken
from .types import APIError, ChatResult, ToolCall, Usage

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}
# Terminal finish_reason values of the OpenAI-compatible protocol.
_FINISH_REASONS = {"stop", "length", "tool_calls", "content_filter", "function_call"}
# What one response may make the client hold or wait for. A line of the event
# stream, the whole stream and an error body are each capped, and no more of an
# error body is read once _ERROR_READ_SECONDS (or the request's own time) have
# passed, checked as its data arrives; the status code already says enough.
MAX_LINE_BYTES = 1 << 20
MAX_STREAM_BYTES = 64 << 20
MAX_ERROR_BYTES = 64 << 10
_ERROR_READ_SECONDS = 10.0


class _RetryableError(RuntimeError):
    pass


class _IncompleteStream(_RetryableError):
    """The stream ended before a finish_reason, or a chunk could not be decoded."""


class DashScopeClient:
    """Streaming chat client. Thread-safe; sub-agents share one instance."""

    def __init__(self, config: ModelConfig, http: httpx.Client | None = None):
        if not config.api_key:
            raise ValueError("DASHSCOPE_API_KEY is not set")
        self.config = config
        self._http = http or httpx.Client(
            timeout=httpx.Timeout(config.timeout, connect=30.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=8),
        )

    def close(self) -> None:
        self._http.close()

    def chat(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        stop: StopToken | None = None,
    ) -> ChatResult:
        payload = self._payload(messages, tools, max_tokens, reasoning_effort)
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries):
            if stop is not None:
                stop.check()
            try:
                return self._stream(payload, stop)
            except (_RetryableError, httpx.TransportError) as exc:
                if stop is not None:
                    # A request cut short by a stop is not retried.
                    stop.check()
                last_error = exc
                if attempt == self.config.max_retries - 1:
                    break
                wait = _backoff(attempt)
                logger.info(
                    "request failed (attempt %d/%d), retrying in %.1fs: %s",
                    attempt + 1,
                    self.config.max_retries,
                    wait,
                    self._redact(str(exc)),
                )
                if stop is None:
                    time.sleep(wait)
                else:
                    stop.sleep(wait)
        raise APIError(f"request failed after {self.config.max_retries} attempts: {last_error}")

    def _redact(self, text: str) -> str:
        return text.replace(self.config.api_key, REDACTED)

    def _payload(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        max_tokens: int | None,
        reasoning_effort: str | None,
    ) -> dict[str, Any]:
        cfg = self.config
        payload: dict[str, Any] = {
            "model": cfg.model,
            "messages": messages,
            "modalities": ["text"],
            "max_tokens": max_tokens or cfg.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            payload["tools"] = tools
            payload["parallel_tool_calls"] = True
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        for key in ("temperature", "top_p", "seed"):
            value = getattr(cfg, key)
            if value is not None:
                payload[key] = value
        return payload

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
            "X-DashScope-OssResourceResolve": "enable",
        }

    def _stream(self, payload: dict[str, Any], stop: StopToken | None = None) -> ChatResult:
        """One request.

        `ModelConfig.timeout` (shortened to the run's deadline) bounds each phase
        of it: waiting for a pooled connection, connecting, sending, and every
        wait for data. A response whose data keeps arriving is abandoned once
        that long has passed since the request began, which is checked as the
        data arrives. The web demo's hard deadline is its run process's.
        """
        url = f"{self.config.base_url}/chat/completions"
        seconds = self.config.timeout if stop is None else stop.bound(self.config.timeout)
        timeout = httpx.Timeout(seconds, connect=min(30.0, seconds))
        ends = time.monotonic() + seconds
        with self._http.stream(
            "POST", url, json=payload, headers=self._headers(), timeout=timeout
        ) as response:
            if response.status_code != 200:
                _raise_for_status(response.status_code, _error_body(response, stop, ends))
            return _collect_stream(_lines(response.iter_bytes(), stop, ends))


def _lines(chunks, stop: StopToken | None, ends: float):
    """The stream's lines, decoded; abandoned as soon as the run stops or `ends` passes.

    Every chunk is checked, so a stream that trickles in without line breaks is
    abandoned too. A line over MAX_LINE_BYTES or a stream over MAX_STREAM_BYTES
    is treated as an incomplete stream.
    """
    pending = bytearray()
    total = 0
    for chunk in chunks:
        if stop is not None:
            stop.check()
        if time.monotonic() > ends:
            raise _RetryableError("the response took longer than the request timeout")
        total += len(chunk)
        if total > MAX_STREAM_BYTES:
            raise _IncompleteStream("the stream is larger than the client accepts")
        searched = len(pending)
        pending += chunk
        while (end := pending.find(b"\n", searched)) >= 0:
            if end > MAX_LINE_BYTES:
                raise _IncompleteStream("a line of the stream is longer than the client accepts")
            yield _decode_line(bytes(pending[:end]))
            del pending[: end + 1]
            searched = 0
        if len(pending) > MAX_LINE_BYTES:
            raise _IncompleteStream("a line of the stream is longer than the client accepts")
    if pending:
        yield _decode_line(bytes(pending))


def _decode_line(raw: bytes) -> str:
    try:
        return raw.rstrip(b"\r").decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _IncompleteStream("the stream is not valid UTF-8") from exc


def _error_body(response: httpx.Response, stop: StopToken | None, ends: float) -> str:
    """The start of an error response: at most MAX_ERROR_BYTES, and nothing that arrives
    after `ends` or after _ERROR_READ_SECONDS. A server that falls silent is waited
    for one read timeout, as in any response."""
    body = bytearray()
    ends = min(ends, time.monotonic() + _ERROR_READ_SECONDS)
    try:
        for chunk in response.iter_bytes():
            if stop is not None:
                stop.check()
            if time.monotonic() > ends:
                break
            body += chunk[: MAX_ERROR_BYTES - len(body)]
            if len(body) >= MAX_ERROR_BYTES:
                break
    except httpx.TransportError:
        pass  # cut off, e.g. at the deadline; the status code is what matters
    return body.decode("utf-8", errors="replace")


def _collect_stream(lines) -> ChatResult:
    """Fold server-sent chunks into one ChatResult.

    A turn is complete only once a choice reports its finish_reason. A stream
    that ends before that, or that carries a chunk which cannot be decoded or
    does not have the protocol's structure, may have lost content or tool-call
    arguments; it raises a retryable error instead of being returned as a
    finished turn.
    """
    content: list[str] = []
    reasoning: list[str] = []
    calls: dict[int, dict[str, str]] = {}
    usage = Usage()
    finish_reason = None
    for line in lines:
        if not line.startswith("data:"):
            continue
        data = line[len("data:") :].strip()
        if not data or data == "[DONE]":
            continue
        try:
            chunk = json.loads(data)
        except ValueError as exc:  # also an integer literal too long to convert
            raise _IncompleteStream(f"undecodable chunk: {data[:200]}") from exc
        if not isinstance(chunk, dict):
            raise _IncompleteStream(f"unexpected chunk: {data[:200]}")
        if "error" in chunk:
            _raise_for_status(None, json.dumps(chunk["error"], ensure_ascii=False))
        raw_usage = _field(chunk, "usage", dict)
        if raw_usage:
            usage = _usage(raw_usage)
        # The final usage-only chunk has an empty choices list.
        for choice in _field(chunk, "choices", list) or []:
            if not isinstance(choice, dict):
                raise _IncompleteStream(f"malformed chunk: choice is {type(choice).__name__}")
            reason = _field(choice, "finish_reason", str)
            # "" and the string "null" (how DashScope's native API marks a
            # running choice) mean not finished yet; any other value must be one
            # of the protocol's terminal reasons, exactly.
            if reason in _FINISH_REASONS:
                finish_reason = reason
            elif reason not in (None, "", "null"):
                raise _IncompleteStream(f"malformed chunk: unknown finish_reason {reason!r}")
            delta = _field(choice, "delta", dict) or {}
            text = _field(delta, "content", str)
            if text:
                content.append(text)
            thought = _field(delta, "reasoning_content", str)
            if thought:
                reasoning.append(thought)
            # Tool calls arrive as fragments keyed by index; arguments are
            # concatenated across chunks.
            for fragment in _field(delta, "tool_calls", list) or []:
                if not isinstance(fragment, dict):
                    raise _IncompleteStream(
                        f"malformed chunk: tool call is {type(fragment).__name__}"
                    )
                index = _field(fragment, "index", int) or 0
                slot = calls.setdefault(index, {"id": "", "name": "", "args": ""})
                call_id = _field(fragment, "id", str)
                if call_id:
                    slot["id"] = call_id
                function = _field(fragment, "function", dict) or {}
                name = _field(function, "name", str)
                if name:
                    slot["name"] = name
                arguments = _field(function, "arguments", str)
                if arguments:
                    slot["args"] += arguments
    if finish_reason is None:
        raise _IncompleteStream("stream ended before a finish_reason was received")
    if not usage.reported:
        logger.debug("stream ended without usage; token counts for this turn are 0")
    tool_calls = [
        ToolCall.from_raw(slot["id"] or f"call_{index}", slot["name"], slot["args"])
        for index, slot in sorted(calls.items())
    ]
    return ChatResult(
        content="".join(content),
        reasoning="".join(reasoning),
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        usage=usage,
    )


def _field(container: dict, key: str, kind: type) -> Any:
    """container[key], which must be absent, null or a `kind`; else the chunk is malformed."""
    value = container.get(key)
    if value is None:
        return None
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise _IncompleteStream(
            f"malformed chunk: {key!r} is {type(value).__name__}, expected {kind.__name__}"
        )
    return value


def _usage(raw: dict) -> Usage:
    details = _field(raw, "completion_tokens_details", dict) or {}
    prompt_details = _field(raw, "prompt_tokens_details", dict) or {}
    return Usage(
        prompt_tokens=_field(raw, "prompt_tokens", int) or 0,
        completion_tokens=_field(raw, "completion_tokens", int) or 0,
        reasoning_tokens=_field(details, "reasoning_tokens", int) or 0,
        prompt_details={k: v for k, v in prompt_details.items() if isinstance(v, int)},
        reported=True,
    )


def _raise_for_status(status: int | None, body: str) -> None:
    message = f"HTTP {status}: {body[:2000]}" if status else f"stream error: {body[:2000]}"
    if status is None or status in _RETRYABLE_STATUS:
        # In-stream errors carry no status code. They are usually throttling or
        # server faults, so they are retried like 429/5xx.
        raise _RetryableError(message)
    raise APIError(message, status_code=status)


def _backoff(attempt: int, base: float = 2.0, cap: float = 60.0) -> float:
    # Full jitter, so parallel sub-agents do not retry in lockstep.
    return random.uniform(0, min(cap, base * (2**attempt)))
