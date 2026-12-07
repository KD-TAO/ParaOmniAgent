"""Sub-agents: single-turn perception reporters.

The main agent dispatches a sub-agent with a task, a time window and a
perception tool. The sub-agent sees the media, the main agent only gets its
text report back. That keeps raw media out of the main context.

The sub-agent's reasoning never reaches the main agent: reasoning_content is
dropped and <think> blocks are stripped from the reply. A reply that was cut
off, or has no text left after stripping, is requested again; if none of the
attempts yields a complete report, the main agent is told that nothing was
observed instead of receiving a partial one.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from ..config import ModelConfig
from ..llm.types import ChatClient, ChatResult
from ..prompts import build_subagent_header, subagent_system_prompt
from ..redact import Redactor
from ..stopping import Cancelled, StopToken
from ..timecode import format_timecode
from ..tools.executor import ToolExecutor, ToolFailure
from ..tools.results import text_part
from ..tools.schemas import DIRECT_TOOLS
from .policy import audio_guard

logger = logging.getLogger(__name__)

_THINK_TAG_RE = re.compile(r"<(/?)think>", re.IGNORECASE)
INCOMPLETE_REPORT = (
    "[Error: the sub-agent returned no complete report ({reason}). Nothing in "
    "{start}-{end} was observed; perceive this range again.]"
)


@dataclass
class SubAgentReport:
    index: int
    subagent_type: str
    start: str
    end: str
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    media: dict = field(default_factory=dict)
    # Set when the call was refused before any media was extracted.
    blocked: bool = False
    # Why no attempt produced a complete report; None for a normal report.
    incomplete: str | None = None

    @property
    def range(self) -> str:
        return f"{self.start}-{self.end}"


class SubAgentFailure(RuntimeError):
    """A sub-agent request failed after the client's retries."""


def strip_thinking(content: str) -> tuple[str, bool]:
    """The text outside <think> blocks, and whether a block was left open.

    Tags match in any case and may nest. A stray </think> means the opening tag
    was part of the prompt, so everything before it is reasoning.
    """
    kept: list[str] = []
    depth = 0
    pos = 0
    for tag in _THINK_TAG_RE.finditer(content):
        if depth == 0:
            kept.append(content[pos : tag.start()])
        if not tag.group(1):
            depth += 1
        elif depth:
            depth -= 1
        else:
            kept.clear()
        pos = tag.end()
    if depth:
        return "".join(kept), True
    kept.append(content[pos:])
    return "".join(kept), False


def final_report(result: ChatResult) -> tuple[str, str | None]:
    """The reply with all reasoning removed, and why it is unusable (None if usable)."""
    text, unclosed = strip_thinking(result.content or "")
    text = text.strip()
    if result.truncated:
        return text, "output truncated by max_tokens"
    if unclosed:
        return text, "reasoning was not closed"
    if not text:
        return text, "no text after reasoning"
    return text, None


class SubAgentRunner:
    def __init__(
        self,
        client: ChatClient,
        executor: ToolExecutor,
        model: ModelConfig,
        has_audio: bool | None,
        retries: int = 3,
        stop: StopToken | None = None,
        redactor: Redactor | None = None,
    ):
        self.client = client
        self.executor = executor
        self.model = model
        self.has_audio = has_audio
        # Re-requests of a reply that is not a complete report.
        self.retries = max(0, retries)
        self.stop = stop
        self.redactor = redactor or Redactor()

    def run(self, args: dict, index: int, round_number: int) -> SubAgentReport:
        """Perceive and report. Raises stopping.Cancelled once the run stops."""
        subagent_type = args.get("subagent_type", "sample_frames")
        if subagent_type not in DIRECT_TOOLS:
            # Without this check a typo would reach the model with no media, and
            # its "content not observed" reply would look like a genuine miss.
            return SubAgentReport(
                index,
                str(subagent_type),
                str(args.get("start", "")),
                str(args.get("end", "")),
                f"[Error: unknown subagent_type {subagent_type!r}. Use exactly one of: "
                f"{', '.join(DIRECT_TOOLS)}. No media was inspected; reissue this call.]",
                blocked=True,
            )

        window = self.executor.window(subagent_type, args)
        start, end = format_timecode(window.start), format_timecode(window.end)
        guard = audio_guard(subagent_type, self.has_audio)
        if guard:
            return SubAgentReport(index, subagent_type, start, end, guard, blocked=True)

        try:
            perception = self.executor.perceive(
                subagent_type,
                args,
                round_number,
                label=f"sub{index}_{subagent_type}",
                window=window,
            )
        except ToolFailure as exc:
            logger.error("sub-agent %d: %s", index, self.redactor.text(str(exc)))
            return SubAgentReport(
                index,
                subagent_type,
                start,
                end,
                f"[Error: {subagent_type} failed for {start}-{end}]",
            )

        task = args.get("prompt") or "Analyze the media content."
        duration_hms = format_timecode(self.executor.duration)
        header = build_subagent_header(subagent_type, start, end, duration_hms, task)
        messages = [
            {"role": "system", "content": subagent_system_prompt()},
            {"role": "user", "content": [text_part(header), *perception.parts]},
        ]
        prompt_tokens = completion_tokens = 0
        total = 1 + self.retries
        for attempt in range(total):
            if self.stop is not None:
                self.stop.check()
            try:
                result = self.client.chat(
                    messages,
                    max_tokens=self.model.sub_max_tokens,
                    reasoning_effort=self.model.sub_reasoning_effort,
                    stop=self.stop,
                )
            except Cancelled:
                raise
            except Exception as exc:
                raise SubAgentFailure(f"sub-agent {index} request failed: {exc}") from exc
            if self.stop is not None:
                # A reply that arrives after the run stopped is not used.
                self.stop.check()
            prompt_tokens += result.usage.prompt_tokens
            completion_tokens += result.usage.completion_tokens
            text, problem = final_report(result)
            if problem is None:
                break
            log = logger.info if attempt + 1 < total else logger.warning
            log(
                "sub-agent %d: unusable reply (attempt %d/%d): %s",
                index,
                attempt + 1,
                total,
                problem,
            )
        else:
            text = INCOMPLETE_REPORT.format(reason=problem, start=start, end=end)
        return SubAgentReport(
            index,
            subagent_type,
            start,
            end,
            text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            media=perception.record,
            incomplete=problem,
        )
