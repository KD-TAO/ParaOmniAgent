"""The main Think-Act-Observe loop.

The model starts with only the question and the video's duration and audio
flag. Each round it either calls tools to perceive part of the video or gives
its final answer:

    sample_frames / get_audio / get_clip   perceive media directly
    agent                                  dispatch up to five parallel sub-agents
                                           that report back in text

A turn runs one perception tool or up to five agent calls (see policy.py). A
run can be cancelled between rounds and before a turn's tools run.
"""

from __future__ import annotations

import copy
import logging
import shutil
import string
import threading
import traceback
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import NoReturn

from ..config import AgentConfig, ModelConfig
from ..llm.types import APIError, ChatClient, ChatResult, ToolCall
from ..media.budget import OutputBudget
from ..media.extract import MediaExtractor
from ..media.probe import VideoInfo, probe_video
from ..prompts import QUESTION_STYLES, build_question_prompt, system_prompt, tool_schemas
from ..redact import Redactor
from ..stopping import CANCELLED, TIME_LIMIT, Cancelled, StopToken
from ..storage.base import MediaStore
from ..timecode import format_timecode
from ..tools.executor import ToolExecutor, ToolFailure, visual_params
from ..tools.results import (
    ToolResult,
    audio_result,
    clip_result,
    frames_result,
    notice_result,
    subagent_result,
    turn_messages,
)
from ..tools.schemas import validate_call
from ..trajectory.events import EventLog, Listener
from ..trajectory.public import public_trajectory
from ..trajectory.record import RunRecord
from ..trajectory.writer import RunWriter, make_run_id
from .answer import clean_answer, explicit_choice, infer_choice
from .policy import audio_guard, plan_turn
from .subagent import SubAgentFailure, SubAgentReport, SubAgentRunner

logger = logging.getLogger(__name__)


@dataclass
class RunResult:
    record: RunRecord
    trajectory_path: Path
    messages: list[dict] = field(default_factory=list, repr=False, compare=False)


class _StopRun(Exception):
    """Ends the loop after the round record has been written."""


class OmniAgent:
    def __init__(
        self,
        client: ChatClient,
        store: MediaStore,
        model: ModelConfig,
        config: AgentConfig | None = None,
        listeners: Iterable[Listener] = (),
        redactor: Redactor | None = None,
    ):
        """`redactor` adds rules for what a run may write or show; the API key is
        always removed from events, the trajectory and log messages."""
        self.client = client
        self.store = store
        self.model = model
        self.config = config or AgentConfig()
        self.listeners = list(listeners)
        self.redactor = redactor

    def run(
        self,
        video: str,
        question: str,
        options: Sequence[str] | None = None,
        run_id: str | None = None,
        question_style: str = "free",
        stop: threading.Event | None = None,
        deadline: float | None = None,
        *,
        initial_messages: Sequence[dict] | None = None,
        media_subdir: str | None = None,
        exist_ok: bool = False,
    ) -> RunResult:
        """Answer `question` about `video`; multiple-choice when `options` are given.

        question_style poses a question without options: "free" (the user's text
        as written), or the evaluation templates "open" and "temporal".
        When `initial_messages` is non-empty, `question` is appended as a follow-up
        user message on top of a copy of that history, preserving prior media and
        assistant turns without repeating the system prompt. `media_subdir` places
        newly extracted media under `media/<media_subdir>/` so follow-up turns do
        not overwrite earlier media files.
        Setting `stop` cancels the run, and `deadline` (a time.monotonic() value)
        limits it; either ends it with status "cancelled". Model requests and their
        retries, media extraction retries and sub-agents check both before starting;
        work already in flight finishes, but its result is not used.
        The final "done" event is sent once the trajectory is written. If writing
        fails, the run ends as harness_error and the OSError is raised after "done".
        """
        if question_style not in QUESTION_STYLES:
            raise ValueError(f"question_style must be one of {QUESTION_STYLES}")
        info = probe_video(video)
        limit = self.config.max_output_bytes
        budget = OutputBudget(limit) if limit is not None else None
        writer = RunWriter(
            self.config.output_dir,
            run_id or make_run_id(video, question),
            budget=budget,
            media_subdir=media_subdir,
            exist_ok=exist_ok,
        )
        session = _Session(
            self,
            video,
            info,
            question,
            list(options or []),
            writer,
            question_style,
            StopToken(stop, deadline),
            initial_messages=initial_messages,
        )
        try:
            session.execute()
            return session.finish()
        finally:
            if not self.config.keep_media:
                shutil.rmtree(writer.media_dir, ignore_errors=True)


class _Session:
    """State of a single run."""

    def __init__(
        self,
        agent: OmniAgent,
        video: str,
        info: VideoInfo,
        question: str,
        options: list[str],
        writer: RunWriter,
        question_style: str = "free",
        stop: StopToken | None = None,
        *,
        initial_messages: Sequence[dict] | None = None,
    ):
        self.agent = agent
        self.client = agent.client
        self.model = agent.model
        self.config = agent.config
        self.limits = agent.config.limits
        self.video = video
        self.info = info
        self.question = question
        self.options = options
        # Answer checks: a letter for multiple choice, free text otherwise.
        self.style = "mcq" if options else "open"
        self.question_style = "mcq" if options else question_style
        self.writer = writer
        self.stop = stop or StopToken()
        self.initial_messages = copy.deepcopy(list(initial_messages)) if initial_messages else None
        self.messages: list[dict] = []
        self.redactor = (agent.redactor or Redactor()).with_secret(self.model.api_key)
        self.events = EventLog(agent.listeners, redact=self.redactor)
        self.record = RunRecord(run_id=writer.run_id)
        extractor = MediaExtractor(
            video,
            info,
            writer.media_dir,
            self.limits.max_frames,
            stop=self.stop,
            budget=writer.budget,
        )
        self.executor = ToolExecutor(
            extractor,
            agent.store,
            self.limits,
            writer.dir,
            self.config.tool_retries,
            stop=self.stop,
            redactor=self.redactor,
        )
        self.subagents = SubAgentRunner(
            self.client,
            self.executor,
            self.model,
            info.has_audio,
            self.config.format_retries,
            stop=self.stop,
            redactor=self.redactor,
        )
        self.tools = list(tool_schemas())

    # ── run ──────────────────────────────────────────────────────────────

    def execute(self) -> None:
        if self.initial_messages:
            messages = copy.deepcopy(self.initial_messages)
            messages.append({"role": "user", "content": self.question})
        else:
            user = build_question_prompt(
                self.question_style,
                self.info.duration,
                self.info.has_audio is not False,
                self.question,
                self.options,
            )
            messages = [
                {"role": "system", "content": system_prompt()},
                {"role": "user", "content": user},
            ]
        self.messages = messages
        self.events.emit(
            "meta",
            run_id=self.record.run_id,
            video=self.video,
            duration=self.info.duration,
            duration_hms=format_timecode(self.info.duration),
            has_audio=self.info.has_audio,
            question=self.question,
            options=self.options,
            answer_style=self.style,
            question_style=self.question_style,
            max_rounds=self.config.max_rounds,
            model=self.model.model,
        )
        try:
            self._loop(messages)
        except Exception as exc:
            trace = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            logger.error("harness error\n%s", self.redactor.text(trace))
            self.record.status = "harness_error"
            self.record.error = self.redactor.error(f"{type(exc).__name__}: {exc}")[:2000]
            self.events.emit("error", message=self.record.error[:500])

    def finish(self) -> RunResult:
        """Write the trajectory, then send the one final "done" event.

        What is written is the public projection (see trajectory/public.py): the
        run's status, counts and token usage stay in the returned RunResult.
        """
        done = self.events.prepare("done", record=self.record.to_dict())
        try:
            document = public_trajectory(self.payload())
            path = self.writer.write(self.redactor(document))
        except OSError as exc:
            self.record.status = "harness_error"
            self.record.error = self.redactor.error(f"could not write the trajectory: {exc}")
            self.events.emit("error", message=self.record.error[:500])
            self.events.emit("done", record=self.record.to_dict())
            raise
        self.events.publish(done)
        return RunResult(self.record, path, messages=self.redactor(copy.deepcopy(self.messages)))

    def _loop(self, messages: list[dict]) -> None:
        for round_index in range(self.config.max_rounds):
            number = round_index + 1
            if self.stop.is_set():
                self._cancel(number)
                return
            self.record.rounds = number
            round_record: dict = {"round": number, "think": ""}
            try:
                finished = self._round(messages, number, round_record)
            except _StopRun:
                finished = True
            except Cancelled:
                self._cancel(number, round_record)
                finished = True
            self.record.trajectory.append(round_record)
            self.events.emit("round", record=round_record)
            if finished:
                return
        # A stop that arrived during the last round wins over the round limit.
        if self.stop.is_set():
            self._cancel(self.config.max_rounds)
        else:
            self.record.status = "timeout"

    def _round(self, messages: list[dict], number: int, round_record: dict) -> bool:
        """Run one round. Returns True when the run is over; raises Cancelled when it stops."""
        turn = self._request_turn(messages, round_record)
        round_record["think"] = turn.reasoning.strip()
        self.events.emit("think", round=number, text=round_record["think"])
        if turn.content.strip() and turn.tool_calls:
            # Narration the model wrote alongside its tool calls.
            round_record["content"] = turn.content.strip()
        # A stop that arrived while the turn was shown wins over its answer or tools.
        if self.stop.is_set():
            if turn.tool_calls:
                pending = [{"action": c.name, "arguments": c.arguments} for c in turn.tool_calls]
                round_record["cancelled_calls"] = pending
            self.stop.check()

        if not turn.tool_calls:
            messages.append(turn.to_assistant_message(self.config.keep_reasoning))
            self._finish_with_answer(turn, number, round_record)
            return True

        messages.append(turn.to_assistant_message(self.config.keep_reasoning))
        replies = self._execute_tools(turn.tool_calls, number, round_record)
        ordered = [(call.id, replies[call.id]) for call in turn.tool_calls]
        messages.extend(turn_messages(ordered, self.config.tool_result_layout))
        return False

    # ── model turns ──────────────────────────────────────────────────────

    def _request_turn(self, messages: list[dict], round_record: dict) -> ChatResult:
        """Request one assistant turn, re-requesting malformed ones.

        A malformed turn is not added to the conversation, the trajectory, the
        token counts or the log above debug level; the same request is simply
        sent again. Only the accepted turn is recorded, or, if every attempt is
        malformed, the format_error together with the usage of all attempts.
        """
        attempts: list[ChatResult] = []
        problems: list[str] = []
        total = 1 + self.config.format_retries
        for attempt in range(total):
            self.stop.check()
            try:
                turn = self.client.chat(
                    messages,
                    tools=self.tools,
                    max_tokens=self.model.max_tokens,
                    reasoning_effort=self.model.reasoning_effort,
                    stop=self.stop,
                )
            except APIError as exc:
                # A stop wins over a request that failed with or after it.
                self.stop.check()
                self._fail(round_record, "error", str(exc))
            # A turn that returns after the run stopped is not used, not even an answer.
            self.stop.check()
            problem = _turn_problem(turn)
            if problem is None:
                self._record_usage(round_record, [turn])
                return turn
            attempts.append(turn)
            problems.append(problem)
            logger.debug(
                "round %s: malformed turn, requesting it again (attempt %d/%d)",
                round_record["round"],
                attempt + 1,
                total,
            )
        logger.warning(
            "round %s: malformed turn after %d attempts: %s",
            round_record["round"],
            total,
            problems[-1],
        )
        self._record_usage(round_record, attempts)
        self.record.format_errors.extend(problems)
        round_record["format_errors"] = problems
        self._fail(round_record, "format_error", problems[-1], action="format_error")

    def _record_usage(self, round_record: dict, turns: list[ChatResult]) -> None:
        """Count the usage of `turns`; the round shows the last one's."""
        for turn in turns:
            self.record.tokens.add_main(turn.usage)
        if turns:
            usage = turns[-1].usage
            round_record["prompt_tokens"] = usage.prompt_tokens
            round_record["completion_tokens"] = usage.completion_tokens
            if usage.prompt_details:
                round_record["prompt_tokens_details"] = usage.prompt_details

    def _finish_with_answer(self, turn: ChatResult, number: int, round_record: dict) -> None:
        answer, status = clean_answer(turn.content, turn.truncated, self.style)
        if self.style == "mcq" and status in ("clean", "format_fail"):
            letters = string.ascii_uppercase[: len(self.options)]
            # A long answer is accepted only when it is an explicit statement
            # such as "The correct answer is C."
            if status == "clean":
                self.record.choice = infer_choice(answer, letters)
            else:
                self.record.choice = explicit_choice(answer, letters)
            status = "clean" if self.record.choice else "format_fail"
        self.record.answer = answer
        self.record.status = status
        self.record.shortcut = number == 1
        round_record.update(action="answer", answer=answer)
        self.events.emit(
            "answer", round=number, answer=answer, status=status, choice=self.record.choice
        )

    def _cancel(self, number: int, round_record: dict | None = None) -> None:
        reason = self.stop.reason or CANCELLED
        self.record.status = "cancelled"
        if reason == TIME_LIMIT:
            self.record.error = "the run reached its time limit"
        if round_record is not None:
            round_record["action"] = "cancelled"
        self.events.emit("cancelled", round=number, reason=reason)

    def _fail(
        self, round_record: dict, status: str, message: str, action: str = "error"
    ) -> NoReturn:
        message = self.redactor.error(message)
        self.record.status = status
        self.record.error = message[:2000]
        round_record["action"] = action
        round_record.setdefault("error", message[:2000])
        self.events.emit("error", message=message[:500])
        raise _StopRun

    # ── tools ────────────────────────────────────────────────────────────

    def _execute_tools(
        self, calls: list[ToolCall], number: int, round_record: dict
    ) -> dict[str, ToolResult]:
        plan = plan_turn(calls, self.limits.max_parallel_subagents)
        if plan.rejected:
            round_record.update(
                action="rejected",
                rejected_calls=[{"action": c.name, "arguments": c.arguments} for c in calls],
                reminder=plan.rejection,
            )
            self.events.emit(
                "turn_rejected",
                round=number,
                actions=[c.name for c in calls],
                reason=plan.rejection,
            )
            return {call.id: notice_result(plan.rejection) for call in calls}
        if plan.agent_calls:
            return self._run_agents(plan.agent_calls, number, round_record)
        call = plan.direct_call
        assert call is not None
        return {call.id: self._run_direct(call, number, round_record)}

    def _run_direct(self, call: ToolCall, number: int, round_record: dict) -> ToolResult:
        self.record.tool_calls.append(call.name)
        guard = audio_guard(call.name, self.info.has_audio)
        if guard:
            round_record.update(action=call.name, arguments=call.arguments, blocked=guard)
            self.events.emit("tool_blocked", round=number, action=call.name, reason=guard)
            return notice_result(guard)

        window = self.executor.window(call.name, call.arguments)
        params = {k: v for k, v in call.arguments.items() if k not in ("start", "end")}
        round_record.update(action=call.name, range=window.label, params=params)
        self.events.emit(
            "tool_start",
            round=number,
            action=call.name,
            range=window.label,
            start_sec=window.start,
            end_sec=window.end,
            params=params,
        )
        try:
            perception = self.executor.perceive(call.name, call.arguments, number, window=window)
        except ToolFailure as exc:
            self.stop.check()
            self._fail(round_record, "error", str(exc))
        round_record["media"] = perception.record
        n_frames = perception.record.get("frames")
        self.events.emit(
            "tool_result",
            round=number,
            action=call.name,
            range=window.label,
            n_frames=n_frames,
            media=perception.record,
        )
        if call.name == "sample_frames":
            return frames_result(window.start, window.end, perception.parts, n_frames)
        if call.name == "get_audio":
            return audio_result(window.start, window.end, perception.parts)
        return clip_result(window.start, window.end, perception.parts)

    def _run_agents(
        self, calls: list[ToolCall], number: int, round_record: dict
    ) -> dict[str, ToolResult]:
        self.record.sub_agent_count += len(calls)
        self.record.tool_calls += ["agent"] * len(calls)
        round_record.update(action="agent", agent_calls=[])
        self.events.emit(
            "agent_start",
            round=number,
            calls=[_describe_agent_call(i + 1, call.arguments) for i, call in enumerate(calls)],
        )

        reports: list[SubAgentReport] = []
        failure: Exception | None = None
        with ThreadPoolExecutor(max_workers=len(calls)) as pool:
            futures = {
                pool.submit(self.subagents.run, call.arguments, i + 1, number): call
                for i, call in enumerate(calls)
            }
            for future in as_completed(futures):
                try:
                    report = future.result()
                except (SubAgentFailure, Cancelled) as exc:
                    failure = failure if isinstance(failure, Cancelled) else exc
                    continue
                reports.append(report)
                self.events.emit(
                    "agent_done",
                    round=number,
                    index=report.index,
                    subagent_type=report.subagent_type,
                    range=report.range,
                    text=report.text,
                    prompt_tokens=report.prompt_tokens,
                    completion_tokens=report.completion_tokens,
                    media=report.media,
                    incomplete=report.incomplete,
                )

        reports.sort(key=lambda r: r.index)
        for report in reports:
            if not report.blocked:
                self.record.tokens.add_sub(report.prompt_tokens, report.completion_tokens)
            args = calls[report.index - 1].arguments
            round_record["agent_calls"].append(
                _describe_agent_call(report.index, args)
                | {"range": report.range, "response": report.text, "media": report.media}
                | {k: v for k, v in asdict(report).items() if k.endswith("_tokens")}
                | ({"incomplete": report.incomplete} if report.incomplete else {})
            )
        # A stop wins over a sub-agent failure that came with or after it.
        self.stop.check()
        if failure is not None:
            self._fail(round_record, "error", str(failure))

        return {
            calls[r.index - 1].id: subagent_result(r.index, r.subagent_type, r.start, r.end, r.text)
            for r in reports
        }

    # ── output ───────────────────────────────────────────────────────────

    def payload(self) -> dict:
        return {
            "id": self.record.run_id,
            "video": str(Path(self.video).resolve()),
            "question": self.question,
            "options": self.options,
            "answer_style": self.style,
            "question_style": self.question_style,
            "duration": self.info.duration,
            "duration_hms": format_timecode(self.info.duration),
            "has_audio": self.info.has_audio,
            "record": self.record.to_dict(),
        }


def _turn_problem(turn: ChatResult) -> str | None:
    """Why a turn cannot be used, or None if it is well-formed."""
    if turn.tool_calls:
        # Cut off by max_tokens: the calls may be incomplete even if they parse.
        if turn.truncated:
            return "tool call turn truncated by max_tokens"
        for call in turn.tool_calls:
            problem = validate_call(call)
            if problem:
                return problem
        return None
    if not turn.content.strip():
        return "response truncated before an answer" if turn.truncated else "empty response"
    return None


def _describe_agent_call(index: int, args: dict) -> dict:
    described = {
        "index": index,
        "subagent_type": args.get("subagent_type", "sample_frames"),
        "range": f"{args.get('start', '')}-{args.get('end', '')}",
        "description": args.get("description", ""),
        "prompt": args.get("prompt", ""),
    }
    if described["subagent_type"] in ("sample_frames", "get_clip"):
        described["fps"], described["resolution"] = visual_params(args)
    return described
