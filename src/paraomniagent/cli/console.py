"""Live terminal rendering of agent events, and where the run was saved.

The output adapts to the current terminal width by default. The main agent's
thinking is hidden unless ``show_thinking=True``, and sub-agent replies are
previewed in at most two lines. There is no closing summary of counts or token
usage: those stay in RunResult.record.
"""

from __future__ import annotations

import os
import re
import shutil
import string
import sys
import textwrap
import threading
import time
from typing import TextIO

from ..trajectory.record import RunRecord

_SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_SPINNER_INTERVAL = 0.1
_CLEAR_LINE = "\r\x1b[2K"

_SGR = {
    "dim": "2",
    "bold": "1",
    "red": "31",
    "green": "32",
    "yellow": "33",
    "blue": "34",
    "magenta": "35",
    "cyan": "36",
}
_TOOL_COLORS = {
    "sample_frames": "green",
    "get_audio": "yellow",
    "get_clip": "cyan",
    "agent": "magenta",
}

_INLINE_RE = re.compile(r"`([^`\n]+)`|\*\*(?=\S)(.+?)(?<=\S)\*\*")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.*)$")
_ORDERED_RE = re.compile(r"^(\s*)(\d+[.)])\s+(.*)$")
_BULLET_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")


def _parse_inline(text: str, default_kind: str = "plain") -> list[tuple[str, str]]:
    """Split inline Markdown (``code`` and ``**bold**``) into ``(kind, text)`` spans."""
    segments: list[tuple[str, str]] = []
    pos = 0
    for match in _INLINE_RE.finditer(text):
        if match.start() > pos:
            segments.append((default_kind, text[pos : match.start()]))
        if match.group(1) is not None:
            segments.append(("code", match.group(1)))
        else:
            segments.append(("bold", match.group(2)))
        pos = match.end()
    if pos < len(text):
        segments.append((default_kind, text[pos:]))
    return segments


def _split_word(word: list[tuple[str, str]], limit: int) -> list[list[tuple[str, str]]]:
    """Break a single styled word whose visible length exceeds ``limit``."""
    if sum(len(piece) for _, piece in word) <= limit:
        return [word]
    chunks: list[list[tuple[str, str]]] = []
    current: list[tuple[str, str]] = []
    used = 0
    for kind, text in word:
        idx = 0
        while idx < len(text):
            room = limit - used
            piece = text[idx : idx + room]
            current.append((kind, piece))
            used += len(piece)
            idx += len(piece)
            if used >= limit:
                chunks.append(current)
                current = []
                used = 0
    if current:
        chunks.append(current)
    return chunks


class ConsoleRenderer:
    """Event listener that prints each step as it happens."""

    def __init__(
        self,
        stream: TextIO | None = None,
        color: bool | None = None,
        width: int | None = None,
        show_thinking: bool = False,
        show_answer: bool = True,
        spinner: bool | None = None,
    ):
        # sys.stdout as it is now, not when this module was imported.
        self.stream = stream if stream is not None else sys.stdout
        is_tty = bool(getattr(self.stream, "isatty", lambda: False)())
        if color is None:
            color = is_tty and "NO_COLOR" not in os.environ
        self.color = color
        self.width = width
        self.show_thinking = show_thinking
        self.show_answer = show_answer
        self._spinner_enabled = is_tty if spinner is None else bool(spinner)
        self._lock = threading.RLock()
        self._display_round = 0
        self._current_think: str | None = None
        self._pending_thinks: list[str] = []
        self._last_refusal: str | None = None
        self._round_printed = False
        self._has_meta = False
        self._has_trace_output = False
        self._ended = False
        self._closed = False
        self._agent_total = 0
        self._agent_done = 0
        self._spinner_text: str | None = None
        self._spinner_since = 0.0
        self._spinner_frame = 0
        self._spinner_visible = False
        self._spinner_stop: threading.Event | None = None
        self._spinner_thread: threading.Thread | None = None
        self._spinner_interval = _SPINNER_INTERVAL

    def __enter__(self) -> ConsoleRenderer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Stop any active spinner thread and erase its terminal line. Idempotent."""
        with self._lock:
            self._closed = True
            self._stop_spinner_locked()
            thread = self._detach_spinner_locked()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def __call__(self, event: dict) -> None:
        handler = getattr(self, f"_on_{event['type']}", None)
        if handler is None:
            return
        thread_to_join: threading.Thread | None = None
        with self._lock:
            handler(event)
            if self._ended:
                thread_to_join = self._detach_spinner_locked()
        if thread_to_join is not None and thread_to_join is not threading.current_thread():
            thread_to_join.join(timeout=1.0)

    # ── formatting helpers ───────────────────────────────────────────────

    def _style(self, text: str, *names: str) -> str:
        if not self.color or not text:
            return text
        codes = ";".join(_SGR[n] for n in names if n in _SGR)
        return f"\033[{codes}m{text}\033[0m" if codes else text

    def _c(self, name: str, text: str) -> str:
        return self._style(text, name)

    def _print(self, text: str = "") -> None:
        with self._lock:
            self._clear_spinner_locked()
            print(text, file=self.stream, flush=True)

    # ── TTY spinner ──────────────────────────────────────────────────────

    def _format_spinner_locked(self) -> str:
        frame = _SPINNER_FRAMES[self._spinner_frame % len(_SPINNER_FRAMES)]
        elapsed = int(max(0.0, time.monotonic() - self._spinner_since))
        status = self._spinner_text or ""
        raw = f"{frame} {status} {elapsed}s" if elapsed >= 1 else f"{frame} {status}"
        limit = self._effective_width()
        if len(raw) > limit:
            raw = raw[: limit - 3].rstrip() + "..." if limit > 3 else raw[:limit]
        return raw

    def _draw_spinner_locked(self) -> None:
        if not self._spinner_enabled or self._spinner_text is None:
            return
        line = self._format_spinner_locked()
        self.stream.write(f"{_CLEAR_LINE}{self._c('dim', line)}")
        self.stream.flush()
        self._spinner_visible = True

    def _clear_spinner_locked(self) -> None:
        if self._spinner_visible:
            self.stream.write(_CLEAR_LINE)
            self.stream.flush()
            self._spinner_visible = False

    def _set_spinner_locked(self, text: str, *, reset_timer: bool = True) -> None:
        if not self._spinner_enabled or self._closed or self._ended:
            return
        if reset_timer or self._spinner_text is None:
            self._spinner_since = time.monotonic()
        self._spinner_text = text
        self._draw_spinner_locked()
        if self._spinner_thread is None or not self._spinner_thread.is_alive():
            stop_event = threading.Event()
            thread = threading.Thread(
                target=self._spinner_loop,
                args=(stop_event,),
                name="paraomniagent-spinner",
                daemon=True,
            )
            self._spinner_stop = stop_event
            self._spinner_thread = thread
            thread.start()

    def _stop_spinner_locked(self) -> None:
        self._spinner_text = None
        self._clear_spinner_locked()
        if self._spinner_stop is not None:
            self._spinner_stop.set()

    def _detach_spinner_locked(self) -> threading.Thread | None:
        thread = self._spinner_thread
        self._spinner_thread = None
        self._spinner_stop = None
        return thread

    def _spinner_loop(self, stop_event: threading.Event) -> None:
        while not stop_event.wait(self._spinner_interval):
            with self._lock:
                if stop_event.is_set() or self._spinner_text is None:
                    return
                self._spinner_frame = (self._spinner_frame + 1) % len(_SPINNER_FRAMES)
                try:
                    self._draw_spinner_locked()
                except OSError:
                    self._spinner_visible = False
                    return

    def _effective_width(self) -> int:
        if self.width is not None:
            return self.width
        cols = shutil.get_terminal_size(fallback=(100, 24)).columns
        return max(40, cols - 1)

    def _rule(self) -> str:
        return self._c("dim", "─" * self._effective_width())

    def _wrap(
        self,
        text: str,
        indent: str,
        *,
        subsequent_indent: str | None = None,
        max_lines: int | None = None,
        placeholder: str = " ...",
    ) -> str:
        sub = indent if subsequent_indent is None else subsequent_indent
        width = self._effective_width()
        if max_lines is not None:
            width = max(width, max(len(indent), len(sub)) + len(placeholder.lstrip()))
        return textwrap.fill(
            " ".join(text.split()),
            width=width,
            initial_indent=indent,
            subsequent_indent=sub,
            break_on_hyphens=False,
            max_lines=max_lines,
            placeholder=placeholder,
        )

    def _render_line(self, line_words: list[list[tuple[str, str]]]) -> str:
        merged: list[tuple[str, str]] = []
        for idx, word in enumerate(line_words):
            if idx:
                prev_kind = merged[-1][0]
                next_kind = word[0][0]
                space_kind = "bold" if prev_kind == next_kind == "bold" else "plain"
                merged.append((space_kind, " "))
            merged.extend(word)
        coalesced: list[tuple[str, str]] = []
        for kind, piece in merged:
            if coalesced and coalesced[-1][0] == kind:
                coalesced[-1] = (kind, coalesced[-1][1] + piece)
            else:
                coalesced.append((kind, piece))
        out: list[str] = []
        for kind, piece in coalesced:
            if kind == "bold":
                out.append(self._c("bold", piece))
            elif kind == "code":
                out.append(self._c("cyan", piece))
            else:
                out.append(piece)
        return "".join(out)

    def _wrap_styled(
        self,
        text: str,
        initial_indent: str,
        subsequent_indent: str,
        *,
        initial_styled: str | None = None,
        default_kind: str = "plain",
    ) -> list[str]:
        width = self._effective_width()
        first_limit = max(10, width - len(initial_indent))
        next_limit = max(10, width - len(subsequent_indent))

        words: list[list[tuple[str, str]]] = []
        current: list[tuple[str, str]] = []
        for kind, seg in _parse_inline(text, default_kind=default_kind):
            for part in re.split(r"(\s+)", seg):
                if not part:
                    continue
                if part.isspace():
                    if current:
                        words.append(current)
                        current = []
                else:
                    current.append((kind, part))
        if current:
            words.append(current)

        if not words:
            return [initial_styled or initial_indent] if initial_indent.strip() else [""]

        wrapped: list[list[list[tuple[str, str]]]] = []
        line: list[list[tuple[str, str]]] = []
        used = 0
        limit = first_limit
        for word in words:
            wlen = sum(len(piece) for _, piece in word)
            if line and used + 1 + wlen <= limit:
                line.append(word)
                used += 1 + wlen
                continue
            if line:
                wrapped.append(line)
                line = []
                used = 0
                limit = next_limit
            if wlen <= limit:
                line = [word]
                used = wlen
            else:
                pieces = _split_word(word, limit)
                for piece in pieces[:-1]:
                    wrapped.append([piece])
                    limit = next_limit
                tail_pieces = _split_word(pieces[-1], limit)
                for piece in tail_pieces[:-1]:
                    wrapped.append([piece])
                line = [tail_pieces[-1]]
                used = sum(len(piece) for _, piece in tail_pieces[-1])
        if line:
            wrapped.append(line)

        rendered: list[str] = []
        for idx, line_words in enumerate(wrapped):
            if idx == 0:
                prefix = initial_styled if initial_styled is not None else initial_indent
            else:
                prefix = subsequent_indent
            rendered.append(prefix + self._render_line(line_words))
        return rendered

    def _format_answer(self, text: str) -> list[str]:
        """Format an answer preserving paragraphs, list hanging indents, and inline styles."""
        out: list[str] = []
        for raw in text.strip("\n").splitlines():
            line = raw.rstrip()
            if not line.strip():
                out.append("")
                continue
            if heading := _HEADING_RE.match(line.strip()):
                out.extend(self._wrap_styled(heading.group(1), "  ", "  ", default_kind="bold"))
                continue
            if ordered := _ORDERED_RE.match(line):
                lead = " " * min(len(ordered.group(1)), 8)
                marker, body = ordered.group(2), ordered.group(3)
                initial = f"  {lead}{marker} "
                initial_styled = f"  {lead}{self._c('dim', marker)} "
                out.extend(
                    self._wrap_styled(
                        body, initial, " " * len(initial), initial_styled=initial_styled
                    )
                )
                continue
            if bullet := _BULLET_RE.match(line):
                lead = " " * min(len(bullet.group(1)), 8)
                body = bullet.group(2)
                initial = f"  {lead}- "
                initial_styled = f"  {lead}{self._c('dim', '-')} "
                out.extend(
                    self._wrap_styled(
                        body, initial, " " * len(initial), initial_styled=initial_styled
                    )
                )
                continue
            out.extend(self._wrap_styled(line.strip(), "  ", "  "))
        return out

    def _print_thinking(self, thinks: list[str]) -> None:
        if not thinks:
            return
        self._print(self._c("dim", "○ Thinking"))
        for index, chunk in enumerate(thinks):
            if index:
                self._print(self._c("dim", "  │"))
            self._print(self._c("dim", self._wrap(chunk, "  │ ")))

    def _flush_round(self) -> None:
        if self._round_printed:
            return
        self._display_round += 1
        self._round_printed = True
        if self._display_round > 1 or self._has_meta:
            self._print()
        self._print(self._c("dim", f"Round {self._display_round}"))
        self._has_trace_output = True
        thinks = [t for t in (*self._pending_thinks, self._current_think or "") if t]
        self._pending_thinks.clear()
        self._current_think = None
        self._last_refusal = None
        if self.show_thinking:
            self._print_thinking(thinks)

    def _flush_unrecovered(self) -> None:
        thinks = [t for t in (*self._pending_thinks, self._current_think or "") if t]
        refusal = self._last_refusal
        self._pending_thinks.clear()
        self._current_think = None
        self._last_refusal = None
        if self.show_thinking and thinks:
            self._display_round += 1
            self._round_printed = True
            if self._display_round > 1 or self._has_meta:
                self._print()
            self._print(self._c("dim", f"Round {self._display_round}"))
            self._has_trace_output = True
            self._print_thinking(thinks)
        if refusal:
            self._has_trace_output = True
            self._print(self._c("dim", self._wrap(f"Note: {refusal}", "  ")))

    def _print_answer(
        self,
        answer: str,
        status: str,
        choice: str | None,
        *,
        divider: bool = True,
    ) -> None:
        if divider and (self._has_trace_output or not self._has_meta):
            self._print()
            self._print(self._rule())
        status_note = "" if status == "clean" else f" ({status})"
        choice_note = f"  → {choice}" if choice else ""
        self._print(self._style(f"● Answer{status_note}{choice_note}", "bold", "green"))
        for line in self._format_answer(answer):
            self._print(line)

    # ── events ───────────────────────────────────────────────────────────

    def _on_meta(self, e: dict) -> None:
        self._display_round = 0
        self._current_think = None
        self._pending_thinks.clear()
        self._last_refusal = None
        self._round_printed = False
        self._has_meta = True
        self._has_trace_output = False
        self._ended = False
        self._agent_total = 0
        self._agent_done = 0
        audio = {True: "yes", False: "no", None: "unknown"}[e["has_audio"]]
        sep = self._c("dim", "  ·  ")
        self._print(f"{self._c('dim', 'Video   ')}  {e['video']}")
        self._print(
            f"{self._c('dim', 'Length  ')}  {e['duration_hms']}"
            f"{sep}{self._c('dim', 'audio:')} {audio}"
            f"{sep}{self._c('dim', 'model:')} {e['model']}"
        )
        q_lines = self._wrap(e["question"], " " * 10).splitlines()
        if q_lines:
            self._print(f"{self._c('dim', 'Question')}  {q_lines[0].lstrip()}")
            for extra in q_lines[1:]:
                self._print(extra)
        else:
            self._print(self._c("dim", "Question"))
        for letter, option in zip(string.ascii_uppercase, e.get("options") or [], strict=False):
            opt_lines = self._wrap(
                option, f"{' ' * 10}{letter}. ", subsequent_indent=" " * 13
            ).splitlines()
            for opt_line in opt_lines:
                self._print(opt_line)
        self._print(self._rule())
        self._set_spinner_locked("Thinking...")

    def _on_think(self, e: dict) -> None:
        self._current_think = (e.get("text") or "").strip()
        self._round_printed = False

    def _on_tool_start(self, e: dict) -> None:
        self._flush_round()
        name = e["action"]
        color = _TOOL_COLORS.get(name, "off")
        args = [e["range"], *(f"{k}={v}" for k, v in (e.get("params") or {}).items())]
        arg_str = ", ".join(args)
        self._print(
            f"{self._c(color, '●')} {self._c('bold', name)}{self._c('dim', f'({arg_str})')}"
        )
        self._set_spinner_locked(f"Running {name}...")

    def _on_tool_result(self, e: dict) -> None:
        if e.get("n_frames"):
            self._print(self._c("dim", f"  ⎿  {e['n_frames']} frames"))
        self._set_spinner_locked("Thinking...")

    def _on_turn_rejected(self, e: dict) -> None:
        if self._current_think:
            self._pending_thinks.append(self._current_think)
        self._current_think = None
        actions = ", ".join(e.get("actions") or [])
        prefix = f"turn rejected ({actions})" if actions else "turn rejected"
        reason = (e.get("reason") or "").strip()
        self._last_refusal = f"{prefix}: {reason}" if reason else prefix
        self._set_spinner_locked("Thinking...")

    def _on_tool_blocked(self, e: dict) -> None:
        if self._current_think:
            self._pending_thinks.append(self._current_think)
        self._current_think = None
        reason = (e.get("reason") or "").strip()
        self._last_refusal = (
            f"{e['action']} refused: {reason}" if reason else f"{e['action']} refused"
        )
        self._set_spinner_locked("Thinking...")

    def _on_agent_start(self, e: dict) -> None:
        self._flush_round()
        count = len(e["calls"])
        self._agent_total = count
        self._agent_done = 0
        self._print(
            f"{self._c('magenta', '●')} {self._c('bold', f'agent ×{count}')} "
            f"{self._c('dim', '(parallel)')}"
        )
        width = self._effective_width()
        for call in e["calls"]:
            color = _TOOL_COLORS.get(call["subagent_type"], "off")
            tag = f"#{call['index']} {call['subagent_type']}"
            prefix_len = len(f"  ├ {tag} {call['range']}  ")
            label = " ".join((call["description"] or call["prompt"] or "").split())
            avail = max(24, width - prefix_len)
            if len(label) > avail:
                label = label[: avail - 3].rstrip() + "..."
            self._print(
                f"  {self._c('dim', '├')} {self._c(color, tag)} "
                f"{self._c('dim', call['range'])}  {self._c('dim', label)}"
            )
        noun = "sub-agent" if count == 1 else "sub-agents"
        self._set_spinner_locked(f"Running {count} {noun}...")

    def _on_agent_done(self, e: dict) -> None:
        color = _TOOL_COLORS.get(e["subagent_type"], "off")
        tag = f"#{e['index']} {e['subagent_type']}"
        self._print(f"  {self._c('dim', '⎿')}  {self._c(color, tag)} {self._c('dim', e['range'])}")
        body = self._wrap(e.get("text") or "", "     ", max_lines=2)
        if body:
            self._print(self._c("dim", body))
        if self._agent_total > 0:
            self._agent_done += 1
            if self._agent_done < self._agent_total:
                self._set_spinner_locked(
                    f"Running sub-agents ({self._agent_done}/{self._agent_total} done)...",
                    reset_timer=False,
                )
            else:
                self._agent_total = 0
                self._agent_done = 0
                self._set_spinner_locked("Thinking...")

    def _on_round(self, e: dict) -> None:
        self._round_printed = False
        self._agent_total = 0
        self._agent_done = 0

    def _on_answer(self, e: dict) -> None:
        self._ended = True
        self._stop_spinner_locked()
        if self.show_thinking and (self._current_think is not None or self._pending_thinks):
            self._flush_round()
        else:
            self._pending_thinks.clear()
            self._current_think = None
            self._last_refusal = None
        if self.show_answer:
            self._print_answer(e["answer"], e["status"], e.get("choice"), divider=True)
        elif self._has_trace_output:
            self._print()

    def _on_error(self, e: dict) -> None:
        self._ended = True
        self._stop_spinner_locked()
        self._flush_unrecovered()
        self._print()
        self._print(self._c("red", f"● Error: {e['message']}"))

    def _on_cancelled(self, e: dict) -> None:
        self._ended = True
        self._stop_spinner_locked()
        self._flush_unrecovered()
        reason = "time limit reached" if e.get("reason") == "time_limit" else "cancelled"
        self._print()
        self._print(self._c("red", f"● Stopped ({reason})"))

    def _on_done(self, e: dict) -> None:
        self._ended = True
        self._stop_spinner_locked()
        self._flush_unrecovered()
        if e["record"].get("status") == "timeout":
            self._print()
            self._print(self._c("red", "● No answer within the round limit"))

    # ── after the run ────────────────────────────────────────────────────

    def outcome(self, record: RunRecord) -> None:
        """The answer, or why there is none, for a run shown without its live events."""
        with self._lock:
            if record.answer is not None:
                # As in the live view: an answer that is not clean says why.
                self._print_answer(record.answer, record.status, record.choice, divider=False)
            elif record.error:
                self._print(self._c("red", f"● No answer: {record.error}"))
            elif record.status == "timeout":
                self._print(self._c("red", "● No answer within the round limit"))
            else:
                self._print(self._c("red", f"● No answer ({record.status})"))

    def saved(self, trajectory_path: str) -> None:
        with self._lock:
            self._print()
            self._print(self._c("dim", f"Saved {trajectory_path}"))
