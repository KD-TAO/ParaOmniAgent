"""Runs started from the browser, each carried out by a process of its own.

A run's agent works in a worker process (see worker.py) that the server
supervises. The visitor's API key travels only in the job sent to that process,
which removes it from every event and from the trajectory; neither a Run nor
the manager keeps it.

The server alone decides when a run is over. A cancelled run's worker is asked
to stop, and at the time limit it stops itself. The run's processes (the worker
and the ffmpeg it started, one process group) still alive half of
`stop_grace_seconds` later are sent SIGTERM, and SIGKILL when the grace period
ends, so none outlives it. Only once no process of the group is left does the
server finish the run: it adds the final events and a trajectory if the worker
could not, sends the one "done" event, gives the run slot back and settles the
run's storage.

Each piece of admitted work holds a Ticket: its slot, its storage and its
directory, given back exactly once by whoever owns the work at the end.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import ctypes
import json
import logging
import os
import pickle
import re
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from ..config import ModelConfig
from ..redact import Redactor
from ..stopping import CANCELLED, TIME_LIMIT
from ..trajectory.public import public_event, public_record, public_trajectory
from ..trajectory.writer import TRAJECTORY_FORMAT
from .budget import StorageFull, StoragePool
from .replay import ReplayStore
from .worker import (
    FRAME,
    INTERNAL_CONTEXT_EVENT,
    MAX_FRAME_BYTES,
    STOP,
    ClientFactory,
    Job,
    StoreFactory,
    dashscope_client,
    dashscope_store,
)

logger = logging.getLogger(__name__)

VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi")
_ID = re.compile(r"^[0-9a-f]{32}$")
_MB = 1 << 20
# A run that writes more than its share of storage is stopped at once.
STORAGE = "storage"
_POLL_SECONDS = 0.02
_STORAGE_CHECK_SECONDS = 0.5
# After SIGTERM, how long a run's processes get before SIGKILL.
_KILL_AFTER_SECONDS = 1.0
# Of each run's media allowance, kept back from the worker for the record the
# server writes when the worker could not finish: always room for a receipt.
RECEIPT_BYTES = 16 << 10
T = TypeVar("T")

__all__ = ["ClientFactory", "StoreFactory"]


@dataclass
class DemoSettings:
    """Limits of a demo server. The defaults suit a small public deployment."""

    # Parent of the server's working directory; None for the system temp directory.
    runs_dir: Path | None = None
    max_upload_mb: float = 200
    max_duration_min: float = 60
    max_concurrent: int = 2
    # Request bodies (videos, replays) read at the same time; each at most max_upload_mb.
    max_concurrent_uploads: int = 2
    # Use DASHSCOPE_API_KEY from the server's environment or .env when no key header is sent.
    allow_server_key: bool = True
    # Keep finished run trajectories and media on disk instead of cleaning them up.
    keep_media: bool = False
    run_ttl_seconds: float = 3600
    # A run is stopped when it reaches this age.
    max_run_seconds: float = 1200
    # How long a stopped run's processes may take to exit: after half of it they
    # are sent SIGTERM, and at its end SIGKILL.
    stop_grace_seconds: float = 3.0
    heartbeat_seconds: float = 15
    # Media and trajectory one run may write besides its video.
    max_run_media_mb: float = 1024
    # All runs together: videos being uploaded, runs in progress and finished runs.
    max_run_store_mb: float = 8192
    max_runs: int = 100
    max_replay_mb: float = 20
    max_unpacked_mb: float = 1024
    max_archive_files: int = 5000
    # All replays together, including uploads being received and unpacked.
    max_replay_store_mb: float = 2048
    max_replays: int = 100
    max_peak_jobs: int = 2
    max_question_chars: int = 2000

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * _MB)

    @property
    def max_replay_bytes(self) -> int:
        return int(self.max_replay_mb * _MB)

    @property
    def max_run_media_bytes(self) -> int:
        return int(self.max_run_media_mb * _MB)

    @property
    def max_run_bytes(self) -> int:
        """What one run may hold: its video, its media and its trajectory."""
        return self.max_upload_bytes + self.max_run_media_bytes

    @property
    def max_storage_bytes(self) -> int:
        """The most the demo keeps in its working directory: runs and replays."""
        return int((self.max_run_store_mb + self.max_replay_store_mb) * _MB)


def valid_id(value: str) -> bool:
    return bool(_ID.match(value))


class Refused(Exception):
    """Work that cannot be admitted now; `status` is the HTTP status to answer with."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class Ticket:
    """One admitted piece of work: a slot, its storage and its directory.

    Ended exactly once: `abandon` undoes the admission and removes the
    directory, `settle` keeps what the work produced, and `hand_over` passes the
    duty to an owner that ends the work its own way.
    """

    def __init__(
        self,
        key: str,
        directory: Path,
        abandon: Callable[[], None],
        settle: Callable[[int], None] | None = None,
    ):
        self.key = key
        self.dir = directory
        self._abandon = abandon
        self._settle = settle
        self._lock = threading.Lock()
        self._ended = False

    def _end(self) -> bool:
        with self._lock:
            ended, self._ended = self._ended, True
        return not ended

    def abandon(self) -> None:
        if self._end():
            self._abandon()

    def settle(self, size: int) -> None:
        if self._end():
            assert self._settle is not None
            self._settle(size)

    def hand_over(self) -> None:
        self._end()


class Run:
    """The state of one run (single or multi-turn conversation) as the browser sees it."""

    def __init__(
        self,
        run_id: str,
        directory: Path,
        video_name: str,
        question: str,
        options: list[str],
        deadline: float,
        max_bytes: int,
        *,
        video: Path | None = None,
        question_style: str = "free",
        reasoning_effort: str | None = None,
    ):
        self.id = run_id
        self.dir = directory
        # The worker's RunWriter puts trajectory.json and media/ here.
        self.out_dir = directory / run_id
        self.video = video if video is not None else directory / "input.mp4"
        # Display only, and already free of the key: it never comes from the worker.
        self.video_name = video_name
        self.question = question
        self.options = options
        self.question_style = question_style
        self.reasoning_effort = reasoning_effort
        self.turn_number = 1
        self.active = True
        self.current_question = question
        self.current_options = list(options)
        self.current_turn_start_idx = 0
        self.stop = threading.Event()
        self.deadline = deadline
        self.max_bytes = max_bytes
        self.started = time.monotonic()
        self.finished_at: float | None = None
        # Why the server is ending the current turn: cancelled, time_limit or storage.
        self.end_reason: str | None = None
        self.events: list[dict] = []
        # Latest clean redacted conversation messages for follow-up turns (server-only).
        self.messages: list[dict] | None = None
        self.candidate_messages: list[dict] | None = None
        # Public compact turn records accumulated across turns for multi-turn exports.
        self.turns_history: list[dict] = []
        self.meta_info: dict = {}
        # The worker's own "done", held until the server has confirmed it (see _finish).
        self.candidate: dict | None = None
        # What the server will publish when the turn is complete: final events and "done".
        self.final: tuple[list[dict], dict] | None = None
        # True once the run's files are being removed (see RunManager._evict_run).
        self.evicted = False
        # True once the current turn's "done" event is stored; reset on a follow-up.
        self.turn_terminal = False
        self._lock = threading.Lock()
        self._ended = threading.Event()
        self._waiters: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()
        # Only local paths: errors shown to visitors never name a path on the server.
        self.paths = {str(directory.resolve()): "<run>", str(directory): "<run>"}
        self.redactor = Redactor(paths=self.paths, hide_paths=True)

    @property
    def finished(self) -> bool:
        return (not self.active) and (self.finished_at is not None)

    @property
    def trajectory_path(self) -> Path:
        return self.out_dir / "trajectory.json"

    def elapsed(self) -> float:
        return round(time.monotonic() - self.started, 3)

    def current_turn_events(self) -> list[dict]:
        with self._lock:
            return list(self.events[self.current_turn_start_idx :])

    def begin_followup(self, shown_question: str, deadline: float) -> dict | None:
        """Transition a finished run into a new follow-up turn; returns a rollback snapshot."""
        with self._lock:
            if self.active or self.evicted:
                return None
            snapshot = {
                "turn_number": self.turn_number,
                "finished_at": self.finished_at,
                "events_len": len(self.events),
                "current_question": self.current_question,
                "current_options": list(self.current_options),
                "current_turn_start_idx": self.current_turn_start_idx,
                "stop": self.stop,
                "deadline": self.deadline,
                "end_reason": self.end_reason,
                "turn_terminal": self.turn_terminal,
            }
            self.turn_number += 1
            self.active = True
            self.finished_at = None
            self.current_question = shown_question
            self.current_options = []
            self.current_turn_start_idx = len(self.events)
            self.stop = threading.Event()
            self.deadline = deadline
            self.end_reason = None
            self.candidate = None
            self.candidate_messages = None
            self.final = None
            self.turn_terminal = False
            self._ended.clear()
            start_event = self.redactor(
                {
                    "type": "turn_start",
                    "t": self.elapsed(),
                    "turn": self.turn_number,
                    "question": shown_question,
                }
            )
            self.events.append(start_event)
        self._notify()
        return snapshot

    def rollback_followup(self, snapshot: dict) -> None:
        """Undo begin_followup if the follow-up worker could not be started."""
        with self._lock:
            self.turn_number = snapshot["turn_number"]
            self.active = False
            self.finished_at = snapshot["finished_at"]
            del self.events[snapshot["events_len"] :]
            self.current_question = snapshot["current_question"]
            self.current_options = snapshot["current_options"]
            self.current_turn_start_idx = snapshot["current_turn_start_idx"]
            self.stop = snapshot["stop"]
            self.deadline = snapshot["deadline"]
            self.end_reason = snapshot["end_reason"]
            self.candidate = None
            self.candidate_messages = None
            self.final = None
            self.turn_terminal = snapshot["turn_terminal"]
        self._ended.set()
        self._notify()

    def push(self, event: dict) -> None:
        """Store a cleaned copy of a worker's event and wake the streams waiting for it.

        The worker's "done" is only kept as a candidate: the server sends the one
        "done" after the turn's processes are gone and its storage is checked.
        Server-private context frames are never added to `events`.
        """
        if event.get("type") == INTERNAL_CONTEXT_EVENT:
            messages = event.get("messages")
            if isinstance(messages, list):
                clean_msgs = self.redactor(messages)
                with self._lock:
                    if not self.turn_terminal:
                        self.candidate_messages = clean_msgs
            return
        event = public_event(event, live=True)
        kind = event.get("type")
        if kind == "meta":
            event["video"] = self.video_name
        clean = self.redactor(event)
        with self._lock:
            if self.turn_terminal or self.candidate is not None:
                return
            turn = self.turn_number
            if kind == "meta":
                if turn == 1:
                    for key in (
                        "duration",
                        "duration_hms",
                        "has_audio",
                        "answer_style",
                        "question_style",
                    ):
                        if key in clean:
                            self.meta_info[key] = clean[key]
                else:
                    # Follow-up turns already announced turn_start; drop duplicate video meta.
                    return
            clean["turn"] = turn
            if kind == "done":
                self.candidate = clean
                return
            self.events.append(clean)
        self._notify()

    def complete(self, events: list[dict], done: dict) -> None:
        """Publish the final events and the one "done", and mark the turn finished, at once.

        Everything that decides what "done" says (persisting, storage, settling)
        has happened before; a viewer that sees "done" can download what it says.
        Whether the files are still there is decided here, under the lock that
        evict() takes before they are removed.
        """
        *clean, done = [self.redactor(public_event(e, live=True)) for e in [*events, done]]
        with self._lock:
            turn = self.turn_number
            for item in clean:
                item.setdefault("turn", turn)
            done["turn"] = turn
            if not self.turn_terminal:
                if self.evicted or not self.trajectory_path.is_file():
                    # Removed to make room, or nothing could be kept: say so rather
                    # than let a download fail without a reason.
                    done["record"] = {**done["record"], "kept": False}
                self.events += [*clean, done]
                self.turn_terminal = True
            self.active = False
            self.finished_at = time.monotonic()
        self._ended.set()
        self._notify()

    def evict(self) -> None:
        """Note that the run's files are about to be removed."""
        with self._lock:
            self.evicted = True

    def wait_finished(self, timeout: float | None) -> bool:
        return self._ended.wait(timeout)

    def snapshot(self, start: int) -> tuple[list[tuple[int, dict]], bool]:
        """Events from index `start`, and whether the run had finished when they were read."""
        with self._lock:
            return list(enumerate(self.events))[start:], self.finished

    async def wait(self, seen: int, timeout: float) -> bool:
        """Wait until there are more than `seen` events or the run finishes."""
        event = asyncio.Event()
        waiter = (asyncio.get_running_loop(), event)
        with self._lock:
            if len(self.events) > seen or self.finished:
                return True
            self._waiters.add(waiter)
        try:
            await asyncio.wait_for(event.wait(), timeout)
            return True
        except asyncio.TimeoutError:
            return False
        finally:
            with self._lock:
                self._waiters.discard(waiter)

    def _notify(self) -> None:
        with self._lock:
            waiters = list(self._waiters)
        for loop, event in waiters:
            with contextlib.suppress(RuntimeError):  # the loop has closed
                loop.call_soon_threadsafe(event.set)


class RunManager:
    """Admits, starts, stops and cleans up runs, replays and other offloaded work."""

    def __init__(
        self,
        settings: DemoSettings,
        client_factory: ClientFactory | None = None,
        store_factory: StoreFactory | None = None,
    ):
        """The factories run in each run's worker process: they must be importable by name."""
        self.settings = settings
        if settings.runs_dir is not None:
            Path(settings.runs_dir).mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix="paraomniagent-demo-", dir=settings.runs_dir))
        self.runs_root = self.root / "runs"
        self.runs_root.mkdir()
        self.run_pool = StoragePool(int(settings.max_run_store_mb * _MB), settings.max_runs)
        self.replays = ReplayStore(
            self.root / "replays",
            StoragePool(int(settings.max_replay_store_mb * _MB), settings.max_replays),
            max_json_bytes=settings.max_replay_bytes,
            max_unpacked_bytes=int(settings.max_unpacked_mb * _MB),
            max_files=settings.max_archive_files,
            ttl=settings.run_ttl_seconds,
        )
        self.client_factory = client_factory or dashscope_client
        self.store_factory = store_factory or dashscope_store
        self._slots = threading.BoundedSemaphore(settings.max_concurrent)
        self._uploads = threading.BoundedSemaphore(settings.max_concurrent_uploads)
        self._peaks = threading.BoundedSemaphore(settings.max_peak_jobs)
        self._runs: dict[str, Run] = {}
        self._supervisors: dict[str, threading.Thread] = {}
        # Work that may still use files under root: admitted runs, imports, waveforms.
        self._live = 0
        self._lock = threading.Lock()
        self._closed = False
        _become_subreaper()

    @property
    def closed(self) -> bool:
        return self._closed

    # ── admission ────────────────────────────────────────────────────────

    def admit_run(self) -> Ticket:
        """A run slot, the storage of one run and an empty run directory. Raises Refused."""
        if not self._enter():
            raise Refused(503, "The demo is shutting down.")
        if not self._slots.acquire(blocking=False):
            self._leave()
            raise Refused(429, "The demo is busy; try again in a minute.")
        run_id = uuid.uuid4().hex
        directory = self.runs_root / run_id
        try:
            self.run_pool.reserve(
                run_id, self.settings.max_run_bytes, lambda: self._evict_run(run_id)
            )
        except StorageFull:
            self._slots.release()
            self._leave()
            raise Refused(503, "The demo's storage is full; try again later.") from None
        try:
            directory.mkdir()
        except BaseException:
            self.run_pool.remove(run_id)
            self._slots.release()
            self._leave()
            raise

        def abandon() -> None:
            try:
                shutil.rmtree(directory, ignore_errors=True)
                self.run_pool.remove(run_id)
            finally:
                self._slots.release()
                self._leave()

        return Ticket(run_id, directory, abandon)

    def admit_replay(self, nbytes: int) -> Ticket:
        """An upload slot, `nbytes` of replay storage and an empty replay directory."""
        if not self._enter():
            raise Refused(503, "The demo is shutting down.")
        if not self._uploads.acquire(blocking=False):
            self._leave()
            raise Refused(429, "The demo is busy; try again in a minute.")
        try:
            replay_id, directory = self.replays.admit(nbytes)
        except BaseException as exc:
            self._uploads.release()
            self._leave()
            if isinstance(exc, StorageFull):
                raise Refused(503, "Replay storage is full; try again later.") from None
            raise

        def abandon() -> None:
            try:
                self.replays.abandon(replay_id, directory)
            finally:
                self._uploads.release()
                self._leave()

        def settle(size: int) -> None:
            try:
                self.replays.pool.finish(replay_id, size)
            finally:
                self._uploads.release()
                self._leave()

        return Ticket(replay_id, directory, abandon, settle)

    def admit_upload(self) -> bool:
        """Admit one request body; False when as many are already being read."""
        return not self._closed and self._uploads.acquire(blocking=False)

    def end_upload(self) -> None:
        self._uploads.release()

    def admit_peaks(self) -> Callable[[], None] | None:
        """A waveform slot and its release, or None when the server is busy or closed."""
        if not self._enter():
            return None
        if not self._peaks.acquire(blocking=False):
            self._leave()
            return None
        once = threading.Lock()

        def release() -> None:
            if once.acquire(blocking=False):
                self._peaks.release()
                self._leave()

        return release

    # ── runs ─────────────────────────────────────────────────────────────

    def start(
        self,
        ticket: Ticket,
        video: Path,
        *,
        video_name: str,
        question: str,
        options: list[str],
        question_style: str,
        model: ModelConfig,
    ) -> Run:
        """Start the run's worker process.

        Once this returns, the run owns the ticket; if this raises, the caller still does.
        `video_name` must already be fit to show: it is shown as given.
        """
        settings = self.settings
        # From now on the run may hold its actual video and its media allowance.
        max_bytes = _tree_size(ticket.dir) + settings.max_run_media_bytes
        self.run_pool.resize(ticket.key, min(max_bytes, settings.max_run_bytes))
        # The Run keeps only copies without the key: it may write them to disk and
        # show them, and outlives the request that had the key.
        shown = Redactor([model.api_key])
        run = Run(
            ticket.key,
            ticket.dir,
            shown.text(video_name),
            shown.text(question),
            [shown.text(option) for option in options],
            time.monotonic() + settings.max_run_seconds,
            max_bytes,
            video=video,
            question_style=question_style,
            reasoning_effort=model.reasoning_effort,
        )
        payload = pickle.dumps(
            Job(
                run_id=run.id,
                directory=str(run.dir),
                video=str(video),
                question=question,
                options=options,
                question_style=question_style,
                model=model,
                deadline=run.deadline,
                grace=settings.stop_grace_seconds,
                max_output_bytes=max(0, settings.max_run_media_bytes - RECEIPT_BYTES),
                paths=run.paths,
                client_factory=self.client_factory,
                store_factory=self.store_factory,
            )
        )
        with self._lock:
            if self._closed:
                raise RuntimeError("the demo server is shutting down")
            self._runs[run.id] = run
        proc: subprocess.Popen | None = None
        try:
            proc = _spawn_worker(run.dir)
            # The supervisor takes the job out of the list, so only it keeps the key.
            supervisor = threading.Thread(
                target=self._supervise,
                args=(run, proc, [payload]),
                name=f"demo-run-{run.id[:8]}",
                daemon=True,
            )
            del payload
            supervisor.start()
        except BaseException:
            with self._lock:
                self._runs.pop(run.id, None)
            if proc is not None:
                _end_group(proc)
            raise
        with self._lock:
            self._supervisors[run.id] = supervisor
        ticket.hand_over()
        return run

    def followup(self, run_id: str, *, question: str, model: ModelConfig) -> tuple[Run, int]:
        """Start a follow-up turn on an existing finished run, reusing its video and context."""
        run = self.get(run_id)
        if run is None:
            raise Refused(404, "No such run.")
        if run.evicted or not run.video.is_file():
            raise Refused(410, "This session's video is no longer available. Start a new run.")
        if run.active:
            raise Refused(409, "Wait for the current turn to finish before asking a follow-up.")
        if not self._enter():
            raise Refused(503, "The demo is shutting down.")
        if not self._slots.acquire(blocking=False):
            self._leave()
            raise Refused(429, "The demo is busy; try again in a minute.")

        settings = self.settings
        reserved = min(run.max_bytes, settings.max_run_bytes)
        try:
            reopened = self.run_pool.reopen(run.id, reserved)
        except StorageFull:
            self._slots.release()
            self._leave()
            raise Refused(503, "The demo's storage is full; try again later.") from None
        if not reopened:
            self._slots.release()
            self._leave()
            if run.active:
                raise Refused(409, "Wait for the current turn to finish before asking a follow-up.")
            raise Refused(410, "This session is no longer available. Start a new run.")

        shown = Redactor([model.api_key])
        shown_question = shown.text(question)
        deadline = time.monotonic() + settings.max_run_seconds
        if run.evicted or not run.video.is_file():
            self.run_pool.finish(run.id, _tree_size(run.dir))
            self._slots.release()
            self._leave()
            raise Refused(410, "This session's video is no longer available. Start a new run.")

        snapshot = run.begin_followup(shown_question, deadline)
        if snapshot is None:
            self.run_pool.finish(run.id, _tree_size(run.dir))
            self._slots.release()
            self._leave()
            if run.active:
                raise Refused(409, "Wait for the current turn to finish before asking a follow-up.")
            raise Refused(410, "This session is no longer available. Start a new run.")

        remaining = max(0, run.max_bytes - _tree_size(run.dir) - RECEIPT_BYTES)
        initial_messages = copy.deepcopy(run.messages) if run.messages else None
        payload = pickle.dumps(
            Job(
                run_id=run.id,
                directory=str(run.dir),
                video=str(run.video),
                question=question,
                options=[],
                question_style="free",
                model=model,
                deadline=deadline,
                grace=settings.stop_grace_seconds,
                max_output_bytes=remaining,
                paths=run.paths,
                client_factory=self.client_factory,
                store_factory=self.store_factory,
                initial_messages=initial_messages,
                media_subdir=f"turn-{run.turn_number}",
                exist_ok=True,
            )
        )
        proc: subprocess.Popen | None = None
        try:
            with self._lock:
                if self._closed:
                    raise Refused(503, "The demo is shutting down.")
            proc = _spawn_worker(run.dir)
            supervisor = threading.Thread(
                target=self._supervise,
                args=(run, proc, [payload]),
                name=f"demo-run-{run.id[:8]}-t{run.turn_number}",
                daemon=True,
            )
            del payload
            supervisor.start()
        except BaseException:
            if proc is not None:
                _end_group(proc)
            run.rollback_followup(snapshot)
            self.run_pool.finish(run.id, _tree_size(run.dir))
            self._slots.release()
            self._leave()
            raise
        with self._lock:
            self._supervisors[run.id] = supervisor
        return run, run.turn_number

    def get(self, run_id: str) -> Run | None:
        if not valid_id(run_id):
            return None
        with self._lock:
            return self._runs.get(run_id)

    def _supervise(self, run: Run, proc: subprocess.Popen, job: list[bytes]) -> None:
        try:
            assert proc.stdin is not None
            # Written as the worker reads it, inside the supervised loop, so a worker
            # that never reads cannot hold up the deadline.
            outbox = _Outbox(proc.stdin, job.pop())
            self._watch(run, proc, outbox)
        except BaseException as exc:
            # Never let threading.excepthook print a message that could hold a path.
            logger.error("demo run %s: supervision failed: %s", run.id, type(exc).__name__)
        finally:
            self._finish(run, proc)

    def _watch(self, run: Run, proc: subprocess.Popen, outbox: _Outbox) -> None:
        """Relay events until the worker exits, stopping it when the run must end."""
        assert proc.stdout is not None
        reader = _FrameReader(proc.stdout)
        grace = self.settings.stop_grace_seconds
        # When the run began to end; its processes must be gone `grace` seconds later.
        ending: float | None = None
        terminated: float | None = None
        killed = False
        next_check = 0.0
        try:
            while True:
                now = time.monotonic()
                if run.end_reason is None:
                    if run.stop.is_set():
                        run.end_reason = CANCELLED
                    elif now >= run.deadline:
                        run.end_reason = TIME_LIMIT
                    elif now >= next_check:
                        next_check = now + _STORAGE_CHECK_SECONDS
                        if _tree_size(run.dir) > run.max_bytes:
                            run.end_reason = STORAGE
                if run.end_reason == CANCELLED:
                    outbox.stop()
                outbox.flush()
                if ending is None and (run.end_reason is not None or run.candidate is not None):
                    # A run over its storage gets no grace.
                    ending = now - grace if run.end_reason == STORAGE else now
                if ending is not None:
                    if terminated is None and now >= ending + grace / 2:
                        _signal_group(proc.pid, signal.SIGTERM)
                        terminated = now
                    elif not killed and now >= ending + grace:
                        _signal_group(proc.pid, signal.SIGKILL)
                        killed = True
                messages = reader.read(_POLL_SECONDS)
                if messages is None:
                    return  # the worker has exited
                for message in messages:
                    run.push(message)
        finally:
            reader.close()
            outbox.close()

    def _finish(self, run: Run, proc: subprocess.Popen) -> None:
        """Once no process of the run is left: persist within its share, give the slot
        back, settle its storage, and only then publish the one "done"."""
        steps = (
            lambda: _end_group(proc, self.settings.stop_grace_seconds),
            lambda: self._persist(run),
            self._slots.release,
            lambda: self.run_pool.finish(run.id, _tree_size(run.dir)),
            lambda: self._complete(run),
            lambda: self._run_exited(run),
        )
        for step in steps:
            try:
                step()
            except BaseException as exc:
                logger.error("demo run %s: finishing failed: %s", run.id, type(exc).__name__)

    def _persist(self, run: Run) -> None:
        """Decide how the current turn ended, update context & trajectory within the run's share."""
        if _tree_size(run.dir) > run.max_bytes:
            # However quickly it ended, a run over its share keeps nothing it wrote.
            run.end_reason = STORAGE
            run.candidate_messages = None
            _empty(run.dir)
        if run.candidate is not None and run.end_reason != STORAGE:
            cand_record = run.candidate.get("record") or {}
            # Only a clean turn promotes its conversation context for subsequent follow-ups.
            if cand_record.get("status") == "clean" and run.candidate_messages:
                run.messages = run.candidate_messages
            run.candidate_messages = None
            worker_record = _read_worker_record(run, cand_record)
            turn_entry = _turn_entry(run, worker_record)
            if run.turn_number == 1:
                run.turns_history = [turn_entry]
                # Worker already wrote the single-turn trajectory.json before sending done.
                run.final = ([], run.candidate)
                return
            run.turns_history.append(turn_entry)
            run.final = ([], run.candidate)
            try:
                _write_multiturn_trajectory(run, worker_record)
            except OSError as exc:
                logger.error("demo run %s: no trajectory: %s", run.id, type(exc).__name__)
                run.trajectory_path.unlink(missing_ok=True)
            return

        run.candidate_messages = None
        record, events = _ending(run)
        done = {"type": "done", "t": run.elapsed(), "turn": run.turn_number, "record": record}
        run.final = (events, done)
        try:
            if run.turn_number == 1 or run.end_reason == STORAGE:
                _write_record(run, record, events, done)
                if run.end_reason != STORAGE:
                    turn_record = _ending_turn_record(run, record, events)
                    run.turns_history = [_turn_entry(run, turn_record)]
            else:
                turn_record = _ending_turn_record(run, record, events)
                run.turns_history.append(_turn_entry(run, turn_record))
                _write_multiturn_trajectory(run, turn_record)
        except OSError as exc:
            logger.error("demo run %s: no trajectory: %s", run.id, type(exc).__name__)
            run.trajectory_path.unlink(missing_ok=True)
            record.update(status="harness_error", error="The trajectory could not be written.")
            events.append({"type": "error", "t": run.elapsed(), "message": record["error"]})

    def _complete(self, run: Run) -> None:
        events, done = run.final or (
            [{"type": "error", "t": run.elapsed(), "message": "The run failed unexpectedly."}],
            {"type": "done", "t": run.elapsed(),
             "record": {"run_id": run.id, "status": "harness_error",
                        "error": "The run failed unexpectedly."}},
        )  # fmt: skip
        run.complete(events, done)

    def _run_exited(self, run: Run) -> None:
        with self._lock:
            if self._supervisors.get(run.id) is threading.current_thread():
                self._supervisors.pop(run.id, None)
            closed = self._closed
        if closed:
            # The server closed while this run was still working; clean up now.
            with self._lock:
                self._runs.pop(run.id, None)
            self.run_pool.remove(run.id)
            if not self.settings.keep_media:
                shutil.rmtree(run.dir, ignore_errors=True)
        self._leave()

    def _evict_run(self, run_id: str) -> None:
        """Remove a finished run, to make room or because it expired."""
        with self._lock:
            run = self._runs.get(run_id)
        if run is not None:
            # First, while it can still be looked up: a "done" not yet sent then
            # says its files are gone (see Run.complete).
            run.evict()
        with self._lock:
            self._runs.pop(run_id, None)
        if not self.settings.keep_media:
            shutil.rmtree(self.runs_root / run_id, ignore_errors=True)

    def release(self, run_id: str) -> bool:
        """Delete a finished run's uploaded video and media when keep_media is False."""
        if self.settings.keep_media:
            return False
        run = self.get(run_id)
        if run is None or not run.finished:
            return False
        self._evict_run(run_id)
        self.run_pool.remove(run_id)
        return True

    # ── offloaded work ───────────────────────────────────────────────────

    async def offload(self, work: Callable[[], T], release: Callable[[], None]) -> T:
        """Run `work` in a thread that owns `release`.

        The thread calls `release` once `work` has returned or raised. A caller
        that is cancelled stops waiting, but nothing the work holds is given back
        while the work still runs.
        """
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()

        def target() -> None:
            outcome: tuple = (None, None)
            try:
                outcome = (work(), None)
            except BaseException as exc:
                outcome = (None, exc)
            finally:
                release()
            with contextlib.suppress(RuntimeError):  # the loop has closed
                loop.call_soon_threadsafe(_settle, future, outcome)

        try:
            threading.Thread(target=target, name="demo-offload", daemon=True).start()
        except BaseException:
            release()
            raise
        return await future

    # ── cleanup ──────────────────────────────────────────────────────────

    def sweep(self, now: float | None = None) -> None:
        """Remove runs and replays that finished more than run_ttl_seconds ago."""
        if not self.settings.keep_media:
            self.run_pool.sweep(self.settings.run_ttl_seconds, now)
        self.replays.sweep(now)

    def close(self, wait: float | None = None) -> None:
        """Stop admitting, stop every run, and remove what no live work still uses.

        Runs are stopped as at a cancellation, so their processes are gone
        within stop_grace_seconds. `wait` (by default a second longer) bounds
        how long this waits for them; work that is still running then removes
        its own files, and the last of it the working directory.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            runs = list(self._runs.values())
            supervisors = list(self._supervisors.values())
        for run in runs:
            run.stop.set()
        self.replays.close()
        if wait is None:
            wait = self.settings.stop_grace_seconds + 1.0
        ends = time.monotonic() + wait
        for supervisor in supervisors:
            supervisor.join(max(0.0, ends - time.monotonic()))
        with self._lock:
            finished = [run for run in self._runs.values() if run.finished]
            for run in finished:
                del self._runs[run.id]
        if not self.settings.keep_media:
            for run in finished:
                shutil.rmtree(run.dir, ignore_errors=True)
        else:
            shutil.rmtree(self.replays.root, ignore_errors=True)
        self._leave(admitted=False)

    def _enter(self) -> bool:
        with self._lock:
            if self._closed:
                return False
            self._live += 1
            return True

    def _leave(self, admitted: bool = True) -> None:
        with self._lock:
            if admitted:
                self._live -= 1
            last = self._closed and self._live == 0
        if last and not self.settings.keep_media:
            shutil.rmtree(self.root, ignore_errors=True)


def _settle(future: asyncio.Future, outcome: tuple) -> None:
    if future.cancelled():
        return
    result, error = outcome
    if error is not None:
        future.set_exception(error)
    else:
        future.set_result(result)


def _ending(run: Run) -> tuple[dict, list[dict]]:
    """The record and final events for a turn the worker did not finish."""
    reason = run.end_reason
    turn_events = run.current_turn_events()
    record: dict = {"run_id": run.id}
    if reason in (CANCELLED, TIME_LIMIT):
        record["status"] = "cancelled"
        if reason == TIME_LIMIT:
            record["error"] = "the run reached its time limit"
        events = []
        if not any(e.get("type") == "cancelled" for e in turn_events):
            rounds = [e["round"] for e in turn_events if isinstance(e.get("round"), int)]
            events.append(
                {"type": "cancelled", "t": run.elapsed(), "round": max(rounds, default=0),
                 "reason": reason}
            )  # fmt: skip
    else:
        if reason == STORAGE:
            record["status"] = "error"
            record["error"] = "The run wrote more files than the demo allows."
        else:
            record["status"] = "harness_error"
            record["error"] = "The run failed unexpectedly."
        events = [{"type": "error", "t": run.elapsed(), "message": record["error"]}]
    return record, events


def _read_worker_record(run: Run, fallback: dict) -> dict:
    try:
        if run.trajectory_path.is_file():
            doc = json.loads(run.trajectory_path.read_text(encoding="utf-8"))
            if isinstance(doc.get("record"), dict):
                return doc["record"]
    except (OSError, ValueError):
        pass
    return dict(fallback)


def _turn_entry(run: Run, record: dict) -> dict:
    return {
        "turn": run.turn_number,
        "question": run.current_question,
        "options": list(run.current_options),
        "record": public_record(record),
    }


def _ending_turn_record(run: Run, record: dict, events: list[dict]) -> dict:
    body = dict(record)
    if "trajectory" not in body and run.end_reason != STORAGE:
        steps = _trajectory_from_events([*run.current_turn_events(), *events])
        if steps:
            body["trajectory"] = steps
    return public_record(body)


def _write_multiturn_trajectory(run: Run, latest_record: dict) -> None:
    """Write a compact multi-turn trajectory.json containing all turns within run.max_bytes."""
    document: dict = {
        "format": TRAJECTORY_FORMAT,
        "id": run.id,
        "video": run.video_name,
        "question": run.question,
        "options": list(run.options),
        **run.meta_info,
        "record": public_record(latest_record),
        "turns": list(run.turns_history),
    }
    data = json.dumps(
        run.redactor(public_trajectory(document)), ensure_ascii=False, indent=2
    ).encode("utf-8")
    existing = run.trajectory_path.stat().st_size if run.trajectory_path.is_file() else 0
    if len(data) - existing > run.max_bytes - _tree_size(run.dir):
        raise OSError("the multi-turn trajectory went over the run's storage")
    run.out_dir.mkdir(parents=True, exist_ok=True)
    tmp = run.trajectory_path.with_suffix(".json.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, run.trajectory_path)
    if _tree_size(run.dir) > run.max_bytes:
        raise OSError("the multi-turn trajectory went over the run's storage")


def _write_record(run: Run, record: dict, events: list[dict], done: dict) -> None:
    """Write the trajectory of a run the worker did not finish, within the run's share.

    Every event if they fit in the room the run has left (RECEIPT_BYTES of its
    allowance were kept back from the worker); otherwise a receipt of how the run
    ended, marked "complete": false: the cancellation and error the run itself
    sent, if any, and the server's own; and if even that does not fit, the media
    go first. Raises OSError when nothing fits.
    """
    run.trajectory_path.unlink(missing_ok=True)  # a partial one from the worker is replaced
    turn_events = run.current_turn_events()
    data = _encode(run, record, [*turn_events, *events, done], complete=True)
    if len(data) > run.max_bytes - _tree_size(run.dir):
        note = "only how the run ended was kept: its events did not fit its storage"
        record["error"] = f"{record['error']}; {note}" if record.get("error") else note
        data = _encode(run, record, [*_endings(turn_events), *events, done], complete=False)
        if len(data) > run.max_bytes - _tree_size(run.dir):
            _empty(run.dir)
        if len(data) > run.max_bytes - _tree_size(run.dir):
            raise OSError("the run's storage cannot hold even a receipt")
    run.out_dir.mkdir(parents=True, exist_ok=True)
    tmp = run.trajectory_path.with_suffix(".json.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, run.trajectory_path)
    if _tree_size(run.dir) > run.max_bytes:
        raise OSError("the trajectory went over the run's storage")


def _endings(events: list[dict]) -> list[dict]:
    """The last "cancelled" and the last "error" among a run's events, in order.

    They say how the run ended (_ending adds no second "cancelled"), and they are
    small: the agent sends an error's first 500 characters.
    """
    last: dict[str, dict] = {}
    for event in events:
        if event.get("type") in ("cancelled", "error"):
            last[event["type"]] = event
    return [e for e in events if any(e is kept for kept in last.values())]


def _trajectory_from_events(events: list[dict]) -> list[dict]:
    rounds: dict[int, dict] = {}
    for event in events:
        kind = event.get("type")
        if kind == "round" and isinstance(event.get("record"), dict):
            step = event["record"]
            if isinstance(step.get("round"), int):
                rounds[step["round"]] = dict(step)
        elif kind == "think" and isinstance(event.get("round"), int):
            rounds.setdefault(event["round"], {"round": event["round"], "think": ""})["think"] = (
                event.get("text") or ""
            )
    return [rounds[n] for n in sorted(rounds)]


def _encode(run: Run, record: dict, events: list[dict], complete: bool) -> bytes:
    document: dict = {"format": TRAJECTORY_FORMAT, "id": run.id, "video": run.video_name}
    body = dict(record)
    if complete:
        document.update(question=run.question, options=run.options)
        if "trajectory" not in body and run.end_reason != STORAGE:
            steps = _trajectory_from_events(events)
            if steps:
                body["trajectory"] = steps
    else:
        document["complete"] = False
        body.pop("trajectory", None)
    document["record"] = body
    return json.dumps(public_trajectory(document), ensure_ascii=False, indent=2).encode("utf-8")


def _empty(directory: Path) -> None:
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(exist_ok=True)


def _tree_size(directory: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(directory):
        for name in files:
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(root, name)).st_size
    return total


# ── worker processes ─────────────────────────────────────────────────────


def _spawn_worker(cwd: Path) -> subprocess.Popen:
    """A worker in a new session: it and everything it starts share one process group."""
    env = {k: v for k, v in os.environ.items() if k != "DASHSCOPE_API_KEY"}
    # The worker imports this package, and the factories, from where this process does,
    # though it runs in the run's directory.
    env["PYTHONPATH"] = os.pathsep.join(os.path.abspath(p or os.curdir) for p in sys.path)
    return subprocess.Popen(
        [sys.executable, "-m", "paraomniagent.demo.worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        cwd=cwd,
        env=env,
        start_new_session=True,
    )


class _Outbox:
    """What the server writes to a worker: the job, then perhaps a stop request.

    Writes never block: whatever the pipe does not take now is tried again on
    the next turn of the supervising loop. The stop request is queued behind
    the job, so the two never interleave.
    """

    def __init__(self, stream, job: bytes):
        self._stream = stream
        self.fd = stream.fileno()
        os.set_blocking(self.fd, False)
        self._pending = bytearray(job)
        self._stopped = False

    def stop(self) -> None:
        if not self._stopped:
            self._stopped = True
            self._pending += STOP

    def flush(self) -> None:
        while self._pending:
            try:
                written = os.write(self.fd, self._pending)
            except BlockingIOError:
                return
            except OSError:
                self._pending.clear()  # the worker is gone
                return
            del self._pending[:written]

    def close(self) -> None:
        self._pending.clear()


def _signal_group(pgid: int, sig: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, sig)


def _end_group(proc: subprocess.Popen, grace: float = 0.0) -> None:
    """Wait for the worker to exit (terminating it after `grace` seconds), then make
    sure no process of its group is left, killing and reaping what remains."""
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        _signal_group(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=_KILL_AFTER_SECONDS)
        except subprocess.TimeoutExpired:
            _signal_group(proc.pid, signal.SIGKILL)
            proc.wait()
    ends = time.monotonic() + _KILL_AFTER_SECONDS
    while _group_alive(proc.pid):
        _signal_group(proc.pid, signal.SIGKILL)
        if time.monotonic() > ends:
            logger.error("demo: processes of a run's group did not exit")
            break
        time.sleep(0.01)
    for stream in (proc.stdin, proc.stdout):
        if stream is not None:
            with contextlib.suppress(OSError):
                stream.close()


def _group_alive(pgid: int) -> bool:
    """Whether a process of the group is still running (after reaping our own zombies)."""
    with contextlib.suppress(ChildProcessError):
        while os.waitpid(-pgid, os.WNOHANG)[0] > 0:
            pass
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    proc = Path("/proc")
    if not proc.is_dir():
        return True
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except OSError:
            continue
        # "pid (comm) state ppid pgrp ...": comm may hold spaces and parentheses.
        fields = stat[stat.rfind(")") + 2 :].split()
        if len(fields) > 2 and fields[2] == str(pgid) and fields[0] != "Z":
            return True
    return False


def _become_subreaper() -> None:
    """On Linux, let orphaned processes of a run's group be re-parented to this process,
    so that _group_alive can reap them."""
    if not sys.platform.startswith("linux"):
        return
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0)  # PR_SET_CHILD_SUBREAPER


class ProtocolError(Exception):
    """A worker sent something that is not an event frame."""


class _FrameReader:
    """Reads the length-prefixed JSON frames a worker sends, without blocking."""

    def __init__(self, stream):
        self.fd = stream.fileno()
        os.set_blocking(self.fd, False)
        self.buffer = bytearray()
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.fd, selectors.EVENT_READ)

    def read(self, timeout: float) -> list[dict] | None:
        """The events that arrived within `timeout` seconds; None once the worker has exited."""
        if not self.selector.select(timeout):
            return []
        try:
            data = os.read(self.fd, 1 << 16)
        except BlockingIOError:
            return []
        if not data:
            return None
        self.buffer += data
        messages = []
        while len(self.buffer) >= FRAME.size:
            (size,) = FRAME.unpack_from(self.buffer)
            if size > MAX_FRAME_BYTES:
                raise ProtocolError("frame too large")
            if len(self.buffer) < FRAME.size + size:
                break
            raw = bytes(self.buffer[FRAME.size : FRAME.size + size])
            del self.buffer[: FRAME.size + size]
            try:
                message = json.loads(raw)
            except ValueError as exc:
                raise ProtocolError("not JSON") from exc
            if not isinstance(message, dict):
                raise ProtocolError("not an event")
            messages.append(message)
        return messages

    def close(self) -> None:
        self.selector.close()
