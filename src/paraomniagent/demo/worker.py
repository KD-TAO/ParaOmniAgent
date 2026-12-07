"""The process that carries out one web demo run.

The demo server starts `python -m paraomniagent.demo.worker` in a session of
its own for every run, so the run and the ffmpeg processes it starts form one
process group that the server can stop as a whole. The job, with the visitor's
API key, arrives on stdin as a pickle, never in the command line or the
environment; after it, stdin carries only stop requests. Events go back on
stdout as length-prefixed JSON frames, already without the key.

Should the server go away (stdin ends), the run stops, and once the grace
period has passed the process kills its own group.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import resource
import signal
import struct
import sys
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from ..agent import OmniAgent
from ..config import AgentConfig, ModelConfig
from ..llm.types import ChatClient
from ..redact import Redactor
from ..storage import MediaStore, make_store

logger = logging.getLogger(__name__)

FRAME = struct.Struct(">I")
MAX_FRAME_BYTES = 32 << 20
STOP = b"stop\n"
# Server-private event carrying redacted conversation history for follow-ups.
INTERNAL_CONTEXT_EVENT = "_context"

ClientFactory = Callable[[ModelConfig], ChatClient]
StoreFactory = Callable[[ModelConfig], MediaStore]


def dashscope_client(model: ModelConfig) -> ChatClient:
    from ..llm import DashScopeClient

    return DashScopeClient(model)


def dashscope_store(model: ModelConfig) -> MediaStore:
    return make_store("dashscope", model.api_key, model.upload_url, model.model)


@dataclass
class Job:
    """What a worker needs for one run. The factories must be importable by name."""

    run_id: str
    directory: str
    video: str
    question: str
    options: list[str]
    question_style: str
    model: ModelConfig
    # The run's time limit, a time.monotonic() value of the server, which runs on
    # the same machine and so shares the clock; the run stops itself then.
    deadline: float
    grace: float
    # Bytes of media and trajectory the run may write (AgentConfig.max_output_bytes).
    max_output_bytes: int | None
    # Local directories and their placeholders, for error messages shown to visitors.
    paths: dict[str, str]
    client_factory: ClientFactory = dashscope_client
    store_factory: StoreFactory = dashscope_store
    # Optional prior conversation history and isolated media subdir for follow-up turns.
    initial_messages: list[dict] | None = None
    media_subdir: str | None = None
    exist_ok: bool = False


def encode(message: dict) -> bytes:
    data = json.dumps(message, ensure_ascii=False).encode()
    if len(data) > MAX_FRAME_BYTES:
        stand_in = {"type": message.get("type"), "t": message.get("t"), "omitted": True}
        data = json.dumps(stand_in).encode()
    return FRAME.pack(len(data)) + data


class _Channel:
    """Sends events to the server; sub-agent threads share it."""

    def __init__(self, fd: int):
        self._fd = fd
        self._lock = threading.Lock()
        self._broken = False

    def send(self, event: dict) -> None:
        frame = memoryview(encode(event))
        with self._lock:
            if self._broken:
                return
            try:
                while frame:
                    frame = frame[os.write(self._fd, frame) :]
            except OSError:
                # The server is gone; _listen stops the run.
                self._broken = True


def _listen(stdin, stop: threading.Event, grace: float) -> None:
    """Set `stop` on request; when stdin ends, stop and, after `grace`, kill the group."""
    for line in stdin:
        if line == STOP:
            stop.set()
    stop.set()
    time.sleep(grace)
    os.killpg(0, signal.SIGKILL)


def close_all(resources: Iterable[object]) -> None:
    """Close every resource, even when closing one of them raises."""
    for item in resources:
        close = getattr(item, "close", None)
        if not callable(close):
            continue
        try:
            close()
        except BaseException as exc:
            logger.warning("closing %s failed: %s", type(item).__name__, type(exc).__name__)


def main() -> int:
    channel = _Channel(os.dup(1))
    # Anything else written to stdout goes to stderr, never into the event channel.
    os.dup2(2, 1)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    job: Job = pickle.load(sys.stdin.buffer)
    if job.max_output_bytes is not None:
        # A backstop below the run's budget: no file this process or its ffmpeg
        # writes can be larger, and a write past it fails instead of killing.
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (job.max_output_bytes, job.max_output_bytes))
    stop = threading.Event()
    threading.Thread(target=_listen, args=(sys.stdin.buffer, stop, job.grace), daemon=True).start()
    resources: list[object] = []
    try:
        client = job.client_factory(job.model)
        resources.append(client)
        store = job.store_factory(job.model)
        resources.insert(0, store)
        agent = OmniAgent(
            client,
            store,
            job.model,
            AgentConfig(
                output_dir=Path(job.directory),
                max_output_bytes=job.max_output_bytes,
                keep_media=True,
            ),
            listeners=[channel.send],
            redactor=Redactor(paths=job.paths, hide_paths=True),
        )
        result = agent.run(
            job.video,
            job.question,
            job.options or None,
            run_id=job.run_id,
            question_style=job.question_style,
            stop=stop,
            deadline=job.deadline,
            initial_messages=job.initial_messages,
            media_subdir=job.media_subdir,
            exist_ok=job.exist_ok,
        )
        if result.record.status == "clean" and result.messages:
            channel.send({"type": INTERNAL_CONTEXT_EVENT, "messages": result.messages})
        return 0
    except BaseException as exc:
        # Only the type: a message could quote the key or a local path.
        logger.error("demo run %s failed: %s", job.run_id, type(exc).__name__)
        return 1
    finally:
        close_all(resources)


if __name__ == "__main__":
    status = main()
    logging.shutdown()
    sys.stderr.flush()
    # Skip interpreter shutdown: the thread reading stdin would block it.
    os._exit(status)
