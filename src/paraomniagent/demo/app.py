"""The demo's HTTP server: a static page, a JSON and server-sent-events API.

GET  /                               the page
GET  /api/config                     what the page needs to know about this server
POST /api/runs                       start a run (multipart: video, question, ...;
                                     uses DASHSCOPE_API_KEY or X-DashScope-API-Key)
DELETE /api/runs/{id}                release a finished run's files
GET  /api/runs/{id}/events           the run's events as server-sent events
POST /api/runs/{id}/followup         ask a follow-up question on an existing run
POST /api/runs/{id}/cancel           stop the current turn
GET  /api/runs/{id}/trajectory       the finished trajectory, without local paths
GET  /api/runs/{id}/video            the run's uploaded source video
POST /api/replays                    upload a trajectory.json or a run zip
GET  /api/replays/{id}               the uploaded trajectory
GET  /api/{runs|replays}/{id}/media/{path}   a frame, audio segment or clip
GET  /api/{runs|replays}/{id}/peaks?file=…   waveform of an audio segment
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import threading
import wave
from collections.abc import AsyncIterator
from pathlib import Path

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from ..cli.main import REASONING_EFFORTS
from ..config import DEFAULT_MODEL, ModelConfig
from ..media.probe import ProbeError, VideoInfo, parse_probe, probe_command
from ..prompts import QUESTION_STYLES
from ..redact import Redactor
from .forms import Form, FormError, read_form
from .media import media_type as _media_type
from .media import safe_path, wav_peaks
from .replay import ReplayError, redact
from .runs import (
    VIDEO_SUFFIXES,
    ClientFactory,
    DemoSettings,
    Refused,
    RunManager,
    StoreFactory,
    valid_id,
)

STATIC = Path(__file__).parent / "static"
# Optional per-request DashScope key header; falls back to DASHSCOPE_API_KEY when enabled.
KEY_HEADER = "X-DashScope-API-Key"
# Room for the text fields of a form next to its file.
_FORM_OVERHEAD = 1 << 20
_MAX_OPTIONS = 26
_MAX_OPTION_CHARS = 500
_PROBE_SECONDS = 60.0
_VIDEO_TYPES = {
    ".mp4": "video/mp4",
    ".m4v": "video/x-m4v",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".avi": "video/x-msvideo",
}

logger = logging.getLogger(__name__)

CSP = "; ".join(
    [
        "default-src 'self'",
        "script-src 'self'",
        "style-src 'self'",
        "img-src 'self' blob: data:",
        "media-src 'self' blob:",
        "font-src 'self'",
        "connect-src 'self'",
        "object-src 'none'",
        "base-uri 'none'",
        "form-action 'self'",
    ]
)
SECURITY_HEADERS = [
    (b"content-security-policy", CSP.encode()),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
]


def _revalidate_path(scope: dict) -> bool:
    """HTML, JS and CSS always revalidate so a refresh never mixes old scripts with new markup."""
    root_path = scope.get("root_path", "")
    path = scope["path"]
    if root_path and path.startswith(root_path):
        path = path[len(root_path) :] or "/"
    return path == "/" or (path.startswith("/static/") and path.endswith((".html", ".js", ".css")))


class _SecurityHeaders:
    """Adds the content security policy and related headers to every response."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        revalidate = _revalidate_path(scope)

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", [])) + SECURITY_HEADERS
                if revalidate and not any(k.lower() == b"cache-control" for k, _ in headers):
                    headers.append((b"cache-control", b"no-cache"))
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def _declared_too_large(request: Request, limit: int) -> bool:
    declared = request.headers.get("content-length")
    return bool(declared and declared.isdigit() and int(declared) > limit)


async def _read_json_object(request: Request, limit: int) -> dict:
    if _declared_too_large(request, limit):
        raise FormError("The request body is too large.", status=413)
    buf = bytearray()
    async for chunk in request.stream():
        buf += chunk
        if len(buf) > limit:
            raise FormError("The request body is too large.", status=413)
    try:
        parsed = json.loads(buf.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise FormError("Send a JSON body with a question.") from exc
    if not isinstance(parsed, dict):
        raise FormError("Send a JSON body with a question.")
    return parsed


def _options(form: Form) -> list[str]:
    return [o.strip() for o in form.getlist("option") if o.strip()]


def _display_name(filename: str | None, redactor: Redactor) -> str:
    """The uploaded file's name, for display only; never used as a path.

    It is cleaned with the visitor's key while the key is at hand, so nothing
    shown later can bring the key back.
    """
    name = Path(filename or "video").name
    name = redactor.text("".join(ch for ch in name if ch.isprintable()))
    return name[:120] or "video"


async def _probe(path: Path) -> VideoInfo:
    """ffprobe the upload. If the request is cancelled, ffprobe is killed and reaped
    before the cancellation goes on, so nothing still reads the file afterwards."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *probe_command(str(path)),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except OSError as exc:
        raise ProbeError(f"ffprobe failed: {exc}") from exc
    try:
        output, _ = await asyncio.wait_for(proc.communicate(), _PROBE_SECONDS)
    except BaseException as exc:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        await _reaped(proc)
        if isinstance(exc, asyncio.TimeoutError):
            raise ProbeError("ffprobe timed out") from exc
        raise
    if proc.returncode:
        raise ProbeError("ffprobe failed")
    return parse_probe(output.decode("utf-8", errors="replace"), str(path))


async def _reaped(proc: asyncio.subprocess.Process) -> None:
    """Wait for a killed process to exit, even if the waiting task is cancelled again."""
    while True:
        try:
            await asyncio.shield(proc.wait())
            return
        except asyncio.CancelledError:
            if proc.returncode is not None:
                return


def create_app(
    settings: DemoSettings | None = None,
    client_factory: ClientFactory | None = None,
    store_factory: StoreFactory | None = None,
) -> Starlette:
    """Build the demo app.

    The factories replace the DashScope client and media store (tests). They are
    called in each run's worker process, so they must be importable by name.
    """
    settings = settings or DemoSettings()
    manager = RunManager(settings, client_factory, store_factory)
    replays = manager.replays

    def server_key() -> str:
        if not settings.allow_server_key:
            return ""
        return os.environ.get("DASHSCOPE_API_KEY", "").strip()

    # ── pages and configuration ──────────────────────────────────────────

    async def index(request: Request) -> Response:
        return FileResponse(STATIC / "index.html", media_type="text/html")

    async def config(request: Request) -> Response:
        return JSONResponse(
            {
                "model": DEFAULT_MODEL,
                "api_key_header": KEY_HEADER,
                "server_key": bool(server_key()),
                "keep_media": settings.keep_media,
                "max_upload_mb": settings.max_upload_mb,
                "max_duration_min": settings.max_duration_min,
                "max_replay_mb": settings.max_replay_mb,
                "max_question_chars": settings.max_question_chars,
                "video_suffixes": list(VIDEO_SUFFIXES),
                "question_styles": list(QUESTION_STYLES),
                "reasoning_efforts": list(REASONING_EFFORTS),
            }
        )

    # ── runs ─────────────────────────────────────────────────────────────

    def too_large() -> Response:
        return _error(413, f"The upload is larger than {settings.max_upload_mb:g} MB.")

    async def start_run(request: Request) -> Response:
        # Everything that can refuse a run without its upload is decided before
        # any of the body is read: the key (a header, never a form field), the
        # declared size, a run slot with the run's storage, and an upload slot.
        if manager.closed:
            return _error(503, "The demo is shutting down.")
        # Never let ModelConfig fall back to the server's key on its own.
        api_key = request.headers.get(KEY_HEADER, "").strip() or server_key()
        if not api_key:
            return _error(400, "Set DASHSCOPE_API_KEY in your environment or .env file.")
        limit = settings.max_upload_bytes + _FORM_OVERHEAD
        if _declared_too_large(request, limit):
            return too_large()
        try:
            ticket = manager.admit_run()
        except Refused as refused:
            return _error(refused.status, refused.message)
        except Exception as exc:
            logger.error("demo: could not admit a run: %s", type(exc).__name__)
            return _error(500, "The server could not start the run.")
        # Until the run starts, this request owns the ticket; nothing else runs
        # for it, so giving it back here is safe even when the request is cancelled.
        try:
            if not manager.admit_upload():
                return _error(429, "The demo is busy; try again in a minute.")
            # The video is written straight into the run directory, inside its storage.
            path = ticket.dir / "input.upload"
            try:
                form = await read_form(
                    request,
                    file_field="video",
                    dest=path,
                    max_body=limit,
                    max_file=settings.max_upload_bytes,
                )
            except FormError as exc:
                if exc.status == 413:
                    return too_large()
                return _error(exc.status, str(exc))
            finally:
                manager.end_upload()
            refused = _check_run_form(form)
            if refused is not None:
                return refused
            video = path.rename(ticket.dir / f"input{Path(form.filename or '').suffix.lower()}")
            try:
                info = await _probe(video)
            except ProbeError:
                return _error(400, "The file is not a readable video.")
            if info.width <= 0 or info.height <= 0:
                return _error(400, "The file has no video stream.")
            if info.duration > settings.max_duration_min * 60:
                return _error(400, f"Videos are limited to {settings.max_duration_min:g} minutes.")
            effort = form.text("reasoning_effort")
            model = ModelConfig(api_key=api_key, **({"reasoning_effort": effort} if effort else {}))
            run = manager.start(
                ticket,
                video,
                video_name=_display_name(form.filename, Redactor([api_key])),
                question=form.text("question"),
                options=_options(form),
                question_style=form.text("question_style") or "free",
                model=model,
            )
            return JSONResponse({"run_id": run.id}, status_code=201)
        except Exception as exc:
            # Only the type is logged; no message, path or key reaches the client.
            logger.error("demo: could not start a run: %s", type(exc).__name__)
            return _error(500, "The server could not start the run.")
        finally:
            # A no-op once the run started and owns the ticket.
            ticket.abandon()

    def _check_run_form(form: Form) -> Response | None:
        question = form.text("question")
        if not question or len(question) > settings.max_question_chars:
            return _error(400, f"Ask a question of 1 to {settings.max_question_chars} characters.")
        options = _options(form)
        if options and not 2 <= len(options) <= _MAX_OPTIONS:
            return _error(400, f"A multiple-choice question needs 2 to {_MAX_OPTIONS} options.")
        if any(len(o) > _MAX_OPTION_CHARS for o in options):
            return _error(400, f"Options are limited to {_MAX_OPTION_CHARS} characters.")
        question_style = form.text("question_style") or "free"
        if question_style not in QUESTION_STYLES:
            return _error(400, f"question_style must be one of {', '.join(QUESTION_STYLES)}.")
        effort = form.text("reasoning_effort")
        if effort and effort not in REASONING_EFFORTS:
            return _error(400, f"reasoning_effort must be one of {', '.join(REASONING_EFFORTS)}.")
        if form.filename is None:
            return _error(400, "Choose a video file.")
        if Path(form.filename).suffix.lower() not in VIDEO_SUFFIXES:
            return _error(415, f"Supported videos: {', '.join(VIDEO_SUFFIXES)}.")
        return None

    async def run_events(request: Request) -> Response:
        run = manager.get(request.path_params["run_id"])
        if run is None:
            return _error(404, "No such run.")
        last = request.headers.get("last-event-id") or request.query_params.get("after", "")
        start = int(last) + 1 if last.isdigit() else 0

        async def stream() -> AsyncIterator[bytes]:
            seen = start
            while True:
                batch, finished = run.snapshot(seen)
                last_index = batch[-1][0] if batch else -1
                for index, event in batch:
                    payload = event
                    if event.get("type") == "done" and (index < last_index or not finished):
                        payload = {**event, "more": True}
                    data = json.dumps(payload, ensure_ascii=False)
                    yield f"id: {index}\nevent: {event['type']}\ndata: {data}\n\n".encode()
                    seen = index + 1
                if finished and not batch:
                    return
                if not batch and not await run.wait(seen, settings.heartbeat_seconds):
                    yield b": ping\n\n"

        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        return StreamingResponse(stream(), media_type="text/event-stream", headers=headers)

    async def followup_run(request: Request) -> Response:
        if manager.closed:
            return _error(503, "The demo is shutting down.")
        api_key = request.headers.get(KEY_HEADER, "").strip() or server_key()
        if not api_key:
            return _error(400, "Set DASHSCOPE_API_KEY in your environment or .env file.")
        limit = settings.max_question_chars * 4 + 4096
        try:
            body = await _read_json_object(request, limit)
        except FormError as exc:
            return _error(exc.status, str(exc))
        raw_q = body.get("question")
        question = raw_q.strip() if isinstance(raw_q, str) else ""
        if not question or len(question) > settings.max_question_chars:
            return _error(400, f"Ask a question of 1 to {settings.max_question_chars} characters.")
        run_id = request.path_params["run_id"]
        existing = manager.get(run_id)
        if existing is None:
            return _error(404, "No such run.")
        effort = existing.reasoning_effort
        model = ModelConfig(api_key=api_key, **({"reasoning_effort": effort} if effort else {}))
        try:
            run, turn_number = manager.followup(run_id, question=question, model=model)
        except Refused as refused:
            return _error(refused.status, refused.message)
        except Exception as exc:
            logger.error("demo: could not start a follow-up: %s", type(exc).__name__)
            return _error(500, "The server could not start the follow-up.")
        return JSONResponse({"run_id": run.id, "turn": turn_number}, status_code=201)

    async def run_video(request: Request) -> Response:
        run = manager.get(request.path_params["run_id"])
        if run is None or run.evicted or not run.video.is_file() or run.video.is_symlink():
            return _error(404, "No such video.")
        mime = _VIDEO_TYPES.get(run.video.suffix.lower(), "application/octet-stream")
        return FileResponse(run.video, media_type=mime)

    async def cancel_run(request: Request) -> Response:
        run = manager.get(request.path_params["run_id"])
        if run is None:
            return _error(404, "No such run.")
        run.stop.set()
        return JSONResponse({"status": "finished" if run.finished else "cancelling"}, 202)

    async def delete_run(request: Request) -> Response:
        run_id = request.path_params["run_id"]
        if not valid_id(run_id):
            return _error(404, "No such run.")
        if settings.keep_media:
            return JSONResponse({"deleted": False, "kept": True})
        return JSONResponse({"deleted": manager.release(run_id)})

    async def run_trajectory(request: Request) -> Response:
        run = manager.get(request.path_params["run_id"])
        if run is None:
            return _error(404, "No such run.")
        if not run.finished:
            return _error(404, "The run has no trajectory yet.")
        if not run.trajectory_path.is_file():
            return _error(404, "The run kept no trajectory; its last event says why.")
        document = json.loads(run.trajectory_path.read_text(encoding="utf-8"))
        headers = {"Content-Disposition": 'attachment; filename="trajectory.json"'}
        body = redact(document, run.video_name, run.paths)
        return JSONResponse(body, headers=headers)

    # ── replays ──────────────────────────────────────────────────────────

    async def upload_replay(request: Request) -> Response:
        if manager.closed:
            return _error(503, "The demo is shutting down.")
        max_file = max(settings.max_upload_bytes, settings.max_replay_bytes)
        limit = max_file + _FORM_OVERHEAD
        if _declared_too_large(request, limit):
            return _error(413, "The upload is too large.")
        try:
            ticket = manager.admit_replay(limit)
        except Refused as refused:
            return _error(refused.status, refused.message)
        except Exception as exc:
            logger.error("demo: could not admit a replay: %s", type(exc).__name__)
            return _error(500, "The replay could not be imported.")
        # The request owns the ticket until the import starts; then the import's
        # thread does, and ends it whether or not anyone still waits for it.
        started = False
        try:
            upload = ticket.dir / "upload"
            try:
                form = await read_form(
                    request, file_field="file", dest=upload, max_body=limit, max_file=max_file
                )
            except FormError as exc:
                return _error(exc.status, str(exc))
            if form.filename is None:
                return _error(400, "Choose a trajectory.json or a run .zip file.")
            suffix = Path(form.filename).suffix.lower()
            if suffix not in (".json", ".zip"):
                return _error(415, "Upload a trajectory.json or a run .zip file.")
            if suffix == ".json" and form.file_size > settings.max_replay_bytes:
                return _error(413, "The trajectory is too large.")
            cancel = threading.Event()

            def work():
                if suffix == ".json":
                    return replays.import_json(ticket.key, ticket.dir, upload, cancel)
                return replays.import_archive(ticket.key, ticket.dir, upload, cancel)

            def release() -> None:
                replay = replays.get(ticket.key)
                if replay is None:
                    ticket.abandon()
                else:
                    ticket.settle(replay.size)

            started = True
            try:
                replay = await manager.offload(work, release)
            except asyncio.CancelledError:
                # No one will learn this replay's id, so it must not be kept.
                cancel.set()
                replays.discard(ticket.key)
                raise
            return JSONResponse({"replay_id": replay.id}, status_code=201)
        except ReplayError as exc:
            return _error(exc.status, str(exc))
        except Exception as exc:
            logger.error("demo: could not import a replay: %s", type(exc).__name__)
            return _error(500, "The replay could not be imported.")
        finally:
            if not started:
                ticket.abandon()

    async def get_replay(request: Request) -> Response:
        replay_id = request.path_params["replay_id"]
        replay = replays.get(replay_id) if valid_id(replay_id) else None
        if replay is None:
            return _error(404, "No such replay.")
        return JSONResponse(replay.document)

    # ── media ────────────────────────────────────────────────────────────

    def media_base(kind: str, item_id: str) -> Path | None:
        if not valid_id(item_id):
            return None
        if kind == "runs":
            run = manager.get(item_id)
            return run.out_dir if run else None
        if kind == "replays":
            replay = replays.get(item_id)
            return replay.dir if replay else None
        return None

    async def media(request: Request) -> Response:
        base = media_base(request.path_params["kind"], request.path_params["item_id"])
        path = safe_path(base, request.path_params["path"]) if base else None
        if path is None:
            return _error(404, "No such file.")
        return FileResponse(path, media_type=_media_type(path))

    async def peaks(request: Request) -> Response:
        base = media_base(request.path_params["kind"], request.path_params["item_id"])
        path = safe_path(base, request.query_params.get("file", "")) if base else None
        if path is None or path.suffix.lower() != ".wav":
            return _error(404, "No such audio file.")
        count = request.query_params.get("count", "400")
        number = int(count) if count.isdigit() else 400
        release = manager.admit_peaks()
        if release is None:
            return _error(429, "The demo is busy; try again in a moment.")
        # The calculation holds its slot until it ends, even if this request is cancelled.
        try:
            values = await manager.offload(lambda: wav_peaks(path, number), release)
        except (ValueError, EOFError, OSError, wave.Error):
            return _error(415, "Unsupported audio file.")
        return JSONResponse({"peaks": values})

    # ── app ──────────────────────────────────────────────────────────────

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette):
        sweeper = asyncio.create_task(_sweep_forever(manager))
        try:
            yield
        finally:
            sweeper.cancel()
            manager.close()

    kinds = "{kind:str}"
    routes = [
        Route("/", index),
        Route("/api/config", config),
        Route("/api/runs", start_run, methods=["POST"]),
        Route("/api/runs/{run_id:str}", delete_run, methods=["DELETE"]),
        Route("/api/runs/{run_id:str}/events", run_events),
        Route("/api/runs/{run_id:str}/followup", followup_run, methods=["POST"]),
        Route("/api/runs/{run_id:str}/cancel", cancel_run, methods=["POST"]),
        Route("/api/runs/{run_id:str}/trajectory", run_trajectory),
        Route("/api/runs/{run_id:str}/video", run_video),
        Route("/api/replays", upload_replay, methods=["POST"]),
        Route("/api/replays/{replay_id:str}", get_replay),
        Route(f"/api/{kinds}/{{item_id:str}}/media/{{path:path}}", media),
        Route(f"/api/{kinds}/{{item_id:str}}/peaks", peaks),
        Mount("/static", StaticFiles(directory=STATIC), name="static"),
    ]
    app = Starlette(routes=routes, middleware=[Middleware(_SecurityHeaders)], lifespan=lifespan)
    app.state.manager = manager
    return app


async def _sweep_forever(manager: RunManager, interval: float = 60.0) -> None:
    while True:
        await asyncio.sleep(interval)
        await asyncio.to_thread(manager.sweep)
