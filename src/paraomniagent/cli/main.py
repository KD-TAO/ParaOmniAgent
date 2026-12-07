"""Command-line interface.

    paraomniagent run --video talk.mp4 --question "What reason is given for changing the plan?"
    paraomniagent run --video talk.mp4 --question "Who speaks first?" \\
        --option "The host" --option "The guest" --option "The narrator" --option "Nobody"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .. import __version__
from ..agent import OmniAgent
from ..config import TOOL_RESULT_LAYOUTS, AgentConfig, ModelConfig, ToolLimits, load_dotenv
from ..llm import DashScopeClient
from ..media.probe import ProbeError
from ..prompts import QUESTION_STYLES
from ..storage import MEDIA_STORES, make_store
from .console import ConsoleRenderer

REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="paraomniagent",
        description="Answer questions about long videos with a tool-using omni-modal agent.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run the agent on one video and question")
    run.add_argument("--video", required=True, help="path to a local video file")
    run.add_argument("--question", required=True)
    run.add_argument(
        "--option",
        action="append",
        dest="options",
        metavar="TEXT",
        help="an answer option; repeat for each option to ask a multiple-choice question",
    )
    run.add_argument(
        "--question-style",
        choices=QUESTION_STYLES,
        default="free",
        help="how a question without --option is posed: free (default) sends it as written; "
        "open and temporal use the open-ended and temporal-grounding evaluation templates",
    )

    model = run.add_argument_group("model")
    model.add_argument("--model", default=None, help="model name (default: qwen3.8-omni-flash)")
    model.add_argument("--region", choices=("cn", "intl"), default=None)
    model.add_argument("--reasoning-effort", choices=REASONING_EFFORTS, default=None)
    model.add_argument("--sub-reasoning-effort", choices=REASONING_EFFORTS, default=None)
    model.add_argument("--max-tokens", type=int, default=None)
    model.add_argument("--sub-max-tokens", type=int, default=None)
    model.add_argument("--temperature", type=float, default=None)
    model.add_argument("--top-p", type=float, default=None)
    model.add_argument("--seed", type=int, default=None)

    agent = run.add_argument_group("agent")
    agent.add_argument("--max-rounds", type=int, default=None)
    agent.add_argument("--tool-result-layout", choices=TOOL_RESULT_LAYOUTS, default=None)
    agent.add_argument(
        "--drop-reasoning",
        action="store_true",
        help="do not send earlier reasoning back to the model",
    )
    agent.add_argument("--output-dir", default="runs", help="where run directories are created")
    agent.add_argument(
        "--keep-media",
        action="store_true",
        help="keep extracted frames, audio, and clips after the run (deleted by default)",
    )
    agent.add_argument(
        "--media-store",
        choices=MEDIA_STORES,
        default="dashscope",
        help="how media reaches the model: DashScope temporary URLs (default) or inline "
        "Base64 (no upload endpoint needed; for short videos only, as each encoded audio or "
        "video file must be under 10 MB)",
    )

    output = run.add_argument_group("output")
    output.add_argument(
        "--show-thinking",
        action="store_true",
        help="print the main agent's thinking for each round",
    )
    output.add_argument(
        "--quiet", action="store_true", help="print only the answer and where the run was saved"
    )
    output.add_argument(
        "--json", action="store_true", help="print the saved record (answer, rounds) as JSON"
    )
    output.add_argument("--log-level", default="WARNING")

    demo = commands.add_parser(
        "demo", help='start the web demo in a browser (needs pip install "paraomniagent[demo]")'
    )
    demo.add_argument(
        "--host", default="127.0.0.1", help="address to listen on (default: this machine only)"
    )
    demo.add_argument("--port", type=int, default=7860, help="port to listen on (default: 7860)")
    demo.add_argument(
        "--runs-dir", default=None, help="where run files are kept (default: system temp dir)"
    )
    demo.add_argument(
        "--max-upload-mb", type=float, default=200, help="largest video upload (default: 200)"
    )
    demo.add_argument(
        "--max-duration-min", type=float, default=60, help="longest video (default: 60 minutes)"
    )
    demo.add_argument("--max-concurrent", type=int, default=2, help="runs at the same time")
    demo.add_argument(
        "--allow-server-key",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use DASHSCOPE_API_KEY from the environment or .env (default: enabled)",
    )
    demo.add_argument(
        "--keep-media",
        action="store_true",
        help="keep run media files on disk instead of deleting them when done",
    )
    demo.add_argument("--log-level", default="WARNING", help="server log level")
    return parser


def _model_config(args: argparse.Namespace) -> ModelConfig:
    overrides = {
        "model": args.model,
        "region": args.region,
        "reasoning_effort": args.reasoning_effort,
        "sub_reasoning_effort": args.sub_reasoning_effort,
        "max_tokens": args.max_tokens,
        "sub_max_tokens": args.sub_max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
    }
    return ModelConfig(**{k: v for k, v in overrides.items() if v is not None})


def _agent_config(args: argparse.Namespace) -> AgentConfig:
    config = AgentConfig(output_dir=Path(args.output_dir), limits=ToolLimits())
    if args.max_rounds is not None:
        config.max_rounds = args.max_rounds
    if args.tool_result_layout is not None:
        config.tool_result_layout = args.tool_result_layout
    config.keep_reasoning = not args.drop_reasoning
    config.keep_media = args.keep_media
    return config


def run_command(args: argparse.Namespace) -> int:
    if not Path(args.video).is_file():
        print(f"error: video not found: {args.video}", file=sys.stderr)
        return 2
    if args.options is not None and len(args.options) < 2:
        print(
            "error: a multiple-choice question needs at least two --option values", file=sys.stderr
        )
        return 2
    try:
        model = _model_config(args)
        config = _agent_config(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not model.api_key:
        print("error: set DASHSCOPE_API_KEY (environment or .env file)", file=sys.stderr)
        return 2

    show_live = not (args.quiet or args.json)
    renderer = ConsoleRenderer(
        show_thinking=args.show_thinking,
        spinner=None if show_live else False,
    )
    listeners = [renderer] if show_live else []
    client = DashScopeClient(model)
    store = make_store(args.media_store, model.api_key, model.upload_url, model.model)
    try:
        result = OmniAgent(client, store, model, config, listeners).run(
            args.video, args.question, args.options, question_style=args.question_style
        )
    except ProbeError as exc:
        renderer.close()
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        renderer.close()
        client.close()
        close_store = getattr(store, "close", None)
        if callable(close_store):
            close_store()

    if args.json:
        # The public record, as saved: no status, counts or token usage.
        payload = json.loads(result.trajectory_path.read_text(encoding="utf-8"))
        print(json.dumps(payload["record"], ensure_ascii=False, indent=2))
    else:
        if args.quiet:
            renderer.outcome(result.record)
        renderer.saved(str(result.trajectory_path))
    return 0 if result.record.status == "clean" else 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    load_dotenv()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.WARNING),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.command == "run":
        return run_command(args)
    if args.command == "demo":
        return demo_command(args)
    parser.error(f"unknown command {args.command!r}")
    return 2


def demo_command(args: argparse.Namespace) -> int:
    from ..demo import MissingDependencies, check_dependencies

    try:
        check_dependencies()
    except MissingDependencies as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    import uvicorn

    from ..demo.app import create_app
    from ..demo.runs import DemoSettings

    runs_dir = Path(args.runs_dir) if args.runs_dir else (Path("runs") if args.keep_media else None)
    settings = DemoSettings(
        runs_dir=runs_dir,
        max_upload_mb=args.max_upload_mb,
        max_duration_min=args.max_duration_min,
        max_concurrent=args.max_concurrent,
        allow_server_key=args.allow_server_key,
        keep_media=args.keep_media,
    )
    app = create_app(settings)
    # Where this machine reaches the server: a wildcard address is not one.
    host = {"": "127.0.0.1", "0.0.0.0": "127.0.0.1", "::": "::1"}.get(args.host, args.host)
    host = f"[{host}]" if ":" in host else host
    print(f"ParaOmniAgent demo: open http://{host}:{args.port} (Ctrl+C to stop)", flush=True)
    if args.keep_media:
        print(f"Keeping run trajectories and media in {app.state.manager.runs_root}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level.lower())
    return 0
