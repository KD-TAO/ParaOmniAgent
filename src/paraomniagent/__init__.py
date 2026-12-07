"""ParaOmniAgent: an agentic harness for long audio-video understanding."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace

from .agent import OmniAgent, RunResult
from .config import AgentConfig, ModelConfig, ToolLimits, load_dotenv
from .trajectory import Listener

__version__ = "0.1.1"

__all__ = [
    "AgentConfig",
    "ModelConfig",
    "OmniAgent",
    "RunResult",
    "ToolLimits",
    "__version__",
    "run_agent",
]


def run_agent(
    video: str,
    question: str,
    options: Sequence[str] | None = None,
    *,
    model: ModelConfig | None = None,
    config: AgentConfig | None = None,
    listeners: Iterable[Listener] = (),
    media_store: str = "dashscope",
    question_style: str = "free",
    keep_media: bool | None = None,
    verbose: bool = True,
    show_thinking: bool = False,
) -> RunResult:
    """Run the agent once against DashScope.

    model: endpoint and sampling configuration. When omitted, defaults are read
    from environment variables and a local .env file (without overriding
    existing environment variables).
    media_store: "dashscope" (temporary URLs, default) or "base64" (inline data URLs).
    question_style: how a question without options is posed: "free" (the text as
    written, default), or the evaluation templates "open" and "temporal".
    keep_media: override AgentConfig.keep_media (False by default, deleting
    extracted media after trajectory.json is written).
    verbose: print live progress (metadata, rounds, tool calls, sub-agents, and
    a TTY waiting indicator) to stdout while running (True by default). The
    final answer itself is not printed so callers can display result.record.answer
    without duplication. Set False for silent execution.
    show_thinking: when verbose is True, also print the main agent's thinking
    for each round (False by default).
    """
    from .cli.console import ConsoleRenderer
    from .llm import DashScopeClient
    from .storage import make_store

    if model is None:
        load_dotenv()
        model = ModelConfig()
    if keep_media is not None:
        config = (
            replace(config, keep_media=keep_media)
            if config is not None
            else AgentConfig(keep_media=keep_media)
        )
    renderer = ConsoleRenderer(show_thinking=show_thinking, show_answer=False) if verbose else None
    all_listeners = list(listeners)
    if renderer is not None:
        all_listeners.append(renderer)
    client = DashScopeClient(model)
    store = make_store(media_store, model.api_key, model.upload_url, model.model)
    try:
        agent = OmniAgent(client, store, model, config, all_listeners)
        return agent.run(video, question, options, question_style=question_style)
    finally:
        if renderer is not None:
            renderer.close()
        client.close()
        close_store = getattr(store, "close", None)
        if callable(close_store):
            close_store()
