"""Runtime configuration.

Values come from three places, highest priority first: explicit arguments
(e.g. CLI flags), environment variables, and the defaults below.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_MODEL = "qwen3.8-omni-flash"

# DashScope hosts per region. The API key must belong to the same region.
REGION_HOSTS = {
    "cn": "https://dashscope.aliyuncs.com",
    "intl": "https://dashscope-intl.aliyuncs.com",
}
CHAT_PATH = "/compatible-mode/v1"
UPLOAD_PATH = "/api/v1/uploads"

# How a tool result is delivered back to the model.
#   "tool":      one role="tool" message per call with frames and audio in its
#                content. Video clips follow in a role="user" message, because
#                the endpoint drops a video's audio track inside tool messages.
#   "tool+user": a text-only role="tool" message per call; all media follows in
#                role="user" messages. Use this if the endpoint rejects media
#                inside tool messages.
TOOL_RESULT_LAYOUTS = ("tool", "tool+user")


@dataclass
class ModelConfig:
    """Endpoint and sampling settings for the main agent and its sub-agents."""

    model: str = DEFAULT_MODEL
    api_key: str = ""
    region: str = ""
    base_url: str = ""
    upload_url: str = ""
    # Main agent. qwen3.8-omni-flash thinks by default; "none" turns it off.
    max_tokens: int = 16384
    reasoning_effort: str | None = "high"
    # Sub-agents are perception reporters and run without thinking by default.
    sub_max_tokens: int = 4096
    sub_reasoning_effort: str | None = "none"
    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None
    timeout: float = 900.0
    max_retries: int = 6

    def __post_init__(self) -> None:
        self.api_key = self.api_key or os.environ.get("DASHSCOPE_API_KEY", "")
        self.region = self.region or os.environ.get("DASHSCOPE_REGION", "cn")
        if self.region not in REGION_HOSTS:
            raise ValueError(f"unknown region {self.region!r}; choose from {sorted(REGION_HOSTS)}")
        host = REGION_HOSTS[self.region]
        self.base_url = (
            self.base_url or os.environ.get("DASHSCOPE_BASE_URL", "") or host + CHAT_PATH
        ).rstrip("/")
        self.upload_url = (
            self.upload_url or os.environ.get("DASHSCOPE_UPLOAD_URL", "") or host + UPLOAD_PATH
        )


@dataclass
class ToolLimits:
    """Per-call limits. They match the tool descriptions shown to the model."""

    max_frames: int = 128
    max_audio_seconds: float = 1200.0
    max_clip_seconds: float = 600.0
    min_clip_seconds: float = 3.0
    max_parallel_subagents: int = 5
    # Optional total pixel budget across all frames of one clip, enforced by
    # the endpoint. None leaves the endpoint's default in place.
    clip_total_pixels: int | None = None


@dataclass
class AgentConfig:
    """Behaviour of the agent loop."""

    max_rounds: int = 32
    # Times a malformed model turn (bad arguments, unknown tool, empty reply) is
    # re-requested before the run is marked format_error. Also the times a
    # sub-agent reply that is not a complete report is re-requested.
    format_retries: int = 3
    # Times a failed media extraction is retried before the run is marked error.
    tool_retries: int = 3
    # Send each turn's reasoning back with the conversation history.
    keep_reasoning: bool = True
    tool_result_layout: str = "tool"
    limits: ToolLimits = field(default_factory=ToolLimits)
    output_dir: Path = Path("runs")
    # Keep extracted frames, audio and clips after the run finishes (deleted by default).
    keep_media: bool = False
    # Bytes of media and trajectory one run may write; None for no limit. Media
    # that might not fit is not extracted, and the run ends with an error.
    max_output_bytes: int | None = None

    def __post_init__(self) -> None:
        if self.tool_result_layout not in TOOL_RESULT_LAYOUTS:
            raise ValueError(
                f"tool_result_layout must be one of {TOOL_RESULT_LAYOUTS}, "
                f"got {self.tool_result_layout!r}"
            )
        self.output_dir = Path(self.output_dir)


def load_dotenv(path: str | Path = ".env") -> None:
    """Load KEY=VALUE lines from a .env file without overriding existing variables."""
    env_file = Path(path)
    if not env_file.is_file():
        return
    for raw in env_file.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.removeprefix("export ").strip()
        value = value.strip().strip("'\"")
        os.environ.setdefault(key, value)
