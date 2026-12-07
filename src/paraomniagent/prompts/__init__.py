"""Prompts and tool schemas.

The templates are the ones the agent was trained with. The tool schemas are
sent through the API's `tools` parameter, and the endpoint's chat template
renders them into the system turn. `render_reference_system_prompt()` builds
that rendered form locally, so tests can check it against the training prompt.
"""

from __future__ import annotations

import json
import string
from functools import cache
from importlib import resources

from ..timecode import format_timecode

_TEMPLATES = resources.files(__package__) / "templates"

# Tool section of the chat template that the endpoint wraps around `tools`.
_TOOLS_HEADER = "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
_TOOLS_FOOTER = (
    "\n</tools>\n\n"
    "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\n"
    "value_1\n</parameter>\n<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n"
    "<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> "
    "block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language "
    "BEFORE the function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your "
    "current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>\n\n"
)

MEDIA_LABELS = {"sample_frames": "Frames", "get_audio": "Audio", "get_clip": "Clip"}

# How a question without options is posed. "free" is the preamble and video
# metadata of the training templates followed by the user's text; "open" and
# "temporal" are the training templates used for evaluation.
QUESTION_STYLES = ("free", "open", "temporal")


def _read(name: str) -> str:
    return (_TEMPLATES / name).read_text(encoding="utf-8")


@cache
def system_prompt() -> str:
    """The agent's role and strategy; tool definitions travel separately."""
    return _read("system.md")


@cache
def tool_schemas() -> tuple[dict, ...]:
    """The four tool schemas in OpenAI `tools` format."""
    return tuple(json.loads(_read("tools.json")))


@cache
def subagent_system_prompt() -> str:
    return _read("subagent_system.md")


@cache
def _user_templates() -> dict[str, str]:
    return json.loads(_read("user_templates.json"))


def render_reference_system_prompt() -> str:
    """The system turn as the chat template renders it: tools first, then the role."""
    lines = "\n".join(json.dumps(tool, ensure_ascii=False) for tool in tool_schemas())
    return _TOOLS_HEADER + lines + _TOOLS_FOOTER + system_prompt()


def _video_fields(duration: float, has_audio: bool) -> dict:
    return {
        "duration_hms": format_timecode(duration),
        "duration_sec": int(duration),
        "has_audio": "true" if has_audio else "false",
    }


def build_mcq_prompt(duration: float, has_audio: bool, question: str, options: list[str]) -> str:
    """Multiple-choice prompt. The training template has four options; others are adapted."""
    if not 2 <= len(options) <= len(string.ascii_uppercase):
        raise ValueError(f"a multiple-choice question needs 2-26 options, got {len(options)}")
    template = _user_templates()["MCQ"]
    letters = string.ascii_uppercase[: len(options)]
    if len(options) != 4:
        choice_list = (
            ", ".join(letters[:-1]) + (", or " if len(options) > 2 else " or ") + letters[-1]
        )
        template = template.replace("(A, B, C, or D)", f"({choice_list})")
        four = "\n".join(f"{c}. {{option_{c.lower()}}}" for c in "ABCD")
        rendered = "\n".join(f"{c}. {{option_{c.lower()}}}" for c in letters)
        template = template.replace(four, rendered)
    fields = _video_fields(duration, has_audio) | {"question": question}
    fields |= {f"option_{c.lower()}": text for c, text in zip(letters, options, strict=True)}
    return template.format(**fields)


def build_open_prompt(duration: float, has_audio: bool, question: str) -> str:
    """Open-ended evaluation prompt: asks for a detailed, descriptive answer."""
    fields = _video_fields(duration, has_audio) | {"question": question}
    return _user_templates()["OpenQA"].format(**fields)


def build_temporal_prompt(duration: float, has_audio: bool, question: str) -> str:
    """Temporal grounding evaluation prompt: the answer is a START-END range in seconds."""
    fields = _video_fields(duration, has_audio) | {"question": question}
    return _user_templates()["Temporal"].format(**fields)


def build_free_prompt(duration: float, has_audio: bool, question: str) -> str:
    """The training preamble and video metadata, then the user's question as written."""
    template = _user_templates()["OpenQA"]
    preamble = template[: template.index("This is an open-ended question.")]
    return preamble.format(**_video_fields(duration, has_audio)) + f"Question: {question}"


def build_question_prompt(
    style: str, duration: float, has_audio: bool, question: str, options: list[str]
) -> str:
    """The user prompt: multiple choice when there are options, otherwise by `style`."""
    if options:
        return build_mcq_prompt(duration, has_audio, question, options)
    builders = {
        "free": build_free_prompt,
        "open": build_open_prompt,
        "temporal": build_temporal_prompt,
    }
    if style not in builders:
        raise ValueError(f"question style must be one of {QUESTION_STYLES}, got {style!r}")
    return builders[style](duration, has_audio, question)


def build_subagent_header(
    subagent_type: str, start_hms: str, end_hms: str, duration_hms: str, task: str
) -> str:
    """First text block of a sub-agent's user message."""
    return _read("subagent_user.md").format(
        media_type=MEDIA_LABELS.get(subagent_type, "Media"),
        start_hms=start_hms,
        end_hms=end_hms,
        duration_hms=duration_hms,
        prompt=task,
    )
