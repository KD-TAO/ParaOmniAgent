"""Turn rules of the agent.

A turn may contain either exactly one non-agent tool call, or one to five
agent calls and nothing else. Any other combination is rejected as a whole:
no tool runs, every call is answered with the same reminder, and the model
decides again in the next round.

Audio tools are refused on videos confirmed to have no audio track.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..llm.types import ToolCall
from ..tools.schemas import AGENT_TOOL

NO_AUDIO_REMINDER = (
    "This video has no audio track; use sample_frames directly or agent with "
    'subagent_type="sample_frames" instead of get_audio or get_clip.'
)
REJECTED_TURN_REMINDER = (
    "No tools from this turn were executed. Each turn may contain either exactly one "
    "non-agent tool call, or one to {limit} agent calls and nothing else. "
    "Please issue a valid set of tool calls."
)


@dataclass
class TurnPlan:
    agent_calls: list[ToolCall] = field(default_factory=list)
    direct_call: ToolCall | None = None
    # Set when the turn is rejected; the reminder answers every call.
    rejection: str | None = None

    @property
    def rejected(self) -> bool:
        return self.rejection is not None


def plan_turn(calls: list[ToolCall], max_parallel: int) -> TurnPlan:
    agents = [c for c in calls if c.name == AGENT_TOOL]
    others = [c for c in calls if c.name != AGENT_TOOL]
    if len(others) == 1 and not agents:
        return TurnPlan(direct_call=others[0])
    if not others and 1 <= len(agents) <= max_parallel:
        return TurnPlan(agent_calls=agents)
    return TurnPlan(rejection=REJECTED_TURN_REMINDER.format(limit=max_parallel))


def audio_guard(tool: str, has_audio: bool | None) -> str | None:
    """A reminder if `tool` needs audio the video does not have.

    Only a confirmed absence (False) blocks; unknown (None) never does.
    """
    if has_audio is False and tool in ("get_audio", "get_clip"):
        return NO_AUDIO_REMINDER
    return None
