"""What a saved or shared trajectory holds.

A run's outcome summary (its status, round and tool-call counts, how much of
the video it covered), its token usage and its extracted media metadata stay in
memory (in RunResult.record) and on live events. A saved trajectory keeps a
compact, portable record of what happened: the video metadata, question and
options, each round's number, thinking, tool calls with their arguments and
ranges, sub-agent text reports, the answer, and why a run stopped or failed, or
why its answer is incomplete (see `incomplete`).

The projection is applied before anything is written and again whenever a
trajectory is exported or loaded, so trajectories saved by earlier versions are
projected the same way without being rewritten.
"""

from __future__ import annotations

_TRAJECTORY_FIELDS = (
    "format",
    "id",
    "video",
    "question",
    "options",
    "answer_style",
    "question_style",
    "duration",
    "duration_hms",
    "has_audio",
    "complete",
)
# Everything else in a run record is a statistic.
_RECORD_FIELDS = ("run_id", "answer", "choice", "error", "incomplete")
# Extracted media metadata is omitted from saved rounds and sub-agent entries.
_DROPPED_MEDIA_KEYS = frozenset({"media", "files", "timestamps"})
# Why a run ended without a usable answer, for the outcomes that leave no error:
# kept as `incomplete` when the status is dropped. A clean run gets none.
INCOMPLETE = {
    "truncated": "the answer was cut off by max_tokens",
    "format_fail": "the answer does not have the requested format",
    "toolcall_leak": "the answer contains a tool call written as text",
    "think_leak": "the answer contains unterminated reasoning",
    "timeout": "max_rounds was reached without an answer",
}


def _incomplete(source: dict) -> str | None:
    """The reason already given, or the one the status implies (never guessed otherwise)."""
    return source.get("incomplete") or INCOMPLETE.get(source.get("status"))


def _is_usage(key: str) -> bool:
    return key in ("tokens", "usage") or key.endswith(("_tokens", "_tokens_details"))


def _is_dropped_round_key(key: str) -> bool:
    return _is_usage(key) or key in _DROPPED_MEDIA_KEYS


def public_round(step: dict) -> dict:
    """One round without token usage or extracted media details."""
    clean = {k: v for k, v in step.items() if not _is_dropped_round_key(k)}
    if isinstance(clean.get("agent_calls"), list):
        clean["agent_calls"] = [
            {k: v for k, v in call.items() if not _is_dropped_round_key(k)}
            if isinstance(call, dict)
            else call
            for call in clean["agent_calls"]
        ]
    return clean


def public_record(record: dict, keep_status: bool = False) -> dict:
    """The run's answer, choice, error and `incomplete` reason, and its rounds; no
    status, counts, usage or media details.

    `keep_status` keeps the status for a live "done" event, which tells a viewer
    how the run ended; it is never saved.
    """
    clean = {k: record[k] for k in _RECORD_FIELDS if k in record}
    if reason := _incomplete(record):
        clean["incomplete"] = reason
    if keep_status:
        # How the run ended, and whether its files are still there.
        clean.update({k: record[k] for k in ("status", "kept") if k in record})
    if isinstance(record.get("trajectory"), list):
        clean["trajectory"] = [
            public_round(step) if isinstance(step, dict) else step for step in record["trajectory"]
        ]
    return clean


def public_event(event: dict, live: bool = False) -> dict:
    """An event without usage; live events keep media for the browser UI."""
    clean = {k: v for k, v in event.items() if not _is_usage(k)}
    kind = clean.get("type")
    if kind == "round" and isinstance(clean.get("record"), dict):
        clean["record"] = public_round(clean["record"])
    elif kind == "done" and isinstance(clean.get("record"), dict):
        clean["record"] = public_record(clean["record"], keep_status=live)
    elif kind == "answer":
        if reason := _incomplete(clean):
            clean["incomplete"] = reason
        if not live:
            clean.pop("status", None)
    return clean


def _public_turn(entry: dict) -> dict:
    """One turn entry in a multi-turn trajectory document."""
    clean = {
        k: entry[k]
        for k in ("turn", "question", "options", "answer_style", "question_style")
        if k in entry
    }
    if isinstance(entry.get("record"), dict):
        clean["record"] = public_record(entry["record"])
    return clean


def public_trajectory(document: dict) -> dict:
    """A compact trajectory document as it is saved and exported."""
    clean = {k: document[k] for k in _TRAJECTORY_FIELDS if k in document}
    if isinstance(document.get("record"), dict):
        clean["record"] = public_record(document["record"])
    if isinstance(document.get("turns"), list):
        clean["turns"] = [
            _public_turn(item) if isinstance(item, dict) else item for item in document["turns"]
        ]
    return clean
