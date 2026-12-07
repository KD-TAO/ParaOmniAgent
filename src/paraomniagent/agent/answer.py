"""Final answer checks and multiple-choice letter extraction."""

from __future__ import annotations

import re

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

# An MCQ answer is a letter, perhaps with punctuation. Anything longer means
# the model explained itself instead of answering in the requested format.
MCQ_MAX_ANSWER_CHARS = 20


def clean_answer(raw: str, truncated: bool, style: str = "open") -> tuple[str, str]:
    """Return (answer, status).

    status is one of: clean, toolcall_leak, think_leak, truncated, format_fail.
    """
    if not raw:
        return "", "clean"
    if "<tool_call>" in raw:
        # The model wrote a tool call as text instead of calling the function.
        return raw, "toolcall_leak"
    if "<think>" in raw and "</think>" not in raw:
        return raw, "think_leak"
    if "<think>" in raw:
        cleaned = _THINK_RE.sub("", raw).strip()
        if not cleaned:
            return raw, "think_leak"
        raw = cleaned
    if truncated and len(raw) > 200:
        return raw, "truncated"
    stripped = raw.strip()
    if style == "mcq" and len(stripped) > MCQ_MAX_ANSWER_CHARS:
        return stripped, "format_fail"
    return stripped, "clean"


_EXPLICIT_RE = re.compile(
    r"\s*(?:the\s+)?(?:best|correct|final|right)\s+(?:answer|option|choice)\s+is\s*:?\s*"
    r"\(?([A-Za-z])\)?\s*[.!]?\s*",
    re.IGNORECASE,
)


def explicit_choice(answer: str, letters: str) -> str | None:
    """The letter in an answer that is exactly "The correct answer is X." or similar."""
    match = _EXPLICIT_RE.fullmatch(answer)
    if match and match.group(1).upper() in letters:
        return match.group(1).upper()
    return None


def infer_choice(answer: str, letters: str) -> str | None:
    """Extract the chosen option letter from a short MCQ answer, or None."""
    explicit = explicit_choice(answer, letters)
    if explicit:
        return explicit

    tokens = answer
    for char in ".()[],:;!*#{}":
        tokens = tokens.replace(char, " ")
    words = [w.strip() for w in tokens.split()]
    found = [c for c in letters if c in words]
    if len(found) != 1:
        return None
    # "A" is also an English article; only trust it in a short answer.
    if "A" in words and len(words) > 3:
        return None
    return found[0]
