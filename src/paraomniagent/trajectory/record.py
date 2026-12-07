"""The outcome of one agent run."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..llm.types import Usage

# clean          finished with an answer in the requested format
# error          the API, a sub-agent or a tool failed
# timeout        max_rounds reached without an answer
# format_error   the model kept producing malformed turns
# format_fail    the final answer violated the answer format
# toolcall_leak  the final answer contains a tool call written as text
# think_leak     the final answer contains unterminated reasoning tags
# truncated      the final answer was cut off by max_tokens
# cancelled      stopped on request before an answer
# harness_error  a bug in this package; the model never got a fair chance
STATUSES = (
    "clean",
    "error",
    "timeout",
    "format_error",
    "format_fail",
    "toolcall_leak",
    "think_leak",
    "truncated",
    "cancelled",
    "harness_error",
)


@dataclass
class TokenUsage:
    """Token counts for the run.

    main_prompt_tokens is summed over rounds, since the whole context is re-sent
    every round. main_prompt_tokens_peak is the largest single context, i.e. how
    big the input actually grew. Main-agent counts cover each round's accepted
    turn, or all responses of a round that ends as format_error; discarded
    malformed turns, retries inside the client and responses without usage are
    not counted, so this is not a complete billing ledger. sub_calls counts
    sub-agent reports, not HTTP requests.
    """

    main_prompt_tokens: int = 0
    main_prompt_tokens_peak: int = 0
    main_completion_tokens: int = 0
    main_reasoning_tokens: int = 0
    sub_prompt_tokens: int = 0
    sub_completion_tokens: int = 0
    sub_calls: int = 0

    def add_main(self, usage: Usage) -> None:
        self.main_prompt_tokens += usage.prompt_tokens
        self.main_prompt_tokens_peak = max(self.main_prompt_tokens_peak, usage.prompt_tokens)
        self.main_completion_tokens += usage.completion_tokens
        self.main_reasoning_tokens += usage.reasoning_tokens

    def add_sub(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.sub_prompt_tokens += prompt_tokens
        self.sub_completion_tokens += completion_tokens
        self.sub_calls += 1

    @property
    def total(self) -> int:
        return (
            self.main_prompt_tokens
            + self.main_completion_tokens
            + self.sub_prompt_tokens
            + self.sub_completion_tokens
        )

    def to_dict(self) -> dict:
        return asdict(self) | {"total": self.total}


@dataclass
class RunRecord:
    run_id: str
    status: str = "clean"
    answer: str | None = None
    # Option letter extracted from a multiple-choice answer.
    choice: str | None = None
    rounds: int = 0
    # Answered in the first round without calling any tool.
    shortcut: bool = False
    tool_calls: list[str] = field(default_factory=list)
    sub_agent_count: int = 0
    format_errors: list[str] = field(default_factory=list)
    error: str | None = None
    tokens: TokenUsage = field(default_factory=TokenUsage)
    trajectory: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["tokens"] = self.tokens.to_dict()
        return data
