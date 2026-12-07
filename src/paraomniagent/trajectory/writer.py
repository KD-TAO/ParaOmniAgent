"""Run directory layout.

<output_dir>/<run_id>/
├── trajectory.json            run metadata, event stream and final record
└── media/round_NNN/<call>/    every frame, audio segment and clip shown to the model
"""

from __future__ import annotations

import json
import os
import re
import secrets
import time
from pathlib import Path

from ..media.budget import OutputBudget

TRAJECTORY_FORMAT = "paraomniagent.trajectory/v1"
_NON_WORD = re.compile(r"[^a-zA-Z0-9]+")


def make_run_id(video: str, question: str) -> str:
    """A readable id: video, question and time, with a random suffix, so that runs
    started in the same second never share a directory."""
    stem = _NON_WORD.sub("_", Path(video).stem[:24]).strip("_") or "video"
    q = _NON_WORD.sub("_", question.lower()).strip("_")[:32] or "question"
    return f"{stem}__{q}__{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(4)}"


class RunWriter:
    def __init__(
        self,
        output_dir: str | Path,
        run_id: str,
        budget: OutputBudget | None = None,
        *,
        media_subdir: str | None = None,
        exist_ok: bool = False,
    ):
        self.run_id = run_id
        self.dir = Path(output_dir) / run_id
        base_media = self.dir / "media"
        if media_subdir:
            sub = Path(media_subdir)
            if sub.is_absolute() or any(part in ("", ".", "..") for part in sub.parts):
                raise ValueError(f"invalid media_subdir: {media_subdir!r}")
            self.media_dir = base_media / sub
        else:
            self.media_dir = base_media
        # Never into an existing run's directory unless explicitly asked (follow-up turns).
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.dir.mkdir(exist_ok=exist_ok)
        self.media_dir.mkdir(parents=True, exist_ok=exist_ok)
        # Raises BudgetExceeded (an OSError) from write() when the trajectory does not fit.
        self.budget = budget

    @property
    def trajectory_path(self) -> Path:
        return self.dir / "trajectory.json"

    def write(self, payload: dict) -> Path:
        document = {"format": TRAJECTORY_FORMAT, **payload}
        data = json.dumps(document, ensure_ascii=False, indent=2).encode("utf-8")
        if self.budget is not None:
            self.budget.reserve(len(data), "the trajectory")
        tmp = self.trajectory_path.with_suffix(".json.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, self.trajectory_path)
        return self.trajectory_path
