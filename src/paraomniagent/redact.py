"""Keeping secrets and local paths out of what a run writes, shows and logs.

A Redactor belongs to one run. It replaces the run's secrets (its API key)
everywhere, maps known local directories to placeholders, and, when asked to
hide paths, removes any other absolute path from error messages. Nothing here
is process-wide, so concurrent runs with different keys never share state.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

REDACTED = "[redacted]"
HIDDEN_PATH = "<path>"
# An absolute POSIX path that is not part of a URL, a ratio or a word.
_PATH = re.compile(r"(?<![\w.~:/\-])/[^\s'\"<>|/]+(?:/[^\s'\"<>|/]*)*")


class Redactor:
    def __init__(
        self,
        secrets: Iterable[str] = (),
        paths: Mapping[str, str] | None = None,
        hide_paths: bool = False,
    ):
        self._secrets = tuple(sorted({s for s in secrets if s}, key=len, reverse=True))
        # Longest first, so a run directory wins over its parent.
        self._paths = tuple(sorted((paths or {}).items(), key=lambda kv: len(kv[0]), reverse=True))
        self.hide_paths = hide_paths

    def with_secret(self, secret: str) -> Redactor:
        return Redactor([*self._secrets, secret], dict(self._paths), self.hide_paths)

    def text(self, value: str) -> str:
        """`value` without secrets and with known directories replaced."""
        for secret in self._secrets:
            value = value.replace(secret, REDACTED)
        for path, placeholder in self._paths:
            if path:
                value = value.replace(path, placeholder)
        return value

    def error(self, value: str) -> str:
        """An error message fit to show: also without other absolute paths if hiding them."""
        value = self.text(value)
        return _PATH.sub(HIDDEN_PATH, value) if self.hide_paths else value

    def __call__(self, value):
        """A copy of `value` with `text` applied to every string in it."""
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {k: self(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self(v) for v in value]
        return value
