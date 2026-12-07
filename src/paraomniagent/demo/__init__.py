"""Optional web demo: a small server that streams agent runs to a browser.

Install the extra packages with `pip install "paraomniagent[demo]"` and start
the server with `paraomniagent demo`. The core package never imports this
module, and importing it alone does not import the server's dependencies.
"""

from __future__ import annotations

import importlib.util

INSTALL_HINT = 'the web demo needs extra packages: pip install "paraomniagent[demo]"'

# Import names of the [demo] extra. python-multipart is importable as either
# `python_multipart` (current releases) or `multipart` (older ones).
_REQUIRED = (("starlette",), ("uvicorn",), ("python_multipart", "multipart"))


class MissingDependencies(ImportError):
    """The [demo] extra is not installed."""


def check_dependencies() -> None:
    """Raise MissingDependencies naming the packages that are not installed."""
    missing = [
        names[0]
        for names in _REQUIRED
        if not any(importlib.util.find_spec(name) is not None for name in names)
    ]
    if missing:
        raise MissingDependencies(f"{INSTALL_HINT} (missing: {', '.join(missing)})")


__all__ = ["INSTALL_HINT", "MissingDependencies", "check_dependencies"]
