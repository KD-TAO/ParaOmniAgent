"""Inline media as Base64 data URLs.

Needs no upload endpoint, which makes it handy for gateways that only proxy
chat requests and for quick tests. The endpoint limits make it a poor fit for
long runs:
  * an encoded audio or video file must be under 10 MB (about 5 minutes of
    16 kHz WAV audio);
  * a request may carry at most 250 Base64 images, counting the whole
    conversation history.
"""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path

from ..stopping import StopToken
from .base import ParallelPutMixin
from .dashscope_temp import UploadError

MAX_ENCODED_MEDIA_BYTES = 10 * 1024 * 1024

_MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".wav": "audio/wav", ".mp4": "video/mp4"}


class Base64Store(ParallelPutMixin):
    def __init__(self, max_workers: int = 8):
        self.max_workers = max_workers

    def put(self, path: str, stop: StopToken | None = None) -> str:
        if stop is not None:
            stop.check()
        suffix = Path(path).suffix.lower()
        mime = _MIME.get(suffix) or mimetypes.guess_type(path)[0] or "application/octet-stream"
        encoded = base64.b64encode(Path(path).read_bytes()).decode("ascii")
        if not mime.startswith("image/") and len(encoded) >= MAX_ENCODED_MEDIA_BYTES:
            raise UploadError(
                f"{path} is {len(encoded) / 2**20:.1f} MB as Base64, above the 10 MB inline "
                "limit; use a shorter window or a URL-based media store"
            )
        return f"data:{mime};base64,{encoded}"
