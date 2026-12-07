"""Frame resolution tiers.

The three tiers the model can request map to a per-frame pixel budget. Frames
are resized locally to a multiple of 32 on each side (the vision encoder's
patch size times its merge size) without exceeding that budget, so the
endpoint receives exactly what the agent asked for.
"""

from __future__ import annotations

import math

RESOLUTION_PIXELS = {
    "low": 131072,
    "normal": 262144,
    "high": 786432,
}
DEFAULT_RESOLUTION = "normal"
FACTOR = 32
MIN_PIXELS = 3136


def pixel_budget(resolution: str | None) -> int:
    return RESOLUTION_PIXELS.get(
        resolution or DEFAULT_RESOLUTION, RESOLUTION_PIXELS[DEFAULT_RESOLUTION]
    )


def smart_resize(
    height: int,
    width: int,
    max_pixels: int,
    factor: int = FACTOR,
    min_pixels: int = MIN_PIXELS,
) -> tuple[int, int]:
    """Return (height, width): multiples of `factor`, aspect ratio kept, within budget."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return max(factor, int(h_bar)), max(factor, int(w_bar))


def target_size(width: int, height: int, resolution: str | None) -> tuple[int, int]:
    """Return (width, height) for ffmpeg's scale filter."""
    if not width or not height:
        return 448, 448
    new_h, new_w = smart_resize(height, width, pixel_budget(resolution))
    return new_w, new_h
