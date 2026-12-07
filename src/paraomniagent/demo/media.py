"""Serving a run's media files safely, and audio waveforms for the timeline."""

from __future__ import annotations

import array
import sys
import wave
from functools import lru_cache
from pathlib import Path, PurePosixPath

# The only files a browser may fetch from a run: frames, audio and clips.
MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".wav": "audio/wav",
    ".mp4": "video/mp4",
}
MAX_PEAKS = 2000
# Waveforms are read this many frames at a time (128 KiB of 16-bit mono audio).
CHUNK_FRAMES = 1 << 16
# Twenty minutes of 16 kHz stereo is about 77 MB; get_audio writes mono.
MAX_WAV_BYTES = 80 << 20


def safe_path(base: Path, relative: str) -> Path | None:
    """The file `relative` names under `base`, or None if it must not be served.

    Refused: absolute paths, `..`, backslashes, symbolic links anywhere below
    `base`, anything that is not a regular file, and suffixes outside MEDIA_TYPES.
    """
    if not relative or "\x00" in relative or "\\" in relative:
        return None
    rel = PurePosixPath(relative)
    if rel.is_absolute() or any(part in ("", ".", "..") for part in rel.parts):
        return None
    if rel.suffix.lower() not in MEDIA_TYPES:
        return None
    current = base
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            return None
    try:
        resolved = current.resolve(strict=True)
    except (FileNotFoundError, NotADirectoryError, RuntimeError):
        return None
    if not resolved.is_relative_to(base.resolve()) or not resolved.is_file():
        return None
    return resolved


def media_type(path: Path) -> str:
    return MEDIA_TYPES[path.suffix.lower()]


def wav_peaks(path: Path, count: int = 400) -> list[float]:
    """`count` peak amplitudes (0..1) across a 16-bit PCM WAV file, cached per file version.

    The file is read in chunks of CHUNK_FRAMES frames, so memory use does not
    depend on its length or on `count`. Raises ValueError for unsupported or
    oversized files.
    """
    count = max(1, min(count, MAX_PEAKS))
    stat = path.stat()
    if stat.st_size > MAX_WAV_BYTES:
        raise ValueError("the audio file is too large")
    return list(_peaks(str(path), stat.st_mtime_ns, stat.st_size, count))


@lru_cache(maxsize=256)
def _peaks(path: str, _mtime_ns: int, _size: int, count: int) -> tuple[float, ...]:
    with wave.open(path, "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError("only 16-bit PCM WAV files are supported")
        channels = wav.getnchannels()
        total = wav.getnframes()
        if not 1 <= channels <= 2 or total * channels * 2 > MAX_WAV_BYTES:
            raise ValueError("unsupported audio file")
        if total == 0:
            return ()
        count = min(count, total)
        peaks = [0] * count
        frame = 0
        while frame < total:
            raw = wav.readframes(min(CHUNK_FRAMES, total - frame))
            usable = len(raw) - len(raw) % (2 * channels)
            if usable <= 0:
                break
            samples = array.array("h")
            samples.frombytes(raw[:usable])
            if sys.byteorder == "big":
                samples.byteswap()
            got = usable // (2 * channels)
            start = 0
            while start < got:
                bucket = (frame + start) * count // total
                # First frame of the next bucket, relative to this chunk.
                end = min(got, -(-(bucket + 1) * total // count) - frame)
                end = max(end, start + 1)
                part = samples[start * channels : end * channels : channels]
                loudest = max(max(part), -min(part))
                if loudest > peaks[bucket]:
                    peaks[bucket] = loudest
                start = end
            frame += got
    return tuple(round(min(1.0, p / 32768), 3) for p in peaks)
