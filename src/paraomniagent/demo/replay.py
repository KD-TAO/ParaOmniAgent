"""Loading saved runs for replay, and removing local details before anything is shown.

A replay is either a `trajectory.json` or a zip of a run directory
(`trajectory.json` plus `media/`). Archives are unpacked defensively: only those
files are kept, and absolute paths, `..`, links, too many entries and too many
unpacked bytes are refused.
"""

from __future__ import annotations

import copy
import json
import shutil
import stat
import threading
import uuid
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from ..trajectory.public import public_trajectory
from ..trajectory.writer import TRAJECTORY_FORMAT
from .budget import StorageFull, StoragePool
from .media import MEDIA_TYPES

REDACTED = "[redacted]"


class ReplayError(ValueError):
    """A replay that cannot be accepted; `status` is the HTTP status to answer with."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def scrub(value, replacements: dict[str, str]):
    """A copy of `value` with every replacement applied to every string in it."""
    if isinstance(value, str):
        for old, new in replacements.items():
            if old:
                value = value.replace(old, new)
        return value
    if isinstance(value, dict):
        return {k: scrub(v, replacements) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v, replacements) for v in value]
    return value


def redact(
    document: dict, video_name: str | None = None, replacements: dict[str, str] | None = None
) -> dict:
    """A copy of a trajectory, in its public projection, that names the video by file
    name only, without local paths."""
    doc = public_trajectory(copy.deepcopy(document))
    name = video_name or (Path(doc["video"]).name if isinstance(doc.get("video"), str) else "")
    if "video" in doc:
        doc["video"] = name
    return scrub(doc, replacements or {})


def load_trajectory(raw: bytes, max_bytes: int) -> dict:
    """Parse and check a trajectory document."""
    if len(raw) > max_bytes:
        raise ReplayError("the trajectory is too large", 413)
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ReplayError("not a JSON trajectory") from exc
    if not isinstance(doc, dict) or doc.get("format") != TRAJECTORY_FORMAT:
        raise ReplayError(f"not a {TRAJECTORY_FORMAT} file")
    if not isinstance(doc.get("record"), dict):
        raise ReplayError("the trajectory has no record")
    if "events" in doc and not isinstance(doc["events"], list):
        raise ReplayError("the trajectory events must be a list")
    return doc


def read_trajectory(path: Path, max_bytes: int) -> dict:
    """Load a trajectory file, reading at most `max_bytes` + 1 bytes of it."""
    with open(path, "rb") as fh:
        raw = fh.read(max_bytes + 1)
    return load_trajectory(raw, max_bytes)


def plan_run_archive(
    zf: zipfile.ZipFile, *, max_files: int, max_bytes: int, max_json_bytes: int
) -> list[tuple[zipfile.ZipInfo, str]]:
    """The members to unpack, as (entry, path inside the replay), after every check.

    Member names are normalized first ("media/./a.jpg" is "media/a.jpg"), so two
    names for one path are caught as duplicates. The archive may hold the files
    at its top level or inside one directory. Nothing is unpacked here, so a
    refused archive leaves nothing behind.
    """
    infos = zf.infolist()
    if len(infos) > max_files:
        raise ReplayError("the archive has too many entries")
    entries = []
    for info in infos:
        _check_member(info)
        entries.append((info, _normalized(info.filename)))
    files = [name for info, name in entries if not info.is_dir()]
    dirs = [name for info, name in entries if info.is_dir()]
    if len(set(files)) != len(files):
        raise ReplayError("the archive holds the same path twice")
    _check_conflicts(files, dirs)
    prefix = _prefix(set(files))
    members = [
        (info, name[len(prefix) :])
        for info, name in entries
        if not info.is_dir() and name.startswith(prefix)
    ]
    members = [(info, rel) for info, rel in members if _wanted(rel)]
    for info, rel in members:
        if rel == "trajectory.json" and info.file_size > max_json_bytes:
            raise ReplayError("the trajectory is too large", 413)
    if sum(info.file_size for info, _ in members) > max_bytes:
        raise ReplayError("the archive is too large when unpacked", 413)
    return members


def extract_members(
    zf: zipfile.ZipFile,
    members: list[tuple[zipfile.ZipInfo, str]],
    target: Path,
    *,
    max_bytes: int,
    max_json_bytes: int,
    cancel: threading.Event | None = None,
) -> None:
    """Unpack planned members into `target`, counting the bytes actually written.

    Stops with ReplayError as soon as `cancel` is set.
    """
    written = 0
    root = target.resolve()
    for info, rel in members:
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.parent.resolve().is_relative_to(root):
            raise ReplayError("the archive escapes its directory")
        limit = max_json_bytes if rel == "trajectory.json" else max_bytes
        size = 0
        with zf.open(info) as src, open(dest, "xb") as out:
            while chunk := src.read(1 << 20):
                if cancel is not None and cancel.is_set():
                    raise ReplayError("the upload was cancelled", 499)
                size += len(chunk)
                written += len(chunk)
                # Defence in depth: count what is written, not only what is declared.
                if written > max_bytes or size > limit:
                    raise ReplayError("the archive is too large when unpacked", 413)
                out.write(chunk)


def extract_run_archive(
    archive: Path, target: Path, *, max_files: int, max_bytes: int, max_json_bytes: int
) -> None:
    """Check a run zip and unpack its trajectory.json and media/ into `target`."""
    try:
        with zipfile.ZipFile(archive) as zf:
            members = plan_run_archive(
                zf, max_files=max_files, max_bytes=max_bytes, max_json_bytes=max_json_bytes
            )
            extract_members(zf, members, target, max_bytes=max_bytes, max_json_bytes=max_json_bytes)
    except _UNREADABLE as exc:
        raise ReplayError("not a readable zip archive") from exc


# What zipfile raises for archives that are corrupt, encrypted or use an
# unsupported compression.
_UNREADABLE = (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError)


def _check_member(info: zipfile.ZipInfo) -> None:
    name = info.filename
    path = PurePosixPath(name)
    if "\\" in name or "\x00" in name or path.is_absolute() or ":" in "".join(path.parts[:1]):
        raise ReplayError(f"unsafe path in the archive: {name!r}")
    if ".." in path.parts:
        raise ReplayError(f"unsafe path in the archive: {name!r}")
    if stat.S_ISLNK(info.external_attr >> 16):
        raise ReplayError(f"links are not allowed in the archive: {name!r}")


def _normalized(name: str) -> str:
    """A member's path without empty or "." parts; refused when nothing is left."""
    parts = [part for part in name.split("/") if part not in ("", ".")]
    if not parts:
        raise ReplayError(f"unsafe path in the archive: {name!r}")
    return "/".join(parts)


def _check_conflicts(files: list[str], dirs: list[str]) -> None:
    """Refuse an archive that uses one path as both a file and a directory."""
    file_set = set(files)
    for name in [*files, *dirs]:
        parts = name.split("/")
        for depth in range(1, len(parts)):
            if "/".join(parts[:depth]) in file_set:
                raise ReplayError(f"the archive uses a file as a directory: {name!r}")
    if file_set.intersection(dirs):
        raise ReplayError("the archive uses a file as a directory")


def _prefix(names: set[str]) -> str:
    if "trajectory.json" in names:
        return ""
    tops = {name.split("/", 1)[0] for name in names}
    if len(tops) == 1:
        top = tops.pop() + "/"
        if top + "trajectory.json" in names:
            return top
    raise ReplayError("the archive has no trajectory.json")


def _wanted(rel: str) -> bool:
    if rel == "trajectory.json":
        return True
    return rel.startswith("media/") and PurePosixPath(rel).suffix.lower() in MEDIA_TYPES


def _tree_size(directory: Path) -> int:
    return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())


@dataclass
class Replay:
    id: str
    dir: Path
    document: dict
    # Bytes this replay keeps: its unpacked files, or the uploaded JSON.
    size: int = 0


class ReplayStore:
    """Uploaded replays, each in its own directory, removed after `ttl` seconds.

    Their storage is accounted in `pool`: an upload reserves room for its body
    when it is admitted, an archive grows that to the bytes it unpacks to, and a
    registered replay holds what it kept. Imports run in worker threads that own
    their directory until the replay is registered or given up.
    """

    def __init__(
        self,
        root: Path,
        pool: StoragePool,
        *,
        max_json_bytes: int,
        max_unpacked_bytes: int,
        max_files: int,
        ttl: float,
    ):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.pool = pool
        self.max_json_bytes = max_json_bytes
        self.max_unpacked_bytes = max_unpacked_bytes
        self.max_files = max_files
        self.ttl = ttl
        self._replays: dict[str, Replay] = {}
        self._lock = threading.Lock()
        self._closed = False

    def admit(self, nbytes: int) -> tuple[str, Path]:
        """Room for an upload of `nbytes` and an empty directory; raises StorageFull."""
        replay_id = uuid.uuid4().hex
        directory = self.root / replay_id
        self.pool.reserve(replay_id, nbytes, lambda: self._evict(replay_id, directory))
        try:
            directory.mkdir()
        except BaseException:
            self.pool.remove(replay_id)
            raise
        return replay_id, directory

    def abandon(self, replay_id: str, directory: Path) -> None:
        """Give up an upload that was never registered."""
        shutil.rmtree(directory, ignore_errors=True)
        self.pool.remove(replay_id)

    def import_json(
        self, replay_id: str, directory: Path, path: Path, cancel: threading.Event | None = None
    ) -> Replay:
        doc = read_trajectory(path, self.max_json_bytes)
        size = path.stat().st_size
        # The document is kept in memory, already redacted.
        path.unlink(missing_ok=True)
        return self._register(Replay(replay_id, directory, redact(doc), size), cancel)

    def import_archive(
        self, replay_id: str, directory: Path, archive: Path, cancel: threading.Event | None = None
    ) -> Replay:
        try:
            with zipfile.ZipFile(archive) as zf:
                members = plan_run_archive(
                    zf,
                    max_files=self.max_files,
                    max_bytes=self.max_unpacked_bytes,
                    max_json_bytes=self.max_json_bytes,
                )
                unpacked = sum(info.file_size for info, _ in members)
                try:
                    # The archive and what it unpacks to, until the archive is removed.
                    self.pool.resize(replay_id, archive.stat().st_size + unpacked)
                except StorageFull:
                    raise ReplayError("replay storage is full; try again later", 503) from None
                extract_members(
                    zf,
                    members,
                    directory,
                    max_bytes=self.max_unpacked_bytes,
                    max_json_bytes=self.max_json_bytes,
                    cancel=cancel,
                )
        except _UNREADABLE as exc:
            raise ReplayError("not a readable zip archive") from exc
        archive.unlink(missing_ok=True)
        doc = read_trajectory(directory / "trajectory.json", self.max_json_bytes)
        replay = Replay(replay_id, directory, redact(doc), _tree_size(directory))
        return self._register(replay, cancel)

    def get(self, replay_id: str) -> Replay | None:
        with self._lock:
            return self._replays.get(replay_id)

    def discard(self, replay_id: str) -> None:
        """Remove a registered replay, e.g. one whose uploader never learnt its id."""
        with self._lock:
            replay = self._replays.pop(replay_id, None)
        if replay is not None:
            self.pool.remove(replay_id)
            shutil.rmtree(replay.dir, ignore_errors=True)

    def sweep(self, now: float | None = None) -> None:
        self.pool.sweep(self.ttl, now)

    def close(self) -> None:
        """Register nothing more and remove every registered replay.

        Uploads still being imported remove their own directories.
        """
        with self._lock:
            self._closed = True
            replays = list(self._replays.values())
            self._replays.clear()
        for replay in replays:
            self.pool.remove(replay.id)
            shutil.rmtree(replay.dir, ignore_errors=True)

    def _register(self, replay: Replay, cancel: threading.Event | None) -> Replay:
        with self._lock:
            if self._closed:
                raise ReplayError("the demo is shutting down", 503)
            if cancel is not None and cancel.is_set():
                raise ReplayError("the upload was cancelled", 499)
            self._replays[replay.id] = replay
        return replay

    def _evict(self, replay_id: str, directory: Path) -> None:
        with self._lock:
            self._replays.pop(replay_id, None)
        shutil.rmtree(directory, ignore_errors=True)
