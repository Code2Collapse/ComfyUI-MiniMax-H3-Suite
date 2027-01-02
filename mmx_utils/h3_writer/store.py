"""Small JSON files the writer window keeps in ComfyUI's user folder (ours): versions, drafts, own presets.

One file per entry, with a new name each time: nothing is ever written over, and two open ComfyUIs cannot spoil each
other's list. The names hold only numbers and hashes, never a word of the user. Only the newest stay.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import threading
import time
from typing import Any, Iterator

from .host import Host
from .problems import Problem

MAX_FILE = 2 * 1024 ** 2
MAX_TOTAL = 200 * 1024 ** 2
_NAME = re.compile(r"^(\d{16})_([A-Za-z0-9]{1,20})_([0-9a-f]{32})\.json$")
_LOCK = threading.RLock()
_last = 0


def root(host: Host, kind: str) -> str:
    base = host.writer_folder()
    if not base:
        raise Problem("no_folder", "ComfyUI has no user folder here, so nothing can be kept. Copy the text to keep it.")
    return os.path.join(base, kind)


def folder_of(*names: str) -> str:
    return hashlib.sha256(json.dumps(names).encode()).hexdigest()[:24]


def _now() -> int:
    """Microseconds, always later than the one before: the names sort by time."""
    global _last
    with _LOCK:
        _last = max(_last + 1, time.time_ns() // 1000)
        return _last


def add(folder: str, group: str, data: dict[str, Any]) -> dict[str, Any]:
    """Write one new entry; returns it with its id and time."""
    stamp, entry_id = _now(), secrets.token_hex(16)
    data = {"id": entry_id, "time": stamp / 1e6, **data}
    raw = json.dumps(data).encode("ascii")
    if len(raw) > MAX_FILE:
        raise Problem("too_large", "This is too large to keep (2 MB at most). Make the text shorter.")
    path = os.path.join(folder, f"{stamp:016d}_{group}_{entry_id}.json")
    part = path + ".part"
    try:
        os.makedirs(folder, exist_ok=True)
        with open(part, "xb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(part, path)
    except OSError as e:
        try:
            os.remove(part)
        except OSError:
            pass
        raise Problem("no_folder", f"It could not be saved ({e.strerror or type(e).__name__}). Check the free space and the "
                      "rights of ComfyUI's user folder.") from None
    return data


def names(folder: str, group: str | None = None) -> list[tuple[str, str]]:
    """[(path, id)], newest first."""
    try:
        found = sorted(os.listdir(folder), reverse=True)
    except OSError:
        return []
    rows = ((n, _NAME.match(n)) for n in found)
    return [(os.path.join(folder, n), m[3]) for n, m in rows if m and group in (None, m[2])]


def read(path: str) -> dict[str, Any] | None:
    """None for a damaged or vanished file: one bad file must not hide the others."""
    try:
        if os.path.getsize(path) > MAX_FILE:
            return None
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def entries(folder: str, group: str | None = None) -> Iterator[dict[str, Any]]:
    for path, _ in names(folder, group):
        if (data := read(path)) is not None:
            yield data


def find(top: str, entry_id: Any) -> str | None:
    """The file of an id, in any folder below top."""
    if not isinstance(entry_id, str) or not re.fullmatch(r"[0-9a-f]{32}", entry_id):
        return None
    try:
        folders = [e.path for e in os.scandir(top) if e.is_dir(follow_symlinks=False)]
    except OSError:
        return None
    return next((path for folder in folders for path, i in names(folder) if i == entry_id), None)


def remove(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError as e:
        raise Problem("no_folder", f"It could not be deleted ({e.strerror or type(e).__name__}). Close programs that have it "
                      "open, then try again.") from None


def trim(top: str, folder: str, group: str, most: int, total: int = MAX_TOTAL) -> None:
    """Drop the oldest: more than most of this group, then more than total bytes below top."""
    with _LOCK:
        old = [p for p, _ in names(folder, group)[most:]]
        rows, size = [], 0
        try:
            for d in os.scandir(top):
                for e in os.scandir(d.path) if d.is_dir(follow_symlinks=False) else ():
                    if _NAME.match(e.name):
                        rows.append((e.name, e.path, e.stat().st_size))
                        size += rows[-1][2]
        except OSError:
            pass
        for _, path, n in sorted(rows)[:-1]:                # the newest always stays
            if size <= total:
                break
            old.append(path)
            size -= n
        for path in old:
            try:
                os.remove(path)
            except OSError:                                 # open in another program: the next save tries again
                pass
