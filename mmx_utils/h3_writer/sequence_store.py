"""The saved sequences of the writer window (ours): user/default/h3_writer/sequences/<id>.json. Text and choices only, never
a key, an address or a picture. Every change is written at once, so a restart loses nothing."""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import threading
import time
from typing import Any, Callable

from .problems import Problem

_LOG = logging.getLogger(__name__)
LOCK = threading.RLock()
MAX_LISTED = 300


def folder() -> str:
    import folder_paths
    path = os.path.join(folder_paths.get_user_directory(), "default", "h3_writer", "sequences")
    os.makedirs(path, exist_ok=True)
    return path


def _path(sid: Any) -> str:
    if not re.fullmatch(r"[0-9a-f]{32}", str(sid or "")):
        raise _unknown()
    return os.path.join(folder(), f"{sid}.json")


def _unknown() -> Problem:
    return Problem("unknown_sequence", "This sequence is not saved here. Pick another one from the list.", "", "none")


def load(sid: Any) -> dict[str, Any]:
    """{id, revision, changed, tags, sequence}"""
    path = _path(sid)
    try:
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
        data["sequence"]["clips"], data["revision"], data["changed"], data["tags"]  # noqa: B018
        return data
    except FileNotFoundError:
        raise _unknown() from None
    except (ValueError, KeyError, TypeError):
        raise Problem("internal", f"The saved sequence {sid} is damaged and cannot be read. Its file is in ComfyUI's user "
                      "folder, under h3_writer/sequences.", sid) from None


def save(data: dict[str, Any]) -> dict[str, Any]:
    data = {**data, "revision": data.get("revision", 0) + 1, "changed": int(time.time())}
    path = _path(data["id"])
    part = f"{path}.{secrets.token_hex(4)}.part"
    try:
        with open(part, "x", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=1)
            file.flush()
            os.fsync(file.fileno())
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.unlink(part)
    return data


def change(sid: str, how: Callable[[dict], None]) -> dict[str, Any]:
    with LOCK:
        data = load(sid)
        how(data)
        return save(data)


def remove(sid: Any) -> None:
    with LOCK:
        load(sid)
        os.replace(_path(sid), f"{_path(sid)}.{secrets.token_hex(4)}.removed")


def listed() -> list[dict[str, Any]]:
    with os.scandir(folder()) as entries:
        files = sorted(((e.stat().st_mtime, e.name) for e in entries if re.fullmatch(r"[0-9a-f]{32}\.json", e.name)), reverse=True)
    out = []
    for _, name in files[:MAX_LISTED]:
        try:
            data = load(name[:-5])
        except Problem:
            _LOG.warning("H3 Prompt Writer window: the saved sequence %s cannot be read", name)
            continue
        clips = data["sequence"]["clips"]
        out.append({"id": data["id"], "name": data["sequence"]["name"], "changed": data["changed"], "clips": len(clips),
                    "written": sum(bool(c["prompt"].strip()) for c in clips)})
    return out
