# PORTED FROM: https://github.com/duckyshell/ComfyUI-MiniMaxH3-Prompt-Writer web/draft_files.js (MIT, Copyright (c) 2026 H3
#   Prompt Writer contributors): reading its draft files, format "h3-writer-draft" version 1, single prompts (_theirs)
"""Presets, drafts and draft files of the writer window (ours)."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from . import fields, store, versions
from .host import Host
from .modes import ASPECT_RATIOS
from .options import whole
from .problems import Problem

# -- presets --------------------------------------------------------------------------------------------------------
MAX_PRESETS = 100
LIPS = ("The lip shape, the mouth opening and the teeth that are visible come only from <Video 1>, frame by frame, with the same "
        "timing.")
_BUILT_IN = (
    ("face_swap", "Face swap", "Needs <Video 1> and a picture of the new face. Use the FaceSwap LoRA and its trigger line if "
     "you have it.", ("<Video 1>", "<Picture 1>"),
     {"mode": "Replacement", "video_role": "source_plate",
      "brief": "Replace the face of the person in <Video 1> with the face of <Picture 1>. The hair, the body, the clothes, the "
               "light and the background stay as they are in <Video 1>. " + LIPS}),
    ("creature_mouth", "Creature mouth", "Needs <Video 1> and a picture of the creature. Take a picture with a closed mouth: an "
     "open one can hold the mouth open.", ("<Video 1>", "<Picture 1>"),
     {"mode": "Replacement",
      "brief": "Replace the nose, mouth and lips of the person in <Video 1> with the nose, mouth and lips of the creature in "
               "<Picture 1>. The skin joins the skin and hair around it without an edge. The eyes, the head and the light stay as "
               "they are in <Video 1>. " + LIPS}),
    ("lip_safe", "Lip-safe", "For a <Video 1> with a shaped mouth drawn on it. The lips follow it, the picture gives only the "
     "look.", ("<Video 1>", "<Picture 1>"),
     {"mode": "Replacement", "video_role": "lip_guide",
      "brief": "The mouth and lips of the person in <Video 1> have the look of <Picture 1>. " + LIPS}),
    ("hdr_plate", "HDR plate", "Needs <Video 1>. The prompt model sees a tone-mapped preview; your EXR or HDR file is not "
     "changed.", ("<Video 1>",),
     {"mode": "V2VEdit", "video_role": "source_plate",
      "brief": "Keep the picture of <Video 1>: the same framing, motion, colours and light. Bright areas keep their shape and "
               "colour, and dark areas keep their detail."}),
)
BUILT_IN = tuple({"id": i, "name": name, "built_in": True, "note": note, "needs": list(needs), "values": values}
                 for i, name, note, needs, values in _BUILT_IN)


def _own(host: Host) -> list[dict[str, Any]]:
    if not host.writer_folder():
        return []
    rows = store.entries(os.path.join(store.root(host, "presets"), "own"))
    return [{"id": r["id"], "name": r["name"], "built_in": False, "note": r["note"], "needs": [], "values": r["values"]}
            for r in rows]


def presets(host: Host) -> dict[str, Any]:
    return {"limit": MAX_PRESETS, "presets": [*BUILT_IN, *sorted(_own(host), key=lambda p: p["name"].lower())]}


def add_preset(body: dict, host: Host) -> dict[str, Any]:
    name = " ".join(fields.text(body, "name", 80).split())
    if not name:
        raise Problem("bad_request", "The preset has no name. Give it one.", "name")
    values, note = fields.clean(body.get("values"), fields.PRESET), fields.text(body, "note", 400)
    if not values:
        raise Problem("bad_request", "The preset holds no settings. Fill in the form first.", "values")
    folder = os.path.join(store.root(host, "presets"), "own")
    with store._LOCK:
        own = _own(host)
        if len(own) >= MAX_PRESETS:
            raise Problem("bad_request", f"There are {MAX_PRESETS} presets already. Delete one first.", "name")
        taken, first, n = {p["name"].lower() for p in (*BUILT_IN, *own)}, name, 2
        while name.lower() in taken:
            name, n = f"{first} ({n})", n + 1
        saved = store.add(folder, "preset", {"name": name, "note": note, "values": values})
    return {"preset": {"id": saved["id"], "name": name, "built_in": False, "note": note, "needs": [], "values": values}}


def delete_preset(preset_id: str, body: dict, host: Host) -> dict[str, Any]:
    if any(p["id"] == preset_id for p in BUILT_IN):
        raise Problem("built_in", "Built-in presets stay. Save your own one under a new name instead.", preset_id)
    versions.confirmed(body)
    path = store.find(store.root(host, "presets"), preset_id)
    if path is None:
        raise Problem("unknown_preset", "This preset is not known. Load the list again.", preset_id[:64])
    store.remove(path)
    return {"deleted": preset_id}


# -- drafts ---------------------------------------------------------------------------------------------------------
KEPT = 10                                       # of one workflow and mode: a bad save does not lose the good one
FORMAT, THEIRS = "mmx-h3-writer-draft", "h3-writer-draft"
MAX_FILE = 2_000_000


def _draft_folder(body: dict, host: Host) -> str:
    return os.path.join(store.root(host, "drafts"), store.folder_of(fields.text(body, "workflow", 200)))


def draft(query: dict, host: Host) -> dict[str, Any]:
    folder = _draft_folder(query, host)
    if query.get("mode"):
        older = query.get("older") or "0"
        if not re.fullmatch(r"\d", older):
            raise Problem("bad_request", f"older must be a number from 0 to {KEPT - 1}.", "older")
        rows = list(store.entries(folder, fields.mode_key(query["mode"])))
        return {"draft": rows[int(older)] if int(older) < len(rows) else None}
    newest: dict[str, Any] = {}
    for row in store.entries(folder):
        newest.setdefault(row["mode"], row)
    return {"drafts": newest}


def save_draft(body: dict, host: Host) -> dict[str, Any]:
    mode, folder = fields.mode_key(body.get("mode")), _draft_folder(body, host)
    values = {**fields.clean(body.get("values"), fields.DRAFT), "mode": mode}
    last = next(store.entries(folder, mode), None)
    if last is not None and last["values"] == values:       # nothing new: an older draft must not be pushed out by it
        return {"draft": last}
    saved = store.add(folder, mode, {"workflow": fields.text(body, "workflow", 200), "mode": mode, "values": values})
    store.trim(store.root(host, "drafts"), folder, mode, KEPT)
    return {"draft": saved}


def draft_file(body: dict) -> dict[str, Any]:
    """The text of a draft file; the page makes the download."""
    mode = fields.mode_key(body.get("mode"))
    values = {**fields.clean(body.get("values"), fields.DRAFT), "mode": mode}
    content = json.dumps({"format": FORMAT, "version": 1, "mode": mode, "values": values}, ensure_ascii=False, indent=2)
    if len(content.encode("utf-8", "replace")) > MAX_FILE:
        raise Problem("too_large", "The draft is larger than 2 MB. Make the text shorter.")
    return {"filename": f"h3-draft-{mode}-{time.strftime('%Y-%m-%d_%H-%M-%S')}.json", "content": content}


def load_draft(body: dict) -> dict[str, Any]:
    content = fields.text(body, "content", MAX_FILE)
    try:
        data = json.loads(content.lstrip("\ufeff"))
    except (ValueError, RecursionError):
        data = None
    if isinstance(data, dict) and data.get("format") == FORMAT and data.get("version") == 1:
        mode = fields.mode_key(data.get("mode"))
        return {"mode": mode, "values": {**fields.clean(data.get("values"), fields.DRAFT), "mode": mode},
                "notes": _about_references((data.get("values") or {}).get("references"))}
    if isinstance(data, dict) and data.get("format") == THEIRS and data.get("version") == 1:
        return _theirs(data)
    raise Problem("bad_request", "This file is not an H3 prompt draft. Pick a file that was saved with Save draft.", "content")


def _about_references(names: Any) -> list[str]:
    return ["References are not part of a draft. Add them again: " + ", ".join(names[:20]) + "."] if names else []


def _theirs(data: dict) -> dict[str, Any]:
    d = data.get("content")
    if data.get("kind") != "single" or not isinstance(d, dict):
        raise Problem("bad_request", "This draft holds a sequence or an unknown kind. Only single prompts can be opened here.",
                      "content")
    mode, notes = fields.mode_key(d.get("mode")), []
    values = {"brief": d.get("brief") or "", "prompt": d.get("prompt") or "", "seconds": whole(d, "duration", 1, 20)}
    if d.get("aspectRatio") in ASPECT_RATIOS:
        values["ratio"] = d["aspectRatio"]
    if d.get("instructions"):
        values["options"] = {"system_prompt_override": d["instructions"]}
        notes.append("The draft has its own instructions for the model. They are in the system prompt field.")
    media = data.get("media")
    names = [n for n in media if isinstance(n, str)] if isinstance(media, list) else []
    return {"mode": mode, "values": {**fields.clean({**values, "references": names[:100]}, fields.DRAFT), "mode": mode},
            "notes": notes + _about_references(names)}
