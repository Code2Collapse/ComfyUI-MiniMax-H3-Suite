"""Every result of the writer window, kept per workflow, H3 node and mode (ours). Compare two, or make a new one from parts.

    keep(host, origin, kind, result, source)    after a job; never raises, a result must not get lost over this
    add / listed / get / delete / diff / pick   the routes
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

from . import fields, sections, store
from .host import Host
from .problems import Problem

_LOG = logging.getLogger(__name__)
KEPT = 50                                       # of one workflow, target and mode
ID = "This version is not known. It may be too old or deleted. Load the list again."


@dataclass
class Origin:
    """Where a result belongs, noted when its job starts."""
    workflow: str = ""
    target: str = ""
    title: str = ""
    mode: str = "T2VA"
    brief: str = ""
    settings: dict[str, Any] = field(default_factory=dict)


def where(body: dict) -> tuple[str, str]:
    return fields.text(body, "workflow", 200), fields.text(body, "target", 200)


def _write(host: Host, o: Origin, kind: str, text: str, negative: str, source: dict, audit: dict | None) -> dict[str, Any]:
    top = store.root(host, "versions")
    folder = os.path.join(top, store.folder_of(o.workflow, o.target))
    out = store.add(folder, o.mode, {
        "workflow": o.workflow, "target": o.target, "target_title": o.title, "mode": o.mode, "kind": kind, "text": text,
        "negative": negative, "brief": o.brief, "settings": o.settings, "source": source, "audit": audit})
    store.trim(top, folder, o.mode, KEPT)
    return out


def keep(host: Host, o: Origin, kind: str, result: Any, source: dict, audit: dict) -> dict[str, str]:
    """{"version_id"} or {"version_note"} for the job's reply; {} without a running ComfyUI."""
    try:
        if not host.writer_folder():
            return {}
        return {"version_id": _write(host, o, kind, result.prompt, result.negative, source, audit)["id"]}
    except Problem as e:
        return {"version_note": f"This result was not kept as a version. {e.message}"}
    except Exception as e:  # noqa: BLE001 - the prompt is written; keeping it is an extra
        _LOG.exception("H3 Prompt Writer window: a version could not be kept")
        return {"version_note": f"This result was not kept as a version ({type(e).__name__}). Copy the text to keep it."}


def read(host: Host, version_id: Any) -> dict[str, Any]:
    path = store.find(store.root(host, "versions"), version_id)
    data = store.read(path) if path else None
    if data is None:
        raise Problem("unknown_version", ID, str(version_id or "")[:64])
    return data


def shown(v: dict[str, Any]) -> dict[str, Any]:
    from .jobs import box_text
    return {"version": {**v, **box_text(v["text"]), "sections": list(sections.bodies(v["text"]))}}


def add(body: dict, host: Host) -> dict[str, Any]:
    """Text the user wants to keep as it stands in the box."""
    workflow, target = where(body)
    text = fields.text(body, "text", fields.MAX_TEXT)
    if not text.strip():
        raise Problem("bad_request", "There is no text to keep. Write a prompt first.", "text")
    o = Origin(workflow, target, fields.text(body, "target_title", 200), fields.mode_key(body.get("mode")),
               fields.text(body, "brief", fields.TEXTS["brief"]), fields.clean(body.get("settings"), fields.VERSION))
    return shown(_write(host, o, "edit", text, fields.text(body, "negative", fields.TEXTS["negative"]), {}, None))


def listed(query: dict, host: Host) -> dict[str, Any]:
    mode = fields.mode_key(query["mode"]) if query.get("mode") else None
    folder = os.path.join(store.root(host, "versions"), store.folder_of(*where(query)))
    return {"limit": KEPT, "versions": [_row(v) for v in store.entries(folder, mode)]}


def _row(v: dict[str, Any]) -> dict[str, Any]:
    s, text = v.get("settings") or {}, v["text"]
    return {**{k: v[k] for k in ("id", "time", "workflow", "target", "target_title", "mode", "kind")},
            "provider": s.get("provider", ""), "model": s.get("model", ""), "seed": (s.get("options") or {}).get("seed"),
            "style": (v.get("source") or {}).get("style", ""), "words": len(text.split()), "preview": " ".join(text.split())[:160],
            "audit_pass": (v.get("audit") or {}).get("pass")}


def confirmed(body: dict) -> None:
    if body.get("confirm") is not True:
        raise Problem("bad_request", "Nothing was deleted. Send confirm: true to delete it.", "confirm")


def delete(version_id: str, body: dict, host: Host) -> dict[str, Any]:
    confirmed(body)
    path = store.find(store.root(host, "versions"), version_id)
    if path is None:
        raise Problem("unknown_version", ID, version_id[:64])
    store.remove(path)
    return {"deleted": version_id}


def _side(value: Any, key: str, host: Host) -> str:
    if isinstance(value, dict):
        return fields.text(value, "text", fields.MAX_TEXT)
    if not isinstance(value, str):
        raise Problem("bad_request", f'{key} must be the id of a version or {{"text": "..."}}.', key)
    return read(host, value)["text"]


def diff(body: dict, host: Host) -> dict[str, Any]:
    return sections.compare(_side(body.get("a"), "a", host), _side(body.get("b"), "b", host))


def pick(body: dict, host: Host) -> dict[str, Any]:
    """A new version: base, with the named sections of other versions."""
    base, parts = read(host, body.get("base")), body.get("parts")
    if not isinstance(parts, dict) or not parts:
        raise Problem("bad_request", 'parts must name at least one section, for example {"summary": "<version id>"}.', "parts")
    text = base["text"]
    for name, version_id in parts.items():
        if name not in sections.ORDER:
            raise Problem("bad_request", f"{str(name)[:60]} is not a section. Pick one of: {', '.join(sections.ORDER)}.",
                          str(name)[:60])
        found = sections.bodies(read(host, version_id)["text"])
        if name not in found:
            raise Problem("bad_request", f"That version has no {name}. Pick this section from another version.", name)
        text = sections.put(text, name, found[name])
    o = Origin(base["workflow"], base["target"], base["target_title"], base["mode"], base["brief"], base["settings"])
    return shown(_write(host, o, "pick", text, base["negative"], {"base": base["id"], "parts": parts}, None))


def before_refine(query: dict, host: Host) -> dict[str, Any]:
    """The text the last Refine started from."""
    folder = os.path.join(store.root(host, "versions"), store.folder_of(*where(query)))
    v = next((v for v in store.entries(folder, fields.mode_key(query.get("mode"))) if v.get("kind") == "refine"), None)
    return {"before": v and {"text": v["source"]["before"], "time": v["time"], "instruction": v["source"]["instruction"],
                             "version_id": v["id"]}}
