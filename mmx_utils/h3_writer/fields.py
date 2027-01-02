"""The fields of the writer's form that may be kept: in versions, presets, drafts and draft files (ours). Checked with the
same tables as a request. A key, the name of a key, and everything unknown is refused, never kept quietly."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit

from . import options as O
from .modes import ASPECT_RATIOS, WriterError, mode_for
from .problems import Problem

MAX_TEXT = 100_000
TEXTS = {"brief": O.TEXT_LIMITS["brief"], "negative": O.TEXT_LIMITS["negative"], "trigger_line": O.TEXT_LIMITS["trigger_line"],
         "instruction": O.TEXT_LIMITS["instruction"], "model": 400}
CHOICES = {"video_role": O.ROLES, "media": O.MEDIA, "provider": O.PROVIDERS, "ratio": ASPECT_RATIOS}
PRESET = ("mode", *TEXTS, *CHOICES, "seconds", "options")
DRAFT = (*PRESET, "prompt", "references")
VERSION = (*(k for k in PRESET if k not in ("mode", "brief", "negative", "instruction")), "base_url")


def text(body: dict, key: str, most: int, default: str = "") -> str:
    v = body.get(key)
    v = default if v is None else v
    if not isinstance(v, str):
        raise Problem("bad_request", f"{key} must be text.", key)
    if len(v) > most:
        raise Problem("too_large", f"{key} is longer than {most} characters. Make it shorter.", key)
    return v


def mode_key(value: Any) -> str:
    try:
        return mode_for(value if isinstance(value, str) else "").key
    except WriterError as e:
        raise Problem("bad_request", e.message, "mode") from None


def clean(values: Any, allowed: tuple[str, ...]) -> dict[str, Any]:
    """A checked copy, in the window's words."""
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise Problem("bad_request", "The settings must be an object.", "values")
    unknown = sorted(str(k) for k in values if k not in allowed)
    if unknown:
        raise Problem("bad_request", f"{unknown[0][:60]} cannot be kept. Leave it out. Possible: {', '.join(allowed)}.",
                      unknown[0][:60])
    out: dict[str, Any] = {}
    for key, v in values.items():
        if v is None:
            continue
        if key == "mode":
            v = mode_key(v)
        elif key in CHOICES:
            if not isinstance(v, str) or v not in CHOICES[key]:
                raise Problem("bad_request", f"{key} must be one of {', '.join(CHOICES[key])}.", key)
        elif key == "seconds":
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < 1e6:
                raise Problem("bad_request", "seconds must be a number above 0.", key)
        elif key == "options":
            if not isinstance(v, dict) or set(v) - set(O.OPTIONS):
                raise Problem("bad_request", f"options can hold only: {', '.join(O.OPTIONS)}.", key)
            for name in v:
                O.option(v, name)
            v = dict(v)
        elif key == "base_url":
            v = address(text(values, key, 400))
        elif key == "references":
            if not isinstance(v, list) or len(v) > 100 or not all(isinstance(n, str) and len(n) <= 2000 for n in v):
                raise Problem("bad_request", "references must be a list of at most 100 names.", key)
            v = [re.split(r"[\\/]", n)[-1][:200] for n in v]                # a name, never a folder
        else:
            v = text(values, key, TEXTS.get(key, MAX_TEXT))
        out[key] = v
    return out


def address(url: str) -> str:
    """A server address without anything that can hold a key; '' when it has such a part."""
    try:
        p = urlsplit(url.strip())
        return "" if p.username or p.password or p.query or p.fragment else url.strip()
    except ValueError:
        return ""


def of_request(request: dict, req: Any) -> dict[str, Any]:
    """What to keep of the request of a job (it is checked already; req is the service.Request made from it)."""
    kept = {k: request[k] for k in VERSION if request.get(k) is not None}
    return clean({**kept, "model": req.model_id, "seconds": req.duration_seconds, "ratio": req.aspect_ratio}, VERSION)
