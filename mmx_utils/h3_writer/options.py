"""The writer window's words for the writing settings (ours), and the same settings in the Writer node's own words.

    option(options, key)       one checked value of a request's "options"
    describe()                 the reply of GET /options: lists, start values and how to copy them to a Writer node

Every table here turns both ways, so the window needs no second copy of a list or of a default.
"""

from __future__ import annotations

from typing import Any

from mmx_utils import llm_http as L

from . import brief_json as BJ
from . import capture as C
from . import downloads as dl
from . import json_prompt as JP
from . import lip_guide, pipeline, service
from .modes import ASPECT_RATIOS, MODE_TABLE, REFERENCE_LIMITS
from .problems import Problem

PROVIDERS = {"template": L.TEMPLATE, "ollama": L.OLLAMA, "openai_compatible": L.OPENAI_COMPAT, "openai": L.OPENAI,
             "anthropic": L.ANTHROPIC, "gemini": L.GEMINI}
MEDIA = {"send": pipeline.MEDIA_CHOICES[0], "no_audio": pipeline.MEDIA_CHOICES[1], "labels": pipeline.MEDIA_CHOICES[2]}
ROLES = {"auto": lip_guide.AUTO, C.SOURCE_PLATE: lip_guide.SOURCE_PLATE, C.LIP_GUIDE: lip_guide.LIP_GUIDE}
STRUCTURES = {"direct": BJ.DIRECT, "structured": BJ.STRUCTURED}
FORMATS = {"text": JP.TEXT, "json": JP.JSON_IMAGE}
GUIDES = {True: dl.DOWNLOAD_CHOICES[0], False: dl.DOWNLOAD_CHOICES[1]}      # fetch_guides -> Request.downloads

# option -> (type, least, most), (bool,), (str, longest) or {the window's word: the node's value}. The defaults are
# service.Request's own.
OPTIONS: dict[str, Any] = {
    "temperature": (float, 0.0, 2.0), "max_tokens": (int, 256, 16384), "seed": (int, 0, 2 ** 31 - 1),
    "timeout_s": (float, 5, 1800), "retries": (int, 0, 3), "repair": (bool,), "unload_after": (bool,),
    "free_vram_first": (bool,), "keep_plate_audio": (bool,), "prompt_structure": STRUCTURES, "output_format": FORMATS,
    "system_prompt_override": (str, 20_000), "fetch_guides": (bool,)}       # fetch_guides is not a field of Request
TEXT_LIMITS = {"brief": 20_000, "trigger_line": 200, "negative": 4000, "prompt": 20_000, "instruction": 2000}
VIDEO_SAMPLES = (2, 24)
NODE_VIDEO_SAMPLES = 6                          # the node's own start value; service.Request does not hold it
SECONDS = (0, 20)
SIZE = {"width": (32, 16384), "height": (32, 16384), "length": (5, 3600)}            # of /capture/files
# field of the window's request -> input of the Writer node; the options have the same names on both sides
COPY_MAP = {"brief": "brief", "mode": "mode", "provider": "provider", "model": "model_id", "base_url": "base_url",
            "api_key_env": "api_key_env", "media": "media_to_model", "video_role": "video_role",
            "trigger_line": "trigger_line", "negative": "negative", "seconds": "duration_seconds", "ratio": "aspect_ratio",
            "video_samples": "video_samples"}


def option(options: dict, key: str) -> Any:
    """The checked value of one option, in the node's words."""
    v, rule = options[key], OPTIONS[key]
    if isinstance(rule, dict):
        if not isinstance(v, str) or v not in rule:
            raise Problem("bad_request", f"options.{key} must be one of: {', '.join(rule)}.", key)
        return rule[v]
    kind, *limits = rule
    if kind is bool:
        if not isinstance(v, bool):
            raise Problem("bad_request", f"options.{key} must be true or false.", key)
        return v
    if kind is str:
        if not isinstance(v, str):
            raise Problem("bad_request", f"options.{key} must be text.", key)
        if len(v) > limits[0]:
            raise Problem("too_large", f"options.{key} is longer than {limits[0]} characters.", key)
        return v
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not limits[0] <= v <= limits[1]:
        raise Problem("bad_request", f"options.{key} must be a number from {limits[0]} to {limits[1]}.", key)
    return kind(v)


def whole(body: dict, key: str, least: int, most: int) -> int | None:
    """An optional whole number of a request."""
    v = body.get(key)
    if v is not None and (isinstance(v, bool) or not isinstance(v, int) or not least <= v <= most):
        raise Problem("bad_request", f"{key} must be a whole number from {least} to {most}.", key)
    return v


def _word_of(table: dict, value: Any) -> Any:
    return next(k for k, v in table.items() if v == value)


def _rows(table: dict) -> list[dict]:
    return [{"key": k, "node_value": v} for k, v in table.items()]


def _defaults() -> dict:
    """service.Request's defaults in the window's own words: with a brief they are a valid request."""
    r = service.Request()
    options = {k: _word_of(rule, getattr(r, k)) if isinstance(rule, dict) else getattr(r, k)
               for k, rule in OPTIONS.items() if k != "fetch_guides"}
    return {"provider": _word_of(PROVIDERS, r.provider), "mode": next(m.key for m in MODE_TABLE if m.label == r.mode),
            "media": _word_of(MEDIA, r.media_to_model), "video_role": _word_of(ROLES, r.video_role), "model": r.model_id,
            "base_url": r.base_url, "trigger_line": r.trigger_line, "negative": r.negative,
            "video_samples": NODE_VIDEO_SAMPLES, "options": {**options, "fetch_guides": False}}


def describe() -> dict:
    ranges = {k: list(rule[1:]) for k, rule in OPTIONS.items() if isinstance(rule, tuple) and rule[0] in (int, float)}
    texts = {k: rule[1] for k, rule in OPTIONS.items() if isinstance(rule, tuple) and rule[0] is str}
    return {"modes": [{"key": m.key, "label": m.label, "node_value": m.label, "pictures": m.pictures,
                       "needs_video": m.needs_video, "needs_picture": m.needs_picture} for m in MODE_TABLE],
            "providers": _rows(PROVIDERS), "media": _rows(MEDIA), "roles": _rows(ROLES), "ratios": list(ASPECT_RATIOS),
            "prompt_structures": _rows(STRUCTURES), "output_formats": _rows(FORMATS), "fetch_guides": _rows(GUIDES),
            "defaults": _defaults(), "copy_map": dict(COPY_MAP),
            "limits": {"numbers": {**ranges, "video_samples": list(VIDEO_SAMPLES), "seconds": list(SECONDS),
                                   **{k: list(v) for k, v in SIZE.items()}},
                       "characters": {**TEXT_LIMITS, **texts}, "references": dict(REFERENCE_LIMITS)}}
