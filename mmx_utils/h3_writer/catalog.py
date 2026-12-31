"""The curated model list behind the node's model_preset dropdown (models.json next to this file).

The GGUF entries come from the H3 Prompt Writer catalog (third_party/ComfyUI-MiniMaxH3-Prompt-Writer/models.json, MIT,
H3 Prompt Writer contributors); the Hugging Face entries were added here. The list is a convenience: model_id takes any
Hugging Face repo id, local folder or .gguf file.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any

CUSTOM = "custom (use model_id)"


@lru_cache(maxsize=2)
def _list(name: str) -> tuple[dict[str, Any], ...]:
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models.json")
    try:
        with open(path, encoding="utf-8") as fh:
            return tuple(json.load(fh).get(name, []))
    except Exception:  # noqa: BLE001 - a broken list must not cost the node; custom model_id still works
        return ()


def models() -> tuple[dict[str, Any], ...]:
    return _list("models")


def ollama_models() -> tuple[dict[str, Any], ...]:
    """Vision models of the Ollama library, for the writer window. Not in model_preset: its menu stays as it is."""
    return _list("ollama")


def preset_labels() -> tuple[str, ...]:
    return (CUSTOM,) + tuple(m["display_name"] for m in models())


def lookup(label: str) -> dict[str, Any] | None:
    if not label or label == CUSTOM:
        return None
    return next((m for m in models() if m.get("display_name") == label), None)


def unavailable_reason(preset: dict[str, Any] | None) -> str:
    """Why a preset cannot run in this install ('' = it can). A preset with "requires_module" (e.g. Qwen4 needs a
    transformers with qwen4_moe) is checked with find_spec only when the node runs: never at import, never loading
    a model. The reason names the way out (feedback_no_dead_end_blocks)."""
    mod = (preset or {}).get("requires_module")
    if not mod:
        return ""
    import importlib.util
    try:
        found = importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        found = False
    if found:
        return ""
    return (f"the installed Python packages have no {mod}. {preset.get('unavailable_hint', '')}").strip()
