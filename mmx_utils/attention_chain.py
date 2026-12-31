# Code2Collapse, 2027-01-01. GPL-3.0 as part of ComfyUI-MiniMaxSuite.
"""Reading a chain of `optimized_attention_override`s: which one is core's backend choice, and the chain without it."""

from __future__ import annotations

import copy
from typing import Any

# core comfy/model_patcher.py ModelPatcher.set_model_optimized_attention (node "Model Attention Backend")
CORE_BACKEND_QUALNAME = "ModelPatcher.set_model_optimized_attention.<locals>.optimized_attention_override"


def is_core_backend(override: Any) -> bool:
    """Core's backend override. It runs its own kernel and never calls the function it is given."""
    return str(getattr(override, "__qualname__", "")) == CORE_BACKEND_QUALNAME


def without_core_backend(override: Any) -> Any:
    """The same chain without core's backend at its end (None when nothing else is left).

    TARA runs its own kernel and only needs the q / k / v the earlier overrides (NegPiP, TST) hand on. With the backend
    in the chain those overrides end in a full attention pass whose result is thrown away, and TARA never sees their
    q / k / v. Overrides are copied, not changed: the model's own chain keeps the backend."""
    if override is None or is_core_backend(override):
        return None
    inner = getattr(override, "inner", None)
    if inner is None:
        return override
    short = without_core_backend(inner)
    if short is inner:
        return override
    rebuild = getattr(override, "with_inner", None)            # a closure (TST) rebuilds itself
    if rebuild is not None:
        return rebuild(short)
    out = copy.copy(override)
    out.inner = short
    return out
