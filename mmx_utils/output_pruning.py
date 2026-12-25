"""L9.649: unwired outputs of V3 multi-output nodes -> ~0-byte placeholders. VENDORED from ComfyUI-CustomNodePacks
nodes/_prompt_links.py + nodes/_output_pruning.py (same author, MiniMaxSuite cannot import CNP).

Node side (io.ComfyNode):
    hidden=[io.Hidden.prompt, io.Hidden.unique_id] in the Schema (hidden: never saved, no visible IO change)
    need = v3_need(cls)              -> set of slots to build, or None = all (unknown linkage = everything)
    return v3_prune(io.NodeOutput(...), need)
    fingerprint_inputs: fold v3_wired_key(cls) in, so wiring a skipped output later re-runs the node.
"""
from __future__ import annotations

import itertools
from typing import Any, Dict, Optional, Set

_SKIPPED: Dict[str, bool] = {}
_RERUN = itertools.count()

def output_links(prompt: Any, unique_id: Any) -> Optional[Set[int]]:
    """The output slots of node `unique_id` that some node of `prompt` reads, or None when the prompt cannot tell.

    None (unknown linkage) when `prompt` is None, empty or not a dict, `unique_id` is None, or the node is neither a
    node of `prompt` nor read by any of its nodes (an expanded node). Otherwise the exact set of linked slots, so
    callers that know the node keep their old answers bit for bit."""
    if unique_id is None or not isinstance(prompt, dict) or not prompt:
        return None
    uid = str(unique_id)
    linked: Set[int] = set()
    referenced = False
    for node in prompt.values():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, dict):
            continue
        for value in inputs.values():
            if isinstance(value, (list, tuple)) and len(value) == 2 and str(value[0]) == uid:
                try:
                    linked.add(int(value[1]))
                    referenced = True
                except (TypeError, ValueError):
                    pass
    if not referenced and uid not in prompt and uid not in {str(k) for k in prompt}:
        return None
    return linked


def running_prompt(unique_id: Any) -> Optional[dict]:
    """L9.646: the prompt now running that holds node `unique_id` (from PromptServer's queue), or None.

    Core calls IS_CHANGED with PROMPT = {} (execution.py: get_input_data(..., dynprompt=None)), so a node whose
    cache key depends on which of its outputs are wired reads the running prompt here (same as Facepoints)."""
    if unique_id is None:
        return None
    try:
        import server  # ComfyUI PromptServer; absent in unit tests
        queue = server.PromptServer.instance.prompt_queue
        with queue.mutex:
            items = list(getattr(queue, "currently_running", {}).values())
    except Exception:  # noqa: BLE001
        return None
    uid = str(unique_id)
    for item in items:
        p = item[2] if isinstance(item, (list, tuple)) and len(item) > 2 else None
        if isinstance(p, dict) and uid in p:
            return p
    return None


def placeholder_like(t):
    import torch
    return torch.zeros((1,) * t.ndim, dtype=t.dtype, device=t.device).expand(*t.shape)


def is_placeholder(t) -> bool:
    import torch
    return (isinstance(t, torch.Tensor) and t.numel() > 1
            and all(int(st) == 0 for st, n in zip(t.stride(), t.shape) if int(n) > 1)
            and t.untyped_storage().nbytes() <= t.element_size())


def _hidden(cls, name):
    h = getattr(cls, "hidden", None)
    return getattr(h, name, None) if h is not None else None


def v3_need(cls, keep=(), n_outputs: Optional[int] = None) -> Optional[Set[int]]:
    """Slots to build this run, or None = all."""
    uid = _hidden(cls, "unique_id")
    slots = output_links(_hidden(cls, "prompt"), uid)
    if slots is None:
        return None
    need = set(int(i) for i in slots) | set(int(i) for i in keep)
    if n_outputs is not None and all(i in need for i in range(n_outputs)):
        return None
    _SKIPPED[str(uid)] = True
    return need


def wanted(need, i) -> bool:
    return need is None or int(i) in need


def v3_prune(out, need):
    """NodeOutput -> unwired tensor slots replaced by placeholders (ui and other values untouched)."""
    if need is None:
        return out
    import torch
    args = getattr(out, "args", None)
    if not isinstance(args, tuple):
        return out
    out.args = tuple(placeholder_like(v) if (isinstance(v, torch.Tensor) and i not in need and v.ndim >= 1
                                             and not is_placeholder(v)) else v for i, v in enumerate(args))
    return out


def wired_key(unique_id: Any) -> str:
    if unique_id is None:
        return "linked:all"
    uid = str(unique_id)
    p = running_prompt(uid)
    if p is not None:
        slots = output_links(p, uid)
        return "linked:all" if slots is None else "linked:" + ",".join(str(i) for i in sorted(slots))
    if _SKIPPED.get(uid):
        return f"linked:unseen-after-skip:{next(_RERUN)}"
    return "linked:unseen"


def v3_wired_key(cls) -> str:
    return wired_key(_hidden(cls, "unique_id"))
