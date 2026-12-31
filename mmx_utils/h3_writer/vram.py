"""Make room on the GPU for a prompt model that runs outside ComfyUI's own memory management (ours).

A model in Ollama, in the llama.cpp child or in transformers does not take part in ComfyUI's loading and unloading, so
a loaded H3 would leave it no room. ComfyUI's models are unloaded only when the free memory does not cover the need.
"""

from __future__ import annotations

import time
from typing import Any, Callable

GB = 1000 ** 3
STEADY_BYTES = 64 * 1024 ** 2           # two readings closer than this = the memory has settled
SETTLE_SECONDS = 10.0


def model_need(file_bytes: int, context_tokens: int = 16384) -> int:
    """Rough memory of a model: its file, its context cache (measured on Ollama tags: ~13 % of the file per 16k tokens)
    and 1 GB of working space. About 10 % error. 0 = unknown size."""
    if file_bytes <= 0:
        return 0
    return int(file_bytes * (1.0 + 0.13 * context_tokens / 16384) + GB)


def _free(mm: Any, device: Any, other_process: bool) -> int:
    """Free bytes for the new model. Torch keeps freed blocks for itself; another process cannot use those."""
    total, torch_free = mm.get_free_memory(device, torch_free_too=True)
    return int(total - torch_free) if other_process else int(total)


def make_room(need: int, progress: Callable[[str], None], check_interrupt: Callable[[], None] | None = None,
              other_process: bool = True, mm: Any = None, sleep: Callable[[float], None] = time.sleep,
              clock: Callable[[], float] = time.monotonic) -> None:
    """Unload ComfyUI's models when ``need`` bytes are not free on its GPU (need 0 = unknown: unload to be safe)."""
    if mm is None:
        try:
            import comfy.model_management as mm
        except Exception:  # noqa: BLE001 - outside ComfyUI (tests, tools)
            return
    try:
        device = mm.get_torch_device()
        if getattr(device, "type", "cpu") in ("cpu", "mps"):
            return
        before = _free(mm, device, other_process)
        if need and before >= need:
            return
        mm.soft_empty_cache()
        free = _free(mm, device, other_process)
        if need and free >= need:
            return
        mm.unload_all_models()
        mm.soft_empty_cache()
        last, end = _free(mm, device, other_process), clock() + SETTLE_SECONDS
        while clock() < end:
            if check_interrupt is not None:
                check_interrupt()
            sleep(0.25)
            free = _free(mm, device, other_process)
            if abs(free - last) <= STEADY_BYTES:
                break
            last = free
    except Exception as e:  # noqa: BLE001 - making room is a help, never a reason to fail (Stop is no Exception)
        progress(f"GPU memory: could not make room ({type(e).__name__}: {e})")
        return
    progress(f"GPU memory: ComfyUI's models were unloaded, {before / GB:.1f} -> {free / GB:.1f} GB free; the next render "
             f"loads them again")
    if need and free < need:
        progress(f"GPU memory: the prompt model needs about {need / GB:.1f} GB, {(need - free) / GB:.1f} GB more than is "
                 f"free. It may run partly on the CPU (slow) or fail: pick a smaller model")
