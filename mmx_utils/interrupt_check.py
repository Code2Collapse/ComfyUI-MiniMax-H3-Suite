"""Stop-button check for long per-frame loops (L9.525).

``check()`` raises comfy's InterruptProcessingException when the user pressed Stop in ComfyUI. Outside ComfyUI
(offline unit tests, tools) comfy is not importable and ``check()`` does nothing.
"""
from __future__ import annotations

_throw = None


def check() -> None:
    """Raise InterruptProcessingException if processing was interrupted; no-op without ComfyUI."""
    global _throw
    if _throw is None:
        try:
            from comfy.model_management import throw_exception_if_processing_interrupted as fn
            _throw = fn
        except Exception:  # noqa: BLE001 - comfy absent or CUDA unavailable at import/CPU-only
            def _noop() -> None:
                return None
            _throw = _noop
    _throw()
