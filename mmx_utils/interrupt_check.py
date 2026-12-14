"""Stop-button check for long per-frame loops (L9.525).

``check()`` raises comfy's InterruptProcessingException when the user pressed Stop in ComfyUI. Outside ComfyUI
(offline unit tests, tools) comfy is not importable and ``check()`` does nothing.
"""
from __future__ import annotations

try:
    from comfy.model_management import throw_exception_if_processing_interrupted as _throw
except ImportError:  # comfy absent: stand-alone tests / tools
    def _throw() -> None:
        return None


def check() -> None:
    """Raise InterruptProcessingException if processing was interrupted; no-op without ComfyUI."""
    _throw()
