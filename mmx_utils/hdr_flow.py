"""HDR through the H3 Open Regen path: decode without the 0..1 clamp, and say honestly what light a picture holds.

Core's MiniMax H3 video VAE ends every decode in ``_finalize_pixels``, which clamps to 0..1, and its ``decode`` takes no
option to switch that off (comfy/ldm/minimax/vae.py). `decode_unclamped` swaps that one method for the time of one decode;
`can_decode_unclamped` says BEFORE sampling whether that is possible, so a finished run is never thrown away for it.
Working space everywhere: scene-linear Rec.709, 1.0 = diffuse white, float32.
"""
from __future__ import annotations

import inspect
import threading

import torch

_DECODE_LOCK = threading.RLock()


# ------------------------------------------------------------------------------------------------- unclamped decode
def _takes(fn, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _has_pixel_step(fsm) -> bool:
    return fsm is not None and all(hasattr(fsm, n) for n in ("_finalize_pixels", "pixel_std", "pixel_mean"))


def can_decode_unclamped(vae) -> str | None:
    """Why this VAE cannot decode without cutting light above 1.0; None = it can."""
    if vae is None:
        return "no video VAE is connected"
    fsm = getattr(vae, "first_stage_model", None)
    if _has_pixel_step(fsm):
        return None
    if _takes(getattr(vae, "decode", None), "vae_options") and (fsm is None or _takes(getattr(fsm, "decode", None), "clamp_output")):
        return None                                             # CrispVAE: has its own switch
    return (f"{type(fsm if fsm is not None else vae).__name__} has neither the MiniMax H3 pixel step (_finalize_pixels) nor "
            "a clamp_output option")


def decode_unclamped(vae, video: torch.Tensor) -> torch.Tensor:
    """vae.decode(video) with values above 1.0 and below 0.0 kept. Raises when that is not possible; never clips quietly."""
    why = can_decode_unclamped(vae)
    if why:
        raise RuntimeError(f"this VAE cuts every pixel at white, so HDR would be lost: {why}. Connect the MiniMax H3 video "
                           "VAE (or CrispVAE).")
    fsm = getattr(vae, "first_stage_model", None)
    if not _has_pixel_step(fsm):
        return vae.decode(video, vae_options={"clamp_output": False})
    used, live = [], [True]

    def keep(part):
        if not live[0]:                                         # another pack put this back after our decode ended
            return before(part)
        used.append(True)
        return part.float() * fsm.pixel_std.to(part.device, dtype=torch.float32) \
            + fsm.pixel_mean.to(part.device, dtype=torch.float32)

    with _DECODE_LOCK:
        own = "_finalize_pixels" in vars(fsm)                   # put back exactly what was there
        before = fsm._finalize_pixels
        switch = hasattr(fsm, "_clamp_output_override")         # CrispVAE's switch; it does not call _finalize_pixels then
        old_switch = getattr(fsm, "_clamp_output_override", None)
        fsm._finalize_pixels = keep
        if switch:
            fsm._clamp_output_override = False
        try:
            images = vae.decode(video)
        finally:
            live[0] = False
            if vars(fsm).get("_finalize_pixels") is keep:       # else another pack's patch is on top: leave it alone
                if own:
                    fsm._finalize_pixels = before
                else:
                    del fsm._finalize_pixels
            if switch:
                fsm._clamp_output_override = old_switch
    if not used and not (switch or _takes(getattr(fsm, "decode", None), "clamp_output")):
        lo, hi = float(images.min()), float(images.max())
        if lo >= 0.0 and hi <= 1.0:                             # outside 0..1 = another pack's own unclamped step ran
            raise RuntimeError("the VAE decoded without its _finalize_pixels step, so light above white may be cut: another "
                               "node pack or a new ComfyUI version changed the MiniMax H3 VAE. Update the MiniMax H3 Suite.")
    return images
