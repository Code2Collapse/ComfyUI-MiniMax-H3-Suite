# PORTED FROM: https://github.com/Kentskooking/ComfyUI-MiniMaxH3-Experiment timeline/timeline_offset.py
#   (MIT License, Copyright (c) 2026 kentskooking)
# Modified by Code2Collapse, 2026-12-31 (L9.689 / L9.680): the generated VIDEO rows only (audio stays), parts of a
# frame in both directions, builds the layout when core has not yet, one rewrite per sampling run. GPL-3.0 with this pack.
"""Move H3's generated picture in time against its references, keyframes and sound, by parts of a frame.

H3 places every token on one time axis (core ``comfy.ldm.minimax.model.PackedLayout``, FRAME_RESCALE units per frame)
and finds the matching moment of a reference by the distance on that axis. Measured on a face replacement (L9.680, 141
frames, 5 renders): the generated lips run about 0.45 frame ahead of the reference video, although the positions, the
reference and the VAE are on time. Telling the generated rows an earlier position makes them read earlier reference
content, so the action should land later. The frame count, the latent and its mask are unchanged."""

import copy

import torch

import comfy.patcher_extension

WRAPPER_KEY = "c2c_h3_picture_timing"
LIMIT = 4.0  # frames


def move_layout(layout, frames):
    """A copy of a core PackedLayout whose generated video rows act ``frames`` later (negative: earlier)."""
    from comfy.ldm.minimax.model import FRAME_RESCALE
    out = copy.copy(layout)
    out.position_ids = layout.position_ids.clone()
    for a, b, kind in layout.segments:
        if kind == "video":
            out.position_ids[a:b, 0] -= float(frames) * FRAME_RESCALE
    return out


class PictureTiming:
    """DIFFUSION_MODEL wrapper: hands the H3 forward a layout with the generated video rows moved in time."""

    def __init__(self, frames):
        self.frames = float(frames)
        self._cache = None  # (source layout, moved layout)

    def clear_cache(self):
        self._cache = None

    def __call__(self, executor, *args, **kwargs):
        payload = kwargs.get("minimax_payload") or {}
        if len(args) < 3:
            return executor(*args, **kwargs)
        x, context = args[0], args[2]
        image_model = isinstance(x, torch.Tensor) and not getattr(x, "is_nested", False) and x.ndim == 5
        if image_model:  # one picture: no time to move
            return executor(*args, **kwargs)
        vx = x[0]
        sig = (int(context.shape[1]), int(vx.shape[2]), (int(vx.shape[3]) + 1) // 2 * 2,
               (int(vx.shape[4]) + 1) // 2 * 2, int(x[1].shape[-1]))
        layout = payload.get("layout")
        if layout is None or layout.signature != sig:
            from comfy.ldm.minimax.model import PackedLayout  # same call as the core forward makes
            layout = PackedLayout(*sig, keyframes=payload.get("keyframes"), refs=payload.get("refs"))
        if self._cache is None or self._cache[0] is not layout:
            self._cache = (layout, move_layout(layout, self.frames))
        return executor(*args, **dict(kwargs, minimax_payload=dict(payload, layout=self._cache[1])))


def apply(model, frames):
    """Installs the wrapper on an already cloned model; 0 removes an earlier one. Returns the report line or ''."""
    frames = float(frames)
    if not -LIMIT <= frames <= LIMIT:
        raise ValueError("picture_timing must be between {:g} and {:g} frames, got {:g}".format(-LIMIT, LIMIT, frames))
    kind = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
    if hasattr(model, "remove_wrappers_with_key"):
        model.remove_wrappers_with_key(kind, WRAPPER_KEY)
    if frames == 0:
        return ""
    wrapper = PictureTiming(frames)
    model.add_wrapper_with_key(kind, WRAPPER_KEY, wrapper)
    cb = getattr(comfy.patcher_extension, "CallbacksMP", None)
    if cb is not None and hasattr(model, "add_callback_with_key"):
        model.add_callback_with_key(cb.ON_CLEANUP, WRAPPER_KEY + "_cleanup", lambda *a, **k: wrapper.clear_cache())
    return "picture timing: {:g} frame {}".format(abs(frames), "later" if frames > 0 else "earlier")
