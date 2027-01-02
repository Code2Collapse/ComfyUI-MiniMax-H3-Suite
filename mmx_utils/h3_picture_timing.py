# PORTED FROM: https://github.com/Kentskooking/ComfyUI-MiniMaxH3-Experiment timeline/timeline_offset.py
#   (MIT License, Copyright (c) 2026 kentskooking)
# Modified by Code2Collapse, 2026-12-31 (L9.689 / L9.680): the generated VIDEO rows only (audio stays), parts of a
# frame in both directions, builds the layout when core has not yet, one rewrite per sampling run. GPL-3.0 with this pack.
"""Move H3's generated picture in time against its references, keyframes and sound, by parts of a frame.

H3 places every token on one time axis (core ``comfy.ldm.minimax.model.PackedLayout``, FRAME_RESCALE units per frame)
and finds the matching moment of a reference by the distance on that axis. Measured on a face replacement (L9.680, 141
frames, 5 renders): the generated lips run about 0.45 frame ahead of the reference video, although the positions, the
reference and the VAE are on time. Telling the generated rows an earlier position makes them read earlier reference
content, so the action should land later. The frame count, the latent and its mask are unchanged.

Picture moments (L9.680): core packs pictures, then the reference videos, then the generated clip on that one axis. So the
pictures sit about one frame before frame 0 of <Video 1>, next to the content frame 0 reads, and they get 3 frames further
away from the end of the clip for every frame the clip gets longer (with two reference videos). Seen in a face replacement:
frame 0 kept the closed mouth of the pictures, and at 294 frames the last third lost the pictures and showed the original
face, at 209 frames not. A picture moment puts a picture where <Video 1> shows the same expression."""

import copy

import torch

import comfy.patcher_extension

WRAPPER_KEY = "c2c_h3_picture_timing"
LIMIT = 4.0  # frames


def parse_moments(text):
    """'276, 280, 213' -> [276.0, 280.0, 213.0]; an empty place keeps that picture where H3 puts it (None)."""
    text = str(text or "").strip()
    if not text:
        return []
    out = []
    for part in text.split(","):
        part = part.strip()
        try:
            value = float(part) if part else None
        except ValueError:
            raise ValueError("picture_moments: '{}' is not a frame number. Write one frame per picture, for example "
                             "120, 120, 45.".format(part)) from None
        if value is not None and not 0 <= value < 100000:
            raise ValueError("picture_moments: {:g} is not a frame of the clip. Count from 0.".format(value))
        out.append(value)
    return out


def _move_pictures(out, source, refs, moments):
    """Put picture N at frame moments[N] of the first reference video. Later pictures on the same frame follow 1 unit
    apart, as in core."""
    from comfy.ldm.minimax.model import FRAME_RESCALE
    rows = iter([(a, b) for a, b, kind in source.segments if kind == "ref_img"])
    pictures, video = [], None
    for blk in refs or ():
        if blk["kind"] == "image":
            pictures.append(next(rows))
        elif blk["kind"] in ("video", "video_audio"):
            span = next(rows)
            video = video or (span, int(blk["latent_t"]))
    if not pictures:
        return
    if video is None:
        raise ValueError("picture_moments needs a reference video: the frame numbers count in <Video 1>.")
    (start, _stop), latent_t = video
    total = sum(1 if k % 5 == 0 else 4 for k in range(latent_t))
    origin, used = float(source.position_ids[start, 0]), {}
    for number, ((a, b), moment) in enumerate(zip(pictures, moments), 1):
        if moment is None:
            continue
        if moment >= total:
            raise ValueError("picture_moments: picture {} is set to frame {:g}, but <Video 1> has {} frames (0 to {})."
                             .format(number, moment, total, total - 1))
        again = used[moment] = used.get(moment, -1) + 1
        out.position_ids[a:b, 0] = origin + moment * FRAME_RESCALE + again


def move_layout(layout, frames, refs=None, moments=()):
    """A copy of a core PackedLayout whose generated video rows act ``frames`` later (negative: earlier) and whose
    pictures sit at ``moments`` (frames of the first reference video)."""
    from comfy.ldm.minimax.model import FRAME_RESCALE
    out = copy.copy(layout)
    out.position_ids = layout.position_ids.clone()
    for a, b, kind in layout.segments:
        if kind == "video":
            out.position_ids[a:b, 0] -= float(frames) * FRAME_RESCALE
    if moments:
        _move_pictures(out, layout, refs, moments)
    return out


class PictureTiming:
    """DIFFUSION_MODEL wrapper: hands the H3 forward a layout with the generated video rows moved in time."""

    def __init__(self, frames, moments=()):
        self.frames = float(frames)
        self.moments = list(moments)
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
            self._cache = (layout, move_layout(layout, self.frames, payload.get("refs"), self.moments))
        return executor(*args, **dict(kwargs, minimax_payload=dict(payload, layout=self._cache[1])))


def apply(model, frames, picture_moments=""):
    """Installs the wrapper on an already cloned model; both off removes an earlier one. Returns the report or ''."""
    moments = parse_moments(picture_moments)
    frames = float(frames)
    if not -LIMIT <= frames <= LIMIT:
        raise ValueError("picture_timing must be between {:g} and {:g} frames, got {:g}".format(-LIMIT, LIMIT, frames))
    kind = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
    if hasattr(model, "remove_wrappers_with_key"):
        model.remove_wrappers_with_key(kind, WRAPPER_KEY)
    if frames == 0 and not any(m is not None for m in moments):
        return ""
    wrapper = PictureTiming(frames, moments)
    model.add_wrapper_with_key(kind, WRAPPER_KEY, wrapper)
    cb = getattr(comfy.patcher_extension, "CallbacksMP", None)
    if cb is not None and hasattr(model, "add_callback_with_key"):
        model.add_callback_with_key(cb.ON_CLEANUP, WRAPPER_KEY + "_cleanup", lambda *a, **k: wrapper.clear_cache())
    lines = []
    if frames:
        lines.append("picture timing: {:g} frame {}".format(abs(frames), "later" if frames > 0 else "earlier"))
    if wrapper.moments:
        lines.append("picture moments in <Video 1>: " + ", ".join(
            "<Picture {}> {}".format(i, "as H3 places it" if m is None else "frame {:g}".format(m))
            for i, m in enumerate(moments, 1)))
    return "\n".join(lines)
