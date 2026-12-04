# Original implementation (Code2Collapse, 2026-12-03), GPL-3.0, part of the H3 zero-offset plan
# (docs/research/h3tw_zero_offset_plan_2026-12-03.md, slices S2 and S4).
"""Exact, float plate pieces for the spatial tiles of the V2V windows node.

Why: a tile's plate piece used to be cut on whole plate pixels (round(ys / lat_h * H)), resized with core's 8-bit
PIL Lanczos (HDR > 1 clipped, 256 levels), capped at ~1 MP by ref_size() and shrunk by plate_scale to a size whose
patch grid does not match the tile's. H3 gives every reference block its own area-normalised, left-edge-aligned RoPE
grid, so a piece on another latent grid is fed to the model displaced (measured: 30.8 px at plate_scale 0.5 on a
960x544 tile, 10.7 px for a 1600x896 tile capped to 1344x768).

Here:
* ``plate_box`` maps the tile onto the plate in float plate pixels, for the three ways a canvas is made from a plate
  (stretch = today's proportional mapping, crop = centre crop to the canvas aspect, pad = centre pad);
* ``resample_box`` resamples exactly that float box with PIL's Lanczos-3 geometry (half-pixel centres, support
  3 x max(scale, 1), weights normalised per output pixel), in float with no clamp; taps outside the box but inside the
  plate are real plate pixels (the tile is a window of the resized plate, not a separately resized crop);
* ``piece_size`` picks the piece canvas: the tile's own size at plate_scale 1 (no 1 MP cap), otherwise the 32-grid size
  closest to the asked scale whose RoPE offset (``mmx_utils.h3_geometry.stream_offset_px``) is at most 0.5 px; when
  none exists the tile's own size is used, unless the caller explicitly accepts the offset.
"""

from __future__ import annotations

import functools
import math
import sys
from pathlib import Path

import torch

_SUITE = str(Path(__file__).resolve().parents[2])
if _SUITE not in sys.path:
    sys.path.insert(0, _SUITE)

FITS = ("stretch", "crop", "pad")
MAX_OFFSET_PX = 0.5
_A = 3.0


def _lanczos(x: float) -> float:
    if abs(x) < 1e-12:
        return 1.0
    if abs(x) >= _A:
        return 0.0
    px = math.pi * x
    return (math.sin(px) / px) * (math.sin(px / _A) / (px / _A))


def plate_axes(plate_h, plate_w, lat_h, lat_w, fit="stretch"):
    """(a_y, b_y, a_x, b_x): canvas coordinate u in [0, 1] -> plate pixel a + u * b, per axis."""
    if fit not in FITS:
        raise ValueError("plate_fit must be one of {}, got {!r}".format(FITS, fit))
    H, W = float(plate_h), float(plate_w)
    pa, ca = W / H, float(lat_w) / float(lat_h)
    ay, by, ax, bx = 0.0, H, 0.0, W
    if fit == "crop":
        if pa > ca:
            bx = H * ca
            ax = (W - bx) / 2.0
        elif pa < ca:
            by = W / ca
            ay = (H - by) / 2.0
    elif fit == "pad":
        if pa > ca:
            by = W / ca
            ay = -(by - H) / 2.0
        elif pa < ca:
            bx = H * ca
            ax = -(bx - W) / 2.0
    return ay, by, ax, bx


def plate_box(plate_h, plate_w, ys, xs, lat_h, lat_w, fit="stretch"):
    """The tile (latent spans ys, xs on a lat_h x lat_w canvas) as a float box (y0, y1, x0, x1) in plate pixels."""
    ay, by, ax, bx = plate_axes(plate_h, plate_w, lat_h, lat_w, fit)
    return (ay + ys[0] / lat_h * by, ay + ys[1] / lat_h * by, ax + xs[0] / lat_w * bx, ax + xs[1] / lat_w * bx)


def box_weights(in_size, b0, b1, out_size):
    """[out_size, in_size] float64 Lanczos-3 weights that resample the float span [b0, b1) of an axis of in_size
    pixels to out_size pixels (PIL geometry; taps clipped to the axis and renormalised, nearest pixel if none)."""
    in_size, out_size = int(in_size), int(out_size)
    scale = (b1 - b0) / out_size
    fs = max(scale, 1.0)
    support, ss = _A * fs, 1.0 / fs
    w = torch.zeros((out_size, in_size), dtype=torch.float64)
    for j in range(out_size):
        c = b0 + (j + 0.5) * scale
        lo = max(int(math.floor(c - support + 0.5)), 0)
        hi = min(int(math.floor(c + support + 0.5)), in_size)
        ks = [_lanczos((x + 0.5 - c) * ss) for x in range(lo, hi)]
        s = sum(ks)
        if hi <= lo or abs(s) < 1e-12:
            w[j, min(max(int(math.floor(c)), 0), in_size - 1)] = 1.0
            continue
        w[j, lo:hi] = torch.tensor(ks, dtype=torch.float64) / s
    return w


def _is_int(v):
    return abs(v - round(v)) < 1e-9


def resample_box(frames, box, out_w, out_h, chunk=8):
    """frames [N, H, W, C] (float) -> [N, out_h, out_w, C] float32: the float box (y0, y1, x0, x1) resampled with
    Lanczos-3, no clamp (HDR / log values survive). An integer box of the output's own size is a plain copy."""
    n, H, W, C = frames.shape
    y0, y1, x0, x1 = box
    if all(_is_int(v) for v in box) and round(y1 - y0) == out_h and round(x1 - x0) == out_w \
            and y0 >= 0 and x0 >= 0 and round(y1) <= H and round(x1) <= W:
        return frames[:, round(y0):round(y1), round(x0):round(x1)].float().clone()
    wy = box_weights(H, y0, y1, out_h)
    wx = box_weights(W, x0, x1, out_w)
    ry = torch.nonzero(wy.abs().sum(0) > 0).flatten()
    rx = torch.nonzero(wx.abs().sum(0) > 0).flatten()
    r0, r1, c0, c1 = int(ry[0]), int(ry[-1]) + 1, int(rx[0]), int(rx[-1]) + 1
    wy = wy[:, r0:r1].to(device=frames.device, dtype=torch.float32)
    wx = wx[:, c0:c1].to(device=frames.device, dtype=torch.float32)
    out = []
    for i in range(0, n, chunk):
        f = frames[i:i + chunk, r0:r1, c0:c1].float()
        f = torch.einsum("nhwc,ow->nhoc", f, wx)
        out.append(torch.einsum("nhwc,oh->nowc", f, wy))
    return torch.cat(out, 0)


def float_resize(pix, width, height, crop="disabled"):
    """[N, H, W, C] -> [N, height, width, C]: core's common_upscale geometry (crop 'disabled' = stretch, 'center' =
    cover + centre crop) with a float, unclamped Lanczos (mmx_utils.resample; core's lanczos is 8-bit PIL)."""
    from mmx_utils.resample import common_upscale_float  # noqa: WPS433
    return common_upscale_float(pix.movedim(-1, 1), int(width), int(height), "lanczos", crop).movedim(1, -1)


def _round32(v):
    return max(32, int(round(v / 32.0)) * 32)


@functools.lru_cache(maxsize=4096)
def offset_px(target_w, target_h, piece_w, piece_h):
    """Max abs RoPE displacement (target px) of a piece of piece_w x piece_h fed for a target of target_w x target_h."""
    from mmx_utils.h3_geometry import stream_offset_px  # noqa: WPS433 - needs core, imported when used
    return float(stream_offset_px((int(target_w), int(target_h)), (int(piece_w), int(piece_h)))["max_abs_px"])


def piece_size(tile_w, tile_h, scale=1.0, allow_offset=False):
    """Plate piece canvas (w, h, note) for a tile of tile_w x tile_h px.

    scale >= 1: the tile's own size (on the 32 grid), never capped. scale < 1: the 32-grid size nearest the asked one
    with a RoPE offset <= 0.5 px; with none, the tile's own size (note 'fallback') unless allow_offset, which keeps the
    asked size on the 32 grid (note 'offset')."""
    base = (_round32(tile_w), _round32(tile_h))
    if scale >= 1.0 - 1e-6:
        return base[0], base[1], "exact"
    want_w, want_h = tile_w * scale, tile_h * scale
    best = None
    for w in {_round32(want_w) + 32 * k for k in range(-2, 3)}:
        for h in {_round32(want_h) + 32 * k for k in range(-2, 3)}:
            if w < 32 or h < 32 or w > base[0] or h > base[1]:
                continue
            off = offset_px(base[0], base[1], w, h)
            key = (off > MAX_OFFSET_PX, abs(w * h - want_w * want_h) if off <= MAX_OFFSET_PX else off, -w * h)
            if best is None or key < best[0]:
                best = (key, w, h, off)
    if best is not None and best[3] <= MAX_OFFSET_PX:
        return best[1], best[2], "scaled"
    if allow_offset:
        # the size asked for (the pre-2026-12-03 piece without its 1 MP cap); its offset is reported, not hidden
        return min(_round32(want_w), base[0]), min(_round32(want_h), base[1]), "offset"
    return base[0], base[1], "fallback"


__all__ = ["FITS", "MAX_OFFSET_PX", "box_weights", "float_resize", "offset_px", "piece_size", "plate_axes", "plate_box",
           "resample_box"]
