# PORTED FROM: https://github.com/mo-akkakk/ComfyUI-MiniMaxH3-TemporalWindow-SpatialTiles@2dae4c4 h3_windows.py (MIT,
# Copyright (c) 2026 Mohamed (mo-akkakk); licence text in THIRD_PARTY_LICENSES/
# ComfyUI-MiniMaxH3-TemporalWindow-SpatialTiles-LICENSE.txt). Distributed as part of a GPL-3.0 work.
# Modified by Code2Collapse, 2026-11-26: start frames (WindowsWrapper.start, encode_start) frozen at the video start.
# Modified by Code2Collapse, 2026-12-03 (H3 zero-offset plan S1-S6, S8 + audit D1-D5): pre-flight report, float
# resizes, start_fit, exact plate pieces (h3_plate), ref_tail, av_exact_windows, sync calls the guider's own
# predict_noise, start frames = the LAST frames (+ tail audio padded to whole ticks), audio guides kept per window.
# Modified by Code2Collapse, 2026-12-14 (L9.434 S9, S12): tile_shift=spot; guide_resample=pixels (opt-in re-encode of
# guide / reference crops through the plate's vae instead of a latent bilinear resample).
"""Minimax H3 V2V Temporal Window & Spatial Tiles (mo-akkakk): temporal windows (stage 1 + 2) and spatial tiles (stage 2), as one model patch.

The patch wraps the guider's sampling run (OUTER_SAMPLE), so it works with KSampler,
SamplerCustomAdvanced and any guider, and every piece is an ordinary native H3 run:

  * windows are sampled one after another over the connected sigmas;
  * window k gets window k-1's finished frames over their overlap (video + audio)
    as a frame-0 guide clip, the latent form of "Add Guide with the previous batch's
    last frames", and the overlap is crossfaded ease-in-out;
  * each window's conditioning is the native one, re-timed to the window: reference
    videos sliced to the window, frame guides moved to window time (and dropped from
    windows that don't contain them);
  * with the CLIP routed through the node, the prompt is re-encoded per window, so Qwen
    sees only that window of <Video N> with timestamps from 0 (like a manual batch),
    and per tile with the matching crop;
  * optional spatial tiles inside a window, each sampled on its own crop and feather-blended;
    the soundtrack is taken from the first tile (or kept from the input);
  * optional colour match: a small per-channel DC offset (median, clamped) between a tile
    and its neighbours, and between a window and the previous window over their overlap.

Ideas for the guide resize and colour match come from LBH-123-AI's MMH3 Split Upscale; cropping guide clips at 5-latent chunks comes from the
native MiniMaxH3ContextWindows support in ComfyUI.
"""

import logging
import math
import re

import torch

try:
    import comfy.model_management
    import comfy.patcher_extension
    import comfy.sampler_helpers
except Exception:  # noqa: BLE001
    pass
import comfy.samplers
import comfy.utils
from comfy.ldm.minimax.model import FRAME_PER_TOKEN, FRAME_RESCALE

from . import h3_plate


_c2c_mm = None  # L9.525: comfy.model_management after the first check; False = no ComfyUI (import tried only once)


def _c2c_interrupt_check():
    """L9.525: raise ComfyUI's InterruptProcessingException when Stop was pressed; no-op outside ComfyUI."""
    global _c2c_mm
    if _c2c_mm is None:
        try:
            import comfy.model_management as _m
        except Exception:  # noqa: BLE001 - stand-alone / tests without ComfyUI
            _m = False
        _c2c_mm = _m
    if _c2c_mm is not False:
        _c2c_mm.throw_exception_if_processing_interrupted()


WRAPPER_KEY = "minimax_h3_windows"
TEXT_SOURCE = "minimax_h3_text_source"
CLIP_TOKENS = 5
AV_EXACT_TOKENS = 15  # 51 frames = 85 audio ticks: a window starting on this grid has an integer audio tick
FPS = 24
COLOR_CLAMP = 0.05


def frames_for_tokens(t):
    return sum(FRAME_PER_TOKEN[k % 5] for k in range(t))


def tokens_for_frames(frames):
    """Latent length of the largest valid H3 clip (17k + 5 frames) that fits in `frames`."""
    return 2 + 5 * max(0, (frames - 5) // 17)


def audio_ticks(frames):
    return round(frames * FRAME_RESCALE)


def plan_windows(latent_t, window_frames, overlap_frames, min_final_frames=0, av_exact=False):
    """[(start, length)] in latent tokens, clip-aligned.

    The last window ends on the last frame. By default it is pulled back to the full window
    length. With min_final_frames > 0 it keeps its natural (shorter) length when that is at
    least min_final_frames, and is otherwise pulled back only far enough to reach that minimum.
    av_exact (C2C 2026-12-03, audit D4): window starts snap DOWN to 15 tokens (51 frames, 85 audio ticks), so every
    window's audio starts on a whole tick (a start at 17m frames is otherwise up to 8.33 ms off). The overlap only
    grows. A start that cannot snap (window stride under 15 tokens) keeps the 5-token grid (the report shows it).
    """
    win = tokens_for_frames(window_frames)
    if window_frames <= 0 or win >= latent_t:
        return [(0, latent_t)]
    ov = min(tokens_for_frames(overlap_frames), win - CLIP_TOKENS)
    min_tok = min(win, tokens_for_frames(min_final_frames)) if min_final_frames > 0 else win
    windows = [(0, win)]
    # C2C 2026-12-04: hard bound. Every pass must move the start forward; an off-grid latent length (not 17k+5
    # frames) used to re-append the same pulled-back window forever and never cover the last token.
    max_iter = latent_t + 2
    while windows[-1][0] + win < latent_t:
        max_iter -= 1
        if max_iter < 0:
            raise RuntimeError("Minimax H3 windows: window plan did not converge (latent_t={}, window {} tokens, "
                               "overlap {} tokens).".format(latent_t, win, ov))
        prev = windows[-1][0]
        start = prev + win - ov
        if av_exact and start // AV_EXACT_TOKENS * AV_EXACT_TOKENS > prev:
            start = start // AV_EXACT_TOKENS * AV_EXACT_TOKENS
        if start + win > latent_t and latent_t - start < min_tok:
            start = (latent_t - min_tok) // CLIP_TOKENS * CLIP_TOKENS
            if start + win < latent_t:
                # off-grid latent length: rounding down leaves the last token(s) uncovered (and the loop would
                # re-append this window forever). Round UP instead; the last window ends on the last frame, up to
                # 4 tokens shorter. It is > prev because prev + win < latent_t (loop condition).
                start = -(-(latent_t - win) // CLIP_TOKENS) * CLIP_TOKENS
                if start >= latent_t:
                    start = latent_t - win
            if av_exact:
                # round UP so the last window still ends on the last frame (it may be up to 14 tokens shorter)
                up = -(-(latent_t - min_tok) // AV_EXACT_TOKENS) * AV_EXACT_TOKENS
                # C2C 2026-12-04: never past prev + win - ov, or the frames between the two windows are never
                # sampled (latent 17, window 39, overlap 5: old plan [(0, 12), (15, 2)] left tokens 12-14 empty).
                if prev < up <= min(latent_t - 2, prev + win - ov):
                    start = up
        windows.append((start, min(win, latent_t - start)))
    return windows


def plan_tiles(total, size, overlap):
    """[(start, stop)] in latent units covering [0, total), starts on the 2x2 patch grid."""
    if size <= 0 or size >= total:
        return [(0, total)]
    stride = max(2, size - overlap)
    n = max(2, math.ceil((total - size) / stride) + 1)
    last = (total - size) // 2 * 2
    starts = sorted({min(last, round(i * last / (n - 1) / 2) * 2) for i in range(n)})
    spans = [(s, s + size) for s in starts]
    spans[-1] = (spans[-1][0], total)
    return spans


def plan_tiles_count(total, count, overlap):
    """Exactly `count` tiles (fewer only if the frame is too small) covering [0, total), starts on the 2x2 patch
    grid, neighbours sharing at least `overlap` latents. Tiles are as small as that allows, all the same size."""
    count = max(1, int(count))
    if count == 1 or total <= 2:
        return [(0, total)]
    count = min(count, total // 2)
    size = min(total, math.ceil((total + (count - 1) * overlap) / count))
    size += size % 2
    while size < total:
        d = (total - size) // 2                     # free range, in 2-latent steps
        if d < count - 1:                           # not enough room for distinct starts: fewer tiles
            count = d + 1
        gap = 2 * math.ceil(d / (count - 1)) if count > 1 else 0
        if gap <= size - overlap:
            break
        size += 2
    if size >= total or count == 1:
        return [(0, total)]
    d = (total - size) // 2
    starts = [2 * round(i * d / (count - 1)) for i in range(count)]
    spans = [(st, st + size) for st in starts]
    spans[-1] = (spans[-1][0], total)
    return spans


def feather(n, left, right):
    w = torch.ones(n)
    i = torch.arange(n, dtype=torch.float32)
    if left > 0:
        w = torch.minimum(w, (i + 1.0) / (left + 1.0))
    if right > 0:
        w = torch.minimum(w, (n - i) / (right + 1.0))
    return w


def ease_in_out(n):
    t = torch.linspace(0.0, 1.0, n + 2)[1:-1]
    return t * t * (3.0 - 2.0 * t)


def tile_weight(ys, xs, yi, xi):
    (y0, y1), (x0, x1) = ys[yi], xs[xi]
    wy = feather(y1 - y0, ys[yi - 1][1] - y0 if yi > 0 else 0, y1 - ys[yi + 1][0] if yi + 1 < len(ys) else 0)
    wx = feather(x1 - x0, xs[xi - 1][1] - x0 if xi > 0 else 0, x1 - xs[xi + 1][0] if xi + 1 < len(xs) else 0)
    return wy.view(-1, 1) * wx.view(1, -1)


def spot_seams(spans, k):
    """C2C 2026-12-14 (plan S9, SpotDiffusion arXiv 2407.15507, experimental): seam positions between neighbouring
    tiles for sampling step k. Each seam lies inside its overlap band on the 2-latent grid and moves with k, so seams
    never stay put; seams are kept in order so every cell has exactly one owning tile whose span contains it."""
    seams, prev = [], 0
    for i in range(len(spans) - 1):
        a, b = spans[i + 1][0], spans[i][1]
        choices = list(range(a, b + 1, 2)) or [a]
        s = max(prev, choices[k % len(choices)])
        seams.append(s)
        prev = s
    return seams


def spot_weights(ys, xs, k):
    """0/1 weights per tile (tile order: row-major over ys, xs) for step k: every latent cell is owned by exactly one
    tile, so the weights sum to 1 everywhere; deterministic in k."""
    def owners(spans):
        idx = torch.arange(spans[-1][1])
        own = torch.zeros_like(idx)
        for s in spot_seams(spans, k):
            own += (idx >= s).long()
        return own
    oy, ox = owners(ys), owners(xs)
    out = []
    for yi, (y0, y1) in enumerate(ys):
        for xi, (x0, x1) in enumerate(xs):
            out.append(((oy[y0:y1] == yi).float().view(-1, 1) * (ox[x0:x1] == xi).float().view(1, -1)))
    return out


def dc_offset(pairs, clamp=COLOR_CLAMP, min_samples=64):
    """Per-channel median of (new - old) over the given region pairs, clamped; None if there is too little to measure."""
    pairs = [(a, b) for a, b in pairs if a.numel() > 0 and a.numel() // a.shape[1] >= min_samples]
    if not pairs:
        return None
    d = torch.cat([(a.float() - b.float()).movedim(1, -1).reshape(-1, a.shape[1]) for a, b in pairs])
    return d.median(dim=0).values.clamp(-clamp, clamp)


def crop_box(ys, xs, lat_h, lat_w, rh, rw):
    # the tile's normalized frame box on another grid, snapped to the 2x2 patch grid
    ry0 = min(rh - 2, math.floor(ys[0] / lat_h * rh / 2) * 2)
    ry1 = max(ry0 + 2, min(rh, math.ceil(ys[1] / lat_h * rh / 2) * 2))
    rx0 = min(rw - 2, math.floor(xs[0] / lat_w * rw / 2) * 2)
    rx1 = max(rx0 + 2, min(rw, math.ceil(xs[1] / lat_w * rw / 2) * 2))
    return ry0, ry1, rx0, rx1


def exact_crop(lat, ys, xs, lat_h, lat_w):
    """The tile's exact area of a latent on another grid, resampled to an even size.
    On the same grid (stage 1, plate == canvas) this is a plain slice, so nothing changes there."""
    rh, rw = lat.shape[-2], lat.shape[-1]
    fy0, fy1 = ys[0] * rh / lat_h, ys[1] * rh / lat_h
    fx0, fx1 = xs[0] * rw / lat_w, xs[1] * rw / lat_w
    oh = max(2, int(round((fy1 - fy0) / 2)) * 2)
    ow = max(2, int(round((fx1 - fx0) / 2)) * 2)
    if all(abs(v - round(v)) < 1e-6 for v in (fy0, fy1, fx0, fx1)) and round(fy1 - fy0) == oh and round(fx1 - fx0) == ow:
        return lat[..., round(fy0):round(fy1), round(fx0):round(fx1)]
    lead = lat.shape[:-2]
    gy = (fy0 + (torch.arange(oh, dtype=torch.float32) + 0.5) * (fy1 - fy0) / oh) / rh * 2 - 1
    gx = (fx0 + (torch.arange(ow, dtype=torch.float32) + 0.5) * (fx1 - fx0) / ow) / rw * 2 - 1
    grid = torch.stack(torch.meshgrid(gy, gx, indexing="ij")[::-1], dim=-1).unsqueeze(0).to(lat.device)
    src = lat.reshape(1, -1, rh, rw).float()
    out = torch.nn.functional.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out.reshape(tuple(lead) + (oh, ow)).to(lat.dtype)


# C2C 2026-12-14 (L9.434 zero-offset plan S12, latent-resample avoidance, opt-in): a guide or reference latent on
# another grid than the canvas is bilinear-resampled IN LATENT SPACE by exact_crop / resize_keyframes. With
# guide_resample = pixels (and the plate's vae connected) it is instead decoded, resampled in float pixels (Lanczos,
# unclamped, same float box) and encoded again. Off (default) = the latent path, bit-identical.
RESAMPLE_PATHS = ("latent", "pixels")


def _needs_resample(lat, ys, xs, lat_h, lat_w):
    rh, rw = lat.shape[-2], lat.shape[-1]
    f = (ys[0] * rh / lat_h, ys[1] * rh / lat_h, xs[0] * rw / lat_w, xs[1] * rw / lat_w)
    oh, ow = max(2, int(round((f[1] - f[0]) / 2)) * 2), max(2, int(round((f[3] - f[2]) / 2)) * 2)
    return not (all(abs(v - round(v)) < 1e-6 for v in f) and round(f[1] - f[0]) == oh and round(f[3] - f[2]) == ow)


def _repix_cached(cache, lat, key, make):
    """cache: key -> (source tensor, result). Keyed on the memory the latent views (window slices are new view objects
    of the same storage each call); the source is held, so that memory cannot be freed and reused by another tensor."""
    k = (key, lat.data_ptr(), tuple(lat.shape), tuple(lat.stride()), str(lat.dtype), str(lat.device))
    hit = cache.get(k)
    if hit is not None:
        return hit[1]
    out = make()
    cache[k] = (lat, out)
    return out


def _decode_pixels(vae, lat):
    """[B, C, T, h, w] (or [B, C, h, w]) -> [N, H, W, C] float32, unclamped."""
    pix = vae.decode(lat)
    if pix.ndim == 5:
        pix = pix.reshape(-1, *pix.shape[-3:])
    return pix.float()


def repix_crop(lat, ys, xs, lat_h, lat_w, vae, cache, warned):
    """exact_crop through pixels: same float box and output size as exact_crop, but decoded, Lanczos-resampled and
    encoded. Falls back to exact_crop (logged once) when the VAE gives back another latent shape."""
    if not _needs_resample(lat, ys, xs, lat_h, lat_w):
        return exact_crop(lat, ys, xs, lat_h, lat_w)
    rh, rw = lat.shape[-2], lat.shape[-1]
    fy0, fy1 = ys[0] * rh / lat_h, ys[1] * rh / lat_h
    fx0, fx1 = xs[0] * rw / lat_w, xs[1] * rw / lat_w
    oh = max(2, int(round((fy1 - fy0) / 2)) * 2)
    ow = max(2, int(round((fx1 - fx0) / 2)) * 2)

    def make():
        pix = _decode_pixels(vae, lat)
        sy, sx = pix.shape[1] / rh, pix.shape[2] / rw
        piece = h3_plate.resample_box(pix[..., :3], (fy0 * sy, fy1 * sy, fx0 * sx, fx1 * sx),
                                      int(round(ow * sx)), int(round(oh * sy)))
        z = vae.encode(piece)
        if tuple(z.shape[-2:]) != (oh, ow) or (lat.ndim == 5 and z.shape[2] != lat.shape[2]):
            if "repix_shape" not in warned:
                warned.add("repix_shape")
                logging.warning("MiniMax H3 windows: guide_resample=pixels got latent {} back for {}; the latent "
                                "bilinear crop is used.".format(tuple(z.shape), tuple(lat.shape)))
            return exact_crop(lat, ys, xs, lat_h, lat_w)
        if "repix_crop" not in warned:
            warned.add("repix_crop")
            logging.info("MiniMax H3 windows: guide_resample=pixels: reference latent {}x{} cropped through pixels "
                         "(float box y {:.3f}-{:.3f}, x {:.3f}-{:.3f} latent px) instead of a latent bilinear "
                         "resample.".format(rw, rh, fy0, fy1, fx0, fx1))
        return z.to(device=lat.device, dtype=lat.dtype)
    return _repix_cached(cache, lat, ("crop", ys, xs, lat_h, lat_w), make)


def repix_resize(lat, lat_h, lat_w, vae, cache, warned):
    """resize_keyframes' bilinear stretch through pixels (float Lanczos stretch to the canvas)."""
    def make():
        pix = _decode_pixels(vae, lat)
        out = h3_plate.float_resize(pix[..., :3], lat_w * 16, lat_h * 16, "disabled")
        z = vae.encode(out)
        if tuple(z.shape[-2:]) != (lat_h, lat_w) or z.shape[2] != lat.shape[2]:
            if "repix_shape" not in warned:
                warned.add("repix_shape")
                logging.warning("MiniMax H3 windows: guide_resample=pixels got latent {} back for {}; the latent "
                                "bilinear resize is used.".format(tuple(z.shape), tuple(lat.shape)))
            return None
        if "repix_resize" not in warned:
            warned.add("repix_resize")
            logging.info("MiniMax H3 windows: guide_resample=pixels: guide latent {}x{} resized to the canvas {}x{} "
                         "through pixels instead of a latent bilinear resample.".format(
                             lat.shape[-1], lat.shape[-2], lat_w, lat_h))
        return z.to(device=lat.device, dtype=lat.dtype)
    return _repix_cached(cache, lat, ("resize", lat_h, lat_w), make)


REF_SHORT_EDGE, REF_MAX_PIXELS = 768, 768 * 1344


def ref_size(w, h):
    """H3's reference-video size for a w x h source (as in MiniMax H3 Reference to Video): 768 short edge,
    768*1344 area cap, multiples of 32, never upscaled."""
    ratio = w / h
    nw, nh = (REF_SHORT_EDGE * ratio, REF_SHORT_EDGE) if ratio >= 1.0 else (REF_SHORT_EDGE, REF_SHORT_EDGE / ratio)
    if nw * nh > REF_MAX_PIXELS:
        k = math.sqrt(REF_MAX_PIXELS / (nw * nh))
        nw, nh = nw * k, nh * k
    cw, ch = max(32, round(nw / 32) * 32), max(32, round(nh / 32) * 32)
    if w * h < cw * ch:
        cw, ch = max(32, round(w / 32) * 32), max(32, round(h / 32) * 32)
    return cw, ch


def plate_latent(plate, vae, f_start, f_count, ys, xs, lat_h, lat_w, n_tokens, scale=1.0, fit="stretch",
                 allow_offset=False, pad_frames=False, info=None):
    """Encode the tile's exact area of the full-resolution plate for frames [f_start, f_start + f_count).

    C2C 2026-12-03 (zero-offset plan S2/S4): the tile maps onto the plate as a FLOAT box (plate_fit: how the canvas
    was made from the plate), resampled with a float Lanczos (no 8-bit, HDR > 1 survives; an integer box of the
    piece's own size is a plain copy), at a piece size whose RoPE grid matches the tile (h3_plate.piece_size: the
    tile's own size at plate_scale 1, no 1 MP cap; a smaller size only when it is within 0.5 px)."""
    frames = plate[f_start:f_start + f_count]
    if frames.shape[0] < f_count:
        if not pad_frames or plate.shape[0] == 0:
            return None
        last = plate[-1:] if frames.shape[0] == 0 else frames[-1:]
        frames = torch.cat([frames, last.expand((f_count - frames.shape[0],) + tuple(last.shape[1:]))], 0)
    H, W = frames.shape[1], frames.shape[2]
    box = h3_plate.plate_box(H, W, ys, xs, lat_h, lat_w, fit)
    tile_w, tile_h = (xs[1] - xs[0]) * 16, (ys[1] - ys[0]) * 16
    cw, ch, note = h3_plate.piece_size(tile_w, tile_h, scale, allow_offset)
    if info is not None:
        info.update({"tile_px": (tile_w, tile_h), "piece_px": (cw, ch), "note": note, "box": box, "fit": fit,
                     "plate_px": (W, H)})
    pix = h3_plate.resample_box(frames[..., :3], box, cw, ch)
    z = vae.encode(pix)
    if z.shape[2] != n_tokens:
        return None
    return z, ch // 16, cw // 16


def crop_pixels(images, ys, xs, lat_h, lat_w):
    h, w = images.shape[1], images.shape[2]
    y0, y1 = round(ys[0] / lat_h * h), max(round(ys[0] / lat_h * h) + 1, round(ys[1] / lat_h * h))
    x0, x1 = round(xs[0] / lat_w * w), max(round(xs[0] / lat_w * w) + 1, round(xs[1] / lat_w * w))
    return images[:, y0:y1, x0:x1]


# ---------------------------------------------------------------- per-piece conditioning


REF_TAILS = ("keep", "pad_last")
PLATE_INFO = ("plate", "info")  # text_cache entry: plate key -> what plate_latent chose (for the pre-flight report)


def ref_window_span(ref_t, k0, k1, tail="keep"):
    """Latent range of a reference video covering window [k0, k1); a shorter reference gives its tail.
    tail = pad_last (C2C 2026-12-03, plan S5): always [k0, k1); the part past the reference is its last token held."""
    if k1 <= ref_t or tail == "pad_last":
        return k0, k1
    return min(k0, (ref_t - 2) // CLIP_TOKENS * CLIP_TOKENS), ref_t


def _held_slice(lat, s, e):
    """lat[:, :, s:e] with the tokens past the end replaced by the last token, held."""
    n = lat.shape[2]
    if e <= n:
        return lat[:, :, s:e]
    part = lat[:, :, s:n] if s < n else lat[:, :, n:n]
    hold = lat[:, :, n - 1:n].expand(tuple(lat.shape[:2]) + (e - max(s, n),) + tuple(lat.shape[3:]))
    return torch.cat([part, hold], 2)


def window_refs(refs, k0, k1, tail="keep"):
    out = []
    for blk in refs:
        if blk["kind"] not in ("video", "video_audio"):
            out.append(blk)
            continue
        s, e = ref_window_span(blk["latent_t"], k0, k1, tail)
        new = dict(blk)
        new["latent"] = _held_slice(blk["latent"], s, e)
        new["latent_t"] = e - s
        audio = blk.get("audio_latent")
        if audio is not None and blk["ref_audio_t"] > 0:
            a0 = min(audio_ticks(frames_for_tokens(s)), audio.shape[-1])
            a1 = min(a0 + audio_ticks(frames_for_tokens(e) - frames_for_tokens(s)), audio.shape[-1])
            if a1 <= a0 and tail == "pad_last":
                a0 = a1 = 0
            if a1 > a0:
                new["audio_latent"] = audio[..., a0:a1]
                new["ref_audio_t"] = a1 - a0
            else:
                new.update({"audio_latent": None, "ref_audio_t": 0, "kind": "video"})
        out.append(new)
    return out


def tile_refs(refs, ys, xs, lat_h, lat_w, crop_images, repix=None, skip=None):
    """repix = (vae, cache, warned) for guide_resample = pixels (S12), else None (latent bilinear, unchanged).
    skip = index of the block plate_refs replaces anyway (kept on the cheap latent path)."""
    out = []
    for bi, blk in enumerate(refs):
        if blk["kind"] not in ("video", "video_audio") and not (crop_images and blk["kind"] == "image"):
            out.append(blk)
            continue
        new = dict(blk)
        new["latent"] = (exact_crop(blk["latent"], ys, xs, lat_h, lat_w) if repix is None or bi == skip
                         else repix_crop(blk["latent"], ys, xs, lat_h, lat_w, repix[0], repix[1], repix[2]))
        new["latent_h"], new["latent_w"] = new["latent"].shape[-2], new["latent"].shape[-1]
        out.append(new)
    return out


def window_keyframes(keyframes, k0, k1, warned):
    """Frame guides moved to window time. A guide clip that crosses the window edge keeps its 5-latent
    (17-frame) chunks that lie inside the window; its audio is kept as a separate audio guide."""
    f0, frames = frames_for_tokens(k0), frames_for_tokens(k1) - frames_for_tokens(k0)
    a0 = audio_ticks(f0) if k0 > 0 else 0
    a1 = audio_ticks(f0 + frames)
    out = []
    for kf in keyframes:
        idx = kf["resolved_frame_index"] - f0
        latent = kf.get("latent")
        span = 1 if latent is None or latent.shape[2] <= 1 else frames_for_tokens(latent.shape[2])
        audio = kf.get("audio_latent")
        # C2C 2026-12-03 (audit D5): an image+audio or audio-only guide spans its SOUND too; it was dropped from a
        # window that starts after its frame even while its sound runs on into that window
        aud_end = idx + audio.shape[-1] / FRAME_RESCALE if audio is not None else idx + span
        if 0 <= idx and idx + span <= frames:
            new = dict(kf)
            new["resolved_frame_index"] = idx
            audio = kf.get("audio_latent")
            if audio is not None:
                max_rt = math.floor(audio_ticks(frames) - FRAME_RESCALE * idx)
                new["audio_latent"] = audio[..., :max_rt] if max_rt >= 1 else None
            out.append(new)
            continue
        if idx >= frames or (idx + span <= 0 and aud_end <= 0):
            continue
        # crossing the window edge
        if "guide_clip" not in warned:
            warned.add("guide_clip")
            logging.info("MiniMax H3 windows: a guide clip crosses a window edge; the window keeps the part of it inside.")
        if latent is not None and latent.shape[2] > 1:
            vt = latent.shape[2]
            gs = [frames_for_tokens(g) for g in range(vt + 1)]
            chunks = [g for g in range(0, vt, CLIP_TOKENS) if idx + gs[g] >= 0 and idx + gs[min(g + CLIP_TOKENS, vt)] <= frames]
            if chunks:
                new = {k: v for k, v in kf.items() if k != "audio_latent"}
                new["resolved_frame_index"] = idx + gs[chunks[0]]
                new["latent"] = latent[:, :, chunks[0]:chunks[-1] + CLIP_TOKENS]
                out.append(new)
        audio = kf.get("audio_latent")
        if audio is not None:
            t = FRAME_RESCALE * kf["resolved_frame_index"]
            j0, j1 = max(0, math.ceil(a0 - t)), min(audio.shape[-1], math.ceil(a1 - t))
            if j1 > j0:
                new = {k: v for k, v in kf.items() if k != "latent"}
                new["resolved_frame_index"] = (t + j0 - a0) / FRAME_RESCALE
                new["audio_latent"] = audio[..., j0:j1]
                out.append(new)
    return out


def resize_keyframes(keyframes, lat_h, lat_w, warned, repix=None):
    """Bilinear-resize guide latents encoded at another resolution to the canvas, so tiles crop the right area.
    repix = (vae, cache): guide_resample = pixels (S12), through decode / float Lanczos / encode instead."""
    out = []
    for kf in keyframes:
        lat = kf.get("latent")
        if lat is not None and tuple(lat.shape[-2:]) != (lat_h, lat_w) and repix is not None and lat.ndim == 5:
            z = repix_resize(lat, lat_h, lat_w, repix[0], repix[1], warned)
            if z is not None:
                kf = dict(kf)
                kf["latent"] = z
                out.append(kf)
                continue
        if lat is not None and tuple(lat.shape[-2:]) != (lat_h, lat_w):
            if "guide_resize" not in warned:
                warned.add("guide_resize")
                logging.info("MiniMax H3 windows: guide latent {}x{} resized to the canvas {}x{}.".format(
                    lat.shape[-1], lat.shape[-2], lat_w, lat_h))
            b, c, t, h, w = lat.shape
            r = torch.nn.functional.interpolate(lat.float().movedim(2, 1).reshape(b * t, c, h, w), size=(lat_h, lat_w),
                                                mode="bilinear", align_corners=False)
            kf = dict(kf)
            kf["latent"] = r.reshape(b, t, c, lat_h, lat_w).movedim(1, 2).to(lat.dtype)
        out.append(kf)
    return out


def tile_keyframes(keyframes, ys, xs):
    out = []
    for kf in keyframes:
        if kf.get("latent") is not None:
            kf = dict(kf)
            kf["latent"] = kf["latent"][..., ys[0]:ys[1], xs[0]:xs[1]]
        out.append(kf)
    return out


def piece_text(source, f0, frames, ys, xs, lat_h, lat_w, crop_images, cache, gen=None):
    """Re-encode the prompt for one piece: <Video N> trimmed to the window (timestamps from 0), cropped to the tile.
    With gen (Long Generation node): the window's scheduled prompt text, and Image to Video images only in their window."""
    t0, t1 = f0 / FPS, (f0 + frames) / FPS
    text = source["text"]
    if gen is not None:
        text = gen["compose"](source["text"], f0, frames)
    clip = source["clip"]
    if source.get("images") is not None:
        imgs = source["images"]
        at = gen["image_frames"].get(id(source)) if gen is not None else None
        if at is not None and gen["policy"] == "own_window":
            imgs = [im for im, fi in zip(imgs, at) if fi is None or f0 <= fi < f0 + frames]
        cond = clip.encode_from_tokens_scheduled(clip.tokenize(text, images=imgs))
        return cond[0][0], cond[0][1].get("minimax_token_tags")
    items = []
    for it in source["items"]:
        it = dict(it)
        if it["type"] == "video":
            ts = it.get("timestamps") or [i / 2.0 for i in range(it["data"].shape[0])]
            keep = [i for i, t in enumerate(ts) if t0 <= t < t1] or [min(range(len(ts)), key=lambda i: abs(ts[i] - t0))]
            it["data"] = it["data"][keep]
            it["timestamps"] = [ts[i] - ts[keep[0]] for i in keep]
            if ys is not None:
                it["data"] = crop_pixels(it["data"], ys, xs, lat_h, lat_w)
        elif it["type"] == "image" and ys is not None and crop_images:
            it["data"] = crop_pixels(it["data"], ys, xs, lat_h, lat_w)
        items.append(it)
    cond = clip.encode_from_tokens_scheduled(clip.tokenize(text, minimax_ref_items=items))
    return cond[0][0], cond[0][1].get("minimax_token_tags")


def plate_refs(orig, refs, k0, k1, ys, xs, lat_h, lat_w, plate, warned, cache, tail="keep"):
    """Swap the first reference video's tile latent for the tile's exact area of the full-resolution plate."""
    images, vae, scale = plate[:3]
    fit, allow = (plate[3], plate[4]) if len(plate) >= 5 else ("stretch", False)
    vi = next((i for i, b in enumerate(orig) if b["kind"] in ("video", "video_audio")), None)
    if vi is None:
        return refs
    s, e = ref_window_span(orig[vi]["latent_t"], k0, k1, tail)
    key = ("plate", s, e, ys, xs)
    if key not in cache:
        f0 = frames_for_tokens(s)
        info = {}
        cache[key] = plate_latent(images, vae, f0, frames_for_tokens(e) - f0, ys, xs, lat_h, lat_w, e - s, scale,
                                  fit=fit, allow_offset=allow, pad_frames=tail == "pad_last", info=info)
        cache.setdefault(PLATE_INFO, {})[key] = info
        if info.get("note") == "fallback" and "plate_fallback" not in warned:
            warned.add("plate_fallback")
            logging.warning("MiniMax H3 windows: plate_scale {} has no piece size within {} px of the tile's RoPE grid "
                            "(tile {}x{}); the plate piece is encoded at the tile's own size {}x{} instead (exact, "
                            "slower). Turn on allow_plate_offset to keep the smaller piece and its offset.".format(
                                scale, h3_plate.MAX_OFFSET_PX, *info["tile_px"], *info["piece_px"]))
        if cache[key] is None and "plate_short" not in warned:
            warned.add("plate_short")
            logging.warning("MiniMax H3 windows: the plate input is shorter than the reference video; "
                            "those tiles use the reference video instead.")
    hit = cache[key]
    if hit is None:
        return refs
    z, h, w = hit
    refs = list(refs)
    new = dict(refs[vi])
    new["latent"], new["latent_h"], new["latent_w"] = z, h, w
    refs[vi] = new
    return refs


def _repix(plate, warned):
    """(vae, cache, warned) when the plate tuple carries guide_resample = pixels (its 6th item, a cache dict)."""
    if plate is None or len(plate) < 6 or plate[5] is None:
        return None
    return plate[1], plate[5], warned


def piece_conds(conds, k0, k1, ys, xs, lat_h, lat_w, crop_images, carry, warned, text_cache, plate=None, gen=None,
                text=True, ref_tail="keep"):
    out = {}
    split_space = ys is not None
    f0, frames = frames_for_tokens(k0), frames_for_tokens(k1) - frames_for_tokens(k0)
    for kind, lst in conds.items():
        new_lst = []
        for c in lst:
            c = c.copy()
            refs = c.get("minimax_refs")
            if refs:
                orig = refs
                refs = window_refs(refs, k0, k1, ref_tail)
                skip = next((i for i, b in enumerate(orig) if b["kind"] in ("video", "video_audio")), None)
                refs = tile_refs(refs, ys, xs, lat_h, lat_w, crop_images, _repix(plate, warned),
                                 skip) if split_space else refs
                if split_space and plate is not None:
                    refs = plate_refs(orig, refs, k0, k1, ys, xs, lat_h, lat_w, plate, warned, text_cache, ref_tail)
                c["minimax_refs"] = refs
            kfs = window_keyframes(c.get("minimax_keyframes") or [], k0, k1, warned)
            if split_space:
                rp = _repix(plate, warned)
                kfs = tile_keyframes(resize_keyframes(kfs, lat_h, lat_w, warned, rp[:2] if rp else None), ys, xs)
            if carry is not None and kind == "positive":
                kfs = kfs + [carry]
            if kfs or "minimax_keyframes" in c:
                c["minimax_keyframes"] = kfs
            source = c.get(TEXT_SOURCE) if text else None
            if source is not None:
                key = (id(source), k0, k1, ys, xs)
                if key not in text_cache:
                    text_cache[key] = piece_text(source, f0, frames, ys, xs, lat_h, lat_w, crop_images, text_cache, gen)
                c["cross_attn"], tags = text_cache[key]
                if tags is not None:
                    c["minimax_token_tags"] = tags
            new_lst.append(c)
        out[kind] = new_lst
    return out


# ---------------------------------------------------------------- the sampling wrapper


TIME = r"(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds)?"
LINE_START = re.compile(r"^" + TIME + r"\s*[:\-]\s*(.*)$", re.IGNORECASE)              # "6s: text"
LINE_RANGE = re.compile(r"^\[\s*" + TIME + r"\s*-\s*" + TIME + r"\s*\]\s*(.*)$", re.IGNORECASE)  # "[6s-10s] text"


def parse_schedule(text):
    """Prompt schedule as [(start, end or None, text)] sorted by start (seconds at H3's 24 fps).
    Lines are "6s: text" (until the next line) or "[6s-10s] text" (H3's own timeline format).
    Lines without a time continue the previous entry; text with no times at all is one entry from 0 s."""
    entries = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.lower().rstrip(":") == "timeline":
            continue
        m = LINE_RANGE.match(line)
        if m:
            entries.append([float(m.group(1)), float(m.group(2)), m.group(3).strip()])
            continue
        m = LINE_START.match(line)
        if m:
            entries.append([float(m.group(1)), None, m.group(2).strip()])
        elif entries:
            entries[-1][2] = (entries[-1][2] + "\n" + line).strip()
        else:
            entries.append([0.0, None, line])
    entries = [tuple(e) for e in entries if e[2]]
    entries.sort(key=lambda e: e[0])
    return entries


def split_timeline(prompt):
    """A prompt written in H3's timeline style: (scene text without the timeline, timeline entries)."""
    scene, timeline = [], []
    for raw in (prompt or "").splitlines():
        line = raw.strip()
        m = LINE_RANGE.match(line)
        if m:
            timeline.append((float(m.group(1)), float(m.group(2)), m.group(3).strip()))
        elif line.lower().rstrip(":") == "timeline":
            continue
        else:
            scene.append(raw.rstrip())
    text = "\n".join(scene)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text.strip(), sorted(timeline, key=lambda e: e[0])


def fmt_s(x):
    return ("%.1f" % x).rstrip("0").rstrip(".") + "s"


def window_timeline(entries, ws, we):
    """Timeline lines for a window [ws, we) seconds, in the window's own time (it starts at 0 s).
    Every action that falls inside the window is listed, even one that starts near its end, so H3 sees
    what is coming and sets it up inside the same shot instead of cutting to it in the next window."""
    lines = []
    for i, (s, e, text) in enumerate(entries):
        start = 0.0 if i == 0 else s
        end = e if e is not None else (entries[i + 1][0] if i + 1 < len(entries) else float("inf"))
        a, b = max(start, ws), min(end, we)
        if b - a > 0.05:
            lines.append("[{}-{}] {}".format(fmt_s(a - ws), fmt_s(b - ws), text))
    return lines


def window_prompt(scene, lines, continuous):
    parts = [scene] if scene else []
    if lines:
        parts.append("Timeline:\n" + "\n".join(lines))
    if continuous:
        parts.append("One continuous shot, no cuts.")
    return "\n\n".join(parts)


def image_frames(n_images, keyframe_indices, total_frames):
    """Frames that Image to Video's prompt images belong to: [first, last] for two, first or last for one."""
    last = total_frames - 1
    if n_images == 2:
        return [0, last]
    if n_images == 1:
        return [0] if (0 in keyframe_indices or last not in keyframe_indices) else [last]
    return [None] * n_images


class WindowsWrapper:
    def __init__(self, window_frames, overlap_frames, carry_overlap, tile_h, tile_w, tile_overlap, crop_images,
                 min_final_frames=0, tile_audio="generate_once", color_match=False, tile_carry="own_tile",
                 plate=None, vae=None, plate_scale=1.0, schedule=None, image_policy="own_window", continuous=True,
                 tile_counts=None, carry_frames=0, carry_mode="guide", start=None, start_fit="center",
                 plate_fit="stretch", allow_plate_offset=False, ref_tail="keep", av_exact=False, tile_shift="off",
                 guide_resample="latent"):
        # C2C 2026-11-26: start = (images, vae, audio, audio_vae): frames (and soundtrack) frozen at the very start of
        # the video, like the prefix carry of window 1 -> extend a previous clip, or pin an exact first frame
        self.start = start
        self.schedule = schedule          # None = V2V node; a list (maybe empty) = Long Generation node
        self.image_policy = image_policy
        self.continuous = continuous
        self.window_frames = window_frames
        # C2C 2026-12-03 (zero-offset plan): start_fit = how start_frames of another size reach the canvas (center =
        # cover + crop, the old behaviour; stretch = like Reference to Video and the plate); plate_fit = how the canvas
        # was made from the plate; allow_plate_offset = keep a plate_scale < 1 piece even off the tile's RoPE grid;
        # ref_tail = keep / pad_last for a reference video shorter than the latent; av_exact = window starts on 15 tokens
        self.start_fit = start_fit
        self.ref_tail = ref_tail
        self.av_exact = av_exact
        self.tile_shift = tile_shift  # S9: off = feathered overlap average (unchanged); spot = rotating hard seams
        if guide_resample not in RESAMPLE_PATHS:
            raise ValueError("guide_resample must be one of {}, got {!r}".format(RESAMPLE_PATHS, guide_resample))
        self.guide_resample = guide_resample  # S12: pixels = re-encode guide/ref crops through the plate's vae
        self.plate = (plate, vae, plate_scale, plate_fit, allow_plate_offset) if plate is not None and vae is not None else None
        if self.plate is not None and guide_resample == "pixels":
            self.plate = self.plate + ({},)
        self.last_report = ""
        self.tile_carry = tile_carry
        self.tile_audio = tile_audio
        self.color_match = color_match
        self.overlap_frames = overlap_frames
        self.min_final_frames = min_final_frames
        self.carry_overlap = carry_overlap
        self.tile_h, self.tile_w, self.tile_overlap = tile_h, tile_w, tile_overlap
        self.tile_counts = tile_counts    # (across, down): tile size follows from the frame size at sampling time
        self.carry_frames = carry_frames  # 0 = the whole overlap; else only the last carry_frames of it guide the window
        self.crop_images = crop_images
        # guide: the carried frames are a guide clip and the window regenerates its overlap (crossfaded);
        # prefix: the carried frames are put into the window itself as clean, frozen frames (denoise mask 0):
        # nothing is regenerated, no extra tokens, and the hand-off is exact
        self.carry_mode = carry_mode
        self.tile_sync = tile_carry == "sync"  # tiles take every sampling step together, overlaps averaged each step
        self.warned = set()

    def generation_state(self, windows, conds, latent_t):
        """Long Generation node: each window's prompt is the scene plus a timeline in the window's own time
        (H3's native prompt format), and Image to Video's first/last images only in their own window."""
        sources = [c[TEXT_SOURCE] for lst in conds.values() for c in lst if c.get(TEXT_SOURCE) is not None]
        if self.schedule and not sources:
            logging.warning("MiniMax H3 Long Generation: prompt_schedule needs the CLIP routed through this node "
                            "into Image to Video or Reference to Video; every window uses the full prompt.")
        total = frames_for_tokens(latent_t)
        cache = {}

        def compose(prompt, f0, frames):
            key = (prompt, f0, frames)
            if key not in cache:
                scene, timeline = split_timeline(prompt)
                entries = self.schedule or timeline
                if not entries:
                    cache[key] = prompt if not self.continuous else window_prompt(prompt.strip(), [], True)
                else:
                    cache[key] = window_prompt(scene, window_timeline(entries, f0 / FPS, (f0 + frames) / FPS), self.continuous)
            return cache[key]

        for k, (t0, tn) in enumerate(windows):
            f0, f1 = frames_for_tokens(t0), frames_for_tokens(t0 + tn)
            for src in sources[:1]:
                logging.info("MiniMax H3 Long Generation: window {} ({:.1f}-{:.1f} s) prompt:\n{}".format(
                    k + 1, f0 / FPS, f1 / FPS, compose(src["text"], f0, f1 - f0)))
        img_at = {}
        for lst in conds.values():
            for c in lst:
                src = c.get(TEXT_SOURCE)
                if src is not None and src.get("images") is not None:
                    kfi = {kf["resolved_frame_index"] for kf in (c.get("minimax_keyframes") or [])}
                    img_at[id(src)] = image_frames(len(src["images"]), kfi, total)
        return {"compose": compose, "image_frames": img_at, "policy": self.image_policy}

    def encode_start(self, lat_h, lat_w, first_window_t, audio_t):
        """start_frames -> (video latent of its first tokens, audio latent or None), encoded at the canvas size.
        1 to 4 frames = the LAST frame only (1 token); 5 and more = the LAST largest 17k+5 clip that fits (2+5k
        tokens), exactly like Add Guide. The frames must leave the first window something new to make.
        C2C 2026-12-03: the last frames (audit D1: the first ones were used, so a continuation jumped back up to 16
        frames); float resize with start_fit (S2/S3); the soundtrack of those same frames, padded to whole audio
        ticks before the encode (D2: core's centre crop put it up to 8.3 ms early)."""
        images, vae, audio, audio_vae = self.start
        n = images.shape[0]
        frames = 1 if n < 5 else frames_for_tokens(tokens_for_frames(n))
        n_tok = 1 if frames == 1 else tokens_for_frames(frames)
        if n_tok >= first_window_t:
            raise ValueError("Minimax H3 windows: start_frames ({} frames used) fill the whole first window ({} frames). "
                             "Use fewer start frames or a longer window.".format(frames, frames_for_tokens(first_window_t)))
        width, height = lat_w * 16, lat_h * 16
        first = n - frames
        pix = images[first:n, :, :, :3]
        if (pix.shape[2], pix.shape[1]) != (width, height):
            crop = "disabled" if self.start_fit == "stretch" else "center"
            pix = h3_plate.float_resize(pix, width, height, crop)
            if "start_resize" not in self.warned:
                self.warned.add("start_resize")
                logging.info("MiniMax H3 windows: start_frames {}x{} resized ({}) to the canvas {}x{}.".format(
                    images.shape[2], images.shape[1], "stretch" if crop == "disabled" else "centre crop", width, height))
        lat = vae.encode(pix).float().cpu()
        if tuple(lat.shape[-2:]) != (lat_h, lat_w) or lat.shape[2] != n_tok:
            raise ValueError("Minimax H3 windows: start_frames encoded to {} - expected {} tokens at {}x{} latent. "
                             "Connect the MiniMax H3 video VAE.".format(tuple(lat.shape), n_tok, lat_w, lat_h))
        a_lat = None
        if audio is not None:
            if audio_vae is None:
                raise ValueError("Minimax H3 windows: start_audio needs the audio_vae input (the MiniMax H3 audio VAE).")
            from comfy_extras.nodes_minimax_h3 import _encode_ref_audio
            vae_sr = int(getattr(audio_vae, "audio_sample_rate", 32000))
            wave = self.start_audio_wave(audio, vae_sr, first)
            a_lat = _encode_ref_audio(audio_vae, {"waveform": wave, "sample_rate": vae_sr})[0].float().cpu()
            a_lat = a_lat[..., :min(audio_ticks(frames), audio_t)]
        logging.info("MiniMax H3 windows: the last {} frame(s) of start_frames{} are frozen at the video start.".format(
            frames, " and their soundtrack" if a_lat is not None else ""))
        return lat, a_lat

    @staticmethod
    def start_audio_wave(audio, vae_sr, first_frame):
        """start_audio from start frame first_frame on, at the audio VAE's rate, zero-padded at the END to whole
        1/40 s ticks (so tick 0 is that frame exactly). The audio is taken to start with start_frames' frame 0."""
        wave, sr = audio["waveform"], int(audio["sample_rate"])
        if sr != vae_sr:
            import comfy.audio
            wave = comfy.audio.resample(wave, sr, vae_sr)
        s0 = int(round(first_frame * vae_sr / FPS))
        if s0 >= wave.shape[-1]:
            raise ValueError("Minimax H3 windows: start_audio ({:.2f} s) ends before the start frames used (from frame {} "
                             "= {:.2f} s). Connect the soundtrack of start_frames.".format(
                                 wave.shape[-1] / vae_sr, first_frame, first_frame / FPS))
        from mmx_utils.h3_geometry import pad_waveform_to_audio_hop  # noqa: WPS433 - h3_plate puts the Suite on sys.path
        return pad_waveform_to_audio_hop(wave[..., s0:], vae_sr)[0]

    @staticmethod
    def prefix_window(lat_w, lat_a, mask_w, mask_a, c_lat, c_audio, a_off, device):
        """prefix carry: put the carried frames (c_lat, first tokens of the window) and their audio (c_audio, from
        audio tick a_off of the window) into the window latent, and mark them clean (mask 0) so they are kept.
        The mask goes on `device` (the sampling device), where the sampler expects denoise masks to be."""
        lat_w, lat_a = lat_w.clone(), lat_a.clone()
        mask_w = torch.ones(lat_w.shape, dtype=lat_w.dtype, device=device) if mask_w is None else mask_w.to(device).clone()
        mask_a = torch.ones(lat_a.shape, dtype=lat_a.dtype, device=device) if mask_a is None else mask_a.to(device).clone()
        n = c_lat.shape[2]
        lat_w[:, :, :n] = c_lat.to(lat_w.dtype)
        mask_w[:, :, :n] = 0
        if c_audio is not None and c_audio.shape[-1] > 0:
            lat_a[..., a_off:a_off + c_audio.shape[-1]] = c_audio.to(lat_a.dtype)
            mask_a[..., a_off:a_off + c_audio.shape[-1]] = 0
        return comfy.utils.pack_latents([lat_w, lat_a])[0], comfy.utils.pack_latents([mask_w, mask_a])[0]

    def sample_window_sync(self, executor, guider, tile_conds, tile_shapes, boxes, weights, p_noise, p_lat, p_mask,
                           shapes, sampler, sigmas, disable_pbar, seed, spot=None):
        """Sample one window over the whole frame, with every model call split into the tiles: each tile is
        predicted with its own conditioning, and the tiles' predictions are feather-blended after every step,
        so neighbouring tiles agree on what is where (no ghosting where a moving subject crosses a seam).
        Each model call still sees one tile, so VRAM use is the same as tiling one after another."""
        state = {}
        # C2C 2026-12-03 (plan S8): each tile goes through the guider's OWN predict_noise (DualCFG, PerpNeg, APG...
        # guiders keep their maths), with guider.conds set to the tile's conds; CFGGuider gives the same numbers as
        # before (its predict_noise is exactly sampling_function(inner_model, ..., cfg)). Accumulators in float32.
        had_own_predict = "predict_noise" in getattr(guider, "__dict__", {})
        own_predict = guider.predict_noise

        def predict(x, timestep, model_options={}, seed=None):
            model = guider.inner_model
            full = model.latent_shapes
            run_conds = guider.conds
            try:
                if "conds" not in state:
                    state["conds"] = []
                    for tc, ts, (y0, y1, x0, x1) in zip(tile_conds, tile_shapes, boxes):
                        model.latent_shapes = ts
                        z = comfy.utils.pack_latents([torch.zeros(ts[0], device=x.device), torch.zeros(ts[1], device=x.device)])[0]
                        m = None
                        if p_mask is not None:
                            mv, ma = comfy.utils.unpack_latents(p_mask.to(x.device), shapes)[:2]
                            m = comfy.utils.pack_latents([mv.expand(shapes[0])[..., y0:y1, x0:x1], ma.expand(shapes[1])])[0]
                        state["conds"].append(comfy.samplers.process_conds(
                            model, z, {k: v[:] for k, v in tc.items()}, x.device, None, m, seed, latent_shapes=ts))
                    state["w"] = [w.to(x.device, torch.float32) for w in weights]
                    wsum = torch.zeros(shapes[0][-2:], device=x.device, dtype=torch.float32)
                    for w, (y0, y1, x0, x1) in zip(state["w"], boxes):
                        wsum[y0:y1, x0:x1] += w
                    state["wsum"] = wsum
                xv, xa = comfy.utils.unpack_latents(x, full)[:2]
                acc = torch.zeros(xv.shape, device=xv.device, dtype=torch.float32)
                out_a = None
                step_w, wsum = state["w"], state["wsum"]
                if spot is not None:
                    key = float(timestep.flatten()[0])
                    if state.get("t") != key:
                        state["t"] = key
                        state["k"] = state.get("k", -1) + 1
                    step_w = [w.to(x.device) for w in spot_weights(spot[0], spot[1], state["k"])]
                    wsum = 1.0
                for c, ts, w, (y0, y1, x0, x1) in zip(state["conds"], tile_shapes, step_w, boxes):
                    _c2c_interrupt_check()  # L9.525 Stop button
                    model.latent_shapes = ts
                    xt = comfy.utils.pack_latents([xv[..., y0:y1, x0:x1].contiguous(), xa])[0]
                    guider.conds = c
                    o = own_predict(xt, timestep, model_options=model_options, seed=seed)
                    ov, oa = comfy.utils.unpack_latents(o, ts)[:2]
                    acc[..., y0:y1, x0:x1] += ov.float() * w
                    if out_a is None:
                        out_a = oa  # one soundtrack: the first tile's
                return comfy.utils.pack_latents([(acc / wsum).to(xv.dtype), out_a.reshape(xa.shape)])[0]
            finally:
                model.latent_shapes = full
                guider.conds = run_conds

        # load the model for one tile's size, not the whole frame (each model call only sees one tile)
        tile_n = max(math.prod(ts[0][1:]) + math.prod(ts[1][1:]) for ts in tile_shapes)
        orig_prepare = comfy.sampler_helpers.prepare_sampling

        def prepare(model, noise_shape, *a, **kw):
            return orig_prepare(model, list(noise_shape[:-1]) + [tile_n], *a, **kw)
        guider.conds = tile_conds[0]
        guider.predict_noise = predict
        comfy.sampler_helpers.prepare_sampling = prepare
        try:
            res = executor(p_noise, p_lat, sampler, sigmas, p_mask, None, disable_pbar, seed, latent_shapes=shapes)
        finally:
            comfy.sampler_helpers.prepare_sampling = orig_prepare
            if had_own_predict:
                guider.predict_noise = own_predict
            elif "predict_noise" in getattr(guider, "__dict__", {}):
                del guider.predict_noise
        rv, ra = comfy.utils.unpack_latents(res, shapes)[:2]
        return rv.float().cpu(), ra.float().cpu()

    def preflight(self, guider, windows, ys, xs, latent_shapes, sigmas, denoise_mask, text_cache, conds=None):
        """C2C 2026-12-03 (plan S1): the geometry / noise pre-flight report, logged once per run and kept in
        self.last_report. It only reads; a failure here is logged and never stops the run."""
        try:
            from . import h3_preflight
            self.last_report = h3_preflight.build_report(self, guider, windows, ys, xs, latent_shapes, sigmas,
                                                         denoise_mask, text_cache, conds)
            logging.info("MiniMax H3 windows pre-flight:\n%s", self.last_report)
        except Exception as exc:  # noqa: BLE001 - a report must never break sampling
            self.last_report = "pre-flight report failed: {}: {}".format(type(exc).__name__, exc)
            logging.warning("MiniMax H3 windows: %s", self.last_report)

    def __call__(self, executor, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None,
                 disable_pbar=False, seed=None, latent_shapes=None):
        if latent_shapes is None or len(latent_shapes) < 2 or len(latent_shapes[0]) != 5:
            return executor(noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=latent_shapes)
        vshape, ashape = latent_shapes[0], latent_shapes[1]
        latent_t, lat_h, lat_w, audio_t = vshape[2], vshape[3], vshape[4], ashape[-1]
        windows = plan_windows(latent_t, self.window_frames, self.overlap_frames, self.min_final_frames, self.av_exact)
        if self.tile_counts is not None:
            xs = plan_tiles_count(lat_w, self.tile_counts[0], self.tile_overlap)
            ys = plan_tiles_count(lat_h, self.tile_counts[1], self.tile_overlap)
            if (len(xs), len(ys)) != tuple(self.tile_counts) and "tile_count" not in self.warned:
                self.warned.add("tile_count")
                logging.warning("MiniMax H3 windows: {} x {} tiles asked, {} x {} fit with this tile_overlap on a {} x {} frame.".format(
                    self.tile_counts[0], self.tile_counts[1], len(xs), len(ys), lat_w * 16, lat_h * 16))
            if len(ys) > 1 or len(xs) > 1:
                logging.info("MiniMax H3 windows: {} x {} tiles of about {} x {} px (overlap at least {} px) for a {} x {} frame.".format(
                    len(xs), len(ys), (xs[0][1] - xs[0][0]) * 16, (ys[0][1] - ys[0][0]) * 16, self.tile_overlap * 16,
                    lat_w * 16, lat_h * 16))
        else:
            ys = plan_tiles(lat_h, self.tile_h, self.tile_overlap)
            xs = plan_tiles(lat_w, self.tile_w, self.tile_overlap)
        start = self.encode_start(lat_h, lat_w, windows[0][1], audio_t) if self.start is not None else None
        if len(windows) == 1 and len(ys) == 1 and len(xs) == 1:
            self.preflight(executor.class_obj, windows, ys, xs, latent_shapes, sigmas, denoise_mask, None)
            if start is not None:
                lat_v, lat_a = comfy.utils.unpack_latents(latent_image, latent_shapes)[:2]
                masks = comfy.utils.unpack_latents(denoise_mask, latent_shapes)[:2] if denoise_mask is not None else None
                latent_image, denoise_mask = self.prefix_window(
                    lat_v, lat_a, masks[0].expand(vshape) if masks is not None else None,
                    masks[1].expand(ashape) if masks is not None else None, start[0], start[1], 0,
                    executor.class_obj.model_patcher.load_device)
            return executor(noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=latent_shapes)

        guider = executor.class_obj
        base_conds = {k: [c.copy() for c in v] for k, v in guider.conds.items()}
        tiles = [(yi, xi) for yi in range(len(ys)) for xi in range(len(xs))]
        split_space = len(tiles) > 1

        noise_v, noise_a = comfy.utils.unpack_latents(noise, latent_shapes)[:2]
        lat_v, lat_a = comfy.utils.unpack_latents(latent_image, latent_shapes)[:2]
        masks = comfy.utils.unpack_latents(denoise_mask, latent_shapes)[:2] if denoise_mask is not None else None
        out_v = torch.zeros(vshape, dtype=torch.float32)
        out_a = torch.zeros(ashape, dtype=torch.float32)

        gen = self.generation_state(windows, base_conds, latent_t) if self.schedule is not None else None

        # Encode everything up front, before the DiT is loaded, one model at a time: first every plate piece
        # (video VAE), then every prompt (text encoder). Interleaving them made the two big models swap for
        # every piece.
        text_cache = {}
        pieces = [(t0, tn, yi, xi) for t0, tn in windows for yi, xi in tiles]
        has_source = any(c.get(TEXT_SOURCE) is not None for lst in base_conds.values() for c in lst)
        stages = []
        if self.plate is not None and split_space:
            stages.append(("plate piece", False))
        if has_source:
            stages.append(("prompt", True))
        total_jobs = len(pieces) * len(stages)
        pbar = comfy.utils.ProgressBar(total_jobs) if total_jobs and len(pieces) > 1 else None
        done_jobs = 0
        for label, with_text in stages:
            for i, (t0, tn, yi, xi) in enumerate(pieces):
                comfy.model_management.throw_exception_if_processing_interrupted()
                if len(pieces) > 1:
                    logging.info("MiniMax H3 windows: encoding {} {}/{} (window {}/{}, tile {}/{})".format(
                        label, i + 1, len(pieces), windows.index((t0, tn)) + 1, len(windows),
                        tiles.index((yi, xi)) + 1, len(tiles)))
                piece_conds(base_conds, t0, t0 + tn, ys[yi] if split_space else None, xs[xi] if split_space else None,
                            lat_h, lat_w, self.crop_images, None, self.warned, text_cache, self.plate, gen, text=with_text,
                            ref_tail=self.ref_tail)
                done_jobs += 1
                if pbar is not None:
                    pbar.update_absolute(done_jobs, total_jobs)
        if not stages:
            for t0, tn in windows:
                _c2c_interrupt_check()  # L9.525 Stop button
                for yi, xi in tiles:
                    piece_conds(base_conds, t0, t0 + tn, ys[yi] if split_space else None, xs[xi] if split_space else None,
                                lat_h, lat_w, self.crop_images, None, self.warned, text_cache, self.plate, gen,
                                ref_tail=self.ref_tail)
        has_video = any(b.get("kind") in ("video", "video_audio")
                        for lst in base_conds.values() for c in lst for b in (c.get("minimax_refs") or []))
        if any(k[0] != "plate" for k in text_cache):
            note = ", per-piece prompts"
        elif has_video:
            note = " (CLIP not routed through the node: every window reads the full-shot prompt)"
        else:
            note = " (no reference video: every window uses the same prompt, which is expected)"
        logging.info("MiniMax H3 windows: {} window(s) x {} tile(s), {} frames{}.".format(
            len(windows), len(tiles), frames_for_tokens(latent_t), note))
        if self.plate is not None and split_space:
            logging.info("MiniMax H3 windows: {} tile plate crop(s) encoded from the full-resolution plate.".format(
                sum(1 for k, v in text_cache.items() if k[0] == "plate" and k != PLATE_INFO and v is not None)))

        self.preflight(guider, windows, ys, xs, latent_shapes, sigmas, denoise_mask, text_cache, base_conds)
        done_t = done_a = 0
        prev_tiles = {}  # (yi, xi) -> (t0, raw tile output of the previous window), for tile_carry="own_tile"
        steps = sigmas.shape[-1] - 1
        try:
            for wi, (t0, tn) in enumerate(windows):
                a0 = 0 if t0 == 0 else min(audio_ticks(frames_for_tokens(t0)), audio_t)
                a1 = audio_t if wi == len(windows) - 1 else min(audio_t, a0 + audio_ticks(frames_for_tokens(tn)))
                carry_t = carry_s = 0
                c_a0 = c_a1 = a0
                if self.carry_overlap and done_t > t0:
                    carry_t = tokens_for_frames(frames_for_tokens(done_t - t0))
                    if self.carry_frames and self.carry_mode != "prefix":
                        # only the last carry_frames of the overlap, right before the window's new frames: fewer
                        # extra tokens (less memory); the whole overlap is still crossfaded
                        short = min(carry_t, tokens_for_frames(self.carry_frames))
                        carry_s, carry_t = carry_t - short, short
                win_v = torch.zeros(vshape[:2] + (tn,) + tuple(vshape[3:]), dtype=torch.float32)
                win_a = None
                weight = torch.zeros((1, 1, 1, lat_h, lat_w))
                sync = split_space and self.tile_sync
                prefix_mode = self.carry_mode == "prefix" and carry_t > 0
                own_carry = split_space and self.tile_carry == "own_tile" and not sync
                cur_tiles = {}
                sync_conds, sync_shapes = [], []
                for ti, (yi, xi) in enumerate(tiles):
                    comfy.model_management.throw_exception_if_processing_interrupted()
                    (y0, y1), (x0, x1) = ys[yi], xs[xi]
                    vs = (slice(None), slice(None), slice(t0, t0 + tn), slice(y0, y1), slice(x0, x1))
                    carry = None
                    if carry_t:
                        if own_carry and (yi, xi) in prev_tiles:
                            # continue this tile's own chain: its unblended frames from the previous window
                            p0, prv = prev_tiles[(yi, xi)]
                            c_lat = prv[:, :, t0 - p0 + carry_s:t0 - p0 + carry_s + carry_t].clone()
                        else:
                            c_lat = out_v[:, :, t0 + carry_s:t0 + carry_s + carry_t, y0:y1, x0:x1].clone()
                        fs = frames_for_tokens(carry_s)
                        carry = {"resolved_frame_index": fs, "latent": c_lat}
                        if carry_s == 0:
                            c_a0 = a0
                            c_a1 = a0 + min(done_a - a0, audio_ticks(frames_for_tokens(carry_t)))
                        else:
                            f_abs = frames_for_tokens(t0)
                            c_a0 = audio_ticks(f_abs + fs)
                            c_a1 = min(done_a, audio_ticks(f_abs + fs + frames_for_tokens(carry_t)))
                        if c_a1 > c_a0:
                            carry["audio_latent"] = out_a[..., c_a0:c_a1].clone()
                    prefix = None
                    if prefix_mode and carry is not None:
                        prefix = (carry["latent"], carry.get("audio_latent"), c_a0 - a0)
                        carry = None
                    elif wi == 0 and start is not None:
                        prefix = (start[0][..., y0:y1, x0:x1], start[1], 0)
                    guider.conds = piece_conds(base_conds, t0, t0 + tn, ys[yi] if split_space else None,
                                               xs[xi] if split_space else None, lat_h, lat_w, self.crop_images,
                                               carry, self.warned, text_cache, self.plate, gen, ref_tail=self.ref_tail)
                    shapes = [torch.Size(vshape[:2] + (tn, y1 - y0, x1 - x0)), torch.Size(tuple(ashape[:-1]) + (a1 - a0,))]
                    if sync:
                        sync_conds.append(guider.conds)
                        sync_shapes.append(shapes)
                        continue
                    p_noise = comfy.utils.pack_latents([noise_v[vs], noise_a[..., a0:a1]])[0]
                    p_lat = comfy.utils.pack_latents([lat_v[vs], lat_a[..., a0:a1]])[0]
                    p_mask = None
                    if masks is not None:
                        p_mask = comfy.utils.pack_latents([masks[0].expand(vshape)[vs], masks[1].expand(ashape)[..., a0:a1]])[0]
                    if prefix is not None:
                        p_lat, p_mask = self.prefix_window(
                            lat_v[vs], lat_a[..., a0:a1], masks[0].expand(vshape)[vs] if masks is not None else None,
                            masks[1].expand(ashape)[..., a0:a1] if masks is not None else None, *prefix,
                            guider.model_patcher.load_device)
                    res = executor(p_noise, p_lat, sampler, sigmas, p_mask, None, disable_pbar, seed, latent_shapes=shapes)
                    rv, ra = comfy.utils.unpack_latents(res, shapes)[:2]
                    rv = rv.float().cpu()
                    w = tile_weight(ys, xs, yi, xi).view(1, 1, 1, y1 - y0, x1 - x0)
                    if self.color_match and ti > 0:
                        # match the tile to what the finished tiles already put in the shared area
                        wr = weight[:, :, :, y0:y1, x0:x1]
                        sel = (wr[0, 0, 0] > 0)
                        if bool(sel.any()):
                            acc = (win_v[:, :, :, y0:y1, x0:x1] / wr.clamp(min=1e-6))
                            dc = dc_offset([(rv[..., sel].unsqueeze(-1), acc[..., sel].unsqueeze(-1))])
                            if dc is not None:
                                rv = rv - dc.view(1, -1, 1, 1, 1)
                    if own_carry:
                        cur_tiles[(yi, xi)] = (t0, rv)
                    win_v[:, :, :, y0:y1, x0:x1] += rv * w
                    weight[:, :, :, y0:y1, x0:x1] += w
                    if win_a is None:
                        # one soundtrack: the first tile's (averaging differently generated soundtracks blurs them)
                        win_a = ra.float().cpu()
                if sync:
                    vs = (slice(None), slice(None), slice(t0, t0 + tn))
                    shapes = [torch.Size(vshape[:2] + (tn, lat_h, lat_w)), torch.Size(tuple(ashape[:-1]) + (a1 - a0,))]
                    p_mask = None
                    if masks is not None:
                        p_mask = comfy.utils.pack_latents([masks[0].expand(vshape)[vs], masks[1].expand(ashape)[..., a0:a1]])[0]
                    p_lat = comfy.utils.pack_latents([lat_v[vs], lat_a[..., a0:a1]])[0]
                    if prefix_mode and carry_t:
                        # sync: the prefix is the agreed (blended) picture; each tile model call sees its crop of it
                        c_audio = out_a[..., c_a0:c_a1] if c_a1 > c_a0 else None
                        p_lat, p_mask = self.prefix_window(
                            lat_v[vs], lat_a[..., a0:a1], masks[0].expand(vshape)[vs] if masks is not None else None,
                            masks[1].expand(ashape)[..., a0:a1] if masks is not None else None,
                            out_v[:, :, t0:t0 + carry_t].clone(), c_audio, c_a0 - a0, guider.model_patcher.load_device)
                    elif wi == 0 and start is not None:
                        p_lat, p_mask = self.prefix_window(
                            lat_v[vs], lat_a[..., a0:a1], masks[0].expand(vshape)[vs] if masks is not None else None,
                            masks[1].expand(ashape)[..., a0:a1] if masks is not None else None,
                            start[0], start[1], 0, guider.model_patcher.load_device)
                    boxes = [(ys[yi][0], ys[yi][1], xs[xi][0], xs[xi][1]) for yi, xi in tiles]
                    win_v, win_a = self.sample_window_sync(
                        executor, guider, sync_conds, sync_shapes, boxes, [tile_weight(ys, xs, yi, xi) for yi, xi in tiles],
                        comfy.utils.pack_latents([noise_v[vs], noise_a[..., a0:a1]])[0],
                        p_lat, p_mask, shapes, sampler, sigmas, disable_pbar, seed,
                        spot=(ys, xs) if self.tile_shift == "spot" else None)
                else:
                    win_v /= weight
                prev_tiles = cur_tiles
                if split_space and self.tile_audio == "keep_input":
                    win_a = lat_a[..., a0:a1].float().cpu()

                # C2C 2026-12-14 (L9.434 S11): prefix rows are frozen (mask 0), so they must leave this window exactly
                # as they went in. The core sampler's step arithmetic (only the model output is re-masked, not the
                # final x) and the crossfade over equal values each moved them by about 1 ULP (measured 2.4e-7..4.8e-7
                # on CPU, tests/run_h3tw_prefix_bitexact.py); put the carried values back.
                frozen = None
                if prefix_mode and carry_t:
                    frozen = (out_v[:, :, t0:t0 + carry_t].clone(), out_a[..., c_a0:c_a1].clone() if c_a1 > c_a0 else None)
                ov_t = max(0, done_t - t0)
                if ov_t > 0 and self.color_match:
                    dc = dc_offset([(win_v[:, :, :ov_t], out_v[:, :, t0:done_t])])
                    if dc is not None:
                        win_v = win_v - dc.view(1, -1, 1, 1, 1)
                if ov_t > 0:
                    fade = ease_in_out(ov_t).view(1, 1, -1, 1, 1)
                    out_v[:, :, t0:done_t] = out_v[:, :, t0:done_t] * (1 - fade) + win_v[:, :, :ov_t] * fade
                out_v[:, :, t0 + ov_t:t0 + tn] = win_v[:, :, ov_t:]
                ov_a = max(0, min(done_a, a1) - a0)
                if ov_a > 0:
                    fade = ease_in_out(ov_a)
                    out_a[..., a0:a0 + ov_a] = out_a[..., a0:a0 + ov_a] * (1 - fade) + win_a[..., :ov_a] * fade
                out_a[..., a0 + ov_a:a1] = win_a[..., ov_a:]
                if frozen is not None:
                    out_v[:, :, t0:t0 + carry_t] = frozen[0]
                    if frozen[1] is not None:
                        out_a[..., c_a0:c_a1] = frozen[1]
                done_t, done_a = max(done_t, t0 + tn), max(done_a, a1)
                logging.info("MiniMax H3 windows: window {}/{} done (frames {}-{}, {} frames carried in).".format(
                    wi + 1, len(windows), frames_for_tokens(t0), frames_for_tokens(t0 + tn) - 1,
                    frames_for_tokens(carry_t) if carry_t else 0))
                if callback is not None:
                    model = guider.model_patcher.model
                    model.latent_shapes = latent_shapes
                    x0 = model.process_latent_in(comfy.utils.pack_latents([out_v, out_a])[0])
                    callback(max(0, min(steps - 1, (wi + 1) * steps // max(1, len(windows)) - 1)), x0, x0, steps)
        finally:
            guider.conds = base_conds
        return comfy.utils.pack_latents([out_v, out_a])[0]


def apply(model, wrapper):
    m = model.clone()
    m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, WRAPPER_KEY)
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, WRAPPER_KEY, wrapper)
    return m


def recording_clip(clip, record_all=False):
    """A CLIP clone that records the prompt and reference items it encodes into the conditioning,
    so the windows patch can re-encode the prompt per window / tile.
    record_all (Long Generation node): also record Image to Video prompts and Reference to Video prompts without references."""
    c = clip.clone()
    pending = {}

    def tokenize(text, return_word_ids=False, **kwargs):
        tokens = clip.tokenize(text, return_word_ids=return_word_ids, **kwargs)
        items = kwargs.get("minimax_ref_items")
        if items:
            pending[id(tokens)] = (tokens, {"clip": clip, "text": text, "items": list(items)})
        elif record_all and "minimax_ref_items" in kwargs:
            pending[id(tokens)] = (tokens, {"clip": clip, "text": text, "items": []})
        elif record_all and "images" in kwargs:
            pending[id(tokens)] = (tokens, {"clip": clip, "text": text, "items": [], "images": list(kwargs.get("images") or [])})
        return tokens

    def encode_from_tokens_scheduled(tokens, *args, **kwargs):
        cond = clip.encode_from_tokens_scheduled(tokens, *args, **kwargs)
        entry = pending.pop(id(tokens), None)
        if entry is not None and entry[0] is tokens:
            cond = [[t[0], dict(t[1], **{TEXT_SOURCE: entry[1]})] for t in cond]
        return cond

    c.tokenize = tokenize
    c.encode_from_tokens_scheduled = encode_from_tokens_scheduled
    return c
