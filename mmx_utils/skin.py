"""H3 skin texture (L9.515): replace H3's frozen finest band with plate-matched fresh grain (experimental).

Measured on the L9.507 NASA plate (docs/research/h3_skin_texture_2026-12-12.md): on regenerated skin H3's
finest luma band (2-4 px) has the plate's energy but is far more static frame to frame (corr 0.35 vs 0.21), and
bands 4-32 px come out 8-13 % stronger than the plate. So, per frame, inside the paste region and at plate size:

1. split generated and plate luma into Laplacian bands (frequency.laplacian_pyramid, 5 levels),
2. drop the generated b0,
3. same actor: replace b1-b2 with plate b1-b2 warped onto the generated face (flow gen -> plate; dark features
   such as eyes, brows and the mouth opening are left alone when protect_mouth_eyes is on), b3 gained to the plate;
   new actor: gain b1-b3 so their energy matches the plate's skin region,
4. colour (optional): move the generated skin mean to the plate's, one value per shot that follows the light, the
   R-G change clamped to +-3 code values (new actor: every channel),
5. fresh grain last: what the plate's luma-dependent noise level has and the result lacks, new seed per frame,
6. mix the change by strength,
7. settle b0-b3 to the energy the strength asks for (mixing unaligned textures lost ~8 % in b0-b1).

"Off" is not handled here: the caller does not call this module at all, so Off is the old output bit for bit.
"""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as F

from .color_space import is_scene_linear, linear_luma, srgb_to_linear
from .detail_match import _NLF_BINS, _add_grain, _flat_mask, _nlf_per_bin
from .frequency import laplacian_pyramid, reconstruct_pyramid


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


SKIN_MODES = ("Off", "Same actor (keep plate skin)", "New actor (match plate grain)")
LEVELS = 5
GAIN_MIN, GAIN_MAX = 0.5, 2.0
GAIN_MIN_NEW = 0.82             # New actor: never soften the new texture further than this
RG_CLAMP = 3.0 / 255.0          # R-G change limit, code values on the 8-bit scale
NEW_CLAMP = 3.0 / 255.0         # New actor: limit of every channel, another skin must not become the plate's
MIN_REGION_PX = 256             # below this the plate skin is "not measurable"
_LUMA_W = (0.2126, 0.7152, 0.0722)

FlowFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def _luma(rgb_hwc: torch.Tensor) -> torch.Tensor:
    w = torch.tensor(_LUMA_W, device=rgb_hwc.device, dtype=torch.float32)
    return (rgb_hwc[..., :3].float() * w).sum(-1)


def _bands(y_hw: torch.Tensor) -> list[torch.Tensor]:
    return laplacian_pyramid(y_hw.unsqueeze(-1).expand(-1, -1, 3).contiguous(), levels=LEVELS)


def _band_rms(band: torch.Tensor, mask_hw: torch.Tensor) -> float:
    """RMS of channel 0 of an NCHW band over the region (mask resized to the band)."""
    h, w = band.shape[-2:]
    m = mask_hw if mask_hw.shape == (h, w) else F.interpolate(
        mask_hw[None, None].float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0]
    sel = m > 0.5
    if not bool(sel.any()):
        return 0.0
    v = band[0, 0][sel]
    return float(torch.sqrt((v * v).mean()).item())


def band_rms(y_hw: torch.Tensor, mask_hw: torch.Tensor) -> list[float]:
    """Per-band RMS of a luma image inside a region (finest first), the measure of the research table."""
    return [_band_rms(b, mask_hw) for b in _bands(y_hw)]


def warp_backward(img_hwc: torch.Tensor, flow_2hw: torch.Tensor) -> torch.Tensor:
    """out(x) = img(x + flow(x)), bilinear, border clamp. flow in pixels, [2,H,W] (dx, dy)."""
    h, w = img_hwc.shape[:2]
    yy, xx = torch.meshgrid(torch.arange(h, device=img_hwc.device, dtype=torch.float32),
                            torch.arange(w, device=img_hwc.device, dtype=torch.float32), indexing="ij")
    gx = (xx + flow_2hw[0].float()) / max(w - 1, 1) * 2 - 1
    gy = (yy + flow_2hw[1].float()) / max(h - 1, 1) * 2 - 1
    grid = torch.stack([gx, gy], dim=-1)[None]
    src = img_hwc.float().permute(2, 0, 1)[None]
    out = F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out[0].permute(1, 2, 0)


def raft_flow(gen_hwc: torch.Tensor, plate_hwc: torch.Tensor) -> torch.Tensor:
    """Flow gen -> plate ([2,H,W]); warping the plate by it lays plate texture onto the generated face."""
    from .optical_flow import compute_flow
    pair = torch.stack([gen_hwc[..., :3].float(), plate_hwc[..., :3].float()]).clamp(0, 1)
    return compute_flow(pair, size="small", direction="forward")[0].to(gen_hwc.device)


def feature_mask(y_hw: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """Eyes, brows, nostrils, mouth opening, teeth and sclera speculars (heuristic).

    Protects both clearly darker features (low-passed luma > 3 robust deviations below skin median)
    and bright high-contrast features such as white teeth / sclera (globally > 3 robust deviations
    above skin median OR locally brighter than a 15 px neighbourhood), grown by 4 px. No landmarks
    are available in Subject Uncrop, so this is a luma/contrast rule, not a face parser.
    """
    sel = region > 0.5
    if int(sel.sum()) < MIN_REGION_PX:
        return torch.zeros_like(y_hw)
    k = 7
    lp = F.avg_pool2d(F.pad(y_hw[None, None], (k // 2,) * 4, mode="reflect"), k, stride=1)[0, 0]
    vals = lp[sel]
    med = vals.median()
    mad = (vals - med).abs().median().clamp_min(1e-4) * 1.4826
    dark = (lp < med - 3.0 * mad) & sel
    k_wide = 15
    lp_wide = F.avg_pool2d(F.pad(y_hw[None, None], (k_wide // 2,) * 4, mode="reflect"), k_wide, stride=1)[0, 0]
    bright_thresh = torch.clamp_min(2.5 * mad, 0.05)
    bright = ((lp > med + 3.0 * mad) | ((y_hw - lp_wide) > bright_thresh)) & sel
    feat = (dark | bright).float()
    return F.max_pool2d(feat[None, None], 9, stride=1, padding=4)[0, 0]


def _plate_nlf(plate: torch.Tensor, region: torch.Tensor, linear: bool | None = None) -> tuple[list[float], torch.Tensor]:
    rgb = plate[..., :3].float()
    is_hdr = (float(rgb.max().item()) > 1.01 or float(rgb.min().item()) < -1e-3) if linear is None else linear
    lp = linear_luma(rgb if is_hdr else srgb_to_linear(rgb))
    sel = region > 0.5
    lo, hi = float(lp[sel].min()), float(lp[sel].max())
    edges = torch.linspace(lo, max(hi, lo + 1e-6) + 1e-6, _NLF_BINS + 1, device=plate.device)
    # The bins above use the sRGB decode for every plate, so the estimator and the grain must use it too (HDR as well).
    return _nlf_per_bin(plate.float(), region, _flat_mask(lp), edges, scene_linear=is_hdr) or [0.0] * _NLF_BINS, edges


def _fresh_grain(result: torch.Tensor, plate: torch.Tensor, region: torch.Tensor, target_b0: float,
                 seed: int, grain_mask: torch.Tensor | None = None,
                 linear: bool | None = None) -> tuple[torch.Tensor, float]:
    """Grain shaped by the plate's luma-dependent noise level, scaled so the result's b0 RMS in the region
    reaches the plate's. Guards against sparse dark-plate NLF bins (e.g. bearded plate with empty bright bins)
    concentrating 100% of grain energy into a handful of dark pixels and exploding chroma."""
    have = _band_rms(_bands(_luma(result))[0], region)
    need = math.sqrt(max(target_b0 * target_b0 - have * have, 0.0))
    if need <= 1e-6:
        return result, 0.0
    nlf, edges = _plate_nlf(plate, region, linear)
    nonzero = [x for x in nlf if x > 1e-8]
    if not nonzero:
        shape = [1.0] * len(nlf)
    else:
        top = max(nonzero)
        fill = sorted(nonzero)[len(nonzero) // 2]
        # Empty bins (e.g. bright skin bins absent in a dark-beard plate) get median non-zero NLF
        # and every bin stays >= 0.35 so `k = need / unit` can NEVER explode 10x onto dark shadow pixels!
        shape = [max(0.35, (x if x > 1e-8 else fill) / top) for x in nlf]
    plate_is_hdr = linear
    if plate_is_hdr is None:
        plate_is_hdr = float(plate[..., :3].max().item()) > 1.01 or float(plate[..., :3].min().item()) < -1e-3
    res_rgb = result[..., :3].float()
    g = _add_grain(res_rgb, torch.ones_like(region), shape, edges, 1.0, int(seed), scene_linear=plate_is_hdr)
    g = g - res_rgb
    unit = _band_rms(_bands(_luma(g))[0], region)
    if unit <= 1e-8:
        return result, 0.0
    k = min(need / unit, max(target_b0 * 4.0, 0.02) / max(unit, 1e-5))
    delta = (g * k).clamp(-0.08, 0.08)
    gm = region if grain_mask is None else grain_mask.float().clamp(0, 1)
    out = res_rgb + delta * gm[..., None]
    if not plate_is_hdr:
        out = out.clamp_min(0.0)
    return out, need


def _settle_bands(res: torch.Tensor, region: torch.Tensor, alpha: torch.Tensor, info: dict,
                  strength: float, levels: tuple[int, ...] = (0, 1, 2, 3),
                  prot: torch.Tensor | None = None, gain_min: float = GAIN_MIN) -> torch.Tensor:
    """Step 7: mixing by strength blends two textures that do not line up, so the energies add in quadrature and
    bands 0-1 ended ~8 % below the plate at strength 0.8 (measured on the 32 NASA frames, 2026-12-14). Gain b0-b3
    of the mixed result (b0 only when grain is on) to the energy the strength asks for
    (H3 -> plate, linear in RMS), only where pasted. ``gain_min``: the lower limit step 3 used; above GAIN_MIN it also
    limits the energy asked for in b1-b3, or the passes together would take away what step 3 had kept."""
    if strength <= 0:
        return res
    w = alpha.float().clamp(0, 1)[..., None]
    for _ in range(3):                    # bands leak into each other on re-split: a few passes converge
        bands = _bands(_luma(res))
        corr = []
        new = [b.clone() for b in bands]
        for lvl in levels:
            aim = info["bands_plate"][lvl]
            if gain_min > GAIN_MIN and lvl > 0:
                aim = max(aim, gain_min * info["bands_before"][lvl])
            want = info["bands_before"][lvl] * (1 - strength) + aim * strength
            have = _band_rms(bands[lvl], region)
            k = 1.0 if have < 1e-6 else min(max(want / have, gain_min if lvl > 0 else GAIN_MIN), GAIN_MAX)
            corr.append(round(k, 4))
            scaled = new[lvl] * k
            if prot is not None and k < 1.0:
                pm = F.interpolate(prot[None, None], size=new[lvl].shape[-2:], mode="bilinear", align_corners=False)
                new[lvl] = scaled * (1.0 - pm) + new[lvl] * pm
            else:
                new[lvl] = scaled
        info.setdefault("settle_gains", []).append(corr)
        dy = reconstruct_pyramid(new)[0, 0] - reconstruct_pyramid(bands)[0, 0]
        res = res + dy[..., None] * w
    return res


def _colour_gap(gen: torch.Tensor, plate: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor | None:
    """[5] on the CPU: how far the plate's mean colour lies from the generated one in the region, and the usual
    brightness (median) of the generated and of the plate's region. None = too small."""
    sel = alpha > 0.5
    if int(sel.sum()) < MIN_REGION_PX:
        return None
    g, p = gen[..., :3][sel].float(), plate[..., :3][sel].float()
    return torch.cat([p.mean(0) - g.mean(0), torch.stack([_luma(g).median(), _luma(p).median()])]).cpu()


def _limit_shift(d: torch.Tensor, same: bool) -> torch.Tensor:
    d = d.clone()
    rg = float(d[0] - d[1])
    if abs(rg) > RG_CLAMP:
        excess = (rg - math.copysign(RG_CLAMP, rg)) / 2.0
        d[0] -= excess
        d[1] += excess
    return d if same else d.clamp(-NEW_CLAMP, NEW_CLAMP)


def skin_frame(gen: torch.Tensor, plate: torch.Tensor, alpha: torch.Tensor, mode: str, *, strength: float = 0.8,
               colour: bool = True, protect_mouth_eyes: bool = True, grain: bool = True, seed: int = 0,
               flow_fn: FlowFn | None = None, settle: bool = True, hdr: bool | None = None,
               shift: torch.Tensor | None = None, linear: bool | None = None) -> tuple[torch.Tensor, dict]:
    """One frame: gen / plate [H,W,C] float 0-1 at the same size, alpha [H,W] = the paste weight. Returns the new
    gen (outside alpha > 0 unchanged) and a measured info dict. hdr: scene-linear clip (None = decide from this frame).
    shift: the colour gap of the whole shot (see _colour_gap); None = this frame's own.
    linear: the user said what the clip holds (light / display code); None = the grain looks at this frame."""
    if mode not in SKIN_MODES[1:]:
        raise ValueError(f"skin must be one of {SKIN_MODES}, got {mode!r}")
    region = (alpha > 0.5).float()
    info: dict = {"region_px": int(region.sum())}
    if info["region_px"] < MIN_REGION_PX:
        info["skipped"] = "not measurable (skin area too small)"
        return gen, info
    g = gen[..., :3].float()
    p = plate[..., :3].float()
    if float(strength) == 0.0:          # L9.564: mixing by 0 returned g; skip the flow / pyramids / grain
        info["skipped"] = "strength 0 (output unchanged)"
        return _finish(g, gen, p, hdr), info
    same = mode == SKIN_MODES[1]
    yg, yp = _luma(g), _luma(p)
    bg, bp = _bands(yg), _bands(yp)
    info["bands_before"] = [_band_rms(b, region) for b in bg]
    info["bands_plate"] = [_band_rms(b, region) for b in bp]

    new = [b.clone() for b in bg]
    prot = feature_mask(yg, region) if protect_mouth_eyes else torch.zeros_like(region)
    if grain:
        # Preserve finest detail (b0) on protected mouth/teeth/eyes so lips & fangs never get smudged!
        pm0 = prot[None, None]
        new[0] = bg[0] * pm0
        gains = [0.0, 1.0, 1.0, 1.0, 1.0]
    else:
        gains = [1.0, 1.0, 1.0, 1.0, 1.0]
    if same:
        flow = (flow_fn or raft_flow)(g, p)
        pw = warp_backward(p, flow)
        bw = _bands(_luma(pw))
        keep = region * (1.0 - prot)
        for lvl in (1, 2):
            h, w = new[lvl].shape[-2:]
            m = F.interpolate(keep[None, None], size=(h, w), mode="bilinear", align_corners=False)
            new[lvl] = bw[lvl] * m + new[lvl] * (1 - m)
        gain_levels = (3,)
        info["flow_max_px"] = round(float(flow.abs().max()), 2)
    else:
        gain_levels = (1, 2, 3)
    # In New actor mode, never crush crisp replacement texture (e.g. simian pores/fangs) below 0.82x
    # to match a dark smooth beard plate, and always shield protected mouth/eye features from softening!
    g_min = GAIN_MIN_NEW if (not same) else GAIN_MIN
    for lvl in gain_levels:                                       # 3: band energy to the plate's skin
        pr, gr = info["bands_plate"][lvl], _band_rms(new[lvl], region)
        gains[lvl] = 1.0 if gr < 1e-6 else min(max(pr / gr, g_min), GAIN_MAX)
        scaled_lvl = new[lvl] * gains[lvl]
        if protect_mouth_eyes and gains[lvl] < 1.0:
            h, w = new[lvl].shape[-2:]
            pm = F.interpolate(prot[None, None], size=(h, w), mode="bilinear", align_corners=False)
            new[lvl] = scaled_lvl * (1.0 - pm) + new[lvl] * pm
        else:
            new[lvl] = scaled_lvl
    info["gains"] = [round(x, 4) for x in gains]
    dy = reconstruct_pyramid(new)[0, 0] - reconstruct_pyramid(bg)[0, 0]
    out = g + dy[..., None]

    moved = [0.0, 0.0, 0.0]
    if colour:                                                    # 4: skin mean to the plate, R-G change clamped
        sel = region > 0.5
        d = p[sel].mean(0) - out[sel].mean(0) if shift is None else shift.to(out)
        d = _limit_shift(d, same)
        out = out + d
        moved = [round(float(x) * 255, 2) for x in d]
    info["colour_shift_8bit"] = moved

    if grain:                                                     # 5: fresh grain up to the plate's b0
        out, added = _fresh_grain(out, p, region, info["bands_plate"][0], int(seed),
                                  grain_mask=torch.ones_like(region), linear=linear)
        info["grain_added_b0_rms"] = round(added, 5)

    a = alpha.float().clamp(0, 1)[..., None] * float(strength)    # 6: mix, only where pasted
    res = g + (out - g) * a
    if settle:
        res = _settle_bands(
            res, region, alpha, info, float(strength),
            (0, 1, 2, 3) if grain else (1, 2, 3),
            prot=prot if protect_mouth_eyes else None, gain_min=g_min,
        )
    info["bands_after"] = [_band_rms(b, region) for b in _bands(_luma(res))]
    return _finish(res, gen, p, hdr), info


def _finish(res: torch.Tensor, gen: torch.Tensor, p: torch.Tensor, hdr: bool | None = None) -> torch.Tensor:
    """Clamp to 0..1 widened to the plate's own range, so its highlights and footroom stay (L9.564). The generated crop's
    range counts only on scene-linear HDR: on SDR footage it comes from the float Lanczos resize, whose ringing overshoots
    0..1 (review: up to 1.10)."""
    if hdr is None:
        hdr = is_scene_linear(p, gen)
    lo, hi = min(0.0, float(p.min())), max(1.0, float(p.max()))
    if hdr:
        lo, hi = min(lo, float(gen.min())), max(hi, float(gen.max()))
    res = res.clamp(lo, hi)
    if gen.shape[-1] > 3:
        res = torch.cat([res, gen[..., 3:].float().clamp(0, 1)], dim=-1)
    return res.to(gen.dtype)


def b0_frame_corr(frames_y: list[torch.Tensor], region: torch.Tensor) -> float:
    """Mean frame-to-frame correlation of b0 inside the region (low = fresh grain, high = frozen texture)."""
    vals = []
    prev = None
    sel = region > 0.5
    for y in frames_y:
        _c2c_interrupt_check()  # L9.525 Stop button
        b0 = _bands(y)[0][0, 0][sel]
        b0 = b0 - b0.mean()
        if prev is not None:
            den = float(torch.sqrt((b0 * b0).sum() * (prev * prev).sum()))
            vals.append(float((b0 * prev).sum()) / den if den > 0 else 0.0)
        prev = b0
    return sum(vals) / len(vals) if vals else 0.0


def _shot_gaps(gaps: list[torch.Tensor | None], plate: torch.Tensor, hdr: bool) -> list[torch.Tensor | None]:
    """One colour gap per shot, the median over its frames: measured per frame it followed the actor's mouth and eyes.
    It is scaled with the light of each frame, so a fade or a flicker does not leave a colour error that comes and goes.
    Only a change that both clips show counts as light; a mouth that opens in one of them does not."""
    from .seam_lock import scene_cuts, shot_numbers
    n = len(gaps)
    shot = shot_numbers(scene_cuts(plate[:n], hdr), n)
    value = {}
    for s in set(shot.tolist()):
        at = [i for i, k in enumerate(shot) if k == s and gaps[i] is not None]
        if not at:
            continue
        have = torch.stack([gaps[i] for i in at])
        level = have[:, 3:].clamp_min(1e-4)
        level = level / level.quantile(0.5, dim=0)
        up, down = level.amin(1).clamp_min(1.0), level.amax(1).clamp_max(1.0)      # the smaller change of the two
        light = up * down
        gap = (have[:, :3] / light[:, None]).quantile(0.5, dim=0)
        value.update({i: gap * k for i, k in zip(at, light)})
    return [value.get(i) for i in range(n)]


def skin_frames(out: torch.Tensor, plate: torch.Tensor, boxes: list[dict], alphas: list[torch.Tensor], mode: str,
                *, strength: float, colour: bool, protect_mouth_eyes: bool, fresh_grain: bool, grain_seed: int,
                flow_fn: FlowFn | None = None,
                scene_linear: bool | None = None) -> tuple[torch.Tensor, list[dict]]:
    """Every frame, inside its box, at plate size. fresh_grain off = the same seed every frame. ``scene_linear``:
    True / False = the clips hold light / display code, None = look at them."""
    res = out.clone()
    infos = []
    ih, iw = int(out.shape[1]), int(out.shape[2])
    hdr = is_scene_linear(plate, out) if scene_linear is None else bool(scene_linear)          # once per clip, from full frames: per crop, highlights popped on and off

    def visible(b):
        x, y, w, h = (int(round(b[k])) for k in ("x", "y", "width", "height"))
        return x, y, max(0, x), max(0, y), min(iw, x + w), min(ih, y + h)

    shifts: list[torch.Tensor | None] = [None] * len(boxes)
    if colour and float(strength) != 0.0 and mode in SKIN_MODES[1:]:
        for i, b in enumerate(boxes):
            _c2c_interrupt_check()
            x, y, x0, y0, x1, y1 = visible(b)
            if x1 > x0 and y1 > y0:
                shifts[i] = _colour_gap(out[i, y0:y1, x0:x1], plate[i, y0:y1, x0:x1].to(out.device),
                                        alphas[i][y0 - y:y1 - y, x0 - x:x1 - x])
        shifts = _shot_gaps(shifts, plate, hdr)
    for i, b in enumerate(boxes):
        _c2c_interrupt_check()  # L9.525 Stop button
        x, y, x0, y0, x1, y1 = visible(b)
        if x1 <= x0 or y1 <= y0:
            infos.append({"frame": i, "skipped": "out_of_bounds"})
            continue
        sx0, sy0, sx1, sy1 = x0 - x, y0 - y, x1 - x, y1 - y
        seed = int(grain_seed) + (i if fresh_grain else 0)
        pl = plate[i, y0:y1, x0:x1].to(out.device)          # L9.564: only this frame's box goes to the device
        a_sub = alphas[i][sy0:sy1, sx0:sx1]
        new, info = skin_frame(out[i, y0:y1, x0:x1], pl, a_sub, mode,
                               strength=strength, colour=colour, protect_mouth_eyes=protect_mouth_eyes, grain=True,
                               seed=seed, flow_fn=flow_fn, hdr=hdr, shift=shifts[i], linear=scene_linear)
        res[i, y0:y1, x0:x1] = new
        info["frame"] = i
        infos.append(info)
    return res, infos


def skin_report(infos: list[dict], mode: str) -> str:
    done = [d for d in infos if "skipped" not in d]
    if not done and any(d.get("skipped", "").startswith("strength 0") for d in infos):
        return f"Skin ({mode}, experimental): strength 0 - output unchanged, nothing computed."
    if not done:
        return f"Skin ({mode}, experimental): not measurable - the skin area was too small in every frame."

    def avg(key):
        return [sum(d[key][k] for d in done) / len(done) for k in range(len(done[0][key]))]

    f = lambda v: " ".join(f"{x:.4f}" for x in v[:4])  # noqa: E731
    sh = avg("colour_shift_8bit")
    lines = [f"Skin ({mode}, experimental): {len(done)}/{len(infos)} frames.",
             f"  band RMS b0-b3  plate {f(avg('bands_plate'))} | H3 {f(avg('bands_before'))} | "
             f"after {f(avg('bands_after'))}",
             f"  gains b1-b3 {' '.join(f'{x:.2f}' for x in avg('gains')[1:4])}; colour shift RGB "
             f"{sh[0]:+.1f} {sh[1]:+.1f} {sh[2]:+.1f} (8-bit, one value per shot that follows its light, "
             + ("R-G change" if mode == SKIN_MODES[1] else "every channel") + " limited to +-3)"]
    if len(done) < len(infos):
        lines.append(f"  {len(infos) - len(done)} frames skipped: skin area too small to measure.")
    return "\n".join(lines)
