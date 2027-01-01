"""Reference colour match — hold the edit region to <Picture 1> in Oklab (N4)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .temporal import centred_window
from .color_space import (is_scene_linear, linear_srgb_to_oklab, linear_to_srgb, oklab_to_linear_srgb,
                          srgb_to_linear)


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


_STD_CLAMP = (0.5, 2.0)
_HIST_BINS = 256


def _masked_stats(
    lab: torch.Tensor,
    mask: torch.Tensor,
    channels: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    sel = mask > 0.5
    if not sel.any():
        z = torch.zeros(len(channels), device=lab.device, dtype=lab.dtype)
        return z, torch.ones_like(z)
    vals = []
    for ch in channels:
        v = lab[..., ch][sel]
        vals.append(v)
    stacked = torch.stack(vals, dim=0)
    mean = stacked.mean(dim=1)
    std = stacked.std(dim=1, unbiased=False).clamp(min=1e-8)
    return mean, std


def _mean_std_correct(
    lab: torch.Tensor,
    ref_mean: torch.Tensor,
    ref_std: torch.Tensor,
    src_mean: torch.Tensor,
    src_std: torch.Tensor,
    channels: tuple[int, ...],
) -> torch.Tensor:
    out = lab.clone()
    for i, ch in enumerate(channels):
        ratio = (ref_std[i] / src_std[i]).clamp(_STD_CLAMP[0], _STD_CLAMP[1])
        out[..., ch] = (lab[..., ch] - src_mean[i]) * ratio + ref_mean[i]
    return out


def _cdf_lut_1d(
    ref: torch.Tensor,
    src: torch.Tensor,
    ref_mask: torch.Tensor,
    src_mask: torch.Tensor,
    bins: int,
    fixed_range: tuple[float, float] | None = None,
) -> tuple[float, float, torch.Tensor]:
    """Compute vectorized 1D histogram-match LUT (lo, hi, lut[bins]) for one Oklab channel."""
    sel_r = ref_mask > 0.5
    sel_s = src_mask > 0.5
    if not sel_r.any() or not sel_s.any():
        lo0, hi0 = fixed_range if fixed_range is not None else (0.0, 1.0)
        return lo0, hi0, torch.linspace(lo0, hi0, bins, device=src.device)
    vr = ref[sel_r].float()
    vs = src[sel_s].float()
    if fixed_range is not None:
        lo, hi = float(fixed_range[0]), float(fixed_range[1])
    else:
        lo = float(torch.minimum(vr.min(), vs.min()).item())
        hi = float(torch.maximum(vr.max(), vs.max()).item())
    if hi - lo < 1e-6:
        return lo, hi, torch.full((bins,), float(vr.mean().item()), device=src.device)
    hr = torch.histc(vr, bins=bins, min=lo, max=hi)
    hs = torch.histc(vs, bins=bins, min=lo, max=hi)
    cdf_r = torch.cumsum(hr / hr.sum().clamp_min(1e-8), dim=0)
    cdf_s = torch.cumsum(hs / hs.sum().clamp_min(1e-8), dim=0)
    # Vectorized searchsorted inversion of ref CDF (zero Python loop!)
    idx = torch.clamp(torch.searchsorted(cdf_r, cdf_s), 0, bins - 1)
    lut = lo + (idx.float() + 0.5) / float(bins) * (hi - lo)
    return lo, hi, lut


def _apply_lut_1d(src: torch.Tensor, lo: float, hi: float, lut: torch.Tensor) -> torch.Tensor:
    """Linear between the bin centres, flat beyond the ends: the nearest entry turned a gradient into 256 steps."""
    bins = int(lut.shape[0])
    pos = ((src - lo) / (hi - lo + 1e-8) * bins - 0.5).clamp(0, bins - 1)
    i0 = pos.long().clamp(0, bins - 2)          # 0: a NaN pixel stays NaN, it does not stop the run
    return torch.lerp(lut[i0], lut[i0 + 1], (pos - i0).to(lut.dtype))


def _temporal_median_stack(stack: list[torch.Tensor], i: int, window: int) -> torch.Tensor:
    lo, hi = centred_window(i, len(stack), window)
    chunk = torch.stack(stack[lo:hi], dim=0)
    return chunk.median(dim=0).values


def reference_color_match_frames(
    images: torch.Tensor,
    edit_mask: torch.Tensor,
    reference: torch.Tensor,
    reference_mask: torch.Tensor | None,
    strength: float,
    mode: str,
    match_lightness: bool,
    temporal_smooth: int,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Match edit-region chroma to a single reference frame in Oklab."""
    n, h, w, _ = images.shape
    out_dev = images.device
    out_dtype = images.dtype
    streaming = device is not None and device != out_dev
    cd = device if streaming else out_dev
    ref = reference[0] if reference.ndim == 4 else reference
    if ref.shape[0] != h or ref.shape[1] != w:
        ref_nchw = ref[..., :3].permute(2, 0, 1).unsqueeze(0).float()
        ref_nchw = F.interpolate(ref_nchw, size=(h, w), mode="bilinear", align_corners=False)
        ref = ref_nchw.squeeze(0).permute(1, 2, 0).to(reference.dtype)

    if reference_mask is None:
        ref_mask = torch.ones(h, w, device=images.device)
    elif reference_mask.ndim == 2:
        ref_mask = reference_mask.to(images.device).clamp(0, 1)
    else:
        ref_mask = reference_mask[0].to(images.device).clamp(0, 1)
    if ref_mask.shape[0] != h or ref_mask.shape[1] != w:
        ref_mask = F.interpolate(
            ref_mask.unsqueeze(0).unsqueeze(0).float(),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

    em = edit_mask.unsqueeze(0) if edit_mask.ndim == 2 else edit_mask
    if em.shape[0] == 1:
        em = em.expand(n, -1, -1)
    elif em.shape[0] < n:
        raise ValueError(f"H3 Reference Colour Match: edit_mask has {int(em.shape[0])} frames and the images {n} - give "
                         "one mask per frame, or a single mask for all.")
    em = em[:n].to(images.device).clamp(0, 1)
    if em.shape[-2] != h or em.shape[-1] != w:
        em = F.interpolate(em.unsqueeze(1).float(), size=(h, w), mode="bilinear", align_corners=False)[:, 0]

    if streaming:
        ref = ref.to(cd)
        ref_mask = ref_mask.to(cd)
    # One decision per clip: guessed per frame, one overshooting pixel made that frame jump in colour (L9.661).
    is_hdr_ref = is_scene_linear(ref)
    is_hdr = is_scene_linear(images)
    ref_lin = ref[..., :3].float() if is_hdr_ref else srgb_to_linear(ref[..., :3])
    ref_lab = linear_srgb_to_oklab(ref_lin)
    chans = (0, 1, 2) if match_lightness else (1, 2)
    ref_mean, ref_std = _masked_stats(ref_lab, ref_mask, chans)

    # Pre-scan clip-wide Oklab range for histogram mode so temporal LUT median compares identical bin centers.
    hist_ranges: dict[int, tuple[float, float]] = {}
    if mode == "histogram":
        sel_r0 = ref_mask > 0.5
        for ch in chans:
            r_vals = ref_lab[..., ch][sel_r0] if sel_r0.any() else ref_lab[..., ch].reshape(-1)
            lo_g = float(r_vals.min().item()) if r_vals.numel() else 0.0
            hi_g = float(r_vals.max().item()) if r_vals.numel() else 1.0
            for i in range(n):
                fr = images[i].to(cd) if streaming else images[i]
                em_i = em[i].to(cd) if streaming else em[i]
                sel_s0 = em_i > 0.5
                if not sel_s0.any():
                    continue
                lb = linear_srgb_to_oklab(fr[..., :3].float() if is_hdr else srgb_to_linear(fr[..., :3]))
                sv = lb[..., ch][sel_s0]
                lo_g = min(lo_g, float(sv.min().item()))
                hi_g = max(hi_g, float(sv.max().item()))
            hist_ranges[ch] = (lo_g, hi_g)

    # Temporally smooth compact per-frame statistics (6 floats/frame) or 1D LUTs (256 floats/ch),
    # NEVER full-resolution 2D spatial deltas (which ghost moving subjects and spike 4K RAM)!
    src_stats_list: list[tuple[torch.Tensor, torch.Tensor]] = []
    lut_list: list[dict[int, tuple[float, float, torch.Tensor]]] = []
    per_frame: list[dict[str, Any]] = []

    for i in range(n):
        _c2c_interrupt_check()  # L9.525 Stop button
        frame = images[i].to(cd) if streaming else images[i]
        em_i = em[i].to(cd) if streaming else em[i]
        lin = frame[..., :3].float() if is_hdr else srgb_to_linear(frame[..., :3])
        lab = linear_srgb_to_oklab(lin)
        edit_sel = em_i > 0.5
        src_mean, src_std = _masked_stats(lab, em_i, chans)
        src_stats_list.append((src_mean.detach().cpu(), src_std.detach().cpu()))
        if mode == "histogram":
            luts = {}
            for ch in chans:
                lo_c, hi_c, lut_c = _cdf_lut_1d(ref_lab[..., ch], lab[..., ch], ref_mask, em_i, _HIST_BINS,
                                                fixed_range=hist_ranges.get(ch))
                luts[ch] = (lo_c, hi_c, lut_c.detach().cpu())
            lut_list.append(luts)
            a_shift = float((_apply_lut_1d(lab[..., 1], luts[1][0], luts[1][1], luts[1][2].to(cd)) - lab[..., 1])[edit_sel].mean().item()) if (1 in chans and edit_sel.any()) else 0.0
        else:
            corr_probe = _mean_std_correct(lab, ref_mean, ref_std, src_mean, src_std, chans)
            a_shift = float((corr_probe[..., 1] - lab[..., 1])[edit_sel].mean().item()) if edit_sel.any() else 0.0
        per_frame.append(
            {
                "frame": i,
                "oklab_a_shift_applied": round(a_shift, 5),
                "red_note": f"removed a red shift of {-a_shift:+.4f} in Oklab a (applied {a_shift:+.4f})",
            }
        )

    means_all = [s[0] for s in src_stats_list]
    stds_all = [s[1] for s in src_stats_list]
    out = images.clone()
    for i in range(n):
        _c2c_interrupt_check()  # L9.525 Stop button
        src_frame = images[i].to(cd) if streaming else out[i]
        alpha = (em[i].to(cd) if streaming else em[i]).clamp(0.0, 1.0)
        lab = linear_srgb_to_oklab(src_frame[..., :3].float() if is_hdr else srgb_to_linear(src_frame[..., :3]))
        if mode == "histogram":
            lo_w, hi_w = centred_window(i, n, temporal_smooth)
            corrected = lab.clone()
            for ch in chans:
                lo_s, hi_s = hist_ranges[ch]
                lut_s = torch.stack([lut_list[k][ch][2] for k in range(lo_w, hi_w)], dim=0).median(dim=0).values.to(cd)
                corrected[..., ch] = _apply_lut_1d(lab[..., ch], lo_s, hi_s, lut_s)
        else:
            sm_mean = _temporal_median_stack(means_all, i, temporal_smooth).to(cd)
            sm_std = _temporal_median_stack(stds_all, i, temporal_smooth).to(cd)
            corrected = _mean_std_correct(lab, ref_mean, ref_std, sm_mean, sm_std, chans)
        lab_corr = lab + (corrected - lab) * float(strength)
        rgb_lin = oklab_to_linear_srgb(lab_corr)
        rgb = rgb_lin if is_hdr else linear_to_srgb(rgb_lin)
        m = alpha.unsqueeze(-1)
        blended = src_frame[..., :3].float() * (1.0 - m) + rgb.float() * m
        base_orig = images[i, ..., :3].float().to(cd) if streaming else images[i, ..., :3].float()
        blended = torch.where(m > 0, blended, base_orig)
        if out.shape[-1] > 3:
            frame_out = torch.cat([blended.to(out_dtype), src_frame[..., 3:]], dim=-1)
        else:
            frame_out = blended.to(out_dtype)
        out[i] = frame_out.to(out_dev, out_dtype) if streaming else frame_out

    summary = (
        f"frames={n} mode={mode} strength={strength:g} "
        f"match_lightness={match_lightness} temporal_smooth={temporal_smooth}"
    )
    report: dict[str, Any] = {"frames": per_frame, "summary": summary}
    return out, report
