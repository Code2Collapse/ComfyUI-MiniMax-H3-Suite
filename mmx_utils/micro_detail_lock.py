# Code2Collapse, 2026-12-24. GPL-3.0 as part of ComfyUI-MiniMaxSuite.
"""32-bit Linear Optical-Flow-Locked 3-Band Frequency Separation + HOG-Oriented Strand Boost + Backlit Rim Halo Clamp.

Designed for hero VFX creature assets (peacock feather barbules, barred coverts, iridescent neck velvet,
animal fur, wispy backlit head crests) where generic sharpeners cause backlit black halos and temporal boiling:

1. Exact 32-bit float processing (optional sRGB <-> linear-light conversion; zero 8-bit ops).
2. 3-band spatial decomposition:
   - Band 0 (Low / macro lighting & iridescent gradient): preserved untouched.
   - Band 1 (Mid / 4-12 px feather scales & covert barring): gentle contrast lift, edge-protected.
   - Band 2 (High / 1-3 px individual barbules, fur tips, crest filaments): HOG structure-tensor
     coherence-gated boost (amplifies aligned linear strands while leaving isotropic sky/bokeh noise flat).
3. Backlit Rim Halo Clamp: detects bright background edges (luma > backlit_threshold) and clamps
   negative ringing overshoot strictly on backlit rims so crest feathers against bright sky never get black halos.
4. Optical-Flow Temporal HF Lock (Nuke SmartVector-style): warps ONLY Band 2 from frame t-1 -> t using
   float32 dense optical flow with forward-backward consistency occlusion gating and applies temporal EMA,
   anchoring razor-sharp strands onto moving feathers with zero temporal shimmer/boiling.
5. Optional ``hf_donor`` fusion: grafts Band 2 micro-strands from an external sharp pass (e.g. RelayVSR X2
   or TaoMate-RefVSR) onto Band 0+1 clean lighting/motion of the main sequence.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .color_space import is_scene_linear
from .frequency import low_freq


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    y = x.float()
    neg = y < 0.0
    a = y.abs()
    lin = torch.where(a <= 0.04045, a / 12.92, torch.pow((a + 0.055) / 1.055, 2.4))
    return torch.where(neg, -lin, lin)


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    y = x.float()
    neg = y < 0.0
    a = y.abs()
    srgb = torch.where(a <= 0.0031308, a * 12.92, 1.055 * torch.pow(a.clamp_min(1e-8), 1.0 / 2.4) - 0.055)
    return torch.where(neg, -srgb, srgb)


def _luma(img_nchw: torch.Tensor) -> torch.Tensor:
    return (0.2126 * img_nchw[:, 0:1] + 0.7152 * img_nchw[:, 1:2] + 0.0722 * img_nchw[:, 2:3])


def _perceptual_luma_proxy(img_nchw: torch.Tensor, scene_linear: bool) -> torch.Tensor:
    """Fixed-scale perceptual luma proxy in [0, 1] so a single 100x HDR glint never crushes dark feathers."""
    y = _luma(img_nchw).clamp_min(0.0)
    if scene_linear:
        return torch.log1p(y * 4.0) / math.log1p(4.0 * 16.0)
    return y.clamp(0.0, 1.0)


def _structure_coherence(img_nchw: torch.Tensor, scene_linear: bool = False) -> torch.Tensor:
    """Structure-tensor orientation coherence [N, 1, H, W] in [0, 1].

    Returns ~1.0 along aligned linear structures (feather barbules, fur shafts, covert bars)
    and ~0.0 on flat sky or isotropic grain/noise.
    """
    y = _perceptual_luma_proxy(img_nchw, scene_linear)
    # 3x3 Scharr gradients
    kx = torch.tensor([[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]],
                      device=y.device, dtype=y.dtype).view(1, 1, 3, 3) / 32.0
    ky = kx.transpose(2, 3)
    yp = F.pad(y, (1, 1, 1, 1), mode="reflect")
    gx = F.conv2d(yp, kx)
    gy = F.conv2d(yp, ky)

    jxx = low_freq(gx * gx, method="Gaussian", radius=3)
    jyy = low_freq(gy * gy, method="Gaussian", radius=3)
    jxy = low_freq(gx * gy, method="Gaussian", radius=3)

    tr = jxx + jyy
    disc = ((jxx - jyy) ** 2 + 4.0 * jxy * jxy).clamp_min(0.0).sqrt()
    lam1 = 0.5 * (tr + disc)
    lam2 = 0.5 * (tr - disc).clamp_min(0.0)
    # Coherence = ((lam1 - lam2) / (lam1 + lam2 + eps))^2, gated by non-trivial gradient energy
    coh = ((lam1 - lam2) / (lam1 + lam2 + 1e-5)) ** 2
    energy_gate = (tr / (tr + 2e-4)).clamp(0.0, 1.0)
    return (coh * energy_gate).clamp(0.0, 1.0)


def _backlit_rim_mask(img_nchw: torch.Tensor, threshold: float = 0.80, scene_linear: bool = False) -> torch.Tensor:
    """Detect pixels bordering bright backlit sky/highlights [N, 1, H, W] in [0, 1].

    Saturates HDR sky (y >= 1.0) continuously to 1.0 so bright HDR skies trigger backlit rim protection
    consistently across frames without per-frame cliffs.
    """
    raw_y = _luma(img_nchw).clamp_min(0.0)
    y = linear_to_srgb(raw_y.clamp(0.0, 1.0)) if scene_linear else raw_y.clamp(0.0, 1.0)
    bright = ((y - float(threshold)) / max(0.05, 1.0 - float(threshold))).clamp(0.0, 1.0)
    # Dilate bright highlight region by 5px so adjacent dark feather rims are protected
    near_bright = F.max_pool2d(F.pad(bright, (4, 4, 4, 4), mode="replicate"), kernel_size=9, stride=1)
    # Rim = near a bright sky pixel AND itself darker than the highlight
    rim = near_bright * (1.0 - 0.5 * bright)
    return rim.clamp(0.0, 1.0)


def _compute_flow_and_occ(
    prev_hwc: np.ndarray, curr_hwc: np.ndarray, scene_linear: bool = False
) -> tuple[np.ndarray, np.ndarray] | None:
    """Dense optical flow (curr -> prev) + forward-backward occlusion mask [H, W] float32 in [0, 1]."""
    try:
        import cv2
    except Exception:  # noqa: BLE001
        return None
    # Fixed-scale perceptual log compression so one 100x glint never squashes dark feathers into 28 uint8 levels.
    y0 = np.maximum(0.0, 0.2126 * prev_hwc[..., 0] + 0.7152 * prev_hwc[..., 1] + 0.0722 * prev_hwc[..., 2])
    y1 = np.maximum(0.0, 0.2126 * curr_hwc[..., 0] + 0.7152 * curr_hwc[..., 1] + 0.0722 * curr_hwc[..., 2])
    if scene_linear:
        denom = float(np.log1p(4.0 * 16.0))
        y0 = np.log1p(y0 * 4.0) / denom
        y1 = np.log1p(y1 * 4.0) / denom
    g0 = np.clip(y0 * 255.0, 0, 255).astype(np.uint8)
    g1 = np.clip(y1 * 255.0, 0, 255).astype(np.uint8)

    # Compute on half-res if > 1080p for fast, smooth motion vectors, then upscale flow vectors in float32
    h, w = g0.shape
    scale = 1.0
    if max(h, w) > 1280:
        scale = 1280.0 / float(max(h, w))
        sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        s0 = cv2.resize(g0, (sw, sh), interpolation=cv2.INTER_AREA)
        s1 = cv2.resize(g1, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        s0, s1 = g0, g1

    try:
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        flow_bwd = dis.calc(s1, s0, None)  # curr -> prev
        flow_fwd = dis.calc(s0, s1, None)  # prev -> curr
    except Exception:  # noqa: BLE001
        flow_bwd = cv2.calcOpticalFlowFarneback(s1, s0, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        flow_fwd = cv2.calcOpticalFlowFarneback(s0, s1, None, 0.5, 3, 15, 3, 5, 1.2, 0)

    # Forward-backward consistency check -> trust mask in [0, 1]
    sh_, sw_ = flow_bwd.shape[:2]
    yy, xx = np.mgrid[0:sh_, 0:sw_].astype(np.float32)
    mx = np.clip(xx + flow_bwd[..., 0], 0, sw_ - 1)
    my = np.clip(yy + flow_bwd[..., 1], 0, sh_ - 1)
    fwd_warped = cv2.remap(flow_fwd, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    fb_err = np.hypot(flow_bwd[..., 0] + fwd_warped[..., 0], flow_bwd[..., 1] + fwd_warped[..., 1])
    trust = np.exp(-((fb_err / 1.5) ** 2)).astype(np.float32)

    if scale < 1.0:
        inv = 1.0 / scale
        flow_bwd = cv2.resize(flow_bwd, (w, h), interpolation=cv2.INTER_LINEAR) * inv
        trust = cv2.resize(trust, (w, h), interpolation=cv2.INTER_LINEAR)

    return flow_bwd.astype(np.float32), np.clip(trust, 0.0, 1.0).astype(np.float32)


def _warp_nchw(x_1chw: torch.Tensor, flow_bwd_hw2: np.ndarray, is_linear: bool | None = None) -> torch.Tensor:
    """Warp [1, C, H, W] float32 using curr->prev optical flow [H, W, 2]."""
    _, _, h, w = x_1chw.shape
    dev = x_1chw.device
    fl = torch.from_numpy(flow_bwd_hw2).to(device=dev, dtype=torch.float32)
    yy, xx = torch.meshgrid(
        torch.arange(h, device=dev, dtype=torch.float32),
        torch.arange(w, device=dev, dtype=torch.float32),
        indexing="ij",
    )
    gx = 2.0 * ((xx + fl[..., 0]) / max(1.0, float(w - 1))) - 1.0
    gy = 2.0 * ((yy + fl[..., 1]) / max(1.0, float(h - 1))) - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
    use_bilin = bool(is_linear) if is_linear is not None else (float(x_1chw.abs().max().item()) > 1.01)
    mode = "bilinear" if use_bilin else "bicubic"
    return F.grid_sample(x_1chw.float(), grid, mode=mode, padding_mode="border", align_corners=True)


def process_micro_detail_lock(
    images_bhwc: torch.Tensor,
    *,
    fine_radius: int = 2,
    mid_radius: int = 8,
    fine_boost: float = 0.45,
    mid_boost: float = 0.15,
    strand_coherence_gate: float = 0.65,
    backlit_halo_clamp: float = 0.85,
    backlit_threshold: float = 0.80,
    temporal_hf_lock: float = 0.35,
    linear_light: bool = True,
    hf_donor_bhwc: torch.Tensor | None = None,
    hf_donor_mix: float = 0.0,
    mask_bhw: torch.Tensor | None = None,
    protect_mask_bhw: torch.Tensor | None = None,
    check_interrupt=None,
    work_device: torch.device | None = None,
    input_space: str = "auto",
) -> tuple[torch.Tensor, dict]:
    """Run 32-bit float 3-band frequency separation + HOG strand boost + backlit halo clamp + flow HF lock."""
    src_host = images_bhwc[..., :3]
    if src_host.ndim == 3:
        src_host = src_host.unsqueeze(0)
    b, h, w, _ = src_host.shape
    out_dev = src_host.device
    dev = work_device if work_device is not None else out_dev
    clip_min = float(src_host.min().item()) if src_host.numel() else 0.0
    # One decision for the whole clip: a few overshoot pixels must not switch single frames to the HDR luma curve.
    scene_linear = is_scene_linear(src_host)
    is_linear_in = input_space == "linear_hdr" or (input_space == "auto" and scene_linear)
    use_srgb_conv = bool(linear_light) and not is_linear_in

    r_fine = max(1, int(fine_radius))
    r_mid = max(r_fine + 1, int(mid_radius))
    coh_gate = max(0.0, min(1.0, float(strand_coherence_gate)))
    halo_clamp = max(0.0, min(1.0, float(backlit_halo_clamp)))
    t_lock = max(0.0, min(0.85, float(temporal_hf_lock)))
    donor_mix = max(0.0, min(1.0, float(hf_donor_mix))) if hf_donor_bhwc is not None else 0.0

    if mask_bhw is not None and mask_bhw.ndim == 2:
        mask_bhw = mask_bhw.unsqueeze(0)
    if protect_mask_bhw is not None and protect_mask_bhw.ndim == 2:
        protect_mask_bhw = protect_mask_bhw.unsqueeze(0)

    out_frames: list[torch.Tensor] = []
    prev_band2: torch.Tensor | None = None
    prev_np: np.ndarray | None = None
    flow_used_frames = 0
    avg_coh = 0.0

    for i in range(b):
        if check_interrupt is not None:
            check_interrupt()
        f_srgb = src_host[i:i + 1].to(device=dev, dtype=torch.float32).permute(0, 3, 1, 2).contiguous()  # [1, 3, H, W] float32
        f_work = srgb_to_linear(f_srgb) if use_srgb_conv else f_srgb

        # 3-band decomposition: Band 0 (Low) + Band 1 (Mid) + Band 2 (High) == f_work
        lp_fine = low_freq(f_work, method="Gaussian", radius=r_fine)
        lp_mid = low_freq(lp_fine, method="Gaussian", radius=r_mid)
        band0 = lp_mid
        band1 = lp_fine - lp_mid
        band2 = f_work - lp_fine

        # Optional HF donor fusion (e.g. graft RelayVSR/RefVSR Band 2 strands onto clean Band 0+1)
        if donor_mix > 1e-6 and hf_donor_bhwc is not None:
            d_idx = min(i, int(hf_donor_bhwc.shape[0]) - 1)
            d_srgb = hf_donor_bhwc[d_idx:d_idx + 1, ..., :3].to(device=dev, dtype=torch.float32).permute(0, 3, 1, 2)
            if d_srgb.shape[-2:] != (h, w):
                d_srgb = F.interpolate(d_srgb, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
            d_work = srgb_to_linear(d_srgb) if use_srgb_conv else d_srgb
            d_band2 = d_work - low_freq(d_work, method="Gaussian", radius=r_fine)
            band2 = band2 * (1.0 - donor_mix) + d_band2 * donor_mix

        # Structure-tensor orientation coherence (boosts aligned barbules/fur, spares flat sky/grain)
        coh = _structure_coherence(f_srgb, is_linear_in)
        avg_coh += float(coh.mean().item())
        strand_weight = (1.0 - coh_gate) + coh_gate * coh

        # Apply band gains
        b1_enh = band1 * (1.0 + float(mid_boost) * (0.4 + 0.6 * strand_weight))
        b2_enh = band2 * (1.0 + float(fine_boost) * strand_weight)

        # Backlit rim halo clamp: suppress dark negative overshoot next to bright sky
        if halo_clamp > 1e-6:
            rim = _backlit_rim_mask(f_srgb, threshold=float(backlit_threshold), scene_linear=is_linear_in)
            neg_b2 = b2_enh.clamp(max=0.0)
            neg_b1 = b1_enh.clamp(max=0.0)
            b2_enh = b2_enh - (halo_clamp * rim) * (neg_b2 - band2.clamp(max=0.0))
            b1_enh = b1_enh - (halo_clamp * 0.7 * rim) * (neg_b1 - band1.clamp(max=0.0))

        # Optical-Flow Temporal HF Lock (stabilize ONLY Band 2 across frames -> zero barbule boiling!)
        curr_np = f_srgb[0].permute(1, 2, 0).detach().cpu().numpy()
        if t_lock > 1e-6 and prev_band2 is not None and prev_np is not None:
            fl = _compute_flow_and_occ(prev_np, curr_np, scene_linear)
            if fl is not None:
                flow_bwd, trust_hw = fl
                warped_b2 = _warp_nchw(prev_band2, flow_bwd, is_linear=is_linear_in)
                trust_t = torch.from_numpy(trust_hw).to(device=dev, dtype=torch.float32).view(1, 1, h, w)
                alpha = (t_lock * trust_t).clamp(0.0, 0.85)
                b2_enh = b2_enh * (1.0 - alpha) + warped_b2 * alpha
                flow_used_frames += 1

        prev_band2 = b2_enh.detach()
        prev_np = curr_np

        rebuilt_work = band0 + b1_enh + b2_enh
        rebuilt_srgb = linear_to_srgb(rebuilt_work) if use_srgb_conv else rebuilt_work

        # Optional mask & protect_mask compositing
        w_mask = None
        if mask_bhw is not None:
            mi = mask_bhw[min(i, int(mask_bhw.shape[0]) - 1)].to(device=dev, dtype=torch.float32)
            if mi.ndim == 3:
                mi = mi[..., 0]
            mi = mi.view(1, 1, mi.shape[-2], mi.shape[-1])
            if mi.shape[-2:] != (h, w):
                mi = F.interpolate(mi, size=(h, w), mode="bilinear", align_corners=False)
            w_mask = mi.clamp(0.0, 1.0)
        if protect_mask_bhw is not None:
            pi = protect_mask_bhw[min(i, int(protect_mask_bhw.shape[0]) - 1)].to(device=dev, dtype=torch.float32)
            if pi.ndim == 3:
                pi = pi[..., 0]
            pi = pi.view(1, 1, pi.shape[-2], pi.shape[-1])
            if pi.shape[-2:] != (h, w):
                pi = F.interpolate(pi, size=(h, w), mode="bilinear", align_corners=False)
            inv_p = 1.0 - pi.clamp(0.0, 1.0)
            w_mask = inv_p if w_mask is None else (w_mask * inv_p)

        final_srgb = f_srgb * (1.0 - w_mask) + rebuilt_srgb * w_mask if w_mask is not None else rebuilt_srgb
        # Preserve HDR (>1.0) and negative footroom (<0.0) without clipping.
        if not is_linear_in and clip_min >= 0.0:
            final_srgb = final_srgb.clamp(min=0.0)
        out_frames.append(final_srgb.permute(0, 2, 3, 1).to(device=out_dev, dtype=images_bhwc.dtype))

    out = torch.cat(out_frames, dim=0)
    stats = {
        "frames": b,
        "resolution": f"{w}x{h}",
        "avg_strand_coherence": round(avg_coh / max(1, b), 4),
        "flow_locked_frames": flow_used_frames,
        "linear_light": bool(linear_light),
        "donor_mix": donor_mix,
    }
    return out, stats
