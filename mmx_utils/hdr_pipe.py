# Code2Collapse, 2026-12-25. GPL-3.0 as part of ComfyUI-MiniMaxSuite.
"""Invertible 5-stage 32-bit float HDR bridge for SDR-trained H3 / Open-Regen / TaoMate-RefVSR models.

Preserves full 16-32 bit scene-linear HDR (>1.0 highlights and <0.0 wide-gamut footroom):
  1. Detect HDR input (or honour explicit ``input_space``) and split signed footroom (<0) from positive radiance.
  2. Compress luminance smoothly via clip-constant invertible rational shoulder + sRGB OETF -> SDR working [0, 1].
  3. Caller runs SDR-trained H3 VAE / Open-Regen / TaoMate-RefVSR with unclamped decode when supported.
  4. Soft-invert shoulder & apply edge-aware log2-luminance guided gain-map (``hdr_math.guided_upsample``) so
     sharp 2K/4K highlight texture scales cleanly to true scene radiance with zero bright halo bleed.
  5. Restore signed negative footroom via monotone bilinear resize (no Lanczos ringing) + optional alpha.
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from . import hdr_math as HM
from .color_space import is_scene_linear
from .interrupt_check import check as _c2c_interrupt_check


def is_hdr_tensor(x: torch.Tensor) -> bool:
    """True for scene-linear HDR. Resize overshoot on SDR frames does not count (color_space.is_scene_linear)."""
    return is_scene_linear(x)


def uses_bridge(images: torch.Tensor, input_space: str = "auto") -> bool:
    """Will these frames be coded as scene-linear HDR? (auto: measured.)"""
    mode = str(input_space or "auto")
    return mode != "srgb_0_1" and (mode != "auto" or is_hdr_tensor(images))


def _fit(anchor: float):
    """(knee, L_max, u_max, log_den) of the shoulder for a clip whose brightest light is `anchor`."""
    knee = 0.35
    m_cap = min(16384.0, max(2.0, anchor * 1.05))
    u_max = max(4.0, (m_cap - knee) / (1.0 - knee))
    return knee, m_cap, u_max, math.log1p(u_max)


def _shoulder(pos, m, knee, log_den):
    """Piecewise linear [0, knee] + log2/log1p shoulder (preserves diffuse 0.18 midtones 1:1!), as sRGB code."""
    h = 1.0 - knee
    m_c = torch.where(
        m <= knee,
        m,
        knee + h * (torch.log1p(((m - knee) / h).clamp_min(0.0)) / log_den),
    ).clamp(0.0, 1.0)
    scale = m_c / m.clamp_min(1e-7)
    rgb_lin_c = (pos * scale[..., None]).clamp(0.0, 1.0)
    return HM.linear_to_srgb(rgb_lin_c).clamp(0.0, 1.0)


def _positive(frame):
    return torch.nan_to_num(frame[..., :3].float(), nan=0.0, posinf=16384.0, neginf=-16384.0).clamp_min(0.0)


def fit_clip(images: torch.Tensor, input_space: str = "auto") -> dict:
    """The state of compress_hdr_for_sdr for a whole clip, read one frame at a time and without the source copies
    (pos_src and neg_src are None: the caller gives them per frame). Code the frames with `code_frame`."""
    total = int(images.shape[0]) * int(images.shape[1]) * int(images.shape[2])
    keep = max(1, min(64, int(total * 0.0001))) + 1 if total >= 64 else 1       # the same outlier rule as for a whole clip
    top = None
    for frame in images:
        _c2c_interrupt_check()  # L9.525 Stop button
        m = _positive(frame).amax(dim=-1).reshape(-1)
        m = torch.topk(m, min(keep, m.numel())).values
        top = m if top is None else torch.topk(torch.cat([top, m]), min(keep, top.numel() + m.numel())).values
    knee, m_cap, u_max, log_den = _fit(float(top[-1]))
    return {"pos_src": None, "neg_src": None, "L_max": float(m_cap), "knee": float(knee), "u_max": float(u_max),
            "log_den": float(log_den), "alpha": images[..., 3:] if images.shape[-1] > 3 else None,
            "input_space": str(input_space or "auto")}


def code_frame(frames: torch.Tensor, state: dict) -> torch.Tensor:
    """Frames [n, H, W, C] of the clip of `fit_clip` -> their SDR working code."""
    pos = _positive(frames)
    return _shoulder(pos, pos.amax(dim=-1), state["knee"], state["log_den"])


def compress_hdr_for_sdr(
    src_hdr: torch.Tensor,
    input_space: str = "auto",
    *,
    ref_state: dict | None = None,
) -> tuple[torch.Tensor, dict | None]:
    """Compress scene-linear HDR [B, H, W, C] into [0, 1] SDR working domain for SDR-trained models.

    Returns ``(sdr_work, state)``. When input is SDR (or ``input_space == "srgb_0_1"``) and ``ref_state`` is None,
    returns ``(src_hdr, None)`` with zero memory overhead.
    """
    mode = str(input_space or "auto")
    if mode == "srgb_0_1" or (ref_state is None and not uses_bridge(src_hdr, mode)):
        return src_hdr, None

    rgb = torch.nan_to_num(src_hdr[..., :3].float(), nan=0.0, posinf=16384.0, neginf=-16384.0)
    alpha = src_hdr[..., 3:].float() if src_hdr.shape[-1] > 3 else None
    pos = rgb.clamp_min(0.0)
    neg = rgb.clamp_max(0.0)

    # Use channel-max norm so saturated HDR primaries (e.g. pure red/blue fire >1.0) never clip at 1.0.
    m = pos.amax(dim=-1)
    if ref_state is not None:
        knee = float(ref_state.get("knee", 0.35))
        h = 1.0 - knee
        m_cap = float(ref_state.get("L_max", 2.0))
        u_max = float(ref_state.get("u_max", max(4.0, (m_cap - knee) / h)))
        log_den = float(ref_state.get("log_den", math.log1p(u_max)))
    else:
        m_flat = m.reshape(-1)
        if m_flat.numel() >= 64:
            # Ignore isolated extreme hot pixels (up to 0.01%, capped at 64 px) so a single 10000.0 glint
            # cannot squash midtones and fire, while genuine small fire patches still anchor m_cap cleanly.
            k_out = max(1, min(64, int(m_flat.numel() * 0.0001)))
            m_anchor = float(torch.topk(m_flat, k_out + 1).values[-1].item())
        else:
            m_anchor = float(m.max().item()) if m.numel() > 0 else 1.0
        knee, m_cap, u_max, log_den = _fit(m_anchor)

    sdr_work = _shoulder(pos, m, knee, log_den)

    state = {
        "pos_src": pos.detach().cpu(),
        "neg_src": neg.detach().cpu(),
        "L_max": float(m_cap),
        "knee": float(knee),
        "u_max": float(u_max),
        "log_den": float(log_den),
        "alpha": alpha.detach().cpu() if alpha is not None else None,
        "input_space": mode,
    }
    return sdr_work, state


def _limit_to_source_range(out_pos: torch.Tensor, src_pos: torch.Tensor, knee: float, radius: int) -> torch.Tensor:
    """Scale down highlights that are brighter than the source gets within `radius` source pixels.

    The shoulder inverse is exponential, so a few percent of edge overshoot from an upscaler would come back as a rim
    twice as bright as the highlight itself. Below the knee nothing changes. [1, H, W, 3]."""
    k = 2 * int(radius) + 1
    top = src_pos.amax(dim=-1)[:, None]
    top = F.max_pool2d(F.max_pool2d(top, (k, 1), 1, (int(radius), 0)), (1, k), 1, (0, int(radius)))
    if tuple(top.shape[-2:]) != tuple(out_pos.shape[1:3]):
        top = F.interpolate(top, size=out_pos.shape[1:3], mode="bilinear", align_corners=False)
    peak = out_pos.amax(dim=-1)
    gain = (top[:, 0].clamp_min(knee) / peak.clamp_min(1e-7)).clamp_max(1.0)
    return out_pos * gain[..., None]


def reexpand_hdr_from_sdr(
    regen_sdr: torch.Tensor,
    state: dict | None,
    *,
    radius: int = 8,
    guide_eps: float = 1e-3,
) -> torch.Tensor:
    """Re-expand SDR-working output back to unclamped 32-bit float scene-linear HDR."""
    if state is None:
        return regen_sdr

    pos_src_all = state["pos_src"]
    neg_src_all = state["neg_src"]
    l_max = float(state.get("L_max", 2.0))
    knee = float(state.get("knee", 0.75))
    h = 1.0 - knee
    log_den = float(state.get("log_den", math.log1p(max(4.0, (l_max - knee) / h))))
    alpha_all = state.get("alpha")

    n_out = int(regen_sdr.shape[0])
    h_hi, w_hi = int(regen_sdr.shape[1]), int(regen_sdr.shape[2])
    n_src = int(pos_src_all.shape[0])
    h_lo, w_lo = int(pos_src_all.shape[1]), int(pos_src_all.shape[2])
    dev = regen_sdr.device

    out_frames = []
    with torch.no_grad():
        for i in range(n_out):
            _c2c_interrupt_check()  # L9.525 Stop button
            si = min(i, n_src - 1)
            r_s = torch.nan_to_num(regen_sdr[i : i + 1, ..., :3].float(), nan=0.0, posinf=4.0, neginf=0.0).clamp_min(0.0)
            # Unclamped sRGB -> linear
            reg_lin_c = torch.where(r_s <= 0.04045, r_s / 12.92, torch.pow((r_s + 0.055) / 1.055, 2.4))
            mc = reg_lin_c.amax(dim=-1)
            frac = ((mc - knee) / h).clamp(0.0, 1.15)
            m_est = torch.where(mc <= knee, mc, knee + h * torch.expm1(frac * log_den))
            reg_est = reg_lin_c * (m_est / mc.clamp_min(1e-7))[..., None]
            y_est = HM.luma709(reg_est)

            src_p = torch.nan_to_num(pos_src_all[si : si + 1].to(dev, dtype=torch.float32), nan=0.0, posinf=16384.0, neginf=0.0)
            # Exclude super-peak outlier pixels (> l_max) from the guided gain map so they never bleed a
            # bright halo across neighboring midtones; restore their excess locally where SDR stayed hot.
            m_src = src_p.amax(dim=-1)
            outlier = m_src > l_max
            has_outlier = bool(outlier.any())
            if has_outlier:
                src_clean = torch.where(
                    outlier[..., None],
                    src_p * (l_max / m_src.clamp_min(1e-7))[..., None],
                    src_p,
                )
            else:
                src_clean = src_p
            y_src_lo = HM.luma709(src_clean)[:, None]  # [1, 1, h_lo, w_lo]
            y_est_hi = y_est[:, None]                  # [1, 1, h_hi, w_hi]
            if (h_hi, w_hi) != (h_lo, w_lo):
                y_est_lo = F.interpolate(y_est_hi, size=(h_lo, w_lo), mode="area")
            else:
                y_est_lo = y_est_hi
            g_lo = torch.log2((y_src_lo + 1e-3) / (y_est_lo + 1e-3)).clamp(-6.0, 14.0)
            guide = torch.log2(y_est_hi.clamp_min(1e-4))
            g_hi = HM.guided_upsample(g_lo, guide, radius=int(radius), eps=float(guide_eps)).clamp(-6.0, 14.0)
            out_pos = reg_est * torch.exp2(g_hi[:, 0])[..., None]
            out_pos = _limit_to_source_range(out_pos, src_p, knee, int(radius))
            if has_outlier:
                excess_lo = (src_p - src_clean).clamp_min(0.0)
                if (h_hi, w_hi) != (h_lo, w_lo):
                    excess_hi = F.interpolate(
                        excess_lo.permute(0, 3, 1, 2), size=(h_hi, w_hi), mode="bilinear", align_corners=False
                    ).permute(0, 2, 3, 1)
                else:
                    excess_hi = excess_lo
                gate = ((m_est - 0.7 * l_max) / max(0.25 * l_max, 1e-4)).clamp(0.0, 1.0)[..., None]
                out_pos = out_pos + excess_hi * gate
                out_pos = _limit_to_source_range(out_pos, src_p, knee, int(radius))  # the added peak may not overshoot

            neg_p = torch.nan_to_num(neg_src_all[si : si + 1].to(dev, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=-16384.0)
            if float(neg_p.min()) < 0.0:
                if (h_hi, w_hi) != (h_lo, w_lo):
                    neg_hi = F.interpolate(
                        neg_p.permute(0, 3, 1, 2), size=(h_hi, w_hi), mode="bilinear", align_corners=False
                    ).permute(0, 2, 3, 1)
                else:
                    neg_hi = neg_p
                out_pos = out_pos + neg_hi

            if alpha_all is not None:
                a_p = alpha_all[min(i, int(alpha_all.shape[0]) - 1) : min(i, int(alpha_all.shape[0]) - 1) + 1].to(
                    dev, dtype=torch.float32
                )
                if a_p.shape[1:3] != (h_hi, w_hi):
                    a_p = F.interpolate(
                        a_p.permute(0, 3, 1, 2), size=(h_hi, w_hi), mode="bilinear", align_corners=False
                    ).permute(0, 2, 3, 1)
                out_pos = torch.cat([out_pos, a_p], dim=-1)
            out_frames.append(out_pos)

    return torch.cat(out_frames, dim=0).contiguous()
