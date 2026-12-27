# Code2Collapse, 2026-12-24. GPL-3.0 as part of ComfyUI-MiniMaxSuite.
"""Frequency-Decoupled Guidance (FDG, arXiv:2506.19713) + Adaptive Projected Guidance (APG, arXiv:2410.02416)
+ Flow-Matching Shift-Aware DetailDaemon (FreqFlow / DetailDaemon) for MiniMax H3 Video & Image DiTs.

Pure torch core (CPU-testable with zero ComfyUI dependency):
- Supports 5D video latents [B, C, T, H, W], 4D image latents [B, C, H, W], and H3 nested AV latents
  (via split_video so the audio stream is strictly untouched).
- BasicGuider-safe: checks ``uncond is not None`` and ``cond_scale > 1.0`` before ever computing
  ``cond - uncond`` (avoiding ComfyUI's zero-tensor ``uncond_denoised`` trap under CFG=1).
- Even at CFG=1.0, optional ``self_hf_boost`` applies a late-step FreqFlow high-frequency latent
  residual boost to wake up fine feather barbules, fur strands, and skin pores without color shift.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import torch
import torch.nn.functional as F

from .latent_color_anchor import split_video
from .sigma_schedule import sigma_to_t


def _blur2d(x: torch.Tensor) -> torch.Tensor:
    """Separable 5-tap Gaussian low-pass filter on [N, C, H, W] float32."""
    c = x.shape[1]
    k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=x.device, dtype=x.dtype) / 16.0
    kh = k.view(1, 1, 1, 5).repeat(c, 1, 1, 1)
    kv = k.view(1, 1, 5, 1).repeat(c, 1, 1, 1)
    h, w = int(x.shape[-2]), int(x.shape[-1])
    if w >= 3:
        x = F.conv2d(F.pad(x, (2, 2, 0, 0), mode="reflect" if w >= 3 else "replicate"), kh, groups=c)
    if h >= 3:
        x = F.conv2d(F.pad(x, (0, 0, 2, 2), mode="reflect" if h >= 3 else "replicate"), kv, groups=c)
    return x


def _laplacian_split_spatial(x: torch.Tensor, levels: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """Split [B, C, (T,) H, W] into (low_freq, high_freq) such that ``low_freq + high_freq == x``."""
    is_5d = x.ndim == 5
    if is_5d:
        b, c, t, h, w = x.shape
        flat = x.float().permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    else:
        b, c, h, w = x.shape
        flat = x.float()

    cur = flat
    n_lvl = max(1, min(int(levels), 4))
    sizes: list[tuple[int, int]] = []
    for _ in range(n_lvl):
        if cur.shape[-2] < 4 or cur.shape[-1] < 4:
            break
        sizes.append((int(cur.shape[-2]), int(cur.shape[-1])))
        cur = _blur2d(cur)
        cur = F.interpolate(cur, size=(max(2, cur.shape[-2] // 2), max(2, cur.shape[-1] // 2)),
                            mode="bilinear", align_corners=False)

    low = cur
    for sz in reversed(sizes):
        low = F.interpolate(low, size=sz, mode="bilinear", align_corners=False)
        low = _blur2d(low)

    high = flat - low
    if is_5d:
        low = low.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
        high = high.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
    return low, high


def apply_apg_projection(
    diff: torch.Tensor,
    cond: torch.Tensor,
    *,
    parallel_weight: float = 0.0,
    norm_threshold: float = 0.0,
) -> torch.Tensor:
    """Adaptive Projected Guidance (arXiv:2410.02416): suppress parallel color-burn component of ``diff``."""
    d = diff.float()
    c = cond.float()
    dims = tuple(range(1, d.ndim))

    if norm_threshold > 1e-6:
        nrm = torch.linalg.vector_norm(d, dim=dims, keepdim=True).clamp_min(1e-6)
        scale = torch.clamp(float(norm_threshold) / nrm, max=1.0)
        d = d * scale

    eta = float(parallel_weight)
    if abs(eta - 1.0) > 1e-6:
        c_unit = c / torch.linalg.vector_norm(c, dim=dims, keepdim=True).clamp_min(1e-6)
        proj = (d * c_unit).sum(dim=dims, keepdim=True) * c_unit
        orth = d - proj
        d = orth + eta * proj
    return d


def apply_fdg_step(
    cond_pred: torch.Tensor,
    uncond_pred: torch.Tensor,
    *,
    guidance_scale_high: float = 5.5,
    guidance_scale_low: float = 1.8,
    levels: int = 2,
    apg_parallel_weight: float = 0.25,
    apg_norm_threshold: float = 0.0,
    x_input: torch.Tensor | None = None,
    sigma_v: float = 0.0,
) -> torch.Tensor:
    """Compute FDG + APG guided denoised prediction from (cond_pred, uncond_pred).

    Splits ``diff = cond - uncond`` into spatial low-frequency (macro iridescence, exposure, lighting)
    and high-frequency (feather barbules, fur strands, skin pores), applying separate guidance scales
    and optional APG projection on the low-frequency band to prevent saturation burn.
    When ``x_input`` and ``sigma_v > 0`` are provided, APG runs in flow-matching velocity space.
    """
    c = cond_pred.float()
    u = uncond_pred.float()
    diff = c - u
    diff_low, diff_high = _laplacian_split_spatial(diff, levels=levels)

    # Apply APG specifically on the low-frequency band (where saturation burn originates)
    if abs(float(apg_parallel_weight) - 1.0) > 1e-6 or float(apg_norm_threshold) > 1e-6:
        if x_input is not None and sigma_v > 1e-6 and x_input.shape == c.shape:
            inv_s = 1.0 / float(sigma_v)
            v_cond = (x_input.float() - c) * inv_s
            v_diff_low = -diff_low * inv_s
            v_proj = apply_apg_projection(
                v_diff_low, v_cond,
                parallel_weight=float(apg_parallel_weight),
                norm_threshold=float(apg_norm_threshold),
            )
            diff_low = -v_proj * float(sigma_v)
        else:
            diff_low = apply_apg_projection(
                diff_low, c,
                parallel_weight=float(apg_parallel_weight),
                norm_threshold=float(apg_norm_threshold),
            )

    guided = u + float(guidance_scale_low) * diff_low + float(guidance_scale_high) * diff_high
    return guided.to(dtype=cond_pred.dtype)


def apply_self_hf_boost(
    denoised: torch.Tensor,
    *,
    strength: float = 0.0,
    levels: int = 1,
    clamp_ratio: float = 0.35,
) -> torch.Tensor:
    """CFG=1-safe FreqFlow high-frequency latent residual boost (zero mean/color shift)."""
    s = float(strength)
    if s <= 1e-6:
        return denoised
    x = denoised.float()
    low, high = _laplacian_split_spatial(x, levels=max(1, int(levels)))
    # Soft-clamp high-frequency boost relative to local RMS so bright backlit rims never ring,
    # then zero-center spatially so exposure/color mean is mathematically invariant (< 1e-6).
    rms = x.std(dim=tuple(range(1, x.ndim)), keepdim=True).clamp_min(0.05)
    delta = (s * high).clamp(-float(clamp_ratio) * rms, float(clamp_ratio) * rms)
    delta = delta - delta.mean(dim=(-2, -1), keepdim=True)
    return (x + delta).to(dtype=denoised.dtype)


def _step_progress(model, sigma_v: float) -> float:
    """Compute true linear sampling progress 0.0 (start/noise) -> 1.0 (end/clean), inverting H3 shift=12."""
    ms = getattr(model, "model_sampling", None)
    if ms is None:
        return max(0.0, min(1.0, 1.0 - sigma_v))
    shift = float(getattr(ms, "shift", 1.0) or 1.0)
    if shift > 1.0 + 1e-4:
        return max(0.0, min(1.0, 1.0 - float(sigma_to_t(sigma_v, shift))))
    try:
        t_cur = float(ms.timestep(torch.tensor(sigma_v)).item())
        t_max = max(1e-5, float(ms.timestep(torch.tensor(float(ms.sigma_max))).item()))
        return max(0.0, min(1.0, 1.0 - t_cur / t_max))
    except Exception:  # noqa: BLE001
        return max(0.0, min(1.0, 1.0 - sigma_v))


def make_fdg_post_cfg_hook(
    *,
    guidance_scale_high: float = 5.5,
    guidance_scale_low: float = 1.8,
    levels: int = 2,
    apg_parallel_weight: float = 0.25,
    apg_norm_threshold: float = 0.0,
    self_hf_boost: float = 0.0,
    start_percent: float = 0.0,
    end_percent: float = 0.85,
    pack_fn: Callable[..., tuple[torch.Tensor, list]],
    unpack_fn: Callable[..., list[torch.Tensor]],
    shapes_hint: Sequence[tuple[int, ...]] | None = None,
) -> Callable[[dict], torch.Tensor]:
    """Build a ``sampler_post_cfg_function`` implementing FDG + APG (+ CFG=1-safe self_hf_boost)."""

    def hook(args: dict) -> torch.Tensor:
        denoised = args["denoised"]
        model = args.get("model")
        sigma = args.get("sigma")
        sigma_v = float(sigma.flatten()[0].item()) if isinstance(sigma, torch.Tensor) else float(sigma or 0.0)
        prog = _step_progress(model, sigma_v)
        p0, p1 = float(start_percent), float(end_percent)
        if prog < p0 or prog > p1:
            return denoised

        shapes = getattr(model, "latent_shapes", None)
        if shapes is None:
            shapes = list(shapes_hint) if shapes_hint else [tuple(denoised.shape)]

        den_vid, write_den = split_video(denoised, shapes, unpack_fn, pack_fn)
        if den_vid.ndim not in (4, 5):
            return denoised

        # Strict BasicGuider guard: ComfyUI fills uncond_denoised with zeros when cond_scale == 1.0 / uncond is None!
        has_real_uncond = (
            args.get("uncond") is not None
            and float(args.get("cond_scale", 1.0)) > 1.0 + 1e-4
            and args.get("cond_denoised") is not None
            and args.get("uncond_denoised") is not None
        )

        out_vid = den_vid
        span = max(1e-4, p1 - p0)
        u = max(0.0, min(1.0, (prog - p0) / span))
        if has_real_uncond:
            cond_vid, _ = split_video(args["cond_denoised"], shapes, unpack_fn, pack_fn)
            uncond_vid, _ = split_video(args["uncond_denoised"], shapes, unpack_fn, pack_fn)
            x_in_vid = None
            if args.get("input") is not None:
                try:
                    x_in_vid, _ = split_video(args["input"], shapes, unpack_fn, pack_fn)
                except Exception:  # noqa: BLE001
                    x_in_vid = None
            fdg_vid = apply_fdg_step(
                cond_vid, uncond_vid,
                guidance_scale_high=guidance_scale_high,
                guidance_scale_low=guidance_scale_low,
                levels=levels,
                apg_parallel_weight=apg_parallel_weight,
                apg_norm_threshold=apg_norm_threshold,
                x_input=x_in_vid,
                sigma_v=sigma_v,
            )
            # Apply FDG as a residual delta onto args["denoised"] so upstream post-CFG hooks
            # (LipSteering, LatentColorAnchor, KeystoneGuard) are preserved rather than overwritten.
            cond_scale = float(args.get("cond_scale", 1.0))
            std_cfg = uncond_vid.float() + cond_scale * (cond_vid.float() - uncond_vid.float())
            fade = 1.0 if u < 0.9 else max(0.0, (1.0 - u) / 0.1)
            out_vid = den_vid if fade <= 0.0 else (den_vid.float() + fade * (fdg_vid.float() - std_cfg)).to(den_vid.dtype)

        if float(self_hf_boost) > 1e-6:
            # Smooth raised-cosine ramp across [start_percent, end_percent] peaking in mid-late detail synthesis;
            # use levels=1 (finest 1-2 latent-px band) for feather barbules & fur micro-detail.
            bell = math.sin(math.pi * u) ** 2
            out_vid = apply_self_hf_boost(out_vid, strength=float(self_hf_boost) * bell, levels=1)

        return write_den(out_vid)

    return hook


def perturb_sigmas_detail_daemon(
    sigmas: torch.Tensor,
    *,
    detail_amount: float = 0.20,
    start_percent: float = 0.20,
    end_percent: float = 0.80,
    shift_video: float = 12.0,
    detail_focus: float = 0.25,
) -> torch.Tensor:
    """Shift-aware Flow-Matching DetailDaemon sigma schedule optimizer (FreqFlow / DetailDaemon).

    Inverts H3's flow shift via ``sigma_to_t()`` so ``start_percent..end_percent``, ``detail_focus``,
    ``detail_amount``, and monotonic step spacing operate in unshifted linear ``t``-space (never
    flattening H3's ``shift=12`` high-sigma steps), then re-applies ``shift_video``.
    """
    s = sigmas.detach().clone().float()
    n = int(s.shape[0])
    if n < 4 or (abs(float(detail_amount)) <= 1e-6 and abs(float(detail_focus)) <= 1e-6):
        return sigmas

    shift = max(1.0, float(shift_video or 1.0))
    use_shift = shift > 1.0 + 1e-4

    def _to_t(sig: torch.Tensor) -> torch.Tensor:
        if not use_shift:
            return sig
        sc = sig.clamp(0.0, 1.0)
        return sc / (shift - (shift - 1.0) * sc).clamp_min(1e-6)

    def _from_t(t_v: torch.Tensor) -> torch.Tensor:
        if not use_shift:
            return t_v
        tc = t_v.clamp(0.0, 1.0)
        return (shift * tc) / (1.0 + (shift - 1.0) * tc).clamp_min(1e-6)

    t_orig = _to_t(s)
    t_start, t_end = float(t_orig[0].item()), float(t_orig[-1].item())
    t_span = max(1e-6, t_start - t_end)
    p0 = max(0.0, min(0.95, float(start_percent)))
    p1 = max(p0 + 0.05, min(1.0, float(end_percent)))

    # Linear progress u_i in [0, 1] in unshifted t-space (0 = t_start, 1 = t_end)
    prog = ((t_start - t_orig) / t_span).clamp(0.0, 1.0)
    t = t_orig.clone()

    # 1) Optional step-density focus in the high-frequency window
    focus = max(0.0, min(0.6, float(detail_focus)))
    if focus > 1e-6:
        mid_p = 0.5 * (p0 + p1)
        half_w = max(0.1, 0.5 * (p1 - p0))
        grid = torch.linspace(0.0, 1.0, 257, device=t.device, dtype=t.dtype)
        density = 1.0 + focus * 1.5 * torch.exp(-0.5 * ((grid - mid_p) / (half_w * 0.7)) ** 2)
        cdf = torch.cumsum(density, dim=0)
        cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0]).clamp_min(1e-6)
        idx = torch.searchsorted(cdf, prog).clamp(1, len(grid) - 1)
        lo_c, hi_c = cdf[idx - 1], cdf[idx]
        frac = ((prog - lo_c) / (hi_c - lo_c).clamp_min(1e-6)).clamp(0.0, 1.0)
        prog_warped = grid[idx - 1] + frac * (grid[idx] - grid[idx - 1])
        prog_warped[0] = 0.0
        prog_warped[-1] = 1.0
        t = t_start - prog_warped * t_span
        prog = prog_warped

    # 2) DetailDaemon smooth bell perturbation inside [p0, p1] in unshifted t-space
    amt = max(-0.5, min(0.6, float(detail_amount)))
    if abs(amt) > 1e-6:
        in_win = (prog > p0) & (prog < p1)
        u_win = ((prog - p0) / max(1e-5, p1 - p0)).clamp(0.0, 1.0)
        bell = torch.where(in_win, torch.sin(math.pi * u_win) ** 2, torch.zeros_like(prog))
        t = (t + (amt * 0.18 * t_span) * bell).clamp(t_end, t_start)

    # Smallest step in unshifted t-space, so shift=12 steps are never flattened. It grows with the settings and is full
    # from the node defaults (0.20 / 0.25) up; a fixed one moved the schedule at amount 0.02 as far as at 0.20.
    min_orig_dt = float((t_orig[:-1] - t_orig[1:]).clamp_min(1e-5).min().item())
    dt_min = min(0.25 * t_span / max(1, n - 1) * min(1.0, max(abs(amt) / 0.20, focus / 0.25)), 0.5 * min_orig_dt)
    t[0] = t_start
    t[-1] = t_end
    for i in range(1, n - 1):
        hi_lim = float(t[i - 1].item()) - dt_min
        lo_lim = float(t_end) + dt_min * (n - 1 - i)
        t[i] = max(lo_lim, min(hi_lim, float(t[i].item())))

    s_out = _from_t(t)
    s_out[0] = s[0]
    s_out[-1] = s[-1]
    return s_out.to(device=sigmas.device, dtype=sigmas.dtype)
