# Code2Collapse, 2026-12-23. GPL-3.0 as part of ComfyUI-MiniMaxSuite.
"""Video-driven (audio-free) lip-sync inference steering for MiniMax H3.

Combines three training-free 2025-2026 DiT flow-matching mechanisms inside one
``sampler_post_cfg_function`` hook (reusing ``latent_color_anchor.split_video``
so H3's nested AV latents stay untouched on the audio stream):

1. OmniSync DS-CFG (NeurIPS 2025): spatially localized CFG boost strictly inside
   ``expression_mask`` (mouth latent tokens), modulated per frame by the driving
   video's lip velocity / aperture curve (zero audio required).
2. FlowDirector / TWiG Low-Frequency Temporal Delta Coupling (CVPR 2025 / 2026):
   aligns low-frequency temporal latent deltas inside the mouth mask to the
   driving video's latent delta while leaving high-frequency creature/actor
   skin texture untouched.
3. Closed-Lip Lock + Live Mid-Sampling Lip QC: damps spurious open-mouth
   excursions on frames where ``lip_motion_json.closed[t]`` is True, and at
   ~35-45% of sampling measures live Pearson correlation ``r`` between x0_hat's
   mouth activity and the driving aperture curve, auto-boosting steering for the
   remaining steps if ``r < 0.70``.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F

from .latent_color_anchor import split_video

_LOG = logging.getLogger(__name__)
LIP_QC_EVENT = "minimax_h3_lip_qc"


def _send_lip_qc(node_id: str, payload: dict) -> None:
    if not node_id:
        return
    try:
        import server
        server.PromptServer.instance.send_sync(LIP_QC_EVENT, {"node_id": node_id, **payload})
    except Exception:  # noqa: BLE001
        pass


def parse_lip_signals(
    lip_motion_json: str | None,
    latent_t: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Parse ``lip_motion_json`` -> ``(aperture_t, velocity_t, closed_t)`` at ``latent_t`` resolution.

    - ``aperture_t`` & ``velocity_t`` use max-pooling over each latent token's pixel frames so rapid
      speech plosives are never blurred away by H3's 3.4x temporal compression.
    - ``closed_t`` is True only when ALL pixel frames inside that latent token are closed-lip.
    Returns ``(None, None, None)`` when empty or invalid.
    """
    lt = int(latent_t)
    if not lip_motion_json or not str(lip_motion_json).strip() or lt <= 0:
        return None, None, None
    try:
        data = json.loads(str(lip_motion_json))
    except Exception:  # noqa: BLE001
        return None, None, None
    if not isinstance(data, dict):
        return None, None, None

    ap = data.get("aperture") or []
    vel = data.get("velocity") or []
    cl = data.get("closed") or []
    n = max(len(ap), len(vel), len(cl))
    if n <= 0:
        return None, None, None

    ap_arr = torch.tensor([float(ap[i]) if i < len(ap) else 0.0 for i in range(n)], dtype=torch.float32).clamp(0.0, 1.0)
    vel_arr = torch.tensor([float(vel[i]) if i < len(vel) else 0.0 for i in range(n)], dtype=torch.float32).clamp(0.0, 1.0)
    cl_arr = torch.tensor([bool(cl[i]) if i < len(cl) else False for i in range(n)], dtype=torch.bool)

    ap_t = torch.zeros(lt, dtype=torch.float32)
    vel_t = torch.zeros(lt, dtype=torch.float32)
    cl_t = torch.zeros(lt, dtype=torch.bool)
    # Use H3's exact (1, 4, 4, 4, 4) pixel-frame grouping whenever h3_pixel_frame_groups(n) matches lt
    # (works for non-17k+5 lengths too, avoiding 3-4 frame lip shift!).
    from .h3_grid import h3_pixel_frame_groups
    h3_groups = h3_pixel_frame_groups(n)
    if len(h3_groups) == lt:
        groups = h3_groups
    else:
        groups = [
            (min(int(round(k * n / lt)), n - 1), max(min(int(round(k * n / lt)), n - 1) + 1, min(int(round((k + 1) * n / lt)), n)))
            for k in range(lt)
        ]
    for k, (s0, s1) in enumerate(groups[:lt]):
        s0 = max(0, min(int(s0), n - 1))
        s1 = max(s0 + 1, min(int(s1), n))
        ap_t[k] = ap_arr[s0:s1].max()
        vel_t[k] = vel_arr[s0:s1].max()
        cl_t[k] = bool(cl_arr[s0:s1].all().item())
    return ap_t, vel_t, cl_t


def fit_expression_mask(
    mask: torch.Tensor | None,
    target_shape: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """Resize any 2D/3D/4D/5D mask cleanly to ``[1, 1, T, H, W]`` matching the video latent."""
    if mask is None:
        return None
    _, _, lt, lh, lw = (int(x) for x in target_shape)
    m = mask.detach().to(device=device, dtype=torch.float32)
    if m.ndim == 2:
        m = m[None, None, None]
    elif m.ndim == 3:
        m = m[None, None]
    elif m.ndim == 4:
        if m.shape[1] == 1:
            m = m[:, 0][None, None]
        elif m.shape[-1] == 1:
            m = m[..., 0][None, None]
        elif m.shape[0] == 1:
            m = m[:, None]
        else:
            m = m[:1].unsqueeze(1)
    elif m.ndim == 5:
        m = m[:1, :1]
    else:
        return None
    t_in = int(m.shape[2])
    if t_in != lt:
        from .h3_grid import h3_pixel_frame_groups
        h3_g = h3_pixel_frame_groups(t_in)
        if len(h3_g) == lt:
            m = torch.stack([m[:, :, a:b].amax(dim=2) for a, b in h3_g], dim=2)
    if tuple(m.shape[2:]) != (lt, lh, lw):
        m = F.interpolate(m, size=(lt, lh, lw), mode="trilinear", align_corners=False)
    return m.clamp(0.0, 1.0).to(dtype=dtype)


def apply_omnisync_dscfg(
    video_den: torch.Tensor,
    cond_vid: torch.Tensor | None,
    uncond_vid: torch.Tensor | None,
    expr_mask: torch.Tensor,
    mouth_cfg_boost: float,
    velocity_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """OmniSync Dynamic Spatiotemporal CFG (NeurIPS 2025) strictly on mouth latent tokens."""
    boost = float(mouth_cfg_boost)
    if boost <= 1e-6 or cond_vid is None or uncond_vid is None:
        return video_den
    delta = (cond_vid.float() - uncond_vid.float())
    m = expr_mask.to(device=video_den.device, dtype=torch.float32)
    if velocity_t is not None and velocity_t.shape[0] == video_den.shape[2]:
        dyn = (0.45 + 0.55 * velocity_t.to(device=video_den.device, dtype=torch.float32)).view(1, 1, -1, 1, 1)
    else:
        dyn = 1.0
    out = video_den.float() + (boost * dyn) * m * delta
    return out.to(dtype=video_den.dtype)


def _spatial_lowpass(x5d: torch.Tensor) -> torch.Tensor:
    """3x3 spatial box filter per frame to isolate low-frequency lip opening geometry from high-freq texture."""
    b, c, t, h, w = x5d.shape
    flat = x5d.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    if h >= 3 and w >= 3:
        low = F.avg_pool2d(F.pad(flat, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
    else:
        low = flat
    return low.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)


def apply_flow_delta_steering(
    video_den: torch.Tensor,
    drv_video: torch.Tensor | None,
    expr_mask: torch.Tensor,
    lip_flow_steer: float,
) -> torch.Tensor:
    """FlowDirector / TWiG low-frequency temporal delta coupling inside the mouth mask.

    Matches frame-to-frame mouth motion dynamics (opening/closing rhythm) from the driving plate
    while keeping the generated character's own high-frequency texture and mean appearance intact.
    """
    steer = float(lip_flow_steer)
    if steer <= 1e-6 or drv_video is None or video_den.shape[2] < 2:
        return video_den

    gen = video_den.float()
    drv = drv_video.to(device=gen.device, dtype=torch.float32)
    if drv.shape[0] == 1 and gen.shape[0] > 1:
        drv = drv.expand(gen.shape[0], -1, -1, -1, -1)
    if drv.shape[2:] != gen.shape[2:]:
        drv = F.interpolate(drv, size=gen.shape[2:], mode="trilinear", align_corners=False)
    if drv.shape[1] != gen.shape[1]:
        return video_den

    m = expr_mask.to(device=gen.device, dtype=torch.float32)
    gen_low = _spatial_lowpass(gen)
    drv_low = _spatial_lowpass(drv)

    # Zero-mean temporal trajectories inside mouth mask -> preserves creature/actor mean colour & lighting
    gen_mean = gen_low.mean(dim=2, keepdim=True)
    drv_mean = drv_low.mean(dim=2, keepdim=True)
    gen_dyn = gen_low - gen_mean
    drv_dyn = drv_low - drv_mean

    # Scale driving temporal amplitude gently to match generated latent channel scale (no over-injection)
    w_sum = m.sum(dim=(2, 3, 4), keepdim=True).clamp_min(1e-5)
    gen_rms = ((gen_dyn * gen_dyn * m).sum(dim=(2, 3, 4), keepdim=True) / w_sum).sqrt().clamp_min(0.05)
    drv_rms = ((drv_dyn * drv_dyn * m).sum(dim=(2, 3, 4), keepdim=True) / w_sum).sqrt().clamp_min(0.05)
    scale = (gen_rms / drv_rms).clamp(0.35, 1.8)
    target_dyn = drv_dyn * scale

    alpha = min(0.18, max(0.0, steer * 0.15))
    corrected = gen + alpha * m * (target_dyn - gen_dyn)
    return corrected.to(dtype=video_den.dtype)


def apply_closed_lip_lock(
    video_den: torch.Tensor,
    expr_mask: torch.Tensor,
    closed_t: torch.Tensor | None,
    closed_lip_lock: float,
) -> torch.Tensor:
    """Pose-safe damping of spurious open-mouth/teeth excursions on strictly closed-lip latent frames.

    Never copies spatial latents across timestamps (which stamps an earlier pose/snarl onto later frames
    whenever the head moves). Instead, on each frame marked closed, damps excess mouth-interior high-frequency
    contrast (teeth/cavity edges) toward that SAME frame's own spatially-smoothed lip contour.
    """
    lock = float(closed_lip_lock)
    if lock <= 1e-6 or closed_t is None or video_den.shape[2] < 2:
        return video_den
    cl = closed_t.to(device=video_den.device, dtype=torch.bool)
    if cl.shape[0] != video_den.shape[2] or not bool(cl.any().item()):
        return video_den

    gen = video_den.float()
    m = expr_mask.to(device=gen.device, dtype=torch.float32)
    gen_low = _spatial_lowpass(gen)
    cl_mask = cl.view(1, 1, -1, 1, 1).to(dtype=torch.float32)
    # Only damp frames whose own mouth HF energy exceeds the quietest valid closed frame (ignore empty-mask frames).
    m_sum_cl = m[:, :, cl].sum(dim=(0, 1, 3, 4))
    closed_hf_energy = (((gen - gen_low) ** 2) * m)[:, :, cl].sum(dim=(0, 1, 3, 4)) / m_sum_cl.clamp_min(1e-5)
    valid_cl = m_sum_cl > 1e-4
    n_cl = int(valid_cl.sum().item())
    if n_cl >= 2:
        baseline = float(closed_hf_energy[valid_cl].min().item())
        excess = ((closed_hf_energy - baseline * 1.10) / max(baseline, 1e-3)).clamp(0.0, 1.0)
        excess = torch.where(valid_cl, excess, torch.zeros_like(excess))
        per_frame = torch.zeros(gen.shape[2], device=gen.device, dtype=torch.float32)
        per_frame[cl] = excess
        weight = per_frame.view(1, 1, -1, 1, 1)
    elif n_cl == 1:
        # Single valid closed frame: only damp if its mouth HF energy exceeds the surrounding valid frames' median.
        m_sum_all = m.sum(dim=(0, 1, 3, 4))
        valid_all = m_sum_all > 1e-4
        all_hf = (((gen - gen_low) ** 2) * m).sum(dim=(0, 1, 3, 4)) / m_sum_all.clamp_min(1e-5)
        med_hf = float(all_hf[valid_all].median().item()) if int(valid_all.sum().item()) > 1 else 0.0
        cur_hf = float(closed_hf_energy[valid_cl][0].item())
        excess_1 = max(0.0, min(1.0, (cur_hf - med_hf * 1.10) / max(med_hf, 1e-3))) if med_hf > 0.0 else 1.0
        per_frame = torch.zeros(gen.shape[2], device=gen.device, dtype=torch.float32)
        per_frame[cl] = torch.where(
            valid_cl, torch.full_like(closed_hf_energy, excess_1), torch.zeros_like(closed_hf_energy)
        )
        weight = per_frame.view(1, 1, -1, 1, 1)
    else:
        return video_den
    alpha = min(0.55, max(0.0, lock * 0.45))
    # Pull only excess HF teeth/cavity contrast inside closed frames toward each frame's own low-pass lip plane.
    out = gen + (alpha * weight * m) * (gen_low - gen)
    return out.to(dtype=video_den.dtype)


def measure_latent_lip_correlation(
    video_den: torch.Tensor,
    expr_mask: torch.Tensor,
    aperture_t: torch.Tensor | None,
) -> float | None:
    """Fast (< 1ms) noise-immune Pearson correlation ``r`` between x0_hat's low-freq mouth activity and driving aperture."""
    if aperture_t is None or video_den.shape[2] < 3:
        return None
    ap = aperture_t.to(device=video_den.device, dtype=torch.float32)
    if ap.shape[0] != video_den.shape[2] or float(ap.std().item()) < 1e-4:
        return None
    gen = _spatial_lowpass(video_den.float())
    m = expr_mask.to(device=gen.device, dtype=torch.float32)
    if float(m.sum().item()) < 1e-4:
        return None
    # Per-frame deviation from the quietest (most-closed) frame inside the mouth mask
    min_idx = int(ap.argmin().item())
    base = gen[:, :, min_idx:min_idx + 1]
    diff2 = ((gen - base) ** 2) * m
    # Sum over B, C, H, W -> [T]
    act = (diff2.sum(dim=(0, 1, 3, 4)) / m.sum(dim=(0, 1, 3, 4)).clamp_min(1e-5)).sqrt()
    if float(act.std().item()) < 1e-6:
        return 0.0
    a0 = act - act.mean()
    b0 = ap - ap.mean()
    r = float(((a0 * b0).sum() / (a0.norm() * b0.norm()).clamp_min(1e-8)).item())
    return max(-1.0, min(1.0, r))


def make_lip_steering_hook(
    expression_mask: torch.Tensor,
    *,
    lip_motion_json: str = "",
    mouth_cfg_boost: float = 0.0,
    driving_samples: Any = None,
    lip_flow_steer: float = 0.0,
    closed_lip_lock: float = 0.0,
    live_lip_qc: bool = False,
    start_percent: float = 0.0,
    end_percent: float = 0.95,
    pack_fn: Callable[..., tuple[torch.Tensor, list]],
    unpack_fn: Callable[..., list[torch.Tensor]],
    shapes_hint: Sequence[tuple[int, ...]] | None = None,
    node_id: str = "",
    logger: logging.Logger | None = None,
) -> Callable[[dict], torch.Tensor]:
    """Build a ``sampler_post_cfg_function`` implementing DS-CFG + Flow Steer + Closed Lock + Live QC."""
    log = logger or _LOG
    state = {
        "warned": set(),
        "qc_done": False,
        "auto_boost": 0.0,
        "auto_steer": 0.0,
        "last_r": None,
        "sig_cache": {},
        "prev_sigma": None,
    }

    def _warn_once(k: str, msg: str) -> None:
        if k not in state["warned"]:
            state["warned"].add(k)
            log.warning(msg)

    def hook(args: dict) -> torch.Tensor:
        denoised = args["denoised"]
        try:
            model = args["model"]
            sigma = args["sigma"]
            sigma_v = float(sigma.flatten()[0].item()) if isinstance(sigma, torch.Tensor) else float(sigma)
            # L9.650: sigma only falls within one sampling run; a rise means a new run (re-queue, second
            # KSampler, next window) on the cached MODEL -> reset the per-run Live QC state.
            prev = state["prev_sigma"]
            if prev is not None and sigma_v > prev + 1e-6:
                state["qc_done"] = False
                state["auto_boost"] = 0.0
                state["auto_steer"] = 0.0
                state["last_r"] = None
            state["prev_sigma"] = sigma_v
            ms = getattr(model, "model_sampling", None)
            if ms is not None:
                s_hi = float(ms.percent_to_sigma(start_percent))
                s_lo = float(ms.percent_to_sigma(end_percent))
                if not (s_lo <= sigma_v <= s_hi):
                    return denoised
                # Invert H3's flow shift (e.g. shift=12) via sigma_to_t so progress tracks true step fraction 0..1.
                # When sigmas are present, normalize against [sigmas[0], sigmas[-1]] so partial denoise still triggers Live QC.
                shift = float(getattr(ms, "shift", 1.0) or 1.0)
                run_sigmas = args.get("sigmas")
                if run_sigmas is None:
                    run_sigmas = ((args.get("model_options") or {}).get("transformer_options") or {}).get("sample_sigmas")
                if isinstance(run_sigmas, torch.Tensor) and run_sigmas.numel() >= 2:
                    s_hi_run = float(run_sigmas[0].item())
                    s_lo_run = float(run_sigmas[-1].item())
                    if shift > 1.0 + 1e-4:
                        from .sigma_schedule import sigma_to_t
                        t_hi = float(sigma_to_t(s_hi_run, shift))
                        t_lo = float(sigma_to_t(s_lo_run, shift))
                        t_now = float(sigma_to_t(sigma_v, shift))
                        progress = max(0.0, min(1.0, (t_hi - t_now) / max(1e-5, t_hi - t_lo)))
                    else:
                        progress = max(0.0, min(1.0, (s_hi_run - sigma_v) / max(1e-5, s_hi_run - s_lo_run)))
                elif shift > 1.0 + 1e-4:
                    from .sigma_schedule import sigma_to_t
                    progress = max(0.0, min(1.0, 1.0 - float(sigma_to_t(sigma_v, shift))))
                else:
                    t_cur = float(ms.timestep(torch.tensor(sigma_v)).item())
                    t_max = max(1e-5, float(ms.timestep(torch.tensor(float(ms.sigma_max))).item()))
                    progress = max(0.0, min(1.0, 1.0 - t_cur / t_max))
            else:
                progress = max(0.0, min(1.0, 1.0 - sigma_v))

            shapes = getattr(model, "latent_shapes", None)
            if shapes is None:
                shapes = list(shapes_hint) if shapes_hint else [tuple(denoised.shape)]

            den_vid, write_den = split_video(denoised, shapes, unpack_fn, pack_fn)
            if den_vid.ndim != 5:
                return denoised

            lt = int(den_vid.shape[2])
            sig_key = (lt, lip_motion_json)
            if sig_key not in state["sig_cache"]:
                state["sig_cache"][sig_key] = parse_lip_signals(lip_motion_json, lt)
            ap_t, vel_t, cl_t = state["sig_cache"][sig_key]

            expr_m = fit_expression_mask(expression_mask, den_vid.shape, den_vid.device, torch.float32)
            if expr_m is None or float(expr_m.sum().item()) <= 1e-6:
                return denoised

            eff_boost = float(mouth_cfg_boost) + float(state["auto_boost"])
            eff_steer = float(lip_flow_steer) + float(state["auto_steer"])

            out_vid = den_vid
            # ComfyUI's BasicGuider (cond_scale == 1.0, uncond=None) still populates args["uncond_denoised"]
            # with an all-zero tensor! Only treat uncond_denoised as a real CFG delta when CFG > 1 AND uncond is present.
            has_real_uncond = (
                args.get("uncond") is not None
                and float(args.get("cond_scale", 1.0)) > 1.0 + 1e-4
                and args.get("cond_denoised") is not None
                and args.get("uncond_denoised") is not None
            )
            if float(mouth_cfg_boost) > 1e-6 and not has_real_uncond:
                _warn_once("boost_cfg1", "[MiniMaxSuite] mouth_cfg_boost has no effect in this run: it needs a sampler "
                                         "with cfg above 1 and a negative input. At cfg 1 the result is unchanged.")
            # 1) OmniSync DS-CFG (spatially localized mouth CFG boost)
            if eff_boost > 1e-6 and has_real_uncond:
                cond_vid, _ = split_video(args["cond_denoised"], shapes, unpack_fn, pack_fn)
                uncond_vid, _ = split_video(args["uncond_denoised"], shapes, unpack_fn, pack_fn)
                out_vid = apply_omnisync_dscfg(out_vid, cond_vid, uncond_vid, expr_m, eff_boost, vel_t)

            # 2) FlowDirector / TWiG low-frequency temporal mouth delta coupling
            if eff_steer > 1e-6 and driving_samples is not None:
                drv_in = model.process_latent_in(driving_samples) if hasattr(model, "process_latent_in") else driving_samples
                if getattr(drv_in, "is_nested", False):
                    drv_vid = drv_in.unbind()[0]
                elif isinstance(drv_in, torch.Tensor) and drv_in.ndim == 5:
                    drv_vid = drv_in
                else:
                    drv_vid, _ = split_video(drv_in, shapes, unpack_fn, pack_fn)
                out_vid = apply_flow_delta_steering(out_vid, drv_vid, expr_m, eff_steer)

            # 3) Closed-lip lock on sealed frames (prevents roaring hallucination on closed Frame 0!)
            if float(closed_lip_lock) > 1e-6 and cl_t is not None:
                out_vid = apply_closed_lip_lock(out_vid, expr_m, cl_t, float(closed_lip_lock))

            # 4) Live Mid-Sampling Lip QC (~35-55% progress): measure r and auto-boost if lagging!
            if live_lip_qc and not state["qc_done"] and 0.32 <= progress <= 0.60:
                r_val = measure_latent_lip_correlation(out_vid, expr_m, ap_t)
                state["qc_done"] = True
                state["last_r"] = r_val
                boosted = False
                if r_val is not None and r_val < 0.70:
                    # Only auto-boost CFG delta when CFG > 1 AND real uncond is active; under BasicGuider (cfg=1)
                    # uncond_denoised is all-zeros, so cond - uncond = cond and would blow up latents by +45%/step!
                    if has_real_uncond:
                        state["auto_boost"] = min(1.5, state["auto_boost"] + 0.45)
                        boosted = True
                log.info(
                    "[MiniMaxSuite] Live Lip QC @ %d%%: corr_r=%s, auto_boost=%s",
                    int(round(progress * 100)),
                    f"{r_val:.3f}" if r_val is not None else "n/a",
                    boosted,
                )
                _send_lip_qc(node_id, {
                    "step_pct": int(round(progress * 100)),
                    "corr_r": None if r_val is None else round(float(r_val), 3),
                    "boosted": boosted,
                    # what really acts on the picture: nothing at cfg 1
                    "mouth_cfg_boost": round(float(mouth_cfg_boost) + float(state["auto_boost"]), 2)
                    if has_real_uncond else 0.0,
                })

            return write_den(out_vid)
        except Exception as exc:  # noqa: BLE001
            _warn_once("lip_steer_err", f"H3 LipSteering skipped step: {exc}")
            return denoised

    return hook
