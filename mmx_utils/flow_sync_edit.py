# Code2Collapse, 2026-12-25. GPL-3.0 as part of ComfyUI-MiniMaxSuite.
"""Training-free native MiniMax H3 3D video editing & audio-free lip-sync engines (ZERO Viggle LoRA!).

Implements three complementary, full-resolution (1K/2K/4K), non-Viggle rectified-flow mechanisms
directly on MiniMax H3's packed 50-layer full-3D DiT:

1. FlowEdit + DiT Self-Attention Q/K Motion Lock (Kulikov et al. arXiv:2412.08629, AV-FlowEdit 2026,
   VFace WACV 2026, RF-Edit ICML 2025):
   Integrates the exact masked source-to-target velocity delta
       z_edit <- z_edit + d_sigma * M * delta_scale * (v_tgt - v_src)
   starting directly from the real plate latent z_src, while caching source video (Q_src, K_src)
   during the v_src pass (zero extra forward passes!) and blending them into v_tgt's target-video
   self-attention on structural blocks so lip aperture, O-rounding, snarls, teeth timing, and head
   motion lock 1:1 to the plate while <Picture 1> synthesizes crisp 3D anatomy & glossy teeth.

2. RF-Inversion + Masked Q/K Feature Injection (Rout et al., ICLR 2025):
   Controlled rectified-flow inversion of the driving plate latent z_src -> z_T with LQR noise
   guidance, followed by masked target denoising with cached source (Q_src, K_src) injection.

3. RoPE-Aligned Plate Guide / Reference Video Patch (1x sampling speed, zero extra forward pass):
   - ``rope_align_ref_video``: aligns <Video 1>'s 3D RoPE (t, h, w) coordinates 1:1 with the target
     video stream inside PackedLayout so native base H3 reads frame t of <Video 1> at the exact
     same spatiotemporal phase as target frame t (with optional sigma-scheduled release).
   - ``guide_release``: keeps a full-clip 1:1 RoPE-aligned driving plate guide (MiniMaxH3AddGuide
     at frame_idx=0) during early structural steps (sigma >= release_sigma) to lock 3D lip geometry,
     then drops the multi-frame plate guide while keeping the 1-frame edited anchor + <Picture 1>
     for high-frequency detail synthesis.
"""

from __future__ import annotations

import copy
import logging
from typing import Any

import torch

_LOG = logging.getLogger(__name__)


def build_rope_aligned_layout(layout: Any, rope_t_offset: float = 0.0) -> Any:
    """Clone PackedLayout and align canvas-matched ref_video (<Video 1>) 3D RoPE (t, h, w) to target video.

    Returns a shallow copy with a cloned ``position_ids`` tensor so cached layouts are never mutated.
    Returns ``layout`` unchanged if no matching ref_video segment exists.
    """
    if layout is None or not hasattr(layout, "segments") or not hasattr(layout, "position_ids"):
        return layout
    vid_segs = [(int(a), int(b)) for a, b, kind in layout.segments if kind == "video"]
    if not vid_segs:
        return layout
    va, vb = vid_segs[-1]
    if vb <= va:
        return layout
    n_vid = vb - va
    _, latent_t, _lh, _lw, _audio = layout.signature
    latent_t = int(latent_t)
    if latent_t <= 0 or n_vid % latent_t != 0:
        return layout
    tpf_tgt = n_vid // latent_t

    matches: list[tuple[int, int, bool]] = []
    for a, b, kind in layout.segments:
        if kind != "ref_img":
            continue
        if latent_t > 1 and int(torch.unique(layout.position_ids[int(a):int(b), 0]).numel()) == 1:
            continue                                     # a <Picture N>: one moment, never spread over the clip
        n_seg = int(b) - int(a)
        if n_seg == n_vid:
            matches.append((int(a), int(b), True))
        elif latent_t > 1 and n_seg > tpf_tgt and n_seg % latent_t == 0:
            matches.append((int(a), int(b), False))
    if not matches:
        return layout

    new_layout = copy.copy(layout)
    pos = layout.position_ids.clone()
    tgt_pos = pos[va:vb]
    tgt_t_per_frame = tgt_pos.view(latent_t, tpf_tgt, 3)[:, 0, 0]  # [latent_t]

    for ra, rb, exact in matches:
        if exact:
            pos[ra:rb, 0] = tgt_pos[:, 0] + float(rope_t_offset)
            pos[ra:rb, 1:] = tgt_pos[:, 1:]
        else:
            tpf_ref = (rb - ra) // latent_t
            ref_t = tgt_t_per_frame[:, None].expand(latent_t, tpf_ref).reshape(-1) + float(rope_t_offset)
            pos[ra:rb, 0] = ref_t

    new_layout.position_ids = pos
    return new_layout


def release_plate_guide_payload(payload: dict, keep_single_frame: bool = True) -> dict:
    """Return a copy of minimax_payload with multi-frame plate guide keyframes removed.

    When ``keep_single_frame=True``, 1-frame anchor keyframes (``latent.shape[2] == 1``) are preserved
    while multi-frame driving plate guides (``latent.shape[2] > 1``) are dropped.
    Sets ``layout=None`` so MiniMaxH3Model._forward rebuilds PackedLayout for the updated sequence.
    """
    if not payload or not payload.get("keyframes"):
        return payload
    kfs = payload["keyframes"]
    kept_kfs = []
    for kf in kfs:
        lat = kf.get("latent")
        is_multi = lat is not None and lat.ndim >= 3 and int(lat.shape[2]) > 1
        if is_multi:
            continue
        if keep_single_frame:
            kept_kfs.append(kf)

    if len(kept_kfs) == len(kfs):
        return payload

    refs = payload.get("refs") or []
    out = dict(payload)
    if kept_kfs:
        out["keyframes"] = kept_kfs
    else:
        out.pop("keyframes", None)
    out["cond_video_latents"] = (
        [kf["latent"] for kf in kept_kfs if kf.get("latent") is not None]
        + [r["latent"] for r in refs if "latent" in r and r.get("latent") is not None]
    )
    out["cond_audio_latents"] = (
        [kf["audio_latent"] for kf in kept_kfs if kf.get("audio_latent") is not None]
        + [r["audio_latent"] for r in refs if r.get("audio_latent") is not None]
    )
    out.pop("layout", None)
    return out


def make_aligned_guide_wrapper(
    mode: str,
    release_sigma: float,
    rope_t_offset: float = 0.0,
    keep_anchor_keyframe: bool = True,
):
    """Build a WrappersMP.DIFFUSION_MODEL wrapper for native H3 RoPE alignment / guide release."""
    mode = str(mode)
    rel = float(release_sigma)
    dt = float(rope_t_offset)
    keep_single = bool(keep_anchor_keyframe)

    def wrapper(executor, x, timestep, context, transformer_options, minimax_payload=None, **kwargs):
        sigma = float(timestep.flatten()[0].item()) / 1000.0
        p = minimax_payload
        if p is not None:
            if mode in ("guide_release", "guide_release_tara", "both") and p.get("keyframes") and sigma < rel:
                p = release_plate_guide_payload(p, keep_single_frame=keep_single)
            if mode in ("rope_align_ref_video", "both") and sigma >= rel:
                layout = p.get("layout")
                if layout is None:
                    # Rebuild PackedLayout when release_plate_guide_payload popped it so RoPE alignment stays active.
                    try:
                        from comfy.ldm.minimax.model import PackedLayout
                        v = x[0] if isinstance(x, (list, tuple)) else x
                        if v.ndim == 5:
                            _, _, lt, lh, lw = v.shape
                            lh = ((int(lh) + 1) // 2) * 2
                            lw = ((int(lw) + 1) // 2) * 2
                            t_len = int(context.shape[1]) if context is not None else 0
                            aud_t = int(x[1].shape[-1]) if (isinstance(x, (list, tuple)) and len(x) > 1 and x[1] is not None) else 0
                            layout = PackedLayout(t_len, lt, lh, lw, aud_t, keyframes=p.get("keyframes"), refs=p.get("refs"))
                    except Exception:  # noqa: BLE001
                        layout = None
                if layout is not None:
                    p = dict(p)
                    p["layout"] = build_rope_aligned_layout(layout, rope_t_offset=dt)
        return executor(x, timestep, context, transformer_options, minimax_payload=p, **kwargs)

    return wrapper


class QKMotionAttentionOverride:
    """Composable ComfyUI ``optimized_attention_override`` that records/injects target-video (Q, K).

    During ``phase == 'record'`` (v_src pass), saves ``(q_vid, k_vid)`` for blocks in
    ``[block_start, block_end]`` strictly on the target ``video`` segment slice.
    During ``phase == 'inject'`` (v_tgt pass), pops each block's ``(q_src, k_src)`` immediately
    (zero cross-step VRAM buildup) and blends them into target-video ``(q, k)`` while keeping ``v``
    and all ``<Picture N>`` reference tokens 100% untouched.
    """

    def __init__(self, state: dict, inner=None):
        self.state = state
        self.inner = inner

    def _call_inner(self, func, *args, **kwargs):
        if self.inner is not None:
            return self.inner(func, *args, **kwargs)
        return func(*args, **kwargs)

    def __call__(self, func, *args, **kwargs):
        st = self.state
        phase = st.get("phase", "idle")
        if phase == "idle" or len(args) < 4:
            return self._call_inner(func, *args, **kwargs)

        opts = kwargs.get("transformer_options") or {}
        layout = opts.get("minimax_h3_layout")
        bi = opts.get("block_index")
        if layout is None or bi is None:
            return self._call_inner(func, *args, **kwargs)
        bi = int(bi)
        if not (int(st["block_start"]) <= bi <= int(st["block_end"])):
            return self._call_inner(func, *args, **kwargs)

        q, k, v = args[0], args[1], args[2]
        if not isinstance(q, torch.Tensor) or q.ndim != 4 or q.shape[2] != getattr(layout, "seq_len", -1):
            return self._call_inner(func, *args, **kwargs)

        vid_segs = [(int(a), int(b)) for a, b, kind in layout.segments if kind == "video"]
        if not vid_segs:
            return self._call_inner(func, *args, **kwargs)
        va, vb = vid_segs[-1]
        if vb <= va:
            return self._call_inner(func, *args, **kwargs)

        if phase == "record":
            if st.get("offload_cpu", False):
                st["cache"][bi] = (
                    q[:, :, va:vb, :].detach().to("cpu", non_blocking=False),
                    k[:, :, va:vb, :].detach().to("cpu", non_blocking=False),
                )
            else:
                st["cache"][bi] = (
                    q[:, :, va:vb, :].detach().clone(),
                    k[:, :, va:vb, :].detach().clone(),
                )
            return self._call_inner(func, *args, **kwargs)

        if phase == "inject":
            strength = float(st.get("strength", 0.0))
            if strength <= 1e-6 or bi not in st["cache"]:
                return self._call_inner(func, *args, **kwargs)
            q_s, k_s = st["cache"].pop(bi)
            if q_s.shape != q[:, :, va:vb, :].shape:
                return self._call_inner(func, *args, **kwargs)
            q_s = q_s.to(device=q.device, dtype=q.dtype)
            k_s = k_s.to(device=k.device, dtype=k.dtype)
            q_new = q.clone()
            k_new = k.clone()
            w = strength
            q_new[:, :, va:vb, :] = (1.0 - w) * q_new[:, :, va:vb, :] + w * q_s
            k_new[:, :, va:vb, :] = (1.0 - w) * k_new[:, :, va:vb, :] + w * k_s
            new_args = (q_new, k_new, v) + tuple(args[3:])
            return self._call_inner(func, *new_args, **kwargs)

        return self._call_inner(func, *args, **kwargs)


def run_flow_edit_loop(
    guider,
    sigmas: torch.Tensor,
    extra_args: dict,
    callback,
    noise: torch.Tensor,
    latent_image: torch.Tensor,
    denoise_mask: torch.Tensor | None,
    disable_pbar: bool,
    *,
    mode: str = "flow_edit_qk",
    delta_scale: float = 1.0,
    qk_motion_lock: float = 0.55,
    qk_block_start: int = 0,
    qk_block_end: int = 24,
    qk_sigma_end: float = 0.35,
    n_avg: int = 1,
    rf_gamma: float = 0.5,
    rf_eta: float = 0.4,
    anchor_video_latent: torch.Tensor | None = None,
    lock_anchor_frame: bool = False,
    offload_qk_cpu: bool = False,
    rope_align_video: bool = True,
) -> torch.Tensor:
    """Core packed-latent FlowEdit / RF-Inversion loop running inside ComfyUI's CFGGuider lifecycle."""
    import comfy.model_management as mm
    import comfy.samplers as cs
    import comfy.utils as cu

    inner_model = guider.inner_model
    model_options = extra_args["model_options"]
    seed = int(extra_args.get("seed") or 0)
    latent_shapes = inner_model.latent_shapes

    pos_cond = guider.conds.get("positive")
    neg_cond = guider.conds.get("mmx_src_positive") or guider.conds.get("negative")
    if pos_cond is None:
        raise ValueError("H3 Identity Fusion FlowSync requires target conditioning (positive).")
    if neg_cond is None:
        raise ValueError("H3 Identity Fusion FlowSync requires source conditioning (source_positive).")

    device = latent_image.device
    z_src = latent_image.to(dtype=torch.float32)
    mask = denoise_mask.to(device=device, dtype=torch.float32) if denoise_mask is not None else torch.ones_like(z_src)
    mask = mask.clamp(0.0, 1.0)

    # Initialize z_base & z_edit = z_src; optionally lock frame 0 (H3's 1-frame VAE token) inside mask
    # using latent_format.process_in (NOT MiniMaxH3.process_latent_in which assumes packed AV!).
    z_base = z_src.clone()
    z_edit = z_src.clone()
    if lock_anchor_frame and anchor_video_latent is not None and latent_shapes and len(latent_shapes) >= 1:
        v_shape = latent_shapes[0]
        v_n = int(torch.tensor(v_shape[1:]).prod().item())
        z_base_v = z_base[..., :v_n].view(v_shape)
        z_edit_v = z_edit[..., :v_n].view(v_shape)
        z_src_v = z_src[..., :v_n].view(v_shape)
        m_v = mask[..., :v_n].view(v_shape)
        anc = anchor_video_latent.to(device=device, dtype=torch.float32)
        if hasattr(inner_model, "latent_format") and inner_model.latent_format is not None:
            anc = inner_model.latent_format.process_in(anc)
        if anc.shape[3:] == z_edit_v.shape[3:] and anc.shape[1] == z_edit_v.shape[1]:
            m0 = m_v[:, :, :1]
            f0_blended = (1.0 - m0) * z_src_v[:, :, :1] + m0 * anc[:, :, :1]
            z_base_v[:, :, :1] = f0_blended
            z_edit_v[:, :, :1] = f0_blended
            # Keep frame 0 pinned to f0_blended (not z_src!) throughout FlowEdit
            m_v[:, :, :1] = 0.0
            for cond_list in (pos_cond, neg_cond):
                for c_item in (cond_list or ()):
                    if not isinstance(c_item, dict):
                        continue
                    mc = c_item.get("model_conds")
                    if isinstance(mc, dict) and "denoise_mask" in mc:
                        dm_cond = mc["denoise_mask"]
                        dm_t = getattr(dm_cond, "cond", None)
                        if isinstance(dm_t, torch.Tensor) and dm_t.ndim == 5 and dm_t.shape[2] >= 1:
                            new_dm = dm_t.clone()
                            new_dm[:, :, :1] = 0.0
                            mc_new = dict(mc)
                            mc_new["denoise_mask"] = dm_cond._copy_with(new_dm) if hasattr(dm_cond, "_copy_with") else new_dm
                            c_item["model_conds"] = mc_new
                    dm = c_item.get("denoise_mask")
                    if isinstance(dm, torch.Tensor) and dm.ndim == 5 and dm.shape[2] >= 1:
                        dm = dm.clone()
                        dm[:, :, :1] = 0.0
                        c_item["denoise_mask"] = dm

    # Install composable Q/K attention override + 1:1 <Video 1> RoPE alignment wrapper on model_options clone
    import comfy.patcher_extension as pe

    qk_state = {
        "phase": "idle",
        "strength": float(qk_motion_lock),
        "block_start": int(qk_block_start),
        "block_end": int(qk_block_end),
        "cache": {},
        "offload_cpu": bool(offload_qk_cpu),
    }
    to = model_options.setdefault("transformer_options", {})
    prev_override = to.get("optimized_attention_override")
    to["optimized_attention_override"] = QKMotionAttentionOverride(qk_state, inner=prev_override)

    prev_wrappers = copy.copy(to.get("wrappers")) if to.get("wrappers") else None
    if rope_align_video:
        wrappers = dict(to.get("wrappers") or {})
        dm_w = dict(wrappers.get(pe.WrappersMP.DIFFUSION_MODEL) or {})
        dm_w["mmx_flow_sync_rope_align"] = [make_aligned_guide_wrapper("rope_align_ref_video", release_sigma=0.0)]
        wrappers[pe.WrappersMP.DIFFUSION_MODEL] = dm_w
        to["wrappers"] = wrappers

    # Zero-noise mask for clean source / target evaluation with per-row mask timing
    s_steps = len(sigmas) - 1
    pbar = cu.ProgressBar(s_steps)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _randn_like(ref: torch.Tensor) -> torch.Tensor:
        return torch.randn(ref.shape, generator=gen, dtype=torch.float32, device="cpu").to(device=ref.device)

    active_mask = (mask > 1e-4).to(mask.dtype)
    try:
        if mode == "video_contrastive":
            # Video-Anchored Contrastive Identity Guidance (ZERO temporal lag, 100% <Video 1> lip-sync!):
            #   v_src = v(z_t | <Video 1>)                   = v_motion(V1) + v_human(V1)
            #   v_tgt = v(z_t | <Video 1>, <Image 1>)        = v_motion(V1) + (1-a)*v_human(V1) + a*v_simian(I1)
            #   v_out = v_src + s * (v_tgt - v_src)          = v_motion(V1) + (1-s*a)*v_human + (s*a)*v_simian
            # With s = delta_scale (e.g. 2.2-3.2), human appearance cancels completely while 100% of <Video 1>'s
            # exact frame-by-frame lip aperture, wide teeth snarls, O-rounding, and closed seals pass through at 1.0x!
            # Optional Q/K lock further locks structural attention geometry during early steps.
            sigma_0 = sigmas[0]
            eff_0 = mask * sigma_0
            eps0 = noise.to(device=device, dtype=torch.float32) if noise is not None else _randn_like(z_src)
            z_cur = (1.0 - eff_0) * z_base + eff_0 * eps0
            s_id = float(delta_scale)
            for i in range(s_steps):
                mm.throw_exception_if_processing_interrupted()
                sigma = sigmas[i]
                sigma_next = sigmas[i + 1]
                ds = sigma_next - sigma  # < 0
                s_val = float(sigma.item())
                if s_val <= 1e-6 or abs(float(ds.item())) <= 1e-8:
                    continue
                s_in = z_cur.new_ones([z_cur.shape[0]]) * sigma
                use_qk = float(qk_motion_lock) > 1e-6 and s_val >= float(qk_sigma_end)

                qk_state["cache"].clear()
                qk_state["phase"] = "record" if use_qk else "idle"
                x0_src = cs.calc_cond_batch(inner_model, [neg_cond], z_cur, s_in, model_options)[0]

                qk_state["phase"] = "inject" if use_qk else "idle"
                x0_tgt = cs.calc_cond_batch(inner_model, [pos_cond], z_cur, s_in, model_options)[0]
                qk_state["cache"].clear()

                # In x0-space (equivalent to CONST v-space since sigma cancels identically!):
                #   x0_out = x0_src + s_id * (x0_tgt - x0_src)
                # Gentle late-step taper over the final 15% of unshifted linear progress (t < 0.15) prevents
                # over-saturation/sharpening artifacts while preserving 100% identity locked during structural steps.
                _shift = float(getattr(getattr(inner_model, "model_sampling", None), "shift", 1.0) or 1.0)
                if _shift > 1.0 + 1e-6:
                    _sc = min(1.0, max(0.0, s_val))
                    t_lin = _sc / max(_shift - (_shift - 1.0) * _sc, 1e-6)
                else:
                    t_lin = s_val
                s_eff = s_id if t_lin >= 0.15 else (1.0 + (s_id - 1.0) * (t_lin / 0.15))
                x0_out = x0_src + s_eff * (x0_tgt - x0_src)
                v_out = (z_cur - x0_out) / sigma
                z_cur = z_cur + ds * active_mask * v_out
                # Re-anchor unmasked pixels cleanly along exact noisy trajectory at sigma_next
                eff_nxt = mask * sigma_next
                z_bg_nxt = (1.0 - eff_nxt) * z_base + eff_nxt * eps0
                z_cur = (1.0 - mask) * z_bg_nxt + mask * z_cur
                if callback is not None:
                    callback(i, x0_out, z_cur, s_steps)
                pbar.update(1)
            return (1.0 - mask) * z_base + mask * z_cur

        if mode == "rf_inversion_qk":
            # Stage 1: Controlled Rectified-Flow Inversion (z_src -> z_T) with LQR noise steering (ICLR 2025)
            eps_ref = _randn_like(z_src)
            z_inv = z_src.clone()
            inv_sigmas = sigmas.flip(0)  # ascending: 0 -> sigma_max
            for i in range(len(inv_sigmas) - 1):
                mm.throw_exception_if_processing_interrupted()
                s_cur = inv_sigmas[i]
                s_nxt = inv_sigmas[i + 1]
                ds = s_nxt - s_cur  # > 0
                if float(ds.item()) <= 1e-7:
                    continue
                s_val = float(s_cur.item())
                if s_val <= 1e-3:
                    # Avoid 1e4 velocity blowup at step 0 (s_cur == 0): follow LQR noise direction directly.
                    v_ctrl = (eps_ref - z_inv) / max(1.0 - s_val, 1e-3)
                else:
                    s_in = z_inv.new_ones([z_inv.shape[0]]) * s_cur
                    qk_state["phase"] = "idle"
                    x0_src = cs.calc_cond_batch(inner_model, [neg_cond], z_inv, s_in, model_options)[0]
                    v_model = (z_inv - x0_src) / s_cur
                    v_noise = (eps_ref - z_inv) / (1.0 - s_cur).clamp(min=1e-3)
                    v_ctrl = (1.0 - float(rf_gamma)) * v_model + float(rf_gamma) * v_noise
                z_inv = z_inv + ds * active_mask * v_ctrl

            # Stage 2: Masked Target Denoising from z_inv with optional source Q/K motion lock
            z_cur = z_inv
            for i in range(s_steps):
                mm.throw_exception_if_processing_interrupted()
                sigma = sigmas[i]
                sigma_next = sigmas[i + 1]
                ds = sigma_next - sigma  # < 0
                s_val = float(sigma.item())
                if s_val <= 1e-6 or abs(float(ds.item())) <= 1e-8:
                    continue
                s_in = z_cur.new_ones([z_cur.shape[0]]) * sigma
                use_qk = float(qk_motion_lock) > 1e-6 and s_val >= float(qk_sigma_end)
                if use_qk:
                    eff_s = mask * sigma
                    z_src_t = (1.0 - eff_s) * z_src + eff_s * eps_ref
                    qk_state["phase"] = "record"
                    qk_state["cache"].clear()
                    _ = cs.calc_cond_batch(inner_model, [neg_cond], z_src_t, s_in, model_options)[0]
                    qk_state["phase"] = "inject"
                else:
                    qk_state["phase"] = "idle"
                x0_tgt = cs.calc_cond_batch(inner_model, [pos_cond], z_cur, s_in, model_options)[0]
                qk_state["cache"].clear()
                v_tgt = (z_cur - x0_tgt) / sigma
                if float(rf_eta) > 1e-6 and s_val >= float(qk_sigma_end):
                    v_anchor = (z_cur - z_src) / sigma
                    v_step = (1.0 - float(rf_eta)) * v_tgt + float(rf_eta) * v_anchor
                else:
                    v_step = v_tgt
                z_cur = z_cur + ds * active_mask * v_step
                # Keep unmasked pixels and pinned anchor exact; defer soft feather blend to final clean x0
                # so intermediate steps never decay feathered pixels by mask^N.
                z_cur = (1.0 - active_mask) * z_base + active_mask * z_cur
                if callback is not None:
                    callback(i, x0_tgt, z_cur, s_steps)
                pbar.update(1)
            return (1.0 - mask) * z_base + mask * z_cur

        # Default mode: flow_edit_qk (Inversion-Free FlowEdit + DiT Self-Attention Q/K Motion Lock!)
        n_avg_int = max(1, int(n_avg))
        for i in range(s_steps):
            mm.throw_exception_if_processing_interrupted()
            sigma = sigmas[i]
            sigma_next = sigmas[i + 1]
            ds = sigma_next - sigma  # < 0
            s_val = float(sigma.item())
            if s_val <= 1e-6 or abs(float(ds.item())) <= 1e-8:
                continue

            s_in = z_edit.new_ones([z_edit.shape[0]]) * sigma
            eff_s = mask * sigma
            use_qk = float(qk_motion_lock) > 1e-6 and s_val >= float(qk_sigma_end)

            v_delta_acc = torch.zeros_like(z_edit)
            last_x0 = z_edit
            for _a in range(n_avg_int):
                eps = _randn_like(z_src)
                # Exact masked forward path matching MiniMaxH3's per-row timestep t = 1 - mask * sigma
                z_src_t = (1.0 - eff_s) * z_src + eff_s * eps
                z_tgt_t = z_edit + (z_src_t - z_src)

                qk_state["cache"].clear()
                qk_state["phase"] = "record" if use_qk else "idle"
                x0_src = cs.calc_cond_batch(inner_model, [neg_cond], z_src_t, s_in, model_options)[0]

                qk_state["phase"] = "inject" if use_qk else "idle"
                x0_tgt = cs.calc_cond_batch(inner_model, [pos_cond], z_tgt_t, s_in, model_options)[0]
                qk_state["cache"].clear()
                last_x0 = x0_tgt

                # Exact CONST velocity difference: divide by scalar sigma (NOT mask * sigma, which blows up 1/mask at seam edges!)
                v_delta = ((z_edit - z_src) - (x0_tgt - x0_src)) / sigma.clamp(min=1e-4)
                v_delta_acc = v_delta_acc + v_delta

            v_delta_mean = v_delta_acc / float(n_avg_int)
            z_edit = z_edit + ds * active_mask * (float(delta_scale) * v_delta_mean)
            # Hard-preserve unmasked pixels, pinned anchor, and audio stream bit-exact
            z_edit = (1.0 - mask) * z_base + mask * z_edit
            if callback is not None:
                callback(i, last_x0, z_edit, s_steps)
            pbar.update(1)
        return z_edit
    finally:
        qk_state["cache"].clear()
        qk_state["phase"] = "idle"
        if prev_override is not None:
            to["optimized_attention_override"] = prev_override
        else:
            to.pop("optimized_attention_override", None)
        if rope_align_video:
            if prev_wrappers is not None:
                to["wrappers"] = prev_wrappers
            else:
                to.pop("wrappers", None)
