# Code2Collapse, 2026-12-05 (H3 zero-offset plan S6b, L9.434). GPL-3.0 as part of ComfyUI-MiniMaxSuite.
"""ref_rope_phase (experimental, opt-in): reference patches told the target's patch-centre positions.

H3 gives each frame an area-normalised (h, w) RoPE grid (core ``comfy.ldm.minimax.model._frame_grid``). A reference
video or image whose latent size differs from the generation's gets a grid of a different phase: its patch j sits at
a RoPE coordinate that maps to a different place in the target frame (10.7 px for a 1080p plate fed on the native
canvas of a 1920x1088 generation, 37 px at 4K; ``mmx_utils.h3_geometry.stream_offset_px``). The exact fix is
ref_video_size = exact (encode on the generation canvas). When that costs too much, this rewrites the (h, w)
columns of the reference rows of the packed layout so each reference patch gets the target-grid coordinate of the
point its centre shows (relative frame position (j + 0.5) / n): the residual offset becomes 0 by construction.
Idea: Phase-Aligned RoPE / PMA, arXiv 2511.19778 (one positional frame per query-key pair). Training-free and not
what H3 was trained on: whether it helps is a GPU A/B (plan G1); it ships experimental, default off.

Only the reference rows change; text, keyframe (guide), audio and target rows are untouched, and a reference whose
latent grid already equals the target's is left bit-identical. Applied as a DIFFUSION_MODEL wrapper, so it also
covers every window / tile the windows sampler runs (each gets its layout rebuilt, then rewritten)."""

import copy

import torch

import comfy.patcher_extension

WRAPPER_KEY = "c2c_h3_ref_rope_phase"
MODES = ("off", "ref_videos", "all_refs", "ropecraft_flow")


def _axis(frame_grid_fn, h, w):
    frame, w_axis = frame_grid_fn(h, w)
    nw = int(w_axis.shape[0])
    nh = int(frame.shape[0]) // max(1, nw)
    g = frame.reshape(nh, nw, 2)
    return g[:, 0, 0].clone(), g[0, :, 1].clone(), frame


def _phase_axis(t_axis, n_src):
    """Target-grid coordinates of the centres of n_src equal cells covering the frame."""
    n_t = int(t_axis.shape[0])
    step = float(t_axis[1] - t_axis[0]) if n_t > 1 else 1.0
    u = (torch.arange(n_src, dtype=torch.float64) + 0.5) / n_src
    return float(t_axis[0]) + (u * n_t - 0.5) * step


def phase_frame(ref_h, ref_w, tgt_h, tgt_w):
    """[n_ref_patches, 2] (h, w) float64 RoPE coordinates for one reference frame of ref_h x ref_w latent cells,
    aligned to a target of tgt_h x tgt_w latent cells. None when the reference already has the target's grid."""
    from comfy.ldm.minimax.model import _frame_grid
    r_rows, r_cols, r_frame = _axis(_frame_grid, ref_h, ref_w)
    t_rows, t_cols, _ = _axis(_frame_grid, tgt_h, tgt_w)
    if r_rows.shape == t_rows.shape and r_cols.shape == t_cols.shape and torch.equal(r_rows, t_rows) \
            and torch.equal(r_cols, t_cols):
        return None
    hh, ww = torch.meshgrid(_phase_axis(t_rows, r_rows.shape[0]), _phase_axis(t_cols, r_cols.shape[0]), indexing="ij")
    out = torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1)
    assert out.shape == r_frame.shape
    return out


def phase_offset_px(ref_h, ref_w, tgt_h, tgt_w, rewritten=True):
    """Max abs displacement (target px) of the reference patch centres as the model is told them: native grid or
    the rewritten one. Same mapping as mmx_utils.h3_geometry.stream_offset_px."""
    from comfy.ldm.minimax.model import _frame_grid
    r_rows, r_cols, _ = _axis(_frame_grid, ref_h, ref_w)
    t_rows, t_cols, _ = _axis(_frame_grid, tgt_h, tgt_w)
    if rewritten:
        r_rows, r_cols = _phase_axis(t_rows, r_rows.shape[0]), _phase_axis(t_cols, r_cols.shape[0])
    worst = 0.0
    for t_axis, s_axis, px in ((t_rows, r_rows, tgt_h * 16), (t_cols, r_cols, tgt_w * 16)):
        n_t, n_s = int(t_axis.shape[0]), int(s_axis.shape[0])
        step = float(t_axis[1] - t_axis[0]) if n_t > 1 else 1.0
        for j in range(n_s):
            told = ((float(s_axis[j]) - float(t_axis[0])) / step + 0.5) * (px / n_t)
            worst = max(worst, abs(told - (j + 0.5) / n_s * px))
    return worst


def estimate_latent_patch_flow(
    ref_latent: torch.Tensor,
    max_shift: float = 1.5,
) -> torch.Tensor | None:
    """RoPECraft (arXiv 2025) fast latent-space optical-flow estimator per 2x2 patch.

    Args:
        ref_latent: [B, C, T, H, W] encoded reference video (<Video 1>).
        max_shift:  maximum RoPE displacement in 2x2 patch units (clamped to keep RoPE well-conditioned).

    Returns:
        [T, H//2, W//2, 2] float64 displacement (dy, dx) in patch coordinates relative to frame 0,
        or None if fewer than 2 temporal frames exist.
    """
    if not isinstance(ref_latent, torch.Tensor) or ref_latent.ndim != 5:
        return None
    _, c, t, h, w = ref_latent.shape
    if t < 2 or h < 2 or w < 2:
        return None
    # Pool to 2x2 patch tokens matching H3 DiT patchify (replicate-pad odd h/w like PackedLayout): [T, C, gh, gw]
    pad_h = h % 2
    pad_w = w % 2
    x = ref_latent[0].detach().float()
    if pad_h or pad_w:
        x = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    gh, gw = (h + pad_h) // 2, (w + pad_w) // 2
    x = x.reshape(c, t, gh, 2, gw, 2).mean(dim=(3, 5)).permute(1, 0, 2, 3)  # [T, C, gh, gw]
    # L2-normalise channel vectors so brightness changes don't masquerade as motion
    x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-5)

    # Local 3x3 backward correlation search (dy, dx in {-1, 0, +1}) matching curr[y, x] against prev[y+dy, x+dx],
    # so a downward +1 motion yields dy = -1 at (y+1, x) and pos + delta maps (y+1, x) back to y (frame 0).
    offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1))
    flow_step = torch.zeros((t, gh, gw, 2), dtype=torch.float32, device=x.device)
    for fi in range(1, t):
        prev = x[fi - 1]  # [C, gh, gw]
        curr = x[fi]
        padded_prev = torch.nn.functional.pad(prev.unsqueeze(0), (1, 1, 1, 1), mode="replicate")[0]
        sims = []
        for dy, dx in offsets:
            shifted_prev = padded_prev[:, 1 + dy:1 + dy + gh, 1 + dx:1 + dx + gw]
            sims.append((curr * shifted_prev).sum(dim=0))  # [gh, gw]
        # Temperature-sharpened soft argmax -> sub-patch smooth displacement!
        logits = torch.stack(sims, dim=0) * 10.0  # [9, gh, gw]
        probs = torch.softmax(logits, dim=0)
        dy_grid = torch.tensor([o[0] for o in offsets], dtype=torch.float32, device=x.device).view(9, 1, 1)
        dx_grid = torch.tensor([o[1] for o in offsets], dtype=torch.float32, device=x.device).view(9, 1, 1)
        flow_step[fi, :, :, 0] = (probs * dy_grid).sum(dim=0)
        flow_step[fi, :, :, 1] = (probs * dx_grid).sum(dim=0)

    # Cumulative flow relative to frame 0 with gentle leak (0.92) to avoid long-clip drift
    cum = torch.zeros_like(flow_step)
    for fi in range(1, t):
        cum[fi] = (cum[fi - 1] * 0.92 + flow_step[fi]).clamp(-float(max_shift), float(max_shift))
    return cum.to(dtype=torch.float64, device="cpu")


def rewrite_layout(layout, refs, tgt_h, tgt_w, mode="ref_videos"):
    """A copy of a core PackedLayout whose reference rows (segments 'ref_img', in refs order) carry target-phase
    (h, w) positions — and in ``ropecraft_flow`` mode, optical-flow-warped 3D RoPE coordinates so H3 attention
    tracks moving lips & facial motion directly from <Video 1>. Returns (layout, n_blocks_rewritten)."""
    if mode not in ("ref_videos", "all_refs", "ropecraft_flow") or not refs:
        return layout, 0
    kinds = ("video", "video_audio", "image") if mode == "all_refs" else ("video", "video_audio")
    spatial = [b for b in refs if b.get("kind") in ("image", "video", "video_audio")]
    segs = [s for s in layout.segments if s[2] == "ref_img"]
    if len(spatial) != len(segs):
        return layout, 0  # unknown packing: leave it exactly as core built it
    pos = None
    n = 0
    first_video_flow = None
    for blk, (a, b, _) in zip(spatial, segs):
        if blk["kind"] not in kinds:
            continue
        ref_h, ref_w = int(blk["latent_h"]), int(blk["latent_w"])
        frame = phase_frame(ref_h, ref_w, tgt_h, tgt_w)
        if frame is not None and b > a:
            rows = b - a
            if rows % frame.shape[0]:
                return layout, 0
            if pos is None:
                pos = layout.position_ids.clone()
            pos[a:b, 1:] = frame.repeat(rows // frame.shape[0], 1).to(pos.device, pos.dtype)
            n += 1
        if mode == "ropecraft_flow" and first_video_flow is None and blk.get("latent") is not None:
            first_video_flow = estimate_latent_patch_flow(blk["latent"])

    if mode == "ropecraft_flow" and first_video_flow is not None:
        # Apply optical-flow RoPE warp directly onto generated target video rows (layout.img_pos[layout.img_update])
        from comfy.ldm.minimax.model import _frame_grid
        t_rows, t_cols, _ = _axis(_frame_grid, tgt_h, tgt_w)
        step_h = float(t_rows[1] - t_rows[0]) if t_rows.shape[0] > 1 else 1.0
        step_w = float(t_cols[1] - t_cols[0]) if t_cols.shape[0] > 1 else 1.0
        tgt_idx = layout.img_pos[layout.img_update.to(torch.bool)]
        gh, gw = int(t_rows.shape[0]), int(t_cols.shape[0])
        ppf = gh * gw
        n_rows = int(tgt_idx.shape[0])
        if ppf > 0 and n_rows > 0 and n_rows % ppf == 0:
            lt = n_rows // ppf
            fl = first_video_flow.permute(3, 0, 1, 2).unsqueeze(0).float()  # [1, 2, T_ref, gh_r, gw_r]
            gh_r, gw_r = int(fl.shape[-2]), int(fl.shape[-1])
            if tuple(fl.shape[2:]) != (lt, gh, gw):
                fl = torch.nn.functional.interpolate(fl, size=(lt, gh, gw), mode="trilinear", align_corners=False)
                # Scale flow vectors from ref-patch units into target-patch units.
                fl[:, 0] = fl[:, 0] * (float(gh) / max(1.0, float(gh_r)))
                fl[:, 1] = fl[:, 1] * (float(gw) / max(1.0, float(gw_r)))
            fl = fl[0].permute(1, 2, 3, 0).reshape(n_rows, 2).to(torch.float64)
            if pos is None:
                pos = layout.position_ids.clone()
            idx_dev = tgt_idx.to(pos.device)
            delta = torch.stack([fl[:, 0] * step_h, fl[:, 1] * step_w], dim=-1).to(pos.device, pos.dtype)
            pos[idx_dev, 1:] = pos[idx_dev, 1:] + delta
            n += 1

    if pos is None:
        return layout, 0
    out = copy.copy(layout)
    out.position_ids = pos
    return out, n


class RefRopePhase:
    """DIFFUSION_MODEL wrapper: hands the H3 forward a layout whose reference rows are phase-aligned."""

    def __init__(self, mode="ref_videos"):
        self.mode = mode
        self._cache = None  # (source layout, refs id, rewritten layout): one rewrite per sampling run / window
        self.rewritten_blocks = 0

    def clear_cache(self):
        self._cache = None

    def __call__(self, executor, *args, **kwargs):
        payload = kwargs.get("minimax_payload")
        if self.mode == "off" or not payload or not payload.get("refs") or len(args) < 3:
            return executor(*args, **kwargs)
        x, context = args[0], args[2]
        image_model = isinstance(x, torch.Tensor) and not getattr(x, "is_nested", False) and x.ndim == 5
        vx = x if image_model else x[0]
        audio_t = 0 if image_model else int(x[1].shape[-1])
        t, h, w = int(vx.shape[2]), (int(vx.shape[3]) + 1) // 2 * 2, (int(vx.shape[4]) + 1) // 2 * 2
        sig = (int(context.shape[1]), t, h, w, audio_t)
        layout = payload.get("layout")
        if layout is None or layout.signature != sig:
            from comfy.ldm.minimax.model import PackedLayout  # same call as the core forward makes
            layout = PackedLayout(*sig, keyframes=None if image_model else payload.get("keyframes"),
                                  refs=payload.get("refs"))
        c = self._cache
        if c is not None and c[0] is layout and c[1] is payload.get("refs"):
            new = c[2]
        else:
            new, self.rewritten_blocks = rewrite_layout(layout, payload["refs"], h, w, self.mode)
            self._cache = (layout, payload.get("refs"), new)
        if new is layout and payload.get("layout") is layout:
            return executor(*args, **kwargs)
        kwargs = dict(kwargs, minimax_payload=dict(payload, layout=new))
        return executor(*args, **kwargs)


def apply(model, mode):
    """The model with the wrapper installed (mode off: the model unchanged, same object)."""
    if mode not in MODES:
        raise ValueError("ref_rope_phase must be one of {}, got {!r}".format(MODES, mode))
    if mode == "off":
        return model
    m = model.clone()
    wrapper = RefRopePhase(mode)
    m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, wrapper)
    try:
        cb = getattr(comfy.patcher_extension, "CallbacksMP", None)
        if cb is not None and hasattr(m, "add_callback_with_key"):
            m.add_callback_with_key(cb.ON_CLEANUP, WRAPPER_KEY + "_cleanup", lambda *a, **kw: wrapper.clear_cache())
    except Exception:  # noqa: BLE001 - standalone / mock models
        pass
    return m
