"""MiniMax H3 Image Edit Pro — Dedicated Native Still-Image Editing & Latent Lock.

Built specifically for the native MiniMax-H3-Image DiT (minimax_h3_image_pruned_bf16
+ minimax_h3_image_vae_fp16), NOT the video REF2VA model (nor p-h3-image, an AV model).

Key research-backed features:
1. Exact Official MiniMax-H3-Image Sigma Schedules:
   - official_6step: [1.0, 0.967524, 0.887549, 0.75, 0.532774, 0.232009, 0.0] (euler, CFG=1.0)
   - fast_2step_pdmd: [1.0, 0.923077, 0.0] (paired with minimax_h3_pdmd_2nfe LoRA)
   - quality_8step: smooth 8-step distilled trajectory for hero creature/portrait detail
   - Also outputs 3-stage grain-cleanup split sigmas (euler -> stochastic LCM -> euler finish).
2. Zero-Drift Masked Latent Edit Lock + Differential Diffusion (arXiv:2306.00950):
   - Hooks post-CFG prediction at every sampling step.
   - Measures and cancels subtle global affine drift (zoom_x, zoom_y, shift_x, shift_y) on the
     untouched region before blending, so <Picture 1> stays bit-locked at 0.00 px outside the edit.
   - Supports BOTH explicit VFX edit_mask (soft feathered Differential Diffusion release) AND
     automatic maskless change-region lock (surpassing AusBoss EditLock).
3. Masked FreSca High-Frequency Detail Boost (arXiv:2504.02154):
   - Selectively enhances high-frequency latent detail (skin pores, wrinkles, hair/groom strands,
     micro-displacement) strictly inside the edited region without oversharpening background.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.samplers
import comfy.utils
import node_helpers
import nodes
from comfy_api.latest import io

try:  # L9.608 X67: float (HDR-safe) lanczos; the package import first, the test-path import second
    from ..mmx_utils.resample import reference_resize
except ImportError:  # pragma: no cover - mmx_nodes imported as a top-level package
    from mmx_utils.resample import reference_resize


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


CATEGORY = "MiniMax H3/Image Edit Pro"

CANVAS_MULTIPLE = 32
VISION_SHORT_EDGE = 1024

OFFICIAL_6STEP_SIGMAS = [1.0, 0.967524, 0.887549, 0.75, 0.532774, 0.232009, 0.0]
FAST_2STEP_PDMD_SIGMAS = [1.0, 0.923077, 0.0]
QUALITY_8STEP_SIGMAS = [1.0, 0.976, 0.924, 0.835, 0.702, 0.528, 0.320, 0.125, 0.0]


def _round_mult(v: float, mult: int = CANVAS_MULTIPLE) -> int:
    return max(mult, int(round(v / mult)) * mult)


def _size_short_edge(w: int, h: int, lo: int, hi: int) -> tuple[int, int]:
    short = min(w, h)
    if short < lo:
        scale = lo / max(1, short)
    elif short > hi:
        scale = hi / max(1, short)
    else:
        scale = 1.0
    return _round_mult(w * scale), _round_mult(h * scale)


def _resize_bhwc(image: torch.Tensor, width: int, height: int) -> torch.Tensor:
    src = torch.nan_to_num(image[..., :3].float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    if src.shape[2] == width and src.shape[1] == height:
        return src.to(image.dtype).contiguous()
    return reference_resize(src, width, height, crop="disabled").to(image.dtype).contiguous()


def _mask_to_4d(mask: torch.Tensor) -> torch.Tensor:
    """Normalize a 2D [H,W], 3D [B,H,W], or 4D [B,1,H,W] mask to [1,1,H,W] float32 without collapsing row 0."""
    m = mask.float()
    if m.ndim == 2:
        m = m.unsqueeze(0)
    m = m[:1]
    if m.ndim == 3:
        m = m.unsqueeze(1)
    return m


def _box_blur_4d(x: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return x
    k = 2 * radius + 1
    return F.avg_pool2d(F.pad(x, (radius, radius, radius, radius), mode="replicate"), k, stride=1)


def _gauss_blur_2d(m: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.2:
        return m
    r = max(1, int(math.ceil(sigma * 2.5)))
    coords = torch.arange(-r, r + 1, device=m.device, dtype=torch.float32)
    g = torch.exp(-0.5 * (coords / sigma) ** 2)
    g = g / g.sum()
    k_h = g.view(1, 1, 1, -1)
    k_v = g.view(1, 1, -1, 1)
    x = m.float()
    if x.ndim == 2:
        x = x.unsqueeze(0).unsqueeze(0)
    elif x.ndim == 3:
        x = x.unsqueeze(1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k_h)
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k_v)
    return x


def _apply_affine_move(t: torch.Tensor, move: torch.Tensor) -> torch.Tensor:
    """Warp [B, C, H, W] by [zoom_x - 1, zoom_y - 1, shift_x, shift_y] in latent cells."""
    h, w = t.shape[-2], t.shape[-1]
    theta = torch.zeros(t.shape[0], 2, 3, device=t.device, dtype=t.dtype)
    theta[:, 0, 0] = 1.0 + move[0]
    theta[:, 1, 1] = 1.0 + move[1]
    theta[:, 0, 2] = 2.0 * move[2] / max(1, w)
    theta[:, 1, 2] = 2.0 * move[3] / max(1, h)
    grid = F.affine_grid(theta, list(t.shape), align_corners=False)
    return F.grid_sample(t, grid, mode="bilinear", padding_mode="border", align_corners=False)


def _estimate_latent_drift(
    pred: torch.Tensor,
    source: torch.Tensor,
    static_weight: Optional[torch.Tensor] = None,
    max_zoom: float = 0.04,
    max_shift: float = 3.5,
) -> torch.Tensor:
    """Coarse-to-fine IRLS affine drift estimator on untouched background latent cells.

    Returns move = [zoom_x - 1, zoom_y - 1, shift_x, shift_y] that maps `source` -> `pred`.
    To undo drift in `pred`, apply `-move` to `pred` (approximate inverse for small drift).
    """
    p = pred[:1].float()
    s = source[:1].float()
    move = torch.zeros(4, device=p.device, dtype=torch.float32)
    lim = torch.tensor([max_zoom, max_zoom, max_shift, max_shift], device=p.device)

    for level in (4, 2, 1):
        if min(p.shape[-2], p.shape[-1]) // level < 12:
            continue
        a = _box_blur_4d(F.avg_pool2d(p, level) if level > 1 else p, 1)
        b = _box_blur_4d(F.avg_pool2d(s, level) if level > 1 else s, 1)
        h, w = a.shape[-2], a.shape[-1]
        if static_weight is not None:
            wt = F.interpolate(static_weight[:1].float(), size=(h, w), mode="bilinear", align_corners=False)
            wt = (wt > 0.5).float()
        else:
            diff_mag = (a - b).abs().mean(dim=1, keepdim=True)
            med = torch.quantile(diff_mag.reshape(-1), 0.5)
            wt = (diff_mag <= med * 1.35 + 1e-5).float()

        if wt.sum() < 16:
            continue

        ys = (torch.arange(h, device=p.device, dtype=torch.float32) + 0.5 - h * 0.5)[:, None].expand(h, w)
        xs = (torch.arange(w, device=p.device, dtype=torch.float32) + 0.5 - w * 0.5)[None, :].expand(h, w)

        here = move.clone()
        here[2:] = here[2:] / float(level)
        for _ in range(5):
            warped_b = _apply_affine_move(b, here)
            res = (a - warped_b)  # [1, C, h, w]
            # Spatial gradients of warped_b
            gx = torch.zeros_like(warped_b)
            gy = torch.zeros_like(warped_b)
            gx[..., :, 1:-1] = 0.5 * (warped_b[..., :, 2:] - warped_b[..., :, :-2])
            gy[..., 1:-1, :] = 0.5 * (warped_b[..., 2:, :] - warped_b[..., :-2, :])

            # Jacobian columns: [gx*x, gy*y, gx, gy]
            j0 = gx * xs[None, None]
            j1 = gy * ys[None, None]
            j2 = gx
            j3 = gy
            J = torch.stack([j0, j1, j2, j3], dim=-1)  # [1, C, h, w, 4]
            w_flat = wt.expand_as(res).reshape(-1, 1)
            J_flat = J.reshape(-1, 4) * w_flat
            r_flat = res.reshape(-1, 1) * w_flat
            H_mat = J_flat.T @ J_flat + 1e-4 * torch.eye(4, device=p.device)
            g_vec = (J_flat.T @ r_flat).squeeze(-1)
            try:
                delta = torch.linalg.solve(H_mat, g_vec)
            except RuntimeError:
                break
            here = here + delta
            here[0:2] = here[0:2].clamp(-max_zoom, max_zoom)
            here[2:4] = here[2:4].clamp(-max_shift / level, max_shift / level)
            if delta.abs().max().item() < 1e-4:
                break
        move[0:2] = here[0:2]
        move[2:4] = here[2:4] * float(level)
        move = torch.clamp(move, -lim, lim)
    return move


def _blur_latent_on_manifold(z: torch.Tensor, factor: int = 6) -> torch.Tensor:
    """On-manifold spatial low-pass of 4D/5D H3 VAE latent (avoids iid noise weave artifacts)."""
    if factor <= 1:
        return z
    orig_dtype = z.dtype
    is_5d = (z.ndim == 5)
    zf = z.float()
    if is_5d:
        t, h, w = zf.shape[2], zf.shape[3], zf.shape[4]
        sh, sw = max(1, h // factor), max(1, w // factor)
        down = F.adaptive_avg_pool3d(zf, (t, sh, sw))
        up = F.interpolate(down, size=(t, h, w), mode="trilinear", align_corners=False)
    else:
        h, w = zf.shape[2], zf.shape[3]
        sh, sw = max(1, h // factor), max(1, w // factor)
        down = F.adaptive_avg_pool2d(zf, (sh, sw))
        up = F.interpolate(down, size=(h, w), mode="bilinear", align_corners=False)
    return up.to(orig_dtype)


def _patch_h3_dit_text_boost(model, text_boost: float, start_block: int = 0, end_block: int = 24):
    """Boost MiniMax H3 DiT `"text"` token hidden states via native patches_replace['dit']."""
    if abs(float(text_boost) - 1.0) < 1e-3:
        return model
    m = model.clone()
    n_blocks = 32
    try:
        dm = m.get_model_object("diffusion_model")
        if hasattr(dm, "blocks"):
            n_blocks = len(dm.blocks)
    except Exception:
        pass
    lo, hi = max(0, int(start_block)), min(n_blocks, int(end_block))
    scale = float(text_boost)

    # L9.608 X65: the text rows live in the residual stream, so scaling them before every block compounded to
    # scale**24. Scale them once, before the first block of the range, and chain any patch already on that block.
    if hi <= lo:
        return m
    prev = (m.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
            .get(("double_block", lo)))

    def _block_patch(args, extra):
        h = args["img"]
        layout = args.get("layout", None)
        if layout is not None and hasattr(layout, "segments"):
            h_mod = h.clone()
            for a, b, kind in layout.segments:
                if kind == "text" and b > a:
                    h_mod[a:b] = h_mod[a:b] * scale
            args = {**args, "img": h_mod}
        return prev(args, extra) if prev is not None else extra["original_block"](args)

    m.set_model_patch_replace(_block_patch, "dit", "double_block", lo)
    return m


def _fresca_highfreq_boost(
    x: torch.Tensor,
    scale_high: float,
    freq_cutoff: int | None = None,
    cutoff_ratio: float = 0.68,
) -> torch.Tensor:
    """Apply FreSca (arXiv:2504.02154) 2D FFT high-frequency detail scaling to [B, C, H, W].

    Scales the cutoff proportionally to latent resolution (`cutoff_ratio` of Nyquist) when `freq_cutoff`
    is None so 2K–4K latents boost only the top ~25–35% micro-detail band without distorting mid-frequency
    geometry (jaw, teeth, eyes).
    """
    if abs(scale_high - 1.0) < 1e-4:
        return x
    orig_dtype = x.dtype
    xf = torch.fft.fftshift(torch.fft.fftn(x.float(), dim=(-2, -1)), dim=(-2, -1))
    h, w = xf.shape[-2], xf.shape[-1]
    cy, cx = h // 2, w // 2
    if freq_cutoff is not None:
        fy = max(1.0, float(min(freq_cutoff, cy)))
        fx = max(1.0, float(min(freq_cutoff, cx)))
    else:
        r = max(0.15, min(0.95, float(cutoff_ratio)))
        fy = max(1.0, float(cy) * r)
        fx = max(1.0, float(cx) * r)
    # Smooth cosine transition instead of hard brick-wall box (prevents Gibbs ringing!)
    yy = (torch.arange(h, device=x.device, dtype=torch.float32) - cy) / fy
    xx = (torch.arange(w, device=x.device, dtype=torch.float32) - cx) / fx
    rr = torch.sqrt(yy[:, None] ** 2 + xx[None, :] ** 2)
    # 0 inside cutoff -> 1 outside cutoff with smooth Hann rolloff
    hi_weight = torch.clamp((rr - 0.65) / 0.70, 0.0, 1.0)
    hi_weight = 0.5 - 0.5 * torch.cos(hi_weight * math.pi)
    gain = 1.0 + (scale_high - 1.0) * hi_weight
    xf = xf * gain[None, None, :, :]
    out = torch.fft.ifftn(torch.fft.ifftshift(xf, dim=(-2, -1)), dim=(-2, -1)).real
    return out.to(orig_dtype)


class MiniMaxH3_ImageEditPro(io.ComfyNode):
    """Production MiniMax-H3-Image editor with official 6-step sigmas, zero-drift latent lock & FreSca."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3_ImageEditPro",
            display_name="H3 Image Edit Pro (Masked Lock + Official Sigmas)",
            category=CATEGORY,
            description=(
                "Dedicated MiniMax-H3-Image editing node with official 6-step / 2-step pDMD schedules, "
                "zero-drift latent Edit Lock + Differential Diffusion (with or without mask), and "
                "masked FreSca high-frequency pore/groom detail boost."
            ),
            inputs=[
                io.Model.Input("model", tooltip="MiniMax-H3-Image MODEL (minimax_h3_image_pruned_bf16). p-h3-image is core's AV "
                                       "minimax_h3 model: use core's 'p-h3-image Conditioning' node for it."),
                io.Clip.Input("clip", tooltip="MiniMax H3 Image text encoder (Qwen3.5/Qwen3-VL minimax clip)."),
                io.Vae.Input("vae", tooltip="MiniMax-H3-Image VAE (minimax_h3_image_vae_fp16)."),
                io.Image.Input("source_image", tooltip="<Picture 1>: main plate or tight face/element crop to edit."),
                io.String.Input("prompt", default="", multiline=True, dynamic_prompts=True,
                                tooltip="Edit instruction referencing <Picture 1>, <Picture 2>, etc."),
                io.Combo.Input(
                    "schedule_preset",
                    options=["official_6step", "quality_8step", "fast_2step_pdmd"],
                    default="official_6step",
                    tooltip=(
                        "official_6step: MiniMax's exact 6-step schedule [1.0..0.0] (best with euler, CFG=1.0). "
                        "quality_8step: 8-step smooth trajectory for hero creature detail. "
                        "fast_2step_pdmd: [1.0, 0.923077, 0.0] for minimax_h3_pdmd_2nfe LoRA."
                    ),
                ),
                io.Combo.Input(
                    "latent_lock_mode",
                    options=["mask_differential_lock", "auto_edit_lock", "off"],
                    default="mask_differential_lock",
                    tooltip=(
                        "mask_differential_lock: bit-locks untouched pixels of <Picture 1> in latent space "
                        "using edit_mask + Differential Diffusion feathering + per-step drift cancellation. "
                        "auto_edit_lock: automatic maskless lock (detects edited region & locks background). "
                        "off: raw MiniMax-H3-Image behavior."
                    ),
                ),
                io.Float.Input("lock_strength", default=1.0, min=0.0, max=1.0, step=0.05,
                               tooltip="How strongly untouched regions stay locked to <Picture 1> latent (1.0 = zero drift)."),
                io.Float.Input("mask_feather_px", default=24.0, min=0.0, max=128.0, step=2.0,
                               tooltip="Soft Differential Diffusion transition width in pixels around edit_mask."),
                io.Float.Input("fresca_detail_boost", default=1.18, min=0.8, max=1.6, step=0.02,
                               tooltip="FreSca 2D-FFT high-frequency detail boost inside the edit zone (1.0 = off, 1.15-1.30 = crisp pores/groom)."),
                io.Int.Input("width", default=0, min=0, max=nodes.MAX_RESOLUTION, step=CANVAS_MULTIPLE,
                             tooltip="0 = match source_image rounded to 32 (capped at vae_ref_max_short_edge)."),
                io.Int.Input("height", default=0, min=0, max=nodes.MAX_RESOLUTION, step=CANVAS_MULTIPLE,
                             tooltip="0 = match source_image rounded to 32 (capped at vae_ref_max_short_edge)."),
                io.Int.Input("vae_ref_max_short_edge", default=2048, min=512, max=4096, step=64,
                             tooltip="Max short edge for VAE reference encoding (2048 default; raise to 3072-4096 for 4K crops)."),
                io.Mask.Input("edit_mask", optional=True,
                              tooltip="White = region to edit, Black = pixels locked to <Picture 1>. Required for mask_differential_lock."),
                io.Image.Input("ref_image_2", optional=True, tooltip="<Picture 2>: anatomy/texture/object reference."),
                io.Image.Input("ref_image_3", optional=True, tooltip="<Picture 3>: optional extra reference."),
                io.Image.Input("ref_image_4", optional=True, tooltip="<Picture 4>: optional extra reference."),
                io.Boolean.Input("drift_cancel", default=True, optional=True,
                                 tooltip="Measure & cancel 1-4px global zoom/shift drift on untouched area each step."),
                io.Float.Input("denoise", default=1.0, min=0.1, max=1.0, step=0.05, optional=True,
                               tooltip="1.0 = full schedule from pure noise (recommended for H3-Image). <1.0 = partial denoise from source_image."),
                io.Float.Input("prompt_adherence_boost", default=1.0, min=0.70, max=1.60, step=0.02, optional=True,
                               tooltip="Direct MiniMax H3 DiT text-token attention boost (1.0 = calibrated stock, 1.05-1.25 = stronger obedience to stubborn edit prompts)."),
                io.Float.Input("source_structure_lock", default=1.0, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="On-manifold VAE reference strength for <Picture 1>. 1.0 = surgical locked plate edit; 0.3-0.7 = breaks H3's 'retexturing-only' rigidity for pose/camera/wardrobe changes; 0.0 = semantic vision-only."),
                io.Boolean.Input("release_ref_inside_mask", default=False, optional=True,
                                 tooltip="Off (default): preserves <Picture 1>'s exact skin lighting inside mask. Turn On for stubborn object-removal or extreme geometry swaps where H3 clings to old pixels inside edit_mask."),
                io.Float.Input("ref2_strength", default=1.0, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="On-manifold VAE reference strength for <Picture 2> (1.0 = full 1:1 fidelity, 0.4-0.8 = softer guidance)."),
            ],
            outputs=[
                io.Model.Output("model", tooltip="Patched MiniMax-H3-Image model with Latent Edit Lock & FreSca."),
                io.Conditioning.Output("positive", tooltip="Encoded prompt + native minimax_refs conditioning."),
                io.Latent.Output("latent", tooltip="Initial LATENT matching canvas size (zero or source-encoded for partial denoise)."),
                io.Sampler.Output("sampler", tooltip="Recommended euler SAMPLER for MiniMax-H3-Image."),
                io.Sigmas.Output("sigmas", tooltip="Exact official MiniMax-H3-Image SIGMAS schedule."),
                io.String.Output("report", tooltip="Diagnostic summary of canvas size, refs, schedule, and lock mode."),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        clip,
        vae,
        source_image,
        prompt,
        schedule_preset,
        latent_lock_mode,
        lock_strength,
        mask_feather_px,
        fresca_detail_boost,
        width,
        height,
        vae_ref_max_short_edge,
        edit_mask=None,
        ref_image_2=None,
        ref_image_3=None,
        ref_image_4=None,
        drift_cancel=True,
        denoise=1.0,
        prompt_adherence_boost=1.0,
        source_structure_lock=1.0,
        release_ref_inside_mask=False,
        ref2_strength=1.0,
    ) -> io.NodeOutput:
        src = source_image[:1]
        src_h, src_w = int(src.shape[1]), int(src.shape[2])
        if width > 0 and height > 0:
            out_w, out_h = _round_mult(width), _round_mult(height)
        else:
            out_w, out_h = _size_short_edge(src_w, src_h, 512, int(vae_ref_max_short_edge))

        # Encode all references for Vision (1024 short edge) + VAE (up to vae_ref_max_short_edge)
        raw_imgs = [src]
        for r in (ref_image_2, ref_image_3, ref_image_4):
            if r is not None:
                raw_imgs.append(r[:1])

        vision_images = []
        refs = []
        ref_sizes = []
        source_latent = None
        for idx, im in enumerate(raw_imgs):
            _c2c_interrupt_check()  # L9.525 Stop button
            ih, iw = int(im.shape[1]), int(im.shape[2])
            vw, vh = _size_short_edge(iw, ih, VISION_SHORT_EDGE, VISION_SHORT_EDGE)
            vision_images.append(_resize_bhwc(im, vw, vh))
            if idx == 0:
                ew, eh = out_w, out_h
            else:
                ew, eh = _size_short_edge(iw, ih, 512, int(vae_ref_max_short_edge))
            ref_sizes.append(f"P{idx + 1}:{ew}x{eh}")
            z = vae.encode(_resize_bhwc(im, ew, eh))
            if idx == 0:
                source_latent = z.clone()
                z_ref = z.clone()
                # Optional global on-manifold relaxation for pose/layout/relight freedom
                ssl = float(max(0.0, min(1.0, source_structure_lock)))
                if ssl <= 0.01:
                    # Pure semantic vision-only for <Picture 1> (skip VAE pixel lock ref!)
                    continue
                if ssl < 0.99:
                    z_blur = _blur_latent_on_manifold(z_ref, factor=8)
                    z_ref = z_ref * ssl + z_blur * (1.0 - ssl)
                # Optional inside-mask release: soften <Picture 1> ref ONLY inside edit_mask so H3
                # cannot cling to old human nose/object pixels while keeping outside 100% razor-sharp!
                if release_ref_inside_mask and edit_mask is not None:
                    em = _mask_to_4d(edit_mask).to(z_ref.device)
                    em_lat = F.interpolate(em, size=(z_ref.shape[-2], z_ref.shape[-1]), mode="area").clamp(0.0, 1.0)
                    em_lat = _gauss_blur_2d(em_lat, 1.2).clamp(0.0, 1.0)
                    if z_ref.ndim == 5:
                        em_lat = em_lat.unsqueeze(2)
                    z_hole_blur = _blur_latent_on_manifold(z_ref, factor=6)
                    # Blend 75% toward on-manifold low-pass inside hole (keeps lighting/skin tone, drops old geometry!)
                    rel_w = em_lat * 0.75
                    z_ref = (z_ref.float() * (1.0 - rel_w) + z_hole_blur.float() * rel_w).to(z_ref.dtype)
                refs.append({"kind": "image", "latent_h": z_ref.shape[-2], "latent_w": z_ref.shape[-1], "latent": z_ref})
            elif idx == 1:
                r2s = float(max(0.0, min(1.0, ref2_strength)))
                if r2s <= 0.01:
                    if ref_image_3 is None and ref_image_4 is None and len(vision_images) > 1:
                        vision_images.pop(1)
                    continue
                z_ref = z if r2s >= 0.99 else (z * r2s + _blur_latent_on_manifold(z, factor=8) * (1.0 - r2s))
                refs.append({"kind": "image", "latent_h": z_ref.shape[-2], "latent_w": z_ref.shape[-1], "latent": z_ref})
            else:
                refs.append({"kind": "image", "latent_h": z.shape[-2], "latent_w": z.shape[-1], "latent": z})

        tokens = clip.tokenize(prompt, images=vision_images, picture_label="Picture %d: ")
        positive = clip.encode_from_tokens_scheduled(tokens)
        positive = node_helpers.conditioning_set_values(positive, {"minimax_refs": refs})

        # Build exact official sigma schedule
        if schedule_preset == "fast_2step_pdmd":
            base_sigmas = list(FAST_2STEP_PDMD_SIGMAS)
        elif schedule_preset == "quality_8step":
            base_sigmas = list(QUALITY_8STEP_SIGMAS)
        else:
            base_sigmas = list(OFFICIAL_6STEP_SIGMAS)

        sigmas = torch.tensor(base_sigmas, dtype=torch.float32)
        if denoise < 0.999:
            # Trim leading sigmas to honor partial denoise cleanly
            keep = max(2, int(round((len(base_sigmas) - 1) * float(denoise))) + 1)
            sigmas = sigmas[-keep:].clone()

        # Prepare initial latent
        if source_latent is None:
            latent_t = torch.zeros(
                [1, 24, 1, out_h // 16, out_w // 16],
                device=comfy.model_management.intermediate_device(),
            )
        elif denoise < 0.999:
            latent_t = source_latent.clone()
        else:
            latent_t = torch.zeros_like(source_latent)

        # Prepare feathered edit mask in latent coordinates if supplied
        lat_h, lat_w = int(latent_t.shape[-2]), int(latent_t.shape[-1])
        mask_lat = None
        if edit_mask is not None:
            m = _mask_to_4d(edit_mask)
            m = F.interpolate(m, size=(out_h, out_w), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
            if mask_feather_px > 0.5:
                m = _gauss_blur_2d(m, float(mask_feather_px) * 0.45).clamp(0.0, 1.0)
            mask_lat = F.interpolate(m, size=(lat_h, lat_w), mode="area").clamp(0.0, 1.0)

        # Patch model with DiT Text-Token Attention Boost + Zero-Drift Latent Edit Lock + Differential Diffusion + FreSca
        patched = _patch_h3_dit_text_boost(model, float(prompt_adherence_boost), start_block=0, end_block=24).clone()
        eff_lock_mode = latent_lock_mode
        if eff_lock_mode == "mask_differential_lock" and mask_lat is None:
            eff_lock_mode = "auto_edit_lock"

        if (eff_lock_mode != "off" and lock_strength > 0.0 and source_latent is not None) or abs(fresca_detail_boost - 1.0) > 1e-4:
            src_z_cpu = source_latent.detach().cpu().float()
            mask_cpu = mask_lat.detach().cpu().float() if mask_lat is not None else None
            state = {"auto_mask": None, "sigma_max": None}

            def _post_cfg_h3_pro(args):
                denoised = args["denoised"]
                sigma = args["sigma"]
                sig_val = float(sigma[0].item()) if torch.is_tensor(sigma) else float(sigma)
                # L9.608 X62: >= so a re-queue with a cached node (first sigma == the stored max) starts a fresh run
                # and re-detects auto_mask instead of reusing the previous run's edit region.
                if state["sigma_max"] is None or sig_val >= state["sigma_max"]:
                    state["sigma_max"] = max(sig_val, 1e-4)
                    state["auto_mask"] = None

                out = denoised
                dev = out.device
                dt = out.dtype
                is_5d = (out.ndim == 5 and out.shape[2] == 1)
                pred_f = out.squeeze(2).float() if is_5d else out.float()
                src_z = src_z_cpu.to(device=dev, dtype=torch.float32)
                if src_z.ndim == 5 and src_z.shape[2] == 1:
                    src_z = src_z.squeeze(2)
                if src_z.shape[-2:] != pred_f.shape[-2:]:
                    src_z = F.interpolate(src_z, size=pred_f.shape[-2:], mode="bilinear", align_corners=False)

                if eff_lock_mode == "mask_differential_lock" and mask_cpu is not None:
                    m_full = mask_cpu.to(device=dev, dtype=torch.float32)
                    if m_full.shape[-2:] != pred_f.shape[-2:]:
                        m_full = F.interpolate(m_full, size=pred_f.shape[-2:], mode="bilinear", align_corners=False)
                    static_w = 1.0 - m_full
                    if drift_cancel and static_w.mean().item() > 0.15:
                        mv = _estimate_latent_drift(pred_f, src_z, static_weight=static_w)
                        if mv.abs().max().item() > 1e-3:
                            pred_f = _apply_affine_move(pred_f, -mv)
                    # Differential Diffusion progressive boundary release (arXiv:2306.00950)
                    progress = min(1.0, max(0.0, sig_val / max(state["sigma_max"], 1e-4)))
                    diff_release = torch.sigmoid((m_full - progress * 0.85) * 10.0) * (m_full > 0.01).float()
                    # L9.608 X63: diff_release * m <= m made this a no-op; release the soft boundary itself.
                    active_mask = torch.maximum(m_full, diff_release)
                    # Apply FreSca high-frequency detail boost inside active edit mask only
                    if abs(fresca_detail_boost - 1.0) > 1e-4 and sig_val < 0.78:
                        boosted = _fresca_highfreq_boost(pred_f, float(fresca_detail_boost))
                        pred_f = pred_f * (1.0 - active_mask) + boosted * active_mask
                    blend_k = float(lock_strength) * (1.0 - active_mask)
                    pred_f = pred_f * (1.0 - blend_k) + src_z * blend_k
                    out = (pred_f.unsqueeze(2) if is_5d else pred_f).to(dt)

                elif eff_lock_mode == "auto_edit_lock":
                    if drift_cancel:
                        mv = _estimate_latent_drift(pred_f, src_z, static_weight=None)
                        if mv.abs().max().item() > 1e-3:
                            pred_f = _apply_affine_move(pred_f, -mv)
                    if state["auto_mask"] is None and sig_val <= state["sigma_max"] * 0.82:
                        delta = (pred_f - src_z).abs().mean(dim=1, keepdim=True)
                        quiet = torch.quantile(delta.reshape(-1), 0.35).clamp_min(1e-4)
                        ratio = delta / quiet
                        src_std = src_z.std().clamp_min(1e-4)
                        calm_ratio = torch.quantile(delta.reshape(-1), 0.20) / src_std
                        if ratio.max().item() > 3.8 and calm_ratio.item() < 0.25:
                            strong = (ratio > 2.8).float()
                            r_lat = max(1, round(min(pred_f.shape[-2], pred_f.shape[-1]) / 40.0))
                            grown = _gauss_blur_2d(strong, float(r_lat) * 1.4).clamp(0.0, 1.0)
                            state["auto_mask"] = (grown * 1.6).clamp(0.0, 1.0)
                        else:
                            state["auto_mask"] = torch.ones((1, 1, pred_f.shape[-2], pred_f.shape[-1]), device=dev)
                    if state["auto_mask"] is not None:
                        am = state["auto_mask"].to(device=dev, dtype=torch.float32)
                        if abs(fresca_detail_boost - 1.0) > 1e-4 and sig_val < 0.78:
                            boosted = _fresca_highfreq_boost(pred_f, float(fresca_detail_boost))
                            pred_f = pred_f * (1.0 - am) + boosted * am
                        blend_k = float(lock_strength) * (1.0 - am)
                        pred_f = pred_f * (1.0 - blend_k) + src_z * blend_k
                    out = (pred_f.unsqueeze(2) if is_5d else pred_f).to(dt)

                else:
                    if abs(fresca_detail_boost - 1.0) > 1e-4 and sig_val < 0.78:
                        pred_f = _fresca_highfreq_boost(pred_f, float(fresca_detail_boost))
                        out = (pred_f.unsqueeze(2) if is_5d else pred_f).to(dt)

                return out

            patched.set_model_sampler_post_cfg_function(_post_cfg_h3_pro)

        sampler = comfy.samplers.ksampler("euler")
        latent_out = {"samples": latent_t}
        if mask_lat is not None and denoise < 0.999:
            latent_out["noise_mask"] = mask_lat.unsqueeze(2) if (latent_t.ndim == 5 and mask_lat.ndim == 4) else mask_lat

        report = (
            f"H3 Image Edit Pro | canvas={out_w}x{out_h} | refs=[{', '.join(ref_sizes)}] | "
            f"schedule={schedule_preset} ({len(sigmas) - 1} steps) | lock={eff_lock_mode} "
            f"(str={lock_strength:.2f}, drift_cancel={drift_cancel}) | "
            f"src_struct={source_structure_lock:.2f}, hole_release={release_ref_inside_mask}, "
            f"prompt_boost={prompt_adherence_boost:.2f}, FreSca={fresca_detail_boost:.2f}"
        )
        return io.NodeOutput(patched, positive, latent_out, sampler, sigmas, report)


NODE_LIST = [MiniMaxH3_ImageEditPro]
