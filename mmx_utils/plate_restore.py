# Plate restore / uncrop composite maths (linear colour, masked registration).

from __future__ import annotations

from mmx_utils.interrupt_check import check as _c2c_check_interrupt
import math
from typing import Any, Callable

import torch
import torch.nn.functional as F

from .temporal import centred_window
from .color_space import is_scene_linear, linear_luma, linear_to_srgb, srgb_to_linear
from .drift_qc import inject_pixel_shift
from .feather_composite import gaussian_blur_mask, mask_confined_blend
from .registration import masked_ncc_shift

_RING_MIN_FRAC = 0.01
_AFFINE_COND_MAX = 1e3
_TEMPORAL_WINDOW = 5


def border_ramp_alpha(
    h: int,
    w: int,
    x: int,
    y: int,
    img_h: int,
    img_w: int,
    feather: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Feather ramp [h,w] in crop space (1 in interior, 0 at crop edges touching frame edge; C2 quintic smoothstep)."""
    alpha = torch.ones(h, w, dtype=dtype, device=device)
    fx, fy = min(feather, w // 2), min(feather, h // 2)
    if fy > 0:
        t = torch.linspace(0, 1, fy + 2, dtype=dtype, device=device)[1:-1]
        ramp = t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
        if y > 0:
            alpha[:fy, :] *= ramp[:, None]
        if y + h < img_h:
            alpha[h - fy :, :] *= ramp.flip(0)[:, None]
    if fx > 0:
        t = torch.linspace(0, 1, fx + 2, dtype=dtype, device=device)[1:-1]
        ramp = t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
        if x > 0:
            alpha[:, :fx] *= ramp[None, :]
        if x + w < img_w:
            alpha[:, w - fx :] *= ramp.flip(0)[None, :]
    return alpha


def linear_alpha_blend(plate: torch.Tensor, top: torch.Tensor, alpha: torch.Tensor,
                       scene_linear: bool | None = None) -> torch.Tensor:
    """Linear-light alpha composite, bit-exact at alpha <= 0 and alpha >= 1.

    ``scene_linear``: True = the images already hold linear light (HDR), mix them as they are; False = sRGB, decode
    first. None = decide from these images; a caller that works frame by frame decides once per clip instead."""
    if scene_linear is None:
        scene_linear = is_scene_linear(plate, top)
    a = alpha.float()
    if a.ndim == plate.ndim - 1:
        a = a.unsqueeze(-1)
    a = a.clamp(0.0, 1.0)
    p = plate.float()
    t = top.to(device=plate.device, dtype=torch.float32)
    c = min(p.shape[-1], t.shape[-1])
    out = p.clone()
    rgb_c = min(3, c)
    p_rgb = p[..., :rgb_c]
    t_rgb = t[..., :rgb_c]
    p_mask = a <= 1e-6
    t_mask = a >= 1.0 - 1e-6
    if rgb_c == 3 and not scene_linear and plate.device.type == "cpu":
        out[..., :rgb_c] = torch.where(p_mask, p_rgb, t_rgb)
        mid = (~p_mask & ~t_mask)[..., 0]
        if bool(mid.any()):
            am = a[..., 0][mid].unsqueeze(-1)
            out[..., :rgb_c][mid] = linear_to_srgb(
                srgb_to_linear(t_rgb[mid]) * am + srgb_to_linear(p_rgb[mid]) * (1.0 - am)
            )
    elif rgb_c == 3 and not scene_linear:
        blended_rgb = linear_to_srgb(srgb_to_linear(t_rgb) * a + srgb_to_linear(p_rgb) * (1.0 - a))
        out[..., :rgb_c] = torch.where(p_mask, p_rgb, torch.where(t_mask, t_rgb, blended_rgb))
    else:
        blended_rgb = t_rgb * a + p_rgb * (1.0 - a)
        out[..., :rgb_c] = torch.where(p_mask, p_rgb, torch.where(t_mask, t_rgb, blended_rgb))
    if c > 3:
        p_ex = p[..., 3:c]
        t_ex = t[..., 3:c]
        out[..., 3:c] = torch.where(p_mask, p_ex, torch.where(t_mask, t_ex, t_ex * a + p_ex * (1.0 - a)))
    return out.to(dtype=plate.dtype)


_EVIDENCE_INSET_PX = 2
_SHIFT_DEADBAND_PX = 0.01
_AFFINE_MAX_SAMPLES = 200_000


VAE_STRIDE = 16


def vae_kept_size(w: int, h: int, stride: int = VAE_STRIDE) -> tuple[int, int, int, int]:
    """(kept_w, kept_h, left, top): what core's VAE encode keeps of a w x h frame (comfy/sd.py vae_encode_crop_pixels:
    each side centre-cropped to a multiple of ``stride``, the odd pixel going to the right / bottom)."""
    w, h, s = int(w), int(h), int(stride)
    return w // s * s, h // s * s, (w % s) // 2, (h % s) // 2


def expected_crop_size(box: dict, default_w: int, default_h: int) -> tuple[int, int]:
    """The size Subject Crop emitted for ``box`` (its ``metadata.mmx_crop_size``), else the box's own size."""
    meta = box.get("metadata") if isinstance(box, dict) else None
    size = meta.get("mmx_crop_size") if isinstance(meta, dict) else None
    if isinstance(size, (list, tuple)) and len(size) == 2:
        try:
            return int(size[0]), int(size[1])
        except (TypeError, ValueError):
            pass
    return int(default_w), int(default_h)


def recover_vae_crop(crop: torch.Tensor, expected_w: int, expected_h: int, fill: torch.Tensor | Callable[[], torch.Tensor],
                     stride: int = VAE_STRIDE) -> tuple[torch.Tensor, list[int]]:
    """Put back what the H3 VAE silently cut (zero-offset plan, Z1).

    Core's video VAE centre-crops each side of its input to a multiple of 16 before encoding, so a crop that was not
    on that grid decodes SMALLER and shifted by up to 7 px. Stretching it back into the plate box was a 5 px offset
    (measured). When ``crop`` [h, w, C] is exactly what the VAE keeps of an ``expected_w`` x ``expected_h`` crop, it is
    placed at core's offset inside ``fill`` (the plate at the crop's geometry, [expected_h, expected_w, C]) and the
    margins come from the plate. Returns (crop at the expected size, [left, top, right, bottom] margins restored);
    any other size is returned unchanged with zero margins.
    """
    ch, cw = int(crop.shape[0]), int(crop.shape[1])
    kw, kh, left, top = vae_kept_size(expected_w, expected_h, stride)
    if (cw, ch) == (int(expected_w), int(expected_h)) or (cw, ch) != (kw, kh):
        return crop, [0, 0, 0, 0]
    base = fill() if callable(fill) else fill
    if tuple(base.shape[:2]) != (int(expected_h), int(expected_w)):
        raise ValueError(f"recover_vae_crop: fill is {tuple(base.shape[:2])}, expected {(expected_h, expected_w)}")
    out = base[..., : crop.shape[-1]].to(device=crop.device, dtype=crop.dtype).clone()
    out[top:top + kh, left:left + kw, :] = crop
    return out, [left, top, int(expected_w) - kw - left, int(expected_h) - kh - top]


def interior_mask(h: int, w: int) -> torch.Tensor:
    """Where inside the crop a pixel may be used as EVIDENCE: everywhere but a
    thin inset from the crop border.

    This used to also exclude the whole border-feather band, which confused
    compositing with measurement. The feather band matters for BLENDING the
    result back; for measuring offset and colour, the generated crop and the
    plate are both fully valid there - and it is the best background evidence
    the crop has, since the subject sits in the middle. On a 64 px crop,
    grow_px=8 plus a 12 px band per side left zero ring pixels, so
    registration and colour silently never ran.

    The 2 px inset only keeps resampling edge effects (the crop was resized
    on the way in) out of the fit.
    """
    m = torch.zeros(h, w, dtype=torch.float32)
    i = _EVIDENCE_INSET_PX
    if h > 2 * i and w > 2 * i:
        m[i : h - i, i : w - i] = 1.0
    return m


def paste_crop_with_feather(
    frame: torch.Tensor,
    crop: torch.Tensor,
    x: int,
    y: int,
    w: int,
    h: int,
    feather: int,
    img_h: int,
    img_w: int,
    cropped_mask: torch.Tensor | None = None,
    scene_linear: bool | None = None,
) -> torch.Tensor:
    """Paste *crop* into *frame* at (x,y) with SubjectUncrop feather semantics.

    *crop* must already be resized to (h, w). Returns a new frame tensor.
    """
    out = frame.clone()
    alpha = border_ramp_alpha(h, w, x, y, img_h, img_w, feather, device=out.device, dtype=out.dtype)
    if cropped_mask is not None:
        alpha = alpha * cropped_mask.clamp(0.0, 1.0).to(dtype=out.dtype, device=out.device)
    region = out[y : y + h, x : x + w, :]
    out[y : y + h, x : x + w, :] = linear_alpha_blend(region, crop, alpha, scene_linear)
    return out


def uncrop_paste_frames(
    cropped_images: torch.Tensor,
    original_images: torch.Tensor,
    boxes: list[dict[str, float | int]],
    feather: int,
    cropped_masks: torch.Tensor | None = None,
    *,
    resize_image,
    resize_mask,
) -> torch.Tensor:
    """Batch uncrop paste (SubjectUncrop body)."""
    img_h, img_w = original_images.shape[1], original_images.shape[2]
    out = original_images.clone()
    scene_linear = is_scene_linear(original_images, cropped_images)
    for i, b in enumerate(boxes):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        x, y, w, h = (int(round(b[k])) for k in ("x", "y", "width", "height"))
        crop = resize_image(cropped_images[i], w, h)
        m = resize_mask(cropped_masks[i], w, h) if cropped_masks is not None else None
        out[i] = paste_crop_with_feather(
            out[i], crop, x, y, w, h, feather, img_h, img_w, cropped_mask=m,
            scene_linear=scene_linear,
        )
    return out


def _rect_morph_cv2(mask: torch.Tensor, px: int, erode: bool):
    """CPU fast path (A24 L9.165, measured): OpenCV's dilate / erode with a (2px+1) square and a -inf / +inf border
    is the same maximum / minimum as the separable max-pool pair below, bit for bit, and far faster than torch's
    O(kernel) CPU max-pool (2.0 s per 1080p frame at px=16). None when it does not apply (GPU, 2-D float only)."""
    if mask.device.type != "cpu" or mask.ndim != 2 or not mask.is_floating_point():
        return None
    try:
        import cv2
        import numpy as np
    except Exception:  # noqa: BLE001 - OpenCV is optional: the torch path is the reference
        return None
    k = np.ones((2 * int(px) + 1, 2 * int(px) + 1), np.uint8)
    arr = mask.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()  # never .numpy() off-CPU
    if erode:
        out = cv2.erode(arr, k, borderType=cv2.BORDER_CONSTANT, borderValue=float("inf"))
    else:
        out = cv2.dilate(arr, k, borderType=cv2.BORDER_CONSTANT, borderValue=-float("inf"))
    return torch.from_numpy(out).to(device=mask.device, dtype=mask.dtype)


def _grow_mask(mask: torch.Tensor, px: int) -> torch.Tensor:
    """Dilate by px with a square element - ONE pooling pass.

    `px` iterated 3x3 max-pools compose to exactly a (2px+1) square, so a
    single pool gives the identical result. The loop took 1.3 s per call on a
    2 MP crop.
    """
    if px <= 0:
        return mask
    fast = _rect_morph_cv2(mask, px, erode=False)
    if fast is not None:
        return fast
    k = 2 * int(px) + 1
    x = mask.unsqueeze(0).unsqueeze(0)
    x = F.max_pool2d(x, kernel_size=(1, k), stride=1, padding=(0, px))
    x = F.max_pool2d(x, kernel_size=(k, 1), stride=1, padding=(px, 0))
    return x[0, 0]


def _erode_mask(mask: torch.Tensor, px: int) -> torch.Tensor:
    if px <= 0:
        return mask
    fast = _rect_morph_cv2(mask, px, erode=True)
    if fast is not None:
        return fast
    # One separable pass; identical to px iterated 3x3 erosions (see _grow_mask).
    k = 2 * int(px) + 1
    x = -mask.unsqueeze(0).unsqueeze(0)
    x = F.max_pool2d(x, kernel_size=(1, k), stride=1, padding=(0, px))
    x = F.max_pool2d(x, kernel_size=(k, 1), stride=1, padding=(px, 0))
    return -x[0, 0]


def _resize_hwc(img: torch.Tensor, h: int, w: int) -> torch.Tensor:
    if img.shape[0] == h and img.shape[1] == w:
        return img
    x = img.movedim(-1, 0).unsqueeze(0).float()
    x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    return x.squeeze(0).movedim(0, -1).to(img.dtype)


def _resize_mask_hw(mask: torch.Tensor, h: int, w: int) -> torch.Tensor:
    if mask.shape[0] == h and mask.shape[1] == w:
        return mask
    x = mask.unsqueeze(0).unsqueeze(0).float()
    x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    return x[0, 0].to(mask.dtype)


def _identity_affine(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    mat = torch.zeros(3, 4, device=device, dtype=dtype)
    mat[0, 0] = 1.0
    mat[1, 1] = 1.0
    mat[2, 2] = 1.0
    return mat


def _mean_offset_matrix(plate_lin: torch.Tensor, gen_lin: torch.Tensor, ring: torch.Tensor) -> torch.Tensor:
    sel = ring > 0.5
    w = sel.float().sum().clamp_min(1.0)
    pm = (plate_lin * sel.unsqueeze(-1)).sum(dim=(0, 1)) / w
    gm = (gen_lin * sel.unsqueeze(-1)).sum(dim=(0, 1)) / w
    mat = _identity_affine(plate_lin.device, plate_lin.dtype)
    mat[:, 3] = pm - gm
    return mat


def _ridge_lstsq(aug: torch.Tensor, p: torch.Tensor, ridge: float = 1e-3) -> torch.Tensor:
    """Least squares for the [4, 3] colour coefficients, pulled gently toward 'no colour change'. Low-chroma rings (grey
    sets, one texture shared by the three channels) make the plain problem rank-deficient: many matrices fit the ring,
    CPU and CUDA lstsq pick different ones and the temporal median mixed them (measured: residual 0.04-0.07 on a ring
    the identity fits exactly). The ridge makes the solution unique and the same on every device; on a well-conditioned
    ring it moves the fit by a negligible amount."""
    a = aug.double()
    ata = a.T @ a
    lam = ridge * float(torch.diagonal(ata)[:3].mean().clamp_min(1e-12))
    prior = torch.zeros(4, 3, dtype=a.dtype, device=a.device)
    prior[0, 0] = prior[1, 1] = prior[2, 2] = 1.0
    reg = torch.zeros(4, 4, dtype=a.dtype, device=a.device)
    reg[0, 0] = reg[1, 1] = reg[2, 2] = lam                  # the offset row is not pulled
    return torch.linalg.solve(ata + reg, a.T @ p.double() + reg @ prior).to(aug.dtype)


def _fit_affine_3x4(plate_lin: torch.Tensor, gen_lin: torch.Tensor, ring: torch.Tensor,
                    scene_linear: bool = False) -> tuple[torch.Tensor, str]:
    sel = ring > 0.5
    n = int(sel.sum().item())
    if n < 12:
        return _mean_offset_matrix(plate_lin, gen_lin, ring), "mean_ring_too_small"
    g = gen_lin[sel]
    p = plate_lin[sel]
    # Twelve coefficients do not need a million samples. An evenly spaced
    # subset of at most 200k ring pixels gives the same fit; the full set took
    # over a second a frame on a 2 MP crop.
    if g.shape[0] > _AFFINE_MAX_SAMPLES:
        idx = torch.linspace(0, g.shape[0] - 1, _AFFINE_MAX_SAMPLES, device=g.device).long()
        g, p = g[idx], p[idx]
        n = g.shape[0]
    ones = torch.ones(g.shape[0], 1, device=g.device, dtype=g.dtype)
    aug = torch.cat([g, ones], dim=1)
    if scene_linear:                     # count errors relative to the light: one lamp of 20 outweighed the whole ring
        luma = linear_luma(p).abs()
        w = (1.0 / (luma + 0.1 * luma.median() + 1e-6))[:, None]
        w = w / w.mean()
        aug, p = aug * w, p * w
    try:
        coeffs = _ridge_lstsq(aug, p)
    except RuntimeError:
        return _mean_offset_matrix(plate_lin, gen_lin, ring), "lstsq_fail"
    pred = aug @ coeffs
    resid = (p - pred).norm(dim=1)
    k = max(1, int(math.floor(0.1 * n)))
    if k < n:
        keep = resid.argsort()[: n - k]
        aug = aug[keep]
        p = p[keep]
        try:
            coeffs = _ridge_lstsq(aug, p)
        except RuntimeError:
            return _mean_offset_matrix(plate_lin, gen_lin, ring), "lstsq_trim_fail"
    a3 = coeffs[:3, :].T
    cond = float(torch.linalg.cond(a3).item())
    if cond > _AFFINE_COND_MAX or not torch.isfinite(a3).all():
        return _mean_offset_matrix(plate_lin, gen_lin, ring), "ill_conditioned"
    mat = torch.zeros(3, 4, device=g.device, dtype=g.dtype)
    mat[:, :3] = coeffs[:3, :].T
    mat[:, 3] = coeffs[3, :]
    return mat, "affine"


def _apply_affine_3x4(gen_lin: torch.Tensor, mat: torch.Tensor) -> torch.Tensor:
    flat = gen_lin.reshape(-1, 3)
    return (flat @ mat[:, :3].T + mat[:, 3]).reshape(gen_lin.shape)


def _median_filter_coeffs(coeffs: list[torch.Tensor], i: int, window: int = _TEMPORAL_WINDOW) -> torch.Tensor:
    lo, hi = centred_window(i, len(coeffs), window)
    return torch.stack(coeffs[lo:hi], dim=0).median(dim=0).values


def _temporal_lag(ring_means: list[float], plate_means: list[float]) -> int:
    if len(ring_means) < 3 or len(plate_means) < 3:
        return 0
    # ring_means stores mean(plate_luma - gen_luma) on the untouched ring; recover gen_means = plate_means - ring_means.
    gen_means = [p - r for r, p in zip(ring_means, plate_means)]
    n = min(len(gen_means), len(plate_means))
    best_lag, best_var = 0, float("inf")
    for lag in range(-3, 4):
        aligned = []
        for t in range(n):
            u = t - lag
            if 0 <= u < n:
                aligned.append(gen_means[t] - plate_means[u])
        if len(aligned) < 2:
            continue
        v = float(torch.tensor(aligned, dtype=torch.float32).var(unbiased=False).item())
        if v < best_var:
            best_var = v
            best_lag = lag
    return best_lag


def _colour_magnitude(plate_lin: torch.Tensor, corrected_lin: torch.Tensor, ring: torch.Tensor) -> float:
    sel = ring > 0.5
    if not sel.any():
        return 0.0
    return float((plate_lin - corrected_lin)[sel].norm(dim=-1).mean().item())


def _build_ring(
    em: torch.Tensor,
    grow_px: int,
    interior: torch.Tensor,
) -> tuple[torch.Tensor, int, bool]:
    grown = _grow_mask(em, grow_px)
    ring = _erode_mask((1.0 - grown).clamp(0, 1), 2) * interior
    ring_count = int((ring > 0.5).sum().item())
    h, w = em.shape
    ring_ok = ring_count >= max(1, int(_RING_MIN_FRAC * h * w))
    return ring, ring_count, ring_ok


def _recover_for_box(crop: torch.Tensor, box: dict, plate_crop: torch.Tensor) -> tuple[torch.Tensor, list[int]]:
    """``crop`` with the VAE's cut margins put back from ``plate_crop`` (the plate's box region) - see recover_vae_crop."""
    bh, bw = int(plate_crop.shape[0]), int(plate_crop.shape[1])
    ew, eh = expected_crop_size(box, bw, bh)
    return recover_vae_crop(crop, ew, eh, lambda: _resize_hwc(plate_crop, eh, ew).to(crop.device))


def scale_paste_boxes(boxes: list[dict], img_w: int, img_h: int) -> tuple[list[dict], str | None]:
    """L9.569: Subject Crop's boxes are in PLATE pixels (metadata mmx_plate_size). When original_images is another
    resolution (an upscaled / downscaled plate), each box is scaled by original / plate (edges rounded, so adjacent
    boxes stay gap-free) and the crop is then resized into the scaled box by the paste as usual. Boxes without a plate
    size, or whose plate size equals original_images, are returned unchanged (the old behaviour).

    L9.574: moved here from mmx_nodes/subject_crop.py (unchanged) so H3 Subject Uncrop and H3 Plate Restore scale the
    same way. Feather / grow / mask radii are NOT scaled (Uncrop never scaled them either)."""
    img_w, img_h = int(img_w), int(img_h)
    out, plates = [], set()
    for b in boxes:
        meta = b.get("metadata") if isinstance(b, dict) else None
        size = meta.get("mmx_plate_size") if isinstance(meta, dict) else None
        try:
            pw, ph = (int(size[0]), int(size[1])) if isinstance(size, (list, tuple)) and len(size) == 2 else (0, 0)
        except (TypeError, ValueError):
            pw, ph = 0, 0
        if pw <= 0 or ph <= 0 or (pw, ph) == (img_w, img_h):
            out.append(b)
            continue
        sx, sy = img_w / pw, img_h / ph
        x0, y0 = round(float(b["x"]) * sx), round(float(b["y"]) * sy)
        x1 = round((float(b["x"]) + float(b["width"])) * sx)
        y1 = round((float(b["y"]) + float(b["height"])) * sy)
        out.append({**b, "x": x0, "y": y0, "width": max(1, x1 - x0), "height": max(1, y1 - y0),
                    "metadata": {**meta, "mmx_plate_size": [img_w, img_h], "mmx_scaled_from_plate": [pw, ph]}})
        plates.add((pw, ph))
    if not plates:
        return out, None
    note = ("boxes scaled from plate " + ", ".join(f"{pw}x{ph}" for pw, ph in sorted(plates))
            + f" to original_images {img_w}x{img_h} (the boxes' mmx_plate_size differs from original_images)")
    return out, note


def restore_frames(
    cropped_images: torch.Tensor,
    original_images: torch.Tensor,
    boxes: list[dict[str, float | int]],
    edit_mask: torch.Tensor | None,
    grow_px: int,
    feather_px: int,
    register: str,
    max_shift_px: float,
    colour: str,
    temporal_lag_check: bool,
    device: torch.device | None = None,
    *,
    mesh_knots: tuple[int, int] = (9, 5),
    cast_matte: bool = False,
    cast_reach: float = 0.07,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Per-frame plate restore in crop space then paste into full frames.

    ``register`` = "mesh (experimental)" (L9.78): instead of one shift, a mesh warp per frame (knots ``mesh_knots``)
    fitted on the background around the edit (open-source-higgsfield's alignment, mmx_utils/body_double.py), warm-started
    from the previous frame and smoothed over time - for generations that squeeze or drift unevenly. ``cast_matte``:
    after alignment, the composite also covers where the new cast reaches past the edit mask (where the aligned crop
    differs from the plate, connected to the edit within ``cast_reach`` of the crop height)."""
    n = min(cropped_images.shape[0], original_images.shape[0], len(boxes))
    img_h, img_w = original_images.shape[1], original_images.shape[2]
    edges = [tuple(int(round(b[k])) for k in ("x", "y", "width", "height")) for b in boxes[:n]]
    for i, (x, y, w, h) in enumerate(edges):
        if x >= img_w or y >= img_h or x + w <= 0 or y + h <= 0:
            raise ValueError(f"H3 Plate Restore: the box of frame {i} ({x}, {y}, {w}x{h}) lies outside the "
                             f"{img_w}x{img_h} plate.")
    over = [max([0] + [-e[0] for e in edges]), max([0] + [e[0] + e[2] - img_w for e in edges]),
            max([0] + [-e[1] for e in edges]), max([0] + [e[1] + e[3] - img_h for e in edges])]
    if any(over):
        # L9.447: a box reaching past the frame sliced a short (or wrapped) piece of the plate. Work on the plate
        # extended by its edge pixels, then cut the extension off again.
        left, right, top, bottom = over
        ys = torch.arange(-top, img_h + bottom, device=original_images.device).clamp(0, img_h - 1)
        xs = torch.arange(-left, img_w + right, device=original_images.device).clamp(0, img_w - 1)
        big, big_mask, rep = restore_frames(
            cropped_images[:n], original_images[:n][:, ys][:, :, xs],
            [{**b, "x": b["x"] + left, "y": b["y"] + top} for b in boxes[:n]], edit_mask, grow_px, feather_px, register,
            max_shift_px, colour, temporal_lag_check, device, mesh_knots=mesh_knots, cast_matte=cast_matte,
            cast_reach=cast_reach)
        rep["summary"] += f" WARNING: boxes reach past the plate (left/right/top/bottom {over} px)"
        ry, rx = slice(top, top + img_h), slice(left, left + img_w)
        return big[:, ry, rx].contiguous(), big_mask[:, ry, rx].contiguous(), rep
    out_dev = original_images.device
    out_dtype = original_images.dtype
    out = original_images[:n].clone()
    full_restore_mask = torch.zeros(n, img_h, img_w, dtype=torch.float32, device=out_dev)
    streaming = device is not None and device != out_dev
    cd = device if streaming else out_dev

    no_edit_mask = edit_mask is None
    scene_linear = is_scene_linear(original_images[:n], cropped_images[:n])  # once per clip, not per frame
    to_light = (lambda v: v.float()) if scene_linear else srgb_to_linear     # an HDR clip already holds light
    from_light = (lambda v: v) if scene_linear else linear_to_srgb
    per_frame: list[dict[str, Any]] = []
    raw_coeffs: list[torch.Tensor] = []
    ring_means: list[float] = []
    plate_means: list[float] = []

    # Pass 1: measure shifts and colour coefficients
    frame_data: list[dict[str, Any]] = []
    for i in range(n):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        b = boxes[i]
        x, y, w, h = (int(round(b[k])) for k in ("x", "y", "width", "height"))
        plate_crop = out[i, y : y + h, x : x + w, :]
        gen_src, vae_margins = _recover_for_box(cropped_images[i], b, plate_crop)
        gen_crop = _resize_hwc(gen_src, h, w)
        if streaming:
            plate_crop = plate_crop.to(cd)
            gen_crop = gen_crop.to(cd)

        em = (
            torch.ones(h, w, device=cd, dtype=torch.float32)
            if no_edit_mask
            else _resize_mask_hw(edit_mask[min(i, edit_mask.shape[0] - 1)], h, w).clamp(0, 1).to(cd)
        )
        interior = interior_mask(h, w).to(cd)
        ring, ring_count, ring_ok = _build_ring(em, grow_px, interior)

        plate_lin = to_light(plate_crop[..., :3])
        gen_lin = to_light(gen_crop[..., :3])
        plate_luma = linear_luma(plate_lin)
        gen_luma = linear_luma(gen_lin)

        rec: dict[str, Any] = {
            "dx": 0.0,
            "dy": 0.0,
            "shift_applied": False,
            "shift_refused": False,
            "ring_pixels": ring_count,
            "colour_mode": "off",
            "colour_magnitude_linear": 0.0,
            "skipped_registration": not ring_ok,
            "skipped_colour": not ring_ok,
            "vae_margins_restored": vae_margins,
        }

        if ring_ok:
            rs = ring.sum().clamp_min(1.0)
            ring_means.append(float(((plate_luma - gen_luma) * ring).sum() / rs))
            plate_means.append(float((plate_luma * ring).sum() / rs))
        else:
            ring_means.append(0.0)
            plate_means.append(0.0)

        dx, dy = 0.0, 0.0
        mesh = str(register).startswith("mesh")
        u = None
        if mesh:
            from mmx_utils import body_double as BD
            prev_u = frame_data[-1].get("u") if frame_data else None
            u = BD.align(gen_crop[..., :3].float().cpu().numpy(), plate_crop[..., :3].float().cpu().numpy(),
                         (em > 0.5).cpu().numpy(), u=prev_u, knots=tuple(mesh_knots))
            rec["mesh_max_px"] = round(float(abs(u).max()), 3)
        elif ring_ok and register != "off":
            dy, dx, peak = masked_ncc_shift(plate_luma, gen_luma, ring > 0.5, ring > 0.5)
            rec["dx"] = dx
            rec["dy"] = dy
            rec["ncc_peak"] = peak
            mag = math.hypot(dx, dy)
            if register == "correct":
                if mag > max_shift_px:
                    rec["shift_refused"] = True
                elif mag >= _SHIFT_DEADBAND_PX:
                    rec["shift_applied"] = True
                # Below the deadband the offset is inside the estimator's
                # own error (measured at <= 0.002 px on band-limited
                # texture), so warping would resample the crop through
                # bilinear for nothing - softening it slightly - and the
                # report would claim an offset was corrected.

        if ring_ok and colour == "affine":
            mat, mode = _fit_affine_3x4(plate_lin, gen_lin, ring, scene_linear)
            rec["colour_mode"] = mode
            raw_coeffs.append(mat)
        elif ring_ok and colour == "mean":
            raw_coeffs.append(_mean_offset_matrix(plate_lin, gen_lin, ring))
            rec["colour_mode"] = "mean"
        else:
            raw_coeffs.append(_identity_affine(cd, torch.float32))

        if streaming:
            raw_coeffs[-1] = raw_coeffs[-1].cpu()

        fd_entry: dict[str, Any] = {
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "ring_ok": ring_ok,
            "rec": rec,
            "dx": dx,
            "dy": dy,
        }
        if u is not None:
            fd_entry["u"] = u
        if not streaming:
            fd_entry.update(em=em, ring=ring, plate_crop=plate_crop, gen_crop=gen_crop)
        frame_data.append(fd_entry)
        per_frame.append(rec)

    if str(register).startswith("mesh") and frame_data:
        from mmx_utils import body_double as BD
        smooth_u = BD.steady_warps([fd["u"] for fd in frame_data], [len(frame_data)])
        for fd, uu in zip(frame_data, smooth_u):
            fd["u"] = uu

    # Pass 2: apply corrections and composite
    for i, fd in enumerate(frame_data):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        x, y, w, h = fd["x"], fd["y"], fd["w"], fd["h"]
        rec = fd["rec"]
        if streaming:
            plate_crop = out[i, y : y + h, x : x + w, :].to(cd)
            working = _resize_hwc(_recover_for_box(cropped_images[i], boxes[i], plate_crop)[0], h, w).to(cd)
            em = (
                torch.ones(h, w, device=cd, dtype=torch.float32)
                if no_edit_mask
                else _resize_mask_hw(edit_mask[min(i, edit_mask.shape[0] - 1)], h, w).clamp(0, 1).to(cd)
            )
            interior = interior_mask(h, w).to(cd)
            ring, _, _ = _build_ring(em, grow_px, interior)
        else:
            plate_crop = fd["plate_crop"]
            working = fd["gen_crop"].clone()
            ring = fd["ring"]
            em = fd["em"]

        if fd["ring_ok"] and rec.get("shift_applied"):
            working = inject_pixel_shift(working.unsqueeze(0), fd["dx"], fd["dy"]).squeeze(0).to(working.dtype)
        if "u" in fd:
            from mmx_utils import body_double as BD
            warped = BD.warp(working.float().cpu().numpy(), fd["u"], tuple(mesh_knots))
            working = torch.from_numpy(warped).to(device=working.device, dtype=working.dtype)

        if fd["ring_ok"] and colour != "off":
            mat = _median_filter_coeffs(raw_coeffs, i)
            if streaming:
                mat = mat.to(cd)
            gen_lin = to_light(working[..., :3])
            corrected_lin = _apply_affine_3x4(gen_lin, mat)
            rec["colour_magnitude_linear"] = _colour_magnitude(to_light(plate_crop[..., :3]), corrected_lin, ring)
            corrected_rgb = from_light(corrected_lin)
            if working.shape[-1] > 3:
                working = torch.cat([corrected_rgb.to(working.dtype), working[..., 3:]], dim=-1)
            else:
                working = corrected_rgb.to(working.dtype)

        if cast_matte:
            from mmx_utils import body_double as BD
            m = BD.cast_matte(working[..., :3].float().cpu().numpy(), plate_crop[..., :3].float().cpu().numpy(),
                              (em > 0.5).cpu().numpy(), reach=float(cast_reach))
            grown_by = torch.from_numpy(m).to(device=em.device, dtype=em.dtype)
            rec["cast_matte_added"] = round(float((grown_by - em).clamp_min(0).mean()), 5)
            em = torch.maximum(em, grown_by)
        border = border_ramp_alpha(h, w, x, y, img_h, img_w, feather_px, device=cd, dtype=torch.float32)
        edit_grown = _grow_mask(em, grow_px)
        alpha_crop = gaussian_blur_mask(edit_grown.unsqueeze(0).unsqueeze(0), feather_px)[0, 0]
        alpha_crop = (alpha_crop * border).clamp(0, 1)

        # mask_confined_blend takes a batch ([B,H,W,C] images, [B,H,W] mask). Handed one frame's [h,w] alpha it read
        # the mask's first three COLUMNS as a per-channel alpha: square crops kept the plate where the edit should
        # be, other crops raised a size error (L9.97)
        blended = mask_confined_blend(plate_crop[None], working[None], alpha_crop[None], colour_match=0.0,
                                      scene_linear=scene_linear)[0]
        if streaming:
            out[i, y : y + h, x : x + w, :] = blended.to(out_dev, out_dtype)
            full_restore_mask[i, y : y + h, x : x + w] = alpha_crop.to(out_dev)
        else:
            out[i, y : y + h, x : x + w, :] = blended
            full_restore_mask[i, y : y + h, x : x + w] = alpha_crop

    best_lag = _temporal_lag(ring_means, plate_means) if temporal_lag_check else 0
    refused = sum(1 for f in per_frame if f.get("shift_refused"))
    applied = sum(1 for f in per_frame if f.get("shift_applied"))

    summary_parts = [
        f"frames={n}",
        f"register={register}",
        f"colour={colour}",
    ]
    if no_edit_mask:
        summary_parts.append(
            "WARNING: no edit_mask — full crop treated as regenerated (SubjectUncrop-equivalent alpha)."
        )
    if temporal_lag_check:
        summary_parts.append(f"temporal_lag_best={best_lag}" + (" WARN≠0" if best_lag != 0 else ""))
    summary_parts.append(f"shifts_applied={applied} refused={refused}")
    vae_fixed = sum(1 for f in per_frame if any(f.get("vae_margins_restored") or []))
    if vae_fixed:
        summary_parts.append(f"vae_cut_margins_restored_frames={vae_fixed}")

    report: dict[str, Any] = {
        "frames": per_frame,
        "temporal_lag": best_lag,
        "no_edit_mask": no_edit_mask,
        "summary": " ".join(summary_parts),
    }
    return out, full_restore_mask, report


# ── A16 s9 / s16: protected-source composite with a per-frame transform ledger ─────────────────────────────────────

PROTECT_MODES = ("feathered box", "exact outside mask", "soft mask edge", "whole crop")


_MASK_ZERO_EPS = 0.002


def edt_distance_px(support_hw: torch.Tensor):
    """Exact Euclidean distance in px to nearest False pixel on a 2D mask/bool tensor.

    Returns float32 numpy array [H, W], ``"empty"`` / ``"full"`` for constant masks, or ``None`` if neither
    OpenCV nor SciPy is installed. OpenCV ``DIST_MASK_PRECISE`` is bit-identical to SciPy EDT and ~9x faster.
    """
    import numpy as np
    arr = (support_hw if support_hw.dtype == torch.bool else (support_hw > 0.5)).detach().cpu().numpy()
    if not arr.any():
        return "empty"
    if arr.all():
        return "full"
    try:
        import cv2
        return cv2.distanceTransform(arr.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    except Exception:  # noqa: BLE001 - OpenCV optional
        pass
    try:
        from scipy import ndimage
        return ndimage.distance_transform_edt(arr).astype(np.float32)
    except Exception:  # noqa: BLE001 - SciPy optional
        return None


def inward_feather_from_dist(mask: torch.Tensor, dist, feather: int) -> torch.Tensor:
    """C2 quintic Euclidean inward feather from a precomputed ``edt_distance_px`` result (tensor or numpy array)."""
    m = mask.float().clamp(0.0, 1.0)
    support = m > _MASK_ZERO_EPS
    if feather <= 1:
        return torch.where(support, m, torch.zeros_like(m))
    if isinstance(dist, str):
        return torch.zeros_like(m) if dist == "empty" else m
    dist_t = dist if torch.is_tensor(dist) else torch.from_numpy(dist)
    t = dist_t.to(device=m.device, dtype=torch.float32).div(float(feather)).clamp_(0.0, 1.0)
    s = t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    return torch.where(support, (s * m).clamp(0.0, 1.0), torch.zeros_like(m))


def inward_feather(mask: torch.Tensor, feather: int) -> torch.Tensor:
    """Smooth 32-bit float inward feather (0 outside m > 0.002, C2 quintic Euclidean ramp inside, preserves soft edges)."""
    m = mask.float().clamp(0.0, 1.0)
    support = m > _MASK_ZERO_EPS
    if feather <= 1:
        return torch.where(support, m, torch.zeros_like(m))
    dist = edt_distance_px(support)
    if dist is not None:
        return inward_feather_from_dist(m, dist, feather)
    binary = support.to(torch.float32)
    acc = torch.zeros_like(binary)
    for k in range(int(feather)):
        acc = acc + _erode_mask(binary, k)
    return torch.where(support, ((acc / float(feather)) * m).clamp(0.0, 1.0), torch.zeros_like(m))


def protect_alpha(mode: str, h: int, w: int, x: int, y: int, img_h: int, img_w: int, feather: int,
                  mask: torch.Tensor | None, device, dtype) -> torch.Tensor:
    if mode == "whole crop":
        return torch.ones(h, w, device=device, dtype=dtype)
    if mode == "feathered box":
        a = border_ramp_alpha(h, w, x, y, img_h, img_w, feather, device=device, dtype=dtype)
        return a if mask is None else a * mask.clamp(0.0, 1.0).to(device=device, dtype=dtype)
    if mask is None:
        raise ValueError(f"protect = '{mode}' needs cropped_masks: it is the mask that says what may change.")
    if mode == "soft mask edge":
        a = mask.clamp(0.0, 1.0).to(device=device, dtype=torch.float32)
        if feather > 0:
            a = a * border_ramp_alpha(h, w, x, y, img_h, img_w, feather, device=device, dtype=torch.float32)
        return a.to(dtype)
    if mode == "exact outside mask":
        a = inward_feather(mask.to(device=device, dtype=torch.float32), feather)
        if feather > 0:
            a = a * border_ramp_alpha(h, w, x, y, img_h, img_w, feather, device=device, dtype=torch.float32)
        return a.to(dtype)
    raise ValueError(f"Unknown protect mode {mode!r}; use one of {PROTECT_MODES}.")


def protected_paste_frames(cropped_images: torch.Tensor, original_images: torch.Tensor,
                           boxes: list[dict[str, float | int]], feather: int, cropped_masks: torch.Tensor | None,
                           mode: str, *, resize_image, resize_mask,
                           scene_linear: bool | None = None) -> tuple[torch.Tensor, list[dict]]:
    """Paste every crop back with the chosen protection and MEASURE what happened per frame.

    Ledger per frame: the box, the crop size it came from and the scale back into the box, pixels left exactly as
    the original (alpha 0), blended (0 < alpha < 1) and replaced (alpha 1), and the largest change found where
    alpha is 0 - which must be 0.0; anything else is reported, not assumed.

    ``scene_linear``: True / False = the clips hold light / display code, None = look at them.
    """
    img_h, img_w = original_images.shape[1], original_images.shape[2]
    out = original_images.clone()
    if scene_linear is None:
        scene_linear = is_scene_linear(original_images, cropped_images)  # once per clip, not per frame
    ledger = []
    for i, b in enumerate(boxes):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        x, y, w, h = (int(round(b[k])) for k in ("x", "y", "width", "height"))
        x0, y0, x1, y1 = max(0, x), max(0, y), min(img_w, x + w), min(img_h, y + h)
        if x1 <= x0 or y1 <= y0:
            ledger.append({"frame": i, "outside_change": 0.0, "box_px": 0, "skipped": "out_of_bounds"})
            continue
        src_h, src_w = int(cropped_images[i].shape[0]), int(cropped_images[i].shape[1])
        ew, eh = expected_crop_size(b, w, h)
        plate_box = out[i, y0:y1, x0:x1, :]
        if x < 0 or y < 0 or x + w > img_w or y + h > img_h:
            pb_c = plate_box.movedim(-1, 0)[None]
            plate_box = F.pad(pb_c, (x0 - x, x + w - x1, y0 - y, y + h - y1), mode="replicate")[0].movedim(0, -1)
        src, vae_margins = recover_vae_crop(cropped_images[i], ew, eh,
                                            lambda: resize_image(plate_box, ew, eh).to(cropped_images.device))
        crop = resize_image(src, w, h)
        m = resize_mask(cropped_masks[i], w, h) if cropped_masks is not None else None
        alpha = protect_alpha(mode, h, w, x, y, img_h, img_w, feather, m, out.device, out.dtype)
        sx0, sy0, sx1, sy1 = x0 - x, y0 - y, x1 - x, y1 - y
        crop_v = crop[sy0:sy1, sx0:sx1, :]
        alpha_v = alpha[sy0:sy1, sx0:sx1]
        region = out[i, y0:y1, x0:x1, :]
        new = linear_alpha_blend(region, crop_v, alpha_v, scene_linear)
        out[i, y0:y1, x0:x1, :] = new
        zero = alpha_v <= 0.0
        orig_v = original_images[i, y0:y1, x0:x1, :]
        outside_change = float((new[zero] - orig_v[zero].to(new)).abs().max()) if bool(zero.any()) else 0.0
        vis_px = (y1 - y0) * (x1 - x0)
        ledger.append({
            "frame": i, "box": [x, y, w, h], "crop_px": [src_w, src_h],
            "scale_to_box": [round(w / max(1, src_w), 6), round(h / max(1, src_h), 6)],
            "preserved_px": int(zero.sum()) + img_h * img_w - vis_px,
            "blended_px": int(((alpha_v > 0) & (alpha_v < 1)).sum()),
            "replaced_px": int((alpha_v >= 1).sum()),
            "max_change_where_preserved": outside_change,
            "vae_margins_restored": vae_margins,
        })
    return out, ledger


def ledger_report(ledger: list[dict], mode: str, masked: bool = False) -> str:
    if not ledger:
        return "No frames."
    n = len(ledger)
    total = sum(e["preserved_px"] + e["blended_px"] + e["replaced_px"] for e in ledger) or 1
    pres = sum(e["preserved_px"] for e in ledger)
    blend = sum(e["blended_px"] for e in ledger)
    repl = sum(e["replaced_px"] for e in ledger)
    worst = max(e["max_change_where_preserved"] for e in ledger)
    boxes = {tuple(e["box"]) for e in ledger}
    scales = {tuple(e["scale_to_box"]) for e in ledger}
    lines = [f"{n} frames, protect = {mode}",
             f"  exactly the original: {100.0 * pres / total:.2f}% of pixels; blended: {100.0 * blend / total:.2f}%; "
             f"replaced: {100.0 * repl / total:.2f}%",
             f"  largest change where the original was kept: {worst:.3g} "
             + ("(bit-exact)" if worst == 0.0 else "- NOT exact, report this"),
             f"  boxes: {len(boxes)} distinct; crop -> box scale: "
             + ", ".join(f"{s[0]:.4f} x {s[1]:.4f}" for s in sorted(scales)[:3]) + (" ..." if len(scales) > 3 else "")]
    fixed = [e for e in ledger if any(e.get("vae_margins_restored") or [])]
    if fixed:
        m = fixed[0]["vae_margins_restored"]
        lines.append(f"  {len(fixed)} frame(s) came back from the VAE cut to a multiple of 16 (left/top/right/bottom "
                     f"{m[0]}/{m[1]}/{m[2]}/{m[3]} px): put back in place from the plate - no stretch, no offset.")
    if mode == "feathered box" and not masked:
        lines.append("  Note: the whole box is pasted (feathered at its border) - background inside the box comes "
                     "from the model. 'exact outside mask' keeps every pixel outside the mask.")
    return "\n".join(lines)
