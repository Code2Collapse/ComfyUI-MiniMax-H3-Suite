"""32-bit float facial-landmark reference motion proxy for pin-to-pin 0-offset H3 lipsync & face replacement.

Original implementation, GPL-3.0.

Given a driving plate video ``plate_video [T, H, W, 3]``, an aligned hero reference frame
``ref_image [1, H, W, 3]``, per-frame facial landmarks ``plate_pose`` (COCO-WholeBody 135 /
dlib-68), and a replacement region ``mask [T, H, W]``:

1. Computes a Delaunay triangulation over the reference frame's 68 facial landmarks + 8 canvas
   border anchors (once per clip).
2. For each frame ``t``, warps ``ref_image`` onto frame ``t``'s exact landmark geometry using
   32-bit float piecewise-affine triangle warping (zero 8-bit quantization, preserves HDR/scene
   linear values).
3. When ``keep_inner_mouth`` is enabled, preserves the driving plate's real inner oral cavity
   and teeth strictly inside the tracked inner-lip polygon (landmarks 60..67) on open-mouth
   frames, collapsing seamlessly to 0 px on closed-lip frames so the warped reference upper and
   lower lips seal shut with 0-frame lag.
4. Composites smoothly into ``plate_video`` inside ``mask`` (with optional per-frame luminance
   exposure tracking) to produce a 32-bit float ``proxy_video`` ready for ``MiniMaxH3_SourceAVLatent``.

Feeding ``proxy_video`` into ``SourceAVLatent`` lets MiniMax H3 anchor exact 0-frame-offset lip
aperture and expression intensity via partial denoise or Dual-Clock TTM WITHOUT reverting the
replacement anatomy (e.g. creature muzzle, aged/de-aged skin, prosthetic) back to the source actor.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import Delaunay

from .swap_regions import FACE

# Indices within the 68-point face block (0..67)
_INNER_LIP_IDX = list(range(60, 68))   # 8 inner-lip contour vertices (60..67)
_OUTER_LIP_IDX = list(range(48, 60))   # 12 outer-lip contour vertices (48..59)
_LEFT_EYE_IDX = list(range(36, 42))
_RIGHT_EYE_IDX = list(range(42, 48))


def _border_anchors(w: int, h: int) -> np.ndarray:
    w1, h1 = float(w - 1), float(h - 1)
    return np.array(
        [
            [0.0, 0.0],
            [w1 * 0.5, 0.0],
            [w1, 0.0],
            [0.0, h1 * 0.5],
            [w1, h1 * 0.5],
            [0.0, h1],
            [w1 * 0.5, h1],
            [w1, h1],
        ],
        dtype=np.float32,
    )


def _extract_face68(kps_t: np.ndarray, gate: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Return (pts_xy [68, 2], valid [68] bool) from a single frame's [135, 3] wholebody array."""
    face = kps_t[FACE[0]:FACE[1]]
    pts = face[:, :2].astype(np.float32, copy=True)
    valid = (face[:, 2] >= gate) & np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
    return pts, valid


def _clamp_pts(pts: np.ndarray, w: int, h: int) -> np.ndarray:
    out = pts.astype(np.float32, copy=True)
    out[:, 0] = np.clip(out[:, 0], 0.0, float(w - 1))
    out[:, 1] = np.clip(out[:, 1], 0.0, float(h - 1))
    return out


def _build_triangulation(ref_pts68: np.ndarray, w: int, h: int) -> np.ndarray:
    """Delaunay triangles over [68 face + 8 border] vertices, returning [N_tri, 3] int32."""
    all_pts = np.vstack([_clamp_pts(ref_pts68, w, h), _border_anchors(w, h)])
    tri = Delaunay(all_pts)
    return tri.simplices.astype(np.int32)


def _warp_triangle_float32(
    src_img: np.ndarray,
    dst_img: np.ndarray,
    dst_weight: np.ndarray,
    t_src: np.ndarray,
    t_dst: np.ndarray,
    w: int,
    h: int,
) -> None:
    """Piecewise-affine warp of one triangle in pure float32 (zero 8-bit conversion)."""
    r1 = cv2.boundingRect(t_src.reshape(1, 3, 2))
    r2 = cv2.boundingRect(t_dst.reshape(1, 3, 2))
    x1, y1, w1, h1 = r1
    x2, y2, w2, h2 = r2
    if w1 <= 0 or h1 <= 0 or w2 <= 0 or h2 <= 0:
        return
    # Clamp bounding rects to image bounds
    x1_c, y1_c = max(0, x1), max(0, y1)
    x1_e, y1_e = min(w, x1 + w1), min(h, y1 + h1)
    x2_c, y2_c = max(0, x2), max(0, y2)
    x2_e, y2_e = min(w, x2 + w2), min(h, y2 + h2)
    w1_c, h1_c = x1_e - x1_c, y1_e - y1_c
    w2_c, h2_c = x2_e - x2_c, y2_e - y2_c
    if w1_c <= 0 or h1_c <= 0 or w2_c <= 0 or h2_c <= 0:
        return

    src_tri_off = t_src - np.array([x1_c, y1_c], dtype=np.float32)
    dst_tri_off = t_dst - np.array([x2_c, y2_c], dtype=np.float32)

    # Degenerate (zero-area) triangle guard
    area_s = abs(
        (src_tri_off[1, 0] - src_tri_off[0, 0]) * (src_tri_off[2, 1] - src_tri_off[0, 1])
        - (src_tri_off[2, 0] - src_tri_off[0, 0]) * (src_tri_off[1, 1] - src_tri_off[0, 1])
    )
    area_d = abs(
        (dst_tri_off[1, 0] - dst_tri_off[0, 0]) * (dst_tri_off[2, 1] - dst_tri_off[0, 1])
        - (dst_tri_off[2, 0] - dst_tri_off[0, 0]) * (dst_tri_off[1, 1] - dst_tri_off[0, 1])
    )
    if area_s < 0.25 or area_d < 0.25:
        return

    src_crop = src_img[y1_c:y1_e, x1_c:x1_e]
    mat = cv2.getAffineTransform(src_tri_off, dst_tri_off)
    warped = cv2.warpAffine(
        src_crop,
        mat,
        (w2_c, h2_c),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    tri_mask = np.zeros((h2_c, w2_c), dtype=np.float32)
    cv2.fillConvexPoly(tri_mask, np.round(dst_tri_off).astype(np.int32), 1.0, lineType=cv2.LINE_AA)
    dst_img[y2_c:y2_e, x2_c:x2_e] += warped * tri_mask[..., None]
    dst_weight[y2_c:y2_e, x2_c:x2_e] += tri_mask


def warp_face_float32(
    ref_img: np.ndarray,
    ref_pts68: np.ndarray,
    dst_pts68: np.ndarray,
    simplices: np.ndarray,
) -> np.ndarray:
    """Warp float32 [H, W, C] ref_img onto dst_pts68 via Delaunay piecewise-affine triangles."""
    h, w, c = ref_img.shape
    borders = _border_anchors(w, h)
    p_src = np.vstack([_clamp_pts(ref_pts68, w, h), borders])
    p_dst = np.vstack([_clamp_pts(dst_pts68, w, h), borders])

    accum = np.zeros((h, w, c), dtype=np.float32)
    weight = np.zeros((h, w), dtype=np.float32)

    for s0, s1, s2 in simplices:
        _warp_triangle_float32(
            ref_img, accum, weight,
            p_src[[s0, s1, s2]],
            p_dst[[s0, s1, s2]],
            w, h,
        )

    valid = weight > 1e-4
    out = ref_img.copy()
    out[valid] = accum[valid] / weight[valid, None]
    return out


def build_inner_mouth_mask(
    pts68: np.ndarray,
    w: int,
    h: int,
    *,
    expand_px: float = 2.0,
    feather_px: float = 4.0,
    min_open_px: float = 1.5,
) -> tuple[np.ndarray, float]:
    """Return (float32 [H, W] inner-mouth cavity mask in [0, 1], vertical_opening_px).

    Returns all zeros when vertical inner-lip opening <= min_open_px (closed mouth) so closed
    lips seal cleanly without leaking source lip pixels.
    """
    inner = _clamp_pts(pts68[_INNER_LIP_IDX], w, h)
    # Vertical opening across the 3 central inner-lip pairs: (61,67), (62,66), (63,65)
    # In 0-indexed inner (0..7): (1,7), (2,6), (3,5)
    v_open = float(
        (
            np.linalg.norm(inner[1] - inner[7])
            + np.linalg.norm(inner[2] - inner[6])
            + np.linalg.norm(inner[3] - inner[5])
        )
        / 3.0
    )
    if v_open <= float(min_open_px):
        return np.zeros((h, w), dtype=np.float32), v_open

    mask = np.zeros((h, w), dtype=np.float32)
    cv2.fillPoly(mask, [np.round(inner).astype(np.int32)], 1.0, lineType=cv2.LINE_AA)

    exp = float(expand_px)
    if abs(exp) >= 0.5:
        k = max(3, int(round(abs(exp) * 2.0)) | 1)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.dilate(mask, ker) if exp > 0 else cv2.erode(mask, ker)

    fth = float(feather_px)
    if fth >= 0.5:
        sigma = max(0.3, fth * 0.5)
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma)

    # Smooth onset ramp between min_open_px and min_open_px + 3.0 px to prevent binary pop
    onset = min(1.0, max(0.0, (v_open - float(min_open_px)) / 3.0))
    return np.clip(mask * onset, 0.0, 1.0).astype(np.float32), v_open


def _soften_mask_float32(mask: np.ndarray, feather_px: float) -> np.ndarray:
    m = np.clip(mask.astype(np.float32), 0.0, 1.0)
    if feather_px >= 0.5:
        sigma = max(0.3, float(feather_px) * 0.5)
        m = cv2.GaussianBlur(m, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.clip(m, 0.0, 1.0)


def build_ref_motion_proxy(
    plate_video: np.ndarray,
    ref_image: np.ndarray,
    masks: np.ndarray,
    plate_kps: np.ndarray,
    ref_kps: np.ndarray | None = None,
    *,
    ref_frame_index: int = 0,
    confidence_gate: float = 0.05,
    keep_inner_mouth: bool = True,
    inner_mouth_expand_px: float = 2.0,
    inner_mouth_feather_px: float = 4.0,
    mask_feather_px: float = 8.0,
    match_plate_exposure: float = 0.35,
    interrupt_cb=None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Build 32-bit float landmark-warped reference motion proxy + inner-mouth cavity masks.

    Args:
        plate_video: float32 [T, H, W, 3]
        ref_image: float32 [H, W, 3] (same H, W as plate_video)
        masks: float32 [T, H, W] replacement mask (1 = replace with warped ref, 0 = keep plate)
        plate_kps: float32 [T, 135, 3] pixel coordinates on (W, H)
        ref_kps: optional float32 [135, 3] on (W, H); if None, uses plate_kps[ref_frame_index]
    Returns:
        (proxy_video [T, H, W, 3] float32, inner_mouth_masks [T, H, W] float32, stats dict)
    """
    t_len, h, w, c = plate_video.shape
    ref_f = ref_image.astype(np.float32, copy=False)
    if ref_f.shape[:2] != (h, w):
        ref_f = cv2.resize(ref_f, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)

    ref_idx = max(0, min(t_len - 1, int(ref_frame_index)))
    ref_k = plate_kps[ref_idx] if ref_kps is None else ref_kps
    ref_pts68, ref_valid = _extract_face68(ref_k, gate=confidence_gate)
    if int(ref_valid.sum()) < 34:
        # Fallback: first valid frame in plate_kps
        for ti in range(t_len):
            cand_pts, cand_v = _extract_face68(plate_kps[ti], gate=confidence_gate)
            if int(cand_v.sum()) >= 34:
                ref_pts68, ref_valid = cand_pts, cand_v
                ref_idx = ti
                break
        if int(ref_valid.sum()) < 34:
            raise ValueError(
                "H3 Ref Motion Proxy: fewer than 34 valid facial landmarks found on the reference/plate frame. "
                "Verify Face Landmarks detected the face cleanly."
            )

    simplices = _build_triangulation(ref_pts68, w, h)

    # Anchor exposure reference on the ring around ref_idx mask (for smooth per-frame lighting tracking)
    ref_plate_luma = float(np.mean(plate_video[ref_idx])) + 1e-6

    proxy_out = np.empty_like(plate_video, dtype=np.float32)
    inner_masks = np.zeros((t_len, h, w), dtype=np.float32)
    valid_frames = 0
    open_frames = 0
    openings: list[float] = []
    last_pts68 = ref_pts68.copy()

    for t in range(t_len):
        if interrupt_cb is not None:
            interrupt_cb()
        pts_t, valid_t = _extract_face68(plate_kps[t], gate=confidence_gate)
        if int(valid_t.sum()) >= 34:
            # Fill any single dropped point from last valid frame
            if not bool(valid_t.all()):
                pts_t = np.where(valid_t[:, None], pts_t, last_pts68)
            last_pts68 = pts_t
            valid_frames += 1
        else:
            pts_t = last_pts68

        warped = warp_face_float32(ref_f, ref_pts68, pts_t, simplices)

        # Gentle exposure tracking so proxy stays consistent with scene lighting shifts
        exp_amt = float(min(max(match_plate_exposure, 0.0), 1.0))
        if exp_amt > 1e-4:
            cur_luma = float(np.mean(plate_video[t])) + 1e-6
            gain = float(np.clip(cur_luma / ref_plate_luma, 0.75, 1.35))
            gain = 1.0 + exp_amt * (gain - 1.0)
            warped = np.clip(warped * gain, 0.0, 1.0) if float(ref_f.max()) <= 1.05 else warped * gain

        # Preserve real driving-plate inner oral cavity & teeth on open-mouth frames!
        in_m, v_open = build_inner_mouth_mask(
            pts_t, w, h,
            expand_px=inner_mouth_expand_px,
            feather_px=inner_mouth_feather_px,
        )
        inner_masks[t] = in_m
        openings.append(v_open)
        if v_open > 1.5:
            open_frames += 1

        if keep_inner_mouth and float(in_m.max()) > 1e-4:
            warped = warped * (1.0 - in_m[..., None]) + plate_video[t] * in_m[..., None]

        # Composite into plate_video inside soft replacement mask
        m_t = _soften_mask_float32(masks[t], mask_feather_px)
        proxy_out[t] = plate_video[t] * (1.0 - m_t[..., None]) + warped * m_t[..., None]

    stats = {
        "frames": t_len,
        "valid_frames": valid_frames,
        "open_frames": open_frames,
        "peak_open_px": float(max(openings)) if openings else 0.0,
        "ref_frame_index": ref_idx,
        "triangles": int(len(simplices)),
    }
    return proxy_out, inner_masks, stats
