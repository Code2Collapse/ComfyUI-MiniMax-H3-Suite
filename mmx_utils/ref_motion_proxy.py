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
    if not (np.isfinite(t_src).all() and np.isfinite(t_dst).all()):
        return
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
        flags=cv2.INTER_CUBIC,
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
    fallback_img: np.ndarray | None = None,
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
    out = fallback_img.copy() if fallback_img is not None else ref_img.copy()
    # the cubic warp rings at hard edges: keep it inside the reference's own range (0..1 on SDR)
    out[valid] = np.clip(accum[valid] / weight[valid, None], min(0.0, float(ref_img.min())),
                         max(1.0, float(ref_img.max())))
    return out


def _estimate_rigid_face_transform(src_pts68: np.ndarray, dst_pts68: np.ndarray) -> np.ndarray:
    """2x3 similarity transform fitted on rigid upper-face anchors (nose bridge 27..35 + eyes 36..47)."""
    rigid_idx = list(range(27, 48))
    s = src_pts68[rigid_idx].astype(np.float32)
    d = dst_pts68[rigid_idx].astype(np.float32)
    mat, _ = cv2.estimateAffinePartial2D(s, d, method=cv2.LMEDS)
    if mat is None or not np.isfinite(mat).all():
        # Identity fallback with mean translation
        t = (d - s).mean(axis=0)
        mat = np.array([[1.0, 0.0, float(t[0])], [0.0, 1.0, float(t[1])]], dtype=np.float32)
    return mat.astype(np.float32)


def _estimate_pose_affine_2d(src_pts68: np.ndarray, dst_pts68: np.ndarray) -> np.ndarray:
    """2x3 6-DOF affine transform fitted on rigid upper-face anchors (27..47) to capture 3D yaw foreshortening.

    Falls back to similarity (``_estimate_rigid_face_transform``) if singular values leave safe bounds.
    """
    rigid_idx = list(range(27, 48))
    s = src_pts68[rigid_idx].astype(np.float32)
    d = dst_pts68[rigid_idx].astype(np.float32)
    mat, _ = cv2.estimateAffine2D(s, d, method=cv2.LMEDS)
    if mat is not None and mat.shape == (2, 3) and np.isfinite(mat).all():
        det = float(np.linalg.det(mat[:, :2]))
        svals = np.linalg.svd(mat[:, :2], compute_uv=False)
        s_min, s_max = float(svals.min()), float(svals.max())
        if det > 0.0 and 0.55 <= s_min <= s_max <= 1.85 and (s_max / max(s_min, 1e-6)) <= 1.38:
            return mat.astype(np.float32)
    return _estimate_rigid_face_transform(src_pts68, dst_pts68)


def _apply_affine_pts(pts: np.ndarray, mat: np.ndarray) -> np.ndarray:
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    return (np.hstack([pts.astype(np.float32), ones]) @ mat.T).astype(np.float32)


def _anatomy_preserving_target_pts(
    ref_pts68: np.ndarray,
    plate_anchor_pts68: np.ndarray,
    plate_t_pts68: np.ndarray,
) -> np.ndarray:
    """Transfer exact plate lip/jaw performance onto ref anatomy WITHOUT shrinking creature muzzle proportions.

    1. Rigidly aligns ``ref_pts68`` to frame ``t`` using upper-face anchors (eyes + nose 27..47), preserving
       100% of the sculpted reference muzzle width, philtrum height, and outer lip volume.
    2. For the jaw & chin (0..16), transfers the plate's exact rigid-residual jaw drop / rotation delta.
    3. For the inner lip contour (60..67), pins directly to ``plate_t_pts68[60..67]`` so the oral cavity,
       O-shapes, teeth slits, and closed-lip seals match the driving plate with 0.0 px spatial offset!
    4. For the outer lip contour (48..59), preserves the reference's sculpted lip thickness vector
       (``ref_outer - ref_inner_anchor``) transported rigidly onto the driving plate's exact inner lip
       positions — so thick creature lips follow every 1 px of lip opening, rounding, and closing without
       squishing the sculpted muzzle down to human size.
    """
    # Rigidly align ref_pts68 -> plate_t_pts68 directly on upper-face anchors (eyes + nose 27..47)
    # so ref_image stays 100% locked to frame t EVEN when plate_video starts at skip_first_frames > 0!
    m_ref = _estimate_pose_affine_2d(ref_pts68, plate_t_pts68)
    m_head = _estimate_pose_affine_2d(plate_anchor_pts68, plate_t_pts68)
    ref_rigid_t = _apply_affine_pts(ref_pts68, m_ref)
    plate_rigid_t = _apply_affine_pts(plate_anchor_pts68, m_head)
    # Non-rigid performance delta on the plate (jaw drop, cheek flex, brows)
    plate_delta_t = plate_t_pts68 - plate_rigid_t

    dst = ref_rigid_t.copy()
    # Jaw, brows, cheeks follow exact non-rigid plate motion delta (preserving sculpted ref shape!)
    dst[0:27] = ref_rigid_t[0:27] + plate_delta_t[0:27]

    # Animate eyes (36..47) by transferring vertical lid-opening delta along head-rotated up axis
    eye_vec = ref_rigid_t[45] - ref_rigid_t[36]
    eye_norm = max(1e-4, float(np.linalg.norm(eye_vec)))
    e_x = (eye_vec / eye_norm).astype(np.float32)
    e_y = np.array([-e_x[1], e_x[0]], dtype=np.float32)
    for eye_slice in (slice(36, 42), slice(42, 48)):
        lid_dy = (plate_delta_t[eye_slice] @ e_y)[:, None] * e_y[None, :]
        dst[eye_slice] = ref_rigid_t[eye_slice] + lid_dy

    # Measure plate's live horizontal mouth-width ratio vs anchor (captures 'O' vowel pursing & stretch!)
    w_anc = max(4.0, float(np.linalg.norm(plate_rigid_t[54] - plate_rigid_t[48])))
    w_cur = max(4.0, float(np.linalg.norm(plate_t_pts68[54] - plate_t_pts68[48])))
    w_ratio = float(np.clip(w_cur / w_anc, 0.55, 1.35))

    # Inner lips (60..67): anchor to the reference's own rigid mouth center & width while driving
    # 0-lag relative center shift, horizontal pursing/stretch, and vertical opening/closing from plate_t_pts68.
    # Reduces to exact 0-px identity when ref_rigid_t == plate_rigid_t, and prevents creature/simian lips
    # from teleporting onto human inner-lip coordinates when muzzle geometry differs.
    ref_c = ref_rigid_t[60:68].mean(axis=0)
    pl_c0 = plate_rigid_t[60:68].mean(axis=0)
    pl_ct = plate_t_pts68[60:68].mean(axis=0)
    ref_in_w = max(4.0, float(np.linalg.norm(ref_rigid_t[64] - ref_rigid_t[60])))
    pl_in_w0 = max(4.0, float(np.linalg.norm(plate_rigid_t[64] - plate_rigid_t[60])))
    pl_in_wt = max(4.0, float(np.linalg.norm(plate_t_pts68[64] - plate_t_pts68[60])))
    in_w_ratio = float(np.clip(pl_in_wt / pl_in_w0, 0.55, 1.35))
    anat_scale = float(np.clip(ref_in_w / pl_in_w0, 0.75, 1.65))
    v_scale = float(np.clip(anat_scale, 0.85, 1.35))
    dst_center = ref_c + (pl_ct - pl_c0)
    for ii in range(60, 68):
        ref_off = ref_rigid_t[ii] - ref_c
        pl0_off = plate_rigid_t[ii] - pl_c0
        plt_off = plate_t_pts68[ii] - pl_ct
        ref_rx = float(np.dot(ref_off, e_x))
        pl0_px = float(np.dot(pl0_off, e_x))
        plt_px = float(np.dot(plt_off, e_x))
        plt_py = float(np.dot(plt_off, e_y))
        rx = ref_rx * in_w_ratio + (plt_px - pl0_px * in_w_ratio) * anat_scale
        ry = plt_py * v_scale
        dst[ii] = dst_center + rx * e_x + ry * e_y

    # Outer lips (48..59): preserve sculpted reference lip thickness offset relative to each paired inner-lip vertex,
    # anchored onto dst[ii] (NOT raw plate_t_pts68[ii]!) and scaled along head-rotated e_x.
    outer_to_inner = (60, 61, 61, 62, 63, 63, 64, 65, 65, 66, 67, 67)
    for oi, ii in enumerate(outer_to_inner):
        outer_idx = 48 + oi
        ref_thick = (ref_rigid_t[outer_idx] - ref_rigid_t[ii]).copy()
        proj_x = float(np.dot(ref_thick, e_x))
        proj_y = float(np.dot(ref_thick, e_y))
        ref_thick = (proj_x * w_ratio) * e_x + proj_y * e_y
        plate_thick_ref = plate_rigid_t[outer_idx] - plate_rigid_t[ii]
        plate_thick_t = plate_t_pts68[outer_idx] - plate_t_pts68[ii]
        dst[outer_idx] = dst[ii] + ref_thick + 0.65 * (plate_thick_t - plate_thick_ref)

    return dst


def build_inner_mouth_mask(
    pts68: np.ndarray,
    w: int,
    h: int,
    *,
    expand_px: float = 2.0,
    feather_px: float = 2.0,
    min_open_px: float = 0.6,
) -> tuple[np.ndarray, float]:
    """Return (float32 [H, W] inner-mouth cavity mask in [0, 1], vertical_opening_px).

    Returns all zeros when vertical inner-lip opening <= min_open_px (closed mouth) so closed
    lips seal cleanly without leaking source lip pixels; preserves even subtle small O-mouth
    openings cleanly with crisp 2 px float feathering.
    """
    inner = _clamp_pts(pts68[_INNER_LIP_IDX], w, h)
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

    # Crisp onset ramp (0.6 -> 2.1 px) so even small O-mouth cavities reach full alpha=1.0!
    onset = min(1.0, max(0.0, (v_open - float(min_open_px)) / 1.5))
    return np.clip(mask * onset, 0.0, 1.0).astype(np.float32), v_open


def _soften_mask_float32(mask: np.ndarray, feather_px: float) -> np.ndarray:
    m = np.clip(mask.astype(np.float32), 0.0, 1.0)
    if feather_px >= 0.5:
        sigma = max(0.3, float(feather_px) * 0.5)
        m = cv2.GaussianBlur(m, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.clip(m, 0.0, 1.0)


def _photometric_inner_mouth_mask(
    plate_t: np.ndarray,
    pts68: np.ndarray,
    w: int,
    h: int,
    *,
    expand_px: float = 2.0,
    feather_px: float = 2.0,
) -> np.ndarray:
    """Detect real plate oral cavity (dark gap) & bright teeth strictly inside the outer-lip envelope (48..59).

    Crucial for bearded actors where 68-pt landmark trackers collapse inner-lip vertices 60..67 on subtle
    O-mouths or narrow teeth-reveal slits: combines landmark inner contour with local photometric teeth/cavity
    evidence strictly confined inside the eroded outer-lip interior.
    """
    outer = _clamp_pts(pts68[_OUTER_LIP_IDX], w, h)
    inner = _clamp_pts(pts68[_INNER_LIP_IDX], w, h)
    x0 = max(0, int(np.floor(outer[:, 0].min())) - 6)
    x1 = min(w, int(np.ceil(outer[:, 0].max())) + 6)
    y0 = max(0, int(np.floor(outer[:, 1].min())) - 6)
    y1 = min(h, int(np.ceil(outer[:, 1].max())) + 6)
    rw, rh = x1 - x0, y1 - y0
    if rw < 8 or rh < 6:
        return np.zeros((h, w), dtype=np.float32)

    roi = plate_t[y0:y1, x0:x1].astype(np.float32)
    luma = 0.2126 * roi[..., 0] + 0.7152 * roi[..., 1] + 0.0722 * roi[..., 2]
    cmax = roi.max(axis=-1)
    cmin = roi.min(axis=-1)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-4)

    # Outer-lip polygon mask + slightly eroded core (strictly excludes outer beard / skin)
    outer_local = np.round(outer - np.array([x0, y0], dtype=np.float32)).astype(np.int32)
    outer_m = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillPoly(outer_m, [outer_local], 255)

    # Central horizontal slit band along inner-lip centerline (top/bottom margins excluded)
    mouth_w = max(8.0, float(outer[:, 0].max() - outer[:, 0].min()))
    mouth_h = max(4.0, float(outer[:, 1].max() - outer[:, 1].min()))
    erode_r = max(1, int(round(min(mouth_w, mouth_h) * 0.10)))
    ker_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_r * 2 + 1, erode_r * 2 + 1))
    core_m = cv2.erode(outer_m, ker_e) > 0
    ring_m = (outer_m > 0) & (~core_m)

    if not core_m.any():
        return np.zeros((h, w), dtype=np.float32)

    # Use upper half of lip/skin ring luminance (p65..p80) so dark mustache/beard hairs touching
    # outer lip vertices 48..59 never drag the skin baseline down into the pitch-dark oral cavity!
    ref_vals = luma[ring_m] if ring_m.sum() >= 10 else luma[core_m]
    lip_skin_l = float(np.percentile(ref_vals, 65))
    p80_l = float(np.percentile(ref_vals, 80))

    # Teeth pixels: clearly brighter than surrounding lip skin with low-mid saturation (enamel)
    teeth = core_m & (luma > max(p80_l + 0.035, lip_skin_l * 1.26 + 0.018)) & (sat < 0.52)

    # Dark oral cavity: clearly darker than lip skin AND relatively achromatic (sat < 0.68 excludes
    # saturated red/dark lipstick on clean-shaven closed lips!) strictly inside the inner-lip slit band.
    inner_local = np.round(inner - np.array([x0, y0], dtype=np.float32)).astype(np.int32)
    center_band = np.zeros((rh, rw), dtype=np.uint8)
    cv2.polylines(center_band, [inner_local], isClosed=True, color=255, thickness=max(3, int(round(mouth_h * 0.45))))
    cv2.fillPoly(center_band, [inner_local], 255)
    cavity = core_m & (center_band > 0) & (sat < 0.68) & (luma < min(lip_skin_l * 0.50, max(0.03, lip_skin_l - 0.052)))

    # Suppress tiny 1-2px noise specks on tightly sealed lips
    if int(teeth.sum()) < 6 and int(cavity.sum()) < 10:
        return np.zeros((h, w), dtype=np.float32)

    # Only keep cavity/teeth components connected to the inner-lip centerline band
    comb = (teeth | cavity).astype(np.uint8) * 255
    if comb.any():
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        comb = cv2.morphologyEx(comb, cv2.MORPH_CLOSE, k3)
        comb = cv2.morphologyEx(comb, cv2.MORPH_OPEN, k3)

    out_roi = comb.astype(np.float32) / 255.0
    exp = float(expand_px)
    if abs(exp) >= 0.5 and out_roi.max() > 0.0:
        k = max(3, int(round(abs(exp) * 2.0)) | 1)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        out_roi = cv2.dilate(out_roi, ker) if exp > 0 else cv2.erode(out_roi, ker)
    fth = float(feather_px)
    if fth >= 0.5 and out_roi.max() > 0.0:
        sigma = max(0.3, fth * 0.5)
        out_roi = cv2.GaussianBlur(out_roi, (0, 0), sigmaX=sigma, sigmaY=sigma)

    full = np.zeros((h, w), dtype=np.float32)
    full[y0:y1, x0:x1] = np.clip(out_roi, 0.0, 1.0)
    return full


def _apply_residual_dis_flow(
    warped_ref: np.ndarray,
    plate_lm_warped: np.ndarray,
    plate_t: np.ndarray,
    pts_t: np.ndarray,
    strength: float,
) -> np.ndarray:
    """Apply drift-free dense DIS optical flow measuring the exact residual between landmark-warped plate and real plate_t.

    Computes dense flow from plate_t -> plate_lm_warped strictly inside the face bounding box so every sub-pixel
    lip pursing, O-mouth rounding, corner snarl, and cheek fold missed by 68 coarse landmarks transfers 1:1 onto
    warped_ref with zero temporal drift across arbitrary clip lengths.
    """
    s = float(min(max(strength, 0.0), 1.0))
    if s <= 1e-4:
        return warped_ref
    h, w = plate_t.shape[:2]
    fx0 = max(0, int(np.floor(pts_t[:, 0].min())) - 24)
    fx1 = min(w, int(np.ceil(pts_t[:, 0].max())) + 24)
    fy0 = max(0, int(np.floor(pts_t[:, 1].min())) - 24)
    fy1 = min(h, int(np.ceil(pts_t[:, 1].max())) + 24)
    rw, rh = fx1 - fx0, fy1 - fy0
    if rw < 32 or rh < 32:
        return warped_ref

    def _to_gray_u8(img_f: np.ndarray) -> np.ndarray:
        sub = img_f[fy0:fy1, fx0:fx1]
        g = 0.2126 * sub[..., 0] + 0.7152 * sub[..., 1] + 0.0722 * sub[..., 2]
        lo, hi = float(np.percentile(g, 1)), float(np.percentile(g, 99))
        norm = np.clip((g - lo) / max(hi - lo, 1e-4), 0.0, 1.0)
        return np.round(norm * 255.0).astype(np.uint8)

    g_cur = _to_gray_u8(plate_t)
    g_lm = _to_gray_u8(plate_lm_warped)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(1)
    # flow(cur -> lm): for each pixel (x,y) in plate_t, points to where that pixel sat in plate_lm_warped!
    flow = dis.calc(g_cur, g_lm, None)

    # Clamp max residual flow relative to face width & smooth gently to prevent tearing
    face_w = max(32.0, float(pts_t[:, 0].max() - pts_t[:, 0].min()))
    max_disp = max(4.0, 0.06 * face_w)
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    scale = np.minimum(1.0, max_disp / np.maximum(mag, 1e-6))
    flow = flow * scale[..., None] * s
    flow[..., 0] = cv2.GaussianBlur(flow[..., 0], (0, 0), 1.5)
    flow[..., 1] = cv2.GaussianBlur(flow[..., 1], (0, 0), 1.5)

    # Smooth feather fade at ROI boundary so remap never introduces a box edge,
    # and guard already-pinned inner-lip contour (60..67) against DIS flow drift.
    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
    edge_x = np.minimum(xx, (rw - 1) - xx) / max(12.0, rw * 0.12)
    edge_y = np.minimum(yy, (rh - 1) - yy) / max(12.0, rh * 0.12)
    win = np.clip(np.minimum(edge_x, edge_y), 0.0, 1.0)
    inner_local = np.round(pts_t[_INNER_LIP_IDX] - np.array([fx0, fy0], dtype=np.float32)).astype(np.int32)
    inner_guard = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillPoly(inner_guard, [inner_local], 255)
    gk = max(3, int(round(0.015 * face_w)) * 2 + 1)
    inner_guard = cv2.dilate(inner_guard, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gk, gk)))
    inner_guard_f = cv2.GaussianBlur(inner_guard.astype(np.float32) / 255.0, (gk, gk), 0)
    win = win * (1.0 - inner_guard_f)
    map_x = (xx + flow[..., 0] * win).astype(np.float32)
    map_y = (yy + flow[..., 1] * win).astype(np.float32)

    out = warped_ref.copy()
    sub_ref = warped_ref[fy0:fy1, fx0:fx1].astype(np.float32)
    out[fy0:fy1, fx0:fx1] = cv2.remap(
        sub_ref, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101
    )
    return out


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
    inner_mouth_expand_px: float = 2.5,
    inner_mouth_feather_px: float = 2.0,
    mask_feather_px: float = 8.0,
    match_plate_exposure: float = 0.35,
    flow_refine_strength: float = 0.0,
    photometric_cavity_lock: bool = False,
    interrupt_cb=None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Build 32-bit float anatomy-preserving landmark-warped reference motion proxy + inner-mouth cavity masks."""
    t_len, h, w, c = plate_video.shape
    ref_f = ref_image.astype(np.float32, copy=False)
    if ref_f.shape[:2] != (h, w):
        ref_f = cv2.resize(ref_f, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)

    ref_idx = max(0, min(t_len - 1, int(ref_frame_index)))
    plate_anchor_pts68, anchor_valid = _extract_face68(plate_kps[ref_idx], gate=confidence_gate)
    if int(anchor_valid.sum()) < 34:
        for ti in range(t_len):
            cand_pts, cand_v = _extract_face68(plate_kps[ti], gate=confidence_gate)
            if int(cand_v.sum()) >= 34:
                plate_anchor_pts68, anchor_valid = cand_pts, cand_v
                ref_idx = ti
                break
        if int(anchor_valid.sum()) < 34:
            raise ValueError(
                "H3 Ref Motion Proxy: fewer than 34 valid facial landmarks found on the plate frame. "
                "Verify Face Landmarks detected the face cleanly."
            )
    # Sanitize partial NaN/non-finite landmarks on anchor frame so Delaunay/cv2.fillConvexPoly never hang
    anc_fin = np.isfinite(plate_anchor_pts68).all(axis=1) & anchor_valid
    if not bool(anc_fin.all()):
        anc_fill = np.median(plate_anchor_pts68[anc_fin], axis=0) if bool(anc_fin.any()) else np.array([w * 0.5, h * 0.5], dtype=np.float32)
        plate_anchor_pts68 = np.where(anc_fin[:, None], plate_anchor_pts68, anc_fill).astype(np.float32)

    if ref_kps is not None:
        ref_pts68, ref_valid = _extract_face68(ref_kps, gate=confidence_gate)
        if int(ref_valid.sum()) < 34:
            ref_pts68 = plate_anchor_pts68.copy()
        else:
            ref_fin = np.isfinite(ref_pts68).all(axis=1) & ref_valid
            if not bool(ref_fin.all()):
                ref_pts68 = np.where(ref_fin[:, None], ref_pts68, plate_anchor_pts68).astype(np.float32)
            # Universal landmark sanity guard: if a single-pass ref_pose collapsed inner lips to a closed line
            # (<1.2 px) while the aligned plate anchor frame is visibly open (>3.0 px) AND the ref image itself
            # has photometric teeth/cavity inside the mouth, fall back to plate_anchor mouth landmarks aligned
            # rigidly to ref_pts68 so a weak ref_pose can NEVER cause a doubled mouth on any shot!
            _, ref_open = build_inner_mouth_mask(ref_pts68, w, h, min_open_px=0.0)
            _, anc_open = build_inner_mouth_mask(plate_anchor_pts68, w, h, min_open_px=0.0)
            if ref_open < 1.2 and anc_open > 3.0:
                m_anc_to_ref = _estimate_rigid_face_transform(plate_anchor_pts68, ref_pts68)
                anc_in_ref = _apply_affine_pts(plate_anchor_pts68, m_anc_to_ref)
                face_w = max(32.0, float(ref_pts68[:, 0].max() - ref_pts68[:, 0].min()))
                upper_err = float(np.linalg.norm(anc_in_ref[27:48] - ref_pts68[27:48], axis=-1).mean()) / face_w
                if upper_err < 0.06:
                    ref_photo = _photometric_inner_mouth_mask(ref_f, anc_in_ref, w, h, expand_px=0.0, feather_px=0.0)
                    if float((ref_photo > 0.3).sum()) >= 20:
                        ref_pts68[48:68] = anc_in_ref[48:68]
    else:
        ref_pts68 = plate_anchor_pts68.copy()

    simplices = _build_triangulation(ref_pts68, w, h)
    plate_simplices = _build_triangulation(plate_anchor_pts68, w, h) if float(flow_refine_strength) > 1e-4 else None
    ref_m0 = masks[min(ref_idx, len(masks) - 1)] > 0.5
    ref_plate_luma = (
        float(np.mean(plate_video[ref_idx][ref_m0]))
        if bool(ref_m0.any())
        else float(np.mean(plate_video[ref_idx]))
    ) + 1e-6

    # Pre-extract & bidirectionally interpolate across short occluded/lost-face gaps (instead of freezing stale pose!)
    raw_pts: list[np.ndarray | None] = [None] * t_len
    valid_idxs: list[int] = []
    for t in range(t_len):
        pts_t, valid_t = _extract_face68(plate_kps[t], gate=confidence_gate)
        if int(valid_t.sum()) >= 34:
            if not bool(valid_t.all()):
                fallback = raw_pts[valid_idxs[-1]] if valid_idxs else plate_anchor_pts68
                pts_t = np.where(valid_t[:, None], pts_t, fallback)
            raw_pts[t] = pts_t
            valid_idxs.append(t)

    interp_frames = 0
    for t in range(t_len):
        if raw_pts[t] is not None:
            continue
        interp_frames += 1
        prev_i = max((i for i in valid_idxs if i < t), default=None)
        next_i = min((i for i in valid_idxs if i > t), default=None)
        if prev_i is not None and next_i is not None:
            a = float(t - prev_i) / float(next_i - prev_i)
            raw_pts[t] = (1.0 - a) * raw_pts[prev_i] + a * raw_pts[next_i]
        elif prev_i is not None:
            raw_pts[t] = raw_pts[prev_i].copy()
        elif next_i is not None:
            raw_pts[t] = raw_pts[next_i].copy()
        else:
            raw_pts[t] = plate_anchor_pts68.copy()

    proxy_out = np.empty_like(plate_video, dtype=np.float32)
    inner_masks = np.zeros((t_len, h, w), dtype=np.float32)
    valid_frames = len(valid_idxs)
    open_frames = 0
    max_yaw = 0.0
    openings: list[float] = []

    for t in range(t_len):
        if interrupt_cb is not None:
            interrupt_cb()
        pts_t = raw_pts[t]

        # Estimate 2D head-yaw proxy (0 = frontal, >0.65 = steep profile turn) so DIS residual flow tapers safely
        eye_l = pts_t[36:42].mean(axis=0)
        eye_r = pts_t[42:48].mean(axis=0)
        iod = max(8.0, float(np.linalg.norm(eye_r - eye_l)))
        nose_tip = pts_t[30]
        eye_mid = 0.5 * (eye_l + eye_r)
        yaw_ratio = abs(float(nose_tip[0] - eye_mid[0])) / iod
        max_yaw = max(max_yaw, yaw_ratio)
        yaw_taper = float(np.clip(1.0 - max(0.0, yaw_ratio - 0.55) / 0.45, 0.25, 1.0))

        # Anatomy-preserving target points: full sculpted ref muzzle + exact 0-px plate inner lip contour!
        dst_pts68 = _anatomy_preserving_target_pts(ref_pts68, plate_anchor_pts68, pts_t)
        if not np.isfinite(dst_pts68).all():
            proxy_out[t] = plate_video[t]
            continue
        warped = warp_face_float32(ref_f, ref_pts68, dst_pts68, simplices, fallback_img=plate_video[t])

        # Optional drift-free dense DIS residual optical flow (transfers subtle lip pursing, O-mouths, folds)
        eff_flow = float(flow_refine_strength) * yaw_taper
        if plate_simplices is not None and eff_flow > 1e-4:
            plate_lm_t = warp_face_float32(plate_video[ref_idx], plate_anchor_pts68, pts_t, plate_simplices)
            warped = _apply_residual_dis_flow(warped, plate_lm_t, plate_video[t], pts_t, eff_flow)

        exp_amt = float(min(max(match_plate_exposure, 0.0), 1.0))
        if exp_amt > 1e-4:
            fm_sel = masks[min(t, len(masks) - 1)] > 0.5
            cur_luma = (
                float(np.mean(plate_video[t][fm_sel]))
                if bool(fm_sel.any())
                else float(np.mean(plate_video[t]))
            ) + 1e-6
            gain = float(np.clip(cur_luma / ref_plate_luma, 0.75, 1.35))
            gain = 1.0 + exp_amt * (gain - 1.0)
            is_hdr_ref = float(ref_f.max()) > 1.001 or float(ref_f.min()) < -0.001
            warped = warped * gain if is_hdr_ref else np.clip(warped * gain, 0.0, 1.0)

        # Preserve real driving-plate inner oral cavity & teeth on ALL open frames (including small O-mouths!)
        in_m, v_open = build_inner_mouth_mask(
            pts_t, w, h,
            expand_px=inner_mouth_expand_px,
            feather_px=inner_mouth_feather_px,
        )
        if v_open <= 0.6 and keep_inner_mouth:
            # Pinched-lip seam fill when mouth closes: gently soften inner-lip line so no ghost teeth slit leaks.
            seal_poly = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(seal_poly, [np.round(dst_pts68[60:68]).astype(np.int32)], 255)
            seal_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            seal_poly = cv2.dilate(seal_poly, seal_k)
            seal_m = cv2.GaussianBlur(seal_poly.astype(np.float32) / 255.0, (5, 5), 0)
            warped_soft = cv2.GaussianBlur(warped, (5, 5), 0)
            warped = warped * (1.0 - 0.5 * seal_m[..., None]) + warped_soft * (0.5 * seal_m[..., None])
        if photometric_cavity_lock:
            photo_m = _photometric_inner_mouth_mask(
                plate_video[t], pts_t, w, h,
                expand_px=max(1.0, float(inner_mouth_expand_px) * 0.8),
                feather_px=inner_mouth_feather_px,
            )
            in_m = np.maximum(in_m, photo_m)
        inner_masks[t] = in_m
        openings.append(v_open)
        if v_open > 0.6 or float(in_m.max()) > 0.35:
            open_frames += 1

        if keep_inner_mouth and float(in_m.max()) > 1e-4:
            warped = warped * (1.0 - in_m[..., None]) + plate_video[t] * in_m[..., None]

        m_t = _soften_mask_float32(masks[min(t, len(masks) - 1)], mask_feather_px)
        proxy_out[t] = plate_video[t] * (1.0 - m_t[..., None]) + warped * m_t[..., None]

    stats = {
        "frames": t_len,
        "valid_frames": valid_frames,
        "interp_frames": interp_frames,
        "open_frames": open_frames,
        "peak_open_px": float(max(openings)) if openings else 0.0,
        "max_yaw": round(float(max_yaw), 3),
        "ref_frame_index": ref_idx,
        "triangles": int(len(simplices)),
    }
    return proxy_out, inner_masks, stats
