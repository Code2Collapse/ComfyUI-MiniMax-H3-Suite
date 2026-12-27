"""Rasterise a swap's driving landmarks into a control video.

The Fun ControlNet-Union takes Canny, Depth, HED, MLSD or Pose. This renders
the Pose form, for the landmark groups a given swap scope drives.

The edge tables below are per GROUP, so excluding a group excludes its lines
by construction rather than by a filter someone can forget to apply.

The jaw chain IS here. It carries head pose and chin drop as well as skull
shape, and `drive_jaw=False` drops it at call time for the cases where
identity matters more than pose - see swap_regions.py.

Pupils are drawn as a short cross rather than a chain: they are single points,
and a dot one pixel across survives neither the VAE encode nor the model's
patchify. A cross of a few pixels does, and its centre is still the gaze.

Detector-agnostic: it takes COCO-WholeBody 133 keypoints, which is what
DWPose, SDPose and ViTPose-wholebody all emit. SDPose (arXiv 2509.24980) is
the stronger detector - 72.8 AP on COCO-WholeBody against DWPose's ~66, and
notably better out of domain - but it is a different source for the same
array, not a different contract.
"""

from __future__ import annotations

import numpy as np

try:
    import cv2 as _cv2
except Exception:  # noqa: BLE001 - optional fast path; pure-numpy fallback stays intact
    _cv2 = None

from .swap_regions import (
    FACE,
    GROUPS,
    N_EXTENDED,
    N_WHOLEBODY,
    PUPILS,
    SwapRegionError,
    scope_groups,
    select,
)

RENDER_STYLES: tuple[str, ...] = (
    "openpose_dots",
    "swap_lines",
    "dense_620_mesh",
    "dense_620_plus_micro_texture",
    "speaking_micro_texture",
    "dense_cavity_and_lips",
    "vids_normal_cavity",
    "plate_guided_lips",
)

_F = FACE[0]


def _chain(*idx: int) -> tuple[tuple[int, int], ...]:
    return tuple(zip(idx[:-1], idx[1:]))


def _loop(start: int, stop: int) -> tuple[tuple[int, int], ...]:
    pts = list(range(start, stop))
    return tuple(zip(pts, pts[1:])) + ((pts[-1], pts[0]),)


def _face(edges: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    return tuple((a + _F, b + _F) for a, b in edges)


# COCO-17 body. Head points 0-4 are deliberately omitted: the face groups carry
# the head, and the COCO nose/eye/ear points are far coarser than the 68-point
# face block that sits beside them.
BODY_EDGES = (
    (5, 7), (7, 9), (6, 8), (8, 10),          # arms
    (5, 6), (5, 11), (6, 12), (11, 12),        # torso
    (11, 13), (13, 15), (12, 14), (14, 16),    # legs
)

_HAND_CHAINS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12),
                (0, 13, 14, 15, 16), (0, 17, 18, 19, 20))


def _hand(base: int) -> tuple[tuple[int, int], ...]:
    out: list[tuple[int, int]] = []
    for chain in _HAND_CHAINS:
        out.extend((a + base, b + base) for a, b in _chain(*chain))
    return tuple(out)


GROUP_EDGES: dict[str, tuple[tuple[int, int], ...]] = {
    # An OPEN chain, ear to chin to ear. Closing it would draw a line straight
    # across the eyes.
    "jaw": _face(_chain(*range(0, 17))),
    "body": BODY_EDGES,
    "feet": ((15, 17), (15, 18), (15, 19), (16, 20), (16, 21), (16, 22)),
    "left_hand": _hand(GROUPS["left_hand"][0]),
    "right_hand": _hand(GROUPS["right_hand"][0]),
    "brows": _face(_chain(17, 18, 19, 20, 21) + _chain(22, 23, 24, 25, 26)),
    "nose": _face(_chain(27, 28, 29, 30) + _chain(31, 32, 33, 34, 35)),
    "eyes": _face(_loop(36, 42) + _loop(42, 48)),
    "mouth": _face(_loop(48, 60) + _loop(60, 68)),
}

# Per-group colour. A control image is read by the model as pixels, so giving
# each group its own hue is what lets it tell a mouth line from an eyebrow -
# the same reason OpenPose renders limbs in distinct colours.
GROUP_COLOUR: dict[str, tuple[float, float, float]] = {
    "jaw": (0.55, 0.75, 1.00),
    "pupils": (1.00, 1.00, 1.00),
    "body": (0.00, 0.60, 1.00),
    "feet": (0.00, 0.85, 0.75),
    "left_hand": (1.00, 0.70, 0.10),
    "right_hand": (0.95, 0.45, 0.10),
    "brows": (0.70, 0.45, 1.00),
    "nose": (0.30, 0.90, 0.45),
    "eyes": (1.00, 0.95, 0.35),
    "mouth": (1.00, 0.30, 0.45),
}


def scope_edges(scope: str, *, drive_jaw: bool = True, drive_mouth: bool = True
                ) -> list[tuple[tuple[int, int], tuple[float, float, float]]]:
    """Every (edge, colour) a scope draws."""
    out = []
    for group in scope_groups(scope, drive_jaw=drive_jaw,
                              drive_mouth=drive_mouth):
        colour = GROUP_COLOUR[group]
        for edge in GROUP_EDGES.get(group, ()):
            out.append((edge, colour))
    return out


def _line(img: np.ndarray, x0: int, y0: int, x1: int, y1: int,
          colour: tuple[float, float, float], width: int) -> None:
    """Bresenham with a square nib. Kept pure NumPy on purpose: the swap_lines
    pixels must stay identical for saved workflows (cv2 anti-aliasing changed them)."""
    h, w = img.shape[:2]
    dx, dy = abs(x1 - x0), -abs(y1 - y0)
    sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
    err = dx + dy
    r = max(0, width // 2)
    while True:
        lo_y, hi_y = max(0, y0 - r), min(h, y0 + r + 1)
        lo_x, hi_x = max(0, x0 - r), min(w, x0 + r + 1)
        if hi_y > lo_y and hi_x > lo_x:
            img[lo_y:hi_y, lo_x:hi_x] = colour
        if x0 == x1 and y0 == y1:
            return
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def _dot(img: np.ndarray, x: int, y: int,
         colour: tuple[float, float, float], radius: int) -> None:
    """Filled circular dot (OpenPose face-keypoint style) with cv2 fast path."""
    r = max(1, int(radius))
    if _cv2 is not None:
        _cv2.circle(img, (int(x), int(y)), r,
                    (float(colour[0]), float(colour[1]), float(colour[2])),
                    thickness=-1, lineType=_cv2.LINE_AA)
        return
    h, w = img.shape[:2]
    lo_y, hi_y = max(0, y - r), min(h, y + r + 1)
    lo_x, hi_x = max(0, x - r), min(w, x + r + 1)
    if hi_y <= lo_y or hi_x <= lo_x:
        return
    yy, xx = np.ogrid[lo_y:hi_y, lo_x:hi_x]
    mask = (yy - y) ** 2 + (xx - x) ** 2 <= r * r
    img[lo_y:hi_y, lo_x:hi_x][mask] = colour


def _poly_fill(img: np.ndarray, pts_xy: np.ndarray, colour: tuple[float, float, float]) -> None:
    """Filled polygon (cv2 fast path + pure-NumPy scanline fallback)."""
    if pts_xy.shape[0] < 3:
        return
    if _cv2 is not None:
        pts_i = np.round(pts_xy).astype(np.int32).reshape((-1, 1, 2))
        _cv2.fillPoly(img, [pts_i], (float(colour[0]), float(colour[1]), float(colour[2])), lineType=_cv2.LINE_AA)
        return
    h, w = img.shape[:2]
    y0 = max(0, int(np.floor(pts_xy[:, 1].min())))
    y1 = min(h - 1, int(np.ceil(pts_xy[:, 1].max())))
    n = pts_xy.shape[0]
    for y in range(y0, y1 + 1):
        yc = y + 0.5
        xs: list[float] = []
        for i in range(n):
            ax, ay = pts_xy[i]
            bx, by = pts_xy[(i + 1) % n]
            if (ay <= yc < by) or (by <= yc < ay):
                xs.append(ax + (yc - ay) * (bx - ax) / (by - ay))
        xs.sort()
        for k in range(0, len(xs) - 1, 2):
            lo = max(0, int(np.floor(xs[k])))
            hi = min(w - 1, int(np.ceil(xs[k + 1])))
            if hi >= lo:
                img[y, lo:hi + 1] = colour


def _poly_stroke(img: np.ndarray, pts_xy: np.ndarray, colour: tuple[float, float, float],
                 thickness: int, closed: bool = True) -> None:
    """Anti-aliased polyline stroke (cv2 fast path + _line fallback)."""
    if pts_xy.shape[0] < 2:
        return
    t = max(1, int(thickness))
    if _cv2 is not None:
        pts_i = np.round(pts_xy).astype(np.int32).reshape((-1, 1, 2))
        _cv2.polylines(img, [pts_i], bool(closed),
                       (float(colour[0]), float(colour[1]), float(colour[2])),
                       thickness=t, lineType=_cv2.LINE_AA)
        return
    n = pts_xy.shape[0]
    end = n if closed else n - 1
    for i in range(end):
        a = pts_xy[i]
        b = pts_xy[(i + 1) % n]
        _line(img, int(round(a[0])), int(round(a[1])), int(round(b[0])), int(round(b[1])), colour, t)


REST_MAR = 0.08  # the largest mouth opening (over 0.75 eye distances) that still counts as a closed, resting mouth


def _yaw_invariant_mar_denom(f68: np.ndarray, gate: float, mw: float) -> tuple[float, float]:
    """Return (denom, iod) using inter-ocular distance, mouth width, and vertical face height
    so MAR stays yaw-invariant even in near-profile views where horizontal spans foreshorten."""
    eyes_l = f68[36:42]
    eyes_r = f68[42:48]
    iod = 0.0
    eye_mid = None
    has_l = bool((eyes_l[:, 2] >= gate).any())
    has_r = bool((eyes_r[:, 2] >= gate).any())
    if has_l and has_r:
        el = eyes_l[eyes_l[:, 2] >= gate, :2].mean(axis=0)
        er = eyes_r[eyes_r[:, 2] >= gate, :2].mean(axis=0)
        iod = float(np.linalg.norm(er - el))
        eye_mid = 0.5 * (el + er)
    elif has_l:
        eye_mid = eyes_l[eyes_l[:, 2] >= gate, :2].mean(axis=0)
    elif has_r:
        eye_mid = eyes_r[eyes_r[:, 2] >= gate, :2].mean(axis=0)
    v_face = 0.0
    if f68[8, 2] >= gate:
        if eye_mid is not None:
            v_face = float(np.linalg.norm(f68[8, :2] - eye_mid))
        elif f68[27, 2] >= gate:
            v_face = float(np.linalg.norm(f68[8, :2] - f68[27, :2]))
    # Eye distance first. The face height takes over only when the head is turned (eye distance foreshortened), and the
    # mouth width only when nothing else is visible: a wide open or smiling mouth must not read as more closed.
    denom = iod * 0.75 if iod >= 2.0 else 0.0
    if denom < 0.8 * v_face * 0.42:
        denom = v_face * 0.42
    denom = max(2.0, denom if denom > 0.0 else float(mw))
    return denom, iod


def extract_lip_motion(
    keypoints: np.ndarray,
    *,
    confidence_gate: float = 0.3,
    closed_mar_threshold: float = 0.045,
) -> dict:
    """Extract 100% video-driven (audio-free) per-frame lip motion metrics from [T, 133+, 3] keypoints.

    Returns a JSON-serialisable dict:
      - aperture:  [T] float in 0..1 (0 = sealed lips, 1 = wide open speech/roar)
      - velocity:  [T] float in 0..1 (normalised inter-frame lip + jaw articulation speed)
      - closed:    [T] bool (True when inner lip vertical gap < closed_mar_threshold * denom)
      - jaw_drop:  [T] float in 0..1 (chin-to-nose drop relative to clip's closed-lip baseline)
      - raw_mar:   [T] float (inner_height / yaw_invariant_denom)
      - valid:     [T] bool (True when mouth landmarks passed the gate)
    """
    arr = np.asarray(keypoints, dtype=np.float32)
    T = int(arr.shape[0]) if arr.ndim == 3 else 0
    raw_mar = np.zeros(T, dtype=np.float32)
    raw_jaw = np.zeros(T, dtype=np.float32)
    valid = np.zeros(T, dtype=bool)
    gate = min(float(confidence_gate), 0.05)

    for t in range(T):
        f = arr[t, FACE[0]:FACE[1]]
        if f.shape[0] < 68:
            continue
        # Mouth corners (48, 54) and inner lip top (61,62,63) / bottom (67,66,65)
        c_ok = (f[48, 2] >= gate) and (f[54, 2] >= gate)
        in_ok = all(f[i, 2] >= gate for i in (61, 62, 63, 65, 66, 67))
        if not (c_ok and in_ok):
            continue
        mw = float(np.linalg.norm(f[54, :2] - f[48, :2]))
        if mw < 1.5:
            continue
        v1 = float(np.linalg.norm(f[61, :2] - f[67, :2]))
        v2 = float(np.linalg.norm(f[62, :2] - f[66, :2]))
        v3 = float(np.linalg.norm(f[63, :2] - f[65, :2]))
        inner_h = (v1 + 2.0 * v2 + v3) / 4.0

        denom, iod = _yaw_invariant_mar_denom(f, gate, mw)
        if iod >= 2.0 and f[8, 2] >= gate and f[30, 2] >= gate:
            raw_jaw[t] = float(np.linalg.norm(f[8, :2] - f[30, :2])) / max(2.0, iod)
        raw_mar[t] = inner_h / denom
        valid[t] = True

    # Subtract clip's p05 resting baseline (capped at 0.08 so always-open clips retain nonzero aperture).
    mar_floor = float(np.percentile(raw_mar[valid], 5)) if valid.any() else 0.0
    # A resting baseline is small. A clip whose mouth never closes has a large p05: that is an open mouth, not a rest
    # pose, so at most REST_MAR of it is taken off.
    mar_rel = np.maximum(raw_mar - max(min(mar_floor, REST_MAR), float(closed_mar_threshold) * 0.6), 0.0)
    mar_scale = max(0.28, float(np.percentile(mar_rel[valid], 95)) if valid.any() else 0.35)
    aperture = np.clip(mar_rel / max(mar_scale, 1e-4), 0.0, 1.0)
    eff_closed_thresh = max(float(closed_mar_threshold), mar_floor + 0.01) if mar_floor < REST_MAR else float(closed_mar_threshold)
    closed = (raw_mar < eff_closed_thresh) & valid

    # Relative jaw drop above clip's closed/rest baseline
    jaw_drop = np.zeros(T, dtype=np.float32)
    if valid.any() and (raw_jaw > 0).any():
        base_j = float(np.percentile(raw_jaw[raw_jaw > 0], 10))
        span_j = max(0.20, float(np.percentile(raw_jaw[raw_jaw > 0], 98)) - base_j)
        jaw_drop = np.clip((raw_jaw - base_j) / span_j, 0.0, 1.0)

    # Video-only articulation velocity (inter-frame delta of aperture + 0.5 * jaw_drop)
    vel_raw = np.zeros(T, dtype=np.float32)
    if T > 1:
        da = np.abs(np.diff(aperture, prepend=aperture[:1]))
        dj = np.abs(np.diff(jaw_drop, prepend=jaw_drop[:1]))
        vel_raw = da + 0.5 * dj
        # Light 3-frame symmetric max smoothing so H3's 3.4x temporal VAE catches brief plosives
        if T >= 3:
            vel_sm = vel_raw.copy()
            vel_sm[1:-1] = np.maximum(vel_raw[1:-1], 0.55 * np.maximum(vel_raw[:-2], vel_raw[2:]))
            vel_raw = vel_sm
    v_scale = max(0.08, float(np.percentile(vel_raw, 95)) if T > 0 else 0.1)
    velocity = np.clip(vel_raw / v_scale, 0.0, 1.0)

    return {
        "frames": T,
        "valid_frames": int(valid.sum()),
        "closed_frames": int(closed.sum()),
        "closed_mar_threshold": round(float(closed_mar_threshold), 4),
        "peak_aperture": round(float(aperture.max()) if T else 0.0, 4),
        "aperture": [round(float(x), 4) for x in aperture],
        "velocity": [round(float(x), 4) for x in velocity],
        "jaw_drop": [round(float(x), 4) for x in jaw_drop],
        "raw_mar": [round(float(x), 4) for x in raw_mar],
        "closed": [bool(x) for x in closed],
        "valid": [bool(x) for x in valid],
    }


def _render_analytic_face_normal(
    canvas: np.ndarray,
    f68: np.ndarray,
    gate: float,
    mask_t: np.ndarray | None,
) -> None:
    """Synthesise a smooth ViDS-style 3D face/mouth normal proxy map directly from 68 landmarks.

    Standard tangent-space normal map RGB in [0, 1]: neutral facing camera = (0.5, 0.5, 1.0).
    Encodes spherical head/cheek curvature, nose bridge ridge, chin drop, and lip-pillow curvature
    so Fun ControlNet-Union receives a continuous 3D surface signal that survives 32x token stride
    without leaking human skin texture onto creature/simian muzzles.
    """
    h, w = canvas.shape[:2]
    good = f68[f68[:, 2] >= gate, :2]
    if good.shape[0] < 12:
        return
    x0 = max(0, int(np.floor(good[:, 0].min())) - 12)
    y0 = max(0, int(np.floor(good[:, 1].min())) - 12)
    x1 = min(w, int(np.ceil(good[:, 0].max())) + 12)
    y1 = min(h, int(np.ceil(good[:, 1].max())) + 12)
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return

    cx = float(good[:, 0].mean())
    cy = float(good[:, 1].mean())
    rx = max(8.0, float(good[:, 0].max() - good[:, 0].min()) * 0.55)
    ry = max(8.0, float(good[:, 1].max() - good[:, 1].min()) * 0.58)

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    nx = np.clip((xx - cx) / rx, -0.95, 0.95)
    ny = np.clip((yy - cy) / ry, -0.95, 0.95)

    # Add anatomical nose-bridge & mouth-pillow curvature bumps when landmarks exist
    if f68[30, 2] >= gate and f68[27, 2] >= gate:
        # Nose ridge (27..30)
        nose_c = f68[30, :2]
        dx_n = (xx - nose_c[0]) / max(4.0, rx * 0.22)
        dy_n = (yy - nose_c[1]) / max(4.0, ry * 0.28)
        w_n = np.exp(-0.5 * (dx_n * dx_n + dy_n * dy_n))
        nx = np.clip(nx + 0.35 * dx_n * w_n, -0.98, 0.98)
        ny = np.clip(ny + 0.22 * dy_n * w_n, -0.98, 0.98)

    if f68[48, 2] >= gate and f68[54, 2] >= gate and f68[51, 2] >= gate and f68[57, 2] >= gate:
        # Upper & lower lip pillow normals (clear 3D bulge for upper/lower lip parting!)
        mc_x = 0.5 * (f68[48, 0] + f68[54, 0])
        mw = max(6.0, float(np.linalg.norm(f68[54, :2] - f68[48, :2])))
        for lip_idx, sgn in ((51, -1.0), (57, 1.0)):
            ly = float(f68[lip_idx, 1])
            dx_l = (xx - mc_x) / (mw * 0.55)
            dy_l = (yy - ly) / max(3.0, mw * 0.16)
            w_l = np.exp(-0.5 * (dx_l * dx_l + dy_l * dy_l))
            ny = np.clip(ny + 0.48 * sgn * dy_l * w_l, -0.98, 0.98)

    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.04, 1.0))
    nrm = np.stack([nx * 0.5 + 0.5, -ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)

    if mask_t is not None and mask_t.shape[:2] == (h, w):
        m_sub = np.clip(mask_t[y0:y1, x0:x1], 0.0, 1.0)[..., None]
    else:
        r2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        m_sub = np.clip((1.05 - r2) * 3.0, 0.0, 1.0)[..., None]
    canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1.0 - m_sub) + nrm * m_sub


def _overlay_dense_cavity_and_lips(
    canvas: np.ndarray,
    f68: np.ndarray,
    gate: float,
    *,
    fw: int,
    drive_jaw: bool,
    drive_mouth: bool,
    draw_sparse_context: bool,
    closed_mar_threshold: float = 0.045,
) -> None:
    """Paint high-contrast lip silhouette + inner-mouth cavity (or bright sealed seam) sized for H3's 32x stride."""
    if draw_sparse_context:
        # Subtle clean eye, brow, nose & chin-drop guides for head pose alignment
        for grp_idx, col, closed_loop in (
            (list(range(17, 22)), (0.55, 0.40, 0.80), False),
            (list(range(22, 27)), (0.55, 0.40, 0.80), False),
            (list(range(27, 31)), (0.25, 0.72, 0.40), False),
            (list(range(31, 36)), (0.25, 0.72, 0.40), False),
            (list(range(36, 42)), (0.92, 0.88, 0.32), True),
            (list(range(42, 48)), (0.92, 0.88, 0.32), True),
        ):
            sub = f68[grp_idx]
            if (sub[:, 2] >= gate).all():
                _poly_stroke(canvas, sub[:, :2], col, max(1, fw), closed=closed_loop)
        if drive_jaw:
            # Focus jaw contour on the lower chin arc (4..12) so chin drop transfers without hard cheek wires
            jaw_sub = f68[4:13]
            if (jaw_sub[:, 2] >= gate).all():
                _poly_stroke(canvas, jaw_sub[:, :2], (0.45, 0.68, 0.95), max(1, fw), closed=False)

    if not drive_mouth:
        return

    outer = f68[48:60]
    inner = f68[60:68]
    if not ((outer[:, 2] >= gate).all() and (inner[:, 2] >= gate).all()):
        return

    mw = max(4.0, float(np.linalg.norm(outer[6, :2] - outer[0, :2])))
    v1 = float(np.linalg.norm(inner[1, :2] - inner[7, :2]))
    v2 = float(np.linalg.norm(inner[2, :2] - inner[6, :2]))
    v3 = float(np.linalg.norm(inner[3, :2] - inner[5, :2]))
    inner_h = (v1 + 2.0 * v2 + v3) / 4.0
    denom, _ = _yaw_invariant_mar_denom(f68, gate, mw)
    mar = inner_h / denom
    is_open = mar >= float(closed_mar_threshold)

    lip_ring_w = max(1, min(3, fw))
    dot_r = max(2, lip_ring_w)
    # 1) Clean OpenPose-compatible outer-lip contour + landmark dots (NO solid polygon fill, which Fun-ControlNet-Union
    #    can misread as an opaque flat mask blob when combined with inpaint/high strength!)
    _poly_stroke(canvas, outer[:, :2], (0.95, 0.35, 0.50), lip_ring_w, closed=True)
    for pt in outer[:, :2]:
        _dot(canvas, int(round(pt[0])), int(round(pt[1])), (1.0, 1.0, 1.0), dot_r)

    if is_open:
        # 2a) OPEN MOUTH: crisp bright inner-lip contour + landmark dots framing the open cavity (leaves center black)
        _poly_stroke(canvas, inner[:, :2], (0.98, 0.94, 0.98), max(1, lip_ring_w), closed=True)
        for pt in inner[:, :2]:
            _dot(canvas, int(round(pt[0])), int(round(pt[1])), (1.0, 0.92, 0.96), max(1, dot_r - 1))
    else:
        # 2b) CLOSED MOUTH: crisp bright sealed horizontal lip seam (no inner loop)
        mid_top = inner[0:5, :2]
        mid_bot = np.vstack([inner[0:1, :2], inner[7:3:-1, :2]])
        seam = 0.5 * (mid_top + mid_bot)
        _poly_stroke(canvas, seam, (1.0, 0.92, 0.96), max(2, lip_ring_w), closed=False)


def render_swap_control(
    keypoints: np.ndarray,
    scope: str,
    canvas: tuple[int, int],
    *,
    confidence_gate: float = 0.3,
    line_width: int = 4,
    face_line_width: int | None = None,
    drive_jaw: bool = True,
    drive_mouth: bool = True,
    render_style: str = "swap_lines",
    dense_620: list | None = None,
    source_video: np.ndarray | None = None,
    region_masks: np.ndarray | None = None,
    micro_texture_strength: float = 0.75,
    micro_texture_scale: str = "speaking folds",
    depth_normal_video: np.ndarray | None = None,
    interrupt_cb=None,
) -> np.ndarray:
    """[T,133,3] COCO-WholeBody -> [T,H,W,3] float32 control frames in 0..1.

    `keypoints` are PIXEL coordinates on `canvas`. Landmarks outside the scope
    are suppressed by `select` (their score goes to zero) and then dropped by
    the confidence gate, so an excluded group cannot be drawn even if a caller
    passes its edges by mistake.

    `render_style`:
      - "openpose_dots": OpenPose-standard discrete white dots for face
        landmarks (prevents Fun ControlNet-Union 2.0 from reading a connected
        jaw polyline as a Canny/HED edge and painting a white wire on the jaw).
        Body, hands, and feet still draw standard skeleton lines.
      - "swap_lines": legacy per-group coloured polylines.
    """
    if render_style not in RENDER_STYLES:
        raise SwapRegionError(
            f"Unknown render_style {render_style!r}; expected one of {RENDER_STYLES}.")
    arr = np.asarray(keypoints, dtype=np.float32)
    if arr.ndim != 3:
        raise SwapRegionError(
            f"Expected [frames, {N_WHOLEBODY}, 3] keypoints, got shape {arr.shape}.")
    w, h = int(canvas[0]), int(canvas[1])
    if w <= 0 or h <= 0:
        raise SwapRegionError(f"Canvas must be positive, got {w}x{h}.")

    gated = select(arr, scope, drive_jaw=drive_jaw, drive_mouth=drive_mouth)
    active_groups = scope_groups(scope, drive_jaw=drive_jaw, drive_mouth=drive_mouth)
    edges = scope_edges(scope, drive_jaw=drive_jaw, drive_mouth=drive_mouth)
    # Face lines default thinner: a 4px mouth on a 768px frame closes the lip
    # gap and the model then cannot tell an open mouth from a shut one.
    fw = face_line_width if face_line_width is not None else max(1, line_width // 2)
    face_groups = {"jaw", "brows", "nose", "eyes", "mouth"}
    face_edge_ids = {e for g in face_groups for e in GROUP_EDGES.get(g, ())}

    draw_pupils = "pupils" in active_groups
    pupil_colour = GROUP_COLOUR["pupils"]
    face_dot_indices: list[int] = []
    if render_style == "openpose_dots":
        for g in active_groups:
            if g in face_groups and g in GROUPS:
                lo, hi = GROUPS[g]
                face_dot_indices.extend(range(lo, hi))
        face_dot_indices = sorted(set(face_dot_indices))

    out = np.zeros((arr.shape[0], h, w, 3), dtype=np.float32)
    # Respect explicit face_line_width when provided; on auto, cap dot radius to prevent merging open lip gaps at 1K-2K.
    if face_line_width is not None:
        dot_r = max(1, int(face_line_width))
    else:
        dot_r = max(2, min(4, max(fw, int(round(min(h, w) / 256.0)))))
    for t in range(arr.shape[0]):
        if interrupt_cb is not None:
            interrupt_cb()
        pts = gated[t]
        if render_style == "openpose_dots":
            # Non-face skeleton edges (body / hands / feet) render as lines.
            for edge, colour in edges:
                if edge in face_edge_ids:
                    continue
                a, b = edge
                if pts[a, 2] < confidence_gate or pts[b, 2] < confidence_gate:
                    continue
                _line(out[t],
                      int(round(pts[a, 0])), int(round(pts[a, 1])),
                      int(round(pts[b, 0])), int(round(pts[b, 1])),
                      colour, line_width)
            # Face landmarks render as discrete OpenPose white dots (no jaw wire).
            for i in face_dot_indices:
                if i < pts.shape[0] and pts[i, 2] >= confidence_gate:
                    _dot(out[t], int(round(pts[i, 0])), int(round(pts[i, 1])),
                         (1.0, 1.0, 1.0), dot_r)
            if draw_pupils and arr.shape[1] >= N_EXTENDED:
                for i in range(*PUPILS):
                    if pts[i, 2] >= confidence_gate:
                        _dot(out[t], int(round(pts[i, 0])), int(round(pts[i, 1])),
                             pupil_colour, max(2, dot_r))
        elif render_style in ("dense_620_mesh", "dense_620_plus_micro_texture", "speaking_micro_texture"):
            from .face_expression import extract_speaking_micro_textures, render_dense_620_mesh
            canvas_bgr = np.zeros((h, w, 3), dtype=np.uint8)
            # Non-face skeleton edges (body / hands / feet) when scope includes them
            for edge, colour in edges:
                if edge in face_edge_ids:
                    continue
                a, b = edge
                if pts[a, 2] < confidence_gate or pts[b, 2] < confidence_gate:
                    continue
                _line(out[t], int(round(pts[a, 0])), int(round(pts[a, 1])),
                      int(round(pts[b, 0])), int(round(pts[b, 1])), colour, line_width)

            p68_xy = pts[FACE[0]:FACE[1], :2].astype(np.float64)
            p68_ok = pts[FACE[0]:FACE[1], 2] >= min(confidence_gate, 0.05)
            p68_xy = np.where(p68_ok[:, None], p68_xy, np.nan)
            iris_xy = None
            if arr.shape[1] >= N_EXTENDED:
                ir = pts[PUPILS[0]:PUPILS[1]]
                valid_ir = ir[ir[:, 2] >= min(confidence_gate, 0.05), :2]
                if len(valid_ir):
                    iris_xy = valid_ir.astype(np.float64)

            d620 = dense_620[t] if (dense_620 and t < len(dense_620)) else None
            # 1) Speaking micro-textures strictly masked inside the face region
            if render_style in ("dense_620_plus_micro_texture", "speaking_micro_texture") and source_video is not None:
                sf = source_video[min(t, source_video.shape[0] - 1)]
                if sf.shape[:2] != (h, w) and _cv2 is not None:
                    sf = _cv2.resize(sf, (w, h), interpolation=_cv2.INTER_LINEAR)
                bgr_f = np.round(np.clip(sf[..., :3] * 255.0, 0, 255)).astype(np.uint8)[:, :, ::-1]
                fm_u8 = None
                if region_masks is not None and t < region_masks.shape[0]:
                    fm_u8 = np.round(np.clip(region_masks[t] * 255.0, 0, 255)).astype(np.uint8)
                tex = extract_speaking_micro_textures(
                    bgr_f, fm_u8, p68=p68_xy,
                    pts620=(d620["points"] if d620 is not None else None),
                    strength=float(micro_texture_strength),
                    detail_scale=str(micro_texture_scale or "speaking folds"),
                )
                gain = 0.80 if render_style == "dense_620_plus_micro_texture" else 1.0
                canvas_bgr = np.maximum(canvas_bgr, np.round(tex.astype(np.float32) * gain).astype(np.uint8))

            # 2) Full 620-point dense Delaunay expression mesh + jaw + lids + upper/lower teeth + pupils
            if render_style in ("dense_620_mesh", "dense_620_plus_micro_texture"):
                if d620 is not None:
                    render_dense_620_mesh(
                        canvas_bgr, d620["points"], d620["classes"],
                        p68=p68_xy, iris=iris_xy, line_w=max(1, fw),
                        include_jaw=bool(drive_jaw), include_mouth=bool(drive_mouth),
                        include_teeth=bool(drive_mouth), include_skin_mesh=True,
                        mesh_opacity=0.60 if render_style == "dense_620_plus_micro_texture" else 0.72,
                    )
                else:
                    # Clean fallback when only 68+2 pose_keypoint (without 620 payload) is wired
                    valid_p68 = p68_xy[np.isfinite(p68_xy).all(axis=1)]
                    if len(valid_p68) >= 6:
                        cls68 = np.array(["lmk"] * len(valid_p68))
                        render_dense_620_mesh(
                            canvas_bgr, valid_p68, cls68,
                            p68=p68_xy, iris=iris_xy, line_w=max(1, fw),
                            include_jaw=bool(drive_jaw), include_mouth=bool(drive_mouth),
                            include_teeth=False, include_skin_mesh=True,
                            mesh_opacity=0.55,
                        )
            rgb_f = canvas_bgr[:, :, ::-1].astype(np.float32) / 255.0
            out[t] = np.maximum(out[t], rgb_f)
        elif render_style == "plate_guided_lips":
            # Full-range driving-plate structural control for Fun ControlNet-Union 2.0:
            # avoids pitch-black (0,0,0) canvas dark-ring bias on hazy lifted-black film plates while preserving
            # pixel-accurate lip parting, O-shapes, clenched teeth slits, and sealed closed-lip folds!
            if source_video is not None and source_video.shape[0] > 0:
                sf = source_video[min(t, source_video.shape[0] - 1)][..., :3].astype(np.float32)
                if sf.shape[:2] != (h, w) and _cv2 is not None:
                    sf = _cv2.resize(sf, (w, h), interpolation=_cv2.INTER_LINEAR)
                if float(sf.max()) > 1.01:
                    sf_pos = np.maximum(sf, 0.0)
                    out[t] = (sf_pos / (1.0 + sf_pos)).astype(np.float32)
                else:
                    out[t] = np.clip(sf, 0.0, 1.0)
            else:
                f68 = pts[FACE[0]:FACE[1]]
                f_gate = min(float(confidence_gate), 0.05)
                _overlay_dense_cavity_and_lips(
                    out[t], f68, f_gate,
                    fw=max(1, fw) if face_line_width is not None else max(2, dot_r),
                    drive_jaw=bool(drive_jaw),
                    drive_mouth=bool(drive_mouth),
                    draw_sparse_context=True,
                )
        elif render_style in ("dense_cavity_and_lips", "vids_normal_cavity"):
            # Non-face skeleton edges (body / hands / feet) when scope includes them
            for edge, colour in edges:
                if edge in face_edge_ids:
                    continue
                a, b = edge
                if pts[a, 2] < confidence_gate or pts[b, 2] < confidence_gate:
                    continue
                _line(out[t], int(round(pts[a, 0])), int(round(pts[a, 1])),
                      int(round(pts[b, 0])), int(round(pts[b, 1])), colour, line_width)

            f68 = pts[FACE[0]:FACE[1]]
            f_gate = min(float(confidence_gate), 0.05)
            m_t = region_masks[t] if (region_masks is not None and t < region_masks.shape[0]) else None

            if render_style == "vids_normal_cavity":
                if depth_normal_video is not None and depth_normal_video.shape[0] > 0:
                    dn = depth_normal_video[min(t, depth_normal_video.shape[0] - 1)][..., :3].astype(np.float32)
                    if dn.shape[:2] != (h, w) and _cv2 is not None:
                        dn = _cv2.resize(dn, (w, h), interpolation=_cv2.INTER_LINEAR)
                    if m_t is not None and m_t.shape[:2] == (h, w):
                        dn = dn * np.clip(m_t, 0.0, 1.0)[..., None]
                    out[t] = np.clip(np.maximum(out[t], dn), 0.0, 1.0)
                else:
                    _render_analytic_face_normal(out[t], f68, f_gate, m_t)

            _overlay_dense_cavity_and_lips(
                out[t], f68, f_gate,
                fw=max(1, fw),
                drive_jaw=bool(drive_jaw),
                drive_mouth=bool(drive_mouth),
                draw_sparse_context=(render_style == "dense_cavity_and_lips"),
            )
            if draw_pupils and arr.shape[1] >= N_EXTENDED:
                r = max(2, fw + 1)
                for i in range(*PUPILS):
                    if pts[i, 2] >= f_gate:
                        _dot(out[t], int(round(pts[i, 0])), int(round(pts[i, 1])), pupil_colour, r)
        else:
            if draw_pupils and arr.shape[1] >= N_EXTENDED:
                # A cross, not a dot: one pixel does not survive the VAE encode.
                r = max(2, fw + 1)
                for i in range(*PUPILS):
                    if pts[i, 2] < confidence_gate:
                        continue
                    x, y = int(round(pts[i, 0])), int(round(pts[i, 1]))
                    _line(out[t], x - r, y, x + r, y, pupil_colour, 1)
                    _line(out[t], x, y - r, x, y + r, pupil_colour, 1)
            for edge, colour in edges:
                a, b = edge
                if pts[a, 2] < confidence_gate or pts[b, 2] < confidence_gate:
                    continue
                width = fw if edge in face_edge_ids else line_width
                _line(out[t],
                      int(round(pts[a, 0])), int(round(pts[a, 1])),
                      int(round(pts[b, 0])), int(round(pts[b, 1])),
                      colour, width)
    return out


def describe_render(scope: str, drawn: int, total: int,
                    *, drive_jaw: bool = True) -> str:
    groups = scope_groups(scope, drive_jaw=drive_jaw)
    lines = [f"Rendered {drawn} of {total} possible edges for scope '{scope}' "
             f"({', '.join(groups)})."]
    if "jaw" in groups:
        lines.append(
            "The jaw contour is driven, so head pose and chin drop transfer. "
            "It also pulls face width toward the dupe - lower the ControlNet "
            "strength if the head starts taking the dupe's shape.")
    else:
        lines.append(
            "The jaw contour is NOT driven, so the dupe's skull shape cannot "
            "transfer - at the cost of head pose and chin drop.")
    return "\n".join(lines)
