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
    dot_r = max(2, fw)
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
