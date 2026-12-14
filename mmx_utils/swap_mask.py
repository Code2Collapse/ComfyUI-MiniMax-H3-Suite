"""Build a swap's region mask from the same landmarks that drive its control.

WHY FROM THE SAME LANDMARKS
---------------------------
The mask says what may change; the control says what drives it. If those two
come from different sources - a mask rotoscoped by hand, a control from a
detector - they drift apart frame by frame, and the boundary walks relative to
the face. Deriving both from one landmark array makes them consistent by
construction, which is the only way to get an offset that stays at zero
without tuning it per shot.

THE JAW IS BOTH MASKED AND DRIVEN
---------------------------------
See MASK_GROUPS in swap_regions.py. Driving it brings the dupe's head pose and
chin drop; masking it leaves the region free to move toward the reference
actor's skull. Those two pull against each other on purpose, and ControlNet
strength decides who wins.

`lips` is the exception: it DRIVES the jaw so the chin can drop, but masks only
the mouth, because a lip-sync must never reshape the chin.

No cv2, no SciPy. A convex hull and a scanline fill are forty lines and a
control mask is not worth a dependency that has already broken EXR reading in
this workspace once.
"""

from __future__ import annotations

import numpy as np

try:
    import cv2 as _cv2
except Exception:  # noqa: BLE001 - optional fast path; pure-numpy fallback stays intact
    _cv2 = None

from .swap_regions import CHIN_POINTS, FACE, JAW_DROP_MARGIN, MASK_PAD, SwapRegionError, mask_indices


def _hull(points: np.ndarray) -> np.ndarray:
    """Monotone chain convex hull. points [N,2] -> hull [M,2] counter-clockwise."""
    if points.shape[0] < 3:
        return points
    pts = points[np.lexsort((points[:, 1], points[:, 0]))]

    def half(seq):
        out: list[np.ndarray] = []
        for p in seq:
            while len(out) >= 2:
                a, b = out[-2], out[-1]
                if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 0:
                    break
                out.pop()
            out.append(p)
        return out[:-1]

    return np.array(half(pts) + half(pts[::-1]), dtype=np.float32)


def _expand(hull: np.ndarray, pad: float) -> np.ndarray:
    """Push the hull out from its own centroid by `pad` of its size.

    Scaling about the centroid, rather than offsetting each edge, keeps the
    shape's centre exactly where it was - the same reason mask growth happens
    in token units elsewhere in this pack.
    """
    if pad <= 0 or hull.shape[0] == 0:
        return hull
    c = hull.mean(axis=0, keepdims=True)
    return c + (hull - c) * (1.0 + pad)


def _fill(hull: np.ndarray, w: int, h: int) -> np.ndarray:
    """Fill a convex polygon into an [h, w] float32 mask (cv2 fast path + pure-NumPy fallback)."""
    out = np.zeros((h, w), dtype=np.float32)
    if hull.shape[0] < 3:
        return out
    if _cv2 is not None:
        pts = np.round(hull).astype(np.int32).reshape((-1, 1, 2))
        _cv2.fillConvexPoly(out, pts, 1.0)
        return out
    y0 = max(0, int(np.floor(hull[:, 1].min())))
    y1 = min(h - 1, int(np.ceil(hull[:, 1].max())))
    if y1 < y0:
        return out
    n = hull.shape[0]
    for y in range(y0, y1 + 1):
        yc = y + 0.5
        xs: list[float] = []
        for i in range(n):
            ax, ay = hull[i]
            bx, by = hull[(i + 1) % n]
            if (ay <= yc < by) or (by <= yc < ay):
                xs.append(ax + (yc - ay) * (bx - ax) / (by - ay))
        if len(xs) < 2:
            continue
        lo = max(0, int(np.floor(min(xs))))
        hi = min(w - 1, int(np.ceil(max(xs))))
        if hi >= lo:
            out[y, lo:hi + 1] = 1.0
    return out


def _feather(mask: np.ndarray, radius: int) -> np.ndarray:
    """Separable box blur, twice - close enough to a gaussian for a matte edge."""
    if radius < 1:
        return mask
    k = 2 * radius + 1
    pad = np.pad(mask, radius, mode="edge")
    for _ in range(2):
        cs = np.cumsum(pad, axis=1)
        pad = np.concatenate([cs[:, k - 1:k], cs[:, k:] - cs[:, :-k]], axis=1) / k
        pad = np.pad(pad, ((0, 0), (radius, radius)), mode="edge")
        cs = np.cumsum(pad, axis=0)
        pad = np.concatenate([cs[k - 1:k, :], cs[k:, :] - cs[:-k, :]], axis=0) / k
        pad = np.pad(pad, ((radius, radius), (0, 0)), mode="edge")
    return pad[radius:radius + mask.shape[0], radius:radius + mask.shape[1]]


def jaw_drop_vector(frame: np.ndarray) -> np.ndarray:
    """The way the chin travels when the mouth opens, as long as the eye line is from the chin. frame [P,3] -> (dx, dy).

    Taken from this frame's own eyes and chin, so it follows a tilted head. Zero when the eyes or the chin are missing."""
    f = frame[FACE[0]:FACE[1]]
    eyes, chin = f[36:48], f[8]
    eyes = eyes[eyes[:, 2] > 0][:, :2]
    if not len(eyes) or chin[2] <= 0:
        return np.zeros(2, dtype=np.float32)
    return (chin[:2] - eyes.mean(0)).astype(np.float32)


def build_swap_mask(
    keypoints: np.ndarray,
    scope: str,
    canvas: tuple[int, int],
    *,
    confidence_gate: float = 0.3,
    pad: float | None = None,
    feather: int = 0,
    jaw_drop: float = JAW_DROP_MARGIN,
    interrupt_cb=None,
) -> np.ndarray:
    """[T,133or135,3] pixel keypoints -> [T,H,W] float32 mask in 0..1."""
    arr = np.asarray(keypoints, dtype=np.float32)
    if arr.ndim != 3:
        raise SwapRegionError(
            f"Expected [frames, 133, 3] keypoints, got shape {arr.shape}.")
    w, h = int(canvas[0]), int(canvas[1])
    if w <= 0 or h <= 0:
        raise SwapRegionError(f"Canvas must be positive, got {w}x{h}.")

    # A detector without pupils gives 133 rows, one with them 135. Clamp
    # rather than refuse: the pupils are a bonus for gaze, never required to
    # build a region.
    idx = [i for i in mask_indices(scope) if i < arr.shape[1]]
    amount = MASK_PAD[scope] if pad is None else float(pad)
    out = np.zeros((arr.shape[0], h, w), dtype=np.float32)

    for t in range(arr.shape[0]):
        if interrupt_cb is not None:
            interrupt_cb()
        pts = arr[t, idx]
        good = pts[pts[:, 2] >= confidence_gate][:, :2]
        if good.shape[0] < 3:
            continue              # a frame with no detection is a hole, not a guess
        if scope == "lower_face" and jaw_drop > 0:
            chin = arr[t, list(CHIN_POINTS)]
            chin = chin[chin[:, 2] >= confidence_gate][:, :2]
            good = np.concatenate([good, chin + jaw_drop_vector(arr[t]) * float(jaw_drop)])
        out[t] = _fill(_expand(_hull(good), amount), w, h)
        if feather > 0:
            out[t] = _feather(out[t], int(feather))
    return np.clip(out, 0.0, 1.0)


def describe_mask(masks: np.ndarray, scope: str) -> str:
    arr = np.asarray(masks)
    covered = float((arr > 0.5).mean()) * 100.0
    empty = int((arr.reshape(arr.shape[0], -1).max(axis=1) <= 0.0).sum())
    lines = [
        f"Mask for scope '{scope}': {covered:.1f}% of frame area on average.",
    ]
    if empty:
        lines.append(
            f"{empty} frame(s) have NO mask - the detector found fewer than "
            "three landmarks there. Those frames will not be regenerated at "
            "all, which shows as the swap flicking back to the original.")
    return "\n".join(lines)
