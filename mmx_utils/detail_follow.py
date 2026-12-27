"""Move the plate onto the generated face before its detail is taken (L9.507, H3 Detail Reinject `align`).

Detail Reinject copies the plate's fine detail at the same pixel. When the generated jaw sits elsewhere than the
plate's, that puts folds and pores in the wrong place. Here the plate is first warped onto the generated frame - with
dense optical flow, or with the 68 face points of both clips - and a confidence map turns the transfer off where the two pictures do not show the same thing: an
open mouth against a closed one, a covered area, the frame edge.

Measured on source-to-source clips and on two finished H3 renders of one clip, same actor (README, Detail Reinject;
docs/evidence/L9.506 in the workspace).
"""

from __future__ import annotations

import numpy as np
import torch

PAD = 48                       # px around the mask, so the flow sees where the face came from
FLOW_SIDE = 384                # the face region is at least this wide / high when the flow is computed


def _need_cv2():
    try:
        import cv2
    except Exception as exc:
        raise RuntimeError(
            "H3 Detail Reinject: align needs OpenCV (python -m pip install opencv-python). Or set align to "
            "'none (as before)' to copy the detail at the same pixel, which needs nothing extra.") from exc
    return cv2


def _normalised(cv2, rgb: np.ndarray, soften: float, spread: float, is_hdr: bool | None = None) -> np.ndarray:
    """Grey, softened to a common sharpness, local brightness and contrast removed: light differences are not motion."""
    x = rgb[..., :3].astype(np.float32)
    # Sign-preserving log1p keeps HDR highlights (>1.0) and footroom (<0.0) alive in the flow proxy.
    use_hdr = bool(is_hdr) if is_hdr is not None else (float(x.max()) > 1.001 or float(x.min()) < -0.001)
    x = np.sign(x) * np.log1p(np.abs(x)) if use_hdr else np.clip(x, 0.0, 1.0)
    grey = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
    grey = cv2.GaussianBlur(grey, (0, 0), soften)
    mean = cv2.GaussianBlur(grey, (0, 0), spread)
    dev = np.sqrt(np.maximum(cv2.GaussianBlur((grey - mean) ** 2, (0, 0), spread), 0.0))
    return (grey - mean) / (dev + 0.02)


def _as_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(x * 40.0 + 128.0, 0, 255).astype(np.uint8)


def region_box(mask: np.ndarray | None, h: int, w: int, pad: int = PAD) -> tuple[int, int, int, int] | None:
    """(y0, y1, x0, x1) around the mask plus `pad`; the whole frame without a mask; None for an empty mask."""
    if mask is None:
        return 0, h, 0, w
    ys, xs = np.nonzero(mask > 0)
    if not len(ys):
        return None
    return (max(0, int(ys.min()) - pad), min(h, int(ys.max()) + 1 + pad),
            max(0, int(xs.min()) - pad), min(w, int(xs.max()) + 1 + pad))


def landmark_flow(plate_pts: np.ndarray, gen_pts: np.ndarray, h: int, w: int) -> np.ndarray:
    """[H,W,2] px: from each generated pixel to where the plate has it. A smooth thin-plate spline through the face
    points; both [N,2] in pixels of this region."""
    side = float(max(1.0, np.ptp(gen_pts, axis=0).max()))
    c = gen_pts.mean(0)
    p = (gen_pts - c) / side
    n = len(p)

    def kernel(a, b):
        r2 = ((a[:, None] - b[None]) ** 2).sum(-1)
        return 0.5 * r2 * np.log(r2 + 1e-12)

    lhs = np.zeros((n + 3, n + 3))
    lhs[:n, :n] = kernel(p, p) + 1e-3 * np.eye(n)              # a little slack: point jitter is not motion
    lhs[:n, n], lhs[:n, n + 1:] = 1.0, p
    lhs[n:, :n] = lhs[:n, n:].T
    rhs = np.zeros((n + 3, 2))
    rhs[:n] = plate_pts - gen_pts
    sol = np.linalg.solve(lhs, rhs)
    gh, gw = min(h, 2 + h // 6), min(w, 2 + w // 6)            # the spline is smooth: a coarse grid is enough
    gy, gx = np.meshgrid(np.linspace(0, h - 1, gh), np.linspace(0, w - 1, gw), indexing="ij")
    q = (np.stack([gx.ravel(), gy.ravel()], 1) - c) / side
    grid = kernel(q, p) @ sol[:n] + sol[n] + q @ sol[n + 1:]
    t = torch.from_numpy(grid.reshape(gh, gw, 2).astype(np.float32)).permute(2, 0, 1)[None]
    return torch.nn.functional.interpolate(t, size=(h, w), mode="bilinear", align_corners=True)[0].permute(1, 2, 0).numpy()


def _opening(pts: np.ndarray) -> float:
    return float(np.linalg.norm(pts[62] - pts[66]))


def follow_points(plate: np.ndarray, generated: np.ndarray, plate_pts: np.ndarray, gen_pts: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """As follow(), with the motion taken from 68 face points instead of the pictures."""
    cv2 = _need_cv2()
    h, w = plate.shape[:2]
    if np.array_equal(plate, generated):
        return plate, np.ones((h, w), np.float32), np.zeros((h, w, 2), np.float32)
    flow = landmark_flow(plate_pts, gen_pts, h, w)
    side = max(16.0, float(np.ptp(gen_pts, axis=0).max()))
    s = max(1.0, side / 300.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mx, my = xx + flow[..., 0], yy + flow[..., 1]
    a, b = (np.ascontiguousarray(x[..., :3], dtype=np.float32) for x in (plate, generated))
    joint_hdr = (
        float(a.max()) > 1.001 or float(a.min()) < -0.001
        or float(b.max()) > 1.001 or float(b.min()) < -0.001
    )
    na, nb = (_normalised(cv2, x, 1.5 * s, side / 16.0, is_hdr=joint_hdr) for x in (a, b))
    moved = cv2.remap(na, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    diff = cv2.GaussianBlur(np.abs(moved - nb), (0, 0), 3.0 * s)
    conf = np.clip(2.0 - diff / 0.35, 0.0, 1.0)
    conf *= ((mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1))
    if abs(_opening(plate_pts) - _opening(gen_pts)) > 0.02 * side:
        # the mouth is open differently: teeth and tongue did not stretch with the lips
        inner = np.zeros((h, w), np.uint8)
        cv2.fillPoly(inner, [np.round(gen_pts[60:68]).astype(np.int32)], 1)
        conf[inner > 0] = 0.0
    k = max(1, int(round(2 * s)))
    conf = cv2.erode(conf.astype(np.float32), np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    conf = cv2.GaussianBlur(conf, (0, 0), 2.0 * s)
    warped = cv2.remap(a, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if float(a.min()) >= 0.0:
        warped = np.maximum(warped, 0.0)
    return warped, np.clip(conf, 0.0, 1.0), flow


def follow(plate: np.ndarray, generated: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Both [H,W,3] float, same size. -> (plate moved onto generated, confidence [H,W] 0..1, flow [H,W,2] px)."""
    cv2 = _need_cv2()
    h, w = plate.shape[:2]
    if np.array_equal(plate, generated):
        return plate, np.ones((h, w), np.float32), np.zeros((h, w, 2), np.float32)
    scale = max(1.0, FLOW_SIDE / max(1, min(h, w)))
    size = (int(round(w * scale)), int(round(h * scale)))
    face = min(size)
    a, b = (cv2.resize(np.ascontiguousarray(x, dtype=np.float32), size, interpolation=cv2.INTER_LINEAR)
            if scale > 1 else np.ascontiguousarray(x, dtype=np.float32) for x in (plate, generated))
    joint_hdr = (
        float(a.max()) > 1.001 or float(a.min()) < -0.001
        or float(b.max()) > 1.001 or float(b.min()) < -0.001
    )
    a, b = (_normalised(cv2, x, 1.5 * scale, face / 16.0, is_hdr=joint_hdr) for x in (a, b))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    to_plate = dis.calc(_as_u8(b), _as_u8(a), None)          # generated pixel -> where the plate has it
    to_gen = dis.calc(_as_u8(a), _as_u8(b), None)
    yy, xx = np.mgrid[0:size[1], 0:size[0]].astype(np.float32)
    # Where moving explains the picture no better than staying (at least 1.2x less error), stay: a softer generated
    # picture alone gives DIS about 0.5 px of false motion, and that would blur the pores of a face that did not move.
    moved = cv2.remap(a, xx + to_plate[..., 0], yy + to_plate[..., 1], cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
    err_moved, err_still = (cv2.GaussianBlur((x - b) ** 2, (0, 0), face / 12.0) for x in (moved, a))
    move = np.clip((err_still / (err_moved + 1e-5) - 1.2) / 0.4, 0.0, 1.0).astype(np.float32)
    move = cv2.GaussianBlur(move, (0, 0), face / 12.0)[..., None]
    to_plate, to_gen = to_plate * move, to_gen * move
    mx, my = xx + to_plate[..., 0], yy + to_plate[..., 1]
    # 1) there and back again must land on the start: false where something is covered or uncovered
    back = cv2.remap(to_gen, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    trip = np.linalg.norm(to_plate + back, axis=-1)
    slack = 1.0 * scale + 0.10 * np.linalg.norm(to_plate, axis=-1)
    conf = np.clip(2.0 - trip / slack, 0.0, 1.0)
    # 2) the moved plate must look like the generated picture there (teeth against lips do not)
    moved = cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    diff = cv2.GaussianBlur(np.abs(moved - b), (0, 0), 3.0 * scale)
    conf *= np.clip(2.0 - diff / 0.35, 0.0, 1.0)
    # 3) nothing comes from outside the picture
    conf *= ((mx >= 0) & (mx <= size[0] - 1) & (my >= 0) & (my <= size[1] - 1))
    k = max(1, int(round(2 * scale)))
    conf = cv2.erode(conf.astype(np.float32), np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    conf = cv2.GaussianBlur(conf, (0, 0), 2.0 * scale)
    flow = to_plate
    if scale > 1:
        flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_AREA) / scale
        conf = cv2.resize(conf, (w, h), interpolation=cv2.INTER_AREA)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    p_src = np.ascontiguousarray(plate[..., :3], dtype=np.float32)
    warped = cv2.remap(p_src, xx + flow[..., 0], yy + flow[..., 1],
                       cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if float(p_src.min()) >= 0.0:
        warped = np.maximum(warped, 0.0)
    return warped, np.clip(conf, 0.0, 1.0), flow


def follow_frame(plate: torch.Tensor, generated: torch.Tensor, mask: torch.Tensor | None,
                 points: tuple[np.ndarray | None, np.ndarray | None] | None = None) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """One [H,W,C] pair -> (plate with the masked region moved onto generated, [H,W] transfer mask, numbers).

    points: None = optical flow. Else (plate, generated) [68,2] px face points; None inside = no face in that frame, and
    the generated picture is kept."""
    h, w = generated.shape[:2]
    if tuple(plate.shape[:2]) != (h, w):
        raise ValueError(f"H3 Detail Reinject: plate is {plate.shape[1]}x{plate.shape[0]} but generated is {w}x{h}. "
                         "Give both the same size.")
    m = torch.ones((h, w), dtype=torch.float32) if mask is None else mask.detach().float().cpu()
    if m.ndim == 3:
        m = m[..., 0]
    if tuple(m.shape) != (h, w):
        m = torch.nn.functional.interpolate(m[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
    box = region_box(m.numpy(), h, w)
    if box is None:
        return plate, m, {"moved_px": 0.0, "used": 0.0}
    if points is not None and (points[0] is None or points[1] is None):
        return plate, torch.zeros_like(m), {"moved_px": 0.0, "used": 0.0, "no_face": True}
    y0, y1, x0, x1 = box
    p = plate[y0:y1, x0:x1, :3].detach().float().cpu().numpy()
    g = generated[y0:y1, x0:x1, :3].detach().float().cpu().numpy()
    if points is None:
        warped, conf, flow = follow(p, g)
    else:
        warped, conf, flow = follow_points(p, g, points[0] - [x0, y0], points[1] - [x0, y0])
    out = plate.detach().float().cpu().clone()
    out[y0:y1, x0:x1, :3] = torch.from_numpy(warped)
    local = m[y0:y1, x0:x1]
    weight = float(local.sum())
    stats = {"moved_px": float((torch.from_numpy(np.linalg.norm(flow, axis=-1)) * local).sum()) / max(1e-6, weight),
             "used": float((torch.from_numpy(conf) * local).sum()) / max(1e-6, weight)}
    new_mask = torch.zeros_like(m)
    new_mask[y0:y1, x0:x1] = local * torch.from_numpy(conf)
    return out, new_mask, stats
