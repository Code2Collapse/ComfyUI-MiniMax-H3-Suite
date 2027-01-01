"""Motion blur for a generated part, along its own motion, before it is pasted.

A camera smears what moves while the shutter is open. H3 paints fast lips and jaws almost as sharp as still ones. Measured
on a talking close-up (jaw up to 26 pixels a frame): the plate loses 27 % of its fine detail on the fast frames, the
generated mouth 12 %. Softening the whole part is wrong, because its nose and teeth stand still: each place is smeared by
its own speed and direction, and a place that does not move keeps its exact values.

The smear is the mean of the light along the path, so it is taken in scene-linear light (a tooth stays a bright streak).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .color_space import is_scene_linear
from .plate_air import _to_linear, _to_view
from mmx_utils.interrupt_check import check as _c2c_check_interrupt

STILL = (0.35, 1.0)                # smear length in pixels: untouched below, full above
MAX_TAPS = 33
MAX_SPEED = 0.12                   # of the long side per frame; faster is a flow error
FLOW_LONG = 1280
FLOW_SMOOTH = 0.004                # of the short side
SAME_SHOT = 0.7                    # likeness of neighbouring frames once their motion is undone; less is a cut


def _grey(x: torch.Tensor, scale: float, linear: bool) -> np.ndarray:
    y = (x[..., :3].float() @ torch.tensor([0.2126, 0.7152, 0.0722], device=x.device)).clamp_min(0) * scale
    y = y.pow(1 / 2.4) if linear else y
    return (y.pow(0.6).clamp(0, 1) * 255).byte().cpu().numpy()       # shadows get enough steps to track a dark beard


def _alike(a: np.ndarray, b: np.ndarray) -> float:
    """correlation of two grey pictures at a quarter of their size"""
    import cv2
    p, q = (cv2.resize(z, (max(8, z.shape[1] // 4), max(8, z.shape[0] // 4)), interpolation=cv2.INTER_AREA).astype(np.float64)
            for z in (a, b))
    p, q = p - p.mean(), q - q.mean()
    size = np.sqrt((p * p).sum() * (q * q).sum())
    return float((p * q).sum() / size) if size > 1e-6 else 1.0


def motion_blur(gen: list[torch.Tensor], plate: list[torch.Tensor], masks: list[torch.Tensor], shutter: float,
                boxes: list[dict] | None = None, device=None, linear: bool | None = None) -> tuple[list[torch.Tensor], str]:
    """gen / plate: per frame [H, W, C] of one size, masks [H, W]. ``shutter``: share of the frame time it is open (0.5 =
    180 degrees). ``boxes``: where each crop sits in the plate; a crop that follows a face hides the face's motion."""
    try:
        import cv2
    except Exception:  # noqa: BLE001
        return list(gen), "motion blur: not applied - it needs the OpenCV package (cv2), which is not installed."
    n = len(gen)
    if n < 2:
        return list(gen), "motion blur: not applied - one frame has no motion."
    device = device or gen[0].device
    linear = is_scene_linear(*plate) if linear is None else linear
    h, w = gen[0].shape[:2]
    scale = 1.0
    if linear:
        level = float(torch.stack([p[..., :3].float().abs().mean() for p in plate]).median())
        scale = 0.18 / level if level > 0 else 1.0
    k = min(1.0, FLOW_LONG / max(h, w))
    size = (max(16, round(w * k)), max(16, round(h * k)))

    def grey(i):
        g = _grey(gen[i], scale, linear)
        return cv2.resize(g, size, interpolation=cv2.INTER_AREA) if size != (w, h) else g

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    sigma = max(0.5, FLOW_SMOOTH * min(size))

    rows, cols = np.mgrid[:size[1], :size[0]].astype(np.float32)

    def path(a, b, i, j):
        """pixels [h, w, 2] that a place of frame i moves until frame j, as the plate sees it; None across a cut"""
        f = cv2.GaussianBlur(dis.calc(a, b, None), (0, 0), sigma)
        if _alike(a, b) < SAME_SHOT and _alike(a, cv2.remap(b, cols + f[..., 0], rows + f[..., 1], cv2.INTER_LINEAR,
                                                            borderMode=cv2.BORDER_REPLICATE)) < SAME_SHOT:
            return None
        f = cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR) * np.float32([w / size[0], h / size[1]])
        if boxes is not None:
            p, q = boxes[i], boxes[j]
            for c, (at, side, px, grid) in enumerate((("x", "width", w, np.arange(w)[None]), ("y", "height", h, np.arange(h)[:, None]))):
                zoom = q[side] / max(1e-6, p[side])                  # a box that grows moves its contents, too
                f[..., c] = (f[..., c] + grid) * zoom - grid + (q[at] - p[at]) * px / max(1e-6, p[side])
        speed, top = np.hypot(f[..., 0], f[..., 1])[..., None], MAX_SPEED * max(h, w)
        return torch.from_numpy(np.float32(f * np.minimum(1.0, top / np.maximum(speed, 1e-6)))).to(device)

    yy, xx = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                            torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    here = torch.stack([xx, yy], -1)
    norm = torch.tensor([2.0 / w, 2.0 / h], device=device)
    light = (lambda x: x) if linear else _to_linear
    back = (lambda x: x) if linear else _to_view
    out, longest = list(gen), np.zeros(n)
    prev, cur = None, grey(0)
    for i in range(n):
        _c2c_check_interrupt()
        nxt = grey(i + 1) if i + 1 < n else None
        m = masks[i].to(device).float()
        busy = bool((m > 0.5).any())
        fwd = path(cur, nxt, i, i + 1) if busy and nxt is not None else None
        bwd = path(cur, prev, i, i - 1) if busy and prev is not None else None
        if fwd is not None or bwd is not None:
            fwd, bwd = (-bwd if fwd is None else fwd), (-fwd if bwd is None else bwd)
            length = (fwd.norm(dim=-1) + bwd.norm(dim=-1)) / 2 * shutter
            inside = length[m > 0.5]
            longest[i] = float(inside[:: max(1, len(inside) // 100000)].quantile(0.95))
            part = ((length - STILL[0]) / (STILL[1] - STILL[0])).clamp(0, 1) * (m / 0.1).clamp(0, 1)
            if bool((part > 0).any()):
                taps = min(MAX_TAPS, 2 * int(np.ceil(float(length[part > 0].max()) / 2)) + 3)
                x = gen[i][..., :3].to(device).float()
                src = light(x).movedim(-1, 0)[None]
                total = torch.zeros_like(src)
                for t in np.linspace(-shutter / 2, shutter / 2, taps).tolist():
                    at = here + (fwd * t if t >= 0 else bwd * -t)
                    total += F.grid_sample(src, ((at + 0.5) * norm - 1)[None], mode="bilinear", padding_mode="border",
                                           align_corners=False)
                smear = back(total[0].movedim(0, -1) / taps)
                part = part[..., None]
                y = torch.where(part > 0, x + part * (smear - x), x).to(gen[i].device)
                out[i] = y if gen[i].shape[-1] == 3 else torch.cat([y, gen[i][..., 3:].float()], dim=-1)
        prev, cur = cur, nxt
    top = int(longest.argmax())
    return out, ("motion blur (shutter %.2f = %.0f degrees): smear of the fastest parts, in crop pixels: median frame %.1f, "
                 "longest %.1f on frame %d" % (shutter, shutter * 360, float(np.median(longest)), float(longest[top]), top))


__all__ = ["motion_blur"]
