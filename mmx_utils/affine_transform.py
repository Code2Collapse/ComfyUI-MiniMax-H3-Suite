# MIT License — ComfyUI-H3-FaceRefine
# PORTED FROM: ComfyUI-H3-FaceRefine :: nodes.py @ HEAD

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _shrink_weights(start: float, scale: float, n_out: int, n_in: int, device) -> torch.Tensor:
    """[n_out, n_in] row-normalised cubic weights that sample ``n_in`` pixels at ``start + (i + 0.5) * scale``.

    ``scale`` > 1 (source pixels per output pixel): the kernel is widened by it, so detail too fine for the output is
    averaged away instead of aliasing. Sources past an edge count as the edge pixel."""
    c = start + (torch.arange(n_out, device=device, dtype=torch.float64) + 0.5) * scale - 0.5
    r = int(math.ceil(2.0 * scale)) + 1
    idx = c.floor().long()[:, None] + torch.arange(-r, r + 1, device=device)[None]
    t = ((idx.double() - c[:, None]) / scale).abs()
    a = -0.5
    k = torch.where(t <= 1, (a + 2) * t**3 - (a + 3) * t**2 + 1,
                    torch.where(t < 2, a * t**3 - 5 * a * t**2 + 8 * a * t - 4 * a, torch.zeros_like(t)))
    k = k / k.sum(1, keepdim=True)
    out = torch.zeros((n_out, n_in), device=device, dtype=torch.float64)
    out.scatter_add_(1, idx.clamp(0, n_in - 1), k)
    return out.float()


def _shrink(src: torch.Tensor, wy: torch.Tensor, wx: torch.Tensor) -> torch.Tensor:
    """[C,H,W] -> [C,h,w] by separable weights; kept inside the source's own range (a cubic can overshoot)."""
    out = torch.matmul(torch.matmul(wy, src), wx.transpose(0, 1))
    return out.clamp(float(src.min()), float(src.max())) if out.numel() else out


def shrink_paste_(warped: torch.Tensor, crops: torch.Tensor, boxes) -> torch.Tensor:
    """Redo, with an antialiased kernel, the frames of a pasted-back ``warped`` [B,C,H,W] whose crop is LARGER than
    its box (a small face refined at 768). grid_sample reads only 4 crop pixels per output pixel, so the rest of the
    crop's detail aliases and shimmers. Same sub-pixel position; other frames are left exactly as they are."""
    ch, cw = int(crops.shape[-2]), int(crops.shape[-1])
    h, w = int(warped.shape[-2]), int(warped.shape[-1])
    for j in range(int(warped.shape[0])):
        x, y, bw, bh = (float(v) for v in boxes[j])
        sx, sy = cw / bw, ch / bh
        if max(sx, sy) <= 1.001:
            continue
        x0, x1 = max(0, math.floor(x)), min(w, math.ceil(x + bw))
        y0, y1 = max(0, math.floor(y)), min(h, math.ceil(y + bh))
        if x1 <= x0 or y1 <= y0:
            continue
        src = crops[j]
        wy = _shrink_weights((y0 - y) * sy, max(sy, 1e-6), y1 - y0, ch, src.device)
        wx = _shrink_weights((x0 - x) * sx, max(sx, 1e-6), x1 - x0, cw, src.device)
        warped[j, :, y0:y1, x0:x1] = _shrink(src, wy, wx).to(warped.dtype)
    return warped


def affine_crop(img: torch.Tensor, box: tuple[float, float, float, float], cw: int, ch: int) -> torch.Tensor:
    """Sub-pixel crop+resize. img [1,H,W,C] -> [1,ch,cw,C]."""
    x, y, bw, bh = box
    _, H, W, _C = img.shape
    src = img[..., :3].movedim(-1, 1).float()
    if bw > cw * 1.001 and bh > ch * 1.001:      # shrinking: plain bilinear skips source pixels (aliasing)
        ix0, ix1 = max(0, math.floor(x - 3 * bw / cw)), min(W, math.ceil(x + bw + 3 * bw / cw))
        iy0, iy1 = max(0, math.floor(y - 3 * bh / ch)), min(H, math.ceil(y + bh + 3 * bh / ch))
        part = src[0, :, iy0:iy1, ix0:ix1]
        wy = _shrink_weights(y - iy0, bh / ch, int(ch), iy1 - iy0, src.device)
        wx = _shrink_weights(x - ix0, bw / cw, int(cw), ix1 - ix0, src.device)
        return _shrink(part, wy, wx)[None].movedim(1, -1).to(img.dtype)
    theta = torch.tensor(
        [[[bw / W, 0.0, (2.0 * x + bw) / W - 1.0],
          [0.0, bh / H, (2.0 * y + bh) / H - 1.0]]],
        dtype=torch.float32,
        device=src.device,
    )
    grid = F.affine_grid(theta, (1, 3, int(ch), int(cw)), align_corners=False)
    out = F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out.movedim(1, -1).to(img.dtype)


def affine_crop_batch(
    images: torch.Tensor,
    boxes: list[tuple[float, float, float, float]],
    cw: int,
    ch: int,
) -> torch.Tensor:
    """Batched affine crop. images [B,H,W,C]."""
    out = []
    for i in range(images.shape[0]):
        box = boxes[i] if i < len(boxes) else boxes[-1]
        out.append(affine_crop(images[i : i + 1], box, cw, ch))
    return torch.cat(out, dim=0)


def inverse_affine_theta(
    boxes: list[tuple[float, float, float, float]],
    src_w: int,
    src_h: int,
    device: torch.device,
) -> torch.Tensor:
    """Forward theta mapping crop canvas -> source frame [B,2,3]."""
    n = len(boxes)
    th = torch.empty((n, 2, 3), dtype=torch.float32, device=device)
    for j, (x, y, bw, bh) in enumerate(boxes):
        th[j, 0, 0] = src_w / bw
        th[j, 0, 1] = 0.0
        th[j, 0, 2] = (src_w - 2.0 * x) / bw - 1.0
        th[j, 1, 0] = 0.0
        th[j, 1, 1] = src_h / bh
        th[j, 1, 2] = (src_h - 2.0 * y) / bh - 1.0
    return th


def inverse_affine_warp_batch(
    crops: torch.Tensor,
    boxes: list[tuple[float, float, float, float]],
    src_w: int,
    src_h: int,
) -> torch.Tensor:
    """Warp crops back to source resolution [B,H,W,C]."""
    dev = crops.device
    n = crops.shape[0]
    th = inverse_affine_theta(boxes[:n], src_w, src_h, dev)
    grid = F.affine_grid(th, (n, 3, int(src_h), int(src_w)), align_corners=False)
    patch = crops[..., :3].to(dev).movedim(-1, 1).float()
    warped = F.grid_sample(patch, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return shrink_paste_(warped, patch, boxes).movedim(1, -1)
