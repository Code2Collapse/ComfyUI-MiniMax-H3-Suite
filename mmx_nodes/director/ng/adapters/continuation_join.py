# PORTED FROM: https://github.com/seesee75-commits/ComfyUI-MiniMaxH3-Director ng/adapters/continuation_join.py (GPL-3.0) commit 6664d75
"""Compensate the source/VAE reconstruction difference across six delivered frames."""
import math

import cv2
import numpy as np
import torch

from comfy_extras import nodes_minimax_h3 as native

from ..core.continuation import source_end
from . import video_end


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



def compensate(source, known, future):
    """Warp the reconstruction residual with the new motion; leave frame seven onward untouched."""
    length = min(6, len(future) - 1)
    if length <= 0:
        return future
    height, width = known.shape[:2]
    size = (max(1, width // 2), max(1, height // 2))
    src_f = source.detach().float().cpu().numpy()
    kn_f = known.detach().float().cpu().numpy()
    hd_f = future[:length].detach().float().cpu().numpy().copy()
    is_hdr = bool(src_f.max() > 1.0 or kn_f.max() > 1.0 or hd_f.max() > 1.0 or
                  src_f.min() < 0.0 or kn_f.min() < 0.0 or hd_f.min() < 0.0)
    residual = src_f - kn_f
    known_u8 = (np.clip(kn_f, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    known_gray = cv2.resize(cv2.cvtColor(known_u8, cv2.COLOR_RGB2GRAY), size)
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    for index in range(length):
        _c2c_interrupt_check()  # L9.525 Stop button
        img_u8 = (np.clip(hd_f[index], 0.0, 1.0) * 255.0).round().astype(np.uint8)
        gray = cv2.resize(cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY), size)
        flow = cv2.calcOpticalFlowFarneback(gray, known_gray, None, .5, 3, 21, 3, 5, 1.2, 0)
        flow = cv2.resize(flow, (width, height))
        flow *= np.array([width / size[0], height / size[1]], dtype=np.float32)
        correction = cv2.remap(residual, grid_x + flow[:, :, 0], grid_y + flow[:, :, 1], cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT_101)
        strength = .5 + .5 * math.cos(math.pi * index / length)
        blended = hd_f[index] + strength * correction
        hd_f[index] = blended if is_hdr else np.clip(blended, 0.0, 1.0)
    future[:length].copy_(torch.from_numpy(hd_f).to(device=future.device, dtype=future.dtype))
    return future


def smooth(job, known, future):
    item = job.project.context.item(job.chunk.continuation_id)
    source = video_end.tail_frames(item.source, item.options.start_s, source_end(item), 1)
    # AddGuide encodes a center-cropped source; compare against the same canvas.
    source = native._resize(source, future.shape[2], future.shape[1], "center")[0]
    return compensate(source, known, future)
