# PORTED FROM: MaskVidExperiments (third_party/MaskVidExperiments/nodes_subject_crop.py) by drozbay
# Licence: GPL-3.0 — direct copy authorised by owner; attribution retained.
"""Subject-tracked batch crop/uncrop for video mask workflows."""

from __future__ import annotations

import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

import comfy.utils
from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.device import output_device, run_with_cpu_fallback
from mmx_utils.interrupt_check import check as _c2c_check_interrupt
from mmx_utils.color_space import is_scene_linear
from mmx_utils.haze_match import FLOOR_MODES, match_floor, match_haze, match_haze_depth
from mmx_utils.plate_air import HAZE_MODES, match_air
from mmx_utils.motion_blur import motion_blur as add_motion_blur
from mmx_utils import hdr_aces as _HA, hdr_math as _HM
from mmx_utils.head_room import MODES as HEAD_SIZE_MODES, _dilate_2d, head_room, head_room_plan
from mmx_utils.plate_restore import (PROTECT_MODES, expected_crop_size, ledger_report, protect_alpha,
                                     protected_paste_frames, recover_vae_crop)
# L9.574: the box scaling moved to mmx_utils (shared with H3 Plate Restore); the old name stays importable here.
from mmx_utils.plate_restore import scale_paste_boxes as _scale_paste_boxes  # noqa: F401
from mmx_utils.skin import SKIN_MODES, skin_frames, skin_report
from mmx_utils.pose_interop import pose_keypoint_to_wholebody
from mmx_utils.resample import common_upscale_float
from mmx_utils.seam_lock import LOCK_MODES, VIEWS, LockSettings, lock_report, locked_paste_frames
from mmx_utils.subject_crop_planner import plan

CATEGORY = "MiniMax H3/Crop"
# L9.695: "lanczos" is the float one of mmx_utils/resample.py, not core's 8-bit PIL
ENLARGE_METHODS = ("bicubic", "lanczos")


def _resize_image(img_hwc, w, h, method="lanczos"):
    # Lanczos in float (mmx_utils/resample.py): core's lanczos is 8-bit PIL - it clipped HDR above 1.0 and quantised
    # the plate inside every crop (measured 129/255 on an HDR x1.5 plate; docs/PLAN_h3_zero_offset.md, Z2).
    if img_hwc.shape[0] == h and img_hwc.shape[1] == w:
        return img_hwc
    out = common_upscale_float(
        img_hwc.movedim(-1, 0).unsqueeze(0), w, h, method, "disabled"
    ).squeeze(0).movedim(0, -1)
    # Bound Lanczos/bicubic ringing overshoots to the patch's own range widened to [0, 1]: SDR crops stay strictly
    # inside [0, 1] (no negative/over-1 VAE clamping halos or false HDR detection), while HDR >1 and sub-black survive.
    lo = img_hwc.amin(dim=(0, 1), keepdim=True).to(device=out.device, dtype=out.dtype).clamp(max=0.0)
    hi = img_hwc.amax(dim=(0, 1), keepdim=True).to(device=out.device, dtype=out.dtype).clamp(min=1.0)
    return torch.minimum(torch.maximum(out, lo), hi)


def _resize_mask(mask_hw, w, h, method="bilinear"):
    if mask_hw.shape[0] == h and mask_hw.shape[1] == w:
        return mask_hw
    return comfy.utils.common_upscale(
        mask_hw[None, None], w, h, method, "disabled"
    )[0, 0]


def _resize_images_batch(imgs_bhwc, w, h, method="lanczos"):
    if imgs_bhwc.shape[1] == h and imgs_bhwc.shape[2] == w:
        return imgs_bhwc
    out = common_upscale_float(
        imgs_bhwc.movedim(-1, 1), w, h, method, "disabled"
    ).movedim(1, -1)
    lo = imgs_bhwc.amin(dim=(1, 2), keepdim=True).to(device=out.device, dtype=out.dtype).clamp(max=0.0)
    hi = imgs_bhwc.amax(dim=(1, 2), keepdim=True).to(device=out.device, dtype=out.dtype).clamp(min=1.0)
    return torch.minimum(torch.maximum(out, lo), hi)


def _resize_masks_batch(masks_bhw, w, h, method="bilinear"):
    if masks_bhw.shape[1] == h and masks_bhw.shape[2] == w:
        return masks_bhw
    return comfy.utils.common_upscale(
        masks_bhw[:, None], w, h, method, "disabled"
    )[:, 0]


def _upscale_size(w, h, megapixels, divisible_by):
    scale = math.sqrt(abs(megapixels) * 1024 * 1024 / (w * h))
    if megapixels > 0 and scale <= 1.0:
        return None
    return (max(1, round(w * scale / divisible_by)) * divisible_by,
            max(1, round(h * scale / divisible_by)) * divisible_by)


def _cell_params(mode):
    sel = mode["mode"]
    pad_level = mode.get("padding", "firm")
    prefer = mode.get("prefer", "stillness")
    floor = {"guaranteed": 1.0, "firm": 0.7, "flexible": 0.0}[pad_level]
    still = prefer == "stillness"
    if sel == "tracked":
        oversize = 32.0 if still else 8.0
    else:
        oversize = float(mode.get("pad_surplus_tol", 16))
    return {
        "crop_scale": mode["crop_scale"],
        "min_padding_allowed": floor,
        "min_padding_allowed_window": 1 if pad_level == "guaranteed" else 16,
        "pad_deficit_tol": 16.0,
        "pad_surplus_tol": oversize,
        "resize_cost": 2.0 if still else 1.0,
        "movement_cost": 1.0,
        "center_pull": 1e-4,
        "end_tightening": 0.0,
        "end_tightening_window": 80 if floor > 0 else 0,
        "zoom_step": mode.get("zoom_step", 1.0),
        "max_zoom_rate": 0.0,
        "aspect_ratio": mode["aspect_ratio"],
        "seamless_loop": mode.get("seamless_loop", False),
    }


def _debug_summary(binary, boxes, scale, sel, info, output_size):
    n = len(boxes)
    worst = []
    img_h, img_w = binary.shape[1:]
    for i in range(n):
        _c2c_check_interrupt()  # L9.525 Stop button
        frame_b = binary[i]
        rows = np.flatnonzero(frame_b.any(axis=1))
        if not rows.size:
            worst.append(np.nan)
            continue
        ymin, ymax = int(rows[0]), int(rows[-1])
        cols = np.flatnonzero(frame_b[ymin:ymax + 1].any(axis=0))
        xmin, xmax = int(cols[0]), int(cols[-1])
        b = boxes[i]
        bx1 = b["x"] + b["width"] - 1
        by1 = b["y"] + b["height"] - 1
        wx = (scale - 1) / 2 * (xmax - xmin + 1)
        wy = (scale - 1) / 2 * (ymax - ymin + 1)
        fr = []
        if b["x"] > 0:
            fr.append((xmin - b["x"]) / max(wx, 1e-6))
        if bx1 < img_w - 1:
            fr.append((bx1 - xmax) / max(wx, 1e-6))
        if b["y"] > 0:
            fr.append((ymin - b["y"]) / max(wy, 1e-6))
        if by1 < img_h - 1:
            fr.append((by1 - ymax) / max(wy, 1e-6))
        worst.append(min(fr) if fr else np.nan)
    worst = np.array(worst)
    v = worst[~np.isnan(worst)]
    cx = np.array([b["x"] + b["width"] / 2 for b in boxes])
    cy = np.array([b["y"] + b["height"] / 2 for b in boxes])
    travel = np.hypot(np.diff(cx), np.diff(cy)).sum()

    ar = info["aspect"]
    if info.get("swept"):
        shape = f"{ar:.2f} (chosen from {info['candidates']} candidates)"
    elif sel == "zoomed":
        shape = f"{ar:.2f} (manual)"
    else:
        shape = f"{ar:.2f}"
    ws = [b["width"] for b in boxes]
    hs = [b["height"] for b in boxes]
    lines = [
        f"mode: {sel}",
        f"frames: {n} ({img_w}x{img_h} source)",
        f"aspect_ratio: {shape}",
        f"smallest_box: {min(ws)}x{min(hs)}",
        f"largest_box: {max(ws)}x{max(hs)}",
    ]
    if sel == "zoomed":
        lines.append(f"zoom_ratio: {max(hs) / max(min(hs), 1):.2f} "
                     "(largest box / smallest box)")
    lines.append(f"crop region resizing: {max(ws)} x {max(hs)} -> "
                 f"{output_size[0]} x {output_size[1]}")
    lines.append(f"movement: {travel:.0f}px "
                 "(total distance the box center travels)")
    if len(v) and scale > 1.0:
        lines.append(f"padding_promised: {(scale - 1) / 2:.0%} of the "
                     f"subject's size on each side (crop_scale {scale:.2f})")
        lines.append(f"padding_worst: {max(v.min(), 0):.0%} of promised")
        lines.append(f"padding_typical: {max(np.median(v), 0):.0%} of promised")
    return "\n".join(lines)


def given_boxes(bboxes, first_frame: int, n: int, img_w: int, img_h: int):
    """(boxes, crop size or None) from a ``bboxes`` input: one box for every frame, or a per-frame list (from Subject
    Crop on the whole clip) read from ``first_frame`` on - the last box is held past its end. G1 (zero-offset plan):
    a job runs Subject Crop on each window, and planning each window on its own moved the crop between segments."""
    if isinstance(bboxes, dict):
        frames = [bboxes] * n
    elif isinstance(bboxes, list) and bboxes and all(isinstance(f, list) and f for f in bboxes):
        first = int(first_frame)
        if first >= len(bboxes):
            raise ValueError(f"H3 Subject Crop: bboxes_first_frame {first} is past the end of the {len(bboxes)} "
                             "boxes given - wire the window's first frame (its position in the whole clip).")
        frames = [f[0] for f in bboxes[first:first + n]]
        frames += [frames[-1]] * (n - len(frames))
    else:
        raise ValueError("H3 Subject Crop: bboxes must be one box or a per-frame list of boxes (from Subject Crop).")
    out = []
    for i, b in enumerate(frames):
        x, y, w, h = (int(round(float(b[k]))) for k in ("x", "y", "width", "height"))
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > img_w or y + h > img_h:
            raise ValueError(f"H3 Subject Crop: given box {i} ({x},{y} {w}x{h}) does not fit in the "
                             f"{img_w}x{img_h} frames - the boxes must come from frames of this size.")
        out.append({"x": x, "y": y, "width": w, "height": h})
    meta = frames[0].get("metadata") if isinstance(frames[0], dict) else None
    size = meta.get("mmx_crop_size") if isinstance(meta, dict) else None
    if isinstance(size, (list, tuple)) and len(size) == 2:
        size = (int(size[0]), int(size[1]))
    else:
        size = None
    return out, size


def clip_extent(clip_matte, threshold: float, chunk: int = 8) -> torch.Tensor:
    """(1, H, W) mask: where the subject is anywhere in the whole matte clip. Reads a few frames at a time, so a long
    clip costs time, not memory. The red channel, like the jobs' ImageToMask."""
    from mmx_nodes.media_window import is_handle
    from mmx_vendor.c2c_core.video import reader
    if not is_handle(clip_matte):
        raise ValueError("H3 Subject Crop: 'clip_matte' is not a C2C video handle - wire the same matte that goes into "
                         "H3 Job Controller's matte.")
    seen, n = None, len(clip_matte.selected_indices())
    for a in range(0, n, chunk):
        _c2c_check_interrupt()
        part = (reader.read(clip_matte, range(a, min(n, a + chunk)), fmt="float32")[..., 0] > threshold).any(axis=0)
        seen = part if seen is None else seen | part
    if seen is None or not seen.any():
        raise ValueError("H3 Subject Crop: the whole clip_matte is empty, nothing to crop")
    return torch.from_numpy(seen[None].astype(np.float32))


def _clip_box(clip_matte, masks, p, divisible_by, threshold):
    """One "combined" box around the subject in the WHOLE clip, for every window of a job (L9.672)."""
    whole = clip_extent(clip_matte, threshold)
    if tuple(whole.shape[1:]) != tuple(masks.shape[1:]):
        raise ValueError(f"H3 Subject Crop: clip_matte is {whole.shape[2]}x{whole.shape[1]} but the masks are "
                         f"{masks.shape[2]}x{masks.shape[1]} - they must be the same size.")
    now = masks.detach().cpu().numpy() > threshold
    box = plan(whole.numpy() > 0, "combined", p, divisible_by)[0][0]
    outside = now.any(axis=0)
    outside[box["y"]:box["y"] + box["height"], box["x"]:box["x"] + box["width"]] = False
    if outside.any():
        raise ValueError("H3 Subject Crop: the masks reach outside the crop made from clip_matte - wire the matte the "
                         "masks were cut from (H3 Job Controller's matte), or raise crop_scale.")
    line = f"one crop for the whole clip (clip_matte): {box['width']}x{box['height']} at {box['x']},{box['y']}"
    if now.any():
        own = plan(now, "combined", p, divisible_by)[0][0]
        line += f"; this window alone would be {own['width']}x{own['height']} at {own['x']},{own['y']}"
    return box, line


def _masks_for_given_boxes(masks, n: int, first_frame: int):
    """With bboxes wired the crop is fixed; the masks are only cut with the images. A clip-long mask batch (e.g.
    the video's masks next to a 1-frame reference) is windowed at bboxes_first_frame like the boxes; a 1-frame mask
    is used for every frame. Any other count stays an error (Neon live 2026-12-23: 1 image vs 22 masks)."""
    m = int(masks.shape[0])
    if m == n:
        return masks
    if m == 1:
        return masks.expand(n, *masks.shape[1:])
    if m > n and 0 <= first_frame and first_frame + n <= m:
        return masks[first_frame:first_frame + n]
    return masks


def _plan_and_crop(original_images, masks, sel, p, divisible_by,
                   mask_threshold, upscale_megapixels=0.0, plan_masks=None, room_masks=None, head_line="",
                   fixed=None, room_pad: int = 0, enlarge_method: str = ENLARGE_METHODS[0]):
    """plan_masks: what the planner keeps in the window (default: masks). room_masks: cropped like the masks and
    returned last (Head Size Mode, C2C D8.21). fixed: (boxes, size or None) from given_boxes - no planning, the
    crops are cut exactly there (one plan for a whole job)."""
    if original_images.shape[0] != masks.shape[0]:
        raise ValueError(
            f"original_images ({original_images.shape[0]}) and masks "
            f"({masks.shape[0]}) must have the same frame count")
    if original_images.shape[1:3] != masks.shape[1:3]:
        raise ValueError(
            f"original_images ({original_images.shape[2]}x{original_images.shape[1]}) "
            f"and masks ({masks.shape[2]}x{masks.shape[1]}) must have the same dimensions")

    if 0.0 < p["crop_scale"] < 1.0:
        raise ValueError("crop_scale must be 0 (full frame) or at least 1.0")
    full_frame = p["crop_scale"] <= 0.0

    binary = (plan_masks if plan_masks is not None else masks).detach().cpu().numpy() > mask_threshold
    if fixed is not None:
        full_frame = False
        boxes = fixed[0]
        info = {"aspect": boxes[0]["width"] / max(1, boxes[0]["height"])}
    elif full_frame:
        img_h, img_w = masks.shape[1], masks.shape[2]
        boxes = [{"x": 0, "y": 0, "width": img_w, "height": img_h}
                 for _ in range(masks.shape[0])]
        info = {"aspect": img_w / img_h}
    else:
        if not binary.any():
            raise ValueError("all masks are empty, nothing to crop")
        boxes, info = plan(binary, sel, p, divisible_by)

    bw = max(b["width"] for b in boxes)
    bh = max(b["height"] for b in boxes)
    size = None
    img_method, mask_method = "lanczos", "bilinear"
    if fixed is not None:
        sizes = {(b["width"], b["height"]) for b in boxes}
        if fixed[1] is not None and (len(sizes) > 1 or fixed[1] != (bw, bh)):
            size = fixed[1]
        elif len(sizes) > 1:
            size = (bw, bh)
    elif sel == "zoomed" and not full_frame:
        th = math.ceil(bh / divisible_by) * divisible_by
        size = (math.ceil(th * info["aspect"] / divisible_by) * divisible_by, th)
    else:
        gw = math.ceil(bw / divisible_by) * divisible_by
        gh = math.ceil(bh / divisible_by) * divisible_by
        if (gw, gh) != (bw, bh):
            size = (gw, gh)
    if upscale_megapixels != 0 and not (fixed is not None and fixed[1] is not None):
        up = _upscale_size(*(size or (bw, bh)), upscale_megapixels, divisible_by)
        if up is not None:
            size = up
            img_method, mask_method = enlarge_method, "bilinear"

    report = _debug_summary(binary, boxes, p["crop_scale"],
                            f"{sel} (full frame)" if full_frame else ("given boxes" if fixed is not None else sel),
                            info, size or (bw, bh))
    if head_line:
        report = f"{report}\n{head_line}"
    room = room_masks if room_masks is not None else (masks > mask_threshold).float()
    out_w, out_h = (int(size[0]), int(size[1])) if size else (int(bw), int(bh))
    if out_w % 16 or out_h % 16:
        report = (f"{report}\nH3 VAE grid: the crops are {out_w}x{out_h}, not a multiple of 16 - the VAE cuts "
                  f"{out_w % 16} px of width and {out_h % 16} px of height (centred). Subject Uncrop / Plate Restore "
                  f"put those margins back from the plate (no stretch, no offset); divisible_by 16 or 32 avoids it.")

    def _crop_room_frame(idx: int, b: dict) -> torch.Tensor:
        y0_b, x0_b, bh_b, bw_b = b["y"], b["x"], b["height"], b["width"]
        if room_pad <= 0:
            return room[idx, y0_b:y0_b + bh_b, x0_b:x0_b + bw_b]
        ih_r, iw_r = int(room.shape[1]), int(room.shape[2])
        ey0, ey1 = max(0, y0_b - room_pad), min(ih_r, y0_b + bh_b + room_pad)
        ex0, ex1 = max(0, x0_b - room_pad), min(iw_r, x0_b + bw_b + room_pad)
        dil = _dilate_2d(room[idx, ey0:ey1, ex0:ex1], room_pad, binary=True).clamp(0, 1)
        return dil[y0_b - ey0:y0_b - ey0 + bh_b, x0_b - ex0:x0_b - ex0 + bw_b]

    if size is not None:
        tw, th = size
        ci_chunks, cm_chunks, cr_chunks = [], [], []
        n_boxes = len(boxes)
        i = 0
        chunk_max = 8
        while i < n_boxes:
            _c2c_check_interrupt()  # L9.525 Stop button
            bw_i, bh_i = boxes[i]["width"], boxes[i]["height"]
            j = i + 1
            while j < n_boxes and j - i < chunk_max and boxes[j]["width"] == bw_i and boxes[j]["height"] == bh_i:
                j += 1
            m_i = "lanczos" if (tw * th < bw_i * bh_i) else img_method
            if j - i == 1:
                b = boxes[i]
                ys, xs = slice(b["y"], b["y"] + bh_i), slice(b["x"], b["x"] + bw_i)
                ci_chunks.append(_resize_image(original_images[i, ys, xs, :], tw, th, m_i).unsqueeze(0))
                cm_chunks.append(_resize_mask(masks[i, ys, xs], tw, th, mask_method).unsqueeze(0))
                cr_chunks.append(_resize_mask(_crop_room_frame(i, b), tw, th, mask_method).unsqueeze(0))
            else:
                img_grp = torch.stack([
                    original_images[k, boxes[k]["y"]:boxes[k]["y"] + bh_i, boxes[k]["x"]:boxes[k]["x"] + bw_i, :]
                    for k in range(i, j)
                ])
                msk_grp = torch.stack([
                    masks[k, boxes[k]["y"]:boxes[k]["y"] + bh_i, boxes[k]["x"]:boxes[k]["x"] + bw_i]
                    for k in range(i, j)
                ])
                rm_grp = torch.stack([_crop_room_frame(k, boxes[k]) for k in range(i, j)])
                ci_chunks.append(_resize_images_batch(img_grp, tw, th, m_i))
                cm_chunks.append(_resize_masks_batch(msk_grp, tw, th, mask_method))
                cr_chunks.append(_resize_masks_batch(rm_grp, tw, th, mask_method))
            i = j
        cropped_images = torch.cat(ci_chunks, dim=0)
        cropped_masks = torch.cat(cm_chunks, dim=0)
        cropped_room = torch.cat(cr_chunks, dim=0)
    else:
        cropped_images = torch.stack([
            original_images[i, b["y"]:b["y"] + b["height"], b["x"]:b["x"] + b["width"], :]
            for i, b in enumerate(boxes)
        ])
        cropped_masks = torch.stack([
            masks[i, b["y"]:b["y"] + b["height"], b["x"]:b["x"] + b["width"]]
            for i, b in enumerate(boxes)
        ])
        cropped_room = torch.stack([
            _crop_room_frame(i, b)
            for i, b in enumerate(boxes)
        ])
    # UI payload. Socket values never reach the browser - only NodeOutput.ui
    # does - so the crop plan is serialised here for w5_subject_crop.js. It is
    # the only way to SEE what the planner decided: which frames the box jumps
    # on, how much padding survived, and whether "stillness" actually held the
    # box still. Reading that off a text report is guesswork.
    jumps = [i for i in range(1, len(boxes))
             if (boxes[i]["x"], boxes[i]["y"],
                 boxes[i]["width"], boxes[i]["height"])
             != (boxes[i - 1]["x"], boxes[i - 1]["y"],
                 boxes[i - 1]["width"], boxes[i - 1]["height"])]
    # Frame dims come from the mask tensor, not img_w/img_h: those two are only
    # bound on the full_frame branch above, so reading them here raised
    # UnboundLocalError on every real (cropped) run.
    plan_json = json.dumps({
        "frame_w": int(masks.shape[2]), "frame_h": int(masks.shape[1]),
        "boxes": [{"x": int(b["x"]), "y": int(b["y"]),
                   "w": int(b["width"]), "h": int(b["height"])} for b in boxes],
        "jumps": jumps,
        "out_w": int(size[0]) if size else int(bw),
        "out_h": int(size[1]) if size else int(bh),
        "mode": f"{sel} (full frame)" if full_frame else str(sel),
        "crop_scale": float(p.get("crop_scale", 0.0) or 0.0),
    })
    # The emitted crop size rides along with every box (core's BoundingBoxes use the same "metadata" key), so the
    # composite knows what the VAE was given and can undo its centre cut exactly (zero-offset plan, Z1).
    # L9.569: the plate size rides along too, so a consumer cutting an anchor / context of ANOTHER resolution (H3 Remake
    # Replace) scales the box by image / plate instead of cutting the wrong region with raw plate coordinates.
    plate_wh = [int(masks.shape[2]), int(masks.shape[1])]
    out_boxes = [[{**b, "metadata": {**(b.get("metadata") or {}), "mmx_crop_size": [out_w, out_h],
                                     "mmx_plate_size": plate_wh}}] for b in boxes]
    return io.NodeOutput(cropped_images, cropped_masks,
                         out_boxes, report, cropped_room.to(device=cropped_masks.device, dtype=cropped_masks.dtype),
                         ui={"mmx_crop_plan": [plan_json]})


_UPSCALE_MEGAPIXELS = io.Float.Input(
    "upscale_megapixels", default=0.0, min=-16.0, max=16.0, step=0.05,
    tooltip="Upscale the cropped images/masks to this many megapixels, on the divisible_by grid, using bicubic for images and bilinear for masks. Set to 0.0 to disable. (Use a negative value to allow scaling down as well as up.)",
    extra_dict={"c2c_section": "Output"})

_OUTPUTS = [
    io.Image.Output(display_name="cropped_images", tooltip="Constant-size crops, one per frame."),
    io.Mask.Output(display_name="cropped_masks", tooltip="The input masks cropped to the same boxes. Feed to Subject Uncrop to confine the paste to the subject."),
    io.BoundingBox.Output(display_name="bboxes", tooltip="One box per frame, for Subject Uncrop."),
    io.String.Output(display_name="report", tooltip="Summary of the plan: chosen shape, box sizes, movement, and how much of the padding promise was kept."),
    io.Mask.Output(display_name="head_room_masks", tooltip="Where the new head may be drawn, cropped like cropped_masks: the subject mask plus the room the head size mode asks for, with padding. Feed it to the latent mask and to Subject Uncrop's cropped_masks so the regenerated and the composited region match."),
]

# Head Size Mode (owner 2026-10-13, C2C D8.21): appended after every existing input, so saved workflows keep their values
_HEAD_INPUTS = [
    io.Combo.Input("head_size_mode", options=list(HEAD_SIZE_MODES), default=HEAD_SIZE_MODES[0], optional=True,
                   tooltip="match character proportions: room for the new character's own head-to-body ratio (from the poses, or head_scale), anchored at the chin. keep original composition: the original performer's head size and position. Decides the crop room, the mask padding and head_room_masks; the head is never stretched.",
                   extra_dict={"c2c_section": "Head room"}),
    io.Float.Input("head_scale", default=0.0, min=0.0, max=2.0, step=0.01, optional=True,
                   tooltip="New head size / original head size. 0 = measure it from original_pose and reference_pose (face width against shoulder width); without poses it is 1. Ignored in keep original composition.",
                   extra_dict={"c2c_section": "Head room", "c2c_show_if": {"head_size_mode": ["match character proportions"]}}),
    io.Custom("POSE_KEYPOINT").Input("original_pose", optional=True,
                                     tooltip="Pose of the original performer, per frame (DWPose / SDPose / OpenPose JSON). Gives the face size, the chin and the shoulders."),
    io.Custom("POSE_KEYPOINT").Input("reference_pose", optional=True,
                                     tooltip="Pose of the new character's reference image: its face width against its shoulder width sets the head scale. Needs the shoulders in the picture."),
]


def _head_room_args(masks, head_size_mode, head_scale, original_pose, reference_pose, threshold=0.1):
    """plan_masks / room_base / room_pad / report line for _plan_and_crop. Nothing connected and head_scale 0 -> the
    planner sees the input mask exactly as before (bit-identical crops), and dilation runs only inside the crop box."""
    h, w = int(masks.shape[1]), int(masks.shape[2])
    orig = pose_keypoint_to_wholebody(original_pose, canvas=(w, h))[0] if original_pose else None
    ref = pose_keypoint_to_wholebody(reference_pose)[0] if reference_pose else None
    union, pad, line = head_room_plan(masks.detach().cpu().float(), head_size_mode or HEAD_SIZE_MODES[0],
                                      float(head_scale or 0.0), orig, ref, threshold)
    plan_masks = None if (not original_pose and not reference_pose and not head_scale) else union
    return plan_masks, union, pad, line


# D0.48 slice 2: the former H3 Subject Crop (Advanced) dials, now the "tracked (advanced)" / "zoomed (advanced)"
# modes of H3 Subject Crop (same sub-input names, so old saves and API prompts map one to one).
ADVANCED_SUFFIX = " (advanced)"
LEGACY_ADVANCED_ID = "MiniMaxH3_SubjectCropAdvanced"


def _advanced_dials():
    def dial(name, **over):
        build = {
            "crop_scale": lambda: io.Float.Input("crop_scale", default=1.5, min=0.0, max=4.0, step=0.05,
                                                 tooltip="How much padding the crop promises around the subject, as a multiple of its size. At 1.0 the crop is tight with no padding; at 4.0 the subject sits in three times its own size of padding. At 0 cropping is skipped and the whole frame passes through, resized to the divisible_by grid when needed."),
            "min_padding_allowed": lambda: io.Float.Input("min_padding_allowed", default=0.7, min=0.0, max=1.0, step=0.05,
                                                    tooltip="The padding you always get, as a fraction of the promise. At 0 padding may be sacrificed entirely (flexible); at 1 the full promise can only be broken by the image edge (guaranteed); 0.7 is firm."),
            "min_padding_allowed_window": lambda: io.Int.Input("min_padding_allowed_window", default=16, min=1, max=256,
                                                 tooltip="How long motion must last (about half this many frames) before the minimum protects it. At 1 every raw frame is protected, mask noise included; at 256 brief excursions may dip below the minimum."),
            "pad_deficit_tol": lambda: io.Int.Input("pad_deficit_tol", default=16, min=1, max=999,
                                                      tooltip="Padding dips shorter than this many frames are ignored instead of chased, keeping the crop calm. At 1 every dip is corrected immediately; at 999 lost padding is never restored."),
            "pad_surplus_tol": lambda default=16: io.Int.Input("pad_surplus_tol", default=default, min=1, max=999,
                                                                   tooltip="Extra padding (a crop bigger than needed) lasting shorter than this many frames is kept rather than trimmed, riding out occlusions and dips at a steady size. At 1 the crop follows every size change tightly; at 999 it holds one constant size for the whole clip."),
            "resize_cost": lambda: io.Float.Input("resize_cost", default=2.0, min=0.05, max=16.0, step=0.05,
                                                  tooltip="How much the crop resists changing size, relative to moving (movement_cost). Near 0 it rescales freely instead of moving; at 16 it almost never rescales, moving and running large instead."),
            "movement_cost": lambda: io.Float.Input("movement_cost", default=1.0, min=0.05, max=16.0, step=0.05,
                                                tooltip="How much the crop resists moving: the yardstick the other costs trade against. Near 0 it glues itself to the subject; at 16 it approaches one static box around the subject's whole travel."),
            "center_pull": lambda: io.Float.Input("center_pull", default=0.0001, min=0.0, max=0.5, step=0.0001,
                                                  tooltip="How strongly the subject is kept centered when the plan has a choice. At 0 the crop parks wherever is cheapest, which can look arbitrary; at 0.5 it recenters constantly at the price of extra movement."),
            "end_tightening": lambda: io.Float.Input("end_tightening", default=0.0, min=0.0, max=1.0, step=0.05,
                                                        tooltip="Fraction of the normal shrink pressure that still applies inside the end window (end_tightening_window). At 0 the crop holds its size through the ends; at 1 the ends tighten to the subject like mid-clip and the window only steadies position."),
            "end_tightening_window": lambda: io.Int.Input("end_tightening_window", default=80, min=0, max=256,
                                                    tooltip="How many frames at each end the crop is held settled, so the clip starts and ends on a steady crop. At 0 the crop may drift and rescale right through the first and last frame; at 256 a long stretch at each end is held, shrinking only as much as end_tightening allows."),
            "zoom_step": lambda: io.Float.Input("zoom_step", default=1.0, min=1.0, max=4.0, step=0.05,
                                                tooltip="Whether crop size changes smoothly or snaps to discrete zoom levels this ratio apart. At 1.0 size changes continuously; at 2.0 every zoom level doubles the previous one."),
            "max_zoom_rate": lambda: io.Float.Input("max_zoom_rate", default=0.0, min=0.0, max=2.0, step=0.01,
                                                    tooltip="Caps how fast the crop may rescale between adjacent frames. At 0 or 1 the speed is uncapped; at 1.02 the crop zooms at most about 2% per frame, lagging smoothly behind fast growth."),
            "aspect_ratio": lambda: io.Float.Input("aspect_ratio", default=0.0, min=0.0, max=10.0, step=0.01,
                                                   tooltip="Fixes the crop shape as width divided by height (1.78 is 16:9). At 0 the planner chooses the shape that best balances padding, stillness, and size for this clip."),
            "seamless_loop": lambda: io.Boolean.Input("seamless_loop", default=False,
                                                      tooltip="Plans the crop path so the last frame wraps seamlessly into the first, for clips that genuinely repeat. Disables the end holds."),
        }[name]
        return build(**over)

    tracked_dials = [dial("crop_scale"), dial("min_padding_allowed"),
                     dial("min_padding_allowed_window"), dial("pad_deficit_tol"),
                     dial("pad_surplus_tol", default=32),
                     dial("movement_cost"), dial("center_pull"),
                     dial("end_tightening"), dial("end_tightening_window"),
                     dial("aspect_ratio"), dial("seamless_loop")]
    zoomed_dials = [dial("crop_scale"), dial("min_padding_allowed"),
                    dial("min_padding_allowed_window"), dial("pad_deficit_tol"),
                    dial("pad_surplus_tol"), dial("resize_cost"),
                    dial("movement_cost"), dial("center_pull"),
                    dial("end_tightening"), dial("end_tightening_window"),
                    dial("zoom_step"), dial("max_zoom_rate"),
                    dial("aspect_ratio"), dial("seamless_loop")]
    return tracked_dials, zoomed_dials


class MiniMaxH3_SubjectCrop(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        adv_tracked, adv_zoomed = _advanced_dials()
        return io.Schema(
            node_id="MiniMaxH3_SubjectCrop",
            has_intermediate_output=True,  # L9.290: core resends this ui when the node is served from cache
            display_name="H3 Subject Crop",
            category=CATEGORY,
            description="Crops a region around the masked subject from every frame, sized so the whole batch stacks into one tensor. Position, size, and shape are chosen together over the whole clip, so the crop holds still through mask jitter and follows only sustained motion.",
            inputs=[
                io.Image.Input("original_images", tooltip="Video frames as a batch."),
                io.Mask.Input("masks", tooltip="Subject masks, one per frame. Clean them first (Mask Cleanup) if the segmentation is noisy."),
                io.DynamicCombo.Input(
                    "mode",
                    tooltip="In order of increasing complexity. combined: one static crop with padding around the subject's whole travel. tracked: a constant-size crop that stays still until the subject would leave it, then moves as little as possible. zoomed: the crop also follows the subject's size, planned over the whole clip, every crop resampled to a fixed output resolution.",
                    options=[
                        io.DynamicCombo.Option("combined", [
                            io.Float.Input("crop_scale", default=1.5, min=0.0, max=4.0, step=0.05,
                                           tooltip="Crop size as a multiple of the subject's combined extent across all frames: 1.5 leaves a third of the crop as margin around the whole travel. 1.0 hugs the travel exactly. At 0 cropping is skipped and the whole frame passes through, resized to the divisible_by grid when needed."),
                            io.Float.Input("aspect_ratio", default=0.0, min=0.0, max=10.0, step=0.01,
                                           tooltip="Crop shape as width divided by height (e.g. 1.78), reached by growing the smaller dimension. 0 sizes width and height from the mask's whole travel."),
                        ]),
                        io.DynamicCombo.Option("tracked", [
                            io.Float.Input("crop_scale", default=1.5, min=0.0, max=4.0, step=0.05,
                                           tooltip="Crop size as a multiple of the subject's size: 1.5 keeps the subject at two thirds of the crop with the rest as padding, at any resolution. 1.0 crops tight, leaving no padding for the padding setting to keep; 4.0 surrounds the subject with three times its own size. At 0 cropping is skipped and the whole frame passes through, resized to the divisible_by grid when needed."),
                            io.Combo.Input("padding", options=["guaranteed", "firm", "flexible"], default="firm",
                                           tooltip="How firmly the crop_scale padding is kept. guaranteed: never less than promised on any frame, whatever it costs in size or movement; only the image edge can break it, and mask noise counts as subject, so clean the masks first. firm: at least 70% is always kept, the rest yields briefly during fast motion. flexible: padding yields first whenever keeping it would cost stillness or tightness."),
                            io.Combo.Input("prefer", options=["stillness", "tightness"], default="stillness",
                                           tooltip="What pays for keeping the padding when the subject moves. stillness: the crop runs larger so it can move less. tightness: the crop stays as small as the padding allows and moves as much as needed instead."),
                            io.Float.Input("aspect_ratio", default=0.0, min=0.0, max=10.0, step=0.01,
                                           tooltip="Crop shape as width divided by height (e.g. 1.78). 0 lets the planner choose the shape that best balances padding, stillness, and size for this clip."),
                            io.Boolean.Input("seamless_loop", default=False,
                                             tooltip="Plan the crop path so the last frame wraps seamlessly into the first. Only for clips that genuinely repeat."),
                        ]),
                        io.DynamicCombo.Option("zoomed", [
                            io.Float.Input("crop_scale", default=1.5, min=0.0, max=4.0, step=0.05,
                                           tooltip="Crop size as a multiple of the subject's size: 1.5 keeps the subject at two thirds of the crop with the rest as padding, so the subject holds a constant share of the output at any resolution. 1.0 crops tight, leaving no padding for the padding setting to keep; 4.0 surrounds the subject with three times its own size. At 0 cropping is skipped and the whole frame passes through, resized to the divisible_by grid when needed."),
                            io.Combo.Input("padding", options=["guaranteed", "firm", "flexible"], default="firm",
                                           tooltip="How firmly the crop_scale padding is kept. guaranteed: never less than promised on any frame, whatever it costs in size, movement, or rescaling; only the image edge can break it, and mask noise counts as subject, so clean the masks first. firm: at least 70% is always kept, the rest yields briefly during fast motion. flexible: padding yields first whenever keeping it would cost stillness or tightness."),
                            io.Combo.Input("prefer", options=["stillness", "tightness"], default="stillness",
                                           tooltip="What pays for keeping the padding when the subject moves. stillness: the crop moves and rescales as little as possible, running larger instead. tightness: the crop and the output resolution stay as small as the padding allows, moving and rescaling as much as needed instead."),
                            io.Int.Input("pad_surplus_tol", default=16, min=1,
                                         tooltip="Extra padding (a crop bigger than needed) lasting shorter than this many frames is kept rather than trimmed, riding out occlusions and dips at a steady size. At 1 the crop follows every size change tightly; very high holds one constant size for the whole clip."),
                            io.Float.Input("zoom_step", default=1.0, min=1.0, max=4.0, step=0.05,
                                           tooltip="Whether crop size changes smoothly or snaps to discrete zoom levels this ratio apart. At 1.0 size changes continuously; at 2.0 every zoom level doubles the previous one."),
                            io.Float.Input("aspect_ratio", default=0.0, min=0.0, max=10.0, step=0.01,
                                           tooltip="Shape of every crop and of the output resolution, as width divided by height (e.g. 1.78). 0 lets the planner choose the shape that best balances padding, stillness, and rescaling for this clip. Output size is automatic: the largest crop stays at 1:1 pixel scale."),
                            io.Boolean.Input("seamless_loop", default=False,
                                             tooltip="Plan crop position and size so the last frame wraps seamlessly into the first. Only for clips that genuinely repeat."),
                        ]),
                        # D0.48 slice 2, appended: every planner cost exposed (was H3 Subject Crop (Advanced))
                        io.DynamicCombo.Option("tracked" + ADVANCED_SUFFIX, adv_tracked),
                        io.DynamicCombo.Option("zoomed" + ADVANCED_SUFFIX, adv_zoomed),
                    ],
                ),
                io.Int.Input("divisible_by", default=16, min=1,
                             tooltip="Crop width and height are rounded up to a multiple of this. Match the model's resolution requirement."),
                _UPSCALE_MEGAPIXELS,
                *_HEAD_INPUTS,
                # G1 (zero-offset plan), appended last: one crop plan for a whole job instead of one per window
                io.BoundingBox.Input("bboxes", optional=True, force_input=True,
                                     tooltip="Optional: crop exactly at these boxes instead of planning - wire the "
                                             "bboxes of a Subject Crop run on the WHOLE clip (or one box). A job "
                                             "that runs Subject Crop per window otherwise plans each window on its "
                                             "own and the crop moves between segments."),
                io.Int.Input("bboxes_first_frame", default=0, min=0, max=10_000_000, optional=True,
                             tooltip="Which of the given per-frame boxes is this batch's first frame (the window's "
                                     "start in the whole clip). Ignored for a single box.",
                             extra_dict={"c2c_section": "Given boxes"}),
                # D0.48 slice 2, appended last: was H3 Subject Crop (Advanced)'s; 0.1 is what this node always used
                io.Float.Input("mask_threshold", default=0.1, min=0.0, max=1.0, step=0.01, optional=True,
                               tooltip="Mask values above this count as subject when measuring extents. Near 0 even "
                                       "faint feathered edges steer the crop; near 1 only solid mask cores do."),
                # L9.672, appended last
                io.Custom("C2C_VIDEO").Input(
                    "clip_matte", optional=True,
                    tooltip="For jobs that run in segments: wire the whole matte (the one going into H3 Job "
                            "Controller). Every segment then uses one crop that holds the subject in the whole clip, "
                            "so the frames a segment continues from line up. Without it each segment plans its own "
                            "crop. Works with mode combined. If the subject travels far, the crop gets larger."),
                # L9.695, appended last
                io.Combo.Input("enlarge_method", options=list(ENLARGE_METHODS), default=ENLARGE_METHODS[0], optional=True,
                               tooltip="How upscale_megapixels makes the picture larger. bicubic: as before, a little "
                                       "softer. lanczos: keeps more fine detail, in full float precision, HDR light "
                                       "included. Making it smaller always uses lanczos. Masks are not affected.",
                               extra_dict={"c2c_section": "Output",
                                           "c2c_show_if": {"upscale_megapixels": {"not": [0]}}}),
            ],
            outputs=_OUTPUTS,
        )

    @classmethod
    def execute(cls, original_images, masks, mode, divisible_by, upscale_megapixels=0.0,
                head_size_mode=HEAD_SIZE_MODES[0], head_scale=0.0, original_pose=None,
                reference_pose=None, bboxes=None, bboxes_first_frame=0, mask_threshold=0.1,
                clip_matte=None, enlarge_method=ENLARGE_METHODS[0]) -> io.NodeOutput:
        if enlarge_method not in ENLARGE_METHODS:
            raise ValueError(f"enlarge_method must be one of {', '.join(ENLARGE_METHODS)}, got {enlarge_method!r}")
        sel = mode["mode"]
        threshold = 0.1 if mask_threshold is None else float(mask_threshold)
        if sel.endswith(ADVANCED_SUFFIX):
            # exactly what H3 Subject Crop (Advanced) did: the dials ARE the planner parameters
            sel = sel[:-len(ADVANCED_SUFFIX)]
            p = dict(mode)
            p["mode"] = sel
            for key, val in (("resize_cost", 2.0), ("zoom_step", 1.0), ("max_zoom_rate", 0.0)):
                p.setdefault(key, val)
        elif sel == "combined":
            p = {"crop_scale": mode["crop_scale"],
                 "aspect_ratio": mode["aspect_ratio"]}
        else:
            p = _cell_params(mode)
        if bboxes is not None:
            masks = _masks_for_given_boxes(masks, int(original_images.shape[0]), int(bboxes_first_frame or 0))
        plan_masks, room, room_pad, line = _head_room_args(masks, head_size_mode, head_scale, original_pose,
                                                           reference_pose, threshold)
        fixed = None
        if bboxes is not None:
            fixed = given_boxes(bboxes, int(bboxes_first_frame or 0), int(original_images.shape[0]),
                                int(original_images.shape[2]), int(original_images.shape[1]))
        elif clip_matte is not None and p["crop_scale"] >= 1.0:          # full frame (0) never moves
            if sel != "combined":
                raise ValueError(f"H3 Subject Crop: clip_matte gives one still crop for the whole clip, mode '{sel}' "
                                 "moves it - set mode to combined, or run Subject Crop once on the whole clip and wire "
                                 "its bboxes.")
            if plan_masks is not None:
                raise ValueError("H3 Subject Crop: clip_matte does not know the extra head room of head_scale / the "
                                 "poses - set head_size_mode to keep original composition and head_scale to 0 and "
                                 "disconnect the poses, or wire bboxes instead.")
            box, note = _clip_box(clip_matte, masks, p, divisible_by, threshold)
            fixed, line = ([dict(box)] * int(original_images.shape[0]), None), f"{line}\n{note}" if line else note
        return _plan_and_crop(original_images, masks, sel, p,
                              divisible_by, threshold, upscale_megapixels, plan_masks, room, line, fixed=fixed,
                              room_pad=room_pad, enlarge_method=enlarge_method)


def _lock_device(like: torch.Tensor) -> torch.device:
    try:
        import comfy.model_management as mm
        return mm.get_torch_device()
    except Exception:  # noqa: BLE001 - no ComfyUI device manager (tests): stay where the frames are
        return like.device


# L9.512: the colour lock, appended after every existing input; "off" runs exactly the code from before it existed.
_LOCK_ON = {"colour_lock": {"not": [LOCK_MODES[0]]}}
_LOCK_INPUTS = [
    io.Combo.Input("colour_lock", options=list(LOCK_MODES), default=LOCK_MODES[0], optional=True,
                   tooltip="Removes the colour difference between the generated crop and the original video, so the "
                           "mask edge neither shows nor flickers. It learns the difference from original pixels around "
                           "the mask that the edit did not change. match: one smooth colour correction per frame. "
                           "match + edge: also evens out what is left right at the mask edge, fading inwards. "
                           "Connect cropped_masks. The report shows the numbers before and after."),
    io.Float.Input("lock_strength", default=1.0, min=0.0, max=1.0, step=0.05, optional=True,
                   tooltip="How much of the measured colour difference is removed. 1 = all of it.",
                   extra_dict={"c2c_show_if": _LOCK_ON}),
    io.Float.Input("hide_old_subject", default=1.0, min=0.0, max=1.0, step=0.05, optional=True,
                   tooltip="For 'exact outside mask'. The feather runs inside the mask, where the original video still "
                           "shows the OLD subject, so it mixes that into the edge of the new one - the usual cause of a "
                           "dark or coloured rim. This shortens the feather there and keeps it long where the background "
                           "matches. It does not change any colour of the new subject. 0 = always the full feather. Lower "
                           "it if fine hair looks cut. For a replaced subject a feather of 8-16 works best; 32 and "
                           "more leave more of the old picture near the edge.",
                   extra_dict={"c2c_show_if": {**_LOCK_ON, "protect": ["exact outside mask"]}}),
    io.Float.Input("steady_mask", default=0.0, min=0.0, max=1.0, step=0.05, optional=True,
                   tooltip="Calms a mask whose edge jumps from frame to frame, following the motion of the original "
                           "video. 0 = use the mask exactly as given. When it is on, 'outside the mask' means outside "
                           "the calmed mask. The report says when the mask jumps.",
                   extra_dict={"c2c_show_if": _LOCK_ON}),
    io.Combo.Input("check_view", options=list(VIEWS), default=VIEWS[0], optional=True,
                   tooltip="What the check_view output shows (the images output is never changed by this). before | "
                           "after: the crop area without and with the lock. colour change x4: grey = untouched. ring "
                           "used: green = original pixels it learned from, red = rejected because they really changed.",
                   extra_dict={"c2c_show_if": _LOCK_ON}),
    io.Float.Input("time_smooth", default=0.65, min=0.0, max=1.0, step=0.05, optional=True,
                   tooltip="How steady the correction is over time. 0 = every frame on its own. Higher = steadier; real "
                           "colour flicker of the generated clip is still followed when the ring shows it clearly. "
                           "Never smooths across a cut.",
                   extra_dict={"c2c_section": "Lock details", "c2c_show_if": _LOCK_ON}),
    io.Int.Input("ring_gap", default=12, min=0, max=256, optional=True,
                 tooltip="Pixels skipped outside the mask before learning starts, so motion blur, hair and glow of the "
                         "subject are not mistaken for background.",
                 extra_dict={"c2c_section": "Lock details", "c2c_show_if": _LOCK_ON}),
    io.Int.Input("ring_width", default=32, min=4, max=512, optional=True,
                 tooltip="Width in pixels of the ring of original picture it learns from.",
                 extra_dict={"c2c_section": "Lock details", "c2c_show_if": _LOCK_ON}),
    io.Int.Input("edge_reach", default=48, min=1, max=1024, optional=True,
                 tooltip="How far into the mask the edge correction reaches before it has faded out, in pixels.",
                 extra_dict={"c2c_section": "Lock details", "c2c_show_if": {"colour_lock": [LOCK_MODES[2]]}}),
    io.Float.Input("rim_colour_cleanup", default=0.0, min=0.0, max=1.0, step=0.05, optional=True,
                   tooltip="Off by default. Takes a thin coloured halo out of the outermost 4-8 pixels inside the mask. It only "
                           "acts where that colour is found neither deeper inside the subject nor around the mask in the "
                           "generated picture. A REAL trim or piping that exists only on the rim looks the same and is "
                           "faded too. A halo in a colour the subject also has is left alone. Raise it only when you see "
                           "a halo, and check the edge.",
                   extra_dict={"c2c_section": "Lock details", "c2c_show_if": _LOCK_ON}),
]


# L9.515: the Skin row (experimental), appended after every existing input; "Off" never calls the skin code.
_SKIN_ON = {"skin": {"not": [SKIN_MODES[0]]}}
_SKIN_INPUTS = [
    io.Combo.Input("skin", options=list(SKIN_MODES), default=SKIN_MODES[0], optional=True,
                   tooltip="Experimental (A/B not done yet). Replaces H3's frozen finest skin texture with "
                           "plate-matched detail and fresh grain inside the pasted region. Off: untouched (exact "
                           "original output). Same actor (keep plate skin): warps the plate's own fine skin detail "
                           "onto the new face and matches grain. New actor (match plate grain): keeps the new face's "
                           "detail, matched to the plate's contrast and grain. The report shows the before/after "
                           "numbers.",
                   extra_dict={"c2c_section": "Skin (experimental)"}),
    io.Float.Input("skin_strength", default=0.8, min=0.0, max=1.0, step=0.05, optional=True,
                   tooltip="How strongly the skin pass is blended in over the pasted area. 0 = no change, 0.8 = safe "
                           "starting point, 1.0 = full plate-matched detail and grain.",
                   extra_dict={"c2c_section": "Skin (experimental)", "c2c_show_if": _SKIN_ON}),
    io.Boolean.Input("skin_colour", default=True, optional=True,
                     tooltip="Nudges the generated skin's average tone toward the plate's: one value per shot that follows "
                             "its light, with the red-green shift limited to +-3 (8-bit) so real lighting and blush stay intact. New actor: "
                             "every channel is limited to +-3, so another skin colour stays what it is.",
                     extra_dict={"c2c_section": "Skin details", "c2c_show_if": _SKIN_ON}),
    io.Boolean.Input("protect_mouth_eyes", default=True, optional=True,
                     tooltip="Same actor only. Leaves eyes, brows, nostrils and the mouth opening as generated instead "
                             "of warping plate detail over them (found by darkness, not a face parser).",
                     extra_dict={"c2c_section": "Skin details", "c2c_show_if": {"skin": [SKIN_MODES[1]]}}),
    io.Boolean.Input("fresh_grain", default=True, optional=True,
                     tooltip="Uses a new grain seed on every frame, like a real camera. Off keeps the same grain "
                             "pattern fixed across every frame (does not disable grain).",
                     extra_dict={"c2c_section": "Skin details", "c2c_show_if": _SKIN_ON}),
    io.Int.Input("grain_seed", default=0, min=0, max=0xFFFFFFFF, optional=True,
                 tooltip="Starting seed for the plate-matched grain (advances by 1 per frame when fresh_grain is on). "
                         "Change it to re-roll the grain pattern.",
                 extra_dict={"c2c_section": "Skin details", "c2c_show_if": _SKIN_ON}),
]


def _skin_alphas(cropped_masks, boxes, feather, protect, img_h, img_w, device, dtype):
    alphas = []
    for i, b in enumerate(boxes):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        x, y, w, h = (int(round(b[k])) for k in ("x", "y", "width", "height"))
        m = _resize_mask(cropped_masks[i], w, h) if cropped_masks is not None else None
        alphas.append(protect_alpha(protect, h, w, x, y, img_h, img_w, feather, m, device, dtype))
    return alphas


# L9.686: an ordinary clip on a scene-linear EXR plate
CROP_LIGHT = ("same as original", "SDR sRGB, on a linear EXR plate", "SDR ACES Rec.709, on a linear EXR plate")


# L9.695: what the plate and the crop hold. "auto" looks for values above 1, which a dim EXR does not have
PLATE_LIGHT = ("auto", "display 0..1", "scene-linear")


def _crop_to_linear(crops, kind: str):
    out = []
    for f in crops:
        _c2c_check_interrupt()
        x = _HM.srgb_to_linear(f[..., :3].float().cpu())
        out.append(torch.from_numpy(_HA.undo_aces_view(x.numpy())) if kind == CROP_LIGHT[2] else x)
    return torch.stack(out).to(crops.device)


def _plate_in_box(plate, box):
    """The plate's RGB under one crop box; a box that hangs over the picture edge repeats the edge, like the paste does."""
    x, y, w, h = (int(round(box[k])) for k in ("x", "y", "width", "height"))
    ih, iw = plate.shape[:2]
    if x >= 0 and y >= 0 and x + w <= iw and y + h <= ih:
        return plate[y:y + h, x:x + w, :3]
    rows = torch.arange(y, y + h, device=plate.device).clamp(0, ih - 1)
    cols = torch.arange(x, x + w, device=plate.device).clamp(0, iw - 1)
    return plate[rows][:, cols, :3]


def _whole_crop(crop, plate, box):
    """(crop, margins): what the H3 VAE cut off its sides put back, so that haze and mask are read in the right place."""
    size = expected_crop_size(box, int(round(box["width"])), int(round(box["height"])))

    def fill():
        p = _resize_image(_plate_in_box(plate, box), *size)
        return torch.cat([p, torch.ones_like(p[..., :1])], dim=-1).to(crop.device)      # alpha 1 for an RGBA crop

    return recover_vae_crop(crop, *size, fill)


_AIR = {"c2c_section": "Match the plate's air"}      # L9.686


class MiniMaxH3_SubjectUncrop(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3_SubjectUncrop",
            has_intermediate_output=True,  # L9.290: core resends this ui when the node is served from cache
            display_name="H3 Subject Uncrop",
            category=CATEGORY,
            description="Pastes processed crops back into the original frames with a feathered border, optionally confined by a mask. The paste is pixel-exact when the crop size was not changed.",
            inputs=[
                io.Image.Input("cropped_images", tooltip="Processed cropped frames."),
                io.Image.Input("original_images", tooltip="Original frames to paste into."),
                io.BoundingBox.Input("bboxes", force_input=True,
                                     tooltip="Boxes from Subject Crop, one per frame. A single box or single frame is applied to every frame; extra boxes within a frame are ignored. When inputs disagree on frame count, extra frames are dropped."),
                io.Mask.Input("cropped_masks", optional=True,
                              tooltip="Confines the paste to the mask, one per crop at any resolution. A single mask is applied to every frame. Used exactly as given; pre-blur the mask for a soft edge."),
                io.Int.Input("feather", default=16, min=0,
                             tooltip="Blend width in pixels, feathered inward from the crop border. Sides touching the image edge are not feathered."),
                # A16 s9/s16, appended: what may change in the plate, and a measured ledger of what did
                io.Combo.Input("protect", options=list(PROTECT_MODES), default=PROTECT_MODES[0], optional=True,
                               tooltip="feathered box: the whole crop goes back, feathered at the box border (as "
                                       "before; the background inside the box is the model's). exact outside mask: "
                                       "every pixel outside cropped_masks stays bit-exact the original; the feather "
                                       "runs INSIDE the mask edge. soft mask edge: the mask's own soft values are the "
                                       "blend. whole crop: the crop replaces the box, no feather."),
                *_LOCK_INPUTS,
                *_SKIN_INPUTS,
                # L9.680, appended: 0 = off, the crop is pasted exactly as before
                io.Float.Input("haze_match", default=0.0, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="Puts the haze and soft shadows of the original video back into the new part. H3 "
                                       "often paints cleaner, darker shadows, which shows as a dark or off-colour area "
                                       "around a replaced mouth or face. Learned just inside the mask edge, before "
                                       "pasting. 0 = off, 1 = full. Connect cropped_masks. If the new part really is "
                                       "darker (black hair on a blond actor), use a lower value.",
                               extra_dict=_AIR),
                # L9.686, appended: drifting smoke and fire; the defaults leave the paste exactly as before
                io.Combo.Input("haze_mode", options=list(HAZE_MODES), default=HAZE_MODES[0], optional=True,
                               tooltip="one value per shot: steady haze, as before. follow the plate: measures the haze "
                                       "on every frame, for smoke that drifts in and out. It compares the dark tones of "
                                       "the old and the new part, so it fits a part of similar darkness (dark hair for "
                                       "dark hair). Use it with haze_match at 1. With colour_lock on, the lock works first and "
                                       "the haze is learned from the corrected crop. stronger towards the middle: for a large new "
                                       "part whose middle comes out too dark and too contrasty while its edge fits (a new "
                                       "face in a hazy beard). It learns the haze and how it grows from the mask edge "
                                       "inwards, one curve per shot. Connect painted_masks for the best result. towards the middle, "
                                       "steady fit: the same, for takes where that one reports 'not applied' or differs from "
                                       "take to take (only dark hair in common with the original).",
                               extra_dict={**_AIR, "c2c_show_if": {"haze_match": {"gt": 0}}}),
                io.Float.Input("fire_in_front", default=0.0, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="Keeps flames and fire-lit smoke of the original video in front of the new part. "
                                       "It finds places that turn orange for a while; a flame that burns in one place for "
                                       "the whole shot is not found. 0 = off. Connect cropped_masks.",
                               extra_dict=_AIR),
                io.Float.Input("match_softness", default=0.0, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="Softens the new part on frames where the original video gets softer than in "
                                       "its clear frames (smoke, focus, motion). It never sharpens. 0 = off, 1 = full. "
                                       "Connect cropped_masks.", extra_dict=_AIR),
                io.Combo.Input("crop_colour", options=list(CROP_LIGHT), default=CROP_LIGHT[0], optional=True,
                               tooltip="Only for pasting an ordinary video clip into an EXR plate (linear Rec.709, from H3 "
                                       "HDR Load EXR Sequence). sRGB: a clip straight from H3 or a camera. ACES "
                                       "Rec.709: the clip was made from a Nuke 'Output - Rec.709' render of the plate. The "
                                       "clip is turned into the light of the plate before pasting; pixels outside the "
                                       "mask keep the EXR values exactly.",
                               extra_dict={"c2c_section": "Match the plate's air"}),
                # L9.680, appended: only read by haze_mode "stronger towards the middle"
                io.Mask.Input("painted_masks", optional=True,
                              tooltip="Only for haze_mode 'stronger towards the middle': the mask the sampler painted in, "
                                      "cropped like the crop (the one that goes to the latent mask). Use it when "
                                      "cropped_masks is smaller than that mask. Not connected: cropped_masks is used. "
                                      "haze_floor and motion_blur read it too."),
                # L9.695, appended: 0 = off, the crop is pasted exactly as before
                io.Float.Input("haze_floor", default=0.0, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="Lifts the blacks of the new part to the blacks of the original video. In haze or "
                                       "smoke nothing looks fully black, but H3 paints an open mouth or a nostril clean "
                                       "and dark. Only tones near black change. Works alone or after haze_match. 0 = off, "
                                       "1 = full. Connect cropped_masks. If the new part really holds something darker "
                                       "than anything in the original picture, use a lower value.", extra_dict=_AIR),
                # L9.695, appended: 0 = off
                io.Float.Input("motion_blur", default=0.0, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="Smears fast parts of the new part (lips, jaw, a turning head) along their own "
                                       "motion, like a film camera. H3 paints them too sharp. Parts that stand still "
                                       "keep every detail. The value is the shutter: 0.5 = 180 degrees, the normal film "
                                       "setting. 0 = off. Connect cropped_masks. Needs the frames in order.",
                               extra_dict=_AIR),
                # L9.695, appended: "auto" is the detection from before
                io.Combo.Input("plate_light", options=list(PLATE_LIGHT), default=PLATE_LIGHT[0], optional=True,
                               tooltip="What original_images and the crop hold. auto: values above 1 mean linear light. A "
                                       "dark linear EXR has none and is then blended as ordinary video: choose "
                                       "scene-linear for it (an EXR choice in crop_colour does this by itself). display 0..1: "
                                       "ordinary video, never treated as light. Used by the paste, colour_lock, haze and skin.",
                               extra_dict=_AIR),
                # L9.695 edges, appended: the first choice is haze_floor as before
                io.Combo.Input("haze_floor_mode", options=list(FLOOR_MODES), default=FLOOR_MODES[0], optional=True,
                               tooltip="How haze_floor lifts the blacks. smooth curve: as before; it also lifts tones that "
                                       "already fit, by about 3 of 255, and a dark mouth looks flat. keep texture: lifts only "
                                       "what is darker than the blacks of the original video and keeps its fine texture.",
                               extra_dict={**_AIR, "c2c_show_if": {"haze_floor": {"gt": 0}}}),
            ],
            outputs=[
                io.Image.Output(display_name="images", tooltip="Original frames with the crops blended back in."),
                io.String.Output(display_name="report", tooltip="What was kept exactly, blended and replaced, measured."),
                io.String.Output(display_name="ledger_json", tooltip="Per frame: box, crop size, scale, pixel counts, "
                                                                     "largest change where the original was kept."),
                io.Image.Output(display_name="check_view", tooltip="With colour_lock on and check_view set: the crop area "
                                                                   "for checking the edge. Otherwise the same as images."),
            ],
        )

    @classmethod
    def execute(cls, cropped_images, original_images, bboxes, feather, cropped_masks=None,
                protect=PROTECT_MODES[0], colour_lock=LOCK_MODES[0], lock_strength=1.0, hide_old_subject=1.0,
                steady_mask=0.0, check_view=VIEWS[0], time_smooth=0.65, ring_gap=12, ring_width=32,
                edge_reach=48, rim_colour_cleanup=0.0, skin=SKIN_MODES[0], skin_strength=0.8, skin_colour=True,
                protect_mouth_eyes=True, fresh_grain=True, grain_seed=0, haze_match=0.0,
                haze_mode=HAZE_MODES[0], fire_in_front=0.0, match_softness=0.0,
                crop_colour=CROP_LIGHT[0], painted_masks=None, haze_floor=0.0, motion_blur=0.0,
                plate_light=PLATE_LIGHT[0], haze_floor_mode=FLOOR_MODES[0]) -> io.NodeOutput:
        if isinstance(bboxes, dict):
            frames = None
        elif isinstance(bboxes, list) and bboxes and all(isinstance(f, list) and f for f in bboxes):
            frames = bboxes
        else:
            raise ValueError("bboxes must be a single box or a per-frame list of box lists")

        counts = {"cropped_images": cropped_images.shape[0],
                  "original_images": original_images.shape[0]}
        if frames is not None and len(frames) > 1:
            counts["bboxes"] = len(frames)
        if cropped_masks is not None and cropped_masks.shape[0] > 1:
            counts["cropped_masks"] = cropped_masks.shape[0]
        n = min(counts.values())
        if n < max(counts.values()):
            got = ", ".join(f"{k}={v}" for k, v in counts.items())
            logging.warning(
                f"MiniMaxH3 Subject Uncrop: frame counts differ ({got}), "
                f"using the first {n} frames of each")

        cropped_images = cropped_images[:n]
        original_images = original_images[:n]
        if cropped_masks is not None:
            cropped_masks = cropped_masks.expand(n, -1, -1) if cropped_masks.shape[0] == 1 else cropped_masks[:n]
        if frames is None:
            boxes = [bboxes] * n
        else:
            boxes = [f[0] for f in (frames * n if len(frames) == 1 else frames[:n])]
        boxes, scale_note = _scale_paste_boxes(boxes, original_images.shape[2], original_images.shape[1])
        if scale_note:
            logging.info(f"MiniMaxH3 Subject Uncrop: {scale_note}")

        if skin not in SKIN_MODES:
            raise ValueError(f"skin must be one of {', '.join(SKIN_MODES)}, got {skin!r}")

        if haze_mode not in HAZE_MODES:
            raise ValueError(f"haze_mode must be one of {', '.join(HAZE_MODES)}, got {haze_mode!r}")
        if crop_colour not in CROP_LIGHT:
            raise ValueError(f"crop_colour must be one of {', '.join(CROP_LIGHT)}, got {crop_colour!r}")
        if haze_floor_mode not in FLOOR_MODES:
            raise ValueError(f"haze_floor_mode must be one of {', '.join(FLOOR_MODES)}, got {haze_floor_mode!r}")
        to_linear = crop_colour != CROP_LIGHT[0]
        if plate_light not in PLATE_LIGHT:
            raise ValueError(f"plate_light must be one of {', '.join(PLATE_LIGHT)}, got {plate_light!r}")
        light = {PLATE_LIGHT[1]: False, PLATE_LIGHT[2]: True}.get(plate_light)           # None = look at the clips
        if to_linear and light is False:
            raise ValueError(f"H3 Subject Uncrop: crop_colour '{crop_colour}' is for a linear EXR plate, but plate_light "
                             f"says '{plate_light}'. Set plate_light to auto or scene-linear, or crop_colour to "
                             f"'{CROP_LIGHT[0]}'.")
        if to_linear:
            light = True                    # an EXR plate holds light, also a dark one without values above 1
            cropped_images = _crop_to_linear(cropped_images, crop_colour)
        haze, fire, soft = float(haze_match), float(fire_in_front), float(match_softness)
        floor, shutter = float(haze_floor), float(motion_blur)
        follow = haze > 0.0 and haze_mode == HAZE_MODES[1]
        deep = haze > 0.0 and haze_mode in HAZE_MODES[2:]
        wide = deep or floor > 0.0 or shutter > 0.0                 # these read painted_masks
        if wide and painted_masks is not None and painted_masks.shape[0] not in (1,) and painted_masks.shape[0] < n:
            raise ValueError(f"painted_masks has {painted_masks.shape[0]} frames, the clip has {n}: give one mask per "
                             "frame, or a single mask for all of them.")
        haze_note, skin_masks = "", cropped_masks
        air, margins = None, None
        if haze > 0.0 or fire > 0.0 or soft > 0.0 or floor > 0.0 or shutter > 0.0:
            if cropped_masks is None:
                haze_note = "haze match: not applied - connect cropped_masks, it learns just inside the mask edge."
            else:
                # one decision for the whole clip
                plate_linear = is_scene_linear(original_images) if light is None else light

                def air(crops, steady, device):
                    """haze, fire and softness of the plate for the crops (list of [h, w, C], one size)"""
                    nonlocal haze_note, skin_masks
                    h, w = crops[0].shape[:2]
                    plates, masks = [], []
                    for i, b in enumerate(boxes):
                        _c2c_check_interrupt()
                        plates.append(_resize_image(_plate_in_box(original_images[i], b), w, h).to(crops[0].device))
                        masks.append(_resize_mask(cropped_masks[i].float(), w, h))
                    use, done, notes = steady or masks, crops, []
                    where = use
                    if wide:
                        if painted_masks is not None:
                            where = [_resize_mask(painted_masks[min(i, painted_masks.shape[0] - 1)].float(), w, h)
                                     .to(crops[0].device) for i in range(len(boxes))]
                    if deep:
                        done, note = run_with_cpu_fallback(
                            lambda dev: match_haze_depth(done, plates, where, haze, device=dev, linear=plate_linear,
                                                         steady=haze_mode == HAZE_MODES[3]),
                            device=device, label="H3 Subject Uncrop haze match")
                        notes.append(note)
                    elif haze > 0.0 and not follow:
                        done, note = run_with_cpu_fallback(
                            lambda dev: match_haze(done, plates, use, haze, device=dev, linear=plate_linear),
                            device=device, label="H3 Subject Uncrop haze match")
                        notes.append(note)
                    if follow or fire > 0.0 or soft > 0.0:          # L9.686
                        done, note, fires = run_with_cpu_fallback(
                            lambda dev: match_air(done, plates, use, haze if follow else 0.0, fire, soft, device=dev,
                                                  linear=plate_linear),
                            device=device, label="H3 Subject Uncrop plate air")
                        notes.append(note)
                        if any(f is not None for f in fires) and skin != SKIN_MODES[0]:
                            # no skin texture or fresh grain on top of the plate's flames
                            skin_masks = torch.stack([m if f is None else m * (1 - f.to(m)) for m, f in zip(masks, fires)])
                    if floor > 0.0:                                 # L9.695: last, on what the steps above left too dark
                        done, note = run_with_cpu_fallback(
                            lambda dev: match_floor(done, plates, where, floor, device=dev, linear=plate_linear,
                                                    mode=haze_floor_mode),
                            device=device, label="H3 Subject Uncrop haze floor")
                        notes.append(note)
                    if shutter > 0.0:                               # L9.695: a camera smears the picture with its haze
                        done, note = run_with_cpu_fallback(
                            lambda dev: add_motion_blur(done, plates, where, shutter, boxes=boxes, device=dev,
                                                        linear=plate_linear),
                            device=device, label="H3 Subject Uncrop motion blur")
                        notes.append(note)
                    haze_note = "\n".join(notes)
                    return done

        if air is not None and colour_lock == LOCK_MODES[0]:
            whole = [_whole_crop(c, original_images[i], b) for i, (c, b) in enumerate(zip(cropped_images, boxes))]
            if len({c.shape for c, _ in whole}) == 1:
                margins = [m for _, m in whole]
                cropped_images = torch.stack([c for c, _ in whole])
            cropped_images = torch.stack(air(list(cropped_images), None, _lock_device(original_images)))

        def add_skin(out, report):
            if skin == SKIN_MODES[0]:
                return out, report
            alphas = _skin_alphas(skin_masks, boxes, feather, protect, original_images.shape[1],
                                  original_images.shape[2], out.device, torch.float32)
            # L9.564: skin_frames moves one frame's box of the plate at a time (not the whole clip); an
            # accelerator OOM retries on the CPU like the colour lock does.
            home = out.device
            out, infos = run_with_cpu_fallback(
                lambda dev: skin_frames(out.to(dev), original_images, boxes, [a.to(dev) for a in alphas], skin,
                                        strength=float(skin_strength), colour=bool(skin_colour),
                                        protect_mouth_eyes=bool(protect_mouth_eyes), fresh_grain=bool(fresh_grain),
                                        grain_seed=int(grain_seed), scene_linear=light),
                device=out.device, label="H3 Subject Uncrop skin")
            # a CPU retry hands back CPU tensors: return on the device the image came in on (review L9.564: a CPU
            # IMAGE under --gpu-only breaks the next node, as in L7.93)
            return out.to(home), f"{report}\n{skin_report(infos, skin)}"

        def add_banner(report):                                 # L9.447 / L9.564: both paths, same text
            if plate_light != PLATE_LIGHT[0]:
                report = f"{report}\nplate light: {plate_light} (set by hand)"
            if haze_note:
                report = f"{report}\n{haze_note}"
            if scale_note:                                      # L9.569
                report = f"{report}\nL9.569: {scale_note}"
            if n < max(counts.values()):
                return (f"WARNING: frame counts differ ({got}): only the first {n} frames were pasted and returned, "
                        f"the rest of the plate is missing from this output.\n{report}")
            return report

        if colour_lock not in LOCK_MODES:
            raise ValueError(f"colour_lock must be one of {', '.join(LOCK_MODES)}, got {colour_lock!r}")
        if colour_lock != LOCK_MODES[0]:
            s = LockSettings(colour_lock, float(lock_strength), float(time_smooth), int(ring_gap), int(ring_width),
                             int(edge_reach), float(hide_old_subject), float(rim_colour_cleanup),
                             float(steady_mask), check_view)
            out, ledger, info, view = run_with_cpu_fallback(
                lambda dev: locked_paste_frames(cropped_images, original_images, boxes, feather, cropped_masks, protect, s,
                                                resize_image=_resize_image, resize_mask=_resize_mask, device=dev, air=air,
                                                scene_linear=light),
                device=_lock_device(original_images), label="H3 Subject Uncrop colour lock")
            report = f"{ledger_report(ledger, protect, cropped_masks is not None)}\n{lock_report(info, s, cropped_masks is not None)}"
            out, report = add_skin(out, report)
            report = add_banner(report)
            return io.NodeOutput(out, report, json.dumps(ledger, separators=(",", ":")),
                                 out if view is None else view.to(output_device()), ui={"text": [report]})

        out, ledger = protected_paste_frames(
            cropped_images,
            original_images,
            boxes,
            feather,
            cropped_masks,
            protect,
            resize_image=_resize_image,
            resize_mask=_resize_mask,
            scene_linear=light,
        )
        for row, cut in zip(ledger, margins or []):              # put back before the haze step, still worth saying
            row["vae_margins_restored"] = cut
        report = ledger_report(ledger, protect, cropped_masks is not None)
        out, report = add_skin(out, report)
        report = add_banner(report)                             # L9.447: was only in the log
        return io.NodeOutput(out, report, json.dumps(ledger, separators=(",", ":")), out, ui={"text": [report]})
