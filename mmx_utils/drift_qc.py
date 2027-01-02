# Apache-2.0 — ComfyUI-WanNodeExperiments + ComfyUI-CustomNodePacks
# PORTED FROM: ComfyUI-WanNodeExperiments :: flow_core.py + CustomNodePacks :: _control_backends.py @ HEAD

from __future__ import annotations

from mmx_utils.interrupt_check import check as _c2c_check_interrupt
import json
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .optical_flow import compute_flow


@dataclass(frozen=True)
class DriftQCResult:
    passed: bool
    drift_per_frame: list[float]
    drift_heatmap: torch.Tensor
    report: str


def exterior_mask_from_edit(edit_mask: torch.Tensor) -> torch.Tensor:
    """1 outside edit region, 0 inside — [B,H,W] float."""
    m = edit_mask.float()
    if m.ndim == 4:
        m = m[:, :, :, 0] if m.shape[-1] == 1 else m.mean(dim=-1)
    if m.ndim == 3 and m.shape[0] == 1:
        m = m[0]
    if m.ndim == 2:
        m = m.unsqueeze(0)
    return (1.0 - m.clamp(0, 1)).contiguous()


def inject_pixel_shift(image: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
    """Shift IMAGE [1,H,W,3] by (dx,dy) pixels via grid_sample."""
    if image.ndim == 3:
        image = image.unsqueeze(0)
    _b, h, w, _c = image.shape
    x = image.permute(0, 3, 1, 2)
    theta = torch.tensor(
        [[[1.0, 0.0, 2.0 * float(dx) / max(w - 1, 1)],
          [0.0, 1.0, 2.0 * float(dy) / max(h - 1, 1)]]],
        dtype=torch.float32,
        device=x.device,
    )
    grid = F.affine_grid(theta, x.shape, align_corners=True)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True).permute(
        0, 2, 3, 1
    )


def exterior_of(edit_mask: torch.Tensor, t: int, size: tuple[int, int]) -> torch.Tensor:
    """[t, H, W]: 1 where the background is measured, for ``t`` frames of ``size`` (height, width)."""
    em = edit_mask.unsqueeze(0) if edit_mask.ndim == 2 else edit_mask
    if em.ndim == 4:
        em = em[..., 0] if em.shape[-1] == 1 else em.mean(dim=-1)
    if 1 < int(em.shape[0]) < t:                                 # L9.447: IndexError in the middle of the run before
        raise ValueError(f"H3 Drift QC: edit_mask has {int(em.shape[0])} frames and the clips {t} - give one mask per "
                         "frame, or a single mask for all.")
    if tuple(em.shape[-2:]) != size:       # any soft edge still counts as edit: never evidence
        em = F.interpolate(em.unsqueeze(1).float(), size=size, mode="bilinear",
                                  align_corners=False).squeeze(1).gt(0).float()
    ext = exterior_mask_from_edit(em)
    if ext.ndim == 2:
        ext = ext.unsqueeze(0).expand(t, -1, -1)
    elif ext.shape[0] == 1 and t > 1:
        ext = ext.expand(t, -1, -1)
    return ext[:t]


CHANGED = 0.08                  # mean change (0..1 picture) that no movement explains: other content, not noise
STILL = 0.6 / 255               # below this nothing visible moved: rounding of an 8-bit step
MOST = 0.98                     # "the part that moved most" = the 2 % of the background with the largest movement


def _local_mean(x: torch.Tensor, m: torch.Tensor, side: int = 15) -> torch.Tensor:
    """[H, W] -> mean over ``side`` x ``side`` pixels of the background only (the edit never leaks in)."""
    blur = lambda v: F.avg_pool2d(v[None, None], side, stride=1, padding=side // 2)[0, 0]  # noqa: E731
    return blur(x * m) / blur(m).clamp_min(1e-6)


def _seen_motion(pair: torch.Tensor, flow: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    """(1 where the flow may be believed [H, W], movement of the part that moved most in pixels, share of the background
    that was changed rather than moved).

    RAFT answers everywhere, also where there is nothing to follow (a plain wall, sky, black). Movement is believed only
    where moving the edited frame back by it makes the two frames clearly more alike than they are as they stand."""
    # A light blur first: reading a frame between its pixels blurs its grain, and that alone would look like a better match.
    smooth = F.avg_pool2d(pair.float().permute(0, 3, 1, 2), 5, stride=1, padding=2, count_include_pad=False)
    a, b = smooth.permute(0, 2, 3, 1)
    h, w = a.shape[:2]
    ys, xs = torch.meshgrid(torch.arange(h, device=a.device, dtype=torch.float32),
                            torch.arange(w, device=a.device, dtype=torch.float32), indexing="ij")
    grid = torch.stack([(xs + flow[0]) * 2 / max(w - 1, 1) - 1, (ys + flow[1]) * 2 / max(h - 1, 1) - 1], -1)
    back = F.grid_sample(b.permute(2, 0, 1)[None], grid[None], mode="bilinear", padding_mode="border",
                         align_corners=True)[0].permute(1, 2, 0)
    as_is, moved_back = (_local_mean((a - x).abs().mean(-1), m) for x in (b, back))
    explained = (moved_back < 0.75 * as_is) & (as_is - moved_back > STILL)
    changed = (as_is > CHANGED) & ~explained
    mag = _local_mean(torch.sqrt(flow[0] ** 2 + flow[1] ** 2) * explained, m)[m > 0.5].flatten()
    most = float(mag.kthvalue(max(1, int(round(MOST * mag.numel())))).values) if mag.numel() else 0.0
    return (explained | changed).float(), most, float((changed * m).sum() / m.sum().clamp(min=1.0))


def measure_exterior_drift(
    original: torch.Tensor,
    edited: torch.Tensor,
    edit_mask: torch.Tensor,
    *,
    threshold_px: float = 2.0,
    raft_size: str = "small",
    supersample: int = 2,
    view=None,
    device=None,
    details: dict | None = None,
) -> DriftQCResult:
    """
  `details` (H3 QC): an empty dict turns on the check that the movement RAFT reports is really there (see _seen_motion),
  and gets per frame `most_px` (the part of the background that moved most) and `changed` (share of the background that
  holds other content). A frame whose background is the same to the last bit is 0 without asking RAFT. None = as always.

  `device`: each pair of frames is moved there on its own, so the clips can stay in system memory (None = measure
  where the clips are). `view`: a function frame -> picture RAFT can read (0..1), applied to each frame of a pair.

  Compare original vs edited using RAFT on exterior pixels only.
  original/edited: [T,H,W,3]. edit_mask: [T,H,W] or [H,W], 1=inside edit.

  `supersample` exists because RAFT's sub-pixel accuracy scales with pixels-per-unit-
  displacement, and this node is asked to resolve drifts BELOW one pixel.

  Measured on a 192x192 synthetic pair with supersample=1 (i.e. RAFT at native size):
      injected 0.0 -> 0.0655   (err 0.066)
      injected 0.5 -> 0.2800   (err 0.220)
      injected 1.0 -> 0.7285   (err 0.272)  <-- misses the +/-0.25 gate
      injected 2.0 -> 1.6848   (err 0.315)  <-- misses the +/-0.25 gate
  RAFT-small systematically UNDER-reports small displacements at native resolution.

  This was hidden for a while because the unit test used 64x64 frames: `_prep_for_raft`
  upscales anything under RAFT_MIN_SIDE to 128, so the test was accidentally getting a 2x
  supersample and passing, while real crops (128-512px) got none and failed. Making the
  supersample explicit means the calibration gate covers the ACTUAL operating regime
  instead of an artefact of the test's frame size.
    """
    if original.ndim == 3:
        original = original.unsqueeze(0)
    if edited.ndim == 3:
        edited = edited.unsqueeze(0)
    t = min(original.shape[0], edited.shape[0])
    original = original[:t, ..., :3]                             # RGBA clips: drift is measured on the colour
    edited = edited[:t, ..., :3]

    ext = exterior_of(edit_mask, t, tuple(original.shape[1:3]))

    # Follow the CALLER's device — do not hardcode CPU here.
    # Hardcoding cpu had two bugs: (1) `pair` went to cpu while `ext` (derived from the
    # caller's mask) stayed on cuda, so `mag * m` below raised
    #   RuntimeError: Expected all tensors to be on the same device ... cuda:0 and cpu
    # and (2) it made run_with_cpu_fallback a no-op — the work was never on the accelerator,
    # so there was nothing to fall back FROM. The node picks the device; this honours it.
    dev = original.device if device is None else torch.device(device)
    home = original.device
    per_frame: list[float] = []
    heatmaps: list[torch.Tensor] = []

    ss = max(1, int(supersample))
    for i in range(t):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        pair = torch.stack([original[i].to(dev), edited[i].to(dev)], dim=0)
        m = ext[i].to(dev)
        if details is not None and bool((pair[0] == pair[1]).all(-1)[m > 0].all()):
            per_frame.append(0.0)
            heatmaps.append(torch.zeros(*m.shape, 3, device=home))
            details.setdefault("most_px", []).append(0.0)
            details.setdefault("changed", []).append(0.0)
            continue
        if view is not None:
            pair = view(pair)
        frames = pair
        if ss > 1:
            # Upscale BOTH frames identically, so a sub-pixel shift becomes a
            # multi-pixel one that RAFT can actually resolve. compute_flow returns
            # flow in the pixels of what it was given, so divide by ss to get back
            # to source pixels. Bilinear is fine here: we are measuring displacement,
            # not reconstructing detail.
            up = pair.permute(0, 3, 1, 2)
            up = F.interpolate(up, scale_factor=ss, mode="bilinear", align_corners=False)
            pair = up.permute(0, 2, 3, 1).contiguous()
        flow = compute_flow(pair, size=raft_size, device=dev)
        if flow.shape[0] and ss > 1:
            flow = F.interpolate(flow, size=ext.shape[-2:], mode="bilinear", align_corners=False) / float(ss)
        mag = torch.sqrt(flow[0, 0] ** 2 + flow[0, 1] ** 2) if flow.shape[0] else torch.zeros_like(m)
        if details is not None:
            seen, most, changed = _seen_motion(frames, flow[0], m)
            mag = mag * seen
            details.setdefault("most_px", []).append(most)
            details.setdefault("changed", []).append(changed)
        denom = float(m.sum().clamp(min=1.0))
        drift = float((mag * m).sum() / denom)
        per_frame.append(drift)
        hm = (mag * m).unsqueeze(-1).repeat(1, 1, 3)
        heatmaps.append(hm.to(home))

    heat = torch.stack(heatmaps, dim=0).to(original.dtype)
    peak = max(per_frame) if per_frame else 0.0
    passed = peak <= float(threshold_px)
    report = (
        f"exterior drift peak={peak:.4f}px threshold={threshold_px:g}px "
        f"frames={t} raft={raft_size} — {'PASS' if passed else 'FAIL'}"
    )
    return DriftQCResult(
        passed=passed,
        drift_per_frame=per_frame,
        drift_heatmap=heat,
        report=report,
    )


def drift_per_frame_json(values: list[float]) -> str:
    return json.dumps({"drift_px": values}, separators=(",", ":"))


def subject_placement(source_mask: torch.Tensor, output_mask: torch.Tensor, threshold: float = 0.5,
                      plate_scale: tuple[float, float] | None = None) -> dict:
    """Where the subject is in the output vs the source, per frame (A16 offset measurement).

    `source_mask` / `output_mask`: [frames, H, W] (or [H, W]) masks of the SUBJECT in the source and in the output
    (from any segmenter run on each). Per frame: centroid shift and the shift of each bounding-box edge, in pixels of
    these masks; negative x = left, negative y = up (the sign of the reference-video mechanism measured in A16).
    `plate_scale` (sx, sy) converts to original-plate pixels for a crop that was resized. Frames where either mask is
    empty are skipped and counted.
    """
    src = source_mask if source_mask.ndim == 3 else source_mask[None]
    out = output_mask if output_mask.ndim == 3 else output_mask[None]
    n = min(src.shape[0], out.shape[0])
    if src.shape[-2:] != out.shape[-2:]:
        raise ValueError(f"source mask {tuple(src.shape[-2:])} and output mask {tuple(out.shape[-2:])} differ in size: "
                         "measure both at the same resolution (both in the crop, or both in the plate).")
    h, w = src.shape[-2:]
    ys = torch.arange(h, dtype=torch.float32, device=src.device)[:, None]
    xs = torch.arange(w, dtype=torch.float32, device=src.device)[None, :]
    rows, skipped = [], 0
    for i in range(n):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        a = (src[i].float() > threshold).float()
        b = (out[i].float() > threshold).float()
        if a.sum() < 1 or b.sum() < 1:
            skipped += 1
            continue

        def stats(m):
            cy = float((m * ys).sum() / m.sum())
            cx = float((m * xs).sum() / m.sum())
            yy = torch.nonzero(m.amax(dim=1)).flatten()
            xx = torch.nonzero(m.amax(dim=0)).flatten()
            return cx, cy, int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max()), float(m.sum())

        ax, ay, al, at, ar, ab, aa = stats(a)
        bx, by, bl, bt, br, bb, ba = stats(b)
        rows.append({"frame": i, "dx": bx - ax, "dy": by - ay, "left": bl - al, "top": bt - at,
                     "right": br - ar, "bottom": bb - ab, "area_ratio": ba / aa})
    sx, sy = plate_scale or (1.0, 1.0)

    def summary(key, scale):
        v = [r[key] * scale for r in rows]
        if not v:
            return None
        v_sorted = sorted(v)
        return {"mean": round(sum(v) / len(v), 2), "median": round(v_sorted[len(v) // 2], 2),
                "min": round(v_sorted[0], 2), "max": round(v_sorted[-1], 2)}

    return {"frames_measured": len(rows), "frames_skipped": skipped,
            "units": "plate px" if plate_scale else "mask px",
            "centroid_dx": summary("dx", sx), "centroid_dy": summary("dy", sy),
            "top_edge": summary("top", sy), "left_edge": summary("left", sx),
            "bottom_edge": summary("bottom", sy), "right_edge": summary("right", sx),
            "area_ratio": summary("area_ratio", 1.0), "per_frame": rows}


def placement_report(p: dict) -> str:
    if not p["frames_measured"]:
        return f"Placement: no frame had both subject masks ({p['frames_skipped']} skipped)."
    u = p["units"]
    dx, dy = p["centroid_dx"], p["centroid_dy"]
    lines = [f"Placement ({p['frames_measured']} frames, {u}): subject centre moved {dx['mean']:+.1f} x, "
             f"{dy['mean']:+.1f} y on average (median {dx['median']:+.1f} / {dy['median']:+.1f}; "
             "negative = left / up)",
             f"  box edges: top {p['top_edge']['mean']:+.1f}, left {p['left_edge']['mean']:+.1f}, "
             f"bottom {p['bottom_edge']['mean']:+.1f}, right {p['right_edge']['mean']:+.1f}; "
             f"area x{p['area_ratio']['mean']:.3f}"]
    if p["frames_skipped"]:
        lines.append(f"  {p['frames_skipped']} frame(s) skipped: a mask was empty.")
    return "\n".join(lines)
