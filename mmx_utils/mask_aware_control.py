"""Make H3's ControlNet residual agree with the latent mask instead of fighting it.

THE DEFECT, with the lines it lives on.

ComfyUI's H3 Fun ControlNet adds its residual to every video row:

    comfy_extras/nodes_minimax_h3.py, MiniMaxH3FunControlPatch.after_block
        skip[args["layout"].audio_pos.to(skip.device)] = 0
        out["img"].add_(skip, alpha=self.strength)

Audio rows are zeroed. Nothing else is.

Latent masking, meanwhile, does not zero anything. It converts the denoise mask
into a PER-ROW TIMESTEP:

    comfy/ldm/minimax/model.py
        m = mask_row_values(denoise_mask[0, 0].to(torch.float32), latent_t, lat_h, lat_w)
        rows_t = (1.0 - m * sigma_v.to(m.device)).clamp(max=t_pin_v)

so a masked-out row is told it is already near-clean and should hold still.

Put those together and two forces act on the same rows in opposite directions:
the mask says "this row is finished", the ControlNet says "this row, move
toward my hint". Nothing reconciles them, and the result is the contradiction a
user sees as smeared or fighting detail inside the region they asked to
preserve.

The asymmetry is sharper than it first looks. The control INPUT already knows
about the mask - nodes_minimax_h3.py concatenates a visibility channel and a
masked latent into the hint before encoding. It is only the residual
APPLICATION that is mask-blind.

THE FIX. Scale the residual per row by the same mask the sampler used, so the
control steers only what is actually being generated. That makes the flow
uni-directional: mask decides where, control decides what.

This module is the arithmetic, deliberately free of any ComfyUI import so it
can be tested on CPU with no model, no weights and no H3 build. The node layer
in mmx_nodes/mask_aware_control.py is the part that touches ComfyUI.
"""

from __future__ import annotations

import torch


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


__all__ = [
    "row_values_from_mask",
    "soften_rows",
    "control_gate",
    "describe_gate",
    "parse_lip_motion_curve",
    "apply_lip_boost",
]


def row_values_from_mask(
    mask: torch.Tensor,
    latent_t: int,
    lat_h: int,
    lat_w: int,
) -> torch.Tensor:
    """[T,H,W] denoise mask (1 = generate) -> one float per 2x2 patch row.

    This mirrors `mask_row_values` in comfy/ldm/minimax/model.py, which is what
    the sampler itself uses to build the per-row timesteps. The two MUST agree:
    a gate computed on a different row order would mute the control in the wrong
    places, which is a worse bug than the one being fixed because it looks like
    the control is simply weak.

    The one deliberate difference: comfy's returns None when every row fully
    generates. Returning the all-ones vector instead keeps the caller branchless.
    """
    if mask.ndim != 3:
        raise ValueError(
            f"denoise mask must be [T,H,W]; got shape {tuple(mask.shape)}"
        )
    m = mask.to(torch.float32)
    if m.shape[0] != latent_t:
        raise ValueError(
            f"the mask has {m.shape[0]} latent frames but the latent has {latent_t}: they describe "
            "different videos (check the frame count the mask was made for)."
        )
    pad_w = lat_w - m.shape[-1]
    pad_h = lat_h - m.shape[-2]
    if pad_w < 0 or pad_h < 0:
        raise ValueError(
            f"denoise mask is {tuple(m.shape[-2:])} but the latent is "
            f"{(lat_h, lat_w)}; a mask larger than the latent cannot be placed"
        )
    if pad_w or pad_h:
        m = torch.nn.functional.pad(m, (0, pad_w, 0, pad_h), mode="replicate")
    # Ensure even latent spatial dims for 2x2 token patching on 16px-aligned non-32px canvases.
    even_h = ((lat_h + 1) // 2) * 2
    even_w = ((lat_w + 1) // 2) * 2
    if even_h != lat_h or even_w != lat_w:
        m = torch.nn.functional.pad(m, (0, even_w - lat_w, 0, even_h - lat_h), mode="replicate")
    # amax over each 2x2 patch: a patch that contains ANY generated pixel counts
    # as generated, matching the sampler. min() here would freeze patches that
    # straddle the mask edge and leave a hard seam.
    m = m.reshape(latent_t, even_h // 2, 2, even_w // 2, 2).amax(dim=(2, 4))
    return m.reshape(-1)


def soften_rows(
    rows: torch.Tensor,
    latent_t: int,
    lat_h: int,
    lat_w: int,
    softness: float,
) -> torch.Tensor:
    """Blur the gate spatially so the control does not stop at a hard edge.

    A binary gate puts a 1-patch cliff between "fully controlled" and "not
    controlled at all", and that cliff is visible in the output as a seam. The
    blur is 2-D per frame: blurring across time would let one frame's mask leak
    into the next and smear a moving boundary.
    """
    if softness <= 0:
        return rows
    gh, gw = (lat_h + 1) // 2, (lat_w + 1) // 2
    # one frame per batch entry: the blur is 2-D within a frame, never across
    grid = rows.reshape(latent_t, 1, gh, gw)

    radius = max(1, int(round(softness)))
    size = radius * 2 + 1
    # A box pass per axis: cost is linear in the radius, and a gate does not
    # need a gaussian's exactness.
    for dim in (2, 3):
        length = grid.shape[dim]
        pad = min(radius, max(0, length - 1))
        if pad == 0:
            continue
        weight_shape = (1, 1, size, 1) if dim == 2 else (1, 1, 1, size)
        weight = torch.full(weight_shape, 1.0 / size,
                            device=grid.device, dtype=grid.dtype)
        pad_spec = (0, 0, pad, pad) if dim == 2 else (pad, pad, 0, 0)
        padded = torch.nn.functional.pad(grid, pad_spec, mode="replicate")
        if pad < radius:
            extra = radius - pad
            extra_spec = (0, 0, extra, extra) if dim == 2 else (extra, extra, 0, 0)
            padded = torch.nn.functional.pad(padded, extra_spec, mode="replicate")
        grid = torch.nn.functional.conv2d(padded, weight)
    return grid.reshape(-1)


def control_gate(
    denoise_mask: torch.Tensor | None,
    img_update: torch.Tensor,
    latent_t: int,
    lat_h: int,
    lat_w: int,
    *,
    preserved_strength: float = 0.0,
    boundary_softness: float = 0.0,
) -> torch.Tensor:
    """Per-row multiplier for the control residual, over the layout's image rows.

    `img_update` is `layout.img_update`: True for the rows being generated,
    False for the conditioning rows (keyframes, reference images) that sit in
    the same image span. Those conditioning rows are not being denoised at all,
    so a control residual on them is pure contradiction - they get 0 regardless
    of the mask, which is also what `init_stream` does with the control INPUT.

    `preserved_strength` is the deliberate escape hatch: 0 means the control
    never touches a preserved row, 1 restores ComfyUI's current behaviour of
    ignoring the mask entirely. Anything between is a partial hold, for the case
    where a user wants the control to inform a preserved region without
    overriding it.
    """
    n = int(img_update.shape[0])
    gate = torch.zeros(n, dtype=torch.float32, device=img_update.device)
    update = img_update.to(torch.bool)
    generated = int(update.sum())

    if denoise_mask is None:
        # No latent mask: every generated row is fully controlled, which is the
        # core behaviour and the right answer when there is nothing to conflict.
        gate[update] = 1.0
        return gate

    rows = row_values_from_mask(denoise_mask, latent_t, lat_h, lat_w).to(gate.device)
    if rows.shape[0] != generated:
        raise ValueError(
            f"the denoise mask produced {rows.shape[0]} latent rows but the "
            f"layout has {generated} generated image rows. The mask and the "
            "latent describe different videos - check that the mask's frame "
            "count and resolution match the latent being sampled."
        )
    rows = soften_rows(rows, latent_t, lat_h, lat_w, boundary_softness)
    keep = float(min(max(preserved_strength, 0.0), 1.0))
    # rows == 1 -> fully generated -> full control
    # rows == 0 -> fully preserved -> `keep`, which defaults to nothing
    gate[update] = keep + (1.0 - keep) * rows.clamp(0.0, 1.0)
    return gate


def describe_gate(gate: torch.Tensor, img_update: torch.Tensor) -> str:
    """One plain sentence about what the gate will do, for the node's report."""
    update = img_update.to(torch.bool)
    total = int(update.sum())
    if total == 0:
        return "no generated image rows: the control has nothing to steer."
    active = gate[update]
    full = int((active >= 0.999).sum())
    none = int((active <= 0.001).sum())
    partial = total - full - none
    if none == 0 and partial == 0:
        return (f"all {total} generated rows are fully controlled "
                "(no latent mask, or the mask generates everywhere).")
    return (
        f"{full} of {total} rows fully controlled, {none} held back by the "
        f"latent mask, {partial} on the soft boundary. Those held rows are the "
        "ones the mask asked to preserve; without this the control would be "
        "pushing them while the sampler holds them still."
    )


# ── A16 Part III: where a control applies, and how its strength runs over the steps ────────────────────────────────

SCHEDULES = ("constant", "fade out", "fade in", "smooth fade out")


def schedule_scale(
    mode: str,
    sigma: float,
    sigma_start: float,
    sigma_end: float,
    shift: float | None = None,
) -> float:
    """Multiplier on the control strength at this step, inside the active sigma window.

    `fade out` = full strength at the first (noisiest) step of the window, nothing at its last: the control sets the
    layout early and lets go of the detail. `fade in` is the reverse. `smooth fade out` eases both ends (cosine).
    Outside the window the patch is not active at all (core's own window), so this is only read inside it.

    When `shift` > 1.0 (e.g. MiniMax H3's trained shift=12.0), sigmas are inverted via `sigma_to_t(sigma, shift)`
    before interpolating so `fade out` fades evenly across sampling STEPS instead of staying ~95% until step 25/30.
    """
    if mode == "constant":
        return 1.0
    s_cur, s_hi, s_lo = float(sigma), float(sigma_start), float(sigma_end)
    if shift is not None and float(shift) > 1.0:
        from .sigma_schedule import sigma_to_t
        sh = float(shift)
        s_cur = sigma_to_t(s_cur, sh)
        s_hi = sigma_to_t(s_hi, sh)
        s_lo = sigma_to_t(s_lo, sh)
    span = s_hi - s_lo
    t = 1.0 if span <= 1e-9 else min(1.0, max(0.0, (s_cur - s_lo) / span))
    if mode == "fade out":
        return t
    if mode == "fade in":
        return 1.0 - t
    if mode == "smooth fade out":
        import math
        return 0.5 - 0.5 * math.cos(math.pi * t)
    raise ValueError(f"Unknown schedule {mode!r}; use one of {SCHEDULES}.")


def apply_region(gate: torch.Tensor, img_update: torch.Tensor, region_rows: torch.Tensor | None) -> torch.Tensor:
    """Multiply the per-row gate by a control-applicability map (1 = this control may steer the row)."""
    if region_rows is None:
        return gate
    update = img_update.to(torch.bool)
    if int(update.sum()) != int(region_rows.shape[0]):
        raise ValueError(
            f"control_region gave {region_rows.shape[0]} latent rows but the layout has {int(update.sum())} "
            "generated rows - the region and the latent describe different videos.")
    out = gate.clone()
    out[update] = out[update] * region_rows.to(out.device, out.dtype).clamp(0.0, 1.0)
    return out


def parse_lip_motion_curve(lip_motion_json: str | None, latent_t: int) -> torch.Tensor | None:
    """Parse video-only `lip_motion_json` -> [latent_t] per-latent-frame modulation in [0.65, 1.0].

    Uses max-pooling over each latent token's pixel-frame span so rapid speech plosives and brief
    lip openings stay at full strength instead of getting blurred out by H3's 3.4x temporal VAE.
    Returns None when empty or unparseable (no-op).
    """
    if not lip_motion_json or not str(lip_motion_json).strip() or int(latent_t) <= 0:
        return None
    import json
    try:
        data = json.loads(str(lip_motion_json))
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(data, dict):
        return None
    ap = data.get("aperture") or []
    vel = data.get("velocity") or []
    n = max(len(ap), len(vel))
    if n <= 0:
        return None
    drive = []
    for i in range(n):
        a = float(ap[i]) if i < len(ap) else 0.0
        v = float(vel[i]) if i < len(vel) else 0.0
        # High whenever mouth is actively opening/closing OR open; floor 0.65 keeps closed-lip seal firm
        drive.append(max(0.0, min(1.0, max(a, v))))
    t_arr = torch.tensor(drive, dtype=torch.float32)
    lt = int(latent_t)
    if lt == 1:
        pooled = t_arr.max().unsqueeze(0)
    else:
        pooled = torch.zeros(lt, dtype=torch.float32)
        from .h3_grid import h3_pixel_frame_groups
        h3_groups = h3_pixel_frame_groups(n)
        if len(h3_groups) == lt:
            groups = h3_groups
        else:
            groups = [
                (min(int(round(k * n / lt)), n - 1), max(min(int(round(k * n / lt)), n - 1) + 1, min(int(round((k + 1) * n / lt)), n)))
                for k in range(lt)
            ]
        for k, (i0, i1) in enumerate(groups[:lt]):
            s0 = max(0, min(int(i0), n - 1))
            s1 = max(s0 + 1, min(int(i1), n))
            pooled[k] = t_arr[s0:s1].max()
    return 0.65 + 0.35 * pooled


def apply_lip_boost(
    gate: torch.Tensor,
    img_update: torch.Tensor,
    lip_rows: torch.Tensor | None,
    *,
    lip_boost_strength: float = 1.0,
    frame_weights: torch.Tensor | None = None,
    latent_t: int = 1,
) -> torch.Tensor:
    """Multiply ControlNet residual gate strictly inside `lip_rows` (multi-zone strength).

    Example: base strength=0.35 on skull/cheeks + lip_boost_strength=3.0 -> 1.05 on lips, 0.35 elsewhere.
    When lip_rows is None or lip_boost_strength == 1.0 (default), returns `gate` unchanged (byte-identical).
    """
    boost = float(lip_boost_strength)
    # 1.0 = off (byte-identical) even when lip_motion_json is wired: the curve only modulates a real boost.
    if lip_rows is None or abs(boost - 1.0) < 1e-6:
        return gate
    update = img_update.to(torch.bool)
    n_gen = int(update.sum())
    if n_gen != int(lip_rows.shape[0]):
        raise ValueError(
            f"lip_boost_mask gave {lip_rows.shape[0]} latent rows but the layout has {n_gen} "
            "generated rows - check that lip_boost_mask matches the target video length and canvas.")
    lip = lip_rows.to(gate.device, gate.dtype).clamp(0.0, 1.0)
    if frame_weights is not None and int(latent_t) > 0 and n_gen % int(latent_t) == 0:
        ppf = n_gen // int(latent_t)
        fw = frame_weights.to(gate.device, gate.dtype)
        if fw.shape[0] != int(latent_t):
            fw = torch.nn.functional.interpolate(
                fw[None, None], size=int(latent_t), mode="linear", align_corners=False
            )[0, 0]
        eff_boost = (1.0 + (boost - 1.0) * fw).repeat_interleave(ppf)
    else:
        eff_boost = boost
    mult = 1.0 + (eff_boost - 1.0) * lip
    out = gate.clone()
    out[update] = out[update] * mult
    return out


def crop_by_boxes(frames: torch.Tensor, boxes: list[dict], out_w: int, out_h: int, mode: str = "bilinear"):
    """[N, C, H, W] plate frames -> each cropped to its Subject Crop box and STRETCHED to (out_w, out_h).

    The same transform Subject Crop applies to the source (crop, then resize to the grid size), so a control or
    source video of the plate lands exactly on the cropped target - instead of core's cover-crop of the whole plate.
    """
    import comfy.utils
    outs = []
    n = frames.shape[0]
    for i in range(n):
        _c2c_interrupt_check()  # L9.525 Stop button
        b = boxes[min(i, len(boxes) - 1)]
        H, W = int(frames.shape[-2]), int(frames.shape[-1])
        x0 = max(0, min(int(round(b["x"])), W - 1))
        y0 = max(0, min(int(round(b["y"])), H - 1))
        x1 = max(x0 + 1, min(int(round(b["x"] + b["width"])), W))
        y1 = max(y0 + 1, min(int(round(b["y"] + b["height"])), H))
        piece = frames[i:i + 1, :, y0:y1, x0:x1]
        if piece.dtype != torch.float32:
            piece = piece.float()
        outs.append(comfy.utils.common_upscale(piece, out_w, out_h, mode, "disabled"))
    return torch.cat(outs, dim=0)


def boxes_from_bboxes(bboxes) -> list[dict] | None:
    """Subject Crop's BOUNDING_BOX (a box, or one list of boxes per frame) -> one box per frame."""
    if bboxes is None:
        return None
    if isinstance(bboxes, dict):
        return [bboxes]
    if isinstance(bboxes, list) and bboxes:
        return [f[0] if isinstance(f, list) and f else f for f in bboxes]
    raise ValueError("crop_bboxes must be a box or a per-frame list of boxes (Subject Crop's bboxes output).")
