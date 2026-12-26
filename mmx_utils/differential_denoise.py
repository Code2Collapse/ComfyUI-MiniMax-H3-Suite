"""Soft-edged per-step denoise masks for differential diffusion.

Original implementation, GPL-3.0, written from the behavioural specification in
docs/cleanroom_maskvid.md (§A1). See that document for the clean-room caveats:
the source studied is GPL-3.0 and so is this pack, so a direct port would have
been permitted; this is written independently so the behaviour could later move
to an Apache-2.0 pack, which a port never could.

WHY A RAMP INSTEAD OF A THRESHOLD
---------------------------------
Differential diffusion turns one greyscale mask into a per-step mask that admits
progressively more of the frame as sampling proceeds. Doing that with a hard
threshold makes EVERY intermediate mask binary, so a carefully feathered input
still produces a razor edge at every step. On video that edge lands on a slightly
different pixel each frame and crawls.

A linear ramp of width `w` in mask VALUE space produces a band of width
`w / |grad m|` in PIXEL space. So the softness of the per-step mask automatically
follows the blur already in the input: feathered stays feathered, sharp stays
sharp. It is per-pixel with no spatial blur, which is what keeps it temporally
stable frame to frame.
"""

from __future__ import annotations

import torch


def schedule_threshold(
    sigma_now: torch.Tensor | float,
    sigma_first: torch.Tensor | float,
    sigma_last: torch.Tensor | float,
    to_timestep,
    sigma_floor: torch.Tensor | float | None = None,
):
    """Normalised sampling progress in TIMESTEP space: 1.0 at the first step, 0.0 at the last.

    Timestep space rather than sigma space because sigma is wildly non-linear -
    a threshold swept linearly in sigma would spend most of the schedule at one
    end. `to_timestep` is the model's own mapping, so this tracks whatever
    schedule the sampler is actually using.

    `sigma_floor` is the model's minimum sigma. The END of the sweep is the
    HIGHER of the floor and the last scheduled sigma, so a partial-denoise run
    (which stops early) still spans a full 1 -> 0 range instead of compressing
    into a fraction of it.
    """
    end = sigma_last
    if sigma_floor is not None and float(sigma_last) < float(sigma_floor):
        end = sigma_floor

    t_now = float(to_timestep(sigma_now))
    t_start = float(to_timestep(sigma_first))
    t_end = float(to_timestep(end))

    span = t_start - t_end
    if abs(span) < 1e-12:
        # Degenerate single-step schedule: treat it as "fully progressed" rather
        # than dividing by ~0 and producing inf.
        return 0.0
    return (t_now - t_end) / span


def soft_step_mask(
    mask: torch.Tensor,
    threshold: float,
    softness: float,
    strength: float = 1.0,
) -> torch.Tensor:
    """Per-step denoise mask: a ramp of width `softness` centred on `threshold`.

    Pure function - no model, no sampler state - so the maths is testable
    directly rather than only through a live sampling run.

    Args:
        mask: the user's greyscale denoise mask, any shape, values in [0, 1].
        threshold: sampling progress, 1.0 at the first step down to 0.0.
        softness: ramp width in MASK-VALUE units. 0 = hard threshold (the stock
            behaviour); 1 = no schedule at all, blend by the raw mask.
        strength: blend the scheduled mask back toward the raw one.
    """
    if not torch.is_tensor(mask):
        raise TypeError(f"mask must be a tensor, got {type(mask).__name__}")
    softness = float(min(max(softness, 0.0), 1.0))
    strength = float(min(max(strength, 0.0), 1.0))

    if softness <= 0.0:
        scheduled = (mask >= threshold).to(mask.dtype)
    else:
        # Explicit band edges. The centre must traverse [s/2, 1 - s/2] rather
        # than [0, 1]: otherwise a mask value of exactly 1 would not be fully
        # open on the FIRST step, and a value of 0 would leak in before the
        # last. Those two endpoints are the whole contract with stock DD.
        lo = threshold * (1.0 - softness)
        hi = lo + softness
        scheduled = ((mask - lo) / (hi - lo)).clamp(0.0, 1.0).to(mask.dtype)

    if strength >= 1.0:
        return scheduled
    return (strength * scheduled + (1.0 - strength) * mask).to(mask.dtype)


def _align_motion_lock_mask(ml: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """Align a pixel-space or latent-space motion_lock_mask to `base` with exact H3 (1,4,4,4,4) temporal grouping.

    Avoids trilinear temporal blur/shift when reducing pixel-frame masks (e.g. 56 -> 16 or 158 -> 46 latent tokens):
    each H3 latent token gets the exact max over its own pixel-frame span [a:b) from `h3_pixel_frame_groups`,
    followed by 2D spatial bilinear resize to (lh, lw).
    """
    ml = ml.detach().to(device=base.device, dtype=torch.float32)
    if base.ndim == 5:
        _, _, t_dst, h_dst, w_dst = base.shape
        if ml.ndim == 2:
            ml = ml[None, None, None]
        elif ml.ndim == 3:
            ml = ml[None, None]
        elif ml.ndim == 4:
            # Handle [T, 1, H, W] pixel-frame mask batch (most common from ComfyUI LoadVideo/Mask nodes)
            if ml.shape[1] == 1:
                ml = ml.permute(1, 0, 2, 3).unsqueeze(0)
            elif ml.shape[0] == 1 and (ml.shape[1] == t_dst or ml.shape[1] > 4):
                ml = ml.unsqueeze(1)
            elif ml.shape[0] == int(base.shape[0]) and ml.shape[1] == t_dst:
                ml = ml.unsqueeze(1)
            else:
                ml = ml[:, :1].permute(1, 0, 2, 3).unsqueeze(0)
        elif ml.ndim == 5:
            b_keep = int(base.shape[0]) if ml.shape[0] == int(base.shape[0]) else 1
            ml = ml[:b_keep, :1]
        t_src = int(ml.shape[2])
        if t_src != t_dst:
            if t_src == 1:
                ml = ml.expand(-1, -1, t_dst, -1, -1)
            else:
                from .h3_grid import h3_pixel_frame_groups
                groups = h3_pixel_frame_groups(t_src)
                if len(groups) == t_dst:
                    ml = torch.stack([ml[:, :, a:b].amax(dim=2) for a, b in groups], dim=2)
                else:
                    ml = torch.nn.functional.interpolate(
                        ml, size=(t_dst, int(ml.shape[3]), int(ml.shape[4])),
                        mode="trilinear", align_corners=False,
                    )
        if int(ml.shape[3]) != h_dst or int(ml.shape[4]) != w_dst:
            b0, c0, t0, hs, ws = ml.shape
            ml = torch.nn.functional.interpolate(
                ml.reshape(b0 * c0 * t0, 1, hs, ws),
                size=(h_dst, w_dst), mode="bilinear", align_corners=False,
            ).reshape(b0, c0, t0, h_dst, w_dst)
    elif base.ndim == 4:
        if ml.ndim == 2:
            ml = ml[None, None]
        elif ml.ndim == 3:
            ml = ml.unsqueeze(1)
        elif ml.ndim == 5:
            ml = ml[:, :1].amax(dim=2)
        if tuple(ml.shape[2:]) != tuple(base.shape[2:]):
            ml = torch.nn.functional.interpolate(ml, size=tuple(base.shape[2:]), mode="bilinear", align_corners=False)
        # L9.650: reconcile the batch/frame count too (a mismatched T raised inside the denoise-mask fn).
        if ml.shape[1] != 1 and ml.shape[1] != base.shape[1]:
            ml = ml[:, :1]
        if ml.shape[0] != 1 and ml.shape[0] != base.shape[0]:
            n, c, h, w = ml.shape
            ml = torch.nn.functional.interpolate(
                ml.permute(1, 2, 3, 0).reshape(1, c * h * w, n), size=int(base.shape[0]), mode="linear",
                align_corners=False,
            ).reshape(c, h, w, -1).permute(3, 0, 1, 2)
    elif base.ndim == 3:
        if ml.ndim == 2:
            ml = ml[None]
        elif ml.ndim == 4:
            ml = ml[:, 0] if ml.shape[1] == 1 else (ml[0] if ml.shape[0] == 1 else ml[:, 0])
        elif ml.ndim == 5:
            ml = ml[0, 0]
        if tuple(ml.shape) != tuple(base.shape):
            t_src, t_dst = int(ml.shape[0]), int(base.shape[0])
            if t_src != t_dst:
                from .h3_grid import h3_pixel_frame_groups
                groups = h3_pixel_frame_groups(t_src)
                if len(groups) == t_dst:
                    ml = torch.stack([ml[a:b].amax(dim=0) for a, b in groups], dim=0)
            if tuple(ml.shape) != tuple(base.shape):
                ml = torch.nn.functional.interpolate(
                    ml[None, None], size=tuple(base.shape), mode="trilinear", align_corners=False
                )[0, 0]
    return ml.clamp(0.0, 1.0)


def dual_clock_step_mask(
    mask: torch.Tensor,
    threshold: float,
    softness: float,
    strength: float = 1.0,
    *,
    motion_lock_mask: torch.Tensor | None = None,
    motion_lock_bias: float = 0.0,
    t_linear: float | None = None,
    latent_shapes: list[torch.Size] | tuple[torch.Size, ...] | None = None,
    snap_2x2_tokens: bool = False,
) -> torch.Tensor:
    """Time-to-Move (TTM, arXiv 2025) Dual-Clock regional per-step denoise mask.

    When ``motion_lock_mask`` is None or ``motion_lock_bias <= 0``, returns
    ``soft_step_mask`` unchanged (byte-identical).

    When ``mask`` is a packed joint AV tensor (e.g. MiniMax H3 ``[B, 1, N_video + N_audio]``
    from ``comfy.utils.pack_latents``) and ``latent_shapes`` is provided, unpacks the
    video and audio masks, applies the Dual-Clock TTM lock STRICTLY to the 5D video
    mask (broadcast cleanly across all 24 VAE channels on exact H3 ``(1,4,4,4,4)``
    temporal frame groups, snapped onto MiniMax H3's 2x2 DiT token grid so
    ``MiniMaxH3.scale_latent_inpaint`` does not discard locked lip latents via amax
    pooling!), applies standard ``soft_step_mask`` to the audio mask, and repacks
    back to ``[B, 1, N_video + N_audio]``.
    """
    bias = float(min(max(motion_lock_bias, 0.0), 0.98))
    if motion_lock_mask is None or bias <= 1e-6:
        return soft_step_mask(mask, threshold, softness, strength)

    # Packed multi-modal AV latent (ComfyUI pack_latents -> [B, 1, sum(numel)]):
    # MUST unpack before spatial/temporal masking so VAE channels are never scrambled!
    if latent_shapes is not None and len(latent_shapes) > 1 and mask.ndim == 3 and mask.shape[1] == 1:
        total_expected = sum(int(torch.Size(s).numel()) // max(1, int(s[0])) for s in latent_shapes)
        if int(mask.shape[2]) == total_expected:
            import comfy.utils as _cu  # noqa: WPS433
            parts = _cu.unpack_latents(mask, latent_shapes)
            out_parts = []
            for idx, part in enumerate(parts):
                if idx == 0 and part.ndim == 5:
                    out_parts.append(
                        dual_clock_step_mask(
                            part, threshold, softness, strength,
                            motion_lock_mask=motion_lock_mask,
                            motion_lock_bias=bias,
                            t_linear=t_linear,
                            latent_shapes=None,
                            snap_2x2_tokens=True,
                        )
                    )
                else:
                    out_parts.append(soft_step_mask(part, threshold, softness, strength))
            repacked, _ = _cu.pack_latents(out_parts)
            return repacked.to(dtype=mask.dtype, device=mask.device)

    base = soft_step_mask(mask, threshold, softness, strength)
    ml = _align_motion_lock_mask(motion_lock_mask, base)

    # MiniMax H3 pools denoise_mask onto 2x2 latent patches (32x32 px DiT tokens) using amax
    # and computes x_blend_weight = (token_grid_mask - denoise_mask) / (1 - denoise_mask).
    # Unsnapped sub-patch lip masks leave neighbor cells at 1.0, forcing x_blend_weight = 1.0
    # and discarding the locked proxy latent! Snap ml uniformly over each 2x2 patch so every
    # lip token stays 100% locked (token_grid_mask == 0, x_blend_weight == 0) while open_frac == 0,
    # then opens smoothly in unison across all 4 sub-cells.
    if snap_2x2_tokens and base.ndim == 5:
        b_m, c_m, t_m, h_m, w_m = ml.shape
        ph, pw = (-h_m) % 2, (-w_m) % 2
        ml_4d = ml.reshape(b_m * c_m * t_m, 1, h_m, w_m)
        if ph or pw:
            ml_4d = torch.nn.functional.pad(ml_4d, (0, pw, 0, ph), mode="replicate")
        tok = torch.nn.functional.max_pool2d(ml_4d, kernel_size=2, stride=2)
        tok = ((tok - 0.15) / 0.20).clamp(0.0, 1.0)
        snapped = tok.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)[..., :h_m, :w_m]
        ml = snapped.reshape(b_m, c_m, t_m, h_m, w_m)

    # Smooth TTM gate over the early layout phase: 0 while t_now > (1 - bias), ramps to 1 as t_now falls
    cutoff = 1.0 - bias
    ramp_w = max(0.08, float(softness) * 0.5)
    t_now = float(threshold if t_linear is None else t_linear)
    # 0.0 at high noise (t_now >= cutoff + ramp_w/2) -> 1.0 once past cutoff - ramp_w/2
    open_frac = float(min(1.0, max(0.0, (cutoff + ramp_w * 0.5 - t_now) / max(ramp_w, 1e-6))))
    # Smoothstep for zero temporal flicker
    open_frac = open_frac * open_frac * (3.0 - 2.0 * open_frac)

    # Inside motion_lock_mask: attenuate denoise mask during early layout steps so proxy/plate motion holds
    # Outside motion_lock_mask: completely untouched (1.0 multiplier)
    clock_mult = 1.0 - ml * (1.0 - open_frac)
    return (base.float() * clock_mult).clamp(0.0, 1.0).to(dtype=base.dtype)


def band_width_in_pixels(softness: float, gradient_magnitude: float) -> float:
    """The spatial width the ramp produces for a given mask gradient.

    Exposed because it is the property that justifies the design, and having it
    as a function means the relationship can be asserted in a test rather than
    only claimed in a docstring.
    """
    if gradient_magnitude <= 0:
        return float("inf")     # a flat mask region has no edge to place
    return float(softness) / float(gradient_magnitude)
