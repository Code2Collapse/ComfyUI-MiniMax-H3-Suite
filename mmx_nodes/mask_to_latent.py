# PORTED FROM: MaskVidExperiments (third_party/MaskVidExperiments/nodes_mask_to_latent.py) by drozbay
# Licence: GPL-3.0 — direct copy authorised by owner; attribution retained.
"""Pixel-space mask batch to latent-resolution mask for Set Latent Noise Mask."""

from __future__ import annotations

import logging
import math

import torch
import torch.nn.functional as F

try:
    from comfy import model_management
except Exception:  # noqa: BLE001
    model_management = None  # type: ignore[assignment]
from comfy_api.latest import io

CATEGORY = "MiniMax H3/Mask"

_TEMPORAL_REDUCE = {
    "max": lambda g: g.amax(0),
    "min": lambda g: g.amin(0),
    "mean": lambda g: g.mean(0),
    "first": lambda g: g[0],
    "last": lambda g: g[-1],
}


def _grow_spatial(mask, steps):
    x = mask[:, None]
    for _ in range(abs(steps)):
        if steps > 0:
            x = torch.maximum(F.max_pool2d(x, (3, 1), 1, (1, 0)),
                              F.max_pool2d(x, (1, 3), 1, (0, 1)))
        else:
            x = -torch.maximum(F.max_pool2d(-x, (3, 1), 1, (1, 0)),
                               F.max_pool2d(-x, (1, 3), 1, (0, 1)))
    return x[:, 0]


def _grow_temporal(mask, steps):
    t, h, w = mask.shape
    x = mask.reshape(t, h * w).transpose(0, 1)[None]
    for _ in range(abs(steps)):
        if steps > 0:
            x = F.max_pool1d(x, 3, 1, 1)
        else:
            x = -F.max_pool1d(-x, 3, 1, 1)
    return x[0].transpose(0, 1).reshape(t, h, w)


def _grow_tokens(x, token, tokens):
    """Dilate a reduced mask by whole tokens. Cannot move the mask.

    Growth in PIXEL space is re-quantised onto the token grid afterwards, so
    changing it re-snaps the centre: measured 0.5-1.0 latent cells of drift,
    and not monotonic in the grow amount. Dilating the already-reduced grid
    adds an identical ring on every side and there is no second quantisation,
    so the centre is fixed - measured 0.000 drift at +1, +2 and +3 tokens.
    """
    if tokens <= 0:
        return x
    tok = max(1, int(token))
    if tok == 1:
        r = int(tokens)
        return F.max_pool2d(x[:, None], 2 * r + 1, stride=1, padding=r)[:, 0]

    # Dilate ON THE TOKEN GRID, then expand back. Dilating the latent grid
    # directly by a radius that is not a whole number of tokens leaves cells
    # inside a 2x2 patch disagreeing, and H3 takes an amax over that patch
    # (model_base._pool_masks_to_token_grid) - so the mask would be silently
    # widened again at sample time and the preview would lie.
    t, h, w = x.shape
    pad_h, pad_w = (-h) % tok, (-w) % tok
    g = x[:, None]
    if pad_h or pad_w:
        g = F.pad(g, (0, pad_w, 0, pad_h), mode="replicate")
    g = F.max_pool2d(g, tok, stride=tok)                       # -> token grid
    r = int(tokens)
    g = F.max_pool2d(g, 2 * r + 1, stride=1, padding=r)        # grow, symmetric
    g = g.repeat_interleave(tok, dim=-2).repeat_interleave(tok, dim=-1)
    return g[:, 0, :h, :w]


def _token_snap(x, token, method):
    t, h, w = x.shape
    x = F.pad(x[:, None], (0, -w % token, 0, -h % token), mode="replicate")
    if method == "max":
        x = F.max_pool2d(x, token)
    elif method == "min":
        x = -F.max_pool2d(-x, token)
    elif method == "mean":
        x = F.avg_pool2d(x, token)
    else:
        x = F.interpolate(x, (x.shape[-2] // token, x.shape[-1] // token), mode="nearest-exact")
    x = x.repeat_interleave(token, dim=-2).repeat_interleave(token, dim=-1)
    return x[:, 0, :h, :w]


def _manual_frame_formula(head_frames, head_latents, chunk_frames, chunk_latents):
    def formula(t):
        if head_frames > 0 and t <= head_frames:
            return max(1, math.ceil(t * head_latents / head_frames))
        return head_latents + (t - head_frames) // chunk_frames * chunk_latents
    return formula


def _manual_frame_inverse(head_frames, head_latents, chunk_frames, chunk_latents):
    def inverse(latents):
        if head_latents > 0 and latents <= head_latents:
            return max(1, math.ceil(latents * head_frames / head_latents))
        return head_frames + math.ceil((latents - head_latents) / chunk_latents) * chunk_frames
    return inverse


def _pattern_parse(text):
    try:
        pattern = [int(p) for p in text.replace(" ", "").split(",") if p]
    except ValueError:
        pattern = []
    if not pattern or any(p < 1 for p in pattern):
        raise ValueError("frames_per_latent must be comma-separated positive frame counts, e.g. 1,4,4,4,4")
    return pattern


def _pattern_starts(pattern):
    starts = [0]
    for p in pattern:
        starts.append(starts[-1] + p)
    return starts


def _pattern_groups(pattern, t, drop=0):
    starts = _pattern_starts(pattern)
    chunk, n = starts[-1], len(pattern)
    total = n * math.ceil(t / chunk)
    if drop > 0:
        kept = max(1, total - drop)
    else:
        kept = sum(1 for k in range(total)
                   if (k // n) * chunk + starts[k % n] < t)
    groups = []
    for k in range(kept):
        s = (k // n) * chunk + starts[k % n]
        groups.append((min(s, t - 1), min(s + pattern[k % n], t)))
    if drop > 0:
        groups[-1] = (groups[-1][0], t)
    return groups


def _pattern_inverse(pattern, drop=0):
    starts = _pattern_starts(pattern)
    chunk, n = starts[-1], len(pattern)

    def inverse(latents):
        if drop > 0:
            chunks = math.ceil((latents + drop) / n)
            phase = latents - (chunks - 1) * n
            if 1 <= phase <= n:
                return (chunks - 1) * chunk + starts[phase]
        return (latents // n) * chunk + starts[latents % n]
    return inverse


def _pattern_geometry(spatial, pattern, drop=0):
    if max(pattern) == 1 and drop == 0:
        return spatial, None, None
    return (spatial,
            lambda t: _pattern_groups(pattern, t, drop),
            _pattern_inverse(pattern, drop))


def _resolve_geometry(compression, vae):
    token = 1
    if compression["compression"] == "auto":
        if vae is None:
            raise ValueError("auto compression requires a VAE to be connected")
        spatial = vae.spacial_compression_encode()
        inner = getattr(vae, "first_stage_model", None)
        ratio_t = getattr(inner, "vae_ratio_t", None)
        chunk_latents = getattr(inner, "tokens_chunk_size", None)
        if ratio_t is not None and chunk_latents is not None and ratio_t > 1:
            pre_pad = getattr(inner, "frame_pre_padding", 0)
            drop = getattr(inner, "token_drop", 0) or 0
            pattern = [ratio_t - pre_pad] + [ratio_t] * (chunk_latents - 1)
            return _pattern_geometry(spatial, pattern, drop) + (2,)
        formula = inverse = None
        down = getattr(vae, "downscale_ratio", None)
        if isinstance(down, (tuple, list)) and down and callable(down[0]):
            formula = down[0]
            up = getattr(vae, "upscale_ratio", None)
            if isinstance(up, (tuple, list)) and up and callable(up[0]):
                inverse = up[0]
        else:
            temporal = vae.temporal_compression_decode()
            if temporal is None or temporal <= 1:
                return spatial, None, None, token
            grid = (1, 1, temporal, 1)
            formula = _manual_frame_formula(*grid)
            inverse = _manual_frame_inverse(*grid)
    else:
        spatial = compression["spatial"]
        token = compression.get("token_spatial", 1)
        text = compression.get("frames_per_latent", "")
        if text.strip():
            return _pattern_geometry(spatial, _pattern_parse(text)) + (token,)
        grid = (compression["head_frames"], compression["head_latents"],
                compression["chunk_frames"], compression["chunk_latents"])
        formula = _manual_frame_formula(*grid)
        inverse = _manual_frame_inverse(*grid)
    return spatial, (lambda t: _temporal_groups(formula, t)), inverse, token


def _temporal_groups(formula, t):
    groups = []
    prev_t = 0
    prev_l = 0
    for tp in range(1, t + 1):
        latents = formula(tp)
        if latents <= prev_l:
            continue
        d = latents - prev_l
        span = tp - prev_t
        for j in range(d):
            s = prev_t + round(j * span / d)
            e = prev_t + round((j + 1) * span / d)
            if e > s:
                groups.append((s, e))
        prev_t = tp
        prev_l = latents
    if not groups:
        return [(0, t)]
    if prev_t < t:
        groups[-1] = (groups[-1][0], t)
    return groups


class MiniMaxH3_MaskToLatentSpace(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3_MaskToLatentSpace",
            display_name="H3 Mask To Latent Space",
            category=CATEGORY,
            description="Reduces a pixel-space mask batch to latent resolution using the VAE's spatial and temporal compression, aligned to causal video VAE frame grouping and to the model's token grid (2x2 latent pixels for MiniMax H3). Feed the result to Set Latent Noise Mask.",
            inputs=[
                io.Mask.Input("masks", tooltip="Pixel-space masks, one per frame."),
                io.Vae.Input("vae", optional=True,
                             tooltip="The VAE used to encode the latents this mask will be applied to. Required when compression is auto."),
                io.DynamicCombo.Input(
                    "compression",
                    tooltip="auto: read the compression geometry from the connected VAE, including the exact frame cycle and 2x2 token grid of chunked models like MiniMax H3. manual: enter it directly.",
                    options=[
                        io.DynamicCombo.Option("auto", []),
                        io.DynamicCombo.Option("manual", [
                            io.Int.Input("spatial", default=8, min=1,
                                         tooltip="Pixels per latent pixel on each axis."),
                            io.Int.Input("token_spatial", default=1, min=1,
                                         tooltip="Latent pixels per model token on each axis; the mask is unified over each token block. 2 for MiniMax H3, 1 for models that read the mask per latent pixel."),
                            io.Int.Input("head_frames", default=1, min=0,
                                         tooltip="Pixel frames in the model's leading frame group. 1 for Wan, Hunyuan and LTX. 0 when the model has no leading group."),
                            io.Int.Input("head_latents", default=1, min=0,
                                         tooltip="Latent frames produced by the leading group. 1 for Wan, Hunyuan and LTX."),
                            io.Int.Input("chunk_frames", default=4, min=1,
                                         tooltip="Pixel frames in each repeating group after the leading group. 4 for Wan and Hunyuan, 8 for LTX. 1 disables temporal reduction (image models)."),
                            io.Int.Input("chunk_latents", default=1, min=1,
                                         tooltip="Latent frames produced by each repeating group. 1 for Wan, Hunyuan and LTX."),
                            io.String.Input("frames_per_latent", default="",
                                            tooltip="Exact pixel frames covered by each latent frame, comma-separated, repeating from the first frame. Overrides the grid above when set. 1,4,4,4,4 with spatial 16 for MiniMax H3. For frame counts off the model's grid, use auto."),
                        ]),
                    ],
                ),
                io.Combo.Input("spatial_method", options=["max", "min", "mean", "nearest", "coverage"], default="max",
                               tooltip="How a block of pixels reduces to one latent pixel. "
                                       "max marks the cell if ANY pixel is masked - one stray pixel or one "
                                       "antialiased edge therefore claims a whole 32x32 token, so the mask "
                                       "creeps outward a full token all the way round the subject. min only "
                                       "marks it if every pixel is. mean leaves a fraction, which H3 reads as "
                                       "a partial denoise strength rather than a decision. coverage is the one "
                                       "to reach for on a character or face swap: it measures how much of the "
                                       "token the mask actually covers and decides with coverage_threshold "
                                       "below, so thin edges are rejected and the plate survives."),
                io.Combo.Input("temporal_method", options=["max", "min", "mean", "first", "last"], default="max",
                               tooltip="How a group of frames reduces to one latent frame. max marks the frame if any grouped frame is masked."),
                io.Int.Input("grow_spatial", default=0, min=-256, max=256,
                             tooltip="Grow (+) or shrink (-) the mask this many pixels before reduction.",
                             extra_dict={"c2c_section": "Grow"}),
                io.Int.Input("grow_temporal", default=0, min=-64, max=64,
                             tooltip="Grow (+) or shrink (-) the mask this many frames before reduction.",
                             extra_dict={"c2c_section": "Grow"}),
                io.Int.Input("grow_tokens", default=0, min=0, max=32,
                             optional=True,
                             tooltip="Grow the mask by whole TOKENS, after reduction "
                                     "instead of before it. This is the one that does "
                                     "not move the mask: measured drift is 0.000 latent "
                                     "cells at +1, +2 and +3 tokens, against 0.5-1.0 "
                                     "cells for the same growth done in pixels with "
                                     "grow_spatial. Pixel growth is re-quantised onto "
                                     "the 32px token grid, so changing it re-snaps the "
                                     "centre somewhere new - grow_spatial 8 drifts "
                                     "FURTHER than 16. Use this for a face or character "
                                     "swap, where the preserve/regenerate boundary has "
                                     "to stay put relative to the face. One token is 32 "
                                     "pixels. It still moves once the grown mask reaches "
                                     "a frame edge, because the shape is then genuinely "
                                     "lopsided.", extra_dict={"c2c_section": "Grow"}),
                io.Float.Input("coverage_threshold", default=0.05, min=0.0, max=1.0, step=0.01,
                               optional=True,
                               tooltip="Only for spatial_method=coverage. The fraction of a token block "
                                       "that must be masked before the whole block counts as masked. 0.05 "
                                       "rejects stray pixels and antialiased boundaries while keeping "
                                       "anything genuinely inside; raise it to pull the mask tighter, lower "
                                       "it towards max behaviour. 0 marks a block if any pixel at all is "
                                       "masked, which is what max does.",
                                       extra_dict={"c2c_show_if": {"spatial_method": ["coverage"]}}),
                io.Mask.Input("protect_mask", optional=True,
                              tooltip="Subtracted ornaments / holdout mask (wire MaskOpsMEC.cut_mask here). "
                                      "Tokens overlapping protect_mask above protect_threshold are locked to 0.0 "
                                      "so 32px H3 pooling never smears over subtracted ornaments."),
                io.Float.Input("protect_threshold", default=0.15, min=0.01, max=0.95, step=0.01, optional=True,
                               tooltip="Fraction of a 32px token covered by protect_mask that locks the token to 0.0."),
                io.Float.Input("protect_strength", default=1.0, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="1.0 = hard-lock protected ornament tokens to 0.0; 0.5 = 50% damped."),
            ],
            outputs=[
                io.Mask.Output(display_name="mask", tooltip="Latent-resolution mask for Set Latent Noise Mask."),
                io.String.Output(display_name="report", tooltip="Input and output dimensions plus compression geometry."),
            ],
        )

    @classmethod
    def execute(cls, masks, compression, spatial_method, temporal_method, grow_spatial,
                grow_temporal, grow_tokens=0, coverage_threshold=0.05,
                vae=None, protect_mask=None, protect_threshold=0.15, protect_strength=1.0) -> io.NodeOutput:
        if masks.ndim == 2:
            masks = masks.unsqueeze(0)
        spatial, groups, _, token = _resolve_geometry(compression, vae)
        out = None
        device = model_management.get_torch_device() if model_management is not None else torch.device("cpu")
        if device.type != "cpu":
            try:
                out = cls._reduce(masks.to(device), spatial, groups, token, spatial_method,
                                  temporal_method, grow_spatial, grow_temporal,
                                  coverage_threshold, grow_tokens)
            except Exception as e:
                logging.warning(
                    f"MiniMaxH3 Mask To Latent Space: mask reduction on {device} failed ({e}), "
                    "retrying on CPU")
                if model_management is not None:
                    model_management.soft_empty_cache()
        if out is None:
            out = cls._reduce(masks, spatial, groups, token, spatial_method, temporal_method,
                              grow_spatial, grow_temporal, coverage_threshold, grow_tokens)
        saved_tokens = 0
        if protect_mask is not None and float(protect_strength) > 0.0:
            pm = protect_mask.detach().float()
            if pm.ndim == 2:
                pm = pm.unsqueeze(0)
            if pm.shape[0] == 1 and masks.shape[0] > 1:
                pm = pm.expand(masks.shape[0], -1, -1)
            elif pm.shape[0] != masks.shape[0]:
                pm = pm[:masks.shape[0]] if pm.shape[0] > masks.shape[0] else torch.cat(
                    [pm, pm[-1:].expand(masks.shape[0] - pm.shape[0], -1, -1)], dim=0)
            if tuple(pm.shape[1:]) != tuple(masks.shape[1:]):
                pm = F.interpolate(pm[:, None], size=tuple(masks.shape[1:]), mode="bilinear", align_corners=False)[:, 0]
            prot_lat = cls._reduce(pm.to(out.device), spatial, groups, token, "mean", "max", 0, 0, 0.0, 0)
            p_thr = float(max(0.01, min(0.99, protect_threshold)))
            p_str = float(max(0.0, min(1.0, protect_strength)))
            hard = prot_lat >= p_thr
            saved_tokens = int(((out > 0.05) & hard).sum().item())
            damp = (1.0 - p_str * (prot_lat / p_thr).clamp(0.0, 1.0)).clamp(0.0, 1.0)
            out = torch.where(hard, out * (1.0 - p_str), out * damp).clamp(0.0, 1.0)
        t_in, h_in, w_in = masks.shape
        t_out, h_out, w_out = out.shape
        report = (f"pixel: {t_in} frames {w_in}x{h_in}\n"
                  f"latent: {t_out} frames {w_out}x{h_out}\n"
                  f"spatial_factor: {spatial}\ntoken_spatial: {token}")
        if grow_tokens:
            report += (f"\ngrow_tokens: +{grow_tokens} token(s) "
                       f"({grow_tokens * spatial * token}px) after reduction - the "
                       f"mask centre does not move")
        if spatial_method == "coverage":
            covered = float((out > 0).float().mean()) * 100.0
            report += (f"\ncoverage_threshold: {coverage_threshold:.2f}"
                       f" -> {covered:.1f}% of latent cells masked")
        if protect_mask is not None:
            report += f"\nprotect_mask: locked {saved_tokens} token(s) (threshold={float(protect_threshold):.2f}, strength={float(protect_strength):.2f})"
        return io.NodeOutput(out.cpu(), report)

    @staticmethod
    def _reduce(x, spatial, groups, token, spatial_method, temporal_method, grow_spatial,
                grow_temporal, coverage_threshold=0.05, grow_tokens=0):
        if grow_spatial != 0:
            x = _grow_spatial(x, grow_spatial)
        if grow_temporal != 0:
            x = _grow_temporal(x, grow_temporal)

        # Core's VAE encodes the CENTRE-cropped frame when a side is off the `spatial` grid; adaptive pooling over the
        # whole mask spread the cells over it instead and put masked pixels into kept cells (measured: up to 118
        # cells on 1922x1081; docs/PLAN_h3_zero_offset.md Z3). On-grid masks are untouched.
        from mmx_utils.mask_to_token import vae_centre_crop  # noqa: WPS433
        x = vae_centre_crop(x, int(spatial))
        t, h, w = x.shape
        lh = max(1, h // spatial)
        lw = max(1, w // spatial)

        # coverage measures the WHOLE token block, so it averages all the way
        # down and only then decides. Thresholding earlier would ask "was any
        # latent cell mostly covered", a different and much looser question on
        # a 2x2 token grid.
        pool = "mean" if spatial_method == "coverage" else spatial_method

        x = x[:, None]
        if pool == "max":
            x = F.adaptive_max_pool2d(x, (lh, lw))
        elif pool == "min":
            x = -F.adaptive_max_pool2d(-x, (lh, lw))
        elif pool == "mean":
            x = F.adaptive_avg_pool2d(x, (lh, lw))
        else:
            x = F.interpolate(x, (lh, lw), mode="nearest-exact")
        x = x[:, 0]

        if token > 1:
            x = _token_snap(x, token, pool)

        if spatial_method == "coverage":
            # A threshold of 0 must still mean "any pixel at all" - every block
            # trivially covers >= 0, so a plain >= would mask the entire frame.
            t_hold = float(coverage_threshold)
            x = (x > 0.0).to(x.dtype) if t_hold <= 0.0 else (x >= t_hold).to(x.dtype)

        if groups is None or t <= 1:
            return _grow_tokens(x, token, grow_tokens)

        reduce = _TEMPORAL_REDUCE[temporal_method]
        x = torch.stack([reduce(x[s:e]) for s, e in groups(t)])
        return _grow_tokens(x, token, grow_tokens)


class MiniMaxH3_LatentMaskToMask(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3_LatentMaskToMask",
            display_name="H3 Latent Mask To Mask",
            category=CATEGORY,
            description="Expands a latent-resolution mask back to pixel resolution for visualization or testing. Each latent frame paints every pixel frame in its group and each token block paints as one value, so detail collapsed by the latent reduction stays collapsed.",
            inputs=[
                io.Mask.Input("mask", tooltip="Latent-resolution masks, one per latent frame."),
                io.Vae.Input("vae", optional=True,
                             tooltip="The VAE whose latents this mask matches. Required when compression is auto."),
                io.DynamicCombo.Input(
                    "compression",
                    tooltip="auto: read the compression geometry from the connected VAE, including the exact frame cycle and 2x2 token grid of chunked models like MiniMax H3. manual: enter it directly.",
                    options=[
                        io.DynamicCombo.Option("auto", []),
                        io.DynamicCombo.Option("manual", [
                            io.Int.Input("spatial", default=8, min=1,
                                         tooltip="Pixels per latent pixel on each axis."),
                            io.Int.Input("token_spatial", default=1, min=1,
                                         tooltip="Latent pixels per model token on each axis; the strongest value in each token block paints the whole block, matching how the model reads the mask. 2 for MiniMax H3, 1 for models that read the mask per latent pixel."),
                            io.Int.Input("head_frames", default=1, min=0,
                                         tooltip="Pixel frames in the model's leading frame group. 1 for Wan, Hunyuan and LTX. 0 when the model has no leading group."),
                            io.Int.Input("head_latents", default=1, min=0,
                                         tooltip="Latent frames produced by the leading group. 1 for Wan, Hunyuan and LTX."),
                            io.Int.Input("chunk_frames", default=4, min=1,
                                         tooltip="Pixel frames in each repeating group after the leading group. 4 for Wan and Hunyuan, 8 for LTX. 1 disables temporal expansion (image models)."),
                            io.Int.Input("chunk_latents", default=1, min=1,
                                         tooltip="Latent frames produced by each repeating group. 1 for Wan, Hunyuan and LTX."),
                            io.String.Input("frames_per_latent", default="",
                                            tooltip="Exact pixel frames covered by each latent frame, comma-separated, repeating from the first frame. Overrides the grid above when set. 1,4,4,4,4 with spatial 16 for MiniMax H3. For frame counts off the model's grid, use auto."),
                        ]),
                    ],
                ),
                io.Int.Input("frames", default=0, min=0, max=16384,
                             tooltip="Pixel frame count to paint. 0 uses the count the compression grid implies for the incoming latent frames. Set it explicitly to match a source video that is off the model's frame grid."),
            ],
            outputs=[io.Mask.Output(display_name="masks", tooltip="Pixel-space masks, one per frame.")],
        )

    @classmethod
    def execute(cls, mask, compression, frames, vae=None) -> io.NodeOutput:
        spatial, groups, inverse, token = _resolve_geometry(compression, vae)

        if token > 1:
            mask = _token_snap(mask, token, "max")

        latents, lh, lw = mask.shape
        x = F.interpolate(mask[:, None], (lh * spatial, lw * spatial), mode="nearest-exact")[:, 0]

        if groups is None:
            return io.NodeOutput(x)

        if frames <= 0:
            if inverse is None:
                raise ValueError("the connected VAE does not expose a latent-to-frame formula, set frames explicitly")
            frames = inverse(latents)
        if frames <= 1:
            return io.NodeOutput(x[:1])

        out = x.new_zeros((frames, x.shape[1], x.shape[2]))
        for i, (s, e) in enumerate(groups(frames)):
            out[s:e] = x[min(i, latents - 1)]
        return io.NodeOutput(out)
