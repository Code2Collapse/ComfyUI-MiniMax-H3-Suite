"""H3 VRAM Budget Planner (L9.416; design: docs/research/agy_neon_mmx_ideas_2026-12-02.md A1 / B1 / B3 / C).

Estimates, BEFORE sampling, whether an H3 job of width x height x frames fits the GPU, and if not recommends a Tiled
Diffusion tile (pixels) and a Context Window length (frames) that should.

HONEST STATUS: this is an arithmetic MODEL, not a measurement. Every number below is either read from the code
(cited) or a stated assumption. It has not been calibrated against a real GPU run (UNVERIFIED); treat 'fits' as a
first guess and keep the safety margin.

Facts read from code (ComfyUI core, comfy/ldm/minimax/*, and this Suite's mmx_utils/h3_constants.py):
  * VAE: 16 px per latent cell (vae.py space_down 2*2*2*2*1*1 = 16), 24 latent channels, 4 pixel frames per latent
    step after the first (h3_constants.FRAME_PER_TOKEN = (1, 4, 4, 4, 4)); latent steps = video_latent_t(frames)
    on the 17n+5 frame grid; the canvas snaps to 32 px (CANVAS_MULTIPLE).
  * DiT: patch (1, 2, 2) -> one token per 2 x 2 latent cells; hidden 5376, 50 layers, 56 heads x 128, gated FFN
    14336 (model.py MiniMaxH3 defaults). Audio latent runs at AUDIO_LATENT_FPS = 40 per second of 24 fps video.
  * VAE decoder: ViT3D, 36 layers, dim 32 x 64 = 2048, FFN x4, one token per latent cell; core decodes in temporal
    chunks of ceil(17 / 4) = 5 latent steps and 256 px spatial tiles (vae.py clip_length / tile_size).

Assumptions (the model, not facts):
  * Parameter count = layers * (4 D^2 + 3 D F) (qkv + out projections, gated FFN in/out); norms, embedders and the
    token refiner are ignored (< 2 %).
  * Memory-efficient attention (SDPA / flash / sage): attention memory is O(tokens), not O(tokens^2).
  * Peak activation in one transformer block, at 2 bytes per value (compute dtype is bf16/fp16 even with fp8 weights):
    tokens * (ACT_D * D + 2 * F). ACT_D = 6 copies of the hidden state (residual, norm, q, k, v, attention output);
    2 * F for the gated FFN expansion. Batch 1 (CFG runs cond and uncond in sequence when VRAM is short).
  * ComfyUI can stream weights it cannot keep resident (lowvram). 'fits' therefore means: activations + the weights
    of OFFLOAD_BLOCKS blocks + fixed overhead fit; 'fits_resident' (in the report) means the whole model fits too.
  * Text tokens: TEXT_TOKENS (512).
"""
from __future__ import annotations

import json
import math

from comfy_api.latest import io

import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.h3_constants import AUDIO_LATENT_FPS, CANVAS_MULTIPLE, FPS, align_frame_count, video_latent_t  # noqa: E402

CATEGORY = "MiniMax H3/Utils"
GB = 1024 ** 3

PX_PER_CELL = 16                      # vae.py: prod(space_down)
PATCH_HW = 2                          # model.py: patch_size (1, 2, 2)
D, LAYERS, FFN = 5376, 50, 14336      # model.py MiniMaxH3 defaults
VAE_D, VAE_LAYERS, VAE_CHUNK_T, VAE_TILE_PX = 2048, 36, 5, 256
ACT_D = 6
TEXT_TOKENS = 512
OFFLOAD_BLOCKS = 2
OVERHEAD_GB = 1.0                     # CUDA context, allocator slack, small tensors
ACT_BYTES = 2
WEIGHT_BYTES = {"bf16": 2, "fp16": 2, "fp8": 1}
PRECISIONS = tuple(WEIGHT_BYTES)
MIN_TILE_PX, MIN_WINDOW = 512, 22


class BudgetError(RuntimeError):
    pass


def snap32(v: int) -> int:
    return max(CANVAS_MULTIPLE, int(round(int(v) / CANVAS_MULTIPLE)) * CANVAS_MULTIPLE)


def latent_steps(frames: int) -> int:
    """0 = a still image: one latent step (assumption); otherwise core's video_latent_t."""
    return 1 if int(frames) <= 0 else int(video_latent_t(int(frames)))


def tokens(width: int, height: int, frames: int) -> dict:
    w, h = snap32(width), snap32(height)
    cw, ch = w // PX_PER_CELL, h // PX_PER_CELL
    t = latent_steps(frames)
    video = t * (cw // PATCH_HW) * (ch // PATCH_HW)
    audio = 0 if int(frames) <= 0 else int(math.ceil(int(frames) / FPS * AUDIO_LATENT_FPS))
    return {"width": w, "height": h, "cells_w": cw, "cells_h": ch, "latent_t": t, "video": video, "audio": audio,
            "text": TEXT_TOKENS, "total": video + audio + TEXT_TOKENS}


def dit_params() -> int:
    return LAYERS * (4 * D * D + 3 * D * FFN)


def activation_bytes(n_tokens: int) -> int:
    return int(n_tokens) * (ACT_D * D + 2 * FFN) * ACT_BYTES


def vae_decode_bytes(cells_w: int, cells_h: int) -> int:
    """Weights + one decode chunk (5 latent steps of one 256 px tile, or the whole frame if smaller)."""
    tile = VAE_TILE_PX // PX_PER_CELL
    n = VAE_CHUNK_T * min(cells_w, tile) * min(cells_h, tile)
    weights = VAE_LAYERS * 12 * VAE_D * VAE_D * ACT_BYTES
    acts = n * (ACT_D * VAE_D + 2 * 4 * VAE_D) * ACT_BYTES
    out_px = VAE_CHUNK_T * 4 * min(cells_w, tile) * min(cells_h, tile) * PX_PER_CELL ** 2 * 3 * 4
    return weights + acts + out_px


def free_vram_bytes(fallback_gb: float) -> tuple[int, str]:
    try:
        import comfy.model_management as mm
        dev = mm.get_torch_device()
        if getattr(dev, "type", "cpu") != "cpu":
            free = int(mm.get_free_memory(dev))
            # ComfyUI unloads these before it needs the room; without them the planner said DOES NOT FIT on every run
            # after the first, because H3 itself was still loaded (L9.447)
            held = 0
            for lm in list(getattr(mm, "current_loaded_models", None) or []):
                try:
                    if lm.device == dev:
                        held += int(lm.model_loaded_memory())
                except Exception:  # noqa: BLE001 - a model being freed right now
                    continue
            note = f", {held / GB:.1f} GB of it held by loaded models ComfyUI can unload" if held else ""
            return free + held, f"comfy.model_management ({dev}{note})"
    except Exception:  # noqa: BLE001
        pass
    return int(float(fallback_gb) * GB), "the free_vram_gb input (no GPU visible)"


def _need(n_tokens: int, weights_b: int) -> int:
    return activation_bytes(n_tokens) + weights_b * OFFLOAD_BLOCKS // LAYERS + int(OVERHEAD_GB * GB)


def plan(width, height, frames=0, precision="bf16", model_gb=0.0, safety_margin=0.15, free_bytes=None) -> dict:
    if precision not in WEIGHT_BYTES:
        raise BudgetError(f"precision must be one of {', '.join(PRECISIONS)}, not {precision!r}")
    # H3 samples on the 17n+5 grid (core snaps 121 up to 124): estimate and recommend that length. A raw 121 wired
    # into a window input is taken as 107 and splits a job that fits (L9.447)
    frames = align_frame_count(int(frames)) if int(frames) > 0 else 0
    tk = tokens(width, height, frames)
    weights = int(float(model_gb) * GB) if model_gb and model_gb > 0 else dit_params() * WEIGHT_BYTES[precision]
    budget = int(free_bytes * (1.0 - float(safety_margin)))
    need = _need(tk["total"], weights)
    vae = vae_decode_bytes(tk["cells_w"], tk["cells_h"])
    fits = need <= budget
    tile_w, tile_h, window = tk["width"], tk["height"], frames
    overlap = 0
    if not fits:
        # 1) shorter context windows on the 17n+5 grid at full size; 2) then smaller spatial tiles
        if window > MIN_WINDOW:
            n = (window - 5) // 17
            while n >= 1 and _need(tokens(tile_w, tile_h, 17 * n + 5)["total"], weights) > budget:
                n -= 1
            window = max(MIN_WINDOW, 17 * max(n, 1) + 5)
        f = window if window > 0 else 0
        while _need(tokens(tile_w, tile_h, f)["total"], weights) > budget and max(tile_w, tile_h) > MIN_TILE_PX:
            if tile_w >= tile_h:
                tile_w = max(MIN_TILE_PX, snap32(tile_w * 0.875))
            else:
                tile_h = max(MIN_TILE_PX, snap32(tile_h * 0.875))
        overlap = snap32(min(tile_w, tile_h) // 4) if (tile_w, tile_h) != (tk["width"], tk["height"]) else 0
        plan_fits = _need(tokens(tile_w, tile_h, f)["total"], weights) <= budget
    else:
        plan_fits = True
    return {"tokens": tk, "precision": precision, "weights_gb": weights / GB, "activations_gb": activation_bytes(
            tk["total"]) / GB, "need_gb": need / GB, "vae_decode_gb": vae / GB, "budget_gb": budget / GB,
            "free_gb": free_bytes / GB, "safety_margin": float(safety_margin), "fits": fits,
            "fits_resident": weights + activation_bytes(tk["total"]) + int(OVERHEAD_GB * GB) <= budget,
            "vae_fits": vae <= budget, "tile_w": tile_w, "tile_h": tile_h, "overlap": overlap,
            "window_frames": window, "plan_fits": plan_fits, "is_estimate": True}


def report(p: dict, source: str) -> str:
    tk = p["tokens"]
    lines = [f"ESTIMATE (a model, not a measurement): {tk['width']}x{tk['height']}, {tk['latent_t']} latent steps -> "
             f"{tk['video']} video + {tk['audio']} audio + {tk['text']} text tokens.",
             f"free VRAM {p['free_gb']:.1f} GB from {source}; budget after {p['safety_margin']:.0%} margin "
             f"{p['budget_gb']:.1f} GB.",
             f"DiT weights {p['weights_gb']:.1f} GB ({p['precision']}; streamed by ComfyUI if they do not fit), peak "
             f"activations {p['activations_gb']:.1f} GB, sampling need {p['need_gb']:.1f} GB -> "
             + ("FITS" if p["fits"] else "DOES NOT FIT") + (" (whole model resident too)" if p["fits_resident"]
                                                            else " (weights will be partly offloaded: slower)"),
             f"VAE decode (core chunks 5 latent steps x 256 px tiles): {p['vae_decode_gb']:.1f} GB -> "
             + ("fits" if p["vae_fits"] else "DOES NOT FIT")]
    if not p["fits"]:
        lines.append(f"RECOMMENDED: H3 Tiled Diffusion tile {p['tile_w']}x{p['tile_h']} px, overlap {p['overlap']} px"
                     + (f"; Context Window Sampling window_frames {p['window_frames']}" if p["window_frames"] else "")
                     + ("" if p["plan_fits"] else " - still above the budget at the smallest tile: use fp8, a "
                        "smaller size, or a bigger GPU."))
    return "\n".join(lines)


class MiniMaxH3_VRAMBudgetPlanner(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_VRAMBudgetPlanner",
            has_intermediate_output=True,   # it sends a ui summary; cached re-runs must resend it
            display_name="H3 VRAM Budget Planner",
            category=CATEGORY,
            description=(
                "Estimates whether an H3 job (size, frames, precision) fits the GPU before sampling, and recommends a "
                "Tiled Diffusion tile and a Context Window length that should. The numbers are an arithmetic MODEL "
                "built from H3's real grid (16 px cells, 2x2 patches, 17n+5 frames), not a measurement: keep the "
                "safety margin. Optional hard_stop raises a plain-English error instead of letting sampling run out "
                "of memory."),
            search_aliases=["vram", "oom", "memory budget", "h3 budget", "will it fit"],
            inputs=[
                io.Int.Input("width", default=1280, min=64, max=16384, step=32, tooltip="Output width in pixels."),
                io.Int.Input("height", default=704, min=64, max=16384, step=32, tooltip="Output height in pixels."),
                io.Int.Input("frames", default=121, min=0, max=100_000,
                             tooltip="Pixel frames (snapped to 17n+5 by H3). 0 = a still image."),
                io.Combo.Input("precision", options=list(PRECISIONS), default="bf16",
                               tooltip="Weight precision of the H3 model. Activations are always 16-bit."),
                io.Float.Input("model_gb", default=0.0, min=0.0, max=512.0, step=0.1, optional=True,
                               tooltip="0: estimate the DiT weights from its architecture. Otherwise the size of "
                                       "your checkpoint in GB."),
                io.Float.Input("safety_margin", default=0.15, min=0.0, max=0.9, step=0.01, optional=True,
                               tooltip="Fraction of free VRAM kept in reserve (the estimate is a model)."),
                io.Float.Input("free_vram_gb", default=24.0, min=0.5, max=1024.0, step=0.5, optional=True,
                               tooltip="Used only when ComfyUI reports no GPU (otherwise its free VRAM is read)."),
                io.Boolean.Input("hard_stop", default=False, optional=True,
                                 tooltip="On: raise an error with the recommendation when the job does not fit."),
            ],
            outputs=[io.Boolean.Output(display_name="fits", tooltip="True when the estimated peak (activations + streamed weights + overhead) fits the free VRAM with the safety margin."),
                     io.Int.Output(display_name="tile_w", tooltip="Pixels, for H3 Tiled Diffusion tile_width."),
                     io.Int.Output(display_name="tile_h", tooltip="Pixels, for H3 Tiled Diffusion tile_height."),
                     io.Int.Output(display_name="overlap", tooltip="Pixels, for H3 Tiled Diffusion tile_overlap."),
                     io.Int.Output(display_name="window_frames", tooltip="For Context Window Sampling (0 = still)."),
                     io.String.Output(display_name="plan_json", tooltip="Machine-readable plan: token counts, estimates (is_estimate: true), recommended tile and window."),
                     io.String.Output(display_name="report", tooltip="Plain-English summary of the estimate and the recommendation.")],
        )

    @classmethod
    def execute(cls, width, height, frames=121, precision="bf16", model_gb=0.0, safety_margin=0.15,
                free_vram_gb=24.0, hard_stop=False) -> io.NodeOutput:
        free, source = free_vram_bytes(free_vram_gb)
        p = plan(width, height, frames, precision, model_gb or 0.0,
                 0.15 if safety_margin is None else safety_margin, free)
        text = report(p, source)
        if hard_stop and not p["fits"]:
            raise BudgetError("H3 VRAM Budget Planner (hard_stop): this job will probably run out of GPU memory.\n"
                              + text)
        return io.NodeOutput(p["fits"], p["tile_w"], p["tile_h"], p["overlap"], p["window_frames"],
                             json.dumps(p, sort_keys=True), text, ui={"text": [text]})


__all__ = ["MiniMaxH3_VRAMBudgetPlanner", "plan", "tokens"]
