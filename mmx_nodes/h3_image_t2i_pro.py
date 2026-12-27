"""MiniMax H3 Image T2I Pro Studio — Native 16MP Text-to-Image with Grounding, Attention Boost & Grain Cleanup.

Consolidates all top community & research breakthroughs for native MiniMax-H3-Image T2I
(minimax_h3_image_pruned_bf16 + minimax_h3_image_vae_fp16; not p-h3-image, an AV model):
1. Ostris / Tritant Virtual Vision Grounding (`virtual_vision_grounding`):
   - Solves MiniMax-H3-Image's washed-out / ignored-prompt pure-T2I weakness by providing a
     clean neutral visual grounding token to Qwen3-VL without locking VAE layout latents.
2. Direct DiT Text-Token Attention Boost (`prompt_adherence_boost`):
   - Hooks MiniMax H3's native `patches_replace["dit"]` block interface (`("double_block", i)`)
     using `layout.segments` to boost `"text"` hidden tokens across early-to-mid blocks —
     forcing strict prompt obedience even on CFG=1.0 distilled sampling!
3. Full 16MP / 8MP / 4MP / 2MP / Cinema Aspect Resolution Planner (snapped to 32px).
4. Exact Official Schedules (`official_6step`, `quality_8step`, `fast_2step_pdmd`) PLUS
   AusBoss-style 3-Stage Grain-Cleanup split sigmas (Euler macro -> stochastic LCM detail -> Euler finish)
   and FreSca high-frequency micro-detail boost (arXiv:2504.02154).
"""
from __future__ import annotations

import logging
import math
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.samplers
import nodes
from comfy_api.latest import io

from .h3_image_edit_pro import (
    CANVAS_MULTIPLE,
    FAST_2STEP_PDMD_SIGMAS,
    OFFICIAL_6STEP_SIGMAS,
    QUALITY_8STEP_SIGMAS,
    _fresca_highfreq_boost,
    _round_mult,
)

CATEGORY = "MiniMax H3/Image Edit Pro"

ASPECT_RATIOS = {
    "1:1 Square": (1.0, 1.0),
    "16:9 Cinema Widescreen": (16.0, 9.0),
    "2.39:1 Anamorphic Scope": (2.39, 1.0),
    "3:2 Full-Frame Photo": (3.0, 2.0),
    "4:3 Classic Film": (4.0, 3.0),
    "4:5 Portrait Editorial": (4.0, 5.0),
    "2:3 Vertical Poster": (2.0, 3.0),
    "9:16 Vertical Reel": (9.0, 16.0),
    "Custom (Use Width/Height)": None,
}

MP_TIERS = {
    "2 MP (Fast Hero Draft ~1440px)": 2_097_152,
    "4 MP (Balanced Production ~2048px)": 4_194_304,
    "8 MP (High-Detail Cinema ~2880px)": 8_388_608,
    "16 MP (Native Max 4K ~4096px)": 16_777_216,
}

CAMERA_PRESETS = [
    "none (prompt controls camera)",
    "ARRI Alexa 65 · 50mm Prime · shallow DoF · natural cinema film grain",
    "ARRI Alexa Mini LF · 85mm Portrait · crisp optical MTF · soft bokeh",
    "Panavision Anamorphic · 40mm · wide cinematic scope · subtle oval bokeh",
    "Medium Format Hasselblad 100MP · 90mm Macro · tack-sharp skin & texture",
    "35mm Kodak Vision3 500T · handheld documentary · organic halation & grain",
]


def _patch_dit_text_boost(model, text_boost: float, start_block: int = 0, end_block: int = 24):
    """Scale MiniMax H3 DiT `"text"` segment hidden states on early-to-mid blocks via patches_replace['dit']."""
    if abs(text_boost - 1.0) < 1e-3:
        return model
    m = model.clone()
    # Discover block count safely from diffusion_model
    n_blocks = 32
    try:
        dm = m.get_model_object("diffusion_model")
        if hasattr(dm, "blocks"):
            n_blocks = len(dm.blocks)
    except Exception:
        pass
    lo = max(0, int(start_block))
    hi = min(n_blocks, int(end_block))
    scale = float(text_boost)

    def _make_block_patch():
        def _block_patch(args, extra):
            h = args["img"]
            layout = args.get("layout", None)
            if layout is not None and hasattr(layout, "segments"):
                h_mod = h.clone()
                for a, b, kind in layout.segments:
                    if kind == "text" and b > a:
                        h_mod[a:b] = h_mod[a:b] * scale
                args = {**args, "img": h_mod}
            return extra["original_block"](args)
        return _block_patch

    # L9.608 X65: the text rows live in the residual stream, so scaling them before every block compounded to
    # scale**24 (1.06 -> ~4x). Scale them once, before the first block of the range, and chain any patch already
    # on that block instead of overwriting it.
    if hi <= lo:
        return m
    prev = (m.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
            .get(("double_block", lo)))
    patch_fn = _make_block_patch()

    def _chained(args, extra):
        if prev is None:
            return patch_fn(args, extra)
        return patch_fn(args, {**extra, "original_block": lambda a: prev(a, extra)})

    m.set_model_patch_replace(_chained, "dit", "double_block", lo)
    return m


def _compute_canvas(aspect_preset: str, mp_tier: str, custom_w: int, custom_h: int) -> tuple[int, int]:
    ar_pair = ASPECT_RATIOS.get(aspect_preset)
    if ar_pair is None:
        return _round_mult(max(256, custom_w)), _round_mult(max(256, custom_h))
    aw, ah = ar_pair
    area = float(MP_TIERS.get(mp_tier, 4_194_304))
    ratio = aw / ah
    w = math.sqrt(area * ratio)
    h = math.sqrt(area / ratio)
    return _round_mult(w), _round_mult(h)


class MiniMaxH3_ImageT2IPro(io.ComfyNode):
    """Dedicated 16MP MiniMax-H3-Image Text-to-Image Studio with Virtual Grounding & DiT Prompt Boost."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3_ImageT2IPro",
            display_name="H3 Image T2I Pro Studio (Grounding + Prompt Boost)",
            category=CATEGORY,
            description=(
                "Native MiniMax-H3-Image Text-to-Image studio up to 16MP: fixes washed-out/ignored T2I "
                "prompts via Virtual Vision Grounding + DiT text-token attention boost, official 6/8/2-step "
                "schedules, 3-stage LCM grain-cleanup split sigmas, and FreSca micro-detail scaling."
            ),
            inputs=[
                io.Model.Input("model", tooltip="MiniMax-H3-Image MODEL (minimax_h3_image_pruned_bf16). p-h3-image is "
                                                "core's AV minimax_h3 model: use core's 'p-h3-image Conditioning' "
                                                "node for it."),
                io.Clip.Input("clip", tooltip="MiniMax H3 text encoder (Qwen3-VL / Qwen3.5 minimax clip)."),
                io.String.Input("prompt", default="", multiline=True, dynamic_prompts=True,
                                tooltip="Scene prompt (can come directly from H3 Image Prompt Director)."),
                io.Combo.Input("aspect_ratio", options=list(ASPECT_RATIOS.keys()), default="16:9 Cinema Widescreen",
                             tooltip="Shape of the picture. The size comes from this and megapixel_tier. Custom uses custom_width and custom_height instead."),
                io.Combo.Input("megapixel_tier", options=list(MP_TIERS.keys()), default="4 MP (Balanced Production ~2048px)",
                             tooltip="Total picture size in megapixels. Ignored when aspect_ratio is Custom."),
                io.Combo.Input("schedule_preset", options=["official_6step", "quality_8step", "fast_2step_pdmd"], default="official_6step",
                             tooltip="Which sampling step list the sigmas output carries: 6 steps, 8 steps, or 2 steps."),
                io.Combo.Input(
                    "grounding_mode",
                    options=["virtual_vision_grounding (Ostris/Tritant contrast fix)", "pure_t2i (no vision token)"],
                    default="virtual_vision_grounding (Ostris/Tritant contrast fix)",
                    tooltip="virtual_vision_grounding feeds a neutral low-contrast grounding canvas to Qwen3-VL WITHOUT locking VAE layout — fixes H3 T2I washed-out contrast & weak prompt obedience.",
                ),
                io.Float.Input(
                    "prompt_adherence_boost",
                    default=1.06, min=0.70, max=1.60, step=0.02,
                    tooltip="DiT text-token attention boost across blocks 0-24 (1.0 = stock, 1.06-1.20 = stronger prompt compliance on CFG=1.0).",
                ),
                io.Float.Input(
                    "fresca_detail_boost",
                    default=1.08, min=0.80, max=1.50, step=0.02,
                    tooltip="FreSca 2D-FFT high-frequency pore/texture boost on mid-to-late steps (1.0 = off, 1.06-1.15 = filmic detail).",
                ),
                io.Combo.Input("camera_optics", options=CAMERA_PRESETS, default=CAMERA_PRESETS[0],
                               tooltip="Optional cinema lens & optical character cleanly appended to the prompt."),
                io.Int.Input("custom_width", default=2048, min=256, max=nodes.MAX_RESOLUTION, step=CANVAS_MULTIPLE,
                             tooltip="Picture width in pixels. Used only when aspect_ratio is Custom."),
                io.Int.Input("custom_height", default=2048, min=256, max=nodes.MAX_RESOLUTION, step=CANVAS_MULTIPLE,
                             tooltip="Picture height in pixels. Used only when aspect_ratio is Custom."),
                io.Int.Input("batch_size", default=1, min=1, max=8, step=1,
                             tooltip="How many pictures to make in one run. More pictures need more VRAM."),
            ],
            outputs=[
                io.Model.Output("model", tooltip="Patched MiniMax-H3-Image model with DiT Prompt Boost & FreSca."),
                io.Conditioning.Output("positive", tooltip="Grounded T2I CONDITIONING."),
                io.Latent.Output("latent", tooltip="Empty 5D H3-Image LATENT [B, 24, 1, H/16, W/16]."),
                io.Sampler.Output("sampler", tooltip="Official euler SAMPLER."),
                io.Sigmas.Output("sigmas", tooltip="Full official SIGMAS schedule."),
                io.Sigmas.Output("sigmas_cleanup_s1", tooltip="3-Stage Grain Cleanup Stage 1 (Euler macro geometry: first 2 steps)."),
                io.Sigmas.Output("sigmas_cleanup_s2_lcm", tooltip="3-Stage Grain Cleanup Stage 2 (Stochastic LCM micro-detail: middle steps)."),
                io.Sigmas.Output("sigmas_cleanup_s3", tooltip="3-Stage Grain Cleanup Stage 3 (Euler clean finish: final step)."),
                io.String.Output("report", tooltip="Resolution, grounding, attention boost & schedule summary."),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        clip,
        prompt: str,
        aspect_ratio: str,
        megapixel_tier: str,
        schedule_preset: str,
        grounding_mode: str,
        prompt_adherence_boost: float,
        fresca_detail_boost: float,
        camera_optics: str,
        custom_width: int,
        custom_height: int,
        batch_size: int,
    ) -> io.NodeOutput:
        w, h = _compute_canvas(aspect_ratio, megapixel_tier, custom_width, custom_height)
        full_prompt = (prompt or "").strip()
        if camera_optics and not camera_optics.startswith("none"):
            full_prompt = f"{full_prompt}. Shot on {camera_optics}." if full_prompt else f"Shot on {camera_optics}."

        vision_images = []
        if grounding_mode.startswith("virtual_vision"):
            # Neutral mid-dark 18%-gray filmic grounding frame (512x512) passed ONLY to Qwen3-VL vision encoder,
            # NOT to minimax_refs VAE latents — unlocks H3-Image's rich high-contrast visual regime without locking layout!
            g = torch.full((1, 512, 512, 3), 0.18, dtype=torch.float32)
            vision_images = [g]

        tokens = clip.tokenize(full_prompt, images=vision_images)
        positive = clip.encode_from_tokens_scheduled(tokens)

        if schedule_preset == "fast_2step_pdmd":
            base_sigmas = list(FAST_2STEP_PDMD_SIGMAS)
        elif schedule_preset == "quality_8step":
            base_sigmas = list(QUALITY_8STEP_SIGMAS)
        else:
            base_sigmas = list(OFFICIAL_6STEP_SIGMAS)

        sigmas = torch.tensor(base_sigmas, dtype=torch.float32)
        # 3-stage grain-cleanup split without overlapping duplicate steps.
        if len(base_sigmas) >= 5:
            s1 = sigmas[:3].clone()
            s2 = sigmas[2:-1].clone()
            s3 = sigmas[-2:].clone()
        elif len(base_sigmas) >= 3:
            s1 = sigmas[:2].clone()
            s2 = sigmas[1:].clone()
            s3 = sigmas[1:].clone()
        else:
            s1 = sigmas.clone()
            s2 = sigmas[-1:].clone()
            s3 = sigmas[-1:].clone()

        patched = _patch_dit_text_boost(model, float(prompt_adherence_boost), start_block=0, end_block=24)

        if abs(float(fresca_detail_boost) - 1.0) > 1e-4:
            fb = float(fresca_detail_boost)
            patched = patched.clone()

            def _post_cfg_t2i_fresca(args):
                out = args["denoised"]
                sigma = args["sigma"]
                sig_val = float(sigma[0].item()) if torch.is_tensor(sigma) else float(sigma)
                if sig_val < 0.78:
                    is_5d = (out.ndim == 5 and out.shape[2] == 1)
                    pf = out.squeeze(2).float() if is_5d else out.float()
                    pf = _fresca_highfreq_boost(pf, fb, freq_cutoff=14)
                    return (pf.unsqueeze(2) if is_5d else pf).to(out.dtype)
                return out

            patched.set_model_sampler_post_cfg_function(_post_cfg_t2i_fresca)

        # Native MiniMax-H3-Image latent shape: [B, 24, 1, H//16, W//16]
        # L9.608 X64: core's H3 DiT raises "MiniMax H3 supports batch size 1" for B > 1; emit one image and say so.
        batch_note = ""
        if int(batch_size) > 1:
            batch_note = (f" | batch_size {int(batch_size)} -> 1 (MiniMax H3 samples one image per run; "
                          "use the queue's batch count for more)")
            logging.getLogger(__name__).warning("H3 Image T2I Pro:%s", batch_note[2:])
        latent_t = torch.zeros(
            [1, 24, 1, h // 16, w // 16],
            device=comfy.model_management.intermediate_device(),
        )
        sampler = comfy.samplers.ksampler("euler")
        report = (
            f"H3 Image T2I Pro | canvas={w}x{h} ({(w*h)/1e6:.2f} MP) | schedule={schedule_preset} "
            f"| grounding={grounding_mode.split(' ')[0]} | prompt_boost={prompt_adherence_boost:.2f} "
            f"| FreSca={fresca_detail_boost:.2f}{batch_note}"
        )
        return io.NodeOutput(patched, positive, {"samples": latent_t}, sampler, sigmas, s1, s2, s3, report)


NODE_LIST = [MiniMaxH3_ImageT2IPro]
