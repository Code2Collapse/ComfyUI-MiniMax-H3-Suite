"""MiniMaxH3_DifferentialDenoise — soft-edged per-step denoise masks.

Original implementation, GPL-3.0. Written from docs/cleanroom_maskvid.md §A1.
"""

from __future__ import annotations

import sys
from pathlib import Path

from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.differential_denoise import dual_clock_step_mask, schedule_threshold, soft_step_mask
from mmx_utils.sigma_schedule import sigma_to_t


class MiniMaxH3_DifferentialDenoise(io.ComfyNode):
    @classmethod
    def _inputs(cls):
        ramp = io.Float.Input(
            "softness",
            default=0.2, min=0.0, max=1.0, step=0.01,
            tooltip="Ramp width in mask-value units.\n\n0 = hard threshold, identical to stock differential diffusion.\n0.15-0.3 = a soft edge that tracks your mask's own feather; the useful range for video.\n1 = no schedule at all, blends by the raw mask.",
        )
        blend = io.Float.Input(
            "strength",
            default=1.0, min=0.0, max=1.0, step=0.01, optional=True,
            tooltip="Blend the scheduled mask back toward the raw one. 1 = full schedule, 0 = ignore the schedule entirely. Dial down when the schedule is fighting the composite.",
        )
        motion_mask = io.Mask.Input(
            "motion_lock_mask", optional=True,
            extra_dict={"c2c_section": "Time-to-Move Dual-Clock"},
            tooltip="Optional tight mouth/motion mask (pixel or latent space, e.g. SwapControl's mouth_mask). "
                    "Runs a Time-to-Move (TTM) delayed denoise clock strictly inside this region so a driving "
                    "plate or flow-warped proxy locks exact open/closed lip timing while the surrounding skin "
                    "and prosthetic seam denoise freely.",
        )
        motion_bias = io.Float.Input(
            "motion_lock_bias",
            default=0.0, min=0.0, max=0.98, step=0.02, optional=True,
            extra_dict={"c2c_section": "Time-to-Move Dual-Clock"},
            tooltip="Fraction of high-noise steps where motion_lock_mask stays anchored to the input/proxy latent "
                    "before opening smoothly for final relighting & texture harmonization. 0.0 = off (byte-identical). "
                    "Useful range for pin-to-pin lipsync on H3 shift=12: 0.86 - 0.94 (unlocks only below sigma ~0.08).",
        )
        return [io.Model.Input("model", tooltip="MODEL to patch. Cloned; its denoise-mask function is replaced so "
                                                "every step thresholds the latent noise_mask with a soft ramp. Needs a "
                                                "noise_mask on the latent to have any effect."), ramp, blend,
                motion_mask, motion_bias]

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_DifferentialDenoise",
            display_name="H3 Differential Denoise (soft edge)",
            category="MiniMax H3/Sampling",
            description=(
                "Differential diffusion whose PER-STEP masks keep a soft edge instead "
                "of the usual hard binary threshold.\n\n"
                "Stock differential diffusion thresholds your greyscale mask at every "
                "step, so however carefully you feathered it, each intermediate mask "
                "is razor sharp. On video that edge lands on a different pixel each "
                "frame and crawls. This ramps instead, and because a ramp of width w "
                "in mask-VALUE space spans w/|gradient| in PIXEL space, the softness "
                "follows the blur already in your mask: feathered stays feathered, "
                "sharp stays sharp. No spatial blur, so it stays temporally stable."
            ),
            inputs=cls._inputs(),
            outputs=[
                io.Model.Output("model", tooltip="Clone of the model with the soft-edge per-step mask function "
                                                 "installed. Wire it to the sampler with a masked latent."),
                io.String.Output("report", tooltip="One line: what the chosen softness does and the strength used."),
            ],
        )


    @classmethod
    def execute(cls, model, softness, strength=1.0, motion_lock_mask=None, motion_lock_bias=0.0) -> io.NodeOutput:
        patched = model.clone()
        bias = float(motion_lock_bias or 0.0)

        def _denoise_mask(sigma, denoise_mask, extra_options):
            inner = extra_options["model"].inner_model
            sampling = inner.model_sampling
            sigmas = extra_options["sigmas"]
            threshold = schedule_threshold(
                sigma[0], sigmas[0], sigmas[-1],
                sampling.timestep,
                sigma_floor=getattr(sampling, "sigma_min", None),
            )
            if motion_lock_mask is None or bias <= 1e-6:
                return soft_step_mask(denoise_mask, threshold, softness, strength)
            shift = float(getattr(sampling, "shift", 1.0) or 1.0)
            s_start = float(sigmas[0])
            s_now = float(sigma[0])
            if s_start < 0.96:
                # Partial-denoise (e.g. denoise=0.25..0.55 under H3 shift=12): gate directly in normalized
                # sigma space so high bias (0.88-0.94) actually holds through sigma=0.33 and unlocks ONLY
                # below sigma~0.08 for pure lighting/pore harmonization (zero lip-opening hallucination!).
                t_gate = float(min(1.0, max(0.0, s_now / max(s_start, 1e-6))))
            elif shift > 1.0 + 1e-4:
                t_gate = schedule_threshold(
                    sigma[0], sigmas[0], sigmas[-1],
                    lambda s: sigma_to_t(float(s), shift),
                    sigma_floor=getattr(sampling, "sigma_min", None),
                )
            else:
                t_gate = threshold
            latent_shapes = getattr(inner, "latent_shapes", None)
            if latent_shapes is None:
                latent_shapes = getattr(extra_options["model"], "latent_shapes", None)
            return dual_clock_step_mask(
                denoise_mask, threshold, softness, strength,
                motion_lock_mask=motion_lock_mask,
                motion_lock_bias=bias,
                t_linear=t_gate,
                latent_shapes=latent_shapes,
            )

        patched.set_model_denoise_mask_function(_denoise_mask)

        if softness <= 0:
            note = "softness=0 - hard threshold, identical to stock differential diffusion."
        elif softness >= 1:
            note = "softness=1 - schedule disabled; blending by the raw mask."
        else:
            note = (f"softness={softness:g} - per-step edge spans "
                    f"{softness:g}/|mask gradient| pixels, so it follows your mask's feather.")
        report = f"Differential denoise installed. {note} strength={strength:g}."
        if motion_lock_mask is not None and bias > 1e-6:
            report += (
                f" Time-to-Move Dual-Clock active: motion_lock_mask held through first "
                f"{bias:.0%} of steps before opening smoothly for shading/relighting."
            )
        return io.NodeOutput(patched, report)
