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
                    "Useful range for pin-to-pin lipsync on H3 shift=12: 0.30 - 0.55 (first 30-55% of sampling steps).",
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
        import comfy.patcher_extension as pe

        patched = model.clone()
        bias = float(motion_lock_bias or 0.0)
        step_state: dict = {"sigma": None, "mask": None}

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
                out_mask = soft_step_mask(denoise_mask, threshold, softness, strength)
            else:
                s_start = float(sigmas[0])
                s_now = float(sigma[0])
                # Invert flow shift (e.g. MiniMax H3 shift=12) so motion_lock_bias represents true
                # linear sampling progress (t_gate: 1.0 -> 0.0) rather than raw shifted sigma
                # (where s_now/s_start stays >0.92 halfway through sampling at shift=12).
                shift = float(getattr(sampling, "shift", 1.0) or 1.0)
                if shift > 1.0 + 1e-6:
                    def _unshifted_t(s: float) -> float:
                        sc = min(1.0, max(0.0, s))
                        denom = shift - (shift - 1.0) * sc
                        return sc / max(denom, 1e-6)
                    t_start = _unshifted_t(s_start)
                    t_gate = float(min(1.0, max(0.0, _unshifted_t(s_now) / max(t_start, 1e-6))))
                else:
                    t_gate = float(min(1.0, max(0.0, s_now / max(s_start, 1e-6))))
                latent_shapes = getattr(inner, "latent_shapes", None)
                if latent_shapes is None:
                    latent_shapes = getattr(extra_options["model"], "latent_shapes", None)
                out_mask = dual_clock_step_mask(
                    denoise_mask, threshold, softness, strength,
                    motion_lock_mask=motion_lock_mask,
                    motion_lock_bias=bias,
                    t_linear=t_gate,
                    latent_shapes=latent_shapes,
                )
            step_state["sigma"] = float(sigma[0].item()) if hasattr(sigma[0], "item") else float(sigma[0])
            step_state["mask"] = out_mask
            return out_mask

        patched.set_model_denoise_mask_function(_denoise_mask)
        if motion_lock_mask is not None and bias > 1e-6:
            def _whole_clip(kwargs, full_shapes) -> bool:
                """False when this call is one tile or window: its masks are already cropped, and the full-clip step
                mask does not fit them (H3 Tiled Diffusion, H3 Context Window Sampling, core context windows)."""
                shapes = kwargs.get("latent_shapes")
                return shapes is None or [tuple(s[1:]) for s in shapes] == [tuple(s[1:]) for s in full_shapes]

            def _apply_model_sync(executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
                bm = executor.class_obj
                mask_cur = step_state.get("mask")
                s_last = step_state.get("sigma")
                if (
                    mask_cur is not None
                    and s_last is not None
                    and hasattr(bm, "_denoise_mask_values")
                    and getattr(bm, "latent_shapes", None) is not None
                    and len(bm.latent_shapes) >= 2
                    and _whole_clip(kwargs, bm.latent_shapes)
                ):
                    s_val = float(t.flatten()[0].item()) if hasattr(t, "flatten") else float(t)
                    if abs(s_val - s_last) < 1e-3:
                        vals = bm._denoise_mask_values(mask_cur, bm.latent_shapes)
                        kwargs = dict(kwargs)
                        if "denoise_mask" in vals:
                            kwargs["denoise_mask"] = vals["denoise_mask"]
                        else:
                            kwargs.pop("denoise_mask", None)
                        if "audio_denoise_mask" in vals:
                            kwargs["audio_denoise_mask"] = vals["audio_denoise_mask"]
                        else:
                            kwargs.pop("audio_denoise_mask", None)
                return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)

            if hasattr(patched, "remove_wrappers_with_key"):
                patched.remove_wrappers_with_key(pe.WrappersMP.APPLY_MODEL, "mmx_diff_denoise_sync")
            patched.add_wrapper_with_key(pe.WrappersMP.APPLY_MODEL, "mmx_diff_denoise_sync", _apply_model_sync)
            if hasattr(patched, "add_callback_with_key") and hasattr(pe, "CallbacksMP"):
                patched.add_callback_with_key(
                    pe.CallbacksMP.ON_CLEANUP,
                    "mmx_diff_denoise_sync",
                    lambda *a, **kw: step_state.update(mask=None, sigma=None),
                )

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
