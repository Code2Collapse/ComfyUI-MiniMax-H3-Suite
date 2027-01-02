"""P1 — Sigma shift with video/audio ratio lock (distinct from core MiniMaxH3SigmaShift)."""

from __future__ import annotations

import sys
from pathlib import Path

import comfy.model_sampling
from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.sigma_schedule import TRAINED_SHIFT_AUDIO, TRAINED_SHIFT_RATIO, TRAINED_SHIFT_VIDEO, apply_ratio_lock


class MiniMaxH3_SigmaShiftLocked(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_SigmaShiftLocked",
            display_name="H3 Sigma Shift (Ratio Locked)",
            category="MiniMax H3/Sampling",
            description=(
                "Patch ModelSamplingAV with a coherent video/audio shift pair. Unlike core "
                "MiniMaxH3SigmaShift, ratio_lock keeps shift_audio = shift_video / ratio "
                "(default ratio 4 → trained 12/3). Moving shift_video moves shift_audio "
                "unless you disable ratio_lock to dial audio independently."
            ),
            inputs=[
                io.Model.Input(
                    "model",
                    tooltip="MiniMax H3 MODEL. Cloned; its model_sampling is replaced by an AV sampling object with "
                            "the shifts below (the noise scale of the original is kept).",
                ),
                io.Float.Input(
                    "shift_video",
                    default=TRAINED_SHIFT_VIDEO,
                    min=0.01,
                    max=100.0,
                    step=0.01,
                    tooltip="Sigma shift of the video schedule, sigma(t) = shift*t / (1 + (shift-1)*t). Higher keeps "
                            "sigma high for longer. H3 was trained with 12. Also stored in transformer_options for "
                            "other H3 nodes.",
                ),
                io.Float.Input(
                    "shift_audio",
                    default=TRAINED_SHIFT_AUDIO,
                    min=0.01,
                    max=100.0,
                    step=0.01, extra_dict={"c2c_show_if": {"ratio_lock": [False]}},
                    tooltip="Sigma shift of the audio schedule. Used as typed only when ratio_lock is off; with "
                            "ratio_lock on it is replaced by shift_video / ratio. H3 was trained with 3.",
                ),
                io.Boolean.Input("ratio_lock", default=True,
                                 tooltip="On: shift_audio = shift_video / ratio (the report notes when the typed "
                                         "shift_audio was overridden). Off: shift_audio is used as typed."),
                io.Float.Input("ratio", default=TRAINED_SHIFT_RATIO, min=0.1, max=100.0, step=0.01,
                               extra_dict={"c2c_show_if": {"ratio_lock": [True]}},
                               tooltip="Video/audio shift ratio used when ratio_lock is on. Default 4 = the trained "
                                       "12/3 pair."),
                # L9.680, appended last
                io.Combo.Input("step_signal", options=["as loaded", "fp32 (exact)"], default="as loaded", optional=True,
                               tooltip="How exactly H3 is told the noise level of each step. The full bf16 checkpoint "
                                       "rounds it, by up to more than the change from one step to the next. fp32 (exact) "
                                       "removes that rounding for about 1 GB more memory per block while it runs. The "
                                       "pruned checkpoints are exact already. Experimental: not compared in a render yet."),
                # L9.689, appended last
                io.Float.Input("picture_timing", default=0.0, min=-4.0, max=4.0, step=0.05, optional=True,
                               tooltip="Moves the generated picture in time against the reference video, the keyframes "
                                       "and the sound, in frames. Above 0 = the action lands later, below 0 = earlier, "
                                       "0 = off. For lips that run ahead of the plate; in our test shot H3 ran about "
                                       "0.45 frame ahead. The number of frames does not change. Experimental: the "
                                       "effect on lips has not been compared in a render yet."),
                # L9.680, appended last
                io.String.Input("picture_moments", default="", optional=True,
                                tooltip="Which frame of <Video 1> each reference picture shows, one number per picture, "
                                        "for example 120, 120, 45. Give a picture with a closed mouth a frame where the "
                                        "mouth is closed. Empty = H3's own place, just before frame 0: the first frames "
                                        "can then copy the picture's mouth, and in a long clip the last frames can lose "
                                        "the picture. Needs a reference video. Experimental."),
            ],
            outputs=[
                io.Model.Output("model", tooltip="Clone of the model with the patched video/audio sigma shifts. "
                                                 "Wire it to the scheduler/sampler."),
                io.String.Output("report", tooltip="Text: the video and audio shifts applied, any ratio_lock override "
                                                   "of shift_audio, and the ratio when the lock is on."),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        shift_video,
        shift_audio,
        ratio_lock=True,
        ratio=TRAINED_SHIFT_RATIO,
        step_signal="as loaded",
        picture_timing=0.0,
        picture_moments="",
    ) -> io.NodeOutput:
        sv, sa, note = apply_ratio_lock(
            shift_video,
            shift_audio,
            ratio_lock=bool(ratio_lock),
            ratio=float(ratio),
        )
        m = model.clone()

        class ModelSamplingAdvanced(comfy.model_sampling.ModelSamplingAV, comfy.model_sampling.CONST):
            pass

        original = m.get_model_object("model_sampling")
        model_sampling = ModelSamplingAdvanced(model.model.model_config)
        model_sampling.set_parameters(shift=sv, audio_shift=sa)
        if hasattr(original, "noise_scale"):
            model_sampling.set_noise_scale(original.noise_scale)
        m.add_object_patch("model_sampling", model_sampling)

        to = m.model_options["transformer_options"] = m.model_options.get("transformer_options", {}).copy()
        to["minimax_h3_sigma_shift_video"] = sv
        to["minimax_h3_sigma_shift_audio"] = sa

        report = f"H3 sigma shift: video={sv:g}, audio={sa:g}"
        if note:
            report += f"\n{note}"
        if ratio_lock:
            report += f"\nratio_lock active (ratio={float(ratio):g})"
        if str(step_signal).startswith("fp32"):
            from mmx_utils.exact_modulation import apply_exact_modulation
            report += "\n" + apply_exact_modulation(m)
        from mmx_utils.h3_picture_timing import apply as apply_picture_timing
        moved = apply_picture_timing(m, picture_timing, picture_moments)
        if moved:
            report += "\n" + moved
        return io.NodeOutput(m, report)
