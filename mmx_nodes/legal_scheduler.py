"""P3 — Legal H3 scheduler validation (sigmas passthrough)."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch

from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.sigma_schedule import (
    DENOISE_LADDERS,
    infer_schedule,
    trained_denoise_ladder,
    validate_h3_sigmas,
    validate_turbo_step_contract,
)
from mmx_utils.turbo_lora import read_turbo_step_contract


class MiniMaxH3_LegalScheduler(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_LegalScheduler",
            display_name="H3 Legal Scheduler",
            category="MiniMax H3/Sampling",
            description=(
                "Validate a sigma schedule for H3 sampling. Rejects SplitSigmas / bong_tangent. "
                "Warns on non-simple schedulers and partial denoise. When optional model is wired "
                "from MiniMaxH3_TurboLoRA, enforces the turbo step contract (4/8/16). "
                "Passes sigmas through unchanged when legal (unless denoise_ladder rebuilds a partial-denoise "
                "tail from the distilled model's trained ladder). "
                "Wire BasicScheduler sigmas → this → SamplerCustomAdvanced."
            ),
            inputs=[
                io.Sigmas.Input(
                    "sigmas",
                    tooltip="Sigma schedule to check (e.g. from BasicScheduler). Must be 1-D, finite, in [0, 1], "
                            "strictly decreasing and end at 0; a split schedule (non-zero last sigma) is refused.",
                ),
                io.Model.Input(
                    "model",
                    optional=True,
                    tooltip="Wire from TurboLoRA to enforce minimax_h3_turbo_step_contract.",
                ),
                io.Combo.Input(
                    "scheduler",
                    options=["simple", "sgm_uniform", "karras", "exponential", "beta"],
                    default="simple",
                    tooltip="Scheduler that made the sigmas, for the report only: anything but simple adds an "
                            "OFF-CONTRACT note. When model is connected, the scheduler measured from the sigmas is "
                            "used instead.",
                ),
                io.Float.Input("denoise", default=1.0, min=0.0, max=1.0, step=0.01,
                               tooltip="Denoise that made the sigmas, for the report only: below 1 adds a partial "
                                       "denoise note. When model is connected, the denoise measured from the sigmas "
                                       "is used instead."),
                io.Combo.Input(
                    "denoise_ladder",
                    optional=True,
                    options=list(DENOISE_LADDERS),
                    default="stock",
                    tooltip="Partial denoise with a distilled (turbo) model. stock (default): the input sigmas, "
                            "unchanged. trained: keep the start sigma, then only the sigmas of the trained ladder "
                            "(simple, trained_steps) below it - BasicScheduler at denoise < 1 otherwise samples "
                            "sigmas the LoRA never saw (over-sharp grain). trained_snap: start on the largest trained "
                            "sigma at or below the start (slightly less denoise, every step trained). Needs model. "
                            "Full-denoise sigmas are never changed. Experimental: not measured on a GPU yet.",
                    extra_dict={"c2c_section": "Turbo"},
                ),
                io.Int.Input(
                    "trained_steps",
                    optional=True,
                    default=8,
                    min=2,
                    max=16,
                    step=1,
                    tooltip="Steps of the full-denoise ladder the distilled model was tuned on (H3 Turbo: 4-8; 8 "
                            "gives the denser ladder). The partial-denoise tail is cut from this ladder.",
                    extra_dict={"c2c_section": "Turbo",
                                "c2c_show_if": {"denoise_ladder": ["trained", "trained_snap"]}},
                ),
                io.Boolean.Input(
                    "video_only",
                    optional=True,
                    default=False,
                    tooltip="Enable when audio is silent/kept untouched (audio_mode='keep') so non-simple "
                            "schedulers log a note instead of an audio A/B warning.",
                    extra_dict={"c2c_section": "Audio"},
                ),
            ],
            outputs=[
                io.Sigmas.Output("sigmas", tooltip="The input sigmas, unchanged, when they are legal (the node "
                                                   "raises an error otherwise); with denoise_ladder trained / "
                                                   "trained_snap a partial-denoise tail is rebuilt from the trained "
                                                   "ladder. Wire to SamplerCustomAdvanced."),
                io.String.Output("report", tooltip="Text: how scheduler/denoise were determined, 'H3 sigma schedule OK' "
                                                   "plus any warnings, and turbo step-contract notes when a Turbo "
                                                   "LoRA model is connected."),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, sigmas, model=None, scheduler="simple", denoise=1.0, denoise_ladder="stock",
                           trained_steps=8, video_only=False):
        if isinstance(sigmas, torch.Tensor):
            raw = sigmas.detach().cpu().numpy().tobytes()
        else:
            raw = str(sigmas).encode()
        return hashlib.md5(raw).hexdigest() + f"|{scheduler}|{denoise}|{denoise_ladder}|{trained_steps}|{bool(video_only)}"

    @classmethod
    def execute(cls, sigmas, model=None, scheduler="simple", denoise=1.0, denoise_ladder="stock",
                trained_steps=8, video_only=False) -> io.NodeOutput:
        t = sigmas if isinstance(sigmas, torch.Tensor) else torch.tensor(sigmas, dtype=torch.float32)
        # C2C L9.39: measure what made these sigmas when the model is wired, instead of trusting the widgets
        measured = None
        if model is not None:
            try:
                measured = infer_schedule(model.get_model_object("model_sampling"), t)
            except Exception:  # noqa: BLE001 - a model without model_sampling: keep the widgets
                measured = None
        if measured is not None:
            m_sched, m_denoise = measured
            note = (f"measured: these sigmas are the '{m_sched}' schedule at denoise {m_denoise:.3f} "
                    f"({len(t) - 1} steps)")
            if m_sched != scheduler or abs(m_denoise - float(denoise)) > 1e-3:
                note += f" - the widgets said '{scheduler}' / {float(denoise):.3f}; the measured values are checked"
            scheduler, denoise = m_sched, m_denoise
        elif model is not None:
            note = "measured: these sigmas match no core scheduler on this model (a custom curve) - widgets used"
        else:
            note = "scheduler / denoise taken from the widgets (connect the model to measure them from the sigmas)"
        ladder_note = ""
        if denoise_ladder != "stock":
            if model is None:
                raise ValueError(
                    f"H3 Legal Scheduler: denoise_ladder={denoise_ladder!r} needs the model input (the trained ladder "
                    "is computed from its model_sampling). Connect the MODEL from H3 Turbo LoRA, or set "
                    "denoise_ladder to stock.")
            import comfy.samplers
            trained = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple",
                                                      int(trained_steps))
            t, ladder_note = trained_denoise_ladder(t, trained, denoise_ladder)
        ok, report = validate_h3_sigmas(t, scheduler=scheduler, denoise=denoise, video_only=bool(video_only))
        report = note + "\n" + report
        if ladder_note:
            report += "\n" + ladder_note
        extra: list[str] = []
        contract = read_turbo_step_contract(model)
        if contract is not None:
            tok, turbo_notes = validate_turbo_step_contract(t, contract)
            extra.extend(turbo_notes)
            if not tok:
                ok = False
        if extra:
            report = report + "\n" + "\n".join(extra)
        if not ok:
            raise ValueError(report)
        return io.NodeOutput(t, report)
