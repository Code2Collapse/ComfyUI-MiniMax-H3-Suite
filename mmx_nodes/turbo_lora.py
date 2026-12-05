# Apache License 2.0 — MiniMax-H3 Turbo LoRA reference
# PORTED FROM: comfyui-minimax-h3-turbo :: __init__.py @ 4274783a23afcfdbea3b4876cb79effd6c510785

"""Apply the MiniMax-H3 Turbo LoRA and stash the step contract on the MODEL."""

from __future__ import annotations

import sys
from pathlib import Path

from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.turbo_lora import TURBO_STEP_CONTRACT, apply_turbo_lora, time_row_status

try:
    import folder_paths
except Exception:  # not just ImportError
    folder_paths = None  # type: ignore[assignment]


def _lora_names() -> list[str]:
    if folder_paths is None:
        return []
    try:
        return list(folder_paths.get_filename_list("loras"))
    except Exception:
        return []


class MiniMaxH3_TurboLoRA(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        names = _lora_names() or ["<no loras folder>"]
        return io.Schema(
            node_id="MiniMaxH3_TurboLoRA",
            display_name="H3 Turbo LoRA",
            category="MiniMax H3/Sampling",
            description=(
                "Apply the MiniMax-H3 Turbo LoRA. Stashes step contract "
                f"{TURBO_STEP_CONTRACT} (target/warn/refuse) on "
                "transformer_options for MiniMaxH3_LegalScheduler to enforce — "
                "wire model → LegalScheduler (optional model input) → sampler. "
                "low_vram=ON merges weights (softer on quantized bases); "
                "OFF=bypass (sharper, more VRAM)."
            ),
            inputs=[
                io.Model.Input("model", tooltip="MiniMax H3 MODEL. A pruned H3 base (adaln curves) also needs "
                                                "mmx_utils/h3_silu_temb_grid.safetensors, otherwise an error is raised."),
                io.Combo.Input("lora_name", options=names, default=names[0],
                               tooltip="Turbo LoRA file from models/loras. A missing file (or the '<no loras folder>' "
                                       "placeholder) raises an error."),
                io.Float.Input(
                    "strength",
                    default=1.0,
                    min=-10.0,
                    max=10.0,
                    step=0.01,
                    tooltip="LoRA multiplier applied to every patched layer. 1 = as trained; 0 = no effect; "
                            "negative values subtract the LoRA.",
                ),
                io.Boolean.Input(
                    "low_vram",
                    default=False,
                    tooltip=(
                        "OFF (default): bypass path — sharpest, more peak VRAM. "
                        "ON: merge into weights — lowest VRAM, softer on int8/fp8 bases."
                    ), extra_dict={"c2c_section": "Performance"},
                ),
                io.Boolean.Input(
                    "fix_time_rows",
                    default=False,
                    tooltip=(
                        "Pruned H3 base only. OFF (default): the upstream time-row list - with references, masks "
                        "or prefix windows it has fewer rows than the model, and the LoRA's adaLN (time-modulation) "
                        "update is then skipped on those steps (a log warning says so). ON: the model's own row set "
                        "(refs, video+audio refs, mask levels); if it still differs, the rows are recovered from the "
                        "model's adaln_t_table. Identical output when the counts already match. Experimental: the "
                        "image-quality effect is not measured on a GPU yet."
                    ), extra_dict={"c2c_section": "Advanced"},
                ),
                io.String.Input(
                    "block_strengths",
                    default="",
                    optional=True,
                    tooltip=(
                        "Per-block LoRA strength (H3 DiT blocks 0-49), multiplied with strength. Empty (default) = "
                        "same for every block, identical to before. A preset: all, early, mid, late, no_early, "
                        "no_late, ramp_up, ramp_down. Or entries like '*:0.8, 0-9:0, 40-49:1.2' (later wins). "
                        "Experimental: the image-quality effect is not measured on a GPU yet."
                    ), extra_dict={"c2c_section": "Advanced"},
                ),
            ],
            outputs=[
                io.Model.Output("model", tooltip="Clone of the model with the Turbo LoRA applied and the step "
                                                 "contract (target 4, warn above 8, refuse above 16 steps) stored in "
                                                 "transformer_options. Wire through H3 Legal Scheduler's model input."),
                io.String.Output("report", tooltip="Text: LoRA file, strength, merge/bypass mode, the stored step "
                                                   "contract and the time-row path (a WARNING line when the adaLN "
                                                   "update would be skipped on reference / mask / prefix runs)."),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, model, lora_name, strength=1.0, low_vram=False, fix_time_rows=False,
                           block_strengths="", **_kw):
        base = f"{lora_name}|{strength}|{low_vram}|{fix_time_rows}"
        bs = (block_strengths or "").strip()
        return base if not bs else f"{base}|{bs}"

    @classmethod
    def execute(cls, model, lora_name, strength=1.0, low_vram=False, fix_time_rows=False,
                block_strengths="") -> io.NodeOutput:
        if folder_paths is None:
            raise RuntimeError(
                "MiniMaxH3_TurboLoRA needs ComfyUI folder_paths to resolve LoRA files."
            )
        path = folder_paths.get_full_path("loras", lora_name)
        if not path:      # L9.258: the "<no loras folder>" placeholder or a file that is gone
            raise RuntimeError(f"H3 Turbo LoRA: the LoRA {lora_name!r} was not found in models/loras. Put the LoRA file "
                               "there (or pick one from the list) and run again.")
        patched = apply_turbo_lora(model, path, float(strength), low_vram=bool(low_vram),
                                   fix_time_rows=bool(fix_time_rows), block_strengths=block_strengths or "")
        mode = "merge" if low_vram else "bypass"
        report = (
            f"Turbo LoRA applied: {lora_name!r} strength={strength} mode={mode}\n"
            f"step contract {TURBO_STEP_CONTRACT} stashed on transformer_options — "
            "connect this MODEL to LegalScheduler's optional model input.\n"
            + (f"block_strengths: {block_strengths.strip()}\n" if (block_strengths or "").strip() else "")
            + time_row_status(model.model.diffusion_model, bool(fix_time_rows))
        )
        return io.NodeOutput(patched, report)
