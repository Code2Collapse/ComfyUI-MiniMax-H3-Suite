"""P11 — Accelerator conflict guard (inline MODEL passthrough)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.sampling_guard import (  # noqa: E402
    accelerator_notes,
    attention_hook_warnings,
    check_accelerator_conflicts,
    infer_total_blocks,
)


class MiniMaxH3_AcceleratorConflict(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_AcceleratorConflict",
            display_name="DEPR · H3 Accelerator Conflict Guard",
            category="MiniMax H3/DEPR/QC",
            is_deprecated=True,
            description=(
                "Replaced by H3 QC, mode 'before: model patches'. "
                "Fail loud before sampling if incompatible H3 accelerators are stacked "
                "(EasyCache + Block Cache, Spectrum + Block Cache, another node on a cached block). "
                "Passes MODEL through on success so it can sit inline: "
                "N4 → ProtectedLayer → this → SigmaShift → …"
            ),
            inputs=[io.Model.Input("model", tooltip="H3 MODEL after all acceleration nodes. Its model_options are "
                                                    "checked for conflicting stacks (Block Cache with Spectrum or "
                                                    "EasyCache, EasyCache with LazyCache, First-Block Cache with "
                                                    "another cache, a node that overwrote Block Cache's blocks); a conflict raises an error. "
                                                    "Warns, without stopping, when Model Sparse Attention or a later "
                                                    "Model Attention Backend switches off H3 Identity Fusion, TARA, "
                                                    "NegPiP or TST.")],
            outputs=[
                io.Model.Output("model", tooltip="The input MODEL, unchanged (same object), when no conflict was "
                                                 "found. Continue the chain from here."),
                io.String.Output("report", tooltip="One line confirming that no conflicting cache or dit-patch stack "
                                                   "was detected, plus notes. Starts with WARNING when another "
                                                   "node switches a Suite attention node off."),
            ],
        )

    @classmethod
    def execute(cls, model) -> io.NodeOutput:
        total = infer_total_blocks(model)
        opts = model.model_options if hasattr(model, "model_options") else {}
        wrappers = getattr(model, "wrappers", None)          # ModelPatcher.add_wrapper_with_key stores here
        check_accelerator_conflicts(opts, total_blocks=total, wrappers=wrappers)
        report = "H3 accelerator graph OK — no conflicting cache or dit-patch stacks detected."
        notes = accelerator_notes(opts, wrappers=wrappers)
        if notes:
            report += " Notes: " + " ".join(notes)
        warnings = attention_hook_warnings(opts, wrappers=wrappers)
        if warnings:
            for w in warnings:
                logging.getLogger(__name__).warning("MiniMax H3: %s", w)
            report = "\n".join(warnings + [report])
        return io.NodeOutput(model, report)
