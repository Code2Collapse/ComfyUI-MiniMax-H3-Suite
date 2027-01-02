"""P10 — Protected DiT layer guard (inline MODEL passthrough)."""

from __future__ import annotations

import sys
from pathlib import Path

from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.sampling_guard import check_protected_layers, infer_total_blocks


class MiniMaxH3_ProtectedLayerGuard(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_ProtectedLayerGuard",
            display_name="DEPR · H3 Protected Layer Guard",
            category="MiniMax H3/DEPR/QC",
            is_deprecated=True,
            description=(
                "Replaced by H3 QC, mode 'before: model patches'. "
                "Refuse sampling if patches_replace hijacks protected DiT blocks "
                "(block 0, last block, Union injection blocks 10/20/30/40) or FinalLayer / "
                "norm_out / proj_out / audio_proj_out. Official Block Cache T8 hooks on "
                "block 0 and the last block are allowed. Passes MODEL through on success."
            ),
            inputs=[io.Model.Input("model", tooltip="H3 MODEL to check. Raises an error if a patches_replace entry "
                                                    "replaces a protected DiT block (0, last, Union blocks 10/20/30/40) "
                                                    "or the final-layer paths; Block Cache T8 hooks are allowed.")],
            outputs=[
                io.Model.Output("model", tooltip="The input MODEL, unchanged (same object), when no protected layer "
                                                 "is patched. Continue the chain from here."),
                io.String.Output("report", tooltip="One line with the DiT block count and confirmation that no "
                                                   "protected block or final-layer path is patched."),
            ],
        )

    @classmethod
    def execute(cls, model) -> io.NodeOutput:
        total = infer_total_blocks(model)
        opts = model.model_options if hasattr(model, "model_options") else {}
        op = getattr(model, "object_patches", None)
        check_protected_layers(opts, total_blocks=total, object_patches=op)
        report = (
            f"H3 protected layers OK — {total} DiT blocks; no illegal patches on "
            "block 0, last block, Union blocks, or FinalLayer paths."
        )
        return io.NodeOutput(model, report)
