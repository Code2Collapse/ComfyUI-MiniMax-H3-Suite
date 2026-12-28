"""L9.680: the H3 step signal in fp32.

H3 tells every block how noisy the picture is through one vector per timestep (time embedding -> adaln projection).
Core rounds that vector to bf16 and multiplies it in bf16 for the full (unpruned) checkpoints. Measured on the
minimax_h3_ref2va_bf16 weights on a 20 step grid at shift 12: relative error 1.7e-3, which is 15 % (median)
and up to 260 % of the CHANGE of the signal between two neighbouring steps; in fp32 it is 1e-7. The pruned checkpoints
keep a small fp32 curve instead and need nothing. Whether the picture improves is a render question, so it is opt-in.
"""

from __future__ import annotations

import torch


def _projection(proj):
    import comfy.ops

    def forward(t_emb):
        x = t_emb.to(torch.float32)
        if proj.apply_silu:
            x = torch.nn.functional.silu(x)
        with comfy.ops.CastBiasWeightContext(proj.linear, x, offloadable=True) as (weight, bias):
            x = torch.nn.functional.linear(x, weight.to(torch.float32), None if bias is None else bias.to(torch.float32))
        return x.view(x.shape[0] * proj.modalities, proj.expand * proj.hidden).chunk(proj.expand, dim=-1)

    return forward


def apply_exact_modulation(model) -> str:
    """Patch a CLONED H3 model patcher; returns the report line. Core casts each modulation row to the block's dtype
    where it is used (_mod_row), so the attention and the mlp keep running in the model's own dtype."""
    dm = model.get_model_object("diffusion_model")
    blocks = getattr(dm, "blocks", None)
    if blocks is None or not hasattr(dm, "_time_embedding") or not hasattr(getattr(dm, "final_layer", None), "adaln_proj"):
        raise ValueError("H3 step signal in fp32: this is not a MiniMax H3 model.")
    if getattr(dm, "use_adaln_curves", False):
        return "step signal: already fp32 in this (pruned) checkpoint, nothing to change"
    original = dm._time_embedding
    model.add_object_patch("diffusion_model._time_embedding", lambda t, device, dtype: original(t, device, torch.float32))
    for i, block in enumerate(blocks):
        model.add_object_patch(f"diffusion_model.blocks.{i}.adaln_proj.forward", _projection(block.adaln_proj))
    model.add_object_patch("diffusion_model.final_layer.adaln_proj.forward", _projection(dm.final_layer.adaln_proj))
    return f"step signal: fp32 in all {len(blocks)} blocks and the output layer"
