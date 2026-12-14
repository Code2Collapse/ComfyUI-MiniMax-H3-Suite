"""Offline Hybrid HDR LoRA extraction from ComfyUI (GPU box)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.h3_hybrid_extract import extract_hybrid_lora

try:
    import folder_paths
    import comfy.model_management as mm
except Exception:  # noqa: BLE001
    folder_paths = None  # type: ignore[assignment]
    mm = None


def _checkpoint_names() -> list[str]:
    if folder_paths is None:
        return ["<no checkpoints>"]
    names: list[str] = []
    for folder in ("diffusion_models", "unet"):
        try:
            names.extend(folder_paths.get_filename_list(folder))
        except Exception:
            continue
    return sorted(set(names)) or ["<no checkpoints>"]


def _resolve_checkpoint(combo_name: str, path_override: str) -> str:
    override = (path_override or "").strip()
    if override:
        if not os.path.isfile(override):
            raise FileNotFoundError(f"Checkpoint not found: {override!r}")
        return override
    if folder_paths is None:
        raise RuntimeError("MiniMaxH3_HybridExtract needs ComfyUI folder_paths.")
    for folder in ("diffusion_models", "unet"):
        try:
            full = folder_paths.get_full_path(folder, combo_name)
        except Exception:
            full = None
        if full and os.path.isfile(full):
            return full
    raise FileNotFoundError(f"Checkpoint {combo_name!r} not found in diffusion_models or unet")


def _resolve_device(choice: str) -> str:
    if choice == "cpu":
        return "cpu"
    if choice == "cuda":
        return "cuda"
    if mm is not None:
        try:
            dev = mm.get_torch_device()
            return str(dev).split(":")[0] if ":" in str(dev) else str(dev)
        except Exception:
            pass
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _loras_dir() -> Path:
    if folder_paths is None:
        raise RuntimeError("MiniMaxH3_HybridExtract needs ComfyUI folder_paths.")
    return Path(folder_paths.get_folder_paths("loras")[0])


class MiniMaxH3_HybridExtract(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        ckpt_names = _checkpoint_names()
        return io.Schema(
            node_id="MiniMaxH3_HybridExtract",
            display_name="H3 Hybrid HDR Extract",
            category="MiniMax H3/Sampling",
            description=(
                "Extract the Hybrid HDR LoRA from matched Ref2VA / FL2VA / Singularity checkpoints (a "
                "checkpoint-delta experiment: the residual is not proven to be HDR-only). The source weights are "
                "read one at a time, but the extracted factors stay in memory until the file is written: up to "
                "about 2.4 GB at rank 256 on full H3, plus about 5.5 GB while the largest layer is processed "
                "(measured at reduced scale, extrapolated). All three checkpoints must be the same H3 variant. "
                "Saves into the loras folder with a .report.json beside it."
            ),
            inputs=[
                io.Combo.Input("ref_name", options=ckpt_names, default=ckpt_names[0],
                               tooltip="R: the Ref2VA checkpoint (diffusion_models / unet), the base every delta is "
                                       "taken from (S-R, F-R). Ignored when ref_path is set."),
                io.String.Input(
                    "ref_path",
                    default="",
                    tooltip="Optional full path override (use for GGUF in unet/).",
                    extra_dict={"c2c_section": "Paths"},
                ),
                io.Combo.Input("fl_name", options=ckpt_names, default=ckpt_names[0],
                               tooltip="F: the FL2VA checkpoint; its delta F-R is projected out of S-R when "
                                       "fl_projection is on. Ignored when fl_path is set."),
                io.String.Input("fl_path", default="", tooltip="Optional full file path of the FL2VA checkpoint; "
                                                               "overrides fl_name (use for GGUF in unet/).",
                                extra_dict={"c2c_section": "Paths"}),
                io.Combo.Input("sing_name", options=ckpt_names, default=ckpt_names[0],
                               tooltip="S: the Singularity checkpoint; the extracted residual starts from S-R. "
                                       "Ignored when sing_path is set."),
                io.String.Input("sing_path", default="", tooltip="Optional full file path of the Singularity "
                                                                 "checkpoint; overrides sing_name (use for GGUF in "
                                                                 "unet/).",
                                extra_dict={"c2c_section": "Paths"}),
                io.Int.Input("rank", default=256, min=8, max=512,
                             tooltip="Maximum LoRA rank per layer (SVD of the residual); layers may keep fewer "
                                     "singular values when the noise edge cuts them. Higher = larger file and more "
                                     "RAM while extracting."),
                io.Boolean.Input(
                    "fl_projection",
                    default=True,
                    tooltip="ON: H = (S-R) - a(F-R). OFF: H = S-R plain delta.",
                ),
                io.Int.Input("block_start", default=25, min=0, max=49,
                             tooltip="First DiT block (inclusive) whose weights are extracted; must be <= block_end.",
                             extra_dict={"c2c_section": "Blocks"}),
                io.Int.Input("block_end", default=49, min=0, max=49,
                             tooltip="Last DiT block (inclusive) whose weights are extracted; blocks outside the "
                                     "range are skipped.",
                             extra_dict={"c2c_section": "Blocks"}),
                io.Float.Input(
                    "edge_margin",
                    default=1.1,
                    min=1.0,
                    max=3.0,
                    step=0.05,
                    tooltip=(
                        "Marchenko-Pastur edge multiplier when quantisation noise floor is known "
                        "(int8/bf16/fp16). Singular values above edge are kept."
                    ), extra_dict={"c2c_section": "Blocks"},
                ),
                io.Combo.Input(
                    "device",
                    options=["auto", "cpu", "cuda"],
                    default="auto", extra_dict={"c2c_section": "Performance"},
                    tooltip="Where the checkpoint tensors are read and the SVD runs. auto = ComfyUI's torch device "
                            "(else CUDA if available, else CPU).",
                ),
                io.String.Input(
                    "output_name",
                    default="h3_hybrid_hdr.safetensors",
                    tooltip="Filename written into the first loras folder.",
                ),
                io.Boolean.Input(
                    "include_global_parameters",
                    default=True,
                    optional=True,
                    tooltip="Also extract weights that belong to no DiT block (embeddings, refiner, output heads). "
                            "On = the previous behaviour: the block range never filtered them.",
                            extra_dict={"c2c_section": "Blocks"},
                ),
                io.Boolean.Input(
                    "full_hash",
                    default=False,
                    optional=True,
                    tooltip="Hash the whole source checkpoints for the provenance report (slow on 30+ GB files). "
                            "Off: the first MiB is hashed.", extra_dict={"c2c_section": "Output"},
                ),
            ],
            outputs=[
                io.String.Output("lora_name", tooltip="File name of the written .safetensors LoRA in the first loras "
                                                      "folder (a .report.json sits beside it)."),
                io.String.Output("report", tooltip="Markdown report: sources, variant, coverage, memory, rank, "
                                                   "projection, block range, emitted / noise-only tensors and a "
                                                   "per-block SVD table."),
            ],
        )

    @classmethod
    def execute(
        cls,
        ref_name,
        ref_path="",
        fl_name=None,
        fl_path="",
        sing_name=None,
        sing_path="",
        rank=256,
        fl_projection=True,
        block_start=25,
        block_end=49,
        edge_margin=1.1,
        device="auto",
        output_name="h3_hybrid_hdr.safetensors",
        include_global_parameters=True,
        full_hash=False,
        **_ignored,
    ) -> io.NodeOutput:
        if int(block_start) > int(block_end):
            raise ValueError("block_start must be <= block_end")

        ref = _resolve_checkpoint(ref_name, ref_path)
        fl = _resolve_checkpoint(fl_name, fl_path)
        sing = _resolve_checkpoint(sing_name, sing_path)

        out_name = (output_name or "h3_hybrid_hdr.safetensors").strip()
        if not out_name.endswith(".safetensors"):
            out_name += ".safetensors"
        base = Path(_loras_dir()).resolve()
        out_path = (base / out_name).resolve()
        if base not in out_path.parents:                         # L9.447: an absolute path or ../ wrote anywhere
            raise ValueError(f"output_name {output_name!r} points outside the loras folder ({base}) - give a name, or "
                             "a sub-folder inside it.")
        dev = _resolve_device(device)

        pbar_holder: dict = {"pbar": None}

        def progress_init(total: int):
            try:
                import comfy.utils as cu

                pbar_holder["pbar"] = cu.ProgressBar(max(1, total))
            except Exception:
                pbar_holder["pbar"] = None

        def progress_cb():
            if pbar_holder["pbar"] is not None:
                pbar_holder["pbar"].update(1)

        def interrupt_check():
            if mm is not None:
                mm.throw_exception_if_processing_interrupted()

        summary = extract_hybrid_lora(
            ref,
            fl,
            sing,
            str(out_path),
            rank=int(rank),
            no_fl_projection=not bool(fl_projection),
            block_start=int(block_start),
            block_end=int(block_end),
            edge_margin=float(edge_margin),
            device=dev,
            progress_cb=progress_cb,
            progress_init=progress_init,
            interrupt_check=interrupt_check,
            include_global_parameters=bool(include_global_parameters),
            full_hash=bool(full_hash),
        )
        return io.NodeOutput(out_name, summary["markdown"])
