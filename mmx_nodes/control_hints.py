"""N3 — H3 Control Hints (crop-space extractors, no Union loader)."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch

from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.affine_transform import affine_crop_batch
from mmx_utils.canny_torch import canny_torch
from mmx_utils.depth_backends import fit_hints_to_plate
from mmx_utils.device import run_with_cpu_fallback
from mmx_utils.transform_types import H3Transform, H3TransformType

try:
    import comfy.model_management as mm
except Exception:  # not just ImportError: the comfy_kitchen skew raises AttributeError
    mm = None


class MiniMaxH3_ControlHints(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_ControlHints",
            display_name="H3 Control Hints",
            category="MiniMax H3/Spine",
            description=(
                "Produce control hints in CROP space using the exact H3_TRANSFORM from "
                "Track + Crop (same affine_crop_batch as N1 — never re-detect).\n\n"
                "canny: native torch Canny on the plate, warped into crop space.\n"
                "passthrough: warp externally computed plate_hints (depth/pose/HED/MLSD).\n\n"
                # C2C L9.39: this said the hints had no consumer; core has applied them since 0.36
                "Feed the hints to core's Apply MiniMax H3 Fun ControlNet (control_video) or to H3 Mask-Aware "
                "ControlNet (control_video), which also respects the latent mask."
            ),
            inputs=[
                io.Image.Input("plate", tooltip="Full-size PLATE frames the transform was tracked on. Canny runs "
                                                "here before cropping. Hint frames = min(plate frames, transform "
                                                "boxes); a mismatch is warned in the report."),
                H3TransformType.Input("transform", tooltip="H3_TRANSFORM from H3 Track + Crop. Its per-frame boxes "
                                                           "crop the plate-space hints to the H3 canvas, matching "
                                                           "the crops exactly."),
                io.Combo.Input("hint_type", options=["canny", "passthrough"], default="canny",
                               tooltip="canny: torch Canny edges of the plate, then cropped. passthrough: crop the "
                                       "wired plate_hints (any plate-space depth/pose/HED/MLSD image) instead."),
                io.Image.Input(
                    "plate_hints",
                    optional=True,
                    tooltip="Plate-space hints for passthrough mode (depth/pose/HED/MLSD).",
                ),
                io.Float.Input("low_threshold", default=0.1, min=0.0, max=1.0, step=0.01,
                               tooltip="canny: hysteresis low threshold on gradient magnitude normalised to each "
                                       "frame's maximum (0-1). Weak edges above it are kept only when connected "
                                       "to a strong edge.",
                               extra_dict={"c2c_show_if": {"hint_type": ["canny"]}}),
                io.Float.Input("high_threshold", default=0.2, min=0.0, max=1.0, step=0.01,
                               tooltip="canny: hysteresis high threshold (same 0-1 per-frame normalised "
                                       "magnitude). Edges above it are always kept; higher = fewer edges.",
                               extra_dict={"c2c_show_if": {"hint_type": ["canny"]}}),
                io.Float.Input("blur_sigma", default=1.4, min=0.1, max=8.0, step=0.1,
                               tooltip="canny: Gaussian blur sigma in plate pixels applied to the grey image before "
                                       "gradients. Higher = fewer fine/noise edges.",
                               extra_dict={"c2c_show_if": {"hint_type": ["canny"]}}),
            ],
            outputs=[
                io.Image.Output("hints", tooltip="IMAGE batch at the crop canvas size, one per frame: white edges on "
                                                 "black (canny) or the cropped plate_hints. Wire to control_video "
                                                 "of Apply MiniMax H3 Fun ControlNet or H3 Mask-Aware ControlNet."),
                io.String.Output("report", tooltip="Plain-text summary: hint type, crop size, frames, planner mode, "
                                                   "and a warning when plate and transform lengths differ."),
            ],
        )

    @classmethod
    def execute(
        cls,
        plate,
        transform: H3Transform,
        hint_type="canny",
        plate_hints=None,
        low_threshold=0.1,
        high_threshold=0.2,
        blur_sigma=1.4,
    ):
        if plate.ndim == 3:
            plate = plate.unsqueeze(0)
        boxes = list(transform.boxes)
        cw, ch = transform.canvas
        b = min(plate.shape[0], len(boxes))
        # H3-NODES audit 2026-11-14 P1: the hints used to come out shorter than the plate with no word about it.
        # The length is kept (saved workflows), but the report now says so.
        short = ""
        if plate.shape[0] != len(boxes):
            short = (f"WARNING: the plate has {plate.shape[0]} frames but the transform has {len(boxes)} boxes, so "
                     f"only {b} hint frames were made. Downstream frame counts (17k+5) and audio alignment will not "
                     "match the plate: feed the plate the transform was tracked on.\n")

        dev = plate.device
        if mm is not None:
            try:
                dev = mm.get_torch_device()
            except Exception:
                dev = plate.device

        chunk = 8

        def _work(dev):
            hints_out = []
            for c0 in range(0, b, chunk):
                c1 = min(c0 + chunk, b)
                chunk_plate = plate[c0:c1].to(dev)
                chunk_boxes = boxes[c0:c1]

                if hint_type == "passthrough":
                    if plate_hints is None:
                        raise ValueError(
                            "hint_type=passthrough requires plate_hints "
                            "(depth/pose/HED/MLSD in plate space)."
                        )
                    src = plate_hints
                    if src.ndim == 3:
                        src = src.unsqueeze(0)
                    if 1 < src.shape[0] < b:                    # said here: the chunk below only knows its own frames
                        raise ValueError(f"plate_hints has {int(src.shape[0])} frames but the plate has {b}. Make the "
                                         "hints from the same frames as the plate (or give one frame for a still).")
                    src = fit_hints_to_plate(src if src.shape[0] == 1 else src[c0:c1], chunk_plate, "plate_hints").to(dev)
                else:
                    src = canny_torch(
                        chunk_plate,
                        low_threshold=float(low_threshold),
                        high_threshold=float(high_threshold),
                        blur_sigma=float(blur_sigma),
                    )

                warped = affine_crop_batch(src, chunk_boxes, cw, ch)
                hints_out.append(warped.to(plate.dtype))
            return torch.cat(hints_out, dim=0).to(plate.device)

        hints = run_with_cpu_fallback(_work, device=dev, label="MiniMaxH3_ControlHints")
        report = (
            short + f"hint_type={hint_type} crop_space={cw}x{ch} frames={b}\n"
            f"transform planner={transform.planner_mode} (shared affine spine)\n"
            f"wire hints -> control_video of Apply MiniMax H3 Fun ControlNet or H3 Mask-Aware ControlNet"
        )
        return io.NodeOutput(hints, report)
