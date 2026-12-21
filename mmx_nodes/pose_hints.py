"""N8 — Strongest pose hints (plate detect → crop warp)."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

from comfy_api.latest import io


_c2c_mm = None  # L9.525: comfy.model_management after the first check; False = no ComfyUI (import tried only once)


def _c2c_interrupt_check():
    """L9.525: raise ComfyUI's InterruptProcessingException when Stop was pressed; no-op outside ComfyUI."""
    global _c2c_mm
    if _c2c_mm is None:
        try:
            import comfy.model_management as _m
        except Exception:  # noqa: BLE001 - stand-alone / tests without ComfyUI
            _m = False
        _c2c_mm = _m
    if _c2c_mm is not False:
        _c2c_mm.throw_exception_if_processing_interrupted()


_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.affine_transform import affine_crop_batch
from mmx_utils.device import run_with_cpu_fallback
from mmx_utils.keypoint_spine import (
    coverage_fraction,
    fill_keypoint_gaps,
    keypoints_to_json,
    render_pose_hints,
    smooth_keypoints_one_euro,
    warp_keypoints_to_crop,
)
from mmx_utils.transform_types import H3Transform, H3TransformType
from mmx_utils.vitpose_plate import VitPoseUnavailableError, detect_keypoints_plate

try:
    import comfy.model_management as mm
except Exception:  # not just ImportError: the comfy_kitchen skew raises AttributeError
    mm = None


class MiniMaxH3_StrongestPose(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_StrongestPose",
            display_name="H3 Strongest Pose",
            category="MiniMax H3/Control",
            description=(
                "Detect pose in PLATE space (ViTPose-H wholebody when available), then warp "
                "hints to crop space via the N1 H3_TRANSFORM — never detect in crop space "
                "(INVARIANT 10). Includes feet/ankles for ground-contact shots."
            ),
            inputs=[
                io.Image.Input("images", tooltip="Full-size PLATE frames (the clip given to H3 Track + Crop). Pose "
                                                 "is detected here, never on the crops. Frames used = min(images, "
                                                 "transform frames)."),
                H3TransformType.Input("transform", tooltip="H3_TRANSFORM from H3 Track + Crop. Its per-frame boxes "
                                                           "map plate keypoints / hints into crop canvas pixels."),
                io.Combo.Input(
                    "mode",
                    options=["inhouse_vitpose", "passthrough"],
                    default="inhouse_vitpose",
                    tooltip="inhouse_vitpose: YOLO + ViTPose-H wholebody (ONNX, CPU) on the plate; needs "
                            "models/detection/vitpose_h_wholebody_model.onnx (+ yolov10m.onnx). passthrough: "
                            "crop the wired passthrough_hints with the transform instead (no keypoints).",
                ),
                io.Image.Input(
                    "passthrough_hints",
                    optional=True,
                    tooltip="Plate-space pose/depth hints when mode=passthrough.",
                ),
                io.Float.Input("confidence", default=0.3, min=0.0, max=1.0, step=0.01,
                               tooltip="inhouse_vitpose: keypoints below this ViTPose score get confidence 0, are "
                                       "not drawn, and do not count toward coverage. Higher = fewer, surer "
                                       "joints.",
                               extra_dict={"c2c_show_if": {"mode": ["inhouse_vitpose"]}}),
                io.Boolean.Input("temporal_smooth", default=True,
                                 tooltip="inhouse_vitpose: One Euro filter (24 fps, min_cutoff 1.0, beta 0.05) on "
                                         "each keypoint's x/y over time, in plate space, before warping to the crop.",
                                 extra_dict={"c2c_show_if": {"mode": ["inhouse_vitpose"]}}),
                io.Int.Input("gap_fill", default=3, min=0, max=30,
                             tooltip="inhouse_vitpose: longest low-confidence gap (frames, between two confident "
                                     "detections) whose x/y is interpolated; a longer gap keeps the detector's "
                                     "own x/y. 0 = interpolate every gap. Filled points keep their low score, so "
                                     "they are not drawn; this changes keypoints_json, not the hints image.",
                             extra_dict={"c2c_show_if": {"mode": ["inhouse_vitpose"]}}),
            ],
            outputs=[
                io.Image.Output("hints", tooltip="IMAGE batch at the crop canvas size, one per frame: white 1 px "
                                                 "skeleton lines (arms, torso, legs, ankles/feet) on black; "
                                                 "passthrough = the wired hints cropped."),
                io.String.Output("keypoints_json", tooltip='JSON {"format":"minimax_h3_keypoints_v1","frames":[{'
                                                           '"keypoints":[{"x","y","c"}...]}]}: 133 COCO-WholeBody '
                                                           'points per frame in crop canvas pixels; all c=0 in '
                                                           'passthrough.'),
                io.Float.Output("coverage", tooltip="0-1 share of frames with a usable pose: ViTPose = at least "
                                                    "17 keypoints above confidence; passthrough = a hint pixel "
                                                    "left inside the crop."),
                io.String.Output("report", tooltip="Plain-text summary: detector/model note, mode, coverage, "
                                                   "settings, crop size, frame count, planner mode."),
            ],
        )

    @classmethod
    def execute(
        cls,
        images,
        transform: H3Transform,
        mode="inhouse_vitpose",
        passthrough_hints=None,
        confidence=0.3,
        temporal_smooth=True,
        gap_fill=3,
    ) -> io.NodeOutput:
        if images.ndim == 3:
            images = images.unsqueeze(0)
        boxes = list(transform.boxes)
        cw, ch = transform.canvas
        b = min(images.shape[0], len(boxes))

        dev = images.device
        if mm is not None:
            try:
                dev = mm.get_torch_device()
            except Exception:
                dev = images.device

        chunk = 4

        def _work(device: torch.device) -> tuple[torch.Tensor, str, float, str]:
            if mode == "passthrough":
                if passthrough_hints is None:
                    raise ValueError(
                        "mode=passthrough requires passthrough_hints in plate space."
                    )
                src = passthrough_hints
                if src.ndim == 3:
                    src = src.unsqueeze(0)
                hints_chunks = []
                for c0 in range(0, b, chunk):
                    _c2c_interrupt_check()  # L9.525 Stop button
                    c1 = min(c0 + chunk, b)
                    warped = affine_crop_batch(
                        src[c0:c1].to(device),
                        boxes[c0:c1],
                        cw,
                        ch,
                    )
                    hints_chunks.append(warped)
                hints = torch.cat(hints_chunks, dim=0)
                # C2C L9.39: coverage was a flat 1.0 here. Measured instead: the share of frames whose warped
                # hint still has something drawn in the crop (a hint drawn outside the box is gone after the warp).
                drawn = hints.flatten(1).amax(dim=1) > (2.0 / 255.0)
                cov = float(drawn.float().mean()) if b else 0.0
                # Passthrough hints carry no keypoints: confidence 0 everywhere = "none detected" for consumers.
                kjson = keypoints_to_json(
                    np.zeros((b, 133, 3), dtype=np.float32)
                )
                return hints, kjson, cov, (
                    f"passthrough plate hints warped to crop space ({int(drawn.sum())}/{b} frames carry a hint "
                    "inside the crop); no keypoints in this mode - use the ViTPose mode when a node downstream "
                    "needs them")

            try:
                kps_plate, det_note = detect_keypoints_plate(
                    images[:b],
                    confidence=float(confidence),
                )
            except VitPoseUnavailableError as exc:
                raise ValueError(str(exc)) from exc

            kps_plate = fill_keypoint_gaps(
                kps_plate,
                confidence_gate=float(confidence),
                max_gap=int(gap_fill),
            )
            kps_plate = smooth_keypoints_one_euro(
                kps_plate,
                confidence_gate=float(confidence),
                enabled=bool(temporal_smooth),
                max_gap=int(gap_fill),
            )
            kps_crop = warp_keypoints_to_crop(kps_plate, boxes[:b], (cw, ch))
            hints = render_pose_hints(kps_crop, (cw, ch), confidence_gate=float(confidence))
            cov = coverage_fraction(kps_plate, confidence_gate=float(confidence))
            kjson = keypoints_to_json(kps_crop)
            return hints.to(images.dtype), kjson, cov, det_note

        hints, kjson, cov, note = run_with_cpu_fallback(
            _work, device=dev, label="MiniMaxH3_StrongestPose"
        )
        report = (
            f"{note}\n"
            f"mode={mode} coverage={cov:.3f} confidence_gate={confidence} "
            f"smooth={temporal_smooth} gap_fill={gap_fill}\n"
            f"crop={transform.canvas[0]}x{transform.canvas[1]} frames={b} "
            f"planner={transform.planner_mode} (shared transform spine)"
        )
        return io.NodeOutput(hints.to(images.device), kjson, float(cov), report)
