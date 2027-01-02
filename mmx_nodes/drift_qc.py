"""N11 — Exterior drift QC (RAFT-small on CPU).

UI payload note: the heatmap goes out through `ui.PreviewImage`, which writes to the
temp folder (`FolderType.temp`, prefix `ComfyUI_temp_` — comfy_api/latest/_ui.py:395-400)
and is cleared by `cleanup_temp()` on startup and shutdown (main.py:531, main.py:614).
It is therefore a NATIVE node preview, not a saved artefact, and it accumulates nothing.

The W4 drift-curve widget deliberately IGNORES it: the curve is plotted from the
`mmx_drift` key of the same UI payload. Wiring W4 to the heatmap would duplicate a
preview ComfyUI already renders for free. Only the first frame is sent, because
PreviewImage writes one PNG per batch frame; the IMAGE socket keeps the full batch.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from comfy_api.latest import io, ui

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.device import run_with_cpu_fallback
from mmx_utils.optical_flow import release_raft
from mmx_utils.drift_qc import (
    drift_per_frame_json,
    measure_exterior_drift,
    placement_report,
    subject_placement,
)

try:
    import comfy.model_management as mm
except Exception:  # not just ImportError: the comfy_kitchen skew raises AttributeError
    mm = None


class MiniMaxH3_DriftQC(io.ComfyNode):
    """Measure spatial drift of the UNEDITED region between plate and edited output.

    CALIBRATION (measured on this box, RAFT-small, supersample=2, synthetic shifts):

        frame size   injected   reported   error
             16 px      1.0        1.0114   0.011
             32 px      1.0        1.0019   0.002
             48 px      1.0        0.8670   0.133
            192 px      0.0        0.0231   0.023
            192 px      0.5        0.3770   0.123
            192 px      1.0        0.8209   0.179
            192 px      2.0        2.0207   0.021
            256 px      1.0        0.8213   0.179

    KNOWN BIAS, not a bug: RAFT-small UNDER-reports around 1 px by roughly 0.18 px at
    native crop sizes. The noise floor at zero shift is ~0.02-0.04 px. Keep
    `threshold_px` at or above 0.25 so the gate sits above noise floor + bias; a
    tighter threshold measures the estimator, not the pipeline.

    Without supersampling the bias is far worse (192 px: 1.0 -> 0.7285, err 0.272;
    2.0 -> 1.6848, err 0.315) — i.e. outside the gate. See utils/drift_qc.py for why
    the supersample is explicit rather than an accident of frame size.
    """
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_DriftQC",
            has_intermediate_output=True,  # L9.290: core resends this ui when the node is served from cache
            display_name="DEPR · H3 Drift QC",
            category="MiniMax H3/DEPR/QC",
            is_deprecated=True,
            description=(
                "Replaced by H3 QC, mode 'picture: background drift' or 'picture: lip sync'. "
                "Measure pixel displacement OUTSIDE the edit mask only (RAFT-small, CPU). "
                "Calibration gate: synthetic shifts 0/0.5/1/2 px should read within ±0.25 px."
            ),
            inputs=[
                io.Image.Input("original", tooltip="The source plate frames; compared frame by frame with 'edited' "
                                                   "(the shorter batch sets the frame count)."),
                io.Image.Input("edited", tooltip="The edited / generated frames, same size as 'original'."),
                io.Mask.Input("edit_mask", tooltip="MASK, 1 = edited region (ignored); drift is averaged over the "
                                                   "pixels outside it. One mask or one per frame."),
                io.Float.Input("threshold_px", default=2.0, min=0.0, max=64.0, step=0.1,
                               tooltip="Pass limit in pixels for the PEAK per-frame mean exterior drift (RAFT-small "
                                       "flow magnitude). Keep >= 0.25: below that it measures the estimator's noise "
                                       "and bias."),
                # A16, appended: where the SUBJECT ended up, not only whether the background moved
                io.Mask.Input("source_subject_mask", optional=True,
                              tooltip="Mask of the subject in the SOURCE frames (optional). With the output's "
                                      "subject mask it measures where the new subject sits against the old one."),
                io.Mask.Input("output_subject_mask", optional=True,
                              tooltip="Mask of the subject in the EDITED frames, from any segmenter run on them "
                                      "(e.g. the same points / prompt as the source mask)."),
                io.BoundingBox.Input("bboxes", optional=True, force_input=True,
                                     tooltip="Optional crop boxes (Subject Crop) when the masks are crop-sized: the "
                                             "placement is then also given in original-plate pixels."),
                # VFX-Supervisor audio-free Google GNM v4.0 Lip-Sync QC (Nuke 50/50 Merge + Guide Lines + LipLMD + OpenXR-68)
                io.Boolean.Input("gnm_lipsync_qc", default=False, optional=True,
                                 tooltip="Run Google GNM v4.0 audio-free lip-sync QC (LipLMD, Mouth Aperture & Velocity, "
                                         "68-channel OpenXR jaw/seal/funnel correlations, bilabial contact) and output "
                                         "a Nuke-style 50/50 Merge + Plate Hairlines + Cyan/Magenta lip contour overlay "
                                         "in drift_heatmap."),
                io.String.Input("gnm_models_dir", default="", optional=True,
                                tooltip="Directory containing Google GNM v4.0 (gnm_head.npz + tflite/gmr_head). "
                                        "Empty = auto-resolve via ComfyUI models/gnm/v4_0 (with /mnt/data fallback)."),
            ],
            outputs=[
                io.String.Output("drift_per_frame", tooltip="JSON {\"drift_px\": [...]}: mean flow magnitude in "
                                                            "pixels outside the edit mask, one value per frame."),
                io.Image.Output("drift_heatmap", tooltip="IMAGE batch, one per frame: flow magnitude in pixels "
                                                         "(grey, not normalised; 0 inside the edit mask)."),
                io.Boolean.Output("passed", tooltip="True when the peak per-frame drift is <= threshold_px."),
                io.String.Output("report", tooltip="Text: peak drift, threshold, frame count, PASS / FAIL (starts "
                                                   "with 'FAILED' on failure), plus subject placement when the "
                                                   "subject masks are wired."),
                io.String.Output("placement_json",
                                 tooltip="Subject placement per frame and summary (empty when the subject masks "
                                         "are not wired)."),
            ],
        )

    @classmethod
    def execute(cls, original, edited, edit_mask, threshold_px=2.0, source_subject_mask=None,
                output_subject_mask=None, bboxes=None, gnm_lipsync_qc=False,
                gnm_models_dir="") -> io.NodeOutput:
        return cls.measure(original, edited, edit_mask, threshold_px, source_subject_mask, output_subject_mask,
                           bboxes, gnm_lipsync_qc, gnm_models_dir)

    @classmethod
    def measure(cls, original, edited, edit_mask, threshold_px=2.0, source_subject_mask=None,
                output_subject_mask=None, bboxes=None, gnm_lipsync_qc=False, gnm_models_dir="",
                view=None, details=None) -> io.NodeOutput:
        """The node's work. ``view`` (H3 QC, scene-linear clips): frame -> 0..1 picture for RAFT; ``details`` (H3 QC): see
        measure_exterior_drift. None = as always."""
        dev = original.device
        if mm is not None:
            try:
                dev = mm.get_torch_device()
            except Exception:
                dev = original.device

        def _work(device: torch.device) -> tuple:
            if details is not None:
                details.clear()             # a second try on the CPU starts again
            result = measure_exterior_drift(
                original,
                edited,
                edit_mask,
                threshold_px=float(threshold_px),
                raft_size="small",
                view=view,
                details=details,
                device=device,              # one pair of frames there at a time, not the clips
            )
            return result

        try:
            result = run_with_cpu_fallback(_work, device=dev, label="MiniMaxH3_DriftQC")
        finally:
            # L9.648: do not keep RAFT (and its allocator pool) resident on the GPU after the node ends.
            if release_raft() and mm is not None:
                try:
                    mm.soft_empty_cache()
                except Exception:
                    pass
        report = result.report
        if not result.passed:
            report = "FAILED — " + report
        heatmap = result.drift_heatmap.to(original.device, original.dtype)
        peak_px = max(result.drift_per_frame) if result.drift_per_frame else 0.0
        peak_frame = (
            result.drift_per_frame.index(peak_px) if result.drift_per_frame else -1
        )
        drift_ui_json = json.dumps(
            {
                "drift_px": result.drift_per_frame,
                "passed": bool(result.passed),
                "threshold_px": float(threshold_px),
                "peak_px": float(peak_px),
                "peak_frame": int(peak_frame),
            },
            separators=(",", ":"),
        )
        placement_json = ""
        if source_subject_mask is not None and output_subject_mask is not None:
            scale = _plate_scale(bboxes, source_subject_mask)
            placement = subject_placement(source_subject_mask.cpu(), output_subject_mask.cpu(), plate_scale=scale)
            report = report + "\n" + placement_report(placement)
            placement_json = json.dumps(placement, separators=(",", ":"))
        if bool(gnm_lipsync_qc):
            from mmx_utils.gnm_v4_lip_proxy import default_gnm_dir, evaluate_gnm_lipsync_qc

            pl_np = original[..., :3].detach().float().cpu().numpy()
            ed_np = edited[..., :3].detach().float().cpu().numpy()
            merge_np, lip_metrics, lip_rep = evaluate_gnm_lipsync_qc(
                pl_np, ed_np, gnm_dir=str(gnm_models_dir or default_gnm_dir())
            )
            heatmap = torch.from_numpy(np.ascontiguousarray(merge_np)).to(original.device, original.dtype)
            report = report + "\n" + lip_rep
            if placement_json:
                merged_p = json.loads(placement_json)
                merged_p["gnm_lipsync_qc"] = lip_metrics
                placement_json = json.dumps(merged_p, separators=(",", ":"))
            else:
                placement_json = json.dumps({"gnm_lipsync_qc": lip_metrics}, separators=(",", ":"))
        heatmap_ui = ui.PreviewImage(heatmap[:1], cls=cls).as_dict()
        return io.NodeOutput(
            drift_per_frame_json(result.drift_per_frame),
            heatmap,
            bool(result.passed),
            report,
            placement_json,
            ui={**heatmap_ui, "mmx_drift": [drift_ui_json]},
        )


def _plate_scale(bboxes, mask):
    """(sx, sy) crop-mask px -> plate px from the first Subject Crop box; None without one."""
    box = None
    if isinstance(bboxes, dict):
        box = bboxes
    elif isinstance(bboxes, list) and bboxes:
        first = bboxes[0]
        box = first[0] if isinstance(first, list) and first else (first if isinstance(first, dict) else None)
    if not box:
        return None
    try:
        return float(box["width"]) / float(mask.shape[-1]), float(box["height"]) / float(mask.shape[-2])
    except (KeyError, TypeError, ZeroDivisionError):
        return None
