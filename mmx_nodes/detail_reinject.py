"""N6 — H3 Detail Reinject (texture transfer inside mask)."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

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

from mmx_utils.detail_follow import follow_frame
from mmx_utils.device import run_with_cpu_fallback
from mmx_utils.frequency import detail_reinject_frame
from mmx_utils.pose_interop import pose_keypoint_to_wholebody
from mmx_utils.swap_regions import FACE

ALIGN_NONE, ALIGN_FLOW, ALIGN_POINTS = "none (as before)", "optical flow", "landmarks"
ALIGN = [ALIGN_NONE, ALIGN_FLOW, ALIGN_POINTS]


def _face_points(pose, which, h, w, frames):
    """POSE_KEYPOINT -> per frame [68,2] px of a w x h picture, or None where no face was found."""
    if pose is None:
        raise ValueError(
            f"H3 Detail Reinject: align = landmarks needs {which}_pose. Run Face Landmarks on the {which} frames and "
            "connect its pose_keypoint here, or set align to 'optical flow', which needs no points.")
    kps, canvas = pose_keypoint_to_wholebody(pose)
    if kps.shape[0] not in (1, frames) and kps.shape[0] < frames:
        raise ValueError(
            f"H3 Detail Reinject: {which}_pose has {kps.shape[0]} frames but {frames} are needed. Run Face Landmarks "
            f"on the same {which} frames you connect here.")
    face = kps[:, FACE[0]:FACE[1]]
    xy = face[..., :2] * [w / float(canvas[0]), h / float(canvas[1])]
    out = [xy[t] if (face[t, :, 2] > 0).all() else None for t in range(len(xy))]
    return out * frames if len(out) == 1 else out[:frames]

try:
    import comfy.model_management as mm
except Exception:  # not just ImportError: the comfy_kitchen skew raises AttributeError
    mm = None


class MiniMaxH3_DetailReinject(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_DetailReinject",
            display_name="H3 Detail Reinject",
            category="MiniMax H3/Spine",
            description=(
                "Transfer plate micro-texture onto the regenerated region so the texture seam "
                "dies even when geometry is perfect.\n\n"
                "Frequency separation: the region keeps the generated image's own low band (lighting, colour) "
                "and takes the plate's fine detail.\n"
                "divide: blur(generated) * plate/(blur(plate)+eps) (lighting-invariant).\n"
                "subtract: blur(generated) + (plate - blur(plate)).\n"
                "An unchanged region comes back unchanged.\n\n"
                "Mask-limited with strength 0–1. Exterior pixels are the generated image "
                "(mask=0 outside region).\n\n"
                "align moves the plate's folds and skin detail along with the face, for a generated jaw or "
                "head that does not sit exactly where the plate's does. Same actor only: it carries the plate "
                "actor's own wrinkles. Measured on source clips and on two H3 renders of one clip (README)."
            ),
            inputs=[
                io.Image.Input("plate", tooltip="Original frames whose fine detail (high band: image minus its "
                                                "blur) is transferred. Same size and frame order as generated."),
                io.Image.Input("generated", tooltip="Regenerated frames (e.g. H3 Stitch Back output). Their low "
                                                    "band (blurred lighting/colour) is kept; outside the mask they "
                                                    "pass through. Frames = min(plate, generated)."),
                io.Mask.Input("mask", optional=True,
                              tooltip="Where detail is transferred: 1 = full transfer, 0 = generated unchanged; "
                                      "resized bilinearly to the frame, last frame reused if short. Not wired = "
                                      "the whole frame."),
                io.Combo.Input("mode", options=["divide", "subtract"], default="divide",
                               tooltip="divide: blur(generated) * plate / (blur(plate) + eps), detail as a ratio. "
                                       "subtract: blur(generated) + (plate - blur(plate)), detail as an offset. "
                                       "Identical inputs return unchanged in both."),
                io.Combo.Input("blur_method", options=["Gaussian", "Box"], default="Gaussian",
                               tooltip="Low-pass filter that splits low and high bands: Gaussian or Box (flat "
                                       "average), both with blur_radius.",
                               extra_dict={"c2c_section": "Filter"}),
                io.Int.Input("blur_radius", default=8, min=1, max=64,
                             tooltip="Blur radius in pixels. Detail finer than this comes from the plate; "
                                     "coarser structure stays from generated. Larger = more plate structure "
                                     "transferred."),
                io.Float.Input("strength", default=1.0, min=0.0, max=1.0, step=0.01,
                               tooltip="0-1 mix from generated (0) to the full reinjected result (1) inside the "
                                       "mask."),
                io.Float.Input("eps", default=1e-4, min=1e-6, max=1e-2, step=1e-5,
                               tooltip="divide mode: added to |blur(plate)| before dividing, to keep near-black "
                                       "areas from blowing up. Larger = weaker detail in very dark regions.",
                               extra_dict={"c2c_section": "Filter", "c2c_show_if": {"mode": ["divide"]}}),
                io.Combo.Input("align", options=ALIGN, default=ALIGN_NONE, optional=True,
                               tooltip="none: detail is copied at the same pixel (as before). optical flow: the plate "
                                       "is first moved onto the generated face; the best choice when the jaw or head "
                                       "moved. landmarks: the same with the face points of plate_pose and "
                                       "generated_pose. Where the two pictures do not show the same thing - an open "
                                       "mouth, a covered area - the generated picture is kept. Same actor only. "
                                       "Tested on source clips and on two H3 renders of one clip. Needs OpenCV."),
                io.Custom("POSE_KEYPOINT").Input(
                    "plate_pose", optional=True,
                    tooltip="Only for align = landmarks: pose_keypoint of Face Landmarks run on the plate frames."),
                io.Custom("POSE_KEYPOINT").Input(
                    "generated_pose", optional=True,
                    tooltip="Only for align = landmarks: pose_keypoint of Face Landmarks run on the generated frames."),
            ],
            outputs=[
                io.Image.Output("images", tooltip="IMAGE batch (RGB, not clamped), one frame per input pair: "
                                                  "generated with the plate's fine detail inside the mask."),
                io.String.Output("report", tooltip="Plain-text summary: mode, strength, blur radius, frame count."),
            ],
        )

    @classmethod
    def execute(
        cls,
        plate,
        generated,
        mask=None,
        mode="divide",
        blur_method="Gaussian",
        blur_radius=8,
        strength=1.0,
        eps=1e-4,
        align=ALIGN_NONE,
        plate_pose=None,
        generated_pose=None,
    ):
        if plate.ndim == 3:
            plate = plate.unsqueeze(0)
        if generated.ndim == 3:
            generated = generated.unsqueeze(0)
        b = min(plate.shape[0], generated.shape[0])

        dev = plate.device
        if mm is not None:
            try:
                dev = mm.get_torch_device()
            except Exception:
                dev = plate.device

        chunk = 4
        followed: dict[int, dict] = {}
        if align not in ALIGN:
            raise ValueError(f"H3 Detail Reinject: unknown align {align!r}. Choose one of: {', '.join(ALIGN)}.")
        plate_pts = gen_pts = None
        if align == ALIGN_POINTS:
            plate_pts = _face_points(plate_pose, "plate", *plate.shape[1:3], b)
            gen_pts = _face_points(generated_pose, "generated", *generated.shape[1:3], b)

        def _work(dev):
            out_frames = []
            for c0 in range(0, b, chunk):
                c1 = min(c0 + chunk, b)
                for i in range(c0, c1):
                    _c2c_interrupt_check()  # L9.525 Stop button
                    m = None
                    if mask is not None:
                        m_in = mask.unsqueeze(0) if mask.ndim == 2 else mask
                        m = m_in[min(i, m_in.shape[0] - 1)].to(dev)
                    src = plate[i]
                    if align != ALIGN_NONE:
                        src, m, followed[i] = follow_frame(
                            src, generated[i], m, None if plate_pts is None else (plate_pts[i], gen_pts[i]))
                        m = m.to(dev)
                    frame = detail_reinject_frame(
                        src.to(dev),
                        generated[i].to(dev),
                        m,
                        mode=mode,
                        radius=int(blur_radius),
                        method=blur_method,
                        strength=float(strength),
                        eps=float(eps),
                    )
                    out_frames.append(frame.unsqueeze(0))
            return torch.cat(out_frames, dim=0).to(plate.device, plate.dtype)

        out = run_with_cpu_fallback(_work, device=dev, label="MiniMaxH3_DetailReinject")
        report = (
            f"detail_reinject mode={mode} strength={strength} radius={blur_radius}\n"
            f"frames={b} chunk_size={chunk} (per-frame MB budget)"
        )
        if align != ALIGN_NONE:
            used = [f["used"] for f in followed.values()]
            low = sum(u < 0.5 for u in used)
            report += (
                f"\nalign = {align}: moved the plate {sum(f['moved_px'] for f in followed.values()) / max(1, b):.1f} px on "
                f"average; detail used on {100.0 * sum(used) / max(1, b):.0f}% of the masked area (the rest kept the "
                "generated picture: covered, uncovered or different there).")
            lost = sum(bool(f.get("no_face")) for f in followed.values())
            if lost:
                report += f"\nNo face points in {lost} of {b} frame(s): the generated picture was kept there."
            if low > lost:
                report += (f"\nIn {low - lost} of {b} frame(s) less than half of the area matched the plate. Check that plate "
                           "and generated have the same frame order and the same actor.")
        return io.NodeOutput(out, report)
