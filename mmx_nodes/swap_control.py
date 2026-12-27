"""MiniMaxH3_SwapControl — drive a swap from a dupe's performance.

H3 has no face conditioning path. There is no face_images input, no expression
coefficients, nothing face-specific anywhere in `comfy/ldm/minimax/model.py`.
Expression and lip movement can therefore only reach the model through the
CONTROL VIDEO, which the Fun ControlNet-Union accepts as Canny, Depth, HED,
MLSD or Pose.

So the control has to carry the dupe's performance - and the trap is that it
then also carries the dupe's ANATOMY. Draw the dupe's face contour into the
control and the swap comes back with the reference actor's texture on the
dupe's skull.

This node renders only the landmark groups that carry PERFORMANCE - brows,
nose, eyes, mouth - and never the jaw. See mmx_utils/swap_regions.py; there is
no jaw edge table in the codebase to switch on.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.pose_interop import (  # noqa: E402
    describe_source,
    extract_dense_facepoints_620,
    has_face,
    has_pupils,
    pose_keypoint_to_wholebody,
)
from mmx_utils.face_expression import MICRO_TEXTURE_SCALES  # noqa: E402
from mmx_utils.swap_control import (  # noqa: E402
    RENDER_STYLES,
    extract_lip_motion,
    render_swap_control,
    scope_edges,
)
from mmx_utils.swap_mask import build_swap_mask, describe_mask  # noqa: E402
from mmx_utils import output_pruning as OP  # noqa: E402  L9.649
from mmx_utils.swap_regions import FACE, JAW_DROP_MARGIN, MASK_PAD, SWAP_SCOPES, describe  # noqa: E402

try:
    import comfy.model_management as _mm
except Exception:  # noqa: BLE001
    _mm = None

SCOPES = ["face", "lips", "head", "body", "person", "lower_face"]
FACE_SCOPES = ["face", "lips", "head", "person", "lower_face"]

# L9.507: Face Landmarks scores a good face about 0.2 (the model's own error estimate, not a detector score), under the
# 0.3 gate, so nothing at all is drawn. The gate the user set is always obeyed; the node says what it hid and offers
# this value with one click. 0.05 sits just under the lowest score Face Landmarks gives a face it accepts (1 / 17).
FIX_GATE = 0.05


def _face_frames(kps: np.ndarray, gate: float) -> np.ndarray:
    """[T] bool: at least half of the 68 face points are at or above `gate`."""
    return (kps[:, FACE[0]:FACE[1], 2] >= gate).sum(1) >= 34


def _drawn(kps: np.ndarray, edges, gate: float) -> np.ndarray:
    """[T] how many of `edges` pass the gate in each frame."""
    if not edges:
        return np.zeros(kps.shape[0], dtype=int)
    ab = np.array([e for e, _ in edges])
    return ((kps[:, ab[:, 0], 2] >= gate) & (kps[:, ab[:, 1], 2] >= gate)).sum(1)


def _lines_outside_mask(kps: np.ndarray, edges, gate: float, masks: np.ndarray) -> float:
    """0..1: the share of drawn line points where the mask is empty, so the plate is kept there."""
    if not edges:
        return 0.0
    ids = sorted({i for e, _ in edges for i in e})
    h, w = masks.shape[1:3]
    out = total = 0
    for t in range(kps.shape[0]):
        p = kps[t, ids]
        p = p[p[:, 2] >= gate]
        x, y = p[:, 0].round().astype(int), p[:, 1].round().astype(int)
        seen = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        total += int(seen.sum())
        out += int((masks[t, y[seen], x[seen]] <= 0).sum())
    return out / total if total else 0.0


class MiniMaxH3_SwapControl(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3_SwapControl",
            has_intermediate_output=True,  # L9.290: core resends this ui when the node is served from cache
            display_name="H3 Swap Control (face / head / body / lips)",
            category="MiniMax H3/Control",
            description=(
                "Turn a dupe's detected pose into the control video that drives "
                "a swap on H3. H3 has NO face conditioning path - no "
                "face_images, no expression coefficients - so expression and "
                "lip movement can only arrive through the control video.\n\n"
                "The whole face drives it: jaw for head pose and chin drop, "
                "brows and eyes for expression, PUPILS for gaze direction, "
                "mouth for lip movement. The same region is masked, so the "
                "skull shape can still move toward your reference actor while "
                "the dupe's performance comes through.\n\n"
                "That is a real tension, not a solved problem: a strong jaw "
                "control pulls face width toward the dupe. Lower the "
                "ControlNet strength if the head starts taking the dupe's "
                "shape, or turn drive_jaw off to remove the contour from the "
                "control entirely - at the cost of head pose and chin drop.\n\n"
                "Feed the output to the control_video input of H3 Mask-Aware "
                "ControlNet. Any whole-body detector works - SDPose is the "
                "strongest (72.8 AP on COCO-WholeBody against DWPose's ~66, "
                "and better out of domain) - but a BODY-ONLY detector has no "
                "face landmarks at all and cannot drive expression."
            ),
            inputs=[
                io.Custom("POSE_KEYPOINT").Input(
                    "pose_keypoint",
                    tooltip="Whole-body pose from the DUPE - the performance "
                            "you want recreated. Must be a whole-body detector "
                            "(SDPose, DWPose, ViTPose-wholebody): a 17-point "
                            "body model carries no face landmarks, so there is "
                            "nothing to drive the lips with."),
                io.Combo.Input(
                    "swap_scope", options=SCOPES, default="face",
                    tooltip="Which VFX operation this is. face: the whole "
                            "face drives it and the face region is masked. "
                            "lips: mouth and jaw drive it - the chin has to "
                            "drop for the mouth to open - but only the mouth "
                            "is regenerated, so a lip-sync never reshapes the "
                            "chin. head: as face, with hair and skull in the "
                            "mask too. body: body, feet and hands, face left "
                            "alone. person: all of it. lower_face: mouth and "
                            "jaw drive it and the mouth, chin, jaw and lower "
                            "cheeks may all change, with room for the jaw to "
                            "drop (jaw_drop_margin) - the choice for speech "
                            "where the chin must move."),
                io.Int.Input(
                    "width", default=768, min=64, max=8192, step=8,
                    tooltip="Control frame width. Match the generation, or the "
                            "control lands at the wrong scale."),
                io.Int.Input(
                    "height", default=432, min=64, max=8192, step=8,
                    tooltip="Control frame height. Match the generation."),
                io.Float.Input(
                    "confidence_gate", default=0.3, min=0.0, max=1.0, step=0.01,
                    tooltip="Landmarks below this are not drawn. Raise it if a "
                            "flickery detection is making lines twitch between "
                            "frames; lower it if features drop out during fast "
                            "motion. If a face was found but this gate hides its "
                            "lines, the node shows a red warning with a "
                            "one-click fix (0.05)."),
                io.Int.Input(
                    "line_width", default=4, min=1, max=32,
                    tooltip="Body line thickness in pixels.", extra_dict={"c2c_section": "Drawing"}),
                io.Int.Input(
                    "face_line_width", default=0, min=0, max=32,
                    tooltip="Face line thickness. 0 means half the body width, "
                            "which is the useful default: a thick line closes "
                            "the gap between the lips, and the model then "
                            "cannot tell an open mouth from a shut one.",
                            extra_dict={"c2c_section": "Drawing", "c2c_show_if": {"swap_scope": FACE_SCOPES}}),
                io.Boolean.Input(
                    "drive_jaw", default=True, optional=True,
                    tooltip="Draw the dupe's jaw contour into the control. ON "
                            "is usually right: those 17 points carry head POSE "
                            "(which way the head is turned) and the CHIN DROP "
                            "that lets the mouth open, not just skull shape. "
                            "They also carry the dupe's face WIDTH, so if the "
                            "swapped head starts looking like the dupe, lower "
                            "the ControlNet strength before reaching for this. "
                            "OFF removes the contour entirely - the reference "
                            "actor's skull is then unopposed, but a profile "
                            "will read as a front-on face and the mouth cannot "
                            "open as far.",
                            extra_dict={"c2c_section": "Drawing", "c2c_show_if": {"swap_scope": FACE_SCOPES}}),
                io.Boolean.Input(
                    "drive_mouth", default=True, optional=True,
                    tooltip="Draw the dupe's lips into the control. Leave it ON "
                            "when the audio is that dupe's own take, or when "
                            "there is no audio at all - then the lips follow "
                            "the performance. Turn it OFF for a DUB: the mouth "
                            "is still masked, so it is free to change, but "
                            "nothing is telling it the old lip shape and a "
                            "locked audio track decides instead. With it off "
                            "and no audio locked, the lips have nothing driving "
                            "them at all.",
                            extra_dict={"c2c_section": "Drawing", "c2c_show_if": {"swap_scope": FACE_SCOPES}}),
                io.Float.Input(
                    "mask_pad", default=-1.0, min=-1.0, max=2.0, step=0.01,
                    optional=True,
                    tooltip="How far the region mask reaches past the landmark "
                            "hull, as a fraction of the hull's own size. -1 "
                            "uses the per-scope default (head pads furthest, "
                            "because hair has no landmarks to find). Padding "
                            "scales about the hull's centroid, so growing it "
                            "does not move the boundary relative to the face.", extra_dict={"c2c_section": "Mask"}),
                io.Int.Input(
                    "mask_feather", default=0, min=0, max=64, optional=True,
                    tooltip="Soften the mask edge, in pixels. Feather in PIXEL "
                            "space here; the latent reduction downstream is "
                            "where the 32px token grid takes over.", extra_dict={"c2c_section": "Mask"}),
                io.Int.Input(
                    "person_index", default=0, min=0, max=32, optional=True,
                    tooltip="Which detected person is the dupe, when the frame "
                            "holds more than one.", extra_dict={"c2c_section": "Input"}),
                io.Float.Input(
                    "jaw_drop_margin", default=JAW_DROP_MARGIN, min=0.0, max=1.0, step=0.01, optional=True,
                    tooltip="lower_face only: how far below the chin the mask "
                            "reaches, so the jaw can drop. A fraction of the "
                            "distance from the eyes to the chin; 0.25 covers "
                            "normal speech, raise it for shouting.",
                            extra_dict={"c2c_section": "Mask", "c2c_show_if": {"swap_scope": ["lower_face"]}}),
                io.Combo.Input(
                    "render_style", options=list(RENDER_STYLES), default="swap_lines",
                    optional=True,
                    tooltip="swap_lines (saved-workflow default): coloured face polylines. openpose_dots (set on new nodes by the "
                            "front end): resolution-scaled discrete white dots (no jaw wire). "
                            "plate_guided_lips: passes the cropped driving plate (source_video) with zero pitch-black canvas "
                            "darkening so Fun ControlNet-Union 2.0 gets pixel-accurate lip parting/O-shapes/closed-lip folds "
                            "without crushing lifted-black shadows. "
                            "dense_620_mesh / dense_620_plus_micro_texture / speaking_micro_texture / dense_cavity_and_lips / "
                            "vids_normal_cavity: 620-pt / cavity / normal control modes.",
                            extra_dict={"c2c_section": "Drawing"}),
                io.Image.Input(
                    "source_video", optional=True,
                    tooltip="Optional plate frames for dense_620_plus_micro_texture / speaking_micro_texture styles: "
                            "extracts dynamic speaking folds (nasolabial, brow furrows, lip/chin creases) strictly inside "
                            "the face region mask so background never leaks into the ControlNet."),
                io.Float.Input(
                    "micro_texture_strength", default=0.75, min=0.0, max=2.0, step=0.05, optional=True,
                    tooltip="Intensity of dynamic speaking micro-textures extracted from source_video.",
                    extra_dict={"c2c_section": "Drawing", "c2c_show_if": {"render_style": ["dense_620_plus_micro_texture", "speaking_micro_texture"]}}),
                io.Combo.Input(
                    "micro_texture_scale", options=list(MICRO_TEXTURE_SCALES), default=MICRO_TEXTURE_SCALES[0],
                    optional=True,
                    tooltip="Detail scale for speaking micro-textures: speaking folds (VFX DI default), fine pores + creases, or broad expression.",
                    extra_dict={"c2c_section": "Drawing", "c2c_show_if": {"render_style": ["dense_620_plus_micro_texture", "speaking_micro_texture"]}}),
                io.Image.Input(
                    "depth_normal_video", optional=True,
                    tooltip="Optional 3D face normal or depth video (e.g. from GNM / 3DMM / NormalCrafter / DepthAnything) "
                            "for vids_normal_cavity render style. Masked cleanly to the face region and fused with the "
                            "high-contrast inner-mouth cavity so Fun ControlNet-Union receives dense 3D lip/jaw geometry "
                            "without audio or human skin leakage."),
            ],
            outputs=[
                io.Image.Output(display_name="control_video",
                                tooltip="Feed to H3 Mask-Aware ControlNet's "
                                        "control_video."),
                io.Mask.Output(display_name="region_mask",
                               tooltip="The region allowed to change, built "
                                       "from the SAME landmarks as the control "
                                       "so the two cannot drift apart. Send it "
                                       "to H3 Mask To Latent Space (with "
                                       "spatial_method=coverage, and grow it "
                                       "with grow_tokens) and to the "
                                       "ControlNet's pixel-space mask. Masked "
                                       "and driven are NOT the same set: the "
                                       "jaw is both, so head pose comes through "
                                       "while the skull can still move toward "
                                       "your reference, and 'lips' drives the "
                                       "jaw for the chin drop but masks only "
                                       "the mouth, so a lip-sync never reshapes "
                                       "the chin."),
                io.String.Output(display_name="report",
                                 tooltip="Plain-text summary: what the scope drives and masks, the keypoint "
                                         "source, edges drawn out of possible, warnings (no pupils, no face "
                                         "landmarks past the gate), mask coverage and pad."),
                io.Mask.Output(display_name="mouth_mask",
                               tooltip="Tight per-frame pixel mask over the mouth + inner lip cavity + chin-drop zone. "
                                       "Wire directly to H3 Mask-Aware ControlNet (lip_boost_mask), H3 Identity Fusion "
                                       "(expression_mask via Mask To Latent Space), or H3 Differential Denoise "
                                       "(motion_lock_mask) for audio-free pin-to-pin lip lock."),
                io.String.Output(display_name="lip_motion_json",
                                 tooltip="100% video-driven (audio-free) per-frame JSON lip telemetry: aperture (0..1), "
                                         "velocity (0..1), jaw_drop (0..1), and closed[t] flags. Wire directly into "
                                         "H3 Mask-Aware ControlNet and H3 Identity Fusion for dynamic lip-velocity "
                                         "ControlNet boost, OmniSync DS-CFG, and closed-lip lock."),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],  # L9.649: which outputs are wired (never saved)
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        """L9.649: only the wiring; inputs are hashed by core's own cache key as before."""
        return OP.v3_wired_key(cls)

    @classmethod
    def execute(cls, pose_keypoint, swap_scope, width, height, confidence_gate,
                line_width, face_line_width, drive_jaw=True, drive_mouth=True,
                mask_pad=-1.0, mask_feather=0, person_index=0, jaw_drop_margin=JAW_DROP_MARGIN,
                render_style="swap_lines", source_video=None, micro_texture_strength=0.75,
                micro_texture_scale="speaking folds", depth_normal_video=None):
        if swap_scope not in SWAP_SCOPES:
            raise ValueError(
                f"Unknown swap scope {swap_scope!r}. Choose one of: "
                + ", ".join(SCOPES) + ".")

        interrupt_cb = _mm.throw_exception_if_processing_interrupted if _mm is not None else None

        kps, canvas = pose_keypoint_to_wholebody(
            pose_keypoint, person_index=person_index, canvas=None)
        dense_620 = extract_dense_facepoints_620(
            pose_keypoint, person_index=person_index, src_canvas=canvas, dst_canvas=(width, height),
        )

        # The detector's canvas is rarely the generation size; rescale rather
        # than render a skeleton that sits in a corner of the frame.
        sx, sy = width / float(canvas[0]), height / float(canvas[1])
        if abs(sx - 1.0) > 1e-6 or abs(sy - 1.0) > 1e-6:
            kps = kps.copy()
            kps[..., 0] *= sx
            kps[..., 1] *= sy

        edges = scope_edges(swap_scope, drive_jaw=bool(drive_jaw),
                            drive_mouth=bool(drive_mouth))

        # When Face Landmarks embedded 620 dense points with detector-calibrated confidence, use FIX_GATE floor
        # whenever > 50% of face-found frames would be dropped by strict confidence_gate (prevents lip-sync
        # dropout on clips where only 1-2 frames cross 0.50 while the rest sit in 0.15-0.45 model-error scale!).
        has_dense = any(d is not None for d in dense_620)
        found = _face_frames(kps, FIX_GATE)
        found_strict = _face_frames(kps, confidence_gate)
        n_found = int(found.sum())
        n_strict = int(found_strict.sum())
        eff_gate = FIX_GATE if (has_dense and n_found > 0 and n_strict < 0.5 * n_found) else confidence_gate
        if eff_gate < confidence_gate:
            # L9.608 X58: the fallback is for the frames that FAIL the user's gate. Frames that pass it keep that
            # gate: their points under confidence_gate are zeroed, so the 0.05 floor cannot draw them.
            import logging as _logging
            _logging.getLogger(__name__).warning(
                "H3 Swap Control: eff_gate lowered from %.3f to %.3f (%d/%d frames passed strict gate); "
                "inspect lip-sync quality on low-confidence frames.",
                float(confidence_gate), float(eff_gate), n_strict, n_found,
            )
            kps = kps.copy()
            c = kps[found_strict, :, 2]
            kps[found_strict, :, 2] = np.where(c < confidence_gate, 0.0, c)

        masks = build_swap_mask(
            kps, swap_scope, (width, height),
            confidence_gate=eff_gate,
            pad=None if mask_pad < 0 else float(mask_pad),
            feather=int(mask_feather),
            jaw_drop=float(jaw_drop_margin),
            interrupt_cb=interrupt_cb,
        )

        src_np = None
        if source_video is not None:
            sv = source_video if source_video.ndim == 4 else source_video.unsqueeze(0)
            src_np = sv[..., :3].detach().float().cpu().numpy()

        dn_np = None
        if depth_normal_video is not None:
            dv = depth_normal_video if depth_normal_video.ndim == 4 else depth_normal_video.unsqueeze(0)
            dn_np = dv[..., :3].detach().float().cpu().numpy()

        frames = render_swap_control(
            kps, swap_scope, (width, height),
            confidence_gate=eff_gate,
            line_width=int(line_width),
            face_line_width=int(face_line_width) or None,
            drive_jaw=bool(drive_jaw),
            drive_mouth=bool(drive_mouth),
            render_style=str(render_style or "swap_lines"),
            dense_620=dense_620 if has_dense else None,
            source_video=src_np,
            region_masks=masks,
            micro_texture_strength=float(micro_texture_strength),
            micro_texture_scale=str(micro_texture_scale or "speaking folds"),
            depth_normal_video=dn_np,
            interrupt_cb=interrupt_cb,
        )

        mouth_masks = build_swap_mask(
            kps, "lips", (width, height),
            confidence_gate=eff_gate,
            pad=0.35,
            feather=max(int(mask_feather), 4),
            jaw_drop=0.0,
            interrupt_cb=interrupt_cb,
        )
        lip_motion = extract_lip_motion(kps, confidence_gate=eff_gate)
        lip_motion_str = json.dumps(lip_motion, separators=(",", ":"))

        possible = len(edges) * max(1, frames.shape[0])
        drawn = int(_drawn(kps, edges, eff_gate).sum())

        lines = [
            describe(swap_scope, drive_jaw=bool(drive_jaw),
                     drive_mouth=bool(drive_mouth)),
            "",
            describe_source(kps, (width, height), eff_gate),
            f"Drew {drawn} of {possible} possible edges.",
        ]
        n = frames.shape[0]
        face_edges = [e for e in edges if FACE[0] <= e[0][0] < FACE[1]]
        face_drawn = _drawn(kps, face_edges, eff_gate) > 0
        missed = int((found & ~face_drawn).sum()) if face_edges else 0
        outside = _lines_outside_mask(kps, face_edges, eff_gate, masks)
        if missed and eff_gate < confidence_gate:
            lines.append(
                f"WARNING: the face was found in {int(found.sum())} of {n} frame(s), but {missed} of them have no "
                f"face lines even at the dense-landmark fallback gate {eff_gate:.2f} (applied to the frames under "
                f"confidence_gate {confidence_gate:.2f}).")
        elif missed:
            lines.append(
                f"WARNING: the face was found in {int(found.sum())} of {n} frame(s), but {missed} of them have no "
                f"face lines: their points are under confidence_gate {confidence_gate:.2f}. Set confidence_gate to "
                f"{FIX_GATE:.2f} to draw them, or set strength_pose_confidence_mode to 'detector style' on Face "
                "Landmarks, which scores good faces about 0.2 by default.")
        if outside >= 0.2:
            lines.append(
                f"NOTE: {100 * outside:.0f}% of the drawn face line points lie outside the mask. H3 keeps the plate "
                "there, so those lines cannot move anything."
                + (" Choose swap_scope lower_face if the chin must move." if swap_scope == "lips" and drive_jaw else ""))
        # the same gate the lines were drawn with, or the warnings describe another picture
        if swap_scope in ("face", "head", "person") and not has_pupils(
                kps, eff_gate):
            lines.append(
                "No pupils in this pose: eye DIRECTION will not be driven. The "
                "eyes still blink and squint from the lid contours, but they "
                "will not look where the dupe looks. Pupils need an "
                "OpenPose-family face detection (70 face points, not 68).")
        if swap_scope in FACE_SCOPES and not has_face(
                kps, eff_gate):
            lines.append(
                "WARNING: this scope needs face landmarks and none passed the "
                "gate, so nothing will drive the expression. Check the "
                "detector is whole-body, or lower confidence_gate.")

        lines.append("")
        lines.append(describe_mask(masks, swap_scope))
        used_pad = MASK_PAD[swap_scope] if mask_pad < 0 else mask_pad
        lines.append(
            f"Mask pad {used_pad:.2f} of the hull, scaled about its "
            "centroid so the boundary does not move relative to the face.")
        if swap_scope == "lower_face":
            lines.append(
                f"Jaw room: the mask reaches {jaw_drop_margin:.2f} of the eye-to-chin distance below the chin.")
        # Downsample lip aperture strip to <= 120 points for lightweight UI timeline plotting
        ap_all = lip_motion["aperture"]
        cl_all = lip_motion["closed"]
        step_ui = max(1, len(ap_all) // 120) if ap_all else 1
        lines.append(
            f"Video lip motion (audio-free): {lip_motion['valid_frames']}/{n} valid frames, "
            f"{lip_motion['closed_frames']} closed-lip, peak aperture {lip_motion['peak_aperture']:.2f}.")
        status = {"scope": swap_scope, "frames": n, "found": int(found.sum()), "drawn": int(face_drawn.sum()),
                  "missed": missed, "gate": round(float(confidence_gate), 3), "fix_gate": FIX_GATE,
                  "outside": round(outside, 3), "eff_gate": round(float(eff_gate), 3),
                  "render_style": str(render_style or "swap_lines"),
                  "lip_aperture": ap_all[::step_ui], "lip_closed": cl_all[::step_ui],
                  "closed_frames": lip_motion["closed_frames"], "peak_aperture": lip_motion["peak_aperture"]}

        return OP.v3_prune(io.NodeOutput(  # L9.649: unwired tensor outputs -> placeholders (ui untouched)
            torch.from_numpy(np.ascontiguousarray(frames)),
            torch.from_numpy(np.ascontiguousarray(masks)),
            "\n".join(lines),
            torch.from_numpy(np.ascontiguousarray(mouth_masks)),
            lip_motion_str,
            ui={"c2c_swap_status": [status]}), OP.v3_need(cls, n_outputs=5))


NODE_LIST = [MiniMaxH3_SwapControl]
