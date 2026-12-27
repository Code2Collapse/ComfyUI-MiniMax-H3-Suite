"""MiniMaxH3_RefMotionProxy — 32-bit landmark-warped reference motion proxy for pin-to-pin 0-offset H3 lipsync."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.pose_interop import max_people, pose_keypoint_to_wholebody  # noqa: E402
from mmx_utils.ref_motion_proxy import build_ref_motion_proxy  # noqa: E402

try:
    import comfy.model_management as _mm
except Exception:  # noqa: BLE001
    _mm = None


class MiniMaxH3_RefMotionProxy(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_RefMotionProxy",
            display_name="H3 Ref Motion Proxy (0-Offset Lipsync)",
            category="MiniMax H3/Replace",
            description=(
                "Warps an approved hero reference frame (e.g. creature muzzle, prosthetic, or swapped face) "
                "onto every frame of a driving plate in 32-bit float using Delaunay facial-landmark triangulation, "
                "while preserving the driving plate's real inner oral cavity & teeth strictly inside the open lip "
                "contour.\n\n"
                "Wire proxy_video into H3 Source AV Latent (images) and inner_mouth_mask into H3 Differential "
                "Denoise (motion_lock_mask): MiniMax H3 anchors 100% 0-frame-offset lip timing and expression "
                "intensity WITHOUT reverting the replacement anatomy back to the source actor — and runs 2-3x "
                "faster when <Video 1> is no longer needed."
            ),
            inputs=[
                io.Image.Input("plate_video", tooltip="Cropped driving video frames [T, H, W, 3]."),
                io.Image.Input("ref_image", tooltip="Hero reference frame [1, H, W, 3] aligned to the crop."),
                io.Mask.Input("mask", tooltip="Per-frame replacement mask [T, H, W] (1 = warp ref, 0 = keep plate)."),
                io.Custom("POSE_KEYPOINT").Input(
                    "plate_pose",
                    optional=True,
                    tooltip="Per-frame whole-body/face POSE_KEYPOINT from Face Landmarks on plate_video "
                            "(only required when proxy_engine='landmarks_2d'; Google GNM v4.0 engines solve 3D "
                            "head/lips/teeth directly from plate_video!).",
                ),
                io.Custom("POSE_KEYPOINT").Input(
                    "ref_pose",
                    optional=True,
                    tooltip="Optional POSE_KEYPOINT on ref_image. When omitted, uses plate_pose[ref_frame_index] "
                            "(exact when ref_image is painted over frame ref_frame_index).",
                ),
                io.Int.Input("ref_frame_index", default=0, min=0, max=10000, step=1, optional=True,
                             tooltip="Anchor frame in plate_pose used when ref_pose is not connected."),
                io.Boolean.Input("keep_inner_mouth", default=True, optional=True,
                                 tooltip="Preserve the driving plate's real oral cavity & teeth strictly inside the "
                                         "inner-lip polygon (60..67) whenever the mouth opens, sealing shut cleanly "
                                         "when the mouth closes."),
                io.Float.Input("inner_mouth_expand_px", default=2.5, min=-12.0, max=16.0, step=0.5, optional=True,
                               tooltip="Expand (+) or shrink (-) the inner oral cavity cutout in pixels."),
                io.Float.Input("inner_mouth_feather_px", default=2.0, min=0.0, max=24.0, step=0.5, optional=True,
                               tooltip="32-bit float feather between warped reference lips and inner oral cavity."),
                io.Float.Input("mask_feather_px", default=8.0, min=0.0, max=64.0, step=1.0, optional=True,
                               tooltip="32-bit float outer seam feather blending the warped reference into the plate."),
                io.Float.Input("match_plate_exposure", default=0.35, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="Gentle per-frame luminance tracking from the driving plate."),
                io.Int.Input("person_index", default=0, min=0, max=16, step=1, optional=True,
                             tooltip="Face/person index inside POSE_KEYPOINT."),
                io.Float.Input("flow_refine_strength", default=0.0, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="Dense drift-free DIS optical-flow residual refinement (0.0 = landmarks only; "
                                       "0.75-0.95 transfers subtle O-mouth pursing, asymmetric snarls, and cheek folds "
                                       "missed by 68 coarse landmarks)."),
                io.Boolean.Input("photometric_cavity_lock", default=False, optional=True,
                                 tooltip="Combine inner-lip landmarks (60..67) with photometric teeth & dark oral-cavity "
                                         "detection strictly inside the outer lip boundary (48..59). Fixes bearded actors "
                                         "where landmark trackers collapse subtle open-mouth slits."),
                # Google GNM v4.0 3D facial capture driving engines (appended last for 100% backward compatibility)
                io.Combo.Input(
                    "proxy_engine",
                    options=["landmarks_2d", "gnm_v4_3d_uv", "gnm_v4_3d_clay", "gnm_v4_studio_blue", "gnm_v4_studio_blue_cutout"],
                    default="landmarks_2d",
                    optional=True,
                    tooltip="landmarks_2d = classic 68-landmark Delaunay warp (backward-compatible default). "
                            "gnm_v4_3d_uv = Google GNM v4.0 17,821-vertex 3D head + lips + teeth + tongue capture "
                            "with per-pixel smooth ref_image STMap warp (ANY resolution 1K-4K, creatures/simians/humans, "
                            "ZERO LoRA needed!). "
                            "gnm_v4_3d_clay = shaded GNM 3D mouth overlay. "
                            "gnm_v4_studio_blue = exact ComfyUI-MFM gnm_studio blue mesh on black (for FaceMotion v1.0 LoRA). "
                            "gnm_v4_studio_blue_cutout = head-cutout over plate + gnm_studio mesh (for FaceMotion head swaps).",
                ),
                io.String.Input(
                    "gnm_models_dir",
                    default="",
                    optional=True,
                    tooltip="Directory containing Google GNM v4.0 (gnm_head.npz + tflite/gmr_head/model.tflite). "
                            "Empty = auto-resolve via ComfyUI models/gnm/v4_0 (with /mnt/data fallback).",
                ),
            ],
            outputs=[
                io.Image.Output(display_name="proxy_video",
                                tooltip="32-bit float landmark-warped proxy video -> H3 Source AV Latent (images)."),
                io.Mask.Output(display_name="inner_mouth_mask",
                               tooltip="Per-frame inner oral cavity mask -> H3 Differential Denoise (motion_lock_mask)."),
                io.String.Output(display_name="report", tooltip="Summary of warped frames, landmarks, and mouth openings."),
            ],
        )

    @classmethod
    def execute(
        cls,
        plate_video: torch.Tensor,
        ref_image: torch.Tensor,
        mask: torch.Tensor,
        plate_pose=None,
        ref_pose=None,
        ref_frame_index: int = 0,
        keep_inner_mouth: bool = True,
        inner_mouth_expand_px: float = 2.5,
        inner_mouth_feather_px: float = 2.0,
        mask_feather_px: float = 8.0,
        match_plate_exposure: float = 0.35,
        person_index: int = 0,
        flow_refine_strength: float = 0.0,
        photometric_cavity_lock: bool = False,
        proxy_engine: str = "landmarks_2d",
        gnm_models_dir: str = "",
    ) -> io.NodeOutput:
        plate_np = plate_video[..., :3].detach().float().cpu().numpy()
        t_len, h, w = int(plate_np.shape[0]), int(plate_np.shape[1]), int(plate_np.shape[2])

        ref_t = ref_image[0] if ref_image.ndim == 4 else ref_image
        ref_np = ref_t[..., :3].detach().float().cpu().numpy()

        m = mask.detach().float().cpu()
        if m.ndim == 2:
            m = m[None].expand(t_len, -1, -1)
        elif m.shape[0] == 1 and t_len > 1:
            m = m.expand(t_len, -1, -1)
        elif 0 < m.shape[0] < t_len:
            m = torch.cat([m, m[-1:].expand(t_len - m.shape[0], -1, -1)], dim=0)
        if tuple(m.shape[1:3]) != (h, w):
            m = torch.nn.functional.interpolate(
                m.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False
            ).squeeze(1)
        mask_np = m[:t_len].numpy()

        interrupt_cb = _mm.throw_exception_if_processing_interrupted if _mm is not None else None
        eng = str(proxy_engine or "landmarks_2d")
        if eng in ("gnm_v4_3d_uv", "gnm_v4_3d_clay", "gnm_v4_studio_blue", "gnm_v4_studio_blue_cutout"):
            from mmx_utils.gnm_v4_lip_proxy import build_gnm_v4_lip_proxy, default_gnm_dir

            proxy_np, inner_np, stats = build_gnm_v4_lip_proxy(
                plate_np,
                ref_np if eng == "gnm_v4_3d_uv" else None,
                mask_np,
                mode=eng,
                gnm_dir=str(gnm_models_dir or default_gnm_dir()),
                ref_frame_index=int(ref_frame_index),
                mask_feather_px=float(mask_feather_px),
                keep_inner_mouth=bool(keep_inner_mouth),
                inner_mouth_expand_px=float(inner_mouth_expand_px),
                inner_mouth_feather_px=float(inner_mouth_feather_px),
                match_plate_exposure=float(match_plate_exposure),
                flow_refine_strength=float(flow_refine_strength),
                interrupt_cb=interrupt_cb,
            )
            report = (
                f"H3 Ref Motion Proxy (Google GNM v4.0 3D — {eng}): {stats['frames']} frames ({w}x{h}), "
                f"{stats['triangles']} Z-occluded 3D mouth/head triangles, "
                f"{stats['open_frames']} open-mouth frames (peak inner opening {stats['peak_open_px']:.1f} px)."
            )
            return io.NodeOutput(
                torch.from_numpy(np.ascontiguousarray(proxy_np)),
                torch.from_numpy(np.ascontiguousarray(inner_np)),
                report,
            )

        if plate_pose is None:
            raise ValueError("H3 Ref Motion Proxy: plate_pose is required when proxy_engine='landmarks_2d' "
                             "(or switch proxy_engine to 'gnm_v4_3d_uv' / 'gnm_v4_3d_clay').")

        kps, canvas = pose_keypoint_to_wholebody(plate_pose, person_index=int(person_index), canvas=None)
        sx, sy = w / float(canvas[0]), h / float(canvas[1])
        if abs(sx - 1.0) > 1e-6 or abs(sy - 1.0) > 1e-6:
            kps = kps.copy()
            kps[..., 0] *= sx
            kps[..., 1] *= sy
        if kps.shape[0] < t_len:
            pad = np.repeat(kps[-1:], t_len - kps.shape[0], axis=0)
            kps = np.concatenate([kps, pad], axis=0)
        kps = kps[:t_len]

        ref_kps = None
        if ref_pose is not None:
            # person_index counts the people in the PLATE; a reference picture usually shows one person only.
            ref_person = 0 if max_people(ref_pose) == 1 else int(person_index)
            rk, rc = pose_keypoint_to_wholebody(ref_pose, person_index=ref_person, canvas=None)
            rsx, rsy = w / float(rc[0]), h / float(rc[1])
            if abs(rsx - 1.0) > 1e-6 or abs(rsy - 1.0) > 1e-6:
                rk = rk.copy()
                rk[..., 0] *= rsx
                rk[..., 1] *= rsy
            ref_kps = rk[0]

        interrupt_cb = _mm.throw_exception_if_processing_interrupted if _mm is not None else None
        proxy_np, inner_np, stats = build_ref_motion_proxy(
            plate_np,
            ref_np,
            mask_np,
            kps,
            ref_kps=ref_kps,
            ref_frame_index=int(ref_frame_index),
            keep_inner_mouth=bool(keep_inner_mouth),
            inner_mouth_expand_px=float(inner_mouth_expand_px),
            inner_mouth_feather_px=float(inner_mouth_feather_px),
            mask_feather_px=float(mask_feather_px),
            match_plate_exposure=float(match_plate_exposure),
            flow_refine_strength=float(flow_refine_strength),
            photometric_cavity_lock=bool(photometric_cavity_lock),
            interrupt_cb=interrupt_cb,
        )

        report = (
            f"H3 Ref Motion Proxy (32-bit float): {stats['frames']} frames ({w}x{h}), "
            f"{stats['valid_frames']}/{stats['frames']} valid faces, {stats['triangles']} Delaunay triangles, "
            f"{stats['open_frames']} open-mouth frames (peak inner opening {stats['peak_open_px']:.1f} px), "
            f"keep_inner_mouth={bool(keep_inner_mouth)}."
        )
        return io.NodeOutput(
            torch.from_numpy(np.ascontiguousarray(proxy_np)),
            torch.from_numpy(np.ascontiguousarray(inner_np)),
            report,
        )


NODE_LIST = [MiniMaxH3_RefMotionProxy]
__all__ = ["MiniMaxH3_RefMotionProxy", "NODE_LIST"]
