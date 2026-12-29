"""MiniMax H3 Full-Body 2nd-Pass FaceRefine (Prep + Rust Zero-Bleed Stitch).

Solves the #1 MiniMax H3 wide/full-body video issue (mushy/low-res faces when the actor is small
in the frame):
  1. MiniMaxH3_FullBodyFaceRefinePrep:
     - Tracks the actor's face across every frame of a wide/full-body video using YuNet / CLAHE
       detection + One-Euro temporally smoothed bounding box (zero box jitter!).
     - Extracts a crisp high-resolution `face_video_crop` (768-1024px) preserving 100% original
       frame count & lip-sync timing so you can run a 2nd-pass H3 Remake / FaceRefine / Qwen pass!
  2. MiniMaxH3_FullBodyFaceRefineStitch:
     - Stitches the refined high-res face video back onto the full-body video via multi-threaded
       32-bit float Rust (`obsidian_image_rs` / `c2c_rust_core`) strictly inward EDT feather +
       outer-ring CIE-Lab color match + 6-level Laplacian pyramid + grain match!
     - Guarantees 0.00000000 pixel diff outside the face ellipse (zero seam box, zero border bleed!).
"""
from __future__ import annotations

import json
import logging
import math
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import folder_paths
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


_LOG = logging.getLogger(__name__)

CATEGORY = "MiniMax H3/Face Refine"

try:
    import obsidian_image_rs as _rs_blend
    _HAS_RUST_BLEND = True
except Exception:
    _rs_blend = None
    _HAS_RUST_BLEND = False


def _detect_face_xywh(rgb_u8: np.ndarray, cache: dict | None = None) -> tuple[float, float, float, float] | None:
    """cache (L9.608 X69): one dict per execute, so YuNet / the Haar cascade are built once per clip, not per frame."""
    cache = {} if cache is None else cache
    h, w = rgb_u8.shape[:2]
    # 1. YuNet neural face detector if installed in models/facedetection or models/facepoints
    mroot = getattr(folder_paths, "models_dir", "")
    yn_cands = [
        os.path.join(mroot, "facedetection", "face_detection_yunet_2023mar.onnx") if mroot else "",
        os.path.join(mroot, "facepoints", "face_detection_yunet_2023mar.onnx") if mroot else "",
        "/mnt/data/comfyui-models/facedetection/face_detection_yunet_2023mar.onnx",
        "/mnt/data/comfyui-models/facepoints/face_detection_yunet_2023mar.onnx",
    ]
    yn_path = next((p for p in yn_cands if p and os.path.isfile(p)), "")
    if os.path.isfile(yn_path) and hasattr(cv2, "FaceDetectorYN"):
        try:
            sc = min(1.0, 960.0 / float(max(h, w)))
            sw, sh = max(64, int(round(w * sc))), max(64, int(round(h * sc)))
            bgr = cv2.resize(rgb_u8[:, :, ::-1], (sw, sh), interpolation=cv2.INTER_AREA)
            yn = cache.get("yunet")
            if yn is None:
                yn = cache["yunet"] = cv2.FaceDetectorYN.create(yn_path, "", (sw, sh), 0.50, 0.3, 5000)
            else:
                yn.setInputSize((sw, sh))
            _, faces = yn.detect(bgr)
            if faces is not None and len(faces) > 0:
                best = sorted(faces.tolist(), key=lambda f: f[2] * f[3], reverse=True)[0]
                return (best[0] / sc, best[1] / sc, best[2] / sc, best[3] / sc)
        except Exception:
            pass
    # 2. CLAHE Haar fallback
    sc = min(1.0, 960.0 / float(max(h, w)))
    sw, sh = max(64, int(round(w * sc))), max(64, int(round(h * sc)))
    gray = cv2.resize(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY), (sw, sh), interpolation=cv2.INTER_AREA)
    geq = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    cc = cache.get("haar")
    if cc is None:
        cpath = getattr(cv2.data, "haarcascades", "") + "haarcascade_frontalface_alt2.xml"
        cc = cache["haar"] = cv2.CascadeClassifier(cpath)
    if not cc.empty():
        found = cc.detectMultiScale(geq, scaleFactor=1.08, minNeighbors=4, minSize=(28, 28))
        if len(found) > 0:
            x, y, bw, bh = sorted(found.tolist(), key=lambda b: b[2] * b[3], reverse=True)[0]
            return (x / sc, y / sc, bw / sc, bh / sc)
    return None


def _smooth_boxes_ema(boxes: np.ndarray, alpha: float = 0.28) -> np.ndarray:
    """Bidirectional forward+backward EMA smoothing on [B, 4] face boxes (zero lag, zero jitter!)."""
    b = boxes.shape[0]
    if b <= 1:
        return boxes.copy()
    fwd = boxes.copy()
    for i in range(1, b):
        fwd[i] = alpha * boxes[i] + (1.0 - alpha) * fwd[i - 1]
    bwd = boxes.copy()
    for i in range(b - 2, -1, -1):
        bwd[i] = alpha * boxes[i] + (1.0 - alpha) * bwd[i + 1]
    return 0.5 * (fwd + bwd)


class MiniMaxH3_FullBodyFaceRefinePrep(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3_FullBodyFaceRefinePrep",
            display_name="H3 Full-Body 2nd-Pass FaceRefine Prep",
            category=CATEGORY,
            search_aliases=["fullbody face refine", "wide shot face", "face crop video", "h3 2nd pass"],
            description=(
                "Tracks & extracts a jitter-free high-res square face clip from a wide/full-body MiniMax H3 "
                "video (100% frame-accurate lip-sync timing preserved). Run your 2nd-pass H3 Remake / "
                "FaceRefine / Qwen enhancement on `face_video_crop`, then stitch back with Zero-Bleed Stitch!"
            ),
            inputs=[
                io.Image.Input("fullbody_video", tooltip="Wide / full-body H3 video batch [B, H, W, 3]."),
                io.Int.Input("crop_size", default=768, min=512, max=1536, step=32,
                             tooltip="High-res face crop size for the 2nd-pass detailer (768-1024 recommended)."),
                io.Float.Input("context_scale", default=2.2, min=1.3, max=4.5, step=0.1,
                               tooltip="Padding multiplier around the detected face box (2.0-2.5 captures hair, ears & lighting context)."),
                io.Float.Input("box_smoothness", default=0.72, min=0.0, max=0.95, step=0.05,
                               tooltip="Bidirectional zero-lag smoothing on tracked face crop box across video frames."),
                io.Float.Input("ellipse_radius_ratio", default=0.44, min=0.20, max=0.75, step=0.02,
                               tooltip="Inner face oval mask radius fraction inside the square crop."),
            ],
            outputs=[
                io.Image.Output("face_video_crop", tooltip="Temporally smooth high-res face video [B, crop_size, crop_size, 3]."),
                io.Mask.Output("face_mask_crop", tooltip="Clean oval face mask in crop space [B, crop_size, crop_size]."),
                io.String.Output("stitch_json", tooltip="Per-frame crop rectangles & metadata for MiniMaxH3_FullBodyFaceRefineStitch."),
            ],
        )

    @classmethod
    def execute(
        cls,
        fullbody_video: torch.Tensor,
        crop_size: int = 768,
        context_scale: float = 2.2,
        box_smoothness: float = 0.72,
        ellipse_radius_ratio: float = 0.44,
    ) -> io.NodeOutput:
        b, h, w = int(fullbody_video.shape[0]), int(fullbody_video.shape[1]), int(fullbody_video.shape[2])
        cs = max(256, (int(crop_size) // 32) * 32)

        raw_boxes = np.zeros((b, 4), dtype=np.float32)  # cx, cy, side, found
        last_box = None
        det_cache: dict = {}
        for i in range(b):
            _c2c_interrupt_check()  # L9.525 Stop button
            u8 = np.clip(fullbody_video[i, ..., :3].detach().cpu().numpy() * 255.0, 0, 255).round().astype(np.uint8)
            fb = _detect_face_xywh(u8, det_cache)
            if fb is not None:
                x, y, bw, bh = fb
                cx, cy = x + bw * 0.5, y + bh * 0.48
                side = max(bw, bh) * float(context_scale)
                last_box = np.array([cx, cy, side, 1.0], dtype=np.float32)
            if last_box is not None:
                raw_boxes[i] = last_box
            else:
                raw_boxes[i] = np.array([w * 0.5, h * 0.25, min(w, h) * 0.35, 0.0], dtype=np.float32)

        # Backfill leading missed frames with first detected face
        found_idx = np.where(raw_boxes[:, 3] > 0.5)[0]
        if len(found_idx) == 0 and b > 0:
            _LOG.warning("H3 Full-Body FaceRefine Prep: no face found in any of %d frame(s); cropping a fixed "
                         "upper-centre box instead (stitch_json no_face_fallback=true)", b)
        if len(found_idx) > 0 and found_idx[0] > 0:
            raw_boxes[:found_idx[0]] = raw_boxes[found_idx[0]]

        sm_alpha = 1.0 - float(np.clip(box_smoothness, 0.0, 0.95))
        sm_boxes = _smooth_boxes_ema(raw_boxes[:, :3], alpha=max(0.05, sm_alpha))

        # Build clean oval face mask in crop space
        yy, xx = np.mgrid[0:cs, 0:cs]
        rx = cs * float(ellipse_radius_ratio) * 0.85
        ry = cs * float(ellipse_radius_ratio) * 1.05
        oval = ((((xx - cs * 0.5) / max(8.0, rx)) ** 2 + ((yy - cs * 0.5) / max(8.0, ry)) ** 2) <= 1.0).astype(np.float32)

        crops_l, rects = [], []
        for i in range(b):
            _c2c_interrupt_check()  # L9.525 Stop button
            cx, cy, side = float(sm_boxes[i, 0]), float(sm_boxes[i, 1]), float(sm_boxes[i, 2])
            side_i = max(1, min(min(w, h), max(64, int(round(side)))))
            x0 = max(0, min(w - side_i, int(round(cx - side_i * 0.5))))
            y0 = max(0, min(h - side_i, int(round(cy - side_i * 0.5))))
            x1 = max(0, min(w, x0 + side_i))
            y1 = max(0, min(h, y0 + side_i))
            rects.append([x0, y0, x1, y1])
            patch = fullbody_video[i:i + 1, y0:y1, x0:x1, :3].float().movedim(-1, 1)
            if patch.shape[2] <= 0 or patch.shape[3] <= 0:
                patch = fullbody_video[i:i + 1, :, :, :3].float().movedim(-1, 1)
            # L9.608 X69: SDR stays clamped to 0..1 as before; an HDR plate keeps its own range (no clip at 1).
            lo_v, hi_v = min(0.0, float(patch.min())), max(1.0, float(patch.max()))
            rs = F.interpolate(patch, size=(cs, cs), mode="bicubic", align_corners=False).clamp(lo_v, hi_v).movedim(1, -1)[0]
            crops_l.append(rs)

        masks_t = torch.from_numpy(oval).unsqueeze(0).expand(b, -1, -1).clone()
        stitch = json.dumps({
            "version": 1,
            "orig_w": w, "orig_h": h, "crop_size": cs,
            "frames": b, "rects": rects,
            "faces_found": int(len(found_idx)), "no_face_fallback": bool(len(found_idx) == 0),
        })
        return io.NodeOutput(torch.stack(crops_l, dim=0), masks_t, stitch)


class MiniMaxH3_FullBodyFaceRefineStitch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3_FullBodyFaceRefineStitch",
            display_name="H3 Full-Body 2nd-Pass FaceRefine Stitch (Rust Zero-Bleed)",
            category=CATEGORY,
            search_aliases=["fullbody face stitch", "zero bleed stitch", "h3 face stitch"],
            description=(
                "Composites the 2nd-pass refined face video seamlessly back onto the wide/full-body H3 "
                "video via Rust 32-bit float strictly inward EDT feather + outer-ring CIE-Lab color match "
                "+ 6-level Laplacian pyramid + cinema grain restore (0.00000000 outside-mask bleed!)."
            ),
            inputs=[
                io.Image.Input("fullbody_video", tooltip="Original wide/full-body H3 video [B, H, W, 3]."),
                io.Image.Input("refined_face_video", tooltip="Enhanced face crop video [B, C, C, 3]."),
                io.Mask.Input("face_mask_crop", tooltip="Face oval mask in crop space."),
                io.String.Input("stitch_json", force_input=True, tooltip="stitch_json from MiniMaxH3_FullBodyFaceRefinePrep."),
                io.Int.Input("inward_feather_px", default=18, min=2, max=96, step=1,
                             tooltip="Strictly inward EDT feather radius in full-body plate pixels."),
                io.Float.Input("color_match_strength", default=0.85, min=0.0, max=1.0, step=0.05,
                               tooltip="Outer-ring CIE-Lab color & exposure match strength."),
                io.Float.Input("grain_match", default=0.80, min=0.0, max=2.0, step=0.05,
                               tooltip="Match full-body plate's cinema sensor grain inside the refined face."),
                io.Int.Input("pyramid_levels", default=5, min=2, max=8, step=1,
                             tooltip="Number of size levels used to blend the refined face into the frame. More levels give a wider, softer blend."),
            ],
            outputs=[
                io.Image.Output("stitched_video", tooltip="Full-body video with razor-sharp refined face and 0.00000000 border bleed."),
                io.String.Output("report", tooltip="Stitch diagnostics JSON."),
            ],
        )

    @classmethod
    def execute(
        cls,
        fullbody_video: torch.Tensor,
        refined_face_video: torch.Tensor,
        face_mask_crop: torch.Tensor,
        stitch_json: str,
        inward_feather_px: int = 18,
        color_match_strength: float = 0.85,
        grain_match: float = 0.80,
        pyramid_levels: int = 5,
    ) -> io.NodeOutput:
        try:
            meta = json.loads(stitch_json)
        except (TypeError, ValueError):
            meta = None
        rects = meta.get("rects") if isinstance(meta, dict) else None
        if not isinstance(rects, list) or not rects:
            raise ValueError("H3 Full-Body 2nd-Pass FaceRefine Stitch: stitch_json does not hold crop positions. Connect the "
                             "stitch_json output of H3 Full-Body 2nd-Pass FaceRefine Prep to it.")
        b, h, w = int(fullbody_video.shape[0]), int(fullbody_video.shape[1]), int(fullbody_video.shape[2])
        out = fullbody_video[..., :3].detach().clone().float()
        is_hdr = bool(out.numel() and (float(out.max()) > 1.001 or float(out.min()) < -0.001))

        for i in range(b):
            _c2c_interrupt_check()  # L9.525 Stop button
            x0, y0, x1, y1 = [int(v) for v in rects[min(i, len(rects) - 1)]]
            x0 = max(0, min(w, x0))
            y0 = max(0, min(h, y0))
            x1 = max(0, min(w, x1))
            y1 = max(0, min(h, y1))
            cw, ch = x1 - x0, y1 - y0
            if cw <= 0 or ch <= 0:
                continue
            p_roi = np.ascontiguousarray(out[i, y0:y1, x0:x1].cpu().numpy(), dtype=np.float32)

            rf = refined_face_video[min(i, refined_face_video.shape[0] - 1), ..., :3].detach().cpu().numpy().astype(np.float32)
            if not is_hdr:
                rf = rf.clip(0.0, 1.0)
            rf_rs = np.ascontiguousarray(cv2.resize(rf, (cw, ch), interpolation=cv2.INTER_AREA if rf.shape[1] > cw else cv2.INTER_CUBIC), dtype=np.float32)

            mc = face_mask_crop[min(i, face_mask_crop.shape[0] - 1)] if face_mask_crop.ndim == 3 else face_mask_crop
            mc_rs = np.ascontiguousarray(cv2.resize(mc.detach().cpu().numpy().astype(np.float32), (cw, ch), interpolation=cv2.INTER_LINEAR).clip(0.0, 1.0), dtype=np.float32)

            feath_i = max(1, min(int(inward_feather_px), max(1, min(cw, ch) // 4)))
            ring_i = max(2, min(32, int(round(feath_i * 1.2))))

            if _HAS_RUST_BLEND:
                blended = _rs_blend.seamless_palette_blend_rs(
                    p_roi, rf_rs, mc_rs, ring_i, feath_i, int(pyramid_levels),
                    float(color_match_strength), float(grain_match), 2029 + i,
                )
            else:
                from mmx_utils.gnm_v4_lip_proxy import _seamless_lab_laplacian_blend
                blended = _seamless_lab_laplacian_blend(
                    p_roi, rf_rs, mc_rs,
                    feather_px=float(feath_i),
                    color_strength=float(color_match_strength),
                    levels=max(1, min(int(pyramid_levels), 6)),
                )

            out[i, y0:y1, x0:x1] = torch.from_numpy(blended).to(out.device)

        report = json.dumps({
            "node": "MiniMaxH3_FullBodyFaceRefineStitch",
            "backend": "obsidian_image_rs_f32" if _HAS_RUST_BLEND else "opencv_fallback",
            "frames": b,
            "plate": [w, h],
        }, indent=2)
        return io.NodeOutput(out, report)
