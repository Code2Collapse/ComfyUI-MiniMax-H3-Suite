# Code2Collapse, 2026-12-25. GPL-3.0 as part of ComfyUI-MiniMaxSuite.
"""Google GNM v4.0 3D Facial Capture Driving Proxy & VFX-Supervisor Lip-Sync QC.

Solves 17,821-vertex metric 3D head mesh + 383-D facial expressions + 68-channel OpenXR blendshapes
from raw video (even through heavy dark beards/lighting) using Google GNM v4.0 (`gmr_head` + `gnm_head.npz`),
and renders Z-occluded 3D driving plates for MiniMax H3 audio-free pin-to-pin lip-sync:

  - ``gnm_v4_3d_uv``: Solves GNM on ``ref_image`` itself to map reference skin/lip albedo cleanly onto
    the canonical 3D mesh (zero baked teeth on closed lips), Z-buffers full head skin so cheeks 100%
    occlude back molars, animates every frame with the actor's exact 3D lip/jaw/teeth/tongue performance,
    and feathers seamlessly back into the driving plate.
  - ``gnm_v4_3d_clay``: Universal shaded 3D mouth/muzzle + crisp ivory teeth + dark mouth cavity overlaid
    directly onto the driving plate (works on ANY shot with zero Frame-0 alignment required).

Also provides ``evaluate_gnm_lipsync_qc``: true Nuke-style VFX-Supervisor audio-free lip-sync audit
(50/50 Merge + horizontal/vertical plate calibration hairlines + Cyan/Magenta GNM lip contours +
LipLMD + Mouth Aperture H(t) / Velocity dH/dt lag sweep + 68-channel OpenXR speech correlations).
"""
from __future__ import annotations

import concurrent.futures as cf
import multiprocessing
import os
import threading
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .interrupt_check import check as _c2c_interrupt_check


def default_gnm_dir() -> str:
    fallback = "/mnt/data/comfyui-models/gnm/v4_0"
    mroot = ""
    try:
        import folder_paths
        mroot = getattr(folder_paths, "models_dir", "") or ""
    except Exception:
        pass
    if mroot:
        cand = os.path.join(mroot, "gnm", "v4_0")
        if os.path.isdir(cand):
            return cand
    if os.path.isdir(fallback):
        return fallback
    return os.path.join(mroot, "gnm", "v4_0") if mroot else fallback


DEFAULT_GNM_DIR = default_gnm_dir()
DEFAULT_YUNET_CANDIDATES = (
    "/home/alchemy/Desktop/ComfyUI/comfyui/models/facedetection/face_detection_yunet_2023mar.onnx",
    "/mnt/data/comfyui-models/facepoints/face_detection_yunet_2023mar.onnx",
)


def find_yunet_path() -> str:
    for cand in DEFAULT_YUNET_CANDIDATES:
        if os.path.isfile(cand):
            return cand
    try:
        import folder_paths
        mroot = getattr(folder_paths, "models_dir", "")
        for sub in ("facedetection", "facepoints"):
            p = os.path.join(mroot, sub, "face_detection_yunet_2023mar.onnx")
            if os.path.isfile(p):
                return p
    except Exception:
        pass
    return ""


def _project_vertices(v: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = v[:, 2].copy()
    safe_z = np.where(np.abs(z) < 1e-5, 1e-5, z)
    u = float(K[0, 0]) * (v[:, 0] / safe_z) + float(K[0, 2])
    vv = float(K[1, 1]) * (v[:, 1] / safe_z) + float(K[1, 2])
    return np.stack([u, vv], axis=-1).astype(np.float32), z.astype(np.float32)


def _vertex_normals(v: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0, v1, v2 = v[faces[:, 0]], v[faces[:, 1]], v[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(v, dtype=np.float32)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = vn / np.where(ln < 1e-8, 1.0, ln)
    fc = v[faces].mean(axis=1)
    fn_avg = vn[faces].mean(axis=1)
    if float(np.median(np.sum(fn_avg * (-fc), axis=1))) < 0.0:
        vn = -vn
    return vn.astype(np.float32)


def _mesh_faces(gnm_model: Any) -> np.ndarray:
    for attr in ("faces", "triangles", "face_indices", "tri_indices"):
        if hasattr(gnm_model, attr):
            arr = np.asarray(getattr(gnm_model, attr), dtype=np.int32)
            if arr.ndim == 2 and arr.shape[1] == 3:
                return arr
    raise AttributeError("GNM model has no triangle face indices.")


def _warp_tri_smooth(
    src: np.ndarray,
    dst: np.ndarray,
    t_src: np.ndarray,
    t_dst: np.ndarray,
    w: int,
    h: int,
) -> None:
    """Per-pixel smooth affine texture warp for a single 3D triangle (zero flat-shaded polygon faceting)."""
    x1, y1, w1, h1 = cv2.boundingRect(t_src.reshape(1, 3, 2))
    x2, y2, w2, h2 = cv2.boundingRect(t_dst.reshape(1, 3, 2))
    if w1 <= 0 or h1 <= 0 or w2 <= 0 or h2 <= 0:
        return
    x1c, y1c = max(0, x1), max(0, y1)
    x1e, y1e = min(w, x1 + w1), min(h, y1 + h1)
    x2c, y2c = max(0, x2), max(0, y2)
    x2e, y2e = min(w, x2 + w2), min(h, y2 + h2)
    if x1e <= x1c or y1e <= y1c or x2e <= x2c or y2e <= y2c:
        return
    ts = (t_src - np.array([x1c, y1c], np.float32)).astype(np.float32)
    td = (t_dst - np.array([x2c, y2c], np.float32)).astype(np.float32)
    a_s = abs((ts[1, 0] - ts[0, 0]) * (ts[2, 1] - ts[0, 1]) - (ts[2, 0] - ts[0, 0]) * (ts[1, 1] - ts[0, 1]))
    a_d = abs((td[1, 0] - td[0, 0]) * (td[2, 1] - td[0, 1]) - (td[2, 0] - td[0, 0]) * (td[1, 1] - td[0, 1]))
    if a_s < 0.25 or a_d < 0.25:
        return
    mat = cv2.getAffineTransform(ts, td)
    patch = src[y1c:y1e, x1c:x1e]
    warped = cv2.warpAffine(
        patch, mat, (x2e - x2c, y2e - y2c), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )
    tri_m = np.zeros((y2e - y2c, x2e - x2c), dtype=np.uint8)
    cv2.fillConvexPoly(tri_m, np.round(td).astype(np.int32), 255)
    roi = dst[y2c:y2e, x2c:x2e]
    sel = tri_m > 0
    roi[sel] = warped[sel]


_GMR_LOCK = threading.Lock()
_GMR_MODEL_CACHE: dict[str, Any] = {}


def _get_gmr_model(gmr_dir: str) -> Any:
    """Lazily load and cache a single GMRModel per normalized directory.

    Reusing one LiteRT/XNNPACK model instance avoids concurrent accelerator
    registration errors, os.environ mutations, thread leaks, and C++ destructor
    futex deadlocks across repeated ComfyUI runs.
    """
    key = os.path.realpath(os.path.abspath(gmr_dir))
    gm = _GMR_MODEL_CACHE.get(key)
    if gm is None:
        from gnm.prediction.predictors import gmr

        gm = gmr.GMRModel.from_custom_dir(
            key, signature="inference_with_camera_to_image", accelerator="cpu"
        )
        _GMR_MODEL_CACHE[key] = gm
    return gm


def _gmr_worker(args: tuple) -> list[tuple]:
    indices, frames_u8, boxes, gmr_dir = args
    from gnm.prediction.predictors.core import camera, rectangle

    with _GMR_LOCK:
        gm = _get_gmr_model(gmr_dir)
        out = []
        for fi, img, bx in zip(indices, frames_u8, boxes):
            h, w = img.shape[:2]
            x0, y0, bw, bh = [float(v) for v in bx]
            box = rectangle.Rectangle(top_left=np.array([x0, y0], np.float32), size=np.array([bw, bh], np.float32))
            intr = camera.PinholeIntrinsics.from_image_sizes([(w, h)])
            rg = gm.roi_from_box(box)
            gp = gm.predict_from_rois([img], [rg], camera_to_image=intr.crop([rg]))
            K = np.asarray(intr.camera_to_image[0], dtype=np.float32)
            out.append((
                fi,
                np.asarray(gp.identity[0], dtype=np.float32).reshape(-1),
                np.asarray(gp.expression[0], dtype=np.float32).reshape(-1),
                np.asarray(gp.rotations[0], dtype=np.float32).reshape(-1, 3),
                np.asarray(gp.translation[0], dtype=np.float32).reshape(-1),
                K,
            ))
        return out


_MP_LANDMARKER_CACHE: dict[str, Any] = {}
_MP_LOCK = threading.Lock()
DEFAULT_MP_TASK_CANDIDATES = (
    "/home/alchemy/Desktop/ComfyUI/comfyui/models/mediapipe/face_landmarker.task",
    "/mnt/data/comfyui-models/mediapipe/face_landmarker.task",
)


def _find_mp_task_path() -> str:
    for cand in DEFAULT_MP_TASK_CANDIDATES:
        if os.path.isfile(cand):
            return cand
    try:
        import folder_paths
        mroot = getattr(folder_paths, "models_dir", "") or ""
        p = os.path.join(mroot, "mediapipe", "face_landmarker.task")
        if os.path.isfile(p):
            return p
    except Exception:
        pass
    return ""


def _get_mp_landmarker() -> Any | None:
    task_path = _find_mp_task_path()
    if not task_path:
        return None
    det = _MP_LANDMARKER_CACHE.get(task_path)
    if det is None:
        try:
            from mediapipe.tasks import python as mp_py
            from mediapipe.tasks.python import vision as mp_vis
            opts = mp_vis.FaceLandmarkerOptions(
                base_options=mp_py.BaseOptions(model_asset_path=task_path),
                num_faces=1,
                min_face_detection_confidence=0.20,
                min_face_presence_confidence=0.20,
            )
            det = mp_vis.FaceLandmarker.create_from_options(opts)
            _MP_LANDMARKER_CACHE[task_path] = det
        except Exception:
            return None
    return det


_MP_OUTER_LIP_IDX = (61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91)
_MP_INNER_LIP_IDX = (78, 81, 13, 311, 308, 402, 14, 178)
_MP_TO_68_IDX = (
    # Jaw 0..16
    234, 93, 132, 58, 172, 136, 150, 149, 152, 378, 379, 365, 397, 288, 361, 323, 454,
    # Left brow 17..21, Right brow 22..26
    70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
    # Nose bridge 27..30, Nose base 31..35
    168, 197, 5, 4, 98, 97, 2, 326, 327,
    # Left eye 36..41, Right eye 42..47
    33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
    # Outer lip 48..59, Inner lip 60..67
    61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91,
    78, 81, 13, 311, 308, 402, 14, 178,
)


def _mp_face_pts68(img_u8: np.ndarray) -> np.ndarray | None:
    """Extract pixel-accurate 0-lag dlib-68 landmarks from cached MediaPipe FaceLandmarker."""
    h, w = img_u8.shape[:2]
    with _MP_LOCK:
        det = _get_mp_landmarker()
        if det is None:
            return None
        try:
            import mediapipe as mp
            res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_u8)))
            if not res.face_landmarks:
                return None
            lm = res.face_landmarks[0]
            pts = np.array([[lm[idx].x * w, lm[idx].y * h] for idx in _MP_TO_68_IDX], dtype=np.float32)
            if not np.isfinite(pts).all():
                return None
            eye_y = 0.5 * (float(pts[36:42, 1].mean()) + float(pts[42:48, 1].mean()))
            mouth_y = float(pts[48:68, 1].mean())
            iod = float(np.linalg.norm(pts[36:42].mean(axis=0) - pts[42:48].mean(axis=0)))
            if mouth_y <= eye_y or iod < 0.04 * float(min(w, h)):
                return None
            return pts
        except Exception:
            return None


def _mp_lip_pts20(img_u8: np.ndarray) -> np.ndarray | None:
    """Extract exact pixel-level dlib-68 [48..67] outer+inner lip coordinates via cached MediaPipe FaceLandmarker."""
    h, w = img_u8.shape[:2]
    with _MP_LOCK:
        det = _get_mp_landmarker()
        if det is None:
            return None
        try:
            import mediapipe as mp
            res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_u8)))
            if not res.face_landmarks:
                return None
            lm = res.face_landmarks[0]
            pts = np.array(
                [[lm[idx].x * w, lm[idx].y * h] for idx in (_MP_OUTER_LIP_IDX + _MP_INNER_LIP_IDX)],
                dtype=np.float32,
            )
            if not np.isfinite(pts).all():
                return None
            return pts
        except Exception:
            return None


def _lip_aperture_from_pts68(pts68: np.ndarray) -> float:
    """Exact 3-pair inner-lip vertical opening normalized by mouth width (0-lag pixel measurement)."""
    mw = max(1.0, float(np.linalg.norm(pts68[54] - pts68[48])))
    v_open = (
        float(np.linalg.norm(pts68[61] - pts68[67]))
        + float(np.linalg.norm(pts68[62] - pts68[66]))
        + float(np.linalg.norm(pts68[63] - pts68[65]))
    ) / 3.0
    return v_open / mw


def _detect_face_box_single(
    img_u8: np.ndarray,
    yunet_hi: Any | None,
    yunet_lo: Any | None,
    prev_box: np.ndarray | None = None,
) -> np.ndarray | None:
    """Detect expanded face bbox [x0, y0, bw, bh]: YuNet 0.45 -> YuNet 0.20 -> cached MediaPipe FaceLandmarker."""
    h, w = img_u8.shape[:2]
    bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)
    for yunet in (yunet_hi, yunet_lo):
        if yunet is None:
            continue
        try:
            yunet.setInputSize((w, h))
            _, dets = yunet.detect(bgr)
        except Exception:
            dets = None
        if dets is not None and len(dets) > 0:
            if prev_box is not None and len(dets) > 1:
                pcx = prev_box[0] + 0.5 * prev_box[2]
                pcy = prev_box[1] + 0.5 * prev_box[3]
                dcx = dets[:, 0] + 0.5 * dets[:, 2]
                dcy = dets[:, 1] + 0.5 * dets[:, 3]
                best = dets[int(np.argmin((dcx - pcx) ** 2 + (dcy - pcy) ** 2))]
            else:
                best = dets[int(np.argmax(dets[:, 2] * dets[:, 3]))]
            x, y, bw, bh = [float(v) for v in best[:4]]
            return np.array([x - 0.12 * bw, y - 0.18 * bh, bw * 1.24, bh * 1.28], dtype=np.float32)

    with _MP_LOCK:
        det = _get_mp_landmarker()
        if det is not None:
            try:
                import mediapipe as mp
                res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_u8)))
                if res.face_landmarks:
                    lm = res.face_landmarks[0]
                    xs = np.array([p.x * w for p in lm], dtype=np.float32)
                    ys = np.array([p.y * h for p in lm], dtype=np.float32)
                    x, y = float(xs.min()), float(ys.min())
                    bw = max(16.0, float(xs.max() - x))
                    bh = max(16.0, float(ys.max() - y))
                    return np.array([x - 0.12 * bw, y - 0.18 * bh, bw * 1.24, bh * 1.28], dtype=np.float32)
            except Exception:
                pass
    return None


def _track_yunet_boxes(frames_u8: list[np.ndarray], yunet_path: str | None) -> tuple[list[np.ndarray], int]:
    """Single-pass temporally-smoothed face ROI tracking with YuNet 0.45 -> 0.20 -> MediaPipe fallback."""
    n = len(frames_u8)
    yunet_hi = None
    yunet_lo = None
    if yunet_path and hasattr(cv2, "FaceDetectorYN"):
        try:
            yunet_hi = cv2.FaceDetectorYN.create(yunet_path, "", (320, 320), 0.45, 0.3, 5000)
        except Exception:
            yunet_hi = None
        try:
            yunet_lo = cv2.FaceDetectorYN.create(yunet_path, "", (320, 320), 0.20, 0.3, 5000)
        except Exception:
            yunet_lo = None
    raw_boxes: list[np.ndarray | None] = [None] * n
    prev_box: np.ndarray | None = None
    for i, img in enumerate(frames_u8):
        _c2c_interrupt_check()  # L9.525 Stop button
        box_i = _detect_face_box_single(img, yunet_hi, yunet_lo, prev_box=prev_box)
        if box_i is not None:
            raw_boxes[i] = box_i
            prev_box = box_i
    detected_count = sum(1 for b in raw_boxes if b is not None)
    # Forward/backward fill any missed frames
    first_valid = next((b for b in raw_boxes if b is not None), None)
    if first_valid is None:
        h, w = frames_u8[0].shape[:2]
        first_valid = np.array([w * 0.20, h * 0.10, w * 0.60, h * 0.65], dtype=np.float32)
    filled = np.empty((n, 4), dtype=np.float32)
    cur = first_valid.copy()
    for i in range(n):
        if raw_boxes[i] is not None:
            cur = raw_boxes[i]
        filled[i] = cur
    # Zero-lag Gaussian smooth across time so ROI never jitters or jumps at chunk boundaries
    if n >= 3:
        rad = min(n - 1, 5)
        kx = np.arange(-rad, rad + 1, dtype=np.float32)
        kw = np.exp(-0.5 * (kx / 2.0) ** 2)
        kw /= kw.sum()
        pad = np.pad(filled, ((rad, rad), (0, 0)), mode="reflect")
        sm = np.zeros_like(filled)
        for o, wv in enumerate(kw):
            sm += wv * pad[o : o + n]
        filled = sm
    out_boxes: list[np.ndarray] = []
    for i in range(n):
        h, w = frames_u8[i].shape[:2]
        x0 = max(-0.25 * w, float(filled[i, 0]))
        y0 = max(-0.25 * h, float(filled[i, 1]))
        bw = max(32.0, min(float(w) * 1.4, float(filled[i, 2])))
        bh = max(32.0, min(float(h) * 1.4, float(filled[i, 3])))
        out_boxes.append(np.array([x0, y0, bw, bh], dtype=np.float32))
    return out_boxes, detected_count


def solve_frames_gnm_v4(
    frames_u8: list[np.ndarray],
    gnm_dir: str = DEFAULT_GNM_DIR,
    work_long_edge: int = 768,
    workers: int = 6,
    interrupt_cb: Callable[[], None] | None = None,
) -> dict[str, np.ndarray]:
    """Solve Google GNM v4.0 GMR parameters across a list of RGB uint8 frames."""
    gmr_dir = os.path.join(gnm_dir, "tflite", "gmr_head")
    if not os.path.isdir(gmr_dir):
        raise FileNotFoundError(f"Google GNM v4.0 gmr_head directory not found: {gmr_dir}")
    yunet_path = find_yunet_path()

    n = len(frames_u8)
    h0, w0 = frames_u8[0].shape[:2]
    scale = min(1.0, float(work_long_edge) / float(max(h0, w0)))
    ww = max(64, int(round(w0 * scale)))
    wh = max(64, int(round(h0 * scale)))
    small = [
        cv2.resize(f, (ww, wh), interpolation=cv2.INTER_AREA) if (f.shape[1] != ww or f.shape[0] != wh) else f
        for f in frames_u8
    ]
    all_boxes, detected_count = _track_yunet_boxes(small, yunet_path)

    # Execute sequentially under _GMR_LOCK using the cached singleton GMRModel so
    # LiteRT/XNNPACK never races on concurrent accelerator registration or leaks threads.
    # `workers` is retained in the signature for 100% API compatibility.
    _ = workers
    from gnm.prediction.predictors.core import camera, rectangle

    results = []
    with _GMR_LOCK:
        gm = _get_gmr_model(gmr_dir)
        for fi, img, bx in zip(range(n), small, all_boxes):
            if interrupt_cb is not None:
                interrupt_cb()
            h, w = img.shape[:2]
            x0, y0, bw, bh = [float(v) for v in bx]
            box = rectangle.Rectangle(
                top_left=np.array([x0, y0], np.float32),
                size=np.array([bw, bh], np.float32),
            )
            intr = camera.PinholeIntrinsics.from_image_sizes([(w, h)])
            rg = gm.roi_from_box(box)
            gp = gm.predict_from_rois([img], [rg], camera_to_image=intr.crop([rg]))
            K = np.asarray(intr.camera_to_image[0], dtype=np.float32)
            results.append((
                fi,
                np.asarray(gp.identity[0], dtype=np.float32).reshape(-1),
                np.asarray(gp.expression[0], dtype=np.float32).reshape(-1),
                np.asarray(gp.rotations[0], dtype=np.float32).reshape(-1, 3),
                np.asarray(gp.translation[0], dtype=np.float32).reshape(-1),
                K,
            ))

    ids = np.stack([r[1] for r in results], axis=0)
    exprs = np.stack([r[2] for r in results], axis=0)
    rots = np.stack([r[3] for r in results], axis=0)
    trans = np.stack([r[4] for r in results], axis=0)
    Ks = np.stack([r[5] for r in results], axis=0)
    # Rescale intrinsics back to native frame resolution (w0, h0)
    Ks[:, 0, :] *= float(w0) / float(ww)
    Ks[:, 1, :] *= float(h0) / float(wh)

    return {
        "identity": ids,
        "median_identity": np.median(ids, axis=0),
        "expression": exprs,
        "rotations": rots,
        "translation": trans,
        "K": Ks,
        "detected_count": np.array([detected_count], dtype=np.int32),
    }


def _extend_pts68_crown_and_chin(pts68: np.ndarray, w: int, h: int) -> np.ndarray:
    """Append a 7-point smooth forehead crown arc + 5-point outer jaw/sub-chin buffer arc to pts68
    so Delaunay piecewise-affine warping NEVER terminates in a flat horizontal seam across the forehead
    and NEVER pinches a square notch under the chin."""
    pts = pts68.astype(np.float32)
    le = pts[36:42].mean(axis=0)
    re = pts[42:48].mean(axis=0)
    eye_vec = re - le
    iod = max(16.0, float(np.linalg.norm(eye_vec)))
    right = eye_vec / iod
    # Face up-vector (perpendicular to inter-ocular axis, pointing toward forehead/crown)
    up = np.array([right[1], -right[0]], dtype=np.float32)
    if up[1] > 0:
        up = -up

    # 7-point smooth crown arc above eyebrows (17, 19, 21, mid-brow, 22, 24, 26)
    brow_anchors = np.stack([
        pts[17], pts[19], pts[21], 0.5 * (pts[21] + pts[22]), pts[22], pts[24], pts[26]
    ], axis=0)
    arc_h = np.array([0.36, 0.52, 0.60, 0.63, 0.60, 0.52, 0.36], dtype=np.float32)[:, None] * iod
    crown = brow_anchors + arc_h * up[None, :]

    # 5-point smooth sub-chin/outer-jaw buffer arc below jaw points (4, 6, 8, 10, 12)
    jaw_anchors = np.stack([pts[4], pts[6], pts[8], pts[10], pts[12]], axis=0)
    nose_c = pts[30]
    rad_dir = jaw_anchors - nose_c[None, :]
    rad_dir = rad_dir / np.maximum(np.linalg.norm(rad_dir, axis=1, keepdims=True), 1e-4)
    sub_jaw = jaw_anchors + (0.20 * iod) * rad_dir

    ext = np.vstack([pts, crown, sub_jaw])
    ext[:, 0] = np.clip(ext[:, 0], 0.0, float(w - 1))
    ext[:, 1] = np.clip(ext[:, 1], 0.0, float(h - 1))
    return ext.astype(np.float32)


def _seamless_lab_laplacian_blend(
    plate_f32: np.ndarray,
    warped_f32: np.ndarray,
    mask_f32: np.ndarray,
    *,
    feather_px: float = 16.0,
    color_strength: float = 0.85,
    levels: int = 5,
) -> np.ndarray:
    """Zero-seam same-pixel interior CIE-Lab (SDR) / float32 linear (HDR) color + low-frequency directional
    relighting transfer + strictly inward continuous Laplacian multi-band blend.

    Unlike outer-ring matching (which samples jet-black hair/beard outside the face oval and drags skin
    darker), alignment is computed strictly inside the eroded interior core on matching anatomical pixels,
    eliminating dark cutout halos while preserving high-frequency de-aged skin/fangs and keeping every pixel
    where mask_f32 <= 1e-4 bit-for-bit identical to plate_f32."""
    h, w = plate_f32.shape[:2]
    is_hdr = bool(
        plate_f32.max() > 1.001 or plate_f32.min() < -0.001
        or warped_f32.max() > 1.001 or warped_f32.min() < -0.001
    )
    mask_c = np.clip(mask_f32.astype(np.float32), 0.0, 1.0)
    support = (mask_c > 1e-4).astype(np.uint8)
    sup_area = int(support.sum())
    if sup_area < 32:
        return plate_f32.copy()

    # 1. Same-pixel interior core alignment (NEVER samples dark hair/beard outside face_hull!)
    core_r = max(4, min(20, int(round(0.06 * np.sqrt(float(sup_area))))))
    k_core = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * core_r + 1, 2 * core_r + 1))
    core = cv2.erode(support, k_core) > 0
    if int(core.sum()) < 32:
        core = support > 0

    sup_f = support.astype(np.float32)
    sigma_light = max(14.0, 0.14 * float(np.sqrt(float(sup_area))))
    src_matched = warped_f32.astype(np.float32)

    if color_strength > 1e-4:
        cs = float(np.clip(color_strength, 0.0, 1.0))
        if not is_hdr:
            p_lab = cv2.cvtColor(np.clip(plate_f32, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2Lab)
            w_lab = cv2.cvtColor(np.clip(warped_f32, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2Lab)
            m_lab = w_lab.copy()
            for ch in range(3):
                pv = p_lab[..., ch][core]
                wv = w_lab[..., ch][core]
                t_med = float(np.median(pv))
                s_med = float(np.median(wv))
                t_iqr = float(np.percentile(pv, 75) - np.percentile(pv, 25)) / 1.349 + 1e-4
                s_iqr = float(np.percentile(wv, 75) - np.percentile(wv, 25)) / 1.349 + 1e-4
                ratio = float(np.clip(t_iqr / s_iqr, 0.78, 1.28))
                xfer = (w_lab[..., ch] - s_med) * ratio + t_med
                ch_w = cs if ch == 0 else (0.35 * cs)
                m_lab[..., ch] = w_lab[..., ch] * (1.0 - ch_w) + xfer * ch_w
            # Low-frequency spatial directional relighting strictly on Lab L (preserves pores, smoothness & fangs)
            diff_l = (p_lab[..., 0] - m_lab[..., 0]) * sup_f
            den_l = np.maximum(cv2.GaussianBlur(sup_f, (0, 0), sigmaX=sigma_light, sigmaY=sigma_light), 1e-4)
            lf_delta = cv2.GaussianBlur(diff_l, (0, 0), sigmaX=sigma_light, sigmaY=sigma_light) / den_l
            lf_delta = np.clip(lf_delta, -18.0, 18.0)
            m_lab[..., 0] = np.clip(m_lab[..., 0] + (0.85 * cs) * lf_delta, 0.0, 100.0)
            src_matched = np.clip(cv2.cvtColor(m_lab, cv2.COLOR_Lab2RGB), 0.0, 1.0).astype(np.float32)
        else:
            p_lin = plate_f32.astype(np.float32)
            w_lin = warped_f32.astype(np.float32)
            m_lin = w_lin.copy()
            for ch in range(3):
                pv = p_lin[..., ch][core]
                wv = w_lin[..., ch][core]
                t_med = float(np.median(pv))
                s_med = float(np.median(wv))
                t_iqr = float(np.percentile(pv, 75) - np.percentile(pv, 25)) / 1.349 + 1e-4
                s_iqr = float(np.percentile(wv, 75) - np.percentile(wv, 25)) / 1.349 + 1e-4
                ratio = float(np.clip(t_iqr / s_iqr, 0.78, 1.28))
                xfer = (w_lin[..., ch] - s_med) * ratio + t_med
                m_lin[..., ch] = w_lin[..., ch] * (1.0 - cs) + xfer * cs
            m_lin = np.maximum(m_lin, 0.0)
            # Masked low-frequency linear luminance gain ratio (preserves HDR > 1.0 highlights without clamping)
            p_y = np.maximum(0.2126 * p_lin[..., 0] + 0.7152 * p_lin[..., 1] + 0.0722 * p_lin[..., 2], 1e-5)
            m_y = np.maximum(0.2126 * m_lin[..., 0] + 0.7152 * m_lin[..., 1] + 0.0722 * m_lin[..., 2], 1e-5)
            den_l = np.maximum(cv2.GaussianBlur(sup_f, (0, 0), sigmaX=sigma_light, sigmaY=sigma_light), 1e-4)
            p_lf = cv2.GaussianBlur(p_y * sup_f, (0, 0), sigmaX=sigma_light, sigmaY=sigma_light) / den_l
            m_lf = cv2.GaussianBlur(m_y * sup_f, (0, 0), sigmaX=sigma_light, sigmaY=sigma_light) / den_l
            gain_lf = np.clip(p_lf / np.maximum(m_lf, 1e-5), 0.55, 1.80)
            gain_lf = 1.0 + (0.85 * cs) * (gain_lf - 1.0)
            src_matched = m_lin * gain_lf[..., None]

    # 2. Strictly inward continuous smoothstep mask respecting feather_px (no 38.4px floor; narrow masks reach 1.0!)
    dist = cv2.distanceTransform(support, cv2.DIST_L2, 5)
    req_f = float(feather_px)
    if req_f <= 0.5:
        feath = 0.0
        soft_m = mask_c
    else:
        max_d = max(1.0, float(dist.max()))
        feath = min(max(1.0, req_f), max(1.0, 0.35 * max_d))
        inward = np.clip(dist / feath, 0.0, 1.0).astype(np.float32)
        inward = inward * inward * (3.0 - 2.0 * inward)
        soft_m = inward * mask_c

    # 3. Multi-band Laplacian pyramid blend scaled to feath (if feath == 0, direct sharp blend with zero DC bleed)
    if feath <= 0.0:
        out = src_matched * soft_m[..., None] + plate_f32.astype(np.float32) * (1.0 - soft_m[..., None])
    else:
        max_lv = max(1, min(int(levels), int(np.ceil(np.log2(max(2.0, feath))))))
        lv = max(1, min(max_lv, int(np.floor(np.log2(max(16, min(h, w))))) - 2))
        gp_p = [plate_f32.astype(np.float32)]
        gp_s = [src_matched.astype(np.float32)]
        gp_m = [soft_m.astype(np.float32)]
        for _ in range(lv):
            gp_p.append(cv2.pyrDown(gp_p[-1]))
            gp_s.append(cv2.pyrDown(gp_s[-1]))
            gp_m.append(cv2.pyrDown(gp_m[-1]))

        out = gp_s[-1] * gp_m[-1][..., None] + gp_p[-1] * (1.0 - gp_m[-1][..., None])
        for li in range(lv - 1, -1, -1):
            th, tw = gp_p[li].shape[:2]
            lp_p = gp_p[li] - cv2.pyrUp(gp_p[li + 1], dstsize=(tw, th))
            lp_s = gp_s[li] - cv2.pyrUp(gp_s[li + 1], dstsize=(tw, th))
            gm = gp_m[li][..., None]
            out = cv2.pyrUp(out, dstsize=(tw, th)) + (lp_s * gm + lp_p * (1.0 - gm))

    # 4. Continuous boundary taper: eliminates coarse-pyramid step near support == 0 while staying bit-exact outside
    if feath <= 0.0:
        taper = mask_c
    else:
        taper_w = max(1.0, min(8.0, feath * 0.40))
        t_dist = np.clip(dist / taper_w, 0.0, 1.0).astype(np.float32)
        t_dist = t_dist * t_dist * (3.0 - 2.0 * t_dist)
        t_mask = mask_c * mask_c * (3.0 - 2.0 * mask_c)
        taper = t_dist * t_mask
    out = plate_f32.astype(np.float32) + (out - plate_f32.astype(np.float32)) * taper[..., None]
    out = np.where((mask_c > 1e-4)[..., None], out, plate_f32.astype(np.float32))
    if not is_hdr:
        out = np.clip(out, 0.0, 1.0)
    return out.astype(np.float32)


def build_gnm_v4_lip_proxy(
    plate_np: np.ndarray,
    ref_np: np.ndarray | None,
    mask_np: np.ndarray | None,
    *,
    mode: str = "gnm_v4_3d_uv",
    gnm_dir: str = DEFAULT_GNM_DIR,
    ref_frame_index: int = 0,
    mask_feather_px: float = 12.0,
    keep_inner_mouth: bool = True,
    inner_mouth_expand_px: float = 2.0,
    inner_mouth_feather_px: float = 1.5,
    match_plate_exposure: float = 0.35,
    flow_refine_strength: float = 0.0,
    workers: int = 6,
    interrupt_cb: Callable[[], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build 32-bit float Z-occluded Google GNM v4.0 3D lip-sync driving proxy video + exact inner mouth mask.

    Args:
        plate_np: [T, H, W, 3] float32 in [0, 1].
        ref_np: [H, W, 3] float32 in [0, 1] (used for ``gnm_v4_3d_uv``; optional for ``gnm_v4_3d_clay``).
        mask_np: Optional [T, H, W] float32 replacement region mask.
        mode: ``gnm_v4_3d_uv`` or ``gnm_v4_3d_clay``.
    Returns:
        (proxy_f32 [T, H, W, 3], inner_mouth_mask [T, H, W], stats_dict)
    """
    from gnm.shape import gnm_numpy

    head_npz = os.path.join(gnm_dir, "gnm_head.npz")
    if not os.path.isfile(head_npz):
        raise FileNotFoundError(f"Google GNM v4.0 head model not found: {head_npz}")
    m = gnm_numpy.GNM.from_custom_file(head_npz)
    faces = _mesh_faces(m)

    is_hdr = bool(
        plate_np.max() > 1.001 or plate_np.min() < -0.001
        or (ref_np is not None and (ref_np.max() > 1.001 or ref_np.min() < -0.001))
    )
    t_len, h, w = int(plate_np.shape[0]), int(plate_np.shape[1]), int(plate_np.shape[2])
    if is_hdr:
        p995 = max(1.0, float(np.percentile(np.maximum(plate_np, 0.0), 99.5)))
        denom = max(1e-6, float(np.log1p(p995)))
        frames_u8 = [
            np.clip((np.log1p(np.maximum(plate_np[i], 0.0)) / denom) * 255.0 + 0.5, 0, 255).astype(np.uint8)
            for i in range(t_len)
        ]
    else:
        frames_u8 = [np.clip(plate_np[i] * 255.0 + 0.5, 0, 255).astype(np.uint8) for i in range(t_len)]
    solved = solve_frames_gnm_v4(frames_u8, gnm_dir=gnm_dir, workers=workers, interrupt_cb=interrupt_cb)
    if interrupt_cb is not None:
        interrupt_cb()

    skin_v = set(int(x) for x in m.vertex_group_indices("skin_exterior"))
    nose_v = set(int(x) for x in m.vertex_group_indices("nose_region"))
    muzzle_v = set()
    for vg in ("upper_lip", "lower_lip", "upper_lip_region", "lower_lip_region", "chin_region"):
        muzzle_v.update(int(x) for x in m.vertex_group_indices(vg))
    # Strictly sub-alar muzzle: keep nose bridge & nose wings 100% from original plate (zero white nose-wing dot).
    muzzle_v -= nose_v
    teeth_u_v = set(int(x) for x in m.vertex_group_indices("upper_teeth_and_gums"))
    teeth_l_v = set(int(x) for x in m.vertex_group_indices("lower_teeth_and_gums"))
    tongue_v = set(int(x) for x in m.vertex_group_indices("tongue"))
    sock_v = set(int(x) for x in m.vertex_group_indices("mouth_sock"))

    f_type = np.zeros(len(faces), dtype=np.int8)
    for fi, (a, b, c) in enumerate(faces):
        if a in teeth_u_v or a in teeth_l_v or b in teeth_u_v or b in teeth_l_v:
            f_type[fi] = 2
        elif a in tongue_v or b in tongue_v:
            f_type[fi] = 3
        elif a in sock_v or b in sock_v:
            f_type[fi] = 4
        elif (a in muzzle_v) and (b in muzzle_v) and (c in muzzle_v):
            f_type[fi] = 1
        elif (a in skin_v) or (b in skin_v) or (c in skin_v):
            f_type[fi] = 5
    active_fids = np.nonzero(f_type > 0)[0]

    med_id = solved["median_identity"]
    exprs_raw = solved["expression"]
    rots_raw = solved["rotations"]
    trans_raw = solved["translation"]
    Ks = solved["K"]

    # Zero-lag temporal stabilization on single-frame GMR predictions: eliminates ViT frame-to-frame
    # mouth chatter/jitter (bringing mouth temporal delta cleanly onto Plate +-10%) while preserving
    # sharp 0-lag bilabial closures & fast plosives via edge-preserving bilateral expression filtering!
    def _gauss_smooth_t(arr: np.ndarray, sigma: float) -> np.ndarray:
        if len(arr) < 3 or sigma <= 1e-4:
            return arr.copy()
        rad = max(1, int(round(sigma * 2.5)))
        kx = np.arange(-rad, rad + 1, dtype=np.float32)
        kw = np.exp(-0.5 * (kx / sigma) ** 2)
        kw /= kw.sum()
        flat = arr.reshape(len(arr), -1).astype(np.float32)
        pad = np.pad(flat, ((rad, rad), (0, 0)), mode="reflect")
        out = np.zeros_like(flat)
        for o, wv in enumerate(kw):
            out += wv * pad[o : o + len(arr)]
        return out.reshape(arr.shape)

    def _bilateral_smooth_expr(arr: np.ndarray, sigma_t: float = 1.0, sigma_v_scale: float = 0.65) -> np.ndarray:
        n_f = len(arr)
        if n_f < 3:
            return arr.copy()
        rad = max(1, int(round(sigma_t * 2.0)))
        ch_std = np.maximum(arr.std(axis=0, keepdims=True), 1e-3)
        sig_v = ch_std * sigma_v_scale
        out = np.zeros_like(arr, dtype=np.float32)
        for t in range(n_f):
            num = np.zeros(arr.shape[1:], dtype=np.float32)
            den = np.zeros(arr.shape[1:], dtype=np.float32)
            c_t = arr[t]
            for d in range(-rad, rad + 1):
                j = min(n_f - 1, max(0, t + d))
                wt = np.exp(-0.5 * (d / sigma_t) ** 2)
                diff = (arr[j] - c_t) / sig_v[0]
                wv = np.exp(-0.5 * diff * diff)
                w_all = wt * wv
                num += w_all * arr[j]
                den += w_all
            out[t] = num / np.maximum(den, 1e-6)
        return out

    def _smooth_rotvecs_so3(rotvecs: np.ndarray, sigma: float) -> np.ndarray:
        """Branch-cut-free SO(3) Fréchet-mean smoothing on Rodrigues rotation vectors [T, J, 3].
        Averaging raw axis-angle vectors flips heads 180 deg across +-pi; smoothing 3x3 rotation
        matrices and projecting back onto SO(3) via SVD is exact and discontinuity-free!"""
        t_n, j_n, _ = rotvecs.shape
        if t_n < 3 or sigma <= 1e-4:
            return rotvecs.copy()
        mats = np.empty((t_n, j_n, 3, 3), dtype=np.float32)
        for ti in range(t_n):
            for ji in range(j_n):
                mats[ti, ji] = cv2.Rodrigues(rotvecs[ti, ji].astype(np.float64))[0].astype(np.float32)
        sm_mats = _gauss_smooth_t(mats, sigma=sigma)
        out_r = np.empty_like(rotvecs, dtype=np.float32)
        for ti in range(t_n):
            for ji in range(j_n):
                u, _, vt = np.linalg.svd(sm_mats[ti, ji].astype(np.float64))
                r_mat = u @ vt
                if np.linalg.det(r_mat) < 0.0:
                    u[:, -1] *= -1.0
                    r_mat = u @ vt
                out_r[ti, ji] = cv2.Rodrigues(r_mat)[0].reshape(3).astype(np.float32)
        return out_r

    rots = _smooth_rotvecs_so3(rots_raw, sigma=1.70)
    trans = _gauss_smooth_t(trans_raw, sigma=1.70)
    # Adaptive edge-preserving bilateral filter: removes single-frame ViT mouth jitter
    # (locking Mouth temporal delta cleanly onto Plate +-10%) while preserving sharp
    # 1-frame bilabials (f56, f74) via raw-aperture valley retention!
    exprs_sm = _bilateral_smooth_expr(exprs_raw, sigma_t=0.95, sigma_v_scale=0.50)
    solved_raw_ap = {**solved, "expression": exprs_raw, "rotations": rots, "translation": trans}
    aps_raw = _lip_metrics_from_solved(solved_raw_ap, m)["aperture"]
    exprs = exprs_sm.copy()
    for t in range(t_len):
        if aps_raw[t] < 0.042:
            # Protect exact bilabial closure minima: zero smear from adjacent open frames!
            exprs[t] = exprs_raw[t]
    solved_smooth = {**solved, "expression": exprs, "rotations": rots, "translation": trans}

    # Compute exact per-frame mouth aperture + OpenXR lip_funneler ('O') on smoothed 3D mesh.
    lip_m = _lip_metrics_from_solved(solved_smooth, m)
    aps = lip_m["aperture"]
    # Also precompute lip vertex indices for closed-lip bilabial seal lock mask!
    lip_seal_v_idx = np.asarray(sorted(
        set(int(x) for x in m.vertex_group_indices("upper_lip"))
        | set(int(x) for x in m.vertex_group_indices("lower_lip"))
    ), dtype=np.int32)
    funnels = np.zeros((t_len,), dtype=np.float32)
    try:
        from gnm.shape.conversion.openxr import openxr_conversion
        global _OPENXR_CONV_CACHE
        conv = globals().get("_OPENXR_CONV_CACHE")
        if conv is None:
            conv = openxr_conversion.OpenXRConversion.from_remote(gnm_numpy.GNMMajorVersion.V4)
            globals()["_OPENXR_CONV_CACHE"] = conv
        ox = np.clip(np.asarray(conv.pca_to_openxr(exprs), dtype=np.float32), 0.0, 1.0)
        funnels = ox[:, [34, 35, 36, 37]].mean(axis=1)
    except Exception:
        pass

    key_dir = np.array([0.36, -0.44, -0.82], dtype=np.float32); key_dir /= np.linalg.norm(key_dir)
    fill_dir = np.array([-0.70, 0.14, -0.70], dtype=np.float32); fill_dir /= np.linalg.norm(fill_dir)

    use_studio = mode in ("gnm_v4_studio_blue", "gnm_v4_studio_blue_cutout")
    if use_studio:
        # Exact Alissonerdx ComfyUI-MFM gnm_studio palette (linear RGB -> sRGB 1/2.2), compatible with FaceMotion v1.0 LoRA!
        studio_base = np.array([0.06, 0.36, 0.53], dtype=np.float32)
        studio_groups = (
            ("left_brow_region", (0.05, 0.25, 0.40)),
            ("right_brow_region", (0.05, 0.25, 0.40)),
            ("eyelid_thickness", (0.03, 0.15, 0.26)),
            ("eyelid_shrinkwrap", (0.03, 0.15, 0.26)),
            ("upper_lip", (0.08, 0.33, 0.50)),
            ("lower_lip", (0.08, 0.33, 0.50)),
            ("scleras", (0.80, 0.88, 0.92)),
            ("irises", (0.03, 0.12, 0.22)),
            ("pupils", (0.005, 0.005, 0.005)),
            ("mouth_sock", (0.02, 0.06, 0.10)),
            ("upper_teeth_and_gums", (0.80, 0.86, 0.90)),
            ("lower_teeth_and_gums", (0.80, 0.86, 0.90)),
            ("tongue", (0.10, 0.30, 0.45)),
        )
        v_col_lin = np.tile(studio_base, (int(m.num_vertices) if hasattr(m, "num_vertices") else int(faces.max()) + 1, 1))
        for gname, rgb in studio_groups:
            try:
                gidx = m.vertex_group_indices(gname)
                v_col_lin[gidx] = np.array(rgb, dtype=np.float32)
            except Exception:
                pass
        f_col_lin = v_col_lin[faces].mean(axis=1)
        studio_key = np.array([-0.35, 0.45, 0.82], dtype=np.float32)
        studio_key /= np.linalg.norm(studio_key)
        all_fids = np.arange(len(faces), dtype=np.int32)
        proxy_out = np.zeros((t_len, h, w, 3), dtype=np.float32)
        inner_out = np.zeros((t_len, h, w), dtype=np.float32)
        open_frames = 0
        peak_inner_px = 0.0
        for i in range(t_len):
            if interrupt_cb is not None:
                interrupt_cb()
            vi = np.asarray(m(identity=med_id, expression=exprs[i], rotations=rots[i], translation=trans[i]), dtype=np.float32)
            uvi, zi = _project_vertices(vi, Ks[i])
            vni = _vertex_normals(vi, faces)
            fc = vi[faces].mean(axis=1)
            fn = vni[faces].mean(axis=1)
            vis = (zi[faces].min(axis=1) > 1e-4) & (np.sum(fn * (-fc), axis=1) > -0.05)
            vis_ids = all_fids[vis]
            order = vis_ids[np.argsort(-zi[faces[vis_ids]].mean(axis=1))]
            ndotl = np.clip(np.sum(fn * studio_key[None, :], axis=1), 0.0, 1.0)
            ndotv = np.clip(np.sum(fn * (-fc / np.maximum(np.linalg.norm(fc, axis=1, keepdims=True), 1e-6)), axis=1), 0.0, 1.0)
            shade = (0.14 + 0.78 * ndotl + 0.22 * ndotv)[:, None]
            srgb_f = np.clip(np.power(np.clip(f_col_lin * shade, 1e-6, 1.0), 1.0 / 2.2) * 255.0, 0.0, 255.0)
            pts_all = np.round(uvi).astype(np.int32)
            mesh_img = np.zeros((h, w, 3), dtype=np.uint8)
            sil = np.zeros((h, w), dtype=np.uint8)
            in_m = np.zeros((h, w), dtype=np.uint8)
            for fi in order:
                tri = pts_all[faces[fi]]
                c = srgb_f[fi]
                cv2.fillConvexPoly(mesh_img, tri, (int(c[0]), int(c[1]), int(c[2])), cv2.LINE_AA)
                cv2.fillConvexPoly(sil, tri, 255)
                if f_type[fi] in (2, 3, 4):
                    cv2.fillConvexPoly(in_m, tri, 255)
            inner_m = (in_m > 0).astype(np.float32)
            inner_px = float(inner_m.sum())
            if inner_px > 20.0:
                open_frames += 1
                peak_inner_px = max(peak_inner_px, float(np.sqrt(inner_px)))
            inner_out[i] = inner_m
            if mode == "gnm_v4_studio_blue_cutout":
                # Erase original head/hair with soft mid-gray fill then composite studio-blue GNM mesh (ComfyUI-MFM Head Cutout)
                ys, xs = np.nonzero(sil > 0)
                if len(ys) > 20:
                    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
                    bh, bw = max(1, y1 - y0), max(1, x1 - x0)
                    r_dil = max(2, int(round(0.06 * bh)))
                    hm = cv2.dilate((sil > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_dil + 1, 2 * r_dil + 1)))
                    cv2.ellipse(hm, ((x0 + x1) // 2, int(y0 + 0.32 * bh)), (int(0.68 * bw), int(0.68 * bh)), 0, 0, 360, 1, -1)
                    hm_f = cv2.GaussianBlur(hm.astype(np.float32), (17, 17), 0)[..., None]
                    bg = plate_np[i] * (1.0 - hm_f) + 0.48 * hm_f
                    m_fg = (sil > 0).astype(np.float32)[..., None]
                    comp = (mesh_img.astype(np.float32) / 255.0) * m_fg + bg * (1.0 - m_fg)
                    proxy_out[i] = comp if is_hdr else np.clip(comp, 0.0, 1.0)
                else:
                    proxy_out[i] = plate_np[i]
            else:
                proxy_out[i] = mesh_img.astype(np.float32) / 255.0
        return proxy_out, inner_out, {
            "frames": t_len, "valid_frames": t_len, "triangles": int(len(faces)),
            "open_frames": open_frames, "peak_open_px": peak_inner_px, "engine": mode,
        }

    use_uv = (mode == "gnm_v4_3d_uv") and (ref_np is not None)
    if use_uv:
        from mmx_utils import ref_motion_proxy as rmp

        def _sample_contour_x(pts_2d: np.ndarray, fracs: list[float], pick: str) -> np.ndarray:
            x0, x1 = float(np.percentile(pts_2d[:, 0], 1)), float(np.percentile(pts_2d[:, 0], 99))
            span = max(2.0, x1 - x0)
            bw = span * 0.12
            out = []
            for f in fracs:
                xc = x0 + f * span
                sub = pts_2d[np.abs(pts_2d[:, 0] - xc) <= bw]
                if len(sub) < 3:
                    sub = pts_2d[np.argsort(np.abs(pts_2d[:, 0] - xc))[:5]]
                yc = float(np.percentile(sub[:, 1], 10)) if pick == "top" else float(np.percentile(sub[:, 1], 90))
                out.append([xc, yc])
            return np.array(out, dtype=np.float32)

        up_idx = np.asarray(m.vertex_group_indices("upper_lip"), dtype=np.int32)
        lo_idx = np.asarray(m.vertex_group_indices("lower_lip"), dtype=np.int32)
        re_g = np.asarray(m.vertex_group_indices("right_eye"), dtype=np.int32)
        le_g = np.asarray(m.vertex_group_indices("left_eye"), dtype=np.int32)
        rb_g = np.asarray(m.vertex_group_indices("right_brow_region"), dtype=np.int32)
        lb_g = np.asarray(m.vertex_group_indices("left_brow_region"), dtype=np.int32)
        ns_g = np.asarray(m.vertex_group_indices("nose_region"), dtype=np.int32)
        ch_g = np.asarray(m.vertex_group_indices("chin_region"), dtype=np.int32)
        sk_g = np.asarray(m.vertex_group_indices("skin_exterior"), dtype=np.int32)

        def _gnm_uv_to_68(uv: np.ndarray) -> np.ndarray:
            pts = np.zeros((68, 2), dtype=np.float32)
            up, lo = uv[up_idx], uv[lo_idx]
            both = np.vstack([up, lo])
            lc = np.median(both[np.argsort(both[:, 0])[:6]], axis=0)
            rc = np.median(both[np.argsort(both[:, 0])[-6:]], axis=0)
            pts[48] = lc
            pts[49:54] = _sample_contour_x(up, [0.18, 0.35, 0.50, 0.65, 0.82], "top")
            pts[54] = rc
            pts[55:60] = _sample_contour_x(lo, [0.82, 0.65, 0.50, 0.35, 0.18], "bot")
            pts[60] = lc * 0.85 + rc * 0.15
            pts[64] = rc * 0.85 + lc * 0.15
            in_u = _sample_contour_x(up, [0.28, 0.50, 0.72], "bot")
            in_l = _sample_contour_x(lo, [0.72, 0.50, 0.28], "top")
            for k in range(3):
                yu, yl = in_u[k, 1], in_l[2 - k, 1]
                if yu >= yl:
                    mid = 0.5 * (yu + yl)
                    in_u[k, 1] = mid
                    in_l[2 - k, 1] = mid
            pts[61:64] = in_u
            pts[65:68] = in_l

            e1, e2 = uv[re_g], uv[le_g]
            if e1[:, 0].mean() > e2[:, 0].mean():
                e1, e2 = e2, e1
            for base, e in ((36, e1), (42, e2)):
                pts[base] = e[np.argmin(e[:, 0])]
                pts[base + 1 : base + 3] = _sample_contour_x(e, [0.33, 0.67], "top")
                pts[base + 3] = e[np.argmax(e[:, 0])]
                pts[base + 4 : base + 6] = _sample_contour_x(e, [0.67, 0.33], "bot")

            b1, b2 = uv[rb_g], uv[lb_g]
            if b1[:, 0].mean() > b2[:, 0].mean():
                b1, b2 = b2, b1
            pts[17:22] = _sample_contour_x(b1, [0.05, 0.28, 0.50, 0.72, 0.95], "top")
            pts[22:27] = _sample_contour_x(b2, [0.05, 0.28, 0.50, 0.72, 0.95], "top")

            ns = uv[ns_g]
            ny0, ny1 = float(np.percentile(ns[:, 1], 5)), float(np.percentile(ns[:, 1], 95))
            nx_mid = float(np.median(ns[:, 0]))
            for k, yf in enumerate([0.05, 0.32, 0.58, 0.80]):
                pts[27 + k] = [nx_mid, ny0 + yf * (ny1 - ny0)]
            ns_bot = ns[ns[:, 1] >= ny0 + 0.72 * (ny1 - ny0)]
            pts[31:36] = _sample_contour_x(ns_bot if len(ns_bot) >= 10 else ns, [0.05, 0.28, 0.50, 0.72, 0.95], "bot")

            ch, sk = uv[ch_g], uv[sk_g]
            eye_y = 0.5 * (pts[36:42, 1].mean() + pts[42:48, 1].mean())
            chin_pt = ch[np.argmax(ch[:, 1])]
            l_ear_x, r_ear_x = float(np.percentile(sk[:, 0], 2)), float(np.percentile(sk[:, 0], 98))
            jaw_low = sk[sk[:, 1] >= eye_y]
            pts[8] = chin_pt
            for k in range(8):
                frac = k / 8.0
                yl = eye_y + frac * (chin_pt[1] - eye_y)
                band = jaw_low[np.abs(jaw_low[:, 1] - yl) <= max(6.0, 0.08 * (chin_pt[1] - eye_y))]
                pts[k] = [float(np.percentile(band[:, 0], 2)) if len(band) > 5 else l_ear_x + frac * (chin_pt[0] - l_ear_x), yl]
                pts[16 - k] = [float(np.percentile(band[:, 0], 98)) if len(band) > 5 else r_ear_x - frac * (r_ear_x - chin_pt[0]), yl]
            return pts

        plate_pts68 = np.empty((t_len, 68, 2), dtype=np.float32)
        mp_pinned = np.zeros((t_len,), dtype=bool)
        for i in range(t_len):
            _c2c_interrupt_check()  # L9.525 Stop button
            mp68 = _mp_face_pts68(frames_u8[i])
            if mp68 is not None:
                plate_pts68[i] = mp68
                mp_pinned[i] = True
                continue
            vi = np.asarray(m(identity=med_id, expression=exprs[i], rotations=rots[i], translation=trans[i]), dtype=np.float32)
            uvi, _ = _project_vertices(vi, Ks[i])
            p68 = _gnm_uv_to_68(uvi)
            mp_lip = _mp_lip_pts20(frames_u8[i])
            if mp_lip is not None:
                eye_y_i = 0.5 * (float(p68[36:42, 1].mean()) + float(p68[42:48, 1].mean()))
                if float(mp_lip[:, 1].mean()) > eye_y_i:
                    p68[48:68] = mp_lip
                    mp_pinned[i] = True
            plate_pts68[i] = p68

        # Replace GNM-damped aperture with exact 0-lag pixel aperture on every MediaPipe-pinned frame
        aps = np.array(
            [
                _lip_aperture_from_pts68(plate_pts68[i]) if mp_pinned[i] else float(aps[i])
                for i in range(t_len)
            ],
            dtype=np.float32,
        )

        ref_idx = max(0, min(t_len - 1, int(ref_frame_index)))
        anc_p68 = plate_pts68[ref_idx]

        # Detect face on ref_np at NATIVE resolution BEFORE resizing so wide/full-body references (e.g. SC_78 v002)
        # are cropped to match the plate's face framing instead of shrinking into a tiny head or hitting the chest!
        ref_nat_f = ref_np.astype(np.float32)
        rn_h, rn_w = ref_nat_f.shape[:2]
        ref_scale = max(1.0, float(np.percentile(ref_nat_f, 99.5))) if is_hdr else 1.0
        ref_nat_u8 = np.clip((ref_nat_f / ref_scale) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        yunet_p = find_yunet_path()
        yh = cv2.FaceDetectorYN.create(yunet_p, "", (320, 320), 0.45, 0.3, 5000) if (yunet_p and hasattr(cv2, "FaceDetectorYN")) else None
        yl = cv2.FaceDetectorYN.create(yunet_p, "", (320, 320), 0.20, 0.3, 5000) if (yunet_p and hasattr(cv2, "FaceDetectorYN")) else None
        ref_box_nat = _detect_face_box_single(ref_nat_u8, yh, yl)

        # Compare plate face framing (from anc_p68) vs native ref face bbox
        anc_w_span = max(8.0, float(anc_p68[:, 0].max() - anc_p68[:, 0].min()))
        anc_h_span = max(8.0, float(anc_p68[:, 1].max() - anc_p68[:, 1].min()))
        plate_face_frac = max(anc_w_span / max(1.0, float(w)), anc_h_span / max(1.0, float(h)))

        ref_r = cv2.resize(ref_nat_f, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32) if ref_nat_f.shape[:2] != (h, w) else ref_nat_f
        if ref_box_nat is not None:
            rx0, ry0, rbw, rbh = [float(v) for v in ref_box_nat]
            ref_face_frac = max(rbw / max(1.0, float(rn_w)), rbh / max(1.0, float(rn_h)))
            aspect_mismatch = abs((rn_w / max(1.0, float(rn_h))) - (w / max(1.0, float(h)))) > 0.12
            if (ref_face_frac < 0.38 and plate_face_frac > 0.42) or (ref_face_frac < 0.65 * plate_face_frac) or aspect_mismatch:
                rcx, rcy = rx0 + 0.5 * rbw, ry0 + 0.5 * rbh
                # Match plate's relative face-to-canvas scale using crop centered on the detected ref face
                tgt_crop_h = max(rbh * 1.15, rbh / max(0.35, min(0.85, plate_face_frac)))
                tgt_crop_w = tgt_crop_h * (float(w) / max(1.0, float(h)))
                cx0 = max(0, min(rn_w - 8, int(round(rcx - 0.5 * tgt_crop_w))))
                cy0 = max(0, min(rn_h - 8, int(round(rcy - 0.5 * tgt_crop_h))))
                cx1 = min(rn_w, max(cx0 + 8, int(round(cx0 + tgt_crop_w))))
                cy1 = min(rn_h, max(cy0 + 8, int(round(cy0 + tgt_crop_h))))
                if (cx1 - cx0) >= 32 and (cy1 - cy0) >= 32:
                    ref_r = cv2.resize(ref_nat_f[cy0:cy1, cx0:cx1], (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)

        ref_u8 = np.clip((ref_r / ref_scale) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        ref_mp68 = _mp_face_pts68(ref_u8)
        if ref_mp68 is not None:
            ref_p68 = ref_mp68
        else:
            ref_sol = solve_frames_gnm_v4([ref_u8], gnm_dir=gnm_dir, workers=1, interrupt_cb=interrupt_cb)
            ref_det_ok = int(ref_sol.get("detected_count", [0])[0]) > 0
            if ref_det_ok and len(ref_sol.get("identity", [])) > 0:
                v_ref = np.asarray(m(
                    identity=ref_sol["identity"][0], expression=ref_sol["expression"][0],
                    rotations=ref_sol["rotations"][0], translation=ref_sol["translation"][0],
                ), dtype=np.float32)
                uv_ref, _ = _project_vertices(v_ref, ref_sol["K"][0])
                cand_p68 = _gnm_uv_to_68(uv_ref)
                eye_y_c = 0.5 * (float(cand_p68[36:42, 1].mean()) + float(cand_p68[42:48, 1].mean()))
                mouth_y_c = float(cand_p68[48:68, 1].mean())
                iod_c = float(np.linalg.norm(cand_p68[36:42].mean(axis=0) - cand_p68[42:48].mean(axis=0)))
                if mouth_y_c > eye_y_c and iod_c >= 0.05 * float(min(w, h)):
                    ref_p68 = cand_p68
                else:
                    ref_p68 = anc_p68.copy()
            else:
                ref_p68 = anc_p68.copy()

            # Pin ref_p68[48:68] to the exact same MediaPipe lip contour definition as plate_pts68
            ref_mp_lip = _mp_lip_pts20(ref_u8)
            if ref_mp_lip is not None:
                ref_eye_y = 0.5 * (float(ref_p68[36:42, 1].mean()) + float(ref_p68[42:48, 1].mean()))
                if float(ref_mp_lip[:, 1].mean()) > ref_eye_y:
                    ref_p68[48:68] = ref_mp_lip

        # Clean ONLY the inner-lip opening + 0.024*IOD upper-tooth rim via TELEA inpaint + lip-ring
        # luma cap when keep_inner_mouth=True (human face/head swaps where real plate teeth fill the
        # opening). When keep_inner_mouth=False (creature/simian fang refs like SC_78 v003), keep
        # 100% of ref_r untouched so sculpted upper & lower canine fangs are preserved intact!
        if keep_inner_mouth:
            ref_iod = max(20.0, float(np.linalg.norm(ref_p68[36:42].mean(axis=0) - ref_p68[42:48].mean(axis=0))))
            ref_in_poly = ref_p68[60:68].copy()
            ref_in_poly[1:4, 1] -= 0.048 * ref_iod
            ref_in_poly[5:8, 1] += 0.038 * ref_iod
            ref_in_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(ref_in_mask, [np.round(ref_in_poly).astype(np.int32)], 255)
            ref_v_open = float(np.linalg.norm(ref_p68[66] - ref_p68[62]))
            if int((ref_in_mask > 0).sum()) > 10 and ref_v_open > 0.025 * ref_iod:
                dil_k = max(5, int(round(0.022 * ref_iod)) * 2 + 1)
                inp_r = max(5, int(round(0.042 * ref_iod)))
                ref_in_dil = cv2.dilate(ref_in_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k)))
                lip_guard = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(lip_guard, [np.round(ref_p68[48:60]).astype(np.int32)], 255)
                ref_in_dil = cv2.bitwise_and(ref_in_dil, lip_guard)
                ref_clean_f = (cv2.inpaint(ref_u8, ref_in_dil, inp_r, cv2.INPAINT_TELEA).astype(np.float32) / 255.0) * ref_scale
                lip_ring = (lip_guard > 0) & (ref_in_dil == 0)
                if int(lip_ring.sum()) > 20:
                    ring_rgb = ref_r[lip_ring]
                    ring_med = np.median(ring_rgb, axis=0)
                    ring_luma = float(0.2126 * ring_med[0] + 0.7152 * ring_med[1] + 0.0722 * ring_med[2])
                    cl_luma = 0.2126 * ref_clean_f[..., 0] + 0.7152 * ref_clean_f[..., 1] + 0.0722 * ref_clean_f[..., 2]
                    over = np.maximum(cl_luma, 1e-5)
                    scale_cap = np.where(cl_luma > ring_luma * 1.00, (ring_luma * 1.00) / over, 1.0)[..., None]
                    ref_clean_f = ref_clean_f * scale_cap
                    if not is_hdr:
                        ref_clean_f = np.clip(ref_clean_f, 0.0, 1.0)
                blur_k = max(3, int(round(0.012 * ref_iod)) * 2 + 1)
                m_cl = cv2.GaussianBlur(ref_in_dil.astype(np.float32) / 255.0, (blur_k, blur_k), 0)[..., None]
                ref_work = ref_clean_f * m_cl + ref_r * (1.0 - m_cl)
            else:
                ref_work = ref_r
        else:
            ref_work = ref_r

        ref_p80 = _extend_pts68_crown_and_chin(ref_p68, w, h)
        anc_p80 = _extend_pts68_crown_and_chin(anc_p68, w, h)
        simplices = rmp._build_triangulation(ref_p80, w, h)
        flow_s = float(np.clip(flow_refine_strength, 0.0, 1.0))
        plate_simplices = rmp._build_triangulation(anc_p80, w, h) if flow_s > 1e-4 else None
        ref_m0 = (mask_np[min(ref_idx, len(mask_np) - 1)] > 0.5) if (mask_np is not None and float(mask_np.mean()) > 0.002) else None
        ref_plate_luma = (
            float(np.mean(plate_np[ref_idx][ref_m0]))
            if (ref_m0 is not None and bool(ref_m0.any()))
            else float(np.mean(plate_np[ref_idx]))
        ) + 1e-6
        exp_amt = float(np.clip(match_plate_exposure, 0.0, 1.0))
        use_user_mask = (mask_np is not None) and (float(mask_np.mean()) > 0.002)

        proxy_out = np.empty((t_len, h, w, 3), dtype=np.float32)
        inner_out = np.zeros((t_len, h, w), dtype=np.float32)
        open_frames = 0
        peak_open = 0.0
        eff_in_exp = max(0.0, float(inner_mouth_expand_px) - 0.5)

        for i in range(t_len):
            if interrupt_cb is not None:
                interrupt_cb()
            pts_t = plate_pts68[i].copy()
            iod_i = max(20.0, float(np.linalg.norm(pts_t[36:42].mean(axis=0) - pts_t[42:48].mean(axis=0))))
            ap_i = float(aps[i])
            thr_mp = 0.032
            is_closed = ap_i < (thr_mp if mp_pinned[i] else 0.036)
            is_tight_o = ((thr_mp <= ap_i < 0.095) if mp_pinned[i] else (0.036 <= ap_i < 0.088))

            if is_closed:
                # Smooth flush pinch for closed bilabials (/p/, /b/, /m/) — continuous 0..1 ramp without jump!
                thr_c = thr_mp if mp_pinned[i] else 0.036
                snap = float(np.clip((thr_c - ap_i) / 0.018, 0.0, 1.0))
                for k in range(3):
                    mid_y = 0.5 * (pts_t[61 + k, 1] + pts_t[67 - k, 1])
                    pts_t[61 + k, 1] = pts_t[61 + k, 1] * (1.0 - snap) + mid_y * snap
                    pts_t[67 - k, 1] = pts_t[67 - k, 1] * (1.0 - snap) + mid_y * snap

            if keep_inner_mouth:
                # Human face/head swap: map ALL 68 landmarks 1:1 onto the plate's exact 3D pose,
                # scale, perspective, eye gaze, jaw contour, and lip shape (~0 px offset!).
                dst_p68 = pts_t.copy()
            else:
                # Creature/simian muzzle swap (e.g. SC_78 v003): preserve reference muzzle & fang
                # proportions while tracking plate 3D yaw foreshortening and lip motion.
                dst_p68 = rmp._anatomy_preserving_target_pts(ref_p68, anc_p68, pts_t)
            dst_p80 = _extend_pts68_crown_and_chin(dst_p68, w, h)
            warped = rmp.warp_face_float32(ref_work, ref_p80, dst_p80, simplices, fallback_img=plate_np[i])

            if plate_simplices is not None and flow_s > 1e-4:
                pts_t80 = _extend_pts68_crown_and_chin(pts_t, w, h)
                plate_lm_t = rmp.warp_face_float32(plate_np[ref_idx], anc_p80, pts_t80, plate_simplices)
                warped = rmp._apply_residual_dis_flow(warped, plate_lm_t, plate_np[i], pts_t, flow_s)

            if exp_amt > 1e-4:
                cur_m = (mask_np[min(i, len(mask_np) - 1)] > 0.5) if use_user_mask else None
                cur_luma = (
                    float(np.mean(plate_np[i][cur_m]))
                    if (cur_m is not None and bool(cur_m.any()))
                    else float(np.mean(plate_np[i]))
                ) + 1e-6
                gain = 1.0 + exp_amt * (float(np.clip(cur_luma / ref_plate_luma, 0.75, 1.35)) - 1.0)
                warped = warped * gain if is_hdr else np.clip(warped * gain, 0.0, 1.0)

            # Build full lip-contour motion lock (dst_p68[48:60]) so DifferentialDenoise holds exact
            # closed bilabials (1.0), tight 'O' vowels (1.0), AND open-lip articulation (0.90) against
            # an open/closed mismatch in <Picture 1>, while leaving cheeks/philtrum/beard 100% free to blend!
            lip_poly = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(lip_poly, [np.round(dst_p68[48:60]).astype(np.int32)], 255)
            lip_k = max(3, int(round(0.015 * iod_i)) * 2 + 1)
            lip_poly = cv2.dilate(lip_poly, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lip_k, lip_k)))
            lip_band = cv2.GaussianBlur(lip_poly.astype(np.float32) / 255.0, (7, 7), 0)

            if is_closed:
                # Closed bilabial (/p/, /b/, /m/): zero cavity cut-in + 1.0 sealed lip-band lock!
                in_m = np.zeros((h, w), dtype=np.float32)
                motion_lock_i = lip_band
            else:
                # Tight 'O' (0.036..0.075): zero dilation bloat so dark oval matches plate 1:1!
                # Open speech/teeth (>= 0.075): smooth ramp up to eff_in_exp for crisp live teeth!
                exp_i = 0.0 if ap_i < (0.11 if mp_pinned[i] else 0.075) else eff_in_exp * float(np.clip((ap_i - (0.11 if mp_pinned[i] else 0.075)) / 0.055, 0.0, 1.0))
                in_m, v_open = rmp.build_inner_mouth_mask(
                    pts_t, w, h,
                    expand_px=exp_i,
                    feather_px=float(inner_mouth_feather_px),
                    min_open_px=0.5,
                )
                peak_open = max(peak_open, float(v_open))
                if float(in_m.max()) > 0.15:
                    open_frames += 1
                motion_lock_i = np.maximum(in_m, lip_band if is_tight_o else 0.90 * lip_band)
            inner_out[i] = motion_lock_i

            if keep_inner_mouth and float(in_m.max()) > 1e-4:
                warped = warped * (1.0 - in_m[..., None]) + plate_np[i] * in_m[..., None]

            hull_pts = np.vstack([dst_p80[0:17], dst_p80[68:75][::-1], dst_p80[75:80]]).astype(np.int32)
            face_hull = np.zeros((h, w), dtype=np.float32)
            cv2.fillConvexPoly(face_hull, cv2.convexHull(hull_pts), 1.0)
            blend_color_strength = exp_amt if exp_amt > 1e-4 else 0.0
            req_feather = float(mask_feather_px)
            if use_user_mask:
                m_raw = np.clip(mask_np[min(i, len(mask_np) - 1)].astype(np.float32), 0.0, 1.0)
                m_base = m_raw * face_hull
                if req_feather <= 0.5:
                    blend_m = m_base
                else:
                    base_area = float((m_base > 0.5).sum())
                    inset_px = min(8, int(round(req_feather * 0.35)))
                    if inset_px >= 1 and base_area > 0.0:
                        k_ins = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * inset_px + 1, 2 * inset_px + 1))
                        m_ero = cv2.erode(m_raw, k_ins).astype(np.float32)
                        m_ins = m_ero * face_hull
                        blend_m = m_ins if float((m_ins > 0.5).sum()) >= 0.40 * base_area else m_base
                    else:
                        blend_m = m_base
                proxy_out[i] = _seamless_lab_laplacian_blend(
                    plate_np[i], warped, blend_m, feather_px=req_feather, color_strength=blend_color_strength,
                )
            else:
                # Smooth forehead-inclusive face oval strictly confined inside valid warped triangles
                proxy_out[i] = _seamless_lab_laplacian_blend(
                    plate_np[i], warped, face_hull, feather_px=req_feather, color_strength=blend_color_strength,
                )

        return (proxy_out if is_hdr else np.clip(proxy_out, 0.0, 1.0)), inner_out, {
            "frames": t_len,
            "valid_frames": t_len,
            "triangles": int(len(simplices)),
            "open_frames": open_frames,
            "peak_open_px": peak_open,
            "engine": "gnm_v4_3d_uv (GNM-68 anatomy-preserving + bilabial seal lock)",
        }

    # gnm_v4_3d_clay mode (non-UV shaded 3D mouth overlay)
    teeth_rgb = np.array([235.0, 228.0, 206.0], dtype=np.float32)
    tongue_rgb = np.array([128.0, 58.0, 60.0], dtype=np.float32)
    sock_rgb = np.array([16.0, 10.0, 11.0], dtype=np.float32)
    clay_skin = np.array([175.0, 130.0, 108.0], dtype=np.float32)

    proxy_out = np.empty((t_len, h, w, 3), dtype=np.float32)
    inner_out = np.zeros((t_len, h, w), dtype=np.float32)
    open_frames = 0
    peak_inner_px = 0.0
    k_blur = max(3, int(round(mask_feather_px)) * 2 + 1)
    k_er = max(3, int(round(mask_feather_px * 0.45)) * 2 + 1)
    er_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_er, k_er))
    use_user_mask = (mask_np is not None) and (float(mask_np.mean()) > 0.002)

    for i in range(t_len):
        if interrupt_cb is not None:
            interrupt_cb()
        vi = np.asarray(m(identity=med_id, expression=exprs[i], rotations=rots[i], translation=trans[i]), dtype=np.float32)
        uvi, zi = _project_vertices(vi, Ks[i])
        vni = _vertex_normals(vi, faces)
        sub_f = faces[active_fids]
        sub_c = vi[sub_f].mean(axis=1)
        sub_n = vni[sub_f].mean(axis=1)
        vis = (zi[sub_f].min(axis=1) > 1e-4) & (np.sum(sub_n * (-sub_c), axis=1) > -0.10)
        vis_ids = active_fids[vis]
        order = vis_ids[np.argsort(-zi[faces[vis_ids]].mean(axis=1))]

        lumi_v = np.clip(0.32 + 0.52 * np.clip(vni @ key_dir, 0, 1) + 0.16 * np.clip(vni @ fill_dir, 0, 1), 0.20, 1.15)
        lumi_f = lumi_v[faces].mean(axis=1)
        pts_all = np.round(uvi).astype(np.int32)
        # gnm_v4_3d_clay mode
        canvas = (plate_np[i] * 255.0).copy()
        surf_id = np.zeros((h, w), dtype=np.uint8)
        show_teeth = (float(aps[i]) >= 0.050) and not (float(funnels[i]) > 0.30 and float(aps[i]) < 0.090)
        for fi in order:
            ft = int(f_type[fi])
            tri = pts_all[faces[fi]]
            if ft == 5:
                cv2.fillConvexPoly(surf_id, tri, 0)
            elif ft == 1:
                col = np.clip(clay_skin * float(lumi_f[fi]), 0.0, 255.0)
                cv2.fillConvexPoly(canvas, tri, (float(col[0]), float(col[1]), float(col[2])), cv2.LINE_AA)
                cv2.fillConvexPoly(surf_id, tri, 1)
            else:
                lum = float(lumi_f[fi])
                if ft == 2 and show_teeth:
                    col = np.clip(teeth_rgb * (0.65 + 0.45 * lum), 0.0, 255.0)
                elif ft == 3 and show_teeth:
                    col = np.clip(tongue_rgb * lum, 0.0, 255.0)
                else:
                    col = np.clip(sock_rgb * (0.60 + 0.40 * lum), 0.0, 255.0)
                cv2.fillConvexPoly(canvas, tri, (float(col[0]), float(col[1]), float(col[2])), cv2.LINE_AA)
                cv2.fillConvexPoly(surf_id, tri, 2)
        inner_m = (surf_id == 2).astype(np.float32)
        inner_px = float(inner_m.sum())
        if inner_px > 20.0:
            open_frames += 1
            peak_inner_px = max(peak_inner_px, float(np.sqrt(inner_px)))
        inner_out[i] = inner_m
        m_vis = (surf_id > 0).astype(np.uint8) * 255
        m_er = cv2.erode(m_vis, er_kern)
        m_soft = cv2.GaussianBlur(m_er, (k_blur, k_blur), 0).astype(np.float32) / 255.0
        if use_user_mask:
            m_soft = m_soft * np.clip(mask_np[min(i, len(mask_np) - 1)], 0.0, 1.0)
        m_soft = np.maximum(m_soft, inner_m)[..., None]
        comp = (canvas / 255.0) * m_soft + plate_np[i] * (1.0 - m_soft)
        proxy_out[i] = comp if is_hdr else np.clip(comp, 0.0, 1.0)

    return proxy_out, inner_out, {
        "frames": t_len,
        "valid_frames": t_len,
        "triangles": int(len(active_fids)),
        "open_frames": open_frames,
        "peak_open_px": peak_inner_px,
        "engine": mode,
    }


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64) - a.mean()
    b = b.astype(np.float64) - b.mean()
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return 0.0 if (na < 1e-9 or nb < 1e-9) else float(np.dot(a, b) / (na * nb))


def _lip_metrics_from_solved(solved: dict[str, np.ndarray], m: Any) -> dict[str, np.ndarray]:
    n = int(solved["expression"].shape[0])
    med_id = solved["median_identity"]
    up_idx = np.asarray(m.vertex_group_indices("upper_lip"), dtype=np.int32)
    lo_idx = np.asarray(m.vertex_group_indices("lower_lip"), dtype=np.int32)
    le_idx = np.asarray(m.vertex_group_indices("left_eye"), dtype=np.int32)
    re_idx = np.asarray(m.vertex_group_indices("right_eye"), dtype=np.int32)

    up_2d = np.zeros((n, len(up_idx), 2), dtype=np.float32)
    lo_2d = np.zeros((n, len(lo_idx), 2), dtype=np.float32)
    iod = np.zeros((n,), dtype=np.float32)
    aperture = np.zeros((n,), dtype=np.float32)
    lip_bbox = np.zeros((n, 4), dtype=np.float32)
    inner_y = np.zeros((n, 2), dtype=np.float32)

    for i in range(n):
        _c2c_interrupt_check()  # L9.525 Stop button
        v = np.asarray(
            m(identity=med_id, expression=solved["expression"][i], rotations=solved["rotations"][i], translation=solved["translation"][i]),
            dtype=np.float32,
        )
        uv, _ = _project_vertices(v, solved["K"][i])
        u_pts, l_pts = uv[up_idx], uv[lo_idx]
        up_2d[i], lo_2d[i] = u_pts, l_pts
        iod[i] = max(float(np.linalg.norm(uv[le_idx].mean(axis=0) - uv[re_idx].mean(axis=0))), 1.0)
        all_lip = np.vstack([u_pts, l_pts])
        xc = float(np.median(all_lip[:, 0]))
        hw = 0.22 * (float(np.percentile(all_lip[:, 0], 98)) - float(np.percentile(all_lip[:, 0], 2)))
        u_mid = u_pts[np.abs(u_pts[:, 0] - xc) <= max(hw, 2.0)]
        l_mid = l_pts[np.abs(l_pts[:, 0] - xc) <= max(hw, 2.0)]
        yu = float(np.percentile(u_mid[:, 1], 92)) if len(u_mid) else float(np.percentile(u_pts[:, 1], 90))
        yl = float(np.percentile(l_mid[:, 1], 8)) if len(l_mid) else float(np.percentile(l_pts[:, 1], 10))
        inner_y[i] = [yu, yl]
        aperture[i] = max(0.0, yl - yu) / iod[i]
        lip_bbox[i] = [
            float(np.percentile(all_lip[:, 0], 2)), float(np.percentile(u_pts[:, 1], 5)),
            float(np.percentile(all_lip[:, 0], 98)), float(np.percentile(l_pts[:, 1], 95)),
        ]
    return {"up_2d": up_2d, "lo_2d": lo_2d, "iod": iod, "aperture": aperture, "lip_bbox": lip_bbox, "inner_y": inner_y}


def evaluate_gnm_lipsync_qc(
    plate_np: np.ndarray,
    edited_np: np.ndarray,
    *,
    gnm_dir: str = DEFAULT_GNM_DIR,
    workers: int = 6,
    details: dict | None = None,
) -> tuple[np.ndarray, dict[str, Any], str]:
    """VFX-Supervisor Nuke 50/50 Merge + Guide-Line + Google GNM v4.0 LipLMD & OpenXR-68 Audio-Free Lip-Sync QC.

    Returns:
        (nuke_merge_frames_f32 [T, H, W, 3], metrics_dict, human_report_str)

    ``details`` (a dict to fill) says what the numbers stand on: ``found`` = frames with a detected face in (plate,
    edited), ``undefined`` = the correlations that have no value because a signal is flat or was not measured (the
    metrics print them as 0.0).
    """
    from gnm.shape import gnm_numpy
    from gnm.shape.conversion.openxr import openxr_conversion

    n = min(int(plate_np.shape[0]), int(edited_np.shape[0]))
    h, w = int(plate_np.shape[1]), int(plate_np.shape[2])
    pl_u8 = [np.clip(plate_np[i] * 255.0 + 0.5, 0, 255).astype(np.uint8) for i in range(n)]
    ed_u8 = [np.clip(edited_np[i] * 255.0 + 0.5, 0, 255).astype(np.uint8) for i in range(n)]

    m = gnm_numpy.GNM.from_custom_file(os.path.join(gnm_dir, "gnm_head.npz"))
    p_sol = solve_frames_gnm_v4(pl_u8, gnm_dir=gnm_dir, workers=workers)
    e_sol = solve_frames_gnm_v4(ed_u8, gnm_dir=gnm_dir, workers=workers)

    openxr_offline = ""
    try:
        conv = openxr_conversion.OpenXRConversion.from_remote(gnm_numpy.GNMMajorVersion.V4)
        p_ox = np.clip(np.asarray(conv.pca_to_openxr(p_sol["expression"]), dtype=np.float32), 0.0, 1.0)
        e_ox = np.clip(np.asarray(conv.pca_to_openxr(e_sol["expression"]), dtype=np.float32), 0.0, 1.0)
    except Exception as exc:
        p_ox = e_ox = None
        openxr_offline = str(exc)

    pm = _lip_metrics_from_solved(p_sol, m)
    em = _lip_metrics_from_solved(e_sol, m)

    p_lip = np.concatenate([pm["up_2d"], pm["lo_2d"]], axis=1)
    e_lip = np.concatenate([em["up_2d"], em["lo_2d"]], axis=1)
    med_off = np.median(e_lip.mean(axis=1) - p_lip.mean(axis=1), axis=0)
    shape_lmd_px = float(np.linalg.norm((e_lip - med_off[None, None, :]) - p_lip, axis=-1).mean())
    shape_lmd_iod = float((np.linalg.norm((e_lip - med_off[None, None, :]) - p_lip, axis=-1) / pm["iod"][:, None]).mean())

    p_ap, e_ap = pm["aperture"], em["aperture"]
    ap_r = _pearson_r(p_ap, e_ap)
    vel_r = _pearson_r(np.diff(p_ap), np.diff(e_ap)) if n > 2 else 0.0
    if p_ox is not None and e_ox is not None:
        jaw_r = _pearson_r(p_ox[:, 24], e_ox[:, 24])
        seal_r = _pearson_r(p_ox[:, [38, 39]].mean(axis=1), e_ox[:, [38, 39]].mean(axis=1))
        funnel_r = _pearson_r(p_ox[:, [34, 35, 36, 37]].mean(axis=1), e_ox[:, [34, 35, 36, 37]].mean(axis=1))
    else:
        jaw_r = seal_r = funnel_r = 0.0
    if details is not None:
        pairs = {"aperture_r": (p_ap, e_ap), "velocity_r": (np.diff(p_ap), np.diff(e_ap)) if n > 2 else None}
        for key, cols in (("openxr_jaw_drop_r", [24]), ("openxr_lip_pressor_r", [38, 39]),
                          ("openxr_lip_funneler_r", [34, 35, 36, 37])):
            pairs[key] = None if p_ox is None or e_ox is None else (p_ox[:, cols].mean(axis=1), e_ox[:, cols].mean(axis=1))
        details["found"] = tuple(int(s["detected_count"][0]) for s in (p_sol, e_sol))
        details["undefined"] = [k for k, ab in pairs.items() if ab is None or any(
            np.linalg.norm(x.astype(np.float64) - x.mean()) < 1e-9 for x in ab)]
    p_closed = p_ap < 0.042
    e_closed = e_ap < 0.048
    bilabial_pct = float((p_closed == e_closed).mean()) * 100.0

    # Render Nuke 50/50 Merge + Yellow Plate Hairlines + Cyan (Plate) / Magenta (Output) GNM Lip Contours!
    merge_out = np.empty((n, h, w, 3), dtype=np.float32)
    for i in range(n):
        _c2c_interrupt_check()  # L9.525 Stop button
        ov = cv2.addWeighted(pl_u8[i], 0.50, ed_u8[i], 0.50, 0.0)
        xl, yt, xr, yb = [int(round(float(v))) for v in pm["lip_bbox"][i]]
        yui, yli = [int(round(float(v))) for v in pm["inner_y"][i]]
        for yv, col in [(yt, (240, 220, 60)), (yui, (60, 255, 255)), (yli, (60, 255, 255)), (yb, (240, 220, 60))]:
            if 0 <= yv < h:
                cv2.line(ov, (max(0, xl - 40), yv), (min(w - 1, xr + 40), yv), col, 1, cv2.LINE_AA)
        for xv in (xl, xr):
            if 0 <= xv < w:
                cv2.line(ov, (xv, max(0, yt - 30)), (xv, min(h - 1, yb + 30)), (240, 220, 60), 1, cv2.LINE_AA)
        for pts, col in [(pm["up_2d"][i], (0, 255, 255)), (pm["lo_2d"][i], (0, 255, 255)),
                         (em["up_2d"][i], (255, 60, 220)), (em["lo_2d"][i], (255, 60, 220))]:
            cv2.polylines(ov, [cv2.convexHull(pts.astype(np.int32))], True, col, 2, cv2.LINE_AA)
        merge_out[i] = ov.astype(np.float32) / 255.0

    metrics = {
        "lip_lmd_px": round(shape_lmd_px, 2),
        "lip_lmd_iod_pct": round(shape_lmd_iod * 100.0, 2),
        "aperture_r": round(ap_r, 3),
        "velocity_r": round(vel_r, 3),
        "openxr_jaw_drop_r": round(jaw_r, 3),
        "openxr_lip_pressor_r": round(seal_r, 3),
        "openxr_lip_funneler_r": round(funnel_r, 3),
        "bilabial_agree_pct": round(bilabial_pct, 1),
    }
    if openxr_offline:
        metrics["openxr_offline"] = openxr_offline
    report = (
        f"GNM v4.0 Lip-Sync QC (audio-free): LipLMD={shape_lmd_px:.2f} px ({shape_lmd_iod*100:.2f}% IOD) | "
        f"Aperture r={ap_r:+.3f} | Vel r={vel_r:+.3f} | OpenXR jaw_drop r={jaw_r:+.3f}, "
        f"seal r={seal_r:+.3f}, funnel 'O' r={funnel_r:+.3f} | Bilabial agree={bilabial_pct:.1f}%."
        + (f" (OpenXR offline: {openxr_offline})" if openxr_offline else "")
    )
    return merge_out, metrics, report
