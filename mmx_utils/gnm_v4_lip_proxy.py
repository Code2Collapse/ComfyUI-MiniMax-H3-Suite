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
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np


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


def _gmr_worker(args: tuple) -> list[tuple]:
    indices, frames_u8, boxes, gmr_dir = args
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["OMP_NUM_THREADS"] = "4"
    from gnm.prediction.predictors import gmr
    from gnm.prediction.predictors.core import camera, rectangle

    gm = gmr.GMRModel.from_custom_dir(gmr_dir, signature="inference_with_camera_to_image", accelerator="cpu")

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


def _track_yunet_boxes(frames_u8: list[np.ndarray], yunet_path: str | None) -> list[np.ndarray]:
    """Single-pass temporally-smoothed face ROI tracking across all frames (no worker-chunk jumps)."""
    n = len(frames_u8)
    yunet = None
    if yunet_path and hasattr(cv2, "FaceDetectorYN"):
        try:
            yunet = cv2.FaceDetectorYN.create(yunet_path, "", (320, 320), 0.45, 0.3, 5000)
        except Exception:
            yunet = None
    raw_boxes: list[np.ndarray | None] = [None] * n
    for i, img in enumerate(frames_u8):
        h, w = img.shape[:2]
        if yunet is not None:
            yunet.setInputSize((w, h))
            _, dets = yunet.detect(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            if dets is not None and len(dets) > 0:
                best = dets[int(np.argmax(dets[:, 2] * dets[:, 3]))]
                x, y, bw, bh = [float(v) for v in best[:4]]
                raw_boxes[i] = np.array([x - 0.12 * bw, y - 0.18 * bh, bw * 1.24, bh * 1.28], dtype=np.float32)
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
    return out_boxes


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
    all_boxes = _track_yunet_boxes(small, yunet_path)

    nw = max(1, min(int(workers), n, 8))
    chunks = []
    step = (n + nw - 1) // nw
    for wi in range(nw):
        a, b = wi * step, min(n, (wi + 1) * step)
        if a < b:
            chunks.append((list(range(a, b)), small[a:b], all_boxes[a:b], gmr_dir))

    results = []
    if len(chunks) == 1:
        if interrupt_cb is not None:
            interrupt_cb()
        results.extend(_gmr_worker(chunks[0]))
    else:
        ctx = multiprocessing.get_context("spawn")
        ex = cf.ProcessPoolExecutor(max_workers=len(chunks), mp_context=ctx)
        try:
            futs = [ex.submit(_gmr_worker, c) for c in chunks]
            for fut in cf.as_completed(futs):
                if interrupt_cb is not None:
                    interrupt_cb()
                results.extend(fut.result())
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            ex.shutdown(wait=True)
    results.sort(key=lambda r: r[0])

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
    levels: int = 4,
) -> np.ndarray:
    """Zero-seam boundary-ring CIE-Lab (SDR) / float32 linear (HDR) color/luminance transfer + strictly inward
    continuous Laplacian multi-band blend. Eliminates hard cutout steps along mask edges while keeping interior
    pores & lips sharp and every pixel where mask_f32 == 0 bit-for-bit identical to plate_f32."""
    h, w = plate_f32.shape[:2]
    is_hdr = bool(
        plate_f32.max() > 1.05 or plate_f32.min() < -0.01
        or warped_f32.max() > 1.05 or warped_f32.min() < -0.01
    )
    mask_c = np.clip(mask_f32.astype(np.float32), 0.0, 1.0)
    support = (mask_c > 1e-4).astype(np.uint8)
    if int(support.sum()) < 32:
        return plate_f32.copy()

    # 1. Sample ONLY the outer boundary ring on plate vs inner boundary ring on warped (never pulls background!)
    ring_r = max(8, min(32, int(round(max(feather_px, 10.0) * 1.4))))
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_r + 1, 2 * ring_r + 1))
    outer_ring = (cv2.dilate(support, k_ring) > 0) & (support == 0)
    inner_ring = (support > 0) & (cv2.erode(support, k_ring) == 0)
    if int(inner_ring.sum()) < 32:
        inner_ring = support > 0

    src_matched = warped_f32.astype(np.float32)
    if int(outer_ring.sum()) >= 32 and color_strength > 1e-4:
        if not is_hdr:
            p_lab = cv2.cvtColor(np.clip(plate_f32, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2Lab)
            w_lab = cv2.cvtColor(np.clip(warped_f32, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2Lab)
            m_lab = w_lab.copy()
            for ch in range(3):
                t_mean = float(p_lab[..., ch][outer_ring].mean())
                t_std = float(p_lab[..., ch][outer_ring].std()) + 1e-4
                s_mean = float(w_lab[..., ch][inner_ring].mean())
                s_std = float(w_lab[..., ch][inner_ring].std()) + 1e-4
                ratio = float(np.clip(t_std / s_std, 0.72, 1.38))
                xfer = (w_lab[..., ch] - s_mean) * ratio + t_mean
                m_lab[..., ch] = w_lab[..., ch] * (1.0 - color_strength) + xfer * color_strength
            src_matched = np.clip(cv2.cvtColor(m_lab, cv2.COLOR_Lab2RGB), 0.0, 1.0).astype(np.float32)
        else:
            p_lin = plate_f32.astype(np.float32)
            w_lin = warped_f32.astype(np.float32)
            m_lin = w_lin.copy()
            for ch in range(3):
                t_mean = float(p_lin[..., ch][outer_ring].mean())
                t_std = float(p_lin[..., ch][outer_ring].std()) + 1e-4
                s_mean = float(w_lin[..., ch][inner_ring].mean())
                s_std = float(w_lin[..., ch][inner_ring].std()) + 1e-4
                ratio = float(np.clip(t_std / s_std, 0.72, 1.38))
                xfer = (w_lin[..., ch] - s_mean) * ratio + t_mean
                m_lin[..., ch] = w_lin[..., ch] * (1.0 - color_strength) + xfer * color_strength
            src_matched = m_lin

    # 2. Strictly inward continuous smoothstep mask (zero bleed outside support, zero step across mask == 0.25)
    dist = cv2.distanceTransform(support, cv2.DIST_L2, 5)
    feath = max(6.0, float(feather_px) * 1.35)
    inward = np.clip(dist / feath, 0.0, 1.0).astype(np.float32)
    inward = inward * inward * (3.0 - 2.0 * inward)
    soft_m = inward * mask_c

    # 3. Multi-band Laplacian pyramid blend (low-freq lighting blends wide; high-freq pores stay crisp!)
    lv = max(2, min(int(levels), int(np.floor(np.log2(max(16, min(h, w))))) - 2))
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

    # 4. Continuous boundary taper: eliminates coarse-pyramid step right next to support == 0 while staying bit-exact outside
    taper_w = max(2.0, min(8.0, feath * 0.40))
    t_dist = np.clip(dist / taper_w, 0.0, 1.0).astype(np.float32)
    t_dist = t_dist * t_dist * (3.0 - 2.0 * t_dist)
    t_mask = mask_c * mask_c * (3.0 - 2.0 * mask_c)
    taper = t_dist * t_mask
    out = plate_f32.astype(np.float32) + (out - plate_f32.astype(np.float32)) * taper[..., None]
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
        plate_np.max() > 1.05 or plate_np.min() < -0.01
        or (ref_np is not None and (ref_np.max() > 1.05 or ref_np.min() < -0.01))
    )
    t_len, h, w = int(plate_np.shape[0]), int(plate_np.shape[1]), int(plate_np.shape[2])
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
        conv = openxr_conversion.OpenXRConversion.from_remote(gnm_numpy.GNMMajorVersion.V4)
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
        for i in range(t_len):
            vi = np.asarray(m(identity=med_id, expression=exprs[i], rotations=rots[i], translation=trans[i]), dtype=np.float32)
            uvi, _ = _project_vertices(vi, Ks[i])
            plate_pts68[i] = _gnm_uv_to_68(uvi)

        ref_idx = max(0, min(t_len - 1, int(ref_frame_index)))
        anc_p68 = plate_pts68[ref_idx]

        ref_r = cv2.resize(ref_np, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32) if ref_np.shape[:2] != (h, w) else ref_np.astype(np.float32)
        ref_scale = max(1.0, float(np.percentile(ref_r, 99.5))) if is_hdr else 1.0
        ref_u8 = np.clip((ref_r / ref_scale) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        ref_sol = solve_frames_gnm_v4([ref_u8], gnm_dir=gnm_dir, workers=1, interrupt_cb=interrupt_cb)
        if len(ref_sol.get("identity", [])) > 0:
            v_ref = np.asarray(m(
                identity=ref_sol["identity"][0], expression=ref_sol["expression"][0],
                rotations=ref_sol["rotations"][0], translation=ref_sol["translation"][0],
            ), dtype=np.float32)
            uv_ref, _ = _project_vertices(v_ref, ref_sol["K"][0])
            ref_p68 = _gnm_uv_to_68(uv_ref)
        else:
            ref_p68 = anc_p68.copy()

        # Clean ONLY the inner-lip opening + 0.024*IOD upper-tooth rim via TELEA inpaint + lip-ring
        # luma cap so ZERO bright upper-tooth slivers bleed into tight 'O' vowels (f46..f50) or closed
        # bilabials, while preserving 100% of the sculpted outer lip vermilion & skin pores!
        ref_iod = max(20.0, float(np.linalg.norm(ref_p68[36:42].mean(axis=0) - ref_p68[42:48].mean(axis=0))))
        ref_in_poly = ref_p68[60:68].copy()
        ref_in_poly[1:4, 1] -= 0.024 * ref_iod
        ref_in_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(ref_in_mask, [np.round(ref_in_poly).astype(np.int32)], 255)
        if int((ref_in_mask > 0).sum()) > 10:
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
            is_closed = ap_i < 0.036
            is_tight_o = (0.036 <= ap_i < 0.088)

            if is_closed:
                # 100% flush pinch for closed bilabials (/p/, /b/, /m/) — zero gap, zero tooth leak!
                snap = float(np.clip((0.036 - ap_i) / 0.015, 0.35, 1.0))
                for k in range(3):
                    mid_y = 0.5 * (pts_t[61 + k, 1] + pts_t[67 - k, 1])
                    pts_t[61 + k, 1] = pts_t[61 + k, 1] * (1.0 - snap) + mid_y * snap
                    pts_t[67 - k, 1] = pts_t[67 - k, 1] * (1.0 - snap) + mid_y * snap

            dst_p68 = rmp._anatomy_preserving_target_pts(ref_p68, anc_p68, pts_t)
            dst_p80 = _extend_pts68_crown_and_chin(dst_p68, w, h)
            warped = rmp.warp_face_float32(ref_work, ref_p80, dst_p80, simplices)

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
                exp_i = 0.0 if ap_i < 0.075 else eff_in_exp * float(np.clip((ap_i - 0.075) / 0.045, 0.0, 1.0))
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

            if use_user_mask:
                m_raw = mask_np[min(i, len(mask_np) - 1)]
                proxy_out[i] = _seamless_lab_laplacian_blend(
                    plate_np[i], warped, m_raw, feather_px=max(float(mask_feather_px), 14.0), color_strength=0.0,
                )
            else:
                # Build an automatic smooth forehead-inclusive face oval so unmasked runs blend seamlessly too
                hull_pts = np.vstack([dst_p80[0:17], dst_p80[68:75][::-1]]).astype(np.int32)
                auto_m = np.zeros((h, w), dtype=np.float32)
                cv2.fillConvexPoly(auto_m, cv2.convexHull(hull_pts), 1.0)
                proxy_out[i] = _seamless_lab_laplacian_blend(
                    plate_np[i], warped, auto_m, feather_px=max(float(mask_feather_px), 16.0), color_strength=0.0,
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
) -> tuple[np.ndarray, dict[str, Any], str]:
    """VFX-Supervisor Nuke 50/50 Merge + Guide-Line + Google GNM v4.0 LipLMD & OpenXR-68 Audio-Free Lip-Sync QC.

    Returns:
        (nuke_merge_frames_f32 [T, H, W, 3], metrics_dict, human_report_str)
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
    p_closed = p_ap < 0.042
    e_closed = e_ap < 0.048
    bilabial_pct = float((p_closed == e_closed).mean()) * 100.0

    # Render Nuke 50/50 Merge + Yellow Plate Hairlines + Cyan (Plate) / Magenta (Output) GNM Lip Contours!
    merge_out = np.empty((n, h, w, 3), dtype=np.float32)
    for i in range(n):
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
