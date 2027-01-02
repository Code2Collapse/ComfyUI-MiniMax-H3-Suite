"""Identity drift check for H3 jobs (L9.416): does the generated face stay the reference person?

Per accepted frame: find the face (inside a face mask's box when one is given, else the detector's face closest to
the reference), upscale a tiny crop before embedding, take the cosine similarity of its ArcFace embedding to the
reference's, average per window and fail the windows under ``min_cosine``. A frame with no face found is "unscored"
(reported, never a failure on its own: a subject may leave the frame).

The embedder is an existing InsightFace model pack the user already has (antelopev2 or buffalo_l, both ArcFace
recognition). NOTHING is downloaded: FaceAnalysis downloads a missing pack by itself, so it is only constructed on a
root where the .onnx files already exist. Without insightface or a pack the check is SKIPPED with a message that names
what to install and where (never a dead-end failure).

Original code, GPL-3.0.
"""
from __future__ import annotations

import glob
import os
from typing import Callable, Protocol

import numpy as np
import torch
import torch.nn.functional as F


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


PACKS = ("antelopev2", "buffalo_l")
MIN_FACE_PX = 224          # crops whose short side is smaller are upscaled to this before detection + embedding
PAD = 0.35                 # a mask box is grown by this share of its size on every side (hair line, chin)


class Embedder(Protocol):
    name: str

    def faces(self, rgb_u8: np.ndarray) -> list[tuple[list[float], np.ndarray]]:
        """[(bbox xyxy, L2-normalised embedding), ...] for every face in an RGB uint8 image."""


def model_roots() -> list[str]:
    roots = []
    try:
        import folder_paths
        roots.append(os.path.join(folder_paths.models_dir, "insightface"))
    except Exception:  # noqa: BLE001 - outside ComfyUI (tests, tools)
        pass
    roots += [os.environ.get("INSIGHTFACE_HOME") or "", os.path.join(os.path.expanduser("~"), ".insightface")]
    return [r for r in dict.fromkeys(roots) if r]


def find_pack(roots: list[str] | None = None) -> tuple[str | None, str | None]:
    """(root, pack) of the first installed pack, or (None, None)."""
    for root in roots if roots is not None else model_roots():
        for pack in PACKS:
            if glob.glob(os.path.join(root, "models", pack, "*.onnx")):
                return root, pack
    return None, None


def install_hint(roots: list[str] | None = None) -> str:
    where = " or ".join(os.path.join(r, "models", "<pack>") for r in (roots if roots is not None else model_roots()))
    return ("identity check skipped: needs the Python package 'insightface' (pip install insightface onnxruntime) and "
            f"an ArcFace model pack ({' or '.join(PACKS)}: its .onnx files) in {where}. Nothing is downloaded "
            "automatically. Set identity_min_cosine to 0 to silence this.")


class InsightFaceEmbedder:
    def __init__(self, root: str, pack: str):
        from insightface.app import FaceAnalysis
        self.name = f"insightface {pack} (ArcFace)"
        self.app = FaceAnalysis(name=pack, root=root, allowed_modules=["detection", "recognition"],
                                providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.app.prepare(ctx_id=0, det_size=(640, 640))

    def faces(self, rgb_u8):
        out = []
        for f in self.app.get(np.ascontiguousarray(rgb_u8[..., ::-1])):
            e = getattr(f, "normed_embedding", None)
            if e is not None:
                out.append((f.bbox.tolist(), np.asarray(e, dtype=np.float32)))
        return out


_CACHE: dict = {}
#: tests (or another pack) may set this to a zero-argument factory returning an Embedder
EMBEDDER_FACTORY: Callable[[], Embedder] | None = None


def get_embedder() -> tuple[Embedder | None, str]:
    """(embedder, "") or (None, the actionable skip message)."""
    if EMBEDDER_FACTORY is not None:
        return EMBEDDER_FACTORY(), ""
    try:
        import insightface  # noqa: F401
    except Exception:  # noqa: BLE001
        return None, install_hint()
    root, pack = find_pack()
    if root is None:
        return None, install_hint()
    key = (root, pack)
    if key not in _CACHE:
        try:
            _CACHE[key] = InsightFaceEmbedder(root, pack)
        except Exception as e:  # noqa: BLE001
            return None, f"identity check skipped: {pack} in {root} did not load ({type(e).__name__}: {e})"
    return _CACHE[key], ""


def to_u8(img: torch.Tensor) -> np.ndarray:
    return (img[..., :3].float().clamp(0, 1) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()


def upscale_small(crop: torch.Tensor, min_px: int = MIN_FACE_PX) -> tuple[torch.Tensor, float]:
    """[H, W, C] -> (crop upscaled so its short side is >= min_px (bicubic), the scale); unchanged when big enough."""
    h, w = int(crop.shape[0]), int(crop.shape[1])
    s = min(h, w)
    if s >= min_px or s < 1:
        return crop, 1.0
    k = float(min_px) / s
    x = crop.permute(2, 0, 1)[None].float()
    x = F.interpolate(x, size=(round(h * k), round(w * k)), mode="bicubic", align_corners=False).clamp(0, 1)
    return x[0].permute(1, 2, 0), k


def mask_box(m: torch.Tensor, pad: float = PAD) -> tuple[int, int, int, int] | None:
    """Box (x0, y0, x1, y1) of a [H, W] mask > 0.5, grown by pad and made square-ish; None when empty."""
    ys, xs = torch.nonzero(m > 0.5, as_tuple=True)
    if not len(ys):
        return None
    h, w = m.shape
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    side = max(y1 - y0, x1 - x0) * (1 + 2 * pad)
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    return (max(0, int(cx - side / 2)), max(0, int(cy - side / 2)),
            min(w, int(round(cx + side / 2))), min(h, int(round(cy + side / 2))))


def best_face(faces: list, ref: np.ndarray) -> float | None:
    """Highest cosine of any found face to the reference (the subject among several people)."""
    if not faces:
        return None
    return max(float(np.dot(e, ref)) for _, e in faces)


def reference_embedding(emb: Embedder, reference: torch.Tensor) -> np.ndarray | None:
    """Mean (re-normalised) embedding of the largest face in each reference image."""
    vecs = []
    for img in reference:
        crop, _ = upscale_small(img[..., :3])
        faces = emb.faces(to_u8(crop))
        if faces:
            bb, e = max(faces, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]))
            vecs.append(e / (np.linalg.norm(e) + 1e-8))
    if not vecs:
        return None
    v = np.mean(vecs, axis=0)
    return v / (np.linalg.norm(v) + 1e-8)


def frame_scores(emb: Embedder, frames: torch.Tensor, ref: np.ndarray, face_mask: torch.Tensor | None = None,
                 min_px: int = MIN_FACE_PX, view=None) -> list[float | None]:
    out: list[float | None] = []
    for t in range(frames.shape[0]):
        _c2c_interrupt_check()  # L9.525 Stop button
        img = frames[t, ..., :3] if view is None else view(frames[t, ..., :3])
        if face_mask is not None:
            box = mask_box(face_mask[t])
            if box is None:
                out.append(None)
                continue
            x0, y0, x1, y1 = box
            img = img[y0:y1, x0:x1]
        crop, _ = upscale_small(img, min_px)
        out.append(best_face(emb.faces(to_u8(crop)), ref))
    return out


def windows(scores: list[float | None], size: int, min_cosine: float, first: int = 0) -> list[dict]:
    """Non-overlapping windows of `size` frames: mean of the scored frames; a window without any is unscored."""
    size = max(1, int(size))
    res = []
    for i in range(0, len(scores), size):
        vals = [s for s in scores[i: i + size] if s is not None]
        mean = float(np.mean(vals)) if vals else None
        res.append({"frames": [first + i, first + min(len(scores), i + size) - 1], "scored": len(vals),
                    "mean": None if mean is None else round(mean, 4),
                    "ok": mean is None or mean >= min_cosine})
    return res


def identity_check(images: torch.Tensor, reference: torch.Tensor | None, min_cosine: float, window: int = 8,
                   face_mask: torch.Tensor | None = None, first: int = 0, min_px: int = MIN_FACE_PX,
                   view=None) -> dict:
    """The QC check entry. ok=False only when a scored window is under min_cosine; every skip is ok + a warning.
    ``view``: frame -> display picture, for scene-linear frames (the detector takes 8-bit pictures)."""
    name = "keeps the identity"
    if reference is None:
        return {"name": name, "ok": True, "skipped": True, "warning": True,
                "why": "identity check skipped: connect reference_face (a clear image of the subject's face)."}
    if face_mask is not None:
        fm = face_mask if face_mask.ndim == 3 else face_mask[..., 0]
        if fm.shape[0] != images.shape[0] or tuple(fm.shape[1:3]) != tuple(images.shape[1:3]):
            raise ValueError(f"H3 QC Gate: face_mask is {tuple(fm.shape)} and the images "
                             f"{tuple(images.shape[:3])} - give the face mask of THIS segment's window.")
        face_mask = fm
    emb, why = get_embedder()
    if emb is None:
        return {"name": name, "ok": True, "skipped": True, "warning": True, "why": why}
    ref = reference_embedding(emb, reference)
    if ref is None:
        return {"name": name, "ok": True, "skipped": True, "warning": True,
                "why": "identity check skipped: no face found in reference_face - use a frontal, well-lit crop."}
    scores = frame_scores(emb, images, ref, face_mask, min_px, view)
    wins = windows(scores, window, min_cosine, first)
    failing = [w["frames"] for w in wins if not w["ok"]]
    scored = [s for s in scores if s is not None]
    return {"name": name, "ok": not failing, "model": emb.name, "min_cosine": min_cosine, "window": int(window),
            "value": None if not wins or all(w["mean"] is None for w in wins)
            else min(w["mean"] for w in wins if w["mean"] is not None),
            "mean": round(float(np.mean(scored)), 4) if scored else None,
            "unscored_frames": [first + i for i, s in enumerate(scores) if s is None][:100],
            "scores": [None if s is None else round(s, 4) for s in scores],
            "failing_windows": failing, "windows": wins, "warning": not scored}
