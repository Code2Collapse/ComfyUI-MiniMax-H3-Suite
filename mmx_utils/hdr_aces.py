"""Colour space of HDR EXR files (L9.683): tag / convert on save, convert on load, and undo Nuke's ACES view.

Why: an SDR clip written by Nuke with "Output - Rec.709" (ACES) is NOT sRGB-encoded light. Read as sRGB, its shadows come
back about 1 stop and its midtones 1/3 stop too dark, and clipped fire gets a wrong hue. `undo_aces_view` runs the exact
inverse of that transform (OpenColorIO's built-in ACES 1.x SDR video output), so the frames match the ACES plate again.
"""
from __future__ import annotations

import numpy as np
import torch

try:
    from ..mmx_vendor.hdr_curves import _primaries as _P
    from . import hdr_math as HM
except ImportError:                                              # imported as top-level mmx_utils.hdr_aces
    from mmx_vendor.hdr_curves import _primaries as _P
    from mmx_utils import hdr_math as HM

R709, AP1, AP0 = "sRGB / Rec.709", "ACEScg (AP1)", "ACES 2065-1 (AP0)"
SAVE_AS_IS = "as is, no colour tag"
SAVE_SPACES = {SAVE_AS_IS: None, "linear Rec.709": R709, "ACEScg": AP1, "ACES2065-1": AP0}
LOAD_AS_IS = "as stored"
LOAD_TAG = "to Rec.709, by file tag"
LOAD_SPACES = {LOAD_AS_IS: None, LOAD_TAG: None, "ACEScg to Rec.709": AP1, "ACES2065-1 to Rec.709": AP0}
# the usual EXR header values: red, green, blue, white (x, y)
CHROMA = {
    R709: (0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290),
    AP1: (0.713, 0.293, 0.165, 0.830, 0.128, 0.044, 0.32168, 0.33767),
    AP0: (0.7347, 0.2653, 0.0, 1.0, 0.0001, -0.077, 0.32168, 0.33767),
}
_VIEW = "ACES-OUTPUT - ACES2065-1_to_CIE-XYZ-D65 - SDR-VIDEO_1.0"
_DISPLAY = "DISPLAY - CIE-XYZ-D65_to_REC.1886-REC.709"
_KNEE = 0.9          # above this the SDR curve is close to its end: brighter light keeps its ratio to the knee
_inverse = None


def convert(rgb: np.ndarray, src: str, dst: str) -> np.ndarray:
    """Linear RGB [..., 3] from one set of primaries to another; negative values are kept (they are real colours)."""
    if src == dst:
        return rgb
    return (rgb.astype(np.float64) @ np.asarray(_P.gamut_matrix(src, dst), np.float64).T).astype(np.float32)


def space_of(chroma) -> str | None:
    """Name of the primaries a header's chromaticities stand for; None = no tag or not one of ours."""
    if chroma is None:
        return None
    c = np.asarray(chroma, np.float64).reshape(-1)
    for name, ref in CHROMA.items():
        if c.size == 8 and float(np.abs(c - np.asarray(ref)).max()) < 2e-3:
            return name
    return None


def _processor():
    global _inverse
    if _inverse is None:
        try:
            import PyOpenColorIO as oc
        except Exception:  # noqa: BLE001
            raise RuntimeError("Undoing the ACES view needs OpenColorIO, which is not installed. Install "
                               "'opencolorio', or turn undo_aces_view off.") from None
        inv = oc.TRANSFORM_DIR_INVERSE
        g = oc.GroupTransform([oc.BuiltinTransform(_DISPLAY, inv), oc.BuiltinTransform(_VIEW, inv)])
        _inverse = oc.Config.CreateRaw().getProcessor(g).getDefaultCPUProcessor()
    return _inverse


def undo_aces_view(lin: np.ndarray) -> np.ndarray:
    """Light decoded with the sRGB curve from an ACES Rec.709 picture -> scene-linear Rec.709 light of the plate."""
    x = np.maximum(np.nan_to_num(lin[..., :3], nan=0.0, posinf=65504.0, neginf=0.0), 0.0).astype(np.float32)
    k = np.maximum(1.0, x.max(-1, keepdims=True) / _KNEE).astype(np.float32)
    code = np.ascontiguousarray(HM.linear_to_srgb(torch.from_numpy(np.ascontiguousarray(x / k))).numpy(), np.float32).copy()
    _processor().applyRGB(code)
    return convert(code * k, AP0, R709)
