"""Colour space of HDR EXR files (L9.683): tag / convert on save, convert on load, and undo Nuke's ACES view.

Why: an SDR clip written by Nuke with "Output - Rec.709" (ACES) is NOT sRGB-encoded light. Read as sRGB, its shadows come
back about 1 stop and its midtones 1/3 stop too dark, and clipped fire gets a wrong hue. `undo_aces_view` runs the exact
inverse of that transform (OpenColorIO's built-in ACES 1.x SDR video output), so the frames match the ACES plate again.
"""
from __future__ import annotations

import numpy as np
import torch

from mmx_utils.interrupt_check import check as _c2c_check_interrupt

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


# ---- exact inverse of the view (2027-01-01). OpenColorIO's own inverse is a closed form with approximations: on saturated
# colours the picture came back up to 0.05 (real ACES pictures) away from the input. Newton steps on the real forward view
# close that gap. undo_aces_view above is left as it is: saved workflows keep their result.
_XYZ_709 = np.array([[3.2409699419045213, -1.5373831775700935, -0.4986107602930033],
                     [-0.9692436362808798, 1.8759675015077206, 0.0415550574071756],
                     [0.0556300796969936, -0.2039769588889765, 1.0569715142428784]])
_forward = None


def _view_processor():
    global _forward
    if _forward is None:
        _processor()                                       # the clear message when OpenColorIO is missing
        import PyOpenColorIO as oc
        _forward = oc.Config.CreateRaw().getProcessor(oc.BuiltinTransform(_VIEW)).getDefaultCPUProcessor()
    return _forward


def _view_signed(ap0: np.ndarray) -> np.ndarray:
    """ACES2065-1 [N, 3] -> Output-Rec.709 code, NOT held to 0..1 (negative and > 1 stay visible to the solver)."""
    x = np.ascontiguousarray(ap0, np.float32).copy()
    _view_processor().applyRGB(x)
    y = x.astype(np.float64) @ _XYZ_709.T
    return np.sign(y) * np.abs(y) ** (1.0 / 2.4)


def aces_view(lin709: np.ndarray) -> np.ndarray:
    """Scene-linear Rec.709 [..., 3] -> what Nuke's 'Output - Rec.709' writes (0..1 code values)."""
    s = lin709.shape
    return np.clip(_view_signed(convert(lin709.reshape(-1, 3), R709, AP0)), 0.0, 1.0).astype(np.float32).reshape(s)


def _solve3(h, g):
    """Symmetric 3x3 systems [N, 3, 3] x = [N, 3] by cofactors (much faster than LAPACK on millions of tiny ones)."""
    a, b, c, d, e, f = h[:, 0, 0], h[:, 0, 1], h[:, 0, 2], h[:, 1, 1], h[:, 1, 2], h[:, 2, 2]
    A, B, C = d * f - e * e, c * e - b * f, b * e - c * d
    D, E, F = a * f - c * c, b * c - a * e, a * d - b * b
    det = a * A + b * B + c * C
    x, y, z = g[:, 0], g[:, 1], g[:, 2]
    return np.stack([A * x + B * y + C * z, B * x + D * y + E * z, C * x + E * y + F * z], -1) / det[:, None]


def _exact_chunk(t, tol, steps):
    to0 = np.asarray(_P.gamut_matrix(AP1, AP0), np.float64)
    x = np.ascontiguousarray(t, np.float32).copy()
    _processor().applyRGB(x)
    p = np.log(np.maximum(x.astype(np.float64) @ np.linalg.inv(to0).T, 1e-6))      # log light: can never go negative
    t = t.astype(np.float64)

    def res(q, tt):
        d = _view_signed(np.exp(q) @ to0.T) - tt
        d[(tt >= 1.0) & (d > 0)] = 0.0                     # a clipped code also stands for everything beyond it
        d[(tt <= 0.0) & (d < 0)] = 0.0
        return d

    R = res(p, t)
    ix = np.nonzero(np.abs(R).max(1) > tol)[0]
    q, tt, r = p[ix], t[ix], R[ix]
    lam, fresh = np.full(len(ix), 1e-4), np.ones(len(ix), bool)
    J = np.empty((len(ix), 3, 3))
    for _ in range(steps):
        _c2c_check_interrupt()  # L9.525 Stop button
        if not len(ix):
            break
        if fresh.any():                                    # slopes measured once, then updated from each step (Broyden)
            a, b = q[fresh], tt[fresh]
            for j in range(3):
                k = a.copy()
                k[:, j] += 2e-3
                J[fresh, :, j] = (res(k, b) - r[fresh]) / 2e-3
        H = np.matmul(J.transpose(0, 2, 1), J)
        g = np.matmul(J.transpose(0, 2, 1), r[..., None])[..., 0]
        damp = lam * (np.maximum(np.maximum(H[:, 0, 0], H[:, 1, 1]), H[:, 2, 2]) + 1e-9)
        for j in range(3):
            H[:, j, j] += damp
        s = np.clip(-_solve3(H, g), -1.5, 1.5)
        n = np.clip(q + s, -16.0, 6.0)
        s = n - q
        rn = res(n, tt)
        good = (rn ** 2).sum(1) < (r ** 2).sum(1)
        fast = (rn ** 2).sum(1) < 0.1 * (r ** 2).sum(1)
        J += ((rn - r - np.matmul(J, s[..., None])[..., 0]) / np.maximum((s * s).sum(1), 1e-20)[:, None])[..., None] * s[:, None]
        q[good], r[good] = n[good], rn[good]
        lam = np.where(good, lam * 0.1, lam * 8.0)
        fresh = ~fast
        todo = np.abs(r).max(1) > tol
        p[ix] = q
        R[ix] = r
        ix, q, tt, r, lam, fresh, J = ix[todo], q[todo], tt[todo], r[todo], lam[todo], fresh[todo], J[todo]
    return convert(np.exp(p) @ to0.T, AP0, R709), np.abs(R).max(1)


def undo_aces_view_exact(code: np.ndarray, tol: float = 5e-6, steps: int = 14, check=None):
    """Output-Rec.709 code values [..., 3] (0..1) -> (scene-linear Rec.709 light that gives the same picture back through
    the view, error left per pixel in code values). Colours that ACES can never show keep the nearest match; the error says
    where. Code 1.0 comes back as 16.3, the least light that ACES shows as full white."""
    from concurrent.futures import ThreadPoolExecutor
    import os
    _view_processor()
    shape = code.shape
    flat = np.clip(np.nan_to_num(code.reshape(-1, 3), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)
    out, err = np.empty_like(flat), np.empty(len(flat), np.float32)
    n = 1 << 15

    def run(a):
        out[a:a + n], err[a:a + n] = _exact_chunk(flat[a:a + n], tol, steps)

    starts = range(0, len(flat), n)
    workers = max(1, min(8, (os.cpu_count() or 2) - 1))
    with ThreadPoolExecutor(workers) as ex:
        for k in range(0, len(starts), 4 * workers):
            if check:
                check()
            list(ex.map(run, starts[k:k + 4 * workers]))
    return out.reshape(shape), err.reshape(shape[:-1])
