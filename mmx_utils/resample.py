"""Float resampling that keeps the plate's values (zero-offset work, docs/PLAN_h3_zero_offset.md).

Original implementation, GPL-3.0. Why it exists: ``comfy.utils.common_upscale(..., "lanczos", ...)`` goes through
8-bit PIL images (comfy/utils.py ``lanczos``: ``np.clip(255 * x, 0, 255).astype(np.uint8)``), so every Lanczos resize
on the V2V path clipped scene-linear / HDR values above 1.0 and quantised a 10/16-bit plate to 256 levels. Measured on
an HDR x1.5 plate through Subject Crop (zoomed) -> Subject Uncrop with an identity edit: 129/255 interior error.

``lanczos_resize`` reproduces PIL's ``Image.resize(..., LANCZOS)`` sampling geometry exactly (libImaging/Resample.c
``precompute_coeffs``: half-pixel centres, support 3 x max(scale, 1), weights normalised per output pixel), in float
with no clamp, so results agree with the old path to 8-bit rounding on SDR input and keep everything else.
"""

from __future__ import annotations

import contextlib
import math
import threading
from collections import OrderedDict

import torch

_LANCZOS_A = 3.0
_BAND_WINDOW = 96.0
_BAND_MIN, _BAND_MAX = 16, 128
_CACHE_MAX = 64
_CACHE_LOCK = threading.RLock()
_COEFF_CACHE: "OrderedDict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]" = OrderedDict()
_BAND_CACHE: "OrderedDict[tuple, list[tuple[int, int, int, int, torch.Tensor]]]" = OrderedDict()


def _lanczos(x: torch.Tensor) -> torch.Tensor:
    ax = x.abs()
    nz = (ax >= 1e-12) & (ax < _LANCZOS_A)
    px = math.pi * x
    safe = torch.where(nz, px, torch.ones_like(px))
    val = (torch.sin(safe) / safe) * (torch.sin(safe / _LANCZOS_A) / (safe / _LANCZOS_A))
    return torch.where(ax < 1e-12, torch.ones_like(x), torch.where(nz, val, torch.zeros_like(x)))


def _lanczos_coeffs(in_size: int, out_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cached PIL LANCZOS coefficients per axis: (idx [out, k] int64, w [out, k] float64, valid [out, k] bool)."""
    key = (int(in_size), int(out_size))
    with _CACHE_LOCK:
        hit = _COEFF_CACHE.get(key)
        if hit is not None:
            _COEFF_CACHE.move_to_end(key)
            return hit
    in_sz, out_sz = key
    scale = in_sz / out_sz
    filterscale = max(scale, 1.0)
    support = _LANCZOS_A * filterscale
    ss = 1.0 / filterscale
    center = (torch.arange(out_sz, dtype=torch.float64) + 0.5) * scale
    xmin = torch.trunc(center - support + 0.5).clamp(min=0).to(torch.int64)
    xmax = torch.trunc(center + support + 0.5).clamp(max=in_sz).to(torch.int64)
    empty = xmax <= xmin
    if bool(empty.any()):
        c_idx = torch.trunc(center).clamp(0, in_sz - 1).to(torch.int64)
        xmin = torch.where(empty, c_idx, xmin)
        xmax = torch.where(empty, c_idx + 1, xmax)
    count = xmax - xmin
    kmax = int(count.max().item())
    taps = torch.arange(kmax, dtype=torch.int64)
    pos = xmin[:, None] + taps[None, :]
    valid = taps[None, :] < count[:, None]
    w = _lanczos((pos.to(torch.float64) - center[:, None] + 0.5) * ss)
    w = torch.where(valid, w, torch.zeros_like(w))
    s = w.sum(dim=1, keepdim=True)
    zero_s = s.abs() <= 1e-12
    w = torch.where(
        zero_s,
        torch.where(valid, 1.0 / count[:, None].to(torch.float64), torch.zeros_like(w)),
        w / torch.where(zero_s, torch.ones_like(s), s),
    )
    res = (pos.clamp(0, in_sz - 1), w, valid)
    with _CACHE_LOCK:
        _COEFF_CACHE[key] = res
        if len(_COEFF_CACHE) > _CACHE_MAX:
            _COEFF_CACHE.popitem(last=False)
    return res


def _lanczos_bands(in_size: int, out_size: int, device, dtype) -> list[tuple[int, int, int, int, torch.Tensor]]:
    """Banded dense blocks (o0, o1, i0, i1, M[o1-o0, i1-i0]) for fast BLAS separable Lanczos."""
    key = (int(in_size), int(out_size), str(device), dtype)
    with _CACHE_LOCK:
        hit = _BAND_CACHE.get(key)
        if hit is not None:
            _BAND_CACHE.move_to_end(key)
            return hit
    idx, w, valid = _lanczos_coeffs(in_size, out_size)
    scale = in_size / out_size
    bo = int(min(_BAND_MAX, max(_BAND_MIN, round(_BAND_WINDOW / max(scale, 1e-9)))))
    bands: list[tuple[int, int, int, int, torch.Tensor]] = []
    for o0 in range(0, out_size, bo):
        o1 = min(out_size, o0 + bo)
        ii, ww, vv = idx[o0:o1], w[o0:o1], valid[o0:o1]
        i0, i1 = int(ii[vv].min()), int(ii[vv].max()) + 1
        m = torch.zeros(o1 - o0, i1 - i0, dtype=torch.float64)
        m.scatter_add_(1, (ii - i0).clamp(0, i1 - i0 - 1), torch.where(vv, ww, torch.zeros_like(ww)))
        bands.append((o0, o1, i0, i1, m.to(device=device, dtype=dtype)))
    with _CACHE_LOCK:
        _BAND_CACHE[key] = bands
        if len(_BAND_CACHE) > _CACHE_MAX:
            _BAND_CACHE.popitem(last=False)
    return bands


def _use_tap_loop(x: torch.Tensor) -> bool:
    """True when CUDA fp32 matmul would use 10-bit TF32: keep exact fp32 precision via tap loop."""
    if not x.is_cuda or x.dtype != torch.float32:
        return False
    try:
        return bool(torch.backends.cuda.matmul.allow_tf32) or torch.get_float32_matmul_precision() != "highest"
    except Exception:  # noqa: BLE001
        return True


def _resample_rows(x: torch.Tensor, out_size: int) -> torch.Tensor:
    """Resample dim -2 of contiguous ``x`` [..., H, W] to ``out_size`` rows."""
    in_size = int(x.shape[-2])
    if _use_tap_loop(x):
        idx, w, _ = _lanczos_coeffs(in_size, out_size)
        idx = idx.to(device=x.device)
        w = w.to(device=x.device, dtype=x.dtype)
        acc = None
        for k in range(idx.shape[1]):
            term = x.index_select(-2, idx[:, k]) * w[:, k, None]
            acc = term if acc is None else acc.add_(term)
        return acc
    out = torch.empty(*x.shape[:-2], out_size, x.shape[-1], dtype=x.dtype, device=x.device)
    for o0, o1, i0, i1, m in _lanczos_bands(in_size, out_size, x.device, x.dtype):
        out[..., o0:o1, :] = torch.matmul(m, x[..., i0:i1, :])
    return out


def lanczos_weights(in_size: int, out_size: int, device=None) -> torch.Tensor:
    """[out_size, in_size] float64 weight matrix with PIL's LANCZOS coefficients for one axis."""
    in_size, out_size = int(in_size), int(out_size)
    idx, w, valid = _lanczos_coeffs(in_size, out_size)
    mat = torch.zeros((out_size, in_size), dtype=torch.float64)
    mat.scatter_add_(1, idx, torch.where(valid, w, torch.zeros_like(w)))
    return mat.to(device) if device is not None else mat


def lanczos_resize(x: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Separable Lanczos-3 resize of ``x`` [N, C, H, W] (or [N, H, W]) to ``height`` x ``width``, in float.

    No clamp and no quantisation: values above 1.0 or below 0.0 survive (scene-linear / log / HDR plates). Same size in
    and out returns ``x`` unchanged.
    """
    squeeze = x.ndim == 3
    if squeeze:
        x = x.unsqueeze(1)
    if x.ndim != 4:
        raise ValueError(f"lanczos_resize expects [N, C, H, W]; got {tuple(x.shape)}")
    h, w = int(x.shape[-2]), int(x.shape[-1])
    width, height = int(width), int(height)
    if (h, w) == (height, width):
        return x[:, 0] if squeeze else x
    dt = x.dtype
    y = x.float()
    if w != width:
        y = _resample_rows(y.transpose(-1, -2).contiguous(), width).transpose(-1, -2)
    if h != height:
        y = _resample_rows(y.contiguous(), height)
    y = y.to(dt) if dt.is_floating_point else y
    return y[:, 0] if squeeze else y


def common_upscale_float(samples: torch.Tensor, width: int, height: int, upscale_method: str, crop: str):
    """Drop-in for ``comfy.utils.common_upscale`` (same signature, same 'center' crop arithmetic, same >4-D reshape)
    whose ``lanczos`` is :func:`lanczos_resize` (float, unclipped). Every other method is core's own."""
    if upscale_method != "lanczos":
        import comfy.utils  # noqa: WPS433 - core is imported lazily, never at module level

        return comfy.utils.common_upscale(samples, width, height, upscale_method, crop)
    orig_shape = tuple(samples.shape)
    if len(orig_shape) > 4:
        samples = samples.reshape(samples.shape[0], samples.shape[1], -1, samples.shape[-2], samples.shape[-1])
        samples = samples.movedim(2, 1)
        samples = samples.reshape(-1, orig_shape[1], orig_shape[-2], orig_shape[-1])
    if crop == "center":
        old_width = samples.shape[-1]
        old_height = samples.shape[-2]
        old_aspect = old_width / old_height
        new_aspect = width / height
        x = 0
        y = 0
        if old_aspect > new_aspect:
            x = round((old_width - old_width * (new_aspect / old_aspect)) / 2)
        elif old_aspect < new_aspect:
            y = round((old_height - old_height * (old_aspect / new_aspect)) / 2)
        s = samples.narrow(-2, y, old_height - y * 2).narrow(-1, x, old_width - x * 2)
    else:
        s = samples
    out = lanczos_resize(s, width, height)
    if len(orig_shape) == 4:
        return out
    out = out.reshape((orig_shape[0], -1, orig_shape[1]) + (height, width))
    return out.movedim(2, 1).reshape(orig_shape[:-2] + (height, width))


def reference_resize(img: torch.Tensor, width: int, height: int, crop: str = "disabled") -> torch.Tensor:
    """Core MiniMax H3 ``_resize`` in float: same geometry and same 0..1 range, without the rounding to 256 levels.

    The range matters: the video VAE and the text model only know 0..1. Unclipped Lanczos rings at sharp edges and gave
    them -0.33..1.37 for an ordinary picture (L9.671). [B, H, W, C] in and out."""
    x = torch.nan_to_num(img.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    return common_upscale_float(x.movedim(-1, 1), width, height, "lanczos", crop).movedim(1, -1).clamp(0.0, 1.0)


_CORE_LOCK = threading.RLock()


@contextlib.contextmanager
def float_core_references():
    """Core's Reference to Video uses :func:`reference_resize` inside this block; core is put back afterwards."""
    import comfy_extras.nodes_minimax_h3 as core  # noqa: WPS433 - core is imported lazily

    with _CORE_LOCK:
        old = getattr(core, "_resize", None)
        if old is None:
            yield
            return
        core._resize = reference_resize
        try:
            yield
        finally:
            core._resize = old


__all__ = ["common_upscale_float", "float_core_references", "lanczos_resize", "lanczos_weights", "reference_resize"]
