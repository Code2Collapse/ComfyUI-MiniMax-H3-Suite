"""Film grain match — measure a plate's grain outside a mask, synthesize it inside.

L9.416 (agy ideas 2026-12-02, A3 + B5). Pure torch, deterministic, no weights.

Model
-----
Grain is modelled in DISPLAY values (the IMAGE tensor as given, 0..1), in an
opponent basis so luma grain and chroma grain are measured separately:

    Y  = 0.2126 R + 0.7152 G + 0.0722 B
    Cb = B - Y
    Cr = R - Y

Each component's grain is Gaussian-filtered white noise: an isotropic Gaussian
kernel of standard deviation ``sigma`` px (the "grain size"; the autocorrelation
of such grain is a Gaussian of std ``sigma * sqrt(2)``). Its amplitude depends
on brightness: one std per luminance band (8 equal bands of the *denoised*
plate luma; on scene-linear clips 8 bands of 1.5 stops around 0.18). Luma and chroma grain are assumed independent of each other.

Estimator (cheap, deterministic)
--------------------------------
1. Denoised estimate ``D = gaussian_blur(x, HP_SIGMA)``; residual ``r = x - D``.
2. Per band, std of the residual = 1.4826 * MAD (robust against edges/texture
   that leak into the high-pass), on plate pixels OUTSIDE the (feathered) mask.
3. Grain size: the lag-1 autocorrelation ``rho1`` of the residual (x and y,
   pooled, on the same pixels) is mapped to ``sigma`` through a lookup table.
4. The high-pass removes part of the grain's own variance (more for coarse
   grain), so the band std is divided by the retention factor for that sigma.

Steps 3 and 4 are CALIBRATED BY SIMULATION: the table is built once from
synthetic grain (fixed seed, 256x256) passed through this very estimator, so
"what is measured is what is synthesized" by construction (the same idea as
DetailMatch's ``_add_grain`` calibration, mmx_utils/detail_match.py).
Recoverable range: sigma 0 .. ``SIGMA_MAX`` px; coarser grain is clamped and
the report says so.

Synthesis adds only the MISSING variance per band:
``sqrt(max(plate_std^2 - generated_std^2, 0))`` measured inside the mask on
the generated image, so an H3 patch that already carries some noise is not
double-grained. Grain is composited with a feathered mask; pixels where the
feathered mask is exactly 0 are returned bit-identical.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import torch
import torch.nn.functional as F

from .color_space import is_scene_linear, limit_new_values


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


N_BANDS = 8
HP_SIGMA = 3.0
SIGMA_MAX = 3.0
MIN_BAND_PIXELS = 64
_LUMA_W = (0.2126, 0.7152, 0.0722)
_COMPONENTS = ("Y", "Cb", "Cr")
_SIGMA_GRID = (0.0, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.25, 2.5, 2.75, 3.0)
_MAD_K = 1.4826
GREY = 0.18               # scene-linear clips: the bands are fixed, this many stops to each side of a grey card
HDR_STOPS = 6.0


# ── filters ────────────────────────────────────────────────────────────────

def _gauss_kernel(sigma: float, device=None) -> torch.Tensor:
    if sigma <= 0.0:
        return torch.ones(1, device=device)
    r = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian, reflect padding. x: [N, C, H, W] float."""
    if sigma <= 0.0:
        return x
    k = _gauss_kernel(sigma, x.device).to(x.dtype)
    r = k.numel() // 2
    c = x.shape[1]
    pad_h = min(r, x.shape[-2] - 1)
    pad_w = min(r, x.shape[-1] - 1)
    if pad_h < r or pad_w < r:  # tiny images: replicate is always legal
        x = F.pad(x, (r, r, r, r), mode="replicate")
    else:
        x = F.pad(x, (r, r, r, r), mode="reflect")
    kx = k.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    ky = k.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    x = F.conv2d(x, kx, groups=c)
    return F.conv2d(x, ky, groups=c)


def to_opponent(rgb: torch.Tensor) -> torch.Tensor:
    """[..., 3] RGB -> [..., 3] (Y, Cb, Cr)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = _LUMA_W[0] * r + _LUMA_W[1] * g + _LUMA_W[2] * b
    return torch.stack([y, b - y, r - y], dim=-1)


def from_opponent(ycc: torch.Tensor) -> torch.Tensor:
    y, cb, cr = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    r = cr + y
    b = cb + y
    g = (y - _LUMA_W[0] * r - _LUMA_W[2] * b) / _LUMA_W[1]
    return torch.stack([r, g, b], dim=-1)


# ── estimator primitives ───────────────────────────────────────────────────

def _residual(field_nchw: torch.Tensor) -> torch.Tensor:
    return field_nchw - gaussian_blur(field_nchw, HP_SIGMA)


def _robust_std(v: torch.Tensor) -> float:
    if v.numel() == 0:
        return 0.0
    # Cap median sort at 1M evenly-strided samples so 4K 90-frame batches take 15ms instead of 5 minutes.
    if v.numel() > 1_000_000:
        step = max(1, v.numel() // 1_000_000)
        v = v[::step]
    med = v.median()
    return float(_MAD_K * (v - med).abs().median().item())


def _lag1_corr(res_hw: torch.Tensor, sel_hw: torch.Tensor) -> float | None:
    """Pooled x/y lag-1 autocorrelation of a residual on selected pixels."""
    num = 0.0
    den = 0.0
    n = 0
    for a, b, sa, sb in (
        (res_hw[:, :-1], res_hw[:, 1:], sel_hw[:, :-1], sel_hw[:, 1:]),
        (res_hw[:-1, :], res_hw[1:, :], sel_hw[:-1, :], sel_hw[1:, :]),
    ):
        s = sa & sb
        if not s.any():
            continue
        av = a[s].double()
        bv = b[s].double()
        num += float((av * bv).sum())
        den += float(0.5 * ((av * av).sum() + (bv * bv).sum()))
        n += int(s.sum())
    if n < MIN_BAND_PIXELS or den <= 0.0:
        return None
    return num / den


def synth_field(h: int, w: int, sigma: float, generator: torch.Generator, channels: int = 1) -> torch.Tensor:
    """Unit-std Gaussian-filtered white noise, [channels, H, W], on the CPU.

    Normalised analytically: a separable kernel k scales white noise's std by
    sum(k_i^2) (sqrt of the 2-D sum of squares (sum k_i^2)^2).
    """
    r = int(math.ceil(3.0 * sigma)) if sigma > 0 else 0
    noise = torch.randn(1, channels, h + 2 * r, w + 2 * r, generator=generator, dtype=torch.float32)
    if sigma > 0:
        k = _gauss_kernel(sigma)
        kx = k.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
        ky = k.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
        noise = F.conv2d(F.conv2d(noise, kx, groups=channels), ky, groups=channels)
        noise = noise / float((k * k).sum())
    return noise[0]


@lru_cache(maxsize=1)
def calibration_table() -> tuple[tuple[float, float, float], ...]:
    """(sigma, rho1, retention) measured on synthetic grain by this estimator."""
    g = torch.Generator().manual_seed(1234)
    rows = []
    for s in _SIGMA_GRID:
        f = synth_field(256, 256, s, g)[None]  # [1,1,H,W]
        res = _residual(f)[0, 0, 8:-8, 8:-8]
        sel = torch.ones_like(res, dtype=torch.bool)
        rho = _lag1_corr(res, sel) or 0.0
        ret = _robust_std(res.reshape(-1)) / max(_robust_std(f[0, 0, 8:-8, 8:-8].reshape(-1)), 1e-8)
        rows.append((float(s), float(rho), float(ret)))
    # rho1 must be monotone in sigma for the inverse lookup.
    fixed = [rows[0]]
    for row in rows[1:]:
        fixed.append((row[0], max(row[1], fixed[-1][1] + 1e-6), row[2]))
    return tuple(fixed)


def sigma_from_rho(rho: float) -> tuple[float, float, bool]:
    """-> (sigma, retention, clamped)."""
    tab = calibration_table()
    if rho <= tab[0][1]:
        return tab[0][0], tab[0][2], False
    if rho >= tab[-1][1]:
        return tab[-1][0], tab[-1][2], True
    for (s0, r0, k0), (s1, r1, k1) in zip(tab, tab[1:]):
        if r0 <= rho <= r1:
            t = (rho - r0) / max(r1 - r0, 1e-12)
            return s0 + t * (s1 - s0), k0 + t * (k1 - k0), False
    return tab[-1][0], tab[-1][2], True


def retention_for_sigma(sigma: float) -> float:
    tab = calibration_table()
    sigma = min(max(sigma, tab[0][0]), tab[-1][0])
    for (s0, _, k0), (s1, _, k1) in zip(tab, tab[1:]):
        if s0 <= sigma <= s1:
            t = (sigma - s0) / max(s1 - s0, 1e-12)
            return k0 + t * (k1 - k0)
    return tab[-1][2]


# ── profile measurement ────────────────────────────────────────────────────

def _norm_luma_01(luma: torch.Tensor, luma_peak: float = 1.0) -> torch.Tensor:
    """Brightness as 0..1 for the bands. A peak above 1 says the clip is scene-linear: then the bands are 1.5 stops wide
    around a grey card. They used to be stretched up to the brightest pixel, so one glint moved all of them."""
    if float(luma_peak) <= 1.001:
        return luma.clamp(0.0, 1.0)
    stops = torch.log2(luma.clamp_min(1e-8) / GREY)
    return ((stops + HDR_STOPS) / (2 * HDR_STOPS)).clamp(0.0, 1.0)


def _band_index(luma: torch.Tensor, luma_peak: float = 1.0) -> torch.Tensor:
    return (_norm_luma_01(luma, luma_peak) * N_BANDS).long().clamp(0, N_BANDS - 1)


def _fill_bands(vals: list[float | None]) -> list[float]:
    """Fill empty bands from the nearest measured neighbours (linear)."""
    known = [i for i, v in enumerate(vals) if v is not None]
    if not known:
        return [0.0] * len(vals)
    out = []
    for i, v in enumerate(vals):
        if v is not None:
            out.append(float(v))
            continue
        lo = max((k for k in known if k < i), default=None)
        hi = min((k for k in known if k > i), default=None)
        if lo is None:
            out.append(float(vals[hi]))
        elif hi is None:
            out.append(float(vals[lo]))
        else:
            t = (i - lo) / (hi - lo)
            out.append(float(vals[lo]) * (1 - t) + float(vals[hi]) * t)
    return out


FLAT_SHARE = 0.3          # grain is read on this share of the pixels, the ones with the least picture structure
FLAT_SIGMA = 4.0          # structure is judged on the image blurred by this many pixels (grain itself is gone there)


def flat_pixels(images: torch.Tensor, select: torch.Tensor, share: float = FLAT_SHARE) -> torch.Tensor:
    """The ``share`` of ``select`` with the smoothest picture underneath, judged per frame.

    Skin pores, hair, stone or cloth look like grain to a high-pass filter: measured everywhere, a real plate read
    1.7x too much grain and nearly twice too coarse. A selection too small to thin out is returned as it is."""
    out = select.clone()
    for i in range(int(images.shape[0])):
        _c2c_interrupt_check()
        sel = select[i]
        if int(sel.sum()) * share < 2 * MIN_BAND_PIXELS:
            continue
        y = gaussian_blur(to_opponent(images[i:i + 1, ..., :3].float()).permute(0, 3, 1, 2)[:, :1], FLAT_SIGMA)[0, 0]
        e = torch.full_like(y, float("inf"))
        e[1:-1, 1:-1] = (y[1:-1, 2:] - y[1:-1, :-2]) ** 2 + (y[2:, 1:-1] - y[:-2, 1:-1]) ** 2
        v = e[sel]
        k = max(1, int(v.numel() * share))
        out[i] = sel & (e <= torch.kthvalue(v, k).values)
    return out


def measure_profile(
    images: torch.Tensor,
    select: torch.Tensor,
    sigma_override: dict[str, float] | None = None,
    luma_peak: float | None = None,
    flat: bool = False,
) -> dict[str, Any]:
    """Grain profile of ``images`` [B,H,W,>=3] on ``select`` [B,H,W] bool pixels.

    sigma_override: use these grain sizes (per component) instead of measuring
    them - used for the generated image so its std is corrected with the
    PLATE's retention (the deficit is in the plate's grain size).
    flat: read the grain only where the picture is smooth (see ``flat_pixels``).
    """
    b_all = int(images.shape[0])
    h_img, w_img = int(images.shape[1]), int(images.shape[2])
    # For large HD/4K multi-frame batches (>4M px total), sample up to 12 evenly-spaced frames
    # and blur per-frame so peak RAM stays ~10x lower and runtime drops from minutes to ~1.5s.
    if b_all > 12 and (b_all * h_img * w_img) > 4_000_000:
        active = torch.nonzero(select.reshape(b_all, -1).any(dim=1), as_tuple=False).flatten()
        if active.numel() > 0:
            if active.numel() > 12:
                pick = torch.linspace(0, active.numel() - 1, steps=12, device=active.device).round().long().unique()
                idx = active[pick]
            else:
                idx = active
        else:
            idx = torch.linspace(0, b_all - 1, steps=12, device=images.device).round().long().unique()
        images = images[idx.to(images.device)]
        select = select[idx.to(select.device)]

    if flat:
        select = flat_pixels(images, select)
    rgb = images[..., :3].float()
    b_n = int(rgb.shape[0])
    if (b_n * h_img * w_img) > 4_000_000:
        res = torch.empty((b_n, 3, h_img, w_img), dtype=torch.float32, device=rgb.device)
        den_luma = torch.empty((b_n, h_img, w_img), dtype=torch.float32, device=rgb.device)
        for fi in range(b_n):
            _c2c_interrupt_check()
            ycc_i = to_opponent(rgb[fi : fi + 1]).permute(0, 3, 1, 2)
            blur_i = gaussian_blur(ycc_i, HP_SIGMA)
            res[fi] = (ycc_i - blur_i)[0]
            den_luma[fi] = blur_i[0, 0]
    else:
        ycc = to_opponent(rgb)  # [B,H,W,3]
        nchw = ycc.permute(0, 3, 1, 2)
        res = _residual(nchw)  # [B,3,H,W]
        den_luma = gaussian_blur(nchw[:, :1], HP_SIGMA)[:, 0]  # [B,H,W]
    # a border of HP radius is reflect-padded: skip it
    border = int(math.ceil(3 * HP_SIGMA))
    sel = select.clone()
    if sel.shape[1] > 2 * border and sel.shape[2] > 2 * border:
        sel[:, :border] = False
        sel[:, -border:] = False
        sel[:, :, :border] = False
        sel[:, :, -border:] = False
    if luma_peak is not None:
        peak = float(luma_peak) if float(luma_peak) > 1.001 else 1.0
    else:
        max_dl = float(den_luma.max().item()) if den_luma.numel() else 0.0
        peak = max_dl if max_dl > 1.001 else 1.0
    bands = _band_index(den_luma, peak)
    out: dict[str, Any] = {"pixels": int(sel.sum()), "luma_peak": round(peak, 6), "components": {}}
    for ci, name in enumerate(_COMPONENTS):
        r_c = res[:, ci]
        if sigma_override is not None and name in sigma_override:
            sigma = float(sigma_override[name])
            rho = None
            retention = retention_for_sigma(sigma)
            clamped = False
        else:
            # pool rho over frames, weighted by pixel count
            num = 0.0
            wsum = 0
            for b in range(r_c.shape[0]):
                rb = _lag1_corr(r_c[b], sel[b])
                if rb is not None:
                    nb = int(sel[b].sum())
                    num += rb * nb
                    wsum += nb
            rho = num / wsum if wsum else None
            if rho is None:
                sigma, retention, clamped = 0.0, 1.0, False
            else:
                sigma, retention, clamped = sigma_from_rho(rho)
        stds: list[float | None] = []
        counts: list[int] = []
        for k in range(N_BANDS):
            m = sel & (bands == k)
            cnt = int(m.sum())
            counts.append(cnt)
            if cnt < MIN_BAND_PIXELS:
                stds.append(None)
            else:
                stds.append(_robust_std(r_c[m]) / max(retention, 1e-6))
        out["components"][name] = {
            "sigma_px": round(sigma, 4),
            "rho1": None if rho is None else round(rho, 4),
            "retention": round(retention, 4),
            "sigma_clamped": clamped,
            "band_std_measured": [None if v is None else round(v, 6) for v in stds],
            "band_std": [round(v, 6) for v in _fill_bands(stds)],
            "band_pixels": counts,
        }
    return out


# ── synthesis ──────────────────────────────────────────────────────────────

def _interp_bands(luma: torch.Tensor, band_vals: list[float], luma_peak: float = 1.0) -> torch.Tensor:
    """Piecewise-linear lookup between band CENTRES; flat beyond the ends."""
    centres = (torch.arange(N_BANDS, dtype=torch.float32, device=luma.device) + 0.5) / N_BANDS
    vals = torch.tensor(band_vals, dtype=torch.float32, device=luma.device)
    pos = ((_norm_luma_01(luma, luma_peak) - centres[0]) * N_BANDS).clamp(0.0, N_BANDS - 1.0)
    lo = pos.floor().long().clamp(0, N_BANDS - 1)
    hi = (lo + 1).clamp(max=N_BANDS - 1)
    t = pos - lo.float()
    return vals[lo] * (1 - t) + vals[hi] * t


def feather_mask(mask: torch.Tensor, feather_px: float) -> torch.Tensor:
    """[B,H,W] in 0..1 -> feathered. Exactly 0 beyond ~3*sigma of the mask."""
    m = mask.float().clamp(0.0, 1.0)
    if feather_px <= 0:
        return m
    sigma = float(feather_px) / 3.0
    out = gaussian_blur(m[:, None], sigma)[:, 0]
    out = torch.where(out < 1e-4, torch.zeros_like(out), out)  # float dust far from the mask
    return out.clamp(0.0, 1.0)


def synthesize_grain(
    reference_luma: torch.Tensor,
    plate_profile: dict[str, Any],
    missing: dict[str, list[float]],
    seed: int,
    temporal: bool,
) -> torch.Tensor:
    """Grain field [B,H,W,3] (RGB deltas) with the plate's size and per-band std.

    Generated on the CPU so a seed gives the same grain on any device.
    """
    b, h, w = reference_luma.shape
    comps = plate_profile["components"]
    luma_cpu = reference_luma.detach().float().cpu()
    frames = []
    static = None
    peak = float(plate_profile.get("luma_peak", 1.0))
    for i in range(b):
        _c2c_interrupt_check()  # L9.525 Stop button
        if not temporal and static is not None:
            unit = static
        else:
            g = torch.Generator().manual_seed(int(seed) + (i if temporal else 0))
            unit = torch.stack(
                [synth_field(h, w, float(comps[c]["sigma_px"]), g)[0] for c in _COMPONENTS], dim=-1
            )  # [H,W,3]
            if not temporal:
                static = unit
        amp = torch.stack([_interp_bands(luma_cpu[i], missing[c], luma_peak=peak) for c in _COMPONENTS], dim=-1)
        frames.append(from_opponent(unit * amp))
    return torch.stack(frames, dim=0)


def _align(plate: torch.Tensor, generated: torch.Tensor, mask: torch.Tensor):
    n = generated.shape[0]
    if plate.shape[1:3] != generated.shape[1:3]:
        raise ValueError(
            f"FilmGrainMatch: plate is {tuple(plate.shape[1:3])} but generated is "
            f"{tuple(generated.shape[1:3])}; resize one of them first (same H x W required)"
        )
    if plate.shape[0] == 1 and n > 1:
        plate = plate.expand(n, -1, -1, -1)
    elif plate.shape[0] != n:
        n = min(n, plate.shape[0])
        plate, generated = plate[:n], generated[:n]
    if mask.dim() == 2:
        mask = mask[None]
    if mask.dim() != 3:
        raise ValueError(f"FilmGrainMatch: mask must be [B,H,W] or [H,W], got {tuple(mask.shape)}")
    if mask.shape[1:] != generated.shape[1:3]:
        mask = F.interpolate(mask[:, None].float(), size=generated.shape[1:3], mode="bilinear",
                             align_corners=False)[:, 0]
    if mask.shape[0] == 1 and n > 1:
        mask = mask.expand(n, -1, -1)
    elif mask.shape[0] < n:
        mask = torch.cat([mask, mask[-1:].expand(n - mask.shape[0], -1, -1)], dim=0)
    return plate, generated, mask[:n].to(generated.device).float()


def grain_match(
    plate: torch.Tensor,
    generated: torch.Tensor,
    mask: torch.Tensor,
    strength: float = 1.0,
    seed: int = 0,
    temporal: bool = True,
    feather_px: float = 8.0,
    alpha: torch.Tensor | None = None,
    linear: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Measure plate grain outside ``mask``; add the missing grain inside it.

    linear: True = the clips are scene light, False = display 0..1, None = look at the clips (a dark camera EXR
    without a light above 1 looks like display video).
    alpha: an already-feathered composite alpha to use instead of feathering
    ``mask`` (PlateRestore passes its restore_mask). Returns
    (image, grain_only RGB delta actually added, report dict).
    """
    if generated.dim() != 4 or generated.shape[-1] < 3:
        raise ValueError(f"FilmGrainMatch: generated must be IMAGE [B,H,W,3], got {tuple(generated.shape)}")
    if plate.dim() != 4 or plate.shape[-1] < 3:
        raise ValueError(f"FilmGrainMatch: plate must be IMAGE [B,H,W,3], got {tuple(plate.shape)}")
    counts = (int(plate.shape[0]), int(generated.shape[0]))
    plate, generated, mask = _align(plate, generated, mask)
    dropped = counts[0] not in (1, counts[1])
    plate = plate.to(generated.device)
    a = feather_mask(mask, feather_px) if alpha is None else alpha.to(generated.device).float()
    zeros = torch.zeros_like(generated[..., :3], dtype=torch.float32)
    if strength <= 0.0:
        return generated, zeros, {"skipped": "strength is 0"}

    outside = a <= 0.0
    inside = mask > 0.5
    p_max = float(plate[..., :3].max().item()) if plate.numel() else 0.0
    g_max = float(generated[..., :3].max().item()) if generated.numel() else 0.0
    raw_peak = max(p_max, g_max)
    # clip-wide: a share of the pixels, not one overshooting pixel
    gen_linear = is_scene_linear(generated) if linear is None else linear
    shared_peak = raw_peak if raw_peak > 1.001 and (gen_linear or (linear is None and is_scene_linear(plate))) else 1.0
    if linear:
        shared_peak = max(raw_peak, 2.0)  # only says "scene light" to the bands, its size is not used
    plate_prof = measure_profile(plate, outside, luma_peak=shared_peak, flat=True)
    if plate_prof["pixels"] < MIN_BAND_PIXELS:
        return generated, zeros, {"skipped": "no plate pixels outside the mask to measure grain on",
                                  "plate": plate_prof}
    sizes = {c: plate_prof["components"][c]["sigma_px"] for c in _COMPONENTS}
    gen_prof = measure_profile(generated, inside, sigma_override=sizes, luma_peak=shared_peak, flat=True)
    missing: dict[str, list[float]] = {}
    for c in _COMPONENTS:
        p = plate_prof["components"][c]["band_std"]
        gm = gen_prof["components"][c]["band_std"] if gen_prof["pixels"] >= MIN_BAND_PIXELS else [0.0] * N_BANDS
        missing[c] = [math.sqrt(max(pv * pv - gv * gv, 0.0)) * float(strength) for pv, gv in zip(p, gm)]

    b_n, h_img, w_img = int(generated.shape[0]), int(generated.shape[1]), int(generated.shape[2])
    # Fast ROI path for large HD/4K batches: synthesize grain ONLY inside the active mask bbox
    # instead of allocating multiple 10 GB full-4K tensors on CPU!
    if (b_n * h_img * w_img) > 4_000_000:
        any_mask = (a > 0.0).any(dim=0)
        ys, xs = torch.nonzero(any_mask, as_tuple=True)
        if ys.numel() == 0:
            return generated, zeros, {"skipped": "mask is empty"}
        pad_r = int(math.ceil(3 * HP_SIGMA)) + 2
        y0 = max(0, int(ys.min().item()) - pad_r)
        y1 = min(h_img, int(ys.max().item()) + 1 + pad_r)
        x0 = max(0, int(xs.min().item()) - pad_r)
        x1 = min(w_img, int(xs.max().item()) + 1 + pad_r)
        gen_crop = generated[:, y0:y1, x0:x1, :3].float()
        a_crop = a[:, y0:y1, x0:x1]
        gen_luma_crop = gaussian_blur(
            to_opponent(gen_crop).permute(0, 3, 1, 2)[:, :1], HP_SIGMA
        )[:, 0]
        grain_crop = synthesize_grain(gen_luma_crop, plate_prof, missing, seed, temporal).to(generated.device)
        grain_crop = grain_crop * a_crop.unsqueeze(-1)
        raw_crop = gen_crop + grain_crop
        added_crop = torch.maximum(raw_crop, gen_crop.clamp(max=0.0)) if gen_linear else limit_new_values(raw_crop, gen_crop)
        keep_crop = (a_crop <= 0.0).unsqueeze(-1)
        out = generated.clone()
        out_crop_rgb = torch.where(keep_crop, gen_crop, added_crop).to(generated.dtype)
        out[:, y0:y1, x0:x1, :3] = out_crop_rgb
        grain_delta = zeros
        grain_delta[:, y0:y1, x0:x1, :3] = out_crop_rgb.float() - gen_crop
    else:
        gen_luma = gaussian_blur(to_opponent(generated[..., :3].float()).permute(0, 3, 1, 2)[:, :1], HP_SIGMA)[:, 0]
        grain = synthesize_grain(gen_luma, plate_prof, missing, seed, temporal).to(generated.device)
        grain = grain * a.unsqueeze(-1)
        rgb = generated[..., :3].float()
        # Clip-wide HDR detection: avoids hard clipping discontinuity at 1.0 inside HDR gradients! Otherwise grain never
        # pushes a 0-1 pixel out of 0-1 and never cuts light that was already outside it (L9.447).
        raw_rgb = rgb + grain
        added = torch.maximum(raw_rgb, rgb.clamp(max=0.0)) if gen_linear else limit_new_values(raw_rgb, rgb)
        keep = (a <= 0.0).unsqueeze(-1)
        out_rgb = torch.where(keep, rgb, added).to(generated.dtype)
        out = torch.cat([out_rgb, generated[..., 3:]], dim=-1) if generated.shape[-1] > 3 else out_rgb
        out = torch.where(keep.expand_as(out), generated, out)  # bit-exact outside
        grain_delta = out_rgb.float() - rgb
    report = {
        "estimator": f"residual = x - gauss(sigma={HP_SIGMA}); band std = 1.4826*MAD / retention; "
                     f"grain size from lag-1 autocorr via simulated LUT; {N_BANDS} luma bands; Y/Cb/Cr",
        "strength": float(strength), "seed": int(seed), "temporal": bool(temporal),
        "plate": plate_prof, "generated_inside_mask": gen_prof,
        "missing_std": {c: [round(v, 6) for v in missing[c]] for c in _COMPONENTS},
    }
    report["changed_px_outside_mask"] = int(((grain_delta != 0).any(-1) & (mask <= 0.0)).sum())
    if dropped:
        report["frame_counts"] = {"plate": counts[0], "generated": counts[1], "used": int(generated.shape[0])}
    return out, grain_delta, report


def summary_text(report: dict[str, Any]) -> str:
    if "skipped" in report:
        return f"Film grain match skipped: {report['skipped']}."
    p = report["plate"]["components"]
    fc = report.get("frame_counts")
    lines = [] if not fc else [f"WARNING: plate has {fc['plate']} frames and generated {fc['generated']}: only the first "
                               f"{fc['used']} were processed and returned."]
    lines += [f"Plate grain measured on {report['plate']['pixels']} px outside the mask."]
    out_px = report.get("changed_px_outside_mask")
    if out_px is not None:
        lines.append(f"{out_px} pixels outside the mask were changed"
                     + (" by the soft edge. feather_px 0 leaves every pixel outside the mask as it is." if out_px else "."))
    for c in _COMPONENTS:
        d = p[c]
        bands = ", ".join(f"{v:.4f}" for v in d["band_std"])
        clamp = " (coarser than the measurable range, clamped)" if d["sigma_clamped"] else ""
        lines.append(f"{c}: size sigma {d['sigma_px']:.2f} px{clamp}; std per band (dark->bright) [{bands}]")
    return "\n".join(lines)
