"""Colour lock for H3 Subject Uncrop (ledger L9.512).

A generated crop comes back with a slightly different colour than the plate, and the difference changes from frame to
frame and across the picture. Pasted through a mask that shows as a coloured edge that flickers. This learns the
difference from plate pixels the edit did NOT change (a ring outside the mask, after a gap) and takes it out of the
generated crop before the paste:

1. fit      Oklab, per frame: an offset plus a small 3x3 matrix, robust (Tukey weights), so pixels that really differ -
            a new shadow, bounce light, smoke, a moved object - do not count. The matrix is held back in colour
            directions the ring never shows, and the correction is not extrapolated past the ring's colours.
2. time     the matrix is fitted over a window of frames, the offset is smoothed by how much it can be trusted (how well
            separate parts of the ring agree), and nothing crosses a scene cut.
3. membrane what is left of the difference next to the mask, low frequencies only, spread into the edit and faded out
            with depth; limited, and blind to the pixels step 1 rejected.
4. edge     a short feather where a long one would show the replaced subject through the new one; decided per spot and
            steadied over time. It only chooses between plate and generated picture, it never makes a colour up.
            Optional, off by default: take out a thin coloured halo whose colour is found nowhere else near it. A real
            trim that exists only on the rim looks the same, so that stays the user's decision.
5. mask     optional: mask edge steadied over time with optical flow of the PLATE (never of the generated clip).

Everything is added as a difference to the encoded pixels, nothing is clamped: zero correction returns the input bits
and values above 1 survive. The idea "learn the drift from the pixels the edit kept, trimming the ones it changed" comes
from AusBoss `_kept_fit` (ComfyUI-AusBoss nodes/_color_helpers.py, MIT, Copyright (c) 2026 ausboss); the fit, the time
handling, the membrane and the edge work here are our own.
"""
from __future__ import annotations

from mmx_utils.interrupt_check import check as _c2c_check_interrupt
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from .color_space import (is_scene_linear, linear_srgb_to_oklab, linear_to_srgb, oklab_to_linear_srgb,
                          srgb_to_linear)
from .plate_restore import (PROTECT_MODES, _grow_mask, expected_crop_size, inward_feather, linear_alpha_blend,
                            protect_alpha, recover_vae_crop)

LOCK_MODES = ("off", "match", "match + edge")
VIEWS = ("off", "before | after", "colour change x4", "ring used")

FIT_SHORT = 256            # cells on the short side of the measuring grid
RIDGE = 0.03 ** 2          # Oklab variance below which a colour direction keeps "no change"
MAX_OFFSET = 0.12          # Oklab: a larger drift is new content, not drift
MAX_GAIN = 0.35            # largest singular value of the matrix
MAX_MEMBRANE = 0.08
SCALE_FLOOR = 0.004        # robust scale never below the VAE's own noise
RIM = 4.0                  # px: depth the opt-in rim clean-up works at full strength (gone at twice that)
MATRIX_SIGMA = 8.0         # frames
CUT_LEVEL = 0.10
GHOST = (0.05, 0.12)       # Oklab: how different the old picture must be before it counts as "showing through"
CUT_DEPTH = (12.0, 20.0)   # px: past this depth a very different old picture is never mixed in, whatever is outside
HALO = (0.04, 0.08)        # Oklab: how far a rim colour must be from every colour nearby to count as halo
EDGE_BLUR = 1.5            # px
EDGE_TIME = 2.5            # frames
FIT_SAMPLES = 8000         # ring pixels per frame the fit reads (evenly spread; 15 numbers do not need more)
F64 = torch.float64


@dataclass
class LockSettings:
    mode: str = "match"
    strength: float = 1.0
    time_smooth: float = 0.65
    ring_gap: int = 12
    ring_width: int = 32
    edge_reach: int = 48
    hide_old_subject: float = 0.0
    rim_colour_cleanup: float = 0.0
    steady_mask: float = 0.0
    view: str = "off"


# ── small helpers ────────────────────────────────────────────────────────────────────────────────────────────────

def to_lab(rgb: torch.Tensor) -> torch.Tensor:
    return linear_srgb_to_oklab(srgb_to_linear(rgb[..., :3].float()))


def add_lab(rgb: torch.Tensor, lab: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """rgb [.., C>=3] moved by ``delta`` (Oklab), as a difference: delta 0 returns the same bits."""
    a, b = linear_to_srgb(oklab_to_linear_srgb(lab)), linear_to_srgb(oklab_to_linear_srgb(lab + delta))
    out = rgb[..., :3].float() + (b - a)
    return out if rgb.shape[-1] == 3 else torch.cat([out, rgb[..., 3:].float()], dim=-1)


def blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian blur of [H, W] or [H, W, C]; zero padding (callers normalise by the blurred weight)."""
    flat = x.ndim == 2
    y = (x[..., None] if flat else x).movedim(-1, 0)[:, None]
    r = max(1, int(math.ceil(3.0 * sigma)))
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=y.dtype) ** 2 / (2.0 * sigma * sigma))
    k = k / k.sum()
    y = F.conv2d(F.conv2d(y, k.view(1, 1, 1, -1), padding=(0, r)), k.view(1, 1, -1, 1), padding=(r, 0))
    y = y[:, 0].movedim(0, -1)
    return y[..., 0] if flat else y


def local_mean(x: torch.Tensor, w: torch.Tensor, sigma: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean of x [H, W, C] over the pixels w counts, and how much weight was there."""
    den = blur(w, sigma)
    return blur(x * w[..., None], sigma) / den.clamp_min(1e-6)[..., None], den


def smoothstep(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    t = ((x - lo) / max(hi - lo, 1e-9)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def depth_inside(inside: torch.Tensor) -> torch.Tensor:
    """Distance in px to the nearest pixel outside (the array border counts as more of the same)."""
    arr = (inside > 0.5).cpu().numpy()
    if arr.all():
        return torch.full(inside.shape, 4096.0, device=inside.device)
    return torch.from_numpy(ndimage.distance_transform_edt(arr).astype(np.float32)).to(inside.device)


def tukey(r: torch.Tensor, scale: float) -> torch.Tensor:
    u = (r / (4.685 * scale)).clamp(max=1.0)
    return (1 - u * u) ** 2


def robust_scale(r: torch.Tensor) -> float:
    """Spread of the 3-channel residual lengths r (median of a chi-3 is 1.54 sigma)."""
    return max(SCALE_FLOOR, float(r.median()) / 1.54)


def scene_cuts(plate: torch.Tensor) -> list[int]:
    """First frame of every shot (always contains 0), read from the PLATE."""
    n = int(plate.shape[0])
    if n < 2:
        return [0]
    small = torch.stack([F.interpolate(f[..., :3].float().movedim(-1, 0)[None].clamp(0, 1), size=(24, 32),
                                       mode="area")[0].cpu() for f in plate])
    d = (small[1:] - small[:-1]).abs().mean(dim=(1, 2, 3))
    out = [0]
    for i in range(n - 1):
        near = torch.cat([d[max(0, i - 4):i], d[i + 1:i + 5]])
        usual = float(near.median()) if len(near) else 0.0
        if float(d[i]) > CUT_LEVEL and float(d[i]) > 3.0 * usual:
            out.append(i + 1)
    return out


def shot_numbers(shots: list[int], n: int) -> np.ndarray:
    return np.searchsorted(np.asarray(shots), np.arange(n), side="right")


# ── steady mask ──────────────────────────────────────────────────────────────────────────────────────────────────

def steady_masks(masks: list[torch.Tensor], plate: torch.Tensor, rects: list[tuple[int, int, int, int]],
                 strength: float, shots: list[int], reach: int = 2) -> tuple[list[torch.Tensor], str]:
    """Flow-aligned weighted median of each box mask with its neighbours in time. The flow (OpenCV DIS: classical, no
    weights to download) is read from the plate."""
    n = len(masks)
    if strength <= 0 or n < 2:
        return masks, ""
    try:
        import cv2
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    except Exception:  # noqa: BLE001 - optional package
        return masks, "steady_mask needs OpenCV (pip install opencv-python-headless); the mask was used as given"
    shot = shot_numbers(shots, n)
    luma = np.array([0.2126, 0.7152, 0.0722], np.float32)

    def grey(i, rect, size):
        x, y, w, h = rect
        g = (plate[i, y:y + h, x:x + w, :3].float().clamp(0, 1).cpu().numpy() @ luma * 255.0 + 0.5).astype(np.uint8)
        return g if (w, h) == size else cv2.resize(g, size, interpolation=cv2.INTER_AREA)

    out = []
    for i in range(n):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        x, y, w, h = rects[i]
        if min(w, h) < 32:
            out.append(masks[i])
            continue
        f = min(1.0, 512.0 / min(w, h))
        size = (round(w * f), round(h * f))
        here = grey(i, rects[i], size)
        sx, sy = np.meshgrid(np.arange(size[0], dtype=np.float32), np.arange(size[1], dtype=np.float32))
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        vals = [masks[i].float().cpu().numpy()]
        wts = [np.full((h, w), 1.0 + 4.0 * (1.0 - strength), np.float32)]
        for j in range(max(0, i - reach), min(n, i + reach + 1)):
            if j == i or shot[j] != shot[i]:
                continue
            there = grey(j, rects[i], size)
            fl = dis.calc(here, there, None)
            moved = cv2.remap(there, sx + fl[..., 0], sy + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            wrong = cv2.GaussianBlur(np.abs(moved.astype(np.float32) - here), (0, 0), 1.5)
            trust = np.exp(-(wrong / 12.0) ** 2)
            fl = cv2.resize(fl, (w, h)) * np.array([w / size[0], h / size[1]], np.float32)
            jx, jy, jw, jh = rects[j]
            px, py = gx + fl[..., 0] + (x - jx), gy + fl[..., 1] + (y - jy)
            seen = (px >= 0) & (py >= 0) & (px <= jw - 1) & (py <= jh - 1)
            vals.append(cv2.remap(masks[j].float().cpu().numpy(), px.astype(np.float32), py.astype(np.float32),
                                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
            wts.append(np.where(seen, cv2.resize(trust, (w, h)), 0.0).astype(np.float32))
        v, wt = np.stack(vals), np.stack(wts)
        order = np.argsort(v, axis=0)
        v, wt = np.take_along_axis(v, order, 0), np.take_along_axis(wt, order, 0)
        pick = (np.cumsum(wt, 0) >= 0.5 * wt.sum(0, keepdims=True)).argmax(0)
        out.append(torch.from_numpy(np.take_along_axis(v, pick[None], 0)[0].copy()).to(masks[i]))
    return out, ""


def painted_past(gen_minus_plate: torch.Tensor, mask: torch.Tensor, reach: int = 12) -> float:
    """Share of the first ``reach`` px outside the mask where the generated picture clearly shows something else: the
    model drew the new subject larger than the mask (its masks are 32 px cells), and the paste has to cut it off."""
    inside = (mask > 0.02).float()
    near = (_grow_mask(inside, reach) - inside) > 0.5
    return float((blur(gen_minus_plate, 2.0).norm(dim=-1)[near] > 0.08).float().mean()) if bool(near.any()) else 0.0


def mask_jitter(masks: list[torch.Tensor], shots: list[int]) -> float:
    """How much the mask edge jumps back and forth, in px: pixels that differ from BOTH neighbours the same way,
    divided by the outline length. Smooth motion gives about 0."""
    total, edge, cuts = 0.0, 0.0, set(shots)
    for i in range(1, len(masks) - 1):
        a, b, c = (masks[k] > 0.5 for k in (i - 1, i, i + 1))
        if a.shape != b.shape or b.shape != c.shape or i in cuts or i + 1 in cuts:
            continue
        total += float(((b != a) & (b != c)).sum())
        edge += float((b[:, 1:] != b[:, :-1]).sum() + (b[1:] != b[:-1]).sum())
    return total / max(edge, 1.0)


# ── the fit ──────────────────────────────────────────────────────────────────────────────────────────────────────

@dataclass
class Frame:
    ok: bool
    inside: torch.Tensor                  # [h, w] depth inside the edit, in box px, on the measuring grid
    share: float = 0.0
    gen: torch.Tensor | None = None       # [h, w, 3] Oklab
    diff: torch.Tensor | None = None      # plate - generated
    ring: torch.Tensor | None = None      # [h, w] 0 / 1 evidence
    weight: torch.Tensor | None = None    # ring x robust weight (after fit)
    mask: torch.Tensor | None = None


def _evidence(mask: torch.Tensor | None, h: int, w: int, s: LockSettings, device) -> tuple[torch.Tensor, torch.Tensor]:
    """(ring, edit) at box size. No mask: the edit is the box without its border band, the ring is that band."""
    inset = torch.zeros(h, w, device=device)
    i = 2 if min(h, w) > 8 else 0
    inset[i:h - i, i:w - i] = 1.0
    if mask is None:
        band = max(4, min(s.ring_width, min(h, w) // 4))
        edit = torch.zeros(h, w, device=device)
        edit[band:h - band, band:w - band] = 1.0
        return (1.0 - edit) * inset, edit
    near = _grow_mask((mask > 0.02).float(), s.ring_gap)
    ring = (_grow_mask(near, s.ring_width) - near).clamp(0, 1) * inset
    if float(ring.mean()) < 0.01:
        ring = (1.0 - near) * inset
    return ring, (mask > 0.5).float()


def _down(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    y = (x[..., None] if x.ndim == 2 else x).movedim(-1, 0)[None]
    y = F.interpolate(y, size=size, mode="area")[0].movedim(0, -1)
    return y[..., 0] if x.ndim == 2 else y


def measure(gen: torch.Tensor, plate: torch.Tensor, mask: torch.Tensor | None, s: LockSettings) -> Frame:
    h, w = gen.shape[:2]
    ring, edit = _evidence(mask, h, w, s, gen.device)
    k = max(1, round(min(h, w) / FIT_SHORT))
    size = (max(1, h // k), max(1, w // k))
    ring = (_down(ring, size) > 0.99).float()
    fr = Frame(False, _down(depth_inside(edit), size), float(ring.mean()))
    g = linear_srgb_to_oklab(_down(srgb_to_linear(gen[..., :3]), size))
    p = linear_srgb_to_oklab(_down(srgb_to_linear(plate[..., :3]), size))
    ring = ring * (torch.isfinite(g).all(-1) & torch.isfinite(p).all(-1))
    g, p = torch.nan_to_num(g), torch.nan_to_num(p)
    fr.ok, fr.gen, fr.diff, fr.ring = float(ring.sum()) >= 64, g, p - g, ring
    fr.mask = None if mask is None else _down(mask, size)
    return fr


def _near(n: int, i: int, lo: int, hi: int, sigma: float) -> torch.Tensor:
    """Gaussian weights around frame i, zero outside the shot [lo, hi)."""
    t = torch.arange(n, dtype=F64) - i
    g = torch.exp(-t * t / (2 * sigma * sigma))
    g[:lo] = 0
    g[hi:] = 0
    return g


def _wmean(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (x * w[:, None]).sum(0) / w.sum().clamp_min(1e-9)


def _fit_shot(frames: list[Frame], live: list[int], n: int, a: int, b: int) -> dict:
    """One shot: robust weights, matrix per frame, offset per frame at the shot's colour centre, and its error."""
    data = {}
    for i in live:
        at = torch.nonzero(frames[i].ring > 0.5)
        at = at[:: max(1, len(at) // FIT_SAMPLES)]
        yy, xx = at[:, 0], at[:, 1]
        gh, gw = frames[i].ring.shape
        data[i] = (frames[i].gen[yy, xx].to("cpu", F64), frames[i].diff[yy, xx].to("cpu", F64),
                   (yy * 4 // gh * 4 + xx * 4 // gw).cpu())
    c = torch.stack([data[i][0].median(0).values for i in live]).median(0).values
    w, M = {}, {}
    for i in live:
        _, d, _ = data[i]
        o = d.median(0).values
        for _ in range(5):
            r = (d - o).norm(dim=1)
            w[i] = tukey(r, robust_scale(r))
            o = _wmean(d, w[i])
    for _ in range(3):
        sxx, sxd, means = torch.zeros(n, 3, 3, dtype=F64), torch.zeros(n, 3, 3, dtype=F64), {}
        for i in live:
            x, d, _ = data[i]
            xm, dm = means[i] = (_wmean(x, w[i]), _wmean(d, w[i]))
            xw = (x - xm) * w[i][:, None] / w[i].sum().clamp_min(1e-9)
            sxx[i], sxd[i] = xw.T @ (x - xm), xw.T @ (d - dm)
        have = torch.tensor([float(k in means) for k in range(n)], dtype=F64)
        for i in live:
            g = _near(n, i, a, b, MATRIX_SIGMA) * have
            g = g / g.sum()
            m = torch.linalg.solve(torch.einsum("t,tij->ij", g, sxx) + RIDGE * torch.eye(3, dtype=F64),
                                   torch.einsum("t,tij->ij", g, sxd)).T
            M[i] = m * min(1.0, MAX_GAIN / max(float(torch.linalg.matrix_norm(m, 2)), 1e-9))
            x, d, _ = data[i]
            r = (d - means[i][1] - (x - means[i][0]) @ M[i].T).norm(dim=1)
            w[i] = tukey(r, robust_scale(r))
    raw, se, rng = {}, {}, {}
    for i in live:
        x, d, cell = data[i]
        e = d - (x - c) @ M[i].T                                         # the offset each pixel votes for, at colour c
        raw[i] = _wmean(e, w[i])
        votes = [_wmean(e[cell == q], w[i][cell == q]) for q in range(16) if float(w[i][cell == q].sum()) > 8]        # do separate parts of the ring agree?
        se[i] = (torch.stack(votes).std(0) / math.sqrt(len(votes)) if len(votes) > 2
                 else torch.full((3,), 0.01, dtype=F64)).clamp_min(2e-4)
        f = frames[i]
        rest = f.diff - raw[i].to(f.diff) - (f.gen - c.to(f.gen)) @ M[i].to(f.gen).T
        f.weight = f.ring * tukey(rest.norm(dim=-1), robust_scale((e - raw[i]).norm(dim=1)))
        rng[i] = torch.quantile(x, torch.tensor([0.01, 0.99], dtype=F64), dim=0)
    return {"centre": c, "matrix": M, "raw": raw, "se": se, "range": rng}


def _smooth_offsets(raw: torch.Tensor, se: torch.Tensor, idx: torch.Tensor, a: int, b: int, amount: float) -> torch.Tensor:
    """[b - a, 3]. Local line through the per-frame offsets (a ramp keeps its ends), then each frame moves from that
    line towards its own measurement as far as the measurement can be trusted: real flicker of the generated clip is
    followed, the fit's own noise is not."""
    out = torch.zeros(b - a, 3, dtype=F64)
    for i in range(a, b):
        t = (idx - i).to(F64)
        g = torch.exp(-t * t / (2 * (0.6 + 6.0 * amount) ** 2))
        wt = g[:, None] / (se ** 2 + 1e-6)
        s0, s1, s2 = wt.sum(0), (wt * t[:, None]).sum(0), (wt * t[:, None] ** 2).sum(0)
        y0, y1 = (wt * raw).sum(0), (wt * t[:, None] * raw).sum(0)
        det = s0 * s2 - s1 * s1
        line = (s2 * y0 - s1 * y1) / det.clamp_min(1e-30)
        out[i - a] = torch.where(det > 1e-9 * s0 * s0, line, y0 / s0.clamp_min(1e-30))
    at = idx - a
    if amount <= 0:
        out[at] = raw
        return out
    wobble = raw - out[at]
    real = ((wobble ** 2).median(0).values / 0.455 - (se ** 2).mean(0)).clamp_min(0)
    stiff = 4.0 * amount / (1.0 - min(amount, 0.999))
    out[at] = out[at] + real / (real + stiff * se ** 2) * wobble
    return out


def fit(frames: list[Frame], shots: list[int], s: LockSettings) -> dict:
    """Per frame: offset [n, 3] at colour ``centre``, matrix [n, 3, 3] and the ring's colour range."""
    n = len(frames)
    m = {"offset": torch.zeros(n, 3), "matrix": torch.zeros(n, 3, 3), "centre": torch.zeros(n, 3),
         "lo": torch.zeros(n, 3), "hi": torch.zeros(n, 3), "known": torch.zeros(n, dtype=torch.bool)}
    for a, b in zip(shots, shots[1:] + [n]):
        live = [i for i in range(a, b) if frames[i].ok]
        if not live:
            continue
        r = _fit_shot(frames, live, n, a, b)
        off = _smooth_offsets(torch.stack([r["raw"][i] for i in live]), torch.stack([r["se"][i] for i in live]),
                              torch.tensor(live), a, b, float(s.time_smooth))
        for i in range(a, b):
            k = min(live, key=lambda j: abs(j - i))
            o = off[i - a]
            m["offset"][i] = (o * min(1.0, MAX_OFFSET / max(float(o.norm()), 1e-9))).float()
            m["matrix"][i], m["centre"][i] = r["matrix"][k].float(), r["centre"].float()
            m["lo"][i], m["hi"][i], m["known"][i] = r["range"][k][0].float(), r["range"][k][1].float(), True
    return m


def correction(lab: torch.Tensor, m: dict, i: int) -> torch.Tensor:
    """The Oklab change for every pixel: never extrapolated far past the colours the ring showed."""
    o, M, c, lo, hi = (m[k][i].to(lab) for k in ("offset", "matrix", "centre", "lo", "hi"))
    margin = torch.tensor([0.10, 0.04, 0.04], device=lab.device, dtype=lab.dtype)
    x = torch.minimum(torch.maximum(lab, lo - margin), hi + margin)
    return o + (x - c) @ M.T


def membranes(frames: list[Frame], m: dict, shots: list[int], s: LockSettings,
              scales: list[float]) -> list[torch.Tensor | None]:
    """Low-frequency rest of the difference at the mask edge, spread inwards and faded out with depth."""
    n, shot = len(frames), shot_numbers(shots, len(frames))
    parts: list[tuple[torch.Tensor, torch.Tensor] | None] = []
    for i, f in enumerate(frames):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        if f.weight is None or not bool((f.weight > 0).any()):
            parts.append(None)
            continue
        e = f.diff - correction(f.gen, m, i)
        r = e.norm(dim=-1)
        w = f.weight * tukey(r, robust_scale(r[f.weight > 0]))
        base = max(1.5, 0.25 * s.ring_width / scales[i])
        parts.append((blur(e * w[..., None], base), blur(w, base)))
    out: list[torch.Tensor | None] = []
    sig = 0.5 + 2.5 * s.time_smooth
    for i, f in enumerate(frames):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        if parts[i] is None:
            out.append(None)
            continue
        num, den = torch.zeros_like(parts[i][0]), torch.zeros_like(parts[i][1])
        for j in range(max(0, i - 6), min(n, i + 7)):
            if parts[j] is None or parts[j][1].shape != den.shape or shot[j] != shot[i]:
                continue
            g = math.exp(-((j - i) ** 2) / (2 * sig * sig))
            num, den = num + g * parts[j][0], den + g * parts[j][1]
        field, left = torch.zeros_like(num), torch.ones_like(den)
        for step in (0.0, 0.5, 1.0, 2.0, 4.0):                           # nearest evidence first, then wider
            sg = step * max(2.0, s.ring_width / scales[i])
            nn, dd = (num, den) if step == 0 else (blur(num, sg), blur(den, sg))
            conf = left * (dd / (dd + 0.02))
            field, left = field + conf[..., None] * nn / dd.clamp_min(1e-6)[..., None], left - conf
        field = field * (MAX_MEMBRANE / field.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp(max=1.0)
        # Allow bounded negative darkening on dark shots so overly bright generations don't leave bright halos.
        if f.ring is not None and bool((f.ring > 0.5).any()):
            ring_L = float(f.gen[..., 0][f.ring > 0.5].median().item())
            if ring_L < 0.35:
                field[..., 0] = field[..., 0].clamp_min(-0.15)
        fade = 1.0 - smoothstep(f.inside, 0.0, float(max(1, s.edge_reach)))
        out.append(field * fade[..., None])
    return out


# ── edge clean-up ────────────────────────────────────────────────────────────────────────────────────────────────

def short_edges(frames: list[Frame], m: dict, fields: list[torch.Tensor | None], shots: list[int], s: LockSettings,
                scales: list[float], feather: int) -> list[torch.Tensor | None]:
    """Per frame [h, w] 0..1 on the measuring grid: where the paste should use a 2 px edge and not the long feather.

    The long feather mixes in the plate, which inside the mask still shows the OLD subject (measured on real H3 renders:
    34-47 % of it in the edge band at feather 16). Where the generated picture differs from the plate inside the mask
    much more than just outside it, there is no seam to hide. Matching background keeps its long feather. The decision is
    averaged over neighbouring frames at the same place in the crop box, so a spot does not switch back and forth.
    (Moving the neighbours along the plate's optical flow was measured too: the flow is unsure exactly at the subject's
    edge, and the paste weight jumped 20-25 % MORE than with the plain average.)"""
    if feather <= 2 or s.hide_old_subject <= 0:
        return [None] * len(frames)
    n, shot, band = len(frames), shot_numbers(shots, len(frames)), float(max(4, min(int(feather), 12)))
    parts: list[tuple[torch.Tensor, torch.Tensor] | None] = []
    for i, f in enumerate(frames):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        if f.mask is None or not bool((f.mask > 0.5).any()):
            parts.append(None)
            continue
        px = 1.0 / scales[i]
        d = f.diff
        if s.strength > 0 and bool(m["known"][i]):
            d = d - s.strength * (correction(f.gen, m, i) + (0.0 if fields[i] is None else fields[i]))
        outside, sg = (f.mask <= 0.02).float(), max(0.7, 0.75 * band * px)
        out_mean, sure, left = torch.zeros_like(d), torch.zeros_like(outside), torch.ones_like(outside)
        while True:                                                      # nearest outside pixels first, then further out,
            near, od = local_mean(d, outside, sg)                        # so a wide feather is judged to its full depth
            last = sg >= feather * px
            conf = left * (od / (od + (0.002 if last else 0.02)))
            out_mean, sure, left = out_mean + conf[..., None] * near, sure + conf, left - conf
            if last:
                break
            sg = 2 * sg
        out_mean = out_mean / sure.clamp_min(1e-6)[..., None]
        in_mean, _ = local_mean(d, (f.mask > 0.5).float(), max(0.7, 0.5 * band * px))
        ratio = out_mean.norm(dim=-1) / in_mean.norm(dim=-1).clamp_min(1e-4)
        agree = (1.0 - smoothstep(ratio, 0.2, 0.6)) * sure
        # where the model drew past the mask both sides differ and the feather softens the cut - but not deeper than this
        agree = torch.maximum(agree, smoothstep(f.inside, *CUT_DEPTH))
        ghost = smoothstep(blur(d, max(0.6, 2.0 * px)).norm(dim=-1), *GHOST)
        zone = ((f.inside > 0) & (f.inside <= feather + 4)).float()
        sg = max(0.6, EDGE_BLUR * px)
        parts.append((blur(agree * ghost * zone, sg), blur(zone, sg)))
    sig = 0.2 + EDGE_TIME * s.time_smooth
    out: list[torch.Tensor | None] = []
    for i in range(n):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        if parts[i] is None:
            out.append(None)
            continue
        num, den = (t.clone() for t in parts[i])
        for j in range(max(0, i - 6), min(n, i + 7)):
            if j == i or parts[j] is None or shot[j] != shot[i] or s.time_smooth <= 0:
                continue
            g = math.exp(-((j - i) ** 2) / (2 * sig * sig))
            pair = torch.stack(parts[j])
            if pair.shape[1:] != num.shape:                              # the crop box follows the subject: same place in it
                pair = F.interpolate(pair[None], size=num.shape, mode="bilinear", align_corners=False)[0]
            num, den = num + g * pair[0], den + g * pair[1]
        out.append(num / den.clamp_min(1e-4) * (den > 1e-3))
    return out


def _found_near(lab: torch.Tensor, where: torch.Tensor, look: torch.Tensor) -> torch.Tensor:
    """[h, w]: Oklab distance from each pixel of ``lab`` to the closest colour among the pixels ``where`` up to 32 px away
    (40 spots around it, not every one; ``lab`` is already a small local mean). 1 where there is nothing to compare."""
    h, w = where.shape
    best = torch.ones(h, w, device=lab.device)
    for radius in (6, 10, 16, 24, 32):
        for k in range(8):
            dy, dx = round(radius * math.sin(k * math.pi / 4)), round(radius * math.cos(k * math.pi / 4))
            y0, y1, x0, x1 = max(0, -dy), min(h, h - dy), max(0, -dx), min(w, w - dx)
            if y0 >= y1 or x0 >= x1:
                continue
            here, there = (slice(y0, y1), slice(x0, x1)), (slice(y0 + dy, y1 + dy), slice(x0 + dx, x1 + dx))
            d = (lab[there] - lab[here]).norm(dim=-1)
            best[here] = torch.where(where[there] & look[here], torch.minimum(best[here], d), best[here])
    return best


def clean_rim(rgb: torch.Tensor, plate: torch.Tensor, mask: torch.Tensor, amount: float) -> torch.Tensor:
    """Opt-in: takes a thin coloured halo out of the outermost pixels of the subject. A pixel only counts as halo when its
    colour is found neither deeper inside the subject nor in the generated picture around the mask, so a shoe, a patch or
    a shadow that goes on inside or past the mask is left alone. A trim that exists ONLY on the rim passes that test too:
    nothing in the picture tells it from a halo, so this must never run unasked."""
    depth = depth_inside((mask > 0.5).float())
    core = (mask > 0.98) & (depth > 2 * RIM)
    if amount <= 0 or float(core.sum()) < 32:
        return rgb
    lab, old = to_lab(rgb), to_lab(plate)
    rim = (mask > 0.02) & (depth < 2 * RIM)
    have, _ = local_mean(lab, (mask > 0.02).float(), 1.0)
    beyond = depth_inside((mask <= 0.02).float()) > RIM                  # a halo's own spill past the edge is no witness
    # each side is averaged on its own, so the halo does not leak into what it is compared with
    sides = torch.where(core[..., None], local_mean(lab, core.float(), 1.0)[0],
                        torch.where(beyond[..., None], local_mean(lab, beyond.float(), 1.0)[0], have))
    strange = smoothstep(_found_near(sides, core | beyond, rim), *HALO)
    solid, sd = local_mean(lab, core.float(), 2 * RIM)
    around, ad = local_mean(old, (mask <= 0.02).float(), 2 * RIM)
    line = (solid - around)[..., 1:]
    t = (((have - around)[..., 1:] * line).sum(-1) / (line * line).sum(-1).clamp_min(1e-8)).clamp(0, 1)
    fringe = have[..., 1:] - around[..., 1:] - t[..., None] * line
    w = (1.0 - smoothstep(depth, RIM, 2.0 * RIM)) * rim * strange * (sd / (sd + 0.02)) * (ad / (ad + 0.02))
    delta = torch.zeros_like(lab)                                        # chroma only: rim light keeps its brightness
    delta[..., 1:] = -fringe * (w * amount)[..., None]
    return add_lab(rgb, lab, delta)


# ── the whole paste ──────────────────────────────────────────────────────────────────────────────────────────────

def _view(kind: str, before: torch.Tensor, after: torch.Tensor, plate: torch.Tensor, fr: Frame) -> torch.Tensor:
    if kind == VIEWS[1]:
        return torch.cat([before[..., :3], after[..., :3]], dim=1)
    if kind == VIEWS[2]:
        return 0.5 + 4.0 * (after[..., :3] - before[..., :3])
    base = plate[..., :3].float() * 0.45
    if fr.weight is None:
        return base
    used, ring = (F.interpolate(t[None, None], size=base.shape[:2], mode="nearest")[0, 0] for t in (fr.weight, fr.ring))
    return base + 0.45 * torch.stack([ring * (1 - used), ring * used, torch.zeros_like(ring)], -1)


def _stack_views(views: list[torch.Tensor]) -> torch.Tensor:
    h, w = views[0].shape[:2]
    return torch.stack([v if v.shape[:2] == (h, w) else
                        F.interpolate(v.movedim(-1, 0)[None], size=(h, w), mode="area")[0].movedim(0, -1) for v in views])


def locked_paste_frames(crops: torch.Tensor, originals: torch.Tensor, boxes: list[dict], feather: int,
                        masks: torch.Tensor | None, protect: str, s: LockSettings, *, resize_image, resize_mask,
                        device: torch.device | None = None) -> tuple[torch.Tensor, list[dict], dict, torch.Tensor | None]:
    """Subject Uncrop's paste with the colour lock: (images, ledger, info, check view or None). The ledger has the same
    keys as plate_restore.protected_paste_frames."""
    if protect not in PROTECT_MODES:
        raise ValueError(f"Unknown protect mode {protect!r}; use one of {PROTECT_MODES}.")
    if masks is None and protect in ("exact outside mask", "soft mask edge"):
        raise ValueError(f"protect = '{protect}' needs cropped_masks: it is the mask that says what may change.")
    n, ih, iw = len(boxes), int(originals.shape[1]), int(originals.shape[2])
    dev = device or originals.device
    rects = [tuple(int(round(b[k])) for k in ("x", "y", "width", "height")) for b in boxes]
    shots = scene_cuts(originals[:n])
    scene_linear = is_scene_linear(originals[:n], crops[:n])
    box_masks = None if masks is None else [resize_mask(masks[i].float(), r[2], r[3]).cpu() for i, r in enumerate(rects)]
    jitter = jitter_after = mask_jitter(box_masks, shots) if box_masks else 0.0
    note = ""
    if box_masks and s.steady_mask > 0:
        box_masks, note = steady_masks(box_masks, originals, rects, s.steady_mask, shots)
        jitter_after = mask_jitter(box_masks, shots)

    def load(i):
        x, y, w, h = rects[i]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(iw, x + w), min(ih, y + h)
        plate_valid = originals[i, y0:y1, x0:x1, :]
        if (x0, y0, x1, y1) != (x, y, x + w, y + h):
            pl_pad = (x0 - x, (x + w) - x1, y0 - y, (y + h) - y1)
            plate = F.pad(plate_valid.movedim(-1, 0)[None], pl_pad, mode="replicate")[0].movedim(0, -1)
        else:
            plate = plate_valid
        ew, eh = expected_crop_size(boxes[i], w, h)
        src, margins = recover_vae_crop(crops[i], ew, eh, lambda: resize_image(plate, ew, eh).to(crops.device))
        gen, plate = resize_image(src, w, h).to(dev).float(), plate.to(dev).float()
        bad = ~torch.isfinite(gen).all(-1)                               # a broken pixel must not spread through the blurs
        if bool(bad.any()):
            c = min(gen.shape[-1], plate.shape[-1])
            gen = torch.nan_to_num(gen)
            gen[..., :c] = torch.where(bad[..., None], plate[..., :c], gen[..., :c])
        return plate, gen, (None if box_masks is None else box_masks[i].to(dev)), margins

    frames = []
    for i in range(n):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        plate, gen, m, _ = load(i)
        frames.append(measure(gen, plate, m, s))
    model = fit(frames, shots, s)
    scales = [r[2] / max(1, f.inside.shape[1]) for r, f in zip(rects, frames)]
    fields = membranes(frames, model, shots, s, scales) if s.mode == LOCK_MODES[2] else [None] * n
    exact = protect == "exact outside mask"
    short = short_edges(frames, model, fields, shots, s, scales, feather) if exact and box_masks else [None] * n

    out, ledger, views, err, drift, past = originals.clone(), [], [], [], [], []
    for i in range(n):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        x, y, w, h = rects[i]
        x0, y0, x1, y1 = max(0, x), max(0, y), min(iw, x + w), min(ih, y + h)
        plate, gen, m, margins = load(i)
        region = out[i, y0:y1, x0:x1, :]
        alpha = plain = protect_alpha(protect, h, w, x, y, ih, iw, feather, m, dev, torch.float32)
        new = gen
        if s.strength > 0 and bool(model["known"][i]):
            lab = to_lab(gen)
            delta = correction(lab, model, i)
            if fields[i] is not None:
                delta = delta + F.interpolate(fields[i].movedim(-1, 0)[None], size=(h, w), mode="bilinear",
                                              align_corners=False)[0].movedim(0, -1)
            new = add_lab(gen, lab, delta * s.strength)
            # Lifted-black shadow floor preservation (VFX hazy/Log/foggy film plates):
            # Measure scalar luminance lift strictly on the unchanged outside ring (never tinting channels,
            # never adding milky fog to true deep blacks <= 0.005 or HDR plates).
            if m is not None and not scene_linear and bool((m < 0.05).any()):
                pl_lin = srgb_to_linear(plate[..., :3])
                nw_lin = srgb_to_linear(new[..., :3])
                ring_sel = (m < 0.05)
                pl_dark = pl_lin[ring_sel]
                nw_dark = nw_lin[ring_sel]
                if pl_dark.shape[0] >= 64 and nw_dark.shape[0] >= 64:
                    pl_sub = pl_dark[:: max(1, pl_dark.shape[0] // 8192)]
                    nw_sub = nw_dark[:: max(1, nw_dark.shape[0] // 8192)]
                    pl_y05 = float(torch.quantile(0.2126 * pl_sub[:, 0] + 0.7152 * pl_sub[:, 1] + 0.0722 * pl_sub[:, 2], 0.05).item())
                    nw_y05 = float(torch.quantile(0.2126 * nw_sub[:, 0] + 0.7152 * nw_sub[:, 1] + 0.0722 * nw_sub[:, 2], 0.05).item())
                    lift_y = max(0.0, min(0.015, pl_y05 - nw_y05)) if pl_y05 > 0.005 else 0.0
                    if lift_y > 1e-4:
                        luma_nw = (0.2126 * nw_lin[..., 0] + 0.7152 * nw_lin[..., 1] + 0.0722 * nw_lin[..., 2]).clamp_min(0.0)
                        w_sh = torch.exp(-luma_nw / 0.06).unsqueeze(-1)
                        nw_lifted = nw_lin + lift_y * w_sh * float(s.strength)
                        out_rgb = linear_to_srgb(nw_lifted)
                        if new.shape[-1] > 3:
                            new = torch.cat([out_rgb, new[..., 3:]], dim=-1)
                        else:
                            new = out_rgb
        if m is not None:
            past.append(painted_past(to_lab(new) - to_lab(plate), m))
        if s.rim_colour_cleanup > 0 and m is not None:
            new = clean_rim(new, plate, m, s.rim_colour_cleanup)
        if short[i] is not None:
            use = F.interpolate(short[i][None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0].clamp(0, 1)
            alpha = alpha + (inward_feather(m, 2).to(alpha) - alpha).clamp_min(0) * (use * s.hide_old_subject).to(alpha)

        def paste(top, a):
            return linear_alpha_blend(plate, top, a, scene_linear)

        done_full = paste(new, alpha)
        sy0, sy1, sx0, sx1 = y0 - y, y1 - y, x0 - x, x1 - x
        done = done_full[sy0:sy1, sx0:sx1]
        alpha_v = alpha[sy0:sy1, sx0:sx1]
        zero = (alpha_v <= 0).to(region.device)
        final = torch.where(zero[..., None], region, done.to(region))
        changed = (final - region).abs().amax(-1)
        if s.view != VIEWS[0]:
            views.append(_view(s.view, paste(gen, plain), done_full, plate, frames[i]).cpu())
        f = frames[i]
        if f.weight is not None:
            fixed = correction(f.gen, model, i) + (0.0 if fields[i] is None else fields[i])
            rest, ws = f.diff - s.strength * fixed, f.weight.sum().clamp_min(1e-6)
            mean = [(t * f.weight[..., None]).sum((0, 1)).cpu() / float(ws) for t in (f.diff, rest)]
            drift.append((i, *mean))
            sg = max(1.5, 0.25 * s.ring_width / scales[i])
            err.append([float((local_mean(t, f.weight, sg)[0].norm(dim=-1) * f.weight).sum() / ws) for t in (f.diff, rest)])
        ledger.append({
            "frame": i, "box": [x, y, w, h], "crop_px": [int(crops[i].shape[1]), int(crops[i].shape[0])],
            "scale_to_box": [round(w / max(1, int(crops[i].shape[1])), 6), round(h / max(1, int(crops[i].shape[0])), 6)],
            "preserved_px": int(zero.sum()) + ih * iw - (y1 - y0) * (x1 - x0),
            "blended_px": int(((alpha_v > 0) & (alpha_v < 1)).sum()), "replaced_px": int((alpha_v >= 1).sum()),
            "max_change_where_preserved": float(changed[zero].max()) if bool(zero.any()) else 0.0,
            "vae_margins_restored": margins, "ring_share": round(f.share, 4),
            "colour_offset_oklab": [round(float(v), 5) for v in model["offset"][i]],
        })
        out[i, y0:y1, x0:x1, :] = final
    cuts = set(shots)
    steps = [(float((b1 - a1).norm()), float((b2 - a2).norm()))
             for (i, a1, a2), (j, b1, b2) in zip(drift, drift[1:]) if j == i + 1 and j not in cuts]
    used = [float(f.weight.sum() / f.ring.sum().clamp_min(1)) for f in frames if f.weight is not None]
    info = {"frames": n, "frames_measured": len(drift), "shots": len(shots),
            "seam_before": 100 * float(np.mean([e[0] for e in err])) if err else None,
            "seam_after": 100 * float(np.mean([e[1] for e in err])) if err else None,
            "flicker_before": 100 * float(np.mean([v[0] for v in steps])) if steps else None,
            "flicker_after": 100 * float(np.mean([v[1] for v in steps])) if steps else None,
            "ring_used": float(np.mean(used)) if used else 0.0,
            "mask_jitter_px": jitter, "mask_jitter_after_px": jitter_after, "note": note,
            "painted_past_mask": float(np.mean(past)) if past else 0.0}
    return out, ledger, info, (_stack_views(views) if views else None)


def lock_report(info: dict, s: LockSettings, has_mask: bool) -> str:
    lines = [f"Colour lock: {s.mode}, strength {s.strength:g}"]
    if not info["frames_measured"]:
        lines.append("  NOT applied: no unchanged plate pixels around the mask inside the crop. Raise crop_scale in H3 "
                     "Subject Crop, or lower ring_gap.")
    else:
        if info["frames_measured"] < info["frames"]:
            lines.append(f"  {info['frames'] - info['frames_measured']} frame(s) had too little ring: they use the "
                         "nearest frame of the same shot, or stay as they were.")
        lines.append(f"  colour error on the unchanged ring (Oklab x100): {info['seam_before']:.2f} -> {info['seam_after']:.2f}")
        if info["flicker_before"] is not None:
            lines.append(f"  colour flicker of the ring, frame to frame: {info['flicker_before']:.3f} -> {info['flicker_after']:.3f}")
        lines.append(f"  ring pixels trusted: {100 * info['ring_used']:.0f}% (the rest really changed: light, shadow, "
                     f"smoke); shots: {info['shots']}")
    if not has_mask:
        lines.append("  No mask connected: measured on the border of the crop, and the background inside the box still "
                     "comes from the model. Connect cropped_masks to keep the plate there.")
    if info["painted_past_mask"] > 0.03:
        lines.append(f"  WARNING: the model drew past the mask ({100 * info['painted_past_mask']:.0f}% of the 12 px around it "
                     "shows something new). The paste cuts that off. Grow the mask before H3 Subject Crop and render again.")
    if info["note"]:
        lines.append("  " + info["note"])
    elif s.steady_mask > 0 and has_mask:
        lines.append(f"  mask edge jumping: {info['mask_jitter_px']:.2f} -> {info['mask_jitter_after_px']:.2f} px. "
                     "'Outside the mask' now means outside the steadied mask.")
    elif info["mask_jitter_px"] > 0.25:
        lines.append(f"  WARNING: the mask edge itself jumps about {info['mask_jitter_px']:.2f} px back and forth. That "
                     "flickers whatever the colour does - raise steady_mask.")
    return "\n".join(lines)
