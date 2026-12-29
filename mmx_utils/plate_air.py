"""Make a generated part sit in the air of the plate: haze that changes over time, smoke softness, fire in front.

haze_match learns ONE haze for a shot from content both pictures share. A shot with drifting smoke and fire needs what a
compositor does by hand: haze per frame, the new part as soft as the plate at that moment, and flames of the plate passing
in front of it. Checked against a finished hand-made composite of such a shot (new hair, 34 frames).

    plate = transmission * generated + veil        per frame, smoothed over time, never across a cut

The fit starts from the DARK tones inside the mask (dark hair on dark hair, shadow on shadow), so background that the new
part now covers does not pull it. Contrast is compared as spread, not pixel by pixel: new strands need not line up.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .color_space import is_scene_linear
from mmx_utils.interrupt_check import check as _c2c_check_interrupt

HAZE_MODES = ("one value per shot", "follow the plate")
FIT_SHORT = 128                    # short side of the measuring picture
MIN_PIXELS = 60
TRANSMISSION = (0.3, 1.1)
MAX_VEIL = 0.4
WARM_FIT = 0.22                    # more red-minus-blue than the new part by this much: flame, not haze
FIRE = (0.12, 0.40)                # red-minus-blue gain where a flame starts to cover / covers fully
SMOOTH_FRAMES = 1.5
MAX_BLUR = 5.0
SAME_SHOT = 0.5                    # picture correlation between neighbouring frames
SAME_PART = 0.25                   # same, inside the new part (0.37 was the lowest in a shot with flames)


def _to_view(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * x.abs().pow(1 / 2.4)


def _to_linear(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * x.abs().pow(2.4)


def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """[H, W] or [H, W, C], kept inside the picture at the borders. Wide blurs run on a smaller copy."""
    if sigma < 0.2:
        return x
    flat = x.ndim == 2
    y = (x[..., None] if flat else x).movedim(-1, 0)[None]
    size, k = y.shape[-2:], max(1, int(sigma // 4))
    if k > 1:
        y = F.interpolate(y, size=(max(1, size[0] // k), max(1, size[1] // k)), mode="area")
    r = min(int(3 * sigma / k) + 1, min(y.shape[-2:]) - 1)
    if r > 0:
        t = torch.arange(-r, r + 1, device=y.device, dtype=y.dtype)
        g = torch.exp(-0.5 * (t * k / sigma) ** 2)
        g = g / g.sum()
        c = y.shape[1]
        y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="replicate"), g.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
        y = F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), g.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
    if k > 1:
        y = F.interpolate(y, size=size, mode="bilinear", align_corners=False)
    y = y[0].movedim(0, -1)
    return y[..., 0] if flat else y


def _warm(x: torch.Tensor) -> torch.Tensor:
    return x[..., 0] - x[..., 2]


def _step(x: torch.Tensor, a: float, b: float) -> torch.Tensor:
    u = ((x - a) / (b - a)).clamp(0, 1)
    return u * u * (3 - 2 * u)


def _small(x: torch.Tensor) -> torch.Tensor:
    h, w = x.shape[:2]
    k = max(1, round(min(h, w) / FIT_SHORT))
    y = (x if x.ndim == 3 else x[..., None]).movedim(-1, 0)[None]
    y = F.interpolate(y, size=(max(1, h // k), max(1, w // k)), mode="area")[0].movedim(0, -1)
    return y if x.ndim == 3 else y[..., 0]


def _fit(g: torch.Tensor, p: torch.Tensor, m: torch.Tensor):
    """(transmission, veil r, g, b) of one small frame, or None when too little of the new part is usable."""
    ok = (m > 0.9) & (_warm(p) - _warm(g) < WARM_FIT)
    if int(ok.sum()) < MIN_PIXELS:
        return None
    a, b = p[ok].double().cpu(), g[ok].double().cpu()
    t = 0.7
    veil = a.quantile(0.2, dim=0) - t * b.quantile(0.2, dim=0)
    for _ in range(25):
        r = (a - t * b - veil).norm(dim=1)
        s = max(1.4826 * float(r.quantile(0.35)), 0.012)
        w = (1 - (r / (3 * s)).clamp(max=1) ** 2) ** 2
        near = w > 0.3
        if int(near.sum()) < MIN_PIXELS // 2:
            return None
        ratio = float(a[near].mean(1).std() / b[near].mean(1).std().clamp_min(1e-4))
        t = 0.5 * t + 0.5 * min(max(ratio, TRANSMISSION[0]), TRANSMISSION[1])
        veil = ((w[:, None] * (a - t * b)).sum(0) / w.sum()).clamp(-MAX_VEIL, MAX_VEIL)
    return np.array([t, *veil.tolist()])


def _detail(x: torch.Tensor, w: torch.Tensor) -> float:
    y = x.mean(-1)
    d = y - _blur(y, 3.0)
    return float(((d * d * w).sum() / w.sum().clamp_min(1)).sqrt())


def _softness(g, p, w, t: float) -> float:
    """How far to blur the new part so its fine detail is as weak as the plate's. 0 = the plate is not softer."""
    if float(w.sum()) < 500:
        return 0.0
    want, lo = _detail(p, w), 0.0
    if t * _detail(g, w) <= want:
        return 0.0
    hi = MAX_BLUR
    for _ in range(7):
        _c2c_check_interrupt()
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if t * _detail(_blur(g, mid), w) > want else (lo, mid)
    return 0.5 * (lo + hi)


def _over_time(values: np.ndarray, shot: np.ndarray) -> np.ndarray:
    """Gaussian over time inside each shot; frames that could not be measured (nan) are filled from their neighbours."""
    out, idx = np.full_like(values, np.nan), np.arange(len(values))
    good = ~np.isnan(values[:, 0])
    for i in idx:
        same = good & (shot == shot[i])
        if same.any():
            near = np.abs(idx - i)
            w = same * np.exp(-0.5 * ((near - near[same].min()) / SMOOTH_FRAMES) ** 2)
            out[i] = (w[:, None] * np.where(good[:, None], values, 0)).sum(0) / w.sum()
    return out


def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.mean(-1), b.mean(-1)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-6))


def match_air(gen: list[torch.Tensor], plate: list[torch.Tensor], masks: list[torch.Tensor], haze: float, fire: float,
              softness: float, device=None) -> tuple[list[torch.Tensor], str]:
    """gen / plate per frame [H, W, C] at one size, masks [H, W]. Returns new crops on gen's device and a report line.
    Outside the mask the crop becomes the plate, so a colour lock that learns there finds nothing left to correct."""
    device = device or gen[0].device
    linear = is_scene_linear(*plate)
    n = len(gen)

    def view(x):
        x = x[..., :3].to(device).float()
        return _to_view(x) if linear else x

    fits, warm, shot = np.full((n, 4), np.nan), [], np.zeros(n, dtype=int)
    prev = None
    for i in range(n):
        _c2c_check_interrupt()
        g, p, m = _small(view(gen[i])), _small(view(plate[i])), _small(masks[i].to(device).float())
        if prev is not None:
            # a flare changes the whole picture; the new part itself stays recognisable through it
            both = (m > 0.9) & (prev[2] > 0.9)
            if int(both.sum()) >= MIN_PIXELS:
                cut = _corr(prev[0][both], g[both]) < SAME_PART
            else:
                cut = max(_corr(prev[0], g), _corr(prev[1], p)) < SAME_SHOT
            shot[i] = shot[i - 1] + cut
        prev = (g, p, m)
        warm.append(_warm(p).cpu())
        f = _fit(g, p, m)
        if f is not None:
            fits[i] = f
    fits = _over_time(fits, shot)
    if np.isnan(fits).all():
        return list(gen), "plate air: not applied - too little of the new part is clear of fire, or the mask is too small."
    # the plate's usual warmth at every place: skin and cloth are always there, a flame comes and goes
    usual = {s: torch.stack([warm[i] for i in range(n) if shot[i] == s]).quantile(0.2, dim=0) for s in set(shot.tolist())}

    def ready(i):
        g, p, m = view(gen[i]), view(plate[i]), masks[i].to(device).float().clamp(0, 1)
        t, veil = float(fits[i][0]), torch.as_tensor(fits[i][1:], device=device, dtype=torch.float32)
        return g, p, m, t, veil

    blurs = np.zeros((n, 1))
    if softness > 0:
        for i in range(n):
            _c2c_check_interrupt()
            if np.isnan(fits[i, 0]):
                continue
            g, p, m, t, veil = ready(i)
            off = _blur(p, 4) - (t * _blur(g, 4) + veil)
            w = ((m > 0.9) & (off.abs().amax(-1) < 0.10) & (_warm(off) < 0.15)).float()
            blurs[i] = _softness(g, p, w, t)
        blurs = _over_time(blurs, shot) * float(softness)
    out, covered = [], []
    for i in range(n):
        _c2c_check_interrupt()
        if np.isnan(fits[i, 0]):
            out.append(gen[i])
            continue
        g, p, m, t, veil = ready(i)
        x = _blur(g, float(blurs[i, 0]))
        hazed = t * x + veil
        y = x + float(haze) * (hazed - x)
        # background showing through the rim (between curls) already has the plate's own haze: take it there
        away = (1 - (m / 0.1).clamp(0, 1))
        near = _blur(away, 12)
        bg_g, bg_p = (_blur(v * away[..., None], 12) / near[..., None].clamp_min(1e-3) for v in (g, p))
        core = (m > 0.98).float()
        new = (g * core[..., None]).sum((0, 1)) / core.sum().clamp_min(1)
        axis = bg_g - new
        size = (axis * axis).sum(-1)
        share = ((x - new) * axis).sum(-1) / size.clamp_min(1e-6)
        share = _step(share, 0.25, 1.0) * _step(near, 0.02, 0.25) * _step(size.sqrt(), 0.10, 0.25)
        y = y + float(haze) * share[..., None] * (bg_p - (t * bg_g + veil))
        if fire > 0:
            pw = _warm(_blur(p, 1.5))
            base = F.interpolate(usual[int(shot[i])][None, None].to(device), size=pw.shape, mode="bilinear",
                                 align_corners=False)[0, 0]
            a = _step(torch.minimum(pw - _warm(_blur(hazed, 4)), pw - base), *FIRE) * float(fire)
            y = y + a[..., None] * (p - y)
            covered.append(float((a * m).sum() / m.sum().clamp_min(1)))
        cover, s = (m / 0.1).clamp(0, 1), float(blurs[i, 0])
        if s > 0.3:                                             # a soft part needs an equally soft edge, kept inside
            cover = torch.minimum(cover, _step(_blur(m, s), 0.5, 0.97))
        y = p + cover[..., None] * (y - p)
        y = _to_linear(y) if linear else y
        y = y.to(gen[i].device)
        out.append(y if gen[i].shape[-1] == 3 else torch.cat([y, gen[i][..., 3:].float()], dim=-1))
    ok = ~np.isnan(fits[:, 0])
    span = lambda v, k=1.0, f="%.2f": (f + " to " + f) % (v.min() * k, v.max() * k)  # noqa: E731
    note = "plate air: contrast x%s, haze %s of 255 over %d frame(s), %d shot(s)" % (
        span(fits[ok, 0]), span(fits[ok, 1:].mean(1), 255, "%.0f"), n, shot[-1] + 1)
    if softness > 0:
        note += "; softened by %s px" % span(blurs[ok, 0], 1, "%.1f")
    if fire > 0:
        note += "; plate fire in front covers up to %d %% of the new part" % round(100 * max(covered))
        if max(covered) < 0.01:
            note += " (none found - a flame that never moves away cannot be told from skin or cloth)"
    return out, note


__all__ = ["HAZE_MODES", "match_air"]
