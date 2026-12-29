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
SOFT_DROP = (0.4, 0.6)             # detail left against the shot's clear frames: full softening / none
SAME_SHOT = 0.5                    # picture correlation between neighbouring frames
SAME_PART = 0.25                   # same, inside the new part (0.37 was the lowest in a shot with flames)
SAME_FINE = 0.12                   # same for its fine structure: cuts gave up to 0.04, the worst flame frame 0.18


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


def _softness(g, w, t: float, want: float) -> float:
    """How far to blur the new part so its fine detail falls to ``want``. 0 = it is not stronger than that."""
    lo = 0.0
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
              softness: float, device=None, linear: bool | None = None) -> tuple[list[torch.Tensor], str, list]:
    """gen / plate per frame [H, W, C] at one size, masks [H, W]. Returns new crops on gen's device, a report line and
    per frame how much plate fire covers the crop ([H, W], None = none), so later steps leave the fire alone.
    Outside the mask the crop becomes the plate, so a colour lock that learns there finds nothing left to correct."""
    device = device or gen[0].device
    linear = is_scene_linear(*plate) if linear is None else linear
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
                # the fine structure too: with a generous mask a flame behind the part changes the tones inside it
                fine = [x - _blur(x, 3.0) for x in (prev[0], g)]
                deep = both & (_blur(both.float(), 3.0) > 0.98)     # without the outline, which a cut can share
                cut = _corr(prev[0][both], g[both]) < SAME_PART
                if cut and int(deep.sum()) >= MIN_PIXELS:
                    cut = _corr(fine[0][deep], fine[1][deep]) < SAME_FINE
            else:
                cut = max(_corr(prev[0], g), _corr(prev[1], p)) < SAME_SHOT
            shot[i] = shot[i - 1] + cut
        prev = (g, p, m)
        warm.append(torch.stack([_warm(p), p.mean(-1)]).cpu())
        f = _fit(g, p, m)
        if f is not None:
            fits[i] = f
    fits = _over_time(fits, shot)
    if np.isnan(fits).all():
        return list(gen), "plate air: not applied - too little of the new part is clear of fire, or the mask is too small.", [None] * n
    # the plate's usual warmth and light at every place: skin and cloth are always there, a flame comes and goes
    usual = {s: torch.stack([warm[i] for i in range(n) if shot[i] == s]).quantile(0.2, dim=0) for s in set(shot.tolist())}

    def ready(i):
        g, p, m = view(gen[i]), view(plate[i]), masks[i].to(device).float().clamp(0, 1)
        t, veil = float(fits[i][0]), torch.as_tensor(fits[i][1:], device=device, dtype=torch.float32)
        return g, p, m, t, veil

    def alike(g, p, m, t, veil):
        """where old and new part show the same kind of tone, clear of fire"""
        off = _blur(p, 4) - (t * _blur(g, 4) + veil)
        return ((m > 0.9) & (off.abs().amax(-1) < 0.10) & (_warm(off) < 0.15)).float()

    blurs = np.zeros((n, 1))
    if softness > 0:
        fine = np.full((n, 2), np.nan)                          # detail of the plate, of the hazed new part
        for i in range(n):
            _c2c_check_interrupt()
            if not np.isnan(fits[i, 0]):
                g, p, m, t, veil = ready(i)
                w = alike(g, p, m, t, veil)
                if float(w.sum()) >= 500:
                    fine[i] = _detail(p, w), max(t * _detail(g, w), 1e-6)
        ratio = fine[:, 0] / fine[:, 1]
        for i in range(n):
            _c2c_check_interrupt()
            if np.isnan(ratio[i]):
                blurs[i] = np.nan
                continue
            # smooth old skin under new pores is not smoke: only what is softer than this shot's clear frames counts
            clear = min(1.0, float(np.nanquantile(ratio[shot == shot[i]], 0.9)))
            drop = float(ratio[i]) / clear
            if drop > SOFT_DROP[1]:                             # new texture on old: no sign of smoke
                blurs[i] = 0.0
                continue
            g, p, m, t, veil = ready(i)
            blurs[i] = _softness(g, alike(g, p, m, t, veil), t, fine[i, 0] / clear) * min(1.0, (SOFT_DROP[1] - drop) / (SOFT_DROP[1] - SOFT_DROP[0]))
        blurs = np.nan_to_num(_over_time(blurs, shot)) * float(softness)
    out, covered, fires = [], [], []
    for i in range(n):
        _c2c_check_interrupt()
        if np.isnan(fits[i, 0]):
            out.append(gen[i])
            fires.append(None)
            continue
        g, p, m, t, veil = ready(i)
        x = _blur(g, float(blurs[i, 0]))
        hazed = t * x + veil
        y = x + float(haze) * (hazed - x)
        # background showing through the rim (between curls) already has the plate's own haze: take it there
        away = (1 - (m / 0.1).clamp(0, 1)) * (1 - _step((_warm(p) - _warm(g)).abs(), 0.08, 0.20))    # not where fire is
        core = (m > 0.98).float()
        new = (g * core[..., None]).sum((0, 1)) / core.sum().clamp_min(1)
        shift = torch.zeros_like(y)
        for reach in (48, 12):                                  # far first; right at the rim the near one decides
            near = _blur(away, reach)
            bg_g, bg_p = (_blur(v * away[..., None], reach) / near[..., None].clamp_min(1e-3) for v in (g, p))
            axis = bg_g - new
            size = (axis * axis).sum(-1)
            share = ((x - new) * axis).sum(-1) / size.clamp_min(1e-6)
            share = _step(share, 0.25, 1.0) * _step(size.sqrt(), 0.10, 0.25)
            sure = _step(near, 0.02, 0.25)
            if reach == 48:                                     # deep inside only what really looks like background
                share = share * (1 - _step((x - bg_g).norm(dim=-1), 0.08, 0.20))
            shift = shift + sure[..., None] * (share[..., None] * (bg_p - (t * bg_g + veil)) - shift)
        y = y + float(haze) * shift
        fires.append(None)
        if fire > 0:
            soft_p, soft_y = _blur(p, 1.5), _blur(hazed, 4)
            base = F.interpolate(usual[int(shot[i])][None].to(device), size=m.shape, mode="bilinear",
                                 align_corners=False)[0]
            gain = torch.minimum(_warm(soft_p) - _warm(soft_y), _warm(soft_p) - base[0])
            # light of a fire off screen tints the whole part evenly; a flame covers a piece of it
            tint = float(gain[::4, ::4][m[::4, ::4] > 0.9].quantile(0.25).clamp(0, 0.2)) if (m[::4, ::4] > 0.9).any() else 0.0
            a = _step(gain - tint, *FIRE)
            light = soft_p.mean(-1)                             # a white-hot core has lost its colour: bright, next to flame
            core_gain = torch.minimum(light - soft_y.mean(-1), light - base[1])
            hot = _step(light, 0.80, 0.90) * _step(core_gain, 0.20, 0.35) * _step(_blur(a, 12), 0.05, 0.25)
            a = torch.maximum(a, hot) * float(fire)
            y = y + a[..., None] * (p - y)
            fires[-1] = a.to(gen[i].device)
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
    return out, note, fires


__all__ = ["HAZE_MODES", "match_air"]
