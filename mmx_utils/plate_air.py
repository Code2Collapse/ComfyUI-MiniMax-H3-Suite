"""Make a generated part sit in the air of the plate: haze that changes over time, smoke softness, fire in front.

haze_match learns ONE haze for a shot from content both pictures share. A shot with drifting smoke and fire needs what a
compositor does by hand: haze per frame, the new part as soft as the plate at that moment, and flames of the plate passing
in front of it. Checked against a finished hand-made composite of such a shot (new hair, 34 frames).

    plate = transmission * generated + veil        per frame, smoothed over time, never across a cut

The fit starts from the DARK tones inside the mask (dark hair on dark hair, shadow on shadow), so background that the new
part now covers does not pull it. Contrast is compared as spread, not pixel by pixel: new strands need not line up.

A scene-linear plate is judged in a view (power 1/2.4, exact both ways, nothing clamped), but its haze is fitted and
applied to the light itself, where the formula holds for a highlight of 20 as well as for a shadow.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .color_space import is_scene_linear
from mmx_utils.interrupt_check import check as _c2c_check_interrupt

HAZE_MODES = ("one value per shot", "follow the plate", "stronger towards the middle",
              "towards the middle, steady fit")
FIT_SHORT = 128                    # short side of the measuring picture
MIN_PIXELS = 60
TRANSMISSION = (0.3, 1.1)
MAX_VEIL = 0.4
TRANSMISSION_LINEAR = (0.1, 1.1)
WARM_FIT = 0.22                    # more red-minus-blue than the new part by this much: flame, not haze
FIRE = (0.12, 0.40)                # red-minus-blue gain where a flame starts to cover / covers fully
SAME_PATTERN = (0.3, 0.6)          # scene-linear: likeness of the old part to itself: a flame hides it / only lit brighter
NEW_SUBJECT = (0.02, 0.04, 0.08)   # a new subject: points this far off the line, and "haze" that takes this much light away / is this much bluer than red
NEW_COLOUR = 0.14                  # ... and its colour changes from dark to light in another way by this much
NEW_DARKER = 0.07                  # "haze" that takes this much light away is a new subject whatever its colour
GREY = 0.18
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


def _as_shown(x: torch.Tensor) -> torch.Tensor:
    """The view of scene-linear light with values above 1 brought down to 1, colour kept: how a flame or a lit face would
    look on screen. Only for telling fire from light, where the limits are screen values; never for the picture."""
    return x / x.amax(-1, keepdim=True).clamp_min(1.0)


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


def _shading(x: torch.Tensor) -> torch.Tensor:
    """[3]: how much each channel rises when the part gets lighter, 1 = with the mean. Brown hair gains more red than blue,
    grey hair gains all alike. Haze of any colour and thickness leaves this as it is: it scales all channels by the same
    factor and adds a constant."""
    x = x.double()
    y = x.mean(1)
    ends = y.quantile(torch.tensor([0.02, 0.98], dtype=y.dtype, device=y.device))
    x = x[(y >= ends[0]) & (y <= ends[1])]
    x = x - x.mean(0)
    y = x.mean(1)
    return (x * y[:, None]).sum(0) / (y * y).sum().clamp_min(1e-9)


def _new_subject(g: torch.Tensor, p: torch.Tensor, m: torch.Tensor, linear: bool) -> bool | None:
    """Is the new part another subject (a brown muzzle over a grey beard), so that no haze explains the difference? Small
    pictures in the view; None = cannot be told.

    Distance from the line alone does not tell it: strands of the same hair that do not line up lie as far off it (0.03 to
    0.07) as a muzzle does (0.04 to 0.06). But haze only adds light, mostly white or warm from a fire. A line that takes
    light away, or adds clearly more blue than red, is a suspect: smoke at night is blue too, and a crop can come out a bit
    too bright. So the part must also be shaded in another colour than the old one (see _shading)."""
    if linear:                                                      # an EXR has any exposure: judge a bright one as on a grey card
        level = float(_to_linear(p).mean(-1).median())
        k = min(1.0, GREY / level) ** (1 / 2.4) if level > 0 else 1.0
        g, p = g * k, p * k
    fit = _fit(g, p, m)
    if fit is None:
        return None
    t, veil = float(fit[0]), torch.as_tensor(fit[1:], dtype=g.dtype, device=g.device)
    ok = (m > 0.9) & (_warm(p) - _warm(g) < WARM_FIT)
    scatter = 1.4826 * float((p - t * g - veil)[ok].norm(dim=1).median())
    light = veil + max(t - 1.0, 0.0) * g[ok].mean(0)                # a contrast above 1 only makes up for a lower veil
    off, dark, blue = NEW_SUBJECT
    if scatter <= off:
        return False
    if float(light.min()) < -NEW_DARKER or t <= TRANSMISSION[0]:
        return True
    if float(light.min()) >= -dark and float(light[2] - light[0]) <= blue:
        return False
    other = (_shading(g[ok]) - _shading(p[ok])).norm()
    if linear:                                                      # haze added to the light shows there, not in the view
        other = torch.minimum(other, (_shading(_to_linear(g[ok])) - _shading(_to_linear(p[ok]))).norm())
    return float(other) > NEW_COLOUR


def _fit_linear(g: torch.Tensor, p: torch.Tensor, m: torch.Tensor):
    """_fit for scene-linear light: g and p come in the view, the answer is for the light. Errors count as large as they
    look (a step of 0.1 is nothing on a flame of 20 and a lot in a shadow)."""
    fine = (m > 0.9) & torch.isfinite(g + p).all(-1)
    if int(fine.sum()) < MIN_PIXELS:
        return None
    level = max(1.0, float(g[fine].amax(-1).median()))              # a brighter exposure widens every difference
    ok = fine & (_warm(p) - _warm(g) < WARM_FIT * level)
    if int(ok.sum()) < MIN_PIXELS:
        return None
    seen = p[ok].double().cpu()
    a, b = _to_linear(seen), _to_linear(g[ok].double().cpu())
    top = a.quantile(0.5, dim=0).abs()                              # haze is never more light than the plate itself has
    step = 2.4 * (seen.abs().mean(1) + 0.1).pow(1.4)                 # light per view step at each point
    t = 0.7
    veil = a.quantile(0.2, dim=0) - t * b.quantile(0.2, dim=0)

    def spread(x, w):
        x = x.mean(1)
        c = (w * x).sum() / w.sum()
        return float(((w * (x - c) ** 2).sum() / w.sum()).sqrt())

    for _ in range(40):
        r = ((a - t * b - veil) / step[:, None]).norm(dim=1)
        s = max(1.4826 * float(r.quantile(0.35)), 0.012)
        w = (1 - (r / (3 * s)).clamp(max=1) ** 2) ** 2
        if int((w > 0.3).sum()) < MIN_PIXELS // 2:
            return None
        near = (w > 0.3) / step ** 2
        ratio = spread(a, near) / max(spread(b, near), 1e-9)
        t = 0.5 * t + 0.5 * min(max(ratio, TRANSMISSION_LINEAR[0]), TRANSMISSION_LINEAR[1])
        w = w / step ** 2
        veil = (w[:, None] * (a - t * b)).sum(0) / w.sum()
        veil = torch.minimum(torch.maximum(veil, -top), top)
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


def _light_change(p: torch.Tensor, usual: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """[3]: how much brighter than usual the whole old part is lit in this frame, 1 = as always. Light only scales the
    part's own pattern. A flame hides it, or leaves a piece of the part as it was."""
    inside = m > 0.9
    if int(inside.sum()) < MIN_PIXELS:
        return torch.ones(3, device=p.device)
    same = _corr(*((x - _blur(x, 8.0))[inside] for x in (p, usual)))
    k = (p[inside][::4] / usual[inside][::4].clamp_min(0.05)).double().cpu().quantile(0.25, dim=0).clamp_min(1.0).to(p)
    return 1 + (k - 1) * min(max((same - SAME_PATTERN[0]) / (SAME_PATTERN[1] - SAME_PATTERN[0]), 0.0), 1.0)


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

    seen = _as_shown if linear else (lambda x: x)
    # flames are looked for in the view with nothing scaled down: above 1 even a pale yellow one stands out. Where the
    # part never leaves 0..1 the light itself tells them better.
    flame_view = _to_linear if linear and fire > 0 and not is_scene_linear(*plate) else (lambda x: x)

    def through(x, t, veil):
        """the new part (in the view) seen through the air"""
        return _to_view(t * _to_linear(x) + veil) if linear else t * x + veil

    fits, warm, shot = np.full((n, 4), np.nan), [], np.zeros(n, dtype=int)
    prev, other = None, [None] * n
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
        q = flame_view(p)
        warm.append(torch.stack([_warm(q), q.mean(-1), *(q.unbind(-1) if linear else ())]).cpu())
        f = (_fit_linear if linear else _fit)(g, p, m)
        if f is not None:
            fits[i] = f
            if haze > 0:
                other[i] = _new_subject(g, p, m, linear)
    fits = _over_time(fits, shot)
    if np.isnan(fits).all():
        return list(gen), "plate air: not applied - too little of the new part is clear of fire, or the mask is too small.", [None] * n
    refused = set()                                         # shots whose new part is another subject: no haze there
    for s in set(shot.tolist()):
        votes = [v for v, k in zip(other, shot) if k == s and v is not None]
        if votes and sum(votes) > 0.5 * len(votes):
            refused.add(s)
    hazes = [0.0 if s in refused else float(haze) for s in shot.tolist()]
    # the plate's usual warmth and light at every place: skin and cloth are always there, a flame comes and goes
    usual = {s: torch.stack([warm[i] for i in range(n) if shot[i] == s]).quantile(0.2, dim=0) for s in set(shot.tolist())}

    def ready(i):
        g, p, m = view(gen[i]), view(plate[i]), masks[i].to(device).float().clamp(0, 1)
        t, veil = float(fits[i][0]), torch.as_tensor(fits[i][1:], device=device, dtype=torch.float32)
        return g, p, m, t, veil

    def alike(g, p, m, t, veil):
        """where old and new part show the same kind of tone, clear of fire"""
        off = _blur(p, 4) - through(_blur(g, 4), t, veil)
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
                    fine[i] = _detail(p, w), max(_detail(through(g, t, veil), w) if linear else t * _detail(g, w), 1e-6)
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
            w = alike(g, p, m, t, veil)
            if linear:                                          # its detail behind the haze, measured as it looks
                g, t = through(g, t, veil), 1.0
            blurs[i] = _softness(g, w, t, fine[i, 0] / clear) * min(1.0, (SOFT_DROP[1] - drop) / (SOFT_DROP[1] - SOFT_DROP[0]))
        blurs = np.nan_to_num(_over_time(blurs, shot)) * float(softness)
    out, covered, fires = [], [], []
    for i in range(n):
        _c2c_check_interrupt()
        if np.isnan(fits[i, 0]) or (shot[i] in refused and fire <= 0 and softness <= 0):
            out.append(gen[i])
            fires.append(None)
            continue
        g, p, m, t, veil = ready(i)
        x = _blur(g, float(blurs[i, 0]))
        hazed = through(x, t, veil)
        y = x + hazes[i] * (hazed - x)
        # background showing through the rim (between curls) already has the plate's own haze: take it there
        away = (1 - (m / 0.1).clamp(0, 1)) * (1 - _step((_warm(seen(p)) - _warm(seen(g))).abs(), 0.08, 0.20))    # not where fire is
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
            shift = shift + sure[..., None] * (share[..., None] * (bg_p - through(bg_g, t, veil)) - shift)
        y = y + hazes[i] * shift
        fires.append(None)
        if fire > 0:
            soft_p, soft_y = _blur(flame_view(p), 1.5), _blur(flame_view(hazed), 4)
            base = F.interpolate(usual[int(shot[i])][None].to(device), size=m.shape, mode="bilinear",
                                 align_corners=False)[0]
            if linear:                                          # light has no upper end: allow for a part lit brighter
                common = base[2:].movedim(0, -1)
                more = common * (_light_change(soft_p, common, m) - 1)
                base = torch.stack([base[0] + _warm(more), base[1] + more.mean(-1)])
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
    why = ("haze not applied%s - the new part looks like another subject than the old one: haze alone does not explain "
           "the colour difference. Use another haze_mode, or haze_match 0.")
    ok = ~np.isnan(fits[:, 0])
    ok_haze = ok & np.array([s not in refused for s in shot.tolist()])
    span = lambda v, k=1.0, f="%.2f": (f + " to " + f) % (v.min() * k, v.max() * k)  # noqa: E731
    if ok_haze.any():
        veils = fits[ok_haze, 1:].mean(1)
        haze_said = "%s in light" % span(veils, 1, "%.4f") if linear else "%s of 255" % span(veils, 255, "%.0f")
        note = "plate air: contrast x%s, haze %s over %d frame(s), %d shot(s)" % (
            span(fits[ok_haze, 0]), haze_said, int(sum(s not in refused for s in shot.tolist())), shot[-1] + 1)
        if refused:
            note += "; " + why % (" in shot(s) " + ", ".join(str(s + 1) for s in sorted(refused)))
    else:
        note = "plate air: " + why % ""
    if softness > 0:
        note += "; softened by %s px" % span(blurs[ok, 0], 1, "%.1f")
    if fire > 0:
        note += "; plate fire in front covers up to %d %% of the new part" % round(100 * max(covered))
        if max(covered) < 0.01:
            note += " (none found - a flame that never moves away cannot be told from skin or cloth)"
    return out, note, fires


__all__ = ["HAZE_MODES", "match_air"]
