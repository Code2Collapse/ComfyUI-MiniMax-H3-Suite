"""Put the plate's haze back into a generated crop, before it is pasted.

H3 paints the new part without the haze of the plate. Measured on a hazy close-up where H3 reproduced the plate's own
content, so the right answer is known for every pixel: outside the mask and through the VAE alone the colour is exact;
inside the mask  plate = 0.8 * generated + haze  holds for dark and bright pixels alike, in every place, to about
1/255. That is plain haze: one transmission for all channels plus a constant veil colour.

seam_lock learns OUTSIDE the mask, where there is nothing to correct, so it cannot see this. Here the haze is learned
just INSIDE the mask edge, from the points that still show the same content in both pictures (changed ones are rejected),
and is one constant per shot, so it can not flicker. It is applied inside the mask.

On a scene-linear plate the same formula is fitted and applied to the light itself, where it is exact: nothing is clamped,
highlights keep their light. Only the weighing differs, see _solve_linear.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from .color_space import is_scene_linear
from mmx_utils.interrupt_check import check as _c2c_check_interrupt

FIT_SHORT = 128                    # short side of the measuring picture: broad tone, no hair or grain
RING = (0.10, 0.50)                # depth inside the mask, as a share of the mask's radius
TRANSMISSION = (0.6, 1.1)
MAX_VEIL = 0.12
MIN_PIXELS = 60
SUBJECT_SCATTER = (0.02, 0.05)     # points this far off the line are a new subject, not haze: with contrast at its limit / always
SCALE_FLOOR = 0.004                # robust scale never below the noise of the VAE
CUT = 0.03                         # a jump of the plate's own mean this large starts a new shot
TRANSMISSION_LINEAR = (0.3, 1.1)   # thick smoke takes more of the light than of the encoded picture
MIN_AGREE = 0.2                    # scene-linear: fewer points on one line than this is no haze but another picture
MIN_SPREAD = 0.01                  # scene-linear: flat content cannot tell contrast from haze (in view steps)
GREY = 0.18
MAX_SCATTER = 0.02                 # scene-linear: points this far off the line, as seen (5 of 255), are another subject
MIN_VEIL = -0.02                   # scene-linear, grey card scale: a small colour error of the crop, no more


def _measure(gen: torch.Tensor, plate: torch.Tensor, mask: torch.Tensor):
    """Matching points just inside the mask edge: (generated [n, 3], plate [n, 3]), or None when there are too few."""
    h, w = gen.shape[:2]
    k = max(1, round(min(h, w) / FIT_SHORT))
    size = (max(1, h // k), max(1, w // k))
    down = lambda x: F.interpolate(x.movedim(-1, 0)[None].float(), size=size, mode="area")[0].movedim(0, -1)  # noqa: E731
    m = down(mask[..., None])[..., 0].cpu().numpy() > 0.98
    if int(m.sum()) < MIN_PIXELS:
        return None
    # the picture border is not a mask edge: pad with "inside" so depth is measured from the real edge only
    depth = ndimage.distance_transform_edt(np.pad(m, 1, mode="edge"))[1:-1, 1:-1]
    radius = float(np.sqrt(m.sum() / np.pi))
    ring = torch.from_numpy(m & (depth > max(1.0, RING[0] * radius)) & (depth < RING[1] * radius)).to(gen.device)
    if int(ring.sum()) < MIN_PIXELS:
        return None
    return down(gen[..., :3])[ring].double().cpu(), down(plate[..., :3])[ring].double().cpu()


def _solve(g: torch.Tensor, p: torch.Tensor):
    """plate = transmission * generated + veil [3], over all points of one shot. Points where the content really changed
    (new lips, teeth) do not follow the common line and are rejected (Tukey weights)."""
    w = torch.ones(g.shape[0], dtype=g.dtype)
    t, veil = 1.0, (p - g).median(0).values
    for step in range(30):
        r = (p - t * g - veil).norm(dim=1)
        scale = max(1.4826 * float(r.median()), SCALE_FLOOR)
        w = (1 - (r / (3.0 * scale)).clamp(max=1) ** 2) ** 2
        s = w.sum().clamp_min(1e-9)
        mg, mp = (w[:, None] * g).sum(0) / s, (w[:, None] * p).sum(0) / s
        new = float((w[:, None] * (g - mg) * (p - mp)).sum() / (w[:, None] * (g - mg) ** 2).sum().clamp_min(1e-9))
        new = min(max(new, TRANSMISSION[0]), TRANSMISSION[1])
        done = abs(new - t) < 1e-5 and step > 3
        t, veil = new, (mp - new * mg).clamp(-MAX_VEIL, MAX_VEIL)
        if done:
            break
    # Real haze leaves the points within 0.003 of the line, an H3 beard in haze 0.035; a brown muzzle in place of a dark
    # beard 0.08 with the contrast at its lower limit. That fit painted the muzzle grey-blue.
    if scale > SUBJECT_SCATTER[1] or (scale > SUBJECT_SCATTER[0] and t <= TRANSMISSION[0]):
        return None
    return t, veil, float((w > 0.05).double().mean())


def _view(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * x.abs().pow(1 / 2.4)


def _solve_linear(g: torch.Tensor, p: torch.Tensor):
    """The same line for scene-linear light; None when it cannot be told. An EXR has any exposure and highlights far
    above 1, so the light is first scaled to a grey card, and an error counts as large as it would look: a step of 0.1 is
    nothing on a flame of 20 and a lot in a shadow."""
    level = float(p.abs().mean(1).median())
    if not level > 0:
        return None
    k = GREY / level
    g, p = g * k, p * k
    step = 2.4 * (p.abs().mean(1) + 0.02).pow(1 - 1 / 2.4)               # light per view step at each point
    t, veil = 1.0, (p - g).median(0).values
    for i in range(60):
        r = (p - t * g - veil).norm(dim=1) / step
        scale = max(1.4826 * float(r.median()), SCALE_FLOOR)
        agree = (1 - (r / (3.0 * scale)).clamp(max=1) ** 2) ** 2
        w = agree / step ** 2
        s = w.sum().clamp_min(1e-9)
        mg, mp = (w[:, None] * g).sum(0) / s, (w[:, None] * p).sum(0) / s
        spread = float((w[:, None] * (g - mg) ** 2).sum())
        if spread / float(agree.sum().clamp_min(1e-9)) < MIN_SPREAD ** 2:
            return None
        new = float((w[:, None] * (g - mg) * (p - mp)).sum()) / spread
        new = min(max(new, TRANSMISSION_LINEAR[0]), TRANSMISSION_LINEAR[1])
        done = abs(new - t) < 1e-5 and i > 3
        t, veil = new, mp - new * mg
        if done:
            break
    share = float((agree > 0.05).double().mean())
    # A new subject of another tone also gives a line, with every point "near" it because the scale grows along. Tell it by
    # points far off the line and a contrast that ran into its limit. Smoke only adds light, never more than the plate has.
    lo, hi = TRANSMISSION_LINEAR
    if (share < MIN_AGREE or scale > MAX_SCATTER or not lo < t < hi or float(veil.min()) < MIN_VEIL
            or float(veil.max()) > GREY * 1.5):
        return None
    return t, veil / k, share


def _shots(points: list, linear: bool = False) -> list[tuple]:
    """(first frame, end, transmission, veil, share of points used) per shot."""
    n, out, a = len(points), [], 0
    tone, solve = (_view, _solve_linear) if linear else ((lambda x: x), _solve)
    known = [i for i in range(n) if points[i] is not None]
    cuts = [j for i, j in zip(known, known[1:])
            if float((tone(points[j][1].mean(0)) - tone(points[i][1].mean(0))).abs().max()) > CUT]
    for b in cuts + [n]:
        _c2c_check_interrupt()
        have = [points[i] for i in known if a <= i < b]
        got = solve(torch.cat([x[0] for x in have]), torch.cat([x[1] for x in have])) if have else None
        if got is not None:
            out.append((a, b, *got))
        a = b
    return out


def match_haze(gen: list[torch.Tensor], plate: list[torch.Tensor], masks: list[torch.Tensor], strength: float,
               device=None, linear: bool | None = None) -> tuple[list[torch.Tensor], str]:
    """gen / plate: per frame [H, W, C] at the same size, masks per frame [H, W]. Returns new crops, on gen's device, and
    a report line. Only one frame at a time is on ``device``. ``linear``: scene-linear light; None = look at the plate."""
    device = device or gen[0].device
    linear = is_scene_linear(*plate) if linear is None else linear
    points = []
    for i in range(len(gen)):
        _c2c_check_interrupt()
        points.append(_measure(gen[i].to(device), plate[i].to(device), masks[i].to(device)))
    shots = _shots(points, linear)
    if not shots and any(x is not None for x in points):
        return list(gen), ("haze match: not applied - the new part and the plate do not show enough of the same content "
                           "inside the mask edge to tell haze from a real change.")
    if not shots:
        return list(gen), "haze match: not applied - the mask is too small to measure."
    out, notes = list(gen), []
    for a, b, t, veil, share in shots:
        s = float(strength)
        for i in range(a, b):
            _c2c_check_interrupt()
            x = gen[i][..., :3].to(device).float()
            # outside the mask the crop is already right: leave it, or seam_lock would learn the haze as an error
            inside = (masks[i].to(device).float() / 0.1).clamp(0, 1)[..., None] * s
            new = (x + inside * (x * (t - 1) + veil.to(x))).to(gen[i].device)
            out[i] = new if gen[i].shape[-1] == 3 else torch.cat([new, gen[i][..., 3:].float()], dim=-1)
        if linear:
            notes.append("frames %d-%d: scene-linear, light x%.2f, haze R %+.4f G %+.4f B %+.4f (%d %% of the edge points "
                         "agree)" % (a, b - 1, t, *veil.tolist(), round(share * 100)))
            continue
        notes.append("frames %d-%d: contrast x%.2f, haze R %+.1f G %+.1f B %+.1f of 255 (%d %% of the "
                     "edge points agree)" % (a, b - 1, t, *(veil * 255).tolist(), round(share * 100)))
    return out, "haze match (strength %.2f): %s" % (strength, "; ".join(notes))


DEPTH_BINS = 8                     # steps of the curve "how much haze at which depth inside the mask"
SAME_CHROMA = 0.05                 # old and new part of one kind (hair on hair, skin on skin): colour apart by less
SAME_TONE = 0.15
SAME_LINEAR = 2.5                  # the same limits for scene-linear light, where haze shifts a dark colour further
DEPTH_VEIL = (-0.01, 0.20)
STEADY_CONTRAST = {False: 0.70, True: 0.45}      # "steady fit": display code / scene-linear light
STEADY_SCATTER = 0.014             # "steady fit": a point further than 3 of these from the line is new content, always
MAX_SCATTER_DEPTH = 0.035          # points this far off the model are a new subject, not haze
MIN_SAME_PATTERN = 0.9             # light and dark must lie at the same places in both pictures (correlation), or the
#                                    fitted contrast is too low by that factor: redrawn hair alone looked like x0.43


def _depth(m: torch.Tensor) -> torch.Tensor:
    """Distance to the mask edge in pixels of m; the picture border is not a mask edge."""
    inside = np.pad(m.cpu().numpy() > 0.5, 1, mode="edge")
    if inside.all():
        return torch.full(m.shape, float(max(m.shape)))
    return torch.from_numpy(ndimage.distance_transform_edt(inside)[1:-1, 1:-1]).float()


def _depth_points(gen, plate, mask, linear: bool):
    """(generated [n, 3], plate [n, 3], depth [n]) where both pictures show the same kind of content, or None."""
    h, w = gen.shape[:2]
    k = max(1, round(min(h, w) / FIT_SHORT))
    size = (max(1, h // k), max(1, w // k))
    down = lambda x: F.interpolate(x.movedim(-1, 0)[None].float(), size=size, mode="area")[0].movedim(0, -1).cpu()  # noqa: E731
    m = down(mask[..., None])[..., 0]
    g, p = down(gen[..., :3]), down(plate[..., :3])
    d = _depth(m)
    a, b = g, p
    if linear:                                                   # an EXR has any exposure: compare as on a grey card
        level = float(p[m > 0.98].abs().mean(1).median()) if bool((m > 0.98).any()) else 0.0
        a, b = (_view(x * (GREY / level if level > 0 else 1.0)) for x in (g, p))
    la, lb = a.mean(-1, keepdim=True), b.mean(-1, keepdim=True)
    wide = SAME_LINEAR if linear else 1.0
    same = ((a - la) - (b - lb)).abs().amax(-1) < SAME_CHROMA * wide
    ok = (m > 0.98) & same & ((la - lb).abs()[..., 0] < SAME_TONE * wide)
    if int(ok.sum()) < MIN_PIXELS:
        return None
    return g[ok].double(), p[ok].double(), d[ok].double() * k


def _same_pattern(g, p, where) -> float:
    """Correlation of brightness between the two pictures in the deeper half of the mask, each depth step for itself."""
    a, b = g.mean(1), p.mean(1)
    num = va = vb = 0.0
    for i in range(DEPTH_BINS // 2, DEPTH_BINS):
        at = where == i
        if bool(at.any()):
            x, y = a[at] - a[at].mean(), b[at] - b[at].mean()
            num, va, vb = num + float((x * y).sum()), va + float((x * x).sum()), vb + float((y * y).sum())
    return num / max((va * vb) ** 0.5, 1e-18)


def _solve_depth(g, p, d, linear: bool = False, steady: bool = False):
    """plate = generated + s(depth) * ((t - 1) * generated + veil), s rising from the mask edge to 1 deep inside.
    Returns (t, veil [3], depths [k], s [k], share of points used) or None when this is not haze.

    Where old and new part share one dark tone only (a beard), the points do not tell contrast from haze, and the plain fit
    follows the few new things among them: on five takes of one shot it gave a contrast of 0.70 to 0.77 on some and ran to
    0.2 and was refused on others. ``steady`` keeps the contrast above STEADY_CONTRAST, where the haze then is well known,
    and narrows down on the points that follow the line."""
    step = torch.ones(len(g), dtype=g.dtype)
    k = 1.0
    if linear:
        level = float(p.abs().mean(1).median())
        if not level > 0:
            return None
        k = GREY / level
        g, p = g * k, p * k
        step = 2.4 * (p.abs().mean(1) + 0.02).pow(1 - 1 / 2.4)
    edges = torch.quantile(d[:: max(1, len(d) // 200000)], torch.linspace(0, 1, DEPTH_BINS + 1, dtype=d.dtype))
    where = torch.bucketize(d, edges[1:-1])
    centre = torch.stack([d[where == i].mean() if bool((where == i).any()) else edges[i] for i in range(DEPTH_BINS)])
    s = torch.linspace(0.3, 1.0, DEPTH_BINS, dtype=g.dtype)
    lo, hi = TRANSMISSION_LINEAR
    if steady:
        lo = STEADY_CONTRAST[linear]
    t, veil, w = 1.0, torch.zeros(3, dtype=g.dtype), torch.ones(len(g), dtype=g.dtype)
    diff = p - g
    for turn in range(60 if steady else 40):
        q = s[where]
        r = (diff - q[:, None] * ((t - 1) * g + veil)).norm(dim=1) / step
        scale = max(1.4826 * float(r.median()), SCALE_FLOOR)
        if steady:                                                   # wide at first, so the start does not decide
            tight = max(STEADY_SCATTER, MAX_SCATTER_DEPTH * (STEADY_SCATTER / MAX_SCATTER_DEPTH) ** (turn / 25))
            if float((r < 2 * tight).double().mean()) > MIN_AGREE:   # never narrow down to nothing
                scale = min(scale, tight)
        w = (1 - (r / (3.0 * scale)).clamp(max=1) ** 2) ** 2
        u = w / step ** 2
        # least squares for (t - 1) and the three veil values together
        c = u * q * q
        a = torch.zeros(4, 4, dtype=g.dtype)
        a[0, 0] = (c[:, None] * g * g).sum()
        a[0, 1:] = a[1:, 0] = (c[:, None] * g).sum(0)
        a[1:, 1:] = torch.eye(3, dtype=g.dtype) * c.sum()
        y = torch.cat([((u * q)[:, None] * g * diff).sum()[None], ((u * q)[:, None] * diff).sum(0)])
        x = torch.linalg.solve(a + 1e-9 * a.diagonal().mean() * torch.eye(4, dtype=g.dtype), y)
        new_t = min(max(1 + float(x[0]), lo), hi)
        veil = (y[1:] - (new_t - 1) * a[0, 1:]) / c.sum().clamp_min(1e-12)
        lift = (new_t - 1) * g + veil
        mid = (c[:, None] * g).sum(0) / c.sum().clamp_min(1e-12)
        top = torch.zeros(DEPTH_BINS, dtype=g.dtype).index_add_(0, where, u * (lift * diff).sum(1))
        low = torch.zeros(DEPTH_BINS, dtype=g.dtype).index_add_(0, where, u * (lift * lift).sum(1))
        s = torch.cummax((top / low.clamp_min(1e-12)).clamp(min=0), 0).values
        peak = float(s[-1])
        if peak <= 0:
            return None
        s, moved = s / peak, abs(new_t - t)
        t, veil = 1 + (new_t - 1) * peak, veil * peak
        if steady:
            if t < lo:                                               # same haze for a mid tone, at the lowest contrast allowed
                veil, t = veil + (t - lo) * mid, lo
        if moved < 1e-5 and (not steady or turn > 26):
            break
    share = float((w > 0.05).double().mean())
    if not steady and _same_pattern(g, p, where) < MIN_SAME_PATTERN:             # steady limits the contrast itself
        return None
    if (scale > (MAX_SCATTER if linear else MAX_SCATTER_DEPTH) or not (lo <= t if steady else lo < t) or not t < hi
            or share < MIN_AGREE or float(veil.min()) < DEPTH_VEIL[0] or float(veil.max()) > DEPTH_VEIL[1]):
        return None
    return t, veil / k, centre, s, share


def match_haze_depth(gen: list[torch.Tensor], plate: list[torch.Tensor], masks: list[torch.Tensor], strength: float,
                     device=None, linear: bool | None = None, steady: bool = False) -> tuple[list[torch.Tensor], str]:
    """match_haze for a part H3 painted clear in its middle: near the mask edge H3 still copies the haze it sees, deep
    inside it has forgotten it. Measured on a hazy beard: a sixth of the haze missing at the edge, all of it 130 px in.
    ``masks``: where H3 painted (the mask of the sampler), not the smaller paste mask. One curve per shot: no flicker."""
    device = device or gen[0].device
    linear = is_scene_linear(*plate) if linear is None else linear
    tone = _view if linear else (lambda x: x)
    points = []
    for i in range(len(gen)):
        _c2c_check_interrupt()
        points.append(_depth_points(gen[i].to(device), plate[i].to(device), masks[i].to(device), linear))
    known = [i for i in range(len(gen)) if points[i] is not None]
    if not known:
        return list(gen), ("haze match: not applied - the old and the new part have no hair or skin of the same kind inside "
                           "the mask, so haze cannot be told from a real change.")
    cuts = [j for i, j in zip(known, known[1:])
            if float((tone(points[j][1].mean(0)) - tone(points[i][1].mean(0))).abs().max()) > CUT]
    out, notes, a = list(gen), [], 0
    for b in cuts + [len(gen)]:
        have = [points[i] for i in known if a <= i < b]
        got = _solve_depth(*(torch.cat([x[j] for x in have]) for j in range(3)), linear, steady) if have else None
        if got is None:
            notes.append("frames %d-%d: not applied, what changed there is not haze, or H3 redrew hair and skin so "
                         "that it cannot be measured (haze_floor works there%s)" % (
                             a, b - 1, "" if steady else ", or try haze_mode 'towards the middle, steady fit'"))
            a = b
            continue
        t, veil, centre, s, share = got
        xs, ys = centre.numpy(), s.numpy()
        edge = ys[0] - xs[0] * (ys[1] - ys[0]) / max(xs[1] - xs[0], 1e-6)     # even haze stays even up to the edge
        xs, ys = np.r_[0.0, xs], np.r_[min(max(edge, 0.0), ys[0]), ys]
        for i in range(a, b):
            _c2c_check_interrupt()
            x = gen[i][..., :3].to(device).float()
            m = masks[i].to(device).float()
            k = max(1, min(m.shape) // 300)                      # the curve is smooth: a smaller copy is enough
            small = F.interpolate(m[None, None], size=(max(1, m.shape[0] // k), max(1, m.shape[1] // k)), mode="area")[0, 0]
            deep = np.interp(_depth(small).numpy() * k, xs, ys).astype(np.float32)
            deep = torch.from_numpy(ndimage.gaussian_filter(deep, max(1.0, float(xs[1]) / 3 / k))).to(device)
            q = F.interpolate(deep[None, None], size=m.shape, mode="bilinear", align_corners=False)[0, 0]
            q = (q * (m > 0))[..., None] * float(strength)
            new = (x + q * (x * (t - 1) + veil.to(x))).to(gen[i].device)
            out[i] = new if gen[i].shape[-1] == 3 else torch.cat([new, gen[i][..., 3:].float()], dim=-1)
        half = float(np.interp(0.5, ys, xs))
        low = ", contrast at its limit: the dark tones alone do not tell it" if steady and t <= STEADY_CONTRAST[linear] else ""
        values = (veil if linear else veil * 255).tolist()
        notes.append(("frames %d-%d: contrast x%.2f, haze R %+.*f G %+.*f B %+.*f%s deep inside, half of it %.0f px from the "
                      "mask edge (%d %% of the compared points agree)")
                     % (a, b - 1, t, *(z for v in values for z in ((4 if linear else 1), v)), "" if linear else " of 255",
                        half, round(share * 100)) + low)
        a = b
    return out, "haze match, stronger towards the middle (strength %.2f): %s" % (strength, "; ".join(notes))


FLOOR_SHARE = 0.005                # the darkest share of the plate around the new part: what black looks like in this air
FLOOR_SOFT = 0.025                 # view steps (6 of 255) over which the curve bends; above it a tone stays as it is
FLOOR_UNDER = 0.01                 # the curve ends this far below the measured floor, where the plate's own grain reaches
FLOOR_MAX = 0.30                   # lighter than this is no haze over black, the picture just has nothing dark
FLOOR_MODES = ("smooth curve", "keep texture")
FLOOR_SHARP = (0.004, 0.008)       # "keep texture": the same two numbers as FLOOR_UNDER and FLOOR_SOFT, tighter
FLOOR_TEXTURE = (0.006, 0.02)      # "keep texture": window (share of the short side) and contrast of what counts as texture
FLOOR_TIME = 6.0                   # frames; drifting smoke is followed, one frame's noise is not


def _plate_floor(plate: torch.Tensor) -> torch.Tensor:
    """Mean colour [3] of the darkest places of one plate crop, hair and grain averaged away."""
    h, w = plate.shape[:2]
    k = max(1, round(min(h, w) / (2 * FIT_SHORT)))
    x = F.interpolate(plate[..., :3].movedim(-1, 0)[None].float(), size=(max(1, h // k), max(1, w // k)), mode="area")[0]
    x = x.flatten(1).T
    return x[x.mean(1).topk(max(8, round(len(x) * FLOOR_SHARE)), largest=False).indices].mean(0).double().cpu()


def _without_texture(v: torch.Tensor) -> torch.Tensor:
    """v [H, W, 3] without its faint fine texture; strong edges (a tooth in a dark mouth) stay where they are (guided
    filter on itself)."""
    r = max(1, round(FLOOR_TEXTURE[0] * min(v.shape[:2])))
    x = v.movedim(-1, 0)[None]
    box = lambda z: F.avg_pool2d(F.pad(z, (r, r, r, r), mode="replicate"), 2 * r + 1, 1)  # noqa: E731
    mean = box(x)
    d = x - mean                                                     # small numbers: the squares keep their digits
    near = box(d)
    a = (box(d * d) - near * near).clamp_min(0)
    a = a / (a + FLOOR_TEXTURE[1] ** 2)
    return (box(a) * d + box((1 - a) * near) + mean)[0].movedim(0, -1)


def match_floor(gen: list[torch.Tensor], plate: list[torch.Tensor], masks: list[torch.Tensor], strength: float,
                device=None, linear: bool | None = None, mode: str = FLOOR_MODES[0]) -> tuple[list[torch.Tensor], str]:
    """Nothing in the new part may be darker than black looks through the plate's air.

    Haze lies over everything at one distance, so the darkest place of the plate (an open mouth, a beard in shadow) shows
    its colour. match_haze learns from content both pictures share; an open mouth that is new has none and stayed half as
    dark again as the plate (measured: 21/29/35 against 30/41/45). A smooth curve lifts only tones near or under the floor
    and leaves every other tone as it is. All of the plate crop counts as evidence, also what was replaced: the darkest
    place found is the careful choice.

    "smooth curve" also lifts tones that already sit on the floor (by 3 of 255) and presses the texture of a dark place
    flat. "keep texture" reads the tone without its fine texture, lifts that, and leaves tones on the floor nearly alone."""
    device = device or gen[0].device
    linear = is_scene_linear(*plate) if linear is None else linear
    view = _view if linear else (lambda x: x)
    floors, means = [], []
    for p in plate:
        _c2c_check_interrupt()
        p = p.to(device)
        floors.append(_plate_floor(p))
        means.append(p[..., :3].float().mean((0, 1)).double().cpu())
    scale = 1.0
    if linear:                                                       # an EXR has any exposure: judge it as on a grey card
        level = float(torch.stack(means).abs().mean(1).median())
        if not level > 0:
            return list(gen), "haze floor: not applied - the plate is black."
        scale = GREY / level
    floor = view(torch.stack(floors) * scale).numpy()
    # Is there anything dark at all? A dark shot is not brightened for this question, or its blacks would count as grey.
    dark = view(torch.stack(floors) * min(scale, 1.0)).amax(1).tolist()
    tone = view(torch.stack(means) * scale)
    jumps = (tone[1:] - tone[:-1]).abs().amax(1)
    cuts = [i + 1 for i, v in enumerate(jumps.tolist()) if v > CUT]
    a = 0
    for b in cuts + [len(gen)]:                                      # never across a cut
        floor[a:b] = ndimage.gaussian_filter1d(floor[a:b], FLOOR_TIME, axis=0, mode="nearest")
        a = b
    out, before, after, skipped = list(gen), [], [], 0
    for i in range(len(gen)):
        _c2c_check_interrupt()
        f = torch.from_numpy(floor[i]).float().to(device)
        m = masks[i].to(device).float()
        if dark[i] > FLOOR_MAX or not bool((m > 0.5).any()):
            skipped += 1
            continue
        k = max(1, min(m.shape) // 300)
        small = F.interpolate(m[None, None], size=(max(1, m.shape[0] // k), max(1, m.shape[1] // k)), mode="area")[0, 0]
        q = (_depth(small).to(device) * k / max(1.0, 0.02 * min(m.shape))).clamp(0, 1)
        q = F.interpolate((q * q * (3 - 2 * q))[None, None], size=m.shape, mode="bilinear", align_corners=False)[0, 0]
        q = (q * (m / 0.1).clamp(0, 1))[..., None] * float(strength)
        x = gen[i][..., :3].to(device).float()
        v = view(x * scale)
        under, bend = (FLOOR_UNDER, FLOOR_SOFT) if mode == FLOOR_MODES[0] else FLOOR_SHARP
        tone_of = v if mode == FLOOR_MODES[0] else _without_texture(v)
        lift = q * bend * F.softplus((f - under - tone_of) / bend)
        y = v + lift
        if linear:
            y = torch.sign(y) * y.abs().pow(2.4) / scale
        y = torch.where(lift > 1e-6, y, x)                           # an untouched tone keeps its exact value
        inside = m > 0.98
        if bool(inside.any()):
            pick = lambda z: z[inside][:: max(1, int(inside.sum()) // 100000)].quantile(0.01, dim=0).cpu()  # noqa: E731
            before.append(pick(v))
            after.append(pick(view(y * scale)))
        y = y.to(gen[i].device)
        out[i] = y if gen[i].shape[-1] == 3 else torch.cat([y, gen[i][..., 3:].float()], dim=-1)
    if skipped == len(gen):
        return list(gen), ("haze floor: not applied - the plate has nothing dark around the new part, so its haze cannot be "
                           "read from black.")
    said = lambda z: "/".join("%.0f" % c for c in (torch.stack(z).mean(0) * 255).tolist()) if z else "-"  # noqa: E731
    note = "haze floor (strength %.2f): black of the plate %s of 255 (R/G/B%s), darkest tones of the new part %s -> %s" % (
        strength, "/".join("%.0f" % c for c in (floor.mean(0) * 255)), ", as seen on a grey card" if linear else "",
        said(before), said(after))
    return out, note + (" (%d of %d frames left alone: nothing dark in the plate)" % (skipped, len(gen)) if skipped else "")


__all__ = ["FLOOR_MODES", "match_haze", "match_haze_depth", "match_floor"]
