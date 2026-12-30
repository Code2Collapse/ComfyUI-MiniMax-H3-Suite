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


__all__ = ["match_haze"]
