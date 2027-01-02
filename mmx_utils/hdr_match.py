"""SDR -> HDR pinned to the input (owner order 2027-01-01: "matching the luminance of output with input along with brightness,
grade, contrast and other factors pin to pin").

scene:   the exact inverse of the SDR view. Shown through the same view again, the result IS the input picture.
display: light on a screen, 1.0 = the SDR screen's white. Below the knee the nits are the SDR nits; above it highlights grow
         smoothly up to the peak with the hue kept.
An HDR render (the H3 draft) may add light, and only inside clipped pixels: every other pixel is never touched, so it
stays bit for bit what it is without the draft. The added light is pinned to zero where a clipped area meets the picture,
so a render with another contrast or level leaves no outline. Everything is float32, one frame in work at a time.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import hdr_aces as HA
from . import hdr_math as HM
from .hdr_model_light import _blur, _smooth, deband
from mmx_utils.interrupt_check import check as _c2c_check_interrupt

VIEWS = ["sRGB", "BT.1886 (gamma 2.4)", "ACES Output - Rec.709"]
DETAIL = ["inside clipped areas", "off"]
STRIP = 256
_Y = (0.2126, 0.7152, 0.0722)


def _luma(x):
    return x[..., 0] * _Y[0] + x[..., 1] * _Y[1] + x[..., 2] * _Y[2]


def code_step(s: torch.Tensor) -> float:
    """Size of one code value of an 8- or 10-bit picture; 0 = finer than that (or already processed)."""
    v = s.reshape(-1)[:: max(1, s.numel() // 65536)]
    for top in (255.0, 1023.0):
        x = v * top
        if float((x - x.round()).abs().max()) < 0.02:
            return 1.0 / top
    return 0.0


def smooth_steps(p: torch.Tensor, step: float) -> torch.Tensor:
    """Bands out of [H, W, 3] code values, never further than 0.49 of a code: rounded back it is the same picture."""
    lim = 0.49 * step
    s = deband(p.permute(2, 0, 1)[None], half=0.5 * step)[0].permute(1, 2, 0)
    return torch.where(p >= 1.0, p, (p + (s - p).clamp(-lim, lim)).clamp(0.0, 1.0))


def display_light(code: torch.Tensor, view: str) -> torch.Tensor:
    """Code -> light of the SDR screen, 1.0 = its white."""
    return HM.srgb_to_linear(code) if view == VIEWS[0] else code.clamp(0.0, 1.0).pow(2.4)


def above_knee(lum: torch.Tensor, knee: float) -> torch.Tensor:
    """0 up to the knee, 1 at SDR white; starts and ends with zero slope, so there is no visible joint."""
    u = ((lum - knee) / max(1e-4, 1.0 - knee)).clamp(0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def expand(lin: torch.Tensor, knee: float, stops: float, extra=None) -> torch.Tensor:
    """Display light -> display light with everything brighter than 'knee' (luminance, so nits) lifted by up to 'stops', plus
    'extra' stops from the render. One factor for R, G and B: hue kept. At or below the knee nothing changes."""
    ev = stops if extra is None else stops + extra
    return lin * torch.exp2(above_knee(_luma(lin), knee) * ev)[..., None]


_CROSS = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.float32)


def edge_level(ev: np.ndarray, area: np.ndarray, pin: np.ndarray, reach: float) -> np.ndarray:
    """What to take off 'ev' inside 'area' so that it is 0 where 'pin' is 1: a smooth sheet through the pinned values that
    fades to 0 over about 'reach' pixels (screened Laplace, solved coarse to fine). pin 0 = leave that edge free."""
    m = area.astype(np.float32)
    w = pin / (1.0 - pin + 1e-5)
    levels, r = [(m, w, w * ev)], float(reach)
    while min(m.shape) > 8 and r > 1.5:
        _c2c_check_interrupt()  # L9.525 Stop button
        size = ((m.shape[1] + 1) // 2, (m.shape[0] + 1) // 2)
        m, w, v = (cv2.resize(x, size, interpolation=cv2.INTER_AREA) for x in levels[-1])
        levels.append((m, 4.0 * w, 4.0 * v))
        m, r = levels[-1][0], r / 2
    q, above = np.zeros(m.shape, np.float32), None                       # q = area share x sheet
    for k in range(len(levels) - 1, -1, -1):
        _c2c_check_interrupt()  # L9.525 Stop button
        m, w, v = levels[k]
        size = (m.shape[1], m.shape[0])
        if above is not None:
            q = cv2.resize(q, size, interpolation=cv2.INTER_LINEAR)
            q *= m / np.maximum(cv2.resize(above, size, interpolation=cv2.INTER_LINEAR), 1e-6)
        scale = cv2.filter2D(m, -1, _CROSS, borderType=cv2.BORDER_CONSTANT)
        scale += w + (2.0 ** k / reach) ** 2 * m + 1e-12
        cv2.divide(m, scale, dst=scale)
        tmp = np.empty_like(q)
        for _ in range(40 if above is None else 8):                     # in place: 4K stays quick
            cv2.filter2D(q, -1, _CROSS, dst=tmp, borderType=cv2.BORDER_CONSTANT)
            cv2.add(tmp, v, dst=tmp)
            cv2.multiply(tmp, scale, dst=tmp)
            cv2.addWeighted(q, 0.2, tmp, 0.8, 0.0, dst=q)
        above = m
    return q / np.maximum(above, 1e-6)


def _hard_edge(x: np.ndarray, r: int) -> np.ndarray:
    """0 where the picture runs smoothly (under 0.7 stops within r pixels), 1 at an edge of its own (1.5 stops and more)."""
    low = cv2.erode(x, np.ones((2 * r + 1, 2 * r + 1), np.uint8), borderType=cv2.BORDER_REPLICATE)
    return _smooth(torch.from_numpy((np.log2(x / low) - 0.7) / 0.8)).numpy()


class _Draft:
    """The H3 render, matched to the SDR picture's exposure at the render's own size."""

    def __init__(self, draft, pic, clip, check, view=VIEWS[0], screen=False):
        self.draft, self.pic, self.clip, self.view = draft, pic, clip, view
        self.aces = view == VIEWS[2] and not screen
        self.single = screen or self.aces           # one factor for R, G and B: hue kept
        h, w = pic.shape[1:3]
        dh, dw = draft.shape[1:3]
        if abs(dw / dh - w / h) > 0.02 * w / h:
            raise ValueError(f"draft_hdr is {dw}x{dh}, the picture is {w}x{h}: the shapes differ. Use the same framing, or "
                             "set highlight_detail to 'off'.")
        self.size = (min(dh, h), min(dw, w))
        lift, area, mean = [], [], []
        for i in range(pic.shape[0]):
            _c2c_check_interrupt()  # L9.525 Stop button
            if check:
                check()
            p, a = self._small(i)
            m = a.mean()
            if float(m) > 0:
                e = torch.log2((_luma(self.matched(i, p)[0].permute(1, 2, 0)).clamp_min(1e-6)
                                / _luma(p[0].permute(1, 2, 0)).clamp_min(1e-6))).clamp_min(0.0)
                lift.append(float((e * a[0, 0]).sum() / a.sum()))
            else:
                lift.append(0.0)
            area.append(float(m))
            mean.append(float(_luma(p[0].permute(1, 2, 0)).mean()))
        # A render may breathe from frame to frame; the clipped light follows its neighbours in time, unless the SDR clip
        # itself changes there (a flash, a cut).
        self.pull = []
        for i in range(len(lift)):
            num = den = 0.0
            for j in range(max(0, i - 6), min(len(lift), i + 7)):
                same = math.exp(-((mean[j] - mean[i]) / 0.03) ** 2 - ((area[j] - area[i]) / (0.25 * area[i] + 1e-4)) ** 2)
                k = math.exp(-0.5 * ((j - i) / 3.0) ** 2) * same
                num, den = num + k * lift[j], den + k
            self.pull.append(min(2.0, max(0.5, num / den / lift[i])) if lift[i] > 0.02 else 1.0)

    def _small(self, i):
        """(light of the SDR picture, share of clipped pixels) at the render's size."""
        p = _pic(self.pic, i)
        a = self._over(p).any(-1).float()[None, None]
        if self.aces:               # the view is undone on the small picture: fast, and the same light as the full-size result
            code = HM.linear_to_srgb(F.interpolate(HM.srgb_to_linear(p).permute(2, 0, 1)[None], size=self.size, mode="area"))
            light = HA.undo_aces_view_exact(code[0].permute(1, 2, 0).numpy())[0]
            lin = torch.from_numpy(light).clamp_min(0.0).permute(2, 0, 1)[None]
        else:
            lin = F.interpolate(display_light(p, self.view).permute(2, 0, 1)[None], size=self.size, mode="area")
        return lin, F.interpolate(a, size=self.size, mode="area")

    def _over(self, p):
        """Clipped channels. ACES mixes the channels, so there only a pixel clipped in all three has lost its light; the
        others still tell it, and more light would change the channels that are not clipped."""
        over = p >= self.clip
        return over.all(-1, keepdim=True).expand_as(over) if self.aces else over

    def matched(self, i, p):
        d = torch.nan_to_num(self.draft[i, ..., :3].detach().cpu().float(), nan=0.0, posinf=16384.0, neginf=0.0)
        d = d.clamp(0.0, 16384.0).permute(2, 0, 1)[None]
        if tuple(d.shape[-2:]) != self.size:
            d = F.interpolate(d, size=self.size, mode="area")
        lum = lambda x: _luma(x.permute(0, 2, 3, 1))[:, None]
        top = HM.linear_to_srgb(p.amax(1, keepdim=True))
        m = (1.0 - _smooth((top - 0.60) / 0.25)) * _smooth((lum(p) - 0.004) / 0.02)
        gap = (torch.log2(lum(p) + 2e-3) - torch.log2(lum(d) + 2e-3)).clamp(-4.0, 4.0)
        near, num, den = min(self.size), 0.0, 1e-5
        for s, k in ((near / 24.0, 1.0), (near / 6.0, 0.05), (near / 2.0, 0.002)):     # near light first
            _c2c_check_interrupt()  # L9.525 Stop button
            s = max(1.0, s)
            num, den = num + k * _blur(gap * m, s), den + k * _blur(m, s).clamp_min(0.0)
        return d * torch.exp2((num / den).clamp(-3.0, 3.0))

    def _coloured(self, d, p):
        """Where only some channels are clipped the others are the truth: the render is scaled to them, so it gives the
        clipped ones by its hue. That scale runs on smoothly into the fully clipped area, or the colour would turn there."""
        size = d.shape[-2:]
        code = F.interpolate(p.permute(2, 0, 1)[None], size=size, mode="area")[0]
        over = code >= self.clip
        some = over.any(0)
        if not bool((some & ~over.all(0)).any()):
            return d
        plate = display_light(code, self.view).clamp_min(1e-4)
        light = d.clamp_min(1e-5)
        held = (1.0 - _smooth((code - 0.8) / max(1e-3, self.clip - 0.8))).clamp_min(1e-6) * ~over
        share = held * light / light.sum(0)
        k = ((share * torch.log2(plate / light)).sum(0) / share.sum(0).clamp_min(1e-12)).clamp(-3.0, 3.0)
        k = k * _smooth((share.sum(0) / held.sum(0).clamp_min(1e-12) - 0.05) / 0.15)      # a nearly black channel tells nothing
        near = min(size)
        pin = (some & ~over.all(0)).float().numpy() * (1.0 - _hard_edge(plate.amax(0).numpy(), max(2, round(near / 360.0))))
        k = edge_level(k.numpy(), some.numpy(), pin, max(4.0, near / 16.0))
        return d * torch.exp2(torch.from_numpy(k))

    def gain(self, i, p, base, headroom):
        """(rows, columns, stops) to add to 'base', the light of the picture 'p', in its clipped pixels: [N, 3], or [N, 1] when
        one factor serves all channels. None when nothing is clipped."""
        over = self._over(p).numpy()
        ys, xs = np.nonzero(over.any(-1))
        if not len(ys):
            return None
        h, w = p.shape[:2]
        d = self.matched(i, self._small(i)[0])[0]
        if self.single:
            d, over = _luma(d.permute(1, 2, 0))[None], over.any(-1, keepdims=True)
        else:
            d = self._coloured(d, p)
        reach, r = max(4.0, min(h, w) / 16.0), max(2, round(min(h, w) / 360.0))
        ev, made = np.zeros((len(ys), len(d)), np.float32), np.zeros((len(ys), len(d)), np.float32)
        for c in range(len(d)):
            _c2c_check_interrupt()  # L9.525 Stop button
            yc, xc = np.nonzero(over[..., c])
            if not len(yc):
                made[:, c] = cv2.resize(d[c].numpy(), (w, h), interpolation=cv2.INTER_LINEAR)[ys, xs]
                continue
            box = (slice(max(0, yc.min() - r), yc.max() + r + 1), slice(max(0, xc.min() - r), xc.max() + r + 1))
            area = np.ascontiguousarray(over[..., c][box].astype(np.uint8))
            plate = (_luma(base[box]) if self.single else base[box][..., c]).clamp_min(1e-4).numpy()
            light = cv2.resize(d[c].numpy(), (w, h), interpolation=cv2.INTER_LINEAR)
            made[:, c], light = light[ys, xs], light[box]
            e = np.log2(np.maximum(light, 1e-6) / plate).clip(-1.0, 14.0) * self.pull[i] + headroom
            # Pinned where the picture runs smoothly into the clipped area. Where it has a hard edge of its own (a window in
            # a dark wall) the light really does jump: that edge stays free, or the window would get a dull rim.
            edge = area - cv2.erode(area, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_REPLICATE)
            pin = edge * (1.0 - _hard_edge(plate, r))
            e = np.maximum(e - edge_level(e, area, pin, reach), 0.0) * area
            inside = over[ys, xs, c]
            ev[inside, c] = e[ys[inside] - box[0].start, xs[inside] - box[1].start]
        ys, xs, ev = torch.from_numpy(ys), torch.from_numpy(xs), torch.from_numpy(ev)
        if not self.single:
            # One channel can be held down alone (compression specks just below white): then the others may rise only as far
            # as the render's colour allows, or white would turn cyan or pink there. A nearly black channel has no say.
            made = torch.from_numpy(made).clamp_min(1e-5)
            over_made = torch.log2(base[ys, xs].clamp_min(1e-4) / made)
            say = _smooth((made / made.sum(-1, keepdim=True) - 0.05) / 0.15)
            least = (over_made + ev + 14.0 * (1.0 - say)).amin(-1, keepdim=True)
            ev = torch.minimum(ev, (least + 0.1 - over_made).clamp_min(0.0))
        return ys, xs, ev


class _SoftDraft(_Draft):
    """The render joined by a gradual strength. No pixel is switched on or off, so a source that wobbles around the clip
    level does not make the light jump."""

    def __init__(self, draft, pic, soft, check, view):
        self.soft = soft
        super().__init__(draft, pic, 0.985, check, view)

    def _small(self, i):
        light, _ = super()._small(i)
        return light, F.interpolate(self.soft.at(i)[0][None, None], size=self.size, mode="area")

    def add_light(self, i, light, headroom):
        """Raises 'light' [H, W, 3] in place; returns how many pixels got light. The level comes from the render by one factor
        for R, G and B; its colour only where all channels were clipped."""
        strength, whole = self.soft.at(i)
        if float(strength.max()) <= 1e-4:
            return 0
        d = F.interpolate(self.matched(i, self._small(i)[0]), size=light.shape[:2], mode="bilinear",
                          align_corners=False)[0].permute(1, 2, 0)
        made, have = _luma(d).clamp_min(1e-4), _luma(light).clamp_min(1e-4)
        ev = (torch.log2(made / have).clamp(0.0, 14.0) * self.pull[i] + headroom) * strength
        hue = torch.log2(d.clamp_min(1e-5) / made[..., None]) - torch.log2(light.clamp_min(1e-5) / have[..., None])
        light *= torch.exp2(ev[..., None] + hue.clamp(-2.0, 2.0) * whole[..., None])
        return int((ev > 1e-4).sum())


def _pic(pic, i):
    return torch.nan_to_num(pic[i, ..., :3].detach().cpu().float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)


def match_join(draft, pic, view=VIEWS[0], screen=False, detail=True, headroom=0.0, knee=0.5, peak_nits=1000.0,
               white_nits=100.0, smooth=True, clip=0.985, check=None, sink=None, soft=None):
    """[T, H, W, 3] SDR code values (and the linear H3 render, any size) -> (linear float32, report).
    sink(i, frame): takes each finished frame instead of one tensor for the clip; the first value is then None.
    soft: a hdr_flow.ClipStrength; the render's light then comes in by its gradual strength instead of 'code >= clip'."""
    if view not in VIEWS:
        raise ValueError(f"sdr_view {view!r} is not known; choose one of: {', '.join(VIEWS)}")
    if screen and peak_nits < white_nits:
        raise ValueError(f"peak_nits ({peak_nits:g}) is below sdr_white_nits ({white_nits:g}): raise peak_nits, or lower "
                         "sdr_white_nits to the brightness of the SDR screen.")
    n, h, w = pic.shape[:3]
    clip_out = torch.empty((n, h, w, 3), dtype=torch.float32) if sink is None else None
    render = (_Draft(draft, pic, clip, check, view, screen) if soft is None else _SoftDraft(draft, pic, soft, check, view)) \
        if detail else None
    stops = math.log2(peak_nits / white_nits) if screen else 0.0
    aces = view == VIEWS[2] and not screen
    worst, total, count, lost, touched, outside, steps = 0.0, 0.0, 0, 0, 0, 0, set()
    white = 0.0
    for i in range(n):
        _c2c_check_interrupt()  # L9.525 Stop button
        if check:
            check()
        out = clip_out[i] if sink is None else torch.empty((h, w, 3), dtype=torch.float32)
        raw = pic[i, ..., :3]
        outside += int(((raw < -1e-4) | (raw > 1.0001)).any(-1).sum())
        p = _pic(pic, i)
        step = code_step(p) if smooth else 0.0
        steps.add(step)
        s = smooth_steps(p, step) if step else p
        for a in range(0, h, STRIP):
            b = min(h, a + STRIP)
            if screen:
                out[a:b] = display_light(s[a:b], view)
            elif aces:
                got, err = HA.undo_aces_view_exact(s[a:b].numpy(), check=check)
                out[a:b] = torch.from_numpy(got)
                worst, total, count = max(worst, float(err.max())), total + float(err.sum()), count + err.size
                lost += int((err > 0.5 / 255).sum())
            else:
                x = display_light(s[a:b], view)
                out[a:b] = x
                back = HM.linear_to_srgb(x[::4, ::4]) if view == VIEWS[0] else x[::4, ::4].pow(1 / 2.4)
                err = (back - s[a:b][::4, ::4]).abs().amax(-1)
                worst, total, count = max(worst, float(err.max())), total + float(err.sum()), count + err.numel()
        extra = None
        add = render.gain(i, p, out, 0.0 if screen else float(headroom)) if render and soft is None else None
        if render and soft is not None:
            touched += render.add_light(i, out, float(headroom))
        if add is not None:
            ys, xs, ev = add
            lit = ev > 1e-4
            touched += int(lit.any(-1).sum())
            if screen:
                half = 0.5 * stops                                                       # runs into the peak, never over it
                extra = torch.zeros(h, w)
                extra[ys, xs] = half * (1.0 - torch.exp(-ev[:, 0] / max(half, 1e-4)))
            else:
                out[ys, xs] = out[ys, xs] * torch.exp2(ev)
                if bool(lit.any()):
                    white = max(white, float((1.0 - p[ys, xs])[lit.expand(-1, 3)].max()))
        if screen:
            for a in range(0, h, STRIP):
                b = min(h, a + STRIP)
                out[a:b] = expand(out[a:b], knee, 0.5 * stops if render else stops, None if extra is None else extra[a:b])
        if sink is not None:
            sink(i, out)
    size = float(n * h * w)
    if screen:
        rep = (f"match_sdr_display: 1.0 = SDR white = {white_nits:g} nits. Up to {knee * white_nits:g} nits the light is the SDR "
               f"light; above it highlights grow to at most {peak_nits:g} nits. In Save HDR10 Video set paper_white_nits to "
               f"{white_nits:g}")
    else:
        rep = (f"match_sdr_scene: seen through {view} again it is the input picture; the way there and back adds "
               f"max {worst * 65535:.2f}, mean {total / max(1, count) * 65535:.3f} of 65535"
               + (". Save EXR as float32: half float costs up to 1-3 codes of 255 in very saturated colours" if aces else
                  " (every 4th pixel checked)"))
        if lost:
            rep += (f". {100 * lost / size:.3f} % of pixels are colours the ACES view can never show: nearest match there. If "
                    "that is a lot, the clip was not made with this view")
    names = {1 / 255: "8-bit steps smoothed inside half a code value", 1 / 1023: "10-bit steps smoothed inside half a code value"}
    rep += "".join(f"; {names[x]}" for x in sorted(steps) if x)
    if render:
        rep += f"; the HDR render adds light in {100 * touched / size:.2f} % of the area (clipped pixels only)"
        if white > 1e-4:
            rep += (f"; clipped pixels just below white come back as white, up to {white * 255:.1f} codes of 255 brighter "
                    "(clip_level 1.0 = none)")
        if screen:
            rep += f"; white without extra light in the render is {white_nits * 2 ** (stops / 2):.0f} nits"
    if outside:
        rep += f"; {100 * outside / size:.3f} % of pixels were outside 0..1 and held at the edge, as an SDR screen does"
    return clip_out, rep
