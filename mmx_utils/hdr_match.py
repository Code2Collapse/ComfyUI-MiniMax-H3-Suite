"""SDR -> HDR pinned to the input (owner order 2027-01-01: "matching the luminance of output with input along with brightness,
grade, contrast and other factors pin to pin").

scene:   the exact inverse of the SDR view. Shown through the same view again, the result IS the input picture.
display: light on a screen, 1.0 = the SDR screen's white. Below the knee the nits are the SDR nits; above it highlights grow
         smoothly up to the peak with the hue kept.
An HDR render (the H3 draft) may add light, and only inside clipped pixels: every other pixel is never touched, so it
stays bit for bit what it is without the draft. Everything is float32; one frame in work at a time, in row strips.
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


def expand(lin: torch.Tensor, knee: float, stops: float, extra=None) -> torch.Tensor:
    """Display light -> display light with highlights above 'knee' lifted by up to 'stops'. The lift is one factor for R, G
    and B (hue kept) and starts with zero slope, so there is no visible joint. Driven by half luma, half brightest channel:
    a pure red shirt is not a highlight."""
    if stops <= 0 and extra is None:
        return lin
    u = ((0.5 * (_luma(lin) + lin.amax(-1)) - knee) / max(1e-4, 1.0 - knee)).clamp(0.0, 1.0)
    ev = max(0.0, stops) * u * u * (3.0 - 2.0 * u)
    if extra is not None:
        ev = ev + extra
    return lin * torch.exp2(ev)[..., None]


class _Draft:
    """The H3 render, matched to the SDR picture's exposure at the render's own size."""

    def __init__(self, draft, pic, clip, check):
        self.draft, self.pic, self.clip = draft, pic, clip
        h, w = pic.shape[1:3]
        dh, dw = draft.shape[1:3]
        if abs(dw / dh - w / h) > 0.02 * w / h:
            raise ValueError(f"draft_hdr is {dw}x{dh}, the picture is {w}x{h}: the shapes differ. Use the same framing, or "
                             "set highlight_detail to 'off'.")
        self.size = (min(dh, h), min(dw, w))
        lift, area, mean = [], [], []
        for i in range(pic.shape[0]):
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
        p = _pic(self.pic, i)
        lin = HM.srgb_to_linear(p).permute(2, 0, 1)[None]
        a = (p.amax(-1) >= self.clip).float()[None, None]
        return F.interpolate(lin, size=self.size, mode="area"), F.interpolate(a, size=self.size, mode="area")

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
            s = max(1.0, s)
            num, den = num + k * _blur(gap * m, s), den + k * _blur(m, s).clamp_min(0.0)
        return d * torch.exp2((num / den).clamp(-3.0, 3.0))

    def gain(self, i, p, headroom):
        """(row index, column index, factor per channel) of the clipped pixels; None when nothing is clipped."""
        over = p >= self.clip
        ys, xs = torch.nonzero(over.any(-1), as_tuple=True)
        if not len(ys):
            return None
        h, w = p.shape[:2]
        soft = max(2.0, min(h, w) / 180.0)
        ramp = []
        for c in range(3):                      # 0 at the edge of the clipped area, 1 a few pixels inside; 0 everywhere else
            m = np.ascontiguousarray(over[..., c].numpy().astype(np.uint8))
            if m.all():
                ramp.append(torch.ones(len(ys)))
            elif not m.any():
                ramp.append(torch.zeros(len(ys)))
            else:
                ramp.append(_smooth(torch.from_numpy(cv2.distanceTransform(m, cv2.DIST_L2, 5))[ys, xs] / soft))
        ramp = torch.stack(ramp, -1)
        d = self.matched(i, self._small(i)[0])
        fy, fx = (h / d.shape[-2]), (w / d.shape[-1])
        light = []
        for a in range(0, len(ys), 1 << 20):                                            # bilinear, only where needed
            y = ((ys[a:a + (1 << 20)] + 0.5) / fy - 0.5).clamp(0, d.shape[-2] - 1)
            x = ((xs[a:a + (1 << 20)] + 0.5) / fx - 0.5).clamp(0, d.shape[-1] - 1)
            y0, x0 = y.long(), x.long()
            y1, x1 = (y0 + 1).clamp_max(d.shape[-2] - 1), (x0 + 1).clamp_max(d.shape[-1] - 1)
            v, u = y - y0, x - x0
            light.append(((d[0][:, y0, x0] * (1 - u) + d[0][:, y0, x1] * u) * (1 - v)
                          + (d[0][:, y1, x0] * (1 - u) + d[0][:, y1, x1] * u) * v).T)
        light = torch.cat(light)
        plate = HM.srgb_to_linear(p[ys, xs]).clamp_min(1e-4)
        # a channel that is not clipped is the truth: the render is scaled to it and gives the clipped one by its hue
        held = 1.0 - ramp
        have, made = (held * plate).sum(-1), (held * light).sum(-1)
        trust = _smooth((made / light.sum(-1).clamp_min(1e-6) - 0.1) / 0.25)
        light = light * torch.exp2((torch.log2(have.clamp_min(1e-5) / made.clamp_min(1e-5))).clamp(-3, 3) * trust)[:, None]
        ev = torch.log2(light.clamp_min(1e-6) / plate).clamp_min(0.0) * self.pull[i] + headroom
        return ys, xs, torch.exp2(ramp * ev.clamp_min(0.0)), plate


def _pic(pic, i):
    return torch.nan_to_num(pic[i, ..., :3].detach().cpu().float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)


def match_join(draft, pic, view=VIEWS[0], screen=False, detail=True, headroom=0.0, knee=0.5, peak_nits=1000.0,
               white_nits=100.0, smooth=True, clip=0.985, check=None):
    """[T, H, W, 3] SDR code values (and the linear H3 render, any size) -> (linear float32, report)."""
    if view not in VIEWS:
        raise ValueError(f"sdr_view {view!r} is not known; choose one of: {', '.join(VIEWS)}")
    if screen and peak_nits < white_nits:
        raise ValueError(f"peak_nits ({peak_nits:g}) is below sdr_white_nits ({white_nits:g}): raise peak_nits, or lower "
                         "sdr_white_nits to the brightness of the SDR screen.")
    n, h, w = pic.shape[:3]
    out = torch.empty((n, h, w, 3), dtype=torch.float32)
    render = _Draft(draft, pic, clip, check) if detail else None
    stops = math.log2(peak_nits / white_nits) if screen else 0.0
    aces = view == VIEWS[2] and not screen
    worst, total, count, lost, touched, outside, steps = 0.0, 0.0, 0, 0, 0, 0, set()
    for i in range(n):
        if check:
            check()
        raw = pic[i, ..., :3]
        outside += int(((raw < -1e-4) | (raw > 1.0001)).any(-1).sum())
        p = _pic(pic, i)
        step = code_step(p) if smooth else 0.0
        steps.add(step)
        s = smooth_steps(p, step) if step else p
        add = render.gain(i, p, 0.0 if screen else float(headroom)) if render else None
        ev = None
        if add is not None:
            ys, xs, gain, plate = add
            touched += len(ys)
            if screen or aces:                 # one factor for all channels: hue kept, and ACES mixes the channels anyway
                one = torch.log2(_luma(plate * gain) / _luma(plate)).clamp_min(0.0)
                if screen:
                    half = 0.5 * stops
                    one = half * (1.0 - torch.exp(-one / max(half, 1e-4)))          # runs into the peak, never over it
                    ev = torch.zeros(h, w)
                    ev[ys, xs] = one
                else:
                    gain = torch.exp2(one)[:, None]
        for a in range(0, h, STRIP):
            b = min(h, a + STRIP)
            if screen:
                out[i, a:b] = expand(display_light(s[a:b], view), knee, 0.5 * stops if render else stops,
                                     None if ev is None else ev[a:b])
            elif aces:
                got, err = HA.undo_aces_view_exact(s[a:b].numpy(), check=check)
                out[i, a:b] = torch.from_numpy(got)
                worst, total, count = max(worst, float(err.max())), total + float(err.sum()), count + err.size
                lost += int((err > 0.5 / 255).sum())
            else:
                x = display_light(s[a:b], view)
                out[i, a:b] = x
                back = HM.linear_to_srgb(x[::4, ::4]) if view == VIEWS[0] else x[::4, ::4].pow(1 / 2.4)
                err = (back - s[a:b][::4, ::4]).abs().amax(-1)
                worst, total, count = max(worst, float(err.max())), total + float(err.sum()), count + err.numel()
        if add is not None and not screen:
            out[i, ys, xs] = out[i, ys, xs] * gain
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
    if outside:
        rep += f"; {100 * outside / size:.3f} % of pixels were outside 0..1 and held at the edge, as an SDR screen does"
    return out, rep
