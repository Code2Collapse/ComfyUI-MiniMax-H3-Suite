"""Plate colour, draft light: a clipped flame, lamp or sky keeps the picture's shape and colour and gets only its extra
brightness from the HDR draft. Where the draft is darker than the clipped picture (impossible: clipped means 'at least this
bright') the draft is not believed and the light of its surroundings is used."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import hdr_math as HM
from .hdr_model_light import deband, is_8bit
from .hdr_source_match import _Y, _g, _sm
from mmx_utils.interrupt_check import check as _c2c_check_interrupt

_HOT = (0.90, 0.99)      # code of the strongest channel where light above white starts to count
_HUE = 1.38               # log2 of the strongest hue a clipped channel may get (x2.6, a deep orange flame)
_CORE = (0.3, 2.2)       # EV above white between which a colour runs toward white, as film and cameras show it


def _lin(x):
    import torch
    return HM.srgb_to_linear(torch.from_numpy(np.clip(x, 0, 1))).numpy()


def _wide(x, s):
    """Gaussian blur; a wide one runs on a smaller copy"""
    f = max(1, int(s // 4))
    if f == 1:
        return _g(x, s)
    h, w = x.shape[:2]
    y = _g(cv2.resize(x, (max(8, w // f), max(8, h // f)), interpolation=cv2.INTER_AREA), s / f)
    return cv2.resize(y, (w, h), interpolation=cv2.INTER_LINEAR)


def _read(pic, k):
    """-> code of the strongest channel, code of the second one (how deep the pixel is in the clip), hot 0..1"""
    a, b, c = pic[..., 0], pic[..., 1], pic[..., 2]
    hi, lo = np.maximum(a, b), np.minimum(a, b)
    top, mid = np.maximum(hi, c), np.maximum(lo, np.minimum(hi, c))
    return top, _wide(mid, 2.5 * k), _wide(_sm(top, *_HOT), 1.2 * k)


def _rebuild(pic, lin, hue):
    """a clipped channel follows the strongest channel that still holds the picture, with the clip's own hue"""
    out = lin.copy()
    colour = _sm((pic.max(-1) - pic.min(-1)) / np.maximum(pic.max(-1), 0.05), 0.5, 0.8)
    for c, r in enumerate(hue):
        if r:
            rest = [i for i in range(3) if i != c]
            q = _sm(pic[..., c], 0.80, 0.97) * _sm(pic[..., c] - pic[..., rest].max(-1), -0.06, -0.01) * colour
            out[..., c] += q * np.maximum(lin[..., rest].max(-1) * r - lin[..., c], 0.0)
    return out


def learn(pairs, k=1.0):
    """One brightness curve and one hue per clipped channel for the whole clip, so nothing changes from frame to frame.
    pairs: iterable of (sRGB picture, draft light joined to it, linear)."""
    ratio, kept, sig = [[], [], []], [], []
    for pic, hdr in pairs:
        _c2c_check_interrupt()
        top, mid, hot = _read(pic, k)
        for c in range(3):
            rest = [i for i in range(3) if i != c]
            other, first = pic[..., rest].max(-1), hdr[..., c]
            second = hdr[..., rest].max(-1)
            q = (pic[..., c] > 0.985) & (other < 0.92) & (first > 1.2) & (second > 0.05)
            if q.any():
                ratio[c].append(np.log2(first[q] / second[q])[::3])
        q = hot > 0.7
        kept.append((pic[q][::3], hdr[q].max(-1)[::3]))
        sig.append(mid[q][::3])
    # more than x2.6 is redder than any flame: that is the draft's error, not light
    hue = [float(2 ** np.clip(np.median(np.concatenate(r)), 0.0, _HUE)) if sum(map(len, r)) > 200 else None for r in ratio]
    n = sum(len(x) for x in sig)
    if n < 200:
        return dict(hue=hue, top=0.0, low=0.9, high=1.0)
    pic, light, sig = np.concatenate([p for p, _ in kept]), np.concatenate([x for _, x in kept]), np.concatenate(sig)
    ev = np.log2(np.maximum(light, 0.02) / np.maximum(_rebuild(pic, _lin(pic), hue).max(-1), 0.02))
    ev = ev[ev > -0.3]
    low, high = np.quantile(sig, [0.35, 0.995])
    top = float(np.clip(np.quantile(ev, 0.95), 0.0, 5.0)) if len(ev) > 200 else 0.0
    return dict(hue=hue, top=top, low=float(min(low, high - 0.08)), high=float(high))


def relight(pic, hdr, fit, k=1.0, stops=0.0):
    """sRGB picture + the draft light joined to it -> linear HDR. Pixels that are not near clipping are the picture."""
    pic = np.clip(pic, 0, 1).astype(np.float32)
    top, mid, hot = _read(pic, k)
    out = _rebuild(pic, _lin(pic), fit["hue"])
    curve = np.clip((mid - fit["low"]) / max(fit["high"] - fit["low"], 1e-3), 0.0, 1.05) ** 1.5 * fit["top"]
    ev = np.log2(np.maximum(hdr.max(-1), 0.02) / np.maximum(out.max(-1), 0.02))
    ok = hot * (ev > -0.3) + 1e-5                         # how much of that light the draft really sees around here
    around = lambda x: _wide(x * ok, 16 * k) + 0.02 * _wide(x * ok, 64 * k)
    seen, need = around(np.maximum(ev, 0.0)), around(curve + 0.05)
    gain = curve * np.clip(1.5 * seen / np.maximum(need, 1e-6), 0.0, 1.0) * _sm(hot, 0.0, 0.9) + float(stops) * hot * _sm(mid, 0.5, 0.9)
    out = out * np.exp2(gain)[..., None]
    y = np.maximum(out @ _Y, 1e-4)
    core = _sm(np.log2(y), *_CORE) * _sm(hot, 0.05, 0.6)
    q = core > 0                                          # the hottest part runs toward white, its luminance is kept
    if q.any():
        n, c = out[q], core[q][:, None]
        n = np.maximum(n / np.maximum(n.max(-1, keepdims=True), 1e-4), 0.02 * c) ** (1.0 - 0.65 * c)
        out[q] = n * (y[q] / np.maximum(n @ _Y, 1e-4))[:, None]
    return out.astype(np.float32)


def plate_light(draft, get, count, light_join, k=1.0, stops=0.0):
    """draft [T,H,W,3] linear, get(i) -> sRGB picture [1,H,W,3] CPU tensor -> (yields linear frames, fit)"""
    import torch
    def picture(i):                                       # 8-bit steps smoothed, as in the model-light join
        p = torch.nan_to_num(get(i), nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
        if is_8bit(p):
            p = deband(p.permute(0, 3, 1, 2)).permute(0, 2, 3, 1).clamp(0, 1)
        return np.ascontiguousarray(p[0].numpy()).astype(np.float32)

    join = lambda i, p: light_join(draft[i:i + 1], torch.from_numpy(p)[None])[0][0].detach().cpu().numpy()

    def pairs():
        step = max(1, count // 24)
        for i in range(0, count, step):
            _c2c_check_interrupt()
            p = picture(i)
            f = min(1.0, 768.0 / min(p.shape[:2]))
            if f < 1:
                p = cv2.resize(p, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            yield p, join(i, np.ascontiguousarray(p))
    fit = learn(pairs(), min(1.0, k))

    def frames():
        def one(i):
            p = picture(i)
            return relight(p, join(i, p), fit, k, stops)
        shape = get(0).shape
        n = 4 if shape[1] * shape[2] <= 1920 * 1088 else 2     # a few frames at a time; Stop is seen between groups
        with ThreadPoolExecutor(n) as ex:
            for a in range(0, count, n):
                _c2c_check_interrupt()
                yield from list(ex.map(one, range(a, min(count, a + n))))
    return frames(), fit
