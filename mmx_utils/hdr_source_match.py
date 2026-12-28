"""Source match for the HDR join: the camera source gives colour, light and pixels wherever the edited picture still shows
the same thing; the edited picture gives only what is new (hair, face, object). Compression blocks around the new part are
replaced by the source's own background. Channels the source still holds stay the source; only clipped ones are rebuilt."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import hdr_math as HM

STIFF = 1e-4        # how hard the colour fit is held to 'no change'
REACH = 0.05        # colour error (0..1) at which a pixel's say in the fit drops to half
_Y = np.array([0.2126, 0.7152, 0.0722], np.float32)


def _g(x, s):
    return cv2.GaussianBlur(x, (0, 0), float(s))


def _sm(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _el(k):
    k = max(3, int(round(k)) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _feats(x):
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    return np.stack([r, g, b, r * r, g * g, b * b, r * g, r * b, g * b, np.ones_like(r)], -1)


def _near(x, w, s):
    """average of x over the pixels w, near ones only"""
    return _g(x * w[..., None], s) / (_g(w, s)[..., None] + 1e-5)


def match_colour(pic, src, k=1.0):
    """Colour and light of src on pic, learned only where both show the same thing. -> (matched, same 0..1)"""
    ns, ss = _g(pic, 3 * k), _g(src, 3 * k)
    st = max(1, int(4 * k))
    F, T = _feats(ns[::st, ::st]).reshape(-1, 10), ss[::st, ::st].reshape(-1, 3)
    ok = (T.max(1) < 0.97).astype(np.float32)            # a clipped source says nothing about colour
    # start from the shift most pixels share; a new dark object on a plain wall must never be "matched" onto the wall
    sel = ok > 0
    gap = T - F[:, :3]
    mid = np.median(gap[sel], 0) if sel.any() else np.zeros(3, np.float32)
    # Smoke or haze lowers the contrast between two things; it never removes it. So a pixel that stands out in the picture
    # but not in the source is a new object, and has no say in the colour fit.
    lf, lt = F[:, :3] @ _Y, T @ _Y
    df, dt = lf - np.median(lf[sel]) if sel.any() else lf * 0, lt - np.median(lt[sel]) if sel.any() else lt * 0
    vote = lambda e: 1.0 / (1.0 + (e.max(1) / REACH) ** 2)
    ok = ok * ((np.abs(df) < 0.08) | (dt * np.sign(df) > 0.35 * np.abs(df)))
    w = vote(np.abs(gap - mid) * 0.5)
    prior = np.zeros((10, 3), np.float32)
    prior[0, 0] = prior[1, 1] = prior[2, 2] = 1.0        # no evidence = leave the colour alone
    stiff = np.diag(np.array([STIFF] * 3 + [2 * STIFF] * 6 + [1e-6], np.float32) * max(1.0, float(sel.sum())))
    for _ in range(14):
        ww = (w * ok)[:, None]
        X = np.linalg.solve((F * ww).T @ F + stiff, (F * ww).T @ T + stiff @ prior)
        w = vote(np.abs(F @ X - T))
    # the fit speaks only for colours it has seen in both clips; any other colour (a new object) gets the common gain
    seen = (w > 0.3) & (ok > 0)
    n = 20
    cell = lambda x: np.clip(x * (n - 1) + 0.5, 0, n - 1).astype(np.int32)
    flat = lambda c: c[..., 0] * n * n + c[..., 1] * n + c[..., 2]
    cube = np.bincount(flat(cell(F[seen][:, :3])), minlength=n ** 3).reshape(n, n, n).astype(np.float32)
    for ax in (0, 1, 2) * 2:                                  # neighbouring shades count too
        e = np.pad(cube, [(1, 1) if i == ax else (0, 0) for i in range(3)], mode="edge")
        cut = lambda a, b: np.take(e, range(a, b), axis=ax)
        cube = 0.5 * cut(1, n + 1) + 0.25 * (cut(0, n) + cut(2, n + 2))
    known = _sm(cube / max(1.0, float(seen.sum())), 1e-5, 1e-4).astype(np.float32).reshape(-1)
    known = _g(known[flat(cell(ns))], 16 * k)[..., None]
    good = seen & (F[:, :3].min(1) > 0.05)
    gain = np.clip(np.median(T[good] / F[good][:, :3], 0), 0.6, 1.6) if good.any() else np.ones(3, np.float32)
    m = ((_feats(pic) @ X) * known + pic * gain * (1.0 - known)).astype(np.float32)
    same = 1.0 - _sm(_g(np.abs(_g(m, 2 * k) - ss).max(-1), 4 * k), 0.03, 0.08)
    same = same * (1.0 - _sm(np.abs(ss - ns - mid).max(-1), 0.25, 0.35))
    cy = lambda x, d: x @ _Y - float(np.median(d[sel] @ _Y) if sel.any() else 0.0)
    a, b = cy(ns, F[:, :3]), cy(ss, T)                     # the same rule for the mask
    same = same * (1.0 - _sm(np.abs(a), 0.08, 0.12) * (1.0 - _sm(b * np.sign(a) / np.maximum(np.abs(a), 1e-3), 0.2, 0.35)))
    r, num, den = ss - _g(m, 3 * k), 0.0, 0.0
    for s, a in ((8 * k, 1.0), (24 * k, 0.05), (80 * k, 0.002)):
        num, den = num + a * _g(r * same[..., None], s), den + a * _g(same, s)
    return (m + num / np.maximum(den, 1e-6)[..., None]).astype(np.float32), same.astype(np.float32)


def changed_area(same, k=1.0):
    """1 where the edited picture shows something new: whole pieces, no specks, a little larger than the difference"""
    c = cv2.morphologyEx((same < 0.5).astype(np.uint8), cv2.MORPH_CLOSE, _el(41 * k))
    n, lab, st, _ = cv2.connectedComponentsWithStats(c)
    keep = np.isin(lab, [j for j in range(1, n) if st[j, 4] > 0.004 * c.size]).astype(np.uint8)
    keep = cv2.dilate(keep, _el(9 * k))
    edge, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)      # holes: a flame that looks the same
    full = cv2.drawContours(np.zeros_like(keep), edge, -1, 1, cv2.FILLED)           # in both, in front of the new part
    n, lab, st, _ = cv2.connectedComponentsWithStats(full - keep)
    hole = np.isin(lab, [j for j in range(1, n) if st[j, 4] < 0.03 * c.size]).astype(np.uint8)
    return (keep | hole).astype(np.float32)


def steady(masks, k=1.0):
    """[T,H,W] masks without frame-to-frame jumps, soft edge"""
    t = len(masks)
    # never less than the frame's own area: a gap there would show the old picture through the new part
    med = np.stack([np.maximum(np.median(masks[max(0, i - 2):i + 3], 0), masks[i]) for i in range(t)])
    soft = np.stack([_g(sum(a * med[min(max(i + d, 0), t - 1)] for d, a in ((-1, .25), (0, .5), (1, .25))), 5 * k)
                     for i in range(t)]).astype(np.float32)
    return np.maximum(soft, np.stack([_g(m, 3 * k) for m in med])).astype(np.float32)


def background(src, avoid):
    """0..1 weight of the soft background behind the subject: the smooth colour field that reaches the top and the upper
    sides of the frame. All zero when there is no such field (fire, set dressing), and then nothing is replaced."""
    h, w = src.shape[:2]
    st = max(1, min(h, w) // 96)
    s = _g(src, st * 0.7)[::st, ::st]
    hh, ww = s.shape[:2]
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    B = lambda x, y: np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
    P = B(xx / ww - 0.5, yy / hh - 0.5).reshape(-1, 6)
    C = s.reshape(-1, 3)
    seed = ((yy < hh * 0.06) | (((xx < ww * 0.05) | (xx > ww * 0.95)) & (yy < hh * 0.5))).reshape(-1)
    free = (avoid[::st, ::st] < 0.02).reshape(-1)
    seed &= free
    if seed.sum() < 40:
        return np.zeros((h, w), np.float32)
    q = np.median(C[seed], 0)
    ok = seed & (np.abs(C - q).max(1) < 0.12)
    if ok.sum() < 0.4 * seed.sum():
        return np.zeros((h, w), np.float32)
    X = None
    for _ in range(6):                                   # grow the field from the borders inwards
        reg = np.diag([1e-3, .5, .5, 2., 2., 2.]) if X is None else np.eye(6) * 1e-2
        X = np.linalg.solve(P[ok].T @ P[ok] + reg, P[ok].T @ (C[ok] - q))
        ok = free & (np.abs(P @ X + q - C).max(1) < 0.06)
        if ok.sum() < 60:
            return np.zeros((h, w), np.float32)
    yf, xf = np.mgrid[0:h, 0:w].astype(np.float32)
    F = (B(xf / w - 0.5, yf / h - 0.5).reshape(-1, 6) @ X + q).reshape(h, w, 3).astype(np.float32)
    return 1.0 - _sm(np.abs(src - F).max(-1), 0.05, 0.10)


def compose(src, m, r, k=1.0, seed=0):
    """src outside r, the new part of m inside r, on the source's own clean background. -> (picture, final mask)"""
    gray = lambda x: x @ _Y
    hat = lambda x: cv2.morphologyEx(gray(x), cv2.MORPH_BLACKHAT, _el(15 * k))
    calm = background(src, r)
    if not calm.any():
        return (src * (1 - r[..., None]) + m * r[..., None]).astype(np.float32), r
    y = gray(src)
    # thin loose strands of the old picture next to the new part, which the new picture does not have
    near = cv2.dilate((r > 0.05).astype(np.uint8), _el(101 * k)) > 0
    fly = ((hat(src) - hat(m) > 0.012) & near & (_g(calm, 6 * k) > 0.6) & (y < 0.9)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(fly, _el(5 * k)))
    fly = np.isin(lab, [j for j in range(1, n) if st[j, 4] > 60 * k * k]).astype(np.uint8)
    r = np.maximum(r, _g(cv2.dilate(fly, _el(7 * k)).astype(np.float32), 2 * k))
    # the source's background carried behind the new part
    w = calm * (cv2.dilate((r > 0.02).astype(np.uint8), _el(9 * k)) == 0)
    c1, c2 = (np.clip(_g(w, s * k) * 8, 0, 1)[..., None] for s in (8, 30))
    fill = _near(src, w, 8 * k) * c1 + (1 - c1) * (_near(src, w, 30 * k) * c2 + (1 - c2) * _near(src, w, 90 * k))
    # only where the picture shows that same background, and only next to background the source really has
    back = 1.0 - _sm(_g(np.abs(m - fill).max(-1), 1.0 * k), 0.025, 0.075)
    back = back * _sm(_g(w, 20 * k), 0.05, 0.35)
    low = _near(m, back, 14 * k)
    solid = _sm(_g(1.0 - back, 2.5 * k), 0.35, 0.7)[..., None]
    a = np.maximum(_sm(np.abs(gray(m - low)), 0.02, 0.05)[..., None], solid)      # below this: compression noise
    dark = _sm(0.45 - gray(m), 0.0, 0.15)[..., None]
    ch = m - gray(m)[..., None]
    new = gray(m)[..., None] + _g(ch, 2.5 * k) * dark + ch * (1 - dark)            # colour specks in dark hair
    hp = (src - _g(src, 1.5))[w > 0.5]
    gr = _g(np.random.default_rng(seed).normal(0, 1, src.shape[:2]).astype(np.float32), 0.6)
    gr *= (float(hp.std()) if hp.size > 1500 else 0.0) / max(float(gr.std()), 1e-6)
    x = new * solid + (fill + m - low) * (1 - solid)
    x = x * a + (fill + gr[..., None]) * (1 - a)
    return (src * (1 - r[..., None]) + x * r[..., None]).astype(np.float32), r


def lock_light(pic, hdr, start=0.80, end=0.97, k=1.0, spread=12.0):
    """linear HDR whose unclipped channels ARE the picture. A clipped channel is rebuilt from the light in the channels
    that still hold it and the draft's hue; only where no channel is left does the draft give the light."""
    import torch
    lin = HM.srgb_to_linear(torch.from_numpy(np.clip(pic, 0, 1))).numpy()
    w, u = _sm(pic, start, end), 1.0 - _sm(pic, 0.93, 0.985)
    q = hdr / np.maximum(hdr.sum(-1, keepdims=True), 1e-4)
    m = w.max(-1) + 1e-4
    num = den = 0.0
    for s, a in ((spread * k, 1.0), (4 * spread * k, 0.03)):         # hue of the bright area around, so no patches
        num, den = num + a * _g(q * m[..., None], s), den + a * _g(m, s)
    hue = num / den[..., None]
    held = (u * hue).sum(-1)
    t = _sm(held / np.maximum(hue.max(-1), 1e-6), 0.1, 0.35)
    li = np.log(np.maximum((u * lin).sum(-1) / np.maximum(held, 1e-3), 1e-3)) * t
    li = np.exp(li + np.log(np.maximum(hdr.sum(-1), 1e-3)) * (1 - t))
    return (lin + w * np.maximum(hue * li[..., None] - lin, 0.0)).astype(np.float32)


def source_join(draft, pic, src, light_join, check=None):
    """[T,H,W,3] numpy-like CPU tensors: linear draft, sRGB picture, sRGB source -> (linear HDR tensor, report)."""
    import torch
    t, h, w = pic.shape[:3]
    k = min(h, w) / 768.0
    if tuple(src.shape[1:3]) == (h, w):
        exact = True
    else:                                                # another size: colour and light only, the picture keeps its detail
        exact = False
        if abs(src.shape[2] / src.shape[1] - w / h) > 0.01:
            raise ValueError(f"source is {src.shape[2]}x{src.shape[1]}, picture is {w}x{h}: the shapes differ. "
                             "Use the same framing for both.")
    f32 = lambda x: np.ascontiguousarray(x[..., :3].detach().cpu().float().numpy())
    get = lambda i: f32(src[i]) if exact else cv2.resize(f32(src[i]), (w, h), interpolation=cv2.INTER_CUBIC)
    pics = np.empty((t, h, w, 3), np.float32)
    masks = np.empty((t, h, w), np.float32)
    out = torch.empty((t, h, w, 3), dtype=torch.float32)

    def first(i):
        s, p = get(i), f32(pic[i])
        pics[i], same = match_colour(p, s, k)
        masks[i] = changed_area(same, k)
        g = same > 0.9
        return float(np.abs(_g(p, 2 * k) - _g(s, 2 * k))[g].mean()) * 255 / t if g.any() else 0.0

    def second(i):
        s, o = get(i), pics[i]
        if exact:
            o, masks[i] = compose(s, o, masks[i], k, seed=i)
        o = np.clip(o, 0.0, 1.0)
        j = light_join(draft[i:i + 1], torch.from_numpy(o)[None])[0][0].detach().cpu().numpy()
        out[i] = torch.from_numpy(lock_light(o, j, k=k))
        g = masks[i] < 0.01
        return float(np.abs(_g(o, 2 * k) - _g(s, 2 * k))[g].mean()) * 255 / t if g.any() else 0.0

    def run(fn):                                         # a few frames at a time; Stop is seen between frames
        total, n = 0.0, 4 if h * w <= 1920 * 1088 else 1
        with ThreadPoolExecutor(n) as ex:
            for a in range(0, t, n):
                if check:
                    check()
                total += sum(ex.map(fn, range(a, min(t, a + n))))
        return total

    err0 = run(first)
    if float(masks.mean()) > 0.85:
        raise ValueError(f"the source and the picture have almost nothing in common ({100 * float(masks.mean()):.0f} % of "
                         "the area differs). Check that both are the same shot and start on the same frame.")
    masks = steady(masks, k)
    err1 = run(second)
    how = ("source pixels outside the new part" if exact else
           "colour and light only (the source has another size, so its pixels are not used)")
    return out, (f"source match: {how}; new part {100 * float((masks > 0.5).mean()):.0f} % of the area; colour difference to "
                 f"the source {err0:.2f} -> {err1:.2f} of 255 where both show the same; peak {float(out.max()):.2f}x")
