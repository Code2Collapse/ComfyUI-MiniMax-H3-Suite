"""HDR QC detectors (ledger L9.212, A26 3.7): what makes an HDR file real, measured on scene-linear ACEScg frames
[T, H, W, 3] (+ optional alpha [T, H, W]).

A file being EXR / 16-bit DPX / HLG proves nothing. These checks look for the ways a picture only LOOKS HDR:
- ``quantised_source``: an 8-bit SDR picture stored in a deeper file keeps <= ~256 distinct values per channel;
- ``highlight_plateau``: SDR highlights clipped at one level stay flat after any expansion (a plateau at the maximum);
- ``highlight_texture``: real highlights carry spatial detail above diffuse white; an expanded clip does not;
- ``negative_light``: values below zero (footroom / black violations);
- exposure flicker and pumping, highlight flicker, chroma instability, temporal discontinuities (VIDEO, frame to frame);
- gamut excursions (negative components in AP1 and in Rec.2020 for HLG delivery);
- alpha corruption (non-finite, outside 0..1, colour under fully transparent pixels when premultiplied);
- with an aligned reference: spatial shift and frame offset, PU21-PSNR, per-stop error, colour drift, flicker delta.

``verdict`` is PASS only when highlight information above diffuse white is MEASURED and nothing fails.
"""
from __future__ import annotations

import numpy as np

from . import hdr_log as H
from .interrupt_check import check as _c2c_interrupt_check

LIMITS = {"stops_above_white_min": 1.0, "quantised_levels_max": 300, "plateau_max": 0.2, "highlight_texture_min": 0.02,
          "negative_light_max": 0.001, "exposure_flicker_max": 0.05, "exposure_pumping_max": 0.15,
          "highlight_flicker_max": 0.15, "chroma_flicker_max": 0.002, "discontinuity_stops": 0.5,
          "gamut_ap1_max": 0.001, "alignment_px_max": 0.5}


def _detrend(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float64)
    if v.size < 3:
        return v - v.mean() if v.size else v
    t = np.arange(v.size, dtype=np.float64)
    a, b = np.polyfit(t, v, 1)
    return v - (a * t + b)


def quantised_source(lin: np.ndarray, sample: int = 200_000) -> dict:
    """Distinct values per channel (max over channels) on a sample of pixels. An 8-bit source, however it was
    expanded, has at most 256 per channel."""
    flat = lin.reshape(-1, lin.shape[-1])
    if flat.shape[0] > sample:
        idx = np.random.default_rng(0).choice(flat.shape[0], sample, replace=False)
        flat = flat[idx]
    levels = int(max(np.unique(flat[:, c]).size for c in range(min(3, flat.shape[1]))))
    return {"distinct_levels_per_channel": levels, "pixels_sampled": int(flat.shape[0])}


def highlights(lin: np.ndarray) -> dict:
    """Above diffuse white (Y >= 1): share of pixels, plateau share (pixels at the clip's maximum channel value) and
    texture (median per-frame spatial std of log2 Y inside the above-white area, in stops)."""
    y = H.luminance(lin)
    above = y >= 1.0
    share = float(above.mean())
    if above.sum() < 16:
        return {"share_above_white": share, "plateau_fraction": None, "texture_stops": None}
    mx = lin[..., :3].max(-1)
    top = float(mx[above].max())
    plateau = float((mx[above] >= top * (1 - 1e-3)).mean())
    tex = []
    for t in range(lin.shape[0]):
        a = above[t]
        if a.sum() >= 16:
            tex.append(float(np.log2(np.maximum(y[t][a], 1e-6)).std()))
    return {"share_above_white": share, "plateau_fraction": plateau,
            "texture_stops": float(np.median(tex)) if tex else None, "peak_linear": top}


def negative_light(lin: np.ndarray) -> float:
    return float((lin[..., :3] < -1e-4).any(-1).mean())


def temporal(lin: np.ndarray) -> dict | None:
    if lin.shape[0] < 3:
        return None
    y = H.luminance(lin).reshape(lin.shape[0], -1).astype(np.float64)
    lit = y >= 1e-3
    uv = H.uv_prime(lin).reshape(lin.shape[0], -1, 2).astype(np.float64)
    mu = np.stack([uv[t][lit[t]].mean(0) if lit[t].any() else np.zeros(2) for t in range(lin.shape[0])])
    ly = np.log2(np.maximum(y, 1e-6))
    jumps = np.abs(np.diff(ly, axis=0))
    both = lit[1:] & lit[:-1]
    per = np.array([float(jumps[t][both[t]].mean()) if both[t].any() else 0.0 for t in range(jumps.shape[0])])
    return _temporal_report(y.mean(1), np.percentile(y, 99.9, axis=1), mu, per)


def _temporal_report(mean_y: np.ndarray, hi_y: np.ndarray, mu: np.ndarray, per: np.ndarray) -> dict:
    """The temporal measures from per-frame values: mean Y, 99.9 % Y, mean u'v' and the change from the frame before."""
    hi_st = np.log2(np.maximum(hi_y, 1e-9))
    dm = _detrend(np.log2(np.maximum(mean_y, 1e-9)))
    chroma = float(np.sqrt(_detrend(mu[:, 0]).std() ** 2 + _detrend(mu[:, 1]).std() ** 2))
    return {"exposure_flicker_stops": float(dm.std()), "exposure_pumping_stops": float(np.abs(dm).max()),
            "highlight_flicker_stops": float(_detrend(hi_st).std()), "chroma_flicker_uv": chroma,
            "frame_change_stops": per.round(4).tolist(),
            "discontinuities": [int(i) + 1 for i in np.nonzero(per > LIMITS["discontinuity_stops"])[0]]}


def gamut(lin: np.ndarray) -> dict:
    from mmx_vendor.hdr_curves._primaries import gamut_matrix
    rec2020 = H._apply(gamut_matrix(H.WORKING_GAMUT, "Rec.2020"), lin[..., :3])
    return {"negative_ap1": float((lin[..., :3] < -1e-4).any(-1).mean()),
            "negative_rec2020": float((rec2020 < -1e-4).any(-1).mean())}


def alpha_check(rgb: np.ndarray, alpha: np.ndarray | None, premultiplied: bool) -> dict:
    if alpha is None:
        return {"present": False}
    a = np.asarray(alpha, np.float32)
    finite = bool(np.isfinite(a).all())
    out_of_range = float(((a < -1e-4) | (a > 1 + 1e-4)).mean()) if finite else None
    rep = {"present": True, "finite": finite, "outside_0_1": out_of_range, "premultiplied": bool(premultiplied)}
    if premultiplied and finite:
        clear = a <= 1e-6
        rep["colour_under_transparent"] = float((np.abs(rgb[..., :3][clear]) > 1e-4).any(-1).mean()) \
            if clear.any() else 0.0
    rep["ok"] = finite and (out_of_range or 0) == 0 and rep.get("colour_under_transparent", 0) == 0
    return rep


def _shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Translation of b relative to a (phase correlation, integer + parabolic subpixel)."""
    fa, fb = np.fft.fft2(a - a.mean()), np.fft.fft2(b - b.mean())
    r = fa * np.conj(fb)
    r /= np.maximum(np.abs(r), 1e-12)
    c = np.real(np.fft.ifft2(r))
    i, j = np.unravel_index(int(np.argmax(c)), c.shape)

    def sub(cm, cp, c0):
        d = cm - 2 * c0 + cp
        return 0.0 if abs(d) < 1e-12 else 0.5 * (cm - cp) / d
    h, w = c.shape
    dy = i + sub(c[(i - 1) % h, j], c[(i + 1) % h, j], c[i, j])
    dx = j + sub(c[i, (j - 1) % w], c[i, (j + 1) % w], c[i, j])
    dy = dy - h if dy > h / 2 else dy
    dx = dx - w if dx > w / 2 else dx
    return float(-dy), float(-dx)


def alignment(lin: np.ndarray, ref: np.ndarray, max_lag: int = 3) -> dict:
    """Frame offset (which frame of the reference each frame shows, see _frame_offset) and spatial shift (phase
    correlation of log luminance, median over frames) of the output against the aligned reference."""
    yo, yr = H.luminance(lin), H.luminance(ref)
    n = min(yo.shape[0], yr.shape[0])
    lag = _frame_offset([_small(y) for y in yo[:n]], [_small(y) for y in yr[:n]], max_lag)
    yo, yr = (np.log2(np.maximum(v[:n], 1e-6)).astype(np.float64) for v in (yo, yr))
    return _alignment_report(lag, [_shift(yr[t], yo[t]) for t in range(n)])


def _alignment_report(lag: int | None, shifts: list) -> dict:
    """``lag`` None: the pictures can not tell an offset (a still shot, too few frames). It is then 0 with
    ``frame_offset_measured`` False."""
    dy = float(np.median([s[0] for s in shifts]))
    dx = float(np.median([s[1] for s in shifts]))
    return {"frame_offset": int(lag or 0), "frame_offset_measured": lag is not None, "shift_px": [dx, dy],
            "shift_magnitude_px": float(np.hypot(dx, dy))}


def _small(y: np.ndarray, side: int = 64) -> np.ndarray:
    """Log2 luminance as a small picture (area mean, at most about 2 x ``side`` on a side): enough to recognise a frame."""
    a, b = (max(1, n // side) for n in y.shape)
    y = np.log2(np.maximum(y[:y.shape[0] // a * a, :y.shape[1] // b * b], 1e-3))
    return y.reshape(y.shape[0] // a, a, y.shape[1] // b, b).mean((1, 3)).astype(np.float32)


def _best_lag(a: np.ndarray, b: np.ndarray, max_lag: int, better: float, floor: float) -> int | None:
    """The lag k at which a[t + k] and b[t] change in the same way; None when no lag is clearly the best. The mean over
    time is taken out first: a lasting difference between the clips, or a still background, says nothing about the lag."""
    n, err = len(a), {}
    for k in range(-max_lag, max_lag + 1):
        x, y = a[max(0, k):n + min(0, k)], b[max(0, -k):n - max(0, k)]
        if len(x) >= 3:
            d = x - y
            err[k] = float(((d - d.mean(0)) ** 2).sum() / (d.size - d[0].size))
    if len(err) < 2:
        return None
    best = min(err, key=lambda k: (err[k], abs(k)))
    others = min(e for k, e in err.items() if k != best)
    if best:
        return best if err[0] > floor and err[best] < better * err[0] else None
    return 0 if others > floor and err[0] < better * others else None


def _frame_offset(out: list, ref: list, max_lag: int = 3) -> int | None:
    """From small pictures of every frame: what moves in the picture decides. In a still shot only the brightness over
    time can tell, and only when it follows the reference very closely: grain or a slow ramp fits every lag."""
    a, b = np.stack(out).astype(np.float64), np.stack(ref).astype(np.float64)
    ma, mb = a.mean((1, 2), keepdims=True), b.mean((1, 2), keepdims=True)
    lag = _best_lag(a - ma, b - mb, max_lag, 0.75, 1e-6)
    if lag is None and len(a) > 2 * max_lag + 2:
        lag = _best_lag(ma, mb, max_lag, 0.1, 1e-4)
    return lag


def compare(lin: np.ndarray, ref: np.ndarray, white_nits: float = 100.0) -> dict:
    n = min(lin.shape[0], ref.shape[0])
    lin, ref = lin[:n], ref[:n]
    if lin.shape[1:3] != ref.shape[1:3]:
        raise ValueError(f"output {lin.shape[1:3]} and reference {ref.shape[1:3]} differ in size")
    y = H.luminance(ref)
    duv = np.linalg.norm(H.uv_prime(lin) - H.uv_prime(ref), axis=-1)
    lit, shadow, hi = y >= 1e-3, (y >= 1e-3) & (y < 0.0036), y >= 1.0
    to, tr = temporal(lin), temporal(ref)
    rep = {"frames_compared": int(n), "pu21_psnr": H.pu21_psnr(lin, ref, white_nits),
           "per_stop_error": H.per_stop_error(lin, ref),
           "highlight_error_stops": H.region_error(lin, ref, 1.0, np.inf) if hasattr(H, "region_error") else None,
           "delta_uv_mean": float(duv[lit].mean()) if lit.any() else None,
           "delta_uv_shadows": float(duv[shadow].mean()) if shadow.sum() >= 16 else None,
           "delta_uv_highlights": float(duv[hi].mean()) if hi.sum() >= 16 else None,
           "stops_above_white_reference": H.stops_above_white(ref), "alignment": alignment(lin, ref)}
    if to and tr:
        rep["flicker_added_stops"] = to["exposure_flicker_stops"] - tr["exposure_flicker_stops"]
    return rep


def run(lin: np.ndarray, *, alpha: np.ndarray | None = None, premultiplied: bool = False,
        ref: np.ndarray | None = None, log_codes: np.ndarray | None = None, code: str | None = None,
        white_nits: float = 100.0) -> dict:
    lin = np.asarray(lin, np.float32)
    per_frame = [H.stops_above_white(f[None]) for f in lin]
    rep = {"frames": int(lin.shape[0]), "size": [int(lin.shape[2]), int(lin.shape[1])],
           "stops_above_white": float(np.median(per_frame)), "highlights": highlights(lin),
           "quantised": quantised_source(lin), "negative_light": negative_light(lin), "temporal": temporal(lin),
           "gamut": gamut(lin), "alpha": alpha_check(lin, alpha, premultiplied)}
    if log_codes is not None and code:
        rep["footroom_violations"] = H.footroom_fraction(log_codes, code)
    if ref is not None:
        rep["reference"] = compare(lin, np.asarray(ref, np.float32), white_nits)
    rep["verdict"] = verdict(rep)
    return rep


# ---- one frame in memory at a time (H3 QC) -----------------------------------------------------------------------------
LEVEL_SAMPLE, FRAME_SAMPLE = 200_000, 20_000  # pixels for the count of distinct values: the whole clip / one frame
LIGHT_MIN = 1.1                              # less is overshoot of a resize or a VAE, not light above white
GAMUT_NAMES = {"rec709": "sRGB / Rec.709", "rec2020": "Rec.2020", "acescg": H.WORKING_GAMUT}


def _clusters(v: np.ndarray, pixel_max: np.ndarray, tol: float = 1e-5) -> tuple[int, int]:
    """(distinct values, samples that do not hold the most common one). Neighbours closer than ``tol`` (relative) are one
    value: a float matrix adds such noise, as large as the rounding of the brightest channel of the SAME pixel. A lamp
    elsewhere in the picture does not make the other values coarser."""
    if not v.size:
        return 0, 0
    order = np.argsort(v)
    v, floor = v[order].astype(np.float64), 3e-2 * pixel_max[order].astype(np.float64)
    size = np.maximum(np.abs(v), floor)
    cuts = np.flatnonzero(np.diff(v) > tol * np.maximum(size[1:], size[:-1]))
    edges = np.concatenate([[-1], cuts, [v.size - 1]])
    return int(cuts.size) + 1, int(v.size - np.diff(edges).max())


def _convert(rgb: np.ndarray, src: str, dst: str) -> np.ndarray:
    from mmx_vendor.hdr_curves._primaries import gamut_matrix
    return rgb if src == dst else H._apply(gamut_matrix(GAMUT_NAMES[src], GAMUT_NAMES[dst]), rgb)


def source_levels(sample: np.ndarray, gamut_name: str) -> dict[str, int]:
    """Distinct values per channel (max over channels) of a pixel sample [N, 3], counted in every gamut. A gamut matrix
    mixes three 8-bit channels into very many values, so an 8-bit picture shows its ~256 steps only in the gamut it was
    made in: the SMALLEST count is the one that tells."""
    return {g: n for g, (n, _) in _levels(sample, gamut_name).items()}


def _levels(sample: np.ndarray, gamut_name: str) -> dict[str, tuple[int, int]]:
    out = {}
    for g in GAMUT_NAMES:
        c = _convert(sample, gamut_name, g)
        top = np.abs(c).max(-1)
        out[g] = max(_clusters(c[:, k], top) for k in range(3))
    return out


def _frame_levels(sample: np.ndarray, gamut_name: str) -> int | None:
    """Distinct values in one frame. None when too little of it differs from the most common value to tell (small lights
    on black)."""
    n, other = min(_levels(sample, gamut_name).values())
    return n if other >= 4 * max(n, 1) or n > LIMITS["quantised_levels_max"] else None


def _plateau(values: np.ndarray, step: float) -> float:
    """Number of ``values`` that sit at one level with almost nothing brighter. ``step``: what counts as the same level
    (+- 1.5 steps, so light grain does not hide it). Up to 1 % of the values may be brighter than about 2 %: one lamp does
    not hide a clipped picture."""
    b = np.round(values / step).astype(np.int64)
    count = np.bincount(b - b.min(), minlength=3)
    near = np.convolve(count, np.ones(3, np.int64), "same")
    brighter = count.sum() - np.cumsum(count)[np.minimum(np.arange(count.size) + 10, count.size - 1)]
    return float(near[brighter <= 0.01 * count.sum()].max())


def _blocks(x: np.ndarray, side: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """(mean, its uncertainty from the grain inside) of every ``side`` x ``side`` block of [H, W, C]."""
    a, b = (min(side, n) for n in x.shape[:2])
    h, w = x.shape[0] // a, x.shape[1] // b
    t = x[:h * a, :w * b].reshape(h, a, w, b, -1).astype(np.float64)
    return t.mean((1, 3)), t.std((1, 3)) / np.sqrt(a * b)


class _Temporal:
    """temporal() from frames that arrive one by one."""

    def __init__(self):
        self.mean, self.hi, self.mu, self.per, self._last = [], [], [], [], None

    def take_frame(self, frame: np.ndarray, y: np.ndarray) -> None:
        y = y.reshape(-1).astype(np.float64)
        lit = y >= 1e-3
        uv = H.uv_prime(frame).reshape(-1, 2).astype(np.float64)
        ly = np.log2(np.maximum(y, 1e-6))
        self.mean.append(y.mean())
        self.hi.append(np.percentile(y, 99.9))
        self.mu.append(uv[lit].mean(0) if lit.any() else np.zeros(2))
        if self._last is not None:
            both = lit & self._last[1]
            self.per.append(float(np.abs(ly - self._last[0])[both].mean()) if both.any() else 0.0)
        self._last = (ly, lit)

    def report(self, n: int) -> dict | None:
        if n < 3:
            return None
        return _temporal_report(np.array(self.mean[:n]), np.array(self.hi[:n]), np.stack(self.mu[:n]),
                                np.array(self.per[:n - 1]))


class _Compare:
    """compare() from pairs of frames that arrive one by one."""

    def __init__(self, n: int, pixels: int, white_nits: float):
        self.n, self.white, self.sums, self.shifts = n, white_nits, {}, []
        self.mse, self.out_small, self.ref_small, self.ref_t = 0.0, [], [], _Temporal()
        # the 99.9 % level of the whole reference, exactly: only its brightest values are kept
        self.pos = 0.999 * (n * pixels - 1)
        self.keep, self.top = n * pixels - int(self.pos), np.zeros(0, np.float32)

    def _add(self, key: str, values: np.ndarray) -> None:
        s, c = self.sums.get(key, (0.0, 0))
        self.sums[key] = (s + float(values.sum(dtype=np.float64)), c + int(values.size))

    def _mean(self, key: str, least: int = 1) -> float | None:
        s, c = self.sums.get(key, (0.0, 0))
        return s / c if c >= least else None

    def take_frame(self, lin: np.ndarray, y: np.ndarray, ref: np.ndarray) -> None:
        if lin.shape != ref.shape:
            raise ValueError(f"output {lin.shape[:2]} and reference {ref.shape[:2]} differ in size")
        yr = H.luminance(ref)
        a, b = (H.pu21_encode(np.asarray(x, np.float64) * self.white) for x in (lin, ref))
        self.mse += float(np.mean((a - b) ** 2)) / self.n
        err = np.abs(np.log2(np.maximum(y, 1e-6) / np.maximum(yr, 1e-6)))
        band = np.floor(np.log2(np.maximum(yr, 1e-12) / 0.18))
        for s in range(-8, 9):
            self._add(f"{s:+d}", err[(yr > 1e-6) & (band == s)])
        hi, lit = yr >= 1.0, yr >= 1e-3
        duv = np.linalg.norm(H.uv_prime(lin) - H.uv_prime(ref), axis=-1)
        self._add("highlight", err[hi])
        self._add("uv", duv[lit])
        self._add("uv_shadows", duv[lit & (yr < 0.0036)])
        self._add("uv_highlights", duv[hi])
        top = np.concatenate([self.top, yr.reshape(-1)])
        self.top = np.partition(top, top.size - self.keep)[-self.keep:] if top.size > self.keep else top
        lo, lr = (np.log2(np.maximum(v, 1e-6)).astype(np.float64) for v in (y, yr))
        self.out_small.append(_small(y))
        self.ref_small.append(_small(yr))
        self.shifts.append(_shift(lr, lo))
        self.ref_t.take_frame(ref, yr)

    def report(self, out_t: _Temporal, total: int, total_ref: int) -> dict:
        top = np.sort(self.top).astype(np.float64)
        level = top[0] + (top[min(1, top.size - 1)] - top[0]) * (self.pos - int(self.pos))
        rep = {"frames_compared": self.n,
               "pu21_psnr": float("inf") if self.mse == 0 else float(10.0 * np.log10(H._PU21_PEAK ** 2 / self.mse)),
               "per_stop_error": {k: v for k, v in ((f"{s:+d}", self._mean(f"{s:+d}", 16)) for s in range(-8, 9))
                                  if v is not None},
               "highlight_error_stops": self._mean("highlight", 16), "delta_uv_mean": self._mean("uv"),
               "delta_uv_shadows": self._mean("uv_shadows", 16), "delta_uv_highlights": self._mean("uv_highlights", 16),
               "stops_above_white_reference": float(np.log2(max(level, 1e-6))),
               "alignment": _alignment_report(_frame_offset(self.out_small, self.ref_small), self.shifts)}
        to, tr = out_t.report(self.n), self.ref_t.report(self.n)
        if to and tr:
            rep["flicker_added_stops"] = to["exposure_flicker_stops"] - tr["exposure_flicker_stops"]
        return rep


def run_stream(read_frame, n: int, *, gamut_name: str = "acescg", read_codes=None, footroom=None, read_ref=None,
               n_ref: int = 0, white_nits: float = 100.0, progress=None) -> dict:
    """``run`` for clips of any length, with one frame (and the one before it) in memory.

    ``read_frame(i)`` -> frame i as scene-linear [H, W, 3] in ``gamut_name``. ``read_codes(i)`` -> its log codes and
    ``footroom(codes)`` -> share below the black code (None = the curve has none). ``read_ref(i)`` -> the true HDR frame,
    in the same gamut. Every pixel is measured; only the count of distinct source values uses a sample (its size is in the
    report). ``progress()`` is called once per frame.

    What differs from ``run``, because its rule was wrong on real clips:
    - distinct values are counted in every gamut (see source_levels) and also in every frame on its own: a fade or a
      deflicker gives each frame of an 8-bit picture its own set of steps;
    - the plateau is looked for in every frame and every gamut (and in the log codes): see _plateau;
    - light above white counts when any frame holds it (``light``), not when most frames do;
    - a negative area is a block that lies below zero by more than its own grain explains: read noise around black is not."""
    if n < 1:
        raise ValueError("the clip has no frames")
    above_n, px_n, tex, per_frame, reach, peak = 0, 0, [], [], [], -np.inf
    neg = neg2020 = neg_area = bad = 0.0
    foot, samples, grid = [], [], read_codes is not None
    flat_n = dict.fromkeys([*GAMUT_NAMES, *(["codes"] if read_codes else [])], 0.0)
    temp, comp, rng = _Temporal(), None, np.random.default_rng(0)
    size, dark, lit, few, counted = None, [], [], [], []

    for i in range(n):
        _c2c_interrupt_check()  # L9.525 Stop button
        src = np.asarray(read_frame(i), np.float32)[..., :3]
        ok = np.isfinite(src).all(-1)
        if not ok.all():                                        # broken pixels: counted, then measured as 0
            src = np.where(ok[..., None], src, np.float32(0))
        bad += float(1.0 - ok.mean()) / n
        lin = _convert(src, gamut_name, "acescg")
        codes = None if read_codes is None else np.nan_to_num(np.asarray(read_codes(i), np.float32)[..., :3])
        size = size or [int(lin.shape[1]), int(lin.shape[0])]
        y = H.luminance(lin)
        above = y >= 1.0
        count = int(above.sum())
        above_n, px_n = above_n + count, px_n + y.size
        if count:
            hot = src[above]
            peak = max(peak, float(hot.max()))
            if count >= 16:
                tex.append(float(np.log2(np.maximum(y[above], 1e-6)).std()))
                for g in GAMUT_NAMES:
                    top = _convert(hot, gamut_name, g).max(-1)
                    flat_n[g] += _plateau(np.log2(np.maximum(top, 1e-6)), np.log2(1.002))
                if codes is not None:
                    flat_n["codes"] += _plateau(codes[above].max(-1), 4e-4)     # about 0.2 % of light in a log code
        if int((y > 1.001).sum()) < 1e-4 * y.size:              # clipped at 1.0 is not light above white
            dark.append(i)
        if int((y > LIGHT_MIN).sum()) >= 1e-4 * y.size:
            lit.append(i)
        p999, p9999 = (float(np.log2(max(float(p), 1e-6))) for p in np.percentile(y, [99.9, 99.99]))
        per_frame.append(p999)
        reach.append(p9999)
        g = gamut(lin[None])
        neg, neg2020 = neg + g["negative_ap1"] / n, neg2020 + g["negative_rec2020"] / n
        mean, grain = _blocks(lin)
        neg_area += float((mean < -np.maximum(1e-3, 4 * grain)).any(-1).mean()) / n
        temp.take_frame(lin, y)
        flat, want = src.reshape(-1, 3), max(FRAME_SAMPLE, int(np.ceil(LEVEL_SAMPLE / n)))
        pick = np.arange(flat.shape[0]) if flat.shape[0] <= want else rng.choice(flat.shape[0], want, replace=False)
        if lit and lit[-1] == i:
            levels = _frame_levels(flat[pick], gamut_name)
            if levels is not None:
                counted.append(levels)
                if levels <= LIMITS["quantised_levels_max"]:
                    few.append(i)
        samples.append(flat[pick[:int(np.ceil(LEVEL_SAMPLE / n))]] if flat.shape[0] > want else
                       flat[rng.permutation(flat.shape[0])[:int(np.ceil(LEVEL_SAMPLE / n))]])
        if codes is not None:
            if footroom:
                mean, grain = _blocks(codes)
                f = footroom((mean + 4 * grain).astype(np.float32))
                if f is not None:
                    foot.append(f)
            c = codes.reshape(-1, 3)[pick] * 255.0
            grid = grid and bool((np.abs(c - np.round(c)) < 1e-3).all())
        if read_ref is not None and i < min(n, n_ref):
            comp = comp or _Compare(min(n, n_ref), y.size, white_nits)
            comp.take_frame(lin, y, _convert(np.asarray(read_ref(i), np.float32)[..., :3], gamut_name, "acescg"))
        if progress:
            progress()
    sample = np.concatenate(samples)
    levels = source_levels(sample, gamut_name)
    distinct = min(levels.values())
    if few and 2 * len(few) >= len(counted):
        distinct = min(distinct, int(np.median(counted)))
    hl = {"share_above_white": above_n / px_n, "plateau_fraction": None, "texture_stops": None}
    if above_n >= 16:
        hl.update(plateau_fraction=max(flat_n.values()) / above_n, texture_stops=float(np.median(tex)) if tex else None,
                  peak_linear=peak)
    rep = {"frames": n, "size": size, "stops_above_white": float(np.median(per_frame)), "highlights": hl,
           "light": {"frames_with_light": len(lit), "reach_stops": max(reach)}, "frames_without_light": dark,
           "quantised": {"distinct_levels_per_channel": distinct, "levels_in_each_gamut": levels,
                         "frames_with_few_values": few, "pixels_sampled": int(sample.shape[0]),
                         **({"codes_on_8bit_grid": grid} if read_codes else {})},
           "negative_light": neg, "negative_areas": neg_area, "non_finite": bad, "temporal": temp.report(n),
           "gamut": {"negative_ap1": neg, "negative_rec2020": neg2020}, "alpha": {"present": False}}
    if foot:
        rep["footroom_violations"] = float(np.mean(foot))
    if comp is not None:
        rep["reference"] = comp.report(temp, n, n_ref)
    rep["verdict"] = verdict(rep)
    return rep


def verdict(rep: dict, lim: dict | None = None) -> dict:
    lim = dict(LIMITS, **(lim or {}))
    fail, check, info = [], [], []
    hl = rep["highlights"]
    light = rep.get("light")                     # only from run_stream
    if light is None:
        if rep["stops_above_white"] < lim["stops_above_white_min"] or hl["share_above_white"] < 1e-4:
            fail.append(f"no highlight range: {rep['stops_above_white']:+.2f} stops above diffuse white")
    elif not light["frames_with_light"]:
        fail.append(f"no highlight range: {light['reach_stops']:+.2f} stops above diffuse white at most")
    elif light["reach_stops"] < lim["stops_above_white_min"]:
        check.append(f"little range above white: {light['reach_stops']:+.2f} stops at most")
    q = rep["quantised"]
    if q["distinct_levels_per_channel"] <= lim["quantised_levels_max"]:
        fail.append(f"quantised source: only {q['distinct_levels_per_channel']} distinct values per "
                    "channel (an 8-bit picture in a deeper file)")
    elif q.get("frames_with_few_values"):
        check.append(f"{len(q['frames_with_few_values'])} frames look like an 8-bit picture in a deeper file, first "
                     f"{q['frames_with_few_values'][0]}")
    if hl["plateau_fraction"] is not None and hl["plateau_fraction"] > lim["plateau_max"]:
        fail.append(f"clipped highlights: {hl['plateau_fraction']:.0%} of above-white pixels sit at one level")
    if hl["texture_stops"] is not None and hl["texture_stops"] < lim["highlight_texture_min"]:
        fail.append(f"no highlight detail: {hl['texture_stops']:.3f} stops of variation above white (a numeric "
                    "maximum, not highlight information)")
    if rep["quantised"].get("codes_on_8bit_grid"):
        fail.append("quantised source: every log code sits on an 8-bit step (an 8-bit picture in a deeper file)")
    if rep.get("non_finite"):
        fail.append(f"broken values: {rep['non_finite']:.2%} of pixels are NaN or infinite")
    negative = rep.get("negative_areas", rep["negative_light"])
    if negative > lim["negative_light_max"]:
        fail.append(f"negative light: {negative:.2%} of {'the picture' if 'negative_areas' in rep else 'pixels'} below zero")
    elif rep["negative_light"] > lim["negative_light_max"]:
        info.append(f"{rep['negative_light']:.2%} of pixels lie just below zero, as the noise of a camera around black does. "
                    "That is not counted as a fault.")
    fr = rep.get("footroom_violations")
    if fr is not None and fr > 0.01:
        fail.append(f"footroom: {fr:.2%} of log values below the black code (fake HDR)")
    t = rep["temporal"]
    if t:
        for k, lk, word in (("exposure_flicker_stops", "exposure_flicker_max", "exposure flicker"),
                            ("exposure_pumping_stops", "exposure_pumping_max", "exposure pumping"),
                            ("highlight_flicker_stops", "highlight_flicker_max", "highlight flicker"),
                            ("chroma_flicker_uv", "chroma_flicker_max", "chroma instability")):
            if t[k] > lim[lk]:
                check.append(f"{word}: {t[k]:.4f} (> {lim[lk]})")
        if t["discontinuities"]:
            check.append(f"temporal discontinuities at frames {t['discontinuities'][:8]}")
    else:
        info.append("single frame: temporal checks need video")
    if min(rep["gamut"]["negative_ap1"], negative) > lim["gamut_ap1_max"]:
        check.append(f"gamut excursions: {rep['gamut']['negative_ap1']:.2%} of pixels outside ACEScg")
    a = rep["alpha"]
    if a.get("present") and not a.get("ok"):
        fail.append("alpha corrupted: " + ", ".join(k for k in ("finite", "outside_0_1", "colour_under_transparent")
                                                     if (k == "finite" and not a.get(k)) or (k != "finite" and a.get(k))))
    r = rep.get("reference")
    if r:
        al = r["alignment"]
        if al["frame_offset"] != 0 or al["shift_magnitude_px"] > lim["alignment_px_max"]:
            fail.append(f"misaligned with the reference: frame offset {al['frame_offset']}, shift "
                        f"{al['shift_magnitude_px']:.2f} px")
        info.append(f"PU21-PSNR {r['pu21_psnr']:.2f} dB vs the reference")
    status = "FAIL" if fail else ("CHECK" if check else "PASS")
    return {"status": status, "fail": fail, "check": check, "info": info,
            "meaning": "PASS = measured highlight information above diffuse white and no failed check; the file format "
                       "alone never passes"}
