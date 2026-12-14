"""Mouth-motion metrics from 68-point landmarks (ledger L8.27, ORDERS s13 A12 s1.3).

Pure NumPy utility, no node wiring. Uses the iBUG/dlib 68-point layout:
mouth corners 48/54 (outer) and 60/64 (inner); inner lips 61-63 (upper)
and 65-67 (lower, 67 opposite 61, 66 opposite 62, 65 opposite 63).

* ``mouth_open_ratio``   per-frame inner-lip gap / mouth width.
* ``mouth_events``       open/close event frames with hysteresis.
* ``compare_mouth_tracks`` source vs output: Pearson correlation, best lag
  (frames, positive = output lags source) and open-event F1 with tolerance.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

_UPPER_INNER = (61, 62, 63)
_LOWER_INNER = (67, 66, 65)
_CORNER_L, _CORNER_R = 48, 54


def _as_landmarks(landmarks) -> np.ndarray:
    arr = np.asarray(landmarks, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3 or arr.shape[1] != 68 or arr.shape[2] < 2:
        raise ValueError(f"expected (T, 68, 2+) landmarks, got {arr.shape}")
    return arr[..., :2]


def mouth_open_ratio(landmarks, eps: float = 1e-6) -> np.ndarray:
    """Per-frame mouth-open ratio, shape (T,).

    Mean inner-lip vertical distance over outer mouth width (48-54). Frames
    with non-finite landmarks or a degenerate width give NaN.
    """
    lm = _as_landmarks(landmarks)
    up = lm[:, list(_UPPER_INNER)]
    lo = lm[:, list(_LOWER_INNER)]
    gap = np.linalg.norm(up - lo, axis=-1).mean(axis=1)
    width = np.linalg.norm(lm[:, _CORNER_R] - lm[:, _CORNER_L], axis=-1)
    out = np.full(lm.shape[0], np.nan)
    ok = np.isfinite(gap) & np.isfinite(width) & (width > eps)
    out[ok] = gap[ok] / width[ok]
    return out


def _fill_nan(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).copy()
    bad = ~np.isfinite(x)
    if bad.all():
        return np.zeros_like(x)
    if bad.any():
        idx = np.arange(x.size)
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def mouth_events(ratio: Sequence[float], open_thresh: float = 0.15,
                 close_thresh: Optional[float] = None,
                 min_frames: int = 1) -> Dict[str, List[int]]:
    """Open/close event frames from a ratio track, with hysteresis.

    An ``open`` event is the first frame at/above ``open_thresh``; the
    matching ``close`` is the first later frame below ``close_thresh``
    (default 0.8 * open_thresh). Open segments shorter than ``min_frames``
    are dropped. Returns {"open": [...], "close": [...], "segments": [[s, e), ...]}.
    """
    r = _fill_nan(ratio)
    close_thresh = open_thresh * 0.8 if close_thresh is None else close_thresh
    if close_thresh > open_thresh:
        raise ValueError("close_thresh must be <= open_thresh")
    opens, closes, segs = [], [], []
    is_open, start = False, 0
    for i, v in enumerate(r):
        if not is_open and v >= open_thresh:
            is_open, start = True, i
        elif is_open and v < close_thresh:
            is_open = False
            if i - start >= min_frames:
                segs.append([start, i])
    if is_open and r.size - start >= min_frames:
        segs.append([start, int(r.size)])
    for s, e in segs:
        opens.append(int(s))
        if e < r.size:
            closes.append(int(e))
    return {"open": opens, "close": closes, "segments": segs}


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def best_lag(src: Sequence[float], out: Sequence[float], max_lag: int = 12):
    """Lag (frames) maximising correlation; positive = ``out`` lags ``src``."""
    a, b = _fill_nan(src), _fill_nan(out)
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    best, best_c = 0, -np.inf
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            x, y = a[: n - lag], b[lag:]
        else:
            x, y = a[-lag:], b[: n + lag]
        if x.size < 2:
            continue
        c = _pearson(x, y)
        if np.isfinite(c) and (c > best_c + 1e-12 or
                               (abs(c - best_c) <= 1e-12 and abs(lag) < abs(best))):
            best, best_c = lag, c
    return int(best), (float(best_c) if np.isfinite(best_c) else float("nan"))


def event_f1(ref: Sequence[int], pred: Sequence[int], tolerance: int = 2) -> Dict[str, float]:
    """Greedy one-to-one matching of event frames within +-tolerance."""
    ref, pred = sorted(int(v) for v in ref), sorted(int(v) for v in pred)
    if not ref and not pred:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "matched": 0}
    used = [False] * len(pred)
    tp = 0
    for r in ref:
        best_j, best_d = -1, tolerance + 1
        for j, p in enumerate(pred):
            d = abs(p - r)
            if not used[j] and d <= tolerance and d < best_d:
                best_j, best_d = j, d
        if best_j >= 0:
            used[best_j] = True
            tp += 1
    prec = tp / len(pred) if pred else 0.0
    rec = tp / len(ref) if ref else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "matched": tp}


def compare_mouth_tracks(src, out, *, from_landmarks: bool = False,
                         max_lag: int = 12, open_thresh: float = 0.15,
                         close_thresh: Optional[float] = None,
                         tolerance: int = 2, min_frames: int = 1) -> Dict[str, object]:
    """Compare source vs output mouth tracks (ratios, or landmarks if
    ``from_landmarks``). Tracks are truncated to the shorter length."""
    if from_landmarks:
        src, out = mouth_open_ratio(src), mouth_open_ratio(out)
    a, b = _fill_nan(src), _fill_nan(out)
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    lag, lag_c = best_lag(a, b, max_lag=max_lag)
    ev_a = mouth_events(a, open_thresh, close_thresh, min_frames)
    ev_b = mouth_events(b, open_thresh, close_thresh, min_frames)
    return {
        "frames": int(n),
        "correlation": _pearson(a, b),
        "lag_frames": lag,
        "lag_correlation": lag_c,
        "mae": float(np.abs(a - b).mean()) if n else float("nan"),
        "open_f1": event_f1(ev_a["open"], ev_b["open"], tolerance),
        "close_f1": event_f1(ev_a["close"], ev_b["close"], tolerance),
        "source_events": ev_a,
        "output_events": ev_b,
    }


__all__ = ["mouth_open_ratio", "mouth_events", "best_lag", "event_f1",
           "compare_mouth_tracks"]
