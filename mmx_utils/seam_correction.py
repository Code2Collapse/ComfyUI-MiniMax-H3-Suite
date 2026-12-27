# PORTED FROM: https://github.com/supElement/ComfyUI_MinimaxH3_AutoContext@bfa7ac3 seam_correction.py
# (Apache-2.0, see THIRD_PARTY_LICENSES/ComfyUI_MinimaxH3_AutoContext-LICENSE.txt). Engine kept as it is; changed here:
# PySceneDetect is imported lazily and is optional (missing -> the module's own step detection), messages go to a
# report (English line of the bilingual originals) instead of stdout, and the ComfyUI node lives in
# mmx_nodes/seam_correction.py.
"""Seam correction for long H3 videos made of segments: per-segment exposure / colour alignment (affine or MKL) at
the seams, optional seam-local optical-flow warp + blend, flash-frame repair; real shot cuts are left alone.
(Upstream docstring, translated: two-level architecture - colour / exposure alignment from statistics or MKL, then a
seam-local optical-flow warp and blend. Shot detection by PySceneDetect, CPU only.)"""

from mmx_utils.interrupt_check import check as _c2c_check_interrupt
import gc  # noqa: F401
import os
import tempfile
import time
import traceback  # noqa: F401

import numpy as np
import torch
import torch.nn.functional as F

from .color_space import is_scene_linear, limit_new_values

REPORT: list = []


def _say(*parts, **_kw):
    """Collect a message for the node report: the English line of the upstream's bilingual messages."""
    text = " ".join(str(p) for p in parts)
    REPORT.append(text.splitlines()[0].replace("[H3-Seam] ", "") if text else "")


from typing import List, Optional, Tuple


# ---------- 常量 ----------
_LONG_SIDE = 320
_STAT_LONG_SIDE = 256
_LUMA_W = (0.2126, 0.7152, 0.0722)

_STAT_MAX_PIXELS = 400_000
_STAT_MAX_FRAMES = 12
_STAT_BLOCK = 16
_APPLY_BLOCK = 8

_CLIP_LO = 1.0 / 255.0
_CLIP_HI = 254.0 / 255.0

_GAIN_MIN = 0.40
_GAIN_MAX = 2.50
_OFFSET_MAX = 0.12

_HIST_BINS = 32
_CUT_TOL = 2
_CUT_MIN_GAP = 4

_WARMUP_MIN = 0.005
_WARMUP_MAX = 2

_DESPIKE_MIN = 0.004

_RAMP_STRENGTH = 1.0  # the ramp has to reach the target: at 0.7 the presets low / medium left a third more step
_RAMP_MIN_DEV = 0.0005

_HL_LO = 0.70
_HL_HI = 1.0

# ---------- 工具函数 ----------
def _work_device(images, use_gpu):
    if use_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return images.device

def _downsample_rgb(frames, long_side=_LONG_SIDE, is_hdr=None):
    rgb = frames[..., :3]
    if is_hdr is False:  # None: not clamped. Deciding per block of frames would make a false step in the statistics.
        rgb = rgb.clamp(0.0, 1.0)
    rgb = rgb.permute(0, 3, 1, 2)
    h, w = rgb.shape[-2:]
    scale = min(1.0, long_side / float(max(h, w)))
    if scale < 1.0:
        rgb = F.interpolate(
            rgb,
            scale_factor=scale,
            mode="bilinear",
            align_corners=False,
        )
    return rgb.permute(0, 2, 3, 1)

def _luma(frames):
    w = frames.new_tensor(_LUMA_W)
    return torch.sum(frames[..., :3] * w, dim=-1)

def _segments_from_boundaries(n_frames, boundaries):
    edges = [0] + [int(b) for b in boundaries] + [int(n_frames)]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]

@torch.no_grad()
def _frame_stats(images, device):
    n = images.shape[0]
    rows = []
    for s in range(0, n, _STAT_BLOCK):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        e = min(s + _STAT_BLOCK, n)
        small = _downsample_rgb(images[s:e].to(device), _STAT_LONG_SIDE)
        k = small.shape[0]
        flat = small.reshape(k, -1, 3).float()
        y = torch.sum(flat * flat.new_tensor(_LUMA_W), dim=-1)
        m = y.shape[1]
        lo = int(m * 0.05)
        hi = max(lo + 1, int(m * 0.95))
        order = y.argsort(dim=1)[:, lo:hi]
        trimmed = torch.gather(
            flat, 1, order.unsqueeze(-1).expand(-1, -1, 3)
        )
        rows.append(
            torch.cat(
                [trimmed.mean(dim=1), y.median(dim=1).values.unsqueeze(-1)],
                dim=1,
            ).cpu()
        )
    return torch.cat(rows, dim=0).float()

def _refine_boundary(stats, t0, radius, n):
    lo = max(1, int(t0) - radius)
    hi = min(int(n), int(t0) + radius + 1)
    if hi <= lo:
        return int(t0)
    best_t, best_v = int(t0), -1.0
    for t in range(lo, hi):
        v = float((stats[t] - stats[t - 1]).abs().sum())
        if v > best_v:
            best_v, best_t = v, t
    return best_t

def _detect_step_boundaries(stats, window, z_thresh, min_gap, warmup=_WARMUP_MAX):
    n = stats.shape[0]
    k = max(2, int(window))
    warmup = max(0, int(warmup))
    if n < 2 * k + warmup + 2:
        return [], None
    raw = torch.zeros(n, dtype=torch.float32)
    for t in range(k, n - k - warmup + 1):
        left = stats[t - k:t].median(dim=0).values
        right = stats[t + warmup:t + warmup + k].median(dim=0).values
        raw[t] = float((right - left).abs().sum())
    valid = raw[k:n - k - warmup + 1]
    med = valid.median()
    mad = (valid - med).abs().median().clamp_min(1e-6)
    z = (raw - med) / (1.4826 * mad)
    cands = []
    for t in range(k, n - k - warmup + 1):
        if float(z[t]) < z_thresh:
            continue
        if t - 1 >= 0 and raw[t] < raw[t - 1]:
            continue
        if t + 1 < n and raw[t] < raw[t + 1]:
            continue
        cands.append((float(z[t]), int(t)))
    cands.sort(reverse=True)
    accepted = []
    for zv, t in cands:
        if all(abs(t - a) >= min_gap for a in accepted):
            accepted.append(_refine_boundary(stats, t, max(2, k // 2), n))
    return sorted(set(accepted)), z

@torch.no_grad()
def _sample_window_pixels(images, start, end, device):
    start = max(0, int(start))
    end = min(int(images.shape[0]), int(end))
    if end - start <= 0:
        return None
    idxs = list(range(start, end))
    if len(idxs) > _STAT_MAX_FRAMES:
        step = (len(idxs) - 1) / float(_STAT_MAX_FRAMES - 1)
        idxs = sorted({start + int(round(i * step))
                       for i in range(_STAT_MAX_FRAMES)})
    small = _downsample_rgb(images[idxs].to(device), _STAT_LONG_SIDE)
    flat = small.reshape(-1, 3).float()
    y = torch.sum(flat * flat.new_tensor(_LUMA_W), dim=-1)
    is_hdr = float(flat.max().item()) > 1.01 or float(flat.min().item()) < -1e-3
    mask = (y > _CLIP_LO) if is_hdr else ((y > _CLIP_LO) & (y < _CLIP_HI))
    if int(mask.sum()) >= 2000:
        flat = flat[mask]
    n_pixels = flat.shape[0]
    if n_pixels > _STAT_MAX_PIXELS:
        step = n_pixels / _STAT_MAX_PIXELS
        idxs = torch.arange(0, n_pixels, step, device=flat.device).long()
        flat = flat[idxs[:_STAT_MAX_PIXELS]]
    if flat.shape[0] < 16:
        return None
    return flat

def _spd_pow(mat, power):
    w, v = torch.linalg.eigh(mat)
    w = w.clamp_min(1e-12).pow(power)
    return (v * w.unsqueeze(0)) @ v.transpose(-1, -2)

def _mkl_transform(src, dst, eps=1e-6):
    src = src.double()
    dst = dst.double()
    mx = src.mean(dim=0)
    my = dst.mean(dim=0)
    eye = torch.eye(3, dtype=src.dtype, device=src.device)
    cx = torch.cov(src.transpose(0, 1)) + eps * eye
    cy = torch.cov(dst.transpose(0, 1)) + eps * eye
    cx_h = _spd_pow(cx, 0.5)
    cx_ih = _spd_pow(cx, -0.5)
    mid = _spd_pow(cx_h @ cy @ cx_h, 0.5)
    a = cx_ih @ mid @ cx_ih
    b = my - a @ mx
    return a, b

def _affine_transform(src, dst):
    src = src.double()
    dst = dst.double()
    q = src.new_tensor([0.05, 0.5, 0.95])
    sq = torch.quantile(src, q, dim=0)
    dq = torch.quantile(dst, q, dim=0)
    span_s = (sq[2] - sq[0]).clamp_min(1e-4)
    span_d = (dq[2] - dq[0]).clamp_min(1e-4)
    gain = (span_d / span_s).clamp(0.2, 5.0)
    offset = dq[1] - gain * sq[1]
    return torch.diag(gain), offset

def _guard_transform(a, b, src, dst):
    diag = torch.tensor([float(a[i, i]) for i in range(3)])
    off = torch.tensor([float(b[i]) for i in range(3)])
    ok = (
        bool((diag > _GAIN_MIN).all())
        and bool((diag < _GAIN_MAX).all())
        and bool((off.abs() < _OFFSET_MAX).all())
    )
    if ok:
        return a, b, None
    ms = src.double().median(dim=0).values.clamp_min(1e-4)
    md = dst.double().median(dim=0).values
    gain = (md / ms).clamp(_GAIN_MIN, _GAIN_MAX)
    diag_s = [round(float(v), 3) for v in diag]
    off_s = [round(float(v), 3) for v in off]
    gain_s = [round(float(v), 3) for v in gain]
    warn = (
        f"transform too aggressive (gain={diag_s}, offset={off_s}) "
        f"-> falling back to pure gain {gain_s}"
        f" / 变换过激 (gain={diag_s}, offset={off_s}) "
        f"-> 退回纯增益 {gain_s}"
    )
    return (
        torch.diag(gain),
        torch.zeros(3, dtype=gain.dtype, device=gain.device),
        warn,
    )

def _blend_toward_identity(a, b, strength):
    if strength >= 1.0:
        return a, b
    eye = torch.eye(3, dtype=a.dtype, device=a.device)
    return eye + (a - eye) * strength, b * strength

def _is_hdr_tensor(t: torch.Tensor) -> bool:
    return is_scene_linear(t)


@torch.no_grad()
def _apply_transform(images, start, end, a, b, device, is_hdr=None):
    a32 = a.float().to(device).transpose(0, 1).contiguous()
    b32 = b.float().to(device)
    lw = torch.tensor(_LUMA_W, dtype=torch.float32, device=device)
    if is_hdr is None:
        is_hdr = _is_hdr_tensor(images[..., :3])
    for s in range(int(start), int(end), _APPLY_BLOCK):
        e = min(s + _APPLY_BLOCK, int(end))
        view = images[s:e]
        rgb = view[..., :3].to(device)
        corrected = torch.matmul(rgb, a32) + b32
        if is_hdr:
            new = corrected.clamp_min(0.0) if (rgb.numel() > 0 and float(rgb.min().item()) >= 0.0) else corrected
        else:
            luma = torch.sum(rgb * lw, dim=-1, keepdim=True)
            hw = ((luma - _HL_LO) / max(_HL_HI - _HL_LO, 1e-6)).clamp(0.0, 1.0)
            hw = hw * hw * (3.0 - 2.0 * hw)
            new = limit_new_values(torch.lerp(corrected, rgb, hw), rgb)
        view[..., :3] = new.to(view.device)

def _describe_transform(a, b):
    diag = [float(a[i, i]) for i in range(3)]
    gray = a.new_tensor([0.5, 0.5, 0.5])
    mapped = a @ gray + b
    w = a.new_tensor(_LUMA_W)
    luma_out = float(torch.sum(mapped * w))
    return diag, luma_out

@torch.no_grad()
def _apply_gain_curve(images, gain, device, is_hdr=None):
    n = int(images.shape[0])
    lw = torch.tensor(_LUMA_W, dtype=torch.float32, device=device)
    if is_hdr is None:
        is_hdr = _is_hdr_tensor(images[..., :3])
    for s in range(0, n, _APPLY_BLOCK):
        e = min(s + _APPLY_BLOCK, n)
        view = images[s:e]
        rgb = view[..., :3].to(device)
        g = gain[s:e].to(device).view(-1, 1, 1, 3)
        corrected = rgb * g
        if is_hdr:
            new = corrected
        else:
            luma = torch.sum(rgb * lw, dim=-1, keepdim=True)
            hw = ((luma - _HL_LO) / max(_HL_HI - _HL_LO, 1e-6)).clamp(0.0, 1.0)
            hw = hw * hw * (3.0 - 2.0 * hw)
            new = limit_new_values(torch.lerp(corrected, rgb, hw), rgb)
        view[..., :3] = new.to(view.device)

@torch.no_grad()
def _correct_flatten(images, boundaries, strength, device, is_hdr=None):
    if is_hdr is None:
        is_hdr = _is_hdr_tensor(images[..., :3])
    level = _frame_stats(images, device)[:, :3].clamp_min(1e-4)
    segs = _segments_from_boundaries(images.shape[0], boundaries)
    s0, e0 = segs[0]
    ref = level[s0:e0].median(dim=0).values
    need = ref.unsqueeze(0) / level
    gain = need.clamp(_GAIN_MIN, _GAIN_MAX)
    if strength < 1.0:
        gain = 1.0 + (gain - 1.0) * strength
    clipped = int(
        ((need > _GAIN_MAX) | (need < _GAIN_MIN)).any(dim=1).sum()
    )
    _apply_gain_curve(images, gain, device, is_hdr=is_hdr)
    return level, gain, clipped, ref

@torch.no_grad()
def _correct_exposure(images, seams, edit_points, mode, method, strength,
                      window, device, blend_frames=0, is_hdr=None):
    if is_hdr is None:
        is_hdr = _is_hdr_tensor(images[..., :3])
    estimate = _mkl_transform if method == "mkl" else _affine_transform
    edit = sorted({int(x) for x in edit_points})
    micro = _segments_from_boundaries(images.shape[0], edit)
    seam_set = {int(x) for x in seams}
    logs = []
    if mode == "anchor":
        ref = _sample_window_pixels(images, micro[0][0], micro[0][1], device)
        if ref is None:
            _say("[H3-Seam] Anchor segment has too few valid pixels, skipping exposure correction\n[H3-Seam] 锚点段有效像素不足，跳过曝光修正")
            return logs
        for i in range(1, len(micro)):
            _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
            s, e = micro[i]
            if edit[i - 1] not in seam_set:
                continue
            cur = _sample_window_pixels(images, s, e, device)
            if cur is None:
                continue
            a, b = estimate(cur, ref)
            a, b, warn = _guard_transform(a, b, cur, ref)
            a, b = _blend_toward_identity(a, b, strength)
            _apply_transform(images, s, e, a, b, device, is_hdr=is_hdr)
            logs.append((edit[i - 1], s, e, a, b, warn))
        return logs
    for i in range(1, len(micro)):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        s, e = micro[i]
        bnd = edit[i - 1]
        if bnd not in seam_set:
            continue
        prev_start = micro[i - 1][0]
        warmup = _head_warmup_frames(images, bnd, window, device)
        left = _sample_window_pixels(
            images, max(prev_start, bnd - window), bnd, device)
        right = _sample_window_pixels(
            images, s + warmup, min(e, s + window + warmup), device)
        if left is None or right is None:
            continue
        a, b = estimate(right, left)
        a, b, warn = _guard_transform(a, b, right, left)
        a, b = _blend_toward_identity(a, b, strength)
        _apply_transform(images, s + warmup, e, a, b, device, is_hdr=is_hdr)
        _fix_warmup_frames(images, bnd, warmup, device, is_hdr=is_hdr)
        if blend_frames > 0:
            _despike_seam(images, bnd, device, is_hdr=is_hdr)
            _smooth_seam_ramp(images, bnd, blend_frames, device, is_hdr=is_hdr)
        logs.append((bnd, s, e, a, b, warn))
    return logs

@torch.no_grad()
def _head_warmup_frames(images, bnd, window, device, max_warmup=_WARMUP_MAX):
    n = int(images.shape[0])
    if bnd + 1 >= n:
        return 0
    vals = _luma_series(images, bnd - 1, min(n, bnd + window + max_warmup), device)
    if vals is None or vals.numel() < 3:
        return 0
    warmup = 0
    prev = float(vals[0])
    for k in range(max_warmup):
        i = 1 + k
        if i + 1 >= vals.numel():
            break
        cur = float(vals[i])
        nxt = float(vals[i + 1])
        jump_in = abs(cur - prev)
        jump_out = abs(nxt - cur)
        net = abs(nxt - prev)
        if jump_in > _WARMUP_MIN and jump_out > _WARMUP_MIN and net < 0.6 * jump_in:
            warmup += 1
            prev = cur
        else:
            break
    return warmup

@torch.no_grad()
def _fix_warmup_frames(images, bnd, warmup, device, is_hdr=None):
    n = int(images.shape[0])
    if warmup <= 0:
        return
    if is_hdr is None:
        is_hdr = _is_hdr_tensor(images[..., :3])
    left_idx = bnd - 1
    right_idx = bnd + warmup
    if left_idx < 0 or right_idx >= n:
        return
    def _med(idx):
        small = _downsample_rgb(images[idx:idx + 1].to(device), _STAT_LONG_SIDE, is_hdr=is_hdr)
        return small[0].reshape(-1, 3).float().median(dim=0).values
    ml = _med(left_idx)
    mr = _med(right_idx)
    for k in range(warmup):
        idx = bnd + k
        alpha = (k + 1) / float(warmup + 1)
        target = ml + (mr - ml) * alpha
        cur = _med(idx)
        gain = (target / cur.clamp_min(1e-4)).clamp(_GAIN_MIN, _GAIN_MAX)
        rgb = images[idx, ..., :3].to(device)
        res = rgb * gain.to(device)
        if not is_hdr:
            res = limit_new_values(res, rgb)
        images[idx, ..., :3] = res.to(device=images.device, dtype=images.dtype)

@torch.no_grad()
def _despike_seam(images, bnd, device, radius=2, min_step=_DESPIKE_MIN, is_hdr=None):
    n = int(images.shape[0])
    if is_hdr is None:
        is_hdr = _is_hdr_tensor(images[..., :3])
    lo = max(1, bnd - radius)
    hi = min(n - 1, bnd + radius)
    if hi - lo < 2:
        return
    prof = _luma_series(images, lo - 1, hi + 2, device)
    if prof is None or prof.numel() < 3:
        return
    for t in range(lo, hi + 1):
        i = t - (lo - 1)
        if i - 1 < 0 or i + 1 >= prof.numel():
            continue
        y = float(prof[i])
        prev = float(prof[i - 1])
        nxt = float(prof[i + 1])
        expect = 0.5 * (prev + nxt)
        dev = abs(y - expect)
        if dev < min_step:
            continue
        if abs(prev - nxt) > dev:
            continue
        scale = expect / max(y, 1e-4)
        scale = min(max(scale, _GAIN_MIN), _GAIN_MAX)
        if abs(scale - 1.0) < 1e-3:
            continue
        rgb = images[t, ..., :3].to(device)
        res = rgb * scale
        if not is_hdr:
            res = limit_new_values(res, rgb)
        images[t, ..., :3] = res.to(device=images.device, dtype=images.dtype)

@torch.no_grad()
def _smooth_seam_ramp(images, bnd, blend, device, strength=_RAMP_STRENGTH, is_hdr=None):
    n = int(images.shape[0])
    if blend <= 0:
        return
    if is_hdr is None:
        is_hdr = _is_hdr_tensor(images[..., :3])
    la = bnd - blend - 1
    ra = bnd + blend
    if la < 0 or ra >= n or ra - la < 3:
        return
    left_rgb = images[la, ..., :3].to(device).float()
    right_rgb = images[ra, ..., :3].to(device).float()
    lw = torch.tensor(_LUMA_W, dtype=torch.float32, device=device)
    def luminance(rgb):
        return torch.sum(rgb * lw, dim=-1)
    lum_l = luminance(left_rgb).mean()
    lum_r = luminance(right_rgb).mean()
    span = ra - la
    for t in range(la + 1, ra):
        frac = (t - la) / float(span)
        target_lum = (1 - frac) * lum_l + frac * lum_r
        curr_rgb = images[t, ..., :3].to(device).float()
        curr_lum = luminance(curr_rgb).mean()
        if curr_lum < 1e-6:
            continue
        scale = float((target_lum / curr_lum).item())
        scale = min(max(scale, 0.5), 2.0)
        scale = 1.0 + (scale - 1.0) * float(strength)
        new_rgb = curr_rgb * scale
        if not is_hdr:
            new_rgb = limit_new_values(new_rgb, curr_rgb)
        images[t, ..., :3] = new_rgb.to(device=images.device, dtype=images.dtype)

@torch.no_grad()
def _detect_transient_frames(stats, window=3, z_thresh=2.5, min_gap=_CUT_MIN_GAP):
    n = stats.shape[0]
    if n < 2 * window + 3:
        return []
    y = stats[:, 3].float().cpu().numpy()
    out = []
    for t in range(window, n - window):
        window_seq = np.concatenate([y[t-window:t], y[t+1:t+window+1]])
        med = np.median(window_seq)
        mad = np.median(np.abs(window_seq - med))
        if mad < 1e-6:
            continue
        z = (y[t] - med) / (1.4826 * mad)
        if abs(z) > z_thresh:
            if t > 0 and t < n-1:
                avg_diff = (abs(y[t] - y[t-1]) + abs(y[t] - y[t+1])) / 2
                if avg_diff < abs(y[t] - med):
                    continue
            if not out or t - out[-1] >= min_gap:
                out.append(t)
    return out

def _classify_boundary(images, boundary, threshold, device):
    small = _downsample_rgb(images).to(device)
    y = _luma(small)
    if boundary < 1 or boundary >= small.shape[0]:
        return "clean", 0.0
    prev = y[boundary - 1]
    curr = y[boundary]
    delta = float(
        torch.mean(torch.abs(prev - curr)).item()
    )
    if boundary + 3 < small.shape[0]:
        after = [
            float(
                torch.mean(
                    torch.abs(prev - y[boundary + k])
                ).item()
            )
            for k in range(1, 4)
        ]
        if all(a > delta * 0.9 for a in after):
            return "exposure", delta
    if boundary + 2 < small.shape[0]:
        d2 = float(
            torch.mean(
                torch.abs(prev - y[boundary + 1])
            ).item()
        )
        if d2 < delta * 0.6:
            return "flash", delta
    if threshold <= delta < 0.12:
        return "motion", delta
    return "clean", delta

@torch.no_grad()
def _frame_histograms(images, device):
    n = int(images.shape[0])
    hists = []
    for s in range(0, n, _STAT_BLOCK):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        e = min(s + _STAT_BLOCK, n)
        small = _downsample_rgb(images[s:e].to(device), _STAT_LONG_SIDE).cpu()
        for t in range(small.shape[0]):
            flat = small[t].reshape(-1, 3).float()
            hs = []
            for c in range(3):
                idx = (flat[:, c] * _HIST_BINS).long().clamp(0, _HIST_BINS - 1)
                h = torch.bincount(idx, minlength=_HIST_BINS).float()
                hs.append(h)
            h = torch.cat(hs)
            tot = float(h.sum())
            if tot > 0:
                h = h / tot
            hists.append(h)
    return hists

def _hist_pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    denom = float(a.norm() * b.norm())
    if denom < 1e-9:
        return 0.0
    return float((a * b).sum() / denom)

# ---------- SSIM 辅助函数 ----------
def _ssim(img1, img2, window_size=11, C1=0.01**2, C2=0.03**2):
    """计算两幅灰度图像的 SSIM (数值范围 [0,1])。"""
    def gaussian_window(size, sigma=1.5):
        coords = torch.arange(size, dtype=img1.dtype, device=img1.device) - size//2
        g = torch.exp(-coords**2 / (2 * sigma**2))
        g = g / g.sum()
        return g.outer(g)

    kernel = gaussian_window(window_size).unsqueeze(0).unsqueeze(0)
    mu1 = F.conv2d(img1, kernel, padding=window_size//2)
    mu2 = F.conv2d(img2, kernel, padding=window_size//2)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(img1 ** 2, kernel, padding=window_size//2) - mu1_sq
    sigma2_sq = F.conv2d(img2 ** 2, kernel, padding=window_size//2) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, kernel, padding=window_size//2) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()

@torch.no_grad()
def _refine_cuts_by_similarity(cuts, images, device, search_radius=2):
    """
    使用与台阶检测相同的度量（RGB均值绝对差之和）来修正切点。
    在候选切点附近，选择该度量值最大的帧作为修正后的切点。
    """
    n_frames = images.shape[0]
    if n_frames < 2:
        return []
    
    
    stats = _frame_stats(images, device) 
    rgb_means = stats[:, :3]  
    diff = torch.zeros(n_frames, device=device)
    for t in range(1, n_frames):
        diff[t] = torch.sum(torch.abs(rgb_means[t] - rgb_means[t-1]))


    refined = []
    for c in cuts:
        if c < 1 or c >= n_frames - 1:
            refined.append(c)
            continue
        lo = max(1, c - search_radius)
        hi = min(n_frames - 1, c + search_radius)
        best_t = c
        best_val = diff[c].item()
        for t in range(lo, hi + 1):
            val = diff[t].item()
            if val > best_val:
                best_val = val
                best_t = t
        refined.append(best_t)

    refined = sorted(set(refined))
    refined = [c for c in refined if 0 < c < n_frames]
    return refined


# ---------- 镜头检测主函数 ----------
def _detect_shot_cuts(images, threshold, device, min_gap=_CUT_MIN_GAP):
    """
    使用 PySceneDetect 从临时视频文件检测切镜（兼容 Windows 文件锁定）
    """
    n_frames = images.shape[0]
    if n_frames < 2:
        return []

    tmp_path = None
    video = None
    writer = None
    try:
        from scenedetect import SceneManager, ContentDetector, open_video  # optional, lazy
        # opencv only writes the temp video for PySceneDetect here; missing it falls back like a missing PySceneDetect
        # (the module's own step detection), so the node loads without opencv (A20 Phase 0, L9.85)
        import cv2
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp:
            tmp_path = tmp.name

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        h, w = images[0].shape[:2]
        writer = cv2.VideoWriter(tmp_path, fourcc, 24.0, (w, h))
        if not writer.isOpened():
            raise IOError("failed to create the temporary video file\n无法创建临时视频文件")

        for img in images.cpu().numpy():
            _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
            bgr = (np.clip(np.nan_to_num(img[..., :3]), 0.0, 1.0) * 255).astype(np.uint8)[..., ::-1]
            writer.write(bgr)
        writer.release()  

        video = open_video(tmp_path)
        scene_manager = SceneManager()
        scene_manager.add_detector(ContentDetector(threshold=float(threshold)))
        scene_manager.detect_scenes(video)

        scenes = scene_manager.get_scene_list()
        cuts = [scene[0].frame_num for scene in scenes[1:]]
        cuts = [c for c in cuts if 0 < c < n_frames]
        cuts = _refine_cuts_by_similarity(cuts, images, device)

        if video is not None:
            if hasattr(video, 'close'):
                video.close()
            elif hasattr(video, 'release'):
                video.release()
            video = None

        if tmp_path and os.path.exists(tmp_path):
            for _ in range(3):  
                try:
                    os.unlink(tmp_path)
                    break
                except PermissionError:
                    time.sleep(0.1)  
            else:
                _say(f"[H3-Seam] WARNING: temporary file {tmp_path} could not be deleted (clean up manually)\n[H3-Seam] 警告：临时文件 {tmp_path} 未能删除（可手动清理）")

        _say(f"[H3-Seam] PySceneDetect detected cuts: {cuts}\n[H3-Seam] PySceneDetect 检测到切镜: {cuts}")
        return cuts

    except Exception as e:
        _say(f"[H3-Seam] PySceneDetect dependency error: {e}\n[H3-Seam] PySceneDetect 依赖异常: {e}")
        # 清理资源
        if video is not None:
            try:
                if hasattr(video, 'close'):
                    video.close()
                elif hasattr(video, 'release'):
                    video.release()
            except:
                pass
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except:
                pass
        return None
    except BaseException:
        # L9.525: Stop (InterruptProcessingException is a BaseException, so the handler above never sees it): release
        # the temporary video writer / reader and remove the temporary file, then let Stop through
        for res, meths in ((writer, ("release",)), (video, ("close", "release"))):
            meth = next((m for m in meths if res is not None and hasattr(res, m)), None)
            try:
                if meth is not None:
                    getattr(res, meth)()
            except Exception:  # noqa: BLE001 - cleanup must not hide the Stop
                pass
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise

       
def _detect_shot_cuts_histogram(images, threshold, device, min_gap=_CUT_MIN_GAP):
    n = int(images.shape[0])
    if n < 2:
        return []
    hists = _frame_histograms(images, device)
    corr = [1.0] * n
    for t in range(1, n):
        corr[t] = _hist_pearson(hists[t - 1], hists[t])
    cuts = []
    for t in range(1, n):
        if corr[t] >= threshold:
            continue
        left = corr[t - 1] if t - 1 >= 1 else 1.0
        right = corr[t + 1] if t + 1 < n else 1.0
        if corr[t] > left or corr[t] > right:
            continue
        if cuts and t - cuts[-1] < min_gap:
            continue
        cuts.append(t)
    return cuts

def _is_near_cut(b, cuts, tol=_CUT_TOL):
    return any(abs(int(b) - int(c)) <= tol for c in cuts)

# ---------- 光流相关函数 ----------
def _image_to_gray(image):
    return (
        image[..., :3]
        .mul(image.new_tensor(_LUMA_W))
        .sum(dim=-1)
        .unsqueeze(0)
        .unsqueeze(0)
    )

def _make_flow_grid(h, w, device, dtype):
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype),
        torch.arange(w, device=device, dtype=dtype),
        indexing="ij",
    )
    gx = 2.0 * xx / max(w - 1, 1) - 1.0
    gy = 2.0 * yy / max(h - 1, 1) - 1.0
    return torch.stack((gx, gy), dim=-1).unsqueeze(0)

def _warp(image, flow):
    _, _, h, w = image.shape
    base = _make_flow_grid(
        h,
        w,
        image.device,
        image.dtype,
    )
    dx = flow[:, 0] * 2.0 / max(w - 1, 1)
    dy = flow[:, 1] * 2.0 / max(h - 1, 1)
    grid = base.clone()
    grid[..., 0] += dx
    grid[..., 1] += dy
    return F.grid_sample(
        image,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )

def _gradient_x(x):
    return F.pad(
        x[..., :, 1:] - x[..., :, :-1],
        (0, 1, 0, 0),
    )

def _gradient_y(x):
    return F.pad(
        x[..., 1:, :] - x[..., :-1, :],
        (0, 0, 0, 1),
    )

def _smooth_flow(flow):
    return F.avg_pool2d(
        F.pad(flow, (1, 1, 1, 1), mode="replicate"),
        kernel_size=3,
        stride=1,
    )

@torch.no_grad()
def _gpu_optical_flow(
    source,
    target,
    iterations=12,
    pyramid_levels=3,
):
    src = _image_to_gray(source)
    tgt = _image_to_gray(target)
    if _is_hdr_tensor(source) or _is_hdr_tensor(target):
        src = torch.sign(src) * torch.log1p(src.abs())
        tgt = torch.sign(tgt) * torch.log1p(tgt.abs())
    original_h, original_w = src.shape[-2:]
    src_pyr = [src]
    tgt_pyr = [tgt]
    for _ in range(max(1, pyramid_levels - 1)):
        h, w = src_pyr[-1].shape[-2:]
        if min(h, w) < 64:
            break
        src_pyr.append(
            F.avg_pool2d(
                src_pyr[-1],
                kernel_size=2,
                stride=2,
            )
        )
        tgt_pyr.append(
            F.avg_pool2d(
                tgt_pyr[-1],
                kernel_size=2,
                stride=2,
            )
        )
    flow = None
    for level in reversed(range(len(src_pyr))):
        s = src_pyr[level]
        t = tgt_pyr[level]
        h, w = s.shape[-2:]
        if flow is None:
            flow = torch.zeros(
                (1, 2, h, w),
                device=s.device,
                dtype=s.dtype,
            )
        else:
            flow = F.interpolate(
                flow,
                size=(h, w),
                mode="bilinear",
                align_corners=True,
            ) * 2.0
        ix = _gradient_x(t)
        iy = _gradient_y(t)
        for _ in range(iterations):
            warped = _warp(s, flow)
            error = t - warped
            scale = error.abs().mean().clamp_min(0.01)
            error = error / (1.0 + 4.0 * scale)
            ix_w = _warp(ix, flow)
            iy_w = _warp(iy, flow)
            denom = (
                ix_w * ix_w
                + iy_w * iy_w
                + 0.01
            )
            du = error * ix_w / denom
            dv = error * iy_w / denom
            update = torch.cat((du, dv), dim=1)
            update = 0.65 * update + 0.35 * _smooth_flow(update)
            flow = flow + update
            flow = flow.clamp(-32.0, 32.0)
    if flow.shape[-2:] != (original_h, original_w):
        flow = F.interpolate(
            flow,
            size=(original_h, original_w),
            mode="bilinear",
            align_corners=True,
        )
    return flow

def _local_color_match(
    orig,
    reference,
    grid=8,
    strength=0.65,
    is_hdr=None,
):
    if strength <= 0:
        return orig
    if is_hdr is None:
        is_hdr = _is_hdr_tensor(orig[..., :3]) or _is_hdr_tensor(reference[..., :3])
    x = orig[..., :3].permute(2, 0, 1).unsqueeze(0)
    r = reference[..., :3].permute(2, 0, 1).unsqueeze(0)
    h, w = x.shape[-2:]
    gh = max(1, min(grid, h))
    gw = max(1, min(grid, w))
    if is_hdr:
        sx = torch.sign(x) * torch.log1p(x.abs())
        sr = torch.sign(r) * torch.log1p(r.abs())
        xm = F.adaptive_avg_pool2d(sx, (gh, gw))
        rm = F.adaptive_avg_pool2d(sr, (gh, gw))
        diff = F.interpolate(
            rm - xm,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        c_log = sx + diff * strength
        corrected = torch.sign(c_log) * torch.expm1(c_log.abs().clamp_max(12.0))
        if float(x.min().item()) >= 0.0:
            corrected = corrected.clamp_min(0.0)
    else:
        xm = F.adaptive_avg_pool2d(x, (gh, gw))
        rm = F.adaptive_avg_pool2d(r, (gh, gw))
        diff = F.interpolate(
            rm - xm,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        corrected = limit_new_values(x + diff * strength, x)
    out = orig.clone()
    out[..., :3] = corrected.squeeze(0).permute(1, 2, 0)
    return out

@torch.no_grad()
def _warp_blend_seam(
    images,
    boundary,
    window,
    flow_strength,
    blend_strength,
    flow_iterations,
    flow_pyramid,
    device,
    is_hdr=None,
):
    out = images
    if boundary < 1 or boundary >= out.shape[0]:
        return out
    if is_hdr is None:
        is_hdr = _is_hdr_tensor(out[..., :3])
    window = max(1, int(window))
    left_idx = boundary - 1
    right_idx = min(
        boundary + window,
        out.shape[0] - 1,
    )
    left = out[left_idx].to(device).clone()
    right = out[right_idx].to(device).clone()
    h, w = left.shape[:2]
    scale = min(
        1.0,
        768.0 / float(max(h, w)),
    )
    if scale < 1.0:
        left_small = F.interpolate(
            left[..., :3].permute(2, 0, 1).unsqueeze(0),
            scale_factor=scale,
            mode="bilinear",
            align_corners=False,
        )
        right_small = F.interpolate(
            right[..., :3].permute(2, 0, 1).unsqueeze(0),
            scale_factor=scale,
            mode="bilinear",
            align_corners=False,
        )
        left_flow = left_small.squeeze(0).permute(1, 2, 0)
        right_flow = right_small.squeeze(0).permute(1, 2, 0)
        flow_small = _gpu_optical_flow(
            right_flow,
            left_flow,
            iterations=flow_iterations,
            pyramid_levels=flow_pyramid,
        )
        flow = F.interpolate(
            flow_small,
            size=(h, w),
            mode="bilinear",
            align_corners=True,
        ) / max(scale, 1e-6)
    else:
        flow = _gpu_optical_flow(
            right,
            left,
            iterations=flow_iterations,
            pyramid_levels=flow_pyramid,
        )
    flow = flow * float(flow_strength)
    right_rgb = right[..., :3].permute(2, 0, 1).unsqueeze(0)
    warped_right = _warp(
        right_rgb,
        flow,
    )
    warped_right = warped_right.squeeze(0).permute(1, 2, 0)
    if not is_hdr:
        warped_right = warped_right.clamp(min(0.0, float(right_rgb.min())), max(1.0, float(right_rgb.max())))
    start = max(
        0,
        boundary - window,
    )
    end = min(
        out.shape[0],
        boundary + window + 1,
    )
    for idx in range(start, end):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        orig = out[idx].to(device).clone()
        dist = abs(
            idx - (boundary - 0.5)
        )
        strength = max(
            0.0,
            1.0 - dist / float(window + 0.5),
        )
        if idx < boundary:
            alpha = 0.08 * strength
        else:
            denom = max(
                1,
                right_idx - boundary,
            )
            alpha = (
                float(idx - boundary + 1)
                / float(denom + 1)
            )
            alpha = min(
                1.0,
                alpha,
            )
        if idx < boundary:
            reference = torch.lerp(
                left,
                warped_right,
                0.15 * strength,
            )
        else:
            reference = torch.lerp(
                left,
                warped_right,
                alpha,
            )
        matched = _local_color_match(
            orig,
            reference,
            grid=8,
            strength=blend_strength * strength,
            is_hdr=is_hdr,
        )
        mix = (
            0.30 * strength
            if idx != boundary
            else 0.60
        )
        result = torch.lerp(
            orig,
            matched,
            mix,
        )
        out[idx] = result.to(out.device)
    return out

@torch.no_grad()
def _luma_series(images, start, end, device):
    start = max(0, int(start))
    end = min(int(images.shape[0]), int(end))
    if end <= start:
        return None
    vals = []
    for s in range(start, end, _STAT_BLOCK):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        e = min(s + _STAT_BLOCK, end)
        small = _downsample_rgb(images[s:e].to(device), _STAT_LONG_SIDE)
        y = _luma(small).flatten(1)
        vals.append(y.median(dim=1).values.float().cpu())
    return torch.cat(vals, dim=0)

@torch.no_grad()
def _boundary_step(images, b, window, device):
    b = int(b)
    lo = max(0, b - window)
    hi = min(int(images.shape[0]), b + window)
    left = _luma_series(images, lo, b, device)
    right = _luma_series(images, b, hi, device)
    if left is None or right is None or left.numel() < 1 or right.numel() < 1:
        return 0.0
    return float(right.median() - left.median())

@torch.no_grad()
def _cell_luma(images, start, end, device, cells=3):
    start = max(0, int(start))
    end = min(int(images.shape[0]), int(end))
    if end <= start:
        return None
    idxs = list(range(start, end))
    if len(idxs) > 8:
        step = (len(idxs) - 1) / 7.0
        idxs = sorted({start + int(round(i * step)) for i in range(8)})
    small = _downsample_rgb(images[idxs].to(device), 192)
    y = _luma(small).unsqueeze(1)
    pooled = F.adaptive_avg_pool2d(y, (cells, cells)).squeeze(1)
    return pooled.mean(dim=0).float().cpu()

@torch.no_grad()
def _diagnose(images, boundaries, window, device, tag):
    pass

@torch.no_grad()
def _spatial_similarity(images, left_start, left_end, right_start, right_end, device):
    cpu_images = images.cpu()
    left_start = max(0, int(left_start))
    left_end = min(int(images.shape[0]), int(left_end))
    right_start = max(0, int(right_start))
    right_end = min(int(images.shape[0]), int(right_end))
    if left_end <= left_start or right_end <= right_start:
        return 0.0
    left_idxs = list(range(left_start, left_end))
    right_idxs = list(range(right_start, right_end))
    if len(left_idxs) > 3:
        step = (len(left_idxs) - 1) / 2.0
        left_idxs = sorted({left_start + int(round(i * step)) for i in range(3)})
    if len(right_idxs) > 3:
        step = (len(right_idxs) - 1) / 2.0
        right_idxs = sorted({right_start + int(round(i * step)) for i in range(3)})
    left_small = _downsample_rgb(cpu_images[left_idxs], 64)
    right_small = _downsample_rgb(cpu_images[right_idxs], 64)
    left_gray = _luma(left_small).flatten()
    right_gray = _luma(right_small).flatten()
    min_len = min(left_gray.numel(), right_gray.numel())
    if min_len < 10:
        return 0.0
    left_gray = left_gray[:min_len]
    right_gray = right_gray[:min_len]
    return _hist_pearson(left_gray, right_gray)

# ---------- 预设与工具提示 ----------
_PHOTO_TOOLTIP = (
    "Color/exposure correction preset."
    "\n色彩/曝光处理档位。"
)

_SEAM_TOOLTIP = (
    "Seam continuity handling. Optical-flow alignment + local blending "
    "to repair motion/structure discontinuities."
    "\n接缝连续性处理。基于光流对齐+局部融合，修补运动/结构不连续。"
)

_FLASH_TOOLTIP = (
    "Flash-frame handling. If the footage has intentional fast brightness "
    "changes such as lightning or explosions, suppression will flatten them."
    "\n闪帧处理，若画面有闪电、爆炸等合理快速明暗变化，抑制会削平这些效果。"
)

_CUT_DETECT_TOOLTIP = (
    "将视频切为多个镜头，修正仅在镜头内进行，真实切镜处跳过。关闭则处理全部分段边界。"
)

_PHOTO_LEVELS = {
    "off": None,
    "low": {"mode": "de-step", "method": "affine", "strength": 0.5, "window": 3},
    "medium": {"mode": "de-step", "method": "affine", "strength": 1.0, "window": 3},
    "high": {"mode": "de-step", "method": "mkl", "strength": 1.0, "window": 8},
    "max": {"mode": "flatten", "method": "mkl", "strength": 1.0, "window": 3},
}

_SEAM_LEVELS = {
    "off": None,
    "low": {"window": 1, "flow": 0.40, "blend": 0.35, "iters": 8, "pyramid": 3},
    "medium": {"window": 3, "flow": 0.75, "blend": 0.5, "iters": 12, "pyramid": 3},
    "high": {"window": 6, "flow": 1.00, "blend": 0.8, "iters": 16, "pyramid": 4},
    "max": {"window": 9, "flow": 1.20, "blend": 1.0, "iters": 20, "pyramid": 4},
}

_LEVEL_ORDER = ["off", "low", "medium", "high", "max"]

_LOCAL_THRESHOLD = 0.02
_DETECT_Z = 5.5
_DETECT_WINDOW = 6

