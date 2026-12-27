# Code2Collapse, 2026-12-25. GPL-3.0 as part of ComfyUI-MiniMaxSuite.
"""Mass-conserving Temporally Aligned Reference Attention (TARA Redistribute) for MiniMax H3.

Redistributes target-video attention over the driving reference video (<Video 1>) diagonally onto
matching frame times (t_target ≈ t_ref) via exact FlashAttention-with-LSE positive partition merging,
while:
  1. Keeping <Video 1>'s native RoPE positions untouched so base H3 / any LoRA NEVER triggers its
     pixel-copy head (zero human skin/beard bleed onto creature/prosthetic/de-aged replacements).
  2. Preserving <Video 1>'s exact native softmax share (native_lse + log(mass_scale)) so temporal
     tightening never starves <Picture N> identity or shifts global softmax balance.
  3. Composing seamlessly with per-token <Picture N> identity weights (and per-token lip mass boost)
     inside the exact same Flash-LSE partition pass — zero SxS dense bias matrix, zero torch.compile.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch


@dataclass
class TemporalPlan:
    source_start: int
    source_stop: int
    target_start: int
    target_stop: int
    source_frame_rows: int
    target_frame_rows: int
    frames: int
    cap: float
    corrections: list[tuple[int, int, int, torch.Tensor]]
    identity_spans: list[tuple[int, int]]


def build_temporal_plan(
    position_ids: torch.Tensor,
    source_span: tuple[int, int],
    target_span: tuple[int, int],
    identity_spans: Sequence[tuple[int, int]] = (),
    *,
    strength: float = 4.0,
    window_seconds: float = 0.04,
    falloff_seconds: float = 0.08,
    max_penalty: float = 8.0,
) -> TemporalPlan | None:
    """Build a contiguous per-frame LSE partition plan for <Video 1> -> target video.

    Uses relative frame clocks (t - t_0) so <Video 1> keeps its native RoPE positions untouched.
    Returns None if temporal grids do not match cleanly (caller falls back to native attention).
    """
    sa, sb = int(source_span[0]), int(source_span[1])
    ta, tb = int(target_span[0]), int(target_span[1])
    if sb <= sa or tb <= ta:
        return None

    pos = position_ids.detach().cpu()
    st_raw, sc = torch.unique_consecutive(pos[sa:sb, 0], return_counts=True)
    tt_raw, tc = torch.unique_consecutive(pos[ta:tb, 0], return_counts=True)
    if st_raw.numel() < 2 or tt_raw.numel() != st_raw.numel():
        return None
    if not torch.equal(sc, sc[:1].expand_as(sc)) or not torch.equal(tc, tc[:1].expand_as(tc)):
        return None

    st_rel = st_raw.double() - st_raw[0].double()
    tt_rel = tt_raw.double() - tt_raw[0].double()
    if not torch.allclose(st_rel, tt_rel, rtol=0.0, atol=1e-4):
        return None

    frames = int(st_rel.numel())
    s_val = max(0.0, float(strength))
    w_val = max(0.0, float(window_seconds))
    f_val = max(1e-4, float(falloff_seconds))
    c_val = max(0.0, float(max_penalty))

    corrections: list[tuple[int, int, int, torch.Tensor]] = []
    if s_val > 0.0 and c_val > 0.0:
        times = st_rel / 40.0  # H3 audio-aligned 40 Hz clock -> seconds
        for offset in range(1 - frames, frames):
            lo = max(0, -offset)
            hi = min(frames, frames - offset)
            dt = (times[lo:hi] - times[lo + offset : hi + offset]).abs()
            penalty = (s_val * ((dt - w_val).clamp_min(0.0) / f_val).square()).clamp(max=c_val)
            # Positive residual weight in log domain: log(exp(-penalty) - exp(-cap))
            # Zero residual (penalty >= cap) maps to -inf and is skipped.
            diff = penalty - c_val
            valid = diff < -1e-6
            if bool(valid.any().item()):
                logs = torch.full_like(penalty, float("-inf"), dtype=torch.float32)
                logs[valid] = (-penalty[valid] + torch.log(-torch.expm1(diff[valid]))).float()
                corrections.append((offset, lo, hi, logs))

    return TemporalPlan(
        source_start=sa,
        source_stop=sb,
        target_start=ta,
        target_stop=tb,
        source_frame_rows=int(sc[0].item()),
        target_frame_rows=int(tc[0].item()),
        frames=frames,
        cap=c_val if s_val > 0.0 else 0.0,
        corrections=corrections,
        identity_spans=[(int(a), int(b)) for a, b in identity_spans],
    )


def _flash_with_lse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Native CUDA FlashAttention returning (out, natural-log LSE [B, H, Q])."""
    if (
        q.device.type == "cuda"
        and q.dtype in (torch.float16, torch.bfloat16)
        and hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention")
    ):
        try:
            major, _ = torch.cuda.get_device_capability(q.device)
            if major >= 8:
                res = torch.ops.aten._scaled_dot_product_flash_attention.default(
                    q.contiguous(), k.contiguous(), v.contiguous(), 0.0, False, False
                )
                return res[0], res[1].float()
        except RuntimeError:
            pass
    # Exact FP32 reference fallback (for CPU unit tests, pre-Ampere GPUs, unsupported head dims, or FP32 inputs)
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.exp(scores - lse.unsqueeze(-1))
    out = torch.matmul(probs, v.float()).to(dtype=q.dtype)
    return out, lse


def _lse_merge(
    a: torch.Tensor,
    la: torch.Tensor,
    b: torch.Tensor,
    lb: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Numerically stable log-sum-exp partition merge. LSE stays FP32; output keeps model dtype."""
    total = torch.logaddexp(la, lb)
    wa = torch.exp(la - total).unsqueeze(-1)
    wb = torch.exp(lb - total).unsqueeze(-1)
    merged = (a.float() * wa + b.float() * wb).to(dtype=a.dtype)
    return merged, total


def tara_redistribute_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    plan: TemporalPlan,
    *,
    mass_log: torch.Tensor | float = 0.0,
    id_logw: torch.Tensor | None = None,
    pose_span_logw: dict[tuple[int, int], torch.Tensor] | None = None,
    asymmetric_ref_spans: list[tuple[int, int]] | None = None,
    frame_chunk: int = 8,
) -> torch.Tensor:
    """Mass-conserving temporal diagonal attention for MiniMax H3 [B=1, H, S, D].

    - ``mass_log``: scalar or [N_target] per-row log-multiplier on <Video 1>'s preserved softmax share
      (0.0 = exact native share; >0 slightly strengthens aligned <Video 1> on mouth/expression tokens).
    - ``id_logw``: optional [N_target] per-row log-multiplier applied to <Picture N> identity key spans.
    """
    if q.shape[0] != 1 or q.shape[2] != k.shape[2] or q.shape != v.shape:
        return _flash_with_lse(q, k, v)[0]
    if (
        plan.cap <= 0.0
        and id_logw is None
        and not pose_span_logw
        and not asymmetric_ref_spans
        and isinstance(mass_log, (int, float))
        and abs(float(mass_log)) <= 1e-6
    ):
        return _flash_with_lse(q, k, v)[0]

    sa, sb = plan.source_start, plan.source_stop
    ta, tb = plan.target_start, plan.target_stop
    S = int(q.shape[2])
    heads, dim = int(q.shape[1]), int(q.shape[3])

    out = torch.empty_like(q)
    # Non-target queries (text, references, audio) run standard untouched attention,
    # except asymmetric_ref_spans which exclude target-video keys [ta, tb) to prevent drift leak.
    asym_set = [(max(0, int(a)), min(S, int(b))) for a, b in (asymmetric_ref_spans or ()) if b > a]
    if asym_set:
        k_no_tgt = torch.cat([k[:, :, :ta], k[:, :, tb:]], dim=2) if (ta > 0 or tb < S) else k
        v_no_tgt = torch.cat([v[:, :, :ta], v[:, :, tb:]], dim=2) if (ta > 0 or tb < S) else v
        for lo, hi in ((0, ta), (tb, S)):
            if hi <= lo:
                continue
            cuts_q = sorted({lo, hi, *[x for a, b in asym_set if a < hi and b > lo for x in (max(lo, a), min(hi, b))]})
            for qa, qb in zip(cuts_q, cuts_q[1:]):
                if qb <= qa:
                    continue
                is_asym = any(a <= qa and qb <= b for a, b in asym_set)
                if is_asym:
                    out[:, :, qa:qb] = _flash_with_lse(q[:, :, qa:qb], k_no_tgt, v_no_tgt)[0]
                else:
                    out[:, :, qa:qb] = _flash_with_lse(q[:, :, qa:qb], k, v)[0]
    else:
        for lo, hi in ((0, ta), (tb, S)):
            if hi > lo:
                out[:, :, lo:hi] = _flash_with_lse(q[:, :, lo:hi], k, v)[0]

    # Partition non-motion keys cleanly around [sa, sb), <Picture N> spans, and pose-weighted spans.
    id_set = set(plan.identity_spans) if id_logw is not None else set()
    pose_spans = set((pose_span_logw or {}).keys())
    cuts = sorted({0, sa, sb, S, *[x for a, b in (id_set | pose_spans) for x in (a, b)]})
    key_parts: list[tuple[int, int, bool]] = []
    for lo, hi in zip(cuts, cuts[1:]):
        if hi <= lo or (lo >= sa and hi <= sb):
            continue
        is_id = any(a <= lo and hi <= b for a, b in id_set)
        key_parts.append((lo, hi, is_id))

    qframes = q[:, :, ta:tb].reshape(1, heads, plan.frames, plan.target_frame_rows, dim)[0].permute(1, 0, 2, 3)
    kframes = k[:, :, sa:sb].reshape(1, heads, plan.frames, plan.source_frame_rows, dim)[0].permute(1, 0, 2, 3)
    vframes = v[:, :, sa:sb].reshape(1, heads, plan.frames, plan.source_frame_rows, dim)[0].permute(1, 0, 2, 3)

    # Convert tiny 1D correction vectors per call instead of pinning CUDA tensors on `plan`.
    dev_corr = [(off, lo, hi, logs.to(device=q.device)) for off, lo, hi, logs in plan.corrections]

    id_lw_dev = id_logw.to(device=q.device, dtype=torch.float32) if id_logw is not None else None
    pose_dev = {
        span: t.to(device=q.device, dtype=torch.float32)
        for span, t in (pose_span_logw or {}).items()
    }
    mass_t = mass_log.to(device=q.device, dtype=torch.float32) if isinstance(mass_log, torch.Tensor) else float(mass_log)

    for first in range(0, plan.frames, max(1, int(frame_chunk))):
        last = min(plan.frames, first + max(1, int(frame_chunk)))
        q0 = first * plan.target_frame_rows
        q1 = last * plan.target_frame_rows
        start, stop = ta + q0, ta + q1
        query = q[:, :, start:stop]

        # 1. Global baseline over all <Video 1> motion keys, recording exact native_lse for mass conservation.
        acc_m, native_lse = _flash_with_lse(query, k[:, :, sa:sb], v[:, :, sa:sb])
        lse_m = native_lse - plan.cap

        # 2. All non-motion keys (text, <Picture N>, audio, target self-attention).
        rest: tuple[torch.Tensor, torch.Tensor] | None = None
        for lo, hi, is_id in key_parts:
            part, pl = _flash_with_lse(query, k[:, :, lo:hi], v[:, :, lo:hi])
            if is_id and id_lw_dev is not None:
                pl = pl + id_lw_dev[q0:q1].view(1, 1, -1)
            p_span = pose_dev.get((lo, hi))
            if p_span is not None:
                pl = pl + p_span[q0:q1].view(1, 1, -1)
            rest = (part, pl) if rest is None else _lse_merge(rest[0], rest[1], part, pl)

        # 3. Positive local diagonal corrections on <Video 1> (t_ref ≈ t_target).
        if dev_corr:
            acc_f = acc_m.reshape(1, heads, last - first, plan.target_frame_rows, dim)[0].permute(1, 0, 2, 3)
            lse_f = lse_m.reshape(1, heads, last - first, plan.target_frame_rows)[0].permute(1, 0, 2)
            for off, lo, hi, logs in dev_corr:
                a = max(first, lo)
                b = min(last, hi)
                if b <= a:
                    continue
                part, pl = _flash_with_lse(qframes[a:b], kframes[a + off : b + off], vframes[a + off : b + off])
                pl = pl + logs[a - lo : b - lo].view(-1, 1, 1)
                merged, ml = _lse_merge(acc_f[a - first : b - first], lse_f[a - first : b - first], part, pl)
                acc_f[a - first : b - first] = merged
                lse_f[a - first : b - first] = ml
            acc_m = acc_f.permute(1, 0, 2, 3).reshape(1, heads, stop - start, dim)

        # 4. Mass-conserving final merge: <Video 1> keeps its exact native softmax weight (+ optional mass_log),
        #    so tightening temporal lip sync NEVER increases human-skin copying or starves <Picture 1>!
        if isinstance(mass_t, torch.Tensor):
            m_lse = native_lse + mass_t[q0:q1].view(1, 1, -1)
        else:
            m_lse = native_lse + mass_t
        if rest is not None:
            merged_out, _ = _lse_merge(rest[0], rest[1], acc_m, m_lse)
            out[:, :, start:stop] = merged_out
        else:
            out[:, :, start:stop] = acc_m

    return out
