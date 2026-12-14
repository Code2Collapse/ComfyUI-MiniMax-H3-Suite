"""H3 sigma schedule math — video/audio shift pair and scheduler validation."""

from __future__ import annotations

import json
import math

import torch

TRAINED_SHIFT_VIDEO = 12.0
TRAINED_SHIFT_AUDIO = 3.0
TRAINED_SHIFT_RATIO = TRAINED_SHIFT_VIDEO / TRAINED_SHIFT_AUDIO


def d_sigma_dt(t: float, shift: float) -> float:
    """Analytic dσ/dt for σ(t) = shift·t / (1 + (shift − 1)·t)."""
    t = float(t)
    shift = float(shift)
    denom = 1.0 + (shift - 1.0) * t
    return shift / (denom * denom)


def sigma_to_t(sigma: float, shift: float) -> float:
    """Invert σ(t) for t given σ on a shift schedule."""
    sigma = float(sigma)
    shift = float(shift)
    denom = shift + sigma * (1.0 - shift)
    if abs(denom) < 1e-12:
        return 0.0
    return sigma / denom


def dsigma_a_over_dsigma_v(t: float, shift_video: float, shift_audio: float) -> float:
    """Analytic dσ_a/dσ_v at coupled parameter t (independent of step count)."""
    dv = d_sigma_dt(t, shift_video)
    da = d_sigma_dt(t, shift_audio)
    if abs(dv) < 1e-12:
        return 0.0
    return da / dv


def audio_carry_factor(sigma_v: float, sigma_a: float) -> float:
    """σ_v / σ_a — how video σ carries relative to audio σ at this point."""
    sa = float(sigma_a)
    if abs(sa) < 1e-12:
        return 0.0
    return float(sigma_v) / sa


def synthesize_linear_sigmas(steps: int) -> torch.Tensor:
    """Simple H3 schedule: linear σ_v from 1 → 0 (BasicScheduler default shape)."""
    n = int(steps)
    if n < 1:
        raise ValueError("steps must be >= 1")
    return torch.linspace(1.0, 0.0, n + 1, dtype=torch.float32)


def _inspector_step_row(
    i: int,
    sig_v: float,
    sig_list: list[float],
    *,
    shift_video: float,
    shift_audio: float,
) -> dict[str, float | int]:
    """Shared per-step fields for table + JSON inspector output."""
    sig_a = float(time_shift_sigma(sig_v, shift_video, shift_audio))
    t = sigma_to_t(sig_v, shift_video)
    ds_analytic = float(dsigma_a_over_dsigma_v(t, shift_video, shift_audio))
    if i + 1 < len(sig_list):
        nxt_v = sig_list[i + 1]
        nxt_a = float(time_shift_sigma(nxt_v, shift_video, shift_audio))
        ds_fd = (nxt_a - sig_a) / (nxt_v - sig_v) if abs(nxt_v - sig_v) > 1e-12 else 0.0
    else:
        ds_fd = 0.0
    return {
        "step": i,
        "t": float(t),
        "sigma_v": float(sig_v),
        "sigma_a": sig_a,
        "dsigma_a_dsigma_v": ds_analytic,
        "dsigma_a_dsigma_v_fd": float(ds_fd),
        "carry_factor": float(audio_carry_factor(sig_v, sig_a)),
        "effective_denoise_v": float(1.0 - sig_v),
    }


def time_shift_sigma(sigma: float | torch.Tensor, from_shift: float, to_shift: float):
    """Map sigma through from_shift grid, re-apply to_shift (core model.py)."""
    if isinstance(sigma, torch.Tensor):
        base = sigma / (from_shift + sigma * (1.0 - from_shift))
        return to_shift * base / (1.0 + (to_shift - 1.0) * base)
    base = float(sigma) / (from_shift + float(sigma) * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


def apply_ratio_lock(
    shift_video: float,
    shift_audio: float,
    *,
    ratio_lock: bool,
    ratio: float = TRAINED_SHIFT_RATIO,
) -> tuple[float, float, str]:
    """When ratio_lock, derive shift_audio from shift_video / ratio."""
    note = ""
    sv = float(shift_video)
    sa = float(shift_audio)
    r = float(ratio) if ratio > 0 else TRAINED_SHIFT_RATIO
    if ratio_lock:
        expected = sv / r
        if not math.isclose(sa, expected, rel_tol=0.0, abs_tol=1e-4):
            note = f"ratio_lock: shift_audio {sa:g} -> {expected:g} (video/ratio {r:g})"
            sa = expected
    return sv, sa, note


INFER_SCHEDULERS = ("simple", "sgm_uniform", "karras", "exponential", "beta")


def infer_schedule(model_sampling, sigmas: torch.Tensor, calculate=None, max_factor: int = 10):
    """Which (scheduler, denoise) produced `sigmas` on this model: core's own schedules recomputed and compared
    (BasicScheduler denoise d keeps the last steps+1 of a round(steps/d)-step schedule). None when nothing matches
    - a custom curve. C2C L9.39: LegalScheduler took both from widgets the user set, unchecked."""
    if calculate is None:
        import comfy.samplers
        calculate = comfy.samplers.calculate_sigmas
    steps = int(len(sigmas)) - 1
    if steps < 1:
        return None
    ref = sigmas.detach().float().cpu()
    for total in range(steps, steps * max_factor + 1):
        for name in INFER_SCHEDULERS:
            try:
                full = calculate(model_sampling, name, total).float().cpu()
            except Exception:  # noqa: BLE001 - a scheduler this core does not have
                continue
            tail = full[-(steps + 1):]
            if tail.shape == ref.shape and torch.allclose(tail, ref, atol=1e-4, rtol=1e-4):
                return name, steps / float(total)
    return None


def validate_h3_sigmas(
    sigmas: torch.Tensor,
    *,
    scheduler: str = "simple",
    denoise: float = 1.0,
    video_only: bool = False,
) -> tuple[bool, str]:
    """Legal scheduler wrapper checks for H3 sampling."""
    lines: list[str] = []
    if not torch.is_tensor(sigmas):
        return False, "sigmas must be a torch.Tensor"
    if sigmas.ndim != 1 or len(sigmas) < 2:
        return False, "sigmas must be 1-D with at least 2 values"
    if not bool(torch.isfinite(sigmas).all()):
        return False, "sigmas must be finite"
    if bool(torch.any(sigmas < -1e-4)) or bool(torch.any(sigmas > 1.0 + 1e-4)):
        return False, f"sigmas must stay in [0, 1]; got min={float(sigmas.min()):.4f} max={float(sigmas.max()):.4f}"
    if not bool(torch.all(sigmas[1:] < sigmas[:-1])):
        return False, "sigmas must be strictly decreasing"
    if not bool(torch.isclose(sigmas[0], sigmas.new_tensor(1.0), atol=1e-3, rtol=0.0)):
        lines.append(f"WARNING: first sigma is {float(sigmas[0]):.4f}, expected ~1.0 for full denoise")
    # STRUCTURAL SplitSigmas fingerprint, not a name match.
    #
    # Checking `"split" in scheduler` (below) only catches a scheduler NAMED split —
    # a real SplitSigmas node upstream leaves scheduler="simple" and hands us the
    # truncated tensor, which sailed through. Every legitimate H3 schedule ends at
    # 0.0, including partial denoise: BasicScheduler denoise<1 STARTS lower but
    # still lands on 0. A SplitSigmas high half does not, so a non-zero tail is a
    # clean discriminator that cannot fire on legal partial denoise.
    if not bool(torch.isclose(sigmas[-1], sigmas.new_tensor(0.0), atol=1e-5, rtol=0.0)):
        return False, (
            f"This sigma schedule stops at {float(sigmas[-1]):.6f} instead of 0.0, which means "
            "it is one half of a split schedule. SplitSigmas is illegal on H3 — it desynchronises "
            "the video and audio clocks. Use BasicScheduler's denoise input to sample partially; "
            "that still ends at 0."
        )

    # Curvature guard: on H3 (shift=12), a full-denoise schedule sits at ~0.923 at its midpoint.
    # An unshifted linear 1.0 -> 0.0 curve (e.g. NKDSigmasCurve) sits at ~0.50 and wastes most steps.
    if float(denoise) >= 0.99 and len(sigmas) >= 6:
        mid = float(sigmas[len(sigmas) // 2])
        if mid < 0.72:
            lines.append(
                f"WARNING: sigma midpoint is {mid:.3f} (< 0.72) — this looks like an unshifted linear "
                "curve rather than H3's shift=12 schedule (expected ~0.92 at midpoint). "
                "Use BasicScheduler(simple) wired to the H3 model."
            )

    sched = (scheduler or "simple").lower()
    if sched not in ("simple", "sgm_uniform", "karras", "exponential", "beta"):
        lines.append(f"WARNING: scheduler '{scheduler}' is uncommon for H3; prefer 'simple'")
    if sched != "simple":
        if video_only:
            lines.append(
                f"NOTE: non-simple scheduler '{scheduler}' with video_only=True (audio A/B skipped)."
            )
        else:
            lines.append(
                "OFF-CONTRACT: non-simple scheduler — run an audio A/B against simple before delivery."
            )
    if float(denoise) < 0.999:
        lines.append(
            f"partial denoise={denoise:.3f} — strength is BasicScheduler denoise, never SplitSigmas on H3"
        )
    if "split" in sched or "bong" in sched:
        return False, "SplitSigmas and bong_tangent are illegal on H3 — use BasicScheduler denoise"
    ok = True
    report = "H3 sigma schedule OK\n" + "\n".join(lines) if lines else "H3 sigma schedule OK"
    return ok, report


def validate_turbo_step_contract(
    sigmas: torch.Tensor,
    contract: tuple[int, int, int],
) -> tuple[bool, list[str]]:
    """Enforce turbo step contract stashed by MiniMaxH3_TurboLoRA.

    contract = (target_steps, warn_above, refuse_above).
    """
    target, warn_above, refuse_above = (int(contract[0]), int(contract[1]), int(contract[2]))
    steps = int(len(sigmas)) - 1
    notes: list[str] = []
    ok = True
    if steps > refuse_above:
        ok = False
        notes.append(
            f"REFUSE: {steps} steps > turbo refuse limit {refuse_above} "
            f"(contract {contract})"
        )
    elif steps > warn_above:
        notes.append(
            f"WARNING: {steps} steps > turbo warn threshold {warn_above} "
            f"(target {target})"
        )
    elif steps != target:
        notes.append(
            f"NOTE: turbo target is {target} steps; schedule has {steps}"
        )
    return ok, notes


DENOISE_LADDERS = ("stock", "trained", "trained_snap")
MICRO_STEP = 1e-3   # a start this close above a trained sigma is snapped onto it (no near-zero first step)


def trained_denoise_ladder(sigmas: torch.Tensor, trained: torch.Tensor, mode: str) -> tuple[torch.Tensor, str]:
    """C2C S7 (N2): rebuild a PARTIAL-denoise schedule from a distilled model's own full ladder.

    `trained` = the full-denoise ladder the LoRA was tuned on (e.g. simple, 8 steps, ending at 0). BasicScheduler at
    denoise < 1 instead keeps the tail of a longer ladder, so most of its sigmas (and its step density) were never
    trained (h3tw_checks.json M5). mode 'trained' keeps the start sigma, then every trained sigma below it;
    'trained_snap' starts on the largest trained sigma <= the start (a little less denoise, every step trained).
    Full-denoise schedules (start at the ladder top) and mode 'stock' come back unchanged. Returns (sigmas, note)."""
    if mode not in DENOISE_LADDERS:
        raise ValueError(f"denoise_ladder must be one of {DENOISE_LADDERS}, got {mode!r}")
    if mode == "stock":
        return sigmas, ""
    tr = trained.detach().float().cpu()
    src = sigmas.detach().float().cpu()
    start = float(src[0])
    if start >= float(tr[0]) - 1e-4:
        return sigmas, (f"denoise_ladder={mode}: full denoise (start {start:.4f} = trained top) - sigmas unchanged")
    below = [float(v) for v in tr if float(v) < start - 1e-6]
    if not below or below[0] <= 0.0:
        # nothing trained between the start and 0: one step from the start
        out = [start, 0.0]
        note = (f"denoise_ladder={mode}: start {start:.4f} is below every trained sigma > 0 - one step to 0")
    elif mode == "trained_snap" or start - below[0] < MICRO_STEP:
        out = below
        note = (f"denoise_ladder={mode}: start {start:.4f} snapped to trained sigma {below[0]:.4f}"
                + (" (micro first step avoided)" if mode == "trained" else ""))
    else:
        out = [start] + below
        note = f"denoise_ladder=trained: start {start:.4f} kept, then the trained sigmas below it"
    res = torch.tensor(out, dtype=sigmas.dtype if sigmas.is_floating_point() else torch.float32,
                       device=sigmas.device)
    note += (f"; {len(src) - 1} stock steps -> {len(out) - 1} trained steps "
             f"[{', '.join(f'{v:.3f}' for v in out)}]")
    return res, note


def format_sigma_inspector_table(
    sigmas: torch.Tensor,
    *,
    shift_video: float = TRAINED_SHIFT_VIDEO,
    shift_audio: float = TRAINED_SHIFT_AUDIO,
) -> str:
    """P2 backend: markdown table of σv, σa, analytic + FD dσa/dσv per step."""
    sv = float(shift_video)
    sa = float(shift_audio)
    sig_list = [float(s) for s in sigmas.tolist()]
    rows = [
        "step | sigma_v | sigma_a | dsigma_a/dsigma_v (analytic) | dsigma_a/dsigma_v (fd) | carry σv/σa | effective_denoise_v"
    ]
    for i, sig_v in enumerate(sig_list):
        row = _inspector_step_row(i, sig_v, sig_list, shift_video=sv, shift_audio=sa)
        rows.append(
            f"{row['step']:4d} | {row['sigma_v']:7.5f} | {row['sigma_a']:7.5f} | "
            f"{row['dsigma_a_dsigma_v']:24.5f} | {row['dsigma_a_dsigma_v_fd']:22.5f} | "
            f"{row['carry_factor']:11.5f} | {row['effective_denoise_v']:.5f}"
        )
    return "\n".join(rows)


def build_sigma_inspector_json(
    sigmas: torch.Tensor,
    *,
    shift_video: float = TRAINED_SHIFT_VIDEO,
    shift_audio: float = TRAINED_SHIFT_AUDIO,
) -> str:
    """JSON payload for the sigma plot widget — same math as format_sigma_inspector_table."""
    sv = float(shift_video)
    sa = float(shift_audio)
    sig_list = [float(s) for s in sigmas.tolist()]
    steps = [
        _inspector_step_row(i, sig_v, sig_list, shift_video=sv, shift_audio=sa)
        for i, sig_v in enumerate(sig_list)
    ]
    payload = {
        "shift_video": sv,
        "shift_audio": sa,
        "trained_shift_video": TRAINED_SHIFT_VIDEO,
        "trained_shift_audio": TRAINED_SHIFT_AUDIO,
        "sigmas_v": sig_list,
        "steps": steps,
    }
    return json.dumps(payload, separators=(",", ":"))
