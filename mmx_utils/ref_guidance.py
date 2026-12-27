"""H3 decoupled reference guidance (C2C L9.468, R1 of docs/research/h3_outcome_boost_papers_2026-12-06.md).

    v_out = v(x | text, ref) + w_ref * ( v(x | text, ref) - v(x | text, no ref) )

Prior art: InstructPix2Pix dual guidance (arXiv 2211.09800) and Phantom (arXiv 2502.11079); maths re-derived here.
Works at cfg 1 (turbo): it is a DIFFUSION_MODEL wrapper (core comfy/ldm/minimax/model.py runs every forward through
`get_all_wrappers(WrappersMP.DIFFUSION_MODEL, transformer_options)`), not a cfg function.

The no-reference pass drops the PICTURE references and their condition latents from the minimax payload but KEEPS the
driving videos, audio references and keyframes (the I2V first frame / FL2VA anchors) and their latents, so those are in
both passes and are not amplified. With no picture reference there is nothing to guide and only one pass runs.
The prebuilt `layout` is dropped too, so core rebuilds a PackedLayout(keyframes=..., refs=kept) for the shorter
sequence; the unpatchified outputs have the same shape in both passes.
"""

from __future__ import annotations

import logging

import torch

_LOG = logging.getLogger(__name__)
WRAPPER_KEY = "mmx_reference_guidance"


def no_ref_payload(payload: dict | None) -> dict | None:
    """Copy of the H3 payload without IMAGE identity references; driving videos (<Video 1>) and keyframes are KEPT.

    Core builds cond_video_latents / cond_audio_latents as keyframe latents first, then reference latents
    in order. Returns None when there are no image refs to strip."""
    p = payload or {}
    refs = p.get("refs")
    if not refs:
        return None
    kept_refs = [r for r in refs if str(r.get("kind", "")) != "image"]
    if len(kept_refs) == len(refs):
        return None
    kfs = p.get("keyframes") or []
    n_kf_v = sum(1 for kf in kfs if kf.get("latent") is not None)
    n_kf_a = sum(1 for kf in kfs if kf.get("audio_latent") is not None)
    out = {k: v for k, v in p.items() if k not in ("layout",)}
    if kept_refs:
        out["refs"] = kept_refs
    else:
        out.pop("refs", None)
    if "cond_video_latents" in p:
        all_v = list(p["cond_video_latents"])
        kf_v = all_v[:n_kf_v]
        ref_v = [r["latent"] for r in kept_refs if "latent" in r and r.get("latent") is not None]
        out["cond_video_latents"] = kf_v + ref_v
    if "cond_audio_latents" in p:
        all_a = list(p["cond_audio_latents"])
        kf_a = all_a[:n_kf_a]
        ref_a = [r["audio_latent"] for r in kept_refs if r.get("audio_latent") is not None]
        out["cond_audio_latents"] = kf_a + ref_a
    return out


def _sigma_of(timestep, transformer_options) -> float | None:
    sig = (transformer_options or {}).get("sigmas")
    try:
        if sig is not None:
            return float(torch.as_tensor(sig).flatten()[0].item())
        return float(torch.as_tensor(timestep).flatten()[0].item()) / 1000.0   # H3 timestep = sigma * 1000
    except Exception:  # noqa: BLE001 - a weird sigma must not kill sampling
        return None


def combine(full, no_ref, w: float):
    """full + w * (full - no_ref), per stream ([video, audio] list or one tensor)."""
    if isinstance(full, (list, tuple)):
        return [f + w * (f - n) for f, n in zip(full, no_ref)]
    return full + w * (full - no_ref)


class ReferenceGuidance:
    """DIFFUSION_MODEL wrapper. `sigma_start >= sigma_end` (sigma runs high to low); inclusive window."""

    def __init__(self, w_ref: float, sigma_start: float, sigma_end: float):
        self.w_ref = float(w_ref)
        self.sigma_start, self.sigma_end = float(sigma_start), float(sigma_end)
        self.stats = {"guided": 0, "passed": 0}

    def active(self, timestep, transformer_options) -> bool:
        cou = (transformer_options or {}).get("cond_or_uncond")
        if cou is not None and 0 not in cou:
            return False                                       # negative pass alone: plain
        sigma = _sigma_of(timestep, transformer_options)
        if sigma is None:
            return True
        lo, hi = min(self.sigma_start, self.sigma_end), max(self.sigma_start, self.sigma_end)
        return lo - 1e-6 <= sigma <= hi + 1e-6

    def __call__(self, executor, x, timestep, context, transformer_options, minimax_payload=None, **kwargs):
        noref = no_ref_payload(minimax_payload) if self.w_ref != 0.0 else None
        if noref is None or not self.active(timestep, transformer_options):
            self.stats["passed"] += 1
            return executor(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs)
        # no-ref first, then the real pass, so transformer_options["minimax_h3_layout"] ends as the full layout
        noref_opts = dict(transformer_options or {}, mmx_ref_guidance_noref=True)
        out_noref = executor(x, timestep, context, noref_opts, minimax_payload=noref, **kwargs)
        if isinstance(out_noref, (list, tuple)):
            out_noref = [t.clone() for t in out_noref]         # core may reuse buffers under malloc graphs
        else:
            out_noref = out_noref.clone()
        out = executor(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs)
        cou = (transformer_options or {}).get("cond_or_uncond")
        if cou is not None and len(cou) > 1 and any(c != 0 for c in cou):
            # Apply reference guidance strictly on conditional batch entries (cond_or_uncond == 0).
            if isinstance(out, (list, tuple)):
                guided = []
                for f, n in zip(out, out_noref):
                    g = f.clone()
                    step = int(f.shape[0]) // len(cou)
                    for ci, cv in enumerate(cou):
                        if cv == 0:
                            sl = slice(ci * step, (ci + 1) * step)
                            g[sl] = f[sl] + self.w_ref * (f[sl] - n[sl])
                    guided.append(g)
                self.stats["guided"] += 1
                return guided
            g = out.clone()
            step = int(out.shape[0]) // len(cou)
            for ci, cv in enumerate(cou):
                if cv == 0:
                    sl = slice(ci * step, (ci + 1) * step)
                    g[sl] = out[sl] + self.w_ref * (out[sl] - out_noref[sl])
            self.stats["guided"] += 1
            return g
        self.stats["guided"] += 1
        return combine(out, out_noref, self.w_ref)


def install(model, w_ref: float, sigma_start: float, sigma_end: float):
    """Adds the wrapper to `model` (already a clone). w_ref == 0 must not call this (bit-identical path)."""
    import comfy.patcher_extension as pe

    guide = ReferenceGuidance(w_ref, sigma_start, sigma_end)
    model.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, guide)
    return guide
