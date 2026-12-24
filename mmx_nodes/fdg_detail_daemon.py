# Code2Collapse, 2026-12-24. GPL-3.0 as part of ComfyUI-MiniMaxSuite.
"""MiniMaxH3_FDG (Frequency-Decoupled Guidance + APG) and MiniMaxH3_DetailDaemon (Shift-Aware Sigma Booster)."""

from __future__ import annotations

import sys
from pathlib import Path

from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.fdg_detail_daemon import make_fdg_post_cfg_hook, perturb_sigmas_detail_daemon


def _pack_unpack():
    try:
        from comfy.utils import pack_latents, unpack_latents
        return pack_latents, unpack_latents
    except Exception:  # noqa: BLE001
        import math
        import torch

        def _fallback_pack(xs):
            shapes = [tuple(x.shape) for x in xs]
            if len(xs) == 1:
                return xs[0], shapes
            flat = [x.reshape(x.shape[0], 1, -1) for x in xs]
            return torch.cat(flat, dim=-1), shapes

        def _fallback_unpack(packed, shapes):
            if not shapes or len(shapes) == 1:
                return [packed]
            b = packed.shape[0]
            out, off = [], 0
            for sh in shapes:
                n = math.prod(sh[1:]) if len(sh) > 1 else 1
                out.append(packed[:, :, off:off + n].reshape(b, *sh[1:]))
                off += n
            return out

        return _fallback_pack, _fallback_unpack


class MiniMaxH3_FDG(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_FDG",
            display_name="H3 Frequency-Decoupled Guidance (FDG + APG)",
            category="MiniMax H3/Sampling",
            description=(
                "Frequency-Decoupled Guidance (arXiv:2506.19713) + Adaptive Projected Guidance (arXiv:2410.02416) "
                "for MiniMax H3 Video & Image DiTs.\n\n"
                "Splits CFG (cond - uncond) into spatial low-frequency (macro color, iridescent sheen, lighting) "
                "and high-frequency (feather barbules, fur strands, skin pores), applying strong guidance strictly "
                "to fine micro-detail while keeping low-frequency color photographic and burn-free.\n\n"
                "Safe under BasicGuider (CFG=1.0): never divides or explodes on ComfyUI's zero uncond tensor; "
                "use self_hf_boost (0.05-0.18) for FreqFlow late-step micro-detail sharpening even at CFG=1.0."
            ),
            inputs=[
                io.Model.Input("model", tooltip="MODEL to patch (works on H3 Video Ref2VA, H3 Image, Qwen, Flux)."),
                io.Float.Input(
                    "guidance_scale_high", default=5.5, min=0.5, max=15.0, step=0.1,
                    tooltip="CFG scale applied to high-frequency spatial bands (feather barbules, fur strands, pores). "
                            "Active when CFG > 1.0 with a negative prompt.",
                ),
                io.Float.Input(
                    "guidance_scale_low", default=1.8, min=0.5, max=10.0, step=0.1,
                    tooltip="CFG scale applied to low-frequency color/lighting structure (keeps iridescent blues & "
                            "shadows clean without burning).",
                ),
                io.Int.Input(
                    "pyramid_levels", default=2, min=1, max=4,
                    tooltip="Spatial Laplacian pyramid depth (2 = standard H3 latent split; 3 = wider macro low-band).",
                ),
                io.Float.Input(
                    "apg_parallel_weight", default=0.25, min=0.0, max=1.0, step=0.05,
                    tooltip="APG parallel component retention on low-freq CFG delta (0.0 = pure orthogonal/zero burn, "
                            "0.25 = natural color punch, 1.0 = APG off).",
                ),
                io.Float.Input(
                    "apg_norm_threshold", default=0.0, min=0.0, max=50.0, step=0.5,
                    tooltip="Optional APG L2 norm cap on low-frequency guidance delta (0 = off).",
                    extra_dict={"c2c_section": "Advanced"},
                ),
                io.Float.Input(
                    "self_hf_boost", default=0.08, min=0.0, max=0.40, step=0.01,
                    tooltip="FreqFlow late-step high-frequency latent residual boost (works even at CFG=1.0 / "
                            "BasicGuider!). 0.06-0.14 sharpens feather barbs & fur strands with zero color shift.",
                ),
                io.Float.Input(
                    "start_percent", default=0.0, min=0.0, max=0.95, step=0.05,
                    tooltip="True linear sampling progress (shift=12 inverted) where FDG activates.",
                    extra_dict={"c2c_section": "Schedule"},
                ),
                io.Float.Input(
                    "end_percent", default=0.85, min=0.05, max=1.0, step=0.05,
                    tooltip="True linear sampling progress where FDG releases cleanly for final micro-convergence.",
                    extra_dict={"c2c_section": "Schedule"},
                ),
            ],
            outputs=[
                io.Model.Output("model", tooltip="Cloned MODEL with FDG + APG post-CFG hook installed."),
                io.String.Output("report", tooltip="Summary of active FDG/APG parameters."),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        guidance_scale_high: float = 5.5,
        guidance_scale_low: float = 1.8,
        pyramid_levels: int = 2,
        apg_parallel_weight: float = 0.25,
        apg_norm_threshold: float = 0.0,
        self_hf_boost: float = 0.08,
        start_percent: float = 0.0,
        end_percent: float = 0.85,
    ) -> io.NodeOutput:
        patched = model.clone()
        pack_fn, unpack_fn = _pack_unpack()
        hook = make_fdg_post_cfg_hook(
            guidance_scale_high=float(guidance_scale_high),
            guidance_scale_low=float(guidance_scale_low),
            levels=int(pyramid_levels),
            apg_parallel_weight=float(apg_parallel_weight),
            apg_norm_threshold=float(apg_norm_threshold),
            self_hf_boost=float(self_hf_boost),
            start_percent=float(start_percent),
            end_percent=float(end_percent),
            pack_fn=pack_fn,
            unpack_fn=unpack_fn,
        )
        patched.set_model_sampler_post_cfg_function(hook)
        report = (
            f"H3 FDG + APG active: s_high={guidance_scale_high:.2f}, s_low={guidance_scale_low:.2f}, "
            f"levels={pyramid_levels}, apg_par={apg_parallel_weight:.2f}, "
            f"self_hf_boost={self_hf_boost:.2f}, window={start_percent:.0%}-{end_percent:.0%}."
        )
        return io.NodeOutput(patched, report)


class MiniMaxH3_DetailDaemon(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_DetailDaemon",
            display_name="H3 Detail Daemon (Shift-Aware Sigma Booster)",
            category="MiniMax H3/Sampling",
            description=(
                "Flow-Matching DetailDaemon sigma optimizer built specifically for MiniMax H3's shift=12 schedule "
                "(inspired by DetailDaemon + FreqFlow CVPR 2026).\n\n"
                "Inverts H3's flow shift via sigma_to_t() so detail_amount and detail_focus target the exact "
                "mid-to-late high-frequency window (20%-80% true progress) where feather barbules, fur strands, "
                "and skin pores crystallize — without altering composition or breaking endpoint monotonicity."
            ),
            inputs=[
                io.Sigmas.Input("sigmas", tooltip="Input SIGMAS from BasicScheduler / LegalScheduler / Beta."),
                io.Float.Input(
                    "detail_amount", default=0.20, min=-0.50, max=0.60, step=0.02,
                    tooltip="Positive values (0.15-0.30) lift mid-late sigmas to synthesize finer feather/fur micro-detail; "
                            "negative values smooth texture.",
                ),
                io.Float.Input(
                    "detail_focus", default=0.25, min=0.0, max=0.60, step=0.05,
                    tooltip="Concentrates step density inside [start_percent, end_percent] so the ODE solver spends "
                            "more function evaluations resolving high-frequency strands.",
                ),
                io.Float.Input(
                    "start_percent", default=0.20, min=0.0, max=0.90, step=0.05,
                    tooltip="True linear progress where micro-detail boost begins (after global composition locks).",
                ),
                io.Float.Input(
                    "end_percent", default=0.80, min=0.10, max=1.0, step=0.05,
                    tooltip="True linear progress where micro-detail boost tapers back to clean convergence.",
                ),
                io.Float.Input(
                    "shift_video", default=12.0, min=1.0, max=24.0, step=0.5,
                    tooltip="Model flow shift (12.0 for MiniMax H3 Video, 3.0 for H3 Image / Flux).",
                ),
            ],
            outputs=[
                io.Sigmas.Output("sigmas", tooltip="Detail-optimized monotonic SIGMAS for SamplerCustomAdvanced."),
                io.String.Output("report", tooltip="Summary of sigma adjustments."),
            ],
        )

    @classmethod
    def execute(
        cls,
        sigmas,
        detail_amount: float = 0.20,
        detail_focus: float = 0.25,
        start_percent: float = 0.20,
        end_percent: float = 0.80,
        shift_video: float = 12.0,
    ) -> io.NodeOutput:
        out = perturb_sigmas_detail_daemon(
            sigmas,
            detail_amount=float(detail_amount),
            start_percent=float(start_percent),
            end_percent=float(end_percent),
            shift_video=float(shift_video),
            detail_focus=float(detail_focus),
        )
        max_delta = float((out.float() - sigmas.float()).abs().max().item()) if sigmas.numel() else 0.0
        report = (
            f"H3 DetailDaemon ({int(sigmas.numel()) - 1} steps, shift={shift_video:g}): "
            f"detail_amount={detail_amount:+.2f}, focus={detail_focus:.2f}, "
            f"window={start_percent:.0%}-{end_percent:.0%}, max_sigma_delta={max_delta:.4f}."
        )
        return io.NodeOutput(out, report)
