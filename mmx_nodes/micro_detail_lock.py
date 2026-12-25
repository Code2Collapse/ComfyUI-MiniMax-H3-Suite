# Code2Collapse, 2026-12-24. GPL-3.0 as part of ComfyUI-MiniMaxSuite.
"""MiniMaxH3_MicroDetailLock — 32-bit Linear 3-Band Frequency Separation + HOG Strand Boost + Flow HF Lock."""

from __future__ import annotations

import sys
from pathlib import Path

from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.device import run_with_cpu_fallback
from mmx_utils.interrupt_check import check as _c2c_check_interrupt
from mmx_utils.micro_detail_lock import process_micro_detail_lock

try:
    import comfy.model_management as _mm
except Exception:  # noqa: BLE001
    _mm = None


class MiniMaxH3_MicroDetailLock(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_MicroDetailLock",
            display_name="H3 Micro-Detail Lock (32-bit Flow 3-Band)",
            category="MiniMax H3/Finish",
            description=(
                "32-bit float linear 3-band frequency separation with HOG structure-tensor strand gating, "
                "backlit rim halo clamping, optical-flow high-frequency temporal lock, and optional HF donor fusion.\n\n"
                "Built for feature-film feather barbules, fur tips, iridescent plumage, and fine hair:\n"
                "• Band 0 (Low / macro lighting & iridescence): preserved 100% untouched.\n"
                "• Band 1 (Mid / 4-12 px feather scales & covert bars): gentle micro-contrast lift.\n"
                "• Band 2 (High / 1-3 px barbules & fur shafts): coherence-gated strand boost locked frame-to-frame "
                "via forward-backward optical flow so sharp strands never shimmer or boil.\n"
                "• Backlit Rim Halo Clamp prevents dark ringing around backlit crests against bright sky.\n"
                "• Optional hf_donor grafts Band 2 micro-strands from RelayVSR / TaoMate-RefVSR onto clean main frames."
            ),
            inputs=[
                io.Image.Input("images", tooltip="Primary 32-bit float IMAGE batch [B, H, W, 3] to sharpen & stabilize."),
                io.Float.Input(
                    "fine_boost", default=0.45, min=0.0, max=2.0, step=0.05,
                    tooltip="Band 2 (1-3 px barbules/fur shafts) gain. 0.35-0.65 = crisp film look.",
                ),
                io.Float.Input(
                    "mid_boost", default=0.15, min=0.0, max=1.0, step=0.05,
                    tooltip="Band 1 (4-12 px feather scales & covert bars) micro-contrast lift.",
                ),
                io.Int.Input(
                    "fine_radius", default=2, min=1, max=6,
                    tooltip="Band 2 cutoff radius in pixels (2 = feather barbules / fur strands).",
                ),
                io.Int.Input(
                    "mid_radius", default=8, min=3, max=32,
                    tooltip="Band 1 cutoff radius in pixels (8 = overlapping feather coverts / scales).",
                ),
                io.Float.Input(
                    "strand_coherence_gate", default=0.65, min=0.0, max=1.0, step=0.05,
                    tooltip="HOG structure-tensor orientation gating: 0.65 boosts aligned barbs/fur strands while "
                            "leaving flat sky & isotropic grain untouched.",
                ),
                io.Float.Input(
                    "backlit_halo_clamp", default=0.85, min=0.0, max=1.0, step=0.05,
                    tooltip="Suppresses dark negative sharpening halos around bright backlit silhouettes (0.85 = clean sky rim).",
                ),
                io.Float.Input(
                    "backlit_threshold", default=0.80, min=0.50, max=0.98, step=0.02,
                    tooltip="Luminance threshold defining bright backlit background regions.",
                    extra_dict={"c2c_section": "Backlit Protection"},
                ),
                io.Float.Input(
                    "temporal_hf_lock", default=0.35, min=0.0, max=0.85, step=0.05,
                    tooltip="Optical-flow temporal EMA lock strictly on Band 2 (eliminates high-frequency barbule boiling "
                            "without ghosting macro motion; 0.0 for single still images).",
                ),
                io.Boolean.Input(
                    "linear_light", default=True,
                    tooltip="Perform 3-band math in 32-bit scene-linear light (Nuke standard) instead of gamma sRGB.",
                ),
                io.Image.Input(
                    "hf_donor", optional=True,
                    tooltip="Optional second video/image pass (e.g. RelayVSR X2 or TaoMate-RefVSR) whose Band 2 "
                            "high-frequency strands are grafted onto images' Band 0+1.",
                ),
                io.Float.Input(
                    "hf_donor_mix", default=0.45, min=0.0, max=1.0, step=0.05, optional=True,
                    tooltip="Blend weight of hf_donor's Band 2 high-frequency strands (0 = ignore donor, 0.45 = hybrid).",
                ),
                io.Mask.Input(
                    "mask", optional=True,
                    tooltip="Optional subject mask (1 = apply micro-detail lock, 0 = leave plate untouched).",
                ),
                io.Mask.Input(
                    "protect_mask", optional=True,
                    tooltip="Optional protection mask (1 = keep original pixels bit-exact).",
                ),
                io.Combo.Input(
                    "input_space", options=["auto", "srgb_0_1", "linear_hdr"], default="auto", optional=True,
                    tooltip="Color space of input images. 'auto' detects linear HDR (>1.0 or <0.0) vs sRGB [0,1].",
                ),
            ],
            outputs=[
                io.Image.Output("images", tooltip="32-bit float sharpened & temporally HF-locked IMAGE batch."),
                io.String.Output("report", tooltip="Summary of strand coherence, flow-locked frames, and settings."),
            ],
        )

    @classmethod
    def execute(
        cls,
        images,
        fine_boost: float = 0.45,
        mid_boost: float = 0.15,
        fine_radius: int = 2,
        mid_radius: int = 8,
        strand_coherence_gate: float = 0.65,
        backlit_halo_clamp: float = 0.85,
        backlit_threshold: float = 0.80,
        temporal_hf_lock: float = 0.35,
        linear_light: bool = True,
        hf_donor=None,
        hf_donor_mix: float = 0.45,
        mask=None,
        protect_mask=None,
        input_space: str = "auto",
    ) -> io.NodeOutput:
        dev = images.device
        if _mm is not None:
            try:
                dev = _mm.get_torch_device()
            except Exception:  # noqa: BLE001
                dev = images.device

        def _work(d):
            return process_micro_detail_lock(
                images,
                fine_radius=int(fine_radius),
                mid_radius=int(mid_radius),
                fine_boost=float(fine_boost),
                mid_boost=float(mid_boost),
                strand_coherence_gate=float(strand_coherence_gate),
                backlit_halo_clamp=float(backlit_halo_clamp),
                backlit_threshold=float(backlit_threshold),
                temporal_hf_lock=float(temporal_hf_lock),
                linear_light=bool(linear_light),
                hf_donor_bhwc=hf_donor,
                hf_donor_mix=float(hf_donor_mix or 0.0),
                mask_bhw=mask,
                protect_mask_bhw=protect_mask,
                check_interrupt=_c2c_check_interrupt,
                work_device=d,
                input_space=str(input_space or "auto"),
            )

        out, stats = run_with_cpu_fallback(_work, device=dev, label="MiniMaxH3_MicroDetailLock")
        out = out.to(device=images.device, dtype=images.dtype)
        report = (
            f"H3 Micro-Detail Lock ({stats['frames']}f @ {stats['resolution']}, "
            f"{'32-bit linear' if stats['linear_light'] else '32-bit sRGB'}): "
            f"fine={fine_boost:.2f} (r={fine_radius}px), mid={mid_boost:.2f} (r={mid_radius}px), "
            f"coherence={stats['avg_strand_coherence']:.3f} (gate={strand_coherence_gate:.2f}), "
            f"halo_clamp={backlit_halo_clamp:.2f}, flow_locked={stats['flow_locked_frames']}/{max(0, stats['frames'] - 1)}f"
            + (f", donor_mix={stats['donor_mix']:.2f}" if stats["donor_mix"] > 0 else "")
            + "."
        )
        return io.NodeOutput(out, report)
