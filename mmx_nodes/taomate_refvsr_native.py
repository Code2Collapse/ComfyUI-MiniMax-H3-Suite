# Code2Collapse, 2026-12-24. GPL-3.0 as part of ComfyUI-MiniMaxSuite.
"""Native in-process ComfyUI nodes for TaoMate-RefVSR (3D Latent Upscaler + Rank-128 Ref2VA Adapter)."""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import torch
from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.taomate_refvsr import (
    build_taomate_lora_patches,
    compute_target_latent_hw,
    discover_refvsr_file,
    load_taomate_upscaler,
)

try:
    import comfy.model_management as _mm
except Exception:  # noqa: BLE001
    _mm = None


def _default_refvsr_dir() -> str:
    fallback = "/mnt/data/comfyui-models/minimax-refvsr"
    try:
        import folder_paths
        mroot = getattr(folder_paths, "models_dir", "") or ""
        if mroot:
            cand = Path(mroot) / "minimax-refvsr"
            if cand.is_dir():
                return str(cand)
    except Exception:  # noqa: BLE001
        pass
    return fallback


class MiniMaxH3_TaoMateLatentUpscaler(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_TaoMateLatentUpscaler",
            display_name="H3 TaoMate-RefVSR 3D Latent Upscaler (Native)",
            category="MiniMax H3/Upscale",
            description=(
                "Native in-process 32-bit/BF16 TaoMate-RefVSR 3D Latent Upscaler (zero subprocess, zero 8-bit MP4 "
                "roundtrip, full resolution & aspect control).\n\n"
                "Accepts standard H3 video latents OR nested H3 AV latents (preserving audio untouched), upscaling "
                "smoothly to arbitrary 32px-aligned resolutions up to 4K before reference-guided refinement."
            ),
            inputs=[
                io.Latent.Input("samples", tooltip="Input H3 video or nested AV LATENT to upscale."),
                io.Combo.Input(
                    "resolution_mode",
                    options=["scale_factor", "target_short_edge", "target_long_edge", "exact_width_height"],
                    default="scale_factor",
                    tooltip="How to compute the target upscaled resolution (snapped to 32px H3 patch grid).",
                ),
                io.Float.Input(
                    "scale_factor", default=2.0, min=1.0, max=4.0, step=0.1,
                    tooltip="Spatial upscale factor when resolution_mode = scale_factor (2.0 = 2x linear / 4x pixels).",
                ),
                io.Int.Input(
                    "target_edge", default=1440, min=256, max=4096, step=32,
                    tooltip="Target short/long edge in pixels when resolution_mode is target_short_edge / target_long_edge.",
                ),
                io.Int.Input(
                    "target_width", default=2048, min=256, max=4096, step=32,
                    tooltip="Target pixel width when resolution_mode = exact_width_height.",
                ),
                io.Int.Input(
                    "target_height", default=2048, min=256, max=4096, step=32,
                    tooltip="Target pixel height when resolution_mode = exact_width_height.",
                ),
                io.String.Input(
                    "weights_dir", default="",
                    tooltip="Directory containing TaoLiveAIGC/TaoMate-RefVSR upsampler.safetensors (empty = auto-discover).",
                    extra_dict={"c2c_section": "Weights"},
                ),
            ],
            outputs=[
                io.Latent.Output("samples", tooltip="Upscaled H3 video (or AV) LATENT ready for TaoMate-RefVSR refinement."),
                io.Int.Output("width", tooltip="Upscaled pixel width (32px aligned)."),
                io.Int.Output("height", tooltip="Upscaled pixel height (32px aligned)."),
                io.String.Output("report", tooltip="Geometry and memory report."),
            ],
        )

    @classmethod
    def execute(
        cls,
        samples: dict,
        resolution_mode: str = "scale_factor",
        scale_factor: float = 2.0,
        target_edge: int = 1440,
        target_width: int = 2048,
        target_height: int = 2048,
        weights_dir: str = "",
    ) -> io.NodeOutput:
        if _mm is not None:
            _mm.throw_exception_if_processing_interrupted()
        lat = samples["samples"]
        is_nested = bool(getattr(lat, "is_nested", False))
        if is_nested:
            parts = list(lat.unbind())
            vid = parts[0]
        else:
            parts = None
            vid = lat

        if vid.ndim != 5:
            raise ValueError(f"MiniMaxH3_TaoMateLatentUpscaler expects 5D video latent [B,24,T,H,W], got {tuple(vid.shape)}")

        b, c, lt, lh, lw = vid.shape
        out_lh, out_lw = compute_target_latent_hw(
            int(lh), int(lw),
            mode=resolution_mode,
            scale=float(scale_factor),
            target_edge=int(target_edge),
            target_width=int(target_width),
            target_height=int(target_height),
        )

        upsampler_path = discover_refvsr_file("upsampler.safetensors", weights_dir or _default_refvsr_dir())
        dev = _mm.get_torch_device() if _mm is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if _mm is not None and dev.type == "cuda":
            _mm.free_memory(4 * 1024 ** 3, dev)

        # loaded per run and freed below: a module-level cache kept 1.4 GB of RAM that no unload button could release
        model = load_taomate_upscaler(upsampler_path, device=dev)
        try:
            with torch.inference_mode():
                first_param = next(model.parameters(), None)
                in_dtype = torch.float32 if dev.type == "cuda" else (first_param.dtype if first_param is not None else torch.float32)
                x = vid.to(device=dev, dtype=in_dtype)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    up = model(x, (int(lt), int(out_lh), int(out_lw)))
                up = up.to(device=vid.device, dtype=vid.dtype)
        finally:
            del model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        out_dict = dict(samples)
        if "mmx_geometry" in out_dict:
            geom = dict(out_dict["mmx_geometry"])
            geom["encoded_px"] = [out_lw * 16, out_lh * 16]
            geom["latent"] = [int(lt), int(out_lh), int(out_lw)]
            out_dict["mmx_geometry"] = geom
        if is_nested and parts is not None:
            from comfy.nested_tensor import NestedTensor
            parts[0] = up
            out_dict["samples"] = NestedTensor(parts)
        else:
            out_dict["samples"] = up

        # Resize noise_mask (both plain 5D Tensor and H3 joint-AV NestedTensor) so masked workflows stay 1:1 aligned
        def _resize_v_mask(m_t: torch.Tensor) -> torch.Tensor:
            if tuple(m_t.shape[-2:]) == (out_lh, out_lw):
                return m_t
            if m_t.ndim == 5:
                mb, mc, mt, mh, mw = m_t.shape
                resized = torch.nn.functional.interpolate(
                    m_t.float().reshape(mb * mc * mt, 1, mh, mw),
                    size=(out_lh, out_lw), mode="bilinear", align_corners=False,
                ).reshape(mb, mc, mt, out_lh, out_lw)
                return resized.to(dtype=m_t.dtype, device=m_t.device)
            if m_t.ndim == 4:
                resized = torch.nn.functional.interpolate(
                    m_t.float(), size=(out_lh, out_lw), mode="bilinear", align_corners=False,
                )
                return resized.to(dtype=m_t.dtype, device=m_t.device)
            return m_t

        if "noise_mask" in out_dict and out_dict["noise_mask"] is not None:
            nm_obj = out_dict["noise_mask"]
            if getattr(nm_obj, "is_nested", False) and hasattr(nm_obj, "unbind"):
                from comfy.nested_tensor import NestedTensor
                nm_parts = list(nm_obj.unbind())
                if nm_parts:
                    nm_parts[0] = _resize_v_mask(nm_parts[0])
                out_dict["noise_mask"] = NestedTensor(tuple(nm_parts))
            elif isinstance(nm_obj, torch.Tensor):
                out_dict["noise_mask"] = _resize_v_mask(nm_obj)

        out_pw, out_ph = out_lw * 16, out_lh * 16
        report = (
            f"TaoMate-RefVSR 3D Latent Upscaler (native BF16): "
            f"{lw*16}x{lh*16} (lat {lt}x{lh}x{lw}) -> {out_pw}x{out_ph} (lat {lt}x{out_lh}x{out_lw}), "
            f"weights={upsampler_path.name}."
        )
        return io.NodeOutput(out_dict, int(out_pw), int(out_ph), report)


class MiniMaxH3_TaoMateAdapter(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_TaoMateAdapter",
            display_name="H3 TaoMate-RefVSR Adapter Patch (Native)",
            category="MiniMax H3/Upscale",
            description=(
                "Patches ComfyUI's loaded MiniMax-H3 Ref2VA model directly with TaoMate-RefVSR's rank-128 RAW "
                "reference super-resolution adapter (adapter.safetensors, all 208 DiT + TokenRefiner projections).\n\n"
                "Works seamlessly with MiniMaxH3_FDG, MiniMaxH3_DetailDaemon, MiniMaxH3_LoadCrispVAE, and "
                "MiniMaxH3_TaggedReferenceToVideo — supply high-res reference photo(s) (<Picture 1>) and refine "
                "upscaled latents at denoise 0.35-0.65 in 4-12 steps."
            ),
            inputs=[
                io.Model.Input("model", tooltip="Loaded MiniMax-H3 Ref2VA MODEL from UNETLoader."),
                io.Float.Input(
                    "strength", default=1.0, min=0.0, max=1.5, step=0.05,
                    tooltip="Adapter patch strength (1.0 = exact TaoMate-RefVSR reference super-resolution strength; "
                            "0.6-0.85 = subtler detail preservation).",
                ),
                io.String.Input(
                    "weights_dir", default="",
                    tooltip="Directory containing TaoLiveAIGC/TaoMate-RefVSR adapter.safetensors (empty = auto-discover).",
                    extra_dict={"c2c_section": "Weights"},
                ),
            ],
            outputs=[
                io.Model.Output("model", tooltip="Cloned MiniMax-H3 MODEL patched with TaoMate-RefVSR rank-128 adapter."),
                io.String.Output("report", tooltip="Number of matched DiT projections patched."),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        strength: float = 1.0,
        weights_dir: str = "",
    ) -> io.NodeOutput:
        s = float(strength)
        if abs(s) <= 1e-6:
            return io.NodeOutput(model, "TaoMate-RefVSR Adapter bypassed (strength=0).")
        adapter_path = discover_refvsr_file("adapter.safetensors", weights_dir or _default_refvsr_dir())
        patches = build_taomate_lora_patches(adapter_path, dtype=torch.bfloat16, rank_alpha=128.0)
        detected_rank = 128
        for _val in patches.values():
            _w = getattr(_val, "weights", None) if not isinstance(_val, tuple) else (_val[1] if len(_val) > 1 else None)
            if _w is not None and len(_w) >= 2 and hasattr(_w[1], "shape") and len(_w[1].shape) >= 1:
                detected_rank = int(_w[1].shape[0])
                break
        patched = model.clone()
        loaded_keys = patched.add_patches(patches, s)
        if len(loaded_keys) == 0:
            raise ValueError(
                f"TaoMate-RefVSR Adapter matched 0/{len(patches)} projections in this model — "
                "ensure a MiniMax-H3 Ref2VA model is connected."
            )
        report = (
            f"TaoMate-RefVSR Adapter patched: {len(loaded_keys)}/{len(patches)} H3 projections "
            f"(rank={detected_rank}, strength={s:.2f}, file={adapter_path.name})."
        )
        return io.NodeOutput(patched, report)
