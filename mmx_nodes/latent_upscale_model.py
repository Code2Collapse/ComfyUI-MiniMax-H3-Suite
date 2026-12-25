# PORTED FROM: https://github.com/bbaudio-2025/Comfyui-MMH3-UltimateUpscale@0a8d5ee nodes/nodes.py
# (MMH3LatentUpscaleWithModelParams, MMH3LatentUpscaleParams, upscale_latent) and nodes/h3_latent_upscaler.py
# (upscale_video), MIT, Copyright (c) 2026 bbaudio-2025. Upstream bundles the settings for its Ultimate Upscale; here
# it is one node that upscales the latent itself, so it feeds H3 Split Upscale, H3 Tiled Diffusion or any sampler.
"""H3 Latent Upscale (Model) - resize the video half of an H3 AV latent; the audio half passes through untouched."""

from __future__ import annotations

import logging
import math
import os
import sys
from pathlib import Path

import torch
from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_nodes.av_noise_mask import _streams, existing_masks  # noqa: E402
from mmx_utils import h3_aspect as A  # noqa: E402
from mmx_utils import h3_latent_upscaler as U  # noqa: E402

LOG = logging.getLogger("MiniMaxSuite.latent_upscale_model")
CATEGORY = "MiniMax H3/Sampling"
_CACHE: dict = {}


TEMPORAL_FOLDER = "h3_temporal_models"     # L9.533: where the H3 temporal upscaler checkpoints are documented to live


def _ensure_temporal_folder():
    """Register models/h3_temporal_models once, unless another pack already did (then its paths are kept)."""
    import folder_paths
    if TEMPORAL_FOLDER not in folder_paths.folder_names_and_paths:
        folder_paths.folder_names_and_paths[TEMPORAL_FOLDER] = (
            [os.path.join(folder_paths.models_dir, TEMPORAL_FOLDER)], set(folder_paths.supported_pt_extensions))


def _temporal_names() -> list[str]:
    """safetensors in models/h3_temporal_models not already listed from latent_upscale_models."""
    try:
        import folder_paths
        _ensure_temporal_folder()
        base = set(folder_paths.get_filename_list(U.FOLDER))
        return [n for n in sorted(folder_paths.get_filename_list(TEMPORAL_FOLDER))
                if U.model_ext(n) in U.SUPPORTED_EXT and n not in base]
    except Exception:  # noqa: BLE001
        return []


def _model_names() -> list[str]:
    try:
        import folder_paths
        names = U.list_models(folder_paths.get_filename_list(U.FOLDER))
    except Exception:  # noqa: BLE001
        names = [U.NO_MODEL]
    # appended after the existing list: the default choice is unchanged. The NO_MODEL placeholder stays first when no
    # LBH file is installed, so the default (and saved workflows holding it) do not switch to a temporal checkpoint.
    return names + _temporal_names()


def _spatial_model_names() -> list[str]:
    """LBH spatial checkpoints only (models/latent_upscale_models): the pre-L9.533 list, for nodes whose default must
    never fall onto a temporal (non-commercial) checkpoint."""
    try:
        import folder_paths
        return U.list_models(folder_paths.get_filename_list(U.FOLDER))
    except Exception:  # noqa: BLE001
        return [U.NO_MODEL]


def _resolve(model_name):
    import folder_paths
    path = folder_paths.get_full_path(U.FOLDER, model_name)
    if path is None:
        try:
            _ensure_temporal_folder()
            path = folder_paths.get_full_path(TEMPORAL_FOLDER, model_name)
        except Exception:  # noqa: BLE001
            path = None
    return path


def _nested(parts):
    import comfy.nested_tensor
    return comfy.nested_tensor.NestedTensor(tuple(parts))


def _parts(latent, what="H3 Latent Upscale"):
    """(video, audio): an H3 audio + video latent, or (S1, spec H3_REGEN_STD) a plain single-stream H3 VIDEO latent
    [B, 24, T, h, w] (VAEEncode output) with audio None. Anything else is refused as before."""
    s = latent.get("samples") if isinstance(latent, dict) else None
    if isinstance(s, torch.Tensor) and s.ndim == 5 and s.shape[1] == 24:
        return s, None
    return _streams(latent, what)


def _pack(video, audio):
    """The same kind of latent the node was given: AV NestedTensor, or a plain video tensor (audio None)."""
    return video if audio is None else _nested((video, audio))


def _vmask(latent):
    """(video mask 5-D or None, audio mask or None) for either latent kind."""
    m = latent.get("noise_mask")
    s = latent.get("samples")
    if isinstance(s, torch.Tensor) and isinstance(m, torch.Tensor):        # video-only latent: a plain video mask
        if m.ndim == 5:
            return m, None
        if m.ndim >= 3 and tuple(m.shape[-3:]) == tuple(s.shape[-3:]):
            return m.reshape((1, 1) + tuple(m.shape[-3:])), None
        return None, None
    vm, am = existing_masks(latent)
    if vm is not None and vm.ndim != 5:
        vm = vm.reshape((1, 1) + tuple(vm.shape[-3:]))
    return vm, am


def _pack_mask(vm, am, audio):
    if audio is None:
        return vm
    return _nested((vm, am if am is not None else torch.ones_like(audio[:, :1])))


def _device(choice: str):
    if choice == "cpu":
        return torch.device("cpu")
    import comfy.model_management as mm
    return mm.get_torch_device()


def load(model_name: str, precision: str, device):
    import folder_paths
    if str(model_name).startswith("("):
        raise U.UpscalerError(f"No H3 latent upscaler found. Put minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors "
                              f"(or _bf16) from {U.WEIGHTS_URL} into models/latent_upscale_models and restart ComfyUI, "
                              "or pick an interpolation method.")
    path = _resolve(model_name)
    if path is None or not os.path.isfile(path):
        raise U.UpscalerError(f"Model file not found: {model_name} (models/latent_upscale_models or "
                              f"models/{TEMPORAL_FOLDER}).")
    key = (path, os.path.getmtime(path), precision)
    model = _CACHE.get(key)
    if model is None:
        _CACHE.clear()
        model = U.build_model(U.load_state_dict(path), os.path.basename(path),
                              U.load_metadata(path)).to(U.DTYPES[precision])
        _CACHE[key] = model
        LOG.info("[H3 Latent Upscale] loaded %s (%s)", os.path.basename(path), precision)
    return model.to(device)


def upscale(latent, method="model", model_name=U.NO_MODEL, width=1280, height=704, device="auto", precision="fp16",
            chunk_latent_steps=0, chunk_overlap_steps=4, offload_model=True, cells=None, spatial_tile_cells=0):
    """``cells`` = (h, w) latent cells to resize to (the sizing planner's content size); else width / height px."""
    video, audio = _parts(latent)
    if method not in U.METHODS:
        raise U.UpscalerError(f"method must be one of {', '.join(U.METHODS)}")
    h_out, w_out = tuple(int(v) for v in cells) if cells is not None else U.target_cells(width, height)
    _, c, t, h, w = video.shape
    if c != 24:
        raise U.UpscalerError(f"expected the 24-channel H3 video latent, got {c} channels")
    lines = [f"video latent {h} x {w} cells ({h * 16} x {w * 16} px), {t} latent steps -> {h_out} x {w_out} cells "
             f"({h_out * 16} x {w_out * 16} px), scale {w_out / w:.3f} x {h_out / h:.3f}; "
             + ("audio untouched" if audio is not None else "video-only latent (no audio stream)")]
    if (h_out, w_out) == (h, w):
        lines.append("target equals the input size: unchanged")
        return dict(latent), "\n".join(lines)
    if method == "model":
        if h_out < h or w_out < w:
            raise U.UpscalerError("The H3 latent upscaler only enlarges (trained for scales 1-4). Use an "
                                  "interpolation method to shrink.")
        dev = _device(device)
        dtype = torch.float32 if dev.type == "cpu" else U.DTYPES[precision]
        if dev.type != "cpu":
            try:     # weights (~0.7 GB fp16) + a few 512-channel activations at the output size
                import comfy.model_management as mm
                mm.free_memory(int(512 * t * h_out * w_out * 2 * 6 + 0.7e9), dev)
            except Exception:  # noqa: BLE001
                pass
        model = load(model_name, "fp32" if dtype == torch.float32 else precision, dev)
        try:
            if int(spatial_tile_cells or 0) > 0:
                up, tnote = run_tiled(model, video, h_out, w_out, dev, dtype, int(chunk_latent_steps),
                                      int(chunk_overlap_steps), int(spatial_tile_cells))
                lines.append(tnote)
            else:
                up = U.run_model(model, video, h_out, w_out, dev, dtype, int(chunk_latent_steps),
                                 int(chunk_overlap_steps))
        finally:
            if offload_model:
                model.to("cpu")
                try:
                    import comfy.model_management as mm
                    mm.soft_empty_cache()
                except Exception:  # noqa: BLE001
                    pass
        ranges = U.chunk_ranges(t, int(chunk_latent_steps), int(chunk_overlap_steps))
        lines.append(f"H3 3D latent upscaler {model_name} on {dev} ({str(dtype).replace('torch.', '')}); "
                     + ("whole clip in one pass" if len(ranges) == 1 else
                        f"{len(ranges)} temporal chunks, cross-faded (approximate: the network's GroupNorm and 3x3x3 "
                        "convolutions see the whole clip)"))
        if getattr(model, "has_temporal", False):
            lines.append("EXPERIMENTAL: a temporal checkpoint used as a spatial upscaler; image quality not A/B "
                         "verified.")
            lines.append(f"checkpoint type: {model.kind} (native_4x {int(model.native_4x)}, max_t_embed "
                         f"{model.max_t_embed:g}); used here as a spatial upscaler at the same step count, so the "
                         "phase embeddings and the de-ghost bridge are loaded but not applied (they act only when "
                         "the frame count changes). Weights licence CC BY-NC 4.0 (non-commercial).")
    else:
        up = U.interpolate_video(video, h_out, w_out, method)
        lines.append(f"{method} interpolation, no model")
    out = dict(latent)
    out["samples"] = _pack(up.to(video.dtype), audio)
    # L9.256 (H3-NODES audit 2026-11-14): nothing describing the OLD size may travel on
    if out.pop("mmx_geometry", None) is not None:
        lines.append("the source geometry record (mmx_geometry) was dropped: it described the size before upscaling")
    vm, am = _vmask(latent)
    if isinstance(latent.get("noise_mask"), torch.Tensor) and vm is None:
        out.pop("noise_mask", None)
        lines.append("WARNING: a plain noise mask (not an H3 audio+video mask) was dropped - it cannot follow the "
                     "resize. Set it again after upscaling (Set AV Noise Mask).")
    sx, sy = w_out / w, h_out / h
    if method == "model" and max(sx, sy) > 4.0:
        lines.append(f"WARNING: scale {max(sx, sy):.2f} is above the 4x the upscaler was trained for; quality may "
                     "drop. Upscale in two passes instead.")
    if method == "model" and abs(sx / sy - 1.0) > 0.02:
        lines.append(f"note: unequal axis scales ({sx:.3f} x {sy:.3f}); the network sees one scale (their mean)")
    if vm is not None:
        vm5 = U.interpolate_video(vm.float(), h_out, w_out, "nearest-exact")
        out["noise_mask"] = _pack_mask(vm5, am, audio)
        lines.append("the video noise mask was resized with it (nearest)")
    return out, "\n".join(lines)


def receptive_radius(model, scale: float) -> int:
    """Spatial receptive radius in INPUT cells, counted from the conv stack (L9.416): conv_in and each ResBlock's
    two 3x3x3 convs add 1 cell each before the resize; after it, out-block convs + conv_out add 1 OUTPUT cell each
    (= 1/scale input cells). TemporalConv is (k,1,1): no spatial reach. Attention blocks (if any) and GroupNorm see
    the whole tile, so tiling is approximate for them whatever the overlap."""
    def k(m):
        ks = getattr(m, "kernel_size", (1, 1, 1))
        return (int(ks[-1]) - 1) // 2
    import torch.nn as nn
    pre = k(model.conv_in) + sum(k(c) for b in model.in_blocks for c in b.modules() if isinstance(c, nn.Conv3d)
                                 and getattr(c, "groups", 1) == 1 and c.kernel_size[-1] > 1)
    post = k(model.conv_out) + sum(k(c) for b in model.out_blocks for c in b.modules() if isinstance(c, nn.Conv3d)
                                   and getattr(c, "groups", 1) == 1 and c.kernel_size[-1] > 1)
    return int(pre + math.ceil(post / max(scale, 1e-6)))


def _axis_tiles(n: int, tile: int, overlap: int, g: int) -> list[tuple[int, int]]:
    """[(start, end)) input ranges covering [0, n); starts and sizes are multiples of g (so the output grid of
    every tile lines up exactly with the whole-image resize)."""
    tile = max(g, (tile // g) * g)
    if tile >= n:
        return [(0, n)]
    step = max(g, ((tile - overlap) // g) * g)
    out, s = [], 0
    while s + tile < n:
        out.append((s, s + tile))
        s += step
    last = max(out[-1][0] + g, ((n - tile) // g) * g)       # flush with the edge, on the grid (g divides n)
    out.append((last, n))
    return out


def _ramp(length: int, lead: int, trail: int) -> torch.Tensor:
    w = torch.ones(length, dtype=torch.float32)
    if lead > 0:
        w[:lead] = torch.linspace(0.0, 1.0, lead + 2)[1:-1]
    if trail > 0:
        w[length - trail:] = torch.minimum(w[length - trail:], torch.linspace(1.0, 0.0, trail + 2)[1:-1])
    return w


def run_tiled(model, video, h_out, w_out, device, dtype, chunk=0, chunk_overlap=4, tile_cells=64):
    """Spatial tiling (L9.416): overlapping input tiles, each upscaled at the same scale, linear-feathered in the
    output over the overlap. Exact for a conv-only network when overlap >= receptive radius and away from
    GroupNorm effects; GroupNorm statistics are per tile, so the real network is APPROXIMATE (tolerance tested on a
    small random network, not measured on the real checkpoint)."""
    b, c, t, h, w = video.shape
    scale = ((w_out / w) + (h_out / h)) / 2.0
    rf = receptive_radius(model, scale)
    gy, gx = h // math.gcd(h, h_out), w // math.gcd(w, w_out)
    ov = min(rf, max(0, int(tile_cells) // 2))
    ys, xs = _axis_tiles(h, int(tile_cells), ov, gy), _axis_tiles(w, int(tile_cells), ov, gx)
    if len(ys) == 1 and len(xs) == 1:
        return U.run_model(model, video, h_out, w_out, device, dtype, chunk, chunk_overlap), (
            f"spatial_tile_cells {tile_cells}: the latent fits one tile, not tiled")
    out = torch.zeros((b, c, t, h_out, w_out), dtype=torch.float32)
    wsum = torch.zeros((1, 1, 1, h_out, w_out), dtype=torch.float32)
    for i, (y0, y1) in enumerate(ys):
        oy0, oy1 = y0 * h_out // h, y1 * h_out // h
        for j, (x0, x1) in enumerate(xs):
            ox0, ox1 = x0 * w_out // w, x1 * w_out // w
            y = U.run_model(model, video[..., y0:y1, x0:x1], oy1 - oy0, ox1 - ox0, device, dtype, chunk,
                            chunk_overlap).float()
            lead_y = (ys[i - 1][1] * h_out // h - oy0) if i > 0 else 0
            trail_y = (oy1 - ys[i + 1][0] * h_out // h) if i + 1 < len(ys) else 0
            lead_x = (xs[j - 1][1] * w_out // w - ox0) if j > 0 else 0
            trail_x = (ox1 - xs[j + 1][0] * w_out // w) if j + 1 < len(xs) else 0
            wt = (_ramp(oy1 - oy0, max(0, lead_y), max(0, trail_y)).view(-1, 1)
                  * _ramp(ox1 - ox0, max(0, lead_x), max(0, trail_x)).view(1, -1)).view(1, 1, 1, oy1 - oy0, ox1 - ox0)
            out[..., oy0:oy1, ox0:ox1] += y * wt
            wsum[..., oy0:oy1, ox0:ox1] += wt
    note = (f"spatially tiled: {len(ys)} x {len(xs)} tiles of <= {tile_cells} cells, overlap {ov} cells "
            f"(conv receptive radius {rf} cells), linear feather; approximate (GroupNorm statistics are per tile)")
    return (out / wsum.clamp(min=1e-12)).to(video.dtype), note


SIZE_BY = A.SIZE_BY
PX_PER_CELL = 16          # H3's VAE: one latent cell per 16 x 16 pixels


def frame(latent, plan, pad_fill="edge"):
    """Crop or pad the resized video latent (and its noise mask) to the plan's output cells, at its anchor."""
    import torch.nn.functional as F
    if plan.mode not in ("crop", "pad"):
        return latent, ""
    video, audio = _parts(latent)
    (oh, ow), (oy, ox) = plan.out_cells, plan.offset_cells
    vm5, am = _vmask(latent)
    if plan.mode == "crop":
        v = video[..., oy:oy + oh, ox:ox + ow].contiguous()
        m = None if vm5 is None else vm5[..., oy:oy + oh, ox:ox + ow].contiguous()
        note = f"cropped to {ow}x{oh} cells at (x {ox}, y {oy})"
    else:
        if pad_fill not in A.PAD_FILLS:
            raise A.SizingError(f"pad_fill must be one of {', '.join(A.PAD_FILLS)}")
        ch, cw = video.shape[-2:]
        pads = (ox, ow - cw - ox, oy, oh - ch - oy)                    # left, right, top, bottom
        b, c, t = video.shape[:3]
        flat = video.reshape(b, c * t, ch, cw).float()
        flat = F.pad(flat, pads, mode="replicate") if pad_fill == "edge" else F.pad(flat, pads)
        v = flat.reshape(b, c, t, oh, ow).to(video.dtype)
        base = vm5.float() if vm5 is not None else torch.ones((1, 1, t, ch, cw), device=video.device, dtype=torch.float32)
        mb = base.reshape(base.shape[0], -1, ch, cw)
        m = F.pad(mb, pads, value=1.0).reshape(tuple(base.shape[:3]) + (oh, ow))   # padded cells: regenerate (1)
        note = f"padded to {ow}x{oh} cells ({pad_fill}); the pad is marked for regeneration in the noise mask"
        if vm5 is None:
            note += ("; there was no noise mask, so the picture is marked for regeneration too (to keep it, set an "
                     "AV noise mask of 0 on the picture before upscaling)")
    out = dict(latent)
    out["samples"] = _pack(v, audio)
    if m is not None:
        out["noise_mask"] = _pack_mask(m, am, audio)
    return out, note


def target_size(latent, size_by, width, height, scale=2.0, megapixels=1.0):
    """(width, height, note) in pixels for the chosen sizing; upscale() snaps them to the 32 px grid."""
    if size_by == SIZE_BY[0]:
        return int(width), int(height), ""
    video, _audio = _parts(latent)
    cur_w, cur_h = int(video.shape[-1]) * PX_PER_CELL, int(video.shape[-2]) * PX_PER_CELL
    if size_by == "scale":
        k = float(scale)
        how = f"size: {cur_w}x{cur_h} x {k:g}"
    elif size_by == "megapixels":
        k = (float(megapixels) * 1e6 / float(cur_w * cur_h)) ** 0.5
        how = f"size: {cur_w}x{cur_h} at {float(megapixels):g} MP (x {k:.3f})"
    else:
        raise ValueError(f"H3 Latent Upscale: size_by must be one of {', '.join(SIZE_BY)}; got {size_by!r}")
    w, h = max(32, round(cur_w * k)), max(32, round(cur_h * k))
    return w, h, f"{how} -> {w}x{h} before the 32 px grid"


class MiniMaxH3_LatentUpscaleModel(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_LatentUpscaleModel",
            has_intermediate_output=True,  # L9.290: core resends this ui when the node is served from cache
            display_name="H3 Latent Upscale (Model)",
            category=CATEGORY,
            description=(
                "Resize the video half of an H3 AV latent to a new pixel size, with the trained H3 3D latent upscaler "
                "(LBH-123-AI, models/latent_upscale_models, .safetensors only) or plain interpolation. The audio half "
                "passes through untouched. Then re-sample it (H3 Split Upscale, H3 Tiled Diffusion or a sampler at "
                "low denoise) to add detail. The conditioning must be made for the new size."),
            search_aliases=["h3 upscale", "latent upscale model", "h3 latent upscaler", "upscale latent"],
            inputs=[
                io.Latent.Input("latent", tooltip="An H3 video + audio latent."),
                io.Combo.Input("method", options=list(U.METHODS), default="model",
                               tooltip="model: the trained 3D upscaler (sharper, needs the checkpoint). The others "
                                       "interpolate the latent without a model (as core's Upscale Latent)."),
                io.Combo.Input("model_name", options=_model_names(),
                               tooltip=f"Checkpoint in models/latent_upscale_models. Download "
                                       f"minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors from {U.WEIGHTS_URL}. "
                                       "Pickle files (.pth) are refused. Files in models/h3_temporal_models (H3 temporal 4x V1/V2, CC BY-NC "
                                       "4.0) are listed after them: EXPERIMENTAL, run as a spatial upscaler, quality "
                                       "not A/B verified.",
                                       extra_dict={"c2c_section": "Model setup", "c2c_show_if": {"method": ["model"]}}),
                io.Int.Input("width", default=1280, min=64, max=8192, step=32,
                             tooltip="Target width in pixels (32 px grid).",
                             extra_dict={"c2c_show_if": {"size_by": ["width / height"]}}),
                io.Int.Input("height", default=704, min=64, max=8192, step=32,
                             tooltip="Target height in pixels (32 px grid).",
                             extra_dict={"c2c_show_if": {"size_by": ["width / height"]}}),
                io.Combo.Input("device", options=["auto", "cpu"], default="auto",
                               tooltip="auto: ComfyUI's device (GPU if there is one).",
                               extra_dict={"c2c_section": "Model setup", "c2c_show_if": {"method": ["model"]}}),
                io.Combo.Input("precision", options=["fp16", "bf16", "fp32"], default="fp16",
                               tooltip="Compute precision on the GPU. On the CPU it always runs fp32.",
                               extra_dict={"c2c_section": "Model setup", "c2c_show_if": {"method": ["model"]}}),
                io.Int.Input("chunk_latent_steps", default=0, min=0, max=4096,
                             tooltip="0: the whole clip in one pass (exact). > 0: chunks of this many latent steps "
                                     "(4 pixel frames each), cross-faded; less memory, approximate.",
                                     extra_dict={"c2c_section": "Performance", "c2c_show_if": {"method": ["model"]}}),
                io.Int.Input("chunk_overlap_steps", default=4, min=0, max=64,
                             tooltip="Latent steps shared by neighbouring chunks, cross-faded.",
                             extra_dict={"c2c_section": "Performance", "c2c_show_if": {"method": ["model"]}}),
                io.Boolean.Input("offload_model", default=True,
                                 tooltip="Move the upscaler back to the CPU afterwards, so the H3 model and the "
                                         "upscaler are never both on the GPU.",
                                         extra_dict={"c2c_section": "Performance", "c2c_show_if": {"method": ["model"]}}),
                # C2C L9.39, appended (saved widgets keep their positions): size by factor or pixel budget as the
                # reference upscalers do, not only by width / height
                io.Combo.Input("size_by", options=list(SIZE_BY), default=SIZE_BY[0], optional=True,
                               tooltip="width / height: the two size widgets. scale: the latent's own size times "
                                       "'scale'. megapixels: the latent's aspect at about this many megapixels. All "
                                       "snap to H3's 32 px grid."),
                io.Float.Input("scale", default=2.0, min=0.25, max=8.0, step=0.05, optional=True,
                               tooltip="size_by = scale: multiply the current size by this.",
                               extra_dict={"c2c_show_if": {"size_by": ["scale"]}}),
                io.Float.Input("megapixels", default=1.0, min=0.05, max=33.0, step=0.05, optional=True,
                               tooltip="size_by = megapixels: the target pixel count in millions, aspect kept.",
                               extra_dict={"c2c_show_if": {"size_by": ["megapixels"]}}),
                # work order 2026-11-14 s7, appended: any aspect ratio, with an explicit fit (never a silent stretch)
                io.Combo.Input("aspect", options=list(A.ASPECTS), default="source", optional=True,
                               tooltip="Output ratio for size_by = scale / megapixels: the source's own, a preset "
                                       "(portrait, square, landscape, ultrawide) or custom. With width / height the "
                                       "box sets the ratio and this is ignored.",
                                       extra_dict={"c2c_show_if": {"size_by": ["scale", "megapixels"]}}),
                io.String.Input("custom_ratio", default="2.39:1", optional=True,
                                tooltip="aspect = custom: W:H (e.g. 4:5, 2.39:1) or a decimal; up to 8:1.",
                                extra_dict={"c2c_show_if": {"size_by": ["scale", "megapixels"], "aspect": ["custom"]}}),
                io.Combo.Input("fit", options=list(A.FITS), default="auto", optional=True,
                               tooltip="How the picture fills the new shape. auto: exact when the ratios match, "
                                       "otherwise stretch as before 2026-11-14 with a WARNING in the report. contain: whole picture, smaller output. crop: fill, "
                                       "cut at 'anchor'. pad: whole picture, border padded (regenerate it). stretch: "
                                       "distort on purpose (the behaviour before 2026-11-14)."),
                io.Combo.Input("anchor", options=list(A.ANCHORS), default="center", optional=True,
                               tooltip="crop: which part is kept. pad: where the picture sits.",
                               extra_dict={"c2c_show_if": {"fit": ["crop", "pad"]}}),
                io.Combo.Input("pad_fill", options=list(A.PAD_FILLS), default="edge", optional=True,
                               tooltip="fit = pad: repeat the border cells, or zero latent. Either way the padded "
                                       "area is marked in the noise mask for the next sampler pass to generate.",
                                       extra_dict={"c2c_show_if": {"fit": ["pad"]}}),
                # L9.416, appended: spatial tiles so very large latents (> ~33 MP) do not run out of memory
                io.Int.Input("spatial_tile_cells", default=0, min=0, max=1024, step=2, optional=True,
                             tooltip="0: off (the whole frame in one pass, exact). > 0: run the upscaler over "
                                     "overlapping tiles of this many INPUT latent cells (16 px each), feathered "
                                     "together. The overlap is taken from the network's receptive field (capped at "
                                     "half a tile). Approximate (GroupNorm sees each tile on its own); less memory.",
                             extra_dict={"c2c_section": "Performance", "c2c_show_if": {"method": ["model"]}}),
            ],
            outputs=[io.Latent.Output(display_name="latent",
                                      tooltip="H3 AV latent with the video half resized to the target cells (audio "
                                              "unchanged). An H3 AV noise mask is resized with it; padded areas are "
                                              "marked for regeneration. Re-sample it next (Split Upscale, Tiled "
                                              "Diffusion or a low-denoise sampler)."),
                     io.String.Output(display_name="report",
                                      tooltip="Text: size plan, input/output cells and pixels, scale, method and "
                                              "device, chunking, and warnings (dropped plain mask or geometry record, "
                                              "scale above 4x, unequal axis scales). Also shown on the node.")],
        )

    @classmethod
    def execute(cls, latent, method="model", model_name=U.NO_MODEL, width=1280, height=704, device="auto",
                precision="fp16", chunk_latent_steps=0, chunk_overlap_steps=4, offload_model=True,
                size_by=None, scale=2.0, megapixels=1.0, aspect=None, custom_ratio=None, fit=None, anchor=None,
                pad_fill=None, spatial_tile_cells=0) -> io.NodeOutput:
        video, _audio = _parts(latent)
        try:
            plan = A.plan(tuple(video.shape[-2:]), size_by or SIZE_BY[0], width, height, scale, megapixels,
                          aspect or "source", custom_ratio or "2.39:1", fit or "auto", anchor or "center")
        except A.SizingError as exc:
            raise U.UpscalerError(f"H3 Latent Upscale: {exc}") from None
        out, report = upscale(latent, method, model_name, width, height, device, precision, chunk_latent_steps,
                              chunk_overlap_steps, offload_model, cells=plan.content_cells,
                              spatial_tile_cells=int(spatial_tile_cells or 0))
        out, note = frame(out, plan, pad_fill or "edge")
        report = "\n".join(x for x in (plan.report(), report, note) if x)
        return io.NodeOutput(out, report, ui={"text": [report]})


__all__ = ["MiniMaxH3_LatentUpscaleModel", "upscale"]
