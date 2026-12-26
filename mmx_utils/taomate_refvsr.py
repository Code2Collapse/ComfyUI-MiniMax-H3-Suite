# Code2Collapse, 2026-12-24. GPL-3.0 as part of ComfyUI-MiniMaxSuite.
# Spatial upscaler architecture adapted from TaoLiveAIGC/TaoMate-RefVSR (MIT-licensed LBH-123-AI resizer).
"""Native in-process ComfyUI core for TaoMate-RefVSR (3D Latent Upscaler + Rank-128 H3 Ref2VA Adapter).

Eliminates external subprocesses and lossy 8-bit H.264 MP4 roundtrips:
- ``upsampler.safetensors`` runs directly on ComfyUI's 32-bit/BF16 H3 video latent [B, 24, T, H, W]
  (unpacking and re-packing nested AV latents so audio stays untouched).
- ``adapter.safetensors`` patches ComfyUI's already-loaded ``minimax_h3_ref2va`` MODEL in-place
  via ``model.clone().add_patches(...)`` across all 208 DiT + TokenRefiner projections.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

# Exact MiniMax-H3 Video VAE channel statistics (matching video_vae/config.json & TaoMate-RefVSR LatentUpscaler).
H3_LATENTS_MEAN = (
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
)
H3_LATENTS_STD = (
    1.2223774194717407, 1.2767263650894165, 1.6831774711608886, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.9653137922286988, 1.0569885969161988,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049925, 0.7197399735450745, 0.6936293244361878,
    2.961095094680786, 2.7694199085235595, 3.0496184825897215, 2.1088054180145265,
    3.276226282119751, 3.1627357006073, 2.2816812992095948, 2.6127843856811525,
)

DEFAULT_REFVSR_DIRS = (
    Path("/mnt/data/comfyui-models/minimax-refvsr"),
    Path.home() / "Desktop" / "ComfyUI" / "comfyui" / "models" / "minimax-refvsr",
)


def discover_refvsr_file(filename: str, custom_dir: str = "") -> Path:
    candidates: list[Path] = []
    if custom_dir and custom_dir.strip():
        p = Path(custom_dir.strip()).expanduser()
        candidates.append(p if p.is_file() else (p / filename))
    for d in DEFAULT_REFVSR_DIRS:
        candidates.append(d / filename)
    try:
        import folder_paths
        for folder in ("latent_upscale_models", "loras", "diffusion_models"):
            fp = folder_paths.get_full_path(folder, filename)
            if fp:
                candidates.append(Path(fp))
    except Exception:  # noqa: BLE001
        pass
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError(
        f"TaoMate-RefVSR '{filename}' not found. Place TaoLiveAIGC/TaoMate-RefVSR weights in "
        f"/mnt/data/comfyui-models/minimax-refvsr/ or pass weights_dir."
    )


class _TiledConv3d(nn.Conv3d):
    """Tile only the 3x3x3 convolution along long temporal clips; GroupNorm still sees the full sequence."""

    def __init__(self, cin: int, cout: int):
        super().__init__(cin, cout, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[2] < 24 or x.shape[-2] < 128:
            return super().forward(x)
        output = None
        for start in range(0, x.shape[2], 24):
            end = min(start + 24, x.shape[2])
            lo, hi = max(start - 1, 0), min(end + 1, x.shape[2])
            tile = super().forward(x[:, :, lo:hi].contiguous())
            if output is None:
                output = tile.new_empty(tile.shape[:2] + (x.shape[2],) + tile.shape[-2:])
            output[:, :, start:end].copy_(tile[:, :, start - lo : end - lo])
        return output


class _ResidualBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.in_layers = nn.Sequential(nn.GroupNorm(32, width), nn.SiLU(), _TiledConv3d(width, width))
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(64, 2 * width))
        self.out_norm = nn.GroupNorm(32, width)
        self.out_layers = nn.Sequential(nn.SiLU(), nn.Dropout(0.1), _TiledConv3d(width, width))

    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        h = self.in_layers(x)
        scale, shift = self.emb_layers(embedding).to(h.dtype)[:, :, None, None, None].chunk(2, dim=1)
        return x + self.out_layers(self.out_norm(h) * (1 + scale) + shift)


class _TemporalConv(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.GroupNorm(32, width)
        self.dwconv = nn.Conv3d(width, width, (5, 1, 1), padding=(2, 0, 0), groups=width)
        self.pwconv = nn.Conv3d(width, width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pwconv(self.dwconv(F.silu(self.norm(x))))


class _SpatialResidual(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.depthwise = nn.Conv3d(width, width, (1, 3, 3), padding=(0, 1, 1), groups=width)
        self.pointwise = nn.Conv3d(width, width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pointwise(F.silu(self.depthwise(x)))


def _blocks(width: int, count: int) -> nn.ModuleList:
    blocks = nn.ModuleList()
    for i in range(count):
        blocks.append(_ResidualBlock(width))
        if i % 2 == 0:
            blocks.append(_TemporalConv(width))
    return blocks


class TaoMateSpatialResizer(nn.Module):
    """Exact TaoMate-RefVSR 3D latent upscaler operating on ComfyUI normalized H3 video latents."""

    def __init__(self, state: dict[str, torch.Tensor]):
        super().__init__()
        width, channels = state["conv_in.weight"].shape[:2]
        self.conv_in = _TiledConv3d(channels, width)
        self.embed = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64))
        self.in_blocks = _blocks(width, sum(k.startswith("in_blocks.") and k.endswith("in_layers.2.weight") for k in state))
        self.out_blocks = _blocks(width, sum(k.startswith("out_blocks.") and k.endswith("in_layers.2.weight") for k in state))
        self.norm_out = nn.GroupNorm(32, width)
        self.conv_out = _TiledConv3d(width, channels)
        self.spatial_residual = _SpatialResidual(width)

    def forward(self, x: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
        if tuple(x.shape[2:]) == tuple(size):
            return x
        # Exact TaoMate-RefVSR LatentUpscaler affine wrapper (h3vsr/upscaler.py):
        # upsampler.safetensors was trained on (lr_native - latents_mean) / latents_std -> * latents_std + latents_mean.
        mean = x.new_tensor(H3_LATENTS_MEAN, dtype=torch.float32).view(1, -1, 1, 1, 1)
        std = x.new_tensor(H3_LATENTS_STD, dtype=torch.float32).view(1, -1, 1, 1, 1)
        x = (x.float() - mean) / std
        scale = math.sqrt((size[-2] * size[-1]) / float(x.shape[-2] * x.shape[-1]))
        embedding = self.embed(x.new_tensor([[scale - 1.0]])).expand(x.shape[0], -1)
        x = self.conv_in(x)
        for block in self.in_blocks:
            x = block(x, embedding) if isinstance(block, _ResidualBlock) else block(x)
        x = self.spatial_residual(F.interpolate(x, size=size, mode="trilinear", align_corners=False))
        for block in self.out_blocks:
            x = block(x, embedding) if isinstance(block, _ResidualBlock) else block(x)
        out = self.conv_out(F.silu(self.norm_out(x)))
        return out.float() * std + mean


def load_taomate_upscaler(path: str | Path, device: torch.device | str = "cpu") -> TaoMateSpatialResizer:
    from safetensors.torch import load_file
    state = load_file(str(path), device="cpu")
    with torch.device("meta"):
        model = TaoMateSpatialResizer(state)
    model.load_state_dict(state, strict=True, assign=True)
    model.requires_grad_(False).eval()
    return model.to(device=device)


def build_taomate_lora_patches(
    adapter_path: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
    rank_alpha: float = 128.0,
) -> dict[str, tuple[str, tuple[Any, ...]]]:
    """Convert TaoMate-RefVSR ``adapter.safetensors`` (416 keys) into ComfyUI ModelPatcher LoRA patches.

    Every ``<prefix>.lora_a`` / ``<prefix>.lora_b`` pair maps 1:1 onto
    ``diffusion_model.<prefix>.weight`` in ComfyUI's ``MiniMaxH3Model`` (208 projections total).
    """
    from safetensors import safe_open

    pairs: dict[str, dict[str, torch.Tensor]] = {}
    with safe_open(str(adapter_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.endswith(".lora_a"):
                base = k[:-7]
                pairs.setdefault(base, {})["a"] = f.get_tensor(k).to(dtype=dtype).clone()
            elif k.endswith(".lora_b"):
                base = k[:-7]
                pairs.setdefault(base, {})["b"] = f.get_tensor(k).to(dtype=dtype).clone()

    try:
        from comfy.weight_adapter.lora import LoRAAdapter
    except Exception:  # noqa: BLE001
        LoRAAdapter = None

    patches: dict[str, Any] = {}
    for base, ab in pairs.items():
        if "a" not in ab or "b" not in ab:
            continue
        # ComfyUI 0.49+ ModelPatcher requires WeightAdapterBase (LoRAAdapter); older builds take ("lora", weights).
        # Scale applied by ComfyUI is strength * (alpha / rank); with rank=128 and alpha=128 -> exact 1.0x!
        key = f"diffusion_model.{base}.weight"
        alpha_val = ab.get("alpha")
        if alpha_val is None:
            alpha_val = float(ab["a"].shape[0]) if hasattr(ab["a"], "shape") and len(ab["a"].shape) >= 1 else float(rank_alpha)
        weights = (ab["b"], ab["a"], float(alpha_val), None, None, None)
        if LoRAAdapter is not None:
            patches[key] = LoRAAdapter({f"{base}.lora_a", f"{base}.lora_b"}, weights)
        else:
            patches[key] = ("lora", weights)
    return patches


def compute_target_latent_hw(
    in_lh: int,
    in_lw: int,
    *,
    mode: str = "scale_factor",
    scale: float = 2.0,
    target_edge: int = 1440,
    target_width: int = 2048,
    target_height: int = 2048,
    vae_stride: int = 16,
) -> tuple[int, int]:
    """Compute target (latent_h, latent_w) snapped cleanly to H3's 2x2 patch grid (32px pixel multiple)."""
    in_pw, in_ph = in_lw * vae_stride, in_lh * vae_stride
    ar = in_pw / float(max(1, in_ph))
    if mode == "target_short_edge":
        edge = max(256, int(target_edge))
        pw, ph = (edge, edge / ar) if in_pw <= in_ph else (edge * ar, edge)
    elif mode == "target_long_edge":
        edge = max(256, int(target_edge))
        pw, ph = (edge, edge / ar) if in_pw >= in_ph else (edge * ar, edge)
    elif mode == "exact_width_height":
        pw, ph = float(max(256, int(target_width))), float(max(256, int(target_height)))
    else:
        s = max(1.0, min(4.0, float(scale)))
        pw, ph = in_pw * s, in_ph * s
    # Snap pixel dims to multiple of 32 (even latent H/W for 2x2 H3 patchify)
    snap_w = max(32, int(round(pw / 32.0)) * 32)
    snap_h = max(32, int(round(ph / 32.0)) * 32)
    return snap_h // vae_stride, snap_w // vae_stride
