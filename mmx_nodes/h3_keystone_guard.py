"""MiniMax H3 Keystone Context Guard — Prevents color drift, saturation burn-in & detail decay across chained H3 clips.

Inspired by roycho87/geiru_context_suite (Keystone + Context Noise + Late Lock):
1. Anchors Clip 1's pristine Frame 0 (`keystone_frame_0`) into `minimax_refs` at high resolution so
   every subsequent shot in a long chain pulls lighting, skin tone, and micro-detail back to Clip 1.
2. Applies a Late-Lock post-CFG latent distribution anchor (activated below `late_lock_start_sigma`
   so each new shot establishes fresh camera motion & pose first before locking color/brightness).
3. Injects subtle ethanfel-style Context Noise into carried tail frames (`carried_tail_latent`) so
   anchored frames never bake in rigidly or freeze motion across clip boundaries.
"""
from __future__ import annotations

import json
import math
from typing import Any

import torch
import torch.nn.functional as F

import comfy.utils
import node_helpers
from comfy_api.latest import io

try:  # L9.608 X67: float (HDR-safe) lanczos; the package import first, the test-path import second
    from ..mmx_utils.resample import common_upscale_float
except ImportError:  # pragma: no cover - mmx_nodes imported as a top-level package
    from mmx_utils.resample import common_upscale_float

CATEGORY = "MiniMax H3/Long Video"


def _resize_short_edge(img: torch.Tensor, short_edge: int) -> torch.Tensor:
    im = img[:1, ..., :3]
    h, w = int(im.shape[1]), int(im.shape[2])
    cur_s = min(h, w)
    sc = float(short_edge) / max(1.0, float(cur_s))
    nw = max(32, int(round((w * sc) / 32.0)) * 32)
    nh = max(32, int(round((h * sc) / 32.0)) * 32)
    if nw == w and nh == h:
        return im.contiguous()
    s = im.movedim(-1, 1).float()
    s = common_upscale_float(s, nw, nh, "lanczos", "disabled")      # L9.608 X67: float lanczos, HDR kept
    return s.movedim(1, -1).to(im.dtype).contiguous()


class MiniMaxH3_KeystoneContextGuard(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3_KeystoneContextGuard",
            display_name="H3 Keystone Context Guard (Anti-Drift / Late-Lock)",
            category=CATEGORY,
            search_aliases=["keystone", "geiru", "anti drift", "long video", "context noise", "late lock"],
            description=(
                "Stops cumulative color shift, brightness decay, and blur across long chained MiniMax H3 clips. "
                "Injects Clip 1 Frame 0 as a high-res Keystone anchor, locks latent lighting/color statistics "
                "after `late_lock_start_sigma` so fresh motion stays fluid, and adds optional Context Noise "
                "to carried tail latents so boundaries never stiffen."
            ),
            inputs=[
                io.Model.Input("model", tooltip="MiniMax H3 diffusion model."),
                io.Conditioning.Input("positive", tooltip="Positive conditioning for the current chained shot."),
                io.Vae.Input("vae", tooltip="MiniMax H3 video/image VAE used to encode the Keystone anchor."),
                io.Image.Input("keystone_frame_0", tooltip="Pristine Frame 0 from Clip 1 (before any drift)."),
                io.Int.Input("keystone_short_edge", default=1024, min=512, max=2048, step=32,
                             tooltip="Encode resolution for the Keystone reference (1024-2048 keeps crisp lighting & pores)."),
                io.Float.Input("keystone_color_strength", default=0.45, min=0.0, max=1.0, step=0.05,
                               tooltip="Late-lock per-channel latent mean/std pull toward Clip 1's lighting & color grade."),
                io.Float.Input("late_lock_start_sigma", default=0.78, min=0.10, max=1.0, step=0.02,
                               tooltip="Sigma below which Keystone lighting lock engages (0.75-0.82 lets new pose/motion form freely first!)."),
                io.Float.Input("context_noise_strength", default=0.08, min=0.0, max=0.50, step=0.01,
                               tooltip="Subtle fresh noise added to carried tail latent frames so H3 doesn't copy them stiffly."),
                io.Int.Input("carried_tail_frames", default=2, min=1, max=16, step=1,
                             tooltip="Number of leading latent frames belonging to the carried tail from the previous clip."),
                io.Int.Input("seed", default=1009, min=0, max=2147483647,
                             tooltip="Seed of the Context Noise added to the carried tail. The same seed gives the same noise."),
                io.Latent.Input("carried_tail_latent", optional=True,
                                tooltip="Optional current clip LATENT whose first `carried_tail_frames` receive Context Noise."),
            ],
            outputs=[
                io.Model.Output("model", tooltip="Patched MiniMax H3 model with Late-Lock Keystone lighting anchor."),
                io.Conditioning.Output("positive", tooltip="Conditioning with Clip 1 Keystone appended to minimax_refs."),
                io.Latent.Output("latent", tooltip="Context-noised carried latent (or empty placeholder if not wired)."),
                io.String.Output("report", tooltip="Keystone anchor diagnostics JSON."),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        positive,
        vae,
        keystone_frame_0: torch.Tensor,
        keystone_short_edge: int = 1024,
        keystone_color_strength: float = 0.45,
        late_lock_start_sigma: float = 0.78,
        context_noise_strength: float = 0.08,
        carried_tail_frames: int = 2,
        seed: int = 1009,
        carried_tail_latent: dict[str, Any] | None = None,
    ) -> io.NodeOutput:
        # 1. Encode pristine Frame 0 Keystone into H3 latent space
        ks_img = _resize_short_edge(keystone_frame_0, int(keystone_short_edge))
        ks_lat = vae.encode(ks_img)  # [1, C, (1), H_l, W_l]

        # Append Keystone into EACH conditioning entry's minimax_refs cleanly (without clobbering per-entry refs!)
        ks_ref = {
            "kind": "image",
            "latent_h": int(ks_lat.shape[-2]),
            "latent_w": int(ks_lat.shape[-1]),
            "latent": ks_lat,
            "keystone": True,
        }
        new_pos = []
        for entry in positive:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2 and isinstance(entry[1], dict):
                nd = dict(entry[1])
                existing_refs = list(nd["minimax_refs"]) if isinstance(nd.get("minimax_refs"), list) else []
                nd["minimax_refs"] = existing_refs + [dict(ks_ref)]
                new_pos.append([entry[0], nd])
            else:
                new_pos.append(entry)

        # Compute per-channel Keystone latent statistics [1, C, 1, ...]
        ks_f = ks_lat.detach().float()
        reduce_dims = tuple(range(2, ks_f.ndim))
        ks_mean = ks_f.mean(dim=reduce_dims, keepdim=True)
        ks_std = ks_f.std(dim=reduce_dims, keepdim=True).clamp(min=1e-4)

        # 2. Patch model with Late-Lock Keystone distribution anchor
        m = model.clone()
        k_str = float(max(0.0, min(1.0, keystone_color_strength)))
        sig_gate = float(max(0.05, min(1.0, late_lock_start_sigma)))

        if k_str > 1e-4:
            def _keystone_post_cfg(args):
                # L9.608 X61: H3 AV latents reach post-CFG packed to [B, 1, N]; lock the video stream only.
                shapes = getattr(args.get("model"), "latent_shapes", None)
                den = args["denoised"]
                if shapes is not None and len(shapes) > 1 and den.ndim == 3:
                    parts = comfy.utils.unpack_latents(den, shapes)
                    v = _keystone_lock({**args, "denoised": parts[0]})
                    if v is parts[0]:
                        return den
                    return comfy.utils.pack_latents([v] + list(parts[1:]))[0]
                return _keystone_lock(args)

            def _keystone_lock(args):
                denoised = args["denoised"]
                sigma = args.get("sigma")
                s_val = float(sigma.flatten()[0].item()) if torch.is_tensor(sigma) else float(sigma or 0.0)
                if s_val > sig_gate:
                    return denoised
                # Smoothly ramp in below sig_gate so there's zero step discontinuity
                ramp = min(1.0, max(0.0, (sig_gate - s_val) / max(0.12, sig_gate * 0.45)))
                w_eff = k_str * ramp
                if w_eff <= 1e-4 or denoised.shape[1] != ks_mean.shape[1]:
                    return denoised
                d_f = denoised.float()
                rdims = tuple(range(2, d_f.ndim))
                d_mean = d_f.mean(dim=rdims, keepdim=True)
                d_std = d_f.std(dim=rdims, keepdim=True).clamp(min=1e-4)
                km = ks_mean.to(device=d_f.device, dtype=torch.float32)
                ks = ks_std.to(device=d_f.device, dtype=torch.float32)
                while km.ndim < d_f.ndim:
                    km = km.unsqueeze(2)
                    ks = ks.unsqueeze(2)
                while km.ndim > d_f.ndim:
                    km = km.squeeze(2)
                    ks = ks.squeeze(2)
                ratio = (ks / d_std).clamp(0.82, 1.22)
                anchored = (d_f - d_mean) * ratio + km
                blended = d_f * (1.0 - w_eff) + anchored * w_eff
                return blended.to(denoised.dtype)

            m.set_model_sampler_post_cfg_function(_keystone_post_cfg)

        # 3. Context Noise on carried tail latent frames (prevents stiff freeze-in across clip joins)
        if carried_tail_latent is not None and isinstance(carried_tail_latent, dict) and "samples" in carried_tail_latent:
            out_lat = dict(carried_tail_latent)
            s_in = carried_tail_latent["samples"]
            # L9.608 X61: an H3 AV latent is a NestedTensor (video, audio); noise the video stream, keep the rest.
            nested_rest = list(s_in.unbind())[1:] if getattr(s_in, "is_nested", False) else None
            s_t = (s_in.unbind()[0] if nested_rest is not None else s_in).clone()
            cn = float(max(0.0, min(0.5, context_noise_strength)))
            if cn > 1e-4 and s_t.ndim == 5 and s_t.shape[2] >= 1:
                nf = min(int(carried_tail_frames), int(s_t.shape[2]))
                gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF)
                noise = torch.randn((s_t.shape[0], s_t.shape[1], nf, s_t.shape[3], s_t.shape[4]), generator=gen, dtype=torch.float32)
                # Taper noise across carried tail (stronger at boundary frame nf-1, lighter at frame 0)
                taper = torch.linspace(0.4, 1.0, nf, dtype=torch.float32).view(1, 1, nf, 1, 1)
                s_t[:, :, :nf] = (s_t[:, :, :nf].float() + noise.to(s_t.device) * taper.to(s_t.device) * cn).to(s_t.dtype)
            if nested_rest is not None:
                from comfy.nested_tensor import NestedTensor as _NestedTensor

                s_t = _NestedTensor([s_t] + nested_rest)
            out_lat["samples"] = s_t
        else:
            out_lat = {"samples": ks_lat.clone()}

        report = json.dumps({
            "node": "MiniMaxH3_KeystoneContextGuard",
            "keystone_img_hw": [int(ks_img.shape[2]), int(ks_img.shape[1])],
            "keystone_latent_shape": list(ks_lat.shape),
            "total_minimax_refs": len(existing_refs) + 1,
            "keystone_color_strength": k_str,
            "late_lock_start_sigma": sig_gate,
            "context_noise_strength": float(context_noise_strength),
        }, indent=2)
        return io.NodeOutput(m, new_pos, out_lat, report)
