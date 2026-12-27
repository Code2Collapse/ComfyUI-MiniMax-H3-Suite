"""CrispVAE inside ComfyUI: the stock Sol-H3-VAE decoder (fused INT8 ConvRot-256 kernels, ModelPatcher / dynamic VRAM)
plus CrispVAE's content anchor and detail head. Outside ComfyUI, `crispvae.py` is used instead.

Licence: GPL-3.0; the decode loop follows ComfyUI's `comfy/ldm/minimax/vae.py`.

Dynamic VRAM: `comfy.ops` layers cast their own weights, bare `nn.Parameter`s must be cast here with `cast_to_input`.
The forward() math of the conv blocks is inherited from `crispvae.py`; only the layers are built from `comfy.ops`.
"""
import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.ldm.minimax.vae as minimax_vae
import comfy.memory_management
import comfy.model_management as model_management
import comfy.model_patcher
import comfy.ops
import comfy.sd
import comfy.utils
from comfy.ldm.modules.attention import optimized_attention

if __package__:
    from .crispvae import (ENCODER_PREFIXES, LATENTS_MEAN, LATENTS_STD, ContentAnchor2D, DenseResBlock, DetailHead,
                           DWResBlock, DWTemporal, TemporalMix, read_config)
else:
    from crispvae import (ENCODER_PREFIXES, LATENTS_MEAN, LATENTS_STD, ContentAnchor2D, DenseResBlock, DetailHead,
                          DWResBlock, DWTemporal, TemporalMix, read_config)

ops = comfy.ops.disable_weight_init


class _ComfyContentAnchor2D(ContentAnchor2D):
    def __init__(self, dim=2048, ch=512, heads=4, head_dim=64, n_blocks=3, groups=32, time_chunk=8):
        nn.Module.__init__(self)
        self.heads, self.head_dim, self.dim, self.time_chunk = heads, head_dim, dim, time_chunk
        self.k_proj = ops.Linear(dim, heads * head_dim, bias=False)
        self.query = nn.Parameter(torch.empty(heads, head_dim))
        self.proj = ops.Linear(3 * dim, ch)
        self.convs = nn.ModuleList([ops.Conv2d(ch, ch, 3, padding=1) for _ in range(n_blocks)])
        self.norms = nn.ModuleList([ops.GroupNorm(groups, ch) for _ in range(n_blocks)])

    def _pool(self, z_pqc, x_embedder):
        """z_pqc [1,24,T,H,W], already denormalised and through post_quant_conv -> [1, H, W, 3*dim] float32."""
        T, tc = z_pqc.shape[2], self.time_chunk

        def embed(t0):
            return x_embedder(z_pqc[:, :, t0:t0 + tc].permute(0, 2, 3, 4, 1))       # [1,t,H,W,dim]

        logits = []
        for t0 in range(0, T, tc):
            e = embed(t0)
            kk = self.k_proj(e).view(*e.shape[:-1], self.heads, self.head_dim)
            q = comfy.ops.cast_to_input(self.query, kk)
            logits.append((kk * q).sum(-1).float() / math.sqrt(self.head_dim))     # [1,t,H,W,heads]
        w = torch.softmax(torch.cat(logits, 1), dim=1)
        s1 = s2 = pool = None
        for t0 in range(0, T, tc):
            e = embed(t0).float()
            p = (w[:, t0:t0 + tc][..., None] * e.view(*e.shape[:-1], self.heads, self.dim // self.heads)).sum(1).flatten(-2)
            a, b = e.sum(1), (e * e).sum(1)
            s1, s2, pool = (a, b, p) if s1 is None else (s1 + a, s2 + b, pool + p)
        mean = s1 / T
        rms = (s2 / T - mean * mean).clamp_min(0).add(1e-6).sqrt()
        return torch.cat([mean, rms, pool], dim=-1)

    def forward(self, z_pqc, x_embedder):
        """-> [1, 512, H, W]"""
        a = self.proj(self._pool(z_pqc, x_embedder).to(z_pqc.dtype)).permute(0, 3, 1, 2)
        for conv, norm in zip(self.convs, self.norms):
            a = a + F.silu(norm(conv(a)))
        return a


class _ComfyTemporalMix(TemporalMix):
    def __init__(self, C):
        nn.Module.__init__(self)
        self.mix = ops.Conv2d(3 * C, C, 1)


class _ComfyDWTemporal(DWTemporal):
    def __init__(self, C):
        nn.Module.__init__(self)
        self.w = nn.Parameter(torch.empty(3, C, 1, 1))

    def forward(self, x, state=None):
        prev = state if state is not None else x[:1].expand(2, -1, -1, -1)
        xp = torch.cat([prev.to(x.dtype), x], 0)
        w = comfy.ops.cast_to_input(self.w, x)
        y = xp[2:] * w[2]
        y = y.addcmul_(xp[1:-1], w[1]).addcmul_(xp[:-2], w[0])
        return y, xp[-2:]


class _ComfyDenseResBlock(DenseResBlock):
    def __init__(self, C, groups, dilation: int = 1):
        nn.Module.__init__(self)
        self.conv = ops.Conv2d(C, C, 3, padding=dilation, dilation=dilation)
        self.tconv = _ComfyTemporalMix(C)
        self.norm = ops.GroupNorm(groups, C)


class _ComfyDWResBlock(DWResBlock):
    def __init__(self, C, expand=2):
        nn.Module.__init__(self)
        self.dw = ops.Conv2d(C, C, 3, padding=1, groups=C)
        self.tdw = _ComfyDWTemporal(C)
        self.pw1 = ops.Conv2d(C, C * expand, 1)
        self.pw2 = ops.Conv2d(C * expand, C, 1)


class _ComfyDetailHead(DetailHead):
    def __init__(self, dim=2048, q_dil=(1, 1, 2, 4), f_depth=1):
        nn.Module.__init__(self)
        self.detail_in = ops.Linear(dim, 48 * 4 * 4 * 4)
        self.rgb_q_proj = ops.Conv2d(3, 48, 1)
        self.q_blocks = nn.ModuleList([_ComfyDenseResBlock(48, 16, d) for d in q_dil])
        self.up_h = ops.Conv2d(48, 96, 1)
        self.rgb_h_proj = ops.Conv2d(3, 24, 1)
        self.h_blocks = nn.ModuleList([_ComfyDenseResBlock(24, 8) for _ in range(2)])
        self.up_f = ops.Conv2d(24, 64, 1)
        self.rgb_f_proj = ops.Conv2d(3, 16, 1)
        self.f_blocks = nn.ModuleList([_ComfyDWResBlock(16) for _ in range(f_depth)])
        self.out_conv = ops.Conv2d(16, 3, 3, padding=1)


class CrispNonCausalViT3DDecoder(minimax_vae.NonCausalViT3DDecoder):
    def __init__(self, *, num_layers=24, tap_at=20, q_dil: Sequence[int] = (1, 1, 2, 4), f_depth=1, use_anchor=True,
                 use_detail=True, anchor_ch=512, operations=ops, **kwargs):
        super().__init__(num_layers=num_layers, operations=operations, **kwargs)
        # a plain attribute, not a buffer: model.to(bf16) must not round the rope frequencies
        inv_freq = self.pos_embed.inv_freq.clone()
        del self.pos_embed.inv_freq
        self.pos_embed.inv_freq = inv_freq
        self.use_anchor, self.use_detail = use_anchor, use_detail
        self.tap_layers = (tap_at, num_layers)        # inject before layer tap_at and before norm_out
        self.detail_frames = 3                        # full-res frames per detail-head piece (VRAM)
        self.ffn_rows = 6144                          # rows per FFN piece (VRAM)
        if use_anchor:
            self.anchor = _ComfyContentAnchor2D(self.dim, anchor_ch)
            self.tap_gate = nn.ModuleList([ops.Linear(self.dim + anchor_ch, anchor_ch) for _ in range(2)])
            self.tap_up = nn.ModuleList([ops.Linear(anchor_ch, self.dim) for _ in range(2)])
        if use_detail:
            self.detail = _ComfyDetailHead(self.dim, tuple(q_dil), f_depth)

    def _tap(self, x, rows, HW, anchor_hw, idx):
        if anchor_hw is None:
            return x
        for r0, r1 in rows:
            h = x[r0:r1 - self.num_global]
            a = anchor_hw.to(h.dtype).repeat((r1 - r0 - self.num_global) // HW, 1)
            g = torch.sigmoid(self.tap_gate[idx](torch.cat([h, a], -1)))
            x[r0:r1 - self.num_global] = h + self.tap_up[idx](g * a)
        return x

    @torch.no_grad()
    def iter_decode(self, z, only_first_frame: bool = False):
        """z [1,C,T,H,W] (after post_quant_conv) -> yields (first frame, pixels [1,3,F,16H,16W], before the ImageNet
        de-normalisation) per native 5-latent block. only_first_frame: just frame 0, for stills."""
        _, C, T, H, W = z.shape
        heads, dh, D, S, R, HW = self.heads, self.dim_head, self.dim, self.num_global, self.ring, H * W
        dev = z.device
        geo = self._build_geometry(T, H, W)
        rows, slot_rows = geo["rows"], geo["slot_rows"]
        gslot = geo["gslot"].to(dev)
        shifts = [(sh["ids"].to(dev), [[(qi.to(dev), ki.to(dev)) for qi, ki in wins] for wins in sh["windows_at"]],
                   sh["blocks_at"]) for sh in geo["shifts"]]

        x = torch.empty(rows[-1][1], D, dtype=z.dtype, device=dev)
        g = torch.cat([comfy.ops.cast_to_input(self.register_tokens[0], x), x.new_zeros(1, D)], 0)
        for b, (r0, r1) in enumerate(rows):          # embed block by block, straight into the residual stream
            t0 = b * self.block
            n = (r1 - r0 - S) // HW
            x[r0:r0 + n * HW] = self.x_embedder(z[0, :, t0:t0 + n].permute(1, 2, 3, 0).reshape(-1, C))
            x[r1 - S:r1] = g

        anchor_hw = self.anchor(z, self.x_embedder)[0].permute(1, 2, 0).reshape(HW, -1) if self.use_anchor else None

        q, k, v = (torch.empty(R * slot_rows, heads, dh, dtype=z.dtype, device=dev) for _ in range(3))
        attn_out = torch.empty(R * slot_rows, D, dtype=z.dtype, device=dev)
        for li, blk in enumerate(self.blocks):
            model_management.throw_exception_if_processing_interrupted()
            if li == self.tap_layers[0]:
                x = self._tap(x, rows, HW, anchor_hw, 0)
            attn, (ids, windows_at, blocks_at) = blk.attn, shifts[li % 2]
            for b, (r0, r1) in enumerate(rows):
                s0 = (b % R) * slot_rows
                s1 = s0 + r1 - r0
                qkv = comfy.ops.linear_input_act(attn.to_qkv, x[r0:r1], "rms_norm", act_weight=blk.norm1)
                qq, kk, vv = qkv.view(1, r1 - r0, heads, 3 * dh).chunk(3, -1)
                qq, kk = attn.rms_rope(qq, kk, self.pos_embed(ids[None, r0:r1]).to(z.dtype))
                q[s0:s1], k[s0:s1], v[s0:s1] = qq[0], kk[0], vv[0]
                for qi, ki in windows_at[b]:
                    attn_out[qi] = attn.attention(*(t.transpose(1, 2) for t in (q[qi], k[ki], v[ki])))
                gs = gslot[b]                         # global rows attend to their whole block
                attn_out[gs] = optimized_attention(*(t[None].transpose(1, 2) for t in (q[gs], k[s0:s1], v[s0:s1])),
                                                   heads, skip_reshape=True)[0]
                for c in blocks_at[b]:
                    c0, c1 = rows[c]
                    cs = (c % R) * slot_rows
                    for i in range(0, c1 - c0, self.ffn_rows):
                        j = min(i + self.ffn_rows, c1 - c0)
                        x[c0 + i:c0 + j] = blk.post_attention(attn_out[cs + i:cs + j], x[c0 + i:c0 + j])
        del q, k, v, attn_out, shifts, gslot
        x = self._tap(x, rows, HW, anchor_hw, 1)

        f0, state = 0, None
        for r0, r1 in rows:
            model_management.throw_exception_if_processing_interrupted()
            u = self.norm_out(x[r0:r1 - S])
            n = (r1 - r0 - S) // HW

            def pixels(tokens, channels, pt, p):      # -> [F, channels, H*p, W*p], trimmed
                y = minimax_vae.unpatchify(tokens[None], 1, n, H, W, channels, pt, p)
                y = y[0, :, self.frames_to_trim:].transpose(0, 1)
                return (y[:1] if only_first_frame else y).contiguous()

            y = pixels(self.proj_out(u), self.out_channels, self.patch_size_t, self.patch_size)
            if self.use_detail:
                delta, state = self.detail(pixels(self.detail.detail_in(u), 48, 4, 4), y, state,
                                           max_frames=self.detail_frames)
                y = y + delta
            yield f0, y.transpose(0, 1)[None]
            if only_first_frame:
                break
            f0 += y.shape[0]


class MiniMaxH3CrispVideoVAE(minimax_vae.MiniMaxH3VideoVAE):
    """Decode-only: the encoder is a separate, stock comfy.sd.VAE."""

    def __init__(self, cfg: dict, operations=ops):
        super().__init__(operations=operations, num_layers=cfg["num_layers"], encoder=False, decoder=False,
                         noncausal_decoder=True)
        self.post_quant_conv = ops.Conv3d(24, 24, 1)
        self.decoder = CrispNonCausalViT3DDecoder(patch_size=self.vae_ratio, patch_size_t=self.vae_ratio_t,
                                                  in_channels=24, out_channels=3, operations=operations, **cfg)

    def decode_output_shape(self, input_shape, **_kwargs):
        return super().decode_output_shape(input_shape)

    def decode(self, z, output_buffer=None, clamp_output=True):
        latents_mean = self.latents_mean.view(1, -1, 1, 1, 1).to(z)
        latents_std = self.latents_std.view(1, -1, 1, 1, 1).to(z)
        z = z * latents_std + latents_mean
        return self.decode_noncausal(z, output_buffer=output_buffer, clamp_output=clamp_output)

    def decode_noncausal(self, z, output_buffer=None, clamp_output=True):
        if output_buffer is None:
            output_buffer = torch.empty(self.decode_output_shape(z.shape), dtype=torch.float32,
                                        device=model_management.intermediate_device())
        still = z.shape[2] == 1
        if still:
            z = z.repeat(1, 1, self.decoder.block, 1, 1)
        eff_clamp = clamp_output if getattr(self, "_clamp_output_override", None) is None else bool(self._clamp_output_override)
        def _fin(p):
            if eff_clamp:
                return self._finalize_pixels(p)
            return p.float() * self.pixel_std.to(p.device, dtype=torch.float32) + self.pixel_mean.to(p.device, dtype=torch.float32)
        for i in range(z.shape[0]):
            for f0, part in self.decoder.iter_decode(self.post_quant_conv(z[i:i + 1]), only_first_frame=still):
                if still:
                    output_buffer[i:i + 1].copy_(_fin(part[:, :, :1]))
                    break
                output_buffer[i:i + 1, :, f0:f0 + part.shape[2]].copy_(_fin(part))
        return output_buffer


def _decode_memory(decoder, shape, dtype) -> float:
    """Activation bytes for latents [B,24,T,H,W]: the larger of the transformer stage and the detail-head stage."""
    _, _, T, H, W = shape
    T = decoder.block if T == 1 else T               # a still decodes as a block of copies
    HW, size = H * W, model_management.dtype_size(dtype)
    stream = T * HW * decoder.dim
    block = min(T, decoder.block) * HW + decoder.num_global
    vit = stream + block * (decoder.ring * 4 + 20) * decoder.dim
    detail = 0
    if decoder.use_detail:                            # per full-res pixel: a block's base/q/out + one piece's scratch
        detail = stream + (17 * 12 + decoder.detail_frames * 160) * 256 * HW
    return max(vit, detail) * size * 1.1


def load_comfy_crispvae(safetensors_path: str) -> Tuple["comfy.sd.VAE", Optional["comfy.sd.VAE"]]:
    """-> (decoder VAE, encoder VAE or None). The encoder is its own stock VAE, so encoding is exactly ComfyUI's and
    its weights are not loaded for a decode."""
    raw_sd, metadata = comfy.utils.load_torch_file(str(safetensors_path), return_metadata=True)

    enc_vae = None
    if "encoder.conv_in.weight" in raw_sd:
        enc_sd = {k: v for k, v in raw_sd.items() if k.split(".")[0] in ENCODER_PREFIXES}
        enc_vae = comfy.sd.VAE(sd=enc_sd, metadata=metadata)
        enc_vae.throw_exception_if_invalid()

    cfg = read_config([k[len("decoder."):] if k.startswith("decoder.") else k for k in raw_sd
                       if k.split(".")[0] not in ENCODER_PREFIXES], metadata)
    dec_sd = {}
    for key, value in raw_sd.items():
        head = key.split(".")[0]
        if head in ("encoder", "quant_conv"):
            continue
        if head not in ("post_quant_conv", "latents_mean", "latents_std", "decoder"):
            key = "decoder." + key
        dec_sd[key] = value
    dec_sd["post_quant_conv.weight"] = dec_sd["post_quant_conv.weight"].reshape(24, 24, 1, 1, 1)
    dec_sd.setdefault("latents_mean", torch.tensor(LATENTS_MEAN))
    dec_sd.setdefault("latents_std", torch.tensor(LATENTS_STD))
    # ComfyUI's quantised Linear only logs a missing weight, even with strict=True
    missing = [f"decoder.blocks.{i}.{n}.{p}" for i in range(cfg["num_layers"])
               for n in ("attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2") for p in ("weight", "bias")
               if f"decoder.blocks.{i}.{n}.{p}" not in dec_sd]
    if missing:
        raise RuntimeError(f"CrispVAE file is missing {len(missing)} tensors, e.g. {missing[:3]}")

    vae = comfy.sd.VAE(no_init=True)
    vae.output_channels, vae.pad_channel_value = 3, None
    vae.process_input = lambda image: image * 2.0 - 1.0
    vae.process_output = lambda image: image
    vae.working_dtypes = [torch.bfloat16, torch.float16, torch.float32]   # trained in BF16; FP16 for GPUs without it
    vae.disable_offload, vae.not_video, vae.size, vae.extra_1d_channel = False, False, None, None
    vae.crop_input, vae.handles_tiling, vae.format_encoded, vae.audio_sample_rate = True, True, None, 44100
    vae.latent_channels, vae.latent_dim = 24, 3
    vae.upscale_ratio = (lambda a: 4 * a - 3 * -(-a // 5), 16, 16)
    vae.upscale_index_formula = (4, 16, 16)
    vae.downscale_ratio = (lambda a: a // 17 * 5 + -(-(a % 17 + 3) // 4) if a % 17 else max(1, a // 17 * 5), 16, 16)
    vae.downscale_index_formula = (4, 16, 16)
    vae._tile_bounded_shape = lambda shape, *tiles: tuple(shape)          # the whole clip decodes at once
    vae.device = model_management.vae_device()
    offload_device = model_management.vae_offload_device()
    vae.vae_dtype = model_management.vae_dtype(vae.device, vae.working_dtypes)

    minimax_ops = comfy.ops.disable_weight_init
    minimax_quant = comfy.utils.detect_layer_quantization(dec_sd, "")
    if minimax_quant is not None:
        minimax_ops = comfy.ops.mixed_precision_ops(minimax_quant, vae.vae_dtype)
    vae.first_stage_model = MiniMaxH3CrispVideoVAE(cfg=cfg, operations=minimax_ops).eval()
    decoder = vae.first_stage_model.decoder
    vae.memory_used_decode = lambda shape, dtype: _decode_memory(decoder, shape, dtype)
    vae.memory_used_encode = lambda shape, dtype: 0

    vae.first_stage_model.to(vae.vae_dtype)
    model_management.archive_model_dtypes(vae.first_stage_model)
    vae.output_device = model_management.intermediate_device()
    fast_disk = (comfy.storage.state_dict_fast_disk(dec_sd)
                 if hasattr(comfy, "storage") and hasattr(comfy.storage, "state_dict_fast_disk") else False)
    mp = comfy.model_patcher.ModelPatcher
    if not vae.disable_offload and hasattr(comfy.model_patcher, "CoreModelPatcher"):
        mp = comfy.model_patcher.CoreModelPatcher
    vae.patcher = mp(vae.first_stage_model, load_device=vae.device, offload_device=offload_device, fast_disk=fast_disk)
    vae.first_stage_model.current_patcher = vae.patcher
    vae.first_stage_model.load_state_dict(dec_sd, strict=True, assign=vae.patcher.is_dynamic())
    if not vae.patcher.is_dynamic():
        vae.first_stage_model.to(vae.vae_dtype)
    vae.model_size()
    return vae, enc_vae
