"""MiniMax-H3 CrispVAE: a fast MiniMax-H3 latent -> RGB video decoder. Needs only torch and safetensors.

  1. NonCausalViT3D backbone - NVIDIA Sol-H3-VAE decoder layout (24 layers, shifted-window attention), in plain PyTorch.
  2. ContentAnchor2D         - a clip-wide static summary per (y, x), injected at two taps.
  3. DetailHead              - post-unpatchify multi-scale conv head with causal temporal taps.

Geometry follows ComfyUI's `comfy/ldm/minimax/vae.py::NonCausalViT3DDecoder`: 16x16-token spatial windows over
5-latent temporal windows, 5 global rows per 5-latent block, and 3 of every 20 frames trimmed at each block start.

Code licence: GPL-3.0 (see LICENSE in this folder); geometry follows ComfyUI, architecture follows NVIDIA Sol-H3-VAE.

Standalone use:
    model = load_crispvae("minimax_h3_crispvae_int8_convrot.safetensors", device="cuda")
    frames = decode_latent(model, z)      # z [B,24,T,H,W] normalised latent -> [B,F,16H,16W,3] float32 in [0,1]
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..interrupt_check import check as _c2c_interrupt_check



ENCODER_PREFIXES = ("encoder", "quant_conv", "latents_mean", "latents_std")


IMAGENET_MEAN = (0.485, 0.456, 0.406)


IMAGENET_STD = (0.229, 0.224, 0.225)


LATENTS_MEAN = [
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
]


LATENTS_STD = [
    1.2223774194717407, 1.2767263650894165, 1.68317747116088865, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.96531379222869875, 1.05698859691619875,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049925, 0.7197399735450745, 0.69362932443618775,
    2.961095094680786, 2.7694199085235595, 3.0496184825897215, 2.1088054180145265,
    3.276226282119751, 3.1627357006073, 2.28168129920959475, 2.6127843856811525,
]


def unpatchify(out: torch.Tensor, T: int, H: int, W: int, C: int, pt: int, p: int) -> torch.Tensor:
    """[T*H*W, C*pt*p*p] token patches (rows in t,y,x order) -> [1, C, T*pt, H*p, W*p]."""
    out = out.reshape(1, T, H, W, C, pt, p, p)
    return out.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(1, C, T * pt, H * p, W * p)


@dataclass
class Geo:
    T: int
    H: int
    W: int
    nb: int
    S: int
    N: int
    rows: List[Tuple[int, int]]
    slot_rows: int
    tok: torch.Tensor            # [T*H*W] row of every token, (t, y, x) order
    glob: torch.Tensor           # [nb, S] rows of the global tokens
    gslot: torch.Tensor          # [nb, S] same, in ring-slot space (== glob when ring is None)
    shifts: List[dict] = field(default_factory=list)   # per parity: cos, sin [N, 24], windows_at, blocks_at

    def to(self, dev) -> "Geo":
        def mv(o):
            if torch.is_tensor(o):
                return o.to(dev, non_blocking=True)
            if isinstance(o, tuple):
                return tuple(mv(i) for i in o)
            if isinstance(o, list):
                return [mv(i) for i in o]
            if isinstance(o, dict):
                return {k: mv(v) for k, v in o.items()}
            return o
        return Geo(self.T, self.H, self.W, self.nb, self.S, self.N, self.rows, self.slot_rows, mv(self.tok), mv(self.glob),
                   mv(self.gslot), mv(self.shifts))


def build_geometry(T: int, H: int, W: int, *, window: int = 16, block: int = 5, time_shift: int = 2, S: int = 5,
                   ring: Optional[int] = 2, rope_theta: float = 100.0, rope_dim: int = 48, max_windows: int = 32) -> Geo:
    """CPU tables for one latent shape. ring=None -> slot space == row space (training / non-streaming)."""
    tb, ws, HW = block, window, H * W
    nb = -(-T // tb)
    starts = [min(b * tb, T) * HW + b * S for b in range(nb + 1)]
    st_t = torch.tensor(starts)
    t = torch.arange(T)
    tblk = t // tb
    row = (st_t[tblk] + (t - tblk * tb) * HW)[:, None, None] + torch.arange(HW).view(H, W)
    glob = st_t[1:][:, None] - S + torch.arange(S)
    if ring is None:
        slot, gslot, slot_rows = row, glob, 0
    else:
        slot_rows = tb * HW + S
        slot = row + ((tblk % ring) * slot_rows - st_t[tblk])[:, None, None]
        gslot = glob + ((torch.arange(nb) % ring) * slot_rows - st_t[:nb])[:, None]
    geo = Geo(T, H, W, nb, S, starts[-1], list(zip(starts, starts[1:])), slot_rows, row.reshape(-1), glob, gslot)

    def spans(n, shift, size):
        edges = ((max(i * size - shift, 0), min((i + 1) * size - shift, n)) for i in range(-(-(n + shift) // size)))
        return [(lo, hi) for lo, hi in edges if hi > lo]

    n_freq = rope_dim // 6
    inv_freq = 1.0 / rope_theta ** torch.arange(0, 1, 2 * 3 / rope_dim, dtype=torch.float32)
    assert len(inv_freq) == n_freq
    for s, st in ((0, 0), (ws // 2, time_shift)):
        axes = [((torch.arange(n) + o) % m + 0.5) / m * 2 - 1 for n, o, m in ((T, st, tb), (H, s, ws), (W, s, ws))]
        ids = torch.zeros(starts[-1], 3)      # global rows keep id 0 => no rotation
        ids[row.reshape(-1)] = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        ang = (2.0 * math.pi * ids[:, :, None] * inv_freq[None, None, :]).flatten(1)   # [N, 24]
        windows_at, done_at = [[] for _ in range(nb)], [0] * nb
        for t_lo, t_hi in spans(T, st, tb):
            blocks = sorted({t_lo // tb, (t_hi - 1) // tb})
            gk = gslot[blocks].reshape(-1)
            groups: Dict[int, list] = {}
            for y_lo, y_hi in spans(H, s, ws):
                for x_lo, x_hi in spans(W, s, ws):
                    qi = slot[t_lo:t_hi, y_lo:y_hi, x_lo:x_hi].reshape(-1)
                    groups.setdefault(len(qi), []).append((qi, torch.cat([qi, gk])))
            for wins in groups.values():
                for c in range(0, len(wins), max_windows):
                    windows_at[blocks[-1]].append(tuple(torch.stack(x) for x in zip(*wins[c:c + max_windows])))
            for b in blocks:
                done_at[b] = max(done_at[b], blocks[-1])
        blocks_at = [[c for c in range(nb) if done_at[c] == b] for b in range(nb)]
        geo.shifts.append({"cos": torch.cos(ang), "sin": torch.sin(ang), "windows_at": windows_at, "blocks_at": blocks_at})
    return geo


class RMSNormW(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


class _Attn(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.to_qkv = nn.Linear(dim, dim * 3)
        self.to_out = nn.Linear(dim, dim)


class _FF(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        self.w1 = nn.Linear(dim, dim * mult * 2)
        self.w2 = nn.Linear(dim * mult, dim)


class Block(nn.Module):
    def __init__(self, dim=2048):
        super().__init__()
        self.norm1 = RMSNormW(dim)
        self.attn = _Attn(dim)
        self.scale1 = nn.Parameter(torch.ones(dim))
        self.norm2 = RMSNormW(dim)
        self.ff = _FF(dim)
        self.scale2 = nn.Parameter(torch.ones(dim))


SWIGLU_GATE_FIRST = True   # silu(first half) * second half; flipped by the parity test if the teacher disagrees


def swiglu(h: torch.Tensor) -> torch.Tensor:
    a, b = h.chunk(2, dim=-1)
    return F.silu(a) * b if SWIGLU_GATE_FIRST else a * F.silu(b)


def rms_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float = 1e-5):
    """q, k [n, heads, 64]; cos/sin [n, 24]. Per-head RMSNorm (no affine) then split-half rope on the first 48 dims."""
    q, k = F.rms_norm(q, (q.shape[-1],), None, eps), F.rms_norm(k, (k.shape[-1],), None, eps)
    c, s = cos[:, None, :].to(q.dtype), sin[:, None, :].to(q.dtype)
    out = []
    for x in (q, k):
        h = c.shape[-1]
        x1, x2 = x[..., :h], x[..., h:2 * h]
        out.append(torch.cat([x1 * c - x2 * s, x1 * s + x2 * c, x[..., 2 * h:]], dim=-1))
    return out


def sdpa_windows(q, k, v):
    """q [nw, Lq, heads, dh], k/v [nw, Lk, heads, dh] -> [nw, Lq, heads*dh]."""
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return o.transpose(1, 2).reshape(q.shape[0], q.shape[1], -1)


class ContentAnchor2D(nn.Module):
    """Order-invariant clip-wide static summary per (y, x): [mean, rms(std), perceiver attention pool] over time of the
    embedded tokens -> 512 channels -> 3 residual 2D blocks over the FULL grid (so borders see across 16 px patches and 256 px
    windows). The pool is a learned-query softmax over T, so permuting frames does not change it."""

    def __init__(self, dim=2048, ch=512, heads=4, head_dim=64, n_blocks=3, groups=32, time_chunk=8):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.head_dim, self.dim, self.time_chunk = heads, head_dim, dim, time_chunk
        self.k_proj = nn.Linear(dim, heads * head_dim, bias=False)
        self.query = nn.Parameter(torch.randn(heads, head_dim) * head_dim ** -0.5)
        self.proj = nn.Linear(3 * dim, ch)
        self.convs = nn.ModuleList([nn.Conv2d(ch, ch, 3, padding=1) for _ in range(n_blocks)])
        self.norms = nn.ModuleList([nn.GroupNorm(groups, ch) for _ in range(n_blocks)])

    def _pool(self, z: torch.Tensor, embed) -> torch.Tensor:
        """z [1,24,T,H,W] -> [1, H, W, 3*dim]; time-chunked so the full-clip embedding is never materialised."""
        T = z.shape[2]
        tc = self.time_chunk
        logits = []
        for t0 in range(0, T, tc):
            e = embed(z[:, :, t0:t0 + tc])                                   # [1,t,H,W,dim]
            kk = self.k_proj(e).view(*e.shape[:-1], self.heads, self.head_dim)
            logits.append((kk * self.query.to(kk.dtype)).sum(-1).float() / math.sqrt(self.head_dim))   # [1,t,H,W,heads]
        w = torch.softmax(torch.cat(logits, 1), dim=1)
        s1 = s2 = pool = None
        for i, t0 in enumerate(range(0, T, tc)):
            e = embed(z[:, :, t0:t0 + tc]).float()
            wc = w[:, t0:t0 + tc]
            p = (wc[..., None] * e.view(*e.shape[:-1], self.heads, self.dim // self.heads)).sum(1).flatten(-2)
            a, b = e.sum(1), (e * e).sum(1)
            s1, s2, pool = (a, b, p) if s1 is None else (s1 + a, s2 + b, pool + p)
        mean = s1 / T
        rms = (s2 / T - mean * mean).clamp_min(0).add(1e-6).sqrt()
        return torch.cat([mean, rms, pool], dim=-1)

    def forward(self, z: torch.Tensor, embed, use_ckpt: bool = False) -> torch.Tensor:
        """-> [1, 512, H, W]"""
        if use_ckpt and torch.is_grad_enabled():
            feat = checkpoint(self._pool, z, embed, use_reentrant=False)
        else:
            feat = self._pool(z, embed)
        a = self.proj(feat.to(self.proj.weight.dtype if not torch.is_autocast_enabled() else feat.dtype)).permute(0, 3, 1, 2)
        for conv, norm in zip(self.convs, self.norms):
            a = a + F.silu(norm(conv(a)))
        return a


class TemporalMix(nn.Module):
    """Causal 3-tap temporal conv over frames [F, C, h, w] with channel mixing. State = last 2 INPUT frames."""

    def __init__(self, C):
        super().__init__()
        self.mix = nn.Conv2d(3 * C, C, 1)

    def forward(self, x, state=None):
        prev = state if state is not None else x[:1].expand(2, -1, -1, -1)
        xp = torch.cat([prev.to(x.dtype), x], 0)
        y = self.mix(torch.cat([xp[:-2], xp[1:-1], xp[2:]], 1))
        return y, xp[-2:]


class DWTemporal(nn.Module):
    """Causal depthwise 3-tap temporal conv."""

    def __init__(self, C):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(3, C, 1, 1))
        with torch.no_grad():
            self.w[2].fill_(1.0)

    def forward(self, x, state=None):
        prev = state if state is not None else x[:1].expand(2, -1, -1, -1)
        xp = torch.cat([prev.to(x.dtype), x], 0)
        w = self.w.to(x.dtype)
        y = xp[2:] * w[2]
        y = y.addcmul_(xp[1:-1], w[1]).addcmul_(xp[:-2], w[0])
        return y, xp[-2:]


class DenseResBlock(nn.Module):
    def __init__(self, C, groups, dilation: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(C, C, 3, padding=dilation, dilation=dilation)
        self.tconv = TemporalMix(C)
        self.norm = nn.GroupNorm(groups, C)      # per frame (batch = frames): no cross-frame statistics

    def forward(self, x, state=None):
        y, st = self.tconv(self.conv(x), state)
        return x + F.silu(self.norm(y)), st


class DWResBlock(nn.Module):
    def __init__(self, C, expand=2):
        super().__init__()
        self.dw = nn.Conv2d(C, C, 3, padding=1, groups=C)
        self.tdw = DWTemporal(C)
        self.pw1 = nn.Conv2d(C, C * expand, 1)
        self.pw2 = nn.Conv2d(C * expand, C, 1)

    def forward(self, x, state=None):
        y, st = self.tdw(self.dw(x), state)
        return x + self.pw2(F.silu(self.pw1(y))), st


class DetailHead(nn.Module):
    """u = norm_out(tokens) -> residual RGB (in the decoder's pre-ImageNet space), breaking proj_out's 1024-dim nullspace and
    the 16 px patch / 128-256 px window / 17-frame block seams with convs that cross them. The dilated 1/4-res blocks
    give the reach (+-32 px at dil 1,1,2,4) needed to blend a band offset across a window border."""

    def __init__(self, dim=2048, q_dil=(1, 1, 2, 4), f_depth=1):
        super().__init__()
        self.detail_in = nn.Linear(dim, 48 * 4 * 4 * 4)
        self.rgb_q_proj = nn.Conv2d(3, 48, 1)
        self.q_blocks = nn.ModuleList([DenseResBlock(48, 16, d) for d in q_dil])
        self.up_h = nn.Conv2d(48, 96, 1)
        self.rgb_h_proj = nn.Conv2d(3, 24, 1)
        self.h_blocks = nn.ModuleList([DenseResBlock(24, 8) for _ in range(2)])
        self.up_f = nn.Conv2d(24, 64, 1)
        self.rgb_f_proj = nn.Conv2d(3, 16, 1)
        self.f_blocks = nn.ModuleList([DWResBlock(16) for _ in range(f_depth)])
        self.out_conv = nn.Conv2d(16, 3, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, q: torch.Tensor, rgb: torch.Tensor, state: Optional[dict] = None, max_frames: int = 0):
        """q [F,48,4h,4w] (trimmed), rgb [F,3,16h,16w] decoder-space base. Returns (delta [F,3,16h,16w], new_state).
        max_frames>0 (inference only) runs the frames in pieces; the causal state carries over, so the math is identical."""
        if max_frames and not torch.is_grad_enabled() and q.shape[0] > max_frames:
            outs = []
            for f in range(0, q.shape[0], max_frames):
                _c2c_interrupt_check()  # L9.525 Stop button
                o, state = self.forward(q[f:f + max_frames], rgb[f:f + max_frames], state)
                outs.append(o)
            return torch.cat(outs, 0), state
        st_in, st = state or {}, {}
        x = q + self.rgb_q_proj(F.avg_pool2d(rgb, 4))
        for i, b in enumerate(self.q_blocks):
            x, st[f"q{i}"] = b(x, st_in.get(f"q{i}"))
        x = F.pixel_shuffle(self.up_h(x), 2) + self.rgb_h_proj(F.avg_pool2d(rgb, 2))
        for i, b in enumerate(self.h_blocks):
            x, st[f"h{i}"] = b(x, st_in.get(f"h{i}"))
        x = F.pixel_shuffle(self.up_f(x), 2) + self.rgb_f_proj(rgb)
        for i, b in enumerate(self.f_blocks):
            x, st[f"f{i}"] = b(x, st_in.get(f"f{i}"))
        return self.out_conv(x), st


class H3PerceiverFastDecoder(nn.Module):
    def __init__(self, num_layers: int = 24, dim: int = 2048, heads: int = 32, dim_head: int = 64, num_registers: int = 4,
                 window: int = 16, block: int = 5, time_shift: int = 2, frames_to_trim: int = 3, anchor_ch: int = 512,
                 use_anchor: bool = True, use_detail: bool = True, ring: int = 2, tap_at: Optional[int] = None,
                 q_dil: Sequence[int] = (1, 1, 2, 4), f_depth: int = 1):
        super().__init__()
        self.L, self.dim, self.heads, self.dh = num_layers, dim, heads, dim_head
        self.window, self.block, self.time_shift, self.trim, self.S, self.ring = window, block, time_shift, frames_to_trim, num_registers + 1, ring
        self.use_anchor, self.use_detail = use_anchor, use_detail
        self.post_quant_conv = nn.Linear(24, 24)
        self.x_embedder = nn.Linear(24, dim)
        self.register_tokens = nn.Parameter(torch.zeros(1, num_registers, dim))
        self.blocks = nn.ModuleList([Block(dim) for _ in range(num_layers)])
        self.norm_out = nn.LayerNorm(dim, eps=1e-5)
        self.proj_out = nn.Linear(dim, 3 * 4 * 16 * 16)
        self.tap_layers = (num_layers // 2 if tap_at is None else tap_at, num_layers)   # inject BEFORE layer tap_at and before norm_out
        if use_anchor:
            self.anchor = ContentAnchor2D(dim, anchor_ch)
            self.tap_gate = nn.ModuleList([nn.Linear(dim + anchor_ch, anchor_ch) for _ in range(2)])
            self.tap_up = nn.ModuleList([nn.Linear(anchor_ch, dim) for _ in range(2)])
            for u in self.tap_up:
                nn.init.zeros_(u.weight)
                nn.init.zeros_(u.bias)
        if use_detail:
            self.detail = DetailHead(dim, tuple(q_dil), f_depth)
        self.register_buffer("lat_mean", torch.tensor(LATENTS_MEAN).view(1, 1, 1, 1, 24), persistent=False)
        self.register_buffer("lat_std", torch.tensor(LATENTS_STD).view(1, 1, 1, 1, 24), persistent=False)
        self.register_buffer("pix_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("pix_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self._geo: Dict[tuple, Geo] = {}
        self.detail_frames = 3      # inference: full-res frames processed per piece (VRAM); identical math
        self.train_ffn_rows = 8192  # training: rows per separately checkpointed FFN piece (VRAM; identical math)
        self.ffn_rows = 6144        # inference: rows per FFN piece (VRAM)

    def geometry(self, T, H, W, device, ring) -> Geo:
        key = (T, H, W, str(device), ring)
        g = self._geo.get(key)
        if g is None:
            g = build_geometry(T, H, W, window=self.window, block=self.block, time_shift=self.time_shift, S=self.S, ring=ring).to(device)
            self._geo[key] = g
        return g

    def embed(self, z: torch.Tensor) -> torch.Tensor:
        """normalised latent [1,24,t,H,W] -> [1,t,H,W,dim] tokens (denorm -> post_quant_conv -> x_embedder)."""
        zc = z.permute(0, 2, 3, 4, 1)
        zc = zc * self.lat_std.to(zc.dtype) + self.lat_mean.to(zc.dtype)
        return self.x_embedder(self.post_quant_conv(zc))

    def _init_x(self, z, geo: Geo) -> torch.Tensor:
        if not torch.is_grad_enabled():           # inference: embed block by block straight into the residual stream
            dt = self.x_embedder.weight.dtype
            x = torch.empty(geo.N, self.dim, dtype=dt, device=z.device)
            g = torch.cat([self.register_tokens[0].to(dt), torch.zeros(1, self.dim, dtype=dt, device=z.device)], 0)
            HW = geo.H * geo.W
            for b, (r0, r1) in enumerate(geo.rows):
                t0 = b * self.block
                n = (r1 - r0 - geo.S) // HW
                x[r0:r0 + n * HW] = self.embed(z[:, :, t0:t0 + n]).reshape(-1, self.dim)
                x[r1 - geo.S:r1] = g
            return x
        tok = self.embed(z).reshape(-1, self.dim)
        g = torch.cat([self.register_tokens[0].to(tok.dtype), tok.new_zeros(1, self.dim)], 0).repeat(geo.nb, 1)
        if torch.is_grad_enabled():
            x = tok.new_zeros(geo.N, self.dim).index_copy(0, geo.tok, tok)
            return x.index_copy(0, geo.glob.reshape(-1), g)
        x = torch.empty(geo.N, self.dim, dtype=tok.dtype, device=tok.device)
        x[geo.tok] = tok
        x[geo.glob.reshape(-1)] = g
        return x

    def _qkv(self, blk: Block, x_rows, cos, sin):
        n = x_rows.shape[0]
        qkv = F.linear(blk.norm1(x_rows), blk.attn.to_qkv.weight, blk.attn.to_qkv.bias).view(n, self.heads, 3 * self.dh)
        q, k, v = qkv.chunk(3, -1)
        q, k = rms_rope(q, k, cos, sin)
        return q, k, v

    def _post(self, blk: Block, attn_rows, x_rows):
        x = x_rows + blk.scale1.to(x_rows.dtype) * blk.attn.to_out(attn_rows)
        return x + blk.scale2.to(x.dtype) * blk.ff.w2(swiglu(blk.ff.w1(blk.norm2(x))))

    def _post_inplace(self, blk: Block, attn_rows, x_rows):
        """inference: same math as _post, written into x_rows piece by piece (bounds the 16384-wide FFN activation)."""
        for i in range(0, x_rows.shape[0], self.ffn_rows):
            j = i + self.ffn_rows
            x_rows[i:j] = self._post(blk, attn_rows[i:j], x_rows[i:j])

    def _tap(self, x, geo: Geo, anchor_hw, i: int):
        """x [N, dim] + motion-gated anchor on the token rows. anchor_hw [H*W, ch]."""
        if anchor_hw is None:
            return x
        if torch.is_grad_enabled():
            h = x[geo.tok]
            a = anchor_hw.to(h.dtype).repeat(geo.T, 1)
            g = torch.sigmoid(self.tap_gate[i](torch.cat([h, a], -1)))
            return x.index_add(0, geo.tok, self.tap_up[i](g * a).to(x.dtype))
        HW = geo.H * geo.W
        for r0, r1 in geo.rows:
            h = x[r0:r1 - geo.S]
            a = anchor_hw.to(h.dtype).repeat((r1 - r0 - geo.S) // HW, 1)
            g = torch.sigmoid(self.tap_gate[i](torch.cat([h, a], -1)))
            x[r0:r1 - geo.S] = h + self.tap_up[i](g * a)
        return x

    def _heads_from_tokens(self, x, geo: Geo, blocks=None):
        """final tokens -> per-native-block (base rgb [F,3,16h,16w], q [F,48,4h,4w]) trimmed, concatenated over blocks."""
        H, W, S, tr = geo.H, geo.W, geo.S, self.trim
        bases, qs = [], []
        for r0, r1 in (geo.rows if blocks is None else [geo.rows[b] for b in blocks]):
            u = self.norm_out(x[r0:r1 - S])
            n = (r1 - r0 - S) // (H * W)
            bases.append(unpatchify(self.proj_out(u), n, H, W, 3, 4, 16)[0, :, tr:].transpose(0, 1))
            if self.use_detail:
                qs.append(unpatchify(self.detail.detail_in(u), n, H, W, 48, 4, 4)[0, :, tr:].transpose(0, 1))
        return bases, qs

    def _stream_layers(self, x, geo: Geo, anchor_hw, first: int, last: int):
        """layers [first, last) over the whole clip through the 2-block q/k/v ring, in place in x (no autograd)."""
        D, R, heads, dh, SR = self.dim, self.ring, self.heads, self.dh, geo.slot_rows
        dev = x.device
        q, k, v = (torch.empty(R * SR, heads, dh, dtype=x.dtype, device=dev) for _ in range(3))
        attn_out = torch.empty(R * SR, D, dtype=x.dtype, device=dev)
        for li in range(first, last):
            blk = self.blocks[li]
            if li == self.tap_layers[0]:
                x = self._tap(x, geo, anchor_hw, 0)
            sh = geo.shifts[li % 2]
            for b, (r0, r1) in enumerate(geo.rows):
                s0 = (b % R) * SR
                s1 = s0 + r1 - r0
                qq, kk, vv = self._qkv(blk, x[r0:r1], sh["cos"][r0:r1], sh["sin"][r0:r1])
                q[s0:s1], k[s0:s1], v[s0:s1] = qq, kk, vv
                for qi, ki in sh["windows_at"][b]:
                    attn_out[qi] = sdpa_windows(q[qi], k[ki], v[ki])
                gs = geo.gslot[b]
                o = F.scaled_dot_product_attention(q[gs].transpose(0, 1)[None], k[s0:s1].transpose(0, 1)[None], v[s0:s1].transpose(0, 1)[None])
                attn_out[gs] = o[0].transpose(0, 1).reshape(-1, D)
                for c in sh["blocks_at"][b]:
                    c0, c1 = geo.rows[c]
                    cs = (c % R) * SR
                    self._post_inplace(blk, attn_out[cs:cs + c1 - c0], x[c0:c1])
        return x

    def to_rgb(self, out: torch.Tensor) -> torch.Tensor:
        """decoder-space [F,3,H,W] -> RGB in [0,1] (unclamped)."""
        return out * self.pix_std.to(out.dtype) + self.pix_mean.to(out.dtype)

    @torch.no_grad()
    def iter_decode(self, z: torch.Tensor, only_first_frame: bool = False,
                    clamp_output: bool = True) -> Iterator[Tuple[int, torch.Tensor]]:
        """z [1,24,T,H,W] normalised latents -> yields (first frame, rgb [F,3,16H,16W] in [0,1]) per native 5-latent block.
        only_first_frame: yield just frame 0 (stills). The detail head is causal and per-frame, so it equals frame 0 of the
        full decode while running on one frame instead of a block of 17."""
        dev = z.device
        z = z.to(self.proj_out.weight.dtype)
        _, _, T, H, W = z.shape
        geo = self.geometry(T, H, W, dev, self.ring)
        x = self._init_x(z, geo)
        anchor_hw = None
        if self.use_anchor:
            anchor_hw = self.anchor(z, self.embed)[0].permute(1, 2, 0).reshape(H * W, -1)
        x = self._stream_layers(x, geo, anchor_hw, 0, self.L)
        yield from self._decode_tokens(x, geo, anchor_hw, only_first_frame, clamp_output=clamp_output)

    def _decode_tokens(self, x, geo: Geo, anchor_hw, only_first_frame: bool = False,
                       clamp_output: bool = True) -> Iterator[Tuple[int, torch.Tensor]]:
        x = self._tap(x, geo, anchor_hw, 1)
        state, f0 = None, 0
        for r0, r1 in geo.rows:
            bases, qs = self._heads_from_tokens_block(x, geo, r0, r1)
            if only_first_frame:
                bases, qs = bases[:1], qs[:1] if qs is not None else None
            out = bases
            if self.use_detail:
                delta, state = self.detail(qs, bases, state, max_frames=self.detail_frames)
                out = bases + delta
            rgb = out * self.pix_std.to(out.dtype) + self.pix_mean.to(out.dtype)
            if clamp_output:
                rgb = rgb.clamp_(0, 1)
            yield f0, rgb
            if only_first_frame:
                break
            f0 += rgb.shape[0]

    def _heads_from_tokens_block(self, x, geo, r0, r1):
        H, W, S, tr = geo.H, geo.W, geo.S, self.trim
        u = self.norm_out(x[r0:r1 - S])
        n = (r1 - r0 - S) // (H * W)
        base = unpatchify(self.proj_out(u), n, H, W, 3, 4, 16)[0, :, tr:].transpose(0, 1).contiguous()
        q = unpatchify(self.detail.detail_in(u), n, H, W, 48, 4, 4)[0, :, tr:].transpose(0, 1).contiguous() if self.use_detail else None
        return base, q

    @staticmethod
    def n_frames(T: int, block: int = 5, trim: int = 3) -> int:
        return T * 4 - trim * (-(-T // block))

    @torch.no_grad()
    def decode_clip(self, z: torch.Tensor, out: str = "u8_gpu", out_buf: Optional[torch.Tensor] = None,
                    clamp_output: bool = True):
        """Whole clip -> uint8 [F, 16H, 16W, 3] (RGB). out: 'u8_gpu' | 'u8_cpu' | 'float' (float32 [F,3,H,W], big).
        out_buf: a preallocated (pinned, for 'u8_cpu') uint8 buffer to write into, so the output never occupies VRAM."""
        if z.dim() == 4:
            z = z[None]
        T, H, W = z.shape[2:]
        Fr = self.n_frames(T, self.block, self.trim)
        dev = z.device
        if out_buf is not None:
            buf = out_buf
        elif out == "float":
            buf = torch.empty(Fr, 3, 16 * H, 16 * W, dtype=torch.float32, device="cpu")
        else:
            buf = torch.empty(Fr, 16 * H, 16 * W, 3, dtype=torch.uint8, device=dev if out == "u8_gpu" else "cpu", pin_memory=(out == "u8_cpu"))
        for f0, rgb in self.iter_decode(z, clamp_output=clamp_output):
            n = rgb.shape[0]
            if out == "float":
                buf[f0:f0 + n] = rgb.float().cpu()
            else:
                buf[f0:f0 + n].copy_((rgb.float() * 255).round().clamp_(0, 255).to(torch.uint8).permute(0, 2, 3, 1), non_blocking=True)
        return buf


# --------------------------------------------------------------------------------------------------- loading
def convrot_matrix(n: int = 256, dtype=torch.float32, device="cpu") -> torch.Tensor:
    """The ConvRot Hadamard-Kronecker matrix (symmetric and its own inverse). n must be a power of 4."""
    h4 = torch.ones(4, 4) - 2.0 * torch.flip(torch.eye(4), dims=[1])
    r = h4
    while r.shape[0] < n:
        r = torch.kron(r, h4)
    if r.shape[0] != n:
        raise ValueError(f"ConvRot group size must be a power of 4, got {n}")
    return (r / math.sqrt(n)).to(device=device, dtype=dtype)


def _dequantize(codes: torch.Tensor, scale: torch.Tensor, marker: Optional[torch.Tensor], device) -> torch.Tensor:
    """int8 [rows, cols] + float [rows, 1] scale -> float32 weight, undoing ConvRot when the marker asks for it."""
    q = json.loads(bytes(marker.tolist()).decode("utf-8")) if marker is not None else {}
    if q.get("format", "int8_tensorwise") != "int8_tensorwise":
        raise ValueError(f"unsupported quantisation format {q.get('format')!r}")
    w = codes.to(device).float() * scale.to(device).float()
    if q.get("convrot"):
        n = int(q.get("convrot_groupsize", 256))
        rows, cols = w.shape
        w = (w.reshape(rows, cols // n, n) @ convrot_matrix(n, device=w.device)).reshape(rows, cols)
    return w


def read_config(state_keys: Sequence[str], metadata: Optional[dict]) -> dict:
    """Model shape from the safetensors `tela.*` metadata, with fallbacks. A file without `anchor.query` is a raw
    Sol-H3-VAE decoder: no anchor, no detail head."""
    meta = metadata or {}
    crisp = "anchor.query" in state_keys
    n_blocks = len({k.split(".")[1] for k in state_keys if k.startswith("blocks.")})
    num_layers = int(meta.get("tela.num_layers", n_blocks or 24))
    tap_at = int(meta.get("tela.tap_at", 20 if num_layers == 24 else num_layers // 2))
    q_dil = tuple(int(d) for d in meta.get("tela.q_dil", "1,1,2,4").split(","))
    flag = lambda key, default: meta[key] == "1" if key in meta else default
    return {"num_layers": num_layers, "tap_at": tap_at, "q_dil": q_dil, "f_depth": int(meta.get("tela.f_depth", 1)),
            "use_anchor": flag("tela.use_anchor", crisp),
            "use_detail": flag("tela.use_detail", "detail.out_conv.weight" in state_keys)}


def load_crispvae(safetensors_path: str, device="cuda", dtype: torch.dtype = torch.bfloat16) -> H3PerceiverFastDecoder:
    """Load a CrispVAE (bf16 or int8_convrot) or a Sol-H3-VAE decoder file. int8 weights are dequantised into `dtype`
    on `device`, so the model runs with ordinary torch ops. Every decoder tensor must be present, or this raises."""
    from safetensors import safe_open

    with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
        metadata = f.metadata()
        # an all-in-one (or merged Sol) file also holds the H3 encoder: not part of this decoder, so not read here
        raw = {k[len("decoder."):] if k.startswith("decoder.") else k: f.get_tensor(k) for k in f.keys()
               if k.split(".")[0] not in ENCODER_PREFIXES}

    state: Dict[str, torch.Tensor] = {}
    for key, value in raw.items():
        if key.endswith((".weight_scale", ".comfy_quant")):
            continue
        if value.dtype == torch.int8:
            stem = key[: -len(".weight")]
            if stem + ".weight_scale" not in raw:
                raise ValueError(f"{key} is int8 but has no {stem}.weight_scale")
            value = _dequantize(value, raw[stem + ".weight_scale"], raw.get(stem + ".comfy_quant"), device)
        state[key] = value.to(device=device, dtype=dtype)
    if "post_quant_conv.weight" in state:
        state["post_quant_conv.weight"] = state["post_quant_conv.weight"].reshape(24, 24)

    cfg = read_config(state.keys(), metadata)
    with torch.device("meta"):                      # no random init: every parameter is assigned from the file
        model = H3PerceiverFastDecoder(**cfg)
    model.load_state_dict(state, strict=True, assign=True)
    for name, values, shape in (("lat_mean", LATENTS_MEAN, (1, 1, 1, 1, 24)), ("lat_std", LATENTS_STD, (1, 1, 1, 1, 24)),
                                ("pix_mean", IMAGENET_MEAN, (1, 3, 1, 1)), ("pix_std", IMAGENET_STD, (1, 3, 1, 1))):
        setattr(model, name, torch.tensor(values, device=device, dtype=torch.float32).view(shape))
    return model.eval().requires_grad_(False)


@torch.no_grad()
def decode_latent(model: H3PerceiverFastDecoder, z: torch.Tensor, on_block=None,
                  clamp_output: bool = True) -> torch.Tensor:
    """Normalised latents [B,24,T,H,W] (or [24,T,H,W]) -> float32 CPU [B,F,16H,16W,3] in [0,1].
    A single latent (T == 1) decodes as a full 5-latent block of copies, keeping the first frame."""
    if z.dim() == 4:
        z = z[None]
    if z.dim() != 5 or z.shape[1] != 24:
        raise ValueError(f"expected MiniMax-H3 video latents [B,24,T,H,W], got {tuple(z.shape)}")
    device = model.proj_out.weight.device
    B, _, T, H, W = z.shape
    still = T == 1
    n_frames = 1 if still else model.n_frames(T, model.block, model.trim)
    out = torch.empty(B, n_frames, 16 * H, 16 * W, 3, dtype=torch.float32, device="cpu")
    for i in range(B):
        zi = z[i:i + 1].to(device)
        if still:
            zi = zi.repeat(1, 1, model.block, 1, 1)
        for f0, rgb in model.iter_decode(zi, only_first_frame=still, clamp_output=clamp_output):
            _c2c_interrupt_check()  # L9.525 Stop button
            out[i, f0:f0 + rgb.shape[0]] = rgb.permute(0, 2, 3, 1).float().cpu()
            if on_block is not None:
                on_block()
    return out
