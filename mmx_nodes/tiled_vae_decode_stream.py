"""H3 Tiled VAE Decode (Stream) - decode a huge H3 image / video latent tile by tile with raised-cosine (Hann)
feathered overlaps, and optionally stream the result to disk band by band, so neither VRAM nor host RAM ever holds
the whole decoded float picture (ledger L9.416; design: docs/research/agy_neon_mmx_ideas_2026-12-02.md A2 / C3).

Tiling is SPATIAL ONLY. The time axis of a video latent goes whole into every tile decode: the H3 / LTX-class video
VAEs are causal in time (upscale_ratio[0] = lambda t: 4t-3 style), so cutting time would change the decode and is
not done here.

Memory model (s = pixels per latent cell, measured from the first tile; T = decoded frames; Wp = width in pixels):
  VRAM  = VAE weights + ONE tile decode (tile_px x tile_px x T).
  RAM   = one band of float32 rows  T x tile_px x Wp x 3 x 4 B  + one decoded tile; plus the IMAGE output only when
          it fits ram_budget_gb (otherwise a strided preview of at most 1024 px is returned).
  Disk  = 16-bit PNG (streamed zlib), 16-bit TIFF (tifffile memmap) or half EXR (OpenImageIO scanlines), one file
          per frame, written top to bottom as bands become final.

Blend: every tile gets a separable weight wy(y) * wx(x); along an edge that borders another tile the weight ramps
with a raised cosine 0.5 - 0.5 cos(pi (i + 0.5) / ramp) over the overlap, borders of the picture keep weight 1.
Because the tile grid is a product grid, the weight sum is separable too (Sy(y) * Sx(x)), so each tile is
normalised as it lands and a finished band is final - no second accumulator pass.
"""

from __future__ import annotations

import math
import os
import re
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.interrupt_check import check as _c2c_interrupt_check  # noqa: E402
from mmx_utils.output_wired import output_is_wired  # noqa: E402

CATEGORY = "MiniMax H3/Decode"
FORMATS = ("none", "png16", "tiff16", "exr_half", "exr_fp32")
PREVIEW_MAX = 1024


# ---------------------------------------------------------------------------------------------------- tile plan
def axis_tiles(length: int, tile: int, overlap: int) -> list[tuple[int, int]]:
    """Latent tile spans covering [0, length): step tile - overlap, the last tile aligned to the end. An overlap of a
    whole tile or more is taken as half a tile: it used to step ONE cell (about a million decodes at 16K, L9.447)."""
    tile = max(1, min(int(tile), int(length)))
    if tile >= length:
        return [(0, length)]
    overlap = max(0, int(overlap))
    if overlap >= tile:
        overlap = tile // 2
    step = tile - overlap
    starts = list(range(0, length - tile, step)) + [length - tile]
    return [(s, s + tile) for s in sorted(set(starts))]


def hann_ramp(n: int) -> np.ndarray:
    i = np.arange(n, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(math.pi * (i + 0.5) / n)).astype(np.float32)


def axis_weights(spans_px: list[tuple[int, int]], total: int, ramp_px: int) -> list[np.ndarray]:
    """Per-tile 1-D weights. A ramp appears only on a side that touches a neighbour; it never exceeds the real
    overlap with that neighbour (the last, end-aligned tile can overlap more than nominal)."""
    out = []
    for k, (a, b) in enumerate(spans_px):
        w = np.ones(b - a, np.float32)
        if k > 0:
            ov = spans_px[k - 1][1] - a
            r = max(1, min(ramp_px, ov, b - a))
            w[:r] = np.minimum(w[:r], hann_ramp(r))
        if k < len(spans_px) - 1:
            ov = b - spans_px[k + 1][0]
            r = max(1, min(ramp_px, ov, b - a))
            w[-r:] = np.minimum(w[-r:], hann_ramp(r)[::-1])
        out.append(w)
    return out


def _weight_sum(spans_px, weights, total) -> np.ndarray:
    s = np.zeros(total, np.float64)
    for (a, b), w in zip(spans_px, weights):
        s[a:b] += w
    if (s <= 0).any():
        raise RuntimeError("tile plan leaves pixels uncovered (internal error)")
    return s.astype(np.float32)


# -------------------------------------------------------------------------------------------------------- writers
class _Png16Writer:
    """Streaming 16-bit RGB PNG (filter 0, zlib level 6); rows are appended in order."""

    def __init__(self, path: str, width: int, height: int):
        self.f = open(path, "wb")
        self.w, self.h, self.rows = width, height, 0
        self.z = zlib.compressobj(6)
        self.f.write(b"\x89PNG\r\n\x1a\n")
        self._chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 16, 2, 0, 0, 0))

    def _chunk(self, tag: bytes, data: bytes):
        self.f.write(struct.pack(">I", len(data)) + tag + data)
        self.f.write(struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    def write_rows(self, y0: int, rgb: np.ndarray):
        assert y0 == self.rows, "PNG rows must arrive in order"
        u16 = np.round(np.clip(rgb, 0.0, 1.0) * 65535.0).astype(">u2")
        raw = np.concatenate([np.zeros((u16.shape[0], 1), np.uint8),
                              u16.reshape(u16.shape[0], -1).view(np.uint8)], axis=1)
        data = self.z.compress(raw.tobytes())
        if data:
            self._chunk(b"IDAT", data)
        self.rows += u16.shape[0]

    def close(self):
        if self.f is None:
            return
        self._chunk(b"IDAT", self.z.flush())
        self._chunk(b"IEND", b"")
        self.f.close()
        self.f = None


class _Tiff16Writer:
    """Uncompressed 16-bit RGB TIFF written through a tifffile memory map (only the touched pages live in RAM)."""

    def __init__(self, path: str, width: int, height: int):
        import tifffile
        self.mm = tifffile.memmap(path, shape=(height, width, 3), dtype=np.uint16, photometric="rgb",
                                  bigtiff=height * width * 6 > 3_900_000_000)

    def write_rows(self, y0: int, rgb: np.ndarray):
        self.mm[y0:y0 + rgb.shape[0]] = np.round(np.clip(rgb, 0.0, 1.0) * 65535.0).astype(np.uint16)
        self.mm.flush()

    def close(self):
        if self.mm is not None:
            self.mm.flush()
            del self.mm
            self.mm = None


class _ExrHalfWriter:
    """Half-float RGB EXR, ZIP, written scanline band by band with OpenImageIO (same backend + spec as the Suite's
    mmx_utils/hdr_a29_io.write_exr 'oiio' branch). Values are not clamped."""

    def __init__(self, path: str, width: int, height: int):
        import OpenImageIO as oiio
        spec = oiio.ImageSpec(width, height, 3, oiio.HALF)
        spec.attribute("compression", "zip")
        self.out = oiio.ImageOutput.create(path)
        if self.out is None or not self.out.open(path, spec):
            raise RuntimeError(f"OpenImageIO could not create {path}: {oiio.geterror()}")

    def write_rows(self, y0: int, rgb: np.ndarray):
        px = np.ascontiguousarray(rgb, dtype=np.float32)
        px = np.clip(np.nan_to_num(px, nan=0.0, posinf=65504.0, neginf=-65504.0), -65504.0, 65504.0)
        if not self.out.write_scanlines(y0, y0 + px.shape[0], 0, px):
            raise RuntimeError(f"OpenImageIO scanline write failed: {self.out.geterror()}")

    def close(self):
        if self.out is not None:
            self.out.close()
            self.out = None


class _ExrFp32Writer:
    """32-bit float RGB EXR, ZIP, written scanline band by band with OpenImageIO. Unclamped."""

    def __init__(self, path: str, width: int, height: int):
        import OpenImageIO as oiio
        spec = oiio.ImageSpec(width, height, 3, oiio.FLOAT)
        spec.attribute("compression", "zip")
        self.out = oiio.ImageOutput.create(path)
        if self.out is None or not self.out.open(path, spec):
            raise RuntimeError(f"OpenImageIO could not create {path}: {oiio.geterror()}")

    def write_rows(self, y0: int, rgb: np.ndarray):
        px = np.ascontiguousarray(rgb, dtype=np.float32)
        fmax = float(np.finfo(np.float32).max)
        px = np.nan_to_num(px, nan=0.0, posinf=fmax, neginf=-fmax)
        if not self.out.write_scanlines(y0, y0 + px.shape[0], 0, px):
            raise RuntimeError(f"OpenImageIO scanline write failed: {self.out.geterror()}")

    def close(self):
        if self.out is not None:
            self.out.close()
            self.out = None


_WRITERS = {
    "png16": (_Png16Writer, "png"),
    "tiff16": (_Tiff16Writer, "tif"),
    "exr_half": (_ExrHalfWriter, "exr"),
    "exr_fp32": (_ExrFp32Writer, "exr"),
}


def exr_available() -> bool:
    try:
        import OpenImageIO  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def _safe_prefix(prefix: str) -> str:
    p = re.sub(r"[^A-Za-z0-9_\-/]", "_", str(prefix or "h3_decode")).strip("/") or "h3_decode"
    if any(part in ("", ".", "..") for part in p.split("/")):
        raise ValueError(f"filename_prefix '{prefix}' is not allowed")
    return p


def output_paths(out_dir: str, prefix: str, ext: str, n: int) -> list[str]:
    root = os.path.realpath(out_dir)
    base = os.path.realpath(os.path.join(root, _safe_prefix(prefix)))
    if os.path.commonpath([root, base]) != root:
        raise ValueError("filename_prefix leaves the ComfyUI output folder")
    os.makedirs(os.path.dirname(base), exist_ok=True)
    k = 0
    while True:   # never overwrite: first free run number
        paths = [f"{base}_{k:05d}_f{i:05d}.{ext}" if n > 1 else f"{base}_{k:05d}.{ext}" for i in range(n)]
        if not any(os.path.exists(p) for p in paths):
            return paths
        k += 1


# ------------------------------------------------------------------------------------------------------- engine
def _to_frames(img: torch.Tensor) -> torch.Tensor:
    """vae.decode output [B,H,W,C] or [B,T,H,W,C] -> float32 [N,H,W,C] on CPU."""
    img = img.detach().to("cpu", torch.float32)
    if img.ndim == 5:
        img = img.reshape(-1, *img.shape[-3:])
    if img.ndim != 4:
        raise RuntimeError(f"VAE returned shape {tuple(img.shape)}; expected [B,H,W,C] or [B,T,H,W,C]")
    return img


def tiled_decode_stream(decode_fn, latent: torch.Tensor, tile: int = 64, overlap: int = 16,
                        ramp_fraction: float = 1.0, sink=None, keep_image: bool = True):
    """Decode latent [B,C,h,w] or [B,C,T,h,w] tile by tile. `decode_fn(latent_tile) -> [B,(T,)H,W,C]`.
    `sink(y0, band)` receives final float32 rows [N, rows, Wp, C] in order. Returns (image|None, info dict)."""
    if latent.ndim not in (4, 5):
        raise ValueError(f"latent must be [B,C,h,w] or [B,C,T,h,w], got {tuple(latent.shape)}")
    h, w = int(latent.shape[-2]), int(latent.shape[-1])
    ys, xs = axis_tiles(h, tile, overlap), axis_tiles(w, tile, overlap)
    tile_h, tile_w = ys[0][1] - ys[0][0], xs[0][1] - xs[0][0]
    ramp_lat = max(1, min(overlap, tile_h - 1, tile_w - 1)) if overlap > 0 else 0

    first = _to_frames(decode_fn(latent[..., ys[0][0]:ys[0][1], xs[0][0]:xs[0][1]]))
    s = first.shape[1] / tile_h
    if first.shape[1] % tile_h or first.shape[2] != round(s * tile_w):
        raise RuntimeError(f"VAE output {tuple(first.shape)} is not an integer upscale of the latent tile "
                           f"{tile_h}x{tile_w}; this VAE cannot be tiled here")
    s = int(s)
    n_frames, chans = first.shape[0], first.shape[3]
    H, W = h * s, w * s
    ramp_px = max(1, int(round(ramp_lat * s * float(ramp_fraction)))) if ramp_lat else 1
    ys_px = [(a * s, b * s) for a, b in ys]
    xs_px = [(a * s, b * s) for a, b in xs]
    wy, wx = axis_weights(ys_px, H, ramp_px), axis_weights(xs_px, W, ramp_px)
    sy, sx = _weight_sum(ys_px, wy, H), _weight_sum(xs_px, wx, W)

    image = torch.empty((n_frames, H, W, chans), dtype=torch.float32) if keep_image else None
    band_cap = tile_h * s
    band = torch.zeros((n_frames, band_cap, W, chans), dtype=torch.float32)
    base = 0
    peak_band_bytes = band.numel() * 4
    for r, (ya, yb) in enumerate(ys):
        py0, py1 = ys_px[r]
        for c, (xa, xb) in enumerate(xs):
            _c2c_interrupt_check()
            dec = first if (r == 0 and c == 0) else _to_frames(decode_fn(latent[..., ya:yb, xa:xb]))
            if dec.shape[1] != py1 - py0 or dec.shape[2] != xs_px[c][1] - xs_px[c][0]:
                raise RuntimeError(f"tile ({r},{c}) decoded to {tuple(dec.shape)}; the VAE is not shape-stable")
            wgt = (torch.from_numpy(wy[r] / sy[py0:py1])[:, None] *
                   torch.from_numpy(wx[c] / sx[xs_px[c][0]:xs_px[c][1]])[None, :])
            band[:, py0 - base:py1 - base, xs_px[c][0]:xs_px[c][1]] += dec * wgt[None, :, :, None]
            del dec
        first = None
        flush_to = ys_px[r + 1][0] if r + 1 < len(ys) else H
        if flush_to > base:
            rows = band[:, :flush_to - base]
            if image is not None:
                image[:, base:flush_to] = rows
            if sink is not None:
                sink(base, rows)
            keep = band[:, flush_to - base:].clone()
            band.zero_()
            band[:, :keep.shape[1]] = keep
            del keep
            base = flush_to
    info = {"frames": n_frames, "height": H, "width": W, "channels": chans, "scale": s,
            "tiles": len(ys) * len(xs), "grid": (len(ys), len(xs)), "ramp_px": ramp_px,
            "band_bytes": peak_band_bytes}
    return image, info


def _strided_preview(n, H, W, c):
    k = max(1, math.ceil(max(H, W) / PREVIEW_MAX))
    return k, torch.zeros((n, math.ceil(H / k), math.ceil(W / k), c), dtype=torch.float32)


def run(vae_decode, latent: torch.Tensor, tile: int, overlap: int, ram_budget_gb: float, file_format: str,
        out_dir: str | None, filename_prefix: str):
    """Node body without ComfyUI: returns (IMAGE, path string, report)."""
    if file_format not in FORMATS:
        raise ValueError(f"file_format must be one of {FORMATS}")
    if file_format in ("exr_half", "exr_fp32") and not exr_available():
        raise RuntimeError(f"{file_format} needs OpenImageIO (pip install OpenImageIO); choose png16 or tiff16 instead")
    if file_format != "none" and not out_dir:
        raise ValueError("no output folder for the file stream")
    # The scale (px per latent cell) is only known from a decode, so tile 0 is decoded first to size the budget
    # check and the writers, then handed back to the engine through a one-shot cache (decoded once, not twice).
    budget = float(ram_budget_gb) * (1024 ** 3)
    state = {"writers": None, "paths": [], "preview": None, "k": 1}

    def make(info_like):
        n, H, W, c = info_like
        if file_format != "none":
            cls, ext = _WRITERS[file_format]
            state["paths"] = output_paths(out_dir, filename_prefix, ext, n)
            state["writers"] = [cls(p, W, H) for p in state["paths"]]

    cache = {}

    def decode_once(t):
        key = (tuple(t.shape), t.data_ptr(), t.stride())
        if "first" in cache and cache["first"][0] == key:
            return cache.pop("first")[1]
        return vae_decode(t)

    h, w = int(latent.shape[-2]), int(latent.shape[-1])
    ys, xs = axis_tiles(h, tile, overlap), axis_tiles(w, tile, overlap)
    t0 = latent[..., ys[0][0]:ys[0][1], xs[0][0]:xs[0][1]]
    d0 = vae_decode(t0)
    f0 = _to_frames(d0)
    s = f0.shape[1] // (ys[0][1] - ys[0][0])
    n, c = f0.shape[0], f0.shape[3]
    H, W = h * s, w * s
    full_bytes = n * H * W * c * 4
    keep = full_bytes <= budget
    cache["first"] = ((tuple(t0.shape), t0.data_ptr(), t0.stride()), d0)
    del f0
    if not keep and file_format == "none":
        raise RuntimeError(f"the decoded result needs {full_bytes / 1024 ** 3:.2f} GiB, over ram_budget_gb "
                           f"{ram_budget_gb}; pick a file_format to stream it to disk or raise the budget")
    make((n, H, W, c))
    if not keep:
        state["k"], state["preview"] = _strided_preview(n, H, W, c)

    def sink(y0, rows):
        if state["writers"]:
            # the writers declare RGB: a 1- or 2-channel decode is written as grey (its first channel), not as a
            # file whose rows are too short for its header (L9.447)
            arr = (rows[..., :3] if c >= 3 else rows[..., :1].expand(-1, -1, -1, 3).contiguous()).numpy()
            for i, wr in enumerate(state["writers"]):
                wr.write_rows(y0, arr[i])
        if state["preview"] is not None:
            k = state["k"]
            first = (-y0) % k
            if first < rows.shape[1]:
                sel = rows[:, first::k, ::k]
                state["preview"][:, (y0 + first) // k:(y0 + first) // k + sel.shape[1]] = sel

    try:
        image, info = tiled_decode_stream(decode_once, latent, tile, overlap, sink=sink, keep_image=keep)
    finally:
        for wr in state["writers"] or []:
            wr.close()
    out = image if keep else state["preview"]
    fate = "returned as IMAGE" if keep else f"over budget, IMAGE is a 1/{state['k']} strided preview"
    lines = [
        f"decoded {info['frames']} frame(s) of {info['width']}x{info['height']} px (x{info['scale']} per latent cell) "
        f"in {info['tiles']} tiles ({info['grid'][0]} rows x {info['grid'][1]} cols), latent tile {tile}, overlap "
        f"{overlap}, Hann ramp {info['ramp_px']} px; time axis kept whole in every tile",
        f"host RAM: band {info['band_bytes'] / 1024 ** 2:.1f} MiB; full float result {full_bytes / 1024 ** 2:.1f} MiB "
        f"-> {fate}",
    ]
    if int(overlap) >= int(tile) and info["tiles"] > 1:
        lines.append(f"NOTE: overlap {overlap} is not smaller than the tile ({tile}); half a tile was used instead")
    if state["paths"]:
        lines.append(f"wrote {len(state['paths'])} {file_format} file(s): {state['paths'][0]}"
                     + (f" ... {state['paths'][-1]}" if len(state["paths"]) > 1 else ""))
    return out, "\n".join(state["paths"]), "\n".join(lines)


# --------------------------------------------------------------------------------------------------------- node
class MiniMaxH3_TiledVAEDecodeStream(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_TiledVAEDecodeStream",
            display_name="H3 Tiled VAE Decode (Stream)",
            category=CATEGORY,
            description=(
                "Decodes a very large H3 image or video latent tile by tile with Hann-feathered overlaps, so VRAM "
                "holds one tile and host RAM one band of rows. Tiles are spatial only; the time axis stays whole "
                "(the video VAE is causal in time). Returns the IMAGE when it fits ram_budget_gb (else a strided "
                "preview) and can stream 16-bit PNG / TIFF or half EXR to the output folder."),
            search_aliases=["tiled vae decode", "stream decode", "huge decode", "decode to disk", "h3 decode"],
            inputs=[
                io.Vae.Input("vae", tooltip="The H3 (or any) VAE that decodes the latent; it is called once per tile."),
                io.Latent.Input("samples", tooltip="The image or video latent to decode. Video keeps its whole time axis per tile."),
                io.Int.Input("tile_size", default=64, min=8, max=1024, step=1,
                             tooltip="Tile edge in LATENT cells (x16 px for the H3 VAE)."),
                io.Int.Input("overlap", default=16, min=0, max=512, step=1,
                             tooltip="Overlap in latent cells; the seam is cross-faded with a raised cosine over it."),
                io.Float.Input("ram_budget_gb", default=4.0, min=0.0, max=1024.0, step=0.5,
                               tooltip="Return the full IMAGE only if its float32 size fits; otherwise a preview."),
                io.Combo.Input("file_format", options=list(FORMATS), default="none",
                               tooltip="Stream the decode to disk: png16 / tiff16 (clipped 0-1) or exr_half "
                                       "(unclipped, needs OpenImageIO). One file per frame."),
                io.String.Input("filename_prefix", default="h3_decode/h3", tooltip="Sub-folder / name prefix inside ComfyUI's output folder for streamed files (never outside it)."),
            ],
            outputs=[io.Image.Output(display_name="IMAGE", tooltip="The decoded image when it fits ram_budget_gb, otherwise a preview of at most 1024 px."), io.String.Output(display_name="paths", tooltip="One written file path per line (one file per frame); empty when file_format is none."),
                     io.String.Output(display_name="report", tooltip="Tile grid, overlap, scale, memory use and where the files went.")],
            # L9.447: it writes files, so it must run when only the files are wanted (nothing wired to its outputs)
            is_output_node=True,
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, vae, samples, tile_size=64, overlap=16, ram_budget_gb=4.0, file_format="none",
                filename_prefix="h3_decode/h3") -> io.NodeOutput:
        if file_format == "none" and not output_is_wired(cls):
            return io.NodeOutput(torch.zeros((1, 64, 64, 3)), "", "nothing to do: no output is connected and "
                                 "file_format is none")
        out_dir = None
        if file_format != "none":
            import folder_paths
            out_dir = folder_paths.get_output_directory()
        latent = samples["samples"]
        if getattr(latent, "is_nested", False):
            latent = latent.unbind()[0]
        decode_fn = vae.decode
        note = ""
        if file_format in ("exr_half", "exr_fp32"):
            from mmx_utils import hdr_flow as HF
            why = HF.can_decode_unclamped(vae)
            if why is None:
                decode_fn = lambda z: HF.decode_unclamped(vae, z)
            note = ("\nEXR content: NOT HDR as it stands. The files hold the decoder's code values (a display or log picture), "
                    "not scene-linear light, and carry no colour tag. "
                    + ("Values outside 0..1 are kept" if why is None else f"This VAE cuts at white ({why})"))
        image, paths, report = run(decode_fn, latent, tile_size, overlap, ram_budget_gb, file_format, out_dir,
                                   filename_prefix)
        return io.NodeOutput(image[..., :3].contiguous() if image.shape[-1] > 3 else image, paths, report + note)
