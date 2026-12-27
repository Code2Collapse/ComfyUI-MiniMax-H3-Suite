# PORTED FROM: https://github.com/mo-akkakk/ComfyUI-MiniMaxH3-TemporalWindow-SpatialTiles@2dae4c4 h3_refs.py (MIT,
# Copyright (c) 2026 Mohamed (mo-akkakk); licence text in THIRD_PARTY_LICENSES/
# ComfyUI-MiniMaxH3-TemporalWindow-SpatialTiles-LICENSE.txt). Distributed as part of a GPL-3.0 work.
# Modified by Code2Collapse, 2026-12-03 (H3 zero-offset plan S2/S6): float Lanczos instead of core's 8-bit one;
# ref_video_size = exact (reference videos on the generation's own canvas, RoPE offset 0).
"""Reference to Video with larger reference videos (ref_video_size = match).

The native node scales every reference video to a 768-short-edge canvas (about 1 MP). This node runs the
native node unchanged, but hands it a stand-in VAE: when the native node encodes a reference video, the
stand-in encodes the original video at the generation's pixel area instead (keeping its aspect, never
upscaling the source), so each video is encoded once, directly at the larger size. The text encoder sees
exactly what it sees in the native node. Afterwards the video blocks' sizes are set to match."""

import math

from . import h3_plate

CANVAS_MULTIPLE = 32
EXACT_ASPECT_TOLERANCE = 0.025  # 2.5 %: also 1280x720 on 1280x736 (2.2 %), a plate whose height is off the 32 grid


def match_canvas(vw, vh, width, height):
    """The reference canvas at the generation's pixel area, keeping the video's aspect, never above the source."""
    area = min(width * height, vw * vh)
    s = math.sqrt(area / (vw * vh))
    return (max(CANVAS_MULTIPLE, round(vw * s / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
            max(CANVAS_MULTIPLE, round(vh * s / CANVAS_MULTIPLE) * CANVAS_MULTIPLE))


def exact_canvas(vw, vh, width, height):
    """ref_video_size = exact: (w, h, max RoPE offset px) for a reference video of vw x vh shown with a generation of
    width x height. Within 2.5 % aspect: the generation canvas itself (offset 0: every reference patch sits where the
    target's does). Otherwise the 32-grid size near the video's aspect at the generation's area with the smallest
    offset (mmx_utils.h3_geometry.stream_offset_px); the offset is reported, never hidden."""
    width, height = int(width), int(height)
    if abs((vw / vh) / (width / height) - 1.0) <= EXACT_ASPECT_TOLERANCE:
        return width, height, 0.0
    aspect = vw / vh
    w0 = math.sqrt(width * height * aspect)
    best = None
    for dw in range(-4, 5):
        w = max(CANVAS_MULTIPLE, round(w0 / CANVAS_MULTIPLE) * CANVAS_MULTIPLE + dw * CANVAS_MULTIPLE)
        for dh in range(-1, 2):
            h = max(CANVAS_MULTIPLE, round(w / aspect / CANVAS_MULTIPLE) * CANVAS_MULTIPLE + dh * CANVAS_MULTIPLE)
            off = h3_plate.offset_px(width, height, w, h)
            key = (off, abs(w / h / aspect - 1.0))
            if best is None or key < best[0]:
                best = (key, w, h, off)
    return best[1], best[2], best[3]


class BigVideoVAE:
    """Stand-in for the video VAE during the native Reference to Video call. Images (single frames) and
    anything it does not recognise are encoded as they are; the k-th reference video (5+ frames) is encoded
    from the k-th original video at the larger canvas, when that is larger than the native one."""

    def __init__(self, vae, videos, width, height, mode="match"):
        self.vae = vae
        self.mode = mode            # match (upstream) / exact (C2C 2026-12-03: the generation canvas itself)
        self.offsets = []           # per encoded video: max RoPE offset px against the generation canvas
        self.videos = list(videos)  # originals, in the order the native node encodes them
        self.width, self.height = width, height
        self.sizes = []             # per encoded video: (w, h) actually used

    def __getattr__(self, name):
        return getattr(self.vae, name)

    def encode(self, pixels, *args, **kwargs):
        if pixels.ndim != 4 or pixels.shape[0] < 5 or len(self.sizes) >= len(self.videos):
            return self.vae.encode(pixels, *args, **kwargs)
        orig = self.videos[len(self.sizes)]
        n, nh, nw = pixels.shape[0], pixels.shape[1], pixels.shape[2]
        if self.mode == "exact":
            cw, ch, off = exact_canvas(orig.shape[2], orig.shape[1], self.width, self.height)
            self.offsets.append(off)
        else:
            cw, ch = match_canvas(orig.shape[2], orig.shape[1], self.width, self.height)
            if cw * ch <= nw * nh:
                self.sizes.append((nw, nh))  # the native canvas is already as large
                self.offsets.append(None)
                if orig.numel() and (float(orig[..., :3].max()) > 1.01 or float(orig[..., :3].min()) < -1e-3):
                    hdr_fit = h3_plate.float_resize(orig[:n, ..., :3], nw, nh, "disabled")
                    return self.vae.encode(hdr_fit, *args, **kwargs)
                return self.vae.encode(pixels, *args, **kwargs)
            self.offsets.append(None)
        # float Lanczos, stretch (core's Reference to Video geometry), no 8-bit clip of HDR / log plates
        big = h3_plate.float_resize(orig[:n, ..., :3], cw, ch, "disabled")
        self.sizes.append((cw, ch))
        return self.vae.encode(big, *args, **kwargs)


def set_video_block_sizes(cond, sizes):
    """Give the video blocks (in order) the canvas sizes their latents were encoded at."""
    out = []
    for t, d in cond:
        blocks = list(d.get("minimax_refs") or [])
        vid = [i for i, b in enumerate(blocks) if b.get("kind") in ("video", "video_audio")]
        for i, (w, h) in zip(vid, sizes):
            blocks[i] = dict(blocks[i], latent_w=w // 16, latent_h=h // 16)
        out.append([t, dict(d, minimax_refs=blocks)] if blocks else [t, d])
    return out
