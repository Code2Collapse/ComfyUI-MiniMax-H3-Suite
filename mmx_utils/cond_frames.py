"""Use one H3 conditioning on chosen output frames only.

Core weighs every conditioning by an optional 'mask' and divides by the summed weight. H3's audio + video latent is
packed into one flat row before sampling, which core's own Set Mask node cannot address, so the flat mask is built
here in the same order core packs it: video [24, T, H/16, W/16], then audio.
"""
from __future__ import annotations

import re

import torch


def latent_rows(frame_count: int) -> list[tuple[int, int]]:
    """First and last output frame of every latent row (1, 4, 4, 4, 4 frames, repeating every 17)."""
    rows, at = [], 0
    while at < frame_count:
        n = 1 if at % 17 == 0 else 4
        rows.append((at, min(at + n, frame_count) - 1))
        at += n
    return rows


def parse_frames(text: str, frame_count: int, name: str = "use_on_frames") -> tuple[bool, set[int]]:
    """'5-42, 52' -> (False, frames); 'not 5-42, 52' -> (True, the same frames)."""
    raw = text.strip().lower()
    inverted = raw.startswith("not ")
    frames: set[int] = set()
    for part in filter(None, (p.strip() for p in (raw[4:] if inverted else raw).split(","))):
        m = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", part)
        if not m:
            raise ValueError(f"{name}: '{part}' is not a frame or a range. Write for example 5-42, 52-85.")
        a, b = int(m[1]), int(m[2] or m[1])
        if b < a or b >= frame_count:
            raise ValueError(f"{name}: '{part}' is outside this clip's frames 0-{frame_count - 1}.")
        frames.update(range(a, b + 1))
    if not frames:
        raise ValueError(f"{name}: no frames given. Write for example 5-42, 52-85, or leave it empty.")
    return inverted, frames


def packed_mask(text: str, frame_count: int, video_shape, audio_shape) -> tuple[torch.Tensor, list[int]]:
    """Flat [1, L] weight for core, and the latent rows it covers. 'x' and 'not x' always add up to 1."""
    inverted, frames = parse_frames(text, frame_count)
    spans = latent_rows(frame_count)
    c, t, h, w = (int(v) for v in video_shape[1:])
    if len(spans) != t:
        raise ValueError(f"use_on_frames: {frame_count} frames give {len(spans)} latent rows, the latent has {t}.")
    on = torch.tensor([any(f in frames for f in range(a, b + 1)) != inverted for a, b in spans])
    video = on.float().view(1, t, 1, 1).expand(c, t, h, w).reshape(-1)
    audio = torch.full((int(torch.tensor(audio_shape[1:]).prod()),), 0.5)  # both halves of a pair share the audio
    return torch.cat([video, audio]).unsqueeze(0), on.nonzero().flatten().tolist()
