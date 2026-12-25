# PORTED FROM: ComfyUI-KJNodes :: nodes/minimax_nodes.py @ a3e7a0e (MiniMaxH3PromptWeight, mode
#   "text with empty image", lines ~350-470) by kijai (Jukka Seppanen), GPL-3.0. Ported into this GPL-3.0 pack (L9.470).
"""EXPERIMENTAL: H3 Image "text with empty image" conditioning (L9.470).

A black picture's vision tokens are put in front of the text tokens for the start..end part of sampling; outside that
range the plain text conditioning is used. Upstream reports it softens the hard text-to-image rendering. No quality
claim is made here: no A/B evidence exists in this pack yet.

The text encoder is causal, so the picture block encodes the same in front of any prompt and is encoded once.
"""

from __future__ import annotations

import torch

PICTURE_LABEL = "Picture %d: "   # upstream's label (the core default is "<Picture %d>: ")
EMPTY_SIZE = 512


def encode_empty_picture(clip):
    """(picture_cond [1, N, C], picture_dict) for a black 512x512 picture with an empty prompt (core tokenizer API)."""
    tokens = clip.tokenize("", images=[torch.zeros(1, EMPTY_SIZE, EMPTY_SIZE, 3)], picture_label=PICTURE_LABEL)
    return clip.encode_from_tokens_scheduled(tokens)[0]


def apply(cond, picture, picture_dict, start_percent: float, end_percent: float):
    """Return the scheduled conditioning list. end <= start returns cond unchanged (upstream behaviour)."""
    start_percent, end_percent = float(start_percent), float(end_percent)
    if end_percent <= start_percent:
        return cond
    out = []
    ptags = picture_dict.get("minimax_token_tags")
    for c, d in cond:
        nd = {**d, "start_percent": start_percent, "end_percent": end_percent}
        tags = d.get("minimax_token_tags")
        if ptags is not None and tags is not None:
            nd["minimax_token_tags"] = torch.cat([ptags, tags])
        pic = picture.to(c.device, c.dtype)
        if pic.shape[0] == 1 and c.shape[0] > 1:
            pic = pic.expand(c.shape[0], -1, -1)
        out.append([torch.cat([pic, c], dim=1), nd])
        if start_percent > 0.0:
            out.append([c, {**d, "start_percent": 0.0, "end_percent": start_percent}])
        if end_percent < 1.0:
            out.append([c, {**d, "start_percent": end_percent, "end_percent": 1.0}])
    return out


def with_empty_image(clip, cond, start_percent: float, end_percent: float):
    if float(end_percent) <= float(start_percent):
        return cond
    picture, picture_dict = encode_empty_picture(clip)
    return apply(cond, picture, picture_dict, start_percent, end_percent)
