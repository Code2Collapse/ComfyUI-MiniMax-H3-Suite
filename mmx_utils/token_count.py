# Code2Collapse, 2027-01-01. GPL-3.0 as part of ComfyUI-MiniMaxSuite.
"""How many tokens one H3 pass carries, and how much longer that makes a step. For reports only.

Counts follow core's PackedLayout (comfy/ldm/minimax/model.py): 2x2 latent patches per video / picture frame, two rows
per audio latent frame. The time estimate is a fit (time ~ N + N^2 / 31200) to three H3 renders on an RTX PRO 6000 with
dense attention (86k, 110k and 176k tokens), within 4 %. Another card or attention kernel gives another curve."""

from __future__ import annotations

import math

LINEAR_TOKENS = 31200.0          # the N^2 part of a step equals the N part at this many tokens


def step_cost(tokens: int) -> float:
    n = max(0.0, float(tokens))
    return n + n * n / LINEAR_TOKENS


def time_ratio(tokens: int, reference_tokens: int) -> float:
    """Step time with `tokens` divided by step time with `reference_tokens` (estimate)."""
    base = step_cost(reference_tokens)
    return step_cost(tokens) / base if base > 0 else float("nan")


def _frame_rows(h: int, w: int) -> int:
    return math.ceil(int(h) / 2) * math.ceil(int(w) / 2)       # core pads odd latents up to the 2x2 patch


def reference_tokens(positive) -> dict[str, int]:
    """{"picture": n, "video": n, "audio": n, "guide": n, "text": n} of the first positive entry."""
    out = {"picture": 0, "video": 0, "audio": 0, "guide": 0, "text": 0}
    item = next(iter(positive or []), None)
    if not isinstance(item, (list, tuple)) or not item:
        return out
    if getattr(item[0], "ndim", 0) >= 2:
        out["text"] = int(item[0].shape[1])
    meta = item[1] if len(item) > 1 and isinstance(item[1], dict) else {}
    for r in meta.get("minimax_refs") or []:
        kind = str(r.get("kind", ""))
        out["audio"] += 2 * int(r.get("ref_audio_t") or 0)
        if kind == "image":
            out["picture"] += _frame_rows(r["latent_h"], r["latent_w"])
        elif kind in ("video", "video_audio"):
            out["video"] += int(r["latent_t"]) * _frame_rows(r["latent_h"], r["latent_w"])
    for kf in meta.get("minimax_keyframes") or []:
        lat, aud = kf.get("latent"), kf.get("audio_latent")
        if lat is not None:
            out["guide"] += int(lat.shape[2]) * _frame_rows(lat.shape[-2], lat.shape[-1])
        if aud is not None:
            out["audio"] += 2 * int(aud.shape[-1])
    return out


def target_tokens(latent_t: int, latent_h: int, latent_w: int, audio_t: int | None = None) -> int:
    """Rows of the generated video and its sound. audio_t None: 40 sound frames per second of the video's length."""
    if audio_t is None:
        pixel_frames = sum((1, 4, 4, 4, 4)[k % 5] for k in range(int(latent_t)))
        audio_t = round(pixel_frames * 5.0 / 3.0)
    return int(latent_t) * _frame_rows(latent_h, latent_w) + 2 * int(audio_t)


def latent_grid_of_mask(mask) -> tuple[int, int, int] | None:
    """(t, h, w) of a mask that is on the H3 latent grid, else None (a pixel mask, one frame, or no mask)."""
    if mask is None or getattr(mask, "ndim", 0) != 3:
        return None
    t, h, w = (int(x) for x in mask.shape)
    if t < 2 or t % 5 != 2 or h % 2 or w % 2 or max(h, w) > 256:
        return None
    return t, h, w


def describe_tokens(positive, target: int | None) -> str:
    """One report line: the token count and what the references cost per step."""
    ref = reference_tokens(positive)
    refs = ref["picture"] + ref["video"] + ref["audio"] + ref["guide"]
    names = [(ref["picture"], "pictures"), (ref["video"], "videos"), (ref["audio"], "audio"), (ref["guide"], "guide frames")]
    detail = ", ".join(f"{n} {v:,}" for v, n in names if v)
    refs_text = f"references {refs:,}" + (f" ({detail})" if detail else "")
    if target is None:
        return (f"Tokens: {refs_text}, text {ref['text']:,}. The output's own tokens are not known here (the "
                "replacement_mask is not on the latent grid), so no time estimate.")
    total = target + refs + ref["text"]
    line = f"Tokens per pass: about {total:,} = output {target:,}, {refs_text}, text {ref['text']:,}."
    if refs:
        line += (f" The references make a step about {time_ratio(total, total - refs):.1f}x as long as without them "
                 "(estimate, dense attention).")
    return line
