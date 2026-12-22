"""Geometry and ordering for H3 keyframe + reference conditioning.

H3 accepts two different kinds of image conditioning and the stock nodes make
you pick one:

  KEYFRAMES (fl2va)   first_frame and last_frame occupy real frame positions
                      in the output. They say WHERE the shot starts and ends.
  REFERENCES (ref2va) <Picture i>, <Video k>, <Audio j> have no frame
                      position. They say WHO and WHAT SORT - identity, motion,
                      voice.

They are not alternatives; a shot usually wants both. This module holds the
parts of combining them that are arithmetic rather than tensor work, so they
can be tested without a VAE, a CLIP or a GPU.

Two of them are easy to get subtly wrong:

  * FRAME SNAPPING. H3's latent grid is 17k+5. A reference video whose frame
    count is not on that grid does not error - it is silently reinterpreted,
    and the motion it was supposed to convey comes out at the wrong speed.

  * REFERENCE NUMBERING. The text encoder is told "<Picture 1>", "<Video 2>"
    in one order, and the DiT is handed latent blocks in another list. If the
    two orders disagree the prompt refers to the wrong reference: ask for
    Picture 1's face and get Picture 3's. Nothing raises; the render is just
    of the wrong person.
"""

from __future__ import annotations

import math

# H3's canvas granularity and the reference pipeline's short edge. Mirrored
# from comfy_extras.nodes_minimax_h3 rather than imported, so this module can
# be tested with no ComfyUI present; the node asserts they still agree.
# A16 fix: this used to be 16 and doubled as the latent stride, so on a core whose
# CANVAS_MULTIPLE is 32 (0.39) the node's own agreement check refused EVERY run.
# The canvas rounds to 32; the latent is 1/16 of the pixels - two different numbers.
CANVAS_MULTIPLE = 32
LATENT_STRIDE = 16
REF_IMAGE_SHORT_EDGE = 2048
FPS = 24

# A reference video must be long enough to show motion at all.
MIN_REF_VIDEO_FRAMES = 5


class ReferencePrepError(ValueError):
    """Raised where a silent misinterpretation would otherwise happen."""


def snap_to_latent_grid(frames: int) -> int:
    """The largest usable frame count at or below `frames`.

    H3 packs video as 5 frames then 17-frame chunks, so a legal count
    satisfies n % 17 == 5. Rounding DOWN, never up: padding a reference video
    with frames that do not exist invents motion at its tail.
    """
    if frames < MIN_REF_VIDEO_FRAMES:
        raise ReferencePrepError(
            f"A reference video needs at least {MIN_REF_VIDEO_FRAMES} frames "
            f"(~0.2s at {FPS} fps) to carry any motion, but this one has "
            f"{frames}. Feed a longer clip, or use it as a reference IMAGE "
            "instead - a single frame is a perfectly good identity reference.")
    n = frames
    while n % 17 != 5:
        n -= 1
    return n


def reference_scale(width: int, height: int, ref_w: int, ref_h: int,
                    mode: str) -> float:
    """How much to scale a reference image by. Never above 1.0.

    'match' brings the reference to roughly the generation's pixel area, which
    keeps its token cost proportional to the shot.

    'max' uses the reference pipeline's 2048px short edge, which holds far
    more identity detail - and costs it on EVERY sampling step, because
    reference tokens ride through the whole denoise rather than being consumed
    once.

    Upscaling is refused in both modes: it adds tokens without adding
    information, and a reference is a source of detail, not a place to invent
    it.
    """
    if mode not in ("match", "max"):
        raise ReferencePrepError(
            f"Unknown reference size mode {mode!r}. Use 'match' (scale to the "
            "generation's pixel area) or 'max' (2048px short edge, sharper "
            "identity, much slower).")
    if ref_w <= 0 or ref_h <= 0:
        raise ReferencePrepError(
            f"A reference image has a zero dimension ({ref_w}x{ref_h}).")
    if mode == "match":
        return min(1.0, math.sqrt((width * height) / float(ref_w * ref_h)))
    return min(1.0, REF_IMAGE_SHORT_EDGE / float(min(ref_w, ref_h)))


def canvas_size(ref_w: int, ref_h: int, scale: float) -> tuple[int, int]:
    """Scaled size snapped to the canvas grid, never smaller than one cell."""
    w = max(CANVAS_MULTIPLE,
            round(ref_w * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    h = max(CANVAS_MULTIPLE,
            round(ref_h * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    return int(w), int(h)


def soundtrack_key(video_key: str) -> str:
    """The audio slot paired with a reference-video slot.

    The pairing is by trailing NUMBER, not by position: autogrow inputs are a
    dict, a user can fill video 1 and video 3 and leave 2 empty, and matching
    by position would then put video 3's soundtrack on video 1 - a voice on
    the wrong person, with nothing raised.
    """
    return "ref_video_audio_" + video_key.rsplit("_", 1)[-1]


def sample_indices(frame_count: int, per_second: int = 2) -> list[int]:
    """Which frames of a reference video the TEXT encoder sees.

    The DiT gets every frame; the encoder gets a sparse sample, because it is
    reading the clip for gist rather than motion. Two per second matches the
    reference pipeline.
    """
    if frame_count <= 0:
        return []
    stride = max(1, FPS // max(1, per_second))
    return list(range(0, frame_count, stride))


def sample_timestamps(indices: list[int], per_second: int = 2) -> list[float]:
    """Seconds for each sampled frame, so the encoder can order them."""
    return [i / float(per_second) for i in range(len(indices))]


def check_reference_order(items: list[dict], blocks: list[dict]) -> None:
    """Refuse to hand the encoder and the DiT differently-ordered references.

    This is the failure that produces a confident render of the wrong person.
    The encoder numbers references in the order it is given them, so the
    prompt's "<Picture 1>" means whatever came first; the DiT indexes its own
    list. Any drift between the two is silent.

    Audio entries legitimately appear in both lists, and a video with a
    soundtrack contributes an audio item AND a video item to `items` while
    contributing one combined block - so the counts are compared by KIND
    rather than by length.
    """
    item_kinds = [i.get("type") for i in items]
    block_kinds = [b.get("kind") for b in blocks]

    item_images = item_kinds.count("image")
    block_images = block_kinds.count("image")
    if item_images < block_images:
        raise ReferencePrepError(
            f"The text encoder was given {item_images} reference image(s) but "
            f"the model was given {block_images}. The prompt's <Picture n> "
            "would refer to the wrong reference, which renders the wrong "
            "subject without raising anything.")

    item_videos = item_kinds.count("video")
    block_videos = sum(1 for k in block_kinds if k in ("video", "video_audio"))
    if item_videos != block_videos:
        raise ReferencePrepError(
            f"The text encoder was given {item_videos} reference video(s) but "
            f"the model was given {block_videos}. <Video n> would refer to the "
            "wrong clip.")


def describe(n_keyframes: int, n_images: int, n_videos: int, n_audios: int,
             mode: str, length: int, snapped: int) -> str:
    """What was actually built, in the terms the user thinks in."""
    lines: list[str] = []
    if not (n_keyframes or n_images or n_videos or n_audios):
        lines.append(
            "No keyframes and no references: this is a plain text-to-video "
            "conditioning. That works, but the two halves of this node are "
            "both unused - the stock text-to-video node does the same thing.")

    if n_keyframes:
        lines.append(
            f"{n_keyframes} keyframe(s): these occupy real frame positions and "
            "fix where the shot starts and ends.")
    if n_images:
        lines.append(
            f"{n_images} reference image(s) at '{mode}' size. References have "
            "NO frame position - they steer identity and style throughout.")
        if mode == "max":
            lines.append(
                "'max' holds 2048px of identity detail and pays for it on "
                "EVERY sampling step, because reference tokens ride through "
                "the whole denoise. Several times slower than 'match'.")
    if n_videos:
        lines.append(f"{n_videos} reference video(s) for motion and style.")
    if n_audios:
        lines.append(f"{n_audios} reference audio clip(s) for voice.")

    if snapped != length:
        lines.append(
            f"Length snapped {length} -> {snapped} frames to land on H3's "
            "17k+5 latent grid. An unsnapped count is reinterpreted silently "
            "and the motion comes out at the wrong speed.")

    if n_keyframes and n_videos:
        lines.append(
            "Keyframes and reference videos together: the keyframes win at "
            "frames 0 and last, the reference video steers everything between. "
            "If they disagree about the subject, expect a visible handover at "
            "the ends.")
    return "\n".join(lines)


# ── reference_strength (L9.468 H6 / L2) ────────────────────────────────────
# Core (comfy/ldm/minimax/model.py, MiniMaxH3Model._cond_video_rows) mixes every visual condition row as
# r = aug * r + (1 - aug) * noise when aug < 1.0, aug = the conditioning key below (default VISUAL_COND_TIMESTEP =
# 0.999, so core already adds 0.1 % noise). The same aug also sets the "cond" / "ref_img" rows' timestep label
# (max(t_v, aug)) in MiniMaxH3Model._forward. One value covers ALL visual condition latents: keyframes AND
# references (comfy/model_base.py MiniMaxH3._cond_latents concatenates both into cond_video_latents).
VISUAL_COND_AUG_KEY = "minimax_visual_cond_noise_aug"
# C2C provenance: which Suite node wrote VISUAL_COND_AUG_KEY, so a later writer can name it (core ignores the key)
VISUAL_COND_AUG_WRITER_KEY = "c2c_visual_cond_noise_aug_writer"
CORE_VISUAL_COND_AUG = 0.999  # mirrored from comfy.ldm.minimax.model.VISUAL_COND_TIMESTEP; the node re-reads core


def core_visual_cond_aug() -> float:
    """Core's default aug (VISUAL_COND_TIMESTEP) when ComfyUI is importable, else the mirrored 0.999."""
    try:
        from comfy.ldm.minimax.model import VISUAL_COND_TIMESTEP
        return float(VISUAL_COND_TIMESTEP)
    except Exception:  # noqa: BLE001 - stand-alone tests without ComfyUI
        return CORE_VISUAL_COND_AUG


def reference_strength_to_aug(strength, core_aug: float | None = None) -> float | None:
    """reference_strength in (0, 1] -> the aug value for VISUAL_COND_AUG_KEY.

    1.0 (the default) returns None: the key stays UNSET, so the conditioning is byte-identical to before and core
    uses its own default. s < 1 returns core_aug * s, i.e. aug in (0, core_aug)."""
    try:
        s = float(strength)
    except (TypeError, ValueError):
        raise ReferencePrepError(f"reference_strength must be a number in (0, 1], got {strength!r}.") from None
    if not math.isfinite(s) or s <= 0.0 or s > 1.0:
        raise ReferencePrepError(
            f"reference_strength must be in (0, 1] (1 = unchanged, lower = weaker reference), got {strength!r}. "
            "0 would replace every reference and keyframe latent with pure noise.")
    if s == 1.0:
        return None
    return (CORE_VISUAL_COND_AUG if core_aug is None else float(core_aug)) * s


def visual_aug_conflicts(cond, value: float, writer: str) -> list[str]:
    """Warnings when an entry of `cond` already carries VISUAL_COND_AUG_KEY with a different value than the one
    `writer` is about to set. The previous writer is named from VISUAL_COND_AUG_WRITER_KEY when recorded."""
    out: list[str] = []
    for entry in cond or []:
        d = entry[1] if isinstance(entry, (list, tuple)) and len(entry) > 1 and isinstance(entry[1], dict) else None
        if not d or d.get(VISUAL_COND_AUG_KEY) is None:
            continue
        old = float(d[VISUAL_COND_AUG_KEY])
        if abs(old - float(value)) <= 1e-12:
            continue
        prev = d.get(VISUAL_COND_AUG_WRITER_KEY) or "an upstream node (writer not recorded)"
        out.append(f"WARNING visual cond noise aug: {prev} set {VISUAL_COND_AUG_KEY}={old:.6g}, {writer} overrides "
                   f"it with {float(value):.6g} - the second value wins for this pass; align them if unintended.")
    return list(dict.fromkeys(out))


def reference_strength_note(strength: float, aug: float, n_keyframes: int) -> str:
    """Report text for a reference_strength below 1."""
    note = (f"reference_strength {float(strength):g} -> {VISUAL_COND_AUG_KEY} = {aug:.6g} (core default "
            f"{core_visual_cond_aug():g}). Experimental, not GPU-verified. It mixes noise into EVERY visual "
            "condition latent (references and keyframes alike) and also lowers the timestep label of those rows "
            "(max(t, aug)).")
    if n_keyframes:
        note += (f" GLOBAL: your {n_keyframes} keyframe(s) (first/last frame anchor) are weakened by the same "
                 "amount; per-reference strength is not possible through this key.")
    return note
