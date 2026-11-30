"""H3 Frame-Count Schedule (owner 2026-11-30, Varanasi R&D doc B1 / B2 / B3).

Steps and shift_video from the clip's frame count, so 100 shots do not each need a hand-set sampler:
  turbo   steps 8 (never more than 10 - Turbo overcooks contrast / red past that); shift 14 -> 16 over 22 -> 124 frames
  base    steps = clamp(18 + frames // 17, 20, 28);                                shift 12 -> 15 over 22 -> 124 frames
  refine  steps 6 (Stage-2 latent-upscale refine, denoise 0.35-0.45);              shift 12 -> 14 over 22 -> 124 frames
Longer clips carry more space-time tokens and stay cleaner with a little more shift (doc B2). Optional width / height
give the megapixel budget check of doc B3 (1.0-1.2 MP native, <= 1.8 MP safe ceiling, ~2.0+ MP breaks down).

HONEST STATUS: these are the R&D doc's recommended starting values, NOT measured on this pipeline. The node only
outputs numbers (wire steps -> your scheduler, shift_video -> your shift node); it never changes the model.
"""
from __future__ import annotations

from comfy_api.latest import io

RANGES = {"turbo": (14.0, 16.0), "base": (12.0, 15.0), "refine": (12.0, 14.0)}
F_LO, F_HI = 22, 124
MP_NATIVE, MP_SAFE, MP_BREAK = 1.2, 1.8, 2.0


H3_FRAME_WALL = 124


def schedule(frames: int, mode: str) -> tuple[int, float]:
    if mode not in RANGES:
        raise ValueError(f"mode must be one of {sorted(RANGES)}, not {mode!r}.")
    f = max(1, int(frames))
    if mode == "turbo":
        steps = 8
    elif mode == "refine":
        steps = 6
    else:
        steps = min(28, max(20, 18 + f // 17))
    lo, hi = RANGES[mode]
    tpos = min(1.0, max(0.0, (f - F_LO) / (F_HI - F_LO)))
    return steps, round(lo + tpos * (hi - lo), 2)


def megapixel_note(width: int, height: int, frames: int = 0) -> str:
    """Doc B3 / B8 budget check (agy review: also < 1.0 MP, non-multiple-of-16 sizes, half-given sizes, long clips)."""
    if width <= 0 and height <= 0:
        return ""
    if width <= 0 or height <= 0:
        return "give both width and height for the megapixel check (only one was set)."
    mp = width * height / 1e6
    notes = []
    if mp > MP_BREAK:
        notes.append(f"{mp:.2f} MP: above ~2.0 MP H3 attention breaks down (duplicate limbs, mud) - crop, or upscale "
                     "in Stage 2.")
    elif mp > MP_SAFE:
        notes.append(f"{mp:.2f} MP: above the 1.8 MP safe ceiling - only for short (<= 56 frame) chunks on large GPUs."
                     + (f" This clip has {frames} frames: too long for this size." if frames > 56 else ""))
    elif mp > MP_NATIVE:
        notes.append(f"{mp:.2f} MP: high-detail range (1.2-1.8 MP), fine for a subject crop.")
    elif mp >= 1.0:
        notes.append(f"{mp:.2f} MP: native range.")
    else:
        notes.append(f"{mp:.2f} MP: below the 1.0 MP native range - check nothing squashes the plate (doc B8).")
    if width % 16 or height % 16:
        notes.append(f"{width}x{height}: not a multiple of 16 - use multiples of 16 / 32.")
    return " ".join(notes)


class MiniMaxH3_FrameCountSchedule(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_FrameCountSchedule",
            display_name="H3 Frame-Count Schedule",
            category="MiniMax H3/Sampling",
            description=("Steps and shift_video from the clip length (turbo / base / refine), plus a megapixel budget "
                         "check. Starting values from the Varanasi R&D doc - not measured; outputs numbers only."),
            inputs=[
                io.Int.Input("frames", default=73, min=1, max=4096,
                             tooltip="Frames in the clip (wire a frame count, or type it)."),
                io.Combo.Input("mode", options=["base", "turbo", "refine"], default="base",
                               tooltip="base: Turbo LoRA off (finals); turbo: 8-step LoRA (drafts); refine: Stage-2 "
                                       "latent-upscale pass."),
                io.Int.Input("width", default=0, min=0, max=16384, optional=True,
                             tooltip="Generation width in pixels, for the megapixel check (0 = skip)."),
                io.Int.Input("height", default=0, min=0, max=16384, optional=True,
                             tooltip="Generation height in pixels, for the megapixel check (0 = skip)."),
            ],
            outputs=[
                io.Int.Output("steps", tooltip="Sampler steps for this clip length and mode."),
                io.Float.Output("shift_video", tooltip="Video shift for this clip length and mode."),
                io.String.Output("report", tooltip="The values, how they were chosen, and the megapixel note."),
            ],
        )

    @classmethod
    def execute(cls, frames, mode, width=0, height=0) -> io.NodeOutput:
        steps, shift = schedule(frames, mode)
        f = max(1, int(frames))
        lines = [f"{mode}: {f} frames -> steps {steps}, shift_video {shift}",
                 "starting values from the Varanasi R&D doc (B1/B2), not measured on this pipeline"]
        if f > H3_FRAME_WALL:
            lines.append(f"{f} frames is past the ~{H3_FRAME_WALL}-frame H3 wall: split the shot or extend it "
                         "(motion-context / extender nodes).")
        note = megapixel_note(int(width or 0), int(height or 0), f)
        if note:
            lines.append(note)
        return io.NodeOutput(steps, float(shift), "\n".join(lines))
