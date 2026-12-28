"""Frame-handle padding / trimming with optional audio resync (N7 core logic)."""

from __future__ import annotations

from typing import Callable, Optional

import torch

from .h3_constants import FPS
from .h3_grid import calculate_h3_frames, calculate_next_h3_frames, is_h3_compatible
from .wan_ltx_grid import (
    calculate_ltx2_frames,
    calculate_next_ltx2_frames,
    calculate_next_wan_frames,
    calculate_wan_frames,
    is_ltx2_compatible,
    is_wan_compatible,
)

# L9.672: H3 encodes the first frame alone and every later group of 4 together. With one handle frame in front, no plate
# frame shares a latent frame with a frozen handle; the rest of the handles go behind the last frame.
SPLIT_SIDE = "split (1 head, rest tail)"
HANDLE_SIDES = ("head", "tail", SPLIT_SIDE)

PADDING_MODES = (
    "disabled",
    "H3 (17n+5)",
    "WAN (4n+1)",
    "LTX2 (8n+1)",
)


def _mode_funcs(padding_mode: str) -> tuple[
    Callable[[int], int],
    Callable[[int], int],
    Callable[[int], bool],
    str,
]:
    if padding_mode == "H3 (17n+5)":
        return calculate_h3_frames, calculate_next_h3_frames, is_h3_compatible, "H3"
    if padding_mode == "WAN (4n+1)":
        return calculate_wan_frames, calculate_next_wan_frames, is_wan_compatible, "WAN"
    if padding_mode == "LTX2 (8n+1)":
        return calculate_ltx2_frames, calculate_next_ltx2_frames, is_ltx2_compatible, "LTX2"
    return (
        lambda n: n,
        lambda n: n,
        lambda _n: True,
        "none",
    )


def plan_frame_handles(
    current_frames: int,
    *,
    handle_frames: int = 0,
    padding_mode: str = "disabled",
    handle_side: str = "head",
    auto_pad_when_zero: bool = True,
) -> tuple[int, int, int, str]:
    """Return (target_frames, head_pad, tail_pad, policy_note).

    *handle_frames* is the editorial request (repeat first/last frame).
    When *padding_mode* is active and *handle_frames* is 0, auto-pad to the next
  compatible count (AV-Handles pattern).

    *handle_side* SPLIT_SIDE plans like "tail" (same target, trims at the tail) and moves one added frame to the head.
    """
    if handle_side == SPLIT_SIDE:
        target, head, tail, note = plan_frame_handles(
            current_frames, handle_frames=handle_frames, padding_mode=padding_mode, handle_side="tail",
            auto_pad_when_zero=auto_pad_when_zero)
        if tail > 0:
            return target, 1, tail - 1, f"{note}, 1 of them at head"
        return target, head, tail, note
    cur = max(0, int(current_frames))
    req = int(handle_frames)
    calc_up, calc_next, is_compat, label = _mode_funcs(padding_mode)

    if padding_mode == "disabled":
        if req >= 0:
            target = cur + req
            if handle_side == "tail":
                return target, 0, req, f"added {req} frame(s) at tail (padding disabled)"
            return target, req, 0, f"added {req} frame(s) at head (padding disabled)"
        # trim
        target = max(0, cur + req)
        trim = cur - target
        if handle_side == "tail":
            return target, 0, -trim, f"trimmed {trim} frame(s) from tail"
        return target, -trim, 0, f"trimmed {trim} frame(s) from head"

    if req == 0 and auto_pad_when_zero:
        target = calc_next(cur) if cur > 0 else calc_up(5)
        if target < cur:
            target = calc_up(cur)
        delta = target - cur
    else:
        if req < 0:
            # Negative handle_frames requests trimming: round DOWN to nearest legal 17n+5 <= max(5, cur + req).
            raw_t = max(5, cur + req)
            if padding_mode == "H3 (17n+5)":
                target = max(5, ((raw_t - 5) // 17) * 17 + 5)
            else:
                target = max(5, ((raw_t - 5) // 4) * 4 + 5)
        else:
            target = calc_up(max(5, cur + req))
        delta = target - cur

    if delta > 0:
        if handle_side == "tail":
            return target, 0, delta, f"padded {delta} frame(s) at tail to reach {target} ({label})"
        return target, delta, 0, f"padded {delta} frame(s) at head to reach {target} ({label})"
    if delta < 0:
        trim = -delta
        if handle_side == "tail":
            return target, 0, -trim, f"trimmed {trim} frame(s) from tail to reach {target} ({label})"
        return target, -trim, 0, f"trimmed {trim} frame(s) from head to reach {target} ({label})"
    note = f"already {label}-compatible at {cur}"
    if not is_compat(cur) and cur > 0:
        note = f"held at {cur} (not {label}-compatible; increase handles)"
    return cur, 0, 0, note


#: positions inside H3's 17-frame cycle where a new latent frame starts (groups of 1, 4, 4, 4, 4)
_H3_GROUP_STARTS = frozenset((0, 1, 5, 9, 13))


def plan_repeated_handles(current_frames: int, repeat: int, *, handle_frames: int = 0, padding_mode: str = "disabled",
                          handle_side: str = "head") -> tuple[int, int, int, str]:
    """plan_frame_handles for a clip whose every frame is then shown *repeat* times (half speed = 2).

    Returns (frames after repeating, head_pad, tail_pad, note); the pads count frames BEFORE repeating. L9.672: H3 packs
    4 frames into one latent frame, so a mouth that opens or closes within one frame lands a frame early or late; at
    half speed a latent frame holds only 2 plate frames."""
    r, cur, req = int(repeat), max(0, int(current_frames)), int(handle_frames)
    if r <= 1:
        return plan_frame_handles(cur, handle_frames=req, padding_mode=padding_mode, handle_side=handle_side)
    if padding_mode == "disabled":
        target, head, tail, note = plan_frame_handles(cur, handle_frames=req, handle_side=handle_side)
        return target * r, head, tail, f"{note}; every frame x{r} = {target * r} frames"
    if req < 0:
        raise ValueError("H3 Frame Handles: repeat_frames works with added handles, not with trimming. Set handle_frames "
                         "to 0 or more, or padding_mode to disabled.")
    _up, _next, ok, label = _mode_funcs(padding_mode)
    pad = next((p for p in range(req, req + 200) if (cur + p) * r >= 5 and ok((cur + p) * r)), None)
    if pad is None:
        raise ValueError(f"H3 Frame Handles: no {label} frame count is a multiple of {r}, so repeat_frames {r} cannot be "
                         "used with this padding_mode. Set repeat_frames to 1 or use the H3 grid.")
    total = (cur + pad) * r
    note = f"padded {pad} frame(s), every frame x{r} = {total} frames ({label})"
    if handle_side == "tail":
        return total, 0, pad, note
    if handle_side == SPLIT_SIDE and pad > 0:
        head = 1
        if label == "H3":
            head = next((h for h in range(1, pad + 1) if h * r % 17 in _H3_GROUP_STARTS), 1)
            if head * r % 17 not in _H3_GROUP_STARTS:
                note += "; the head frame is shown once, not repeated, so no plate frame shares an H3 latent frame with it"
        return total, head, pad - head, f"{note}, {head} of the added frames at head"
    return total, pad, 0, note


def repeat_shift(head_pad: int, repeat: int, *, padding_mode: str, handle_side: str) -> int:
    """Copies of the first handle to leave out at the head (they go behind the last frame, the length stays). H3 encodes
    frame 0 alone, so ONE head frame puts the first plate frame at a latent start; its repeats would push it off again.
    0 when the repeated head already ends on such a start."""
    if int(repeat) > 1 and handle_side == SPLIT_SIDE and padding_mode == "H3 (17n+5)" and int(head_pad) == 1:
        return 0 if int(repeat) % 17 in _H3_GROUP_STARTS else int(repeat) - 1
    return 0


def pad_and_repeat(images: torch.Tensor, *, head_pad: int = 0, tail_pad: int = 0, pad_style: str = "repeat",
                   repeat: int = 1, shift: int = 0) -> torch.Tensor:
    """apply_frame_padding, then every frame *repeat* times in a row - with one copy of the clip, not two.
    *shift*: that many frames fewer at the head and more at the tail (repeat_shift)."""
    if int(repeat) <= 1 or images.shape[0] == 0:
        return apply_frame_padding(images, head_pad=head_pad, tail_pad=tail_pad, pad_style=pad_style)
    idx = apply_frame_padding(torch.arange(images.shape[0]).view(-1, 1), head_pad=head_pad, tail_pad=tail_pad,
                              pad_style=pad_style).view(-1).repeat_interleave(int(repeat))
    if shift > 0:
        idx = torch.cat([idx[shift:], idx[-1:].expand(shift)])
    return images.index_select(0, idx.to(images.device))


def stretch_audio(audio: Optional[dict], repeat: int, *, back: bool = False) -> Optional[dict]:
    """The sound played *repeat* times slower (deeper), or *back* to normal speed."""
    if audio is None or int(repeat) <= 1:
        return audio
    wf, r = audio["waveform"], int(repeat)
    x = wf.reshape(1, -1, wf.shape[-1]).float()
    if back:
        n = x.shape[-1] // r
        x = torch.nn.functional.avg_pool1d(x[..., :n * r], r) if n else x[..., :0]
    else:
        x = torch.nn.functional.interpolate(x, scale_factor=float(r), mode="linear", align_corners=False)
    return {**audio, "waveform": x.reshape(*wf.shape[:-1], x.shape[-1]).to(wf.dtype)}


def apply_frame_padding(
    images: torch.Tensor,
    *,
    head_pad: int = 0,
    tail_pad: int = 0,
    pad_style: str = "repeat",
) -> torch.Tensor:
    """Pad (repeat or reflect/ping-pong) or trim frames/masks along dim 0.

    ``pad_style='reflect'`` mirrors real motion (f_k..f_1 before f_0) so causal 3D VAEs like MiniMax H3
    enter frame 0 already in live motion instead of a static cold-start freeze that suppresses lip opening
    on the first 4-5 frames.
    """
    if images.shape[0] == 0:
        return images
    if head_pad > 0 and tail_pad > 0 and pad_style != "reflect":   # one allocation: a 4K clip is ~27 GB per copy
        return torch.cat([images[:1].expand(head_pad, *images.shape[1:]), images,
                          images[-1:].expand(tail_pad, *images.shape[1:])], dim=0)
    out = images
    n0 = int(out.shape[0])
    if head_pad > 0:
        if pad_style == "reflect" and n0 > 1:
            idx = [min(n0 - 1, abs(k)) for k in range(head_pad, 0, -1)]
            head = out[torch.tensor(idx, device=out.device, dtype=torch.long)]
        else:
            head = out[0:1].repeat(head_pad, *([1] * (out.ndim - 1)))
        out = torch.cat([head, out], dim=0)
    elif head_pad < 0:
        out = out[-head_pad:]
    n1 = int(out.shape[0])
    if tail_pad > 0:
        if pad_style == "reflect" and n1 > 1:
            idx = [max(0, n1 - 1 - min(n1 - 1, k)) for k in range(1, tail_pad + 1)]
            tail = out[torch.tensor(idx, device=out.device, dtype=torch.long)]
        else:
            tail = out[-1:].repeat(tail_pad, *([1] * (out.ndim - 1)))
        out = torch.cat([out, tail], dim=0)
    elif tail_pad < 0:
        out = out[: tail_pad]
    return out


def _audio_waveform_2d(audio: dict) -> tuple[torch.Tensor, int, bool, int]:
    wf = audio["waveform"]
    sr = int(audio["sample_rate"])
    was_3d = wf.ndim == 3
    batch = int(wf.shape[0]) if was_3d else 1
    if wf.ndim == 3:
        wf2 = wf[0]
    elif wf.ndim == 1:
        wf2 = wf.unsqueeze(0)
    else:
        wf2 = wf
    return wf2, sr, was_3d, batch


def sync_audio_to_frame_change(
    audio: Optional[dict],
    *,
    head_pad: int,
    tail_pad: int,
    fps: float = FPS,
) -> Optional[dict]:
    """Pad/trim audio to match frame padding (silence at head/tail)."""
    if audio is None:
        return None
    if audio["waveform"].ndim == 3 and int(audio["waveform"].shape[0]) > 1:      # L9.447: all items became item 0
        rows = [sync_audio_to_frame_change({**audio, "waveform": audio["waveform"][i:i + 1]}, head_pad=head_pad,
                                           tail_pad=tail_pad, fps=fps) for i in range(int(audio["waveform"].shape[0]))]
        return {"waveform": torch.cat([r["waveform"] for r in rows], dim=0), "sample_rate": rows[0]["sample_rate"]}
    wf2, sr, was_3d, batch = _audio_waveform_2d(audio)
    fps = float(fps) if fps > 0 else float(FPS)

    def _samples(frames: int) -> int:
        return max(0, round(frames / fps * sr))

    head_s = _samples(max(0, head_pad))
    tail_s = _samples(max(0, tail_pad))
    trim_head_s = _samples(max(0, -head_pad))
    trim_tail_s = _samples(max(0, -tail_pad))

    parts = []
    if head_s > 0:
        parts.append(torch.zeros(wf2.shape[0], head_s, dtype=wf2.dtype, device=wf2.device))
    mid = wf2
    if trim_head_s > 0:
        mid = mid[:, trim_head_s:]
    if trim_tail_s > 0:
        mid = mid[:, : max(0, mid.shape[1] - trim_tail_s)]
    parts.append(mid)
    if tail_s > 0:
        parts.append(torch.zeros(wf2.shape[0], tail_s, dtype=wf2.dtype, device=wf2.device))
    out_wf = torch.cat(parts, dim=1) if len(parts) > 1 else mid

    if was_3d:
        out_wf = out_wf.unsqueeze(0).repeat(batch, 1, 1)
    elif audio["waveform"].ndim == 1:
        out_wf = out_wf.squeeze(0)
    return {"waveform": out_wf, "sample_rate": sr}


def format_handle_report(
    *,
    original_frames: int,
    final_frames: int,
    head_pad: int,
    tail_pad: int,
    padding_mode: str,
    fps: float,
    policy_note: str,
) -> str:
    fps = float(fps) if fps > 0 else float(FPS)
    lines = [
        policy_note,
        f"frames: {original_frames} -> {final_frames}",
    ]
    if head_pad:
        sec = abs(head_pad) / fps
        verb = "padded" if head_pad > 0 else "trimmed"
        lines.append(f"{verb} {abs(head_pad)} frame(s) ({sec:.3f} s) at head")
    if tail_pad:
        sec = abs(tail_pad) / fps
        verb = "padded" if tail_pad > 0 else "trimmed"
        lines.append(f"{verb} {abs(tail_pad)} frame(s) ({sec:.3f} s) at tail")
    if padding_mode != "disabled":
        lines.append(f"padding_mode={padding_mode}")
    return "\n".join(lines)


# ── L8.56: trim the handles back after the model (frame-exact, sound included) ─────────────────────────────────────

HANDLES_CONTRACT = "h3.frame_handles v1"


def handles_record(*, original_frames: int, final_frames: int, head_pad: int, tail_pad: int, fps: float,
                   padding_mode: str, repeat_frames: int = 1, repeat_shift: int = 0) -> dict:
    """What a Frame Handles pass did, for the trim-back pass (its ``undo_handles`` input)."""
    rec = {"contract": HANDLES_CONTRACT, "original_frames": int(original_frames), "final_frames": int(final_frames),
           "head_pad": int(head_pad), "tail_pad": int(tail_pad), "fps": float(fps), "padding_mode": str(padding_mode)}
    if int(repeat_frames) > 1:
        rec["repeat_frames"] = int(repeat_frames)
        if int(repeat_shift) > 0:
            rec["repeat_shift"] = int(repeat_shift)
    return rec


def parse_handles_record(text: str) -> dict:
    import json
    try:
        rec = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise ValueError("H3 Frame Handles: undo_handles is not the 'handles' output of another H3 Frame Handles "
                         f"node ({exc}).") from exc
    if not isinstance(rec, dict) or rec.get("contract") != HANDLES_CONTRACT:
        raise ValueError("H3 Frame Handles: undo_handles must come from the 'handles' output of the H3 Frame Handles "
                         "node that padded these frames.")
    return rec


def unrepeat(images: torch.Tensor, repeat: int, shift: int = 0) -> torch.Tensor:
    """The first copy of every frame that pad_and_repeat repeated."""
    if shift <= 0:
        return images[::repeat]
    idx = (torch.arange(0, images.shape[0], repeat) - shift).clamp(min=0)
    return images.index_select(0, idx.to(images.device))


def undo_frame_handles(images: torch.Tensor, audio: Optional[dict], rec: dict) -> tuple[torch.Tensor, Optional[dict], str]:
    """Remove exactly the frames (and the sound) a Frame Handles pass ADDED, so the delivered clip starts on the
    plate's first frame. Frames it trimmed are gone and are not invented back (said in the report). A clip whose frames
    were repeated (repeat_frames) goes back to normal speed first: the first of each group of repeats is kept."""
    r = max(1, int(rec.get("repeat_frames") or 1))
    if r > 1:
        n = int(images.shape[0])
        if n != int(rec["final_frames"]):
            raise ValueError(f"H3 Frame Handles: {n} frames came back but the first Frame Handles made "
                             f"{rec['final_frames']} (every frame x{r}). The clip must come back at the same length, or "
                             "the repeats cannot be removed exactly.")
        shift = max(0, int(rec.get("repeat_shift") or 0))
        if shift:                                          # the sound moved with the frames: move it back first
            audio = sync_audio_to_frame_change(audio, head_pad=shift, tail_pad=-shift, fps=float(rec.get("fps") or FPS))
        plain = {k: v for k, v in rec.items() if k not in ("repeat_frames", "repeat_shift")}
        plain["final_frames"] = n // r
        out_images, out_audio, note = undo_frame_handles(unrepeat(images, r, shift), stretch_audio(audio, r, back=True), plain)
        return out_images, out_audio, f"undo: every frame was shown x{r}, 1 of {r} kept: {n} -> {n // r} frames\n{note}"
    head = max(0, int(rec["head_pad"]))
    tail = max(0, int(rec["tail_pad"]))
    keep = int(rec["original_frames"]) if head or tail else int(images.shape[0])
    if int(rec["head_pad"]) < 0 or int(rec["tail_pad"]) < 0:
        keep = int(rec["final_frames"])
    n = int(images.shape[0])
    if head + keep > n:
        raise ValueError(f"H3 Frame Handles: {n} frames came back but the padding pass made {rec['final_frames']} "
                         f"({head} added at the head, {tail} at the tail) - the frames were shortened in between, "
                         "so the head pad cannot be removed exactly.")
    out_images = images[head:head + keep]
    notes = [f"undo: removed {head} head / {n - head - keep} tail frame(s): {n} -> {keep} frames"]
    if n != int(rec["final_frames"]):
        notes.append(f"note: the padding pass made {rec['final_frames']} frames, {n} came back")
    if int(rec["head_pad"]) < 0 or int(rec["tail_pad"]) < 0:
        notes.append("frames the padding pass trimmed are not restored")
    out_audio = None
    if audio is not None:
        wf2, sr, was_3d, batch = _audio_waveform_2d(audio)
        fps = float(rec.get("fps") or FPS)
        start = max(0, round(head / fps * sr))
        length = max(0, round(keep / fps * sr))
        mid = wf2[:, start:start + length]
        if mid.shape[1] < length:
            mid = torch.cat([mid, torch.zeros(mid.shape[0], length - mid.shape[1], dtype=mid.dtype,
                                              device=mid.device)], dim=1)
        if was_3d:
            mid = mid.unsqueeze(0).repeat(batch, 1, 1)
        elif audio["waveform"].ndim == 1:
            mid = mid.squeeze(0)
        out_audio = {"waveform": mid, "sample_rate": sr}
        notes.append(f"sound: {start} samples removed at the head, {length} kept ({keep / fps:.3f} s)")
    return out_images, out_audio, "\n".join(notes)

