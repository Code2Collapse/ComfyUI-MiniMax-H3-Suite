"""N7 — H3 Frame Handles (editorial padding + grid alignment)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch

from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.frame_handles import (
    PADDING_MODES,
    apply_frame_padding,
    format_handle_report,
    handles_record,
    parse_handles_record,
    plan_frame_handles,
    HANDLE_SIDES,
    undo_frame_handles,
    sync_audio_to_frame_change,
)
from mmx_utils.h3_constants import FPS


class MiniMaxH3_FrameHandles(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_FrameHandles",
            display_name="H3 Frame Handles",
            category="MiniMax H3/Spine",
            description=(
                "Add or trim editorial handles and land frame count on a model grid.\n"
                "padding_mode: disabled | H3 (17n+5) | WAN (4n+1) | LTX2 (8n+1).\n"
                "Audio is re-synced when frame count changes (silence padded at head).\n"
                "Trim back after the model: a second H3 Frame Handles with its undo_handles wired to the first one's "
                "handles output removes exactly the frames and sound that were added, so the delivered clip starts "
                "on the plate's first frame."
            ),
            inputs=[
                io.Image.Input("images", tooltip="Frames to pad or trim (IMAGE batch). Padding repeats the first "
                                                 "(head) or last (tail) frame; trimming drops frames from that side."),
                io.Int.Input(
                    "handle_frames",
                    default=0,
                    min=-400,
                    max=400,
                    tooltip="Frames to add (positive) or trim (negative). 0 + grid mode = auto-pad.",
                ),
                io.Combo.Input("padding_mode", options=list(PADDING_MODES), default="H3 (17n+5)",
                               tooltip="Frame grid to land on. H3: 17n+5, WAN: 4n+1, LTX2: 8n+1 - the count is "
                                       "rounded UP to the grid after handle_frames (handle_frames 0 = pad only to the "
                                       "next legal count). disabled: exactly handle_frames, no grid."),
                io.Combo.Input("handle_side", options=list(HANDLE_SIDES), default="head",
                               tooltip="Side where frames (and matching audio) are added or removed: head = before "
                                       "the first frame, tail = after the last. split = one added frame before "
                                       "the first, the others after the last, so the first plate frame shares no "
                                       "H3 latent frame with a frozen handle; trimming works like tail."),
                io.Float.Input("fps", default=float(FPS), min=1.0, max=120.0, step=0.01,
                               tooltip="Frame rate used to convert padded/trimmed frames to audio samples "
                                       "(frames / fps x sample_rate). Only matters with audio wired; stored in "
                                       "the handles record.",
                               extra_dict={"c2c_section": "Audio"}),
                io.Audio.Input("audio", optional=True,
                               tooltip="Optional soundtrack kept in sync: silence is inserted where frames are "
                                       "padded and samples are cut where frames are trimmed, on the same side."),
                # L8.56, appended: the trim-back pass
                io.String.Input("undo_handles", optional=True, force_input=True,
                                tooltip="Wire the 'handles' output of the Frame Handles node that padded these frames "
                                        "(before the model). This node then REMOVES exactly those frames and that "
                                        "sound instead of padding; the widgets above are ignored."),
                io.Combo.Input("pad_style", options=["repeat (hold frame)", "reflect (motion-safe)"],
                               default="repeat (hold frame)", optional=True,
                               tooltip="How added head/tail handles are synthesized. reflect (motion-safe): mirrors "
                                       "real frames (f_k..f_1 before f_0) so MiniMax H3's causal 3D VAE enters frame 0 "
                                       "already in live motion instead of a static freeze on f00..f04!"),
                io.Mask.Input("mask", optional=True,
                              tooltip="Optional per-frame mask padded/trimmed in 100% lockstep with images so masks "
                                      "never shift out of sync with handled clips."),
            ],
            outputs=[
                io.Image.Output("images", tooltip="The padded / trimmed IMAGE batch (or, with undo_handles, the "
                                                  "clip with the earlier padding removed)."),
                io.Audio.Output("audio", tooltip="The audio shifted to match the frame change (silence padding or "
                                                 "cut samples); None when no audio is wired."),
                io.Int.Output("frame_count", tooltip="Number of frames in the images output."),
                io.String.Output("report", tooltip="Plain-text summary: original and final frame counts, frames "
                                                   "added/trimmed per side, grid mode, fps."),
                io.String.Output("handles", tooltip="What was padded (JSON). Wire it to undo_handles of a second "
                                                    "Frame Handles after the model to trim the clip back."),
                io.Mask.Output("mask", tooltip="The matching padded / trimmed MASK batch (or empty 1x1 mask when unwired)."),
            ],
        )

    @classmethod
    def execute(
        cls,
        images,
        handle_frames=0,
        padding_mode="H3 (17n+5)",
        handle_side="head",
        fps=float(FPS),
        audio=None,
        undo_handles=None,
        pad_style="repeat (hold frame)",
        mask=None,
    ):
        if images.ndim == 3:
            images = images.unsqueeze(0)
        pstyle = "reflect" if str(pad_style).startswith("reflect") else "repeat"
        m_in = None
        if mask is not None:
            m_in = mask.unsqueeze(0) if mask.ndim == 2 else mask
            if m_in.shape[0] == 1 and images.shape[0] > 1:
                m_in = m_in.expand(images.shape[0], -1, -1)
        if undo_handles:
            rec = parse_handles_record(undo_handles)
            out_images, out_audio, note = undo_frame_handles(images, audio, rec)
            n_in, n_out = int(images.shape[0]), int(out_images.shape[0])
            head_removed = max(0, int(rec["head_pad"]))
            tail_removed = max(0, n_in - n_out - head_removed)
            if m_in is not None:
                out_mask = apply_frame_padding(m_in, head_pad=-head_removed, tail_pad=-tail_removed)
            else:
                out_mask = torch.zeros((n_out, 1, 1), dtype=torch.float32)
            done = handles_record(original_frames=n_in, final_frames=n_out, head_pad=-head_removed,
                                  tail_pad=-(n_in - n_out - head_removed), fps=float(rec.get("fps") or fps),
                                  padding_mode="undo")
            return io.NodeOutput(out_images, out_audio, int(out_images.shape[0]), note, json.dumps(done), out_mask)
        original = int(images.shape[0])
        target, head_pad, tail_pad, policy = plan_frame_handles(
            original,
            handle_frames=int(handle_frames),
            padding_mode=padding_mode,
            handle_side=handle_side,
        )
        out_images = apply_frame_padding(images, head_pad=head_pad, tail_pad=tail_pad, pad_style=pstyle)
        if m_in is not None:
            out_mask = apply_frame_padding(m_in, head_pad=head_pad, tail_pad=tail_pad, pad_style=pstyle)
        else:
            out_mask = torch.zeros((int(out_images.shape[0]), 1, 1), dtype=torch.float32)
        out_audio = sync_audio_to_frame_change(
            audio,
            head_pad=head_pad,
            tail_pad=tail_pad,
            fps=float(fps),
        )
        report = format_handle_report(
            original_frames=original,
            final_frames=int(out_images.shape[0]),
            head_pad=head_pad,
            tail_pad=tail_pad,
            padding_mode=padding_mode,
            fps=float(fps),
            policy_note=f"{policy} ({pstyle})",
        )
        rec = handles_record(original_frames=original, final_frames=int(out_images.shape[0]), head_pad=head_pad,
                             tail_pad=tail_pad, fps=float(fps), padding_mode=padding_mode)
        return io.NodeOutput(out_images, out_audio, int(out_images.shape[0]), report, json.dumps(rec), out_mask)
