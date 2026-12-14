"""H3 Media Conform (owner A20 Phase 1 slice 6, ledger L9.74; Revision 2 Part 8.2).

Conforms a lazy C2C video to a source range, a frame rate (variable -> constant, judged on the file's REAL
timestamps) and a size (fit / fill / exact, optionally a multiple of N) - still lazy: nothing is decoded until a
window is read. The frame ledger records which source frame every output frame shows. Colour tags pass through
unchanged (colour / HDR conversion is a later stage, said in the report).

Engine: the vendored C2C core (handle operations + c2c_core.timeline). Original node, GPL-3.0.
Design: docs/evidence/A20/phase1/DESIGN_slice6_media_conform.md in the workspace.
"""

from __future__ import annotations

import json
import os
import sys
from fractions import Fraction
from pathlib import Path

from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.fps import exact_fps  # noqa: E402
from mmx_vendor.c2c_core.timeline import ledger as L  # noqa: E402
from mmx_vendor.c2c_core.video import media as _media  # noqa: E402
from mmx_vendor.c2c_core.video import probe as _probe  # noqa: E402

from .media_window import C2C_VIDEO, is_handle  # noqa: E402

FPS_POLICIES = ("keep", "constant")
SIZE_POLICIES = ("keep", "fit", "fill", "exact")


def source_times(media) -> tuple[list[float], str]:
    """Seconds of every source frame: the file's own timestamps; for an image sequence its frame NUMBERS over the
    rate (L9.93: frame 1051 after a gap plays at 1051, not one frame after 1049), else index / fps."""
    src = media.source
    if getattr(src, "kind", "") == "file":
        table = _probe.get_index_table(src.stat_key, stream_index=media.stream_index)
        tb = Fraction(table.time_base)
        first = table.pts_of(0)
        return [float((table.pts_of(i) - first) * tb) for i in range(int(media.frame_count))], "file timestamps"
    if tuple(getattr(src, "numbers", ()) or ()):
        times = _media.source_times(media)
        if times is not None and len(times) == int(media.frame_count):
            return times, "frame numbers / rate (a gap in the numbers is time that passed)"
    fps = Fraction(media.fps)
    return [i / float(fps) for i in range(int(media.frame_count))], "frame index / fps (no timestamps in a sequence)"


def _round(v: float, multiple: int, up: bool) -> int:
    if multiple <= 1:
        return max(1, int(round(v)))
    q = (v / multiple)
    n = int(-(-q // 1)) if up else int(q // 1)
    return max(multiple, n * multiple)


def conform_size(w: int, h: int, policy: str, tw: int, th: int, multiple: int):
    """(crop fractions or None, out width, out height)."""
    if policy == "keep":
        if multiple > 1:
            ow, oh = _round(w, multiple, False), _round(h, multiple, False)
            return (((w - ow) / 2 / w, (h - oh) / 2 / h, ow / w, oh / h) if (ow, oh) != (w, h) else None), ow, oh
        return None, w, h
    if tw <= 0 or th <= 0:
        raise ValueError(f"H3 Media Conform: size_policy '{policy}' needs target_width and target_height.")
    if policy == "exact":
        return None, _round(tw, multiple, False), _round(th, multiple, False)
    scale = min(tw / w, th / h) if policy == "fit" else max(tw / w, th / h)
    if policy == "fit":
        return None, _round(w * scale, multiple, False), _round(h * scale, multiple, False)
    ow, oh = _round(tw, multiple, False), _round(th, multiple, False)           # fill: cover, then centre crop
    cw, ch = ow / scale, oh / scale                                              # the source area that maps to the box
    return ((w - cw) / 2 / w, (h - ch) / 2 / h, cw / w, ch / h), ow, oh


class MiniMaxH3_MediaConform(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_MediaConform",
            display_name="H3 Media Conform",
            category="MiniMax H3/Media",
            description=(
                "Conforms a lazy video to a source range, a constant frame rate (variable-rate clips are judged on their "
                "real timestamps) and a size (fit / fill / exact, optionally a multiple of N) - still lazy, nothing "
                "decoded. The frame ledger says which source frame every output frame shows."
            ),
            inputs=[
                C2C_VIDEO.Input("media", tooltip="From H3 Media Probe."),
                io.Int.Input("start", default=0, min=0, max=10_000_000, tooltip="First source frame to keep."),
                io.Int.Input("count", default=0, min=0, max=10_000_000, tooltip="Frames to keep. 0 = to the end."),
                io.Combo.Input("fps_policy", options=list(FPS_POLICIES), default="keep",
                               tooltip="constant: resample to target_fps (repeats or skips frames, by real timestamps)."),
                io.Float.Input("target_fps", default=24.0, min=0.0, max=240.0, step=0.001,
                               tooltip="fps_policy constant only: the output frame rate; each output frame shows the "
                                       "source frame at its time (frames repeat or are skipped). Must be above 0.", extra_dict={'c2c_show_if': {'fps_policy': ['constant']}}),
                io.Combo.Input("size_policy", options=list(SIZE_POLICIES), default="keep",
                               tooltip="fit: inside the box, aspect kept. fill: cover the box, centre crop. exact: stretch."),
                io.Int.Input("target_width", default=0, min=0, max=16384,
                             tooltip="Box width in pixels for fit / fill / exact (0 is an error there; ignored by "
                                     "keep). Rounded down to multiple_of when that is set.", extra_dict={'c2c_show_if': {'size_policy': ['fit', 'fill', 'exact']}}),
                io.Int.Input("target_height", default=0, min=0, max=16384,
                             tooltip="Box height in pixels for fit / fill / exact (0 is an error there; ignored by "
                                     "keep). Rounded down to multiple_of when that is set.", extra_dict={'c2c_show_if': {'size_policy': ['fit', 'fill', 'exact']}}),
                io.Int.Input("multiple_of", default=0, min=0, max=256,
                             tooltip="Round the size to a multiple (e.g. 16 or 32). 0 = off."),
                io.Audio.Input("audio", optional=True,
                               tooltip="Replace the soundtrack (Lip Sync): the new sound starts at the first kept frame "
                                       "and lasts as long as the kept frames (cut or padded with silence). The video "
                                       "is copied untouched into output/h3_media/ with it."),
            ],
            outputs=[
                C2C_VIDEO.Output("media", tooltip="The conformed lazy handle. Feed H3 Frame Window Reader."),
                io.String.Output("ledger_json", tooltip="Contract h3.frame_ledger v1: output frame -> source frame."),
                io.String.Output("report", tooltip="Text: frames / fps / size before and after, crop, colour tags "
                                                   "(carried unchanged), audio, retiming method, ledger problems."),
                io.Int.Output("frame_count", tooltip="Frames in the conformed handle."),
            ],
        )

    @classmethod
    def execute(cls, media, start=0, count=0, fps_policy="keep", target_fps=24.0, size_policy="keep", target_width=0,
                target_height=0, multiple_of=0, audio=None) -> io.NodeOutput:
        if not is_handle(media):
            raise ValueError("H3 Media Conform: 'media' is not a C2C video handle - connect H3 Media Probe.")
        before = (len(media.selected_indices()), str(media.fps), int(media.width), int(media.height))
        h = media
        n = len(h.selected_indices())
        if int(start) >= n:
            raise ValueError(f"H3 Media Conform: start {start} is past the end - the media has {n} frames.")
        if int(start) or int(count):
            h = h.trimmed(int(start), int(start) + int(count) if int(count) else None)
        notes = []
        if fps_policy == "constant":
            if float(target_fps) <= 0:
                raise ValueError("H3 Media Conform: fps_policy 'constant' needs target_fps above 0.")
            times, how = source_times(h)
            h = h.retimed(exact_fps(target_fps, 1001000), times)
            notes.append(f"retimed by {how}")
        crop, ow, oh = conform_size(int(h.width), int(h.height), size_policy, int(target_width), int(target_height),
                                    int(multiple_of))
        if crop is not None:
            h = h.cropped(*crop)
        if (ow, oh) != (int(h.width), int(h.height)):
            h = h.scaled(ow, oh)
        sound = "re-timed when the video is written" if getattr(h, "audio", None) else "none"
        if audio is not None:
            h, sound = replace_sound(h, audio)
        led = L.new(list(h.selected_indices()), fps=Fraction(h.fps), path=getattr(h.source, "path", None),
                    total_source=int(media.frame_count))
        problems = L.validate(led)
        colour = getattr(h, "colour", None)
        report = "\n".join([
            f"before: {before[0]} frames @ {before[1]} fps, {before[2]}x{before[3]}",
            f"after:  {len(h.selected_indices())} frames @ {Fraction(h.fps)} fps, {h.width}x{h.height}"
            + (f" (crop {', '.join(f'{v:.4f}' for v in crop)} of the source)" if crop else ""),
            "colour tags carried unchanged: " + (str({k: getattr(colour, k) for k in ("primaries", "transfer", "matrix",
                                                                                     "range")}) if colour else "none")
            + " - colour / HDR conversion is a later stage",
            "audio: " + sound,
            "notes: " + ("; ".join(notes) or "none"),
            "ledger problems: " + ("; ".join(problems) or "none"),
        ])
        return io.NodeOutput(h, json.dumps(led), report, len(h.selected_indices()))


def replace_sound(h, audio):
    """(handle reading from a copy with ``audio`` as its sound, report line) - L9.79 Lip Sync."""
    import hashlib

    import numpy as np

    from mmx_utils import soundtrack as SND
    from mmx_utils.h3_job import fingerprint

    from .segment_io import job_folder

    if getattr(h.source, "kind", "") != "file":
        raise ValueError("H3 Media Conform: a new soundtrack can replace the sound of a video FILE; this is an image "
                         "sequence - make it a video first (e.g. Save Video), then load that.")
    wave = audio["waveform"][0].detach().cpu().float().numpy()
    rate = int(audio["sample_rate"])
    sel = list(h.selected_indices())
    table = _probe.get_index_table(h.source.stat_key, stream_index=h.stream_index)
    start_sec = float(table.pts_of(sel[0]) * Fraction(table.time_base))
    duration = len(sel) / float(Fraction(h.fps))
    key = fingerprint([list(h.source.stat_key), hashlib.sha256(np.ascontiguousarray(wave).tobytes()).hexdigest(), rate,
                       round(start_sec, 6), round(duration, 6), int(h.stream_index)])[:16]
    out = str(job_folder("h3_media", create=True, who="H3 Media Conform") / f"soundtrack_{key}.mkv")
    if os.path.isfile(out):
        note = "the same soundtrack copy was reused"
    else:
        note = SND.remux_with_sound(h.source.path, int(h.stream_index), wave, rate, start_sec, duration, out)["note"]
    return SND.with_sound(h, out, {}), f"REPLACED by the given sound ({duration:.3f} s from the first kept frame; {note})"


NODE_CLASS_MAPPINGS = {"MiniMaxH3_MediaConform": MiniMaxH3_MediaConform}
