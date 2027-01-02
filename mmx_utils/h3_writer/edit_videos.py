# PORTED FROM: https://github.com/duckyshell/ComfyUI-MiniMaxH3-Prompt-Writer backend/media_editor.py
#   (MIT, Copyright (c) 2026 H3 Prompt Writer contributors): render_video, extract_audio (cutting sound to the picture's
#   own times, silence for gaps).
"""Videos and sounds of the writer window: facts, one frame, a trimmed or cropped copy, the sound as WAV.

Changed here: a cut is named by frame numbers, not seconds; frames stay in their own pixel format (the original goes
through 8-bit RGB), so 10-bit, HDR, alpha and float survive; clips with only key frames are copied without compression.

Frames are numbered as a loader gives them: in the order they are shown, from 0. The numbers come from the times of the
packets, so a start time, uneven times or an edit list do not shift them. When the decoder disagrees with that table, the
clip is counted from its first frame instead.
"""

from __future__ import annotations

import math
import os
import wave
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Iterator

from . import media
from .edit_pictures import Picture, bad
from .problems import Problem

HDR = {16: "PQ", 18: "HLG"}
MAX_TIMES = 20000
COPY_INTO = (".mov", ".mp4", ".mkv", ".avi")
BROWSER = ({"h264"}, {"vp8", "vp9", "av1"})
LIGHT = {"MASTERING_DISPLAY_METADATA": "the HDR10 screen data", "CONTENT_LIGHT_LEVEL": "the HDR10 light levels (MaxCLL)",
         "DYNAMIC_HDR_PLUS": "the HDR10+ data", "DOVI_METADATA": "the Dolby Vision data", "DYNAMIC_HDR_VIVID": "the HDR Vivid data"}
_TABLES: dict[tuple, Any] = {}


class Lost(Exception):
    """The decoder gives other frames than the table of packets."""


@dataclass
class Table:
    pts: list[int]                      # in the order the frames are shown
    length: int                         # of the last one
    keys: bool                          # every frame is a key frame
    base: Fraction
    rate: Fraction
    even: bool                          # frame i is shown at i / rate


def _stamp(path: str) -> tuple:
    st = os.stat(path)
    return path, st.st_size, st.st_mtime_ns


def table(path: str) -> Table | None:
    """The frames of a video, read from its packets without decoding. None: the file holds no times."""
    key = _stamp(path)
    if key not in _TABLES:
        while len(_TABLES) >= 16:
            del _TABLES[next(iter(_TABLES))]
        _TABLES[key] = _read_table(path)
    return _TABLES[key]


def _read_table(path: str) -> Table | None:
    with media.open_one_file(path) as file:
        video = file.streams.video[0]
        rows = []
        for p in file.demux(video):
            if not p.size or p.is_discard:
                continue
            if p.pts is None:
                return None
            rows.append((p.pts, p.duration or 0, p.is_keyframe))
        base = video.time_base
        rates = [r for r in (video.average_rate, video.guessed_rate, video.base_rate) if r]
    rows.sort()
    pts = [r[0] for r in rows]
    if not pts or len(set(pts)) != len(pts):
        return None
    slack = 1.01 * max(float(base), 0.001)
    even = next((r for r in rates if all(abs((p - pts[0]) * float(base) - i / float(r)) <= slack for i, p in enumerate(pts))),
                None)
    rate = Fraction(even or (Fraction(len(pts) - 1) / ((pts[-1] - pts[0]) * base) if len(pts) > 1 else rates[0] if rates else 24))
    length = rows[-1][1] or round(1 / rate / base)
    return Table(pts, length, all(r[2] for r in rows), base, rate, even is not None)


def _turns(frame: Any) -> int:
    return round((getattr(frame, "rotation", 0) or 0) / 90) % 4


def _first(path: str) -> Any:
    with media.open_one_file(path) as file:
        return next(file.decode(file.streams.video[0]))


def _depth(fmt: Any) -> str:
    bits = max(c.bits for c in fmt.components)
    return ("half" if bits == 16 else "float") if "f16" in fmt.name or "f32" in fmt.name else str(bits) if bits > 8 else "8"


def info(path: str, shown: str) -> dict[str, Any]:
    import av
    with media.open_one_file(path) as file:
        if not file.streams.video:
            raise bad(shown, "it has no picture. Pick a video.")
        video = file.streams.video[0]
        sound, count, seconds = bool(file.streams.audio), video.frames, (file.duration or 0) / av.time_base
        rate = float(video.average_rate or 0)
        trc = int(getattr(video.codec_context, "color_trc", 0) or 0)
        codec = video.codec_context.name
        keyed = ("alpha_mode", "1") in ((k.lower(), v) for k, v in video.metadata.items())     # VP8 / VP9 keep the alpha beside the picture; no loader reads it
    frame, t = _first(path), table(path)
    w, h = (frame.height, frame.width) if _turns(frame) % 2 else (frame.width, frame.height)
    if t is not None:
        count, rate = len(t.pts), float(t.rate)
        seconds = float((t.pts[-1] + t.length - t.pts[0]) * t.base)
    times = [round(float((p - t.pts[0]) * t.base), 4) for p in t.pts] if t and not t.even and count <= MAX_TIMES else None
    ext, fmt = os.path.splitext(path)[1].lower(), frame.format
    plays = (codec in BROWSER[0] and ext in (".mp4", ".m4v", ".mov") and fmt.name in ("yuv420p", "yuvj420p")
             or codec in BROWSER[1] and ext in (".webm", ".mp4"))
    has_alpha = any(c.is_alpha for c in fmt.components)
    return {"kind": "video", "width": w, "height": h, "frames": count, "fps": round(rate, 3),
            "variable_rate": bool(t and not t.even), "times": times, "seconds": round(seconds, 3), "has_sound": sound,
            "has_alpha": has_alpha, "alpha_unread": keyed and not has_alpha, "depth": _depth(fmt),
            "hdr": HDR.get(trc, "linear" if _depth(fmt) in ("half", "float") else ""), "pixel_format": fmt.name,
            "browser_plays": plays}


def sound_info(path: str, shown: str) -> dict[str, Any]:
    import av
    with media.open_one_file(path) as file:
        if not file.streams.audio:
            raise bad(shown, "it has no sound. Pick another file.")
        s = file.streams.audio[0]
        seconds = float(s.duration * s.time_base) if s.duration else (file.duration or 0) / av.time_base
        return {"kind": "audio", "seconds": round(seconds, 3), "sample_rate": s.codec_context.sample_rate,
                "channels": s.codec_context.channels}


def frame_at(path: str, seconds: float) -> int:
    """The frame that is on the screen at this moment."""
    t = table(path)
    if t is None:
        rate = _plain_rate(path)
        return max(0, int(seconds * rate + 1e-6))
    times = [float((p - t.pts[0]) * t.base) for p in t.pts]
    return max((i for i, x in enumerate(times) if x <= seconds + 1e-4), default=0)


def _plain_rate(path: str) -> float:
    with media.open_one_file(path) as file:
        return float(file.streams.video[0].average_rate or 24)


def frames(path: str, first: int, last: int | None, counted: bool) -> Iterator[tuple[int, Any]]:
    """(number, decoded frame) from first to last. counted: decode from the start of the clip and count."""
    t = None if counted else table(path)
    with media.open_one_file(path) as file:
        video = file.streams.video[0]
        video.thread_type = "AUTO"
        n = -1
        if t is not None:
            n = first - 1
            file.seek(t.pts[first], stream=video, backward=True, any_frame=False)
        for frame in file.decode(video):
            if t is not None:
                if frame.pts is not None and n == first - 1 and frame.pts < t.pts[first]:
                    continue
                if n + 1 >= len(t.pts) or frame.pts != t.pts[n + 1]:
                    raise Lost
            n += 1
            if n >= first:
                yield n, frame
            if last is not None and n >= last:
                return
    if n < first or (last is not None and n < last):
        if t is not None:
            raise Lost
        raise Problem("bad_request", f"The clip has only {n + 1} frames. Pick numbers from 0 to {n}.", "frame")


def both_ways(work: Callable[[bool], Any], path: str) -> Any:
    """work(counted): by the table of packets, and once more by counting when the decoder disagrees with it."""
    if table(path) is None:
        return work(True)
    try:
        return work(False)
    except Lost:
        return work(True)


# -- one frame ------------------------------------------------------------------------------------------------------
def still(path: str, number: int) -> Picture:
    """The frame with the values ComfyUI's Load Video gives: the video's own code values, HDR too."""
    return both_ways(lambda counted: next(_picture(f) for _, f in frames(path, number, number, counted)), path)


def _picture(frame: Any) -> Picture:
    import numpy as np
    fmt = frame.format
    alpha, depth = any(c.is_alpha for c in fmt.components), _depth(fmt)
    if depth in ("half", "float"):                      # read the planes themselves: swscale can clip light above 1
        kind = np.dtype((">" if fmt.is_big_endian else "<") + ("f2" if depth == "half" else "f4"))
        planes = [np.ndarray((frame.height, frame.width), kind, frame.planes[c.plane], 0,
                             (frame.planes[c.plane].line_size, kind.itemsize)) for c in fmt.components]
        px = np.stack(planes * 3 if len(planes) == 1 else planes, axis=-1).astype(np.float32)
    elif fmt.name in ("rgb24", "rgba", "bgr0", "bgra", "argb", "gbrp", "pal8", "yuvj420p", "yuvj422p", "yuvj444p"):
        px = frame.to_ndarray(format="rgba" if alpha else "rgb24").astype(np.float32) / 255
    else:
        px = _even(frame).to_ndarray(format="gbrapf32le" if alpha else "gbrpf32le")[:frame.height, :frame.width]
    turns = _turns(frame)
    return Picture(np.ascontiguousarray(np.rot90(px, turns) if turns else px), "16" if depth not in ("8", "half", "float")
                   else depth, depth in ("half", "float"))


def _even(frame: Any) -> Any:
    """swscale is not stable at the right edge of widths that are no multiple of 32; core pads them the same way."""
    if frame.width % 32 == 0:
        return frame
    w, h = -(-frame.width // 32) * 32, -(-frame.height // 32) * 32
    return Chain(frame, [("pad", f"{w}:{h}:0:0"), ("fillborders", f"left=0:right={w - frame.width}:top=0:"
                                                                  f"bottom={h - frame.height}:mode=smear")])(frame)


class Chain:
    """A small FFmpeg filter chain: the frame keeps its pixel format and its colour tags."""

    def __init__(self, frame: Any, steps: list[tuple[str, str]]):
        import av
        g = self.graph = av.filter.Graph()
        # A graph that is not told the matrix works it out again with another one. Any matrix will do when it is the same on
        # both sides, and 1 (BT.709) is one that swscale knows: it does not know all that a video can be tagged with.
        self.yuv = len(frame.format.components) > 2 and not frame.format.is_rgb
        tags = f":colorspace=1:range={int(frame.color_range)}" if self.yuv else ""
        last = self.source = g.add("buffer", f"video_size={frame.width}x{frame.height}:pix_fmt={frame.format.name}:"
                                             f"time_base=1/1000{tags}")
        for name, args in steps:
            node = g.add(name, args) if args else g.add(name)
            last.link_to(node)
            last = node
        self.sink = g.add("buffersink")
        last.link_to(self.sink)
        g.configure()

    def __call__(self, frame: Any) -> Any:
        matrix = frame.colorspace
        if self.yuv:
            frame.colorspace = 1
        self.source.push(frame)
        out = self.sink.pull()
        if self.yuv:
            out.colorspace = matrix
        return out


# -- a new clip -----------------------------------------------------------------------------------------------------
def _full_chroma(name: str) -> str:
    for part in ("420", "422", "411", "410", "440"):
        name = name.replace(part, "444")
    return {"nv12": "yuv444p", "nv21": "yuv444p", "nv16": "yuv444p", "p010le": "yuv444p10le", "p016le": "yuv444p16le",
            "p210le": "yuv444p10le"}.get(name, name)


def _format_for(frame: Any, rect: tuple | None) -> str:
    """The frame's own pixel format; full colour resolution when a crop cuts through its colour blocks."""
    fmt, name = frame.format, frame.format.name
    sub_x, sub_y = (fmt.chroma_width(2) == 1, fmt.chroma_height(2) == 1) if len(fmt.components) > 2 and not fmt.is_rgb else (False, False)
    if rect is not None and (sub_x and (rect[0] | rect[2]) % 2 or sub_y and (rect[1] | rect[3]) % 2) or \
            (sub_x and frame.width % 2) or (sub_y and frame.height % 2):
        return _full_chroma(name)
    return {"nv12": "yuv420p", "nv21": "yuv420p", "nv16": "yuv422p", "p010le": "yuv420p10le", "p210le": "yuv422p10le"}.get(name, name)


def _encoder(fmt: str, shown: str) -> tuple[str, str, str, dict]:
    """(codec, pixel format, extension, options). Near lossless H.264 / H.265 for plain video, FFV1 for everything else."""
    from av.codec import Codec
    from av.video.format import VideoFormat
    f = VideoFormat(fmt)
    bits, alpha = max(c.bits for c in f.components), any(c.is_alpha for c in f.components)
    if not alpha and not f.is_rgb and bits in (8, 10, 12):
        codec = "libx264" if bits == 8 else "libx265"
        try:
            if fmt in {v.name for v in Codec(codec, "w").video_formats or ()}:
                # no frames out of order, so the first one is at time 0 in every reader
                quality = {"crf": "6", "preset": "fast", "bf": "0", "g": "24"} if bits == 8 else \
                    {"crf": "8", "preset": "fast", "x265-params": "bframes=0:keyint=24:log-level=error"}
                return codec, fmt, ".mp4", quality
        except ValueError:                              # this FFmpeg was built without it
            pass
    have = {v.name for v in Codec("ffv1", "w").video_formats or ()}
    same = {"rgb24": "bgr0", "bgr24": "bgr0", "rgb0": "bgr0", "gbrp": "bgr0", "rgba": "bgra", "argb": "bgra", "abgr": "bgra", "gbrap": "bgra",
            "yuvj420p": "yuv420p", "yuvj422p": "yuv422p", "yuvj444p": "yuv444p"}.get(fmt, fmt.replace("be", "le"))
    if same in have:
        return "ffv1", same, ".mkv", {"level": "3", "g": "1"}
    raise bad(shown, f"its pixel format ({fmt}) cannot be written without loss here. Save it as ProRes or as EXR files first.")


def trim(path: str, shown: str, target: Callable[[str], Any], first: int, last: int, rect: tuple | None, sound: bool,
         progress: Callable[[int, int], None], check: Callable[[], None]) -> str:
    """Writes frames first..last. target(extension) -> the path to write. Returns how it was made."""
    head, t = _first(path), table(path)
    ext = os.path.splitext(path)[1].lower()
    if t is not None and t.keys and rect is None and not _turns(head) and ext in COPY_INTO:
        if ext == ".mp4" and sound and not _aac_rate(path):
            ext = ".mkv"                                # holds these pictures and sound without compression
        _copy(path, target(ext), t, first, last, sound, check)
        progress(last - first + 1, last - first + 1)
        return "the pictures were copied without new compression"
    codec, fmt, ext, options = _encoder(_format_for(head, rect), shown)
    if ext == ".mp4" and sound and (sound_channels(path) > 2 or not _aac_rate(path)):
        ext = ".mov"                                    # holds any number of channels and any rate without compression
    options = _with_light(head, codec, options)
    out = target(ext)
    both_ways(lambda counted: _encode(path, out, codec, fmt, options, t, first, last, rect, sound, progress, check, counted),
              path)
    return "the pictures were written again, lossless" if codec == "ffv1" else \
        f"the pictures were written again, near lossless ({'H.264' if codec == 'libx264' else 'H.265'})"


def _light(frame: Any) -> dict[str, bytes]:
    return {s.type.name: bytes(s) for s in frame.side_data if s.type.name in LIGHT}


def _with_light(frame: Any, codec: str, options: dict) -> dict:
    """The encoder options that write the clip's HDR10 data (AVMasteringDisplayMetadata, AVContentLightMetadata) again."""
    import struct
    names = {"libx265": ("x265-params", "master-display", "max-cll"), "libx264": ("x264-params", "mastering-display", "cll")}
    light = _light(frame)
    if codec not in names or not light:
        return options
    key, screen, level = names[codec]
    more = []
    if data := light.get("MASTERING_DISPLAY_METADATA"):
        v = struct.unpack("<22i", data[:88])
        if v[20] and v[21] and all(v[1:20:2]):
            n = [round(v[i] / v[i + 1] * (50000 if i < 16 else 10000)) for i in range(0, 20, 2)]
            more.append(f"{screen}=G({n[2]},{n[3]})B({n[4]},{n[5]})R({n[0]},{n[1]})WP({n[6]},{n[7]})L({n[9]},{n[8]})")
    if data := light.get("CONTENT_LIGHT_LEVEL"):
        more.append("{}={},{}".format(level, *struct.unpack("<2I", data[:8])))
    return {**options, key: ":".join(filter(None, [options.get(key), *more]))}


def _shape(path: str) -> Fraction:
    """Width : height of one pixel as the clip is seen; 1 for square ones."""
    with media.open_one_file(path) as file:
        shape = file.streams.video[0].sample_aspect_ratio or Fraction(1)
    return 1 / shape if _turns(_first(path)) % 2 else shape


def not_kept(path: str, new: str) -> list[str]:
    """What the new clip lost, in words: read back from both files."""
    out = []
    shape, now = _shape(path), _shape(new)
    if abs(shape / now - 1) > 0.01:
        out.append(f"its pixels are {float(shape):.4g} times as wide as high, which this kind of file could not store: set it in the "
                   "program that plays it")
    gone = [LIGHT[k] for k in _light(_first(path)).keys() - _light(_first(new)).keys()]
    if gone:
        out.append(f"{' and '.join(sorted(gone))} could not be kept; the picture values and the colour tags are the same")
    return out


def _steps(frame: Any, rect: tuple | None, fmt: str) -> list[tuple[str, str]]:
    steps = [("format", f"pix_fmts={fmt}")] if fmt != frame.format.name else []
    steps += {0: [], 1: [("transpose", "2")], 2: [("hflip", ""), ("vflip", "")], 3: [("transpose", "1")]}[_turns(frame)]
    if rect is not None:
        x, y, w, h = rect
        steps.append(("crop", f"{w}:{h}:{x}:{y}:exact=1"))
    return steps + [("format", f"pix_fmts={fmt}")] if steps else []


def _span(t: Table | None, path: str, first: int, last: int) -> tuple[float, float]:
    """(start, end) of the cut in the file's own clock."""
    if t is None:
        rate = _plain_rate(path)
        return first / rate, (last + 1) / rate
    end = t.pts[last + 1] if last + 1 < len(t.pts) else t.pts[last] + t.length
    return float(t.pts[first] * t.base), float(end * t.base)


def _encode(path, target, codec, fmt, options, t, first, last, rect, sound, progress, check, counted) -> None:
    import av
    even = t is None or t.even
    rate = t.rate if t is not None else Fraction(_plain_rate(path)).limit_denominator(1001)
    base = 1 / rate if even else t.base
    with av.open(target, "w") as out:
        stream = chain = None
        for n, frame in frames(path, first, last, counted):
            check()
            if stream is None:
                steps = _steps(frame, rect, fmt)
                chain = Chain(frame, steps) if steps else None
                if chain is None:
                    w, h = frame.width, frame.height
                elif rect is not None:
                    w, h = rect[2:]
                else:
                    w, h = (frame.height, frame.width) if _turns(frame) % 2 else (frame.width, frame.height)
                stream = out.add_stream(codec, rate=rate.limit_denominator(100000))
                stream.width, stream.height, stream.pix_fmt, stream.options = w, h, fmt, options
                stream.time_base = stream.codec_context.time_base = base
                _same_colour(path, stream.codec_context)
                shape = _shape(path)
                if shape != 1:
                    stream.codec_context.sample_aspect_ratio = shape
                if codec == "libx265":
                    stream.codec_context.codec_tag = "hvc1"
                if sound:                               # first: small, so nothing large waits for it in memory
                    _SoundOut(path, out, _span(t, path, first, last)).write(check)
            if chain is not None:
                frame = chain(frame)
            frame.pts, frame.time_base = (n - first if even else t.pts[n] - t.pts[first]), base
            frame.pict_type = 0
            for packet in stream.encode(frame):
                out.mux(packet)
            progress(n - first + 1, last - first + 1)
        for packet in stream.encode(None):
            out.mux(packet)


def _same_colour(path: str, ctx: Any) -> None:
    with media.open_one_file(path) as file:
        src = file.streams.video[0].codec_context
        for key in ("color_primaries", "color_trc", "colorspace", "color_range"):
            value = getattr(src, key, None)
            if value is not None:
                setattr(ctx, key, value)


def _copy(path: str, target: str, t: Table, first: int, last: int, sound: bool, check) -> None:
    import av
    wanted = {p: i for i, p in enumerate(t.pts[first:last + 1])}
    with media.open_one_file(path) as file, av.open(target, "w") as out:
        source = file.streams.video[0]
        stream = out.add_stream_from_template(source, opaque=True)
        if sound:
            _SoundOut(path, out, _span(t, path, first, last)).write(check)
        file.seek(t.pts[first], stream=source, backward=True, any_frame=False)
        for packet in file.demux(source):
            check()
            if packet.pts in wanted and packet.size:
                i = wanted.pop(packet.pts)
                packet.stream = stream
                packet.time_base = 1 / t.rate if t.even else t.base
                packet.pts = packet.dts = i if t.even else t.pts[first + i] - t.pts[first]
                packet.duration = 1 if t.even else 0
                out.mux(packet)
            if not wanted:
                break
        if wanted:
            raise Problem("bad_request", "Some frames of this part could not be read. Trim a smaller part, or save the clip "
                          "again.", "first")


# -- sound ----------------------------------------------------------------------------------------------------------
def sound_pieces(path: str, start: float, end: float, fmt: str) -> Iterator[Any]:
    """The samples from start to end (the file's own clock), at the file's own rate, [channels, samples]; silence where the
    track has a hole or ends early. fmt: a planar sample format."""
    import av
    import numpy as np
    with media.open_one_file(path) as file:
        track = file.streams.audio[0]
        rate = track.codec_context.sample_rate
        total, written, read = round((end - start) * rate), 0, None
        if start > 0:
            file.seek(max(0, int((start - 0.5) / track.time_base)), stream=track, backward=True)
        resampler = av.AudioResampler(format=fmt, layout=track.codec_context.layout, rate=rate)
        for frame in file.decode(track):
            if frame.time is None:
                continue
            if frame.time >= end:
                break
            at = round((frame.time - start) * rate)
            for piece in resampler.resample(frame):
                data = piece.to_ndarray()
                read = data
                lo, hi = max(0, -at, written - at), min(data.shape[1], total - at)
                if hi > lo:
                    if at + lo > written:
                        yield np.zeros((data.shape[0], at + lo - written), data.dtype)
                    yield data[:, lo:hi]
                    written = at + hi
                at += data.shape[1]
        if read is None:
            kind = {"s16p": np.int16, "s32p": np.int32, "fltp": np.float32}[fmt]
            read = np.zeros((track.codec_context.channels, 0), kind)
        if written < total:
            yield np.zeros((read.shape[0], total - written), read.dtype)


def sound_channels(path: str) -> int:
    with media.open_one_file(path) as file:
        return file.streams.audio[0].codec_context.channels if file.streams.audio else 0


def _aac_rate(path: str) -> bool:
    """Can AAC, the sound of an .mp4, hold the sample rate of this file?"""
    from av.codec import Codec
    with media.open_one_file(path) as file:
        return not file.streams.audio or file.streams.audio[0].codec_context.sample_rate in (Codec("aac", "w").audio_rates or ())


class _SoundOut:
    """The sound of a cut, next to the new pictures: AAC in .mp4, 24-bit samples elsewhere."""

    def __init__(self, path: str, out: Any, span: tuple[float, float]):
        self.path, self.out, self.span, self.stream = path, out, span, None
        with media.open_one_file(path) as file:
            if not file.streams.audio:
                return
            ctx = file.streams.audio[0].codec_context
            self.rate, self.layout = ctx.sample_rate, {1: "mono", 2: "stereo"}.get(ctx.channels, ctx.layout.name)
        aac = os.path.splitext(out.name)[1].lower() == ".mp4"
        self.stream = out.add_stream("aac" if aac else "pcm_s24le", rate=self.rate)
        self.stream.layout = self.layout
        if aac:
            self.stream.bit_rate = 320000
        self.fmt = "fltp" if aac else "s32p"

    def write(self, check) -> None:
        import av
        if self.stream is None:
            return
        pack = None if self.fmt == "fltp" else av.AudioResampler(format="s32", layout=self.layout, rate=self.rate)
        at = 0
        for data in sound_pieces(self.path, *self.span, self.fmt):
            check()
            frame = av.AudioFrame.from_ndarray(data, format=self.fmt, layout=self.layout)
            frame.sample_rate, frame.time_base, frame.pts = self.rate, Fraction(1, self.rate), at
            at += data.shape[1]
            for f in (pack.resample(frame) if pack else [frame]):
                for packet in self.stream.encode(f):
                    self.out.mux(packet)
        for packet in self.stream.encode(None):
            self.out.mux(packet)


def sound_span(path: str, first: int, last: int) -> tuple[float, float]:
    return _span(table(path), path, first, last)


def write_wav(path: str, shown: str, target: str, start: float, end: float, check: Callable[[], None]) -> dict:
    """16-bit WAV for a 16-bit source, else 24-bit."""
    import numpy as np
    with media.open_one_file(path) as file:
        if not file.streams.audio:
            raise bad(shown, "it has no sound. Pick another file.")
        ctx = file.streams.audio[0].codec_context
        rate, channels = ctx.sample_rate, ctx.channels
        deep = (ctx.format.name.rstrip("p") if ctx.format else "") not in ("s16", "u8")
    written = 0
    with wave.open(target, "wb") as out:
        out.setparams((channels, 3 if deep else 2, rate, 0, "NONE", "not compressed"))
        for data in sound_pieces(path, start, end, "s32p" if deep else "s16p"):
            check()
            flat = np.ascontiguousarray(data.T)
            out.writeframesraw(flat.astype("<i4").view(np.uint8).reshape(-1, 4)[:, 1:].tobytes() if deep else
                               flat.astype("<i2").tobytes())
            written += data.shape[1]
    return {"kind": "audio", "seconds": round(written / rate, 3), "sample_rate": rate, "channels": channels}


def finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise Problem("bad_request", f"{name} must be a number, 0 or more.", name)
    return float(value)
