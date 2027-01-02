"""Files the user picks in the writer window -> numbered references (ours; POST /capture/files). For writing without a
Reference to Video node, with the order, the numbers and the bytes such a node gives when it is wired the same way.

Everything made here is a small preview for the prompt model: 8-bit JPEG sheets and 16 kHz sound. None of it ever reaches
H3 or an output, so a picked EXR or HDR clip loses nothing. Read on the CPU, one request at a time; a long plate is
sampled by seeking and never decoded whole, because a render can be using the RAM.
"""

from __future__ import annotations

import os
import secrets
import threading
from typing import Any

from . import capture as C
from . import media
from .host import Host
from .modes import REFERENCE_LIMITS, WriterError
from .problems import Problem

KINDS = ("image", "video", "audio")
MAX_PICTURE = 256 * 1024 ** 2
ONE_FRAME = (".gif", ".webp")                   # can be animations: Load Image would decode every frame
HDR_TRANSFER = {16: "PQ", 18: "HLG"}            # FFmpeg's color_trc
_ONE_AT_A_TIME = threading.Lock()


def plan(files: Any, size: dict[str, int | None], video_samples: int, host: Host) -> dict[str, Any]:
    """The reply of POST /capture/files. files: [{kind, name, subfolder, type, sound}]; an empty list = only text."""
    picked = [_entry(f, n) for n, f in enumerate(_checked(files))]
    for f in picked:
        f["path"] = host.picked_file(f["name"], f["subfolder"], f["type"], f["kind"])
        st = os.stat(f["path"])
        f["stamp"] = (st.st_size, st.st_mtime_ns)
    warnings: list[str] = []
    with _ONE_AT_A_TIME:
        sockets = collect_files(picked, size["length"], video_samples, host, warnings)
    C.numbered(sockets)                         # a video's own sound counts too: say so when there are too many
    target = {**C.empty_target("", C.FILES), **size, "suggested_mode": None if picked else "T2VA"}
    _role(target, sockets, picked)
    for f in picked:
        del f["path"]
    cap = C.Capture(secrets.token_hex(16), target, sockets, video_samples, size["length"], source=C.FILES, files=picked)
    C.keep(cap)
    return {"capture_id": cap.id, "targets": [], **C.view(cap, host), "queue": None, "warnings": warnings}


def _checked(files: Any) -> list[dict]:
    if not isinstance(files, list) or not all(isinstance(f, dict) for f in files):
        raise Problem("bad_request", "files must be a list of {kind, name, subfolder, type}.", "files")
    for kind in KINDS:
        n = sum(f.get("kind") == kind for f in files)
        if n > REFERENCE_LIMITS[kind]:
            raise Problem("too_many_references", f"{n} {kind} files are picked; at most {REFERENCE_LIMITS[kind]} can be used.",
                          kind)
    return files


def _entry(f: dict, n: int) -> dict[str, Any]:
    """One picked file. ``name`` is what ComfyUI's upload answers; ``filename`` is taken too."""
    out = {"kind": f.get("kind"), "name": f.get("name", f.get("filename")), "subfolder": f.get("subfolder") or "",
           "type": f.get("type") or "input", "sound": f.get("sound", True)}
    if out["kind"] not in KINDS:
        raise Problem("bad_request", f"kind must be one of {', '.join(KINDS)}.", f"files[{n}]")
    if not all(isinstance(out[k], str) for k in ("name", "subfolder", "type")) or not isinstance(out["sound"], bool):
        raise Problem("bad_request", "name, subfolder and type must be text, and sound true or false.", f"files[{n}]")
    shown = "/".join(filter(None, (out["subfolder"].replace("\\", "/").strip("/"), out["name"])))[:200]
    return {**out, "socket": f"files[{n}]", "shown": shown}


def _role(target: dict, sockets: list[C.Socket], picked: list[dict]) -> None:
    """A file does not say whether a mouth is drawn on it, so <Video 1> is asked about, once for the same file."""
    first = next((s for s in sockets if s.kind == "video"), None)
    if first is None:
        return
    f = next(f for f in picked if f["socket"] == first.name)
    target["role_key"] = C._hash([C.FILES, f["type"], f["shown"], *f["stamp"]])
    known = C._ROLES.get(target["role_key"])
    first.role, first.role_why = (known, "your earlier answer") if known else \
        (C.UNKNOWN, "a file does not say whether a mouth is drawn on this video")


def collect_files(picked: list[dict], length: int | None, video_samples: int, host: Host,
                  warnings: list[str]) -> list[C.Socket]:
    """The references in H3's order: pictures, then each video with its sound before it, then the other sounds."""
    out: list[C.Socket] = []
    for kind in KINDS:
        for f in (f for f in picked if f["kind"] == kind):
            try:
                out += {"image": _picture, "video": _video, "audio": _sound}[kind](f, length, video_samples, host, warnings)
            except Problem:
                raise
            except WriterError as e:
                raise Problem("bad_request", f"{f['shown']}: {e.message}", f["shown"], "pick_file", "Pick another file") \
                    from None
            except Exception as e:  # noqa: BLE001 - a broken or unusual file; the reason must not hold its folder
                node = {"image": "Load Image", "video": "Load Video", "audio": "Load Audio"}[kind]
                raise Problem("file_missing", f"{f['shown']} could not be read here ({type(e).__name__}). Load it with a "
                              f"{node} node instead and use Pull from workflow.", f["shown"], "pick_file",
                              "Pick another file") from None
    for s in [s for s in out if s.kind == "video"][1:]:
        s.role, s.role_why = "none", "only <Video 1> has a role"
    return out


def _socket(f: dict, kind: str, item: media.Reference, role: str = "", why: str = "", **more: Any) -> C.Socket:
    return C.Socket(f["socket"] + ("" if kind == f["kind"] else ".sound"), kind, [], way="file", role=role, role_why=why,
                    items=[item], **more)


def _picture(f: dict, length: int | None, video_samples: int, host: Host, warnings: list[str]) -> list[C.Socket]:
    if f["stamp"][0] > MAX_PICTURE:
        raise Problem("too_large", f"{f['shown']} is larger than {MAX_PICTURE // 1024 ** 2} MB.", f["shown"], "pick_file",
                      "Pick another file")
    ext = os.path.splitext(f["name"])[1].lower()
    if ext in ONE_FRAME:
        frame = _first_frame(f["path"])
    else:
        name = "/".join(filter(None, (f["subfolder"].replace("\\", "/").strip("/"), f["name"])))
        frame = host.load_image(f"{name} [{f['type']}]")[0]
    if ext == ".exr":
        from mmx_utils.hdr_math import tonemap_preview
        frame = tonemap_preview(frame, shoulder=1.0)       # the softest one: light above 1.0 keeps its steps
        warnings.append(f"{f['shown']}: EXR shown to the model as a tone-mapped preview (linear Rec.709 assumed)")
    data, width, height = media.image_to_jpeg(frame)
    item = media.Reference("image", "", "images", width, height, data=data, mime="image/jpeg")
    return [_socket(f, "image", item, "look", "a picture gives the look")]


def _first_frame(path: str) -> Any:
    import numpy as np
    from PIL import Image, ImageOps
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.float32) / 255.0


def _video(f: dict, length: int | None, video_samples: int, host: Host, warnings: list[str]) -> list[C.Socket]:
    total, rate, width, height, transfer, has_sound = _video_facts(f["path"])
    used = C.frames_used(total, length)
    frames, times, seconds, _ = media._frames_by_seeking(f["path"], video_samples, used)
    if (width > height) != (frames[0].width > frames[0].height) and width != height:
        width, height = height, width                   # a phone clip that is stored on its side
    sheet, _, _ = media.build_contact_sheet(frames)
    if abs(rate - media.H3_FPS) > 0.1:
        warnings.append(f"{f['shown']} has {rate:.5g} frames per second. H3 counts frames at 24 a second, and so do the "
                        f"times shown here; a loader that changes the rate gives other frames.")
    if transfer in HDR_TRANSFER:
        warnings.append(f"{f['shown']}: HDR video ({HDR_TRANSFER[transfer]}): the preview may look flat to the prompt model")
    out = []
    if f["sound"] and has_sound:
        out.append(_socket(f, "audio", _heard(f["path"]), "soundtrack", f"the sound of {f['socket']}",
                           soundtrack_of=f["socket"]))
    # has_audio stays False: the sound has its own number already, and add_plate_audio would add it once more
    item = media.Reference("video", "", "video", width, height, round(seconds, 3), times, sheet, "image/jpeg")
    return [*out, _socket(f, "video", item, total_frames=total, used_frames=used)]


def _sound(f: dict, length: int | None, video_samples: int, host: Host, warnings: list[str]) -> list[C.Socket]:
    return [_socket(f, "audio", _heard(f["path"]), "voice", "a separate sound")]


def _video_facts(path: str) -> tuple[int, float, int, int, int, bool]:
    """(frames, frames per second, width, height, color_trc, has sound), without decoding."""
    import av
    with media.open_one_file(path) as file:
        video = file.streams.video[0]
        rate = float(video.average_rate or 0)
        total = video.frames
        if not total:
            seconds = float(video.duration * video.time_base) if video.duration else (file.duration or 0) / av.time_base
            total = round(seconds * rate)
        if total < 1 or rate <= 0:
            raise ValueError("unknown length")
        return (total, rate, video.width, video.height, int(getattr(video.codec_context, "color_trc", 0) or 0),
                bool(file.streams.audio))


def _heard(path: str) -> media.Reference:
    """The first 30 seconds of a file's sound as the node sends it, with the full length. Core's Load Audio would decode
    the whole file."""
    import av
    import numpy as np
    with media.open_one_file(path) as file:
        stream = file.streams.audio[0]
        rate = stream.codec_context.sample_rate
        seconds = float(stream.duration * stream.time_base) if stream.duration else (file.duration or 0) / av.time_base
        same = av.AudioResampler(format="fltp")
        parts, got = [], 0
        for frame in file.decode(stream):
            for piece in same.resample(frame):
                parts.append(piece.to_ndarray())
                got += parts[-1].shape[1]
            if got >= media.AUDIO_MAX_SECONDS * rate:
                break
        else:
            seconds = got / rate                        # read to the end: counted, not taken from the header
    wav, _ = media.audio_to_wav({"waveform": np.concatenate(parts, axis=1)[None], "sample_rate": rate})
    return media.Reference("audio", "", "audio", duration=round(seconds, 3), data=wav, mime="audio/wav")
