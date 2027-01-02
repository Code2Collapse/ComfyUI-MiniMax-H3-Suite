"""The media tools of the writer window (ours): one request -> one new file, as a small CPU job beside any render.

    info(file) / view(file, ...)        what the editor shows
    make(body, host) -> Job             checks everything at once, then works in a thread of its own; one job at a time
    sees(capture, n)                    the frames of a video the prompt model really gets

A file comes only from ComfyUI's input, output or temp folder (host.picked_file) and is never changed.
"""

from __future__ import annotations

import io
import logging
import re
import secrets
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

from . import capture as C
from . import collage, edit_pictures as P, edit_videos as V, media, picked
from .host import Host
from .modes import ASPECT_RATIOS
from .new_files import new_file
from .problems import Problem

_LOG = logging.getLogger(__name__)
OPS = ("crop", "trim", "frame", "audio", "collage")
OPEN = ("waiting", "running")
MAX_JOBS = 30
_ONE_AT_A_TIME = threading.Lock()
_LOCK = threading.RLock()
_JOBS: dict[str, "Job"] = {}


class Stopped(Exception):
    pass


@dataclass
class Job:
    id: str
    op: str
    work: Callable[["Job"], dict]
    state: str = "waiting"              # waiting | running | done | failed | cancelled
    progress: float = 0.0
    result: dict | None = None
    error: Problem | None = None
    stop: threading.Event = field(default_factory=threading.Event)
    kept: bool = False                  # the new file gets its name: too late to stop

    def check(self) -> None:
        if self.stop.is_set():
            raise Stopped

    def keep(self) -> None:
        """The last look at Stop, right before the new file gets its name."""
        with _LOCK:
            self.check()
            self.kept = True

    def step(self, done: int, of: int) -> None:
        self.progress = round(min(0.99, done / max(1, of)), 3)

    def view(self) -> dict:
        return {"job_id": self.id, "op": self.op, "state": self.state, "progress": self.progress,
                "error": self.error.as_dict() if self.error else None, "result": self.result}


def get(job_id: str) -> Job:
    with _LOCK:
        job = _JOBS.get(job_id) if re.fullmatch(r"[0-9a-f]{32}", str(job_id or "")) else None
    if job is None:
        raise Problem("unknown_job", "This job is not known (ComfyUI was restarted, or it is long done).", "", "retry",
                      "Do it again")
    return job


def cancel(job: Job) -> dict:
    with _LOCK:
        if job.kept:                                    # the page goes on asking and gets the finished file
            return {"state": job.state}
        job.stop.set()
        if job.state == "waiting":
            job.state, job.error = "cancelled", _stopped()
    return {"state": "cancelled" if job.state in OPEN else job.state}


def _stopped() -> Problem:
    return Problem("cancelled", "You stopped it.", "", "retry", "Do it again")


def _start(op: str, work: Callable[[Job], dict]) -> Job:
    job = Job(secrets.token_hex(16), op, work)
    with _LOCK:
        _JOBS[job.id] = job
        for old in [j.id for j in _JOBS.values() if j.state not in OPEN][:max(0, len(_JOBS) - MAX_JOBS)]:
            del _JOBS[old]
    threading.Thread(target=_run, args=(job,), name="mmx-writer-media", daemon=True).start()
    return job


def _run(job: Job) -> None:
    with _ONE_AT_A_TIME:
        with _LOCK:
            if job.state != "waiting":
                return
            job.state = "running"
        state, error = "failed", None
        try:
            job.check()
            job.result = job.work(job)
            state, job.progress = "done", 1.0
        except Stopped:
            state, error = "cancelled", _stopped()
        except Problem as e:
            error = e
        except MemoryError:
            error = Problem("internal", "There is not enough free memory for this. Close other programs, or pick a smaller part.",
                            "", "retry", "Try again")
        except Exception as e:  # noqa: BLE001 - the page gets a sentence without a path, the log the details
            _LOG.exception("H3 Prompt Writer window: %s failed", job.op)
            error = Problem("internal", f"The new file could not be made ({type(e).__name__}). ComfyUI's log has the details.",
                            "", "retry", "Try again")
        job.error, job.state = error, state


# -- one file -------------------------------------------------------------------------------------------------------
def pick(value: Any, host: Host, kinds: tuple[str, ...] = picked.KINDS, field_: str = "file") -> dict:
    """The checked file of a request, with its path. The same rules as POST /capture/files."""
    if not isinstance(value, dict):
        raise Problem("bad_request", f"{field_} must be an object with kind, name, subfolder and type.", field_)
    f = picked._entry(value, 0)
    if f["kind"] not in kinds:
        raise Problem("bad_request", f"This needs a file of this kind: {', '.join(kinds)}. {f['shown']} is given as {f['kind']}.",
                      field_, "pick_file", "Pick another file")
    f["path"] = host.picked_file(f["name"], f["subfolder"], f["type"], f["kind"])
    return f


def _read(f: dict, what: Callable[[], Any]) -> Any:
    """what(), with a plain sentence for a broken or unusual file."""
    try:
        return what()
    except (Problem, Stopped, MemoryError):
        raise
    except Exception as e:  # noqa: BLE001 - the reason must not hold the folder
        _LOG.info("H3 Prompt Writer window: %s could not be read", f["shown"], exc_info=True)
        raise P.bad(f["shown"], f"it could not be read here ({type(e).__name__}). Save it again, or pick another file.") from None


def facts(f: dict) -> dict[str, Any]:
    return _read(f, lambda: {"image": P.info, "video": V.info, "audio": V.sound_info}[f["kind"]](f["path"], f["shown"]))


def view(f: dict, frame: int | None, seconds: float | None, side: int) -> tuple[bytes, str, dict]:
    def make():
        n = 0
        if f["kind"] == "image":
            p = P.read(f["path"], f["shown"])
        else:
            n = frame if frame is not None else V.frame_at(f["path"], seconds or 0.0)
            p = V.still(f["path"], _number(n, "frame", _count(f) - 1))
        h, w = p.pixels.shape[:2]
        return *P.preview(p, side), {"X-Frame": str(n), "X-Width": str(w), "X-Height": str(h)}
    return _read(f, make)


def _count(f: dict) -> int:
    t = V.table(f["path"])
    return len(t.pts) if t is not None else V.info(f["path"], f["shown"])["frames"] or 10 ** 9


def _number(value: Any, name: str, most: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= most:
        raise Problem("bad_request", f"{name} must be a frame number from 0 to {most}.", name)
    return value


# -- making ---------------------------------------------------------------------------------------------------------
def make(body: dict, host: Host) -> dict:
    op = body.get("op")
    if op not in OPS:
        raise Problem("bad_request", f"op must be one of: {', '.join(OPS)}.", "op")
    made = {"crop": _crop, "trim": _trim, "frame": _frame, "audio": _audio, "collage": _collage}[op](body, host)
    if isinstance(made, dict):
        return made
    job = _start(op, made)
    return {"job_id": job.id, "state": "waiting"}


def _crop(body: dict, host: Host) -> Callable[[Job], dict]:
    f = pick(body.get("file"), host, ("image",))
    size = facts(f)
    rect = P.inside(body.get("crop"), size["width"], size["height"])
    if rect is None:
        raise Problem("bad_request", "The crop is the whole picture, so there is nothing to do. Draw a smaller one.", "crop")
    ext = P.crop_ext(f["path"], f["shown"])

    def work(job: Job) -> dict:
        with new_file(f["name"], "crop", ext) as new:
            P.crop(f["path"], f["shown"], rect, new.part)
            now = P.info(new.part, f["shown"])
            job.keep()
        return new.result("image", now,
                          [f"{rect[2]} x {rect[3]} from x {rect[0]}, y {rect[1]} of {f['shown']}"])
    return work


def _part(body: dict, count: int) -> tuple[int, int]:
    first = _number(body.get("first") if body.get("first") is not None else 0, "first", count - 1)
    last = _number(body.get("last") if body.get("last") is not None else count - 1, "last", count - 1)
    if last < first:
        raise Problem("bad_request", "last is before first. Swap them.", "last")
    return first, last


def _trim(body: dict, host: Host) -> Callable[[Job], dict]:
    f = pick(body.get("file"), host, ("video",))
    size = facts(f)
    first, last = _part(body, size["frames"])
    rect = P.inside(body.get("crop"), size["width"], size["height"])
    sound = body.get("sound", True)
    if not isinstance(sound, bool):
        raise Problem("bad_request", "sound must be true or false.", "sound")
    if rect is None and (first, last) == (0, size["frames"] - 1) and (sound or not size["has_sound"]):
        raise Problem("bad_request", "This is the whole clip, so there is nothing to do. Move the start or the end.", "first")

    def work(job: Job) -> dict:
        from .new_files import New
        made: list[New] = []

        def target(ext: str) -> str:
            made.append(New(f["name"], "trim" if rect is None else "crop", ext))
            return made[-1].part
        import os
        try:
            how = _read(f, lambda: V.trim(f["path"], f["shown"], target, first, last, rect, sound, job.step, job.check))
            now = _read(f, lambda: V.info(made[-1].part, f["shown"]))
            if now["frames"] != last - first + 1:
                raise Problem("internal", f"The new clip has {now['frames']} frames instead of {last - first + 1}, so it was not "
                              "kept. Save the clip again as ProRes, then trim that one.", f["shown"])
            lost = _read(f, lambda: V.not_kept(f["path"], made[-1].part))
            job.keep()
            made[-1].publish()
        finally:
            for new in made:
                if os.path.exists(new.part):
                    os.unlink(new.part)
        notes = [f"frames {first} to {last} of {f['shown']}", how, *lost, *_unread(size)]
        if rect is not None and now["pixel_format"] not in ("yuv420p", "yuvj420p") and size["pixel_format"] in ("yuv420p", "yuvj420p"):
            notes.append("the crop has odd numbers, so the file keeps full colour and some browsers cannot play it; even "
                         "numbers avoid this")
        return made[-1].result("video", now, notes)
    return work


def _unread(size: dict) -> list[str]:
    return ["the video has transparency that ComfyUI cannot read (VP8 / VP9), so the new file has none. Save it as ProRes 4444 to "
            "keep it"] if size["alpha_unread"] else []


def _frame(body: dict, host: Host) -> Callable[[Job], dict]:
    f = pick(body.get("file"), host, ("video",))
    size = facts(f)
    if body.get("frame") is not None:
        n = body["frame"]
    else:
        n = _read(f, lambda: V.frame_at(f["path"], V.finite(body.get("seconds"), "seconds")))
    n = _number(n, "frame", size["frames"] - 1)
    rect = P.inside(body.get("crop"), size["width"], size["height"])

    def work(job: Job) -> dict:
        p = _read(f, lambda: V.still(f["path"], n))
        job.check()
        if rect is not None:
            x, y, w, h = rect
            p.pixels = p.pixels[y:y + h, x:x + w]
        with new_file(f["name"], f"frame{n}", ".exr" if p.linear else ".png") as new:
            P.write(new.part, p)
            job.keep()
        notes = [f"frame {n} of {f['shown']}", *_unread(size)]
        if size["hdr"] in ("PQ", "HLG"):
            notes.append(f"the video is HDR ({size['hdr']}): the picture keeps the video's own values, so it looks flat on a "
                         "normal screen")
        return new.result("image", P.info(new_path(new), f["shown"]), notes)
    return work


def new_path(new: Any) -> str:
    import os
    return os.path.join(new.folder, new.name)


def _audio(body: dict, host: Host) -> Callable[[Job], dict]:
    f = pick(body.get("file"), host, ("video", "audio"))
    size = facts(f)
    if f["kind"] == "video":
        if not size["has_sound"]:
            raise P.bad(f["shown"], "it has no sound. Pick another file.")
        first, last = _part(body, size["frames"])
        start, end = _read(f, lambda: V.sound_span(f["path"], first, last))
        note = f"the sound of frames {first} to {last} of {f['shown']}"
    else:
        start = V.finite(body.get("start") or 0, "start")
        end = size["seconds"] if body.get("end") is None else V.finite(body["end"], "end")
        if not start < end <= size["seconds"] + 0.01:
            raise Problem("bad_request", f"The part must lie inside the sound, which is {size['seconds']:g} s long, and end after it "
                          "starts.", "end")
        note = f"{start:g} to {end:g} s of {f['shown']}"

    def work(job: Job) -> dict:
        with new_file(f["name"], "sound", ".wav") as new:
            now = _read(f, lambda: V.write_wav(f["path"], f["shown"], new.part, start, end, job.check))
            job.keep()
        return new.result("audio", now, [note])
    return work


def _collage(body: dict, host: Host) -> Any:
    rows = body.get("items")
    if not isinstance(rows, list) or not 1 <= len(rows) <= collage.MAX_ITEMS or not all(isinstance(r, dict) for r in rows):
        raise Problem("bad_request", f"items must be a list of 1 to {collage.MAX_ITEMS} pictures.", "items")
    files = [pick(r.get("file"), host, ("image",), f"items[{i}].file") for i, r in enumerate(rows)]
    sizes = [facts(f) for f in files]
    layout = collage.plan(body, [(s["width"], s["height"]) for s in sizes], ASPECT_RATIOS)
    background = collage.colour(body.get("background", "#0b0b0d"))
    if body.get("plan_only") is True:
        return layout
    linear = any(s["hdr"] for s in sizes)
    depth = ("float" if any(s["depth"] == "float" for s in sizes) else "half") if linear else \
        "16" if any(s["depth"] == "16" for s in sizes) else "8"

    def work(job: Job) -> dict:
        def pictures():
            for i, f in enumerate(files):
                job.step(i, len(files) + 1)
                yield _read(f, lambda: P.read(f["path"], f["shown"]))
        sheet = collage.draw(layout, pictures(), linear, depth, background, job.check)
        with new_file("collage", f"{len(files)}", ".exr" if linear else ".png") as new:
            P.write(new.part, sheet)
            job.keep()
        notes = ["the sheet is linear light (Rec.709), because one picture is EXR or a float TIFF"] if linear else []
        return new.result("image", P.info(new_path(new), "collage"), notes, boxes=layout["boxes"])
    return work


# -- what the model sees --------------------------------------------------------------------------------------------
NOTE = "The model gets one picture with these frames in order. H3 itself gets the whole video."


def _sheet_of(cap: C.Capture, n: int) -> tuple[C.Socket, media.Reference, str]:
    C.asset(cap, n)                                     # says so when it is not there or not ready
    s, k, tag = C.shown(cap.sockets)[n]
    if s.kind == "audio":
        raise Problem("bad_request", "This is a sound, so there is nothing to see. Pick a video or a picture.", tag)
    return s, s.items[k], tag


def _cells(s: C.Socket, item: media.Reference) -> list[tuple[int, int, int, int]]:
    """Where build_contact_sheet put each frame."""
    from PIL import Image
    width, height = Image.open(io.BytesIO(item.data)).size
    count = len(item.timestamps)
    columns = media._contact_sheet_columns(count)
    rows = -(-count // columns)
    w, total = width // columns, height // rows
    gutter = 40                                         # build_contact_sheet's gutter_height
    return [(i % columns * w, i // columns * total + gutter, w, total - gutter) for i in range(count)]


def _numbers(cap: C.Capture, s: C.Socket, item: media.Reference, host: Host) -> tuple[list[int], bool]:
    """(the real frame of every sample, is that certain). frames_from_tensor and _seek_points pick the same numbers; a file
    with uneven times is looked up in its own table, because there the sampling goes by time."""
    used = s.used_frames
    told = item.timestamps
    times = media.sample_times(used / media.H3_FPS, len(told)) if len(told) > 1 else [0.0]
    want = [min(used - 1, max(0, int(round(t * media.H3_FPS)))) for t in times]
    if any(abs(a - b) > .0011 for a, b in zip(times, told)):        # not sampled by these rules
        return [min(used - 1, int(round(t * media.H3_FPS))) for t in told], False
    if cap.source != C.FILES:
        return want, True
    f = next(f for f in cap.files if f["socket"] == s.name)
    try:
        path = host.picked_file(f["name"], f["subfolder"], f["type"], f["kind"])
        t = V.table(path)
        with media.open_one_file(path) as file:
            video = file.streams.video[0]
            origin, base = float((video.start_time or 0) * video.time_base), float(video.time_base)
            points = media._seek_points(1.0, len(told), used, float(video.average_rate or 0))
        out = [next((i for i, p in enumerate(t.pts) if p * base >= origin + x), len(t.pts) - 1) for _, x in points]
        return out, True
    except Exception:  # noqa: BLE001 - the file is gone, or has no times
        return want, False


def sees(cap: C.Capture, n: int, host: Host) -> dict[str, Any]:
    s, item, tag = _sheet_of(cap, n)
    base = f"/mmx/h3_writer/capture/{cap.id}"
    from PIL import Image
    width, height = Image.open(io.BytesIO(item.data)).size
    out = {"tag": tag, "kind": s.kind, "sheet": f"{base}/asset/{n}", "sent_width": width, "sent_height": height,
           "bytes": len(item.data)}
    if s.kind == "image":
        return {**out, "columns": 1, "rows": 1, "used_frames": None, "total_frames": None, "frames": [
            {"k": 0, "label": "", "frame": None, "seconds": None, "x": 0, "y": 0, "w": width, "h": height,
             "image": f"{base}/sees/{n}/0"}], "frame_sure": True, "note": "The model gets this picture."}
    cells = _cells(s, item)
    numbers, sure = _numbers(cap, s, item, host)
    columns = media._contact_sheet_columns(len(cells))
    return {**out, "columns": columns, "rows": -(-len(cells) // columns), "used_frames": s.used_frames,
            "total_frames": s.total_frames, "frame_sure": sure, "note": NOTE,
            "frames": [{"k": k, "label": str(k + 1), "frame": numbers[k], "seconds": item.timestamps[k], "x": x, "y": y, "w": w,
                        "h": h, "image": f"{base}/sees/{n}/{k}"} for k, (x, y, w, h) in enumerate(cells)]}


def seen_frame(cap: C.Capture, n: int, k: int) -> bytes:
    from PIL import Image
    s, item, tag = _sheet_of(cap, n)
    image = Image.open(io.BytesIO(item.data))
    cells = [(0, 0, *image.size)] if s.kind == "image" else _cells(s, item)
    if not 0 <= k < len(cells):
        raise Problem("bad_request", f"{tag} has {len(cells)} frames on its sheet.", tag)
    x, y, w, h = cells[k]
    out = io.BytesIO()
    image.crop((x, y, x + w, y + h)).save(out, "PNG")
    return out.getvalue()
