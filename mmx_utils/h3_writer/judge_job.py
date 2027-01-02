"""Judge a finished clip from the writer window (ours): judging.judge as a job, on a file picked in ComfyUI's folders, with a
sentence for Refine made from what is missing."""

from __future__ import annotations

import io
import os
from typing import Any

from mmx_utils import llm_http as L

from . import fields, judging, media, picked, service
from . import jobs as jobs_
from . import judge as J
from . import options as O
from .host import Host
from .modes import WriterError
from .problems import Problem

SAMPLES = (1, 24)


class Clip:
    """A video file as judging.judge wants its frames: shape and [i]. One frame is decoded at a time; nothing is kept."""

    def __init__(self, path: str, name: str):
        try:
            total, self.rate, width, height, transfer, _ = picked._video_facts(path)
        except Exception as e:  # noqa: BLE001 - a broken or unusual file; the reason must not hold its folder
            raise Problem("file_missing", f"{name} could not be read as a video ({type(e).__name__}). Pick another file.", name,
                          "pick_file", "Pick another file") from None
        self.path, self.name, self.shape = path, name, (total, height, width, 3)
        st = os.stat(path)
        self.stamp = (st.st_size, st.st_mtime_ns)
        hdr = picked.HDR_TRANSFER.get(transfer)
        self.warnings = [f"{name} is an HDR video ({hdr}). Its frames may look flat to the judge, so colours and light can score "
                         "too low."] if hdr else []

    def __getitem__(self, i: int) -> Any:
        import numpy as np
        try:
            with media.open_one_file(self.path) as file:
                video = file.streams.video[0]
                origin = float((video.start_time or 0) * video.time_base)
                want = origin + max(0.0, (i - 0.5) / self.rate)         # half a frame early: rounding must not skip it
                file.seek(max(0, int(want / float(video.time_base))), stream=video, backward=True, any_frame=False)
                last = None
                for frame in file.decode(video):
                    last = frame
                    if frame.time is None or frame.time >= want:
                        break
                if last is None:
                    raise ValueError("no frame")
                turns = round((getattr(last, "rotation", 0) or 0) // 90) % 4
                return np.rot90(np.asarray(last.to_image(), dtype=np.float32) / 255.0, turns)
        except Exception as e:  # noqa: BLE001
            raise WriterError(f"Frame {i + 1} of {self.name} could not be read ({type(e).__name__}). Pick another file.") from None


def do_judge(body: dict, host: Host) -> dict[str, Any]:
    from . import capture as C
    from . import routes as R
    asked = body.get("request")
    if not isinstance(asked, dict):
        raise Problem("bad_request", "request must be an object.", "request")
    provider = R._provider(asked)
    if provider == L.TEMPLATE:
        raise Problem("model_cannot_see", "The template cannot look at a video. Pick a model that sees pictures.", "provider",
                      "pick_model", "Pick a model")
    prompt = fields.text(body, "prompt", fields.MAX_TEXT)
    if not prompt.strip():
        raise Problem("bad_request", "There is no prompt to compare the video with. Give the prompt that made it.", "prompt")
    samples, two = O.whole(body, "samples", *SAMPLES) or 8, body.get("two_pass", False)
    if not isinstance(two, bool):
        raise Problem("bad_request", "two_pass must be true or false.", "two_pass")
    fields.text(body, "client_id", 200)
    clip = _clip(body.get("video"), host)
    pictures = _pictures(C.get(body["capture_id"])) if body.get("capture_id") else []
    req = service.Request(**R.model_settings(asked, provider))
    to = R.settle_model(req, True, True)
    times = len(J.questions([c for c in J.split_clauses(prompt, True) if c["kind"] != J.SOUND]))
    frames = 2 * 5 + 5 if two else min(samples, clip.shape[0])
    what = f"the text and {'up to ' if two else ''}{frames + len(pictures)} picture(s)"
    R._need_consent(asked, to, what, times)
    lane = jobs_.lane_of(req) if body.get("allow_now") is True else "queue"
    graph = C.check_graph(body.get("graph") or {}, empty_ok=True)
    alone = lane == "queue" and (not graph or bool(host.missing(graph)))
    job = jobs_.create("judge", req, [], host, prompt, may_send_to=to, lane=lane, leaves=what, data={"judge": None},
                       work=lambda job, hooks, host: _work(job, hooks, clip, pictures, samples, two))
    return R.start(job, body, alone, host)


def _clip(video: Any, host: Host) -> Clip:
    if not isinstance(video, dict):
        raise Problem("bad_request", "video must be {name, subfolder, type} of a file in ComfyUI's folders.", "video")
    f = picked._entry({**video, "kind": "video", "sound": False}, 0)
    return Clip(host.picked_file(f["name"], f["subfolder"], f["type"], "video"), f["shown"])


def _pictures(cap: Any) -> list[bytes]:
    return [r.data for s in cap.sockets if s.kind == "image" and not s.keyframe for r in s.items if r.data]


def _work(job: jobs_.Job, hooks: service.Hooks, clip: Clip, pictures: list[bytes], samples: int, two: bool) -> None:
    st = os.stat(clip.path) if os.path.isfile(clip.path) else None
    if st is None or (st.st_size, st.st_mtime_ns) != clip.stamp:
        raise Problem("file_missing", f"{clip.name} changed or is gone since you pressed Judge. Pick it again.", clip.name,
                      "pick_file", "Pick another file")
    hooks.phase("reading")
    said = judging.judge(judging.JudgeRequest(job.request, job.prompt, samples, two, True), clip, [_batch(p) for p in pictures], hooks)
    with job.lock:
        job.data["judge"] = shown(said, job.prompt, clip.warnings)


def _batch(jpeg: bytes) -> Any:
    import numpy as np
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"), dtype=np.float32)[None] / 255.0


def shown(said: judging.JudgeResult, prompt: str, warnings: list[str]) -> dict[str, Any]:
    import json
    rep = json.loads(said.judge_json)
    rows = [{k: c.get(k) or "" for k in ("id", "kind", "text", "ref", "verdict", "reason")} | {"scored": bool(c.get("scored"))}
            for c in rep.get("clauses") or []]
    lost = sum(r["verdict"] == "unjudged" and r["kind"] != J.SOUND for r in rows)
    if lost and rep["status"] == "ok":
        warnings = [*warnings, f"The judge gave no answer for {lost} of {len(rows)} parts, so they are not in the score. Judge "
                               "again, or pick another model."]
    return {"status": rep["status"], "reason": rep.get("reason", ""), "score": rep.get("score"),
            "scored": sum(r["scored"] for r in rows), "stability": rep.get("stability"), "judge_model": rep.get("judge_model", ""),
            "frames_judged": rep.get("frames_judged", 0), "frames_total": rep.get("frames_total", 0), "warnings": warnings,
            "clauses": rows, "suggestion": suggestion(rows, said.prompt if rep.get("repaired_prompt_source") ==
                                                      "judge model suggestion" else "") if rep["status"] == "ok" else None}


_SAID = {"absent": "is not visible", "partial": "is only partly visible", J.UNSURE: "could not be confirmed"}


def suggestion(rows: list[dict], proposed: str) -> dict[str, Any] | None:
    """The line for the Refine box. Camera lines stay out: a few still frames do not show them."""
    weak = sorted((r for r in rows if r["verdict"] in _SAID and r["scored"]), key=lambda r: list(_SAID).index(r["verdict"]))
    if not weak:
        return None
    line, used = "Make these parts clearer and keep every other sentence.", []
    for r in weak:
        more = f' {len(used) + 1}. "{r["text"][:300]}" {_SAID[r["verdict"]]}{": " + r["reason"] if r["reason"] else ""}.'
        if len(line) + len(more) > O.TEXT_LIMITS["instruction"]:
            break
        line, used = line + more, [*used, r["id"]]
    return {"instruction": line, "clauses": used, "prompt": proposed}
