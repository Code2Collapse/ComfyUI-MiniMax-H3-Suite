"""Several prompts from one brief, with other seeds or styles, as one job (ours).

Only the template and models on their maker's own servers run side by side. Any other server can sit on this GPU, so its
models write one after another, and a model we loaded stays loaded between two variants. A variant that fails does not
stop the others; what is finished stays, also after Stop.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

from mmx_utils import llm_http as L

from . import brief_json, fields, jobs, ollama_life, service, versions
from . import options as O
from .host import Host
from .modes import NotAllowedOutside
from .problems import Problem

MOST = 6
PARALLEL = (1, 4)
START_PARALLEL = 2
STYLE = 300


def rows_of(body: dict, req: service.Request) -> list[dict[str, Any]]:
    """[{n, seed, style, temperature}] from count or variants."""
    asked = body.get("variants")
    if asked is None:
        asked = [{}] * (O.whole(body, "count", 1, MOST) or 3)
    if not isinstance(asked, list) or not 1 <= len(asked) <= MOST or not all(isinstance(v, dict) for v in asked):
        raise Problem("bad_request", f"variants must be a list of 1 to {MOST} objects with seed, style or temperature.",
                      "variants")
    out: list[dict[str, Any]] = []
    for n, v in enumerate(asked):
        if set(v) - {"seed", "style", "temperature"}:
            raise Problem("bad_request", "A variant can hold only seed, style and temperature.", f"variants[{n}]")
        given = {k: x for k, x in v.items() if x is not None and k != "style"}
        seed = O.option(given, "seed") if "seed" in given else (req.seed + n) % (O.OPTIONS["seed"][2] + 1)
        row = {"n": n, "seed": seed, "style": " ".join(fields.text(v, "style", STYLE).split()),
               "temperature": O.option(given, "temperature") if "temperature" in given else req.temperature}
        same = ("style",) if req.provider == L.TEMPLATE else ("seed", "style", "temperature")
        if any(all(o[k] == row[k] for k in same) for o in out):
            raise Problem("bad_request", "The template gives the same text for every seed. Give each variant its own style, "
                          "or pick a model." if req.provider == L.TEMPLATE else
                          f"Variant {n + 1} is the same as an earlier one. Change its seed or style.", f"variants[{n}]")
        out.append(row)
    return out


def at_once(body: dict, req: service.Request, n: int) -> int:
    asked = O.whole(body, "parallel", *PARALLEL) or START_PARALLEL
    return min(asked, n) if jobs.lane_of(req) == "now" else 1


def with_style(brief: str, style: str) -> str:
    """The style as a last line, or among the look lines when the brief is a brief JSON (it must stay JSON)."""
    if not style:
        return brief
    line, obj = f"Style: {style.rstrip('.')}.", brief_json.from_text(brief)
    if obj is None:
        return f"{brief.rstrip()}\n{line}"
    look = obj.get("lighting", [])                          # a wrong type stays as it is, for the brief's own check
    return brief_json.dumps({**obj, "lighting": [*look, line] if isinstance(look, list) else look})


def request_of(req: service.Request, row: dict[str, Any], stays: bool) -> service.Request:
    return replace(req, brief=with_style(req.brief, row["style"]), seed=row["seed"], temperature=row["temperature"],
                   unload_after=req.unload_after and not stays)


def start_rows(rows: list[dict[str, Any]], parallel: int) -> dict[str, Any]:
    return {"parallel": parallel, "done_count": 0, "failed_count": 0, "variants": [
        {**r, "state": "waiting", "phase": "waiting", "text": "", "prompt": "", "error": None} for r in rows]}


def work(job: jobs.Job, hooks: service.Hooks, host: Host) -> None:
    """Job.work: fill job.data["variants"]. Raises only Stop, or the first error when nothing came out."""
    rows, parallel = job.data["variants"], job.data["parallel"]
    stop, cause = threading.Event(), []
    first: list[Exception] = []

    def look() -> None:
        """ComfyUI's Stop shows itself to one thread only, so that one tells the others."""
        if stop.is_set():
            raise host.stop_exception()
        try:
            if hooks.check_interrupt is not None:
                hooks.check_interrupt()
        except BaseException as e:
            cause.append(e)
            stop.set()
            raise

    def one(row: dict[str, Any]) -> None:
        if stop.is_set():
            return
        t0, last = time.monotonic(), row is rows[-1]
        try:
            look()
            _set(job, row, state="running", phase="loading")
            req = request_of(job.request, row, stays=parallel == 1 and not last)
            result = service.write(req, [replace(r, timestamps=list(r.timestamps)) for r in job.refs], replace(
                hooks, check_interrupt=look, phase=lambda name: _phase(job, row, name, hooks if parallel == 1 else None),
                on_text=lambda piece: _text(job, row, piece), may_stay=hooks.may_stay if last else lambda: True))
            kept = {} if job.origin is None else versions.keep(
                host, replace(job.origin, brief=req.brief, settings={**job.origin.settings, "options": {
                    **job.origin.settings.get("options", {}), "seed": row["seed"], "temperature": row["temperature"]}}),
                "variant", result, {"job_id": job.id, "n": row["n"], "style": row["style"]}, jobs.audit_view(result.audit))
            with job.lock:
                job.data["done_count"] += 1
                row.update({"version_id": "", "version_note": "", **jobs.result_view(result), **kept}, state="done",
                           phase="done", text=result.prompt, seconds=round(time.monotonic() - t0, 1))
        except Exception as e:  # noqa: BLE001 - this variant failed; the others go on
            if stop.is_set():
                return
            p = jobs.problem_of(e, job)
            with job.lock:
                first.append(p)
                job.data["failed_count"] += 1
                row.update(state="failed", phase="done", error=p.as_dict(), seconds=round(time.monotonic() - t0, 1))
            if isinstance(e, NotAllowedOutside):            # the answer is the same for the rest
                stop.set()
        except BaseException as e:  # noqa: BLE001 - Stop; raised again below, in the job's own thread
            if not cause:
                cause.append(e)
            stop.set()

    hooks.phase("writing" if parallel > 1 else "loading")
    try:
        if parallel == 1:
            for row in rows:
                one(row)
        else:
            with ThreadPoolExecutor(parallel, thread_name_prefix="mmx-writer") as pool:
                list(pool.map(one, rows))
    finally:
        _close(job, rows)
    if cause:
        raise cause[0]
    if first and not job.data["done_count"]:
        raise first[0]


def _set(job: jobs.Job, row: dict, **values: Any) -> None:
    with job.lock:
        row.update(values)


def _phase(job: jobs.Job, row: dict, name: str, hooks: service.Hooks | None) -> None:
    _set(job, row, phase=name)
    if hooks is not None:
        hooks.phase(name)


def _text(job: jobs.Job, row: dict, piece: str | None) -> None:
    with job.lock:
        row["text"] = "" if piece is None else row["text"] + piece
        if piece:
            row["phase"] = "writing"


def _close(job: jobs.Job, rows: list[dict]) -> None:
    """Mark what never ran, and drop a model that was only held for the next variant."""
    with job.lock:
        for row in rows:
            if row["state"] in jobs.OPEN:
                row.update(state="cancelled", phase="done")
    r = job.request
    if r.provider != L.OLLAMA or not r.unload_after:
        return
    base = (r.base_url or L.DEFAULTS[L.OLLAMA][0]).rstrip("/")
    if (base, ollama_life.full_name(r.model_id)) in ollama_life.LOADED_BY_US:
        ollama_life.release(base, r.model_id, {})
