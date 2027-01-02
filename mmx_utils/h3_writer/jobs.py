"""Write and Refine for the writer window (ours): small jobs that run inside ComfyUI's queue, one after the other, or at
once when no model can run on this machine.

    create(kind, request, refs, ...) -> Job     a route; nothing runs yet, queue_of(job) is what the page queues
    run(window_job, ...)                        the Writer node, when the queue reaches the job
    start_now(job, host, client)                the "now" lane: run() in a thread of its own, while a render goes on

The queue keeps writing and rendering apart: a job waits for the running render and the next render waits for the job.
Stop sets a flag only this job looks at, so it can never stop a render. A failed job is reported to the window and does
not raise, because the page has no node to show an error on.
"""

from __future__ import annotations

import copy
import logging
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from mmx_utils import llm_http as L

from . import capture as C
from . import media, service, versions
from .host import Host, ending, is_ours, locate
from .modes import NotAllowedOutside, WriterError
from .problems import Problem, from_writer
from .providers import LOCAL, TEMPLATE

_LOG = logging.getLogger(__name__)
EVENT = "mmx.h3_writer.job"
MAX_JOBS = 20
SEND_EVERY = 0.2                    # seconds between two messages of live text
UNQUEUED_SECONDS = 60.0             # a job the page never queued stops blocking the next one after this time
OPEN = ("waiting", "running")


@dataclass
class Job:
    id: str
    kind: str                       # write | refine | variants | judge | sequence | music
    request: service.Request
    refs: list[media.Reference]
    prompt: str = ""
    instruction: str = ""
    may_send_to: str = LOCAL        # or the host the user said yes to
    lane: str = "queue"             # or "now": not in ComfyUI's queue
    state: str = "waiting"          # waiting | running | done | failed | cancelled
    phase: str = "queued"
    text: str = ""
    seq: int = 0
    result: service.Result | None = None
    error: Problem | None = None
    prompt_id: str | None = None
    was_queued: bool = False
    created: float = field(default_factory=time.monotonic)
    started: float | None = None
    ended: float | None = None
    extra: dict = field(default_factory=dict)       # more keys for view()
    stop: threading.Event = field(default_factory=threading.Event)
    lock: Any = field(default_factory=threading.RLock)
    work: Any = None                # work(job, hooks, host) instead of write / refine: fills data (variants, judge) and
                                    # returns None, or returns a service.Result (sequence, music)
    data: dict = field(default_factory=dict)                    # more keys for the reply, changed only under the lock
    leaves: str = ""                # what goes to may_send_to, in words ('' = as write() sends it)
    origin: versions.Origin | None = None                       # where its version belongs

    @property
    def outputs(self) -> list[str]:
        return [f"mmxw_{self.id[:8]}_job_out"]

    def finish(self, state: str, error: Problem | None = None) -> None:
        with self.lock:
            if self.state in OPEN:
                self.state, self.error, self.ended = state, error, time.monotonic()


_LOCK = threading.RLock()
_JOBS: dict[str, Job] = {}


def get(job_id: str) -> Job:
    with _LOCK:
        job = _JOBS.get(job_id) if re.fullmatch(r"[0-9a-f]{32}", str(job_id or "")) else None
    if job is None:
        raise Problem("unknown_job", "This job is not known (ComfyUI was restarted, or it is long done).", "", "retry",
                      "Write again")
    return job


def current(host: Host) -> Job | None:
    """The job that is waiting or running, if any."""
    with _LOCK:
        jobs = list(_JOBS.values())
    for job in jobs:
        refresh(job, host)
    return next((j for j in reversed(jobs) if j.state in OPEN), None)


def create(kind: str, request: service.Request, refs: list[media.Reference], host: Host, prompt: str = "",
           instruction: str = "", may_send_to: str = LOCAL, lane: str = "queue", **more: Any) -> Job:
    with _LOCK:
        busy = current(host)
        if busy is not None:
            raise Problem("queue_busy", "A prompt is already being written.", "", "cancel_job", "Stop it", job_id=busy.id)
        job = Job(secrets.token_hex(16), kind, request, refs, prompt, instruction, may_send_to, lane, **more)
        _JOBS[job.id] = job
        while len(_JOBS) > MAX_JOBS:
            del _JOBS[next(iter(_JOBS))]
    return job


def lane_of(req: service.Request) -> str:
    """'now' only for writing that uses no model, or a model on its maker's own servers. Every other server can be on this
    GPU, whatever its name or address looks like, so it waits for the render."""
    if req.provider == TEMPLATE:
        return "now"
    if req.provider not in (L.OPENAI, L.ANTHROPIC, L.GEMINI):
        return "queue"
    own = L.DEFAULTS[req.provider][0]
    url = req.base_url or own
    return "now" if url.lower().startswith("https://") and L._host(url) == L._host(own) else "queue"


def start_now(job: Job, host: Host, client: str | None) -> None:
    """Run the job beside a render. ComfyUI's Stop is not looked at here: asking for it clears it, and the render would
    never see it. ComfyUI's models are not touched either."""
    try:
        if job.lane != "now" or lane_of(job.request) != "now":
            raise Problem("internal", "This job must run in ComfyUI's queue.")
        job.request.free_vram_first = False
        threading.Thread(target=run, args=(f"w1:{job.id}:job", None, None, None, host, client), name="mmx-writer",
                         daemon=True).start()
    except Exception as e:                          # not started: it must not block the next one
        job.finish("failed", e if isinstance(e, Problem) else Problem("internal", "The writing job could not be started."))
        raise


def queue_of(job: Job, host: Host) -> dict:
    nodes: dict[str, dict] = {}
    C.add_sink(nodes, job.id, "job", {**host.writer_defaults(), "task": C.WINDOW_TASK})
    return C.queue_of(nodes)


def refresh(job: Job, host: Host) -> int:
    """Bring an open job in line with ComfyUI's queue. Returns how many prompts run before it."""
    if job.state != "waiting" or job.lane == "now":
        return 0
    where, job.prompt_id, before = locate(host, job.outputs, job.prompt_id)
    if where != "gone":
        job.was_queued = True
        return before
    if job.state != "waiting":                      # it started and ended while we looked
        return 0
    if job.prompt_id or job.was_queued:
        how, message = ending(host, job.prompt_id)
        job.finish("cancelled" if how == "cancelled" else "failed",
                   Problem("cancelled" if how == "cancelled" else "graph_failed", message or "ComfyUI did not run it.", "",
                           "retry", "Write again"))
    elif time.monotonic() - job.created > UNQUEUED_SECONDS:
        job.finish("cancelled", Problem("cancelled", "The page never put this job into ComfyUI's queue.", "", "retry",
                                        "Write again"))
    return 0


def view(job: Job, host: Host) -> dict[str, Any]:
    """The reply of GET /job/{id}."""
    before = refresh(job, host)
    with job.lock:
        end = job.ended or time.monotonic()
        out: dict[str, Any] = {
            "job_id": job.id, "kind": job.kind, "lane": job.lane, "state": job.state, "phase": job.phase,
            "seq": job.seq, "seconds": round(end - (job.started or job.created), 1), "text": job.text, "prompt": "",
            "negative": "", "brief_json": "", "report": "", "audit": None, "repaired": False, "usage": {},
            "error": job.error.as_dict() if job.error else None}
        if job.state == "waiting":
            out["runs_after"] = before
        if job.result is not None:
            out.update(result_view(job.result))
        out.update(copy.deepcopy(job.data))
        if job.extra:
            out.update(copy.deepcopy(job.extra), audit=None)                    # sequence, music: checks of their own
    return out


def result_view(r: service.Result) -> dict:
    return dict(prompt=r.prompt, negative=r.negative, report=r.report, repaired=r.repaired, usage=r.usage,
                brief_json=r.brief_json, audit=audit_view(r.audit), **box_text(r.prompt))


def audit_view(audit: dict) -> dict:
    from .repair import audit_failures
    return {"pass": bool(audit.get("official_format_pass")), "failures": audit_failures(audit),
            "warnings": [str(w) for w in audit.get("quality_warnings") or []]}


def box_text(prompt: str) -> dict:
    """ComfyUI's page rewrites text in a box with dynamic prompts before it queues: {a|b} becomes one of the two, and
    everything after // or between /* */ is dropped. ``prompt_for_dynamic_box`` survives that unchanged, except that // and
    /* get a space, because the page has no way to escape them."""
    safe = re.sub(r"(?<!\\)([{}])", r"\\\1", prompt)
    spaced = re.sub(r"/(?=[/*])", "/ ", safe)
    changes = []
    if safe != prompt:
        changes.append("the braces are written as \\{ and \\}, else ComfyUI would read them as a choice")
    if spaced != safe:
        changes.append("// and /* got a space, else ComfyUI would drop the text after them")
    return {"prompt_for_dynamic_box": spaced, "dynamic_box_note": "; ".join(changes)}


def _holds(item: Any, job: Job) -> bool:
    """This queue entry is the job: its graph holds the job's own node, and it runs nothing else."""
    try:
        return bool(item[4]) and set(item[4]) <= set(job.outputs) and any(
            n["inputs"].get("window_job") == f"w1:{job.id}:job" for n in item[2].values())
    except (IndexError, TypeError, KeyError, AttributeError):
        return False


def stopped_by_user() -> Problem:
    return Problem("cancelled", "You stopped it.", "", "retry", "Write again")


def cancel(job: Job, host: Host, prompt_id: str | None = None) -> str:
    """Stops this job only. A waiting one leaves the queue; a running one sees the flag within a quarter second.
    prompt_id: what the page got from ComfyUI, when it could not tell it before. It is believed only when that queue
    entry really is this job; it also clears an entry that arrived after the job was given up."""
    job.stop.set()
    if job.lane == "now":                           # no queue entry to look for; run() finds the flag
        if job.state == "waiting":
            job.finish("cancelled", stopped_by_user())
        return "cancelled" if job.state in OPEN else job.state
    if prompt_id and any(i[1] == prompt_id and _holds(i, job) for i in host.queue_items()[1]):
        job.prompt_id = prompt_id
        host.remove_waiting(prompt_id, lambda item: _holds(item, job))
    if job.state == "waiting":
        where, pid, _ = locate(host, job.outputs, job.prompt_id)
        if where == "waiting" and pid:
            host.remove_waiting(pid, lambda item: is_ours(item, set(job.outputs)))
        # taken from the queue in this moment? then run() finds the flag and stops at once
        job.finish("cancelled", stopped_by_user())
    return "cancelled" if job.state in OPEN else job.state


# -- inside ComfyUI's queue -----------------------------------------------------------------------------------------
class _Live:
    """The text while it is written: kept for GET /job/{id} and sent to the page that queued the job."""

    def __init__(self, job: Job, host: Host, client: str | None):
        self.job, self.host, self.client = job, host, client
        self.pending, self.reset, self.sent_at = "", True, 0.0

    def phase(self, name: str) -> None:
        with self.job.lock:
            if self.job.phase == name:
                return
            self.job.phase = name
        self.send()

    def text(self, piece: str | None) -> None:
        with self.job.lock:
            if piece is None:
                self.job.text, self.pending, self.reset = "", "", True
                return
            self.job.text += piece
            self.pending += piece
            first = self.job.phase in ("loading", "reading", "making_room")
        if first:
            self.phase("writing")
        elif time.monotonic() - self.sent_at >= SEND_EVERY:
            self.send()

    def send(self, done: bool = False) -> None:
        with self.job.lock:
            self.job.seq += 1
            data = {"job_id": self.job.id, "seq": self.job.seq, "phase": self.job.phase, "delta": self.pending,
                    "reset": self.reset, "done": done, "state": self.job.state}
            self.pending, self.reset, self.sent_at = "", False, time.monotonic()
        self.host.send(EVENT, data, self.client)


def problem_of(e: Exception, job: Job) -> Problem:
    """What the window shows when a model call failed; also logs it."""
    if isinstance(e, Problem):
        return e
    if not isinstance(e, WriterError):
        _LOG.error("H3 Prompt Writer window: the job failed", exc_info=e)
        return Problem("internal", f"The writer failed ({type(e).__name__}). ComfyUI's log has the details.", "", "retry",
                       "Try again")
    _LOG.warning("H3 Prompt Writer window: %s", e.message)
    if isinstance(e, NotAllowedOutside):
        ask = f"{e.message} Sending it now sends {job.leaves or service.what_leaves(job.request, job.refs)} to {e.host}."
        return Problem("consent_needed", ask, e.host, "consent", f"Send to {e.host}", host=e.host)
    return from_writer(e.message, job.request.provider)


def run(window_job: str, check_interrupt=None, node_id: str | None = None, open_provider=None,
        host: Host | None = None, client: str | None = None) -> str:
    """Returns the line for the node's report. Raises only ComfyUI's own Stop; the window's Stop ends the job normally,
    so the queue does not show a stopped job as failed (the job's queue entry holds nothing else to run).
    client: the page that gets the live text of a "now" job; for a queued one ComfyUI knows it."""
    host = host or Host()
    job_id, _ = C.parse_job(window_job)
    try:
        job = get(job_id)
    except Problem:
        raise WriterError("This writing job is not known any more (ComfyUI was restarted). Press Write again in the "
                          "window.") from None

    window_stop: list[BaseException] = []

    def look() -> None:
        if job.stop.is_set():
            window_stop.append(host.stop_exception())
            raise window_stop[-1]
        if check_interrupt is not None:
            check_interrupt()
    with job.lock:
        if job.state != "waiting":
            return f"window job: {job.state}"
        job.state, job.started = "running", time.monotonic()
    live = _Live(job, host, client if job.lane == "now" else host.client())     # else the text goes to the render's page
    hooks = service.Hooks(look, node_id, open_provider or service.open_provider, live.phase, live.text,
                          job.may_send_to, lambda: not host.queue_items()[1])
    try:
        look()
        if job.work is not None:
            result = job.work(job, hooks, host)
        elif job.kind == "refine":
            result = service.refine(job.request, job.refs, job.prompt, job.instruction, hooks)
        else:
            result = service.write(job.request, job.refs, hooks)
        if result is not None and job.origin is not None:
            source = {"instruction": job.instruction, "before": job.prompt} if job.kind == "refine" else {}
            kept = versions.keep(host, job.origin, job.kind, result, source, audit_view(result.audit))
            with job.lock:
                job.data.update(kept)
        with job.lock:
            job.result, job.phase = result, "done"
        job.finish("done")
        return "window job: done"
    except Exception as e:  # noqa: BLE001 - the window shows it; the log keeps the details
        job.finish("failed", problem_of(e, job))
        return "window job: " + (e.message if isinstance(e, WriterError) else "failed")
    except BaseException as e:                      # a Stop: the window's own, or ComfyUI's
        job.finish("cancelled", stopped_by_user())
        if any(e is w for w in window_stop):
            return "window job: cancelled"
        raise
    finally:
        live.send(done=True)
