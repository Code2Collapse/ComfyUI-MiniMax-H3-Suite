"""H3 job actions (L9.99 slice 7): the one place that changes a job because a PERSON asked.

``apply_action`` is what the Job Controller's ``action`` combo runs on the next queue; the H3 Jobs dashboard calls the
same function through ``perform`` (POST /mmx/h3/jobs/{name}/action, mmx_utils/h3_dashboard.py) without a queue.

Starting a run from the dashboard re-posts the last prompt that ran this job. The Controller remembers that prompt in
memory only (``remember_run``): it can hold anything typed into the workflow, so it is never written to disk and never
sent to the browser. After a server restart there is none, and the answer says so: queue the workflow once.

Original code, GPL-3.0.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Callable

from . import h3_job as J

CONTROLLER = "MiniMaxH3_JobController"
REMEMBER_MAX = 16                  # jobs whose last prompt is kept in memory
BUSY_WAIT_S = 30.0                 # a Commit writing a segment's frames holds the job for this kind of time
REASON_MAX = 500

# dashboard action -> the Controller action it runs (None: handled here)
DASHBOARD = {"pause": "pause", "resume": "resume", "cancel": "cancel", "approve": "approve held segment",
             "reject": "reject held segment", "redo": "retry segment (new seed)", "rollback": "rollback to segment",
             "choose_take": "choose take", "use_attempt": None, "alternate": None, "start": None}
# these mean the same whatever changed since the page was drawn; every other action needs the current token
_ANY_TOKEN = ("pause", "cancel", "resume", "start")
_SEGMENT = ("approve", "reject", "redo", "rollback", "choose_take", "use_attempt", "alternate")
# these would fight the run that is rendering
_NEEDS_IDLE = ("redo", "rollback", "choose_take", "use_attempt", "alternate")


class ActionError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code = status, code


# ── changing the job ──────────────────────────────────────────────────────────────────────────────────────────────

def held_segment(job: J.Job) -> int | None:
    return next((int(p["id"]) for p in job.m["plan"] if job.seg(p["id"])["status"] == "waiting review"), None)


def attempt_dir(root: str, seg: int, n: int) -> str:
    """Where H3 Job Commit keeps an attempt's frames."""
    return os.path.join(root, "segments", f"seg_{int(seg):04d}_a{int(n):02d}")


def has_frames(job: J.Job, seg: int, n: int) -> bool:
    d = attempt_dir(job.root, seg, n)
    try:
        return any(f.endswith(".png") for f in os.listdir(d))
    except OSError:
        return False


def settle(job: J.Job, *, output_changed: bool = False) -> None:
    """After segments changed by hand, put the job in the state they imply: nothing waits for review any more -> go on;
    every segment accepted -> assemble (also a finished job whose chosen take changed: its movie is out of date)."""
    held, left = held_segment(job), job.next_segment()
    if job.state == "PAUSED":
        if held is None:
            job.m["paused_from"] = "GENERATING" if left is not None else "ASSEMBLING"
            job.save()
        return
    if job.state == "WAITING_FOR_REVIEW" and held is None:
        job.transition("GENERATING", "nothing waits for review")
    if left is None and (job.state in ("GENERATING", "SEGMENT_QC") or (job.state == "COMPLETED" and output_changed)):
        if job.state == "COMPLETED":
            job.transition("GENERATING", "the movie is out of date")
        job.transition("COMMITTING", "every segment has an accepted take")
        job.transition("ASSEMBLING", "every segment accepted")


def apply_action(job: J.Job, action: str, seg_n: int, take: str, reason: str = "") -> str:
    """A user action on the job, before this run picks its segment. Returns a note."""
    if action == "pause":
        job.pause()
        return "paused"
    if action == "cancel":
        job.cancel()
        return "cancelled"
    if action == "resume":
        job.resume()
        return "resumed"
    if action in ("approve held segment", "reject held segment"):
        sid = held_segment(job)
        if sid is None:
            return "nothing is waiting for review"
        if job.state == "PAUSED":                               # deciding is going on: leave the pause first
            job.resume("a held segment was decided")
        atts = job.seg(sid)["attempts"]
        if action.startswith("approve"):
            if not atts:
                raise J.JobError(f"segment {sid} has no attempt to approve - reject it to generate it.")
            job.accept(sid, {k: v.get("path") if isinstance(v, dict) else v
                             for k, v in (atts[-1].get("outputs") or {}).items()}, note="approved by the user")
            return f"segment {sid} approved"
        job.seg(sid)["status"] = "rejected"
        if reason:                                              # said on the dashboard: kept in the retry history
            if atts:
                atts[-1]["verdict"], atts[-1]["reason"] = "rejected", reason
            job.m["retry_history"].append({"segment": sid, "time": time.time(), "reason": reason})
        job._to("GENERATING", f"segment {sid} rejected by the user" + (f": {reason}" if reason else ""))
        return f"segment {sid} rejected - generating it again"
    if action == "retry segment (new seed)":
        job.rollback(seg_n - 1 if seg_n > 0 else None)          # it and the segments continuing from it
        settle(job)
        return f"segment {seg_n} (and the segments after it) will be generated again with a new seed"
    if action == "rollback to segment":
        gone = job.rollback(seg_n)
        settle(job)
        return f"rolled back to segment {seg_n} ({len(gone)} later segment(s) superseded)"
    if action == "choose take":
        before = (job.seg(seg_n).get("take"), job.seg(seg_n)["status"])
        stale = job.choose_take(seg_n, take)
        settle(job, output_changed=before != (take, "accepted"))
        return f"segment {seg_n} uses take {take}; {len(stale)} later segment(s) to redo"
    if job.state == "PAUSED":
        job.resume("run")
    return ""


# ── the run that drives a job ─────────────────────────────────────────────────────────────────────────────────────

def _key(root: str) -> str:
    return os.path.normcase(os.path.realpath(root))


def _server() -> Any:
    return getattr(getattr(sys.modules.get("server"), "PromptServer", None), "instance", None)


def remember_run(root: str, prompt: Any, extra_pnginfo: Any, controller: str) -> None:
    """Called by the Controller in every run. ``prompt`` is core's own dict: kept by reference, copied when used."""
    if not isinstance(prompt, dict) or not controller or controller not in prompt:
        return
    st = J._process_state()
    with st.guard:
        st.last_runs.pop(_key(root), None)
        st.last_runs[_key(root)] = {"prompt": prompt, "extra": extra_pnginfo, "controller": controller,
                                    "prompt_id": getattr(_server(), "last_prompt_id", None)}
        while len(st.last_runs) > REMEMBER_MAX:
            st.last_runs.pop(next(iter(st.last_runs)))


def last_run(root: str) -> dict | None:
    return J._process_state().last_runs.get(_key(root))


def next_prompt(prompt: dict, controller: str, inputs: dict) -> dict:
    """A copy of ``prompt`` to queue again, with ``inputs`` set on its Job Controller. Core writes each node's
    fingerprint INTO the running prompt ("is_changed"); a copy that kept them would replay that run from the cache."""
    nxt = json.loads(json.dumps(prompt))
    for node in nxt.values():
        if isinstance(node, dict):
            node.pop("is_changed", None)
    nxt[controller].setdefault("inputs", {}).update(inputs)
    return nxt


def _drives(prompt: Any, name: str) -> str | None:
    """"yes" / "maybe" (its job name arrives through a link) / None: does this prompt run the job ``name``?"""
    best = None
    for node in (prompt or {}).values() if isinstance(prompt, dict) else ():
        if not isinstance(node, dict) or node.get("class_type") != CONTROLLER:
            continue
        job = (node.get("inputs") or {}).get("job", "h3_job")
        if isinstance(job, (list, tuple)):
            best = best or "maybe"
            continue
        try:
            if J.safe_name(job) == name:
                return "yes"
        except J.JobError:
            continue
    return best


def job_runs(name: str, root: str) -> dict:
    """{"running": prompt id of the run making this job now | None, "queued": how many of its runs wait, "maybe": a
    waiting or running prompt takes its job name from a link, so it could be this one}. O(queue length)."""
    out: dict[str, Any] = {"running": None, "queued": 0, "maybe": False}
    q = getattr(_server(), "prompt_queue", None)
    get = getattr(q, "get_current_queue_volatile", None) or getattr(q, "get_current_queue", None)
    if get is None:
        return out
    try:
        running, queued = get()
    except Exception:  # noqa: BLE001 - a status read must not fail an action
        return out
    known = (last_run(root) or {}).get("prompt_id")
    for item in running:
        d = _drives(item[2], name)
        if d == "yes" or (d == "maybe" and item[1] == known):
            out["running"] = item[1]
        elif d == "maybe":
            out["maybe"] = True
    for item in queued:
        d = _drives(item[2], name)
        if d == "yes":
            out["queued"] += 1
        elif d == "maybe":
            out["maybe"] = True
    return out


def interrupt(prompt_id: str) -> bool:
    """Stop the prompt ``prompt_id`` if it is the one running, the way core's POST /interrupt does."""
    q = getattr(_server(), "prompt_queue", None)
    if q is None or not prompt_id:
        return False
    fn = getattr(q, "interrupt_if_running", None)
    if fn is not None:
        return bool(fn(prompt_id))
    if any(item[1] == prompt_id for item in q.get_current_queue()[0]):
        import nodes  # type: ignore[import-not-found]
        nodes.interrupt_processing()
        return True
    return False


# ── what the dashboard may offer ──────────────────────────────────────────────────────────────────────────────────

def available(job: J.Job) -> dict:
    """Which actions make sense now. ``segments``: per segment id; ``{"use_attempt": [n, ...]}`` are attempts whose
    frames were kept and that are not the chosen take."""
    st, held = job.state, held_segment(job)
    live = st != "CANCELLED"
    out: dict[str, Any] = {"pause": st not in J.STOPPED and st != "CREATED", "resume": st in ("PAUSED", "FAILED"),
                           "cancel": st not in J.TERMINAL,
                           "start": st not in J.STOPPED and bool(job.m["plan"]), "held": held, "segments": {}}
    if not live:
        return out
    for p in job.m["plan"]:
        sid = int(p["id"])
        s = job.seg(sid)
        if not s["attempts"]:
            continue
        a: dict[str, Any] = {"redo": s["status"] != "waiting review"}
        if sid == held:
            a["reject"] = True
            a["approve"] = has_frames(job, sid, s["attempts"][-1]["n"])
        chosen = s["takes"].get(s.get("take")) if s["status"] == "accepted" else None
        usable = [x["n"] for x in s["attempts"] if x["n"] != chosen and has_frames(job, sid, x["n"])
                  and not (sid == held and x is s["attempts"][-1])]
        if usable and s["status"] != "generating":
            a["use_attempt"] = usable
        if s["status"] == "accepted" and st not in ("PAUSED", "FAILED"):    # its run would resume the job
            a["alternate"] = True
        out["segments"][str(sid)] = a
    return out


# ── the dashboard's entry point ───────────────────────────────────────────────────────────────────────────────────

def _int(body: dict, key: str) -> int:
    v = body.get(key)
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise ActionError(400, "bad_request", f"'{key}' must be a whole number.")
    return v


def perform(base: str, name: str, body: dict, open_job: Callable[[str, str], J.Job],
            post: Callable[..., str], wait_s: float = BUSY_WAIT_S) -> dict:
    """Run one dashboard action. ``post(prompt, extra_pnginfo, client_id)`` queues a run. Returns {note, queued,
    interrupted}; raises ActionError (an HTTP status + a sentence for the person)."""
    action = str(body.get("action") or "")
    if action not in DASHBOARD:
        raise ActionError(400, "bad_request", f"unknown action {action!r}")
    seg = _int(body, "segment") if action in _SEGMENT else 0
    take = str(body.get("take") or "").strip()[:80]
    reason = " ".join(str(body.get("reason") or "").split())[:REASON_MAX]
    root = open_job(base, name).root
    queued = None
    interrupted = False
    try:
        with J.exclusive(root, wait_s):
            job = open_job(base, name)                          # read again: nobody else writes while we hold it
            if action not in _ANY_TOKEN and body.get("token") != job.state_token():
                raise ActionError(409, "changed", "The job changed since this page was drawn. It is refreshed now - "
                                                  "look again and repeat the action if you still want it.")
            runs = job_runs(name, root)
            if action in _NEEDS_IDLE and runs["running"]:
                raise ActionError(409, "running", "A segment of this job is rendering. Pause the job and wait for the "
                                                  "segment to finish, then do this.")
            may = available(job)
            note, start, override = _change(job, action, seg, take, reason, body, may, runs)
            if action == "cancel" and body.get("now") and runs["running"]:
                interrupted = interrupt(runs["running"])
                for s in list(job.m["segments"].values()):
                    if s["status"] in ("generating", "qc"):
                        job.fail(int(s["id"]), "cancelled by the user while it rendered")
                note = "cancelled; the running render was stopped" if interrupted else "cancelled"
            elif action in ("pause", "cancel") and runs["running"]:
                note += " - the segment being rendered finishes first and is kept"
            if start:
                started, queued = _start(job, runs, override, body, post)
                note = "; ".join(x for x in (note, started) if x)
    except J.JobBusy as exc:
        raise ActionError(409, "busy", "The job is writing a segment or its movie to disk. Try again in a moment.") \
            from exc
    except J.JobError as exc:
        raise ActionError(409, "refused", str(exc)) from exc
    return {"note": note, "queued": queued, "interrupted": interrupted}


def _change(job: J.Job, action: str, seg: int, take: str, reason: str, body: dict, may: dict, runs: dict):
    """(note, queue a run?, Controller inputs for it)"""
    start, override = bool(body.get("start")), {}
    mine = may["segments"].get(str(seg), {})
    if action in ("pause", "resume", "cancel", "start") and not may[action]:
        raise J.JobError(f"the job is {job.state}: it cannot {action}.")
    if action in ("approve", "reject"):
        if may["held"] != seg:
            raise J.JobError(f"segment {seg} is not waiting for review.")
        if action == "approve" and not mine.get("approve"):
            raise J.JobError(f"segment {seg}'s frames were not kept, so there is nothing to accept - reject it and it "
                             "is generated again.")
    elif action in ("redo", "alternate") and not mine.get(action):
        raise J.JobError(f"segment {seg} is {job.seg(seg)['status']}: that is not possible now.")
    if action == "start":
        return "", True, override
    if action == "alternate":
        # the run itself records it; nothing changes until then
        return "", True, {"action": "generate alternate take", "action_segment": seg, "action_take": take}
    if action == "use_attempt":
        n = _int(body, "attempt")
        if n not in mine.get("use_attempt", []):
            raise J.JobError(f"attempt {n} of segment {seg} has no kept frames, or is already the one in use.")
        take = next((t for t, x in job.seg(seg)["takes"].items() if x == n), "")
        if not take:
            take = f"take{n}"
            job.branch(seg, take, attempt=n)
        action = "choose_take"
    if action in ("pause", "cancel"):
        start = False
    return apply_action(job, DASHBOARD[action], seg, take, reason), start, override


def _start(job: J.Job, runs: dict, override: dict, body: dict, post: Callable[..., str]) -> tuple[str, str | None]:
    """Queue the next run, unless one is already on its way (two runs would render the same segment twice)."""
    if not override:
        if runs["running"] or runs["queued"]:
            return "its run is already in the queue and goes on by itself", None
        if job.state in J.STOPPED:
            return "", None
    if runs["maybe"]:
        return "not started: a queued workflow takes its job name from a link and may be this job", None
    run = last_run(job.root)
    if run is None:
        if override:
            raise ActionError(409, "no_run", "This server has not run the job since it started, so it does not know "
                                             "its workflow. Open the workflow and queue it once.")
        return "this server has not run the job since it started: open its workflow and queue it to go on", None
    inputs = {"action": "run", **override}
    extra = {k: v for k, v in dict(run["extra"] or {}).items() if k != "h3_auto_token"}    # a person started this one
    try:
        pid = post(next_prompt(run["prompt"], run["controller"], inputs), extra, body.get("client_id"))
    except Exception as exc:  # noqa: BLE001 - said to the person, never retried in a loop
        return f"the next run could not be queued ({type(exc).__name__}) - queue the workflow yourself", None
    return "the next run is queued", pid or None
