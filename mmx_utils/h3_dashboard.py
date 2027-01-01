"""H3 task dashboard - read model and routes (L9.99 slices 1, 2, 6, 7, 9; design docs/research/
l999_task_dashboard_design_2026-12-08.md in the C2C workspace).

No new store: every view is derived from the job's own ``job.json`` (``mmx_utils/h3_job.py``). Reading never writes:
jobs are opened with ``recover=False`` and ``create=False`` and no method that saves is called.

What a view never contains: absolute paths (made relative to the job folder, or reduced to ``<outside>/<file>``),
secret-looking values (keys matching ``_SECRET``), the raw attempt ``inputs`` (only their names). Lists are trimmed
(history 200, retry history 100).

Routes (``register_routes``): ``GET /mmx/h3/jobs`` and ``GET /mmx/h3/jobs/{name}``; ``?since=<token>`` answers
``{"unchanged": true, "token": ...}`` when nothing changed. ``.../frame`` and ``.../ref/{i}`` send thumbnails,
``GET /mmx/h3/resources`` the machine's free memory, and ``POST .../action`` changes the job (mmx_utils/
h3_job_actions.py). An action must be sent as application/json: another web page cannot do that without this server's
permission. Loopback clients only (an SSH tunnel arrives as loopback);
``MMX_H3_DASHBOARD_REMOTE=1`` opens them to other hosts. A job name must be a plain folder name directly inside the job
root, resolved without leaving it (symlinks included).
"""
from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import os
import re
import time
from typing import Any, Callable

from . import h3_job as J
from . import h3_job_actions as A
from . import h3_job_frames as F
from . import h3_job_media as M

LOG = logging.getLogger("MiniMaxH3.Dashboard")

ROUTE_LIST = "/mmx/h3/jobs"
ROUTE_JOB = "/mmx/h3/jobs/{name}"
ROUTE_FRAME = ROUTE_JOB + "/frame"
ROUTE_REF = ROUTE_JOB + "/ref/{i}"
ROUTE_ACTION = ROUTE_JOB + "/action"
ROUTE_RESOURCES = "/mmx/h3/resources"
CHECKS_MAX = 40
HISTORY_MAX = 200
RETRY_MAX = 100
LIST_MAX = 500
_SECRET = re.compile(r"(api[_-]?key|token|secret|passw|auth|cookie|credential|bearer|session[_-]?id|totp|seed_phrase)",
                     re.I)
_ABS = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/)")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_QC_KEYS = ("verdict", "score", "reason", "reasons", "metric", "metrics", "threshold", "failed", "passed")
_REGISTERED_ON: set[int] = set()


# ── redaction ─────────────────────────────────────────────────────────────────────────────────────────────────────

def _path_id(value: str, root: str) -> str:
    """An absolute path as an id relative to the job folder, else ``<outside>/<file name>``."""
    try:
        rp, rr = os.path.realpath(value), os.path.realpath(root)
        if os.path.commonpath([rp, rr]) == rr:
            return os.path.relpath(rp, rr).replace("\\", "/")
    except ValueError:  # other drive
        pass
    return "<outside>/" + os.path.basename(value.rstrip("\\/"))


def redact(obj: Any, root: str, _depth: int = 0) -> Any:
    if _depth > 12:
        return "<deep>"
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            ks = str(k)
            if _SECRET.search(ks) and not isinstance(v, (dict, list, bool)) and v not in (None, ""):
                out[ks] = "<redacted>"
            else:
                out[ks] = redact(v, root, _depth + 1)
        return out
    if isinstance(obj, (list, tuple)):
        return [redact(v, root, _depth + 1) for v in obj]
    if isinstance(obj, str) and _ABS.match(obj):
        return _path_id(obj, root)
    if isinstance(obj, float) and obj != obj:  # NaN is not JSON
        return None
    return obj


# ── job root confinement ──────────────────────────────────────────────────────────────────────────────────────────

def job_dir(base: str, name: str) -> str:
    """The job folder for ``name`` inside ``base``; JobError for anything that is not a plain child of it."""
    name = str(name or "")
    if not _NAME.match(name) or name in (".", "..") or J.safe_name(name) != name:
        raise J.JobError(f"not a job name: {name!r}")
    rb = os.path.realpath(base)
    target = os.path.realpath(os.path.join(rb, name))
    if os.path.dirname(target) != rb:
        raise J.JobError(f"job {name!r} is outside the job folder")
    return target


def open_job(base: str, name: str) -> J.Job:
    """Read-only open: no crash recovery write, no create, no spec update."""
    root = job_dir(base, name)
    if not os.path.isfile(os.path.join(root, "job.json")):
        raise FileNotFoundError(name)
    return J.Job.open(base, name, create=False, recover=False)


# ── read model ────────────────────────────────────────────────────────────────────────────────────────────────────

def _list_row(job: J.Job) -> dict:
    s = job.summary()
    store = F.store_view(job)                                   # only for a job with the EXR store (L9.700)
    return {**({"store": store} if store else {}), "name": job.m.get("name"), "job_id": job.m.get("job_id"), "state": job.state,
            "created": job.m.get("created"), "updated": job.m.get("updated"), "segments": s["segments"],
            "by_status": s["by_status"], "next": s["next"], "auto_runs": s["auto_runs"], "token": job.state_token()}


def list_jobs(base: str) -> dict:
    """Every readable job under ``base`` (newest first) + unreadable ones as errors. ``token`` covers the list."""
    rows: list[dict] = []
    errors: list[dict] = []
    try:
        names = sorted(os.listdir(base))
    except OSError:
        names = []
    for name in names:
        if not _NAME.match(name):
            continue
        try:
            root = job_dir(base, name)
        except J.JobError:
            continue
        if not os.path.isfile(os.path.join(root, "job.json")):
            continue
        try:
            rows.append(_list_row(open_job(base, name)))
        except (J.JobError, OSError, ValueError, KeyError, TypeError) as exc:
            errors.append({"name": name, "error": redact(str(exc).replace(root, "<job>"), root)})
    rows.sort(key=lambda r: -(r.get("updated") or r.get("created") or 0))
    rows = rows[:LIST_MAX]
    token = J.fingerprint([(r["name"], r["token"]) for r in rows] + [e["name"] for e in errors])
    return {"jobs": rows, "errors": errors, "token": token}


def _qc_summary(qc: Any) -> Any:
    if not isinstance(qc, dict):
        return qc
    out = {k: qc[k] for k in _QC_KEYS if k in qc}
    if isinstance(qc.get("checks"), list):                      # H3 QC Gate: [{name, ok, value, expected | max}]
        out["checks"] = [{**{k: c.get(k) for k in ("name", "ok", "value", "expected", "max") if c.get(k) is not None},
                          **{k: c[k] for k in ("warning", "min", "message") if c.get("warning") and c.get(k) is not None}}
                         for c in qc["checks"][:CHECKS_MAX] if isinstance(c, dict)]
    return out


def _outputs_view(outputs: Any, root: str) -> Any:
    if not isinstance(outputs, dict):
        return redact(outputs, root)
    out = {}
    for k, v in outputs.items():
        if isinstance(v, dict) and "path" in v:
            out[str(k)] = {"id": redact(v.get("path"), root), "sha256": v.get("sha256"), "bytes": v.get("bytes")}
        else:
            out[str(k)] = redact(v, root)
    return out


def _attempt_view(a: dict, root: str) -> dict:
    return {"n": a.get("n"), "seed": a.get("seed"), "verdict": a.get("verdict"), "reason": a.get("reason"),
            "changes": a.get("changes"), "started": a.get("started"), "alternate": bool(a.get("alternate")),
            "inputs": sorted(str(k) for k in (a.get("inputs") or {})), "qc": redact(_qc_summary(a.get("qc")), root),
            "outputs": _outputs_view(a.get("outputs"), root)}


def _lock_view(root: str) -> dict:
    lp = os.path.join(root, "job.lock")
    held = None
    if os.path.isfile(lp):
        try:
            with open(lp, encoding="utf-8") as f:
                d = json.load(f)
            t = float(d.get("time", 0))
        except (OSError, ValueError, TypeError, AttributeError):
            d, t = {}, 0.0
        age = max(0.0, time.time() - t)
        held = {"owner": str(d.get("owner", "?")), "time": t or None, "age_s": round(age, 1),
                "stale": age > J.LOCK_STALE_S}
    return {"held": held, "stale_file": os.path.isfile(lp + ".stale")}


def job_view(job: J.Job) -> dict:
    root, m = job.root, job.m
    segs = m.get("segments") or {}
    plan = m.get("plan") or []
    seg_view: dict[str, dict] = {}
    takes: dict[str, dict] = {}
    for k, s in segs.items():
        v = {key: redact(val, root) for key, val in s.items() if key not in ("attempts", "takes")}
        v["attempts"] = [_attempt_view(a, root) for a in (s.get("attempts") or [])]
        for a in v["attempts"]:
            if str(k).isdigit() and isinstance(a["n"], int):
                a["frames"] = len(M.frame_files(root, int(k), a["n"]))
        v["takes"] = dict(s.get("takes") or {})
        seg_view[str(k)] = v
        if s.get("takes"):
            takes[str(k)] = {"take": s.get("take"), "takes": dict(s["takes"])}
    last = None
    for p in plan:
        if (segs.get(str(p.get("id"))) or {}).get("status") == "accepted":
            last = p.get("id")
    history = list(m.get("history") or [])
    recovered = [h for h in history if "interrupted" in str(h.get("reason", ""))]
    spec = m.get("spec") or {}
    bank = M.bank_view(root)
    summary = job.summary()
    summary.pop("path", None)
    store = F.store_view(job)
    return {
        **({"store": store} if store else {}),
        "name": m.get("name"), "job_id": m.get("job_id"), "state": job.state, "created": m.get("created"),
        "updated": m.get("updated"), "paused_from": m.get("paused_from"), "current": m.get("current"),
        "summary": summary,
        "history": redact(history[-HISTORY_MAX:], root), "history_total": len(history),
        "plan": redact(plan, root), "segments": seg_view,
        "retry_history": redact((m.get("retry_history") or [])[-RETRY_MAX:], root),
        "retry_total": len(m.get("retry_history") or []),
        "takes": takes, "bank": redact(bank, root), "spec": redact(spec, root),
        "fingerprints": redact(m.get("fingerprints") or {}, root),
        "checkpoint": {"last_committed": last, "lock": _lock_view(root),
                       "recovered": redact(recovered[-20:], root)},
        "outputs": _outputs_view(m.get("outputs"), root), "versions": redact(m.get("versions") or {}, root),
        "auto_runs": m.get("auto_runs", 0), "token": job.state_token(),
        "actions": A.available(job), "run": run_view(job),
    }


def run_view(job: J.Job) -> dict:
    """The server's side of the job: is a run rendering it, is one queued, can one be started from here."""
    r = A.job_runs(str(job.m.get("name")), root=job.root)
    return {"running": bool(r["running"]), "queued": r["queued"], "can_start": A.last_run(job.root) is not None}


# ── routes ────────────────────────────────────────────────────────────────────────────────────────────────────────

def _default_base() -> str | None:
    """output/h3_jobs (the Controller's folder) or None when it does not exist yet. Never creates it."""
    try:
        import folder_paths  # type: ignore[import-not-found]
    except ImportError:
        return None
    base = os.path.join(folder_paths.get_output_directory(), "h3_jobs")
    return base if os.path.isdir(base) else None


def _loopback(remote: str | None) -> bool:
    if os.environ.get("MMX_H3_DASHBOARD_REMOTE", "") == "1":
        return True
    try:
        return ipaddress.ip_address(str(remote or "").split("%")[0]).is_loopback
    except ValueError:
        return False


def _post_prompt(prompt: dict, extra: dict | None, client_id: str | None) -> str:
    """H3 Job's own POST /prompt helper, whichever way this pack was imported."""
    try:
        from ..mmx_nodes.h3_job_nodes import post_prompt
    except ImportError:
        from mmx_nodes.h3_job_nodes import post_prompt
    return post_prompt(prompt, extra, client_id=client_id)


def add_routes(routes, base_fn: Callable[[], str | None] = _default_base, post: Callable[..., str] = _post_prompt) -> None:
    """Add the routes to an aiohttp ``RouteTableDef``-like object (``routes.get(path)`` decorator)."""
    from aiohttp import web

    def _deny(request):
        if not _loopback(request.remote):
            return web.json_response({"error": "the H3 dashboard answers local clients only"}, status=403)
        return None

    @routes.get(ROUTE_LIST)
    async def _mmx_h3_jobs(request):
        if (d := _deny(request)) is not None:
            return d
        base = base_fn()
        data = list_jobs(base) if base else {"jobs": [], "errors": [], "token": J.fingerprint([])}
        if request.rel_url.query.get("since") == data["token"]:
            return web.json_response({"unchanged": True, "token": data["token"]})
        return web.json_response(data)

    @routes.get(ROUTE_JOB)
    async def _mmx_h3_job(request):
        if (d := _deny(request)) is not None:
            return d
        name = request.match_info.get("name", "")
        base = base_fn()
        if not base:
            if request.rel_url.query.get("missing") == "ok":
                return web.json_response({"missing": True})
            return web.json_response({"error": f"no job {name!r}"}, status=404)
        try:
            job = open_job(base, name)
        except J.JobError as exc:
            if "not a job name" in str(exc) or "outside" in str(exc):
                return web.json_response({"error": "not a job name"}, status=400)
            return web.json_response({"error": f"job {name!r} is unreadable"}, status=422)
        except FileNotFoundError:
            if request.rel_url.query.get("missing") == "ok":    # a node whose job has not run yet asks quietly
                return web.json_response({"missing": True})
            return web.json_response({"error": f"no job {name!r}"}, status=404)
        token = job.state_token()
        if request.rel_url.query.get("since") == token:
            return web.json_response({"unchanged": True, "token": token})
        try:
            return web.json_response(job_view(job))
        except Exception as exc:  # noqa: BLE001 - a malformed manifest must not 500 without a word
            LOG.warning("H3 dashboard view of %s failed: %s", name, exc)
            return web.json_response({"error": f"job {name!r} could not be shown"}, status=422)

    async def _picture(path: str | None, request, linear: bool = False):
        if path is None:
            return web.json_response({"error": "no such picture"}, status=404)
        try:
            width = int(request.rel_url.query.get("w", "240"))
            data = await asyncio.get_running_loop().run_in_executor(None, M.thumb, path, width, linear)
        except (OSError, ValueError):
            return web.json_response({"error": "the picture could not be read"}, status=422)
        # the page puts the frames' hash in ?v=, so a kept copy can never be out of date
        keep = "private, max-age=86400" if request.rel_url.query.get("v") else "no-store"
        return web.Response(body=data, content_type="image/jpeg", headers={"Cache-Control": keep})

    def _root(request) -> str | None:
        base = base_fn()
        try:
            root = job_dir(base, request.match_info.get("name", "")) if base else None
        except J.JobError:
            return None
        return root if root and os.path.isfile(os.path.join(root, "job.json")) else None

    @routes.get(ROUTE_FRAME)
    async def _mmx_h3_frame(request):
        if (d := _deny(request)) is not None:
            return d
        q, root = request.rel_url.query, _root(request)
        try:
            seg, attempt, i = (int(q.get(k, "")) for k in ("seg", "attempt", "i"))
        except ValueError:
            return web.json_response({"error": "seg, attempt and i must be whole numbers"}, status=400)
        files = M.frame_files(root, seg, attempt) if root and min(seg, attempt, i) >= 0 else []
        path = files[i] if i < len(files) else None
        return await _picture(path, request, path is not None and F.is_linear(os.path.dirname(path)))

    @routes.get(ROUTE_REF)
    async def _mmx_h3_ref(request):
        if (d := _deny(request)) is not None:
            return d
        root, i = _root(request), request.match_info.get("i", "")
        path = M.bank_file(root, int(i), os.path.dirname(os.path.dirname(root))) if root and i.isdigit() else None
        return await _picture(path, request)

    @routes.get(ROUTE_RESOURCES)
    async def _mmx_h3_resources(request):
        if (d := _deny(request)) is not None:
            return d
        return web.json_response(await asyncio.get_running_loop().run_in_executor(None, M.resources, base_fn()))

    @routes.post(ROUTE_ACTION)
    async def _mmx_h3_action(request):
        if (d := _deny(request)) is not None:
            return d
        if request.content_type != "application/json":
            return web.json_response({"error": "send JSON", "code": "bad_request"}, status=415)
        name, base = request.match_info.get("name", ""), base_fn()
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("not an object")
        except ValueError:
            return web.json_response({"error": "the request is not a JSON object", "code": "bad_request"}, status=400)

        def work():
            if not base:
                raise FileNotFoundError(name)
            res = A.perform(base, name, body, open_job, post)
            return {"ok": True, **res, "job": job_view(open_job(base, name))}

        try:
            return web.json_response(await asyncio.get_running_loop().run_in_executor(None, work))
        except A.ActionError as exc:
            return web.json_response({"error": str(exc), "code": exc.code}, status=exc.status)
        except FileNotFoundError:
            return web.json_response({"error": f"no job {name!r}", "code": "missing"}, status=404)
        except J.JobError as exc:
            return web.json_response({"error": redact(str(exc), base or ""), "code": "refused"}, status=400)
        except Exception as exc:  # noqa: BLE001
            LOG.exception("H3 dashboard action on %s failed", name)
            return web.json_response({"error": f"the action failed ({type(exc).__name__}) - see the server log",
                                      "code": "failed"}, status=500)


def register_routes(server) -> bool:
    """Add the routes to ``server.routes`` once per server. True when added now."""
    if server is None or id(server) in _REGISTERED_ON or getattr(server, "routes", None) is None:
        return False
    add_routes(server.routes)
    _REGISTERED_ON.add(id(server))
    return True
