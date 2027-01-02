"""The window's routes for versions, variants, live checks, presets, judge and drafts (ours). Contract: API_writer_core.md.
They follow the rules of routes.py, which calls add() and brings its own checks of who asks."""

from __future__ import annotations

from typing import Any, Awaitable, Callable

from mmx_utils import llm_http as L

from . import capture as C
from . import checks, fields, jobs, judge_job, library, variants, versions
from . import options as O
from . import routes as R
from .host import Host
from .problems import Problem


def do_variants(body: dict, host: Host) -> dict[str, Any]:
    cap, req, refs, to = R.read_request(body.get("request"), host, sure=True)
    rows = variants.rows_of(body, req)
    lane, alone = R.check_start(body, cap, req, refs, to, host, times=len(rows))
    parallel = variants.at_once(body, req, len(rows))
    job = jobs.create("variants", req, refs, host, may_send_to=to, lane=lane, origin=R.origin_of(body, cap, req),
                      work=variants.work, data=variants.start_rows(rows, parallel))
    warnings = []
    if req.provider == L.ANTHROPIC and len({(r["style"], r["temperature"]) for r in rows}) < len(rows):
        warnings.append("This service takes no seed. The variants differ only by chance; give them styles to make them differ.")
    return {**R.start(job, body, alone, host), "parallel": parallel, "variants": rows, "warnings": warnings}


def do_check(body: dict) -> dict[str, Any]:
    text, role = fields.text(body, "text", fields.MAX_TEXT), fields.text(body, "video_role", 40, "auto")
    mode, seconds, teeth, tags = fields.mode_key(body.get("mode")), body.get("seconds"), body.get("teeth_in_frames"), body.get("tags")
    if role not in O.ROLES:
        raise Problem("bad_request", f"video_role must be one of {', '.join(O.ROLES)}.", "video_role")
    fields.clean({"seconds": seconds}, ("seconds",))
    if teeth is not None and not isinstance(teeth, bool):
        raise Problem("bad_request", "teeth_in_frames must be true or false.", "teeth_in_frames")
    if tags is not None and not (isinstance(tags, list) and len(tags) <= 100 and all(
            isinstance(t, str) and checks.CANONICAL.fullmatch(t) for t in tags)):
        raise Problem("bad_request", "tags must be a list like ['<Picture 1>', '<Video 1>'].", "tags")
    cap = None
    if body.get("capture_id"):
        try:
            cap = C.get(body["capture_id"])
        except Problem:                                     # typing goes on while the references are prepared again
            pass
    lips = mode in ("Replacement", "V2VEdit") and O.ROLES[role] == O.ROLES[C.LIP_GUIDE] or (
        mode in ("Replacement", "V2VEdit") and role == "auto" and cap is not None and C.role_of(cap) == C.LIP_GUIDE)
    if tags is None and cap is not None:
        tags = checks.tags_of(cap, mode)
    ask = checks.Ask(checks.settle(mode, lips), seconds, tags, lips, fields.text(body, "brief", fields.TEXTS["brief"]), teeth)
    return checks.check(text, ask, fields.text(body, "trigger_line", fields.TEXTS["trigger_line"]))


def add(route: Callable[..., None], off: Callable[..., Awaitable[Any]], read: Callable[[Any], Awaitable[dict]], host: Host) -> None:
    """route(method, path, call), off(fn, *args) off the event loop, read(request) the checked JSON body."""
    def post(path: str, fn: Callable[..., dict], *more: Any) -> None:
        async def call(request):
            ids = list(request.match_info.values())         # before the body, as fn(id, body, host)
            return await off(fn, *ids, await read(request), *more)
        route("post", path, call)

    def get(path: str, fn: Callable[..., dict]) -> None:
        async def call(request):
            return await off(fn, dict(request.query), host)
        route("get", path, call)

    async def version(request):
        return await off(lambda: versions.shown(versions.read(host, request.match_info["id"])))

    get("/versions", versions.listed)
    route("get", "/versions/{id}", version)
    post("/versions", versions.add, host)
    post("/versions/diff", versions.diff, host)
    post("/versions/pick", versions.pick, host)
    post("/versions/{id}/delete", versions.delete, host)
    post("/variants", do_variants, host)
    post("/check", do_check)
    get("/presets", lambda query, host: library.presets(host))
    post("/presets", library.add_preset, host)
    post("/presets/{id}/delete", library.delete_preset, host)
    post("/judge", judge_job.do_judge, host)
    get("/drafts/before_refine", versions.before_refine)
    get("/drafts", library.draft)
    post("/drafts", library.save_draft, host)
    post("/drafts/file", library.draft_file)
    post("/drafts/load", library.load_draft)
