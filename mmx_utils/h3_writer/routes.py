"""HTTP routes of the floating H3 Prompt Writer window (ours). Prefix /mmx/h3_writer, JSON, every reply has "v": 1.

The routes read, plan and report. Everything that costs GPU time is a small job the page puts into ComfyUI's own queue
(capture.py, jobs.py). They answer only the ComfyUI page on this machine, take no path but a name inside ComfyUI's input,
output or temp folder, never return one, and never
return a key. Nothing here downloads.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import os
import re
import secrets
import socket
from typing import Any, Awaitable, Callable
from urllib.parse import urlsplit

from mmx_utils import llm_http as L

from . import advice, fields, jobs, ollama_life, providers, service, versions
from . import capture as C
from . import options as O
from . import picked
from .host import Host, is_ours
from .modes import ASPECT_RATIOS, WriterError, mode_for
from .options import MEDIA, OPTIONS, PROVIDERS, ROLES
from .problems import Problem, from_writer
from .providers import LOCAL

_LOG = logging.getLogger(__name__)
PREFIX = "/mmx/h3_writer"
VERSION = 1
EPOCH = secrets.token_hex(8)                    # new at every start: jobs and captures of an older one are gone
MAX_BODY = 8 * 1024 ** 2
REGISTERED: list[str] = []
KEY_VARIABLES = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY")       # never a name from the caller


# -- addresses ------------------------------------------------------------------------------------------------------
def check_address(url: str, resolve: Callable[..., Any] = socket.getaddrinfo) -> str:
    """The host of a model server's address, or a Problem. '' for a blank address (the provider's own)."""
    url = str(url or "").strip()
    if not url:
        return ""

    def no(why: str) -> Problem:
        return Problem("address_blocked", f"This server address is refused: {why}.", "base_url", "none")
    try:
        parts = urlsplit(url)
        host, port = (parts.hostname or "").lower(), parts.port
    except ValueError:
        raise no("it cannot be read") from None
    if parts.scheme not in ("http", "https") or not host:
        raise no("it must start with http:// or https:// and name a host")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise no("it must hold only a host, a port and a path")
    if host in L._LOOPBACK:
        return host
    try:
        found = {str(i[4][0]) for i in resolve(host, port or 443, type=socket.SOCK_STREAM)}
    except OSError:
        raise no(f"the name {host} is not known") from None
    for address in found:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
        ip = getattr(ip, "ipv4_mapped", None) or ip
        if L._refused_address(str(ip)) or ip.is_link_local or ip.is_multicast or ip.is_unspecified or ip.is_reserved:
            raise no("it is a network-setup or metadata address, never a model server")
        if parts.scheme == "http" and not (ip.is_loopback or ip.is_private):
            raise no("plain http is allowed only inside your own network; use https")
    return host


def sends_to(provider: str, model: str, base_url: str) -> str:
    """LOCAL or the host that gets the text and the pictures, as far as the names tell (settle_model asks the server)."""
    if provider == L.TEMPLATE:
        return LOCAL
    url = base_url or L.DEFAULTS[provider][0]
    host = L._host(url)
    if provider == L.OLLAMA or host in L._LOOPBACK or url.lower().startswith("http://"):
        if far := L.ollama_cloud(model):
            return far
    return LOCAL if host in L._LOOPBACK else host


def settle_model(req: service.Request, pictures: bool, sure: bool) -> str:
    """Fix the model before anybody is asked for consent, and say where it runs: LOCAL or the host that gets everything.
    An Ollama passes a cloud model on to another company, whichever API it is spoken to with, so its own list decides, not
    the address. A blank model becomes the first one that runs on the server (that sees, when pictures go along); the job
    then cannot pick another. The provider asks again right before it sends (providers._check_destination).
    sure: a job. A server that does not tell is an error; the preview goes on with what the names say."""
    known = sends_to(req.provider, req.model_id, req.base_url)
    if req.provider not in providers.HTTP_PROVIDERS or L.offline():
        return known
    cfg = L.BackendConfig(req.provider, req.base_url, req.model_id, req.api_key_env).resolved()
    native, own = req.provider == L.OLLAMA, L.in_own_network(cfg.base_url)
    lists = req.provider in (L.OLLAMA, L.OPENAI_COMPAT)             # the others need a name
    if not req.model_id and not lists and (own or not cfg.model):
        if sure:
            raise Problem("provider_error", f"Name the {req.provider} model to use.", "model", "pick_model", "Pick a model")
        return known
    if not own and not native:
        return known
    try:
        rows = L.ollama_rows(cfg)
        if req.model_id:
            if native and sure and L.model_key(req.model_id) not in {L.model_key(m.get("name") or "") for m in rows or []}:
                raise Problem("provider_error", f"Ollama has no model {req.model_id}.", req.model_id, "pick_model",
                              "Pick a model")
            return L.cloud_host(cfg, req.model_id, rows) or known
        listed = rows or []
        if not native:
            reply = L._request("GET", f"{cfg.base_url}/models", L._headers(cfg), None, L.PREFLIGHT_TIMEOUT, cfg.key)
            listed = reply.get("data") if isinstance(reply, dict) else None
            listed = [{"name": m.get("id")} for m in listed or [] if isinstance(m, dict)]
        names = [m["name"] for m in listed if isinstance(m.get("name"), str) and m["name"].strip()]
        here = [n for n in names if not L.cloud_host(cfg, n, rows)]
    except L.BackendError as e:
        if sure:
            raise from_writer(f"{req.provider}: {L.scrub(e.message, cfg.key)}", req.provider) from None
        return known
    if not here:
        if names:
            raise Problem("provider_error", "This server has only cloud models, which send everything to another company. "
                          "Pick one by name, or install a local model.", "model", "pick_model", "Pick a model")
        if sure:
            raise Problem("provider_error", "This server lists models without a name, so none can be used." if listed else
                          "This server has no models.", "model", "pick_model", "Pick a model")
        return known
    req.model_id = here[0]
    if native and pictures:
        req.model_id = next((m["name"] for m in rows if m.get("name") in here
                             and advice._capabilities(cfg.base_url, m)[0]), here[0])
    return known


# -- the request body shared by /assemble and /job ------------------------------------------------------------------
def _word(body: dict, key: str, default: str = "", most: int = 400) -> str:
    v = body.get(key, default)
    v = default if v is None else v
    if not isinstance(v, str):
        raise Problem("bad_request", f"{key} must be text.", key)
    if len(v) > most:
        raise Problem("too_large", f"{key} is longer than {most} characters.", key)
    return v


def read_request(body: Any, host: Host, need_brief: bool = True, sure: bool = False) -> tuple[C.Capture, service.Request, list, str]:
    """(capture, writing request, references, LOCAL or the host that gets them). sure: see settle_model."""
    if not isinstance(body, dict):
        raise Problem("bad_request", "request must be an object.", "request")
    cap = C.get(_word(body, "capture_id"))
    provider = _provider(body)
    sent = MEDIA.get(_word(body, "media", "no_audio"))
    role = _word(body, "video_role", "auto")
    if sent is None or role not in ROLES:
        raise Problem("bad_request", f"media must be one of {', '.join(MEDIA)}; video_role one of {', '.join(ROLES)}.",
                      "media" if sent is None else "video_role")
    try:
        mode = mode_for(_word(body, "mode", "Reference"))
    except WriterError as e:
        raise Problem("bad_request", e.message, "mode") from None
    refs = C.refs_of(cap, mode.key)
    role = _settle_role(cap, role, mode.key)
    brief = _word(body, "brief", most=O.TEXT_LIMITS["brief"])
    if need_brief and not brief.strip():
        raise Problem("empty_brief", "Write one line that says what should happen.", "brief")
    size = C.view(cap, host)["target"]
    seconds = body.get("seconds") if body.get("seconds") is not None else size["seconds"]
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 < seconds <= 20:
        raise Problem("bad_request", f"The prompt covers 0 to 20 seconds; this is {seconds}. Give seconds.", "seconds")
    ratio = _word(body, "ratio") or size["ratio"]
    if ratio not in ASPECT_RATIOS:
        raise Problem("bad_request", f"ratio must be one of {', '.join(ASPECT_RATIOS)}.", "ratio")
    req = service.Request(
        mode=mode.label, brief=brief, duration_seconds=float(seconds), aspect_ratio=ratio, media_to_model=sent,
        video_role=ROLES[role], trigger_line=_word(body, "trigger_line", most=O.TEXT_LIMITS["trigger_line"]),
        negative=_word(body, "negative", most=O.TEXT_LIMITS["negative"]), **model_settings(body, provider))
    pictures = sent != MEDIA["labels"] and any(r.kind != "audio" for r in refs)
    return cap, req, refs, settle_model(req, pictures, sure)


def _provider(body: dict) -> str:
    provider = PROVIDERS.get(_word(body, "provider", "ollama"))
    if provider is None:
        raise Problem("bad_request", f"provider must be one of: {', '.join(PROVIDERS)}.", "provider", "pick_model",
                      "Pick a model")
    return provider


def model_settings(body: dict, provider: str) -> dict[str, Any]:
    """The fields of service.Request that say which model is asked and how."""
    options = body.get("options") or {}
    unknown = set(options) - set(OPTIONS) if isinstance(options, dict) else {"options"}
    if unknown:
        raise Problem("bad_request", f"Unknown option: {sorted(unknown)[0]}. Known: {', '.join(OPTIONS)}.", "options")
    chosen = {k: O.option(options, k) for k in options}
    guides = O.GUIDES[chosen.pop("fetch_guides", False)]
    base_url = _word(body, "base_url").strip()
    if provider in providers.HTTP_PROVIDERS:
        check_address(base_url)
    model, key_name = _word(body, "model").strip(), _word(body, "api_key_env").strip()
    if key_name and not L.KEY_NAME.fullmatch(key_name):             # it can be the key itself: never repeat it
        raise Problem("bad_key_name", "Type the NAME of the environment variable, for example OPENAI_API_KEY, not the key "
                      "itself.", "api_key_env")
    return dict(provider=provider, model_id=model, base_url=base_url, api_key_env=key_name, downloads=guides, **chosen)


def _settle_role(cap: C.Capture, role: str, mode_key: str) -> str:
    """The role of <Video 1>. In an edit it changes the whole prompt, so an open question is asked, never guessed."""
    if role != "auto":
        C.remember_role(cap, role)
        return role
    known = C.role_of(cap)
    if known in (C.LIP_GUIDE, C.SOURCE_PLATE):
        return known
    if known == C.UNKNOWN and mode_key in ("Replacement", "V2VEdit"):
        why = next(s.role_why for s in cap.sockets if s.kind == "video")
        raise Problem("role_needed", f"Is a mouth drawn on <Video 1>, or is it the plain plate? {why[0].upper()}{why[1:]}.",
                      "<Video 1>", "pick_role", "Choose", choices=[C.LIP_GUIDE, C.SOURCE_PLATE])
    return "auto"


def _need_consent(body: dict, host: str, what: str, times: int = 1) -> None:
    if host == LOCAL or body.get("consent_host") == host:
        return
    raise Problem("consent_needed", f"This sends {what} to {host}{f', {times} times' if times > 1 else ''}.", host, "consent",
                  f"Send to {host}", host=host)


# -- the calls (plain functions; they run off the event loop) -------------------------------------------------------
def do_status(host: Host) -> dict:
    running, waiting = host.queue_items()
    job = jobs.current(host)
    held = []
    for base, tag in sorted(ollama_life.LOADED_BY_US):
        if ollama_life.loaded(base, tag, {}):
            if (base, tag) in ollama_life.LOADED_BY_US:         # else another program used it since
                held.append({"provider": "ollama", "model": tag, "base_url": base, "ours": True})
        else:
            ollama_life.LOADED_BY_US.discard((base, tag))
    return {"epoch": EPOCH, "queue": {"running": len(running), "pending": len(waiting)},
            "supports_partial_execution": host.supports_partial_execution(),
            "job": None if job is None else {"job_id": job.id, "state": job.state, "phase": job.phase}, "held": held}


def do_keys() -> dict:
    """Which of the usual key variables are set: true or false, and nothing else about them."""
    return {"keys": {name: bool(os.environ.get(name, "").strip()) for name in KEY_VARIABLES}}


def do_models(query: Any) -> dict:
    def number(key: str, least: float, most: float) -> float | None:
        text = query.get(key) or ""
        if not text:
            return None
        try:
            v = float(text)
        except ValueError:
            v = -1.0
        if not least <= v <= most:
            raise Problem("bad_request", f"{key} must be a number from {least:g} to {most:g}.", key)
        return v
    base = (query.get("base_url") or "").strip()
    check_address(base)
    return advice.report(base, number("vram_gb", 0, 2000), int(number("context", 2048, 1048576) or advice.CONTEXT))


def do_plan(body: dict, host: Host) -> dict:
    samples = O.whole(body, "video_samples", *O.VIDEO_SAMPLES) or C.VIDEO_SAMPLES
    out = C.plan(body.get("graph"), body.get("target_id"), body.get("force") is True, samples, body.get("target_mode"), host,
                 body.get("allow_no_target") is True)
    return {**out, "waiting_for": _ahead(host)}


def do_files(body: dict, host: Host) -> dict:
    size = {k: O.whole(body, k, *limits) for k, limits in O.SIZE.items()}
    return {**picked.plan(body.get("files"), size, O.whole(body, "video_samples", *O.VIDEO_SAMPLES) or C.VIDEO_SAMPLES, host),
            "waiting_for": _ahead(host)}


def _ahead(host: Host) -> dict:
    """What a job put at the front of the queue waits for now."""
    running, _ = host.queue_items()
    return {"render": bool(running), "text": "Waiting for the render that is running now; this comes next." if running else ""}


def do_assemble(body: dict, host: Host) -> dict:
    cap, req, refs, to = read_request(body, host)
    sees, hears, limit, guesses = True, False, 0, []
    if req.provider == L.OLLAMA and to == LOCAL and not L.offline():
        try:
            prov = providers.HttpProvider(service.settings_for(
                req.provider, req.model_preset, req.model_id, req.base_url, req.api_key_env, req.timeout_s, 0, req.device,
                req.dtype, req.quantization, False, req.gguf_gpu_layers, req.context_tokens, req.downloads), lambda text: None)
            sees, limit = prov.capabilities()["images"], prov._model_ctx
        except WriterError as e:
            guesses.append(f"the model was not asked what it can see ({e.message})")
    elif req.provider in (L.OPENAI_COMPAT, L.GEMINI):
        hears = True
    built, report = service.preview(req, refs, sees, hears)
    tokens = providers.message_tokens(built["messages"])
    assets = {r.ref: f"{PREFIX}/capture/{cap.id}/asset/{n}" for n, r in C.indexed_refs(cap, mode_for(req.mode).key)}
    system = next((m for m in built["messages"] if m["role"] == "system"), {"parts": []})
    user = next(m for m in built["messages"] if m["role"] == "user")
    parts = [{"type": p["type"], "tag": p.get("ref", ""), "asset": assets.get(p.get("ref", ""), ""),
              "text": p.get("text", "")} for p in user["parts"]]
    official = built["messages"] and any(line.startswith("guide: official") for line in report)
    return {"system": "\n\n".join(p["text"] for p in system["parts"]), "user": built["user_text"], "parts": parts,
            "labels_only": [r.ref for r in refs if not r.sent], "tokens_estimate": tokens,
            "context": providers.ollama_context(built["messages"], req.max_tokens, limit) if req.provider == L.OLLAMA else None,
            "guide_source": "official" if official else "built-in", "sends_to": "local" if to == LOCAL else to,
            "sends_outside": to != LOCAL, "model": req.model_id, "mode": built["input"]["mode_key"],
            "video_role": next(k for k, v in ROLES.items() if v == req.video_role),
            "uses_model": req.provider != L.TEMPLATE, "warnings": guesses + report}


def do_job(body: dict, host: Host) -> dict:
    kind = body.get("kind", "write")
    if kind not in ("write", "refine"):
        raise Problem("bad_request", "kind must be write or refine.", "kind")
    cap, req, refs, to = read_request(body.get("request"), host, need_brief=kind == "write", sure=True)
    lane, alone = check_start(body, cap, req, refs, to, host)
    prompt, instruction = (_word(body, k, most=O.TEXT_LIMITS[k]) for k in ("prompt", "instruction"))
    if kind == "refine":
        if not prompt.strip() or not instruction.strip():
            raise Problem("bad_request", "Refine needs the current prompt and an instruction.",
                          "instruction" if prompt.strip() else "prompt")
        if req.provider == L.TEMPLATE:
            raise Problem("bad_request", "The template (no LLM) cannot refine a prompt.", "provider", "pick_model",
                          "Pick a model")
        if not req.brief.strip():
            req.brief = instruction
    job = jobs.create(kind, req, refs, host, prompt, instruction, to, lane,     # 'to' is checked again before sending
                      origin=origin_of(body, cap, req))
    return start(job, body, alone, host)


def check_start(body: dict, cap: C.Capture, req: service.Request, refs: list, to: str, host: Host,
                times: int = 1) -> tuple[str, bool]:
    """(lane, runs without the user's graph). Everything that can stop a job before it exists."""
    graph = body.get("graph")
    graph = C.check_graph({} if graph is None and not cap.target["id"] else graph, empty_ok=not cap.target["id"])
    if body.get("allow_stale") is not True:
        C.require_fresh(cap, graph, host, mode_for(req.mode).key)
    _need_consent(body["request"], to, service.what_leaves(req, refs), times)
    _word(body, "client_id", most=200)
    lane = jobs.lane_of(req) if body.get("allow_now") is True else "queue"
    # a canvas with a missing node cannot run, so ComfyUI holds no results of it that our nodes alone would drop
    alone = lane == "queue" and cap.source == C.FILES and bool(host.missing(graph))
    if lane == "queue" and not alone:
        C.require_known_nodes(graph, host)
    return lane, alone


def origin_of(body: dict, cap: C.Capture, req: service.Request) -> versions.Origin:
    return versions.Origin(_word(body, "workflow", most=200), str(cap.target["id"] or "")[:200],
                           str(cap.target.get("title") or "")[:200], mode_for(req.mode).key, req.brief,
                           fields.of_request(body["request"], req))


def start(job: jobs.Job, body: dict, alone: bool, host: Host) -> dict:
    """Run it beside the render, or give the page what it puts into ComfyUI's queue."""
    if job.lane == "now":
        jobs.start_now(job, host, body.get("client_id") or "")
        return {"job_id": job.id, "lane": job.lane, "queue": None, "waiting_for": {"render": False, "text": ""}}
    queue = {**jobs.queue_of(job, host), **({"alone": True} if alone else {})}
    return {"job_id": job.id, "lane": job.lane, "queue": queue, "waiting_for": _ahead(host)}


def _prompt_id(body: dict) -> str:
    v = body.get("prompt_id")
    if not isinstance(v, str) or not 1 <= len(v) <= 64:
        raise Problem("bad_request", "prompt_id must be the id ComfyUI gave the queued prompt.", "prompt_id")
    return v


def do_capture_cancel(cap: C.Capture, host: Host) -> dict:
    where, pid, _ = C.locate(host, cap.sinks, cap.prompt_id)
    stopped = bool(pid) and (host.remove_waiting(pid, lambda item: is_ours(item, set(cap.sinks))) if where == "waiting" else
                             host.interrupt(pid) if where == "running" else False)
    if stopped:
        cap.prompt_id = pid
    return {"state": "cancelled" if stopped else C.state_of(cap, host)[0], "stopped": stopped}


def do_unload(body: dict, host: Host) -> dict:
    model, base = _word(body, "model").strip(), _word(body, "base_url").strip() or L.DEFAULTS[L.OLLAMA][0]
    if body.get("provider", "ollama") != "ollama" or not model:
        raise Problem("bad_request", "Name an Ollama model.", "model")
    check_address(base)
    base = base.rstrip("/")
    if (base, ollama_life.full_name(model)) in ollama_life.LOADED_BY_US:
        ollama_life.loaded(base, model, {})             # not ours any more when another program used it since
    if (base, ollama_life.full_name(model)) not in ollama_life.LOADED_BY_US:
        return {"released": False, "reason": "This writer did not load it, so it is left alone."}
    job = jobs.current(host)
    if job is not None and job.state == "running" and job.lane != "now":      # the now lane uses no local model
        raise Problem("queue_busy", "The model is writing a prompt now.", model, "cancel_job", "Stop it", job_id=job.id)
    said = ollama_life.release(base, model, {})
    return {"released": (base, ollama_life.full_name(model)) not in ollama_life.LOADED_BY_US, "reason": said}


# -- aiohttp --------------------------------------------------------------------------------------------------------
def _local(request: Any, host: Host) -> None:
    from mmx_utils.hdr_a29_jobs import local_request
    if not local_request(request):
        raise Problem("not_local", "The writer window answers only the ComfyUI page on this machine. From another one, open "
                      "ComfyUI through an SSH tunnel (ssh -L).")
    named = request.headers.getall("Host", [])
    if not named or not all(_own_name(h, host.listen_names()) for h in named):
        raise Problem("not_local", "The writer window answers only under localhost, 127.0.0.1, [::1] or the --listen address. "
                      f"Open ComfyUI there, not as {(named or ['a page without a name'])[0][:100]}.")
    if not all(_same_place(o, h) for o in request.headers.getall("Origin", []) for h in named):
        raise Problem("not_local", "This request comes from another web page. The writer window answers only ComfyUI's own "
                      "page.")


def _same_place(origin: str, host: str) -> bool:
    """Does the page that asks (Origin) come from this very server (Host)? ComfyUI's own test of this is off when it is
    started with --enable-cors-header."""
    try:
        page = urlsplit(origin.strip().lower())
        usual = {"http": 80, "https": 443}[page.scheme]
        here = urlsplit("//" + host.strip().lower())
        return bool(page.hostname) and (page.hostname, page.port or usual) == (here.hostname, here.port or usual)
    except (KeyError, ValueError):                                  # "null", another scheme, not readable
        return False


def _own_name(value: str, listen: list[str]) -> bool:
    """Is this Host header a name of this machine? A web page can point its own name at 127.0.0.1 (DNS rebinding); the
    browser then takes us for that page's server, but still sends the page's name here."""
    m = re.fullmatch(r"(\[[0-9a-fA-F:.]+\]|[^\s\[\]:/\\@?#]+)(?::\d{1,5})?", value.strip())
    if not m:
        return False
    name = m[1].strip("[]").lower().removesuffix(".")
    if name == "localhost" or name.endswith(".localhost"):
        return True
    names = {n.strip("[]").lower().removesuffix(".") for n in listen}
    try:
        ip = ipaddress.ip_address(name)
    except ValueError:
        return name in names
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return ip.is_loopback or str(ip) in names


async def _body(request: Any) -> dict:
    if (request.content_length or 0) > MAX_BODY:
        raise Problem("too_large", "The request is larger than 8 MB.")
    if request.content_type != "application/json":      # a plain form can come from any web page without asking first
        raise Problem("bad_request", "Send JSON (Content-Type: application/json).")
    raw = bytearray()
    async for piece in request.content.iter_chunked(1 << 16):
        raw += piece
        if len(raw) > MAX_BODY:
            raise Problem("too_large", "The request is larger than 8 MB.")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        raise Problem("bad_request", "The request is not valid JSON.") from None
    if not isinstance(data, dict):
        raise Problem("bad_request", "The request must be a JSON object.")
    return data


def add_routes(routes: Any, host: Host | None = None) -> None:
    """Add every route to an aiohttp RouteTableDef-like object."""
    from aiohttp import web
    host = host or Host()

    def reply(data: dict, status: int = 200) -> Any:
        return web.json_response({"v": VERSION, **data}, status=status, headers={"Cache-Control": "no-store"})

    def route(method: str, path: str, call: Callable[..., Awaitable[Any]]) -> None:
        async def handler(request):
            try:
                _local(request, host)
                out = await call(request)
                return out if isinstance(out, web.StreamResponse) else reply({"ok": True, **out})
            except Problem as p:
                return reply({"ok": False, "error": p.as_dict()}, p.status)
            except WriterError as e:
                p = from_writer(e.message)
                return reply({"ok": False, "error": p.as_dict()}, p.status)
            except (asyncio.CancelledError, web.HTTPException):
                raise
            except Exception as e:  # noqa: BLE001 - the page gets a sentence, the log the details
                _LOG.exception("H3 Prompt Writer window: %s %s failed", method, path)
                p = Problem("internal", f"The writer failed ({type(e).__name__}). ComfyUI's log has the details.")
                return reply({"ok": False, "error": p.as_dict()}, p.status)
        getattr(routes, method)(PREFIX + path)(handler)
        REGISTERED.append(f"{method.upper()} {PREFIX}{path}")

    async def off(fn: Callable[..., Any], *args: Any) -> Any:
        return await asyncio.get_running_loop().run_in_executor(None, fn, *args)

    async def status(request):
        return await off(do_status, host)

    async def options(request):
        return O.describe()

    async def keys(request):
        return do_keys()

    async def models(request):
        return await off(do_models, dict(request.query))

    async def plan(request):
        return await off(do_plan, await _body(request), host)

    async def files(request):
        return await off(do_files, await _body(request), host)

    async def capture(request):
        cap = C.get(request.match_info["id"])
        return {"capture_id": cap.id, **await off(C.view, cap, host)}

    async def asset(request):
        n = request.match_info["n"]
        data, mime = C.asset(C.get(request.match_info["id"]), int(n) if n.isdecimal() and len(n) < 4 else -1)
        return web.Response(body=data, content_type=mime, headers={"Cache-Control": "no-store",
                                                                   "X-Content-Type-Options": "nosniff"})

    async def capture_queued(request):
        C.get(request.match_info["id"]).prompt_id = _prompt_id(await _body(request))
        return {}

    async def capture_cancel(request):
        cap = C.get(request.match_info["id"])
        await _body(request)                            # holds nothing, but must be JSON like every POST
        return await off(do_capture_cancel, cap, host)

    async def assemble(request):
        return await off(do_assemble, await _body(request), host)

    async def job(request):
        return await off(do_job, await _body(request), host)

    async def job_queued(request):
        jobs.get(request.match_info["id"]).prompt_id = _prompt_id(await _body(request))
        return {}

    async def job_get(request):
        return await off(jobs.view, jobs.get(request.match_info["id"]), host)

    async def job_cancel(request):
        job_ = jobs.get(request.match_info["id"])
        body = await _body(request)
        pid = _prompt_id(body) if body.get("prompt_id") is not None else None
        return {"state": await off(jobs.cancel, job_, host, pid)}

    async def unload(request):
        return await off(do_unload, await _body(request), host)

    from . import core_routes
    core_routes.add(route, off, _body, host)            # versions, variants, checks, presets, judge, drafts

    for method, path, call in (
            ("get", "/status", status), ("get", "/options", options), ("get", "/keys", keys),
            ("get", "/models", models), ("post", "/capture/plan", plan), ("post", "/capture/files", files),
            ("get", "/capture/{id}", capture), ("get", "/capture/{id}/asset/{n}", asset),
            ("post", "/capture/{id}/queued", capture_queued), ("post", "/capture/{id}/cancel", capture_cancel),
            ("post", "/assemble", assemble), ("post", "/job", job), ("post", "/job/{id}/queued", job_queued),
            ("get", "/job/{id}", job_get), ("post", "/job/{id}/cancel", job_cancel), ("post", "/unload", unload)):
        route(method, path, call)
    from . import studio_routes                         # media tools, Sequence, Music 3
    studio_routes.add(route, off, _body, host)


def register_routes() -> bool:
    """Register once, if the server is up (the Suite's guarded pattern: skip quietly otherwise)."""
    if REGISTERED:
        return True
    try:
        from server import PromptServer
        routes = PromptServer.instance.routes
        routes.get, routes.post  # noqa: B018
    except Exception:  # noqa: BLE001 - tests, tools
        return False
    add_routes(routes)
    return True
