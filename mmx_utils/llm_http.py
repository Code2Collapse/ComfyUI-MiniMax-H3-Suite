"""Out-of-process LLM backends for H3 Prompt Writer v2 (C2C L8.24): Ollama, any OpenAI-compatible server (llama-server,
LM Studio, vLLM) and the OpenAI / Anthropic / Gemini APIs, over stdlib HTTP.

Rules this module keeps (design: C2C docs/research/l824_prompt_writer_v2.md):
- no native inference runtime in the ComfyUI process - a crashing server only fails the request;
- an API key travels only in a request header and is scrubbed from every error string;
- a short preflight (reachable, model present, key set) before any long request;
- bounded time: timeout per request, a fixed number of retries on 429 / 5xx / network errors.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

TEMPLATE = "template (no LLM)"
OLLAMA = "ollama"
OPENAI_COMPAT = "openai-compatible server"
ANTHROPIC = "anthropic api"
GEMINI = "gemini api"
OPENAI = "openai api"
BACKENDS: tuple[str, ...] = (TEMPLATE, OLLAMA, OPENAI_COMPAT, ANTHROPIC, GEMINI, OPENAI)

# (default base URL, default model, default key variable). A blank model means: the server's own (Ollama /
# OpenAI-compatible list their models) or "you must name one" (cloud APIs - model IDs change too often to pin here,
# except Anthropic's current flagship).
DEFAULTS: dict[str, tuple[str, str, str]] = {
    OLLAMA: ("http://127.0.0.1:11434", "", ""),
    OPENAI_COMPAT: ("http://127.0.0.1:8080/v1", "", ""),
    ANTHROPIC: ("https://api.anthropic.com/v1", "claude-opus-5-5", "ANTHROPIC_API_KEY"),
    GEMINI: ("https://generativelanguage.googleapis.com/v1beta", "", "GEMINI_API_KEY"),
    OPENAI: ("https://api.openai.com/v1", "", "OPENAI_API_KEY"),
}
OFFLINE_ENV = "MMX_PROMPT_WRITER_OFFLINE"
# L9.288 (L3 audit P1): base_url and api_key_env come from the workflow, so a shared workflow (or any client) could
# name ANY environment variable and send it to its own server. An environment key now only goes to loopback, the
# key's own service, or a host the owner lists; a named variable must look like a key. Same rule as the Director
# (mmx_nodes/director/minimax_media.py env_key_allowed), kept here so this module imports nothing heavy.
HOSTS_ENV = "MMX_PROMPT_WRITER_HOSTS"                # comma-separated extra hosts the owner trusts with env keys
_LOOPBACK = {"127.0.0.1", "localhost", "::1"}
_OFFICIAL_HOSTS = {"ANTHROPIC_API_KEY": {"api.anthropic.com"}, "OPENAI_API_KEY": {"api.openai.com"},
                   "GEMINI_API_KEY": {"generativelanguage.googleapis.com"}}


def _host(url: str) -> str:
    import urllib.parse
    try:
        return (urllib.parse.urlsplit(str(url or "")).hostname or "").lower()
    except ValueError:
        return ""


def direct_proxies(url: str) -> dict[str, None] | None:
    """`proxies=` for requests: a server on this machine is never asked for through http_proxy / ALL_PROXY (the proxy
    answers "Direct IP access is not allowed"); None = the normal environment rules."""
    return {"http": None, "https": None, "all": None} if _host(url) in _LOOPBACK else None


# Cloud metadata services hand out credentials to anyone who asks from inside the machine. base_url comes from the
# workflow, so these addresses are refused by name and again by the address the connection really reached.
_METADATA_HOSTS = {"100.100.100.200", "fd00:ec2::254"}
_REFUSED = "this address belongs to a cloud machine's metadata service or its network setup, never to a model server"


def _refused_address(address: str) -> bool:
    import ipaddress
    try:
        ip = ipaddress.ip_address(str(address).split("%", 1)[0])
    except ValueError:
        return False
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return str(ip) in _METADATA_HOSTS or (ip.version == 4 and ip.is_link_local)


class _Stop:
    """Closes one running request from another thread: a blocked read ends at once and the server sees the client leave."""

    def __init__(self):
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self.stopped = False

    def attach(self, sock: socket.socket) -> None:
        with self._lock:
            self._sock, stopped = sock, self.stopped
        if stopped:
            self.stop()

    def stop(self) -> None:
        with self._lock:
            self.stopped, sock, self._sock = True, self._sock, None
        if sock is not None:
            for end in (lambda: sock.shutdown(socket.SHUT_RDWR), sock.close):
                try:
                    end()
                except OSError:
                    pass


_THREAD = threading.local()             # .stop: the _Stop of the request this thread runs (interruptible_request)


def _connection(base: type, direct: bool):
    """base (HTTPConnection / HTTPSConnection) that checks the reached address and can be closed by the thread's _Stop."""
    stop = getattr(_THREAD, "stop", None)

    class _Connection(base):
        def connect(self):
            super().connect()
            if direct and _refused_address(self.sock.getpeername()[0]):
                self.sock.close()
                raise OSError(_REFUSED)
            if stop is not None:
                stop.attach(self.sock)
    return _Connection


class _HTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(_connection(http.client.HTTPConnection, not req.has_proxy()), req)


class _HTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        direct = not req.has_proxy() and not getattr(req, "_tunnel_host", None)
        return self.do_open(_connection(http.client.HTTPSConnection, direct), req, context=self._context)


def _open(req: urllib.request.Request, url: str, timeout: float):
    if _refused_address(_host(url)):
        raise OSError(_REFUSED)
    proxy = [urllib.request.ProxyHandler({})] if _host(url) in _LOOPBACK else []
    return urllib.request.build_opener(*proxy, _HTTPHandler(), _HTTPSHandler()).open(req, timeout=timeout)


KEY_NAME = re.compile(r"[A-Z][A-Z0-9_]*(API_KEY|_KEY|_TOKEN)")
PASTED_KEY = ("api_key_env does not look like a variable name. If you pasted a key, clear the box, save the workflow again "
              "and replace the key.")


def shown_name(var: str) -> str:
    """The name of a key variable for a message. Anything else can be a pasted key, so it is never repeated."""
    return var if KEY_NAME.fullmatch(var or "") else "(not a variable name)"


def pasted_key_note(var: str) -> str:
    """One report line when api_key_env is filled with something that is no variable name, else ''."""
    var = (var or "").strip()
    return PASTED_KEY if var and not KEY_NAME.fullmatch(var) else ""


def key_allowed(var: str, base_url: str) -> bool:
    """True when the environment variable ``var`` may be sent to ``base_url``."""
    if not KEY_NAME.fullmatch(var or ""):
        return False
    host = _host(base_url)
    if not host:
        return False
    if host in _LOOPBACK or host in _OFFICIAL_HOSTS.get(var, ()):
        return True
    extra = set()
    for env in (HOSTS_ENV, "MINIMAX_DIRECTOR_VLM_HOSTS"):
        extra |= {h.strip().lower() for h in (os.environ.get(env) or "").split(",") if h.strip()}
    return host in extra


PREFLIGHT_TIMEOUT = 3.0


class BackendError(Exception):
    """A failure the node can explain in one sentence. `retry` marks transient ones."""

    def __init__(self, message: str, retry: bool = False):
        super().__init__(message)
        self.message = message
        self.retry = retry


@dataclass
class BackendConfig:
    backend: str
    base_url: str = ""
    model: str = ""
    api_key_env: str = ""
    timeout_s: float = 90.0
    temperature: float = 0.4
    max_tokens: int = 1200
    log: list[str] = field(default_factory=list)

    def resolved(self) -> "BackendConfig":
        url, model, key_env = DEFAULTS.get(self.backend, ("", "", ""))
        return BackendConfig(self.backend, (self.base_url or url).rstrip("/"), self.model or model,
                             self.api_key_env or key_env, self.timeout_s, self.temperature, self.max_tokens, self.log)

    @property
    def key(self) -> str:
        if not self.api_key_env:
            return ""
        value = os.environ.get(self.api_key_env, "").strip()
        if value and not key_allowed(self.api_key_env, self.base_url):
            self.log.append(f"not sending {shown_name(self.api_key_env)} to {_host(self.base_url) or 'an unknown host'}: "
                            f"environment keys only go to localhost, the key's own service, or hosts listed in "
                            f"{HOSTS_ENV}")
            return ""
        return value


def offline() -> bool:
    return os.environ.get(OFFLINE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def scrub(text: str, *secrets: str) -> str:
    text = str(text)
    for s in secrets:
        if s and len(s) >= 4:
            text = text.replace(s, "***")
    return text


def _request(method: str, url: str, headers: dict[str, str], body: Any, timeout: float, secret: str,
             on_line: Callable[[bytes], None] | None = None) -> Any:
    """One JSON reply. With ``on_line`` the reply is a stream: every line goes there as it arrives, returns None."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json",
                                                                          "Accept": "application/json"})
    # Key headers are "unredirected": urllib copies only req.headers to a redirect target, so a 30x from an allowed
    # host can never carry the key to another host (2026-11-23 review of the H3 Prompt Writer node).
    for k, v in headers.items():
        req.add_unredirected_header(k, v)
    try:
        with _open(req, url, timeout) as r:
            if on_line is not None:
                for line in r:
                    on_line(line)
                return None
            raw = r.read()
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")[:300]
        except Exception:  # noqa: BLE001 - the status is what matters
            pass
        transient = e.code == 429 or e.code >= 500
        hint = {401: "the key was rejected", 403: "the key has no access", 404: "not found - check the URL / model"}
        raise BackendError(scrub(f"HTTP {e.code} from {url}: {hint.get(e.code, detail or e.reason)}", secret),
                           retry=transient) from None
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, http.client.HTTPException) as e:
        reason = getattr(e, "reason", e)
        raise BackendError(scrub(f"cannot reach {url} ({reason})", secret), retry=True) from None
    except ValueError:                  # http.client names the whole header in its text, and that can be the key
        raise BackendError(f"cannot ask {url}: the address or the key holds a character that cannot be sent") from None
    try:
        return json.loads(raw.decode("utf-8"))
    except ValueError:
        raise BackendError(f"{url} did not answer with JSON") from None


STOP_POLL = 0.25                        # seconds between two looks at ComfyUI's Stop while a request runs


def interruptible_request(check_interrupt: Callable[[], None] | None, method: str, url: str, headers: dict[str, str],
                          body: Any, timeout: float, secret: str,
                          on_line: Callable[[bytes], None] | None = None) -> Any:
    """_request, but `check_interrupt` (raises on Stop) is asked while it waits. On Stop the connection is closed, so
    the server sees the client leave, and the exception goes on. A stream (``on_line``) also ends after ``timeout``."""
    stream = {} if on_line is None else {"on_line": on_line}
    if check_interrupt is None:
        return _request(method, url, headers, body, timeout, secret, **stream)
    stop, done, box = _Stop(), threading.Event(), {}

    def work() -> None:
        _THREAD.stop = stop
        try:
            box["reply"] = _request(method, url, headers, body, timeout, secret, **stream)
        except BaseException as e:  # noqa: BLE001 - raised again in the caller's thread
            box["error"] = e
        finally:
            done.set()

    threading.Thread(target=work, name="mmx-llm-request", daemon=True).start()
    end = time.monotonic() + timeout
    try:
        while not done.wait(STOP_POLL):
            check_interrupt()
            if stream and time.monotonic() > end:
                raise BackendError(f"{url} did not finish its reply within {timeout:g} s (timed out)", retry=True)
    except BaseException:                       # comfy's InterruptProcessingException is a BaseException
        stop.stop()
        raise
    if "error" in box:
        raise box["error"]
    return box["reply"]


def _headers(cfg: BackendConfig) -> dict[str, str]:
    key = cfg.key
    if cfg.backend == ANTHROPIC:
        return {"x-api-key": key, "anthropic-version": "2023-06-01"}
    if cfg.backend == GEMINI:
        return {"x-goog-api-key": key}
    return {"Authorization": f"Bearer {key}"} if key else {}


def ollama_cloud(entry: dict[str, Any] | str) -> str:
    """The host a model of an Ollama server really runs on, or '' for the server itself. ``entry``: its name, or its row
    of /api/tags. A row names the remote host even when the model was copied to a harmless name."""
    entry = {"name": entry} if isinstance(entry, str) else entry
    if entry.get("remote_host") or entry.get("remote_model"):
        return _host(entry.get("remote_host") or "") or "ollama.com"
    last = str(entry.get("name") or "").strip().lower().rsplit("/", 1)[-1]
    return "ollama.com" if last.endswith("-cloud") or (":" in last and last.endswith("cloud")) else ""


def model_key(name: str) -> str:
    """One spelling for every way Ollama lets a model be named: MyModel = library/mymodel = mymodel:latest."""
    name = str(name or "").strip().lower().split("://", 1)[-1]
    name = name.removeprefix("registry.ollama.ai/").removeprefix("library/")
    return name if ":" in name.rsplit("/", 1)[-1] else name + ":latest"


def in_own_network(url: str) -> bool:
    """An address that an Ollama of the user can answer at: this machine, plain http, or a private address."""
    import ipaddress
    host = _host(url)
    if host in _LOOPBACK or str(url).strip().lower().startswith("http://"):
        return True
    try:
        found = {str(i[4][0]).split("%", 1)[0] for i in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)}
        return any(ipaddress.ip_address(a).is_private for a in found)
    except (OSError, ValueError, UnicodeError):
        return False


Ask = Callable[..., Any]                # (method, url, headers, body, timeout, secret) -> the JSON reply, as _request


def ollama_rows(cfg: BackendConfig, ask: Ask = _request) -> list[dict[str, Any]] | None:
    """The models an Ollama at this address lists (/api/tags), whichever API the address is used with. None: the server
    is not an Ollama. Raises BackendError when it gives no clear answer (not reachable, busy, failing).
    Known limit: a gateway that hides /api/tags (401, 403, 404) looks like another kind of server."""
    import urllib.parse
    base = cfg.base_url.rstrip("/")
    root = base if cfg.backend == OLLAMA else base.removesuffix("/v1beta").removesuffix("/v1")
    parts = urllib.parse.urlsplit(base)
    rows: list[dict[str, Any]] | None = None
    places = [root.rstrip("/")] + ([f"{parts.scheme}://{parts.netloc}"] if cfg.backend != OLLAMA else [])
    for place in dict.fromkeys(places):
        try:
            reply = ask("GET", f"{place}/api/tags", _headers(cfg), None, PREFLIGHT_TIMEOUT, cfg.key)
        except BackendError as e:
            if e.retry or cfg.backend == OLLAMA:
                raise
            continue                                                # another kind of server
        found = reply.get("models") if isinstance(reply, dict) else None
        if isinstance(found, list):
            rows = (rows or []) + [{**m, "at": place} for m in found if isinstance(m, dict)]
    return rows


def cloud_host(cfg: BackendConfig, model: str, rows: list[dict[str, Any]] | None, ask: Ask = _request) -> str:
    """The host outside that gets everything sent to ``model`` through this address, '' for the server itself.
    ``rows``: ollama_rows(cfg). A cloud name counts on its own. A name the list does not hold is asked for by name,
    because the server may know spellings this code does not."""
    if named := ollama_cloud(model):
        return named
    same = [m for m in rows or [] if model_key(m.get("name") or m.get("model") or "") == model_key(model)]
    for row in same:
        if far := ollama_cloud(row):
            return far
    for place in dict.fromkeys(m["at"] for m in rows or []) if not same else ():
        try:
            shown = ask("POST", f"{place}/api/show", _headers(cfg), {"model": model}, PREFLIGHT_TIMEOUT, cfg.key)
        except BackendError as e:
            if e.retry:
                raise
            continue                                                # it has no such model
        if isinstance(shown, dict) and (shown.get("remote_host") or shown.get("remote_model")):
            return ollama_cloud(shown)
    return ""


def runs_outside(cfg: BackendConfig, ask: Ask = _request) -> str:
    """Asked right before text or pictures leave: '' or the host outside this address that would get them. ``cfg`` must
    be resolved. Raises BackendError when an address in the user's own network does not tell."""
    if cfg.backend != OLLAMA and not in_own_network(cfg.base_url):
        return ""
    return ollama_cloud(cfg.model) or cloud_host(cfg, cfg.model, ollama_rows(cfg, ask), ask)


def preflight(cfg: BackendConfig) -> BackendConfig:
    """Fast checks before a long request. Returns the config with the model filled in; raises BackendError."""
    named = bool(cfg.model)
    cfg = cfg.resolved()
    if cfg.backend not in BACKENDS or cfg.backend == TEMPLATE:
        raise BackendError(f"unknown backend {cfg.backend!r}")
    if not cfg.base_url:
        raise BackendError("no base URL")
    secret = cfg.key
    if cfg.backend in (ANTHROPIC, GEMINI, OPENAI):
        if not cfg.api_key_env:
            raise BackendError("name the environment variable that holds the API key (api_key_env)")
        if not secret:
            raise BackendError(f"the environment variable {shown_name(cfg.api_key_env)} is not set - set it where ComfyUI "
                               f"starts")
        if not cfg.model:
            raise BackendError(f"name the {cfg.backend} model to use (model)")
    if cfg.backend == OLLAMA:
        tags = _request("GET", f"{cfg.base_url}/api/tags", {}, None, PREFLIGHT_TIMEOUT, secret)
        models = [m for m in (tags or {}).get("models") or [] if isinstance(m, dict) and isinstance(m.get("name"), str)
                  and m["name"].strip()]                            # a row without a name cannot be used
        names = [m["name"] for m in models]
        if not names:
            raise BackendError(f"Ollama at {cfg.base_url} has no models - `ollama pull <model>` first")
        if not cfg.model:
            here = [m["name"] for m in models if not ollama_cloud(m)]             # never pick one that runs elsewhere
            if not here:
                raise BackendError(f"Ollama at {cfg.base_url} has only cloud models, which send everything to another "
                                   f"company's servers - name the model to use (model)")
            cfg.model = here[0]
        elif cfg.model not in names and f"{cfg.model}:latest" not in names:
            raise BackendError(f"Ollama has no model {cfg.model!r}; it has: {', '.join(names[:8])}")
    elif cfg.backend in (OPENAI_COMPAT, OPENAI):
        listing = _request("GET", f"{cfg.base_url}/models", _headers(cfg), None, PREFLIGHT_TIMEOUT, secret)
        ids = [str(m.get("id") or "") for m in (listing or {}).get("data") or [] if isinstance(m, dict) and m.get("id")]
        if not cfg.model:
            if not ids:
                raise BackendError(f"{cfg.base_url} lists no models - name one (model)")
            try:                                                    # it can be Ollama's /v1 address
                rows = ollama_rows(cfg) if in_own_network(cfg.base_url) else None
                here = next((i for i in ids if not cloud_host(cfg, i, rows)), "")
            except BackendError as e:
                raise BackendError(f"{e.message}, so it is not known which of its models run on the server itself - name "
                                   f"the model to use (model)", e.retry) from None
            if not here:
                raise BackendError(f"{cfg.base_url} lists only cloud models - name the model to use (model)")
            cfg.model = here
        elif cfg.backend == OPENAI_COMPAT and ids and cfg.model not in ids:
            raise BackendError(f"the server has no model {cfg.model!r}; it has: {', '.join(ids[:8])}")
    elif cfg.backend == ANTHROPIC:
        _request("GET", f"{cfg.base_url}/models?limit=1", _headers(cfg), None, PREFLIGHT_TIMEOUT, secret)
    elif cfg.backend == GEMINI:
        _request("GET", f"{cfg.base_url}/models?pageSize=1", _headers(cfg), None, PREFLIGHT_TIMEOUT, secret)
    if not named and cfg.backend == ANTHROPIC and (far := runs_outside(cfg)):       # its default name, at an own server
        raise BackendError(f"{cfg.model} at {cfg.base_url} runs at {far} - name the model to use (model)")
    return cfg


def _chat_once(cfg: BackendConfig, system: str, user: str) -> str:
    secret, h, t = cfg.key, _headers(cfg), cfg.timeout_s
    if cfg.backend == OLLAMA:
        r = _request("POST", f"{cfg.base_url}/api/chat", h, {
            "model": cfg.model, "stream": False, "format": "json",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": cfg.temperature, "num_predict": cfg.max_tokens}}, t, secret)
        return str(((r or {}).get("message") or {}).get("content") or "")
    if cfg.backend in (OPENAI_COMPAT, OPENAI):
        r = _request("POST", f"{cfg.base_url}/chat/completions", h, {
            "model": cfg.model, "temperature": cfg.temperature, "max_tokens": cfg.max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}, t, secret)
        msg = (((r or {}).get("choices") or [{}])[0] or {}).get("message") or {}
        return str(msg.get("content") or "")
    if cfg.backend == ANTHROPIC:
        r = _request("POST", f"{cfg.base_url}/messages", h, {
            "model": cfg.model, "max_tokens": cfg.max_tokens, "temperature": cfg.temperature, "system": system,
            "messages": [{"role": "user", "content": user}]}, t, secret)
        return "".join(b.get("text", "") for b in (r or {}).get("content", []) if b.get("type") == "text")
    if cfg.backend == GEMINI:
        r = _request("POST", f"{cfg.base_url}/models/{cfg.model}:generateContent", h, {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": cfg.temperature, "maxOutputTokens": cfg.max_tokens,
                                 "responseMimeType": "application/json"}}, t, secret)
        cand = ((r or {}).get("candidates") or [{}])[0] or {}
        return "".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts", []))
    raise BackendError(f"unknown backend {cfg.backend!r}")


def chat(cfg: BackendConfig, system: str, user: str, retries: int = 1,
         check_interrupt: Callable[[], None] | None = None, sleep: Callable[[float], None] = time.sleep) -> str:
    """One reply. Retries transient failures `retries` times (1 s, 2 s, ...); `check_interrupt` may raise."""
    last: BackendError | None = None
    for attempt in range(max(0, int(retries)) + 1):
        if check_interrupt is not None:
            check_interrupt()
        try:
            text = _chat_once(cfg, system, user)
            if not text.strip():
                raise BackendError("the model returned an empty reply", retry=True)
            return text
        except BackendError as e:
            last = e
            cfg.log.append(f"attempt {attempt + 1}: {e.message}")
            if not e.retry or attempt == retries:
                break
            sleep(float(attempt + 1))
    raise last or BackendError("no reply")
