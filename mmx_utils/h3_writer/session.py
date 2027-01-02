"""One prompt model for several questions (ours): what Sequence and Music 3 share with Write.

    model_request(data, host)       the provider part of a request, checked like POST /job checks it
    begin(...)                      a writing job in the same queue, with the same consent, as POST /job
    Model(job, hooks)               opens the model once, asks it several times, releases it at the end
"""

from __future__ import annotations

from typing import Any, Callable

from mmx_utils import llm_http as L

from . import capture as C
from . import downloads as dl
from . import jobs, media, pipeline, service
from . import options as O
from .host import Host
from .modes import NotAllowedOutside, WriterError
from .problems import Problem


def model_request(data: Any, host: Host, refs: list[media.Reference] = ()) -> tuple[service.Request, str]:
    """(writing request without a brief, LOCAL or the host that gets everything)."""
    from . import routes as R
    if not isinstance(data, dict):
        raise Problem("bad_request", "request must be an object.", "request")
    provider = O.PROVIDERS.get(R._word(data, "provider", "ollama"))
    if provider is None or provider == L.TEMPLATE:
        raise Problem("bad_request", "This needs a model; the template cannot write it. Pick a model." if provider else
                      f"provider must be one of: {', '.join(O.PROVIDERS)}.", "provider", "pick_model", "Pick a model")
    sent = O.MEDIA.get(R._word(data, "media", "no_audio"))
    if sent is None:
        raise Problem("bad_request", f"media must be one of {', '.join(O.MEDIA)}.", "media")
    options = data.get("options") or {}
    unknown = set(options) - set(O.OPTIONS) if isinstance(options, dict) else {"options"}
    if unknown:
        raise Problem("bad_request", f"Unknown option: {sorted(unknown)[0]}. Known: {', '.join(O.OPTIONS)}.", "options")
    chosen = {k: O.option(options, k) for k in options}
    guides = O.GUIDES[chosen.pop("fetch_guides", False)]
    base_url = R._word(data, "base_url").strip()
    R.check_address(base_url)
    key_name = R._word(data, "api_key_env").strip()
    if key_name and not L.KEY_NAME.fullmatch(key_name):             # it can be the key itself: never repeat it
        raise Problem("bad_key_name", "Type the NAME of the environment variable, for example OPENAI_API_KEY, not the key "
                      "itself.", "api_key_env")
    req = service.Request(provider=provider, model_id=R._word(data, "model").strip(), base_url=base_url, api_key_env=key_name,
                          media_to_model=sent, downloads=guides, **chosen)
    pictures = sent != O.MEDIA["labels"] and any(r.kind != "audio" for r in refs)
    return req, R.settle_model(req, pictures, sure=True)


def begin(kind: str, work: Callable, req: service.Request, refs: list, to: str, body: dict, host: Host, extra: dict,
          cap: C.Capture | None = None) -> dict:
    """The second half of POST /job. cap None: nothing was taken from a graph."""
    from . import routes as R
    R._need_consent(body["request"], to, service.what_leaves(req, refs))
    graph, free = body.get("graph"), cap is None or not cap.target["id"]
    graph = C.check_graph({} if graph is None and free else graph, empty_ok=free)
    if cap is not None and body.get("allow_stale") is not True:
        C.require_fresh(cap, graph, host, "Reference")
    lane = jobs.lane_of(req) if body.get("allow_now") is True else "queue"
    alone = lane == "queue" and (cap is None or cap.source == C.FILES) and bool(host.missing(graph))
    if lane == "queue" and not alone:
        C.require_known_nodes(graph, host)
    client = R._word(body, "client_id", most=200)
    job = jobs.create(kind, req, refs, host, may_send_to=to, lane=lane)
    job.work, job.extra = (lambda job, hooks, host: work(job, hooks)), extra
    if lane == "now":
        jobs.start_now(job, host, client)
        return {"job_id": job.id, "lane": lane, "queue": None, "waiting_for": {"render": False, "text": ""}}
    return {"job_id": job.id, "lane": lane, "queue": {**jobs.queue_of(job, host), **({"alone": True} if alone else {})},
            "waiting_for": R._ahead(host)}


class Model:
    """with Model(job, hooks) as model: model.ask(messages). Like service.write: room first, release at the end, no key in
    any message."""

    def __init__(self, job: jobs.Job, hooks: service.Hooks):
        self.req, self.refs, self.hooks = job.request, job.refs, hooks
        self.report: list[str] = []
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}
        self.prov, self.secret = None, ""

    def __enter__(self) -> "Model":
        try:
            self._open()
        except BaseException as e:
            self.__exit__(type(e), e, None)
            raise
        return self

    def _open(self) -> None:
        r, h = self.req, self.hooks
        if L.offline():
            raise WriterError(f"{L.OFFLINE_ENV} is set (no network): {r.provider} is not used. Unset it, then try again.")
        progress = dl.Progress(h.node_id, self.report)
        settings = service.settings_for(
            r.provider, r.model_preset, r.model_id, r.base_url, r.api_key_env, r.timeout_s, r.retries, r.device, r.dtype,
            r.quantization, r.trust_remote_code, r.gguf_gpu_layers, r.context_tokens, r.downloads,
            make_room=service.room_maker(r.free_vram_first, progress, h.check_interrupt, h.phase))
        settings.may_send_to = h.may_send_to
        h.phase("loading")
        self.prov = h.open_provider(settings, progress)
        self.secret = getattr(getattr(self.prov, "cfg", None), "key", "") or ""
        seen = [x for x in self.refs if x.kind != "audio" and x.data]
        if seen and r.media_to_model != pipeline.MEDIA_CHOICES[2] and hasattr(self.prov, "prefer_vision"):
            self.prov.prefer_vision()
        self.visual, self.audio, notes = pipeline.media_plan(self.prov, self.refs, r.media_to_model)
        self.report += notes
        if hasattr(self.prov, "prepare"):
            self.prov.prepare(len(seen) if self.visual else 0, int(r.max_tokens))

    def ask(self, system: str, parts: list[dict], phase: str = "writing", temperature: float | None = None,
            live: bool = True, max_tokens: int | None = None) -> str:
        """The model's whole answer. live: the page sees the text grow."""
        r, h = self.req, self.hooks
        h.check_interrupt()
        h.phase(phase)
        most = int(max_tokens or r.max_tokens)
        more = {"on_text": h.on_text} if live and h.on_text is not None and getattr(self.prov, "streams", False) else {}
        got = self.prov.complete([{"role": "system", "parts": [{"type": "text", "text": system}]}, {"role": "user", "parts": parts}],
                                 temperature=float(r.temperature if temperature is None else temperature), top_p=0.95,
                                 max_tokens=most, seed=int(r.seed), check_interrupt=h.check_interrupt, **more)
        for k in self.usage:
            self.usage[k] += int((got.get("usage") or {}).get(k, 0))
        if got.get("problem"):
            raise WriterError(got["problem"])
        if got.get("finish_reason") == "length":
            raise WriterError(f"The model reached max_tokens ({most}) before it finished. Raise max_tokens, then try again.")
        if not (got.get("text") or "").strip():
            raise WriterError("The model gave no text. Try again, or pick another model.")
        return got["text"]

    def __exit__(self, kind, error, trace) -> bool:
        if self.prov is not None:
            self.hooks.phase("releasing")
            said = service.release(self.prov, service._must_unload(self.req, self.hooks))
            self.prov = None
            if said:
                self.report.append("prompt model: " + said)
        if isinstance(error, WriterError) and not isinstance(error, NotAllowedOutside):
            raise WriterError(L.scrub(error.message, self.secret)) from None
        return False

    def result(self, prompt: str) -> service.Result:
        u = self.usage
        lines = [*self.report, f"tokens: {u['prompt_tokens']} in, {u['completion_tokens']} out"]
        return service.Result(prompt, "", "\n".join(L.scrub(x, self.secret) for x in lines), usage=dict(u))
