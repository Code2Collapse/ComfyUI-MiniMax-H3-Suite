"""Prompt-model providers behind one small interface (ours).

    p = open_provider(settings, progress)      # may download / load a local model, or preflight a server
    p.capabilities() -> {"images": bool, "audio": bool}
    p.complete(messages, temperature, top_p, max_tokens, seed, check_interrupt)
        -> {"text", "finish_reason", "usage": {"prompt_tokens", "completion_tokens"}}
    p.close(unload)

The five HTTP providers reuse mmx_utils/llm_http for everything that touches a key: preflight, the L9.288 host rule
(an environment key only goes to loopback, the key's own service or MMX_PROMPT_WRITER_HOSTS), headers and scrubbing.
"""

from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass
from typing import Any, Callable

from mmx_utils import llm_http as L

from . import ollama_life
from .core_clip import CORE_CLIP
from .modes import NotAllowedOutside, WriterError
from .text import CHAT_TEMPLATE_OVERHEAD_TOKENS, CONTEXT_SAFETY_TOKENS, estimate_text_tokens, strip_thinking
from .vram import model_need

TEMPLATE = "template (no LLM)"
HF_LOCAL = "huggingface transformers (local)"
GGUF_LOCAL = "gguf llama.cpp (local)"
# L9.468: CORE_CLIP appended last (a saved combo value is a string, so appending keeps every old workflow).
PROVIDERS: tuple[str, ...] = (TEMPLATE, HF_LOCAL, GGUF_LOCAL, L.OLLAMA, L.OPENAI_COMPAT, L.OPENAI, L.ANTHROPIC,
                              L.GEMINI, CORE_CLIP)
HTTP_PROVIDERS: tuple[str, ...] = (L.OLLAMA, L.OPENAI_COMPAT, L.OPENAI, L.ANTHROPIC, L.GEMINI)
LOCAL_PROVIDERS: tuple[str, ...] = (HF_LOCAL, GGUF_LOCAL)
LOCAL = "/local"            # "stays on this machine", where else a host stands: no host name can hold a slash


# Ollama context sizes to ask for (fixed steps, so a small change of the prompt does not reload the model) and the
# token bounds of one attached picture (L9.680). Without num_ctx the server picks its own default: 4096 on a small GPU
# (the official guide alone is ~5300 tokens), the model's full 262144 on a large one.
OLLAMA_CTX_STEPS = (8192, 16384, 32768, 65536, 131072)
IMAGE_TOKENS_MIN, IMAGE_TOKENS_MAX = 280, 3072


@dataclass
class Settings:
    provider: str
    model_id: str = ""
    preset: dict | None = None
    base_url: str = ""
    api_key_env: str = ""
    timeout_s: float = 180.0
    retries: int = 1
    device: str = "auto"
    dtype: str = "auto"
    quantization: str = "none"
    trust_remote_code: bool = False
    gguf_gpu_layers: int = -1
    context_tokens: int = 16384
    downloads: str = "download if missing"
    clip: Any = None                # L9.468 core_clip: the CLIP object from the node's socket (never serialized)
    # vram.make_room, bound by the caller: (bytes needed, runs in another process). None = never touch ComfyUI's models.
    make_room: Callable[[int, bool], None] | None = None
    # Who may get the text and the pictures besides base_url's own host: None = the node (a model named there is the
    # user's own choice), else the host the window's user said yes to, or LOCAL.
    may_send_to: str | None = None


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _text_of(parts: list[dict[str, Any]]) -> str:
    return "\n\n".join(p["text"] for p in parts if p["type"] == "text")


def _image_tokens(data: bytes) -> int:
    """Upper estimate of the tokens of one picture: one per 28 x 28 pixels, within IMAGE_TOKENS_MIN..MAX."""
    try:
        import io
        from PIL import Image
        w, h = Image.open(io.BytesIO(data)).size
    except Exception:  # noqa: BLE001 - unknown size: assume the largest
        return IMAGE_TOKENS_MAX
    return min(IMAGE_TOKENS_MAX, max(IMAGE_TOKENS_MIN, -(-w * h // 784)))


def message_tokens(messages: list[dict[str, Any]]) -> int:
    """Upper estimate of the tokens of a conversation, without the reply."""
    return sum(estimate_text_tokens(p["text"]) if p["type"] == "text" else _image_tokens(p.get("data") or b"")
               for m in messages for p in m["parts"])


def ollama_context(messages: list[dict[str, Any]], max_tokens: int, model_limit: int = 0) -> int:
    """num_ctx for one request: guide + text + pictures + the reply, rounded up to a step, never above the model."""
    need = int(max_tokens) + CONTEXT_SAFETY_TOKENS + CHAT_TEMPLATE_OVERHEAD_TOKENS + message_tokens(messages)
    ctx = next((s for s in OLLAMA_CTX_STEPS if s >= need), OLLAMA_CTX_STEPS[-1])
    return min(ctx, int(model_limit)) if model_limit > 0 else ctx


class OllamaStream:
    """Collects the lines of a streamed /api/chat into the reply the same request gives without streaming."""

    def __init__(self, on_text: Callable[[str], None]):
        self.on_text, self.text, self.thinking, self.last, self.error = on_text, [], [], {}, ""

    def line(self, raw: bytes) -> None:
        if not raw.strip():
            return
        try:
            obj = json.loads(raw)
        except ValueError:
            obj = {}
        if not isinstance(obj, dict) or not obj:
            self.error = self.error or "the stream holds a line that is not JSON"
            return
        self.error = self.error or str(obj.get("error") or "")
        message = obj.get("message") or {}
        self.thinking.append(str(message.get("thinking") or ""))
        piece = str(message.get("content") or "")
        if piece:
            self.text.append(piece)
            self.on_text(piece)
        self.last = obj

    def reply(self) -> dict[str, Any]:
        if self.error or not self.last.get("done"):
            raise L.BackendError(f"Ollama stopped in the middle of its reply ({self.error or 'the stream ended early'})",
                                 retry=True)
        return {**self.last, "message": {"content": "".join(self.text), "thinking": "".join(self.thinking)}}


class HttpProvider:
    streams = True              # complete() takes on_text (live text from Ollama; the others answer in one piece)

    def __init__(self, settings: Settings, progress: Callable[[str], None], sleep: Callable[[float], None] = time.sleep):
        self.backend = settings.provider
        self.retries = max(0, int(settings.retries))
        self.sleep = sleep
        cfg = L.BackendConfig(self.backend, settings.base_url.strip(), settings.model_id.strip(),
                              settings.api_key_env.strip(), float(settings.timeout_s))
        try:
            self.cfg = L.preflight(cfg)
        except L.BackendError as e:
            raise WriterError(f"{self.backend}: {L.scrub(e.message, cfg.key)}") from None
        self.model = self.cfg.model
        self.name = f"{self.backend} ({self.model} @ {L._host(self.cfg.base_url) or self.cfg.base_url})"
        self._caps: dict[str, bool] | None = None
        self._model_ctx = 0         # Ollama: the model's own context limit (/api/show), 0 = unknown
        self._num_ctx = 0           # Ollama: the largest context asked for so far (a repair pass must not reload)
        self._send_think = True     # Ollama: False after a server that refuses the "think" field for this model
        self._make_room = settings.make_room
        self._named = bool(settings.model_id.strip())
        self._may_send_to = settings.may_send_to
        self._ours: bool | None = None      # Ollama: did this Writer load the model? None = prepare() did not run
        self._unsure = False                # Ollama: the server did not say whether the model was loaded
        self._asked = False                 # Ollama: a request went out, so the model is (being) loaded
        progress(f"server: {self.name}")
        if self.cfg.api_key_env:
            progress(f"key: from ${L.shown_name(self.cfg.api_key_env)} ({'set' if self.cfg.key else 'not set'})")

    @property
    def log(self) -> list[str]:
        # cfg.key may append to cfg.log (a refused host), so read it once, then copy the list and drop repeats
        secret = self.cfg.key
        return [L.scrub(line, secret) for line in dict.fromkeys(list(self.cfg.log))]

    def capabilities(self) -> dict[str, bool]:
        if self._caps is not None:
            return self._caps
        b, m = self.backend, (self.model or "").lower()
        if b == L.OLLAMA:
            caps = {"images": False, "audio": False}
            try:
                info = L._request("POST", f"{self.cfg.base_url}/api/show", {}, {"model": self.model}, L.PREFLIGHT_TIMEOUT,
                                  self.cfg.key)
                caps["images"] = "vision" in [str(c).lower() for c in (info or {}).get("capabilities", [])]
                self._model_ctx = max([int(v) for k, v in ((info or {}).get("model_info") or {}).items()
                                       if str(k).endswith(".context_length") and isinstance(v, int)] or [0])
            except L.BackendError:
                pass
        elif b == L.OPENAI_COMPAT:
            caps = {"images": True, "audio": True}          # unknown server: try, and explain a rejection in words
        elif b == L.OPENAI:
            caps = {"images": True, "audio": "audio" in m}
        elif b == L.ANTHROPIC:
            caps = {"images": True, "audio": False}
        else:                                               # gemini
            caps = {"images": True, "audio": True}
        self._caps = caps
        return caps

    # -- Ollama: which model, room for it, and its release -----------------------------------------------------------
    def prefer_vision(self) -> None:
        """model_id is blank and pictures go along: if the server's first model cannot see, take its first that can."""
        if self.backend != L.OLLAMA or self._named or self.capabilities()["images"]:
            return
        first, limit = self.model, self._model_ctx
        for entry in ollama_life.installed(self.cfg.base_url, L._headers(self.cfg), self.cfg.key):
            tag = str(entry.get("name") or "")
            if not tag or tag == first or ollama_life.is_cloud(entry):
                continue
            self.model, self._caps, self._model_ctx = tag, None, 0
            if self.capabilities()["images"]:
                self.cfg.model = tag
                self.name = f"{self.backend} ({tag} @ {L._host(self.cfg.base_url) or self.cfg.base_url})"
                self.cfg.log.append(f"model_id is blank and {first} cannot see pictures: {tag} was used")
                return
        self.model, self._caps, self._model_ctx = first, {"images": False, "audio": False}, limit

    def prepare(self, pictures: int = 0, max_tokens: int = 2048) -> None:
        """Before the first request: note whether the model is already in memory, and make room for it if not."""
        if self.backend != L.OLLAMA:
            return
        base, headers, key = self.cfg.base_url, L._headers(self.cfg), self.cfg.key
        entry = next((m for m in ollama_life.installed(base, headers, key)
                      if ollama_life.full_name(str(m.get("name") or "")) == ollama_life.full_name(self.model)), {})
        if ollama_life.is_cloud(self.model) or ollama_life.is_cloud(entry):
            return
        there = ollama_life.loaded(base, self.model, headers, key)
        if there is None:
            there = ollama_life.loaded(base, self.model, headers, key)      # one lost answer must not decide it
        self._ours = there is False or (base, ollama_life.full_name(self.model)) in ollama_life.LOADED_BY_US
        self._unsure = there is None
        if there:
            return
        if self._make_room is None or L._host(base) not in L._LOOPBACK:
            return                          # another machine's Ollama does not use this GPU
        expected = 8192 + int(max_tokens) + int(pictures) * IMAGE_TOKENS_MAX        # guide, rules and brief: ~8k tokens
        context = next((s for s in OLLAMA_CTX_STEPS if s >= expected), OLLAMA_CTX_STEPS[-1])
        self._make_room(model_need(int(entry.get("size") or 0), min(context, self._model_ctx or context)), True)

    # -- where it goes ----------------------------------------------------------------------------------------------
    def _check_destination(self, check_interrupt: Callable[[], None] | None) -> None:
        """The one gate every conversation passes right before it is sent, each time: a model of a local Ollama can run on
        another company's servers, and its list can change while a job waits."""
        if self._may_send_to is None and self._named:
            return

        def ask(*args: Any) -> Any:
            return L.interruptible_request(check_interrupt, *args)
        self.cfg.model = self.model
        far, server = L.runs_outside(self.cfg, ask), L._host(self.cfg.base_url)
        if self._may_send_to is None:
            if far:
                raise NotAllowedOutside(self.model, far, asked=False)
        elif far != self._may_send_to and (far or server not in L._LOOPBACK | {self._may_send_to}):
            raise NotAllowedOutside(self.model, far or server, on_server=not far)

    # -- payloads ---------------------------------------------------------------------------------------------------
    def _payload(self, messages: list[dict[str, Any]], temperature: float, top_p: float, max_tokens: int,
                 seed: int | None) -> tuple[str, dict[str, Any]]:
        b, base = self.backend, self.cfg.base_url
        system = "\n\n".join(_text_of(m["parts"]) for m in messages if m["role"] == "system")
        convo = [m for m in messages if m["role"] != "system"]
        if b == L.OLLAMA:
            msgs = [{"role": "system", "content": system}] if system else []
            for m in convo:
                msgs.append({"role": m["role"], "content": _text_of(m["parts"]),
                             **({"images": imgs} if (imgs := [_b64(p["data"]) for p in m["parts"]
                                                              if p["type"] == "image"]) else {})})
            opts: dict[str, Any] = {"temperature": temperature, "top_p": top_p, "num_predict": max_tokens}
            if seed is not None:
                opts["seed"] = int(seed)
            self._num_ctx = max(self._num_ctx, ollama_context(messages, max_tokens, self._model_ctx))
            opts["num_ctx"] = self._num_ctx
            body = {"model": self.model, "stream": False, "messages": msgs, "options": opts}
            if self._send_think:    # a thinking model would spend num_predict on message.thinking, not on the prompt
                body["think"] = False
            return f"{base}/api/chat", body
        if b in (L.OPENAI_COMPAT, L.OPENAI):
            msgs = [{"role": "system", "content": system}] if system else []
            for m in convo:
                content = []
                for p in m["parts"]:
                    if p["type"] == "text":
                        content.append({"type": "text", "text": p["text"]})
                    elif p["type"] == "image":
                        content.append({"type": "image_url",
                                        "image_url": {"url": f"data:{p['mime']};base64,{_b64(p['data'])}"}})
                    elif p["type"] == "audio":
                        content.append({"type": "input_audio", "input_audio": {"data": _b64(p["data"]), "format": "wav"}})
                if m["role"] == "assistant":
                    content = _text_of(m["parts"])
                msgs.append({"role": m["role"], "content": content})
            body = {"model": self.model, "messages": msgs, "temperature": temperature, "top_p": top_p,
                    "max_tokens": max_tokens}
            if seed is not None:
                body["seed"] = int(seed)
            return f"{base}/chat/completions", body
        if b == L.ANTHROPIC:
            msgs = []
            for m in convo:
                content = []
                for p in m["parts"]:
                    if p["type"] == "text":
                        content.append({"type": "text", "text": p["text"]})
                    elif p["type"] == "image":
                        content.append({"type": "image", "source": {"type": "base64", "media_type": p["mime"],
                                                                    "data": _b64(p["data"])}})
                msgs.append({"role": m["role"], "content": content})
            return f"{base}/messages", {"model": self.model, "max_tokens": max_tokens, "temperature": min(1.0, temperature),
                                        "system": system, "messages": msgs}
        if b == L.GEMINI:
            contents = []
            for m in convo:
                parts = []
                for p in m["parts"]:
                    if p["type"] == "text":
                        parts.append({"text": p["text"]})
                    else:
                        parts.append({"inline_data": {"mime_type": p["mime"], "data": _b64(p["data"])}})
                contents.append({"role": "model" if m["role"] == "assistant" else "user", "parts": parts})
            gen: dict[str, Any] = {"temperature": temperature, "topP": top_p, "maxOutputTokens": max_tokens}
            if seed is not None:
                gen["seed"] = int(seed)
            return f"{base}/models/{self.model}:generateContent", {
                "systemInstruction": {"parts": [{"text": system}]}, "contents": contents, "generationConfig": gen}
        raise WriterError(f"unknown provider {b!r}")

    def _parse(self, r: Any) -> dict[str, Any]:
        b, r = self.backend, r or {}
        if b == L.OLLAMA:
            text = str((r.get("message") or {}).get("content") or "")
            finish = "length" if r.get("done_reason") == "length" else "stop"
            usage = {"prompt_tokens": int(r.get("prompt_eval_count") or 0),
                     "completion_tokens": int(r.get("eval_count") or 0)}
        elif b in (L.OPENAI_COMPAT, L.OPENAI):
            choice = (r.get("choices") or [{}])[0] or {}
            msg = choice.get("message") or {}
            content = msg.get("content") or ""
            if isinstance(content, list):
                content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
            text, finish = str(content), str(choice.get("finish_reason") or "stop")
            u = r.get("usage") or {}
            usage = {"prompt_tokens": int(u.get("prompt_tokens") or 0),
                     "completion_tokens": int(u.get("completion_tokens") or 0)}
        elif b == L.ANTHROPIC:
            text = "".join(c.get("text", "") for c in r.get("content", []) if c.get("type") == "text")
            finish = "length" if r.get("stop_reason") == "max_tokens" else "stop"
            u = r.get("usage") or {}
            usage = {"prompt_tokens": int(u.get("input_tokens") or 0), "completion_tokens": int(u.get("output_tokens") or 0)}
        else:
            cand = (r.get("candidates") or [{}])[0] or {}
            text = "".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts", []))
            finish = "length" if cand.get("finishReason") == "MAX_TOKENS" else "stop"
            u = r.get("usageMetadata") or {}
            usage = {"prompt_tokens": int(u.get("promptTokenCount") or 0),
                     "completion_tokens": int(u.get("candidatesTokenCount") or 0)}
        return {"text": strip_thinking(text), "finish_reason": finish, "usage": usage}

    def _ollama_problem(self, raw: Any, out: dict[str, Any], max_tokens: int) -> str:
        """Why an Ollama reply is empty or cut, in one plain sentence ('' = it is fine)."""
        length = out["finish_reason"] == "length"
        if out["text"] and not length:
            return ""
        used = out["usage"]["completion_tokens"]
        if not out["text"] and str(((raw or {}).get("message") or {}).get("thinking") or "").strip():
            return (f"{self.model} spent its reply ({used} tokens) on thinking and wrote no answer. Pick a model that can "
                    f"answer without thinking, or raise max_tokens (now {max_tokens}).")
        if length and 0 < used < int(max_tokens):
            return (f"{self.model} ran out of context after {used} reply tokens (context {self._num_ctx} tokens). Send "
                    f"fewer or smaller references, a shorter brief, or pick a model with a longer context.")
        if not out["text"] and not length:
            return (f"{self.model} returned an empty answer. Change seed, or pick another model; if it repeats, check "
                    f"the Ollama server log.")
        return ""                   # cut at max_tokens: the caller already says so

    def complete(self, messages: list[dict[str, Any]], temperature: float = 1.0, top_p: float = 0.95,
                 max_tokens: int = 2048, seed: int | None = None,
                 check_interrupt: Callable[[], None] | None = None,
                 on_text: Callable[[str | None], None] | None = None) -> dict[str, Any]:
        """on_text gets the text of an Ollama reply as it is written, and None before each new attempt."""
        url, body = self._payload(messages, temperature, top_p, max_tokens, seed)
        live = on_text is not None and self.backend == L.OLLAMA
        if live:
            body["stream"] = True
        has_media = any(p["type"] != "text" for m in messages for p in m["parts"])
        key = self.cfg.key
        timeout = max(float(self.cfg.timeout_s), 5.0)
        last: L.BackendError | None = None
        attempt = 0
        while attempt <= self.retries:
            if check_interrupt is not None:
                check_interrupt()
            try:
                self._check_destination(check_interrupt)
                if self._ours:
                    self._asked = True
                    ollama_life.take(self.cfg.base_url, self.model)
                if live:
                    on_text(None)
                    stream = OllamaStream(on_text)
                    L.interruptible_request(check_interrupt, "POST", url, L._headers(self.cfg), body, timeout, key,
                                            on_line=stream.line)
                    raw = stream.reply()
                else:
                    raw = L.interruptible_request(check_interrupt, "POST", url, L._headers(self.cfg), body, timeout, key)
                out = self._parse(raw)
                problem = self._ollama_problem(raw, out, max_tokens) if self.backend == L.OLLAMA else ""
                if problem:
                    out["problem"] = L.scrub(problem, key)
                return out
            except L.BackendError as e:
                last = e
                if "think" in body and e.message.startswith("HTTP 4") and "think" in e.message.split(": ", 1)[-1].lower():
                    self._send_think = False            # not counted as an attempt: ask once more without the field
                    body.pop("think")
                    self.cfg.log.append(f"{self.model} does not accept the think switch; asked again without it")
                    continue
                self.cfg.log.append(f"attempt {attempt + 1}: {e.message}")
                if not e.retry or attempt == self.retries:
                    break
                self._pause(float(attempt + 1), check_interrupt)
                attempt += 1
        msg = L.scrub(last.message if last else "no reply", key)
        if has_media and msg.startswith("HTTP 4"):
            msg += (f". The server rejected the request with attached media: {self.model} may not accept images or "
                    f"audio. Pick a vision model, or set media_to_model to 'labels only (send no media)'")
        raise WriterError(f"{self.backend}: {msg}")

    def _pause(self, seconds: float, check_interrupt: Callable[[], None] | None) -> None:
        while seconds > 0:
            self.sleep(min(L.STOP_POLL, seconds))
            seconds -= L.STOP_POLL
            if check_interrupt is not None:
                check_interrupt()

    def close(self, unload: bool = True) -> str | None:
        """Release the Ollama model (also after an error or Stop). A sentence for the report, or None."""
        if self.backend != L.OLLAMA or self._ours is None:
            return None
        ours, asked, self._ours = self._ours, self._asked, None
        if not ours and self._unsure:
            return (f"Ollama did not say whether {self.model} was in its memory before this run, so it was left there; H3 "
                    f"may have less GPU memory. Free it with: ollama stop {self.model}")
        if not ours:
            return (f"{self.model} was in Ollama's memory before this run, so it was left there; H3 has less GPU memory. "
                    f"Free it with: ollama stop {self.model}")
        if not asked:
            return None
        if not unload:
            ollama_life.remember_use(self.cfg.base_url, self.model, L._headers(self.cfg), self.cfg.key)
            return (f"unload_after is off: {self.model} stays in Ollama's memory for Ollama's own keep time, and H3 has "
                    f"less GPU memory until then")
        return ollama_life.release(self.cfg.base_url, self.model, L._headers(self.cfg), self.cfg.key)


def open_provider(settings: Settings, progress: Callable[[str], None]):
    if settings.provider == CORE_CLIP:
        from .core_clip import CoreClipProvider
        return CoreClipProvider(settings.clip, progress)
    if settings.provider in HTTP_PROVIDERS:
        return HttpProvider(settings, progress)
    if settings.provider == HF_LOCAL:
        from .hf_local import HFProvider
        return HFProvider(settings, progress)
    if settings.provider == GGUF_LOCAL:
        from .gguf_local import GGUFProvider
        return GGUFProvider(settings, progress)
    raise WriterError(f"Unknown provider {settings.provider!r}. Pick one of: {', '.join(PROVIDERS)}.")
