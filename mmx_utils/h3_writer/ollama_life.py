"""How long an Ollama model stays in memory (ours).

Ollama keeps a model for minutes after its last reply, which overlaps the H3 render that follows. The Writer asks for
its release after writing, but only for a model that was not in memory before: one that another program loaded stays.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from mmx_utils import llm_http as L

RELEASE_SECONDS = 20.0
POLL_SECONDS = 0.25
LOADED_BY_US: set[tuple[str, str]] = set()      # (base URL, tag): kept across runs while unload_after is off
_OUR_EXPIRY: dict[tuple[str, str], str] = {}    # when Ollama drops it after OUR last request; another use moves the time


def full_name(tag: str) -> str:
    return tag if ":" in tag.rsplit("/", 1)[-1] else tag + ":latest"


def _in_memory(base_url: str, headers: dict[str, str], secret: str) -> dict[str, str] | None:
    """{model: when Ollama drops it ('' = not told)}, or None when the server does not say."""
    try:
        reply = L._request("GET", f"{base_url}/api/ps", headers, None, L.PREFLIGHT_TIMEOUT, secret)
        return {full_name(str(m.get("model") or m.get("name") or "")): str(m.get("expires_at") or "")
                for m in reply["models"] or []}
    except (L.BackendError, KeyError, TypeError, AttributeError):
        return None


def loaded(base_url: str, tag: str, headers: dict[str, str], secret: str = "") -> bool | None:
    """Is the model in Ollama's memory? None = the server does not say. A model that another program used after us is
    not ours any more."""
    names, key = _in_memory(base_url, headers, secret), (base_url, full_name(tag))
    if names is None:
        return None
    if key in _OUR_EXPIRY and names.get(key[1], _OUR_EXPIRY[key]) != _OUR_EXPIRY[key]:
        LOADED_BY_US.discard(key)
        _OUR_EXPIRY.pop(key, None)
    return key[1] in names


def take(base_url: str, tag: str) -> None:
    """We load the model now, or use the one we loaded."""
    key = (base_url, full_name(tag))
    LOADED_BY_US.add(key)
    _OUR_EXPIRY.pop(key, None)


def remember_use(base_url: str, tag: str, headers: dict[str, str], secret: str = "",
                 sleep: Callable[[float], None] = time.sleep) -> None:
    """After our last request, for a model that stays: note when Ollama will drop it. Read until it stands still, because
    Ollama sets it a moment after the reply. Not told, or never still: ownership goes by the name alone."""
    key, before = (base_url, full_name(tag)), ""
    for _ in range(8):
        now = (_in_memory(base_url, headers, secret) or {}).get(key[1], "")
        if not now:
            return
        if now == before:
            _OUR_EXPIRY[key] = now
            return
        before = now
        sleep(0.1)


def release(base_url: str, tag: str, headers: dict[str, str], secret: str = "",
            sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> str:
    """Ask Ollama to drop the model and wait until it is gone. One sentence for the report. Never raises."""
    t0 = clock()
    try:
        L._request("POST", f"{base_url}/api/generate", headers, {"model": tag, "keep_alive": 0}, 10.0, secret)
    except L.BackendError as e:
        return f"Ollama did not release {tag} ({e.message}); it may still hold GPU memory. Free it with: ollama stop {tag}"
    gone = 0
    while True:
        state = loaded(base_url, tag, headers, secret)
        if state is None:
            return f"Ollama was asked to release {tag}; the server does not say whether it did"
        gone = 0 if state else gone + 1
        if gone == 2:                           # twice: a stopped load can show up a moment later
            LOADED_BY_US.discard((base_url, full_name(tag)))
            return f"Ollama released {tag} in {clock() - t0:.1f} s"
        if clock() - t0 >= RELEASE_SECONDS:
            return (f"{tag} is still in Ollama's memory after {RELEASE_SECONDS:.0f} s (another program may be using it); "
                    f"H3 has less GPU memory. Free it with: ollama stop {tag}")
        sleep(POLL_SECONDS)


def installed(base_url: str, headers: dict[str, str], secret: str = "") -> list[dict[str, Any]]:
    try:
        reply = L._request("GET", f"{base_url}/api/tags", headers, None, L.PREFLIGHT_TIMEOUT, secret)
        return [m for m in reply["models"] or [] if isinstance(m, dict)]
    except (L.BackendError, KeyError, TypeError):
        return []


def is_cloud(entry: dict[str, Any] | str) -> bool:
    """Models (tag or /api/tags row) that run on another company's servers (gpt-oss:120b-cloud): never picked without the
    user naming them."""
    return bool(L.ollama_cloud(entry))
