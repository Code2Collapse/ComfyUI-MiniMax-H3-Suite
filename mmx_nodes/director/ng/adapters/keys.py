# PORTED FROM: https://github.com/seesee75-commits/ComfyUI-MiniMaxH3-Director ng/adapters/keys.py (GPL-3.0) commit 6664d75
"""API keys, kept in the requesting user's folder and never in the workflow.

A widget value is serialised into every workflow the user saves and shares, so a key typed into
the AI Loader would travel with the file. Writing it here instead means the workflow carries only
the provider id and a field name, and the secret stays on this machine.

The same rule decides the panel: the API answers whether a key is set, never what it is.
"""
import json
import os
import tempfile

from .presets import _path  # the same containment check, so one rule governs every user file

FILENAME = "api_keys.json"


def _file(root):
    return _path(root, FILENAME)


def read(root):
    """{provider: {"env": name, "key": secret}}. A missing or damaged file reads as empty rather
    than raising: a broken key store must not stop the panel from opening."""
    try:
        with open(_file(root), encoding="utf8") as stream:
            data = json.load(stream)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    clean = {}
    for provider, entry in data.items():
        if isinstance(entry, dict) and isinstance(entry.get("key"), str) and entry["key"]:
            clean[str(provider)] = {"env": str(entry.get("env") or ""), "key": entry["key"]}
    return clean


def _check(provider):
    """Only a registry provider may hold a key. A free-form name would create entries nothing ever
    reads, which is the same dead-field problem the custom source card used to be."""
    from ..core import providers
    if provider not in providers.PROVIDERS:
        raise ValueError("Choose a provider before saving a key.")
    return provider


def write(root, provider, key, env=""):
    """Store or clear one provider's key. Writing "" removes it, so there is a way to forget a key
    without hand-editing the file."""
    provider = _check(provider)
    # Checked before anything is stripped: a number would raise AttributeError deep inside, and a
    # caller sending the wrong type deserves to be told which field was wrong.
    if key is None:
        key = ""
    if not isinstance(key, str):
        raise ValueError("An API key must be text.")
    key = key.strip()
    if key and not 8 <= len(key) <= 400:
        raise ValueError("That does not look like an API key.")
    stored = read(root)
    if key:
        stored[provider] = {"env": (env or "").strip(), "key": key}
    else:
        stored.pop(provider, None)
    os.makedirs(root, exist_ok=True)
    target = _file(root)
    handle, temporary = tempfile.mkstemp(prefix=".api_keys_", suffix=".tmp", dir=root)
    try:
        with os.fdopen(handle, "w", encoding="utf8") as stream:
            json.dump(stored, stream, ensure_ascii=False, indent=2)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return provider in stored


def resolve(root, provider, fallback=None):
    """The secret for one provider, or None. `fallback` is the caller's already-resolved key, which
    keeps the existing env-var order working when no key was stored here."""
    entry = read(root).get(provider or "")
    return (entry or {}).get("key") or (fallback or None)


def describe(root):
    """What the panel is allowed to know: which providers have a key, never the key."""
    stored = read(root)
    return {provider: {"set": True, "env": entry["env"]} for provider, entry in sorted(stored.items())}

# --- Suite security change (not upstream) -------------------------------------------------------------------------------
# Upstream sent a stored key, or OPENROUTER_API_KEY / OPENAI_API_KEY from the server environment, to whatever base_url the
# request named (/ng/models and the analysis routes). Any client that can reach ComfyUI could post base_url=http://attacker
# and receive the secret. The Suite applies minimax_media's trusted-host rule (H3-NODES audit 2026-11-14, P0) to both.

FALLBACK_ENV_VARS = ("OPENROUTER_API_KEY", "OPENAI_API_KEY")
_REGISTRY_ENV = {"openrouter": "OPENROUTER_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY",
                 "anthropic": "ANTHROPIC_API_KEY"}


def _registry_host(provider):
    from ..core import providers
    from ... import minimax_media as legacy
    entry = providers.PROVIDERS.get(provider or "")
    return legacy._host(entry.base_url) if entry is not None and entry.base_url else ""


def destination(provider, base_url):
    """The address a request for ``provider`` really goes to: the typed base_url, else the registry's."""
    from ..core import providers
    entry = providers.PROVIDERS.get(provider or "")
    return (base_url or "").strip() or (entry.base_url if entry is not None else "")


def host_trusted(provider, base_url):
    """True when a server-held secret may travel to ``base_url``: loopback, the provider's own registry host, or a host
    the owner listed in MINIMAX_DIRECTOR_VLM_HOSTS."""
    from ... import minimax_media as legacy
    import os as _os
    host = legacy._host(destination(provider, base_url))
    if not host:
        return False
    if host in legacy._LOOPBACK or (host == _registry_host(provider)):
        return True
    extra = {h.strip().lower() for h in (_os.environ.get(legacy.VLM_HOSTS_ENV) or "").split(",") if h.strip()}
    return host in extra


def _env_key(provider, base_url, key_env=""):
    """An environment key, only for a destination it may go to (minimax_media.env_key_allowed, or the provider's own
    registry host for that provider's own variable / a variable the user named)."""
    from ... import minimax_media as legacy
    import os as _os
    url = destination(provider, base_url)
    host = legacy._host(url)
    named = (key_env or "").strip()
    names = ([named] if named and legacy._key_like(named) else []) + list(FALLBACK_ENV_VARS)
    for var in dict.fromkeys(names):
        value = (_os.environ.get(var) or "").strip()
        if not value:
            continue
        own = host and host == _registry_host(provider) and var in (named, _REGISTRY_ENV.get(provider))
        if legacy.env_key_allowed(var, url) or own or (host and host_trusted(provider, base_url) and var == named):
            return value
    return None


def resolve_for(root, provider, base_url, key_env=""):
    """The secret to send to ``base_url`` for ``provider``, or None. A stored key only goes to a trusted host
    (host_trusted); an environment key follows _env_key."""
    stored = (read(root).get(provider or "") or {}).get("key")
    if stored and host_trusted(provider, base_url):
        return stored
    return _env_key(provider, base_url, key_env)
