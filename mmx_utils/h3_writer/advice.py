"""Which prompt model fits this machine (ours; writer window). Looks only: nothing is loaded, nothing is downloaded.

An installed model that sees pictures comes first. A model from the list below it needs a download, which the window does
not offer; it shows the name and the size. The rule for "fits": need <= 0.9 x free memory, where need = file + context +
1 GB. Those needs are calculated, about 10 % error. Nobody has compared these models on real plates yet.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from mmx_utils import llm_http as L

from . import catalog, gpu_info, ollama_life
from .vram import model_need

GB = 1e9
CONTEXT = 16384
# (free GB from which the row counts, models in order of preference)
TIERS: tuple[tuple[float, tuple[str, ...]], ...] = (
    (43.0, ("qwen4:35b-a3b", "gemma4:31b-it-q8_0", "qwen3.8:27b-q8_0")),
    (36.0, ("qwen3.8:27b-q8_0", "gemma4:31b")),
    (22.0, ("qwen3.8:27b", "muse-glimmer-1.5:30b-q4_K", "gemma4:31b-it-qat")),
    (13.5, ("qwen3.5:9b-q8_0", "gemma4:26b-a4b-it-qat")),
    (9.0, ("qwen3.5:9b", "gemma4:12b-it-qat")),
    (5.5, ("qwen3.5:4b", "qwen3.5:9b")),
    (0.0, ("qwen3.5:2b-q4_K_M",)),
)


def need_gb(size_bytes: float, tag: str = "", context: int = CONTEXT) -> float | None:
    """Memory of a model, from the list's own context figure when the tag is in it."""
    row = next((m for m in catalog.ollama_models() if m["tag"] == tag), None)
    if row is not None:
        return round((row["size_bytes"] + GB) / GB + row["kv_gb_16k"] * context / 16384, 1)
    return round(model_need(int(size_bytes), context) / GB, 1) if size_bytes else None


def fits(need: float | None, free: float | None, ram: float | None) -> str:
    """yes | partly (some of it on the CPU: slow) | no | unknown."""
    if need is None or free is None:
        return "unknown"
    room = 0.9 * free + 1e-6
    if need <= room:
        return "yes"
    return "partly" if ram is None or need <= room + 0.7 * ram else "no"


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", text or "")[:3])


def blocked(row: dict, version: str) -> str:
    if version and _version(version) < _version(row["min_ollama"]):
        return f"needs Ollama {row['min_ollama']}, this one is {version}"
    return ""


def suggest(free: float | None, ram: float | None, version: str, have: set[str], context: int = CONTEXT) -> list[dict]:
    """The models of the memory row the machine is in. Unknown memory: all of them, for the user to judge."""
    rows = {m["tag"]: m for m in catalog.ollama_models()}
    tags = list(rows) if free is None else next(models for least, models in TIERS if free >= least)
    out = []
    for tag in tags:
        row = rows.get(tag)
        if row is None:
            continue
        need = need_gb(0, tag, context)
        out.append({"provider": "ollama", "id": tag, "label": row["label"], "repo": row["repo"], "vision": row["vision"],
                    "need_gb": need, "fits": fits(need, free, ram), "installed": ollama_life.full_name(tag) in have,
                    "blocked": blocked(row, version), "download_gb": round(row["size_bytes"] / GB, 1),
                    "licence": row["licence"], "licence_note": row["licence_note"], "sampling": row["sampling"]})
    order = {"yes": 0, "partly": 1, "unknown": 2, "no": 3}
    return sorted(out, key=lambda m: order[m["fits"]])      # stable: the row's own order inside each group


def _capabilities(base: str, entry: dict) -> tuple[bool | None, int | None]:
    """(sees pictures, context). Newer servers say it in /api/tags; older ones need /api/show. Neither loads a model."""
    details = entry.get("details") or {}
    caps, context = entry.get("capabilities"), details.get("context_length")
    if caps is None:
        try:
            info = L._request("POST", f"{base}/api/show", {}, {"model": entry["name"]}, 2.0, "") or {}
        except L.BackendError:
            return None, None
        caps = info.get("capabilities")
        context = max([v for k, v in (info.get("model_info") or {}).items()
                       if str(k).endswith(".context_length") and isinstance(v, int)] or [0]) or None
    return (None if caps is None else "vision" in [str(c).lower() for c in caps]), context


def ollama(base: str) -> tuple[dict, list[dict]]:
    """({reachable, version, error}, installed models as /api/tags gives them, with their /api/ps entry)."""
    try:
        version = str((L._request("GET", f"{base}/api/version", {}, None, 2.0, "") or {}).get("version") or "")
        tags = (L._request("GET", f"{base}/api/tags", {}, None, 2.0, "") or {}).get("models") or []
    except L.BackendError as e:
        return {"reachable": False, "version": "", "error": e.message}, []
    try:
        active = {ollama_life.full_name(str(m.get("model") or m.get("name"))): m for m in
                  (L._request("GET", f"{base}/api/ps", {}, None, 2.0, "") or {}).get("models") or []}
    except L.BackendError:
        active = {}
    entries = [{**m, "ps": active.get(ollama_life.full_name(str(m["name"])))} for m in tags
               if isinstance(m, dict) and m.get("name") and not ollama_life.is_cloud(str(m["name"]))
               and not m.get("remote_host") and not m.get("remote_model")]
    return {"reachable": True, "version": version, "error": ""}, entries


def same_machine(base: str) -> str:
    """yes | no | unknown. A tunnel (ssh -L) looks local, so the program behind the port is asked for."""
    if L._host(base) not in L._LOOPBACK:
        return "no"
    try:
        from urllib.parse import urlsplit

        import psutil
        port = urlsplit(base).port or 80
        names = {psutil.Process(c.pid).name().lower() for c in psutil.net_connections("tcp")
                 if c.status == psutil.CONN_LISTEN and c.laddr.port == port and c.pid}
    except Exception:  # noqa: BLE001 - another user's process: the system does not tell
        return "unknown"
    if any("ollama" in n for n in names):
        return "yes"
    return "no" if any("ssh" in n for n in names) else "unknown"


def report(base_url: str = "", vram_gb: float | None = None, context: int = CONTEXT,
           read_gpus: Callable[[], list[dict]] = gpu_info.read, ram: Callable[[], float | None] = gpu_info.ram_free,
           where: Callable[[str], str] = same_machine) -> dict[str, Any]:
    """The reply of GET /models. vram_gb: the free memory the user typed; it wins."""
    base = (base_url or L.DEFAULTS[L.OLLAMA][0]).rstrip("/")
    server, entries = ollama(base)
    place = where(base)
    gpus = read_gpus()
    ram_gb = ram()
    ram_gb = None if ram_gb is None or place == "no" else round(ram_gb / GB, 1)
    if vram_gb is not None:
        free, basis = float(vram_gb), "typed"
    elif place == "no":
        free, basis = None, "the Ollama machine is another one: type its free GPU memory"
    elif gpus:
        free = gpu_info.best_free_gb(gpus)
        basis = "measured" if free is not None else "this graphics card does not tell its free memory: type it"
    else:
        free, basis = 0.0, "no graphics card found: the model runs on the CPU"
    installed = []
    for m in entries:
        tag, sees_context = str(m["name"]), _capabilities(base, m)
        ps, need = m["ps"], need_gb(float(m.get("size") or 0), str(m["name"]), context)
        on_card = None if not ps or not ps.get("size") else round(float(ps.get("size_vram") or 0) / float(ps["size"]), 2)
        installed.append({"provider": "ollama", "id": tag, "size_gb": round(float(m.get("size") or 0) / GB, 1),
                          "vision": sees_context[0], "context": sees_context[1], "loaded": bool(ps),
                          "ours": (base, ollama_life.full_name(tag)) in ollama_life.LOADED_BY_US,
                          "on_gpu": on_card, "need_gb": need,
                          "fits": ("yes" if (on_card or 0) >= 0.99 else "partly") if ps else fits(need, free, ram_gb)})
    seeing = [m for m in installed if m["vision"]]
    good = [m for m in seeing if m["fits"] == "yes"] or [m for m in seeing if m["fits"] in ("partly", "unknown")]
    # the largest that fits; when none fits well, the smallest of the rest
    best = (max if good and good[0]["fits"] == "yes" else min)(good, key=lambda m: m["size_gb"]) if good else None
    return {"base_url": base, "gpus": gpus, "ram_free_gb": ram_gb, "free_gb": free, "free_gb_from": basis,
            "context": context, "ollama": {**server, "same_machine": place}, "installed": installed,
            "recommended": None if best is None else {"provider": "ollama", "id": best["id"], "fits": best["fits"],
                                                      "why": "installed, sees pictures" + (
                                                          ", fits the free GPU memory" if best["fits"] == "yes" else "")},
            "suggested": suggest(free, ram_gb, server["version"],
                                 {ollama_life.full_name(m["id"]) for m in installed}, context),
            "disk_note": "Ollama keeps its models where its own OLLAMA_MODELS setting says; this page cannot see how much "
                         "room is left there."}
