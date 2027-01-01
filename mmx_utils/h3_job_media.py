"""Pictures and machine status for the H3 Jobs dashboard (L9.99 slices 6 and 9). Read-only: nothing is written to the
job folder; thumbnails live in a small in-memory cache and in the browser's own cache.

Original code, GPL-3.0.
"""
from __future__ import annotations

import collections
import json
import os
import re
import sys
import threading
from typing import Any

from .h3_job_actions import attempt_dir

THUMB_MIN, THUMB_MAX = 48, 960
CACHE_BYTES = 12 * 1024 * 1024
_FRAME = re.compile(r"^frame_\d+\.png$")
_cache: "collections.OrderedDict[tuple, bytes]" = collections.OrderedDict()
_cache_lock = threading.Lock()
_decode = threading.Semaphore(2)                                # a 4K 16-bit PNG is ~50 MB decoded: two at a time


def frame_files(root: str, seg: int, attempt: int) -> list[str]:
    """The kept frames of one attempt, in order. The folder name is built from two integers, never from a path."""
    d = attempt_dir(root, seg, attempt)
    try:
        return [os.path.join(d, f) for f in sorted(os.listdir(d)) if _FRAME.match(f)]
    except OSError:
        return []


def thumb(path: str, width: int, linear: bool = False) -> bytes:
    """``path`` (PNG, 8 or 16 bit) as a JPEG at most ``width`` pixels wide. ``linear``: the PNG holds linear light (a job
    with the EXR store, L9.700) and gets the sRGB curve, or it would look much too dark."""
    width = max(THUMB_MIN, min(THUMB_MAX, int(width)))
    st = os.stat(path)
    key = (path, st.st_mtime_ns, st.st_size, width, bool(linear))
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    import cv2
    import numpy as np
    with _decode:
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError("not a readable picture")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img = img[..., :3]
        h, w = img.shape[:2]
        if w > width:
            img = cv2.resize(img, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)
        if linear:
            x = img.astype(np.float32) / (65535.0 if img.dtype == np.uint16 else 255.0)
            x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 0.0031308) ** (1 / 2.4) - 0.055)
            img = np.rint(x * 255.0).astype(np.uint8)
        elif img.dtype == np.uint16:
            img = np.rint(img.astype(np.float32) / 257.0).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("the picture could not be encoded")
    data = buf.tobytes()
    with _cache_lock:
        _cache[key] = data
        total = sum(len(v) for v in _cache.values())
        while total > CACHE_BYTES and len(_cache) > 1:
            total -= len(_cache.popitem(last=False)[1])
    return data


# ── the reference bank this job used ──────────────────────────────────────────────────────────────────────────────

def _bank_entries(root: str) -> list[dict]:
    """The bank H3 Subject Memory last used in this job (<job>/memory.json)."""
    try:
        with open(os.path.join(root, "memory.json"), encoding="utf-8") as f:
            m = json.load(f)
    except (OSError, ValueError):
        return []
    rows = m.get("bank") or m.get("identity") or [] if isinstance(m, dict) else []
    return [r for r in rows if isinstance(r, dict) and isinstance(r.get("path"), str)]


def bank_view(root: str) -> list[dict]:
    return [{"i": i, "id": str(r.get("id", i)), "role": str(r.get("role", "")), "width": r.get("width"),
             "height": r.get("height"), "duplicate_of": r.get("duplicate_of"), "v": str(r.get("sha256") or "")[:16],
             "file": os.path.isfile(r["path"])} for i, r in enumerate(_bank_entries(root))]


def bank_file(root: str, i: int, allowed_root: str) -> str | None:
    """The picture of bank entry ``i`` when it is a PNG inside ``allowed_root`` (ComfyUI's output folder)."""
    rows = _bank_entries(root)
    if not 0 <= i < len(rows):
        return None
    p, base = os.path.realpath(rows[i]["path"]), os.path.realpath(allowed_root)
    try:
        inside = os.path.commonpath([p, base]) == base
    except ValueError:                                          # another drive
        inside = False
    return p if inside and p.lower().endswith(".png") and os.path.isfile(p) else None


# ── resources ─────────────────────────────────────────────────────────────────────────────────────────────────────

def _tile_workers() -> dict | None:
    """CNP's tile workers (c2c_distributed.health, API 1) when that pack is loaded in this server; else None."""
    for name, mod in list(sys.modules.items()):
        if name.endswith("c2c_distributed.health") and getattr(mod, "HEALTH_API_VERSION", None) == 1:
            d = mod.payload(gpu_list=lambda: [])
            rows = [{"id": wid, "device": w.get("device"), "healthy": w.get("healthy"), "busy": w.get("busy"),
                     "completed": w.get("completed"), "failed": w.get("failed")}
                    for s in d.get("services") or [] for wid, w in (s.get("workers") or {}).items()]
            return {"workers": rows, "summary": d.get("summary") or {}}
    return None


def resources(jobs_base: str | None) -> dict:
    """What the machine has free right now. Every part that cannot be read is left out and named in ``notes``."""
    out: dict[str, Any] = {"devices": [], "ram": None, "disk": None, "models": [], "workers": None, "notes": []}
    mm = sys.modules.get("comfy.model_management")
    try:
        if mm is not None:
            import torch
            dev = mm.get_torch_device()
            if dev.type == "cuda":
                free, total = torch.cuda.mem_get_info(dev)
                out["devices"].append({"device": str(dev), "name": torch.cuda.get_device_name(dev), "free": free,
                                       "total": total, "comfy_reserved": torch.cuda.memory_reserved(dev)})
            else:
                out["devices"].append({"device": str(dev), "name": "no CUDA GPU in use", "free": None, "total": None})
            for lm in list(getattr(mm, "current_loaded_models", [])):
                patcher = getattr(lm, "model", None)
                inner = getattr(patcher, "model", None)
                if inner is not None:
                    out["models"].append({"name": type(inner).__name__, "bytes": int(lm.model_loaded_memory())})
    except Exception as exc:  # noqa: BLE001
        out["notes"].append(f"GPU: {type(exc).__name__}")
    try:
        import psutil
        vm = psutil.virtual_memory()
        out["ram"] = {"free": vm.available, "total": vm.total}
    except Exception as exc:  # noqa: BLE001
        out["notes"].append(f"RAM: {type(exc).__name__}")
    try:
        if jobs_base:
            import shutil
            du = shutil.disk_usage(jobs_base)
            out["disk"] = {"free": du.free, "total": du.total}
    except OSError as exc:
        out["notes"].append(f"disk: {type(exc).__name__}")
    try:
        out["workers"] = _tile_workers()
    except Exception as exc:  # noqa: BLE001
        out["notes"].append(f"tile workers: {type(exc).__name__}")
    return out
