"""The graphics cards of this machine and how much of them a prompt model could use (ours; writer window).

Read only when the window asks, never at import. Three numbers per card, in decimal GB:
    total_gb               the card
    free_now_gb            what another program can take this second
    free_after_release_gb  what it can take once ComfyUI let go of its models: this one picks the model
None = this machine does not tell; the window then asks the user.
"""

from __future__ import annotations

import glob
import os
import sys
from typing import Any

GB = 1e9
KEPT = 1e9                  # ComfyUI's process keeps about this much on the card after it unloaded its models


def _row(index: int, name: str, vendor: str, total: float | None, free: float | None, ours: float = 0.0,
         estimate: bool = False, used_by_comfyui: bool = True) -> dict[str, Any]:
    after = None if free is None else free + max(0.0, ours - KEPT)
    if after is not None and total:
        after = min(after, total)

    def gb(v: float | None) -> float | None:
        return None if v is None else round(v / GB, 1)
    return {"index": index, "name": name, "vendor": vendor, "total_gb": gb(total), "free_now_gb": gb(free),
            "free_after_release_gb": gb(after), "estimate": estimate, "used_by_comfyui": used_by_comfyui,
            "scope": "this ComfyUI machine"}


def _torch() -> Any:
    return sys.modules.get("torch")             # ComfyUI has it loaded; never load it for this


def _held(torch: Any, i: int) -> float:
    """Bytes ComfyUI holds on torch's card i, as far as torch and ComfyUI know (a lower bound)."""
    try:
        held = float(torch.cuda.memory_reserved(i))
    except Exception:  # noqa: BLE001
        held = 0.0
    try:
        mm = sys.modules["comfy.model_management"]
        loaded = sum(float(m.model_loaded_memory()) for m in list(mm.current_loaded_models)
                     if getattr(m.device, "type", "") == "cuda" and (m.device.index or 0) == i)
    except Exception:  # noqa: BLE001 - outside ComfyUI, or another version
        loaded = 0.0
    return max(held, loaded)                    # the same memory seen twice, so never added up


def _torch_cards(torch: Any) -> dict[str, int]:
    """UUID -> torch index. CUDA_VISIBLE_DEVICES renumbers, so the index alone says nothing."""
    out = {}
    try:
        if torch is not None and torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                out[str(getattr(torch.cuda.get_device_properties(i), "uuid", "")).lower().removeprefix("gpu-")] = i
    except Exception:  # noqa: BLE001
        pass
    return out


def _text(v: Any) -> str:
    return v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v)


def nvidia(nvml: Any = None, torch: Any = None) -> list[dict[str, Any]]:
    if nvml is None:
        try:
            import pynvml as nvml
        except Exception:  # noqa: BLE001 - not installed
            return []
    try:
        nvml.nvmlInit()
    except Exception:  # noqa: BLE001 - no NVIDIA driver
        return []
    try:
        cards, out = _torch_cards(torch), []
        for n in range(nvml.nvmlDeviceGetCount()):
            h = nvml.nvmlDeviceGetHandleByIndex(n)
            mem = nvml.nvmlDeviceGetMemoryInfo(h)
            uuid = _text(nvml.nvmlDeviceGetUUID(h)).lower().removeprefix("gpu-")
            i = cards.get(uuid, n if "" in cards else None)
            ours = None
            try:
                mine = [p.usedGpuMemory for p in nvml.nvmlDeviceGetComputeRunningProcesses(h) if p.pid == os.getpid()]
                ours = float(mine[0]) if mine and mine[0] is not None else (0.0 if not mine and i is None else None)
            except Exception:  # noqa: BLE001 - not supported by this driver
                pass
            estimate = ours is None             # Windows never tells the use per process
            if ours is None:
                ours = _held(torch, i) if i is not None else 0.0
            out.append(_row(n, _text(nvml.nvmlDeviceGetName(h)), "nvidia", float(mem.total), float(mem.free), ours,
                            estimate, i is not None))
        return out
    except Exception:  # noqa: BLE001
        return []
    finally:
        try:
            nvml.nvmlShutdown()
        except Exception:  # noqa: BLE001
            pass


def _cuda(torch: Any) -> list[dict[str, Any]]:
    """torch's own numbers: NVIDIA without NVML, and AMD under ROCm."""
    try:
        if torch is None or not torch.cuda.is_available():
            return []
        vendor = "amd" if getattr(torch.version, "hip", None) else "nvidia"
        out = []
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            out.append(_row(i, torch.cuda.get_device_name(i), vendor, float(total), float(free), _held(torch, i), True))
        return out
    except Exception:  # noqa: BLE001
        return []


def _amd_sysfs(root: str = "/sys/class/drm") -> list[dict[str, Any]]:
    out = []
    for dev in sorted(glob.glob(os.path.join(root, "card[0-9]*", "device"))):
        try:
            def read(name: str) -> str:
                with open(os.path.join(dev, name), encoding="ascii") as fh:
                    return fh.read().strip()
            if read("vendor") != "0x1002":
                continue
            total, used = float(read("mem_info_vram_total")), float(read("mem_info_vram_used"))
            out.append(_row(len(out), "AMD graphics card", "amd", total, total - used, 0.0, True, False))
        except (OSError, ValueError):
            continue
    return out


def _other(torch: Any) -> list[dict[str, Any]]:
    try:
        if torch is not None and torch.backends.mps.is_available():
            ram = ram_free()
            return [_row(0, "Apple GPU (shared memory)", "apple", None, None if ram is None else ram * 0.7, 0.0, True)]
    except Exception:  # noqa: BLE001
        pass
    try:
        if torch is not None and torch.xpu.is_available():
            free, total = torch.xpu.mem_get_info(0)
            return [_row(0, torch.xpu.get_device_name(0), "intel", float(total), float(free), 0.0, True)]
    except Exception:  # noqa: BLE001
        pass
    return []


def ram_free() -> float | None:
    try:
        import psutil
        return float(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001
        return None


def read() -> list[dict[str, Any]]:
    torch = _torch()
    return nvidia(torch=torch) or _cuda(torch) or _amd_sysfs() or _other(torch)


def best_free_gb(gpus: list[dict[str, Any]]) -> float | None:
    """A model runs on one card, so the cards are not added up. None = no card tells its free memory."""
    known = [g["free_after_release_gb"] for g in gpus if g["free_after_release_gb"] is not None]
    return max(known) if known else None
