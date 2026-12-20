"""Local-only HDR preview route: POST /c2c/hdr/tonemap_preview (Neon's HDR viewer asks for it).

Reads a 32-bit (or half) float EXR through the Suite's EXR reader (mmx_utils/hdr_a29_io.read_exr), applies exposure,
a view transform and a display gamma, and answers an 8-bit sRGB-encoded PNG plus stats headers:

    X-C2C-Min / X-C2C-Max     smallest / largest channel value of the SOURCE (before exposure), linear float
    X-C2C-Clip-Pct            percent of pixels with any channel > 1.0 after exposure (what the 8-bit view clips)
    X-C2C-Render-Ms           server time for read + transform + PNG encode, milliseconds
    X-C2C-Source-Size         "<width>x<height>" of the source (the PNG is smaller when max_edge shrank it)

Request JSON:
    source         {"type": "file", "path": "<relative to ComfyUI input/ or output/>", "root": "input"|"output"}
                   or {"type": "node_cache", "key": "<str>"} (a float [H, W, 3] array a node stored with put_cache;
                   H3 HDR Tonemap Preview stores its first scene-linear frame and sends the key in its UI message
                   as `hdr_cache_key`: [key])
    exposure_ev    float, default 0.0 (scale 2**ev), clamped to [-32, 32]
    gamma          float, default 1.0 (extra display gamma, out ** (1/gamma)), (0, 10]
    view_transform "sRGB" | "Rec709" | "ACES-filmic" | "none" (default "sRGB")
    max_edge       int, default 0 = full size (unchanged). > 0: the source is box-filtered so its longest edge is at
                   most max_edge before the transform (never enlarged). X-C2C-Min / X-C2C-Max still describe the whole
                   source; X-C2C-Clip-Pct describes the picture sent. At most MAX_EDGE_LIMIT.

Errors are JSON {"error": "<plain message>"} with 400 (bad body), 403 (not local / outside the roots),
404 (no such file / key), 413 (too large), 415 (not an EXR), 500 (read failed).
"""
from __future__ import annotations

import io as _io
import math
import os
import threading
import time
from collections import OrderedDict

import numpy as np

ROUTE = "/c2c/hdr/tonemap_preview"
VIEW_TRANSFORMS = ("sRGB", "Rec709", "ACES-filmic", "none")
MAX_FILE_BYTES = 1 << 30            # 1 GiB on disk
MAX_PIXELS = 8192 * 8192            # 67 Mpx after decode
CACHE_MAX = 8
MAX_EDGE_LIMIT = 65536
ROUTES_REGISTERED: list[str] = []


class PreviewError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = int(status)


# ------------------------------------------------------------------------------------------------ node cache
_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()
_CACHE_LOCK = threading.Lock()


def put_cache(key: str, rgb) -> None:
    """Keep one float RGB image for the viewer (newest CACHE_MAX kept). Accepts [H, W, C] or [1, H, W, C].

    The entry is always the cache's OWN copy of that one image: a view would keep the caller's whole storage alive
    (a frame of an IMAGE batch pins the entire [N, H, W, C] batch) and would change when the caller edits it."""
    a = np.asarray(rgb.detach().cpu().numpy() if hasattr(rgb, "detach") else rgb, dtype=np.float32)
    if a.ndim == 4:
        a = a[0]
    if a.ndim == 2:
        a = a[..., None]
    a = np.repeat(a, 3, -1) if a.shape[-1] == 1 else a[..., :3]
    a = np.array(a, dtype=np.float32, order="C", copy=True)     # owns its memory (a.base is None)
    with _CACHE_LOCK:
        _CACHE[str(key)] = a
        _CACHE.move_to_end(str(key))
        while len(_CACHE) > CACHE_MAX:
            _CACHE.popitem(last=False)


def get_cache(key: str):
    with _CACHE_LOCK:
        return _CACHE.get(str(key))


# ------------------------------------------------------------------------------------------------ paths
def allowed_roots() -> dict[str, str]:
    import folder_paths
    return {"input": folder_paths.get_input_directory(), "output": folder_paths.get_output_directory()}


def resolve_file(rel: str, root_name: str | None, roots: dict[str, str]) -> str:
    """realpath of rel inside the named root (or the first root that has it). PreviewError 403/404/415 otherwise."""
    if not isinstance(rel, str) or not rel.strip():
        raise PreviewError(400, "source.path must be a non-empty string relative to the input or output folder.")
    if os.path.isabs(rel) or rel.startswith(("/", "\\")) or (len(rel) > 1 and rel[1] == ":"):
        raise PreviewError(403, "source.path must be relative to the input or output folder.")
    if root_name is not None and root_name not in roots:
        raise PreviewError(400, f"source.root must be one of {', '.join(roots)}.")
    names = [root_name] if root_name else list(roots)
    outside = True
    for name in names:
        base = os.path.realpath(roots[name])
        full = os.path.realpath(os.path.join(base, rel))
        try:
            inside = os.path.commonpath([base, full]) == base
        except ValueError:                       # different drives on Windows
            inside = False
        if not inside:
            continue
        outside = False
        if os.path.isfile(full):
            if not full.lower().endswith(".exr"):
                raise PreviewError(415, "Only .exr files are previewed here.")
            return full
    if outside:
        raise PreviewError(403, "source.path points outside the input and output folders.")
    raise PreviewError(404, f"No such file: {rel}")


# ------------------------------------------------------------------------------------------------ transform
def _srgb_oetf(x):
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 0.0031308), 1 / 2.4) - 0.055)


def _rec709_oetf(x):
    return np.where(x < 0.018, 4.5 * x, 1.099 * np.power(np.maximum(x, 0.018), 0.45) - 0.099)


def _aces_filmic(x):
    """Narkowicz 2015 ACES filmic fit (scene linear -> display linear, 0..1)."""
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def parse_params(body) -> tuple[float, float, str]:
    if not isinstance(body, dict):
        raise PreviewError(400, "The body must be a JSON object.")
    try:
        ev = float(body.get("exposure_ev", 0.0))
        gamma = float(body.get("gamma", 1.0))
    except (TypeError, ValueError):
        raise PreviewError(400, "exposure_ev and gamma must be numbers.") from None
    if not math.isfinite(ev) or not math.isfinite(gamma):
        raise PreviewError(400, "exposure_ev and gamma must be finite.")
    if not 0.0 < gamma <= 10.0:
        raise PreviewError(400, "gamma must be in (0, 10].")
    ev = max(-32.0, min(32.0, ev))
    vt = body.get("view_transform", "sRGB")
    if vt not in VIEW_TRANSFORMS:
        raise PreviewError(400, f"view_transform must be one of {', '.join(VIEW_TRANSFORMS)}.")
    return ev, gamma, vt


def parse_max_edge(body) -> int:
    """`max_edge` from the request: absent / null / 0 = full size; else a whole number in [1, MAX_EDGE_LIMIT]."""
    v = body.get("max_edge", 0) if isinstance(body, dict) else 0
    if v is None:
        return 0
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or float(v) != int(v):
        raise PreviewError(400, "max_edge must be a whole number of pixels (0 = full size).")
    v = int(v)
    if not 0 <= v <= MAX_EDGE_LIMIT:
        raise PreviewError(400, f"max_edge must be between 0 (full size) and {MAX_EDGE_LIMIT}.")
    return v


def downscale(rgb: np.ndarray, max_edge: int) -> np.ndarray:
    """Box-filter float [H, W, C] so the longest edge is at most max_edge (never enlarged; 0 = unchanged)."""
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    if max_edge <= 0 or max(h, w) <= max_edge:
        return rgb
    s = max_edge / float(max(h, w))
    nw, nh = max(1, min(max_edge, round(w * s))), max(1, min(max_edge, round(h * s)))
    from PIL import Image
    chans = [np.asarray(Image.fromarray(np.ascontiguousarray(rgb[..., c], dtype=np.float32), "F")
                        .resize((nw, nh), Image.BOX), dtype=np.float32) for c in range(rgb.shape[-1])]
    return np.stack(chans, -1)


def tonemap(rgb: np.ndarray, exposure_ev: float, gamma: float, view_transform: str):
    """float [H, W, 3] linear -> (uint8 [H, W, 3], stats dict). NaN/inf are treated as 0 / clipped."""
    src = np.nan_to_num(np.asarray(rgb, dtype=np.float32), nan=0.0, posinf=np.float32(3.4e38), neginf=0.0)
    lo = float(src.min()) if src.size else 0.0
    hi = float(src.max()) if src.size else 0.0
    x = src * np.float32(2.0 ** exposure_ev)
    clip_pct = float((x > 1.0).any(axis=-1).mean() * 100.0) if x.size else 0.0
    x = np.maximum(x, 0.0)
    if view_transform == "ACES-filmic":
        x = _srgb_oetf(_aces_filmic(x))
    elif view_transform == "sRGB":
        x = _srgb_oetf(np.minimum(x, 1.0))
    elif view_transform == "Rec709":
        x = _rec709_oetf(np.minimum(x, 1.0))
    else:
        x = np.minimum(x, 1.0)
    if gamma != 1.0:
        x = np.power(np.clip(x, 0.0, 1.0), 1.0 / gamma)
    out = (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return out, {"min": lo, "max": hi, "clip_pct": clip_pct}


def encode_png(u8: np.ndarray) -> bytes:
    from PIL import Image
    buf = _io.BytesIO()
    Image.fromarray(u8, "RGB").save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def load_source(src, roots: dict[str, str] | None = None) -> np.ndarray:
    if not isinstance(src, dict):
        raise PreviewError(400, "source must be an object: {type: 'file', path} or {type: 'node_cache', key}.")
    kind = src.get("type")
    if kind == "node_cache":
        key = src.get("key")
        if not isinstance(key, str) or not key:
            raise PreviewError(400, "source.key must be a non-empty string.")
        a = get_cache(key)
        if a is None:
            raise PreviewError(404, f"No cached image under key {key!r}.")
        return a
    if kind != "file":
        raise PreviewError(400, "source.type must be 'file' or 'node_cache'.")
    full = resolve_file(src.get("path"), src.get("root"), roots if roots is not None else allowed_roots())
    if os.path.getsize(full) > MAX_FILE_BYTES:
        raise PreviewError(413, f"The file is larger than {MAX_FILE_BYTES >> 20} MB.")
    from mmx_utils import hdr_a29_io as HIO
    try:
        a = HIO.read_exr(full)
    except Exception as exc:  # noqa: BLE001
        raise PreviewError(500, f"Could not read the EXR: {exc}") from None
    return a


def render(body, roots: dict[str, str] | None = None) -> tuple[bytes, dict[str, str]]:
    """The whole request, without aiohttp: (png bytes, headers). Raises PreviewError."""
    t0 = time.perf_counter()
    ev, gamma, vt = parse_params(body)
    max_edge = parse_max_edge(body)
    rgb = load_source(body.get("source"), roots)
    if int(rgb.shape[0]) * int(rgb.shape[1]) > MAX_PIXELS:
        raise PreviewError(413, f"The image has more than {MAX_PIXELS} pixels.")
    src_h, src_w = int(rgb.shape[0]), int(rgb.shape[1])
    if max_edge and max(src_h, src_w) > max_edge:
        # Same NaN / inf handling as tonemap(), so the box filter never spreads a NaN; the stats come from the
        # whole source (a box filter would hide a one-pixel highlight), the clip percentage from the view.
        flat = np.nan_to_num(np.asarray(rgb, dtype=np.float32), nan=0.0, posinf=np.float32(3.4e38), neginf=0.0)
        u8, st = tonemap(downscale(flat, max_edge), ev, gamma, vt)
        st["min"], st["max"] = float(flat.min()), float(flat.max())
    else:
        u8, st = tonemap(rgb, ev, gamma, vt)
    png = encode_png(u8)
    ms = (time.perf_counter() - t0) * 1000.0
    headers = {"X-C2C-Min": repr(st["min"]), "X-C2C-Max": repr(st["max"]),
               "X-C2C-Clip-Pct": f"{st['clip_pct']:.4f}", "X-C2C-Render-Ms": f"{ms:.1f}",
               "X-C2C-Source-Size": f"{src_w}x{src_h}",
               "Cache-Control": "no-store",
               "Access-Control-Expose-Headers": "X-C2C-Min, X-C2C-Max, X-C2C-Clip-Pct, X-C2C-Render-Ms, "
                                                "X-C2C-Source-Size"}
    return png, headers


def register_routes() -> bool:
    """Register once if the server is up (the Suite's guarded pattern: skip quietly otherwise)."""
    if ROUTES_REGISTERED:
        return True
    try:
        from aiohttp import web
        from server import PromptServer
        from mmx_utils.hdr_a29_jobs import local_request
    except Exception:  # noqa: BLE001
        return False
    server = getattr(PromptServer, "instance", None)
    routes = getattr(server, "routes", None) if server is not None else None
    if routes is None or getattr(routes, "post", None) is None:
        return False

    async def tonemap_preview(request):
        if not local_request(request):
            return web.json_response({"error": "The HDR preview answers the ComfyUI page on this machine only "
                                      "(on another machine, open ComfyUI through an SSH tunnel)."}, status=403)
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return web.json_response({"error": "The body must be JSON."}, status=400)
        import asyncio
        try:
            png, headers = await asyncio.get_running_loop().run_in_executor(None, render, body)
        except PreviewError as exc:
            return web.json_response({"error": str(exc)}, status=exc.status)
        return web.Response(body=png, content_type="image/png", headers=headers)

    routes.post(ROUTE)(tonemap_preview)
    ROUTES_REGISTERED.append(ROUTE)
    return True
