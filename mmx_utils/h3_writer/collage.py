# PORTED FROM: https://github.com/duckyshell/ComfyUI-MiniMaxH3-Prompt-Writer web/media_composer.js
#   (MIT, Copyright (c) 2026 H3 Prompt Writer contributors): preferredRect, rowCandidate, columnCandidate, partitions,
#   candidateScore, smartArrange, arrange, normalizeCanvas.
"""Several pictures on one sheet, each shown whole.

Changed here: no captions and no video sheets; the sheet is made on the server at full depth (the original draws it in the
browser with 8 bits); rows and columns can be asked for; free boxes come from the page.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass
from typing import Any

from .edit_pictures import Picture
from .problems import Problem

BASE_W = 1600
LAYOUTS = ("auto", "2", "3", "grid", "row", "column")
MAX_ITEMS = 9


@dataclass
class Item:
    ar: float
    weight: float = 1.0
    x: float = 0.0
    y: float = 0.0
    w: float = 0.0
    h: float = 0.0


def _rows(groups: list[list[Item]], gap: int) -> list[tuple] | None:
    """[(item, x, y, w, h)]: every row as wide as the sheet allows at one common scale."""
    inner = BASE_W - 2 * gap
    want = lambda it: (math.sqrt(it.weight * it.ar), math.sqrt(it.weight / it.ar))      # noqa: E731
    scale = min((inner - gap * (len(row) - 1)) / sum(want(it)[0] for it in row) for row in groups)
    if scale <= 0:
        return None
    placed, y = [], float(gap)
    for row in groups:
        sizes = [(it, want(it)[0] * scale, want(it)[1] * scale) for it in row]
        high = max(s[2] for s in sizes)
        x = gap + (inner - sum(s[1] for s in sizes) - gap * (len(row) - 1)) / 2
        for it, w, h in sizes:
            placed.append((it, x, y + (high - h) / 2, w, h))
            x += w + gap
        y += high + gap
    return placed


def _columns(groups: list[list[Item]], gap: int) -> list[tuple] | None:
    want = lambda it: (math.sqrt(it.weight * it.ar), math.sqrt(it.weight / it.ar))      # noqa: E731
    widths = [max(want(it)[0] for it in col) for col in groups]
    scale = (BASE_W - 2 * gap - gap * (len(groups) - 1)) / sum(widths)
    if scale <= 0:
        return None
    placed, x = [], float(gap)
    for col, width in zip(groups, widths):
        y = float(gap)
        for it in col:
            w, h = want(it)[0] * scale, want(it)[1] * scale
            placed.append((it, x + (width * scale - w) / 2, y, w, h))
            y += h + gap
        x += width * scale + gap
    return placed


def _partitions(order: list) -> list[list[list]]:
    out = []
    for mask in range(1 << (len(order) - 1)):
        groups = [[order[0]]]
        for i, it in enumerate(order[1:]):
            if mask >> i & 1:
                groups.append([])
            groups[-1].append(it)
        out.append(groups)
    return out


def _sheet(placed: list[tuple], gap: int, ratio: float | None) -> tuple[float, float]:
    w = max(p[1] + p[3] for p in placed) - min(p[1] for p in placed) + 2 * gap
    h = max(p[2] + p[4] for p in placed) - min(p[2] for p in placed) + 2 * gap
    if ratio:
        w = max(w, h * ratio)
        h = w / ratio
    return w, h


def _score(placed: list[tuple] | None, gap: int, ratio: float | None, side: int) -> float:
    if not placed:
        return -math.inf
    w, h = _sheet(placed, gap, ratio)
    smallest = min(min(p[3], p[4]) for p in placed) * side / max(w, h)
    legible, used = min(1.0, smallest / 190), min(1.0, sum(p[3] * p[4] for p in placed) / (w * h))
    if ratio:
        return used * .92 + legible * .08
    fit = min(w / h / (16 / 9), (16 / 9) / (w / h))
    return used * .58 + fit * .34 + legible * .08


def arrange(items: list[Item], layout: str, gap: int, ratio: float | None, side: int) -> tuple[float, float]:
    """Places the items; returns the size of the canvas."""
    n = len(items)
    score = lambda p: _score(p, gap, ratio, side)                                       # noqa: E731
    if layout == "row":
        best = _rows([items], gap)
    elif layout == "column":
        best = _columns([items], gap)
    elif layout == "grid":
        cols = math.ceil(math.sqrt(n))
        best = _rows([items[i:i + cols] for i in range(0, n, cols)], gap)
    elif layout in ("2", "3"):
        k = min(n, int(layout))
        best = _columns([items[i::k] for i in range(k)], gap)
        if n <= 4:
            best = max([best, *(_columns(g, gap) for o in itertools.permutations(items) for g in _partitions(list(o))
                                if len(g) == k)], key=score)
    else:
        orders = [list(items), sorted(items, key=lambda i: -i.weight), sorted(items, key=lambda i: -i.ar),
                  sorted(items, key=lambda i: i.ar), sorted(items, key=lambda i: -abs(math.log(i.ar)))]
        if n <= 4:
            orders += [list(o) for o in itertools.permutations(items)]
        best = max((f(g, gap) for o in orders for g in _partitions(o) for f in (_rows, _columns)), key=score)
    if not best:
        raise Problem("bad_request", "The gap leaves no room for the pictures. Make the gap smaller.", "gap")
    w, h = _sheet(best, gap, ratio)
    x0, y0 = min(p[1] for p in best), min(p[2] for p in best)
    dx = (w - (max(p[1] + p[3] for p in best) - x0)) / 2 - x0
    dy = (h - (max(p[2] + p[4] for p in best) - y0)) / 2 - y0
    for it, x, y, pw, ph in best:
        it.x, it.y, it.w, it.h = x + dx, y + dy, pw, ph
    return w, h


def number(value: Any, name: str, least: float, most: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not least <= value <= most:
        raise Problem("bad_request", f"{name} must be a number from {least:g} to {most:g}.", name)
    return float(value)


def plan(body: dict, sizes: list[tuple[int, int]], ratios: tuple[str, ...]) -> dict[str, Any]:
    """{canvas, output, boxes} of a collage request, without reading a picture."""
    rows = body["items"]
    gap = int(number(body.get("gap", 16), "gap", 0, 64))
    side = int(number(body.get("side", 1536), "side", 256, 4096))
    layout, ratio = body.get("layout", "auto"), body.get("ratio", "auto")
    if layout not in LAYOUTS:
        raise Problem("bad_request", f"layout must be one of: {', '.join(LAYOUTS)}.", "layout")
    if ratio not in ("auto", *ratios):
        raise Problem("bad_request", f"ratio must be auto or one of: {', '.join(ratios)}.", "ratio")
    items = [Item(w / h, number(r.get("weight", 1), "weight", .2, 5)) for r, (w, h) in zip(rows, sizes)]
    free = [r.get("box") for r in rows]
    if any(b is not None for b in free):
        canvas = body.get("canvas")
        if not isinstance(canvas, dict) or not all(isinstance(b, dict) for b in free):
            raise Problem("bad_request", "For free placement every picture needs a box, and the sheet a canvas with w and h.",
                          "box")
        w, h = (number(canvas.get(k), f"canvas.{k}", 16, 20000) for k in "wh")
        for it, b in zip(items, free):
            x, y = (number(b.get(k), f"box.{k}", 0, 20000) for k in "xy")
            bw, bh = (number(b.get(k), f"box.{k}", 1, 20000) for k in "wh")
            if x + bw > w + 1 or y + bh > h + 1:        # a picture is always shown whole
                raise Problem("bad_request", "A picture lies outside the sheet. Move it inside, or make it smaller.", "box")
            it.w = min(bw, bh * it.ar)
            it.h = it.w / it.ar
            it.x, it.y = x + (bw - it.w) / 2, y + (bh - it.h) / 2
    else:
        a, _, b = ratio.partition(":")
        w, h = arrange(items, layout, gap, None if ratio == "auto" else int(a) / int(b), side)
    scale = side / max(w, h)
    return {"canvas": {"w": round(w, 2), "h": round(h, 2)},
            "output": {"width": max(1, round(w * scale)), "height": max(1, round(h * scale))},
            "boxes": [{k: round(getattr(it, k), 2) for k in "xywh"} for it in items]}


def colour(text: Any) -> tuple[float, float, float] | None:
    """#rrggbb -> 0..1, or None for transparent."""
    if text == "transparent":
        return None
    if not isinstance(text, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", text):
        raise Problem("bad_request", "background must look like #1a2b3c, or be: transparent.", "background")
    return tuple(int(text[i:i + 2], 16) / 255 for i in (1, 3, 5))


def _resized(px: Any, w: int, h: int, linear: bool) -> Any:
    """Float resize, colours multiplied with the alpha. Linear light gets a filter without overshoot."""
    import numpy as np
    from PIL import Image
    how = Image.Resampling.BILINEAR if linear else Image.Resampling.LANCZOS
    out = np.stack([np.asarray(Image.fromarray(px[..., c]).resize((w, h), how)) for c in range(px.shape[2])], axis=2)
    return out if linear else np.clip(out, 0, 1)


def draw(layout: dict, pictures: Any, linear: bool, depth: str, background: tuple | None, check) -> Picture:
    """pictures: read one after the other, so only one large picture is in memory at a time."""
    import numpy as np
    import torch
    from mmx_utils.hdr_math import srgb_to_linear
    light = lambda a: srgb_to_linear(torch.from_numpy(np.ascontiguousarray(a, np.float32))).numpy()     # noqa: E731
    W, H = layout["output"]["width"], layout["output"]["height"]
    scale = W / layout["canvas"]["w"]
    sheet = np.zeros((H, W, 4), np.float32)
    if background is not None:
        sheet[..., :3] = light(np.asarray(background, np.float32)) if linear else background
        sheet[..., 3] = 1
    for box, picture in zip(layout["boxes"], pictures):
        check()
        x0, y0 = round(box["x"] * scale), round(box["y"] * scale)
        w, h = max(1, round(box["w"] * scale)), max(1, round(box["h"] * scale))
        px = picture.pixels
        a = px[..., 3:] if picture.alpha else np.ones((*px.shape[:2], 1), np.float32)
        rgb = light(px[..., :3]) if linear and not picture.linear else px[..., :3]
        px = _resized(np.concatenate([rgb * a, a], axis=2), w, h, linear)
        l, t, r, b = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
        if r <= l or b <= t:
            continue
        px = px[t - y0:b - y0, l - x0:r - x0]
        sheet[t:b, l:r] = px + sheet[t:b, l:r] * (1 - px[..., 3:])
    if background is not None:
        sheet = sheet[..., :3]
    else:
        sheet[..., :3] = np.where(sheet[..., 3:] > 0, sheet[..., :3] / np.maximum(sheet[..., 3:], 1e-8), 0)
    return Picture(np.ascontiguousarray(sheet), depth, linear)
