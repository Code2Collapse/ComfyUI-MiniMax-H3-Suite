# SPDX-License-Identifier: GPL-3.0-or-later
"""Helpers for "H3 Plate + Faces": plain arithmetic, no model calls.

Finding (tiles, merge) -> linking (ids in a shot, across cuts, across runs) -> size and boxes -> clips -> crop and
paste, plus the full-denoise guard, the cache key and the pass count. A frame range is always [first, last).

A box is {"x", "y", "width", "height"} in frame pixels, the format of core SAM3_Detect and of the paste functions.
Numbers marked GUESS are not measured; the GPU comparison has to set them.
"""
from __future__ import annotations

import hashlib
import math
import os
import uuid
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from . import body_double as BD
from . import face_refine as FR
from . import h3_job as J
from . import open_regen_ic as IC
from . import seam_lock as SL
from . import subject_track as ST
from .color_space import is_scene_linear
from .h3_constants import CANVAS_MULTIPLE, MAX_PIXELS, video_latent_t
from .h3_grid import is_h3_compatible, snap_frame_count
from .interrupt_check import check as _stop_check
from .remake import _tail_indices
from .tiled_diffusion import axis_tiles

TILE, TILE_OVERLAP = 960, 240           # GUESS: px; 960 is what YuNet reads, the overlap is 25 %
SAME_OVERLAP = 0.5                      # GUESS: two finds of one face share this much (IoU)
INSIDE, INSIDE_SIZE = 0.8, 0.3          # GUESS: a face box inside a head box is one face, unless it is far smaller
LINK_MIN, LINK_MARGIN = 0.4, 0.15       # GUESS: linking from frame to frame (look - half the step in face sizes)
LOOK_NEW, LOOK_SAME, LOOK_MARGIN = 0.6, 0.85, 0.05   # GUESS: colour likeness: under NEW another face, over SAME the same
CROP_FACTOR, CROP_FACTOR_MIN = 2.5, 1.25
CANVAS = 768
CANVAS_MAX = int(math.sqrt(MAX_PIXELS)) // CANVAS_MULTIPLE * CANVAS_MULTIPLE     # 992: the largest trained square
ENLARGE_MAX_PIXELS = 3840 * 2176        # the largest picture the enlarge step makes
TINY_FACE = 24                          # GUESS: px
STEADY = 13                             # GUESS: frames of smoothing on the face box
HANDLE, BLEND = 8, 8                    # GUESS: frames before / after a face, frames faded between two clips


# ── 1. finding ───────────────────────────────────────────────────────────────────────────────────────────────────

def plan_tiles(width: int, height: int, tile: int = TILE, overlap: int = TILE_OVERLAP) -> list[tuple[int, int, int, int]]:
    """Overlapping tiles (x0, y0, x1, y1) that cover the frame. [] when one tile would hold all of it: the search of
    the whole frame does that already. ``tile`` and ``overlap`` are even."""
    cols, rows = axis_tiles(width, tile, overlap), axis_tiles(height, tile, overlap)
    if len(cols) == len(rows) == 1:
        return []
    return [(x0, y0, x1, y1) for y0, y1 in rows for x0, x1 in cols]


def _clip(box, view) -> tuple[float, float, float, float]:
    return max(box[0], view[0]), max(box[1], view[1]), min(box[2], view[2]), min(box[3], view[3])


def _union(a, b) -> tuple:
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _mask_in(d: dict, view) -> torch.Tensor:
    """The mask of ``d`` inside ``view`` (whole pixels)."""
    m, mx, my = d["mask"]
    x0, y0, x1, y1 = (int(v) for v in view)
    out = torch.zeros((y1 - y0, x1 - x0), dtype=torch.bool)
    a0, b0, a1, b1 = _clip((mx, my, mx + m.shape[1], my + m.shape[0]), (x0, y0, x1, y1))
    if a1 > a0 and b1 > b0:
        out[b0 - y0:b1 - y0, a0 - x0:a1 - x0] = m[b0 - my:b1 - my, a0 - mx:a1 - mx]
    return out


def _is_cut(box, view, width: int, height: int) -> bool:
    """Does the box end at a tile edge that is not a frame edge?"""
    mx, my = max(2.0, (view[2] - view[0]) * 0.01), max(2.0, (view[3] - view[1]) * 0.01)
    return ((view[0] > 0 and box[0] <= view[0] + mx) or (view[1] > 0 and box[1] <= view[1] + my)
            or (view[2] < width and box[2] >= view[2] - mx) or (view[3] < height and box[3] >= view[3] - my))


def _same_face(a: dict, b: dict) -> bool:
    """Compared only where both searches could look, so half a face in one tile matches the whole face in another."""
    view = _clip(a["view"], b["view"])
    if _area(view) <= 0:
        return False
    if a["mask"] and b["mask"] and not a["cut"] and not b["cut"]:      # masks tell two overlapping faces apart
        ma, mb = _mask_in(a, view), _mask_in(b, view)
        sa, sb, both = float(ma.sum()), float(mb.sum()), float((ma & mb).sum())
    else:
        ca, cb = _clip(a["box"], view), _clip(b["box"], view)
        sa, sb, both = _area(ca), _area(cb), _area(_clip(ca, cb))
    if min(sa, sb) <= 0:
        return False
    return (both / (sa + sb - both) >= SAME_OVERLAP
            or (both / min(sa, sb) >= INSIDE and min(sa, sb) / max(sa, sb) >= INSIDE_SIZE))


def _absorb(keep: dict, d: dict) -> None:
    if keep["cut"] and d["cut"]:                                        # two pieces of one face: join them
        if keep["mask"] and d["mask"]:
            (ma, ax, ay), (mb, bx, by) = keep["mask"], d["mask"]
            area = _union((ax, ay, ax + ma.shape[1], ay + ma.shape[0]), (bx, by, bx + mb.shape[1], by + mb.shape[0]))
            keep["mask"] = (_mask_in(keep, area) | _mask_in(d, area), area[0], area[1])
        keep["box"], keep["view"] = _union(keep["box"], d["box"]), _union(keep["view"], d["view"])
        keep["score"] = max(keep["score"], d["score"])
    if keep["mask"] is None and (keep["cut"] or not d["cut"]):
        keep["mask"] = d["mask"]


def merge_detections(found: list[tuple[Any, list[dict]]], width: int, height: int) -> list[dict]:
    """One entry per face, in frame pixels, from the searches of one frame.

    ``found``: (tile or None for the whole frame, detections). A detection is a box dict in the pixels of its tile,
    with optional "score" and "mask" [tile height, tile width]. Returns box dicts with "score" and "mask" (bool
    [height, width], or None), left to right. The order of the input does not matter. A whole find wins over a piece
    cut by a tile edge; pieces alone are joined. Boxes with NaN or without area are left out."""
    todo = []
    for tile, dets in found:
        view = (0, 0, int(width), int(height)) if tile is None else tuple(int(v) for v in tile)
        for d in dets:
            box = ST._xyxy(d)
            if not all(math.isfinite(v) for v in box):
                continue
            box = _clip([v + view[k % 2] for k, v in enumerate(box)], view)
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            score, mask = float(d.get("score", 1.0)), d.get("mask")
            if mask is not None:
                m = torch.as_tensor(mask).detach().cpu() > 0.5          # NaN counts as outside
                if tuple(m.shape) != (view[3] - view[1], view[2] - view[0]):
                    raise ValueError(f"A face mask is {tuple(m.shape)} but its search area is "
                                     f"{(view[3] - view[1], view[2] - view[0])} (height, width).")
                b = BD.bbox(m)
                mask = None
                if b is not None:
                    x0, y0, x1, y1 = (int(v) for v in b)
                    mask = (m[y0:y1, x0:x1].clone(), x0 + view[0], y0 + view[1])
            todo.append({"box": box, "view": view, "score": score if math.isfinite(score) else 0.0, "mask": mask,
                         "cut": _is_cut(box, view, width, height)})
    while True:
        todo.sort(key=lambda d: (d["cut"], -d["score"], -_area(d["box"]), d["box"], d["view"]))
        kept: list[dict] = []
        for d in todo:
            same = next((k for k in kept if _same_face(k, d)), None)
            if same is None:
                kept.append(d)
            else:
                _absorb(same, d)
        if len(kept) == len(todo):
            break
        todo = kept                                                     # a joined face may now meet its next piece
    frame = (0, 0, int(width), int(height))
    return [{"x": d["box"][0], "y": d["box"][1], "width": d["box"][2] - d["box"][0], "height": d["box"][3] - d["box"][1],
             "score": d["score"], "mask": None if d["mask"] is None else _mask_in(d, frame)}
            for d in sorted(kept, key=lambda d: d["box"])]


# ── 2. linking ───────────────────────────────────────────────────────────────────────────────────────────────────

def seen_faces(frame: torch.Tensor, boxes: list[dict]) -> list[dict]:
    """The merged detections of one frame as subject_track candidates (box corners, mask, colour histogram). Takes any
    float type and NaN pixels."""
    clean = torch.nan_to_num(torch.as_tensor(frame).float(), nan=0.0, posinf=1.0, neginf=0.0)
    masks = [ST.box_mask(ST._xyxy(b), *clean.shape[:2]) if b.get("mask") is None else b["mask"] for b in boxes]
    return ST.candidates(clean, boxes, masks)


def _likeness(hist, cands: list[dict]) -> list[float]:
    """Colour likeness 0..1 of each candidate. Position does not count."""
    out = [0.0] * len(cands)
    for r in ST.rank_reid(1, [{"index": k, "box": (0, 0, 0, 0), "area": 0, "hist": c["hist"]}
                              for k, c in enumerate(cands)], hist, None, motion_weight=0.0):
        out[r["index"]] = r["score"]
    return out


def match_one_to_one(scores, min_score: float, margin: float, floor: float | None = None) -> tuple[dict, dict]:
    """(pairs {row: column}, unclear {row: {"cols": [...], "why": text}}) with the best total score.

    A pair is accepted by subject_track.decide: at least ``min_score``, and every other complete matching is worse by
    ``margin`` or more. Under ``floor`` (default ``min_score``) a pair is impossible; between the two it is unclear.
    Rows that could take part in an unclear pair are unclear too. Rows in neither dict have no partner."""
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 2 or 0 in s.shape:
        return {}, {}
    floor = min_score if floor is None else floor
    never = -1e6
    s = np.where(np.isfinite(s) & (s >= floor), s, never)
    rows, cols = s.shape
    alone = np.full((rows, rows), floor - margin - 1e-9)                # a row may stay without a partner

    def solve(m):
        r, c = linear_sum_assignment(np.concatenate([m, alone], 1), maximize=True)
        return {int(i): int(j) for i, j in zip(r, c) if j < cols}, float(np.concatenate([m, alone], 1)[r, c].sum())

    best, total = solve(s)
    pairs, unclear = {}, {}
    for i, j in best.items():
        without = s.copy()
        without[i, j] = never
        other, second = solve(without)
        state, why = ST.decide([{"index": j, "score": s[i, j]},
                                {"index": other.get(i, "none"), "score": s[i, j] - (total - second)}],
                               min_score=min_score, margin=margin)
        if state == "accept":
            pairs[i] = j
            continue
        close = total - second < margin
        for r in range(rows):
            if r == i or (close and best.get(r) != other.get(r)):
                u = unclear.setdefault(r, {"cols": set(), "why": why})
                u["cols"] |= {c for c in (best.get(r), other.get(r) if close else None) if c is not None}
    return pairs, {r: {"cols": sorted(u["cols"]), "why": u["why"]} for r, u in unclear.items() if r not in pairs}


def _link_score(t: dict, frame: int, c: dict, look: float) -> float:
    """Likeness minus half the distance from the expected place, in face sizes. After an unclear moment the place says
    nothing about who is who, so only the look counts."""
    gap = frame - t["frames"][-1]
    last, k = t["boxes"][-1], min(4, len(t["boxes"]) - 1)
    cx, cy = (last[0] + last[2]) / 2, (last[1] + last[3]) / 2
    if k:
        old, step = t["boxes"][-1 - k], gap / (t["frames"][-1] - t["frames"][-1 - k])
        cx, cy = cx + (cx - (old[0] + old[2]) / 2) * step, cy + (cy - (old[1] + old[3]) / 2) * step
    size = max(last[2] - last[0], last[3] - last[1], 1.0)
    far = FR.continuity_cost(c["box"], (cx, cy, last[3] - last[1])) / size
    if far > 1.0 + 0.5 * (gap - 1):
        return -math.inf
    return look if t["doubt"] else look - 0.5 * far


def link_shot(frames: dict[int, list[dict]], max_gap: int = FR.FADE_BRIDGE_FRAMES) -> tuple[list[dict], list[dict]]:
    """Link the faces of ONE shot: (tracks, unclear sightings). ``frames``: {frame: seen_faces(...)}.

    A track: "frames", "boxes", "hist", "maybe" (numbers of tracks it might continue; empty = clear). When two faces
    cannot be told apart, neither track takes the frame; after more than ``max_gap`` missed frames new tracks start
    and name the old ones in "maybe". Tracks never swap by guess. An unclear sighting: "frame", "box", "maybe", "why"."""
    tracks: list[dict] = []
    loose: list[dict] = []
    for f in sorted(frames):
        _stop_check()
        cands = sorted(frames[f], key=lambda c: tuple(c["box"]))
        live = [k for k, t in enumerate(tracks) if f - t["frames"][-1] <= max_gap + 1]
        scores = [[_link_score(tracks[k], f, c, v) for c, v in zip(cands, _likeness(tracks[k]["hist"], cands))]
                  for k in live]
        pairs, unclear = match_one_to_one(scores, LINK_MIN, LINK_MARGIN) if cands else ({}, {})
        for i, j in pairs.items():
            t = tracks[live[i]]
            t["frames"].append(f)
            t["boxes"].append(list(cands[j]["box"]))
            t["hist"] = 0.8 * t["hist"] + 0.2 * cands[j]["hist"]
            t["doubt"] = False
        for i in unclear:
            tracks[live[i]]["doubt"] = True
        for j, c in enumerate(cands):
            if j in pairs.values():
                continue
            who = [live[i] for i, u in unclear.items() if j in u["cols"]]
            if who:
                loose.append({"frame": f, "box": list(c["box"]), "maybe": who,
                              "why": next(u["why"] for u in unclear.values() if j in u["cols"])})
                continue
            lost = [k for k, t in enumerate(tracks) if t["doubt"] and k not in live
                    and _likeness(t["hist"], [c])[0] >= LOOK_NEW]
            tracks.append({"frames": [f], "boxes": [list(c["box"])], "hist": c["hist"], "maybe": lost, "doubt": False})
    for t in tracks:
        del t["doubt"]
    return tracks, loose


def join_tracks(shots: list[list[dict]], likeness: Callable[[dict, dict], float] | None = None,
                new: float = LOOK_NEW, same: float = LOOK_SAME, margin: float = LOOK_MARGIN) -> list[dict]:
    """Give tracks of all shots a face number, one to one, by look only (after a cut the position means nothing).

    Returns the tracks in time order, each with "shot", "face" and "unclear" ("" or the reason). An unclear track gets a
    new number and lists the possible ones in "maybe_face". ``likeness(face, track)`` replaces the colour test, for
    example with InsightFace vectors; give thresholds that fit it."""
    todo = [dict(t, shot=s, unclear="", maybe_face=[]) for s, ts in enumerate(shots) for t in ts]
    todo.sort(key=lambda t: (t["shot"], t["frames"][0], tuple(t["boxes"][0])))
    faces: list[dict] = []
    done: list[dict] = []
    while todo:
        wave = [todo[0]]                                # tracks seen at the same time are different faces
        for t in todo[1:]:
            if t["shot"] == wave[0]["shot"] and t["frames"][0] <= min(w["frames"][-1] for w in wave):
                wave.append(t)
        todo = [t for t in todo if not any(t is w for w in wave)]
        table = []
        for face in faces:
            row = _likeness(face["hist"], wave) if likeness is None else [float(likeness(face, t)) for t in wave]
            busy = [any(o["shot"] == t["shot"] and o["frames"][-1] >= t["frames"][0] for o in face["tracks"]) for t in wave]
            table.append([-math.inf if b else v for v, b in zip(row, busy)])
        pairs, unclear = match_one_to_one(table, same, margin, new)
        owner = {j: i for i, j in pairs.items()}
        for j, t in enumerate(wave):
            i = owner.get(j)
            if i is None:
                t["maybe_face"] = [r for r, u in unclear.items() if j in u["cols"]]
                if t["maybe_face"]:
                    t["unclear"] = next(u["why"] for u in unclear.values() if j in u["cols"])
                elif t["maybe"]:
                    t["unclear"] = "two faces met and could not be told apart after that"
                i = len(faces)
                faces.append({"tracks": [], "hist": None})
            face = faces[i]
            t["face"] = i
            face["tracks"].append(t)
            face["hist"] = np.average([o["hist"] for o in face["tracks"]], axis=0,
                                      weights=[len(o["frames"]) for o in face["tracks"]])
            done.append(t)
    return sorted(done, key=lambda t: (t["shot"], t["frames"][0], tuple(t["boxes"][0])))


def match_saved_faces(saved: dict[str, dict], found: list[dict], width: int, height: int,
                      same_plate: bool = False) -> dict[str, dict]:
    """The new ``faces_json`` after a run. ``saved``: the old one, keyed by subject id. ``found``: per face "frame",
    "box" (corners in pixels) and "hist".

    Each entry has "state": "same" (settings kept), "new", "unclear" (new id, no picture, "maybe" lists the saved ids)
    or "gone" (kept, not found now), and "found" (index in ``found``, or None). Likeness decides, never the position, so
    a new seed or another order cannot hand a picture to another person. ``same_plate``: the plate has the same cache
    key as when ``saved`` was written; only then the same place in the same frame is proof."""
    sides = (max(width, 1), max(height, 1)) * 2
    part = [[float(v) / sides[k] for k, v in enumerate(f["box"])] for f in found]
    ids = sorted(saved)
    owner: dict[int, str] = {}
    if same_plate:
        table = [[FR.iou(saved[i]["box"], b) if int(saved[i]["frame"]) == int(f["frame"]) else -math.inf
                  for f, b in zip(found, part)] for i in ids]
        owner = {j: ids[i] for i, j in match_one_to_one(table, SAME_OVERLAP, 0.1)[0].items()}
    rows = [i for i in ids if i not in owner.values()]
    cols = [j for j in range(len(found)) if j not in owner]
    pairs, unclear = match_one_to_one([_likeness(np.asarray(saved[i]["hist"]), [found[j] for j in cols]) for i in rows],
                                      LOOK_SAME, LOOK_MARGIN, LOOK_NEW)
    owner.update({cols[j]: rows[i] for i, j in pairs.items()})
    out = {i: dict(saved[i], state="gone", found=None) for i in ids if i not in owner.values()}
    used = {str(e.get("label", "")) for e in saved.values()}
    order = sorted(range(len(found)), key=lambda j: (found[j]["frame"], tuple(found[j]["box"])))
    for j in order:
        f = found[j]
        entry = {"frame": int(f["frame"]), "box": [round(v, 6) for v in part[j]],
                 "hist": [round(float(v), 6) for v in f["hist"]], "found": j}
        if j in owner:
            old = {k: v for k, v in saved[owner[j]].items() if k not in ("maybe", "why")}
            out[owner[j]] = {**old, **entry, "state": "same"}
            continue
        sid, n = ST.subject_id(f["frame"], f["box"], width, height), 1
        while sid in saved or sid in out:               # the same place in a new picture can be another person
            n += 1
            sid = f"{sid.split('-')[0]}-{n}"
        label = next(f"F{k}" for k in range(1, len(used) + 2) if f"F{k}" not in used)
        used.add(label)
        maybe = [rows[i] for i, u in unclear.items() if cols.index(j) in u["cols"]]
        out[sid] = {"label": label, **entry, "on": True, "picture": "", "prompt": "",
                    "state": "unclear" if maybe else "new"}
        if maybe:
            out[sid]["maybe"] = maybe
            out[sid]["why"] = next(u["why"] for u in unclear.values() if cols.index(j) in u["cols"])
    return out


# ── 3. size ──────────────────────────────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FaceSize:
    """How one face is made. ``passes`` 0 = the plate face stays. ``made`` = side of the finished face picture."""
    canvas: int
    crop_factor: float
    gain: float                 # made size / shown size, at the largest frame
    passes: int
    made: int
    note: str


def face_pixels(boxes: list) -> float:
    """The longer side of the face at its largest frame, steadied over time as plan_boxes does it. 0.0 = no face."""
    filled = _filled(boxes)
    return max((r[3] for r in BD.plan_crops(filled, 10 ** 9, 10 ** 9, 1.0, margin=1.0)), default=0.0) if filled else 0.0


def face_size(face_px: float, width: int, height: int, real_frames: int, can_enlarge: bool = True,
              canvas: int = CANVAS, crop_factor: float = CROP_FACTOR) -> FaceSize:
    """gain = canvas / (crop factor x face_px), and it must be 1 or more: a face is never pasted from a picture smaller
    than it is shown. In order: canvas 768; a larger canvas up to 992; a tighter crop down to 1.25; a second enlarge
    pass; or the plate face stays, and ``note`` says why. ``real_frames``: frames of the shot, for the enlarge step."""
    short = min(int(width), int(height))
    if not math.isfinite(face_px) or face_px <= 0:
        return FaceSize(canvas, crop_factor, 0.0, 0, 0, "No face size was measured, so the plate is kept.")
    shown = f"This face is {face_px:.0f} px"
    if face_px > short:
        return FaceSize(canvas, 1.0, 0.0, 0, 0, f"{shown}, larger than the {short} px square that fits in the frame. "
                                                "The plate face is kept.")
    widest = min(float(crop_factor), short / face_px)               # a crop cannot be larger than the frame
    tightest = min(CROP_FACTOR_MIN, widest)
    note = f"{shown}, under {TINY_FACE} px: its detail is invented." if face_px < TINY_FACE else ""
    for side in range(canvas, max(canvas, CANVAS_MAX) + 1, CANVAS_MULTIPLE):
        if side >= widest * face_px:
            return FaceSize(side, widest, side / (widest * face_px), 1, side, note)
    factor = math.floor(side / face_px * 100) / 100                 # the widest crop that is still made large enough
    if factor >= tightest:
        return FaceSize(side, factor, side / (factor * face_px), 1, side, note)
    made = math.ceil(tightest * face_px / CANVAS_MULTIPLE) * CANVAS_MULTIPLE
    why = ("the enlarge step is not available" if not can_enlarge else
           f"the enlarge step needs {IC.MIN_REAL_FRAMES} frames and the shot has {real_frames}"
           if real_frames < IC.MIN_REAL_FRAMES else
           f"its picture would be {made} px wide, over the enlarge limit" if made * made > ENLARGE_MAX_PIXELS else "")
    if why:
        return FaceSize(side, tightest, side / (tightest * face_px), 0, 0,
                        f"{shown}, too large for one pass, and {why}. The plate face is kept.")
    return FaceSize(side, tightest, made / (tightest * face_px), 2, made,
                    f"{shown}: made at {side} px, then enlarged to {made} px.")


# ── 4. boxes, crop, paste ────────────────────────────────────────────────────────────────────────────────────────

def _usable(box) -> bool:
    return box is not None and all(math.isfinite(v) for v in box) and box[2] > box[0] and box[3] > box[1]


def _filled(boxes: list) -> list | None:
    """Corner boxes without gaps or detector noise: None, NaN and empty boxes become straight lines between their
    neighbours, then every side is steadied. Without this the crop size pulses with the noise."""
    ok = np.array([_usable(b) for b in boxes], bool)
    if not ok.any():
        return None
    a = np.array([b if good else (0, 0, 0, 0) for b, good in zip(boxes, ok)], np.float64)
    return np.stack([FR.smooth(FR.interp_gaps(a[:, k], ok), STEADY, trend=True) for k in range(4)], 1).tolist()


def track_boxes(track: dict) -> tuple[int, list]:
    """(first frame, one box or None per frame) of a track."""
    at = dict(zip(track["frames"], track["boxes"]))
    return track["frames"][0], [at.get(f) for f in range(track["frames"][0], track["frames"][-1] + 1)]


def plan_boxes(boxes: list, width: int, height: int, size: FaceSize) -> list[dict]:
    """One square whole-pixel crop box per frame, steady over time and inside the frame. ``boxes``: corners or None per
    frame of ONE shot. Crop, mask and paste all use exactly these numbers. [] = no face, or the plate face stays."""
    filled = _filled(boxes)
    if filled is None or not size.passes:
        return []

    def place(at, side, face, k, end):
        at = round(at)
        if _usable(face):                                           # slide to hold a face that moves faster than the plan
            low, high = math.ceil(face[k + 2]) - side, math.floor(face[k])
            at = min(max(at, low), high) if low <= high else at
        return min(max(at, 0), end - side)

    out = []
    for face, (x, y, w, _) in zip(boxes, BD.plan_crops(filled, width, height, 1.0, margin=size.crop_factor)):
        side = max(2, min(round(w), width, height, size.made))      # never larger than the picture that fills it
        out.append({"x": place(x, side, face, 0, width), "y": place(y, side, face, 1, height), "width": side,
                    "height": side, "metadata": {"mmx_crop_size": [size.made, size.made]}})
    return out


def crop_faces(frames: torch.Tensor, boxes: list[dict], side: int, *, resize_image) -> torch.Tensor:
    """[n, side, side, C] float32 crops for the model. NaN becomes 0. ``resize_image(picture, w, h)`` is the same
    function the paste uses. ``frames[k]`` belongs to ``boxes[k]``. For masks, give frames [n, h, w, 1]."""
    if len(frames) != len(boxes):
        raise ValueError(f"There are {len(frames)} frames but {len(boxes)} face boxes.")
    out = frames.new_zeros((len(boxes), side, side, frames.shape[-1]), dtype=torch.float32)
    for k, b in enumerate(boxes):
        _stop_check()
        x, y, w, h = b["x"], b["y"], b["width"], b["height"]
        out[k] = resize_image(_finite(frames[k, y:y + h, x:x + w]), side, side)
    return out


def _finite(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(x.float(), nan=0.0, posinf=1.0, neginf=0.0)


def split_shared_pixels(boxes: list[dict], masks: list[torch.Tensor], depth: list[float] | None = None,
                        ) -> tuple[list[torch.Tensor], float]:
    """(masks without shared pixels, shared part of the smallest face 0..1) for the faces of ONE frame.

    ``masks[k]`` [height, width] fits ``boxes[k]``. A shared pixel goes to the face whose mask holds it more; when equal
    to the nearer face (``depth``: smaller = nearer), then to the larger one."""
    out = [_finite(m).clamp(0, 1).clone() for m in masks]
    plain = [m.clone() for m in out]
    shared = 0.0
    for a in range(len(out)):
        for b in range(a + 1, len(out)):
            A, B = (ST._xyxy(boxes[k]) for k in (a, b))
            x0, y0, x1, y1 = (int(v) for v in _clip(A, B))
            if x1 <= x0 or y1 <= y0:
                continue
            sa, sb = (np.s_[y0 - int(o[1]):y1 - int(o[1]), x0 - int(o[0]):x1 - int(o[0])] for o in (A, B))
            ma, mb = plain[a][sa], plain[b][sb]
            both = (ma > 0) & (mb > 0)
            least = min(int((plain[a] > 0).sum()), int((plain[b] > 0).sum()))
            shared = max(shared, float(both.sum()) / max(1, least))
            near = [(0.0 if depth is None else float(depth[k]), -float((plain[k] > 0).sum()), k) for k in (a, b)]
            to_a = (ma > mb) | ((ma == mb) & (near[0] < near[1]))
            out[a][sa] = torch.where(both & ~to_a, 0.0, out[a][sa])
            out[b][sb] = torch.where(both & to_a, 0.0, out[b][sb])
    return out, shared


def paste_face(done: torch.Tensor, given: torch.Tensor, made: torch.Tensor, boxes: list[dict], masks: torch.Tensor,
               *, resize_image, resize_mask, feather: int = 8, lock: SL.LockSettings | None = None, air=None,
               scene_linear: bool | None = None) -> dict:
    """Paste one face into ``done`` (the frames of its span, changed in place) with seam_lock.locked_paste_frames, on
    the area around the boxes only. Returns {"ledger", "info", "outside_change"}; outside_change must be 0.0.

    ``given``: the crops the model received (crop_faces); ``made``: the crops it returned; ``masks``: [n, h, w] of the
    crop. A pixel the model did not change keeps the plate's own bits, also when box and crop sizes differ, and so does
    every pixel outside the mask: NaN, HDR light and the float type included."""
    n = len(boxes)
    if not (len(done) == len(given) == len(made) == len(masks) == n):
        raise ValueError(f"Frames, crops, masks and boxes must be equally long; they are {len(done)}, {len(given)}, "
                         f"{len(made)}, {len(masks)} and {n}.")
    if not n:
        return {"ledger": [], "info": {}, "outside_change": 0.0}
    height, width = done.shape[1:3]
    corners = [ST._xyxy(b) for b in boxes]
    # one spare pixel: the paste fades at a box edge, except where it thinks the frame ends
    x0, y0 = (max(0, int(min(c[k] for c in corners)) - 1) for k in (0, 1))
    x1, y1 = (min(end, int(max(c[k] for c in corners)) + 1) for k, end in ((2, width), (3, height)))
    area = done[:, y0:y1, x0:x1]
    plate = _finite(area)
    size = [int(made.shape[2]), int(made.shape[1])]
    local = [{"x": b["x"] - x0, "y": b["y"] - y0, "width": b["width"], "height": b["height"],
              "metadata": {"mmx_crop_size": size}} for b in boxes]
    masks = _finite(masks)
    if scene_linear is None:
        scene_linear = is_scene_linear(plate)
    pasted, ledger, info, _ = SL.locked_paste_frames(
        made.float(), plate, local, feather, masks, "exact outside mask", lock or SL.LockSettings(),
        resize_image=resize_image, resize_mask=resize_mask, air=air, scene_linear=scene_linear)
    outside = 0.0
    for k, b in enumerate(local):
        x, y, w, h = b["x"], b["y"], b["width"], b["height"]
        new = pasted[k] != plate[k]
        inside = torch.zeros(new.shape[:2], dtype=torch.bool, device=new.device)
        inside[y:y + h, x:x + w] = True
        change = (pasted[k] - plate[k]).abs()[~inside]
        outside = max(outside, float(change.max()) if change.numel() else 0.0, ledger[k]["max_change_where_preserved"])
        if given.shape == made.shape:
            touched = (given[k] != made[k]).any(-1).float()[None, None]
            touched = F.interpolate(touched, size=(h, w), mode="area" if h <= touched.shape[-2] else "nearest")
            touched = F.max_pool2d(touched, 9, 1, 4)[0, 0] > 0          # the resize reads up to 3 pixels around
            inside[y:y + h, x:x + w] = touched.to(inside.device)
        new &= inside[..., None]
        held = torch.zeros_like(inside)                                 # a broken plate pixel under the mask is replaced
        held[y:y + h, x:x + w] = resize_mask(masks[k], w, h).to(held.device) > SL._MASK_ZERO_EPS
        new |= ~torch.isfinite(area[k]) & (held & inside)[..., None]
        area[k] = torch.where(new, pasted[k].to(area.dtype), area[k])
    return {"ledger": ledger, "info": info, "outside_change": outside}


# ── 5. clips ─────────────────────────────────────────────────────────────────────────────────────────────────────

def plan_clips(first: int, last: int, shot: tuple[int, int], handle: int = HANDLE, blend: int = BLEND,
               shortest: int = IC.FRAME_MIN, longest: int = IC.FRAME_MAX) -> list[dict]:
    """Legal H3 clips (17k+5 frames) that deliver the frames [first, last) of a face exactly once.

    Each clip: "frames" (the plate frame for every clip frame; real frames of the shot first, then mirrored ones),
    "use" [a, b) the frames it delivers, "at" where frame a sits in the clip, "blend" how many of them fade in from the
    clip before, "mirrored" how many frames are padding."""
    s0, s1 = int(shot[0]), int(shot[1])
    if not s0 <= first < last <= s1:
        raise ValueError(f"The face frames {first} to {last} are not inside the shot {s0} to {s1}.")
    if not (is_h3_compatible(shortest) and is_h3_compatible(longest) and shortest <= longest):
        raise ValueError(f"Clip lengths must be 17k+5 frames, such as 124 or 362; got {shortest} to {longest}.")
    if handle < 0 or blend < 0 or handle + blend >= shortest:
        raise ValueError(f"handle ({handle}) + blend ({blend}) must be shorter than the shortest clip ({shortest}).")
    lo, hi = max(s0, first - handle), min(s1, last + handle)
    length = max(shortest, snap_frame_count(hi - lo))
    if length <= longest:
        parts = [(lo, hi, [first, last])]
    else:
        def plan(n):
            return J.plan_segments(lo, hi - lo, segment_frames=n, blend=blend)
        fewest = len(plan(longest))
        length = next(n for n in range(shortest, longest + 1, 17) if len(plan(n)) == fewest)
        parts = [(s["global"][0], min(s["global"][0] + length, hi), [max(first, s["accepted"][0]), min(last, s["accepted"][1])])
                 for s in plan(length)]
        parts = [p for p in parts if p[2][0] < p[2][1]]
    clips = []
    for k, (a, b, use) in enumerate(parts):
        b = min(s1, max(b, a + length))
        a = max(s0, b - length)
        idx = list(range(a, b))
        pad = length - len(idx)
        idx += [a + i for i in _tail_indices(len(idx), pad, "ping-pong")]
        clips.append({"frames": idx, "use": use, "at": use[0] - a, "blend": min(blend, use[1] - use[0]) if k else 0,
                      "mirrored": pad})
    wrong = J.check_tiling([{"id": k, "accepted": c["use"]} for k, c in enumerate(clips)], first, last - first)
    if wrong:
        raise RuntimeError("The clip plan loses or doubles frames: " + "; ".join(wrong))
    return clips


def join_clips(made: list[torch.Tensor], clips: list[dict]) -> torch.Tensor:
    """The delivered frames of plan_clips in order. Equal frames stay bit-identical through the fade."""
    for m, c in zip(made, clips, strict=True):
        if len(m) != len(c["frames"]):
            raise ValueError(f"A clip has {len(m)} frames; {len(c['frames'])} were planned.")
    first = clips[0]["use"][0]
    out = made[0].new_empty((clips[-1]["use"][1] - first, *made[0].shape[1:]))
    for k, (m, c) in enumerate(zip(made, clips)):
        a, b = c["use"]
        out[a - first:b - first] = m[c["at"]:c["at"] + b - a]
        for j in range(c["blend"]):
            old, new = made[k - 1][a + j - clips[k - 1]["frames"][0]], m[c["at"] + j]
            out[a - first + j] = torch.where(old == new, new, old + (new - old) * ((j + 1) / (c["blend"] + 1)))
    return out


# ── 6. full-denoise guard ────────────────────────────────────────────────────────────────────────────────────────

def require_full_denoise(sigmas, sigma_max: float, what: str = "This schedule") -> None:
    """Stop before sampling unless the schedule starts at the model's sigma_max or above (the test of core
    Sampler.max_denoise). ``sigma_max`` comes from the loaded model: model_sampling.sigma_max."""
    values = [float(v) for v in sigmas]
    top = float(sigma_max)
    if len(values) < 2 or not all(math.isfinite(v) for v in values) or not math.isfinite(top):
        raise ValueError(f"{what} is not usable: it needs at least two sigmas and no NaN or infinite values.")
    if not (math.isclose(top, values[0], rel_tol=1e-5) or values[0] > top):
        raise ValueError(f"{what} starts at sigma {values[0]:g}, which is a partial pass (full is {top:g}). "
                         "Use hf8 or a full schedule.")


# ── 7. cache key ─────────────────────────────────────────────────────────────────────────────────────────────────

_TOKENS: "weakref.WeakKeyDictionary[Any, str]" = weakref.WeakKeyDictionary()


def tensor_digest(t: torch.Tensor) -> str:
    """sha256 of type, shape and every byte, read frame by frame so a long clip is not copied. Any dtype."""
    t = t.detach()
    d = hashlib.sha256(f"{t.dtype}{tuple(t.shape)}".encode())
    for part in (t if t.ndim > 2 else t[None]):
        _stop_check()
        d.update(part.reshape(-1).cpu().contiguous().view(torch.uint8).numpy())
    return d.hexdigest()


def _key_part(v: Any) -> Any:
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, np.ndarray):
        v = torch.from_numpy(np.ascontiguousarray(v))
    if isinstance(v, torch.Tensor):
        return ["tensor", tensor_digest(v)]
    if getattr(v, "is_nested", False):                                  # core's picture + sound latent
        return ["nested", [_key_part(x) for x in v.unbind()]]
    if isinstance(v, Path):
        s = os.stat(v)
        return ["file", str(v.resolve()), s.st_size, s.st_mtime_ns]
    if isinstance(v, dict):
        return ["dict", sorted(([repr(k), _key_part(x)] for k, x in v.items()), key=lambda p: p[0])]
    if isinstance(v, (list, tuple)):
        return ["list", [_key_part(x) for x in v]]
    patches = getattr(v, "patches_uuid", None) or getattr(getattr(v, "patcher", None), "patches_uuid", None)
    if patches is not None:
        return ["model", str(patches), _TOKENS.setdefault(v, uuid.uuid4().hex)]
    raise TypeError(f"A {type(v).__name__} cannot be part of the cache key: its text does not say what is in it.")


def cache_key(**parts: Any) -> str:
    """Key from real content: tensors by their bytes, files (pathlib.Path) by path, size and time, MODEL / CLIP / VAE by
    patches_uuid plus the object itself, settings by value. Anything else stops the run.

    The object counts because patches_uuid stays the same when only the sampling shift or a model option changes. So a
    key is valid for this session only, and a model that was loaded again is a new model."""
    return J.fingerprint(_key_part(parts))


# ── 8. pass count ────────────────────────────────────────────────────────────────────────────────────────────────

def plan_passes(*, plate: tuple[int, int] | None, enlarge: tuple[int, int] | None, faces: list[dict],
                highlights: tuple[int, int] | None, frame_clips: list[int], steps: int) -> list[dict]:
    """One row per sampler call, in order. ``plate`` / ``enlarge`` / ``highlights``: (width, height) when that stage
    samples, else None. ``frame_clips``: clip lengths of the whole-frame stages. ``faces``: {"name", "size": FaceSize,
    "clips": plan_clips(...)} per face and shot. Sample by walking these rows, so the count cannot differ."""
    fast = len(IC.SIGMAS["hf8"]) - 1
    rows = []

    def add(what, w, h, frames, n):
        rows.append({"what": what, "width": w, "height": h, "frames": frames, "steps": n,
                     "cost": video_latent_t(frames) * math.ceil(w / CANVAS_MULTIPLE) * math.ceil(h / CANVAS_MULTIPLE) * n})

    for what, size, n in (("plate", plate, steps), ("enlarge", enlarge, fast)):
        for frames in frame_clips if size else ():
            add(what, *size, frames, n)
    for face in faces:
        size = face["size"]
        for clip in face["clips"] if size.passes else ():
            add(f"face {face['name']}", size.canvas, size.canvas, len(clip["frames"]), steps)
            if size.passes == 2:
                add(f"face {face['name']} enlarge", size.made, size.made, len(clip["frames"]), fast)
    for frames in frame_clips if highlights else ():
        add("highlights", *highlights, frames, steps)
    return rows


def passes_text(rows: list[dict]) -> str:
    """What is printed before sampling."""
    count: dict[str, int] = {}
    for r in rows:
        count[r["what"]] = count.get(r["what"], 0) + 1
    parts = ", ".join(w if n == 1 else f"{w} x{n}" for w, n in count.items())
    return (f"{len(rows)} sampler pass{'' if len(rows) == 1 else 'es'}{': ' + parts if parts else ''}. "
            f"Cost (tokens x steps): {sum(r['cost'] for r in rows) / 1e6:.2f} million.")


class CountedSampler:
    """Wraps the sampler: refuses a call more than planned; ``finish()`` stops when calls are missing."""

    def __init__(self, rows: list[dict], sampler_fn: Callable):
        self.planned, self.made, self._fn = len(rows), 0, sampler_fn

    def __call__(self, *args, **kwargs):
        if self.made >= self.planned:
            raise RuntimeError(f"{self.planned} sampler passes were announced, and one more was started.")
        self.made += 1
        return self._fn(*args, **kwargs)

    def finish(self) -> None:
        if self.made != self.planned:
            raise RuntimeError(f"{self.planned} sampler passes were announced, but {self.made} were made.")
