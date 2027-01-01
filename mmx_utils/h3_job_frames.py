"""Half-float EXR frames of an H3 job (L9.700 item 6): store, checked read-back and delivery. Not a node.

Why: the job engine keeps accepted frames as 16-bit PNG, which ends at 1.0 - a light of 4 came back as 1. With the EXR
store every frame is also written as half-float EXR next to its PNG. The PNG stays what it was (the Jobs tab, the
colour-drift check and the reference memory read it); continuation context, cross-fades and the assembly read the EXR.

Each attempt folder holds ``exr_manifest.json`` (size and SHA-256 per file); job.json holds the manifest's own hash.
A file that no longer matches is refused when it is read, never used and never replaced by its PNG in silence.

The frames are kept exactly as committed; only the delivery converts to ``exr_colour_space``.

Original code, GPL-3.0.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct

import numpy as np
import torch

from . import h3_job as J
from . import hdr_a29_io as HIO
from . import hdr_aces as HA
from .interrupt_check import check as _check_interrupt

STORE_PNG, STORE_EXR = "16-bit PNG (as before)", "half-float EXR"
STORES = (STORE_PNG, STORE_EXR)
SPACES = tuple(HA.SAVE_SPACES)
MANIFEST = "exr_manifest.json"
ATTEMPT_CONTRACT, DELIVERY_CONTRACT = "h3.exr_frames", "h3.exr_delivery"


def wants_exr(spec: dict) -> bool:
    return (spec or {}).get("frame_store") == "exr"


def check_ready(colour_space: str) -> None:
    """Refuse before anything renders when this machine cannot write the EXRs asked for."""
    have = HIO.exr_backends()
    if not have:
        raise ValueError("H3 Task Spec: half-float EXR was asked for, but nothing here can write EXR (OpenCV's EXR "
                         "support is off and neither OpenImageIO nor OpenEXR is installed). Install OpenImageIO, or "
                         "use the 16-bit PNG store.")
    if HA.SAVE_SPACES[colour_space] is not None and not set(have) - {"cv2"}:
        raise ValueError(f"H3 Task Spec: exr_colour_space '{colour_space}' writes a colour tag, which needs OpenImageIO "
                         f"or OpenEXR; neither is installed. Install OpenImageIO, or use '{HA.SAVE_AS_IS}'.")


# ── disk space ────────────────────────────────────────────────────────────────────────────────────────────────────

def check_space(folder: str, need: int, what: str) -> None:
    free = shutil.disk_usage(folder).free
    if free < need:
        raise ValueError(f"H3 Job: {what} needs up to {need / 1e9:.2f} GB and the disk has {free / 1e9:.2f} GB free. "
                         "Nothing was written. Free some space and queue again.")


def _frame_bytes(w: int, h: int) -> int:
    return int(w) * int(h) * 6 + 65536                          # three 16-bit channels, not compressed, plus headers


def segment_bytes(frames: int, w: int, h: int) -> int:
    return int(frames) * 2 * _frame_bytes(w, h)                 # the EXR and its PNG


def known_size(job: J.Job) -> tuple[int, int] | None:
    """Width and height of the frames this job already keeps as EXR, None before the first ones."""
    for s in job.m["segments"].values():
        for a in s["attempts"]:
            if (a.get("outputs") or {}).get("exr_size"):
                w, h = a["outputs"]["exr_size"]
                return int(w), int(h)
    return None


# ── what a 16-bit PNG cuts ────────────────────────────────────────────────────────────────────────────────────────

class Cut:
    """Counts pixels outside 0..1, which integer frames cannot hold."""

    def __init__(self):
        self.pixels = self.total = self.nan = 0
        self.lo, self.hi = float("inf"), float("-inf")

    def add(self, frame: torch.Tensor) -> None:
        f = frame[..., :3]
        self.pixels += int((~((f >= 0) & (f <= 1))).any(-1).sum())      # NaN counts too
        self.total += f[..., 0].numel()
        lo, hi = float(f.min()), float(f.max())
        if lo != lo:                                            # a NaN hides the range: count it, take the range without
            nan = torch.isnan(f)
            self.nan += int(nan.any(-1).sum())
            f = f[~nan]
            if not f.numel():
                return
            lo, hi = float(f.min()), float(f.max())
        self.lo, self.hi = min(self.lo, lo), max(self.hi, hi)

    def text(self) -> str:
        share = 100.0 * self.pixels / max(1, self.total)
        span = f"values went from {self.lo:.4g} to {self.hi:.4g}" if self.lo <= self.hi else "no value was a number"
        return (f"{self.pixels} pixels ({share:.3g} %) outside 0..1 were cut ({span}"
                + (f"; {self.nan} of them held NaN" if self.nan else "") + ")")


# ── one attempt ───────────────────────────────────────────────────────────────────────────────────────────────────

def _half(frame) -> tuple[np.ndarray, int, int]:
    """(values a half float can hold, NaN / Inf replaced, values past +/-65504)"""
    a = HIO._as_rgb(frame.float() if isinstance(frame, torch.Tensor) else frame)      # numpy has no bfloat16
    bad = ~np.isfinite(a)
    n_bad = int(bad.sum())
    if n_bad:
        a = np.nan_to_num(a, nan=0.0, posinf=HIO.HALF_MAX, neginf=-HIO.HALF_MAX)
    n_sat = int((np.abs(a) > HIO.HALF_MAX).sum())
    return (np.clip(a, -HIO.HALF_MAX, HIO.HALF_MAX) if n_sat else a), n_bad, n_sat


def _write(path: str, a: np.ndarray, chroma=None, verify: bool = False) -> None:
    HIO.write_exr(path, a, "half", chroma=chroma)
    if verify and not np.array_equal(HIO.read_exr(path), a.astype(np.float16).astype(np.float32)):
        raise RuntimeError(f"H3 Job: {path} does not hold the values that were written - check the disk.")


def _value_notes(n_bad: int, n_sat: int) -> str:
    return (f"; {n_bad} NaN or Inf values were replaced (NaN by 0)" if n_bad else "") + \
        (f"; {n_sat} values past 65504 were cut to it, the most a half float holds" if n_sat else "")


def save_attempt(d: str, keep: torch.Tensor, tail: torch.Tensor, first: int) -> tuple[dict, str]:
    """Write the kept frames and the blend tail as EXR beside their PNGs. Returns (entries for the attempt's outputs,
    a sentence for the report)."""
    files, n_bad, n_sat, lo, hi = {}, 0, 0, float("inf"), float("-inf")
    n_keep = int(keep.shape[0])
    for k in range(n_keep + int(tail.shape[0])):
        _check_interrupt()
        in_tail = k >= n_keep
        a, bad, sat = _half(tail[k - n_keep] if in_tail else keep[k])
        name = ("tail/" if in_tail else "") + f"frame_{int(first) + k:07d}.exr"
        path = os.path.join(d, *name.split("/"))
        _write(path, a, verify=k in (0, n_keep - 1))
        files[name] = {"bytes": os.path.getsize(path), "sha256": J.sha256_file(path)}
        n_bad, n_sat = n_bad + bad, n_sat + sat
        lo, hi = min(lo, float(a.min())), max(hi, float(a.max()))
    size = [int(keep.shape[2]), int(keep.shape[1])]
    path = os.path.join(d, MANIFEST)
    J._atomic_json(path, {"c2c_contract": ATTEMPT_CONTRACT, "c2c_contract_version": "1.0", "width": size[0],
                          "height": size[1], "files": files})
    total = sum(f["bytes"] for f in files.values())
    return ({"exr_manifest": path, "exr_bytes": total, "exr_size": size},
            f"frames kept as half-float EXR, values {lo:.4g} to {hi:.4g}, {total / 1e6:.1f} MB"
            + _value_notes(n_bad, n_sat))


def clear_attempt(d: str) -> None:
    """A changed plan can number an attempt like an older one: its frames must not mix with the new ones
    (they would be in the movie)."""
    for folder in (d, os.path.join(d, "tail")):
        if os.path.isdir(folder):
            for f in os.listdir(folder):
                if f.startswith("frame_") and f.endswith((".png", ".exr")):
                    os.remove(os.path.join(folder, f))
    try:
        os.remove(os.path.join(d, MANIFEST))
    except FileNotFoundError:
        pass


def is_linear(d: str) -> bool:
    """Does this attempt folder hold linear light (EXR store)? The thumbnails then need the sRGB curve."""
    return os.path.isfile(os.path.join(d, MANIFEST))


# ── checked reading ───────────────────────────────────────────────────────────────────────────────────────────────

class Frames:
    """Reads a job's frames by their PNG path: the EXR, checked against its hash, where the attempt kept one; else the
    PNG, through ``read_png``."""

    def __init__(self, job: J.Job, read_png):
        self.read_png = read_png
        self.recorded: dict[str, tuple[int, str | None]] = {}    # attempt folder -> (segment, manifest hash)
        self.manifests: dict[str, dict] = {}
        for s in (job.m.get("segments") or {}).values():
            for a in s["attempts"]:
                m = (a.get("outputs") or {}).get("exr_manifest")
                if m:                                           # from the job's folder: the job may have been moved
                    d = os.path.join(job.root, "segments", f"seg_{int(s['id']):04d}_a{int(a['n']):02d}")
                    self.recorded[os.path.normcase(d)] = (int(s["id"]), m.get("sha256") if isinstance(m, dict) else None)

    @staticmethod
    def _split(png: str) -> tuple[str, str]:
        d, f = os.path.split(png)
        name = os.path.splitext(f)[0] + ".exr"
        return (os.path.dirname(d), f"tail/{name}") if os.path.basename(d) == "tail" else (d, name)

    def has_exr(self, png: str) -> bool:
        return os.path.normcase(self._split(png)[0]) in self.recorded

    def _refuse(self, seg: int, path: str, why: str):
        raise ValueError(f"H3 Job: {path} {why}, so segment {seg} is refused. Put the original file back, or generate the "
                         f"segment again (H3 Job Controller: action 'retry segment (new seed)', action_segment {seg}).")

    def manifest(self, png: str) -> dict:
        d = self._split(png)[0]
        if d not in self.manifests:
            seg, sha = self.recorded[os.path.normcase(d)]
            path = os.path.join(d, MANIFEST)
            if not os.path.isfile(path):
                self._refuse(seg, path, "is missing")
            if sha and J.sha256_file(path) != sha:
                self._refuse(seg, path, "was changed after it was committed")
            with open(path, encoding="utf-8") as f:
                self.manifests[d] = json.load(f)
        return self.manifests[d]

    def entry(self, png: str) -> tuple[str, dict]:
        """The EXR's path and manifest entry; refuses a missing file or another size without reading it."""
        d, name = self._split(png)
        seg = self.recorded[os.path.normcase(d)][0]
        path, e = os.path.join(d, *name.split("/")), self.manifest(png)["files"].get(name)
        if e is None:
            self._refuse(seg, path, "is not in the segment's manifest")
        if not os.path.isfile(path):
            self._refuse(seg, path, "is missing")
        if os.path.getsize(path) != e["bytes"]:
            self._refuse(seg, path, "was changed after it was committed")
        return path, e

    def checked(self, png: str) -> tuple[str, dict]:
        path, e = self.entry(png)
        if J.sha256_file(path) != e["sha256"]:
            self._refuse(self.recorded[os.path.normcase(self._split(png)[0])][0], path,
                         "was changed after it was committed")
        return path, e

    def read(self, png: str) -> torch.Tensor:
        if not self.has_exr(png):
            return self.read_png(png)
        return torch.from_numpy(HIO.read_exr(self.checked(png)[0]))

    def item(self, item) -> torch.Tensor:
        """One assembly item: a path, or (previous tail, frame, weight of frame) to cross-fade."""
        if isinstance(item, str):
            return self.read(item)
        pa, pb, wb = item
        a, b = self.read(pa), self.read(pb)
        if a.shape != b.shape:
            raise ValueError(f"H3 Job: {os.path.basename(pb)} is a cross-fade of two segments of different size, "
                             f"{a.shape[1]}x{a.shape[0]} and {b.shape[1]}x{b.shape[0]}. Generate one of them again.")
        return a * (1.0 - wb) + b * wb

    def size(self, png: str) -> tuple[int, int]:
        if self.has_exr(png):
            m = self.manifest(png)
            return int(m["width"]), int(m["height"])
        im = self.read_png(png)
        return int(im.shape[1]), int(im.shape[0])


def context_note(spec: dict, seg: int, from_exr: bool) -> str:
    """What the Controller says about context_images; empty for a job that only knows PNG."""
    if not from_exr:
        return (f"WARNING: context_images come from 16-bit PNG, because segment {seg} was kept before the EXR store was "
                f"on: light above 1 is already cut. Generate segment {seg} again to get it") if wants_exr(spec) else ""
    known = (spec.get("exr_colour_space") or HA.SAVE_AS_IS) != HA.SAVE_AS_IS
    return ("context_images are " + ("linear Rec.709 light" if known else "linear light, as it was committed")
            + ", read from EXR and not cut at 1: convert them to what the VAE was trained on before you encode them")


# ── delivery ──────────────────────────────────────────────────────────────────────────────────────────────────────

def _write_wav(path: str, wave: torch.Tensor, rate: int) -> None:
    """Float WAV. By hand, because libsndfile puts the time of day into float files and two deliveries would differ."""
    data = np.ascontiguousarray(wave.detach().cpu().numpy().T, dtype="<f4")
    n, ch = data.shape
    fmt = struct.pack("<HHIIHHH", 3, ch, int(rate), int(rate) * ch * 4, ch * 4, 32, 0)
    body = (b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"fact" + struct.pack("<II", 4, n)
            + b"data" + struct.pack("<I", data.nbytes))
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", len(body) + data.nbytes) + body)
        f.write(data.tobytes())


def _copy_checked(frames: Frames, png: str, dst: str) -> dict:
    """Copy an EXR as it is, hashing the very bytes that are written."""
    src, e = frames.entry(png)
    digest = hashlib.sha256()
    with open(src, "rb") as r, open(dst, "wb") as w:
        for block in iter(lambda: r.read(1 << 20), b""):
            digest.update(block)
            w.write(block)
    if digest.hexdigest() != e["sha256"]:
        frames.checked(png)                                     # refuses, with the sentence for the person
        raise RuntimeError(f"H3 Job: {src} could not be read the same way twice - check the disk.")
    return dict(e)


def _swap_in(part: str, out: str) -> str:
    """Make the finished folder the delivery. An earlier delivery is removed file by file, only what it listed itself."""
    old = ""
    if os.path.isdir(out):
        k = 1
        while os.path.exists(f"{out}.old{k}"):
            k += 1
        old = f"{out}.old{k}"
        try:
            os.replace(out, old)
        except OSError as exc:
            raise ValueError(f"H3 Job: the earlier delivery {out} is in use ({exc}). Close the program that shows it "
                             "and queue again; the frames are kept.") from exc
    try:
        os.replace(part, out)
    except OSError as exc:
        if old:                                                 # put the earlier delivery back where job.json says it is
            os.replace(old, out)
        raise ValueError(f"H3 Job: the finished delivery {part} could not be renamed to {os.path.basename(out)}, it is in "
                         f"use ({exc}). " + ("The earlier delivery is unchanged. " if old else "")
                         + "Queue again; the frames are kept.") from exc
    if not old:
        return ""
    try:
        with open(os.path.join(old, "manifest.json"), encoding="utf-8") as f:
            names = list(json.load(f)["files"]) + ["manifest.json"]
        for n in names:
            p = os.path.join(old, os.path.basename(n))
            if os.path.isfile(p):
                os.remove(p)
        os.rmdir(old)
    except (OSError, ValueError, KeyError, TypeError):          # other files in it, or one is open: theirs to keep
        return f"; what is left of the earlier delivery is in {os.path.basename(old)}"
    return "; the earlier delivery was replaced"


def deliver(job: J.Job, spec: dict, items: list, frames: Frames, wave, rate: int) -> dict:
    """Write the film as an EXR sequence with WAV and manifest.json into ``<job>/<name>_exr``. Written in a .partial
    folder first and renamed when complete. Returns {folder, manifest, bytes, note, samples}."""
    space = spec.get("exr_colour_space") or HA.SAVE_AS_IS
    dst_space = HA.SAVE_SPACES[space]
    chroma = HA.CHROMA.get(dst_space)
    own = [it if isinstance(it, str) else it[1] for it in items]
    numbers = [int(os.path.splitext(os.path.basename(p))[0].rsplit("_", 1)[1]) for p in own]
    pad = max(4, len(str(max(numbers))))
    w, h = frames.size(own[0])
    for it in items:                                            # cheap checks on everything before the first write
        for png in (it,) if isinstance(it, str) else it[:2]:
            if frames.has_exr(png):
                frames.entry(png)
                if frames.size(png) != (w, h):
                    raise ValueError(f"H3 Job: {os.path.basename(png)} is {'x'.join(map(str, frames.size(png)))} and the "
                                     f"first frame {w}x{h}; an EXR sequence needs one size. Generate that segment again.")
    name = job.m["name"]
    out = os.path.join(job.root, f"{name}_exr")
    part = out + ".partial"
    if os.path.isdir(part):                                     # left by a crash; only this function writes there
        shutil.rmtree(part)
    sound = 0 if wave is None else int(wave.numel()) * 4 + 4096
    check_space(job.root, len(items) * _frame_bytes(w, h) + sound, "the EXR delivery")
    os.makedirs(part)
    files, n_bad, n_sat, from_png = {}, 0, 0, []
    try:
        for i, (it, number) in enumerate(zip(items, numbers)):
            _check_interrupt()
            fn = f"{name}.{number:0{pad}d}.exr"
            path = os.path.join(part, fn)
            if not all(frames.has_exr(p) for p in ((it,) if isinstance(it, str) else it[:2])):
                from_png.append(number)
            if isinstance(it, str) and dst_space is None and frames.has_exr(it):
                files[fn] = _copy_checked(frames, it, path)     # untouched frames stay bit for bit
                continue
            a = frames.item(it)
            if (int(a.shape[1]), int(a.shape[0])) != (w, h):
                raise ValueError(f"H3 Job: frame {number} is {a.shape[1]}x{a.shape[0]} and the first frame {w}x{h}; an EXR "
                                 "sequence needs one size. Generate that segment again.")
            a = a.numpy()
            if dst_space is not None:
                a = HA.convert(a, HA.R709, dst_space)
            a, bad, sat = _half(a)
            n_bad, n_sat = n_bad + bad, n_sat + sat
            _write(path, a, chroma, verify=i in (0, len(items) - 1))
            files[fn] = {"bytes": os.path.getsize(path), "sha256": J.sha256_file(path)}
        if wave is not None:
            fn = f"{name}.wav"
            _write_wav(os.path.join(part, fn), wave, rate)
            files[fn] = {"bytes": os.path.getsize(os.path.join(part, fn)),
                         "sha256": J.sha256_file(os.path.join(part, fn))}
        J._atomic_json(os.path.join(part, "manifest.json"), {
            "c2c_contract": DELIVERY_CONTRACT, "c2c_contract_version": "1.0", "job": name, "fps": spec["fps"],
            "first_frame": numbers[0], "last_frame": numbers[-1], "frames": len(items), "width": w, "height": h,
            "pixel_type": "half", "colour_space": space, "frames_from_16bit_png": from_png, "files": files})
        swapped = _swap_in(part, out)
    except BaseException:                                       # Stop too: never leave a half delivery behind
        shutil.rmtree(part, ignore_errors=True)
        raise
    total = sum(f["bytes"] for f in files.values())
    note = (f"{len(items)} half-float EXR frames, {w}x{h}, colour {space}, {total / 1e6:.1f} MB"
            + (", with WAV" if wave is not None else "") + _value_notes(n_bad, n_sat))
    if from_png:
        note += (f"; WARNING: {len(from_png)} of them (frames {from_png[0]} to {from_png[-1]}) use segments kept as 16-bit "
                 "PNG only, where light above 1 is already cut - generate those segments again to get it")
    return {"folder": out, "manifest": os.path.join(out, "manifest.json"), "bytes": total, "note": note + swapped,
            "samples": 0 if wave is None else int(wave.shape[-1])}


def store_view(job: J.Job) -> dict | None:
    """For the Jobs tab: what the job keeps and how big it is, from job.json alone (no folder is walked)."""
    if not wants_exr(job.m.get("spec") or {}):
        return None
    attempts = [a for s in (job.m.get("segments") or {}).values() for a in s.get("attempts") or []]
    size = sum(int((a.get("outputs") or {}).get("exr_bytes") or 0) for a in attempts)
    delivery = int(((job.m.get("assembly") or {}).get("delivery") or {}).get("bytes") or 0)
    return {"kind": "exr", "light": "linear", "label": "EXR, linear", "bytes": size + delivery,
            "segments_bytes": size, "delivery_bytes": delivery}
