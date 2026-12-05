# MIT License — nuke-nodes-comfyui (EXR I/O pattern)
# PORTED FROM: nuke-nodes-comfyui :: io_nodes.py (OIIO read/write) @ HEAD

"""DCC sim frame ingest — real EXR only, no solver (R21)."""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

SIM_TYPES = ("fire", "smoke", "fluid", "cloth", "rigid_body", "crowd")
INTERACTION_MODES = ("fully_preserved", "attribute_transfer", "reference")


class DCCSequenceError(RuntimeError):
    """Human-facing error when EXR sequence cannot be loaded."""


def _require_oiio():
    try:
        import OpenImageIO as oiio
    except ImportError as exc:
        raise DCCSequenceError(
            "OpenImageIO is not installed — cannot read EXR sim frames. "
            "Install OpenImageIO bindings or render to another format externally."
        ) from exc
    return oiio


def resolve_exr_paths(exr_sequence: str) -> list[str]:
    raw = (exr_sequence or "").strip()
    if not raw:
        raise DCCSequenceError(
            "exr_sequence is empty — point this input at a folder or glob of rendered EXR "
            "frames. This node ingests external sim output only; it does not run a solver."
        )
    if any(ch in raw for ch in "*?[]"):
        paths = sorted(glob.glob(raw))
    elif os.path.isdir(raw):
        paths = sorted(
            str(p) for p in Path(raw).iterdir() if p.suffix.lower() in (".exr", ".sxr")
        )
    elif os.path.isfile(raw):
        paths = [raw]
    else:
        parent = Path(raw).parent
        pattern = Path(raw).name
        if parent.is_dir():
            paths = sorted(glob.glob(str(parent / pattern)))
        else:
            paths = []
    paths = [p for p in paths if os.path.isfile(p)]
    if not paths:
        raise DCCSequenceError(
            f"No EXR frames matched {exr_sequence!r} — render the sim externally and wire "
            "the sequence path here. This node does not synthesise or solve simulations."
        )
    return paths


def read_exr_plane(path: str) -> np.ndarray:
    """Read one EXR subimage 0 to float32 HxWx3 — values above 1.0 preserved (no clamp).

    Legacy path (aov_layer empty): flat RGB or single channel only; more than three
    channels raises. Use read_exr_layer() to pick a named AOV / multipart subimage.
    """
    oiio = _require_oiio()
    inp = oiio.ImageInput.open(path)
    if not inp:
        raise DCCSequenceError(f"OpenImageIO could not open {path!r}: {_oiio_error(oiio)}")
    try:
        spec = inp.spec()
        w, h, channels = spec.width, spec.height, spec.nchannels
        if channels > 3:
            layers = ", ".join(sorted(k or "<rgba>" for k in group_channels(list(spec.channelnames)))) or "?"
            raise DCCSequenceError(
                f"{path!r} has {channels} channels — this bridge reads subimage 0 as flat RGB only. "
                f"Set aov_layer to one of: {layers} (or pre-pack to 3 channels)."
            )
        buf = inp.read_image(0, 0, 0, channels, oiio.FLOAT)
        if buf is None:
            raise DCCSequenceError(f"OpenImageIO read failed for {path!r}.")
        arr = np.array(buf, dtype=np.float32).reshape(h, w, channels)
        if channels == 1:
            arr = np.repeat(arr, 3, axis=-1)
        return arr
    finally:
        inp.close()


# --- L8.05: named AOV / multipart ingest -------------------------------------------------------------------
# Channel naming seen in the wild (all handled by group_channels):
#   Blender   "ViewLayer.Combined.R", "ViewLayer.Depth.Z", "ViewLayer.Normal.X", "ViewLayer.Vector.Z"
#   Houdini   Karma/Mantra "diffuse.r", "N.x", "Pz", unprefixed "R/G/B/A" beauty
#   Maya      Arnold "diffuse.R", "N.X", "Z"; multipart files carry the AOV as the part name
#   Nuke      "diffuse.red", "depth.Z", "motion.u", "forward.v"
_SUFFIX_SLOT = {
    "r": 0, "red": 0, "x": 0, "u": 0,
    "g": 1, "green": 1, "y": 1, "v": 1,
    "b": 2, "blue": 2, "z": 2, "w": 2,
    "a": 3, "alpha": 3,
}
_BEAUTY_ALIASES = ("", "rgba", "rgb", "beauty", "combined", "c", "main")


def _oiio_error(oiio) -> str:
    try:
        msg = oiio.geterror()
    except Exception:  # noqa: BLE001
        msg = ""
    return msg or "unknown OpenImageIO error"


def group_channels(names: list[str]) -> dict[str, list[tuple[int, str]]]:
    """Group EXR channel names into layers: {layer: [(channel_index, suffix_lower), ...]}.

    "ViewLayer.Combined.R" -> layer "ViewLayer.Combined", suffix "r"; a bare "R" -> layer "";
    a bare non-RGBA name such as "Z" or "depth" becomes its own single-channel layer.
    """
    groups: dict[str, list[tuple[int, str]]] = {}
    for i, raw in enumerate(names):
        name = str(raw)
        if "." in name:
            layer, suffix = name.rsplit(".", 1)
        elif name.lower() in ("r", "g", "b", "a", "red", "green", "blue", "alpha"):
            layer, suffix = "", name
        else:
            layer, suffix = name, name
        groups.setdefault(layer, []).append((i, suffix.lower()))
    return groups


def _match_layer(groups: dict, wanted: str) -> list[str]:
    w = wanted.strip().lower()
    exact = [k for k in groups if k.lower() == w]
    if exact:
        return exact
    tail = [k for k in groups if k and k.lower().rsplit(".", 1)[-1] == w]
    if tail:
        return tail
    if w in _BEAUTY_ALIASES:
        return [k for k in groups if k.lower() in _BEAUTY_ALIASES or k.lower().rsplit(".", 1)[-1] in _BEAUTY_ALIASES]
    return []


def _layer_to_rgb(arr: np.ndarray, members: list[tuple[int, str]]) -> np.ndarray:
    h, w = arr.shape[:2]
    colour = [(i, sfx) for i, sfx in members if _SUFFIX_SLOT.get(sfx, -1) != 3]
    if not colour:  # alpha-only layer
        colour = members
    if len(colour) == 1:
        return np.repeat(arr[:, :, colour[0][0]:colour[0][0] + 1], 3, axis=-1)
    out = np.zeros((h, w, 3), dtype=np.float32)
    known = [(i, _SUFFIX_SLOT[s]) for i, s in colour if s in _SUFFIX_SLOT and _SUFFIX_SLOT[s] < 3]
    if len(known) == len(colour) and len({s for _, s in known}) == len(known):
        for i, slot in known:
            out[:, :, slot] = arr[:, :, i]
    else:  # unknown suffixes: keep file order
        for slot, (i, _s) in enumerate(colour[:3]):
            out[:, :, slot] = arr[:, :, i]
    return out


def list_exr_layers(path: str) -> list[str]:
    """Human list of 'subimage:name -> layers' for errors and the report."""
    oiio = _require_oiio()
    inp = oiio.ImageInput.open(path)
    if not inp:
        raise DCCSequenceError(f"OpenImageIO could not open {path!r}: {_oiio_error(oiio)}")
    out = []
    try:
        si = 0
        while inp.seek_subimage(si, 0):
            spec = inp.spec()
            part = spec.getattribute("name") or ""
            for layer in group_channels(list(spec.channelnames)):
                out.append(f"{si}:{part or '-'}:{layer or '<rgba>'}")
            si += 1
    finally:
        inp.close()
    return out


def read_exr_layer(path: str, aov_layer: str = "", subimage: int = 0) -> tuple[np.ndarray, dict[str, Any]]:
    """Read a named AOV layer (or a multipart part by name) to float32 HxWx3, no clamp.

    aov_layer matches a channel-name layer (full "ViewLayer.Diffuse" or last component "diffuse",
    case-insensitive) in the chosen subimage, or a multipart part name in any subimage.
    Returns (array, info) where info has subimage, part, layer, channels, pixel format, colorspace.
    """
    oiio = _require_oiio()
    inp = oiio.ImageInput.open(path)
    if not inp:
        raise DCCSequenceError(f"OpenImageIO could not open {path!r}: {_oiio_error(oiio)}")
    try:
        specs = []
        si = 0
        while inp.seek_subimage(si, 0):
            specs.append(inp.spec())
            si += 1
        if not specs:
            raise DCCSequenceError(f"{path!r} has no readable subimages.")
        if not 0 <= int(subimage) < len(specs):
            raise DCCSequenceError(
                f"{path!r} has {len(specs)} subimage(s); subimage={int(subimage)} does not exist."
            )
        target_si, members, layer_name = None, None, ""
        wanted = (aov_layer or "").strip()
        groups = group_channels(list(specs[int(subimage)].channelnames))
        hits = _match_layer(groups, wanted) if wanted else ([""] if "" in groups else [])
        if not wanted and not hits and len(groups) == 1:
            hits = list(groups)
        if len(hits) == 1:
            target_si, layer_name, members = int(subimage), hits[0], groups[hits[0]]
        elif len(hits) > 1:
            raise DCCSequenceError(
                f"aov_layer {wanted!r} is ambiguous in {path!r}: matches {', '.join(hits)}. Use the full layer name."
            )
        else:  # multipart: AOV stored as the part name
            for idx, sp in enumerate(specs):
                part = str(sp.getattribute("name") or "")
                if wanted and (part.lower() == wanted.lower() or part.lower().rsplit(".", 1)[-1] == wanted.lower()):
                    g = group_channels(list(sp.channelnames))
                    key = "" if "" in g else next(iter(g))
                    target_si, layer_name, members = idx, key, g[key]
                    break
        if target_si is None:
            avail = ", ".join(list_exr_layers(path)) or "none"
            raise DCCSequenceError(
                f"AOV layer {wanted or '<rgba>'!r} not found in {path!r}. "
                f"Available (subimage:part:layer): {avail}."
            )
        spec = specs[target_si]
        if not inp.seek_subimage(target_si, 0):
            raise DCCSequenceError(f"OpenImageIO could not seek subimage {target_si} in {path!r}.")
        n = spec.nchannels
        buf = inp.read_image(target_si, 0, 0, n, oiio.FLOAT)
        if buf is None:
            raise DCCSequenceError(f"OpenImageIO read failed for {path!r} subimage {target_si}: {_oiio_error(oiio)}")
        arr = np.array(buf, dtype=np.float32).reshape(spec.height, spec.width, n)
        rgb = _layer_to_rgb(arr, members)
        # oiio:ColorSpace is only trustworthy for EXR (memory: oiio-ocio-python-binding-traps).
        cs = str(spec.getattribute("oiio:ColorSpace") or "") if path.lower().endswith((".exr", ".sxr")) else ""
        info = {
            "subimage": target_si,
            "part": str(spec.getattribute("name") or ""),
            "layer": layer_name,
            "channels": [str(spec.channelnames[i]) for i, _ in members],
            "format": str(spec.format),
            "colorspace": cs,
        }
        return rgb, info
    finally:
        inp.close()


NAN_POLICIES = ("keep", "zero", "error")


def load_exr_sequence(exr_sequence: str, aov_layer: str = "", subimage: int = 0,
                      nan_policy: str = "keep", return_info: bool = False):
    """Load EXR sequence to IMAGE tensor [T,H,W,3] float32 HDR.

    Defaults reproduce the original behaviour (subimage 0, flat RGB, >3 channels raise).
    With aov_layer or subimage set, read_exr_layer() picks the AOV. Frames must share size.
    """
    paths = resolve_exr_paths(exr_sequence)
    legacy = not (aov_layer or "").strip() and int(subimage) == 0
    frames, infos = [], []
    for p in paths:
        if legacy:
            frames.append(read_exr_plane(p))
            infos.append({"subimage": 0, "layer": "", "channels": [], "format": "", "colorspace": ""})
        else:
            arr, info = read_exr_layer(p, aov_layer, subimage)
            frames.append(arr)
            infos.append(info)
        if frames[-1].shape != frames[0].shape:
            raise DCCSequenceError(
                f"Frame size mismatch: {os.path.basename(p)} is {frames[-1].shape[1]}x{frames[-1].shape[0]} but "
                f"{os.path.basename(paths[0])} is {frames[0].shape[1]}x{frames[0].shape[0]}. "
                "Every frame of the sequence must have the same resolution."
            )
    stacked = np.stack(frames, axis=0)
    policy = (nan_policy or "keep").lower()
    bad = ~np.isfinite(stacked)
    n_bad = int(bad.sum())
    if n_bad:
        if policy == "error":
            first = int(np.argwhere(bad.reshape(len(frames), -1).any(axis=1))[0][0])
            raise DCCSequenceError(
                f"{n_bad} NaN/Inf values in the sequence (first in {os.path.basename(paths[first])}). "
                "Fix the render or set nan_policy to 'zero'."
            )
        if policy == "zero":
            stacked = np.where(bad, 0.0, stacked).astype(np.float32)
    video = torch.from_numpy(np.ascontiguousarray(stacked))
    if return_info:
        return video, {"frames": infos, "non_finite": n_bad, "paths": paths}
    return video


def build_retention_payload(
    *,
    sim_type: str,
    interaction_mode: str,
    video_index: int = 1,
    fps: float = 24.0,
) -> dict[str, Any]:
    sim = (sim_type or "fluid").lower()
    mode = (interaction_mode or "fully_preserved").lower()
    if sim not in SIM_TYPES:
        sim = "fluid"
    if mode not in INTERACTION_MODES:
        mode = "fully_preserved"
    label = f"<Video {int(video_index)}>"
    lines = [
        f"{label}: {sim} sim reference",
        f"camera: {mode}",
        f"environment: attribute_transfer ({sim})",
        f"timing: {float(fps):g} fps external sim",
    ]
    return {
        "video_label": label,
        "sim_type": sim,
        "interaction_mode": mode,
        "fps": float(fps),
        "retention_analysis_lines": lines,
    }


def retention_json_text(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True)
