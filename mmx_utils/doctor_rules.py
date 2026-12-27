"""L9.83 S8: Workflow Doctor rules for MiniMax H3, registered through CNP's workflow_doctor.register_rules.

Each rule mirrors a check H3 Remake Conditioning (Viggle) really does at run time, so the Doctor reports it before a
long encode instead of after:

  h3_remake_frames_off_grid (error)       standard mode runs R.check_frames(frames): 17n+5 or ValueError
                                          (mmx_utils/remake.py check_frames; mmx_nodes/remake.py execute).
  h3_remake_stage1_needs_standard (error) stage1_latent connected with keyframe_mode 'bidirectional' raises
                                          (mmx_nodes/remake.py: "stage1_latent (2-stage upscale) works with
                                          keyframe_mode 'standard' only").
  h3_remake_bidirectional_no_pins (error) bidirectional mode with empty pins raises ("bidirectional mode needs at
                                          least one pin").
  h3_remake_lock_inert (warning)          standard mode + lock_anchor_frame with no pin at frame 0 locks nothing
                                          (only a note is added to the report: _NO_PIN_NOTE / _MID_PIN_NOTE).

Static only, no torch and no node import. A value that comes from a wire, or a saved value of the wrong type (the
widget slot is not the one expected), keeps the rule silent. The CNP Doctor is optional: register() is a no-op when
its module is not loaded, so this pack loads unchanged without CNP.
"""
from __future__ import annotations

import sys
from typing import Any, Dict, List, Optional

PROVIDER_ID = "minimax_h3"
REMAKE_TYPE = "MiniMaxH3_RemakeConditioning"
KEYFRAME_MODES = ("standard", "bidirectional")          # == mmx_utils.remake.KEYFRAME_MODES (a test keeps it equal)
# Widget order of MiniMaxH3_RemakeConditioning (LiteGraph widgets_values is positional; a test keeps it equal to the
# node's define_schema). Older saves end earlier (inputs appended later are missing = their defaults).
REMAKE_WIDGETS = ("prompt", "pins", "frames", "short_edge", "keyframe_mode", "stage2_method", "lock_anchor_frame",
                  "anchor_lock_strength", "backward_audio_mode", "ref_short_edge", "canvas_mode",
                  "tail_pad", "silent_audio_mode")      # L9.588, L9.664
REMAKE_DEFAULTS = {"keyframe_mode": "standard", "lock_anchor_frame": False, "pins": ""}

RULES: List[Dict[str, str]] = [
    {"id": "h3_remake_frames_off_grid", "severity": "error",
     "title": "H3 Remake frames is not 17n+5",
     "description": "H3 Remake Conditioning (standard mode) needs 17n+5 output frames and stops with an error "
                    "otherwise."},
    {"id": "h3_remake_stage1_needs_standard", "severity": "error",
     "title": "H3 Remake 2-stage upscale needs standard mode",
     "description": "stage1_latent is connected while keyframe_mode is 'bidirectional'; the node stops with an "
                    "error (the 2-stage upscale works in standard mode only)."},
    {"id": "h3_remake_bidirectional_no_pins", "severity": "error",
     "title": "H3 Remake bidirectional mode has no pin",
     "description": "keyframe_mode 'bidirectional' splits the source at the first pin; with empty pins the node "
                    "stops with an error."},
    {"id": "h3_remake_lock_inert", "severity": "warning",
     "title": "H3 Remake anchor lock does nothing",
     "description": "lock_anchor_frame is on in standard mode but no pin is at frame 0, so nothing is locked into "
                    "latent frame 0 (the report only adds a note)."},
]

_MISSING = object()


def _linked(n: Dict[str, Any], name: str) -> bool:
    ins = n.get("inputs")
    if isinstance(ins, list):
        return any(isinstance(i, dict) and i.get("name") == name and i.get("link") is not None for i in ins)
    if isinstance(ins, dict):                     # API JSON: a link is [node_id, slot]
        return isinstance(ins.get(name), list)
    return False


def _widget(n: Dict[str, Any], name: str) -> Any:
    """Saved value by name: API inputs dict, dict widgets_values, then the positional LiteGraph list."""
    ins = n.get("inputs")
    if isinstance(ins, dict):
        v = ins.get(name, _MISSING)
        return _MISSING if isinstance(v, list) else v
    wv = n.get("widgets_values")
    if isinstance(wv, dict):
        return wv.get(name, _MISSING)
    if isinstance(wv, list):
        if len(wv) > len(REMAKE_WIDGETS):         # unknown layout: never guess
            return None
        i = REMAKE_WIDGETS.index(name)
        return wv[i] if i < len(wv) else _MISSING
    return _MISSING


def _value(n: Dict[str, Any], name: str) -> Any:
    v = _widget(n, name)
    return REMAKE_DEFAULTS.get(name) if v is _MISSING else v


def _int(v: Any) -> Optional[int]:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return None


def _pins(v: Any) -> Optional[List[int]]:
    if not isinstance(v, str):
        return None
    try:
        return [int(p) for p in v.replace(",", " ").split()]
    except ValueError:
        return None                               # the node reports its own parse error


# MiniMaxH3_RemakeConditioning frames widget: min 90, max 345, step 17 (a test keeps it equal to define_schema)
FRAMES_MIN, FRAMES_MAX = 90, 345


def _grid_fix(nf: int) -> Optional[int]:
    """Nearest 17n+5 inside the widget range [FRAMES_MIN, FRAMES_MAX] (ties go up); None when none fits."""
    lo = FRAMES_MIN + (-(FRAMES_MIN - 5)) % 17
    hi = FRAMES_MAX - (FRAMES_MAX - 5) % 17
    if lo > hi:
        return None
    below = lo + 17 * ((min(max(nf, lo), hi) - lo) // 17)       # largest grid value <= nf, kept in range
    cands = [v for v in (below, below + 17) if v <= hi]
    return min(cands, key=lambda v: (abs(v - nf), -v))


def check(nodes: List[Dict[str, Any]], links: List[Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for n in nodes:
        t = str(n.get("type") or n.get("class_type") or "")
        if t != REMAKE_TYPE or n.get("mode") in (2, 4):
            continue
        nid = n.get("id")
        mode = None if _linked(n, "keyframe_mode") else _value(n, "keyframe_mode")
        if mode not in KEYFRAME_MODES:            # wired, or a wrong slot was read: stay silent
            continue
        pins = None if _linked(n, "pins") else _pins(_value(n, "pins"))

        def add(rid: str, detail: str, hint: str, fix: Optional[Dict[str, Any]] = None) -> None:
            f = {"id": rid, "node_id": nid, "node_type": t, "detail": detail, "fix_hint": hint}
            if fix:
                f["fix"] = fix
            out.append(f)

        if mode == "standard":
            nf = None if _linked(n, "frames") else _int(_value(n, "frames"))
            if nf is not None and (nf < 5 or (nf - 5) % 17):
                up = _grid_fix(nf)
                detail = f"frames={nf} is not 17n+5; check_frames (mmx_utils/remake.py) raises before encoding."
                if up is None:
                    add("h3_remake_frames_off_grid", detail,
                        f"Set frames to a 17n+5 value between {FRAMES_MIN} and {FRAMES_MAX}.")
                else:
                    add("h3_remake_frames_off_grid", detail, f"Set frames to {up}.",
                        {"kind": "set_widget", "node_id": nid, "widget": "frames", "value": up,
                         "label": f"Set frames={up} on {t} #{nid}"})
            lock = None if _linked(n, "lock_anchor_frame") else _value(n, "lock_anchor_frame")
            if lock is True and pins is not None and 0 not in pins:
                why = "no pins are set" if not pins else f"the pins {pins} have no frame 0"
                add("h3_remake_lock_inert",
                    f"lock_anchor_frame is on but {why}, so nothing is locked into latent frame 0.",
                    "Add a pin at frame 0 (e.g. '0') or use keyframe_mode 'bidirectional' for a mid-clip pin; "
                    "otherwise turn lock_anchor_frame off.")
        else:
            if _linked(n, "stage1_latent"):
                add("h3_remake_stage1_needs_standard",
                    "stage1_latent is connected with keyframe_mode 'bidirectional'; the node raises "
                    "(2-stage upscale works with 'standard' only).",
                    "Disconnect stage1_latent or set keyframe_mode to 'standard'.")
            if pins is not None and not pins:
                add("h3_remake_bidirectional_no_pins",
                    "keyframe_mode 'bidirectional' with empty pins; the node raises (it splits the source at the "
                    "first pin).",
                    "Set pins to the source frame of ref_1 (e.g. '69'), or use keyframe_mode 'standard'.")
    return out


def _find_doctor() -> Any:
    """CNP's workflow_doctor module if it is already loaded (CNP loads before this pack); never imports CNP."""
    for name, mod in list(sys.modules.items()):
        if mod is not None and name.rsplit(".", 1)[-1] == "workflow_doctor" \
                and callable(getattr(mod, "register_rules", None)) and callable(getattr(mod, "unregister_rules", None)):
            return mod
    return None


def register(doctor: Any = None) -> bool:
    """Register the rules with the CNP Doctor. False (and nothing changed) when the Doctor is not loaded."""
    doctor = doctor if doctor is not None else _find_doctor()
    if doctor is None:
        return False
    doctor.register_rules(PROVIDER_ID, RULES, check)
    return True


__all__ = ["PROVIDER_ID", "RULES", "check", "register"]
