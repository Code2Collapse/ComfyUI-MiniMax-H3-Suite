"""H3 QC: one node for every check, report and compare node of the Suite (owner: "make all qc nodes in 1").

The mode picks the check, and only that check's inputs are shown. Each mode runs the older node's own code (its
execute() or the helper behind it), so the numbers are the old node's numbers and a fix there is a fix here. The older
nodes stay registered for saved workflows.

What this node adds: one verdict (pass / fail / measured only), one on_fail rule, one plain report, a ``signal`` input so
scene-linear HDR is measured on a view made for measuring (one frame at a time; the clip itself is never changed), the
check "hdr: range and detail", and a lip check for every face.

The mode keys are saved in workflows: never rename one. Original node, GPL-3.0.
"""
from __future__ import annotations

import copy
import importlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils import hdr_math as HM  # noqa: E402
from mmx_utils.color_space import is_scene_linear  # noqa: E402
from mmx_utils.interrupt_check import check as _interrupt  # noqa: E402

WHO = "H3 QC"
MODE = "mode"
REPORT, STOP, BLOCK = "report only", "stop the run", "block what follows"
PASS_THROUGH = ("images", "audio", "text", "model")
OUTPUTS = ("passed", "report", "report_json", "picture", "chart") + PASS_THROUGH
DISPLAY, LINEAR, AUTO, LOG = "display 0-1", "scene-linear", "auto", "log code"
LOG_VIEW = "logc3_ei800"                    # log picture for motion and structure: even contrast from shadow to highlight
PSNR_FAIL, PSNR_LOOK = 20.0, 35.0           # dB against true_hdr: another picture / worth a look
LEFT_OUT = 0.1                              # more than this share of the longer clip not compared: no pass
MOST_MOVED, CHANGED_PART = 0.25, 0.05       # px on top of the limit (RAFT's own error) / share of the background
EVAL_PIXELS = 50_000_000                    # "against the true HDR": pixels per table, so a long clip fits in memory


# ---- inputs ------------------------------------------------------------------------------------------------------------

# signal and primaries are plain, flat inputs: a DynamicCombo inside a DynamicCombo is not reliable in the front end.

def _primaries():
    return io.Combo.Input("primaries", options=list(HM.GAMUTS), default="rec709", optional=True,
                          tooltip="Only used for scene-linear light: the colour primaries of the clip. The Suite's HDR nodes "
                                  "give Rec.709; an ACES plate is acescg unless it was converted on loading.")


def _signal_inputs(default: str = AUTO) -> list:
    """What the clip's values mean."""
    return [io.Combo.Input(
        "signal", options=[AUTO, DISPLAY, LINEAR], default=default, optional=True,
        tooltip="What the values mean. display 0-1: an ordinary picture. scene-linear: HDR light, 1.0 = white; it is then "
                "measured through a view made for this check, and your clip stays as it is. auto: HDR when the clip holds "
                "light beyond 0-1. A dark HDR shot looks like an ordinary picture to auto: set scene-linear yourself."),
        _primaries()]


def _hdr_signal_inputs() -> list:
    from mmx_utils import hdr_log as HL
    from mmx_vendor.hdr_curves._curves import CURVE_NAMES
    suite = [e for e in HM.ENCODINGS if e != "srgb_clip_control"]
    curves = list(CURVE_NAMES) + suite
    assert all(HL.resolve_curve(c) for c in CURVE_NAMES)
    return [io.Combo.Input(
        "signal", options=[LINEAR, LOG], default=LINEAR, optional=True,
        tooltip="What the values mean. scene-linear: light, 1.0 = white. log code: a log picture, which lies in 0-1 by "
                "design; it is decoded first and its blacks are checked too."),
        _primaries(),
        io.Combo.Input(
            "curve", options=curves, default="ARRI LogC3", optional=True,
            tooltip="Only used for log code: the log curve the clip was written with. Camera curves come with their "
                    "camera gamut. diffhdr_* and logc3_ei800 are the Suite's own codes (Rec.709 primaries). A wrong curve gives a wrong result.")]


def _timing_inputs() -> list:
    """The old node's nested timing, flat: the same ids, defaults and ranges."""
    from .audio_mask import _timing_input
    timing = _timing_input()
    manual = next(o for o in timing.options if o.key == "manual").inputs
    flat = [io.Combo.Input("timing", options=[o.key for o in timing.options], default=timing.options[0].key,
                           tooltip=timing.tooltip)]
    for inp in manual:
        flat.append(_shown(inp, inp.id, "Only used for manual timing. " + inp.tooltip, None))
    return flat


def _on_fail_input(default: str, blocks: bool):
    return io.Combo.Input(
        "on_fail", options=[REPORT, STOP] + ([BLOCK] if blocks else []), default=default, optional=True,
        tooltip="What a failed check does. report only: nothing stops. stop the run: the queue stops with the report as "
                "its error."
                + (" block what follows: only what is wired to images, audio, text or model is skipped; every other "
                   "branch finishes." if blocks else ""))


def _shown(inp, new_id: str, tip: str | None, optional: bool | None):
    """The old node's input as H3 QC shows it: same widget, range and default."""
    inp = copy.copy(inp)
    if new_id != inp.id:
        inp.id, inp.display_name = new_id, None
    inp.extra_dict = dict(inp.extra_dict or {})
    if inp.extra_dict.pop("c2c_section", None):         # sections are only read from top-level inputs
        inp.advanced = True
    if isinstance(inp, io.Int.Input) and inp.id == "seed":
        inp.control_after_generate = False              # its extra row would stay behind at every mode switch
    if tip:
        inp.tooltip = tip
    if optional is not None:
        inp.optional = optional
    return inp


# ---- the clip's signal ---------------------------------------------------------------------------------------------------

@dataclass
class Signal:
    """How the clips of one run are measured. ``tone_view`` / ``log_view`` are None for display frames, else functions frame ->
    picture that work on one frame (or a small chunk) at a time."""
    linear: bool = False
    primaries: str = "rec709"
    note: str = "Measured on the clip as it is (display 0-1)."
    warnings: list = field(default_factory=list)
    brightest: float = 0.0                      # of all frames that went through log_view

    def _to709(self, x):
        return HM.gamut_convert(x, self.primaries, "rec709")

    @property
    def tone_view(self):
        return (lambda x: HM.tonemap_preview(self._to709(x))) if self.linear else None

    @property
    def log_view(self):
        """Notes the brightest value too: the log copy ends at about 55x white."""
        def view(x):
            x = self._to709(x)
            self.brightest = max(self.brightest, float(x.max()))
            return HM.encode(x, LOG_VIEW)
        return view if self.linear else None

    def past_the_log_copy(self) -> list:
        end = float(HM.decode(torch.ones(1), LOG_VIEW))
        return [f"light above {end:.0f}x white looks the same in the log copy, and the clips go up to {self.brightest:.0f}x: "
                "a difference there is not seen. For the picture itself use 'picture: frame difference' with method pixel."
                ] if self.brightest > end * 1.001 else []

    def said(self, how: str) -> str:
        return f"The clip is scene-linear HDR ({self.primaries}). {how} The clip itself is unchanged." if self.linear \
            else self.note


def _signal(v: dict, clips: dict, default: str = AUTO) -> Signal:
    """Decide once for all ``clips`` (name -> tensor, or None when not connected). Takes ``signal`` and ``primaries`` out of
    ``v``."""
    kind, primaries = v.pop("signal", None) or default, v.pop("primaries", None) or "rec709"
    clips = {k: c for k, c in clips.items() if c is not None}
    if kind == LINEAR:
        return Signal(True, primaries)
    hdr = {k: is_scene_linear(c) for k, c in clips.items()}
    if kind == DISPLAY:
        s = Signal()
        over = [k for k, x in hdr.items() if x]
        if over:
            s.warnings.append(f"{' and '.join(over)} holds light beyond 0-1, but signal is '{DISPLAY}'. Set signal to "
                              f"'{LINEAR}' if it is HDR.")
        return s
    if any(hdr.values()) and not all(hdr.values()):
        raise ValueError(f"{WHO}: one clip is HDR and the other is not ({', '.join(k for k, x in hdr.items() if x)} holds "
                         f"light beyond 0-1, {', '.join(k for k, x in hdr.items() if not x)} does not). Set signal "
                         "yourself. If one of them really is an ordinary picture, convert it first.")
    if any(hdr.values()):
        return Signal(True, primaries, warnings=[f"signal is auto: the clip holds light beyond 0-1, so it was read as "
                                                 f"scene-linear with {primaries} primaries"])
    return Signal()


# ---- small helpers ---------------------------------------------------------------------------------------------------------

def _blocker(message: str):
    from comfy_execution.graph_utils import ExecutionBlocker
    return ExecutionBlocker(message)


def _clean(x: Any):
    """JSON the browser can read: no NaN or Infinity, no numpy types."""
    if isinstance(x, dict):
        return {str(k): _clean(y) for k, y in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(y) for y in x]
    if isinstance(x, np.generic):
        x = x.item()
    return None if isinstance(x, float) and not math.isfinite(x) else x


def _json_dict(text: str) -> dict:
    d = json.loads(text)
    return d if isinstance(d, dict) else {"value": d}


def _first(text: str, n: int = 160) -> str:
    return (str(text).strip().splitlines() or [""])[0][:n]


def _check_path(path: str) -> None:
    """A server that other machines can reach reads only inside the media folders (the pack's own rule)."""
    from mmx_vendor.c2c_core import media_roots
    message = media_roots.check_run_path(path) if str(path or "").strip() else None
    if message:
        raise ValueError(f"{WHO}: {message}")


def _compared(n: int, total: int, why: str, unit: str = "frames") -> list:
    """The one warning for frames or seconds that were left out; nothing when all were compared."""
    return [f"compared {n} of {total} {unit}: {why}"] if n != total else []


def _lengths(**clips) -> tuple[int, list]:
    """(frames that exist in both clips, the warning when one is longer)"""
    (a, x), (b, y) = clips.items()
    x, y = int(x.shape[0]), int(y.shape[0])
    return min(x, y), _compared(min(x, y), max(x, y), f"{a} has {x}, {b} has {y}")


def _left_out(n: int, total: int, unit: str = "frames") -> list:
    """The failure for clips of very different length: a pass must not speak for what nobody compared."""
    return [] if n >= (1 - LEFT_OUT) * total else [
        f"FAIL: only {n:g} of {total:g} {unit} could be compared, because one side is shorter. That is no pass for the rest."]


def _finite(clip: torch.Tensor) -> bool:
    """No NaN or Inf. One frame at a time: a check of the whole clip needs more memory than the clip."""
    for f in clip:
        _interrupt()
        if not torch.isfinite(f).all():
            return False
    return True


def _same_size(**clips) -> None:
    (a, x), (b, y) = clips.items()
    if x.shape[1:3] != y.shape[1:3]:
        raise ValueError(f"{WHO}: {a} is {x.shape[2]}x{x.shape[1]} and {b} {y.shape[2]}x{y.shape[1]}. Give both at the same "
                         "size.")


def _ranges(items) -> str:
    """[6, 7, 8, 11] -> '6-8, 11'"""
    runs: list = []
    for i in items:
        if runs and i == runs[-1][1] + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    return _frames(f"{a}" if a == b else f"{a}-{b}" for a, b in runs)


def _progress(total: int) -> Callable:
    """step(n=1) moves the node's progress bar."""
    try:
        from comfy.utils import ProgressBar
    except ImportError:
        return lambda n=1: None
    bar = ProgressBar(total)
    return lambda n=1: bar.update(n)


def _frames(items, limit: int = 12) -> str:
    items = list(items)
    return ", ".join(map(str, items[:limit])) + (" ..." if len(items) > limit else "")


# ---- the modes -----------------------------------------------------------------------------------------------------------
# A mode's function gets (mode, values by input name, on_fail) and returns what it made:
#   passed (True / False / None = measured only), report, json (a dict, written with the h3.qc header) or report_json (the
#   old node's JSON with its own contract, as it is), headline, warnings, ui, and the outputs it fills.

@dataclass(frozen=True)
class Mode:
    key: str
    run: Callable
    old: str = ""                                   # "module:Class" of the node whose inputs are shown
    also: tuple = ()                                # further "module:Class" it calls
    show: tuple | None = None                       # None = every old input but the dropped ones
    drop: tuple = ()
    rename: dict = field(default_factory=dict)      # old input name -> name here
    fixed: dict = field(default_factory=dict)       # old inputs that are not shown, with their value
    tips: dict = field(default_factory=dict)
    optional: tuple = ()
    lead: tuple = ()                                # inputs shown first
    extra: Callable = list
    on_fail: str | None = None                      # the default; None = there is nothing to stop
    gives: tuple = ()                               # outputs filled besides report and report_json

    @property
    def blocks(self) -> bool:
        return any(o in PASS_THROUGH for o in self.gives)


_CLASSES: dict[str, type] = {}
_ERRORS: dict[str, str] = {}                        # mode key -> why it did not load


def _cls(spec: str) -> type:
    if spec not in _CLASSES:
        module, name = spec.split(":")
        _CLASSES[spec] = getattr(importlib.import_module(f".{module}", __package__), name)
    return _CLASSES[spec]


def _old_args(m: Mode, v: dict) -> dict:
    """The values by the old node's own input names."""
    back = {new: old for old, new in m.rename.items()}
    return {back.get(k, k): x for k, x in v.items()} | m.fixed


def _old(m: Mode, v: dict, **more):
    return _cls(m.old).execute(**_old_args(m, v), **more)


def _look(m, v, on_fail):
    sig = _signal(v, {"images": v["images"], "reference_images": v.get("reference_images")})
    if sig.warnings and not sig.linear:
        raise ValueError(f"{WHO}: {sig.warnings[0]} These numbers are defined for a picture in 0-1.")
    return _look_made(v["images"], v.get("reference_images"), sig)


def _look_out(images, reference, sig):
    """(report, strip, metrics dict) of H3 Color QC."""
    from . import color_qc
    if not _finite(images):
        raise ValueError(f"{WHO}: the clip holds NaN or Inf, so these numbers can not be measured.")
    if sig.linear:
        out = color_qc.measure(images, reference, view=sig.tone_view)
    else:
        out = _cls("color_qc:MiniMaxH3_ColorQC").execute(images, reference)
    metrics = json.loads(out.args[2])
    if sig.linear:
        metrics["measured_on"] = f"tone-mapped copy of scene-linear {sig.primaries}"
    return out.args[0], out.args[1], metrics


_TONED = "Measured on a tone-mapped copy."


def _look_made(images, reference, sig):
    report, strip, metrics = _look_out(images, reference, sig)
    text = json.dumps(_clean(metrics))
    warnings = list(sig.warnings) if sig.linear else []
    if reference is not None and not _finite(reference):
        warnings.append("reference_images holds NaN or Inf: the colour distance to it is not reliable")
    if sig.linear:
        report = f"{sig.said(_TONED)} To check the HDR itself use the mode 'hdr: range and detail'.\n{report}"
    return {"passed": None, "report": report, "report_json": text, "chart": strip, "images": images,
            "headline": f"colourfulness {metrics['colourfulness']:.1f}, {metrics['dynamic_range_stops']:.1f} stops, "
                        f"{metrics['clipped_fraction']:.2%} clipped",
            "warnings": warnings, "ui": {"mmx_color_qc": [text]}}


def _ab(m, v, on_fail):
    clips = {s: v.pop(f"images_{s}", None) for s in "ab"}
    given = {s: v.pop(f"metrics_json_{s}", None) or None for s in "ab"}
    for s in "ab":
        if (clips[s] is None) == (given[s] is None):
            raise ValueError(f"{WHO}: connect images_{s} or metrics_json_{s}, exactly one of them.")
    sig = _signal(v, {f"images_{s}": c for s, c in clips.items()})
    if sig.warnings and not sig.linear:
        raise ValueError(f"{WHO}: {sig.warnings[0]} These numbers are defined for a picture in 0-1.")
    warnings, view, left = list(sig.warnings), clips, []
    if None not in clips.values():
        n, short = _lengths(images_a=clips["a"], images_b=clips["b"])
        warnings += short
        left = _left_out(n, max(len(c) for c in clips.values()))
        view = {s: c[:n] for s, c in clips.items()}
    broken = [f"images_{s}" for s, c in view.items() if c is not None and not _finite(c)]
    if broken:
        report = f"FAIL: {' and '.join(broken)} holds NaN or Inf. There is nothing to compare."
        return {"passed": False, "report": report, "json": {"pass": False}, "headline": report, "warnings": warnings,
                **({"images": clips["b"]} if clips["b"] is not None else {})}
    sides, space = {}, {}
    for s in "ab":
        sides[s] = given[s] if clips[s] is None else json.dumps(_look_out(view[s], None, sig)[2])
        try:
            space[s] = json.loads(sides[s]).get("measured_on")
        except (AttributeError, TypeError, ValueError):
            space[s] = None                                     # the old node names the broken input below
    if space["a"] != space["b"]:
        raise ValueError(f"{WHO}: A was measured on {space['a'] or 'a display picture'} and B on "
                         f"{space['b'] or 'a display picture'}. These numbers can not be compared.")
    if v.get("golden_mode") == "compare to golden" and v.get("golden_path"):
        import folder_paths
        _check_path(os.path.join(folder_paths.get_output_directory(), str(v["golden_path"]).strip()))
    out = _old(m, {**v, "metrics_json_a": sides["a"], "metrics_json_b": sides["b"]})
    table, vj, ok, golden_ok, golden = out.args
    d = json.loads(vj)
    with_golden = v.get("golden_mode", "off") != "off"
    passed = bool(ok) and (bool(golden_ok) or not with_golden) and not left
    report = "".join(f"{x}\n" for x in left) + (sig.said(_TONED) + "\n" if sig.linear else "") + table
    if with_golden:
        g = json.loads(golden) if golden.lstrip().startswith("{") else {"summary": golden}
        d["golden"] = {"pass": bool(golden_ok), **g}
        report += f"\n\nGolden: {'pass' if golden_ok else 'FAIL'}. {g.get('summary', '')}"
    return {"passed": passed, "report": report, "json": d, "headline": _first(left[0] if left else d["summary"]), "warnings": warnings,
            "ui": {**(out.ui or {}), "mmx_quality_ab": [vj]}, **({"images": clips["b"]} if clips["b"] is not None else {})}


def _diff(m, v, on_fail):
    seen = {k: v.get(f"{k}_images") for k in "ab"}
    looked = []
    if (v.get("signal") or AUTO) == AUTO:
        from .sequence_diff import _Source
        for k in "ab":
            if v.get(k) is not None:                            # a lazy video: decide from frames over its whole length
                src = _Source(k, v[k], None)
                at = sorted({round(i * (src.count - 1) / 15) for i in range(16)}) if src.count else []
                seen[k] = src.read(at) if at else None
                looked.append(f"auto looked at {len(at)} of {src.count} frames of {k} to tell HDR from an ordinary picture.")
    sig = _signal(v, seen)
    pixel = v.get("method", "ssim") == "pixel"
    colour = None if pixel else []                                      # both SSIM methods look at the brightness only
    out = _cls(m.old).measure(**v, view=None if pixel else sig.log_view, skip_empty=True, colour=colour)
    if sig.linear and not pixel:
        said = sig.said(f"Compared on a log copy ({LOG_VIEW}).")
    else:
        said = f"The clips are scene-linear HDR; the difference is in linear units (1.0 = white)." if sig.linear \
            else sig.note
    diff, rep_text, changed, flicker = out.args
    rep, runs = json.loads(rep_text), json.loads(changed)
    rep["notes"] += sig.past_the_log_copy()
    broken = any("hold NaN or Inf" in x for x in rep["notes"])      # never "the same", whatever the threshold
    rep["changed_intervals"], rep["measured_on"] = runs, said
    counts = [len(v[k]) if v.get(k) is not None else int(v[f"{k}_images"].shape[0]) for k in "ab"]
    left = _left_out(min(counts), max(counts)) if rep["alignment"] == "position" else []
    lines, head = [*left], f"{rep['changed']} of {rep['compared']} frames differ, largest {rep['max']:.4f}"
    if colour is not None:
        colour = [x if math.isfinite(x) else 1.0 for x in colour]
        over = [n for n, x in zip(rep["frames"], colour) if x > rep["threshold"]]
        rep["colour_max"], rep["colour_changed"] = max(colour), over
        if over:
            lines.append(f"FAIL: the colour differs in {len(over)} frames: {_ranges(over)}. Largest {max(colour):.5f}, limit "
                         f"{rep['threshold']:g}.")
            head = f"the colour differs in {len(over)} of {rep['compared']} frames" if not rep["changed"] else head
    lines += [said, *looked, f"{rep['compared']} frames compared ({rep['method']}, by {rep['alignment']}"
             + (", inside the mask" if rep["masked"] else "") + ").",
             f"Difference: mean {rep['mean']:.5f}, 95 % below {rep['p95']:.5f}, largest {rep['max']:.5f}; "
             f"limit {rep['threshold']:g}.",
             f"{rep['changed']} frames are above the limit" + (": " + ", ".join(
                 f"{a}" if a == b else f"{a}-{b}" for a, b in runs[:20]) + (" ..." if len(runs) > 20 else "")
                 if runs else "") + ".",
             *([] if colour is None else [f"Only the brightness goes into these numbers. Colour on its own: largest difference "
                                          f"{max(colour):.5f}, same limit."]),
             "Largest at: " + ", ".join(f"frame {w['frame']} ({w['difference']:.5f})" for w in rep["worst"][:5]) + "."]
    passed = rep["changed"] == 0 and not broken and not left and not rep.get("colour_changed")
    return {"passed": passed, "report": "\n".join(lines + rep["notes"]), "report_json": json.dumps(rep),
            "picture": diff, "chart": flicker, **({"images": v["b_images"]} if v.get("b_images") is not None and
                                                  v.get("b") is None else {}),
            "headline": _first(left[0]) if left else head,
            "warnings": sig.warnings + rep["notes"]}


def _drift(m, v, on_fail):
    sig = _signal(v, {"original": v["original"], "edited": v["edited"]})
    _same_size(original=v["original"], edited=v["edited"])
    from mmx_utils.drift_qc import exterior_of
    n, short = _lengths(original=v["original"], edited=v["edited"])
    left = _left_out(n, max(len(v["original"]), len(v["edited"])))
    if n:
        empty = [i for i, f in enumerate(exterior_of(v["edit_mask"], n, tuple(v["original"].shape[1:3]))) if not f.any()]
        if len(empty) == n:
            raise ValueError(f"{WHO}: edit_mask covers the whole picture, so there is no background to measure. 1 = edited, 0 "
                             "= background.")
        if empty:
            short = _compared(n - len(empty), max(len(v["original"]), len(v["edited"])),
                              f"edit_mask covers the whole picture in frames {_ranges(empty)}"
                              + ("; the clips differ in length" if short else ""))
    about: dict = {}
    out = _cls(m.old).measure(**_old_args(m, v), view=sig.log_view, details=about)
    _per, heat, passed, report, placement = out.args
    d = _json_dict(out.ui["mmx_drift"][0])
    d["measured_on"] = sig.said(f"Measured on a log copy ({LOG_VIEW}).")
    if placement:
        d["placement"] = json.loads(placement)
    shown, broken = dict(out.ui), [i for i, x in enumerate(d["drift_px"]) if not math.isfinite(x)]
    if broken:                                          # NaN compares as "not above the limit": never a pass
        good = [(x, -i) for i, x in enumerate(d["drift_px"]) if math.isfinite(x)]
        peak, at = max(good) if good else (0.0, 0)
        d.update(peak_px=peak, peak_frame=-at, passed=False, frames_without_a_number=broken)
        passed = False
        report = (f"FAIL: frame {_ranges(broken)} gives no number (NaN or Inf in a clip), so the background was not checked "
                  f"there.\nThe other frames: {report}")
    else:
        most, changed = (max((x, -i) for i, x in enumerate(about[k])) for k in ("most_px", "changed"))
        d.update(most_moved_px=about["most_px"], changed_share=about["changed"])
        local = [f"FAIL: part of the background moved: peak={most[0]:.4f}px threshold={d['threshold_px']:g}px in frame "
                 f"{-most[1]} (98 % of the background moved less)."] if most[0] > d["threshold_px"] + MOST_MOVED and passed else []
        if changed[0] > CHANGED_PART:
            local.append(f"FAIL: {changed[0]:.0%} of the background holds another picture in frame {-changed[1]}, so its "
                         "movement can not be measured there.")
        elif changed[0] > 0.01:
            short = [*short, f"{changed[0]:.0%} of the background holds another picture in frame {-changed[1]} (a shadow or "
                             "a reflection that went with the edit?)"]
        if left or local:
            passed, d["passed"] = False, False
            report = "\n".join([*left, *local, report])
        else:
            report += (f"\nOn average over the background: {d['peak_px']:.2f} px in the worst frame. Where it moved most: "
                       f"{most[0]:.2f} px (98 % of the background moved less).")
        head = _first(left[0]) if left else f"{changed[0]:.0%} of the background holds another picture" if \
            changed[0] > CHANGED_PART else (
            f"background moved {most[0]:.2f} px where it moved most, {d['peak_px']:.2f} px on average (limit "
            f"{d['threshold_px']:g})")
    if d["passed"] != json.loads(out.ui["mmx_drift"][0])["passed"] or broken:
        shown["mmx_drift"] = [json.dumps(_clean({k: d[k] for k in json.loads(out.ui["mmx_drift"][0])}))]
    warnings = sig.warnings + short + sig.past_the_log_copy()
    if sig.linear:
        warnings.append("on HDR the drift was only checked with made-up moves of 0 to 2 px, not yet on a real shot")
    return {"passed": bool(passed), "report": f"{d['measured_on']}\n{report}", "json": d, "picture": heat,
            "images": v["edited"], "warnings": warnings, "ui": shown,
            "headline": f"frame {_ranges(broken)} could not be measured" if broken else head}


# ---- lips, one result per face ---------------------------------------------------------------------------------------------

def _face_tracks(boxes, n: int) -> dict:
    """face id -> {frame: (x, y, w, h)}. One box = one face in every frame; a list with one list of boxes per frame =
    box k is face k (its metadata id names it when it has one)."""
    if isinstance(boxes, dict):
        boxes = [[boxes]] * n
    if not (isinstance(boxes, list) and boxes and all(isinstance(f, list) for f in boxes)):
        raise ValueError(f"{WHO}: face_boxes must be one box, or one list of boxes per frame (box 1 is face 1, and so on).")
    if len(boxes) < n:
        raise ValueError(f"{WHO}: face_boxes covers {len(boxes)} frames and the clips have {n}. Give boxes of the same "
                         "clip.")
    tracks: dict[str, dict] = {}
    for t, row in enumerate(boxes[:n]):
        for k, b in enumerate(row):
            if not isinstance(b, dict):
                continue
            meta = b.get("metadata")
            name = str((meta or {}).get("id", k + 1) if isinstance(meta, dict) else k + 1)
            if float(b.get("width") or 0) > 0 and float(b.get("height") or 0) > 0:
                tracks.setdefault(name, {})[t] = (float(b["x"]), float(b["y"]), float(b["width"]), float(b["height"]))
    if not tracks:
        raise ValueError(f"{WHO}: face_boxes holds no box.")
    return tracks


def _crop_places(track: dict, h: int, w: int, grow: float = 1.6):
    """(frames, top-left corners, crop height, crop width): one crop size per face, so its frames stack."""
    frames = sorted(track)
    cw = min(w, max(64, math.ceil(max(track[t][2] for t in frames) * grow)))
    ch = min(h, max(64, math.ceil(max(track[t][3] for t in frames) * grow)))
    places = []
    for t in frames:
        x, y, bw, bh = track[t]
        places.append((min(max(0, round(y + bh / 2 - ch / 2)), h - ch), min(max(0, round(x + bw / 2 - cw / 2)), w - cw)))
    return frames, places, ch, cw


def _lips_of(plate: np.ndarray, edited: np.ndarray, gnm_dir: str) -> tuple[np.ndarray, dict]:
    """(overlay, result) for one face. A number that has no meaning is None, never 0."""
    from mmx_utils.gnm_v4_lip_proxy import evaluate_gnm_lipsync_qc
    about: dict = {}
    overlay, metrics, _text = evaluate_gnm_lipsync_qc(plate, edited, gnm_dir=gnm_dir, details=about)
    missing = [name for name, n in zip(("original", "edited"), about["found"]) if not n]
    if missing:
        return overlay, {"measured": False, "reason": f"no face was found in {' or '.join(missing)}"}
    res = {k: (None if k in about["undefined"] else x) for k, x in metrics.items()}
    res.update(measured=True, reason="", faces_found={"original": about["found"][0], "edited": about["found"][1]},
               frames=int(plate.shape[0]))
    if res["aperture_r"] is None:
        res.update(measured=False, reason="the mouth does not move in one of the clips, so there is nothing to compare")
    return overlay, res


def _lip_line(name: str, r: dict) -> str:
    if not r["measured"]:
        return f"Face {name}: NOT measured, {r['reason']}."
    num = lambda k, f="{:+.3f}": "not measured" if r.get(k) is None else f.format(r[k])  # noqa: E731
    return (f"Face {name} ({r['frames']} frames): mouth opening follows the original r {num('aperture_r')}, its speed r "
            f"{num('velocity_r')}; lips {r['lip_lmd_px']} px apart on average ({r['lip_lmd_iod_pct']} % of the eye "
            f"distance); closed at the same time {r['bilabial_agree_pct']} %. Jaw r {num('openxr_jaw_drop_r')}, lips "
            f"pressed r {num('openxr_lip_pressor_r')}, rounded r {num('openxr_lip_funneler_r')}.")


def _lips(m, v, on_fail):
    sig = _signal(v, {"original": v["original"], "edited": v["edited"]})
    original, edited = v["original"], v["edited"]
    n, short = _lengths(original=original, edited=edited)
    _same_size(original=original, edited=edited)
    h, w = int(original.shape[1]), int(original.shape[2])
    boxes = v.get("face_boxes")
    tracks = _face_tracks(boxes, n) if boxes is not None else None

    def cut(clip, frames, places, ch, cw):
        out = np.empty((len(frames), ch, cw, 3), np.float32)
        for i, (t, (y, x)) in enumerate(zip(frames, places)):
            _interrupt()
            f = clip[t, y:y + ch, x:x + cw, :3]
            out[i] = (sig.tone_view(f) if sig.linear else f.detach().float()).cpu().numpy()
        return out

    try:
        from mmx_utils.gnm_v4_lip_proxy import default_gnm_dir
        gnm_dir = str(v.get("gnm_models_dir") or default_gnm_dir())
        faces = {}
        if tracks is None:
            whole = (range(n), [(0, 0)] * n, h, w)
            pair = [cut(c, *whole) if sig.linear else c[:n, ..., :3].detach().float().cpu().numpy()     # no copy
                    for c in (original, edited)]
            picture, faces["1"] = _lips_of(*pair, gnm_dir)
            picture = torch.from_numpy(np.ascontiguousarray(picture))
        else:
            picture = torch.empty((n, h, w, 3))
            for t in range(n):
                _interrupt()
                a, b = (c[t, ..., :3].float().cpu() for c in (original, edited))
                picture[t] = ((sig.tone_view(a) + sig.tone_view(b)) if sig.linear else (a.clamp(0, 1) + b.clamp(0, 1))) * 0.5
            for name, track in tracks.items():
                frames, places, ch, cw = _crop_places(track, h, w)
                overlay, faces[name] = _lips_of(cut(original, frames, places, ch, cw),
                                                cut(edited, frames, places, ch, cw), gnm_dir)
                if len(frames) < n:
                    faces[name]["frames_without_a_box"] = n - len(frames)
                for o, t, (y, x) in zip(overlay, frames, places):
                    picture[t, y:y + ch, x:x + cw] = torch.from_numpy(np.ascontiguousarray(o))
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] not in ("gnm", "cv2", "ai_edge_litert", "tflite_runtime", "tensorflow"):
            raise
        raise RuntimeError(f"{WHO}: the lip check needs the Python package '{exc.name}', which is not installed here. "
                           "Install Google GNM (package 'gnm') and its models in models/gnm/v4_0, or use another "
                           "mode.") from exc
    except FileNotFoundError as exc:
        raise RuntimeError(f"{WHO}: the lip check needs the Google GNM v4.0 models (gnm_head.npz and tflite/gmr_head). "
                           f"Put them in models/gnm/v4_0 or set gnm_models_dir. ({exc})") from exc
    done = {k: r for k, r in faces.items() if r["measured"]}
    worst = min(done, key=lambda k: done[k]["aperture_r"]) if done else None
    lines = [sig.said(_TONED)]
    lines.append("One face was measured. Connect face_boxes to measure every face." if tracks is None and done else
                 f"{len(done)} of {len(faces)} faces were measured.")
    lines += [_lip_line(k, r) for k, r in faces.items()]
    warnings = sig.warnings + short + [f"face {k}: not measured, {r['reason']}" for k, r in faces.items() if not r["measured"]]
    for k, r in faces.items():
        if r.get("frames_without_a_box"):
            warnings.append(f"face {k}: {r['frames_without_a_box']} frames have no box and were not measured")
        if r.get("openxr_offline"):
            warnings.append(f"face {k}: jaw, pressed and rounded lips were not measured ({r['openxr_offline']})")
    warnings = list(dict.fromkeys(warnings))
    lines += [f"Note: {x}" for x in warnings]
    lines.append("The check fits a human head. For an animal or a creature its numbers are not reliable: check the mouth "
                 "by eye.")
    head = f"{len(done)} of {len(faces)} faces measured" + (
        f", weakest mouth match r {done[worst]['aperture_r']:+.2f} (face {worst})" if done else "")
    return {"passed": None, "report": "\n".join(lines), "headline": head, "warnings": warnings, "picture": picture,
            "images": edited, "json": {"faces": [{"id": k, **r} for k, r in faces.items()], "worst": worst,
                                       "measured_on": sig.said(_TONED)}}


# ---- hdr -------------------------------------------------------------------------------------------------------------------

def _hdr_info(text) -> tuple[str, list[str]]:
    """(what an hdr_info text states, warnings). H3 Open Regen writes it as JSON; any other text is taken as it is. It is a
    statement, so it never changes the verdict."""
    text = str(text or "").strip()
    try:
        d = json.loads(text)
    except ValueError:
        return text[:500], []
    if not isinstance(d, dict):
        return text[:500], []
    origin = {"measured": "from an HDR plate", "generated_model": "generated by an HDR LoRA",
              "generated_no_model": "an expansion without a model", "none_above_white": "no light above white"}
    facts = [origin.get(str(d["light"]), str(d["light"])[:80])] if d.get("light") else []
    facts += [f"{k} {str(d[k])[:80]}" for k in ("space", "peak", "share_above_white") if d.get(k) not in (None, "")]
    if d.get("weights"):
        facts.append("weights " + str(d["weights"]).replace("\\", "/").rsplit("/", 1)[-1][:80])     # no folders
    clipped = any(d.get(k) is True for k in ("clipped", "clipped_by_decoder"))
    return ", ".join(facts), ["hdr_info says the decoder clipped this clip"] if clipped else []


_HDR_LIMITS = ("This measures range and detail. It can not tell captured light from generated light. The 8-bit test finds a "
               "picture that was made brighter with one gain or one curve per frame. It does not find a gain that differs from "
               "pixel to pixel, and not a picture that got grain, a resize, a blend or a VAE pass. The test for clipped "
               "highlights does not survive a resize or grain of about 1 % either.")


def _against(r: dict, verdict: dict) -> list[str]:
    """The report lines for true_hdr. Another picture is a failure, and goes into ``verdict``."""
    num = lambda x, unit: "not measured" if x is None or not math.isfinite(x) else f"{x:.3f}{unit}"  # noqa: E731
    psnr, al = r["pu21_psnr"], r["alignment"]
    offset = al["frame_offset"] if al["frame_offset_measured"] else "not measured (too little moves, or too few frames)"
    if math.isnan(psnr) or psnr < PSNR_FAIL:
        verdict["fail"].append(f"this is not the picture in true_hdr: PU21-PSNR {psnr:.1f} dB (below {PSNR_FAIL:g})")
        verdict["status"] = "FAIL"
    elif psnr < PSNR_LOOK:
        verdict["check"].append(f"the clip differs from true_hdr: PU21-PSNR {psnr:.1f} dB (below {PSNR_LOOK:g})")
        verdict["status"] = "CHECK" if verdict["status"] == "PASS" else verdict["status"]
    return [f"Against true_hdr ({r['frames_compared']} frames): PU21-PSNR {psnr:.1f} dB. Shift {al['shift_magnitude_px']:.2f} "
            f"px, frame offset {offset}. Brightness error in the highlights "
            f"{num(r['highlight_error_stops'], ' stops')}, colour error {num(r['delta_uv_mean'], '')} u'v' (highlights "
            f"{num(r['delta_uv_highlights'], '')})."]


def _hdr(m, v, on_fail):
    from mmx_utils import hdr_log as HL
    from mmx_utils import hdr_qc as HQ
    images, true = v["images"], v.get("true_hdr")
    kind, primaries, curve = v.get("signal") or LINEAR, v.get("primaries") or "rec709", None
    frame = lambda clip, i: clip[i, ..., :3].detach().float().cpu()  # noqa: E731
    source, warnings = _hdr_info(v.get("hdr_info"))
    more = {}
    if kind == LOG:
        curve = v.get("curve") or "ARRI LogC3"
        if curve in HM.ENCODINGS:
            primaries = "rec709"
            decode = lambda c: HM.decode(c, curve).numpy()  # noqa: E731
            black = float(HM.encode(torch.zeros(1), curve))
            foot = (lambda c: float((c < black - 0.002).mean())) if black > 0 else None
        else:
            primaries = "acescg"                                # hdr_log brings the camera gamut to ACEScg
            decode = lambda c: HL.decode(c.numpy(), curve)  # noqa: E731
            foot = (lambda c: HL.footroom_fraction(c, curve)) if HL.code_of_black(curve) > 0 else None
        read = lambda clip: lambda i: decode(frame(clip, i))  # noqa: E731
        more = {"read_codes": lambda i: frame(images, i).numpy(), "footroom": foot}
        said = f"Read as {curve} log code. The result is only true if the clip really was written with that curve."
        if foot is None:
            warnings.append(f"{curve} has no code below black, so an ordinary picture set to this curve by mistake can not "
                            "be detected")
    else:
        read = lambda clip: lambda i: frame(clip, i).numpy()  # noqa: E731
        said = f"Read as scene-linear light ({primaries}), 1.0 = white."
    n = int(images.shape[0])
    if true is not None:
        _same_size(images=images, true_hdr=true)
        warnings += _lengths(images=images, true_hdr=true)[1]
        more.update(read_ref=read(true), n_ref=int(true.shape[0]))
    rep = HQ.run_stream(read(images), n, progress=_progress(n), gamut_name=primaries, white_nits=float(v.get("white_nits", 100.0)),
                        **more)
    verdict = rep["verdict"]
    against = _against(rep["reference"], verdict) if rep.get("reference") else []
    passed = verdict["status"] != "FAIL"
    no_range = [f for f in verdict["fail"] if f.startswith("no highlight range")]
    fails = [f for f in verdict["fail"] if f not in no_range]
    hl, q, t = rep["highlights"], rep["quantised"], rep["temporal"]
    dark = rep["frames_without_light"]
    if dark and not no_range:
        warnings.append(f"{len(dark)} of {n} frames have no light above white: {_ranges(dark)}")
    lines = [said]
    reach = rep["light"]["reach_stops"]
    trace = no_range and hl.get("peak_linear", 0) > 1.001
    stops = f"{rep['stops_above_white']:+.1f} stops" if rep["stops_above_white"] >= HQ.LIMITS["stops_above_white_min"] else \
        f"{reach:+.1f} stops at most"
    if no_range:
        lines.append((f"Hardly any light above white in this clip: {hl['share_above_white']:.3%} of pixels, brightest "
                      f"{hl['peak_linear']:.2f}. That is what a resize or a VAE leaves behind, not highlight range." if trace else
                      f"No light above white in this clip ({reach:+.2f} stops at most).") + " Do not label it HDR. A "
                     "dark shot can be correct; set on_fail to report only if so."
                     + ("" if kind == LOG else " If the clip is a log picture, set signal to log code."))
    lines += [f"FAIL: {f}" for f in fails] + [f"Look at: {c}" for c in verdict["check"]] + [f"Note: {x}" for x in warnings]
    if q["distinct_levels_per_channel"] <= HQ.LIMITS["quantised_levels_max"]:
        lines.append("An 8-bit picture turned into light with one gain or one curve has this few values. A clean computer-made "
                     "ramp has few too: if yours is one, set on_fail to report only.")
    if passed:
        lines.append(f"Light above white {'with detail ' if hl['texture_stops'] is not None else ''}was measured: {stops}."
                     + ("" if hl["texture_stops"] is not None else " It covers too few pixels to judge its detail."))
    lines.append(f"Above white: {hl['share_above_white']:.2%} of pixels"
                 + (f", brightest {hl['peak_linear']:.2f}, {hl['plateau_fraction']:.1%} of them at the brightest level of their frame"
                    if hl["plateau_fraction"] is not None else "") + ".")
    lines.append(f"Distinct values per channel: {q['distinct_levels_per_channel']} (8-bit gives about 256), counted on a "
                 f"sample of {q['pixels_sampled']} pixels from all {rep['frames']} frames, and in single frames. Everything else uses "
                 "every pixel. A high count proves nothing: grain, a resize or a VAE gives an 8-bit picture many values too.")
    if t:
        lines.append(f"Flicker {t['exposure_flicker_stops']:.3f} stops, in the highlights "
                     f"{t['highlight_flicker_stops']:.3f} stops.")
    lines += against + [x for x in verdict["info"] if not x.startswith("PU21-PSNR")]
    if int(images.shape[-1]) > 3:
        lines.append("The alpha channel was not checked.")
    lines.append(_HDR_LIMITS)
    if source:
        lines.append(f"Stated by hdr_info, not measured here: {source}.")
    head = (("hardly any" if trace else "no") + " light above white: do not label it HDR" if no_range else _first(fails[0]) if fails else
            f"{stops} above white{', with detail' if hl['texture_stops'] is not None else ''} (origin not proven)")
    return {"passed": passed, "report": "\n".join(lines), "headline": head, "warnings": verdict["check"] + warnings,
            "images": images, "json": {**rep, "checks": rep["verdict"], "signal": kind,
                                     "primaries": primaries, "curve": curve, "hdr_info": source or None}}


def _hdr_eval(m, v, on_fail):
    images, true = v["images"], v["true_hdr"]
    _same_size(images=images, true_hdr=true)
    n, short = _lengths(images=images, true_hdr=true)
    px = int(images.shape[1]) * int(images.shape[2])
    per = max(1, EVAL_PIXELS // max(1, px))
    parts, step = [], _progress(max(1, n))
    if n <= per:
        parts.append(_old(m, v).args[0])
        step(n)
    else:
        for s in range(0, n, per):
            _interrupt()
            e = min(n, s + per)
            part = _old(m, {**v, "images": images[s:e], "true_hdr": true[s:e]}).args[0]
            parts.append(f"== frames {s}-{e - 1} ==\n{part}")
            step(e - s)
        parts.insert(0, f"{n} frames, one table for every {per} so a long clip fits in memory. No frame was skipped.")
    if min(n, per) * px > 2_000_000:
        parts.append("The p99 columns use an even sample of up to about 2 million values or a little more per table; the "
                     "means use every pixel.")
    return {"passed": None, "report": "\n".join(parts), "json": {"frames_compared": n}, "images": images,
            "warnings": short,
            "headline": f"{n} frames compared with the true HDR"}


def _roundtrip(m, v, on_fail):
    passed, err, report, error_map, _same = _old(m, v).args
    return {"passed": bool(passed), "report": report, "picture": error_map, "images": v["images"],
            "json": {"max_error": float(err), "tolerance": float(v.get("tolerance", 1e-4))},
            "headline": f"largest error {float(err):.3g}"}


# ---- sound -----------------------------------------------------------------------------------------------------------------

def _sound(m, v, on_fail):
    sounds = {k: v[k] for k in ("reference_audio", "audio")}
    for k, a in sounds.items():
        if not a["waveform"].numel():
            raise ValueError(f"{WHO}: {k} has no samples.")
    rates = [int(a.get("sample_rate", 32_000)) for a in sounds.values()]
    if rates[0] != rates[1]:
        raise ValueError(f"{WHO}: reference_audio is {rates[0]} Hz and audio {rates[1]} Hz. Resample one of them first.")
    broken = [k for k, a in sounds.items() if not torch.isfinite(a["waveform"]).all()]
    if broken:                                                  # NaN is never above a limit, so the gate would pass it
        report = f"FAIL: {' and '.join(broken)} holds NaN or Inf. There is nothing to compare."
        return {"passed": False, "report": report, "json": {}, "audio": v["audio"], "headline": report}
    a, b = (int(x["waveform"].shape[-1]) for x in sounds.values())
    warnings, n, rate = [], min(a, b), rates[0]
    if abs(a - b) > 0.05 * rate:                                # the level and low-tone checks add up the whole sound
        warnings = [f"compared {n / rate:.2f} of {max(a, b) / rate:.2f} s: reference_audio has {a / rate:.2f} s, audio "
                    f"{b / rate:.2f} s"]
        v = {**v, **{k: {**x, "waveform": x["waveform"][..., :n]} for k, x in sounds.items()}}
    left = _left_out(round(n / rate, 2), round(max(a, b) / rate, 2), "s")
    passed, report = _sound_verdict(m, v)
    return {"passed": passed and not left, "report": "\n".join([*left, report]), "json": {}, "audio": sounds["audio"],
            "headline": _first(left[0] if left else report), "warnings": warnings}


SILENCE = 1e-5                              # level (RMS) below the last bit of a 16-bit file


def _sound_verdict(m, v) -> tuple[bool, str]:
    """The gate, which mixes to mono and divides by the reference's level. Where that mix is silent its numbers mean
    nothing: silence is judged here, and channels that cancel each other are measured one by one."""
    waves = {k: v[k]["waveform"].float() for k in ("reference_audio", "audio")}
    rms = lambda w: float(w.pow(2).mean().sqrt())  # noqa: E731
    mono = {k: rms(w.mean(-2)) < SILENCE for k, w in waves.items()}
    silent = [k for k, w in waves.items() if rms(w) < SILENCE]
    if len(silent) == 2:
        return True, "Both sounds are silent."
    if silent:
        other = next(k for k in waves if k not in silent)
        return False, f"FAIL: {silent[0]} is silent and {other} is not."
    ch = [int(w.shape[-2]) for w in waves.values()]
    if any(mono.values()) and ch[0] == ch[1]:
        parts = []
        for c in range(ch[0]):
            one = {k: {**v[k], "waveform": v[k]["waveform"][..., c:c + 1, :]} for k in waves}
            parts.append(_sound_verdict(m, {**v, **one}))
        return all(p for p, _ in parts), "\n".join(
            [f"The channels cancel each other in a mono mix, so each was measured on its own: "
             f"{'all pass' if all(p for p, _ in parts) else 'FAIL'}."] + [f"Channel {c + 1}: {t}" for c, (_, t) in enumerate(parts)])
    passed, report, _same = _old(m, v).args
    return bool(passed), report


def _sound_join(m, v, on_fail):
    if not v["audio"]["waveform"].numel():
        raise ValueError(f"{WHO}: audio has no samples.")
    _same, report = _old(m, v).args
    return {"passed": None, "report": report, "json": {}, "audio": v["audio"], "headline": _first(report)}


# ---- before a render ---------------------------------------------------------------------------------------------------------

def _positions(m, v, on_fail):
    text, rep = _old(m, v).args
    d = json.loads(rep)
    n = len(d["warnings"])
    return {"passed": not n, "report": text, "json": d, "warnings": [str(w) for w in d["warnings"]],
            "headline": f"{n} position problem{'s' if n != 1 else ''}" if n else "no position problem"}


def _sigmas(m, v, on_fail):
    out = _old(m, v)
    return {"passed": None, "report": out.args[0], "json": json.loads(out.args[1]), "ui": dict(out.ui or {}),
            "headline": f"{len(json.loads(out.args[1])['sigmas_v'])} sigmas"}


def _patches(m, v, on_fail):
    passed, lines, results, warnings = True, [], {}, []
    for name, spec in (("protected layers", m.old), ("accelerators", m.also[0])):
        try:
            text = _cls(spec).execute(v["model"]).args[1]
            ok = True
            warnings += [x for x in text.splitlines() if x.startswith("WARNING")]
        except ValueError as exc:                               # both guards say "this must not run" this way
            text, ok, passed = str(exc), False, False
        lines.append(("" if ok else "FAIL: ") + text)
        results[name] = {"ok": ok, "message": text}
    return {"passed": passed, "report": "\n".join(lines), "json": {"checks": results}, "model": v["model"],
            "warnings": warnings, "headline": "no conflicting patch" if passed else "the model's patches clash: " + " and ".join(
                k for k, r in results.items() if not r["ok"])}


def _prompt(m, v, on_fail):
    ok, report, _same = _old(m, v).args
    return {"passed": bool(ok), "report": report, "json": {}, "text": v["prompt"], "headline": _first(report),
            "warnings": [x for x in report.splitlines() if x.startswith("NOTE")]}


def _props(m, v, on_fail):
    _refs, _text, ok, report, overlay = _old(m, v).args
    d = json.loads(report)
    d["policy"] = "warn" if on_fail == REPORT else "stop"       # what this run really does
    why = d.get("warning", "")
    if d["policy"] == "stop" and why:
        d["stopped"] = d.pop("warning")
    lines = ["No prop was found that the performer does not hold." if ok else f"FAIL: {why}",
             "Looked for: " + (", ".join(d["props"]) or "nothing") + "."]
    if d["locked"]:
        lines.append("Always allowed: " + ", ".join(d["locked"]) + ".")
    return {"passed": bool(ok), "report": "\n".join(lines), "json": d, "picture": overlay, "images": v["references"],
            "text": v.get("prompt", ""), "headline": "props match" if ok else _first(why)}


def _audio_mask(m, v, on_fail):
    timing = {"timing": v.pop("timing", None) or "auto"}
    timing |= {k: v.pop(k, d) for k, d in (("latents_per_second", 40.0), ("layout", "time last"))}
    report = _old(m, {**v, "timing": timing}).args[0]
    return {"passed": None, "report": report, "json": {}, "headline": _first(report),
            "warnings": [x for x in report.splitlines() if x.startswith("warning")]}


# ---- files and jobs ----------------------------------------------------------------------------------------------------------

_FILE_FAULTS = {"missing": "missing", "duplicates": "identical", "unreadable": "unreadable", "size_mismatch": "wrong size",
                "outside_expected": "outside the range", "same_number_twice": "same number twice"}


def _files(m, v, on_fail):
    _check_path(v.get("path", ""))
    from .sequence_auditor import _decode_errors
    done = []

    def decode(files):
        done.extend(files)
        return _decode_errors(files, _progress(max(1, len(files))))

    manifest, report, _count, sheet = _cls(m.old).measure(**_old_args(m, v), decode=decode).args
    d = json.loads(manifest)
    report += f"\nEvery picture was read completely ({len(done)} files)."
    faults = [word for k, word in _FILE_FAULTS.items() if d[k]]
    return {"passed": not faults and d["valid_count"] > 0, "report": report, "report_json": manifest, "chart": sheet,
            "headline": f"{d['valid_count']} good frames" + (", problems: " + ", ".join(faults) if faults else "")}


def _task(m, v, on_fail):
    _same, report, ok = _old(m, v).args
    d = json.loads(report)
    lines = ["The task spec can run." if ok else "The task spec can not run."]
    lines += [f"FAIL: {e}" for e in d["errors"]] + [f"Note: {w}" for w in d["warnings"]]
    return {"passed": bool(ok), "report": "\n".join(lines), "report_json": report, "text": v["task_spec"],
            "warnings": list(d["warnings"]), "headline": "the task spec can run" if ok else _first(d["errors"][0])}


def _segment_text(d: dict) -> list[str]:
    lines = []
    for c in d["checks"]:
        word = "FAIL" if not c["ok"] else "skipped" if c.get("skipped") else "look" if c.get("warning") else "ok"
        more = c.get("message") or c.get("why") or ""
        if not more:
            facts = [f"{k} {c[k]}" for k in ("value", "expected", "max", "min") if c.get(k) is not None]
            more = ", ".join(facts) + (f"{'; ' if facts else ''}frames {_frames(c['frames'])}" if c.get("frames") else "")
        lines.append(f"{word}: {c['name']}" + (f" ({more})" if more else ""))
    return lines


def _segment(m, v, on_fail):
    sig = _signal(v, {"images": v["images"], "plate": v.get("plate"), "context_images": v.get("context_images")}, DISPLAY)
    if sig.linear:
        ref = v.get("reference_face")
        if ref is not None and is_scene_linear(ref):
            v["reference_face"] = torch.stack([sig.tone_view(f) for f in ref])
        out = _cls(m.old).judge(**v, view=sig.tone_view)
    else:
        out = _old(m, v)
    d = _clean(json.loads(out.args[0]))
    text = json.dumps(d)
    bad = [c["name"] for c in d["checks"] if not c["ok"]]
    return {"passed": d["verdict"] == "pass", "report_json": text, "images": v["images"],
            "report": "\n".join([f"Segment {d['segment']}, attempt {d['attempt']}: {d['verdict']}.",
                                 sig.said("Limits that are display values use a tone-mapped copy; the plate outside the "
                                          "mask is compared on the real values.")] + _segment_text(d)
                                + [f"Note: {x}" for x in sig.warnings]),
            "warnings": sig.warnings + [c.get("message") or c.get("why") or c["name"] for c in d["checks"] if c.get("warning")],
            "headline": f"segment {d['segment']}: " + ("every check passed" if not bad else "failed: " + ", ".join(bad)),
            "ui": {"mmx_qc_gate": [text]}}


# ---- Spectrum benchmark --------------------------------------------------------------------------------------------------------

_BENCH = ("summary", "report_json_path", "report_markdown_path", "aggregate_json_path", "aggregate_markdown_path")


def _bench(m, v, on_fail):
    d = dict(zip(_BENCH, _old(m, v).args))
    files = [f"{k}: {x}" for k, x in d.items() if k != "summary" and x]
    return {"passed": None, "report": "\n".join([d["summary"], *files]), "json": d, "headline": _first(d["summary"])}


def _hdr_inputs():
    return [
        io.Image.Input("images", tooltip="The HDR clip to check. It leaves the node unchanged."),
        *_hdr_signal_inputs(),
        io.Image.Input("true_hdr", optional=True, tooltip="Optional: the true HDR clip, with the same signal as images. "
                                                          "Then shift, frame offset and errors are measured too."),
        io.Float.Input("white_nits", default=100.0, min=1.0, max=10000.0, step=1.0, advanced=True,
                       tooltip="Brightness of 1.0 in nits. Only used for the PSNR against true_hdr."),
        io.String.Input("hdr_info", optional=True, force_input=True,
                        tooltip="Optional: hdr_info of H3 Open Regen, or your own words on where the highlights come from "
                                "(captured or generated). It is printed in the report as a statement and never changes the "
                                "verdict, because no measurement can find it out."),
    ]


def _face_inputs():
    return [io.BoundingBox.Input(
        "face_boxes", optional=True, force_input=True,
        tooltip="Optional: boxes of every face, one list per frame (box 1 is face 1). Each face is then measured on its own. "
                "Without it one face is measured."), *_signal_inputs()]


def _ab_inputs():
    return [io.Image.Input("images_a", optional=True, tooltip="Clip A, the baseline. Or connect metrics_json_a."),
            io.Image.Input("images_b", optional=True, tooltip="Clip B, the candidate. Or connect metrics_json_b.")]


_METRICS_TIP = ("The report_json of H3 QC in the mode 'picture: look' for clip {}, instead of the clip itself.")

MODES: tuple[Mode, ...] = (
    Mode("picture: look", _look, "color_qc:MiniMaxH3_ColorQC", rename={"reference": "reference_images"},
         tips={"images": "The clip to measure. Every frame is measured.",
               "reference_images": "Optional reference picture or clip for the colour distance."},
         extra=_signal_inputs, gives=("chart", "images")),
    Mode("picture: A against B", _ab, "quality_ab:MiniMaxH3_QualityAB", also=("color_qc:MiniMaxH3_ColorQC",),
         optional=("metrics_json_a", "metrics_json_b"), lead=("images_a", "images_b", "metrics_json_a", "metrics_json_b"),
         tips={"metrics_json_a": _METRICS_TIP.format("A"), "metrics_json_b": _METRICS_TIP.format("B")},
         extra=lambda: [*_ab_inputs(), *_signal_inputs()], on_fail=REPORT, gives=("passed", "images")),
    Mode("picture: frame difference", _diff, "sequence_diff:MiniMaxH3_SequenceDiff", extra=_signal_inputs,
         tips={"method": "pixel: mean |A - B|, brightness and colour. ssim: 1 - block SSIM. ms-ssim: 1 - multi-scale SSIM. "
                         "Both SSIM methods compare the structure of the brightness; the colour is then compared on its own, "
                         "against the same threshold. None of them is a learned perceptual metric.",
               "threshold": "A frame whose difference is above this is 'changed'. With ssim and ms-ssim a colour difference "
                            "above it fails too."},
         on_fail=REPORT, gives=("passed", "picture", "chart", "images")),
    Mode("picture: background drift", _drift, "drift_qc:MiniMaxH3_DriftQC", drop=("gnm_lipsync_qc", "gnm_models_dir"),
         tips={"threshold_px": "Limit in pixels for the background: for its average movement in the worst frame, and (plus "
                               "0.25 px, the error of the measurement) for the 2 % of it that moved most. Keep it at 0.25 or "
                               "more. A background that holds another picture on more than 5 % of its area fails too."},
         fixed={"gnm_lipsync_qc": False}, extra=_signal_inputs, on_fail=REPORT,
         gives=("passed", "picture", "images")),
    Mode("picture: lip sync", _lips, "drift_qc:MiniMaxH3_DriftQC", show=("original", "edited", "gnm_models_dir"),
         tips={"gnm_models_dir": "Folder of Google GNM v4.0 (gnm_head.npz and tflite/gmr_head). Empty = models/gnm/v4_0. The "
                                 "jaw, pressed and rounded values use one more file, which the package may fetch from the "
                                 "internet; without it they say 'not measured'."},
         extra=_face_inputs, gives=("picture", "images")),
    Mode("hdr: range and detail", _hdr, extra=_hdr_inputs, on_fail=BLOCK, gives=("passed", "images")),
    Mode("hdr: against the true HDR", _hdr_eval, "hdr_a29_nodes:MiniMaxH3_HDREvalReport",
         rename={"decoded": "images", "ground_truth": "true_hdr"}, gives=("images",)),
    Mode("hdr: colour round trip", _roundtrip, "color_roundtrip_qc:MiniMaxH3_ColorRoundTripQC", rename={"image": "images"},
         drop=("on_fail",), fixed={"on_fail": REPORT}, on_fail=REPORT, gives=("passed", "picture", "images")),
    Mode("sound: quality", _sound, "audio_quality_gate:MiniMaxH3_AudioQualityGate",
         rename={"reference": "reference_audio", "generated": "audio"}, drop=("on_fail",), fixed={"on_fail": REPORT},
         on_fail=REPORT, gives=("passed", "audio")),
    Mode("sound: join of two clips", _sound_join, "motion_context:MiniMaxH3_MotionContextSeamProbe",
         rename={"clip_b_untrimmed": "audio"}, gives=("audio",)),
    Mode("before: positions", _positions, "geometry_report:MiniMaxH3_GeometryReport", on_fail=REPORT, gives=("passed",)),
    Mode("before: sigmas", _sigmas, "sigma_inspector:MiniMaxH3_SigmaInspector"),
    Mode("before: model patches", _patches, "protected_layer_guard:MiniMaxH3_ProtectedLayerGuard",
         also=("accelerator_conflict:MiniMaxH3_AcceleratorConflict",),
         tips={"model": "The H3 model after every cache, accelerator and patch node. Both guards run on it: protected layers, "
                        "and accelerators that do not work together."},
         on_fail=STOP, gives=("passed", "model")),
    Mode("before: prompt and notes", _prompt, "edit_validator:MiniMaxH3_EditValidator", drop=("on_fail",),
         fixed={"on_fail": REPORT}, on_fail=REPORT,
         tips={"drift_report": "Optional: the report_json of H3 QC in the mode 'picture: background drift'. Its largest drift "
                               "must stay within its own limit."}, gives=("passed", "text")),
    Mode("before: props", _props, "anchor_studio:MiniMaxH3_PropConsistencyChecker",
         rename={"model": "sam_model", "clip": "sam_clip"}, drop=("policy",), fixed={"policy": "warn"}, on_fail=BLOCK,
         gives=("passed", "picture", "images", "text")),
    Mode("before: audio mask", _audio_mask, "audio_mask:MiniMaxH3_AudioMaskDebug", rename={"vae": "audio_vae"},
         drop=("timing",), extra=_timing_inputs),
    Mode("files: image sequence", _files, "sequence_auditor:MiniMaxH3_SequenceAuditor", on_fail=REPORT,
         tips={"path": "A pattern (shot.####.exr, %04d, @@@@, $F4), a folder, or one frame of the sequence. Every picture is "
                       "read completely, so a cut file is found; a long sequence takes a while."},
         gives=("passed", "chart")),
    Mode("job: task spec", _task, "h3_job_nodes:MiniMaxH3_CompatibilityValidator", drop=("strict",), fixed={"strict": False},
         on_fail=STOP, gives=("passed", "text")),
    Mode("job: finished segment", _segment, "h3_job_nodes:MiniMaxH3_QCGate",
         tips={"diff_report": "Optional: the report_json of H3 QC in the mode 'picture: frame difference'. Its largest "
                              "difference is judged against diff_max (only when diff_max > 0)."},
         extra=lambda: _signal_inputs(DISPLAY), gives=("passed", "images")),
    Mode("benchmark: three clips", _bench, "spectrum:MiniMaxH3_ObjectiveQualityCompare"),
    Mode("benchmark: one run at a time", _bench, "spectrum:MiniMaxH3_ObjectiveSequentialCapture"),
    Mode("benchmark: clear stored runs", _bench, "spectrum:MiniMaxH3_ObjectiveCaptureReset"),
)
BY_KEY = {m.key: m for m in MODES}


def _mode_inputs(m: Mode) -> list:
    for spec in m.also:
        _cls(spec)
    inputs = []
    for inp in (_cls(m.old).define_schema().inputs if m.old else ()):
        if inp.id in m.drop or (m.show is not None and inp.id not in m.show):
            continue
        new = m.rename.get(inp.id, inp.id)
        inputs.append(_shown(inp, new, m.tips.get(new), True if new in m.optional else None))
    inputs += m.extra()
    inputs.sort(key=lambda i: m.lead.index(i.id) if i.id in m.lead else len(m.lead))
    if m.on_fail:
        inputs.append(_on_fail_input(m.on_fail, m.blocks))
    return inputs


def _build() -> dict[str, list]:
    """Every mode's inputs, once. A module that does not load costs its own mode, not the node."""
    shown = {}
    for m in MODES:
        try:
            shown[m.key] = _mode_inputs(m)
        except Exception as exc:  # noqa: BLE001 - said in the tooltip and when the mode runs
            _ERRORS[m.key] = f"{type(exc).__name__}: {exc}"
            shown[m.key] = []
    return shown


_INPUTS = _build()
_OLD_IDS = {m.key: [i.id for i in _cls(m.old).define_schema().inputs] for m in MODES if m.old and m.key not in _ERRORS}


def _mode_tip() -> str:
    tip = ("What to check. Only the inputs of that check are shown, and an output that has no meaning in it says so when "
           "something is wired to it.")
    for key, why in _ERRORS.items():
        tip += f" '{key}' did not load: {why}. Do not re-save this workflow in that mode until it is fixed."
    return tip


class MiniMaxH3_QC(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_QC", display_name="H3 QC", category="MiniMax H3/QC",
            is_output_node=True,                    # a check runs with nothing wired to it, like the older ones
            not_idempotent=True,                    # the benchmark capture needs it: adds the node id to the cache key
            description="Every check of the Suite in one node. Pick what to check: the picture (look, A against B, frame "
                        "difference, background drift, lip sync), HDR, sound, the setup before a render (positions, sigmas, "
                        "model patches, prompt, props, audio mask), files on disk, a job, or the Spectrum benchmark. It "
                        "measures and reports; what you wire through comes out unchanged. It always "
                        "runs, together with everything before it, even when nothing is wired to its outputs: bypass the "
                        "node to switch the check off.",
            search_aliases=["qc", "check", "report", "compare", "audit", "validator", "inspector", "diff", "drift",
                            "hdr check", "lip sync", "quality", "gate"],
            inputs=[io.DynamicCombo.Input(MODE, tooltip=_mode_tip(),
                                          options=[io.DynamicCombo.Option(k, i) for k, i in _INPUTS.items()])],
            outputs=[
                io.Boolean.Output("passed", tooltip="The verdict. Empty in a mode that only measures: there is no made-up "
                                                    "'true'."),
                io.String.Output("report", tooltip="The result in plain text. Always filled."),
                io.String.Output("report_json", tooltip="The result as JSON for other nodes. Always filled."),
                io.Image.Output("picture", tooltip="Where the problem is: difference heatmap (brightness limited), drift in "
                                                   "pixels, colour error, lip overlay (8-bit) or props. Evidence only, never "
                                                   "deliver it."),
                io.Image.Output("chart", tooltip="A drawn summary: levels strip, flicker over time or contact sheet. Evidence "
                                                 "only, never deliver it."),
                io.Image.Output("images", tooltip="The checked images, unchanged."),
                io.Audio.Output("audio", tooltip="The checked sound, unchanged."),
                io.String.Output("text", tooltip="The checked prompt or task spec, unchanged."),
                io.Model.Output("model", tooltip="The checked model, unchanged."),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        """The old node's own "did something change outside the graph" check. ComfyUI gives None for a wired input here;
        the old check must see that None. An error would become NaN, which re-runs every node behind this one."""
        v = dict(kwargs.get(MODE) or {})
        key = v.pop(MODE, None)
        m = BY_KEY.get(key)
        if m is None or key in _ERRORS or not m.old or "fingerprint_inputs" not in vars(_cls(m.old)):
            return key
        try:
            if key == "files: image sequence":
                _check_path(v.get("path") or "")
            given = _old_args(m, v)
            return [key, _cls(m.old).fingerprint_inputs(**{i: given.get(i) for i in _OLD_IDS[key]})]
        except Exception:  # noqa: BLE001
            return [key, repr(sorted((k, x) for k, x in v.items() if isinstance(x, (str, int, float, bool))))]

    @classmethod
    def execute(cls, **kwargs) -> io.NodeOutput:
        v = {k: x for k, x in (kwargs.get(MODE) or {}).items() if x is not None}    # empty stays absent, as on the old node
        key = v.pop(MODE, None)
        m = BY_KEY.get(key)
        if m is None:
            raise ValueError(f"{WHO}: there is no mode {key!r}. Pick one of: {', '.join(BY_KEY)}.")
        if key in _ERRORS:
            raise RuntimeError(f"{WHO}: the check '{key}' did not load: {_ERRORS[key]}")
        for k, x in v.items():
            if isinstance(x, torch.Tensor) and x.ndim and not x.shape[0]:
                raise ValueError(f"{WHO} ({key}): {k} has no frames.")
        on_fail = v.pop("on_fail", None) or m.on_fail
        try:
            made = m.run(m, v, on_fail)
        except ValueError as exc:
            raise cls._named(m, exc) from exc
        passed = made.get("passed")
        verdict = "measured only" if passed is None else "pass" if passed else "fail"
        report = made["report"] = "\n".join([made["report"], *(f"Note: {x}" for x in made.get("warnings", ()) if x not in made["report"])])
        if "report_json" not in made:
            # the header wins: an old JSON with a key of the same name must not change the verdict
            made["report_json"] = json.dumps(_clean({**made["json"], "c2c_contract": "h3.qc", "c2c_contract_version": "1.0",
                                                     "mode": key, "verdict": verdict, "passed": passed, "report": report}))
        ui = {**made.get("ui", {}), "text": [report],
              "mmx_qc": [{"mode": key, "verdict": verdict, "headline": made.get("headline", ""),
                          "warnings": list(made.get("warnings", ()))}]}
        if passed is False and on_fail == STOP:
            raise ValueError(f"{WHO} ({key}) stopped the run: {report}")
        if passed is False and on_fail == BLOCK:
            for out in PASS_THROUGH:
                if out in made:
                    made[out] = _blocker(f"{WHO} ({key}) failed, so this branch was skipped: {report}")
        return io.NodeOutput(*cls._fill(key, made), ui=ui)

    @staticmethod
    def _named(m: Mode, exc: ValueError) -> ValueError:
        """An older node's error speaks of its own input names: say what they are called here."""
        text = str(exc)
        if text.startswith(f"{WHO} Gate: "):
            return ValueError(f"{WHO} ({m.key}): {text[len(WHO) + 7:]}")
        here = [f"{old} = {new}" for old, new in m.rename.items() if re.search(rf"\b{old}\b", text, re.I)]
        return exc if text.startswith(WHO) or not here else ValueError(
            f"{WHO} ({m.key}): {text} (Names on this node: {', '.join(here)}.)")

    @classmethod
    def _fill(cls, key: str, made: dict) -> list:
        """Every output in order; one without a meaning in this mode stops only what is wired to it, and says why."""
        result = []
        for out in OUTPUTS:
            if made.get(out) is not None:
                result.append(made[out])
                continue
            having = [k for k, m in BY_KEY.items() if out in m.gives and k != key]
            why = "this mode only measures, so there is no verdict" if out == "passed" else "this run has nothing for it"
            result.append(_blocker(f"{WHO}: '{out}' is empty in the mode '{key}' ({why}). Disconnect it, or use a mode that "
                                   f"fills it: {', '.join(having)}."))
        return result


__all__ = ["BY_KEY", "MODES", "MiniMaxH3_QC"]
