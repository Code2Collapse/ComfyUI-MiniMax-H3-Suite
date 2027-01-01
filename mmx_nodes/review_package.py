"""H3 Review Package (owner A21 Revision 3 Part 9.8; ledger L9.74 slice 9).

Builds a review folder for a shot version, inside ComfyUI's output folder:

* ``review.html`` - self-contained (images are files next to it; no network): an A/B wipe per selected frame, the
  difference heatmaps, QC markers and annotations. Every text from the inputs is HTML-escaped.
* a contact sheet (also the node's IMAGE output): original | generated (| difference) per selected frame, with the
  frame number / timecode burned in when asked;
* an A | B side-by-side movie of the whole compared range (streamed, one chunk in memory);
* a JSON manifest (``h3.review_package`` v1) listing every file with its sha256;
* on request bad_frames.txt and bad_frames.nk: the frames that failed QC, then the highest difference scores.

A linear plate is converted once, where the frames are read, so every picture, label, heatmap and the movie show it
through the same view (L9.700).

Original node, GPL-3.0. Design: docs/evidence/A21/phase1/DESIGN_slices7_10.md in the workspace.
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import os
import re
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from comfy_api.latest import io


_c2c_mm = None  # L9.525: comfy.model_management after the first check; False = no ComfyUI (import tried only once)


def _c2c_interrupt_check():
    """L9.525: raise ComfyUI's InterruptProcessingException when Stop was pressed; no-op outside ComfyUI."""
    global _c2c_mm
    if _c2c_mm is None:
        try:
            import comfy.model_management as _m
        except Exception:  # noqa: BLE001 - stand-alone / tests without ComfyUI
            _m = False
        _c2c_mm = _m
    if _c2c_mm is not False:
        _c2c_mm.throw_exception_if_processing_interrupted()


_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.output_wired import output_is_wired  # noqa: E402

from mmx_utils import ocio_bridge  # noqa: E402
from mmx_utils.color_space import linear_to_srgb  # noqa: E402
from mmx_vendor.c2c_core.video import source_meta as SM  # noqa: E402
from mmx_vendor.c2c_core.video.media import source_numbers  # noqa: E402
from mmx_vendor.c2c_core.video.sequence import grid_step  # noqa: E402
from mmx_vendor.c2c_core.video.writer import StreamWriter  # noqa: E402

from .media_window import C2C_VIDEO  # noqa: E402
from .segment_io import job_folder  # noqa: E402
from .sequence_diff import _heat, _Source, compare_chunk  # noqa: E402

WHO = "H3 Review Package"
LOG = logging.getLogger(__name__)
CONTRACT = "h3.review_package"
THUMB_W = 256
AB_SIDE_MAX = 960
VIEW_AS_IS, VIEW_SRGB, VIEW_ACES = "as is", "sRGB curve", "ACES 2.0 SDR (Rec.709)"
VIEWS = [VIEW_AS_IS, VIEW_SRGB, VIEW_ACES]
VIEW_SPACES = {"linear Rec.709": "Linear Rec.709 (sRGB)", "ACEScg": "ACEScg", "ACES2065-1": "ACES2065-1"}   # -> OCIO
ACES_DISPLAY, ACES_VIEW = "sRGB - Display", "ACES 2.0 - SDR 100 nits (Rec.709)"
TC_NUMBER, TC_CLIP, TC_START = "frame number", "from the clip", "start timecode"
CUT_ABOVE = 1.0 + 0.5 / 255.0     # below half an 8-bit step over white nothing visible is lost
WORST_COUNT = 10


def _sha256(path: Path) -> str:
    d = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            d.update(block)
    return d.hexdigest()


def _png(path: Path, rgb: torch.Tensor) -> None:
    from PIL import Image

    arr = (rgb.clamp(0, 1).numpy() * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(arr).save(path)


def _label(rgb: torch.Tensor, text: str) -> torch.Tensor:
    """Burn ``text`` into the top-left corner (white on a dark box)."""
    from PIL import Image, ImageDraw

    arr = (rgb.clamp(0, 1).numpy() * 255.0 + 0.5).astype(np.uint8)
    im = Image.fromarray(arr)
    d = ImageDraw.Draw(im)
    box = d.textbbox((4, 2), text)
    d.rectangle((box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 2), fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 255))
    return torch.from_numpy(np.asarray(im).astype(np.float32) / 255.0)


def _fit(x: torch.Tensor, w: int, h: int) -> torch.Tensor:
    """[N, H, W, 3] -> [N, h, w, 3]"""
    if tuple(x.shape[1:3]) == (h, w):
        return x
    return F.interpolate(x.movedim(-1, 1), size=(h, w), mode="area" if w < x.shape[2] else "bilinear",
                         **({} if w < x.shape[2] else {"align_corners": False})).movedim(1, -1)


def _tc(frame: int, fps: Fraction) -> str:
    f = int(frame)
    r = max(1, round(float(fps)))
    s, ff = divmod(f, r)
    m, ss = divmod(s, 60)
    hh, mm = divmod(m, 60)
    return f"{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}"


class _View:
    """Converts the frames for the eye and remembers the highest value of each side, to say what was cut."""

    def __init__(self, view: str, space: str):
        if view not in VIEWS:
            raise ValueError(f"{WHO}: unknown view {view!r}. Choose one of: {', '.join(VIEWS)}.")
        if view != VIEW_AS_IS and space not in VIEW_SPACES:
            raise ValueError(f"{WHO}: unknown view_space {space!r}. Choose one of: {', '.join(VIEW_SPACES)}.")
        self.view, self.space = view, space
        self.peak = {"original": 0.0, "generated": 0.0}
        self.broken = {"original": set(), "generated": set()}      # positions with NaN or Inf pixels
        if view == VIEW_ACES or (view == VIEW_SRGB and space != "linear Rec.709"):
            # one pixel now: a missing OpenColorIO must stop the node before it writes a folder
            try:
                self._frame(torch.full((1, 1, 3), 0.18))
            except Exception as exc:  # noqa: BLE001 - every cause ends in the same refusal, with the cause named
                raise ValueError(
                    f"{WHO}: view '{view}' from {space} needs OpenColorIO with the ACES 2.0 config, and that does not "
                    f"work here ({exc}). Install opencolorio 2.5 or newer, or choose view 'as is', or 'sRGB curve' "
                    "with view_space 'linear Rec.709'. No other look was used instead.") from exc

    def _frame(self, f: torch.Tensor) -> torch.Tensor:
        f = torch.nan_to_num(f, nan=0.0, posinf=65504.0, neginf=-65504.0)   # an Inf light would come out black
        if self.view == VIEW_ACES:
            return torch.from_numpy(ocio_bridge.apply_display_transform(f.numpy(), VIEW_SPACES[self.space],
                                                                        ACES_DISPLAY, ACES_VIEW)).clamp(0, 1)
        if self.space != "linear Rec.709":
            f = torch.from_numpy(ocio_bridge.apply_colorspace_transform(f.numpy(), VIEW_SPACES[self.space],
                                                                        VIEW_SPACES["linear Rec.709"]))
        return linear_to_srgb(f.clamp(0, 1))

    def read(self, source: _Source, side: str, positions: list[int]) -> torch.Tensor:
        """The raw frames; ``show`` converts them (after a resize, which belongs in linear light)."""
        x = source.read(positions)
        self.broken[side].update(p for p, f in zip(positions, x) if not bool(torch.isfinite(f).all()))
        self.peak[side] = max(self.peak[side], float(torch.nan_to_num(x, nan=0.0, posinf=0.0).max()))
        return x

    def show(self, x: torch.Tensor) -> torch.Tensor:
        if self.view == VIEW_AS_IS:
            return x
        out = []
        for f in x:
            _c2c_interrupt_check()
            out.append(self._frame(f))
        return torch.stack(out)

    def warnings(self) -> list[str]:
        out = []
        over = {k: v for k, v in self.peak.items() if v > CUT_ABOVE}
        for side, v in over.items():
            if self.view == VIEW_AS_IS:
                out.append(f"{side}: the frames hold values above 1 (highest {v:.4g}). View is 'as is', so they are cut "
                           "to white in every picture. If this is a linear plate, choose a view.")
            elif self.view == VIEW_SRGB:
                out.append(f"{side}: the frames hold values above 1 (highest {v:.4g}). 'sRGB curve' cuts them to white; "
                           f"'{VIEW_ACES}' rolls them off.")
        if self.view != VIEW_AS_IS and len(over) == 1:
            side = next(iter(over))
            other = "generated" if side == "original" else "original"
            out.append(f"Only {side} goes above 1; {other} stops at {self.peak[other]:.4g}. The same view was used for "
                       f"both. If {other} is an ordinary display picture, it is shown wrong here: convert it to "
                       f"{self.space} first.")
        for side, where in self.broken.items():
            if where:
                more = ", ..." if len(where) > 20 else ""
                out.append(f"{side}: {len(where)} of the frames read hold NaN or Inf pixels (position "
                           f"{', '.join(map(str, sorted(where)[:20]))}{more}). NaN is shown black.")
        return out


def _start_tc(text: str, base: int) -> int:
    """A typed HH:MM:SS:FF as a frame count. Drop-frame text is refused: counted as non-drop it would drift."""
    s = str(text or "").strip()
    if ";" in s or "." in s:
        raise ValueError(f"{WHO}: start_timecode {s!r} is drop-frame (; or .). Only non-drop HH:MM:SS:FF is counted "
                         "here. Use ':' everywhere, or take the timecode from the clip.")
    m = re.fullmatch(r"(\d{2}):(\d{2}):(\d{2}):(\d{2})", s)
    if not m:
        raise ValueError(f"{WHO}: start_timecode {s!r} is not HH:MM:SS:FF, for example 01:00:10:00.")
    hh, mm, ss, ff = map(int, m.groups())
    if hh > 23 or mm > 59 or ss > 59 or ff >= base:
        raise ValueError(f"{WHO}: start_timecode {s!r} does not exist at {base} frames per second "
                         f"(hours 00-23, minutes and seconds 00-59, frames 00-{base - 1:02d}).")
    return ((hh * 60 + mm) * 60 + ss) * base + ff


def _frame_step(media, numbers: list[int]) -> int:
    """Source frames per position. One frame alone has no neighbour to measure, so its clip's own steps count."""
    if len(numbers) > 1:
        return grid_step(numbers)
    step = grid_step(source_numbers(media))
    for t in media.transforms:
        if t.op == "step":
            step *= t.args[0]
    return step


def _clock(mode: str, start: str, media, numbers: list[int], rate: Fraction):
    """(position -> timecode text, warning or ""). A clip that skips frames still counts real source time."""
    def by_number(p):
        return _tc(numbers[p] if numbers[p] >= 0 else p, rate)

    if mode == TC_NUMBER:
        return by_number, ""
    if mode not in (TC_CLIP, TC_START):
        raise ValueError(f"{WHO}: unknown timecode_source {mode!r}. Choose one of: {TC_NUMBER}, {TC_CLIP}, {TC_START}.")
    rec = SM.record(media, media) if media is not None else {}
    exact = bool(rec.get("exact"))
    source_fps = float(rate * _frame_step(media, numbers)) if exact else float(rate)
    if mode == TC_START:
        steady = exact and rec["step"] > 0
        first = _start_tc(start, SM.tc_base(source_fps if steady else float(rate)))
        if steady:
            return lambda p: SM.frames_to_tc(first + numbers[p] - numbers[0], source_fps), ""
        return lambda p: SM.frames_to_tc(first + p, float(rate)), ""
    if media is None:
        why = "original is an IMAGE batch, which carries no timecode"
    elif not exact:
        why = "the original clip was retimed, skips frames unevenly or has black frames, so its timecode does not fit"
    elif not rec.get("source_timecode"):
        why = "the original clip has no timecode"
    else:
        tc, n0 = rec["source_timecode"], source_numbers(media)[0]
        return lambda p: SM.tc_add(tc, numbers[p] - n0, source_fps), ""
    return by_number, f"Timecode from the clip: {why}. The timecode shown is counted from the frame number instead."


def _bad_frames(title: str, qcs: dict, n: int, numbers: list[int], tc, difference: str, scores,
                broken: dict) -> tuple[str, str, dict]:
    """(text file, Nuke script, manifest entry). Failed QC and high scores stay apart: the score has no limit.
    Frames with NaN or Inf pixels (``broken``) have no usable score, so they get their own list."""
    failed = [p for p in qcs["failed_frames"] if 0 <= p < n]
    outside = [p for p in qcs["failed_frames"] if not 0 <= p < n]
    nans = sorted(set().union(*broken.values()))
    worst = sorted(((s, p) for p, s in scores.items() if s > 1e-6 and p not in nans), key=lambda t: (-t[0], t[1]))[:WORST_COUNT]

    def number(p):
        return numbers[p] if numbers[p] >= 0 else p

    def row(p, last):
        return f"{p:>8}  {number(p):>8}  {tc(p):<11}  {last}"

    head = f"{'position':>8}  {'frame':>8}  {'timecode':<11}  "
    lines = [f"H3 Review Package: bad frames of {' '.join(str(title).split())}", f"{n} frames compared", "",
             f"PART 1: FAILED QC ({len(failed)} frames)"]
    if failed:
        lines.append(head + "failed checks")
        lines += [row(p, ", ".join(" ".join(c["name"].split()) for c in qcs["checks"] if not c["ok"] and p in c["frames"]))
                  for p in failed]
    elif qcs["verdict"] == "none":
        lines.append("No QC result was connected, so no frame was judged.")
    elif qcs["verdict"] == "fail":
        lines.append("QC failed, but it named no frame of this range.")
    else:
        lines.append("QC passed.")
    if outside:
        lines.append(f"QC also named positions outside this range (0-{n - 1}): {', '.join(map(str, outside))}")
    if nans:
        lines += ["", f"NaN OR INF PIXELS ({len(nans)} frames). Not scored.", head + "version"]
        lines += [row(p, ", ".join(side for side, where in broken.items() if p in where)) for p in nans]
    lines += ["", f"PART 2: HIGHEST DIFFERENCE SCORE ({len(worst)} frames). Highest score, not a fail."]
    if worst:
        lines.append(head + f"{difference} score (all {n} frames measured)")
        lines += [row(p, f"{s:.4f}") for s, p in worst]
    else:
        lines.append("difference is 'none', so nothing was measured." if difference == "none" else
                     "No other frame differs." if nans else "No frame differs.")

    def curve(values):
        """A Nuke key only where the value changes, held until the next one."""
        known = {}
        for f, v in values:                     # a held frame has its number twice: the higher value counts
            known[f] = max(v, known.get(f, v))
        keys = {min(map(number, range(n))): 0}
        keys.update({f + 1: 0 for f in known})
        keys.update(known)
        return "{{curve K " + " ".join(f"x{f} {v:g}" for f, v in sorted(keys.items())) + "}}"

    fail_keys, score_keys = [(number(p), 1) for p in failed], [(number(p), round(s, 4)) for s, p in worst]
    nk = "\n".join([
        "NoOp {", " name H3_BadFrames",
        f' label "failed QC: {len(failed)}\\nhighest score, not a fail: {len(worst)}"',
        ' addUserKnob {20 bad_frames l "Bad frames"}',
        ' addUserKnob {7 failed_qc l "failed QC" R 0 1}', f" failed_qc {curve(fail_keys)}",
        ' addUserKnob {7 nan_or_inf l "NaN or Inf pixels" R 0 1}',
        f" nan_or_inf {curve([(number(p), 1) for p in nans])}",
        ' addUserKnob {7 highest_score l "highest score, not a fail" R 0 1}', f" highest_score {curve(score_keys)}",
        "}", ""])
    return "\n".join(lines) + "\n", nk, {"failed_qc": failed, "failed_outside_range": outside, "nan_or_inf": nans,
                                         "highest_score_not_a_fail": [{"frame": p, "score": round(s, 6)} for s, p in worst]}


def _json_or_none(raw: str):
    s = str(raw or "").strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except ValueError as exc:
        raise ValueError(f"{WHO}: an input is not valid JSON ({exc})") from exc


def qc_summary(qc) -> dict:
    """{verdict: pass | fail | none, checks: [{name, ok, frames}], failed_frames: [...]} from several QC shapes."""
    if qc is None:
        return {"verdict": "none", "checks": [], "failed_frames": []}
    checks = []
    raw = qc.get("checks") if isinstance(qc, dict) else qc if isinstance(qc, list) else None
    for c in raw or []:
        if isinstance(c, dict):
            ok = bool(c.get("ok", c.get("passed", str(c.get("verdict", "")).lower() == "pass")))
            checks.append({"name": str(c.get("name", "check")), "ok": ok,
                           "frames": [int(f) for f in c.get("frames", []) if isinstance(f, (int, float))]})
    if isinstance(qc, dict) and any(k in qc for k in ("passed", "verdict", "status", "ok")):
        v = qc.get("passed", qc.get("ok"))
        if v is None:
            v = str(qc.get("verdict", qc.get("status", ""))).lower() in ("pass", "passed", "ok")
        # a failing check wins over a top-level "passed": the page said PASS above its own failed frames (L9.447)
        verdict = "pass" if v and all(c["ok"] for c in checks) else "fail"
    else:
        verdict = "pass" if checks and all(c["ok"] for c in checks) else ("fail" if checks else "none")
    failed = sorted({f for c in checks if not c["ok"] for f in c["frames"]})
    return {"verdict": verdict, "checks": checks, "failed_frames": failed}


def _positions(spec: str, every: int, n: int) -> list[int]:
    s = str(spec or "").strip()
    if s:
        out = []
        for part in s.replace(";", ",").split(","):
            part = part.strip()
            if part:
                try:
                    v = int(part)
                except ValueError as exc:
                    raise ValueError(f"{WHO}: frames {spec!r} - write positions like 0, 12, 40") from exc
                if 0 <= v < n and v not in out:
                    out.append(v)
        if not out:
            raise ValueError(f"{WHO}: none of the frames {spec!r} is inside 0..{n - 1}")
        return out
    return list(range(0, n, max(1, int(every))))


_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport"
content="width=device-width,initial-scale=1"><title>{title}</title><style>
:root {{ color-scheme: dark; --bg:#141518; --fg:#e8e6e1; --dim:#9a978f; --bad:#e0564f; --ok:#5fb37a; }}
body {{ margin:0; padding:24px 16px; background:var(--bg); color:var(--fg);
  font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif; }}
main {{ max-width:1100px; margin:0 auto; display:flex; flex-direction:column; gap:24px; }}
h1 {{ font-size:20px; margin:0; }} h2 {{ font-size:15px; margin:0 0 8px; }}
.meta {{ color:var(--dim); font-variant-numeric:tabular-nums; }}
.pass {{ color:var(--ok); }} .fail {{ color:var(--bad); }}
.frame {{ display:flex; flex-direction:column; gap:6px; }}
.frame.bad h2 {{ color:var(--bad); }}
.wipe {{ position:relative; width:100%; max-width:960px; }}
.wipe img {{ display:block; width:100%; height:auto; }}
.wipe .top {{ position:absolute; inset:0; overflow:hidden; clip-path:inset(0 50% 0 0); }}
.wipe input {{ width:100%; max-width:960px; }}
.diff img {{ width:100%; max-width:960px; display:block; }}
ul {{ margin:0; padding-left:18px; }}
</style></head><body><main>
<header><h1>{title}</h1><p class="meta">{meta}</p></header>
{qc}
{notes}
{frames}
</main><script>
document.querySelectorAll('.wipe').forEach(function (w) {{
  var top = w.querySelector('.top'); var r = w.parentNode.querySelector('input');
  r.addEventListener('input', function () {{ top.style.clipPath = 'inset(0 ' + (100 - r.value) + '% 0 0)'; }});
}});
</script></body></html>
"""


def _note_frame(note) -> int | None:
    """The frame position of one annotation, or None when it has none that reads as a number."""
    try:
        return int(note.get("frame"))
    except (TypeError, ValueError):
        return None


class MiniMaxH3_ReviewPackage(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_ReviewPackage",
            display_name="H3 Review Package",
            category="MiniMax H3/Media",
            description=(
                "Writes a review folder: review.html (A/B wipe per frame, difference heatmaps, QC markers, notes), a "
                "contact sheet, an A | B movie and a JSON manifest with checksums. Self-contained, no network."
            ),
            inputs=[
                C2C_VIDEO.Input("original", optional=True,
                                tooltip="Version A (a C2C video, read lazily). Its frame numbers label the cells and "
                                        "its rate wins over fps. Connect this or original_images."),
                C2C_VIDEO.Input("generated", optional=True,
                                tooltip="Version B (a C2C video, read lazily), resized to A's size where they differ. "
                                        "Connect this or generated_images."),
                io.Image.Input("original_images", optional=True,
                               tooltip="Version A as an IMAGE batch, used when 'original' is not connected."),
                io.Image.Input("generated_images", optional=True,
                               tooltip="Version B as an IMAGE batch, used when 'generated' is not connected. The "
                                       "shorter of A and B sets how many frames are compared."),
                io.String.Input("version_manifest", default="", optional=True, tooltip="JSON: which versions these are.", extra_dict={'c2c_section': 'Data'}),
                io.String.Input("qc", default="", optional=True,
                                tooltip='JSON: {"passed": true} / {"verdict": "fail", "checks": [{"name", "ok", "frames"}]}', extra_dict={'c2c_section': 'Data'}),
                io.String.Input("annotations", default="", optional=True,
                                tooltip='JSON list: [{"frame": 12, "text": "fix the cuff"}] (frame = position).', extra_dict={'c2c_section': 'Data'}),
                io.String.Input("job_dir", default="h3_jobs/review",
                                tooltip="A folder inside ComfyUI's output folder; every run writes a new "
                                        "review_<date>_<time> folder in it (PNGs, contact_sheet.png, ab.mp4, "
                                        "review.html, manifest.json)."),
                io.String.Input("title", default="H3 review",
                                tooltip="Heading and page title of review.html (HTML-escaped); also stored in the "
                                        "manifest."),
                io.Int.Input("contact_every", default=12, min=1, max=10000, tooltip="A contact cell every N frames."),
                io.String.Input("frames", default="", tooltip="Positions to show instead, e.g. 0, 12, 40."),
                io.Combo.Input("difference", options=["ssim", "pixel", "none"], default="ssim",
                               tooltip="Heatmap per shown frame (a third contact-sheet column and a page image): "
                                       "ssim = 1 - block SSIM on luma, pixel = mean |A - B|. none = no heatmaps."),
                io.Boolean.Input("timecode", default=True, tooltip="Burn the frame position and timecode into the cells.", extra_dict={'c2c_section': 'Output'}),
                io.Boolean.Input("include_qc", default=True,
                                 tooltip="Show the 'qc' verdict and checks on the page and the 'QC failed here' "
                                         "label on failing frames. The manifest keeps the QC summary either way.", extra_dict={'c2c_section': 'Output'}),
                io.Boolean.Input("include_annotations", default=True,
                                 tooltip="Show the 'annotations' notes on the page (a Notes list and under their "
                                         "frames).", extra_dict={'c2c_section': 'Output'}),
                io.Boolean.Input("ab_movie", default=True, tooltip="Write the A | B side-by-side movie (h264).", extra_dict={'c2c_section': 'Output'}),
                io.Float.Input("fps", default=24.0, min=1.0, max=240.0, tooltip="For IMAGE inputs and timecodes.", extra_dict={'c2c_hide_if_linked': ['original']}),
                # L9.700. Optional keeps them after every older widget and lets older API prompts run without them.
                io.Combo.Input("view", options=VIEWS, default=VIEW_AS_IS, optional=True,
                               tooltip="How both versions are shown, in every picture, heatmap and the movie. as is: no "
                                       "change, right for ordinary pictures. For a linear plate choose 'sRGB curve' "
                                       "(cuts above 1 to white) or 'ACES 2.0 SDR (Rec.709)' (rolls highlights off; "
                                       "needs OpenColorIO). Original and generated must both be in view_space. Only "
                                       "the review is converted, never your clip.", extra_dict={'c2c_section': 'View'}),
                io.Combo.Input("view_space", options=list(VIEW_SPACES), default="linear Rec.709", optional=True,
                               tooltip="The linear space both versions are in. It is not guessed.",
                               extra_dict={'c2c_section': 'View', 'c2c_show_if': {'view': [VIEW_SRGB, VIEW_ACES]}}),
                io.Combo.Input("timecode_source", options=[TC_NUMBER, TC_CLIP, TC_START], default=TC_NUMBER,
                               optional=True,
                               tooltip="frame number: counted from the frame number. from the clip: the timecode stored "
                                       "in 'original'; if it has none the page says so and the frame number is used. "
                                       "start timecode: the first compared frame gets start_timecode.",
                               extra_dict={'c2c_section': 'View'}),
                io.String.Input("start_timecode", default="", optional=True,
                                tooltip="HH:MM:SS:FF of the first compared frame, e.g. 01:00:10:00. Non-drop only.",
                                extra_dict={'c2c_section': 'View', 'c2c_show_if': {'timecode_source': [TC_START]}}),
                io.Boolean.Input("bad_frames_list", default=False, optional=True,
                                 tooltip="Write bad_frames.txt and bad_frames.nk (a Nuke node with a key on each frame): "
                                         "first the frames that failed QC, then frames with NaN or Inf pixels, then "
                                         "the 10 highest difference scores, "
                                         "which are not fails. Measures every compared frame, so it takes longer.",
                                 extra_dict={'c2c_section': 'Output'}),
            ],
            outputs=[
                io.String.Output("html_path", tooltip="Full path of the written review.html (open it in a browser; "
                                                      "its images sit next to it)."),
                io.Image.Output("contact_sheet", tooltip="One IMAGE: a row per shown frame, original | generated "
                                                         "(| difference), 256 px wide cells; also saved as "
                                                         "contact_sheet.png."),
                io.String.Output("ab_path", tooltip="Path of ab.mp4, the A | B side-by-side H.264 movie of every "
                                                    "compared frame; empty when ab_movie is off."),
                io.String.Output("manifest", tooltip="h3.review_package v1: files with sha256, counts, QC verdict."),
            ],
            is_output_node=True,      # L9.447: its job is the folder it writes; unwired it never ran
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, original=None, generated=None, original_images=None, generated_images=None, version_manifest="",
                qc="", annotations="", job_dir="h3_jobs/review", title="H3 review", contact_every=12, frames="",
                difference="ssim", timecode=True, include_qc=True, include_annotations=True, ab_movie=True,
                fps=24.0, view=VIEW_AS_IS, view_space="linear Rec.709", timecode_source=TC_NUMBER, start_timecode="",
                bad_frames_list=False) -> io.NodeOutput:
        if ((original is None and original_images is None) or (generated is None and generated_images is None)
                ) and not output_is_wired(cls):
            # a leftover node in a saved workflow: it was skipped before it became an output node
            return io.NodeOutput("", torch.zeros((1, 64, 64, 3)), "", json.dumps({"skipped": "original or generated is not connected"}))
        A = _Source("original", original, original_images)
        B = _Source("generated", generated, generated_images)
        n = min(A.count, B.count)
        if n == 0:
            raise ValueError(f"{WHO}: nothing to review - an input has no frames.")
        rate = Fraction(original.fps) if original is not None else Fraction(fps).limit_denominator(1001000)
        versions = _json_or_none(version_manifest)
        qcs = qc_summary(_json_or_none(qc))
        notes = _json_or_none(annotations) or []
        if not isinstance(notes, list):
            raise ValueError(f"{WHO}: annotations must be a JSON list of {{frame, text}}.")
        look = _View(view, view_space)
        tc, tc_warning = _clock(timecode_source, start_timecode, original, A.numbers, rate)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        folder = job_folder(job_dir, create=True, who=WHO) / f"review_{stamp}"
        k = 1
        while folder.exists():
            k += 1
            folder = folder.with_name(f"review_{stamp}_{k}")
        folder.mkdir(parents=True)
        pos = _positions(frames, contact_every, n)
        cells, sections, files = [], [], []
        for p in pos:
            _c2c_interrupt_check()  # L9.525 Stop button
            a, b = look.read(A, "original", [p]), look.read(B, "generated", [p])
            a, b = look.show(a), look.show(_fit(b, a.shape[2], a.shape[1]))
            label = f"#{p}  frame {A.numbers[p]}  {tc(p)}"
            ai, bi = (_label(a[0], label), _label(b[0], label)) if timecode else (a[0], b[0])
            row = [ai, bi]
            names = {"a": f"a_{p:06d}.png", "b": f"b_{p:06d}.png"}
            _png(folder / names["a"], a[0])
            _png(folder / names["b"], b[0])
            if difference != "none":
                score, heat = compare_chunk(a, b, difference, None)
                hm = _heat(heat[0])
                names["d"] = f"d_{p:06d}.png"
                _png(folder / names["d"], hm)
                row.append(_label(hm, f"{difference} {float(score[0]):.4f}") if timecode else hm)
            files += list(names.values())
            th = max(8, round(a.shape[1] * THUMB_W / a.shape[2]))
            cells.append(torch.cat([_fit(r[None], THUMB_W, th)[0] for r in row], dim=1))
            bad = p in qcs["failed_frames"]
            mine = [x for x in notes if isinstance(x, dict) and _note_frame(x) == p] if include_annotations else []
            sections.append(
                f'<section class="frame{" bad" if bad else ""}"><h2>{html.escape(label)}'
                f'{" - QC failed here" if bad and include_qc else ""}</h2>'
                f'<div><div class="wipe"><img src="{names["b"]}" alt="generated"><div class="top">'
                f'<img src="{names["a"]}" alt="original"></div></div>'
                f'<input type="range" min="0" max="100" value="50" aria-label="wipe original / generated"></div>'
                + (f'<div class="diff"><img src="{names["d"]}" alt="difference"></div>' if "d" in names else "")
                + ("<ul>" + "".join(f"<li>{html.escape(str(x.get('text', '')))}</li>" for x in mine) + "</ul>"
                   if mine else "") + "</section>")
        width = max(c.shape[1] for c in cells)
        sheet = torch.cat([F.pad(c, (0, 0, 0, width - c.shape[1])) for c in cells], dim=0)[None]
        _png(folder / "contact_sheet.png", sheet[0])
        files.append("contact_sheet.png")
        ab_path = ""
        if ab_movie:
            side_w = min(AB_SIDE_MAX, A.read([0]).shape[2])
            side_w -= side_w % 2
            a0 = A.read([0])
            side_h = max(2, round(a0.shape[1] * side_w / a0.shape[2]))
            side_h -= side_h % 2
            ab_path = str(folder / "ab.mp4")
            with StreamWriter(ab_path, rate, side_w * 2, side_h, codec="h264", quality=85) as w:
                for s in range(0, n, 8):
                    _c2c_interrupt_check()  # L9.525 Stop button
                    idx = list(range(s, min(n, s + 8)))
                    w.write(torch.cat([look.show(_fit(look.read(s_, name, idx), side_w, side_h))
                                       for s_, name in ((A, "original"), (B, "generated"))], dim=2))
            files.append("ab.mp4")
        bad = None
        if bad_frames_list:
            scores = {}
            for s in range(0, n if difference != "none" else 0, 2):     # 2 frames at a time: full size, 4K fits in RAM
                _c2c_interrupt_check()
                idx = list(range(s, min(n, s + 2)))
                a, b = look.read(A, "original", idx), look.read(B, "generated", idx)
                a, b = look.show(a), look.show(_fit(b, a.shape[2], a.shape[1]))
                got = compare_chunk(a, b, difference, None)[0].tolist()
                # ssim of two equal pictures is off 0 by rounding: that is not a difference
                scores.update((p, 0.0 if torch.equal(x, y) else v) for p, x, y, v in zip(idx, a, b, got))
            if difference == "none":            # nothing was scored, so look for NaN and Inf here
                for p in range(n):
                    _c2c_interrupt_check()
                    look.read(A, "original", [p]), look.read(B, "generated", [p])
            txt, nk, bad = _bad_frames(title, qcs, n, A.numbers, tc, difference, scores, look.broken)
            (folder / "bad_frames.txt").write_text(txt, encoding="utf-8")
            (folder / "bad_frames.nk").write_text(nk, encoding="utf-8", newline="\n")
            files += ["bad_frames.txt", "bad_frames.nk"]
        warnings = look.warnings() + ([tc_warning] if tc_warning else [])
        for w_ in warnings:
            LOG.warning("%s: %s", WHO, w_)
        qc_html = ""
        if include_qc and qcs["verdict"] != "none":
            rows = "".join(f'<li class="{"pass" if c["ok"] else "fail"}">{html.escape(c["name"])}: '
                           f'{"pass" if c["ok"] else "FAIL"}{" - frames " + ", ".join(map(str, c["frames"])) if c["frames"] else ""}'
                           f"</li>" for c in qcs["checks"])
            qc_html = (f'<section><h2>QC: <span class="{qcs["verdict"]}">{qcs["verdict"].upper()}</span></h2>'
                       f"<ul>{rows}</ul></section>")
        notes_html = ""
        if include_annotations and notes:
            notes_html = "<section><h2>Notes</h2><ul>" + "".join(
                f"<li>frame {html.escape(str(x.get('frame', '?')))}: {html.escape(str(x.get('text', '')))}</li>"
                for x in notes if isinstance(x, dict)) + "</ul></section>"
        if warnings:
            notes_html = ("<section><h2>Warnings</h2><ul>" + "".join(f"<li>{html.escape(w_)}</li>" for w_ in warnings)
                          + "</ul></section>" + notes_html)
        meta = (f"{n} frames compared · {len(pos)} shown · {html.escape(str(rate))} fps · "
                f"difference {html.escape(difference)} · {html.escape(time.strftime('%Y-%m-%d %H:%M'))}"
                + (f" · versions {html.escape(json.dumps(versions))}" if versions else "")
                + (f" · shown as {html.escape(view)}, from {html.escape(view_space)}" if view != VIEW_AS_IS else "")
                + (f" · timecode: {html.escape(timecode_source)}" if timecode_source != TC_NUMBER else ""))
        page = _PAGE.format(title=html.escape(str(title)), meta=meta, qc=qc_html, notes=notes_html,
                            frames="\n".join(sections))
        (folder / "review.html").write_text(page, encoding="utf-8")
        files.append("review.html")
        manifest = {"c2c_contract": CONTRACT, "c2c_contract_version": "1.0", "folder": str(folder),
                    "title": str(title), "frames_compared": n, "frames_shown": pos, "difference": difference,
                    "qc": qcs, "versions": versions, "annotations": len(notes),
                    "files": [{"name": f, "sha256": _sha256(folder / f), "bytes": (folder / f).stat().st_size}
                              for f in files]}
        if view != VIEW_AS_IS:
            manifest["view"] = {"view": view, "view_space": view_space}
        if timecode_source != TC_NUMBER:
            manifest["timecode"] = {"source": timecode_source, "first": tc(0), "used": not tc_warning}
        if bad is not None:
            manifest["bad_frames"] = bad
        if warnings:
            manifest["warnings"] = warnings
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        return io.NodeOutput(str(folder / "review.html"), sheet, ab_path, json.dumps(manifest))


NODE_CLASS_MAPPINGS = {"MiniMaxH3_ReviewPackage": MiniMaxH3_ReviewPackage}
