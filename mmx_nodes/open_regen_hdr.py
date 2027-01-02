"""The HDR output of H3 Open Regen (hdr_images + hdr_info); no node of its own, mmx_nodes/open_regen_all.py calls it.

HDR source: the result of the HDR bridge, with the broad light pulled to the plate where both show the same shapes.
SDR source: the regenerated picture taken back to light through its SDR view, plus light above white only where the SOURCE
was clipped: from an HDR LoRA pass at draft size (Ref2VA model, denoise 1.0), or grown without weights.
Everything after the decode runs one frame at a time. Distributed as part of a GPL-3.0 work.
"""
from __future__ import annotations

import json
import logging
import math
import os
import shutil

import torch
import torch.nn.functional as F
from comfy_api.latest import io

from mmx_nodes import hdr_a29_nodes as HN
from mmx_nodes import open_regen as OR
from mmx_utils import hdr_a29_io as HIO
from mmx_utils import hdr_aces as HA
from mmx_utils import hdr_flow as HF
from mmx_utils import hdr_math as HM
from mmx_utils import hdr_match as HX
from mmx_utils import open_regen_core as core
from mmx_utils.interrupt_check import check as _c2c_check_interrupt

LOG = logging.getLogger("MiniMaxSuite.open_regen_hdr")
OFF, AUTO, LORA, EXPAND = "off", "auto", "HDR LoRA", "expand only (no weights)"
CHOICES = (OFF, AUTO, LORA, EXPAND)
FULL, EXR_ONLY = "full frames", "EXR only, small preview"
NO_LORA = "none (expand without weights)"
FROM_FILE = "as the LoRA file says"
CURVES = [e for e in HM.SUITE_ENCODINGS if e != "srgb_clip_control"]
SPACES = [s for s in HA.SAVE_SPACES if s != HA.SAVE_AS_IS]
PRECISIONS = ("auto", "half", "float32")
PREVIEW_SHORT = 360
GIB = 1024.0 ** 3
# output-size float32 clips from the decode on, beside the source; measured on 124 frames, the same for every 'fit' (README)
RAM_FULL, RAM_EXR_SDR, RAM_EXR_HDR = 2.1, 1.3, 1.6
OFF_TEXT = ("H3 Open Regen: 'hdr' is off, so hdr_images and hdr_info are empty. Set 'hdr' to auto to get HDR frames (API: "
            "send \"hdr\": \"auto\"; its other settings are optional).")
SCENE = "<Video 1> re-rendered as high dynamic range footage: the same shot, frame for frame"     # workflows/hdr/a_sdr_to_hdr_exr
LIGHTING = "bright practical lights and sky with detail, deep shadows"
CAMERA = "same framing and motion as <Video 1>"


def _choice(hdr):
    return (hdr.get("hdr") if isinstance(hdr, dict) else hdr) or OFF


def wanted(hdr) -> bool:
    return _choice(hdr) != OFF


def check_raw(hidden):
    """ComfyUI drops a value of 'hdr' it does not know before the node sees it, and the run would quietly go on with 'off'.
    So the prompt itself is read: a wrong word is an error."""
    dyn, uid = getattr(hidden, "dynprompt", None), getattr(hidden, "unique_id", None)
    try:
        raw = (dyn.get_node(uid).get("inputs") or {}).get("hdr", OFF)
    except Exception:  # noqa: BLE001 - not run by ComfyUI's executor
        return
    if not isinstance(raw, (list, tuple)) and raw not in CHOICES:
        raise ValueError(f"H3 Open Regen: hdr {raw!r} is not known; choose one of: {', '.join(CHOICES)}")


def count_bad(images):
    """Number of pixels with NaN or inf."""
    bad = 0
    for frame in images:
        _c2c_check_interrupt()
        if not bool(torch.isfinite(frame).all()):
            bad += int((~torch.isfinite(frame)).any(-1).sum())
    return bad


def clean_frame(frame):
    return torch.nan_to_num(frame, nan=0.0, posinf=16384.0, neginf=-16384.0)


def linear_doubt(images, cut):
    """A warning when a source that was read as an SDR picture may be scene-linear light, else "". Never a decision.
    Two measurable signs: pixels above 1.0, and values that are all exact 16-bit floats (an EXR file; 8- and 10-bit video
    gives k/255 and k/1023, which 16-bit float can not hold)."""
    wrong = "a linear picture read as sRGB comes out wrong by up to 3 stops in the midtones. If it is linear, set input_space to linear_hdr"
    if cut:
        return (f"WARNING: {100 * cut:.4f} % of the source's pixels are above 1.0, but too few to be sure it is HDR, so it was read as "
                f"an SDR picture: {wrong}")
    n = int(images.shape[0])
    for i in sorted({0, n // 2, n - 1}):
        v = images[i][..., :3].float().reshape(-1)
        v = v[:: max(1, v.numel() // 200_000)]
        v = v[(v > 1e-3) & (v < 1.0)]
        if v.numel() < 256 or torch.unique(v).numel() < 64 or not torch.equal(v.half().float(), v):
            return ""
    return (f"WARNING: the source's values look like those of a 16-bit float file (EXR), and those are usually linear. Nothing is "
            f"above 1.0, so it was read as an SDR picture: {wrong}")


def slot0_line(images, source_hdr):
    """What slot 0 holds, measured."""
    m = HF.measure(images)
    share = 100 * m.above / max(1, m.total)
    bad = f"; {m.bad} pixels are NaN or inf" if m.bad else ""
    if source_hdr:
        return f"images is scene-linear float, peak {m.peak:.4g}x white, {share:.4f} % of its pixels above white{bad}"
    if not m.above:
        return f"images is an SDR picture, nothing above white{bad}"
    return (f"images is an SDR picture; {share:.4f} % of its pixels are above 1.0 (peak {m.peak:.3g}): overshoot of the decode or "
            f"the colour lock, or source values that were not cut, not real light{bad}")


def hdr_lora_names(names) -> list[str]:
    return [n for n in names if "hdr" in str(n).lower()]


# --------------------------------------------------------------------------------------------------------------- schema
def schema_inputs(loras):
    """The two inputs H3 Open Regen appends. 'off' comes first: it is the default, so saved graphs do what they did."""
    def common():
        return [
            io.Combo.Input("sdr_view", optional=True, options=list(HX.VIEWS), default=HX.VIEWS[0],
                           tooltip="SDR source: how it was made from light. ACES Output - Rec.709 for clips rendered out of "
                                   "Nuke with that view (slow at 4K: 7-17 s per frame). Not used for an HDR source."),
            io.Combo.Input("return", optional=True, options=[FULL, EXR_ONLY], default=FULL,
                           tooltip="full frames: hdr_images carries every frame (about 2.1 float32 clips in RAM beside the "
                                   "source; one is 5.1 GiB for 124 frames at 2K, 11.6 GiB at 4K). EXR only: the frames go to disk, hdr_images is a small "
                                   "preview (about 1.3 clips, 1.6 for an HDR source)."),
            io.String.Input("save_prefix", optional=True, default="",
                            tooltip="Write an EXR sequence to output/<save_prefix>_NNNNN/ whenever this node runs; empty = do "
                                    "not save (H3 HDR Save EXR Sequence on hdr_images does the same)."),
            io.Combo.Input("precision", optional=True, options=list(PRECISIONS), default="auto",
                           tooltip="EXR files: auto = half float, float32 for the ACES view (half costs 1-3 codes of 255 there)."),
            io.Combo.Input("colour_space", optional=True, options=SPACES, default=SPACES[0],
                           tooltip="EXR files: converted and tagged. hdr_images itself is always linear Rec.709."),
        ]

    def lora():
        names = hdr_lora_names(loras) + [n for n in loras if n not in hdr_lora_names(loras)]
        return [
            io.Combo.Input("hdr_lora", optional=True, options=[NO_LORA] + names, default=NO_LORA,
                           tooltip="A trained HDR IC-LoRA for MiniMax H3 Ref2VA in models/loras (ComfyUI keys). You choose it; "
                                   "the node never guesses. Experimental: judge the first shot by eye."),
            io.Combo.Input("hdr_curve", optional=True, options=[FROM_FILE] + CURVES, default=FROM_FILE,
                           tooltip="The log curve this LoRA was trained to put out. The Suite's own trainer stores it in the "
                                   "file; for other LoRAs pick it here. A wrong curve gives wrong light."),
            io.Int.Input("hdr_steps", optional=True, default=20, min=1, max=100, tooltip="Steps of the HDR pass (always denoise 1.0)."),
            io.Int.Input("hdr_seed", optional=True, default=1, min=0, max=0xFFFFFFFFFFFFFFFF, tooltip="Seed of the HDR pass."),
        ]

    def stops():
        return io.Float.Input("max_stops", optional=True, default=3.0, min=0.0, max=8.0, step=0.1,
                              tooltip="Without weights: how far above white (in stops) a clipped area may end. 3 = 8x. The ACES "
                                      "view already gives 16.3x for white, so there only values over 4 add light.")

    fire = io.Boolean.Input("fire_colour", optional=True, default=False,
                            tooltip="Flames: take the colour of partly clipped edges from the HDR render too (sRGB view only).")
    option = io.DynamicCombo.Option
    return [
        io.DynamicCombo.Input("hdr", optional=True, options=[
            option(OFF, []), option(AUTO, common() + lora() + [stops()]), option(LORA, common() + lora() + [fire]),
            option(EXPAND, common() + [stops()])],
            tooltip="Fills hdr_images with scene-linear float frames at the output size. auto: an HDR source keeps its own "
                    "light; an SDR source gets generated light where it was clipped (with the LoRA you pick, else without "
                    "weights). off: hdr_images and hdr_info stay empty. While it is on, every VAE encode and decode runs in "
                    "fp32, whatever decode_precision says."),
        io.Model.Input("hdr_model", optional=True,
                       tooltip="MiniMax H3 Ref2VA base model for the HDR LoRA pass. Only needed in Regenerate mode; IC mode uses "
                               "'model'."),
    ]


def schema_outputs():
    return [
        io.Image.Output("hdr_images", tooltip="Scene-linear float32 frames (Rec.709, 1.0 = diffuse white), not clamped. Empty "
                                              "while 'hdr' is off. For H3 HDR Save EXR Sequence."),
        io.String.Output("hdr_info", tooltip="JSON label: light (measured / from_sdr_view / generated_model / generated_no_model "
                                             "/ none_above_white), hdr, peak, share_above_white, space, view, weights."),
    ]


def blocked():
    from comfy_execution.graph_utils import ExecutionBlocker
    return ExecutionBlocker(OFF_TEXT), ExecutionBlocker(OFF_TEXT)


# -------------------------------------------------------------------------------------------------- checks before sampling
def _curve(name, choice):
    """The LoRA's log curve: the user's choice, or what the file says. Never guessed."""
    if choice and choice != FROM_FILE:
        if choice not in CURVES:
            raise ValueError(f"H3 Open Regen: hdr_curve {choice!r} is not known; choose one of: {', '.join(CURVES)}")
        return choice, "chosen in hdr_curve"
    meta = {}
    path = OR._full_path("loras", name)
    if str(path).endswith(".safetensors"):
        from safetensors import safe_open
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
    found = str(meta.get("c2c_encoding", "")).strip().strip('"')
    if found in CURVES:
        return found, "from the LoRA file"
    said = f"names {found!r}, which is not known" if found else "does not say which log curve it puts out"
    raise ValueError(f"H3 Open Regen: the HDR LoRA {os.path.basename(str(name))!r} {said}. Choose the curve it was trained with "
                     f"in hdr_curve ({', '.join(CURVES)}); the Suite's own recipe is {HM.DEFAULT_ENCODING}.")


class Job:
    """One run's HDR choices, checked before anything is sampled."""

    def __init__(self, hdr, model, hdr_model, ic, source_hdr, loras=(), bad_px=0):
        self.opts = dict(hdr) if isinstance(hdr, dict) else {"hdr": hdr}
        self.choice = _choice(hdr)
        if self.choice not in CHOICES:
            raise ValueError(f"H3 Open Regen: hdr {self.choice!r} is not known; choose one of: {', '.join(CHOICES)}")
        self.on = self.choice != OFF
        self.notes, self.lora, self.model, self.draft, self.folder, self.clipped = [], None, None, None, "", 0
        if not self.on:
            return
        o = self.opts
        self.view = o.get("sdr_view") or HX.VIEWS[0]
        self.ret, self.prefix = o.get("return") or FULL, str(o.get("save_prefix") or "").strip()
        self.space, self.precision = o.get("colour_space") or SPACES[0], o.get("precision") or "auto"
        for what, value, known in (("sdr_view", self.view, HX.VIEWS), ("return", self.ret, (FULL, EXR_ONLY)),
                                   ("colour_space", self.space, SPACES), ("precision", self.precision, PRECISIONS)):
            if value not in known:
                raise ValueError(f"H3 Open Regen: {what} {value!r} is not known; choose one of: {', '.join(known)}")
        if self.ret == EXR_ONLY and not self.prefix:
            raise ValueError(f"H3 Open Regen: 'return' is {EXR_ONLY!r}, but save_prefix is empty, so the frames would go "
                             "nowhere. Write a save_prefix, for example hdr/open_regen.")
        if self.prefix:                                           # everything about the files is asked before sampling
            self._check_files()
        if bad_px:
            self.notes.append(f"WARNING: the source has {bad_px} pixels with NaN or inf; NaN became 0, inf +-16384")
        self.source_hdr = bool(source_hdr)
        self.aces = self.view == HX.VIEWS[2] and not self.source_hdr
        if self.precision == "auto":
            self.precision = "float32" if self.aces else "half"
        self.max_stops = float(3.0 if o.get("max_stops") is None else o["max_stops"])
        self.fire = bool(o.get("fire_colour"))
        if self.source_hdr:
            if self.choice in (LORA, EXPAND):
                self.notes.append(f"the source is already HDR: its own light is used, {self.choice!r} is not needed")
            return
        if self.aces:
            HA.undo_aces_view_exact(torch.full((1, 1, 3), 0.5).numpy())      # needs OpenColorIO: say so now, not after sampling
        name = o.get("hdr_lora") or NO_LORA
        named = name != NO_LORA
        if self.choice == LORA and not named:
            raise ValueError(f"H3 Open Regen: hdr is {LORA!r}, but no hdr_lora is chosen. Choose one, or set hdr to {EXPAND!r}.")
        if self.choice == EXPAND:
            return
        if not named:
            seen = hdr_lora_names(loras)
            self.notes.append("no HDR LoRA chosen: weight-free expansion" + (
                f". HDR LoRAs in models/loras: {', '.join(os.path.basename(n) for n in seen)}; pick one in hdr_lora" if seen else ""))
            return
        base = model if ic else hdr_model
        if base is None:
            text = "the HDR LoRA needs a MiniMax H3 Ref2VA model on 'hdr_model' (Regenerate mode runs on FL2VA)"
            if self.choice == LORA:
                raise ValueError(f"H3 Open Regen: {text}.")
            self.notes.append(f"{text}; none is connected: weight-free expansion")
            return
        if self.fire and self.view != HX.VIEWS[0]:
            raise ValueError("H3 Open Regen: fire_colour works with the sRGB view only. Turn it off, or set sdr_view to sRGB.")
        self.curve, self.curve_from = _curve(name, o.get("hdr_curve"))
        self.lora, self.model = name, base

    def _check_files(self):
        try:
            sub, _ = HN._split_prefix(self.prefix)
        except ValueError as err:                                   # that text names the saver node's own input
            raise ValueError(f"H3 Open Regen: {str(err).replace('filename_prefix', 'save_prefix')}") from None
        root = HN._out_root()
        if os.path.commonpath([root, os.path.abspath(os.path.join(root, sub))]) != root:
            raise ValueError(f"H3 Open Regen: save_prefix {self.prefix!r} leaves the output folder")
        if not any(b != "cv2" for b in HIO.exr_backends()):
            raise ValueError("H3 Open Regen: writing EXR files with their colour tag needs OpenImageIO or OpenEXR; neither is "
                             "installed. Install OpenImageIO, or empty save_prefix and set 'return' to full frames.")

    def left_over(self):
        """Sentence about an EXR folder that was not finished."""
        return f"\nAn incomplete EXR folder stays on disk: {HN._rel(self.folder)}/" if self.folder else ""

    def check_size(self, frames, w, h, draft_px=0):
        """RAM, disk and time for this size. Called before any large copy is made. draft_px: pixels of the draft canvas."""
        clip, canvas = frames * w * h * 12 / GIB, frames * draft_px * 12 / GIB
        full, small = RAM_FULL, RAM_EXR_HDR if self.source_hdr else RAM_EXR_SDR
        if self.lora is not None:                                 # the HDR LoRA's render is kept at draft size
            from mmx_nodes import open_regen_all as ALL
            dw, dh = ALL.draft_canvas(w, h)
            full, small = (x + dw * dh / (w * h) for x in (full, small))
        kept = 0.0 if self.source_hdr else canvas                 # an SDR source keeps its draft for the colour lock
        need = max(clip * (full if self.ret == FULL else small) + kept, 3.0 * canvas)
        try:
            import psutil
            free = psutil.virtual_memory().available / GIB
        except Exception:  # noqa: BLE001 - no psutil: no check
            free = math.inf
        self.notes.append(f"HDR at {w}x{h}: one float32 clip of {frames} frames is {clip:.1f} GiB; {need:.1f} GiB needed beside "
                          "the source")
        if need > free:
            if self.ret == FULL:
                raise ValueError(f"H3 Open Regen: {frames} frames at {w}x{h} with full HDR frames need about {need:.1f} GiB RAM, "
                                 f"{free:.1f} GiB are free. Set hdr 'return' to {EXR_ONLY!r} (needs {max(clip * small + kept, 3.0 * canvas):.1f} GiB), lower "
                                 "max_frames or the size.")
            self.notes.append(f"WARNING: only {free:.1f} GiB RAM are free; the decode may fail")
        if self.prefix:
            size = frames * w * h * 3 * (4 if self.precision == "float32" else 2) / GIB
            left = shutil.disk_usage(HN._out_root()).free / GIB
            if size > left:
                raise ValueError(f"H3 Open Regen: the EXR sequence can need {size:.1f} GiB, the output disk has {left:.1f} GiB "
                                 "free. Free some space, lower max_frames or use half precision.")
        if self.aces:
            k = frames * w * h / (3840 * 2176)
            self.notes.append(f"undoing the ACES view will take about {max(1, k * 7 / 60):.0f}-{max(1, math.ceil(k * 17 / 60))} "
                              "minutes")
            LOG.info("H3 Open Regen: %s", self.notes[-1])

    # ---------------------------------------------------------------------------------------- the HDR LoRA's own pass
    def sample_draft(self, clip, vae, audio_vae, place, frames, w, h, sampler_fn=None):
        """The HDR render at draft size (linear light), before the main pass: a fault here costs no finished run."""
        from mmx_nodes import open_regen_all as ALL
        from comfy_extras.nodes_custom_sampler import BasicScheduler, Guider_Basic, Noise_RandomNoise, SamplerCustomAdvanced
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo
        from mmx_utils.resample import float_core_references
        cw, ch = ALL.draft_canvas(w, h)
        if abs(cw / ch / (w / h) - 1.0) > 0.02:
            raise ValueError(f"H3 Open Regen: the HDR pass would run at {cw}x{ch}, more than 2 % off the shape of {w}x{h}. Choose "
                             f"another size, or set hdr to {EXPAND!r}.")
        small = []
        for i in range(frames):
            _c2c_check_interrupt()
            small.append(ALL._resize_frames(place(i)[None], cw, ch))
        small = torch.cat(small)
        ref, real, dw, dh, _ = OR.prepare_draft(small, "keep (snap to 32)", 0, core.FPS)
        m, line = OR._apply_plain_lora(self.model, self.lora, 1.0, "HDR")
        with float_core_references():
            cond, latent = ALL._out(MiniMaxH3ReferenceToVideo.execute(
                clip=clip, prompt=HN.build_prompt(SCENE, LIGHTING, CAMERA), width=dw, height=dh, length=int(ref.shape[0]),
                ref_image_size="match", vae=vae, audio_vae=audio_vae, ref_videos={"ref_video_0": ref}))[:2]
        steps = int(self.opts.get("hdr_steps") or 20)
        seed = int(1 if self.opts.get("hdr_seed") is None else self.opts["hdr_seed"])
        if sampler_fn is None:
            import comfy.samplers
            sigmas = ALL._out(BasicScheduler.execute(m, "simple", steps, 1.0))[0]
            guider = Guider_Basic(m)
            guider.set_conds(cond)
            done = ALL._out(SamplerCustomAdvanced.execute(Noise_RandomNoise(seed), guider, comfy.samplers.sampler_object(
                "res_multistep"), sigmas, latent))[0]
        else:
            done = sampler_fn(m, cond, None, latent, seed)
        code, note = ALL._core_decode(vae, OR._h3_video(done, "H3 Open Regen HDR pass")[0])     # vae: fp32 (Fp32VAE)
        if code.ndim == 5:
            code = code.reshape(-1, *code.shape[-3:])
        pts = HM.parse_bias_table(HM.MEASURED_H3_VIDEO_VAE_BIAS_TABLE)
        self.draft = torch.stack([HM.bias_correct(HM.decode(f.float().cpu(), self.curve), pts) for f in code[:real]])
        self.notes += [line, f"HDR pass (experimental): {dw}x{dh}, {steps} steps, denoise 1.0, seed {seed}, curve {self.curve} "
                             f"({self.curve_from}){note}"]

    # ------------------------------------------------------------------------------------------------ after the decode
    def _sink(self, n, h, w):
        self.meter = HF.Meter()
        self.full = torch.empty((n, h, w, 3), dtype=torch.float32) if self.ret == FULL else None
        self.small, self.bad, self.measured = [], 0, []
        self.folder, self.name = HN._new_target(self.prefix) if self.prefix else ("", "")
        try:
            from comfy.utils import ProgressBar
            bar = ProgressBar(n)
        except Exception:  # noqa: BLE001 - outside ComfyUI
            bar = None

        def store_frame(i, frame):
            self.bad += int((~torch.isfinite(frame[..., :3])).any(-1).sum())
            frame = torch.nan_to_num(frame[..., :3], nan=0.0, posinf=HIO.HALF_MAX, neginf=-HIO.HALF_MAX)
            peak, share = self.meter.add(frame)
            if self.folder:
                self._write(i, frame, peak, share)
            if self.full is not None:
                self.full[i] = frame[..., :3]
            else:
                k = min(1.0, PREVIEW_SHORT / min(h, w))
                self.small.append(F.interpolate(frame[None, ..., :3].movedim(-1, 1), size=(round(h * k), round(w * k)),
                                                mode="area").movedim(1, -1))
            if bar is not None:
                bar.update(1)
        return store_frame

    def _write(self, i, frame, peak, share):
        px = HA.convert(frame[..., :3].cpu().numpy(), HA.R709, HA.SAVE_SPACES[self.space])
        if self.precision == "half":
            over = int((abs(px) > HIO.HALF_MAX).any(-1).sum())
            if over:
                self.clipped += over
                px = px.clip(-HIO.HALF_MAX, HIO.HALF_MAX)            # the format's own limit, not a cut at white
        self.backend = HIO.write_exr(
            os.path.join(self.folder, f"{self.name}.{1001 + i:04d}.exr"), px, self.precision, chroma=HA.CHROMA[HA.SAVE_SPACES[self.space]],
            attributes=self._tags(self.label, peak, share))
        self.measured.append((peak, share))

    def _tags(self, label, peak, share):
        return {"c2c:light": label, "c2c:peak": peak, "c2c:share_above_white": share,
                "c2c:view": "" if self.source_hdr else self.view,
                "c2c:weights": os.path.basename(self.lora or "") if label == "generated_model" else ""}

    def _relabel(self, label):
        """The clip's label is only certain after the last frame. When it is another one than expected, the headers are written
        again; the pixels are the same numbers."""
        for i, (peak, share) in enumerate(self.measured):
            _c2c_check_interrupt()
            path = os.path.join(self.folder, f"{self.name}.{1001 + i:04d}.exr")
            part = path[:-4] + ".part.exr"
            HIO.write_exr(part, HIO.read_exr(path, "oiio"), self.precision, chroma=HA.CHROMA[HA.SAVE_SPACES[self.space]],
                          attributes=self._tags(label, peak, share))
            os.replace(part, path)

    def finish(self, images, place, inside=None):
        """images: slot 0, never changed. place(i): the source frame in the output's framing. -> (hdr_images, hdr_info, lines)"""
        n, h, w = images.shape[:3]

        def source(i):
            s = place(i)
            if s.shape[:2] != (h, w):
                down = s.shape[0] > h or s.shape[1] > w
                s = F.interpolate(s[None].movedim(-1, 1).float(), size=(h, w), mode="bilinear", align_corners=False,
                                  antialias=down)[0].movedim(0, -1)
            return s

        if self.source_hdr:
            self.light = "measured"
        elif self.draft is not None:
            self.light = "generated_model"
        else:
            self.light = "generated_no_model" if HF.extra_stops(self.view, self.max_stops) > 0 else "from_sdr_view"
        store_frame = self._sink(n, h, w)
        strength = None if self.source_hdr else HF.ClipStrength(images, source, self.view)
        self.label = self.light                                       # expected; _relabel corrects it
        if strength is not None and strength.level <= 0:
            self.label = "from_sdr_view" if self.aces else "none_above_white"
        if self.source_hdr:
            for i in range(n):
                _c2c_check_interrupt()
                store_frame(i, HF.follow_plate(images[i].float().cpu(), place(i).float().cpu(), inside))
        elif self.draft is not None and not self.fire:
            _, line = HX.match_join(self.draft, _Lifted(images, source, strength, self.view), view=self.view, smooth=False,
                                    check=_c2c_check_interrupt, sink=store_frame, soft=strength)
            self.notes.append(line)
        elif self.draft is not None:
            for i in range(n):
                _c2c_check_interrupt()
                store_frame(i, fire_light(images[i], source(i), self.draft[min(i, len(self.draft) - 1)], strength.at(i)[0],
                                          self.view))
        else:
            grown = False
            for i in range(n):
                _c2c_check_interrupt()
                s = strength.at(i)[0]
                grown = grown or float(s.max()) > 1e-4
                store_frame(i, HF.expand_clipped(images[i], source(i), self.view, self.max_stops, s))
            if not grown and self.aces:
                self.light = "from_sdr_view"                         # nothing was clipped, so nothing was generated
        info = HF.make_info(self.light, self.meter, "" if self.source_hdr else self.view,
                            self.lora if self.light == "generated_model" else "")
        lines = list(self.notes)
        if self.bad:
            lines.append(f"WARNING: {self.bad} pixels of the result were NaN or inf (they became 0 or +-65504 in hdr_images)")
        if self.clipped:
            lines.append(f"WARNING: {self.clipped} pixels beyond +-65504 were cut to that in the EXR files: the limit of half "
                         "float. Set precision to float32 to keep them")
        if self.folder:
            if info["light"] != self.label and self.backend == "oiio":
                self._relabel(info["light"])
            with open(os.path.join(self.folder, "hdr_info.json"), "w", encoding="utf-8") as f:
                json.dump(info, f, indent=1)
            lines.append(f"saved {n} EXR frames ({self.precision}, {self.space}) to {HN._rel(self.folder)}/; label in "
                         "hdr_info.json" + (" and in every frame" if self.backend == "oiio" else
                                            "; the label is not stored in the frames (OpenImageIO is not installed)"))
        out = self.full if self.full is not None else torch.cat(self.small)
        return out, json.dumps(info), info, lines


def fire_light(base, source, draft, strength, view):
    """fire_colour: level AND colour of the HDR render, only as far as the source is clipped (strength [H, W])."""
    from mmx_utils.hdr_model_light import model_light_join
    code = HF.lift_clipped(base, source, strength, view)[0]
    light = HF.view_light(code, view)
    if float(strength.max()) <= 0:
        return light
    made = model_light_join(draft[None], code[None])[0][0]
    return light * torch.exp2(torch.log2(made.clamp_min(1e-4) / light.clamp_min(1e-4)) * strength[..., None])


class _Lifted:
    """The regenerated clip as match_join reads it, with the channels that were clipped in the source raised towards white. One
    frame is made at a time, so the clip is never copied."""

    def __init__(self, images, source, strength, view=HX.VIEWS[0]):
        self.images, self.source, self.strength, self.view = images, source, strength, view
        self.shape = tuple(images.shape[:3]) + (3,)

    def __getitem__(self, key):
        i, rest = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        frame = HF.lift_clipped(self.images[i], self.source(i), self.strength.at(i)[0], self.view)[0]
        return frame[rest] if rest else frame


def any_clipped(source, aces):
    """Does the source hold clipped pixels an HDR render could fill? (ACES: only where all three channels are gone.)"""
    return HF.clip_level(source, HX.VIEWS[2] if aces else HX.VIEWS[0]) > 0
