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
OFF_TEXT = ("H3 Open Regen: 'hdr' is off, so hdr_images and hdr_info are empty. Set 'hdr' to auto to get HDR frames (API: "
            "send \"hdr\": \"auto\").")
SCENE = "<Video 1> re-rendered as high dynamic range footage: the same shot, frame for frame"     # workflows/hdr/a_sdr_to_hdr_exr
LIGHTING = "bright practical lights and sky with detail, deep shadows"
CAMERA = "same framing and motion as <Video 1>"


def hdr_lora_names(names) -> list[str]:
    return [n for n in names if "hdr" in str(n).lower()]


# --------------------------------------------------------------------------------------------------------------- schema
def schema_inputs(loras):
    """The two inputs H3 Open Regen appends. 'off' comes first: it is the default, so saved graphs do what they did."""
    def common():
        return [
            io.Combo.Input("sdr_view", options=list(HX.VIEWS), default=HX.VIEWS[0],
                           tooltip="SDR source: how it was made from light. ACES Output - Rec.709 for clips rendered out of "
                                   "Nuke with that view (slow at 4K: 7-17 s per frame). Not used for an HDR source."),
            io.Combo.Input("return", options=[FULL, EXR_ONLY], default=FULL,
                           tooltip="full frames: hdr_images carries every frame (one more float32 clip in RAM: 5.1 GiB for 124 "
                                   "frames at 2K, 11.6 GiB at 4K). EXR only: the frames go to disk, hdr_images is a small "
                                   "preview."),
            io.String.Input("save_prefix", default="",
                            tooltip="Write an EXR sequence to output/<save_prefix>_NNNNN/ whenever this node runs; empty = do "
                                    "not save (H3 HDR Save EXR Sequence on hdr_images does the same)."),
            io.Combo.Input("precision", options=list(PRECISIONS), default="auto",
                           tooltip="EXR files: auto = half float, float32 for the ACES view (half costs 1-3 codes of 255 there)."),
            io.Combo.Input("colour_space", options=SPACES, default=SPACES[0],
                           tooltip="EXR files: converted and tagged. hdr_images itself is always linear Rec.709."),
        ]

    def lora():
        names = hdr_lora_names(loras) + [n for n in loras if n not in hdr_lora_names(loras)]
        return [
            io.Combo.Input("hdr_lora", options=[NO_LORA] + names, default=NO_LORA,
                           tooltip="A trained HDR IC-LoRA for MiniMax H3 Ref2VA in models/loras (ComfyUI keys). You choose it; "
                                   "the node never guesses. Experimental: judge the first shot by eye."),
            io.Combo.Input("hdr_curve", options=[FROM_FILE] + CURVES, default=FROM_FILE,
                           tooltip="The log curve this LoRA was trained to put out. The Suite's own trainer stores it in the "
                                   "file; for other LoRAs pick it here. A wrong curve gives wrong light."),
            io.Int.Input("hdr_steps", default=20, min=1, max=100, tooltip="Steps of the HDR pass (always denoise 1.0)."),
            io.Int.Input("hdr_seed", default=1, min=0, max=0xFFFFFFFFFFFFFFFF, tooltip="Seed of the HDR pass."),
        ]

    def stops():
        return io.Float.Input("max_stops", default=3.0, min=0.0, max=8.0, step=0.1,
                              tooltip="Without weights: how far above white (in stops) a clipped area may end. 3 = 8x. The ACES "
                                      "view already gives 16.3x for white, so there only values over 4 add light.")

    fire = io.Boolean.Input("fire_colour", default=False,
                            tooltip="Flames: take the colour of partly clipped edges from the HDR render too (sRGB view only).")
    option = io.DynamicCombo.Option
    return [
        io.DynamicCombo.Input("hdr", optional=True, options=[
            option(OFF, []), option(AUTO, common() + lora() + [stops()]), option(LORA, common() + lora() + [fire]),
            option(EXPAND, common() + [stops()])],
            tooltip="Fills hdr_images with scene-linear float frames at the output size. auto: an HDR source keeps its own "
                    "light; an SDR source gets generated light where it was clipped (with the LoRA you pick, else without "
                    "weights). off: hdr_images and hdr_info stay empty."),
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

    def __init__(self, hdr, model, hdr_model, ic, source_hdr, loras=()):
        self.opts = dict(hdr) if isinstance(hdr, dict) else {"hdr": hdr}
        self.choice = self.opts.get("hdr") or OFF
        if self.choice not in CHOICES:
            raise ValueError(f"H3 Open Regen: hdr {self.choice!r} is not known; choose one of: {', '.join(CHOICES)}")
        self.on = self.choice != OFF
        self.notes, self.lora, self.model, self.draft, self.saved = [], None, None, None, ""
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

    def check_size(self, frames, w, h):
        """RAM, disk and time for this size. Called before sampling."""
        clip = frames * w * h * 12 / GIB
        need = clip * (2 if self.ret == FULL else 1)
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
                                 f"{free:.1f} GiB are free. Set hdr 'return' to {EXR_ONLY!r} (needs {clip:.1f} GiB), lower "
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
        code, note = ALL._core_decode(vae, OR._h3_video(done, "H3 Open Regen HDR pass")[0], ALL.DECODE_PRECISIONS[1])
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
        self.small = []
        self.folder, self.name = HN._new_target(self.prefix) if self.prefix else ("", "")
        try:
            from comfy.utils import ProgressBar
            bar = ProgressBar(n)
        except Exception:  # noqa: BLE001 - outside ComfyUI
            bar = None

        def store_frame(i, frame):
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
            px = px.clip(-HIO.HALF_MAX, HIO.HALF_MAX)                # the format's own limit, not a cut at white
        self.backend = HIO.write_exr(
            os.path.join(self.folder, f"{self.name}.{1001 + i:04d}.exr"), px, self.precision, chroma=HA.CHROMA[HA.SAVE_SPACES[self.space]],
            attributes={"c2c:light": self.light if share > 0 else "none_above_white", "c2c:peak": peak,
                        "c2c:share_above_white": share, "c2c:view": self.view if not self.source_hdr else "",
                        "c2c:weights": os.path.basename(self.lora or "") if self.light == "generated_model" else ""})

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
        if self.source_hdr:
            for i in range(n):
                _c2c_check_interrupt()
                store_frame(i, HF.follow_plate(images[i].float().cpu(), place(i).float().cpu(), inside))
        elif self.draft is not None and not self.fire:
            lifted = _Lifted(images, source)
            _, line = HX.match_join(self.draft, lifted, view=self.view, smooth=False, check=_c2c_check_interrupt, sink=store_frame)
            self.notes.append(line)
        elif self.draft is not None:
            from mmx_utils.hdr_model_light import model_light_join
            for i in range(n):
                _c2c_check_interrupt()
                code = HF.lift_clipped(images[i], source(i))[0]
                store_frame(i, model_light_join(self.draft[min(i, len(self.draft) - 1)][None], code[None])[0][0])
        else:
            grown = False
            for i in range(n):
                _c2c_check_interrupt()
                s = source(i)
                grown = grown or bool(HF.source_clip_mask(s).any())
                store_frame(i, HF.expand_clipped(images[i], s, self.view, self.max_stops))
            if not grown and self.aces:
                self.light = "from_sdr_view"                         # nothing was clipped, so nothing was generated
        info = HF.make_info(self.light, self.meter, "" if self.source_hdr else self.view,
                            self.lora if self.light == "generated_model" else "")
        lines = list(self.notes)
        if self.folder:
            with open(os.path.join(self.folder, "hdr_info.json"), "w", encoding="utf-8") as f:
                json.dump(info, f, indent=1)
            lines.append(f"saved {n} EXR frames ({self.precision}, {self.space}) to {HN._rel(self.folder)}/; label in "
                         "hdr_info.json" + (" and in every frame" if self.backend == "oiio" else
                                            "; the label is not stored in the frames (OpenImageIO is not installed)"))
        out = self.full if self.full is not None else torch.cat(self.small)
        return out, json.dumps(info), info, lines


class _Lifted:
    """The regenerated clip as match_join reads it, with the channels that were clipped in the source back at white. One
    frame is made at a time, so the clip is never copied."""

    def __init__(self, images, source):
        self.images, self.source = images, source
        self.shape = tuple(images.shape[:3]) + (3,)

    def __getitem__(self, key):
        i, rest = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        frame = HF.lift_clipped(self.images[i], self.source(i))[0]
        return frame[rest] if rest else frame


def any_clipped(source, aces):
    """Does the source hold clipped pixels an HDR render could fill? (ACES: only where all three channels are gone.)"""
    for frame in source:
        _c2c_check_interrupt()
        over = frame[..., :3] >= HF.CLIP_ON
        if bool((over.all(-1) if aces else over.any(-1)).any()):
            return True
    return False
