"""HDR through the H3 Open Regen path: decode without the 0..1 clamp, and say honestly what light a picture holds.

Core's MiniMax H3 video VAE ends every decode in ``_finalize_pixels``, which clamps to 0..1, and its ``decode`` takes no
option to switch that off (comfy/ldm/minimax/vae.py). `decode_unclamped` swaps that one method for the time of one decode;
`can_decode_unclamped` says BEFORE sampling whether that is possible, so a finished run is never thrown away for it.
Working space everywhere: scene-linear Rec.709, 1.0 = diffuse white, float32.
"""
from __future__ import annotations

import inspect
import json
import math
import os
import threading

import torch
import torch.nn.functional as F

from . import hdr_aces as HA
from .color_space import holds_light
from .hdr_match import VIEWS, display_light
from .hdr_model_light import _blur, _smooth
from mmx_utils.interrupt_check import check as _c2c_check_interrupt

_DECODE_LOCK = threading.RLock()


# ------------------------------------------------------------------------------------------------- unclamped decode
def _takes(fn, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _has_pixel_step(fsm) -> bool:
    return fsm is not None and all(hasattr(fsm, n) for n in ("_finalize_pixels", "pixel_std", "pixel_mean"))


def _decoding_model(vae):
    """The module that does vae.decode, or None when decode is the object's own. CrispVAE without its ComfyUI decoder shows the
    stock H3 model it ENCODES with as first_stage_model, but decodes with its own one."""
    return None if getattr(vae, "_dec_vae", vae) is None else getattr(vae, "first_stage_model", None)


def can_decode_unclamped(vae) -> str | None:
    """Why this VAE cannot decode without cutting light above 1.0; None = it can."""
    if vae is None:
        return "no video VAE is connected"
    fsm = _decoding_model(vae)
    if _has_pixel_step(fsm):
        return None
    if _takes(getattr(vae, "decode", None), "vae_options") and (fsm is None or _takes(getattr(fsm, "decode", None), "clamp_output")):
        return None                                             # CrispVAE: has its own switch
    return (f"{type(fsm if fsm is not None else vae).__name__} has neither the MiniMax H3 pixel step (_finalize_pixels) nor "
            "a clamp_output option")


def decode_unclamped(vae, video: torch.Tensor) -> torch.Tensor:
    """vae.decode(video) with values above 1.0 and below 0.0 kept. Raises when that is not possible; never clips quietly."""
    why = can_decode_unclamped(vae)
    if why:
        raise RuntimeError(f"this VAE cuts every pixel at white, so HDR would be lost: {why}. Connect the MiniMax H3 video "
                           "VAE (or CrispVAE).")
    fsm = _decoding_model(vae)
    if not _has_pixel_step(fsm):
        return vae.decode(video, vae_options={"clamp_output": False})
    used, live = [], [True]

    def keep(part):
        if not live[0]:                                         # another pack put this back after our decode ended
            return before(part)
        used.append(True)
        return part.float() * fsm.pixel_std.to(part.device, dtype=torch.float32) \
            + fsm.pixel_mean.to(part.device, dtype=torch.float32)

    with _DECODE_LOCK:
        own = "_finalize_pixels" in vars(fsm)                   # put back exactly what was there
        before = fsm._finalize_pixels
        switch = hasattr(fsm, "_clamp_output_override")         # CrispVAE's switch; it does not call _finalize_pixels then
        old_switch = getattr(fsm, "_clamp_output_override", None)
        fsm._finalize_pixels = keep
        if switch:
            fsm._clamp_output_override = False
        try:
            images = vae.decode(video)
        finally:
            live[0] = False
            if vars(fsm).get("_finalize_pixels") is keep:       # else another pack's patch is on top: leave it alone
                if own:
                    fsm._finalize_pixels = before
                else:
                    del fsm._finalize_pixels
            if switch:
                fsm._clamp_output_override = old_switch
    if not used and not (switch or _takes(getattr(fsm, "decode", None), "clamp_output")):
        lo, hi = float(images.min()), float(images.max())
        if lo >= 0.0 and hi <= 1.0:                             # outside 0..1 = another pack's own unclamped step ran
            raise RuntimeError(f"{type(vae).__name__} did not use the _finalize_pixels step of its {type(fsm).__name__}, and every "
                               "pixel came out between 0 and 1, so light above white may be cut. Something changed the MiniMax H3 "
                               "VAE (another node pack, or a ComfyUI version this pack does not know). Connect the plain MiniMax "
                               "H3 video VAE, or update the MiniMax H3 Suite.")
    return images


# ------------------------------------------------------------------------------------------------- what light is it?
LIGHTS = {
    "measured": "the source's own HDR light",
    "from_sdr_view": "only the exact way back through the ACES view (its white is 16.3x); nothing was generated",
    "generated_model": "light above white is GENERATED by the HDR LoRA, not measured",
    "generated_no_model": "light above white is GENERATED by a weight-free expansion (smooth growth, no real detail), not measured",
    "none_above_white": "nothing above white; a float file is not HDR by itself",
}
INFO_KEYS = ("light", "hdr", "peak", "share_above_white", "space", "view", "weights")
INFO_MAX = 4096


class Meter:
    """Peak and share above white, always from the pixels; frames go in one by one."""

    def __init__(self):
        self.total = self.near = self.far = self.above = self.bad = 0
        self.peak = 0.0

    def add(self, frame) -> tuple[float, float]:
        """frame [H, W, C]; returns (peak, share above white) of this frame. NaN and inf are counted, not measured."""
        rgb = frame[..., :3].float()
        top, n = rgb.amax(-1), rgb.shape[0] * rgb.shape[1]
        if not bool(torch.isfinite(rgb).all()):
            self.bad += int((~torch.isfinite(rgb)).any(-1).sum())
            top = torch.nan_to_num(rgb, nan=0.0, posinf=0.0, neginf=0.0).amax(-1)
        peak, above = float(top.max()), int((top > 1.0).sum())
        self.peak = max(self.peak, peak)
        self.total, self.above = self.total + n, self.above + above
        self.near, self.far = self.near + int((top > 1.01).sum()), self.far + int((top > 1.25).sum())
        return peak, above / n

    def hdr(self) -> bool:
        """The rule of color_space.is_scene_linear: a few overshooting pixels are not light."""
        return holds_light(self.total, self.near, self.far)


def measure(frames) -> Meter:
    m = Meter()
    for frame in frames:
        _c2c_check_interrupt()  # L9.525 Stop button
        m.add(frame)
    return m


def make_info(light: str, meter: Meter, view: str = "", weights: str = "") -> dict:
    """The label that travels with the picture. The pixels decide hdr; `light` can only say where the light comes from."""
    hdr = meter.hdr()
    return {"light": (light if light in LIGHTS else "unknown") if hdr else "none_above_white", "hdr": hdr, "peak": round(meter.peak, 4),
            "share_above_white": round(meter.above / max(1, meter.total), 8), "space": "linear Rec.709, 1.0 = diffuse white",
            "view": str(view or ""), "weights": os.path.basename(str(weights or "").replace("\\", "/"))}


def read_info(text) -> dict:
    """hdr_info from a wire or typed in: known keys only, short, file names without folders. Raises on anything else."""
    if not str(text or "").strip():
        return {}
    if len(str(text).encode("utf-8")) > INFO_MAX:
        raise ValueError(f"hdr_info is longer than {INFO_MAX} bytes: wire the hdr_info output of H3 Open Regen")
    try:
        raw = json.loads(str(text))
    except ValueError:
        raw = None
    if not isinstance(raw, dict):
        raise ValueError("hdr_info is not the JSON text H3 Open Regen writes: wire its hdr_info output, or leave it empty")
    info = {k: raw[k] for k in INFO_KEYS if isinstance(raw.get(k), (str, int, float, bool))}
    if info.get("light") not in LIGHTS:
        info.pop("light", None)
    if "weights" in info:
        info["weights"] = os.path.basename(str(info["weights"]).replace("\\", "/"))
    return info


def describe(info: dict) -> str:
    """The one sentence for reports. Only this calls a picture HDR."""
    if not info.get("hdr"):
        trace = f"only {100 * info['share_above_white']:.5f} % of the pixels are above white, too few to be light" \
            if info["share_above_white"] else LIGHTS["none_above_white"]
        return f"NOT HDR: {trace} (peak {info['peak']:.3g}x)"
    origin = LIGHTS.get(info.get("light"), "where the light comes from is not known (no hdr_info wired)")
    return (f"HDR: peak {info['peak']:.4g}x white, {100 * info['share_above_white']:.4f} % of the pixels above white; {origin}"
            + (f" ({info['weights']})" if info.get("weights") else ""))


# ------------------------------------------------------------------------------------------- SDR source: where it clipped
ACES_WHITE = 16.3                   # hdr_aces.undo_aces_view_exact: code 1.0
CLIP_START, CLIP_FULL = 0.957, 1.0  # an even area starts to count as clipped here, and counts fully here
WORK_SHORT = 540                    # short side the strength is worked out at
REAL_START, REAL_FULL = 0.975, 0.99  # a clip that never gets this bright in any area has nothing clipped: no light is added
SCALES = ((1 / 720, 0.25), (1 / 180, 0.35), (1 / 48, 0.40))     # blur as a share of the short side, weight
TIME_RADIUS, TIME_SIGMA, TIME_ALIKE = 6, 3.0, 0.03


def _area_to(x, short):
    k = min(1.0, short / min(x.shape[-2:]))
    return F.interpolate(x, size=(max(1, round(x.shape[-2] * k)), max(1, round(x.shape[-1] * k))), mode="area") if k < 1 else x


def clip_level(frames, view=VIEWS[0]) -> float:
    """0..1: does this clip reach white anywhere, in an area larger than a hot pixel? One number for the whole clip, so it can
    not flicker."""
    best = 0.0
    for frame in frames:
        _c2c_check_interrupt()  # L9.525 Stop button
        x = torch.nan_to_num(frame[..., :3].float().cpu(), nan=0.0, posinf=1.0, neginf=0.0)
        x = _area_to((x.amin(-1) if view == VIEWS[2] else x.amax(-1))[None, None], WORK_SHORT)
        near = ((x - REAL_START) / (REAL_FULL - REAL_START)).clamp(0.0, 1.0)
        best = max(best, float(_blur(near, max(1.0, min(x.shape[-2:]) / 360.0)).max()))
        if best >= 0.75:
            return 1.0
    return float(_smooth(torch.tensor((best - 0.25) / 0.5)))


class ClipStrength:
    """How clipped the SOURCE is, 0..1 for every pixel and frame, without any on/off decision.

    Codes from .914 to 1 count gradually. That is averaged over three distances, and only the part above one half counts:
    so an edge starts at 0 (no ring), one hot pixel does nothing, and a one-code wobble moves the strength a little. Then
    each frame is averaged with its neighbours in time (+-6 frames, centred: no lag), pixel by pixel and only as far as
    the source shows the same brightness there: a cut, a flash and a moving lamp do not match, so nothing smears.
    The regenerated picture must be bright there too (fades in from .7 to .9), and the clip must reach white somewhere
    (`clip_level`): in a clip that never does, the strength is 0 everywhere.
    Most clipped channel: a flame is clipped in red long before green and blue. ACES view: least clipped channel, because
    that view mixes the channels and the others still tell the light."""

    def __init__(self, images, source, view=VIEWS[0]):
        self.images, self.source, self.aces = images, source, view == VIEWS[2]
        self.n, h, w = images.shape[:3]
        self.full = (h, w)
        k = min(1.0, WORK_SHORT / min(h, w))
        self.size = (max(1, round(h * k)), max(1, round(w * k)))
        self.raw = {}
        self.level = clip_level((source(i) for i in range(self.n)), view)

    def _one(self, i):
        if i not in self.raw:
            self.raw = {j: v for j, v in self.raw.items() if abs(j - i) <= 2 * TIME_RADIUS}
            src = torch.nan_to_num(self.source(i)[..., :3].float().cpu(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            base = torch.nan_to_num(self.images[i][..., :3].float().cpu(), nan=0.0, posinf=1.0, neginf=0.0)
            x = torch.stack([src.amax(-1), src.amin(-1), base.amax(-1)])[None]
            if src.shape[:2] != self.size:
                x = F.interpolate(x, size=self.size, mode="area")
            gate = _smooth((x[:, 2:] - 0.7) / 0.2)
            low = 2 * CLIP_START - CLIP_FULL
            near = ((x[:, :2] - low) / (CLIP_FULL - low)).clamp(0.0, 1.0) * gate
            short = min(self.size)
            deep = sum(k * _smooth(2.0 * _blur(near, max(0.5, r * short)) - 1.0) for r, k in SCALES)
            self.raw[i] = deep[0], _blur(x[:, :1], max(0.5, short / 360.0))[0]
        return self.raw[i]

    def at(self, i):
        """(strength, strength counting only pixels clipped in all channels), both [H, W] at the output size."""
        if self.level <= 0:
            none = torch.zeros(self.full)
            return none, none
        mine = self._one(i)[1]
        num = den = 0.0
        for j in range(max(0, i - TIME_RADIUS), min(self.n, i + TIME_RADIUS + 1)):
            _c2c_check_interrupt()  # L9.525 Stop button
            deep, look = self._one(j)
            k = math.exp(-0.5 * ((j - i) / TIME_SIGMA) ** 2) * torch.exp(-((look - mine) / TIME_ALIKE) ** 2)
            num, den = num + k * deep, den + k
        s = (num / den)[None] * self.level
        if self.size != self.full:
            s = F.interpolate(s, size=self.full, mode="bilinear", align_corners=False)
        return (s[0, 1], s[0, 1]) if self.aces else (s[0, 0], s[0, 1])


def _still(base, source, view):
    """Strength of a single frame (no neighbours)."""
    return ClipStrength(base[None], lambda i: source, view).at(0)


def lift_clipped(base: torch.Tensor, source: torch.Tensor, strength=None, view: str = VIEWS[0]):
    """(base code with the channels that were clipped in the source raised to 1.0 by the strength, strength [H, W])."""
    strength = _still(base, source, view)[0] if strength is None else strength
    code = torch.nan_to_num(base[..., :3].float().cpu(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    src = torch.nan_to_num(source[..., :3].float().cpu(), nan=0.0, posinf=1.0, neginf=0.0)
    return code + (1.0 - code) * strength[..., None] * _smooth((src - 0.90) / 0.08), strength


def extra_stops(view: str, max_stops: float) -> float:
    """Stops to add in clipped areas so that white ends at 2^max_stops. The ACES view already gives 16.3x for white."""
    return max(0.0, float(max_stops) - (math.log2(ACES_WHITE) if view == VIEWS[2] else 0.0))


def view_light(code: torch.Tensor, view: str) -> torch.Tensor:
    """[H, W, 3] SDR code -> linear Rec.709 light, the exact inverse of the view."""
    if view != VIEWS[2]:
        return display_light(code, view)
    return torch.from_numpy(HA.undo_aces_view_exact(code.numpy(), check=_c2c_check_interrupt)[0])


def expand_clipped(base: torch.Tensor, source: torch.Tensor, view: str, max_stops: float, strength=None) -> torch.Tensor:
    """Light without weights: the view undone, then clipped areas grow from their edge inward. One factor for R, G and B
    (hue kept). Where nothing was clipped nothing is added. strength: ClipStrength.at(i)[0]; without it one still frame."""
    code, deep = lift_clipped(base, source, strength, view)
    light = view_light(code, view)
    ev = extra_stops(view, max_stops)
    return light if ev <= 0 else light * torch.exp2(ev * deep)[..., None]


# ----------------------------------------------------------------------------------------- HDR source: follow the plate
GUARD = 0.02                        # below this a ratio of two lights says nothing


def follow_plate(out: torch.Tensor, plate: torch.Tensor, inside=None) -> torch.Tensor:
    """Broad light of `out` [H, W, 3] pulled to the plate [h, w, 3] (same framing), only where both show the same shapes and
    at most one stop. Fine detail is never taken from the plate; negative values stay as they are.
    inside: (y0, y1, x0, x1) of the picture as shares of the frame (padding does not count)."""
    h, w = out.shape[:2]
    k = min(1.0, 270.0 / min(h, w))
    size = (max(8, round(h * k)), max(8, round(w * k)))

    def small(x):
        y = torch.nan_to_num(x[..., :3].float(), nan=0.0, posinf=16384.0, neginf=0.0).clamp_min(0.0)
        y = (y * y.new_tensor([0.2126, 0.7152, 0.0722])).sum(-1)[None, None]
        up = y.shape[-2] < size[0] or y.shape[-1] < size[1]
        return F.interpolate(y, size=size, mode="bilinear", align_corners=False) if up else \
            F.interpolate(y, size=size, mode="area")

    d, p = small(out), small(plate)
    ok = ((d > GUARD) & (p > GUARD)).float()
    if inside is not None:
        box = torch.zeros_like(ok)
        box[..., round(inside[0] * size[0]):round(inside[1] * size[0]), round(inside[2] * size[1]):round(inside[3] * size[1])] = 1
        ok = ok * box
    if not bool(ok.any()):
        return out
    ld, lp = torch.log2(d.clamp_min(GUARD)), torch.log2(p.clamp_min(GUARD))
    sigma = max(1.0, min(size) / 60.0)
    share = _blur(ok, sigma).clamp_min(0.0)
    mean = lambda x: _blur(x * ok, sigma) / share.clamp_min(1e-3)
    md, mp = mean(ld), mean(lp)
    cov, vd, vp = mean(ld * lp) - md * mp, mean(ld * ld) - md * md, mean(lp * lp) - mp * mp
    same = (cov + 0.01) / ((vd.clamp_min(0.0) + 0.01) * (vp.clamp_min(0.0) + 0.01)).sqrt()      # a flat area counts as the same
    ev = (mp - md).clamp(-1.0, 1.0) * _smooth((same - 0.3) / 0.6) * _smooth(share / 0.5)
    ev = F.interpolate(ev, size=(h, w), mode="bilinear", align_corners=False)[0, 0, ..., None].to(out.device)
    rgb = out[..., :3]
    return torch.where(rgb > 0, rgb * torch.exp2(ev), rgb)
