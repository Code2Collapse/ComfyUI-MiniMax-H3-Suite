"""MiniMax H3 HDR - inference and I/O nodes (owner order A29, 2026-11-16; design docs/hdr/A29_DESIGN.md section 4 in the
C2C workspace). Working space: scene-linear Rec.709, 1.0 = diffuse white. Encoding: diffhdr_log_16384.

Every formula comes from mmx_utils/hdr_math.py (the single source of truth); files go through mmx_utils/hdr_a29_io.py.
Linear light is never clamped to 1 after Log Decode: only the log signal (Log Encode / Save Log 16-bit) is held to
0..1, half-float EXR saturates at 65504 (the format's maximum) and HDR10 at 10000 nits (PQ's maximum) - both counted
in the report.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import sys
import uuid
from pathlib import Path

import numpy as np
import torch
from comfy_api.latest import io, ui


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

from mmx_utils import hdr_a29_io as HIO  # noqa: E402
from mmx_utils import hdr_aces as HA  # noqa: E402
from mmx_utils import hdr_flow as HF  # noqa: E402
from mmx_utils import hdr_math as HM  # noqa: E402
from mmx_utils import hdr_match as HX  # noqa: E402
from mmx_utils.hdr_model_light import model_light_join  # noqa: E402
from mmx_utils import hdr_tonemap_preview as _TMP  # noqa: E402

_TMP.register_routes()      # POST /c2c/hdr/tonemap_preview (local only); no-op without a server

LOG = logging.getLogger("MiniMaxSuite.hdr_a29")
CATEGORY = "MiniMax H3/HDR"
GAMUT_NAMES = list(HM.GAMUTS)
NO_ENCODE = "none (already log)"
DEFAULT_TEMPLATE = (
    "Convert <Video 1> into a log-encoded HDR version of the same video. Keep well-exposed areas exactly as they are "
    "and rebuild blown highlights and crushed shadows with true scene radiance, natural saturated colors and soft "
    "highlight roll-off.\n\n"
    "Scene description: {scene}. Brightest sources: {lighting}. Darkest areas: {camera}."
)
PREVIEW_MAX_FRAMES = 16


# ---------------------------------------------------------------------------------------------------------- helpers
def _img(x, what="image") -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise ValueError(f"{what}: connect an IMAGE")
    if x.ndim == 3:
        x = x[None]
    if x.ndim != 4 or x.shape[-1] < 3 or x.shape[0] == 0:
        raise ValueError(f"{what}: expected IMAGE [frames, H, W, 3], got shape {tuple(x.shape)}")
    return x[..., :3].float()


def _stats(x: torch.Tensor) -> str:
    return f"min {float(x.min()):.4g}, max {float(x.max()):.4g}x white, {float((x > 1).float().mean()) * 100:.2f} % above 1"


def _out_root() -> str:
    import folder_paths
    return os.path.abspath(folder_paths.get_output_directory())


def _split_prefix(prefix: str) -> tuple[str, str]:
    """(subfolder, name) of a save prefix, refused when it leaves the output folder."""
    raw = str(prefix or "").replace("\\", "/").strip()
    p = raw.strip("/")
    if not p:
        raise ValueError("filename_prefix is empty: give a name such as 'hdr/exr/shot010'")
    if raw.startswith("/") or os.path.isabs(p) or re.match(r"^[A-Za-z]:", p) or any(part == ".." for part in p.split("/")):
        raise ValueError(f"filename_prefix '{prefix}' must stay inside ComfyUI's output folder (no absolute path, no '..')")
    sub, _, name = p.rpartition("/")
    if not re.match(r"^[\w.\- ]+$", name):
        raise ValueError(f"filename_prefix name '{name}' may hold letters, digits, space, '.', '-' and '_' only")
    return sub, name


def _new_target(prefix: str, ext: str | None = None) -> tuple[str, str]:
    """(path, name): a NEW folder <output>/<sub>/<name>_NNNNN/ (sequences) or file <output>/<sub>/<name>_NNNNN<ext>."""
    sub, name = _split_prefix(prefix)
    root = _out_root()
    base = os.path.abspath(os.path.join(root, sub))
    if os.path.commonpath([root, base]) != root:
        raise ValueError(f"filename_prefix '{prefix}' leaves the output folder")
    os.makedirs(base, exist_ok=True)
    for n in range(1, 100000):
        cand = os.path.join(base, f"{name}_{n:05d}" + (ext or ""))
        if not os.path.exists(cand):
            if ext is None:
                os.makedirs(cand)
            return cand, name
    raise RuntimeError(f"no free counter left for {prefix}")


def _rel(path: str) -> str:
    try:
        return "output/" + os.path.relpath(path, _out_root()).replace("\\", "/")
    except ValueError:
        return path


def _natural(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


# ---------------------------------------------------------------------------------------------------- 1 encode/decode
class MiniMaxH3_HDRLogEncode(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_HDRLogEncode",
            has_intermediate_output=True,  # L9.290: core resends this ui when the node is served from cache
            display_name="H3 HDR · Log Encode",
            category=CATEGORY,
            description=("Scene-linear HDR (1.0 = diffuse white) -> log code values 0..1 that H3's VAE can carry. "
                         "Default diffhdr_log_16384 (DiffHDR log-gamma 2.2, holds up to 16384x white)."),
            search_aliases=["hdr log encode", "linear to log", "diffhdr encode"],
            inputs=[
                io.Image.Input("image", tooltip="Scene-linear Rec.709 frames; values above 1 are kept up to the curve's maximum."),
                io.Combo.Input("encoding", options=HM.SUITE_ENCODINGS, default=HM.DEFAULT_ENCODING,
                               tooltip="Log curve. diffhdr_log_16384 is the A29 standard (training and inference must match)."),
            ],
            outputs=[io.Image.Output("image", tooltip="Log code values 0..1 (IMAGE, one frame per input frame); linear "
                                                      "values above the curve maximum are held at 1. Feed to VAE Encode "
                                                      "or Save Log 16-bit.")],
        )

    @classmethod
    def execute(cls, image, encoding=HM.DEFAULT_ENCODING) -> io.NodeOutput:
        lin = _img(image)
        code = HM.encode(lin, encoding)
        over = float((lin > HM.enc_max(encoding)).any(-1).float().mean()) * 100
        under = float((lin < 0).any(-1).float().mean()) * 100
        text = f"{encoding}: {lin.shape[0]} frames; input {_stats(lin)}; {over:.3f} % of pixels above the curve maximum " \
               f"({HM.enc_max(encoding):.4g}x) were held at it"
        if under > 0:
            text += f"; {under:.3f} % of pixels had a value below 0 (footroom / out of gamut), held at 0"
        return io.NodeOutput(code.contiguous(), ui={"text": [text]})


class MiniMaxH3_HDRLogDecode(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_HDRLogDecode",
            has_intermediate_output=True,  # L9.290: core resends this ui when the node is served from cache
            display_name="H3 HDR · Log Decode",
            category=CATEGORY,
            description=("Log code values (the H3 VAE decode of a log-HDR generation) -> scene-linear HDR, 1.0 = diffuse "
                         "white. The output is NOT clamped: values above 1 are the HDR highlights."),
            search_aliases=["hdr log decode", "log to linear", "diffhdr decode"],
            inputs=[
                io.Image.Input("image", tooltip="Log code values 0..1 (VAE Decode output of the HDR LoRA path)."),
                io.Combo.Input("encoding", options=HM.SUITE_ENCODINGS, default=HM.DEFAULT_ENCODING,
                               tooltip="The curve the LoRA was trained with (A29: diffhdr_log_16384)."),
            ],
            outputs=[io.Image.Output("image", tooltip="Scene-linear Rec.709 HDR (IMAGE, 1.0 = diffuse white), NOT "
                                                      "clamped: values above 1 are highlights. Next: Bias Correct, "
                                                      "Gain Map Join or a Save node.")],
            hidden=[io.Hidden.unique_id],   # L9.594: makes the viewer's "node:<id>" cache entry below reachable
        )

    @classmethod
    def execute(cls, image, encoding=HM.DEFAULT_ENCODING) -> io.NodeOutput:
        lin = HM.decode(_img(image), encoding).contiguous()
        try:
            from mmx_utils.hdr_tonemap_preview import put_cache as _put_hdr
            _put_hdr("latest", lin[:1])
            uid = getattr(getattr(cls, "hidden", None), "unique_id", None)
            if uid:
                _put_hdr(f"node:{uid}", lin[:1])
        except Exception:
            pass
        return io.NodeOutput(lin, ui={"text": [f"{encoding} -> linear: {_stats(lin)} (not clamped)"]})


# ---------------------------------------------------------------------------------------------------- 2 bias correct
class MiniMaxH3_HDRBiasCorrect(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_HDRBiasCorrect",
            has_intermediate_output=True,  # L9.290: core resends this ui when the node is served from cache
            display_name="H3 HDR · Bias Correct",
            category=CATEGORY,
            description=("Undoes the H3 VAE's known exposure bias: every pixel is multiplied by 2^(-bias(luma) x strength), "
                         "the bias looked up in an editable 'luma: stops' table (log-luma interpolation). Luminance only: "
                         "colour ratios are unchanged. Default table = the owner's sheet, diffhdr_log_16384 column."),
            search_aliases=["hdr bias correct", "vae bias", "exposure bias"],
            inputs=[
                io.Image.Input("image", tooltip="Scene-linear HDR after Log Decode."),
                io.String.Input("table", default=HM.DEFAULT_BIAS_TABLE, multiline=True,
                                tooltip="One 'luma: stops' line per point (luma linear, 1.0 = diffuse white; stops the "
                                        "VAE ADDS, negative = it darkens). '#' starts a comment. Flat outside the table."),
                io.Float.Input("strength", default=1.0, min=0.0, max=2.0, step=0.01,
                               tooltip="1 = apply the table as written, 0 = off."),
                io.Combo.Input("bias_preset",
                               options=["custom_table", "real_video_vae (recommended)", "synthetic_1frame_fp32 (legacy)"],
                               default="custom_table", optional=True,
                               tooltip="custom_table: use `table` above (backwards compatible). "
                                       "real_video_vae: removes +0.42 EV lifted shadow fog measured on real 22-frame H3 Video VAE."),
            ],
            outputs=[io.Image.Output("image", tooltip="Scene-linear HDR, each pixel scaled by 2^(-bias(luma) x "
                                                      "strength); colour ratios unchanged, not clamped."),
                     io.String.Output("report", tooltip="Text: parsed table points, strength, mean correction in "
                                                        "stops and min/max/% above 1 of the output.")],
        )

    @classmethod
    def execute(cls, image, table=HM.DEFAULT_BIAS_TABLE, strength=1.0, bias_preset="custom_table") -> io.NodeOutput:
        lin = _img(image)
        eff_table = table
        if bias_preset == "real_video_vae (recommended)":
            eff_table = HM.MEASURED_H3_VIDEO_VAE_BIAS_TABLE
        elif bias_preset == "synthetic_1frame_fp32 (legacy)":
            eff_table = HM.DEFAULT_BIAS_TABLE
        pts = HM.parse_bias_table(eff_table)
        out = HM.bias_correct(lin, pts, strength).contiguous()
        gain = HM.luma709(out).clamp_min(1e-8) / HM.luma709(lin).clamp_min(1e-8)
        valid = HM.luma709(lin) > 1e-6
        mean_stops = float(torch.log2(gain[valid]).mean()) if bool(valid.any()) else 0.0
        report = (f"bias table: {len(pts)} points ({', '.join(f'{a:g}: {b:+g}' for a, b in pts)}), strength {strength:g}; "
                  f"mean correction {mean_stops:+.3f} stops; output {_stats(out)}")
        return io.NodeOutput(out, report, ui={"text": [report]})


# ----------------------------------------------------------------------------------------------------- 3 gamut
class MiniMaxH3_HDRGamutConvert(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_HDRGamutConvert",
            has_intermediate_output=True,  # L9.290: core resends this ui when the node is served from cache
            display_name="H3 HDR · Gamut Convert",
            category=CATEGORY,
            description="Linear RGB 3x3 matrix between Rec.709, Rec.2020 and ACEScg (AP1). No clamp: out-of-gamut values stay.",
            search_aliases=["hdr gamut", "rec2020", "acescg", "primaries"],
            inputs=[
                io.Image.Input("image", tooltip="Scene-linear frames (not log codes)."),
                io.Combo.Input("source", options=GAMUT_NAMES, default="rec709", tooltip="Primaries of the input."),
                io.Combo.Input("target", options=GAMUT_NAMES, default="rec2020", tooltip="Primaries of the output."),
            ],
            outputs=[io.Image.Output("image", tooltip="Linear RGB in the target primaries (3x3 matrix applied); not "
                                                      "clamped, so out-of-gamut negatives and values above 1 stay.")],
        )

    @classmethod
    def execute(cls, image, source="rec709", target="rec2020") -> io.NodeOutput:
        out = HM.gamut_convert(_img(image), source, target).contiguous()
        return io.NodeOutput(out, ui={"text": [f"{HM.GAMUTS[source]} -> {HM.GAMUTS[target]}"]})


# ----------------------------------------------------------------------------------------------------- 4 clip mask
def _grow_feather(m: torch.Tensor, grow: int, feather: int) -> torch.Tensor:
    x = m[:, None]
    if grow > 0:
        x = torch.nn.functional.max_pool2d(x, 2 * grow + 1, 1, grow)
    if feather > 0:
        x = torch.nn.functional.avg_pool2d(x, 2 * feather + 1, 1, feather, count_include_pad=False)
    return x[:, 0].clamp(0.0, 1.0)


class MiniMaxH3_HDRClipMask(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_HDRClipMask",
            has_intermediate_output=True,  # L9.290: core resends this ui when the node is served from cache
            display_name="H3 HDR · Clip Mask",
            category=CATEGORY,
            description=("Where the SDR source is clipped: over = any channel at or above 'over'; under = luma at or below "
                         "'under'. Optional grow (dilate) and feather (soft edge) in pixels."),
            search_aliases=["hdr clip mask", "overexposed mask", "blown highlights", "crushed shadows"],
            inputs=[
                io.Image.Input("image", tooltip="The SDR picture (0..1 sRGB code values)."),
                io.Float.Input("over", default=0.98, min=0.0, max=1.0, step=0.001,
                               tooltip="Over-exposed when any channel is at or above this code value."),
                io.Float.Input("under", default=0.02, min=0.0, max=1.0, step=0.001,
                               tooltip="Under-exposed when the luma of the code values is at or below this."),
                io.Int.Input("grow", default=0, min=0, max=256, tooltip="Dilate both masks by this many pixels."),
                io.Int.Input("feather", default=0, min=0, max=256, tooltip="Soften the edges over this many pixels."),
            ],
            outputs=[io.Mask.Output("over_mask", tooltip="MASK, 1 = over-exposed (any channel >= 'over'), after grow "
                                                         "and feather; one mask per frame."),
                     io.Mask.Output("under_mask", tooltip="MASK, 1 = under-exposed (Rec.709 luma of the code values "
                                                          "<= 'under'), after grow and feather; one mask per frame.")],
        )

    @classmethod
    def execute(cls, image, over=0.98, under=0.02, grow=0, feather=0) -> io.NodeOutput:
        o, u = HM.clip_masks(_img(image), over, under)
        o, u = _grow_feather(o, int(grow), int(feather)), _grow_feather(u, int(grow), int(feather))
        text = f"over {float(o.mean()) * 100:.2f} % / under {float(u.mean()) * 100:.2f} % of the area"
        return io.NodeOutput(o, u, ui={"text": [text]})


# -------------------------------------------------------------------------------------------------- 5 gain-map join
def gain_map_join(draft_hdr, regen, eps=1e-3, radius=4, guide_eps=1e-3):
    d, r = _img(draft_hdr, "draft_hdr"), _img(regen, "regen")
    if d.shape[0] != r.shape[0]:
        raise ValueError(f"frame counts differ: draft HDR {d.shape[0]}, Regenerate output {r.shape[0]} - trim them to "
                         "the same frames first (Regenerate Finish frame_count)")
    if r.shape[1] < d.shape[1] or r.shape[2] < d.shape[2]:
        raise ValueError(f"the Regenerate output ({r.shape[2]}x{r.shape[1]}) is smaller than the draft HDR "
                         f"({d.shape[2]}x{d.shape[1]}): connect the 4K output to 'regen'")
    frames, first = [], ""
    with torch.no_grad():
        for i in range(d.shape[0]):
            _c2c_interrupt_check()  # L9.525 Stop button
            o, rep = HM.gain_map_join(d[i:i + 1], r[i:i + 1], float(eps), int(radius), float(guide_eps))
            frames.append(o)
            first = first or rep
    out = torch.cat(frames).contiguous()
    return out, f"{first}\n{out.shape[0]} frames; output {_stats(out)}"


HYBRID_MODES = ["full_gain", "masked_luminance_only", "masked_full_color", "dual_end_32bit_creative",
                "model_light", "model_light_plate_colour", "match_sdr_scene", "match_sdr_display"]


def _gauss_blur(m: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of [B, 1, H, W] (reflect padding, radius ceil(3 sigma))."""
    if sigma <= 0:
        return m
    r = max(1, int(np.ceil(3.0 * sigma)))
    r = min(r, max(1, min(m.shape[-2], m.shape[-1]) - 1))
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=m.device)
    k = torch.exp(-0.5 * (x / float(sigma)) ** 2)
    k = k / k.sum()
    # reflect needs pad < dim; a 1 px side cannot reflect, so it falls back to replicate (Priority A fix, L9.543)
    pad_w = "reflect" if m.shape[-1] > r else "replicate"
    pad_h = "reflect" if m.shape[-2] > r else "replicate"
    m = torch.nn.functional.pad(m, (r, r, 0, 0), mode=pad_w)
    m = torch.nn.functional.conv2d(m, k.view(1, 1, 1, -1))
    m = torch.nn.functional.pad(m, (0, 0, r, r), mode=pad_h)
    return torch.nn.functional.conv2d(m, k.view(1, 1, -1, 1))


def hybrid_mask(gen_lin, regen_srgb, threshold=2.0, grow_px=6, blur_sigma=10.0, sdr_clip=False, clip_over=0.98):
    """[B, H, W] soft mask: 1 where the gain-joined HDR luma is above 'threshold' (linear, 1.0 = white), optionally
    OR the SDR clip (any regen channel >= clip_over); dilated by grow_px, Gaussian-blurred by blur_sigma."""
    m = (HM.luma709(gen_lin) > float(threshold)).float()
    if sdr_clip:
        m = torch.maximum(m, (regen_srgb[..., :3].float() >= float(clip_over)).any(-1).float())
    x = m[:, None]
    g = int(grow_px)
    if g > 0:
        x = torch.nn.functional.max_pool2d(x, 2 * g + 1, 1, g)
    x = _gauss_blur(x, float(blur_sigma))
    return x[:, 0].clamp(0.0, 1.0)


def hybrid_composite(gen_lin, regen_srgb, mode, mask):
    """Blend the gain-joined HDR into the linear Regenerate base inside 'mask'. masked_luminance_only: inside the mask
    base * (L_gen / max(L_base, 1e-5)) - the base colour with the generated light (unclamped float32);
    masked_full_color: the generated RGB itself."""
    base = HM.srgb_to_linear(regen_srgb[..., :3].float())
    if mode == "masked_luminance_only":
        ratio = HM.luma709(gen_lin) / HM.luma709(base).clamp_min(1e-5)
        inside = base * ratio[..., None]
    elif mode == "masked_full_color":
        inside = gen_lin
    else:
        raise ValueError(f"unknown hybrid_mode {mode!r}; choose one of {HYBRID_MODES}")
    m = mask[..., None]
    return (base * (1.0 - m) + inside * m).float()


HALF_MAX = 65504.0
HALF_MIN_NORMAL = 2.0 ** -14


def _dither_chunk(x, tri):
    mag = x.abs().clamp_min(HALF_MIN_NORMAL)
    step = torch.exp2(torch.floor(torch.log2(mag)) - 10.0)
    y = torch.where(x == 0, x, x + tri * step)
    # below the smallest normal half the noise is larger than the value (it could flip the sign of light) and at
    # the top it could push past HALF_MAX: those values are left undithered (L9.543 LOW fix)
    keep = (x.abs() < HALF_MIN_NORMAL) | ((y.abs() > HALF_MAX) & (x.abs() <= HALF_MAX))
    res = torch.where(keep, x, y)
    return torch.where(x >= 0, res.clamp_min(0.0), res)


def tpdf_dither16(x: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Triangular (TPDF) anti-banding noise of +/-1 half-float step (10-bit mantissa) at each value's magnitude;
    deterministic for a given seed. Zero stays zero. Runs one frame (dim 0 slice) at a time so peak RAM stays near
    one frame of temporaries; the noise is bit-identical to drawing rand(x.shape) twice from one seeded CPU
    generator (the 2nd generator is advanced past the 1st draw in the same frame-sized pieces)."""
    out = torch.empty(x.shape, dtype=torch.promote_types(x.dtype, torch.float32), device=x.device)
    if x.numel() == 0:
        return out
    rows = x.reshape(x.shape[0], -1) if x.ndim > 1 else x.reshape(1, -1)
    flat = out.view(rows.shape)
    g_a = torch.Generator(device="cpu").manual_seed(int(seed))
    g_b = torch.Generator(device="cpu").manual_seed(int(seed))
    n = rows.shape[1]
    for _ in range(rows.shape[0]):
        _c2c_interrupt_check()  # L9.525 Stop button
        torch.rand(n, generator=g_b)       # skip the first draw (same piece sizes = same stream)
    for i in range(rows.shape[0]):
        _c2c_interrupt_check()  # L9.525 Stop button
        tri = (torch.rand(n, generator=g_a) - torch.rand(n, generator=g_b)).to(x.device, torch.float32)
        flat[i] = _dither_chunk(rows[i], tri)
    return out


class MiniMaxH3_HDRGainMapJoin(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_HDRGainMapJoin",
            has_intermediate_output=True,  # L9.290: core resends this ui when the node is served from cache
            display_name="H3 HDR · Gain Map Join",
            category=CATEGORY,
            description=("Draft-resolution linear HDR + the Regenerate 4K SDR output -> 4K linear HDR: gain = hdr / "
                         "max(downscale(regen_linear), eps), upsampled to 4K with a guided filter on the 4K luma, times "
                         "the 4K linear picture. Detail from Regenerate, light from the HDR draft. Not clamped."),
            search_aliases=["hdr gain map", "hdr 4k join", "regenerate hdr"],
            inputs=[
                io.Image.Input("draft_hdr", tooltip="Linear HDR at draft size (Log Decode / Bias Correct output)."),
                io.Image.Input("regen", tooltip="Regenerate STD 4K output of the SAME SDR clip (sRGB 0..1), same frames."),
                io.Float.Input("eps", default=1e-3, min=1e-6, max=1.0, step=1e-4,
                               tooltip="Floor of the linear Regenerate picture in the gain division (protects black)."),
                io.Int.Input("radius", default=4, min=1, max=64,
                             tooltip="Guided-filter window radius at draft resolution: larger = smoother gain."),
                io.Float.Input("guide_eps", default=1e-3, min=1e-6, max=1.0, step=1e-4,
                               tooltip="Guided-filter regularisation: larger = less edge-following."),
                # L9.540 Priority A (owner 2026-12-14) - appended; defaults give the old output bit for bit
                io.Combo.Input("hybrid_mode", options=HYBRID_MODES, default="full_gain", optional=True,
                               tooltip="full_gain: the whole frame from the gain map (old behaviour). "
                                       "masked_luminance_only: only inside the highlight mask, the Regenerate colour "
                                       "times L_gen / L_base (keeps the base hue, unclamped). masked_full_color: "
                                       "inside the mask the gain-joined RGB. model_light: light AND colour come from "
                                       "the HDR draft wherever the SDR picture is close to clipping, matched to the "
                                       "picture's exposure; everything else stays the picture. Best for fire, sky and "
                                       "lamps; uses only highlight_headroom_stops and dither. "
                                       "model_light_plate_colour: shape and colour of the flame, lamp or sky stay the "
                                       "picture's; the draft gives only the extra brightness. Choose it when model_light "
                                       "turns fire red or leaves dark holes in it. "
                                       "match_sdr_scene: exact light of the SDR picture: viewed through sdr_view again "
                                       "it is the same picture; the draft adds light only where the picture is clipped "
                                       "(see clip_level). For compositing and EXR. match_sdr_display: for an HDR "
                                       "screen: same nits as the SDR screen up to highlight_knee, only highlights "
                                       "above it get brighter. For Save HDR10."),
                io.Float.Input("mask_threshold", default=2.0, min=0.5, max=6.0, step=0.05, optional=True,
                               tooltip="Masked modes: the mask covers gain-joined luma above this (linear, 1.0 = "
                                       "diffuse white)."),
                io.Int.Input("mask_grow_px", default=6, min=0, max=256, optional=True,
                             tooltip="Masked modes: dilate the mask by this many pixels."),
                io.Float.Input("mask_blur_sigma", default=10.0, min=0.0, max=128.0, step=0.5, optional=True,
                               tooltip="Masked modes: Gaussian blur sigma (pixels) of the mask edge."),
                io.Boolean.Input("sdr_clip_mask", default=False, optional=True,
                                 tooltip="Masked modes: also include where the Regenerate SDR is clipped (any "
                                         "channel >= 0.98)."),
                io.Boolean.Input("dither", default=False, optional=True,
                                 tooltip="Add triangular (TPDF) anti-banding noise of one half-float (16-bit) step; "
                                         "deterministic. Off = no noise."),
                # 32-bit Dual-End Creative HDR controls (active when hybrid_mode='dual_end_32bit_creative'; appended last)
                io.Float.Input("black_floor_clean", default=0.55, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="dual_end_32bit_creative: removes H3 Video VAE lifted-black fog and dark chroma "
                                       "cast cleanly down to true 0.0 black without crushing shadow detail."),
                io.Float.Input("shadow_blend_knee", default=0.04, min=0.002, max=0.25, step=0.005, optional=True,
                               tooltip="dual_end_32bit_creative: linear luma below which crushed/banded SDR blacks "
                                       "transition smoothly into 32-bit reconstructed shadow detail."),
                io.Float.Input("highlight_headroom_stops", default=0.0, min=-2.0, max=4.0, step=0.1, optional=True,
                               tooltip="dual_end_32bit_creative, both model_light modes and match_sdr_scene: creative highlight expansion (+EV) above "
                                       "1.0x diffuse white (leaves midtones untouched)."),
                io.Float.Input("highlight_color_purity", default=0.35, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="dual_end_32bit_creative: restores rich hue saturation inside >1.0x super-white "
                                       "highlights (fire, neon, sunset, speculars) instead of washing to chalky white."),
                io.Float.Input("shadow_depth", default=1.0, min=0.5, max=2.0, step=0.05, optional=True,
                               tooltip="dual_end_32bit_creative: 32-bit deep shadow roll-off gamma (>1 deepens rich "
                                       "blacks, <1 lifts deep shadow detail cleanly)."),
                io.Image.Input("source", optional=True,
                               tooltip="model_light modes only: the original camera clip the edited picture was made from, same "
                                       "frames and framing. Where both show the same thing the result takes the source's "
                                       "colour, light and pixels, so compression blocks and colour shifts of the edited "
                                       "clip are gone; only the new part (hair, face) comes from the picture. Same size "
                                       "as the picture = pixels too; another size = colour and light only."),
                # 2027-01-01 SDR match (owner: "pin to pin") - appended; used only by the two match_sdr modes
                io.Combo.Input("sdr_view", options=HX.VIEWS, default=HX.VIEWS[0], optional=True,
                               tooltip="match_sdr modes: how the SDR picture was made. sRGB for most clips; BT.1886 for "
                                       "broadcast Rec.709 masters; ACES for clips written by Nuke with 'Output - Rec.709' "
                                       "(then leave undo_aces_view off in Save EXR)."),
                io.Combo.Input("highlight_detail", options=HX.DETAIL, default=HX.DETAIL[0], optional=True,
                               tooltip="match_sdr modes: 'inside clipped areas' takes lost highlight light from draft_hdr, "
                                       "and nothing else. 'off' ignores draft_hdr: with no HDR render, connect the SDR "
                                       "clip to both image inputs."),
                io.Float.Input("clip_level", default=0.985, min=0.8, max=1.0, step=0.001, optional=True,
                               tooltip="match_sdr modes: a channel at or above this SDR value counts as clipped and may get "
                                       "light from draft_hdr; it then comes back as full white (0.985: at most 3 codes of 255 "
                                       "brighter). 1.0 = every pixel comes back exactly. Lower it when compression left "
                                       "blown areas slightly below white and they stay flat."),
                io.Boolean.Input("smooth_steps", default=True, optional=True,
                                 tooltip="match_sdr modes: removes 8- and 10-bit banding, always by less than half a code "
                                         "value, so the match still holds. Off = every pixel exactly as it came in."),
                io.Float.Input("highlight_knee", default=0.5, min=0.0, max=0.95, step=0.01, optional=True,
                               tooltip="match_sdr_display: highlights grow above this share of SDR white (luminance, not "
                                       "code value: 0.5 = half the nits). Everything darker keeps its nits, also strong "
                                       "colours: pure red has 21 % of white's nits, so lower this to brighten neon and fire."),
                io.Float.Input("sdr_white_nits", default=100.0, min=50.0, max=1000.0, step=1.0, optional=True,
                               tooltip="match_sdr_display: brightness of white on the SDR screen you match (100 = grading "
                                       "monitor). Set paper_white_nits in Save HDR10 Video to the same number."),
                io.Float.Input("peak_nits", default=1000.0, min=100.0, max=10000.0, step=10.0, optional=True,
                               tooltip="match_sdr_display: brightest light in the result. With highlight_detail on, white "
                                       "gets half of the way in stops (316 of 1000 nits) and the draft's highlights use the rest."),
            ],
            outputs=[io.Image.Output("image", tooltip="Linear HDR at the 'regen' resolution (sRGB-decoded regen x "
                                                      "upsampled gain), one frame per input frame; not clamped. Save "
                                                      "with Save EXR Sequence or Save HDR10."),
                     io.String.Output("report", tooltip="Text: draft and regen sizes, gain range, frame count and "
                                                        "output min/max/% above 1.")],
            hidden=[io.Hidden.unique_id],   # L9.594: makes the viewer's "node:<id>" cache entry below reachable
        )

    @classmethod
    def execute(cls, draft_hdr, regen, eps=1e-3, radius=4, guide_eps=1e-3, hybrid_mode="full_gain",
                mask_threshold=2.0, mask_grow_px=6, mask_blur_sigma=10.0, sdr_clip_mask=False,
                dither=False, black_floor_clean=0.55, shadow_blend_knee=0.04,
                highlight_headroom_stops=0.0, highlight_color_purity=0.35, shadow_depth=1.0, source=None,
                sdr_view=HX.VIEWS[0], highlight_detail=HX.DETAIL[0], clip_level=0.985, smooth_steps=True,
                highlight_knee=0.5, sdr_white_nits=100.0, peak_nits=1000.0) -> io.NodeOutput:
        mode = hybrid_mode or "full_gain"
        if source is not None and mode not in ("model_light", "model_light_plate_colour"):
            raise ValueError(f"'source' works only with hybrid_mode 'model_light' (now {mode!r}). Choose model_light, or "
                             "disconnect 'source'.")
        if mode in ("match_sdr_scene", "match_sdr_display"):
            r = _img(regen, "regen")
            detail = (highlight_detail or HX.DETAIL[0]) == HX.DETAIL[0]
            d = _img(draft_hdr, "draft_hdr") if detail else None
            if detail and d.shape[0] != r.shape[0]:
                raise ValueError(f"frame counts differ: draft HDR {d.shape[0]}, picture {r.shape[0]}. Trim them to the "
                                 "same frames, or set highlight_detail to 'off'.")
            with torch.no_grad():
                out, first = HX.match_join(
                    d, r, sdr_view or HX.VIEWS[0], screen=mode == "match_sdr_display", detail=detail,
                    headroom=float(highlight_headroom_stops), knee=float(highlight_knee), peak_nits=float(peak_nits),
                    white_nits=float(sdr_white_nits), smooth=bool(smooth_steps), clip=float(clip_level),
                    check=_c2c_interrupt_check)
            report = f"{first}\n{out.shape[0]} frames; output {_stats(out)}"
        elif mode == "dual_end_32bit_creative":
            d = _img(draft_hdr, "draft_hdr")
            r = _img(regen, "regen")
            if d.shape[0] != r.shape[0]:
                raise ValueError(f"frame counts differ: draft HDR {d.shape[0]}, base {r.shape[0]}")
            c_stats = HM.compute_clip_hdr_stats(d, r)
            frames, first = [], ""
            with torch.no_grad():
                for i in range(d.shape[0]):
                    _c2c_interrupt_check()
                    o, rep = HM.dual_end_creative_hdr_32bit(
                        d[i:i + 1], r[i:i + 1],
                        white_knee=min(0.95, max(0.55, 0.85)),
                        black_knee=float(shadow_blend_knee),
                        black_floor_clean=float(black_floor_clean),
                        shadow_depth=float(shadow_depth),
                        highlight_headroom_stops=float(highlight_headroom_stops),
                        highlight_color_purity=float(highlight_color_purity),
                        radius=int(radius),
                        guide_eps=float(guide_eps),
                        clip_stats=c_stats,
                    )
                    frames.append(o)
                    first = first or rep
            out = torch.cat(frames).contiguous()
            neg_cnt = int((out < 0.0).sum())
            gt10_pct = float((out > 10.0).any(dim=-1).float().mean()) * 100.0
            report = f"{first}\n{out.shape[0]} frames; output {_stats(out)}, >10x={gt10_pct:.2f} %, neg={neg_cnt}"
        elif mode in ("model_light", "model_light_plate_colour"):
            d = _img(draft_hdr, "draft_hdr")
            r = _img(regen, "regen")
            if d.shape[0] != r.shape[0]:
                raise ValueError(f"frame counts differ: draft HDR {d.shape[0]}, picture {r.shape[0]}")
            out, first = None, ""
            if source is not None:
                from mmx_utils.hdr_source_match import source_join
                s = _img(source, "source")
                if s.shape[0] != r.shape[0]:
                    raise ValueError(f"frame counts differ: source {s.shape[0]}, picture {r.shape[0]}")
                with torch.no_grad():
                    out, first = source_join(d, r, s, lambda a, b: model_light_join(
                        a, b, headroom_stops=float(highlight_headroom_stops)), _c2c_interrupt_check)
            with torch.no_grad():
                for i in range(d.shape[0] if source is None and mode == "model_light" else 0):
                    _c2c_interrupt_check()
                    o, rep = model_light_join(d[i:i + 1], r[i:i + 1],
                                              headroom_stops=float(highlight_headroom_stops))
                    if out is None:
                        out = torch.empty((d.shape[0],) + tuple(o.shape[1:]), dtype=torch.float32, device=o.device)
                    out[i] = o[0]
                    first = first or rep
                if mode == "model_light_plate_colour":
                    from mmx_utils.hdr_plate_light import plate_light
                    pic = r if source is None else out         # with a source: its matched picture, back in SDR code
                    code = (lambda x: x) if source is None else (lambda x: HM.linear_to_srgb(x.clamp(0, 1)))
                    made, fit = plate_light(d, lambda i: code(pic[i:i + 1, ..., :3].detach().cpu().float()), d.shape[0],
                                            model_light_join, min(r.shape[1:3]) / 768.0,
                                            float(highlight_headroom_stops))
                    if out is None:
                        out = torch.empty(tuple(r.shape[:3]) + (3,), dtype=torch.float32)
                    for i, o in enumerate(made):
                        out[i] = torch.from_numpy(o)
                    hue = ", ".join(f"{c} x{v:.2f}" for c, v in zip(("red", "green", "blue"), fit["hue"]) if v) or "none"
                    first = (f"{first}\n" if first else "") + (
                        f"plate colour, draft light: up to +{fit['top']:.2f} EV from the draft; clipped channel rebuilt from "
                        f"the one below it: {hue}")
            report = f"{first}\n{out.shape[0]} frames; output {_stats(out)}"
        else:
            out, report = gain_map_join(draft_hdr, regen, eps, radius, guide_eps)
            if mode != "full_gain":
                r = _img(regen, "regen")
                frames, cover = [], 0.0
                with torch.no_grad():
                    for i in range(out.shape[0]):
                        _c2c_interrupt_check()  # L9.525 Stop button
                        m = hybrid_mask(out[i:i + 1], r[i:i + 1], mask_threshold, mask_grow_px, mask_blur_sigma,
                                        bool(sdr_clip_mask))
                        cover += float(m.mean())
                        frames.append(hybrid_composite(out[i:i + 1], r[i:i + 1], mode, m))
                out = torch.cat(frames).contiguous()
                report += (f"\nhybrid {mode}: mask > {float(mask_threshold):g} linear, grow {int(mask_grow_px)} px, "
                           f"blur {float(mask_blur_sigma):g}, sdr clip {'on' if sdr_clip_mask else 'off'}; mask covers "
                           f"{cover / max(1, out.shape[0]) * 100:.2f} % of the area; output {_stats(out)}")
        if dither:
            out = tpdf_dither16(out).contiguous()
            report += "\ndither: TPDF +/-1 half-float step"
        try:
            from mmx_utils.hdr_tonemap_preview import put_cache as _put_hdr
            _put_hdr("latest", out[:1])
            uid = getattr(getattr(cls, "hidden", None), "unique_id", None)
            if uid:
                _put_hdr(f"node:{uid}", out[:1])
        except Exception:
            pass
        return io.NodeOutput(out, report, ui={"text": [report]})


# ------------------------------------------------------------------------------------------------------- 6 prompt
def build_prompt(scene: str, lighting: str, camera: str, template: str = DEFAULT_TEMPLATE) -> str:
    s_val = str(scene or "").strip()
    l_val = str(lighting or "").strip()
    c_val = str(camera or "").strip()
    fields = {
        "scene": s_val,
        "lighting": l_val,
        "brightest": l_val,
        "camera": c_val,
        "darkest": c_val,
    }
    text = str(template or DEFAULT_TEMPLATE)
    # a sentence whose only content is an empty field ("Brightest sources: {lighting}.") is dropped
    for k, v in fields.items():
        if not v:
            text = re.sub(r"[^.\n{}]*\{" + k + r"\}[ \t]*[.;,]?", "", text)
    for k, v in fields.items():
        text = text.replace("{" + k + "}", v)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\. ?\.", ".", text)
    return "\n".join(line.strip().lstrip(". ").strip() for line in text.splitlines()).strip()


class MiniMaxH3_HDRPrompt(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_HDRPrompt",
            has_intermediate_output=True,  # L9.290: core resends this ui when the node is served from cache
            display_name="H3 HDR · Prompt",
            category=CATEGORY,
            description=("Builds the HDR caption / inference prompt from three fields and a template ({scene}, "
                         "{lighting}, {camera}). Empty fields drop their sentence. Use the same template for the "
                         "training captions and for inference."),
            search_aliases=["hdr prompt", "hdr caption"],
            inputs=[
                io.String.Input("scene", default="", multiline=True, tooltip="What is in the shot."),
                io.String.Input("lighting", default="", multiline=True, tooltip="Light sources and contrast."),
                io.String.Input("camera", default="", multiline=True, tooltip="Lens, framing, movement."),
                io.String.Input("template", default=DEFAULT_TEMPLATE, multiline=True,
                                tooltip="Placeholders {scene} {lighting} {camera}. The owner's order (A29) named a "
                                        "template that was missing from the message, so this default is a stand-in: "
                                        "edit it to your wording."),
            ],
            outputs=[io.String.Output("prompt", tooltip="The filled template text (sentences whose field is empty are "
                                                        "removed); wire to the text encoder or use as a training "
                                                        "caption.")],
        )

    @classmethod
    def execute(cls, scene="", lighting="", camera="", template=DEFAULT_TEMPLATE) -> io.NodeOutput:
        p = build_prompt(scene, lighting, camera, template)
        return io.NodeOutput(p, ui={"text": [p]})


# ----------------------------------------------------------------------------------------------- 7 tonemap preview
class MiniMaxH3_HDRTonemapPreview(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_HDRTonemapPreview",
            display_name="H3 HDR · Tonemap Preview",
            category=CATEGORY,
            description=("Display-only sRGB view of linear HDR: exposure, then a soft shoulder that rolls highlights off "
                         "instead of clipping them. For looking only - save the linear image, not this."),
            search_aliases=["hdr preview", "tonemap", "hdr view"],
            inputs=[
                io.Image.Input("image", tooltip="Scene-linear HDR."),
                io.Float.Input("exposure_ev", default=0.0, min=-16.0, max=16.0, step=0.1,
                               tooltip="Exposure in stops before the shoulder (-3 shows 3 stops more highlight)."),
                io.Float.Input("shoulder", default=0.5, min=0.0, max=1.0, step=0.01,
                               tooltip="Highlight roll-off: 0 = hard clip at white, larger = softer, starts lower."),
            ],
            outputs=[io.Image.Output("image", tooltip="Display-referred sRGB 0..1 (exposure, shoulder, sRGB transfer) "
                                                      "for all frames; the node's own preview shows at most 16. For "
                                                      "viewing only - do not save it as HDR.")],
            is_output_node=True,
            hidden=[io.Hidden.unique_id],   # L9.594: the viewer cache key (one entry per node, re-runs overwrite)
        )

    @classmethod
    def execute(cls, image, exposure_ev=0.0, shoulder=0.5) -> io.NodeOutput:
        lin = _img(image)
        out = HM.tonemap_preview(lin, exposure_ev, shoulder).contiguous()
        n = out.shape[0]
        k = min(n, PREVIEW_MAX_FRAMES)
        idx = sorted({round(i * (n - 1) / max(1, k - 1)) for i in range(k)})
        # L9.594: the scene-linear first frame for the HDR viewer's {type: "node_cache", key} source
        # (POST /c2c/hdr/tonemap_preview); the key travels in the UI message as hdr_cache_key.
        # Same keys as Neon's Log Decode / Gain Map Join: "latest" and "node:<unique_id>".
        uid = getattr(getattr(cls, "hidden", None), "unique_id", None)
        key = f"node:{uid}" if uid not in (None, "") else f"node:anon-{uuid.uuid4().hex}"
        _TMP.put_cache("latest", lin[0])
        _TMP.put_cache(key, lin[0])
        msg = ui.PreviewImage(out[idx], cls=cls).as_dict()
        msg["hdr_cache_key"] = [key]
        return io.NodeOutput(out, ui=msg)


# ----------------------------------------------------------------------------------------------- 8 load EXR sequence
def resolve_folder(folder: str) -> str:
    """The EXR folder; on a server other machines can reach only inside the C2C media roots (D0.35, L9.447)."""
    from mmx_vendor.c2c_core import media_roots
    d = _find_folder(folder)
    msg = media_roots.check_run_path(d)
    if msg:
        raise ValueError("H3 HDR Load EXR Sequence: " + msg)
    return d


def _find_folder(folder: str) -> str:
    f = str(folder or "").strip().strip('"')
    if not f:
        raise ValueError("folder is empty: give the EXR folder (absolute, or relative to ComfyUI's input / output folder)")
    if os.path.isabs(f):
        if os.path.isdir(f):
            return f
        raise FileNotFoundError(f"EXR folder not found: {f}")
    import folder_paths
    for root in (folder_paths.get_input_directory(), folder_paths.get_output_directory()):
        cand = os.path.join(root, f)
        if os.path.isdir(cand):
            return cand
    raise FileNotFoundError(f"EXR folder '{f}' is not in ComfyUI's input or output folder")


def exr_files(folder: str, start=0, count=0, step=1) -> list[str]:
    d = resolve_folder(folder)
    names = sorted((n for n in os.listdir(d) if n.lower().endswith(".exr")), key=_natural)
    if not names:
        raise FileNotFoundError(f"no .exr files in {d}")
    names = names[int(start)::max(1, int(step))]
    if int(count) > 0:
        names = names[:int(count)]
    if not names:
        raise ValueError(f"start {start} / step {step} select no frame of the {len(os.listdir(d))} files in {d}")
    return [os.path.join(d, n) for n in names]


class MiniMaxH3_HDRLoadEXRSequence(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_HDRLoadEXRSequence",
            has_intermediate_output=True,  # L9.290: core resends this ui when the node is served from cache
            display_name="H3 HDR · Load EXR Sequence",
            category=CATEGORY,
            description="Loads a folder of EXR frames (natural sort) as float IMAGE frames - no clamp, values above 1 kept.",
            search_aliases=["load exr", "exr sequence", "hdr load"],
            inputs=[
                io.String.Input("folder", default="", tooltip="Folder of .exr frames: absolute, or relative to "
                                                              "ComfyUI's input folder (then output folder)."),
                io.Int.Input("start", default=0, min=0, max=1000000, tooltip="First file (index in sorted order)."),
                io.Int.Input("count", default=0, min=0, max=100000, tooltip="Frames to load; 0 = all."),
                io.Int.Input("step", default=1, min=1, max=1000, tooltip="Every n-th file."),
                io.Combo.Input("colour_space", options=list(HA.LOAD_SPACES), default=HA.LOAD_AS_IS, optional=True,
                               tooltip="The HDR nodes work in linear Rec.709. Camera plates from Nuke are usually ACES: "
                                       "choose 'to Rec.709, by file tag', or name the space if the file has no tag. "
                                       "'as stored' changes nothing."),
            ],
            outputs=[io.Image.Output("images", tooltip="Float IMAGE [frames, H, W, 3] RGB as stored in the EXRs "
                                                       "(alpha dropped, grey -> 3 channels), not clamped."),
                     io.Int.Output("frame_count", tooltip="Number of EXR frames loaded after start / step / count."),
                     io.String.Output("report", tooltip="Text: folder, first and last file, size and min / max / % "
                                                        "above 1.")],
        )

    @classmethod
    def fingerprint_inputs(cls, folder="", start=0, count=0, step=1, colour_space=HA.LOAD_AS_IS, **_):
        try:
            h = hashlib.sha256()
            if colour_space not in (None, HA.LOAD_AS_IS):
                h.update(f"{colour_space}\n".encode("utf-8"))
            for p in exr_files(folder, start, count, step):
                st = os.stat(p)
                h.update(f"{p}|{st.st_size}|{st.st_mtime_ns}\n".encode("utf-8"))
            return h.hexdigest()
        except Exception as exc:  # noqa: BLE001
            return f"error:{folder}:{exc}"

    @classmethod
    def execute(cls, folder, start=0, count=0, step=1, colour_space=HA.LOAD_AS_IS) -> io.NodeOutput:
        files = exr_files(folder, start, count, step)
        frames = []
        mode = colour_space or HA.LOAD_AS_IS
        if mode not in HA.LOAD_SPACES:
            raise ValueError(f"colour_space {mode!r} is not known; choose one of: {', '.join(HA.LOAD_SPACES)}")
        src = HA.LOAD_SPACES[mode]
        chroma = HIO.exr_chroma(files[0])
        tag = HA.space_of(chroma)
        if mode == HA.LOAD_TAG:
            src = tag
            if src is None:
                raise ValueError(f"{os.path.basename(files[0])} has " + ("no colour tag" if chroma is None else
                                 "a colour tag this node does not know") + ". Choose 'ACEScg to Rec.709', 'ACES2065-1 to "
                                 "Rec.709' or 'as stored' in colour_space.")
        for p in files:
            _c2c_interrupt_check()  # L9.525 Stop button
            a = HIO.read_exr(p)
            if frames and a.shape != frames[0].shape:
                raise ValueError(f"{os.path.basename(p)} is {a.shape[1]}x{a.shape[0]}, the first frame "
                                 f"{frames[0].shape[1]}x{frames[0].shape[0]}: all frames must have one size")
            frames.append(a if src is None else HA.convert(a, src, HA.R709))
        img = torch.from_numpy(np.stack(frames)).float()
        report = (f"loaded {len(files)} EXR frames from {os.path.dirname(files[0])} ({os.path.basename(files[0])} .. "
                  f"{os.path.basename(files[-1])}), {img.shape[2]}x{img.shape[1]}; {_stats(img)}")
        if src is not None:
            report += f"\ncolour: {src} -> linear Rec.709"
        elif tag not in (None, HA.R709):
            report += (f"\nNOTE: the files are tagged {tag}, but the HDR nodes expect linear Rec.709, so colours will be "
                       f"off. Set colour_space to '{HA.LOAD_TAG}'.")
        return io.NodeOutput(img, len(files), report, ui={"text": [report]})


# ----------------------------------------------------------------------------------------------- 9 save EXR sequence
def save_exr_sequence(images, filename_prefix="hdr/exr/h3_hdr", precision="half", start_frame=1001, padding=4,
                      colour_space=HA.SAVE_AS_IS, undo_aces_view=False, hdr_info="") -> str:
    label = HF.read_info(hdr_info)          # may only add where the light comes from; the pixels decide if it is HDR
    meter = HF.Meter()
    lin = _img(images, "images")
    space = colour_space or HA.SAVE_AS_IS
    if space not in HA.SAVE_SPACES:
        raise ValueError(f"colour_space {space!r} is not known; choose one of: {', '.join(HA.SAVE_SPACES)}")
    dst = HA.SAVE_SPACES[space]
    chroma = HA.CHROMA.get(dst)
    folder, name = _new_target(filename_prefix)
    big = HIO.HALF_MAX if precision == "half" else float(np.finfo(np.float32).max)
    nan_n = inf_n = sat_n = 0
    checks, paths, backend, vmax = {}, [], "", float("-inf")       # only frames 0 and -1 keep their pixels (L9.447)
    for i in range(lin.shape[0]):
        _c2c_interrupt_check()  # L9.525 Stop button
        a = lin[i].cpu().numpy().astype(np.float32)
        nan, inf = np.isnan(a), np.isinf(a)
        nan_n, inf_n = nan_n + int(nan.sum()), inf_n + int(inf.sum())
        a = np.nan_to_num(a, nan=0.0, posinf=big, neginf=-big)
        if undo_aces_view:
            a = HA.undo_aces_view(a)
        peak, share = meter.add(torch.from_numpy(a))
        if dst is not None:
            a = HA.convert(a, HA.R709, dst)
        if precision == "half":
            sat = np.abs(a) > HIO.HALF_MAX
            sat_n += int(sat.sum())
            a = np.clip(a, -HIO.HALF_MAX, HIO.HALF_MAX)       # the half format's own limit, not a clamp to white
        p = os.path.join(folder, f"{name}.{int(start_frame) + i:0{int(padding)}d}.exr")
        tags = {"c2c:light": label.get("light", "unknown") if share > 0 else "none_above_white", "c2c:peak": peak,
                "c2c:share_above_white": share, "c2c:view": str(label.get("view", "")),
                "c2c:weights": str(label.get("weights", ""))} if label else None
        backend = HIO.write_exr(p, a, precision, chroma=chroma, attributes=tags)
        vmax = max(vmax, float(a.max()))
        paths.append(p)
        if i in (0, lin.shape[0] - 1):
            checks[p] = a
    for p, a in checks.items():           # read back first and last frame
        back = HIO.read_exr(p)
        ref = a.astype(np.float16).astype(np.float32) if precision == "half" else a
        if back.shape != ref.shape or not np.allclose(back, ref, rtol=1e-3, atol=1e-6):
            raise RuntimeError(f"read-back check failed for {p}: the file does not hold the values written")
    hdr = HIO.exr_header(paths[0])
    notes = [HF.describe(HF.make_info(label.get("light", "unknown"), meter, "", label.get("weights", "")))]
    if label and backend != "oiio":
        notes.append("the label is not stored in the files (OpenImageIO is not installed)")
    if dst is not None:
        notes.append(f"colour: {dst}, tagged in the file")
    if undo_aces_view:
        notes.append("ACES Rec.709 view undone: scene light as in the ACES plate")
    if nan_n or inf_n:
        notes.append(f"{nan_n} NaN -> 0 and {inf_n} inf -> +/-{big:g}")
    if sat_n:
        notes.append(f"{sat_n} values beyond +/-65504 saturated (half-float maximum; use float32 to keep them)")
    return (f"wrote {len(paths)} EXR frames ({precision}, ZIP, backend {backend}"
            + (f", header: {hdr['pixel_type']} / {hdr['compression']}" if hdr else "")
            + f") to {_rel(folder)}/{name}.{int(start_frame):0{int(padding)}d}.exr .. "
            f"{int(start_frame) + len(paths) - 1:0{int(padding)}d}; max value {vmax:.4g}x white (not clamped); "
            f"read-back OK" + ("; " + "; ".join(notes) if notes else ""))


class MiniMaxH3_HDRSaveEXRSequence(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_HDRSaveEXRSequence",
            display_name="H3 HDR · Save EXR Sequence",
            category=CATEGORY,
            description=("Saves linear HDR frames as an OpenEXR sequence (half or float32, ZIP) in a new folder under "
                         "ComfyUI's output folder. Never clamps light; reads the first and last frame back to check."),
            search_aliases=["save exr", "exr sequence", "hdr save"],
            inputs=[
                io.Image.Input("images", tooltip="Scene-linear HDR frames (Rec.709 unless you converted the gamut)."),
                io.String.Input("filename_prefix", default="hdr/exr/h3_hdr",
                                tooltip="sub/folder/name under output/; each run writes a new folder name_NNNNN/."),
                io.Combo.Input("precision", options=["half", "float32"], default="half",
                               tooltip="half = 16-bit float (to 65504, the usual VFX choice); float32 = full precision."),
                io.Int.Input("start_frame", default=1001, min=0, max=10000000, tooltip="Number of the first frame."),
                io.Int.Input("padding", default=4, min=1, max=8, tooltip="Digits of the frame number (4 -> 1001)."),
                io.Combo.Input("colour_space", options=list(HA.SAVE_SPACES), default=HA.SAVE_AS_IS, optional=True,
                               tooltip="Converts the linear Rec.709 frames and writes the colour tag. For Nuke with an "
                                       "ACES config choose ACEScg (Read node on its default) or ACES2065-1. Without a "
                                       "tag Nuke takes the file for ACEScg and colours look too strong."),
                io.Boolean.Input("undo_aces_view", default=False, optional=True,
                                 tooltip="Turn on when the SDR clip came from Nuke as ACES 'Output - Rec.709'. Brings "
                                         "the frames back to the light of the ACES plate; without it shadows are about "
                                         "1 stop and midtones 1/3 stop too dark in the comp. Leave off for sRGB clips. "
                                         "The input must be "
                                         "linear light (for example from Gain Map Join); a 0..1 picture wired in directly "
                                         "comes out far wrong: for that use Gain Map Join, match_sdr_scene, ACES view."),
                io.String.Input("hdr_info", default="", optional=True, force_input=True,
                                tooltip="hdr_info of H3 Open Regen: writes where the light comes from (measured or "
                                        "generated) into every frame. HDR or NOT HDR is always measured on the pixels."),
            ],
            outputs=[io.String.Output("report", tooltip="Text: EXR frames written, precision, backend, output file "
                                                        "range, max value, NaN / inf and half-float saturation counts, "
                                                        "read-back result.")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, images, filename_prefix="hdr/exr/h3_hdr", precision="half", start_frame=1001,
                padding=4, colour_space=HA.SAVE_AS_IS, undo_aces_view=False, hdr_info="") -> io.NodeOutput:
        report = save_exr_sequence(images, filename_prefix, precision, start_frame, padding, colour_space,
                                   bool(undo_aces_view), hdr_info or "")
        return io.NodeOutput(report, ui={"text": [report]})


# --------------------------------------------------------------------------------------------------- 10 save log 16
def save_log16(images, filename_prefix="hdr/log16/h3_hdr_log", fmt="png", encode=NO_ENCODE, start_frame=1001,
               padding=4) -> str:
    x = _img(images, "images")
    code = x if encode == NO_ENCODE else HM.encode(x, encode)
    # with a curve, judged on the light that goes in: the encoded values are already held, so it always said 0 (L9.447)
    bad = ((code < 0) | (code > 1)) if encode == NO_ENCODE else ((x < 0) | (x > HM.enc_max(encode)))
    outside = float(bad.any(-1).float().mean()) * 100
    folder, name = _new_target(filename_prefix)
    ext = "tif" if fmt == "tiff" else "png"
    for i in range(code.shape[0]):
        _c2c_interrupt_check()  # L9.525 Stop button
        HIO.write_16bit(os.path.join(folder, f"{name}.{int(start_frame) + i:0{int(padding)}d}.{ext}"), code[i])
    return (f"wrote {code.shape[0]} 16-bit {ext.upper()} frames of the log image"
            + ("" if encode == NO_ENCODE else f" (encoded with {encode})")
            + f" to {_rel(folder)}/; {outside:.3f} % of pixels were outside "
            + ("0..1 and held at the edge (log signal)" if encode == NO_ENCODE else
               f"0..{HM.enc_max(encode):.4g}x, the curve's range, and held at the edge"))


class MiniMaxH3_HDRSaveLog16(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_HDRSaveLog16",
            display_name="H3 HDR · Save Log 16-bit",
            category=CATEGORY,
            description=("Saves the LOG image (code values 0..1) as a 16-bit PNG or TIFF sequence - compact, lossless at "
                         "16 bits, decodes back to linear with Log Decode."),
            search_aliases=["save log", "16 bit png", "16 bit tiff"],
            inputs=[
                io.Image.Input("images", tooltip="Log code values (or linear, with 'encode' set)."),
                io.String.Input("filename_prefix", default="hdr/log16/h3_hdr_log",
                                tooltip="sub/folder/name under output/; each run writes a new folder name_NNNNN/."),
                io.Combo.Input("format", options=["png", "tiff"], default="png", tooltip="16-bit PNG or TIFF."),
                io.Combo.Input("encode", options=[NO_ENCODE] + HM.SUITE_ENCODINGS, default=NO_ENCODE,
                               tooltip="Input is already log -> 'none'; linear input -> pick the curve to encode with."),
                io.Int.Input("start_frame", default=1001, min=0, max=10000000, tooltip="Number of the first frame."),
                io.Int.Input("padding", default=4, min=1, max=8, tooltip="Digits of the frame number."),
            ],
            outputs=[io.String.Output("report", tooltip="Text: number of 16-bit PNG / TIFF frames written, the curve "
                                                        "used (if encoded), output folder and % of pixels held at 0 "
                                                        "or 1.")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, images, filename_prefix="hdr/log16/h3_hdr_log", format="png", encode=NO_ENCODE,  # noqa: A002
                start_frame=1001, padding=4) -> io.NodeOutput:
        report = save_log16(images, filename_prefix, format, encode, start_frame, padding)
        return io.NodeOutput(report, ui={"text": [report]})


# ------------------------------------------------------------------------------------------------------ 11 HDR10
def save_hdr10(images, filename_prefix="hdr/hdr10/h3_hdr10", fps=24.0, crf=12, paper_white_nits=203.0,
               master_display_nits=1000) -> str:
    lin = _img(images, "images")
    path, _ = _new_target(filename_prefix, ".mp4")
    info = HIO.write_hdr10(path, lin, fps, crf, paper_white_nits, master_display_nits)
    tags = HIO.probe_video(path)
    bad = HIO.check_hdr10_tags(tags)
    if bad:
        raise RuntimeError(f"HDR10 check failed for {path}: " + "; ".join(bad))
    return (f"wrote {_rel(path)}: {info['frames']} frames {info['width']}x{info['height']}"
            + (" (padded to even size)" if info["padded"] else "")
            + f" @ {fps:g} fps, HEVC 10-bit 4:2:0 PQ / Rec.2020, CRF {crf}; 1.0 = {paper_white_nits:g} nits; "
            f"MaxCLL {info['max_cll']} / MaxFALL {info['max_fall']}; {info['clipped_fraction'] * 100:.3f} % of pixels "
            f"above 10000 nits clipped by PQ; {info['negative_fraction'] * 100:.3f} % out-of-gamut pixels zeroed; tags "
            f"verified ({tags['codec']}, {tags['pix_fmt']}, {tags['color_primaries']}, {tags['color_transfer']}, "
            f"{tags['color_space']})")


class MiniMaxH3_HDRSaveHDR10(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_HDRSaveHDR10",
            display_name="H3 HDR · Save HDR10 Video",
            category=CATEGORY,
            description=("Linear Rec.709 HDR -> Rec.2020 -> nits (1.0 = paper white) -> PQ -> 10-bit HEVC .mp4 with HDR10 "
                         "metadata (ffmpeg / libx265). PQ holds up to 10000 nits; brighter is clipped and reported. The "
                         "file's colour tags are read back and checked."),
            search_aliases=["hdr10", "pq video", "save hdr video", "hevc hdr"],
            inputs=[
                io.Image.Input("images", tooltip="Scene-linear Rec.709 HDR frames."),
                io.String.Input("filename_prefix", default="hdr/hdr10/h3_hdr10",
                                tooltip="sub/folder/name under output/; each run writes name_NNNNN.mp4."),
                io.Float.Input("fps", default=24.0, min=1.0, max=240.0, step=0.001,
                               tooltip="Frames per second of the written .mp4: passed to ffmpeg as the frame rate "
                                       "(-r) of the piped frames, so it sets playback speed and duration."),
                io.Int.Input("crf", default=12, min=0, max=51, tooltip="x265 quality: lower = better / larger."),
                io.Float.Input("paper_white_nits", default=203.0, min=50.0, max=1000.0, step=1.0,
                               tooltip="Brightness of diffuse white (1.0); 203 = BT.2408 reference white."),
                io.Int.Input("master_display_nits", default=1000, min=100, max=10000,
                             tooltip="Peak of the mastering display written in the HDR10 metadata."),
                io.Combo.Input("source_gamut", options=["rec709", "rec2020", "acescg"], default="rec709",
                               optional=True,
                               tooltip="Primaries of input images. Pick rec2020 if wired after HDR Gamut Convert -> rec2020 to avoid double conversion."),
            ],
            outputs=[io.String.Output("report", tooltip="Text: written .mp4 path, frames, size, fps, CRF, paper white, "
                                                        "MaxCLL / MaxFALL, % clipped above 10000 nits, % out-of-gamut "
                                                        "zeroed and the verified colour tags.")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, images, filename_prefix="hdr/hdr10/h3_hdr10", fps=24.0, crf=12, paper_white_nits=203.0,
                master_display_nits=1000, source_gamut="rec709") -> io.NodeOutput:
        src = images
        if source_gamut and source_gamut != "rec709":
            src = HM.gamut_convert(_img(images), source_gamut, "rec709")
        report = save_hdr10(src, filename_prefix, fps, crf, paper_white_nits, master_display_nits)
        return io.NodeOutput(report, ui={"text": [report]})


# ------------------------------------------------------------------------------------------------- 17 eval report
def eval_report(decoded, ground_truth, encoding=HM.DEFAULT_ENCODING) -> str:
    rec, ref = _img(decoded, "decoded"), _img(ground_truth, "ground_truth")
    if rec.shape[1:] != ref.shape[1:]:
        raise ValueError(f"sizes differ: decoded {rec.shape[2]}x{rec.shape[1]}, ground truth {ref.shape[2]}x"
                         f"{ref.shape[1]} - resize one to the other first")
    n = min(rec.shape[0], ref.shape[0])
    rec, ref = rec[:n], ref[:n]
    ref_code, rec_code = HM.encode(ref, encoding), HM.encode(rec, encoding)
    base_code = HM.quantize8(ref_code)
    text = HM.format_report(encoding, ref, rec, ref_code, rec_code, HM.decode(base_code, encoding), base_code)
    head = f"frames compared: {n}" + (f" (decoded {decoded.shape[0]}, ground truth {ground_truth.shape[0]})"
                                       if decoded.shape[0] != ground_truth.shape[0] else "")
    return head + "\n" + text


class MiniMaxH3_HDREvalReport(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_HDREvalReport",
            display_name="DEPR · H3 HDR · Eval Report",
            category="MiniMax H3/DEPR/QC",
            is_deprecated=True,
            description=("Replaced by H3 QC, mode 'hdr: against the true HDR'. "
                         "Decoded HDR vs ground truth: luminance error in stops per brightness band (mean, p99, bias), "
                         "worst channel, 8-bit rounding baseline and code-domain PSNR (the H3HDR-Test report)."),
            search_aliases=["hdr eval", "hdr report", "stop error"],
            inputs=[
                io.Image.Input("decoded", tooltip="Linear HDR from the pipeline (after Log Decode / Bias Correct)."),
                io.Image.Input("ground_truth", tooltip="The true linear HDR frames (e.g. Load EXR Sequence)."),
                io.Combo.Input("encoding", options=HM.SUITE_ENCODINGS, default=HM.DEFAULT_ENCODING,
                               tooltip="Curve for the code-domain PSNR and the 8-bit baseline."),
            ],
            outputs=[io.String.Output("report", tooltip="Text table: frames compared, luminance error in stops per "
                                                        "brightness band (mean, p99, bias), worst channel, 8-bit "
                                                        "rounding baseline and code-domain PSNR.")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, decoded, ground_truth, encoding=HM.DEFAULT_ENCODING) -> io.NodeOutput:
        report = eval_report(decoded, ground_truth, encoding)
        return io.NodeOutput(report, ui={"text": [report]})


__all__ = [
    "MiniMaxH3_HDRLogEncode",
    "MiniMaxH3_HDRLogDecode",
    "MiniMaxH3_HDRBiasCorrect",
    "MiniMaxH3_HDRGamutConvert",
    "MiniMaxH3_HDRClipMask",
    "MiniMaxH3_HDRGainMapJoin",
    "MiniMaxH3_HDRPrompt",
    "MiniMaxH3_HDRTonemapPreview",
    "MiniMaxH3_HDRLoadEXRSequence",
    "MiniMaxH3_HDRSaveEXRSequence",
    "MiniMaxH3_HDRSaveLog16",
    "MiniMaxH3_HDRSaveHDR10",
    "MiniMaxH3_HDREvalReport",
]
