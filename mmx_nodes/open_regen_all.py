"""H3 Open Regen: one node for both Open-H3 Regenerate recipes (owner 2026-11-25).

draft frames -> 24 fps, 17k+5 frames, draft canvas -> H3 VAE encode -> 3D latent upscale onto the planned output grid
(any aspect: keep the draft's, a preset or custom, or exact width x height with fit) -> refine latent (audio pinned)
-> model patched for the recipe -> core sampling (BasicGuider, Euler, CFG 1, explicit sigmas) -> optional refined
latent saved before decoding -> decode (core H3 VAE or NVIDIA's fast decoder) -> real frames, soundtrack cut ->
low-frequency colour lock to the draft (no clamping).

Regenerate = rdh9616/ComfyUI-Open-H3-Regenerate (Apache-2.0): merged refiner + Turbo + LMS Sharp LoRA and the Sharp
curve branches on an FL2VA model, text-only conditioning, shift-6 grid from start_sigma (0.8) or the release grid.
IC = slmonker/ComfyUI-OpenH3Regenerate2KIC (Apache-2.0): Ref2VA model, speed -> LMS Sharp -> IC LoRA, core
MiniMax H3 Reference to Video with the draft as <Video 1> and the official IC task prompt, SigmaShift 12 / 3, the
up3 / up4 / hf8 grids. Both recipes run through the Suite's ported, tested pieces (mmx_nodes/open_regen.py,
mmx_utils/open_regen_ic.py); this file only orders them. Distributed as part of a GPL-3.0 work.
"""
from __future__ import annotations

import functools
import gc
import logging
import math
import re
import sys
from collections import Counter
from pathlib import Path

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

from mmx_nodes import latent_upscale_model as LU  # noqa: E402
from mmx_nodes import open_regen as OR  # noqa: E402
from mmx_nodes import open_regen_hdr as OH  # noqa: E402
from mmx_utils import colour_lock as CL  # noqa: E402
from mmx_utils import h3_aspect as A  # noqa: E402
from mmx_utils import hdr_flow as HF  # noqa: E402
from mmx_utils import hdr_pipe as HP  # noqa: E402
from mmx_utils import open_regen_core as core  # noqa: E402
from mmx_utils import open_regen_ic as R  # noqa: E402

LOG = logging.getLogger("MiniMaxSuite.open_regen_all")
CATEGORY = "MiniMax H3/Regenerate"
MODE_REGEN, MODE_IC = "Regenerate (rdh9616)", "IC (2K IC)"
DECODERS = ("core H3 VAE (best quality)", "fast decoder (StreamRender-H3)")
DECODE_PRECISIONS = ("vae dtype", "fp32")  # L9.540: fp32 = float32 core decode (HDR / 2K-4K plates)
DRAFT_AREA = 1344 * 768            # the draft canvas both recipes were trained on (768p); smaller drafts stay native
ONE_PASS_AREA = 2560 * 1440        # above this the upscaler runs two passes (its trained range, as upstream does 4K)
IC_SHIFT = (12.0, 3.0)             # slmonker's ModelSamplingMiniMaxH3 values
REGEN_SEED = 1766580932            # rdh9616's refine seed


def _out(node_output):
    return node_output.args if hasattr(node_output, "args") else node_output


def _resize_frames(frames, w, h, chunk=16, clamp_sdr=True):
    """[N, H, W, C] -> [N, h, w, <= 3]: cover-scale (bilinear, antialiased when shrinking) + centre crop."""
    src_h, src_w = int(frames.shape[1]), int(frames.shape[2])
    if (src_w, src_h) == (w, h):
        return frames[..., :3].contiguous()
    sw, sh, x0, y0 = core.cover_crop_box(src_w, src_h, w, h)
    out = []
    for s in range(0, frames.shape[0], chunk):
        _c2c_interrupt_check()  # L9.525 Stop button
        part = frames[s:s + chunk, :, :, :3].movedim(-1, 1).to(torch.float32)
        part = F.interpolate(part, size=(sh, sw), mode="bilinear", align_corners=False,
                             antialias=sw < src_w or sh < src_h)
        cropped = part[:, :, y0:y0 + h, x0:x0 + w]
        if clamp_sdr:
            cropped = cropped.clamp(0, 1)
        out.append(cropped.movedim(1, -1))
    return torch.cat(out).contiguous()


def draft_canvas(src_w, src_h, max_area=DRAFT_AREA):
    """(w, h) on the 32 px grid closest to the draft's own aspect, at most `max_area` pixels, never larger than the
    draft beyond grid snapping. Searches the nearby 32 px pairs instead of rounding each side alone (1920x1080 ->
    1312x736, 0.3 % off, not 1344x768, 1.6 % off)."""
    ratio = src_w / float(src_h)
    s = min(1.0, math.sqrt(max_area / float(src_w * src_h)))
    h0 = src_h * s
    best = None
    for h in range(max(32, int(h0 // 32) * 32 - 96), int(math.ceil(h0 / 32)) * 32 + 64, 32):
        w = max(32, int(round(h * ratio / 32)) * 32)
        if w * h > max(max_area, 32 * 32) or w > src_w + 31 or h > src_h + 31:
            continue
        key = (round(abs((w / h) / ratio - 1.0), 4), -(w * h))
        if best is None or key < best[0]:
            best = (key, (w, h))
    if best is None:
        return max(32, int(round(src_w * s / 32)) * 32), max(32, int(round(src_h * s / 32)) * 32)
    return best[1]


def _intermediate_cells(content_cells, src_cells):
    """Two-pass upscale for targets above the trained range: first to ~2K area at the target's aspect."""
    ch, cw = content_cells
    sh, sw = src_cells
    if ch * cw * 256 <= ONE_PASS_AREA * 1.05 or sh * sw * 256 >= ONE_PASS_AREA:
        return None
    k = math.sqrt(ONE_PASS_AREA / float(ch * cw * 256))
    return max(2, int(round(ch * k / 2)) * 2), max(2, int(round(cw * k / 2)) * 2)


def _reference_for_lock(draft, plan, real, clamp_sdr=True):
    """The draft placed like the output (same crop / pad), for the colour lock."""
    ref = draft[:real]
    ch, cw = plan.content_cells
    ref = _resize_frames(ref, cw * 16, ch * 16, clamp_sdr=clamp_sdr) if plan.mode in ("crop", "pad") else ref
    if plan.mode == "crop":
        (oh, ow), (oy, ox) = plan.out_cells, plan.offset_cells
        ref = ref[:, oy * 16:(oy + oh) * 16, ox * 16:(ox + ow) * 16]
    elif plan.mode == "pad":
        (oh, ow), (oy, ox) = plan.out_cells, plan.offset_cells
        x = ref.movedim(-1, 1)
        pads = (ox * 16, (ow - cw - ox) * 16, oy * 16, (oh - ch - oy) * 16)
        ref = F.pad(x, pads, mode="replicate").movedim(1, -1)
    return ref


def _share_above_white(images):
    """Share of pixels above 1.0 (over 1.01, so rounding does not count)."""
    over = total = 0
    for frame in images:
        _c2c_interrupt_check()  # L9.525 Stop button
        total += int(frame.shape[0]) * int(frame.shape[1])
        over += int((frame[..., :3] > 1.01).any(-1).sum())
    return over / max(1, total)


def _is_dynamic(vae):
    patcher = getattr(vae, "patcher", None)
    return bool(patcher is not None and callable(getattr(patcher, "is_dynamic", None)) and patcher.is_dynamic())


def _fp32_blocker(vae):
    """Why the core VAE cannot decode in float32 (None = it can)."""
    model = getattr(vae, "first_stage_model", None)
    if model is None or not hasattr(vae, "vae_dtype"):
        return "the VAE object has no first_stage_model / vae_dtype"
    return _quantized(model, _is_dynamic(vae))


def _quantized(model, dynamic):
    for p in model.parameters():
        quant = type(p).__name__ == "QuantizedTensor" or type(getattr(p, "data", p)).__name__ == "QuantizedTensor"
        if not p.dtype.is_floating_point or quant or (not dynamic and type(p.data) is not torch.Tensor):
            return f"the decoder holds {p.dtype} / quantized weights"
    return None


_DTYPE_MISMATCH = re.compile(
    r"expected scalar type|dtype|mismatch.*type|type.*mismatch|input type \(|should be the same"
    r"|not implemented for '(?:float|bfloat16|half)'")


def _is_dtype_mismatch(err):
    """True only for real dtype mismatches (L9.546); 'NoneType' or other errors that merely say 'type' are not."""
    return bool(_DTYPE_MISMATCH.search(str(err).lower()))


def _vae_decode_maybe_unclamped(vae, video, clamp_output=True):
    """Decode a video latent; clamp_output=False keeps light above 1.0, or raises (hdr_flow.decode_unclamped)."""
    return vae.decode(video) if clamp_output else HF.decode_unclamped(vae, video)


def _core_decode(vae, video, precision=DECODE_PRECISIONS[0], clamp_output=True):
    """Core H3 VAE decode (the model tiles internally: 256 px spatial, 17-frame chunks). precision fp32:
    - legacy ModelPatcher: the weights and the latent run in float32 for this decode, then the dtype is restored;
    - ModelPatcherDynamic (comfy-aimdo, the default NVIDIA stack): weights are never moved; the core comfy ops cast
      each weight to the INPUT dtype at use (comfy.ops.cast_bias_weight, cast_to_input in the H3 VAE), so only
      vae.vae_dtype is raised to float32 for this decode (the latent and every layer then run in float32).
      If that decode raises a dtype error, it is redone at the VAE dtype and the report says fp32 was NOT applied."""
    def decode():
        return _vae_decode_maybe_unclamped(vae, video, clamp_output=clamp_output)

    return _in_fp32(vae, "decode", decode)[:2] if precision == DECODE_PRECISIONS[1] else (decode(), "")


def _worker(vae, op):
    """(VAE object that really does this step, its model). CrispVAE holds one VAE for encode and one for decode; without the
    second it decodes with its own model (object None)."""
    parts = vars(vae) if hasattr(vae, "__dict__") else {}
    if "_enc_vae" in parts and "_dec_vae" in parts:
        real = parts["_enc_vae" if op == "encode" else "_dec_vae"]
        if real is None:
            return None, parts.get("model") if op == "decode" else None
        vae = real
    return vae, getattr(vae, "first_stage_model", None)


def _is_oom(err):
    return isinstance(err, torch.OutOfMemoryError) or (isinstance(err, RuntimeError) and "not enough memory" in str(err).lower())


def _float_tensors(model):
    """[(module, its table, name, dtype)] of every float weight and buffer, to put each one back to exactly its own dtype."""
    return [(table, name, t.dtype) for m in model.modules() for table in (m._parameters, m._buffers)
            for name, t in table.items() if t is not None and t.is_floating_point()]


def _put_back(stored):
    for table, name, dtype in stored:
        t = table[name]
        if t.dtype != dtype:
            t.data = t.data.to(dtype)


def _in_fp32(vae, op, call):
    """Run call() (a decode or encode of this VAE) in float32 -> (result, note, done). Everything is put back afterwards."""
    real, model = _worker(vae, op)
    own = real is None and isinstance(model, torch.nn.Module)       # CrispVAE's own decoder: no VAE object around it
    why = _quantized(model, False) if own else _fp32_blocker(real)
    if why is not None:
        return call(), f"; fp32 {op} NOT applied ({why}), {op}d at the VAE dtype", False
    old = next((p.dtype for p in model.parameters()), torch.float32) if own else real.vae_dtype
    if old == torch.float32:
        return call(), f"; fp32 {op} (the VAE is already float32)", True
    name = str(old).replace("torch.", "")
    if not own and _is_dynamic(real):
        real.vae_dtype = torch.float32
        try:
            return call(), f"; fp32 {op} (dynamic VRAM: weights cast to float32 per layer, VAE dtype {name} kept)", True
        except RuntimeError as e:
            if not _is_dtype_mismatch(e):  # L9.546: only a real dtype mismatch falls back
                raise
            err = str(e).splitlines()[0][:120]
        finally:
            real.vae_dtype = old
        return call(), f"; fp32 {op} NOT applied (dynamic VRAM: {err}), {op}d at the VAE dtype", False
    stored, ready = _float_tensors(model), False
    try:
        model.to(torch.float32)                                 # may run out of memory half way: the finally repairs that
        ready = True
        if not own:
            real.vae_dtype = torch.float32
        return call(), f"; fp32 {op} (weights restored to {name})", True
    except Exception as e:
        if not _is_oom(e) or (ready and not own):               # a VAE object has its own way out of a full VRAM (tiles)
            raise
    finally:
        if not own:
            real.vae_dtype = old
        _put_back(stored)
    gc.collect()
    return call(), f"; fp32 {op} NOT applied (out of memory in float32), {op}d at the VAE dtype", False


class Fp32VAE:
    """A VAE whose every encode and decode runs in float32; the rest goes to the VAE itself. log: [(step, note, done)]."""

    def __init__(self, vae, label, log):
        self.__dict__.update(_vae=vae, _label=label, _log=log)

    def __setattr__(self, name, value):
        setattr(self._vae, name, value)

    def __getattr__(self, name):
        if name.startswith("__") or name in ("_vae", "_label", "_log"):
            raise AttributeError(name)
        value = getattr(self._vae, name)
        if name not in ("encode", "decode", "encode_tiled", "decode_tiled") or not callable(value):
            return value
        op = name.split("_")[0]

        @functools.wraps(value)                                 # its options stay visible to inspect.signature
        def run(*args, **kwargs):
            out, note, done = _in_fp32(self._vae, op, lambda: value(*args, **kwargs))
            self._log.append((f"{self._label} {op}", note.lstrip("; "), done))
            return out
        return run


def fp32_line(log, choice):
    """One sentence for the report: what really ran in float32."""
    failed = sorted({f"{step}: {note}" for step, note, done in log if not done})
    if failed:
        return "WARNING: 'hdr' is on, so every VAE step should run in fp32, but not here: " + "; ".join(failed)
    steps = ", ".join(f"{step} x{n}" for step, n in Counter(step for step, _, _ in log).items())
    return f"every VAE step ran in fp32 because 'hdr' is on ({steps}); decode_precision {choice!r} was not used"


def _decode(samples, decoder, fast_vae_name, vae, precision=None, clamp_output=True, fast_fp32=False):
    video, _ = OR._h3_video(samples, "H3 Open Regen decode")
    if decoder == DECODERS[1]:
        images, rep = OR.fast_decode(samples, OR.load_fast_vae(OR._full_path("vae", fast_vae_name)), vae=vae,
                                     clamp_output=clamp_output, fp32=fast_fp32)
        if fast_fp32 and isinstance(vae, Fp32VAE) and not rep.startswith("fallback"):
            vae._log.append(("fast decoder", "fp32", True))
        elif precision == DECODE_PRECISIONS[1]:
            rep += "; fp32 decode NOT applied (the fast decoder has no precision switch)"
        return images, rep
    if precision is None or precision == DECODE_PRECISIONS[0]:
        images, note = _vae_decode_maybe_unclamped(vae, video, clamp_output=clamp_output), ""
    else:
        images, note = _core_decode(vae, video, precision, clamp_output=clamp_output)
    if images.ndim == 5:
        images = images.reshape(-1, *images.shape[-3:])
    return images, f"core H3 VAE decode: {tuple(video.shape)} latent -> {images.shape[0]} frames" + note


def run(model, clip, vae, audio_vae, images, fps, prompt, mode, size_by, width, height, megapixels, aspect,
        custom_ratio, fit, anchor, upscaler, max_frames=0, seed=REGEN_SEED, decoder=DECODERS[0],
        fast_vae_name="", colour_lock=1.0, upscale_precision="bf16", save_latent=False, audio=None,
        lora_dtype="bf16", sampler_fn=None, colour_method="global", decode_precision=DECODE_PRECISIONS[0],
        input_space="auto", scale=2.0):
    """The whole pipeline without the HDR output; returns (images, audio, latent, report)."""
    return run_hdr(model, clip, vae, audio_vae, images, fps, prompt, mode, size_by, width, height, megapixels, aspect,
                   custom_ratio, fit, anchor, upscaler, max_frames, seed, decoder, fast_vae_name, colour_lock,
                   upscale_precision, save_latent, audio, lora_dtype, sampler_fn, colour_method, decode_precision,
                   input_space, scale)[:4]


def run_hdr(model, clip, vae, audio_vae, images, fps, prompt, mode, size_by, width, height, megapixels, aspect,
            custom_ratio, fit, anchor, upscaler, max_frames=0, seed=REGEN_SEED, decoder=DECODERS[0],
            fast_vae_name="", colour_lock=1.0, upscale_precision="bf16", save_latent=False, audio=None,
            lora_dtype="bf16", sampler_fn=None, colour_method="global", decode_precision=DECODE_PRECISIONS[0],
            input_space="auto", scale=2.0, hdr=None, hdr_model=None, hdr_sampler_fn=None):
    """The whole pipeline; returns (images, audio, latent, report, hdr_images, hdr_info); the last two are None while `hdr`
    is off. `sampler_fn` / `hdr_sampler_fn` are injectable for tests."""
    choice = mode.get("mode") if isinstance(mode, dict) else mode
    if choice not in (MODE_REGEN, MODE_IC):
        raise ValueError(f"H3 Open Regen: mode must be {MODE_REGEN!r} or {MODE_IC!r}")
    opts = mode if isinstance(mode, dict) else {}
    ic = choice == MODE_IC
    need = "ic_lora" if ic else "lora_name"
    if not opts.get(need) or str(opts.get(need)).startswith("("):
        raise ValueError(f"H3 Open Regen: pick the {'IC' if ic else 'Open-H3-Regenerate'} LoRA ({need}); put it in "
                         "models/loras first")
    lines = [f"mode: {choice}"]
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[0] == 0:
        raise ValueError("H3 Open Regen: no frames - connect the draft's IMAGE batch")

    # 1. draft: resample/truncate BEFORE resizing to save RAM; apply invertible 32-bit HDR bridge if HDR
    in_n = int(images.shape[0])
    fps_f = float(fps)
    if fps_f > 0 and abs(fps_f - core.FPS) > 1e-3:
        if ic:
            out_n = max(1, int(in_n * core.FPS / fps_f))
            while out_n > 1 and int((out_n - 1) * fps_f / core.FPS) >= in_n:
                out_n -= 1
            sel_idx = [int(i * fps_f / core.FPS) for i in range(out_n)]
        else:
            sel_idx = core.resample_indices(in_n, fps_f)
        if int(max_frames) > 0:
            sel_idx = sel_idx[:int(max_frames)]
        images_sel = images[sel_idx]
    else:
        images_sel = images[:int(max_frames)] if int(max_frames) > 0 else images

    bad_px = 0
    if OH.wanted(hdr):
        bad_px = OH.count_bad(images_sel)       # cleaned frame by frame where they are read
    src_hdr_full = images_sel
    is_hdr_mode = HP.uses_bridge(images_sel, input_space)
    hdr_state, cut, doubt = None, 0.0, ""
    if is_hdr_mode:
        hdr_state = HP.fit_clip(images_sel, input_space)
        lines.append(f"HDR bridge active ({input_space}): L_max={hdr_state['L_max']:.2f} (32-bit invertible shoulder + guided log2 gain-map)")
        why = HF.can_decode_unclamped(vae)      # asked before sampling: a finished run is never lost to this
        if why:
            raise ValueError(f"H3 Open Regen: this picture is HDR, but the connected VAE cuts every pixel at white: {why}. "
                             "Connect the MiniMax H3 video VAE (or CrispVAE) to 'vae', or set input_space to srgb_0_1 to "
                             "work in SDR.")
    else:
        cut = _share_above_white(images_sel)
        if OH.wanted(hdr) and str(input_space or "auto") == "auto":
            doubt = OH.linear_doubt(images_sel, cut)
    job = OH.Job(hdr, model, hdr_model, ic, is_hdr_mode, OR._files("loras"), bad_px)
    vae_log = []
    if job.on:                                  # the owner's rule: with HDR every VAE step is fp32, whatever decode_precision says
        vae, audio_vae = Fp32VAE(vae, "video", vae_log), audio_vae and Fp32VAE(audio_vae, "audio", vae_log)

    if aspect == "source":   # plan from the draft's TRUE ratio, not the 32 px canvas's rounded one
        aspect, custom_ratio = "custom", f"{int(images.shape[2])}:{int(images.shape[1])}"
    eff_scale = max(1.0, min(4.0, float(scale if scale is not None else 2.0)))

    def plan_for(cells):
        try:
            return A.plan(cells, size_by, int(width), int(height), eff_scale, float(megapixels), aspect, custom_ratio, fit, anchor)
        except A.SizingError as exc:
            raise ValueError(f"H3 Open Regen: {exc}") from None

    cw, chh = draft_canvas(int(images.shape[2]), int(images.shape[1]))
    checked = None
    if job.on:                                  # RAM and disk, before the first large copy is made
        kept_w, kept_h = core.draft_size("keep", cw, chh)
        checked = plan_for((kept_h // 16, kept_w // 16)).out_px
        job.check_size(int(images_sel.shape[0]), *checked, draft_px=kept_w * kept_h)
    if is_hdr_mode and not job.on:              # as before, to the last bit: frame by frame the vectorised log rounds differently
        coded, hdr_state = HP.compress_hdr_for_sdr(images_sel, input_space=input_space)
        hdr_state["pos_src"] = hdr_state["neg_src"] = None
        frames = _resize_frames(coded, cw, chh, clamp_sdr=False)
        del coded
    elif is_hdr_mode or bad_px:                 # one frame at a time: a coded copy of a 4K clip would not fit beside it
        frames = None
        for i in range(int(images_sel.shape[0])):
            _c2c_interrupt_check()  # L9.525 Stop button
            part = OH.clean_frame(images_sel[i:i + 1]) if bad_px else images_sel[i:i + 1]
            part = _resize_frames(HP.code_frame(part, hdr_state) if is_hdr_mode else part, cw, chh, clamp_sdr=not is_hdr_mode)
            if frames is None:
                frames = torch.empty((int(images_sel.shape[0]),) + tuple(part.shape[1:]), dtype=part.dtype, device=part.device)
            frames[i:i + 1] = part
    else:
        frames = _resize_frames(images_sel, cw, chh)
    min_real = R.MIN_REAL_FRAMES if ic else 0
    draft, real, dw, dh, rep = OR.prepare_draft(frames, "keep (snap to 32)", int(max_frames), core.FPS,
                                                fps_map=OR.FPS_MAPS[1] if ic else OR.FPS_MAPS[0],
                                                min_real_frames=min_real, clip_wide=job.on)
    del frames
    if not job.on:          # the older nodes' warning does not fit here: this node codes HDR before the VAE
        rep = "\n".join(x for x in rep.split("\n") if x != R.HDR_WARNING)
    padded = int(draft.shape[0])
    if cut:
        now = "are cut to white" if float(draft.max()) <= 1.01 else \
            "stay as they are (the source already has the size of the draft canvas)"
        lines.append(f"input read as an SDR picture (input_space {input_space}): {100 * cut:.4f} % of its pixels are "
                     f"above 1.0 and {now}. If that is light, set input_space to linear_hdr")
    lines += [f"draft canvas {dw}x{dh} px (source {images.shape[2]}x{images.shape[1]})", rep]

    # 2. encode + plan + upscale
    latent = {"samples": vae.encode(draft[:, :, :, :3])}
    src_cells = tuple(int(v) for v in OR._h3_video(latent, "H3 Open Regen")[0].shape[-2:])
    plan = plan_for(src_cells)
    lines.append(plan.report())
    mid = _intermediate_cells(plan.content_cells, src_cells)
    if mid is not None:
        latent, r1 = LU.upscale(latent, "model", upscaler, 0, 0, "auto", upscale_precision, 0, 4, True, cells=mid)
        lines.append(f"upscale pass 1 -> {mid[1] * 16}x{mid[0] * 16} px\n  " + r1.replace("\n", "\n  "))
    latent, r2 = LU.upscale(latent, "model", upscaler, 0, 0, "auto", upscale_precision, 0, 4, True,
                            cells=plan.content_cells)
    lines.append("upscale -> target\n  " + r2.replace("\n", "\n  "))
    latent, note = LU.frame(latent, plan, "edge")
    if note:
        lines.append(note)
    out_w, out_h = plan.out_px

    def place(i, clip_frames=None, clamp_sdr=not is_hdr_mode):
        """Source frame i cropped / padded like the output, float32 on the CPU (made when it is needed, never the whole clip)."""
        clip_frames = src_hdr_full if clip_frames is None else clip_frames
        i = min(i, int(clip_frames.shape[0]) - 1)
        frame = OH.clean_frame(clip_frames[i:i + 1]) if bad_px else clip_frames[i:i + 1]
        return _reference_for_lock(frame, plan, 1, clamp_sdr=clamp_sdr)[0]

    if job.on:
        if (out_w, out_h) != checked:
            job.check_size(real, out_w, out_h)
        if job.lora is not None:
            if OH.any_clipped(src_hdr_full, job.aces):
                job.sample_draft(clip, vae, audio_vae, place, real, out_w, out_h, hdr_sampler_fn)
            else:
                job.notes.append("the source has no clipped pixels, so the HDR LoRA pass was skipped: it could add nothing")

    # 3. conditioning, target latent, model, sigmas
    if ic:
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo, MiniMaxH3SigmaShift
        from mmx_utils.resample import float_core_references
        with float_core_references():  # full precision, core range (L9.671)
            cond, ref_latent = _out(MiniMaxH3ReferenceToVideo.execute(
                clip=clip, prompt=R.build_prompt(prompt), width=out_w, height=out_h, length=padded,
                ref_image_size="match", vae=vae, audio_vae=audio_vae, ref_videos={"ref_video_0": draft}))[:2]
        target, frames_n, rrep = OR.refine_latent(latent, OR.AUDIO_MODES[0], audio_vae, None,
                                                   reference_latent=ref_latent)
        m, lrep = OR.apply_lora_recipe(model, opts.get("ic_lora"), 1.0,
                                       torch.bfloat16 if lora_dtype == "bf16" else torch.float32,
                                       opts.get("speed_lora", "none"), 1.0, opts.get("sharp_lora", "none"), 1.0)
        m = _out(MiniMaxH3SigmaShift.execute(m, *IC_SHIFT))[0]
        sig, _ = R.build_sigmas(str(opts.get("ic_grid", "up3")), "")
        lrep.append(f"SigmaShift video {IC_SHIFT[0]:g} / audio {IC_SHIFT[1]:g}")
    else:
        tokens = clip.tokenize(prompt or "")
        cond = clip.encode_from_tokens_scheduled(tokens)
        target, frames_n, rrep = OR.refine_latent(latent, OR.AUDIO_MODES[0], audio_vae, None)
        m, lrep = OR.apply_lora_recipe(model, opts.get("lora_name"), 1.0,
                                       torch.bfloat16 if lora_dtype == "bf16" else torch.float32)
        curve = opts.get("curve_name", OR.NO_CURVE)
        if curve and curve != OR.NO_CURVE:
            table_choice = opts.get("curve_table", OR.OWN_TABLE)
            table = None if table_choice == OR.OWN_TABLE else OR.read_table(OR._full_path("diffusion_models",
                                                                                            table_choice))
            lrep.append(OR.apply_curves(m, OR._full_path("loras", curve), table, 1.0))
        else:
            lrep.append("Sharp curve branches: off")
        sig = core.refine_sigmas(int(opts.get("steps", 3)), float(opts.get("start_sigma", 0.8)))
    sigmas = torch.tensor(sig, dtype=torch.float32)
    lines += lrep + [rrep, "sigmas: " + ", ".join(f"{v:.6f}" for v in sig) + f" (Euler, CFG 1, seed {int(seed)})"]

    # 4. sample with core's own SamplerCustomAdvanced path
    if sampler_fn is None:
        import comfy.samplers
        from comfy_extras.nodes_custom_sampler import Guider_Basic, Noise_RandomNoise, SamplerCustomAdvanced
        guider = Guider_Basic(m)
        guider.set_conds(cond)
        refined = _out(SamplerCustomAdvanced.execute(Noise_RandomNoise(int(seed)), guider,
                                                     comfy.samplers.sampler_object("euler"), sigmas, target))[0]
    else:
        refined = sampler_fn(m, cond, sigmas, target, int(seed))
    if save_latent:
        OR.MiniMaxH3_OpenRegenSaveLatent.execute(refined, real, "open_h3_regen", audio)
        lines.append("refined latent saved to output/open_h3_latents/ before decoding")

    # 5. decode, finish, HDR re-expansion, colour lock
    if is_hdr_mode:                             # the lock reads the source itself; RAM for the decode
        draft = None

    def finish():
        decoded, drep = _decode(refined, decoder, fast_vae_name, vae, DECODE_PRECISIONS[0] if job.on else decode_precision,
                                clamp_output=not is_hdr_mode, fast_fp32=job.on)
        lines.append(drep)
        kept, sound, frep = OR.finish_frames(decoded, real, "none", audio)
        del decoded
        lines.append(frep)
        if is_hdr_mode:
            kept = _reexpand(kept, hdr_state, place)
            lines.append(f"HDR re-expanded: range [{float(kept.min()):.4f}, {float(kept.max()):.4f}] (32-bit float, zero SDR clamp)")
        if float(colour_lock) > 0:
            ref = _PlacedClip(src_hdr_full if is_hdr_mode else draft, real, lambda i, clip_frames: place(i, clip_frames))
            before = _colour_error(kept, ref)
            own = kept.is_inference() == torch.is_inference_mode_enabled()
            kept = CL.lock(kept, ref, float(colour_lock), method=colour_method, inplace=own)
            lines.append(f"colour lock {float(colour_lock):g} ({colour_method}): mean colour difference to the draft {before:.4f} -> "
                         f"{_colour_error(kept, ref):.4f} (low frequencies only; not clamped)")
        lines.append(f"output: {kept.shape[0]} frames {kept.shape[2]}x{kept.shape[1]} px at 24 fps")
        if not job.on:
            return kept, sound, None, None
        inside = None
        if plan.mode == "pad":
            (oh, ow), (oy, ox), (ch_, cw_) = plan.out_cells, plan.offset_cells, plan.content_cells
            inside = (oy / oh, (oy + ch_) / oh, ox / ow, (ox + cw_) / ow)
        frames_hdr, text, info, notes = job.finish(kept, place, inside)
        lines.extend(notes)
        lines.append(fp32_line(vae_log, decode_precision))
        lines[:0] = [doubt] * bool(doubt) + [f"hdr_images: {HF.describe(info)}", OH.slot0_line(kept, is_hdr_mode)]
        return kept, sound, frames_hdr, text

    def keep_latent():
        """Sentence for an error or the log. A failed save never hides what went wrong before it."""
        if save_latent:
            return "The finished latent was saved before decoding (output/open_h3_latents/)."
        try:
            name = OR.save_refined(refined, real, "open_h3_regen", audio)
        except Exception as err:  # noqa: BLE001
            return f"Saving the finished latent failed too: {type(err).__name__}: {err}"
        return (f"The finished latent is saved as output/{OR.LATENT_DIR}/{name}; load it with H3 Open Regen · Load Refined "
                "Latent, no new sampling needed.")

    try:
        kept, sound, hdr_images, hdr_info = finish()
    except Exception as exc:
        if not (is_hdr_mode or job.on):
            raise
        raise RuntimeError(f"H3 Open Regen: sampling finished, but the HDR decode after it failed: {exc}\n{keep_latent()}"
                           + job.left_over()) from exc
    except BaseException:                       # Stop: ComfyUI shows no text for it, so the log says what is kept
        if job.on:
            LOG.warning("H3 Open Regen: stopped after sampling. %s%s", keep_latent(), job.left_over())
        raise
    if not job.on:
        lines.insert(0, OH.slot0_line(kept, is_hdr_mode) + ". hdr_images is off; set 'hdr' to auto to get scene-linear frames "
                                                          "with light above white there")
    return kept, sound, refined, "\n".join(lines), hdr_images, hdr_info


class _PlacedClip:
    """A clip cropped / padded like the output for the colour lock, one frame made at a time (never the whole clip)."""
    ndim = 4

    def __init__(self, frames, count, place):
        self.frames, self.count, self.place = frames, min(int(count), int(frames.shape[0])), place
        self.shape = (self.count,) + tuple(place(0, frames).shape)

    def __iter__(self):
        return (self.place(i, self.frames) for i in range(self.count))

    def __getitem__(self, index):
        return torch.stack([self.place(int(i), self.frames) for i in index])


def _colour_error(images, ref):
    """colour_lock.mean_colour_error at the reference's size, frame by frame."""
    total = n = 0
    for frame, r in zip(images, ref):
        _c2c_interrupt_check()  # L9.525 Stop button
        small = F.interpolate(frame[None, ..., :3].movedim(-1, 1).float(), size=r.shape[:2], mode="area").movedim(1, -1)
        total, n = total + CL.mean_colour_error(small, r[None, ..., :3].float()), n + 1
    return total / max(1, n)


def _reexpand(kept, hdr_state, place):
    """hdr_pipe.reexpand_hdr_from_sdr one frame at a time with the source placed like the output: the same result as on the
    whole clip, without the placed source and its positive and negative copies in RAM."""
    own = kept.dtype == torch.float32 and kept.shape[-1] == 3 and hdr_state["alpha"] is None \
        and kept.is_inference() == torch.is_inference_mode_enabled()
    out = kept if own else None
    for i in range(int(kept.shape[0])):
        _c2c_interrupt_check()  # L9.525 Stop button
        src = torch.nan_to_num(place(i)[None, ..., :3].float(), nan=0.0, posinf=16384.0, neginf=-16384.0).detach().cpu()
        alpha = hdr_state["alpha"]
        state = dict(hdr_state, pos_src=src.clamp_min(0.0), neg_src=src.clamp_max(0.0),
                     alpha=None if alpha is None else place(i, alpha, False)[None])      # cropped / padded like the picture
        frame = HP.reexpand_hdr_from_sdr(kept[i:i + 1], state, radius=8, guide_eps=1e-3)
        if out is None:
            out = torch.empty((int(kept.shape[0]),) + tuple(frame.shape[1:]), dtype=frame.dtype, device=frame.device)
        out[i:i + 1] = frame
    return out


def _lora_list():
    names = OR._files("loras")
    return names or ["(put the LoRA files in models/loras)"]


class MiniMaxH3_OpenRegen(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        loras = _lora_list()
        tables = OR._files("diffusion_models")
        upscalers = LU._spatial_model_names()
        vaes = OR._files("vae") or ["(put fast_h3_vae_noncausal_24l.safetensors in models/vae)"]
        pick = OR._pick
        regen_inputs = [
            io.Combo.Input("lora_name", options=loras, default=pick(loras, "open_h3_regenerate_2k_lora",
                                                                     "open_h3_regenerate"),
                           tooltip="NVIDIA's merged Open-H3-Regenerate-2K LoRA (refiner + Turbo + LMS Sharp)."),
            io.Combo.Input("curve_name", options=[OR.NO_CURVE] + loras,
                           default=R.pick_default(loras, ("sharp_curve_branches",), OR.NO_CURVE),
                           tooltip="LMS Sharp's 50 AdaLN curve branches (part of the reference recipe)."),
            io.Combo.Input("curve_table", options=[OR.OWN_TABLE] + tables,
                           default=R.pick_default(tables, ("ref2va_pruned_int8_convrot", "ref2va_pruned"), OR.OWN_TABLE),
                           tooltip="adaln_t_table the curve branches read (Comfy-Org ref2va pruned checkpoint)."),
            io.Float.Input("start_sigma", default=0.8, min=0.0, max=1.0, step=0.001,
                           tooltip="0.8 stays close to the draft (upstream workflows). 0 = NVIDIA's release grid "
                                   "0.909 / 0.857 / 0.667, which redraws more."),
            io.Int.Input("steps", default=3, min=1, max=8, tooltip="Euler steps (3 = reference)."),
        ]
        ic_inputs = [
            io.Combo.Input("ic_lora", options=loras,
                           default=R.pick_default(loras, ("open_regenerate_2k_ic", "open_h3_regenerate_2k_ic", "regenerate_2k_ic"), loras[0]),
                           tooltip="The Open-H3-Regenerate-2K-IC LoRA (official Diffusers keys or ComfyUI keys)."),
            io.Combo.Input("speed_lora", options=["none"] + loras, default=R.pick_default(loras, ("hyperflow_8step",), "none"),
                           tooltip="Applied first: HyperFlow 8-step (DMAD 4-step accepted)."),
            io.Combo.Input("sharp_lora", options=["none"] + loras, default=R.pick_default(loras, ("minimax_h3_lms",), "none"),
                           tooltip="Applied second: LMS Sharp r64."),
            io.Combo.Input("ic_grid", options=list(R.SIGMAS), default="up3",
                           tooltip="up3: 3 steps from 0.835 (official default); up4; hf8: 8 steps from 1.0."),
        ]
        return io.Schema(
            node_id="MiniMaxH3_OpenRegen",
            has_intermediate_output=True,  # L9.290: core resends the report when the node is served from cache
            display_name="H3 Open Regen (Regenerate + IC)",
            category=CATEGORY,
            description=("Regenerates a draft video at any size and aspect ratio in one node: Open-H3 Regenerate "
                         "(rdh9616) or Regenerate 2K IC (slmonker). Draft in, finished frames and soundtrack out. "
                         "Load the base model with UNET Loader: FL2VA for Regenerate, Ref2VA for IC."),
            search_aliases=["open h3 regenerate", "regenerate 2k ic", "h3 upscale video", "open regen"],
            inputs=[
                io.Model.Input("model", tooltip="MiniMax H3 base model: FL2VA (Regenerate) or Ref2VA (IC)."),
                io.Clip.Input("clip", tooltip="The MiniMax H3 text encoder."),
                io.Vae.Input("vae", tooltip="MiniMax H3 video VAE (encode, and decode with the core decoder)."),
                io.Vae.Input("audio_vae", tooltip="MiniMax H3 audio VAE (the pinned silence stream)."),
                io.Image.Input("images", tooltip="The draft's frames."),
                io.Float.Input("fps", default=24.0, min=1.0, max=240.0, step=0.001,
                               tooltip="The draft's frame rate (Get Video Components fps); resampled to 24."),
                io.String.Input("prompt", multiline=True, default="",
                                tooltip="What the draft shows. IC adds the official task text in front."),
                io.DynamicCombo.Input("mode", options=[io.DynamicCombo.Option(MODE_REGEN, regen_inputs),
                                                       io.DynamicCombo.Option(MODE_IC, ic_inputs)],
                                      tooltip="Regenerate: rdh9616's recipe. IC: the 2K IC recipe (the draft is "
                                              "<Video 1> of a Reference to Video pass)."),
                io.Combo.Input("size_by", options=list(A.SIZE_BY), default="megapixels",
                               tooltip="megapixels: keep the chosen aspect at this pixel count (3.69 = 2560x1440). "
                                       "width / height: exact size. scale: the draft size times 'scale'... use "
                                       "megapixels for 'keep aspect'."),
                io.Float.Input("megapixels", default=3.69, min=0.3, max=33.0, step=0.01,
                               tooltip="Target pixel count in millions (aspect from 'aspect'). 2K = 3.69, "
                                       "1080p = 2.07, 4K = 8.29.",
                               extra_dict={"c2c_show_if": {"size_by": ["megapixels"]}}),
                io.Combo.Input("aspect", options=list(A.ASPECTS), default="source",
                               tooltip="source: the draft's own ratio. A preset, or custom (custom_ratio).",
                               extra_dict={"c2c_show_if": {"size_by": ["megapixels", "scale"]}}),
                io.String.Input("custom_ratio", default="2.39:1", tooltip="aspect = custom: W:H or a decimal.",
                                extra_dict={"c2c_show_if": {"size_by": ["megapixels", "scale"], "aspect": ["custom"]}}),
                io.Int.Input("width", default=2560, min=64, max=8192, step=32,
                             tooltip="size_by = width / height: output width (32 px grid).",
                             extra_dict={"c2c_show_if": {"size_by": ["width / height"]}}),
                io.Int.Input("height", default=1440, min=64, max=8192, step=32,
                             tooltip="size_by = width / height: output height (32 px grid).",
                             extra_dict={"c2c_show_if": {"size_by": ["width / height"]}}),
                io.Combo.Input("fit", options=list(A.FITS), default="contain",
                               tooltip="When the draft's ratio differs from the target: contain (whole picture), "
                                       "crop (fill, cut at anchor), pad (border regenerated), stretch, auto."),
                io.Combo.Input("anchor", options=list(A.ANCHORS), default="center", advanced=True,
                               tooltip="crop / pad: where the picture sits.",
                               extra_dict={"c2c_show_if": {"fit": ["crop", "pad"]}}),
                io.Combo.Input("upscaler", options=upscalers, default=pick(upscalers, "minimax_h3_latent_upscaler_3d"),
                               tooltip="The H3 3D latent upscaler (models/latent_upscale_models)."),
                io.Int.Input("max_frames", default=0, min=0, max=3600,
                             tooltip="Frames kept after resampling to 24 fps; 0 = all (H3: 5-15 s per pass).",
                             extra_dict={"c2c_section": "Frames"}),
                io.Int.Input("seed", default=REGEN_SEED, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True,
                             tooltip="Refine noise seed."),
                io.Combo.Input("decoder", options=list(DECODERS), default=DECODERS[0],
                               tooltip="core H3 VAE: the released decoder (best fidelity). fast: NVIDIA's distilled "
                                       "24-layer decoder (faster, slightly lossy).",
                               extra_dict={"c2c_section": "Decode"}),
                io.Combo.Input("fast_vae_name", options=vaes, default=pick(vaes, "fast_h3_vae_noncausal"),
                               advanced=True, tooltip="decoder = fast: fast_h3_vae_noncausal_24l.safetensors.",
                               extra_dict={"c2c_show_if": {"decoder": [DECODERS[1]]}}),
                io.Float.Input("colour_lock", default=1.0, min=0.0, max=1.0, step=0.05,
                               tooltip="Puts the draft's large-scale colour and brightness back (fine detail kept, "
                                       "nothing clamped). 0 = off.", extra_dict={"c2c_section": "Colour"}),
                io.Combo.Input("colour_method", options=list(CL.METHODS), default="global", advanced=True,
                               tooltip="global: per-frame colour offset + broad contrast from the draft (no halos). "
                                       "local: also fixes regional drift; a tiny very bright highlight can get a "
                                       "soft halo."),
                io.Combo.Input("upscale_precision", options=["bf16", "fp16", "fp32"], default="bf16", advanced=True,
                               tooltip="Latent upscaler precision (reference: bf16)."),
                io.Combo.Input("lora_dtype", options=["bf16", "fp32"], default="bf16", advanced=True,
                               tooltip="RAM copy of the LoRA factors (bf16 6.2 GB, fp32 12.4 GB for the merged LoRA)."),
                io.Boolean.Input("save_latent", default=False, advanced=True,
                                 tooltip="Save the refined latent to output/open_h3_latents/ before decoding, so a "
                                         "failed decode never costs the refine."),
                io.Audio.Input("audio", optional=True, tooltip="The draft's soundtrack; cut to the kept frames."),
                io.Combo.Input("decode_precision", options=list(DECODE_PRECISIONS), default=DECODE_PRECISIONS[0],
                               optional=True, advanced=True,
                               tooltip="decoder = core: 'vae dtype' decodes as loaded (unchanged). fp32 runs this "
                                       "decode in float32 (the core H3 VAE tiles internally: 256 px tiles, 17-frame "
                                       "chunks) for 2K / 4K and HDR plates; more VRAM and time. Quantized or "
                                       "dynamic-weight VAEs stay at their dtype (said in the report).",
                               extra_dict={"c2c_show_if": {"decoder": [DECODERS[0]]}}),
                io.Combo.Input("input_space", options=["auto", "srgb_0_1", "linear_hdr"], default="auto",
                               optional=True, advanced=True,
                               tooltip="auto: activates the invertible 32-bit HDR bridge when values exceed [0,1]. "
                                       "linear_hdr: forces HDR bridge. srgb_0_1: SDR pass-through."),
                io.Float.Input("scale", default=2.0, min=1.0, max=4.0, step=0.1,
                               optional=True,
                               tooltip="size_by = scale: spatial upscale multiplier applied to draft canvas.",
                               extra_dict={"c2c_show_if": {"size_by": ["scale"]}}),
                *OH.schema_inputs(loras),
            ],
            outputs=[io.Image.Output("images", tooltip="Regenerated frames at 24 fps, real frames only."),
                     io.Audio.Output("audio", tooltip="The draft's soundtrack cut to the kept frames (None when "
                                                      "no audio is connected)."),
                     io.Latent.Output("latent", tooltip="The refined H3 AV latent (for re-decoding)."),
                     io.String.Output("report", tooltip="Every step's sizes, files, sigmas and the colour lock."),
                     *OH.schema_outputs()],
            hidden=[io.Hidden.dynprompt, io.Hidden.unique_id],  # only to refuse an unknown word in 'hdr' (never saved)
        )

    @classmethod
    def execute(cls, model, clip, vae, audio_vae, images, fps, prompt, mode, size_by, megapixels, aspect,
                custom_ratio, width, height, fit, upscaler, max_frames, seed, decoder, colour_lock,
                anchor="center", fast_vae_name="", upscale_precision="bf16", lora_dtype="bf16", save_latent=False,
                audio=None, colour_method="global", decode_precision=DECODE_PRECISIONS[0],
                input_space="auto", scale=2.0, hdr=None, hdr_model=None) -> io.NodeOutput:
        OH.check_raw(getattr(cls, "hidden", None))
        imgs, sound, latent, report, light, info = run_hdr(
            model, clip, vae, audio_vae, images, fps, prompt, mode, size_by, width, height, megapixels, aspect,
            custom_ratio, fit, anchor, upscaler, max_frames, seed, decoder, fast_vae_name, colour_lock, upscale_precision,
            save_latent, audio, lora_dtype, colour_method=colour_method,
            decode_precision=decode_precision or DECODE_PRECISIONS[0], input_space=input_space or "auto",
            scale=2.0 if scale is None else scale, hdr=hdr, hdr_model=hdr_model)
        LOG.info(report)
        if info is None:
            light, info = OH.blocked()
        return io.NodeOutput(imgs, sound, latent, report, light, info, ui={"text": [report]})


NODES = [MiniMaxH3_OpenRegen]
