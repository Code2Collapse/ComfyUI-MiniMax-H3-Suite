# PORTED FROM: third_party/ComfyUI-Viggle-Remake/nodes.py (Apache-2.0, Viggle Remake authors); see CREDITS.md and
# THIRD_PARTY_LICENSES. RemakeConditioning / KeyframeUntil / Noise / Prefix reproduce the reference nodes; H3 Remake
# Replace (the anchor -> plate window adapter) is original GPL-3.0 code built on them.
"""H3 Remake: Viggle Remake on ComfyUI's built-in MiniMax H3, plus the Suite's replacement adapter.

Load the Remake LoRA with core LoraLoaderBypassModelOnly (merging it into bf16 weights rounds part of the update away
and the output comes out softer - the reference's own note).

    H3 Remake Conditioning (Viggle)  the source clip as <Video 1> (text-only labels), images as <Picture N>, optional pins
                                     (keyframes), the source soundtrack held clean
    H3 Remake Keyframe Until         drops the keyframes once sigma < keyframe_until
    H3 Remake Noise                  the reference script's noise order, so a seed gives the same video
    H3 Remake Prefix                 the previous take's frames open this render, held clean
    H3 Remake Replace                approved anchor + plate window -> the above, in the window's own framing (zero
                                     offset), chunked by the H3 Job Controller; character, face / head, item / prop

Design: docs/PLAN_h3_replacement_quality.md sections 2-3. Image quality is NOT verified on H3 weights.
"""

from __future__ import annotations

import json
import logging
import sys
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

from mmx_utils import remake as R  # noqa: E402
from mmx_utils.family_presets import build_six_section_prompt  # noqa: E402
from mmx_utils.resample import common_upscale_float  # noqa: E402

_IMPORT_ERROR: Exception | None = None
try:
    import comfy.audio
    import comfy.nested_tensor
    import comfy.patcher_extension
    import comfy.utils
    import node_helpers
except Exception as _e:  # noqa: BLE001 - the comfy_kitchen skew raises AttributeError, not ImportError
    _IMPORT_ERROR = _e

CATEGORY = "MiniMax H3/Replace"
log = logging.getLogger(__name__)
WRAPPER_KEY = "mmx_remake_keyframe_until"


def _l9532_inputs() -> list:
    """L9.532 (appended last, optional; defaults = the old output, bit for bit)."""
    return [
        io.Boolean.Input("lock_anchor_frame", default=False, optional=True,
                         tooltip="Pin the anchor / ref_1 into latent frame 0 (H3's 1-frame token) with noise mask "
                                 "1 - anchor_lock_strength. bidirectional: both passes (anchor at frame 0). standard: "
                                 "only when the anchor / a pin is at frame 0; a mid-clip pin is NOT written to frame 0 "
                                 "(the report recommends keyframe_mode='bidirectional'). Off = unchanged."),
        io.Float.Input("anchor_lock_strength", default=1.0, min=0.0, max=1.0, step=0.05, optional=True,
                       tooltip="With lock_anchor_frame: 1.0 = hard pin-to-pin (frame-0 mask 0); 0.85 = lets "
                               "lighting / grain adapt a little."),
        io.Combo.Input("backward_audio_mode", options=list(R.BACKWARD_AUDIO_MODES), default="reversed", optional=True,
                       tooltip="bidirectional only: 'reversed' = the backward pass hears the reversed soundtrack (old "
                               "behaviour); 'silence' = it hears silence so reversed speech never drives the lips. "
                               "The forward pass always keeps the real audio. For the final soundtrack connect the "
                               "original audio to H3 Bidirectional Join's original_audio."),
        io.Int.Input("ref_short_edge", default=0, min=0, max=2048, step=32, optional=True,
                     tooltip="0 = the pictures at short_edge (unchanged). > 0 = <Picture N> encoded at this short "
                             "edge (e.g. 2048) to keep skin / micro texture while the video canvas stays smaller. "
                             "Image quality not A/B verified."),
    ]


def _tail_pad_input():
    """L9.588 (appended last, optional; 'repeat' = the old output, bit for bit)."""
    return io.Combo.Input("tail_pad", options=list(R.TAIL_PAD_MODES), default="repeat", optional=True,
                          tooltip="bidirectional only: how a pass shorter than 17k+5 is padded (the padding frames "
                                  "are generated, then dropped by H3 Bidirectional Join). repeat = the last frame "
                                  "frozen (old behaviour); reflect = mirrored back once (frame -2, -3 ...), then held; "
                                  "ping-pong = keeps bouncing so the motion never freezes. Image quality not A/B "
                                  "verified.")


def _warn(notes: list[str], who: str) -> None:
    for n in notes:
        log.warning("%s: %s", who, n)


def _lock_lat(lat: dict, anchor_latent: torch.Tensor, strength: float, who: str) -> dict:
    video, za = lat["samples"].unbind()
    vmask, amask = lat["noise_mask"].unbind()
    try:
        video, vmask = R.lock_anchor_latent(video, vmask, anchor_latent, strength)
    except R.RemakeError as exc:
        raise _err(who, exc) from exc
    return {"samples": comfy.nested_tensor.NestedTensor((video, za)),
            "noise_mask": comfy.nested_tensor.NestedTensor((vmask, amask))}


_MID_PIN_NOTE = ("lock_anchor_frame: the pin is not at frame 0, so it is NOT written into latent frame 0 (that would "
                 "move it in time); standard keyframe conditioning kept - use keyframe_mode='bidirectional' for a true "
                 "pin-to-pin lock of a mid-clip frame.")


_NO_PIN_NOTE = ("lock_anchor_frame: no pins are set, so there is no anchor picture to lock into latent frame 0; "
                "set pins (e.g. '0') to lock picture 1.")


def _need_comfy(who: str) -> None:
    if _IMPORT_ERROR is not None:
        raise RuntimeError(f"{who} needs ComfyUI's MiniMax H3 support, which could not be imported ({_IMPORT_ERROR}).")


def _err(who: str, exc: Exception) -> ValueError:
    return ValueError(f"{who}: {exc}")


# ── shared builders (one implementation for the faithful node and the adapter) ─────────────────────────────────────

def _resize(image: torch.Tensor, width: int, height: int, method: str = "lanczos", crop: str = "disabled"):
    # L8.57: Lanczos in float (mmx_utils/resample.py) - core's goes through 8-bit PIL, clipping HDR above 1.0 and
    # quantising (docs/PLAN_h3_zero_offset.md, Z2). Same sampling geometry as the reference; other methods are core's.
    return common_upscale_float(image.movedim(-1, 1), int(width), int(height), method, crop).movedim(1, -1)


def _cover(image: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Scale to cover the canvas, then centre-crop with (src - dst) // 2 (the reference's cover)."""
    h, w = image.shape[1], image.shape[2]
    s = max(width / w, height / h)
    sw, sh = max(width, round(w * s)), max(height, round(h * s))
    left, top = (sw - width) // 2, (sh - height) // 2
    return _resize(image, sw, sh)[:, top:top + height, left:left + width]


def _fit_keyframe(r: torch.Tensor, width: int, height: int, i: int, legacy: bool) -> torch.Tensor:
    """A picture pinned as a keyframe, onto the canvas. legacy (the reference): picture 1 stretched, the rest
    cover-cropped. L9.569 default: picture 1 is stretched exactly as before when its aspect is within
    R.ASPECT_TOLERANCE of the canvas (a 16:9 ref_1 on 832x480 is unchanged); any real aspect mismatch is cover-fit
    instead, so a 1:1 ref_1 on any canvas is never squeezed. The rest are cover-cropped in both modes."""
    rh, rw = int(r.shape[1]), int(r.shape[2])
    if (rh, rw) == (int(height), int(width)):
        return r
    if i == 0 and (legacy or R.near_aspect(rw, rh, width, height)):
        return _resize(r, width, height)
    return _cover(r, width, height)


def _text(clip, nf: int, n_refs: int, prompt: str):
    """Text only: one label per 2 fps block of the source, one per reference, then the prompt, each tokenized alone."""
    segments = R.remake_segments(nf, n_refs, prompt)
    tokens = {"qwen3vl_32b": [[t for s in segments for t in clip.tokenize(s)["qwen3vl_32b"][0]]]}
    return clip.encode_from_tokens_scheduled(tokens)


def _free_vram_for_next_stage(min_free_gb: float = 16.0) -> None:
    """Release cached/stale models between 3D VAE and 64 GB Qwen3-VL 32B so Remake never OOMs even on 96 GB cards."""
    try:
        import comfy.model_management as _mm
        if torch.cuda.is_available():
            free_b, _ = torch.cuda.mem_get_info()
            if free_b < float(min_free_gb) * (1024 ** 3):
                # L9.608 X56: let core free only what is needed (LRU) instead of evicting every cached model,
                # which reloaded the DiT from disk/RAM on every queue on 24-32 GB cards.
                _mm.free_memory(float(min_free_gb) * (1024 ** 3), _mm.get_torch_device())
        _mm.soft_empty_cache()
    except Exception:
        pass


def _ref_blocks(vae, source: torch.Tensor, refs: list[torch.Tensor], se: int, ref_se: int = 0) -> list[dict]:
    """The source on the canvas as the video reference, then the images at their own short edge (rounded to 32).
    ref_se > 0 (L9.532): the pictures at that short edge instead of the video's (e.g. 2048 keeps skin texture).
    L9.569 / L9.608 X54: with ref_se 0 (the default) the pictures follow the canvas's short edge, bit for bit as before
    d19723e (saved workflows keep their conditioning and token count); set ref_short_edge (e.g. 2048) for native
    detail."""
    h, w = int(source.shape[1]), int(source.shape[2])
    z = vae.encode(source)
    blocks = [{"kind": "video", "latent_t": z.shape[2], "latent_h": h // 16, "latent_w": w // 16,
               "ref_audio_t": 0, "latent": z, "audio_latent": None}]
    for r in refs:
        _c2c_interrupt_check()  # L9.525 Stop button
        rh, rw = int(r.shape[1]), int(r.shape[2])
        pic_se = int(ref_se) if int(ref_se) > 0 else (int(se) if int(se) > 0 else min(h, w))
        tw, th = R.ref_canvas(rh, rw, pic_se)
        r = r if (rh, rw) == (th, tw) else _resize(r, tw, th)
        blocks.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16, "latent": vae.encode(r)})
    return blocks


def _audio_latent(audio_vae, audio, nf: int) -> torch.Tensor:
    wav = R.prepare_wav(audio, nf, comfy.audio.resample)
    return audio_vae.encode(wav[None].movedim(1, -1))[..., :R.audio_latent_len(nf)]


def _condition(positive, blocks: list[dict], keyframes: list[dict]):
    values = {"minimax_refs": blocks, "minimax_keyframes": keyframes} if keyframes else {"minimax_refs": blocks}
    return node_helpers.conditioning_set_values(positive, values)


def _nested(video, za, vmask, lock_audio: bool = True):
    amask = torch.zeros_like(za) if lock_audio else torch.ones_like(za)
    return {"samples": comfy.nested_tensor.NestedTensor((video, za)),
            "noise_mask": comfy.nested_tensor.NestedTensor((vmask, amask))}


_SILENT_AUDIO_MODES = ("regenerate_when_silent", "lock_silence (legacy)")


def _silent_audio_input():
    return io.Combo.Input(
        "silent_audio_mode", options=list(_SILENT_AUDIO_MODES), default=_SILENT_AUDIO_MODES[1], optional=True,
        tooltip="What to do with H3's audio stream when no audio is wired (common in audio-free VFX plates). "
                "lock_silence (legacy, default): locks silence with mask=0 for backwards compatibility. "
                "regenerate_when_silent: sets audio noise_mask=1 when audio is unwired so locked digital "
                "silence never suppresses lip opening.",
    )


def _apply_prefix(vae, video: torch.Tensor, vmask: torch.Tensor, px: torch.Tensor):
    """Frames px (on the canvas, k = 17m) become this render's first k frames, clean with noise_mask 0. The VAE
    encodes 17-frame clips and drops the last 3 latents: pad to 17m + 5, keep the first 5m."""
    k = int(px.shape[0])
    n = R.prefix_rows(k)
    clean = vae.encode(torch.cat([px, px[-1:].repeat(5, 1, 1, 1)]))[:, :, :n]
    video, vmask = video.clone(), vmask.clone()
    video[:, :, :n] = clean.to(video)
    vmask[:, :, :n] = 0
    return video, vmask


_UPSCALE_METHODS = ("bilinear", "bicubic", "area", "nearest-exact")
STAGE_EVENT = "mmx.remake.stage"
_BIDI_ORDER = ("backward", "forward", "seam_join")


def _stage2_video(who: str, stage1_latent, target: torch.Tensor, method: str):
    """L9.524 (experimental): the stage-1 sampled video latent resized onto this canvas, through the H3 Latent Upscale
    (Model) interpolation path. The audio half is NOT taken from stage 1: this node's own held-clean soundtrack wins."""
    from mmx_utils import h3_latent_upscaler as U
    from mmx_utils import interrupt_check
    interrupt_check.check()
    if method not in _UPSCALE_METHODS:
        raise ValueError(f"{who}: stage2_method {method!r} is not one of {', '.join(_UPSCALE_METHODS)}.")
    samples = stage1_latent.get("samples") if isinstance(stage1_latent, dict) else None
    if samples is None:
        raise ValueError(f"{who}: stage1_latent has no samples.")
    v1 = samples.unbind()[0] if getattr(samples, "is_nested", False) else samples
    if v1.ndim != 5 or int(v1.shape[1]) != int(target.shape[1]):
        raise ValueError(f"{who}: stage1_latent is not an H3 video latent (shape {tuple(v1.shape)}).")
    if int(v1.shape[2]) != int(target.shape[2]):
        raise ValueError(f"{who}: stage1_latent has {int(v1.shape[2])} latent frames, this pass needs "
                         f"{int(target.shape[2])} (same frames in both stages).")
    h_out, w_out = int(target.shape[3]), int(target.shape[4])
    up = U.interpolate_video(v1.float(), h_out, w_out, method).to(target.dtype)
    interrupt_check.check()
    note = (f"2-stage upscale (experimental, quality not A/B verified): stage-1 latent {int(v1.shape[4])}x"
            f"{int(v1.shape[3])} -> {w_out}x{h_out} cells ({method}); run the sampler at denoise < 1.")
    return up, note


def _emit_stage(node_id, stage: str, pass_name: str) -> None:
    """Progress of the bidirectional passes (Backward -> Forward -> Seam Join) for the UI: comfy's ProgressBar plus a
    PromptServer event ``mmx.remake.stage`` {node, stage, pass, i, n}. Silent outside ComfyUI."""
    n = len(_BIDI_ORDER)
    i = _BIDI_ORDER.index(pass_name) + 1 if pass_name in _BIDI_ORDER else 0
    try:
        comfy.utils.ProgressBar(n, node_id=node_id).update_absolute(i, n)
    except Exception:  # noqa: BLE001 - comfy absent (offline tests) or no executing prompt
        pass
    try:
        import server
        inst = getattr(server.PromptServer, "instance", None)
        if inst is not None:
            inst.send_sync(STAGE_EVENT, {"node": None if node_id is None else str(node_id), "stage": stage,
                                         "pass": pass_name, "i": i, "n": n}, getattr(inst, "client_id", None))
    except Exception:  # noqa: BLE001
        pass


def _node_id(cls):
    try:
        return cls.hidden.unique_id
    except Exception:  # noqa: BLE001
        return None


# ── H3 Remake Conditioning (Viggle) ──────────────────────────────────────────────────────────────────────────────

class MiniMaxH3_RemakeConditioning(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_RemakeConditioning", display_name="H3 Remake Conditioning (Viggle)", category=CATEGORY,
            description="Viggle Remake's conditioning, ported faithfully: the source clip as <Video 1> (text-only "
                        "labels), each image as <Picture N> and, with pins, also a keyframe at that output frame; the "
                        "source soundtrack held clean. Needs the Remake LoRA (Load LoRA bypass). The canvas keeps the "
                        "source's aspect at short_edge (canvas_mode; 'viggle_16_9 (legacy)' = the reference's 832x480 "
                        "/ 1280x736 cover-crop). For plate work prefer H3 Remake Replace.",
            inputs=[
                io.Clip.Input("clip", tooltip="The H3 text encoder (Qwen3-VL). Encodes the text-only labels (<Video 1>, "
                                              "time stamps, <Picture N>) and the prompt, each segment "
                                              "tokenized on its own."),
                io.Vae.Input("vae", tooltip="The H3 video VAE: encodes the source as <Video 1>, each reference picture "
                                            "and each pinned keyframe."),
                io.Vae.Input("audio_vae", tooltip="The H3 audio VAE: encodes the soundtrack (or silence) resampled to "
                                                  "32 kHz stereo; that audio latent is held clean (noise "
                                                  "mask 0)."),
                io.Image.Input("source", tooltip="The source clip's frames, at 24 fps. Supplies motion, camera, framing "
                                                 "and everything the prompt does not change."),
                io.String.Input("prompt", multiline=True, tooltip="The six-section prompt, used verbatim."),
                io.Image.Input("ref_1", tooltip="<Picture 1>: usually a frame of the source painted in an image "
                                                "editor."),
                io.String.Input("pins", default="", tooltip="Optional: one output frame per reference image, e.g. "
                                                            "'12, 190'. Each reference is then pinned as a keyframe at "
                                                            "that frame for the first part of the denoise."),
                io.Int.Input("frames", default=124, min=90, max=345, step=17, tooltip="Output length at 24 fps, 17n+5."),
                io.Int.Input("short_edge", default=480, min=0, max=R.MAX_SHORT_EDGE, step=32,
                             tooltip="The canvas's short edge: 480, 736, or up to 2048 for full H3 native / 1:1 "
                                     "plates; the long side follows the source's own aspect (canvas_mode). 0 = the "
                                     "source's native size, rounded to the 32 grid (short edge capped at 2048)."),
                io.Audio.Input("audio", optional=True, tooltip="The soundtrack kept in the output, usually the source's "
                                                               "own. Silence when not connected."),
                io.Image.Input("ref_2", optional=True,
                               tooltip="<Picture 2>: optional extra reference image (first frame of the batch "
                                       "used), resized to its own aspect at short_edge. Needs a pin when pins "
                                       "are given."),
                io.Image.Input("ref_3", optional=True,
                               tooltip="<Picture 3>: optional extra reference image (first frame of the batch "
                                       "used), resized to its own aspect at short_edge. Needs a pin when pins "
                                       "are given."),
                io.Image.Input("ref_4", optional=True,
                               tooltip="<Picture 4>: optional extra reference image (first frame of the batch "
                                       "used), resized to its own aspect at short_edge. Needs a pin when pins "
                                       "are given."),
                io.Combo.Input("keyframe_mode", options=list(R.KEYFRAME_MODES), default=R.KEYFRAME_MODES[0],
                               optional=True,
                               tooltip="standard: single pass over `frames` frames. bidirectional: splits source at "
                                       "the first pin in `pins` into backward ([pin..0] reversed) and forward "
                                       "([pin..end]) passes so the keyframe sits at frame 0 (H3's 1-frame VAE token) "
                                       "in BOTH passes; connect VAEDecode + report to H3 Bidirectional Join (Viggle)."),
                # L9.524 (appended last, optional; not connected = the old output, bit for bit)
                io.Latent.Input("stage1_latent", optional=True,
                                tooltip="EXPERIMENTAL 2-stage upscale (image quality not A/B verified; standard "
                                        "keyframe_mode only): connect the SAMPLED latent of a first, lower short_edge "
                                        "Remake pass with the same frames. The latent output is then that video "
                                        "upscaled onto this node's canvas (noise mask 1) for a second sampler at "
                                        "denoise < 1; the soundtrack stays held clean. Not connected = unchanged."),
                io.Combo.Input("stage2_method", options=list(_UPSCALE_METHODS), default="bilinear", optional=True,
                               tooltip="EXPERIMENTAL, only with stage1_latent: how the stage-1 video latent is "
                                       "resized (H3 Latent Upscale (Model) interpolation path, no model)."),
                *_l9532_inputs(),
                # L9.569 (appended last, optional)
                io.Combo.Input("canvas_mode", options=list(R.CANVAS_MODES), default=R.CANVAS_MODES[0], optional=True,
                               tooltip="preserve_aspect: near-16:9 sources (within 3%, e.g. 1920x1080) use "
                                       "Viggle's own 832x480 / 1280x736 exactly as before; any other aspect (1:1, 4:3, "
                                       "portrait, ultrawide ...) keeps its own aspect at short_edge, cover-fit (at most "
                                       "half a 32 cell cut per side, nothing stretched); a pinned ref_1 of another "
                                       "aspect is cover-fit, never squeezed. viggle_16_9 (legacy): the reference node "
                                       "exactly - off-size sources "
                                       "cover-cropped onto 832x480 / 1280x736 and ref_1 stretched onto it. A source "
                                       "already on its canvas is used as is in both modes."),
                _tail_pad_input(),                      # L9.588 (appended last, optional)
                _silent_audio_input(),
            ],
            outputs=[io.Conditioning.Output(display_name="positive", is_output_list=True,
                                            tooltip="The encoded prompt with the source (<Video 1>), the "
                                                    "pictures and any pinned keyframes attached. Wire to H3 "
                                                    "Remake Noise and the sampler's guider."),
                     io.Latent.Output(display_name="latent", is_output_list=True,
                                      tooltip="Empty H3 audio + video latent of `frames` frames (5k+2 latent "
                                              "frames) on the canvas; video noise mask 1 (generated), audio "
                                              "latent of the soundtrack with mask 0 (held clean)."),
                     io.String.Output(display_name="report", is_output_list=True,
                                      tooltip="One line: frames, canvas and crop, picture count, pins, "
                                              "soundtrack held or silence. In bidirectional mode also carries "
                                              "join metadata for H3 Bidirectional Join (Viggle).")],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def _build_pass(cls, clip, vae, audio_vae, source_pass, prompt, refs, pin_list, nf, se, audio_pass, note,
                    ref_se=0, legacy=True, lock_audio: bool = True):
        h, w = int(source_pass.shape[1]), int(source_pass.shape[2])
        # Encode small VAE/Audio latents BEFORE loading 64 GB Qwen3-VL 32B text encoder to avoid VRAM OOM!
        _free_vram_for_next_stage(16.0)
        blocks = _ref_blocks(vae, source_pass, refs, se, ref_se)
        keyframes = []
        for i, (r, p) in enumerate(zip(refs, pin_list)):
            _c2c_interrupt_check()  # L9.525 Stop button
            r = _fit_keyframe(r, w, h, i, legacy)
            keyframes.append({"resolved_frame_index": p, "latent": vae.encode(r)})
        za = _audio_latent(audio_vae, audio_pass, nf)
        _free_vram_for_next_stage()
        positive = _text(clip, nf, len(refs), prompt)
        positive = _condition(positive, blocks, keyframes)
        video = torch.zeros(1, 24, R.target_latent_t(nf), h // 16, w // 16)
        aud_desc = "held clean" if audio_pass is not None else ("silence (locked)" if lock_audio else "regenerative (audio-free lip-sync safe)")
        report = (f"H3 Remake Conditioning: {nf} frames on {w}x{h} ({note}); {len(refs)} picture(s); "
                  f"pins {pin_list or 'none'}; soundtrack {aud_desc}.")
        warn = R.ref_edge_notes(ref_se, min(w, h), [min(int(r.shape[1]), int(r.shape[2])) for r in refs])
        if warn:                                    # L9.588: text only; ref_short_edge 0 = the old report
            _warn(warn, "H3 Remake Conditioning")
            report += " " + "; ".join(warn) + "."
        return positive, _nested(video, za, torch.ones_like(video), lock_audio=lock_audio), report

    @classmethod
    def execute(cls, clip, vae, audio_vae, source, prompt, ref_1, pins, frames, short_edge, audio=None, ref_2=None,
                ref_3=None, ref_4=None, keyframe_mode=R.KEYFRAME_MODES[0], stage1_latent=None,
                stage2_method="bilinear", lock_anchor_frame=False, anchor_lock_strength=1.0,
                backward_audio_mode="reversed", ref_short_edge=0, canvas_mode=R.CANVAS_MODES[0],
                tail_pad="repeat", silent_audio_mode=_SILENT_AUDIO_MODES[1]) -> io.NodeOutput:
        who = "H3 Remake Conditioning"
        _need_comfy(who)
        lock, lock_s, rse = bool(lock_anchor_frame), float(anchor_lock_strength), int(ref_short_edge)
        lock_aud = (audio is not None) or (str(silent_audio_mode) == _SILENT_AUDIO_MODES[1])
        if backward_audio_mode not in R.BACKWARD_AUDIO_MODES:
            raise ValueError(f"{who}: unknown backward_audio_mode {backward_audio_mode!r}.")
        nf, se = int(frames), int(short_edge)
        refs = [r[:1, ..., :3] for r in (ref_1, ref_2, ref_3, ref_4) if r is not None]
        source = source[..., :3]
        h, w = int(source.shape[1]), int(source.shape[2])
        legacy = canvas_mode == R.CANVAS_MODES[1]
        try:
            canvas, cnotes = R.remake_canvas_info(h, w, se, str(canvas_mode))   # L9.569: the source's aspect unless legacy
        except R.RemakeError as exc:
            raise _err(who, exc) from exc
        note = "as is"
        if canvas is not None:
            viggle = canvas == R.viggle_canvas(h, w, R.resolve_short_edge(h, w, se))   # legacy or near-16:9
            note = (f"cover-cropped {w}x{h} -> {canvas[0]}x{canvas[1]}" if viggle else
                    f"aspect kept: {w}x{h} cover-fit -> {canvas[0]}x{canvas[1]}")
            w, h = canvas
            # L9.608 X60: the Viggle 16:9 canvas (legacy, or preserve_aspect on a near-16:9 source, which L9.569 keeps
            # identical to legacy) = the reference's bicubic, bit-identical; any-aspect canvases keep 32-bit float Lanczos
            source = _resize(source, w, h, "bicubic" if viggle else "lanczos", "center")
        if cnotes:
            note += "; " + "; ".join(cnotes)

        if keyframe_mode not in R.KEYFRAME_MODES:
            raise ValueError(f"{who}: unknown keyframe_mode {keyframe_mode!r}.")

        if keyframe_mode == "standard":
            try:
                R.check_frames(nf)
                pin_list = R.parse_pins(pins, len(refs), nf)
            except R.RemakeError as exc:
                raise _err(who, exc) from exc
            source = source[:nf]
            if int(source.shape[0]) != nf:
                raise ValueError(f"{who}: the source has {int(source.shape[0])} frames, {nf} needed.")
            pos, lat, rep = cls._build_pass(clip, vae, audio_vae, source, prompt, refs, pin_list, nf, se, audio, note,
                                            rse, legacy, lock_audio=lock_aud)
            if stage1_latent is not None:
                video, za, vmask = lat["samples"].unbind()[0], lat["samples"].unbind()[1], lat["noise_mask"].unbind()[0]
                video, stage_note = _stage2_video(who, stage1_latent, video, str(stage2_method))
                lat = _nested(video, za, vmask, lock_audio=lock_aud)
                rep += " " + stage_note
            # L9.532 fix: the anchor lock runs AFTER the stage-2 swap, which replaces the whole video latent and
            # would otherwise overwrite the locked frame 0 while the report still claimed "Anchor locked".
            if lock:
                if 0 in pin_list:
                    i0 = pin_list.index(0)
                    r0 = refs[i0]
                    r0 = _fit_keyframe(r0, w, h, i0, legacy)
                    lat = _lock_lat(lat, vae.encode(r0), lock_s, who)
                    rep += f" Anchor locked: picture {i0 + 1} in latent frame 0 (mask {1.0 - lock_s:g})."
                elif not pin_list:
                    rep += " " + _NO_PIN_NOTE
                else:
                    rep += " " + _MID_PIN_NOTE
            return io.NodeOutput([pos], [lat], [rep])

        if stage1_latent is not None:
            raise ValueError(f"{who}: stage1_latent (2-stage upscale) works with keyframe_mode 'standard' only; "
                             "disconnect it or switch keyframe_mode.")

        # Bidirectional mode: split at the first pin so the edited keyframe sits at frame 0 in both passes.
        n_total = int(source.shape[0])
        try:
            pin_list = R.parse_pins(pins, len(refs), n_total)
        except R.RemakeError as exc:
            raise _err(who, exc) from exc
        if not pin_list:
            raise ValueError(f"{who}: bidirectional mode needs at least one pin in `pins` (the 0-based frame "
                             "index of ref_1 in `source`, e.g. '69').")
        af = int(pin_list[0])
        try:
            back_img, fwd_img, _, _, meta = R.bidirectional_split_tensors(source, af, mask=None, min_frames=5,
                                                                          tail_pad=str(tail_pad))
        except R.RemakeError as exc:
            raise _err(who, exc) from exc
        back_aud, fwd_aud = R.bidirectional_split_audio(audio, af, n_total, str(backward_audio_mode))
        if backward_audio_mode != "reversed":
            meta["backward_audio_mode"] = str(backward_audio_mode)

        positives, latents, reports = [], [], []
        meta_line = json.dumps({"bidirectional": meta})
        for pass_name in meta["passes"]:
            from mmx_utils import interrupt_check
            interrupt_check.check()
            _emit_stage(_node_id(cls), "conditioning", pass_name)
            if pass_name == "backward":
                p_src, p_aud, p_nf = back_img, back_aud, int(meta["back_padded"])
                p_refs, p_pins = [], []
                for r, p in zip(refs, pin_list):
                    if p <= af:
                        p_refs.append(r)
                        p_pins.append(af - p)
            else:
                p_src, p_aud, p_nf = fwd_img, fwd_aud, int(meta["fwd_padded"])
                p_refs, p_pins = [], []
                for r, p in zip(refs, pin_list):
                    if p >= af:
                        p_refs.append(r)
                        p_pins.append(p - af)
            pos, lat, rep = cls._build_pass(
                clip, vae, audio_vae, p_src, prompt, refs, [], p_nf, se, p_aud,
                f"{note}; bidirectional {pass_name} (anchor {af} -> frame 0)", rse, legacy, lock_audio=lock_aud,
            )
            # Re-attach keyframes mapped to this pass's frame indices (anchor at frame 0)
            keyframes = []
            for i, (r, p) in enumerate(zip(p_refs, p_pins)):
                _c2c_interrupt_check()  # L9.525 Stop button
                rk = _fit_keyframe(r, w, h, i, legacy)
                keyframes.append({"resolved_frame_index": p, "latent": vae.encode(rk)})
            pos = node_helpers.conditioning_set_values(pos, {"minimax_keyframes": keyframes})
            if lock:                                    # ref_1 is p_refs[0] (its pin is the anchor) -> frame 0
                lat = _lock_lat(lat, keyframes[0]["latent"], lock_s, who)
                rep += f" Anchor locked: ref_1 in latent frame 0 (mask {1.0 - lock_s:g})."
            positives.append(pos)
            latents.append(lat)
            reports.append(f"{rep}\n{meta_line}")
        return io.NodeOutput(positives, latents, reports)


# ── H3 Remake Keyframe Until ─────────────────────────────────────────────────────────────────────────────────────

def _check_schedule(seen: set, keyframe_until: float, transformer_options) -> None:
    """L9.588: log once per distinct schedule when it differs from the 0.9 calibration (6 steps, shift 12).
    Never raises: a warning must not break sampling."""
    try:
        sig = (transformer_options or {}).get("sample_sigmas")
        if sig is None:
            return
        key = tuple(round(float(v), 5) for v in sig.flatten().tolist())
        if key in seen:
            return
        seen.add(key)
        _warn(R.keyframe_until_schedule_notes(keyframe_until, key), "H3 Remake Keyframe Until")
    except Exception:  # noqa: BLE001
        pass


def keyframe_until_wrapper(keyframe_until: float, keep_first_guide: bool = False):
    seen: set = set()

    def release(executor, x, timestep, context, transformer_options, minimax_payload=None, **kwargs):
        _check_schedule(seen, keyframe_until, transformer_options)
        p = minimax_payload or {}
        kfs = p.get("keyframes")
        if kfs and float(timestep.flatten()[0]) / 1000 < float(keyframe_until):
            if keep_first_guide and len(kfs) > 1:
                kept = list(kfs[:1])
                refs = p.get("refs") or []
                minimax_payload = dict(
                    p,
                    keyframes=kept,
                    layout=None,
                    cond_video_latents=[k["latent"] for k in kept if k.get("latent") is not None]
                    + [r["latent"] for r in refs if r.get("latent") is not None],
                    cond_audio_latents=[k["audio_latent"] for k in kept if k.get("audio_latent") is not None]
                    + [r["audio_latent"] for r in refs if r.get("audio_latent") is not None],
                )
            else:
                minimax_payload = R.release_payload(p)
        return executor(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs)
    return release


class MiniMaxH3_RemakeKeyframeUntil(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_RemakeKeyframeUntil", display_name="H3 Remake Keyframe Until", category=CATEGORY,
            description="Drops Remake's pinned keyframes once sigma falls below keyframe_until (0.9 = the last two of "
                        "six forwards); the references alone remain. 0.9 is calibrated for 6 steps at H3's shift 12; "
                        "with more steps or a higher shift a warning with the actual held / released split is logged.",
            inputs=[io.Model.Input("model", tooltip="The H3 model (with the Remake LoRA) the keyframe-release "
                                                    "wrapper is added to; the input is cloned, not changed."),
                    io.Float.Input("keyframe_until", default=0.9, min=0.0, max=1.0, step=0.01,
                                   tooltip="The keyframes condition every forward whose sigma is at least this; below "
                                           "it they are dropped and the references alone remain. 0.9 = 4 held / 2 "
                                           "released forwards at 6 steps, shift 12; other schedules log a warning."),
                    io.Boolean.Input("keep_first_guide", default=False, optional=True,
                                     tooltip="Keep keyframes[0] (the driving source video guide) active after "
                                             "sigma < keyframe_until while dropping edited still pins keyframes[1:].")],
            outputs=[io.Model.Output(display_name="model",
                                     tooltip="Clone of the model with a diffusion-model wrapper that drops the "
                                             "pinned keyframes from the payload once sigma < keyframe_until. "
                                             "Wire to the sampler.")],
        )

    @classmethod
    def execute(cls, model, keyframe_until=0.9, keep_first_guide=False) -> io.NodeOutput:
        _need_comfy("H3 Remake Keyframe Until")
        try:                                    # L9.588: warn only; the model is unchanged
            ms = model.get_model_object("model_sampling")
            note = R.keyframe_until_shift_note(float(keyframe_until), getattr(ms, "shift", None))
            if note:
                _warn([note], "H3 Remake Keyframe Until")
        except Exception:  # noqa: BLE001
            pass
        m = model.clone()
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY,
                               keyframe_until_wrapper(float(keyframe_until), bool(keep_first_guide)))
        return io.NodeOutput(m)


# ── H3 Remake Noise ──────────────────────────────────────────────────────────────────────────────────────────────

class RemakeNoiseSource:
    """One CPU generator, drawn once per reference and keyframe latent before the target's noise."""

    def __init__(self, seed: int, skip):
        self.seed, self.skip = int(seed), [tuple(s) for s in skip]

    def generate_noise(self, input_latent):
        g = torch.Generator().manual_seed(self.seed)
        for shape in self.skip:
            torch.randn(shape, generator=g)
        samples = input_latent["samples"]
        parts = samples.unbind() if hasattr(samples, "unbind") and not isinstance(samples, torch.Tensor) else [samples]
        noise = [torch.randn(t.shape, generator=g) for t in parts]
        if isinstance(samples, torch.Tensor):
            return noise[0]
        return comfy.nested_tensor.NestedTensor(noise)


class MiniMaxH3_RemakeNoise(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_RemakeNoise", display_name="H3 Remake Noise", category=CATEGORY,
            description="Draws the starting noise in Remake's reference order (refs and keyframes first, then the "
                        "target), so a seed gives the same video as the reference script.",
            inputs=[io.Conditioning.Input("positive",
                                          tooltip="H3 Remake Conditioning / Replace output. Only read for the "
                                                  "shapes of its reference and keyframe latents, whose noise is "
                                                  "drawn (and discarded) before the target's."),
                    io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True,
                                 tooltip="Seed of the one CPU generator used for all noise draws.")],
            outputs=[io.Noise.Output(display_name="noise",
                                     tooltip="NOISE for SamplerCustomAdvanced: per latent part (video, audio) "
                                             "drawn after skipping the reference / keyframe draws, in the "
                                             "reference script's order.")],
        )

    @classmethod
    def execute(cls, positive, seed=0) -> io.NodeOutput:
        _need_comfy("H3 Remake Noise")
        return io.NodeOutput(RemakeNoiseSource(seed, R.noise_skip_shapes(positive[0][1])))


# ── H3 Remake Prefix ─────────────────────────────────────────────────────────────────────────────────────────────

class MiniMaxH3_RemakePrefix(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_RemakePrefix", display_name="H3 Remake Prefix", category=CATEGORY,
            description="A hop: the previous take's frames open this render, their latents clean with noise_mask 0 - "
                        "never stepped, they come out unchanged, like the held soundtrack.",
            inputs=[io.Vae.Input("vae", tooltip="The H3 video VAE that encodes the prefix frames (padded to "
                                                "17m+5, first 5m latent frames kept)."),
                    io.Latent.Input("latent", tooltip="H3 audio + video latent with a noise mask (H3 Remake "
                                                      "Conditioning / Replace). Its first prefix_frames/17*5 "
                                                      "latent frames must be fewer than the render's."),
                    io.Image.Input("prefix", tooltip="The previous take's frames, on this render's canvas."),
                    io.Int.Input("prefix_frames", default=17, min=17, max=323, step=17,
                                 tooltip="How many of its frames open this render, a multiple of 17."),
                    io.Int.Input("prefix_at", default=-1, min=-1, max=100000,
                                 tooltip="The previous take's frame they start at; -1: its last prefix_frames.")],
            outputs=[io.Latent.Output(display_name="latent",
                                      tooltip="The latent with its first prefix_frames/17*5 video latent frames "
                                              "replaced by the encoded prefix and their noise mask set to 0 "
                                              "(held clean); audio unchanged.")],
        )

    @classmethod
    def execute(cls, vae, latent, prefix, prefix_frames=17, prefix_at=-1) -> io.NodeOutput:
        who = "H3 Remake Prefix"
        _need_comfy(who)
        k = int(prefix_frames)
        at = len(prefix) - k if int(prefix_at) < 0 else int(prefix_at)
        px = prefix[at:at + k, ..., :3]
        if not getattr(latent["samples"], "is_nested", False):
            raise ValueError(f"{who}: the latent must be an H3 video + audio latent. Connect the latent of H3 Remake "
                             "Conditioning or H3 Remake Replace.")
        video, audio = latent["samples"].unbind()
        mask = latent.get("noise_mask")
        if mask is None:                                         # no mask = everything is generated
            vmask = torch.ones_like(video)
            amask = torch.ones_like(audio)
        elif getattr(mask, "is_nested", False):
            vmask, amask = mask.unbind()
        else:
            raise ValueError(f"{who}: the latent's noise mask covers one stream only. Connect the latent of H3 Remake "
                             "Conditioning or H3 Remake Replace.")
        if k % 17 or R.prefix_rows(k) >= video.shape[2]:
            raise ValueError(f"{who}: prefix_frames must be 17m and shorter than the render, got {k}.")
        want = (k, video.shape[3] * 16, video.shape[4] * 16)
        if tuple(px.shape[:3]) != want:
            raise ValueError(f"{who}: the prefix must be {k} frames on the {want[2]}x{want[1]} canvas, got "
                             f"{tuple(px.shape)}.")
        video, vmask = _apply_prefix(vae, video, vmask, px)
        return io.NodeOutput({**latent, "samples": comfy.nested_tensor.NestedTensor((video, audio)),
                              "noise_mask": comfy.nested_tensor.NestedTensor((vmask, amask))})


# ── H3 Remake Replace (the adapter, digest 4.5) ──────────────────────────────────────────────────────────────────

def _to_canvas(images: torch.Tensor, cw: int, ch: int) -> torch.Tensor:
    images = images[..., :3]
    if (int(images.shape[1]), int(images.shape[2])) == (ch, cw):
        return images
    return _resize(images, cw, ch, "lanczos", "disabled")


def _mask_to_canvas(mask: torch.Tensor, nf: int, cw: int, ch: int, who: str) -> torch.Tensor:
    m = mask if mask.ndim == 3 else mask[None]
    if int(m.shape[0]) == 1:
        m = m.expand(nf, -1, -1)
    if int(m.shape[0]) != nf:
        raise ValueError(f"{who}: the mask has {int(m.shape[0])} frames, the window {nf} - one mask per frame.")
    m = m.float()
    if (int(m.shape[1]), int(m.shape[2])) != (ch, cw):
        m = F.interpolate(m[:, None], size=(ch, cw), mode="bilinear", align_corners=False)[:, 0]
    return m.clamp(0, 1)


def _plate_size(boxes: list[dict]):
    """L9.569: the plate size the boxes are in - H3 Subject Crop's mmx_plate_size, else None (unknown: the boxes are
    used as is, exactly the old behaviour; never estimated or guessed from other inputs)."""
    return R.plate_size_of(boxes)


def _find_best_anchor_frame(window: torch.Tensor, anchor_c: torch.Tensor) -> tuple[int, float, list[float]]:
    """Fast 64x64 L1 scan across all window frames to detect handle-offset / wrong anchor_frame (takes <5 ms)."""
    a64 = F.interpolate(anchor_c[:1, ..., :3].float().movedim(-1, 1), size=(64, 64), mode="area")
    w64 = F.interpolate(window[..., :3].float().movedim(-1, 1), size=(64, 64), mode="area")
    diffs = (w64 - a64).abs().mean(dim=(1, 2, 3)).detach().cpu().tolist()
    best_idx = int(min(range(len(diffs)), key=lambda i: diffs[i]))
    return best_idx, float(diffs[best_idx]), [float(d) for d in diffs]


def _anchor_image(anchor: torch.Tensor, window: torch.Tensor, bboxes, anchor_frame: int, nf: int, who: str,
                  pin: bool = False):
    a = anchor[:1, ..., :3]
    wh, ww = int(window.shape[1]), int(window.shape[2])
    ah, aw = int(a.shape[1]), int(a.shape[2])
    if (ah, aw) == (wh, ww):
        return a, "anchor at the window's size"
    if bboxes is not None:
        boxes = R.normalize_boxes(bboxes, nf)
        box = boxes[min(max(0, int(anchor_frame)), len(boxes) - 1)]
        # L9.569: the boxes are in PLATE pixels; an anchor at another resolution (an upscaled / edited plate frame)
        # is cut with the box scaled by anchor / plate, never with raw plate coordinates.
        try:
            sbox, how = R.scale_box(box, aw, ah, _plate_size(boxes))
            cut = R.crop_box(a, sbox)
        except R.RemakeError as exc:
            raise _err(who, exc) from exc
        return cut, f"anchor {aw}x{ah} cut with the window's box of frame {anchor_frame} ({box}); {how}"
    if abs(aw / ah - ww / wh) <= 0.01 * (ww / wh):
        return a, f"anchor {aw}x{ah} matches window aspect ({ww}x{wh})"
    if pin and ah > wh and aw > ww:
        # L9.608 X55: a plate-sized anchor (larger than the window both ways, another aspect) pinned on a crop window
        # without bboxes would pin the whole plate framing as the keyframe (zoom / pose snap). Reference-only
        # (pin_anchor=False) and smaller any-aspect anchors are still accepted below.
        raise ValueError(f"{who}: the anchor is {aw}x{ah} but the window is {ww}x{wh} with another aspect. When the "
                         "window is a crop (H3 Subject Crop), connect its bboxes so the plate-sized anchor is cut the "
                         "same way, or set pin_anchor=False to use the anchor as a reference picture only.")
    # Support ANY reference image aspect ratio without crashing or squeezing:
    # <Picture 1> keeps its natural aspect in _ref_blocks, while canvas keyframes cover-fit cleanly.
    return a, f"anchor {aw}x{ah} (different aspect from {ww}x{wh} window; kept native for <Picture 1>, cover-fit if pinned)"


def _context_frames(context: torch.Tensor, window: torch.Tensor, bboxes, nf: int, who: str):
    """The accepted context frames as the window's first k frames: as is at the window's size, or - when the window is
    a crop and the Job Controller hands plate-sized frames - each cut with THIS window's box of the same frame (so a
    crop window that moved since the previous segment still lines up)."""
    ctx = context[..., :3]
    k = int(ctx.shape[0])
    wh, ww = int(window.shape[1]), int(window.shape[2])
    ch_, cw_ = int(ctx.shape[1]), int(ctx.shape[2])
    if (ch_, cw_) == (wh, ww):
        return ctx, "context at the window's size"
    if bboxes is not None:
        boxes = R.normalize_boxes(bboxes, nf)
        if len(boxes) < k:
            raise ValueError(f"{who}: {k} context frames but only {len(boxes)} boxes.")
        plate = _plate_size(boxes)
        cut, hows = [], set()
        for t in range(k):
            try:
                sbox, how = R.scale_box(boxes[t], cw_, ch_, plate)        # L9.569: plate px -> context px
                cut.append(R.crop_box(ctx[t:t + 1], sbox))
            except R.RemakeError as exc:
                raise _err(who, exc) from exc
            hows.add(how.split(":")[0])
        return torch.cat([_resize(c, ww, wh, "lanczos", "disabled") for c in cut]), \
            "context cut with this window's boxes (" + "; ".join(sorted(hows)) + ")"
    if abs(cw_ / ch_ - ww / wh) <= 0.01 * (ww / wh):
        return ctx, "context stretched to the window's framing"
    raise ValueError(f"{who}: the context frames are {cw_}x{ch_} but the window is {ww}x{wh}. When the window is a crop, "
                     "connect H3 Subject Crop's bboxes so the plate-sized context is cut the same way.")


def _pictures(anchor_c: torch.Tensor, references, who: str) -> tuple[list[torch.Tensor], list[str]]:
    pics, notes = [anchor_c], []
    if references is None:
        return pics, notes
    refs = references if references.ndim == 4 else references[None]
    for i in range(int(refs.shape[0])):
        r = refs[i:i + 1, ..., :3]
        if r.shape == anchor_c.shape and torch.equal(r, anchor_c):
            notes.append(f"reference {i} is the anchor itself - used once")
            continue
        if len(pics) >= R.MAX_PICTURES:
            notes.append(f"reference {i} left out: Remake takes at most {R.MAX_PICTURES} pictures")
            continue
        pics.append(r)
    return pics, notes


class MiniMaxH3_RemakeReplace(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_RemakeReplace", display_name="H3 Remake Replace (anchor -> plate window)",
            category=CATEGORY,
            description="Replace a character, a head / face or an item through Viggle Remake: the approved anchor "
                        "(H3 Anchor Approval) and this segment's plate window become Remake conditioning in the "
                        "window's own framing, so <Video 1> sits token-for-token on the output and the result maps "
                        "back onto the plate. First window: the anchor is pinned as a keyframe. Later windows (H3 Job "
                        "Controller context): the accepted tail opens the render, held clean. Mask modes return the "
                        "edit mask and boxes for H3 Plate Restore. Needs the Remake LoRA. Experimental: not A/B-tested "
                        "on H3 weights.",
            inputs=[
                io.Clip.Input("clip", tooltip="The H3 text encoder (Qwen3-VL). Encodes the text-only labels (<Video 1>, "
                                              "time stamps, <Picture N>) and the prompt, each segment "
                                              "tokenized on its own."),
                io.Vae.Input("vae", tooltip="The H3 video VAE: encodes the window as <Video 1>, each picture, the pinned "
                                            "anchor and any held context / plate frames."),
                io.Vae.Input("audio_vae", tooltip="The H3 audio VAE: encodes the soundtrack (or silence) resampled to "
                                                  "32 kHz stereo; that audio latent is held clean (noise "
                                                  "mask 0)."),
                io.Image.Input("window", tooltip="This segment's plate frames (H3 Job Controller window -> Frame Window, "
                                                 "or H3 Subject Crop's crops), 17n + 5 frames at 24 fps."),
                io.Image.Input("anchor", tooltip="H3 Anchor Approval's anchor: frame anchor_frame of the take repainted "
                                                 "with the new character / head / item."),
                io.Combo.Input("mode", options=list(R.MODES), default=R.MODES[0],
                               tooltip="character: the performer is replaced everywhere. face / head and item / prop: "
                                       "only inside 'mask' (required)."),
                io.String.Input("prompt", default="", multiline=True,
                                tooltip="Empty: a six-section prompt written for the mode. Otherwise used verbatim."),
                io.String.Input("subject", default="the new character",
                                tooltip="Who / what the anchor shows, for the default prompt."),
                io.Int.Input("short_edge", default=480, min=0, max=R.MAX_SHORT_EDGE, step=32,
                             tooltip="Trained at 480 / 736; supports up to 2048 (full H3 native ceiling) for 1:1 / "
                                     "high-res plate crops without downscale blur. Long side follows window aspect. "
                                     "0 = the window's native size, rounded to the 32 grid (short edge capped at "
                                     "2048) - for H3 Subject Crop windows of unknown size."),
                io.Mask.Input("mask", optional=True, tooltip="What is replaced, one mask per window frame (face / head, "
                                                             "item / prop; optional for character)."),
                io.Image.Input("references", optional=True,
                               tooltip="More identity pictures (H3 Reference Bank identity, H3 Subject Memory anchors): "
                                       "EVERY image of the batch is its own <Picture N>, after the anchor; 4 at most."),
                io.Image.Input("context_images", optional=True,
                               tooltip="H3 Job Controller's context_images: the accepted frames this window continues "
                                       "from. 17, 34 ... frames open the render, held clean."),
                io.Audio.Input("audio", optional=True, tooltip="The window's soundtrack: held clean, never re-voiced."),
                io.BoundingBox.Input("bboxes", optional=True, force_input=True,
                                     tooltip="H3 Subject Crop's boxes when 'window' is a crop: the plate-sized anchor is "
                                             "cut with the box of anchor_frame."),
                io.Int.Input("anchor_frame", default=0, min=0, max=100000, optional=True,
                             tooltip="The window frame the anchor repaints (pinned there on the first window)."),
                io.Boolean.Input("hold_outside_mask", default=False, optional=True,
                                 tooltip="Experimental: hold the plate outside the mask in the latent too (Remake was "
                                         "trained to regenerate the whole target; Plate Restore restores the outside "
                                         "exactly either way)."),
                io.Combo.Input("keyframe_mode", options=list(R.KEYFRAME_MODES), default=R.KEYFRAME_MODES[0],
                               optional=True,
                               tooltip="standard: single pass over `window` (must be 17n+5). bidirectional: splits "
                                       "`window` at `anchor_frame` into backward ([anchor..0] reversed) and forward "
                                       "([anchor..end]) passes so the edited keyframe sits at frame 0 (H3's 1-frame "
                                       "VAE token) in BOTH passes, tail-padded to 17k+5; connect VAEDecode + `report` "
                                       "to H3 Bidirectional Join (Viggle) to restore exact original order."),
                *_l9532_inputs(),
                io.Boolean.Input("pin_anchor", default=True, optional=True,
                                 tooltip="True (default): pin anchor as keyframe at anchor_frame (best when anchor is a repainted frame of this exact video). "
                                         "False: reference-only (<Picture 1> only, no keyframe snap or frame-0 lock) — use when anchor is a portrait from a DIFFERENT shot/angle!"),
                io.Boolean.Input("auto_match_anchor_frame", default=False, optional=True,
                                 tooltip="True: automatically scan the window and snap anchor_frame to the exact matching video frame (fixes off-by-N handle offsets like F77 vs F69!). "
                                         "False (default): use anchor_frame as given, and warn in report if another frame matches much closer."),
                _tail_pad_input(),                      # L9.588 (appended last, optional)
                _silent_audio_input(),
            ],
            outputs=[io.Conditioning.Output(display_name="positive", is_output_list=True,
                                            tooltip="The prompt (written for the mode when empty) with the window "
                                                    "as <Video 1>, the anchor + references as <Picture N> and, on "
                                                    "the first window only, the anchor pinned at anchor_frame "
                                                    "(or frame 0 in both passes when keyframe_mode=bidirectional)."),
                     io.Latent.Output(display_name="latent", is_output_list=True,
                                      tooltip="H3 audio + video latent on the canvas (5k+2 latent frames). Video "
                                              "mask 1 except held context frames (and, with hold_outside_mask, "
                                              "the plate outside the mask); audio held clean."),
                     io.Image.Output(display_name="plate_canvas", is_output_list=True,
                                     tooltip="The window on the render canvas."),
                     io.Mask.Output(display_name="edit_mask", is_output_list=True,
                                    tooltip="Canvas-space mask for H3 Plate Restore."),
                     io.BoundingBox.Output(display_name="bboxes", is_output_list=True,
                                           tooltip="Whole-window boxes for H3 Plate Restore (decoded canvas -> window)."),
                     io.String.Output(display_name="report", is_output_list=True,
                                      tooltip="JSON: mode, frames, canvas and window size, pinned frame, prefix "
                                              "frames, picture count, notes, and (in bidirectional mode) join "
                                              "metadata for H3 Bidirectional Join (Viggle).")],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def _build_pass(cls, clip, vae, audio_vae, win_pass, anchor_raw, how_anchor, mode, prompt, subject, se,
                    mask_pass, references, context_images, audio_pass, bboxes, af_pass, hold_outside_mask,
                    who, extra_report=None, lock=False, lock_s=1.0, ref_se=0, pin_anchor=True, lock_audio: bool = True):
        nf = int(win_pass.shape[0])
        wh, ww = int(win_pass.shape[1]), int(win_pass.shape[2])
        cw, ch = R.framing_canvas(wh, ww, R.resolve_short_edge(wh, ww, se))      # L9.569: se 0 = native
        if int(se) == 0:                                    # new native mode only: absurd aspects capped
            cw, ch, cap_note = R.cap_long_side(cw, ch)
        else:                                               # an explicit short_edge renders as before (review LOW)
            cap_note = (f"canvas {cw}x{ch} has a long side over {R.MAX_LONG_SIDE} px (heavy on memory)"
                        if max(cw, ch) > R.MAX_LONG_SIDE else None)
        notes = [f"{nf} frames, window {ww}x{wh} -> canvas {cw}x{ch} (stretch "
                 f"{cw / ww:.4f} x {ch / wh:.4f}, no crop: <Video 1> and the output share the canvas)"]
        notes += R.short_edge_notes(wh, ww, se) + ([cap_note] if cap_note else [])
        if not 90 <= nf <= 345:
            notes.append(f"{nf} frames is outside Remake's trained 90-345")
        source = _to_canvas(win_pass, cw, ch)
        notes.append(how_anchor)
        # Never squeeze/stretch a mismatched-aspect anchor onto the canvas: cover-fit cleanly!
        anchor_c = _fit_keyframe(anchor_raw, cw, ch, 0, legacy=False)
        pics, pic_notes = _pictures(anchor_raw, references, who)
        notes += pic_notes
        use_prefix = not R.is_placeholder_context(context_images)
        k = int(context_images.shape[0]) if use_prefix else 0
        if use_prefix:
            try:
                R.check_prefix(k, nf)
            except R.RemakeError as exc:
                raise _err(who, exc) from exc
        elif not 0 <= int(af_pass) < nf:
            raise ValueError(f"{who}: anchor_frame {af_pass} is outside this {nf}-frame window - on the first "
                             "window the anchor is pinned at that frame.")
        text = str(prompt or "").strip() or build_six_section_prompt(R.default_sections(mode, subject, int(af_pass)))
        # Encode VAE + Audio VAE FIRST before loading 64 GB Qwen3-VL 32B text encoder (prevents 96 GB VRAM OOM!)
        _free_vram_for_next_stage(16.0)
        blocks = _ref_blocks(vae, source, pics, se, ref_se)
        do_pin = bool(pin_anchor) and not use_prefix
        keyframes = [{"resolved_frame_index": int(af_pass), "latent": vae.encode(anchor_c)}] if do_pin else []
        za = _audio_latent(audio_vae, audio_pass, nf)
        lt = R.target_latent_t(nf)
        video = torch.zeros(1, 24, lt, ch // 16, cw // 16)
        vmask = torch.ones_like(video)
        edit = _mask_to_canvas(mask_pass, nf, cw, ch, who) if mask_pass is not None else torch.ones(nf, ch, cw)
        if hold_outside_mask and mask_pass is not None:
            from mmx_utils.mask_to_token import pixel_mask_to_h3_latent
            tm = pixel_mask_to_h3_latent(edit, width=cw, height=ch, frame_count=nf)        # [T, h, w]
            video = vae.encode(source).to(video).reshape(video.shape)
            vmask = tm[None, None].to(vmask).expand_as(vmask).clone()
            notes.append(f"plate held outside the mask in the latent (experimental): "
                         f"{float(tm.mean()):.1%} of token rows regenerate")
        if use_prefix:
            ctx, how_ctx = _context_frames(context_images[-k:], win_pass, bboxes, nf, who)
            video, vmask = _apply_prefix(vae, video, vmask, _to_canvas(ctx, cw, ch))
            notes.append(f"window continues a take: its first {k} frames are the accepted context ({how_ctx}), held "
                         "clean; the anchor is <Picture 1>, not pinned")
        elif do_pin:
            notes.append(f"first window: the anchor is <Picture 1> and pinned at frame {int(af_pass)}")
            # Diagnostic: detect when anchor looks like a different shot/angle from source[af_pass]
            # L9.608 X57: the anchor is a REPAINTED frame, so only the area outside the edit mask must match the
            # source; without a mask a large difference is the normal case and no warning is given.
            try:
                _diff = 0.0
                if mask_pass is not None:
                    _keep = (1.0 - edit[int(af_pass)].float().cpu()).clamp(0.0, 1.0)[..., None]
                    if float(_keep.sum()) > 0.0:
                        _d = (anchor_c[0].float().cpu() - source[int(af_pass)].float().cpu()).abs() * _keep
                        _diff = float(_d.sum() / (_keep.sum() * _d.shape[-1]))
                if _diff > 0.22:
                    notes.append(f"WARNING: anchor differs strongly from source frame {int(af_pass)} (L1={_diff:.2f}); "
                                 "if anchor is from a different shot/angle, set pin_anchor=False & lock_anchor_frame=False "
                                 "to prevent a frame-0 pose snap.")
            except Exception:
                pass
        else:
            notes.append("reference-only mode (pin_anchor=False): anchor used as <Picture 1> without keyframe snap")
        _free_vram_for_next_stage()
        positive = _text(clip, nf, len(pics), text)
        positive = _condition(positive, blocks, keyframes)
        if lock:
            if use_prefix:
                notes.append("lock_anchor_frame: skipped - this window opens with held context, not the anchor")
            elif not do_pin:
                notes.append("lock_anchor_frame: skipped - pin_anchor=False (reference-only mode)")
            elif int(af_pass) == 0:
                try:
                    video, vmask = R.lock_anchor_latent(video, vmask, keyframes[0]["latent"], lock_s)
                except R.RemakeError as exc:
                    raise _err(who, exc) from exc
                notes.append(f"anchor locked in latent frame 0 (noise mask {1.0 - lock_s:g})")
            else:
                notes.append(_MID_PIN_NOTE)
        warn = R.ref_edge_notes(ref_se, min(cw, ch), [min(int(p.shape[1]), int(p.shape[2])) for p in pics])
        if warn:                                    # L9.588: text only; ref_short_edge 0 = the old report
            _warn(warn, who)
            notes += warn
        aud_desc = "held clean" if audio_pass is not None else ("silence (locked)" if lock_audio else "regenerative (audio-free lip-sync safe)")
        notes.append(f"{len(pics)} picture(s); mode {mode}; mask "
                     + (f"coverage {float(edit.mean()):.1%}" if mask_pass is not None else "none (whole window)")
                     + f"; soundtrack {aud_desc}")
        rep_dict = {"node": who, "mode": mode, "frames": nf, "canvas": [cw, ch], "window": [ww, wh],
                    "pinned": [int(af_pass)] if do_pin else [], "prefix_frames": k,
                    "pictures": len(pics), "notes": notes}
        if extra_report:
            rep_dict.update(extra_report)
        is_hdr = bool(float(source.max()) > 1.001 or float(source.min()) < -0.001)
        plate_out = source if is_hdr else source.clamp(0, 1)
        return (positive, _nested(video, za, vmask, lock_audio=lock_audio), plate_out, edit,
                R.full_boxes(nf, ww, wh), json.dumps(rep_dict, indent=1))

    @classmethod
    def execute(cls, clip, vae, audio_vae, window, anchor, mode=R.MODES[0], prompt="", subject="the new character",
                short_edge=480, mask=None, references=None, context_images=None, audio=None, bboxes=None,
                anchor_frame=0, hold_outside_mask=False, keyframe_mode=R.KEYFRAME_MODES[0], lock_anchor_frame=False,
                anchor_lock_strength=1.0, backward_audio_mode="reversed", ref_short_edge=0, pin_anchor=True,
                auto_match_anchor_frame=False, tail_pad="repeat",
                silent_audio_mode=_SILENT_AUDIO_MODES[1]) -> io.NodeOutput:
        who = "H3 Remake Replace"
        _need_comfy(who)
        lock_aud = (audio is not None) or (str(silent_audio_mode) == _SILENT_AUDIO_MODES[1])
        lk = {"lock": bool(lock_anchor_frame), "lock_s": float(anchor_lock_strength),
              "ref_se": int(ref_short_edge), "pin_anchor": bool(pin_anchor), "lock_audio": lock_aud}
        if backward_audio_mode not in R.BACKWARD_AUDIO_MODES:
            raise ValueError(f"{who}: unknown backward_audio_mode {backward_audio_mode!r}.")
        window = window if window.ndim == 4 else window[None]
        nf, se = int(window.shape[0]), int(short_edge)
        if mode not in R.MODES:
            raise ValueError(f"{who}: unknown mode {mode!r}.")
        if mode != R.MODES[0] and mask is None:
            raise ValueError(f"{who}: mode '{mode}' replaces only what the mask covers - connect 'mask' (the head / "
                             "item matte, one frame per window frame).")
        if keyframe_mode not in R.KEYFRAME_MODES:
            raise ValueError(f"{who}: unknown keyframe_mode {keyframe_mode!r}.")

        af = int(anchor_frame)
        match_note = ""
        if nf > 1 and 0 <= af < nf:
            try:
                _a_probe, _ = _anchor_image(anchor, window, bboxes, af, nf, who)
                _wh, _ww = int(window.shape[1]), int(window.shape[2])
                _a_fit = _fit_keyframe(_a_probe, _ww, _wh, 0, legacy=False)
                _best_i, _best_d, _diffs = _find_best_anchor_frame(window, _a_fit)
                _cur_d = _diffs[af]
                if _best_i != af and _best_d < 0.12 and (_cur_d - _best_d) > 0.03:
                    if bool(auto_match_anchor_frame):
                        match_note = (f"auto_match_anchor_frame: snapped anchor_frame {af} (L1={_cur_d:.3f}) -> "
                                      f"{_best_i} (L1={_best_d:.3f})")
                        af = _best_i
                    else:
                        match_note = (f"WARNING: anchor matches frame {_best_i} (L1={_best_d:.3f}) much closer than "
                                      f"anchor_frame={af} (L1={_cur_d:.3f}) — check AV handle offset or enable "
                                      "auto_match_anchor_frame=True to prevent a seam jump!")
            except Exception:
                pass

        if keyframe_mode == "standard":
            try:
                R.check_frames(nf)
            except R.RemakeError as exc:
                raise _err(who, exc) from exc
            anchor_raw, how = _anchor_image(anchor, window, bboxes, af, nf, who,
                                            pin=bool(pin_anchor) and R.is_placeholder_context(context_images))
            if match_note:
                how = f"{how}; {match_note}"
            res = cls._build_pass(
                clip, vae, audio_vae, window, anchor_raw, how, mode, prompt, subject, se,
                mask, references, context_images, audio, bboxes, af, hold_outside_mask, who, **lk,
            )
            return io.NodeOutput(*([item] for item in res))

        # Bidirectional mode: split at anchor_frame -> backward ([anchor..0]) + forward ([anchor..end]),
        # both with anchor pinned at frame 0 (H3's dedicated 1-frame VAE token) and tail-padded to 17k+5.
        if not R.is_placeholder_context(context_images):
            raise ValueError(f"{who}: bidirectional mode is for standalone / keyframe-anchored clips, not "
                             "context-prefix continuations.")
        if not 0 <= af < nf:
            raise ValueError(f"{who}: anchor_frame {af} is outside this {nf}-frame clip [0, {nf}).")
        anchor_raw, how = _anchor_image(anchor, window, bboxes, af, nf, who, pin=bool(pin_anchor))
        if match_note:
            how = f"{how}; {match_note}"
        try:
            back_win, fwd_win, back_m, fwd_m, meta = R.bidirectional_split_tensors(window, af, mask=mask, min_frames=5,
                                                                                  tail_pad=str(tail_pad))
        except R.RemakeError as exc:
            raise _err(who, exc) from exc
        back_aud, fwd_aud = R.bidirectional_split_audio(audio, af, nf, str(backward_audio_mode))
        if backward_audio_mode != "reversed":
            meta["backward_audio_mode"] = str(backward_audio_mode)

        outs: list[list] = [[], [], [], [], [], []]
        for pass_name in meta["passes"]:
            from mmx_utils import interrupt_check
            interrupt_check.check()
            _emit_stage(_node_id(cls), "replace", pass_name)
            if pass_name == "backward":
                p_win, p_mask, p_aud = back_win, (back_m if mask is not None else None), back_aud
            else:
                p_win, p_mask, p_aud = fwd_win, (fwd_m if mask is not None else None), fwd_aud
            extra = {"keyframe_mode": "bidirectional", "pass": pass_name, "bidirectional": meta}
            res = cls._build_pass(
                clip, vae, audio_vae, p_win, anchor_raw,
                f"{how}; bidirectional {pass_name} pass (source anchor {af} pinned at frame 0)",
                mode, prompt, subject, se, p_mask, references, None, p_aud, None, 0, hold_outside_mask,
                who, extra_report=extra, **lk,
            )
            for idx, item in enumerate(res):
                outs[idx].append(item)
        return io.NodeOutput(*outs)


class MiniMaxH3_BidirectionalJoin(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_BidirectionalJoin",
            display_name="H3 Bidirectional Join (Viggle)",
            category=CATEGORY,
            is_input_list=True,
            description="Joins backward and forward passes emitted by H3 Remake Replace / H3 Remake Conditioning "
                        "when keyframe_mode='bidirectional': un-pads both passes, un-reverses the backward pass, "
                        "blends the shared anchor frame, and restores the exact original frame count and order. "
                        "In keyframe_mode='standard', passes frames (and audio) straight through untouched.",
            inputs=[
                io.Image.Input("images", tooltip="Connect VAEDecode output. Automatically collects both passes in "
                                                 "bidirectional mode, or passes through unchanged in standard mode."),
                io.String.Input("report", force_input=True,
                                tooltip="Connect the `report` output of H3 Remake Replace or H3 Remake Conditioning."),
                io.Combo.Input("seam_blend", options=["average_keyframe", "use_forward", "use_backward"],
                               default="average_keyframe",
                               tooltip="How to combine the shared anchor frame produced at frame 0 of both passes."),
                io.Audio.Input("audio", optional=True,
                               tooltip="Optional VAEDecodeAudio output; un-reverses and joins both passes into one "
                                       "clean soundtrack so downstream nodes execute once."),
                io.Audio.Input("original_audio", optional=True,
                               tooltip="L9.532, optional: the original, unmodified soundtrack. When connected the "
                                       "audio output is this track cut to the joined frame count (use it with "
                                       "backward_audio_mode='silence', whose backward pass decodes silence). "
                                       "Not connected = unchanged."),
                io.Float.Input("detail_match", default=0.0, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="L9.588, optional: blend high-frequency anchor detail smoothly across the "
                                       "bidirectional seam (+/-3 frames) to prevent sharpness pop. 0 = off (unchanged)."),
            ],
            outputs=[
                io.Image.Output(display_name="images",
                                tooltip="Reassembled clip [N, H, W, C] in the exact original chronological order."),
                io.Audio.Output(display_name="audio",
                                tooltip="Reassembled soundtrack in the exact original order (silence if unconnected)."),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, images, report, seam_blend=None, audio=None, original_audio=None, detail_match=None) -> io.NodeOutput:
        who = "H3 Bidirectional Join"
        img_list = list(images) if isinstance(images, (list, tuple)) else [images]
        rep_val = report[0] if isinstance(report, (list, tuple)) and report else report
        blend_val = seam_blend[0] if isinstance(seam_blend, (list, tuple)) and seam_blend else (seam_blend or "average_keyframe")
        dm_raw = detail_match[0] if isinstance(detail_match, (list, tuple)) and detail_match else detail_match
        dm_val = float(dm_raw or 0.0)
        aud_list = (list(audio) if isinstance(audio, (list, tuple)) else [audio]) if audio is not None else None
        try:
            meta = R.parse_bidirectional_meta(rep_val)
            if meta:
                _emit_stage(_node_id(cls), "join", "seam_join")
            out_img = R.bidirectional_join_list(img_list, meta, seam_blend=str(blend_val))
            if dm_val > 1e-4 and isinstance(meta, dict):
                # L9.608 X53: bidirectional_split_tensors writes "anchor_frame" (the older keys never existed).
                k = int(meta.get("anchor_frame", meta.get("keyframe_index", meta.get("anchor", -1))))
                n_f = int(out_img.shape[0])
                if 0 <= k < n_f and n_f > 2:
                    import torch.nn.functional as _F
                    out_img = out_img.clone()
                    anchor_x = out_img[k:k + 1].permute(0, 3, 1, 2).float()
                    anchor_lo = _F.avg_pool2d(_F.pad(anchor_x, (2, 2, 2, 2), mode="reflect"), 5, stride=1)
                    anchor_hi_std = (anchor_x - anchor_lo).std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
                    # Motion-safe high-frequency energy matching with smooth ±5-frame taper (zero sharpness pop!)
                    for d in (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5):
                        idx = k + d
                        if 0 <= idx < n_f:
                            w = dm_val * (1.0 - abs(d) / 6.0)
                            fx = out_img[idx:idx + 1].permute(0, 3, 1, 2).float()
                            flo = _F.avg_pool2d(_F.pad(fx, (2, 2, 2, 2), mode="reflect"), 5, stride=1)
                            fhi = fx - flo
                            fhi_std = fhi.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
                            gain = (1.0 + w * ((anchor_hi_std / fhi_std).clamp(0.65, 1.5) - 1.0))
                            # L9.608 X53: keep the frame's own range (HDR > 1 is not clipped to 1).
                            blended = torch.minimum(torch.maximum(flo + fhi * gain, fx.amin()), fx.amax())
                            out_img[idx:idx + 1] = blended.permute(0, 2, 3, 1).to(dtype=out_img.dtype)
            out_aud = R.bidirectional_join_audio(aud_list, meta)
            orig = original_audio[0] if isinstance(original_audio, (list, tuple)) and original_audio else original_audio
            if orig is not None:
                out_aud = R.fit_audio(orig, int(out_img.shape[0]))
        except (ValueError, KeyError, R.RemakeError) as exc:
            raise _err(who, exc) from exc
        return io.NodeOutput(out_img, out_aud)


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3_RemakeConditioning": MiniMaxH3_RemakeConditioning,
    "MiniMaxH3_RemakeKeyframeUntil": MiniMaxH3_RemakeKeyframeUntil,
    "MiniMaxH3_RemakeNoise": MiniMaxH3_RemakeNoise,
    "MiniMaxH3_RemakePrefix": MiniMaxH3_RemakePrefix,
    "MiniMaxH3_RemakeReplace": MiniMaxH3_RemakeReplace,
    "MiniMaxH3_BidirectionalJoin": MiniMaxH3_BidirectionalJoin,
}
