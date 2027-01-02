# PORTED FROM: https://github.com/BigStationW/ComfyUi-MiniMax-H3-Image-And-Reference-To-Video (no licence
# declared upstream - see CREDITS.md; licence question open with the owner, ledger L8.15)
"""H3 Image + Reference to Video — keyframes and references in one node.

Ported from ComfyUi-MiniMax-H3-Image-And-Reference-To-Video.

H3 takes two kinds of image conditioning and the stock nodes make you choose:
MiniMaxH3ImageToVideo does keyframes, MiniMaxH3ReferenceToVideo does
references. A shot usually wants both - "start here, end there, and it is THIS
person throughout" - so this builds one conditioning payload carrying both.

The private helpers from comfy_extras.nodes_minimax_h3 are deliberately reused
rather than reimplemented: they are what the built-in nodes call, and a second
copy of the canvas arithmetic would drift from them at the next ComfyUI
update. They are private names, so the import is guarded and the failure is
explained rather than crashing the pack's import.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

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

from mmx_utils import h3_geometry as geo
from mmx_utils.cond_frames import latent_rows, packed_mask
from mmx_utils.reference_prep import (
    CANVAS_MULTIPLE,
    LATENT_STRIDE,
    ReferencePrepError,
    canvas_size,
    check_reference_order,
    VISUAL_COND_AUG_KEY,
    VISUAL_COND_AUG_WRITER_KEY,
    core_visual_cond_aug,
    describe,
    reference_scale,
    reference_strength_note,
    reference_strength_to_aug,
    sample_indices,
    sample_timestamps,
    snap_to_latent_grid,
    soundtrack_key,
)

_IMPORT_ERROR: Exception | None = None
try:
    import node_helpers
    import nodes as _comfy_nodes
    from comfy_extras.nodes_minimax_h3 import (
        _empty_av_latent,
        _encode_ref_audio,
        _resize,
        adapt_canvas,
    )
    from comfy_extras.nodes_minimax_h3 import CANVAS_MULTIPLE as _CORE_MULTIPLE
except Exception as _e:  # noqa: BLE001 - private names; see the docstring
    _IMPORT_ERROR = _e
    node_helpers = None  # type: ignore[assignment]
    _comfy_nodes = None  # type: ignore[assignment]
    _empty_av_latent = _encode_ref_audio = _resize = adapt_canvas = None  # type: ignore[assignment]
    _CORE_MULTIPLE = CANVAS_MULTIPLE

MAX_RESOLUTION = getattr(_comfy_nodes, "MAX_RESOLUTION", 16384)


# a third option appended (R5, docs/PLAN_h3_replacement_quality.md): the plate (<Video 1>) is a spatial anchor and
# goes on the target grid; a driving clip (<Video 2>...) shows another shot and keeps core's canvas (no cover-crop)
REF_VIDEO_FITS = ("core canvas", "target grid (zero offset)", "target grid for <Video 1>, core canvas for the rest")
IMAGE_BATCHES = ("first image only", "every image")


def _names(prefix: str, count: int) -> list[str]:
    return [f"{prefix}_{i}" for i in range(1, count + 1)]


class MiniMaxH3_ImageAndReferenceToVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_ImageAndReferenceToVideo",
            display_name="H3 Image + Reference to Video",
            category="MiniMax H3/Conditioning",
            description=(
                "Keyframes AND references in one conditioning. Keyframes "
                "(first/last frame) occupy real frame positions and say where "
                "the shot starts and ends; references (<Picture n>, <Video n>, "
                "<Audio n>) have no position and say who and what sort. The "
                "stock nodes make you pick one; most shots want both."
            ),
            inputs=[
                io.Clip.Input(
                    "clip",
                    tooltip="The H3 text encoder: tokenizes the prompt together with the reference items "
                            "and keyframe images (vision context)."),
                io.Vae.Input(
                    "vae",
                    tooltip="The H3 video VAE: encodes the keyframes, reference images and reference "
                            "videos."),
                io.Vae.Input(
                    "audio_vae",
                    tooltip="The H3 audio VAE: encodes ref_video_audio and ref_audio inputs (resampled to "
                            "its rate). Not used when no audio reference is wired."),
                io.String.Input(
                    "prompt", multiline=True, dynamic_prompts=True,
                    tooltip="Text prompt. References are numbered in wiring order: <Picture n> for "
                            "ref_images, <Video n> for ref_videos, <Audio n> for audio references."),
                io.Int.Input(
                    "width", default=1344, min=32, max=MAX_RESOLUTION, step=32,
                    tooltip="Output width in px (steps of 32); the empty latent is width / 16 wide. "
                            "Keyframes, 'match' reference sizes and target-grid reference videos follow it."),
                io.Int.Input(
                    "height", default=768, min=32, max=MAX_RESOLUTION, step=32,
                    tooltip="Output height in px (steps of 32); the empty latent is height / 16 high. "
                            "Keyframes, 'match' reference sizes and target-grid reference videos follow it."),
                io.Int.Input(
                    "length", default=124, min=5, max=3600, step=17,
                    tooltip="Frames at 24 fps, snapped up to H3's 17k+5 grid. "
                            "124 is about 5 seconds; the model was trained "
                            "around 124-362 and longer is untested, not "
                            "forbidden."),
                io.Image.Input(
                    "first_frame", optional=True,
                    tooltip="Frame 0 of the output. Stretched to the canvas, "
                            "because it is the geometry anchor - cropping it "
                            "would move the shot."),
                io.Image.Input(
                    "last_frame", optional=True,
                    tooltip="The final frame. Cover-cropped to preserve its "
                            "aspect, because it follows the anchor rather than "
                            "setting the geometry."),
                io.Combo.Input(
                    "ref_image_size", options=["match", "max"], default="match",
                    optional=True,
                    tooltip="'match' scales each reference to the generation's "
                            "pixel area. 'max' uses a 2048px short edge for the "
                            "best identity fidelity and is SEVERAL TIMES "
                            "SLOWER - reference tokens ride through every "
                            "sampling step, not just the first.", extra_dict={"c2c_section": "References"}),
                io.Autogrow.Input(
                    "ref_images", optional=True,
                    tooltip="Up to 10 reference images, each a <Picture n> in slot order (see "
                            "image_batches for batches); sized by ref_image_size.",
                    template=io.Autogrow.TemplateNames(
                        input=io.Image.Input(
                            "ref_image",
                            tooltip="Identity/style reference. Downscaled if "
                                    "large, never upscaled."),
                        names=_names("ref_image", 10), min=0)),
                io.Autogrow.Input(
                    "ref_videos", optional=True,
                    tooltip="Up to 4 reference videos, each a <Video n>; cut to the output length and to "
                            "the VAE's frame grid, sized by ref_video_fit.",
                    template=io.Autogrow.TemplateNames(
                        input=io.Image.Input(
                            "ref_video",
                            tooltip="Motion/style reference at 24 fps, 2-15s."),
                        names=_names("ref_video", 4), min=0)),
                io.Autogrow.Input(
                    "ref_video_audios", optional=True,
                    tooltip="Up to 4 soundtracks, each paired with the ref_video of the same number and "
                            "encoded with audio_vae.",
                    template=io.Autogrow.TemplateNames(
                        input=io.Audio.Input(
                            "ref_video_audio",
                            tooltip="Soundtrack of the reference video with the "
                                    "SAME NUMBER. Paired by number, not by "
                                    "position - leaving video 2 empty does not "
                                    "shift video 3's audio onto video 1."),
                        names=_names("ref_video_audio", 4), min=0)),
                io.Autogrow.Input(
                    "ref_audios", optional=True,
                    tooltip="Up to 4 standalone audio references (<Audio n>), encoded with audio_vae, "
                            "added after all reference videos and their soundtracks.",
                    template=io.Autogrow.TemplateNames(
                        input=io.Audio.Input(
                            "ref_audio", tooltip="Standalone voice reference."),
                        names=_names("ref_audio", 4), min=0)),
                # appended last: saved workflows keep their widget order and get the old behaviour
                io.Combo.Input(
                    "ref_video_fit", options=list(REF_VIDEO_FITS), default=REF_VIDEO_FITS[0],
                    optional=True,
                    tooltip="How reference videos are sized. 'core canvas' = what ComfyUI's own "
                            "Reference to Video does (768 short edge, stretched): a reference video "
                            "showing the same shot as the output (its source, pose or depth) then "
                            "reaches the model offset by half a token - the report says by how many "
                            "pixels. 'target grid (zero offset)' sizes it to width x height, so "
                            "every token of it lands exactly on the output's token: use it when the "
                            "reference video is a spatial anchor. Costs more reference tokens. The third choice puts only "
                            "<Video 1> (the plate) on the target grid and leaves a driving clip on core's canvas.",
                            extra_dict={"c2c_section": "References"}),
                # appended last (docs/PLAN_h3_replacement_quality.md R1): the default keeps saved workflows unchanged
                io.Combo.Input(
                    "image_batches", options=list(IMAGE_BATCHES), default=IMAGE_BATCHES[0],
                    optional=True,
                    tooltip="A ref_image slot given a BATCH (H3 Reference Bank identity, H3 Subject Memory "
                            "anchors): 'first image only' uses image 0, as ComfyUI's own Reference to Video does - "
                            "the report then says how many were left out. 'every image' makes each image of the "
                            "batch its own <Picture N>, in order (numbering shifts for the slots after it).",
                    extra_dict={"c2c_section": "References"}),
                # appended last (L9.468 H6 / L2): 1.0 leaves the conditioning key unset = byte-identical to before
                io.Float.Input(
                    "reference_strength", default=1.0, min=0.01, max=1.0, step=0.01,
                    optional=True,
                    tooltip="EXPERIMENTAL, not GPU-verified. 1.0 = unchanged (nothing is written). Below 1 mixes "
                            "noise into the visual condition latents through core's "
                            "minimax_visual_cond_noise_aug (aug = 0.999 x strength), so references steer less. "
                            "GLOBAL: the first/last frame keyframes are weakened too, and those rows also get a "
                            "lower timestep label. It can only weaken, never boost. A later H3 Split Upscale with "
                            "temporal anchors overrides it on chunks after the first and warns.",
                    extra_dict={"c2c_section": "References"}),
                # appended last (aligned-guide CLIP context for pure denoise=1.0 FFP / HeadSwap / FaceMotion / GNM):
                # leaving guide_video_0 unconnected is 100% byte-identical to saved workflows!
                io.Image.Input(
                    "guide_video_0", optional=True,
                    tooltip="Aligned-guide CLIP context video (<Video 1> in Qwen ONLY — no duplicate sidecar "
                            "video reference latent). Pair with H3 Multi Guide (guide_0 + until_step_0) for pure "
                            "denoise=1.0 VFX Edit FFP, Head Swap, and GNM Face Motion without needing BFSNodes.",
                    extra_dict={"c2c_section": "References"}),
                io.Float.Input(
                    "clip_video_fps", default=4.0, min=0.5, max=24.0, step=0.5,
                    optional=True,
                    tooltip="Sampling rate (fps) sent to Qwen3-VL CLIP for guide_video_0 only (default 4.0 fps "
                            "captures fast lip/expression beats cleanly without extra DiT tokens).",
                    extra_dict={"c2c_section": "References"}),
                io.String.Input(
                    "use_on_frames", default="", optional=True, advanced=True,
                    tooltip="Use this prompt and its references only on these output frames, for example 5-42, 52-85. "
                            "Empty: all frames. Start with 'not' for every other frame. Use two of these nodes, one "
                            "with the frames and one with 'not' and the same frames, and join them with Conditioning "
                            "Combine. Frames are rounded out to H3's groups of 1 or 4. Two nodes sample about twice "
                            "as slowly.",
                    extra_dict={"c2c_section": "References"}),
            ],
            outputs=[
                io.Conditioning.Output(
                    display_name="positive",
                    tooltip="The encoded prompt carrying the keyframes (minimax_keyframes: frame 0 and / or "
                            "the last frame) and the references (minimax_refs). Wire to the guider."),
                io.Latent.Output(
                    tooltip="Empty H3 audio + video latent: width x height, length snapped up to 17k+5 frames "
                            "(5k+2 latent frames), silent audio of the same duration. Wire to the sampler."),
                io.String.Output(
                    display_name="report",
                    tooltip="What was built: how many of each reference, what "
                            "the length snapped to, and where keyframes and "
                            "reference videos will fight."),
            ],
        )

    @classmethod
    def execute(cls, clip, vae, audio_vae, prompt, width, height, length,
                first_frame=None, last_frame=None, ref_image_size="match",
                ref_images=None, ref_videos=None, ref_video_audios=None,
                ref_audios=None, ref_video_fit=REF_VIDEO_FITS[0],
                image_batches=IMAGE_BATCHES[0], reference_strength=1.0,
                guide_video_0=None, clip_video_fps=4.0, use_on_frames="") -> io.NodeOutput:
        if _IMPORT_ERROR is not None:
            raise RuntimeError(
                "H3 Image + Reference to Video needs ComfyUI's built-in MiniMax "
                f"H3 nodes, which could not be imported ({_IMPORT_ERROR}). This "
                "ComfyUI build is either too old for H3 or has the H3 extras "
                "disabled.")
        if _CORE_MULTIPLE != CANVAS_MULTIPLE:
            raise RuntimeError(
                f"ComfyUI's H3 canvas granularity changed ({_CORE_MULTIPLE} vs "
                f"the {CANVAS_MULTIPLE} this node was written against). Every "
                "reference would be sized to the wrong grid, so this stops "
                "rather than producing quietly misaligned conditioning.")

        # validated before any encode: an out-of-range value fails fast with a named, fixable error
        visual_aug = reference_strength_to_aug(reference_strength, core_visual_cond_aug())

        latent, frame_count = _empty_av_latent(width, height, length)
        frame_mask, frame_rows = None, []
        if (use_on_frames or "").strip():  # checked before any encode, so a typo fails at once
            video_part, audio_part = latent["samples"].unbind()
            frame_mask, frame_rows = packed_mask(use_on_frames, frame_count, video_part.shape, audio_part.shape)

        def _resize_float(t: torch.Tensor, tw: int, th: int, crop: str = "disabled") -> torch.Tensor:
            from mmx_utils.resample import common_upscale_float
            src = t[..., :3].float()
            out = common_upscale_float(src.movedim(-1, 1), tw, th, "lanczos", crop).movedim(1, -1)
            # float precision, but no Lanczos ringing outside what the picture holds (0..1 for SDR)
            return out.clamp(min(0.0, float(src.min())), max(1.0, float(src.max()))) if src.numel() else out

        # ── keyframes (fl2va) ───────────────────────────────────────────────
        images = []
        keyframes = []
        if first_frame is not None:
            # Stretched, not cropped: this frame defines the framing, and a
            # crop here moves the whole shot.
            img = _resize_float(first_frame[:1], width, height, "disabled")
            images.append(img)
            keyframes.append({"resolved_frame_index": 0, "image": img})
        if last_frame is not None:
            # Cover-cropped: it follows the anchor, so its aspect is preserved
            # rather than the framing.
            img = _resize_float(last_frame[:1], width, height, "center")
            images.append(img)
            keyframes.append({"resolved_frame_index": frame_count - 1, "image": img})

        # ── references (ref2va) ─────────────────────────────────────────────
        # Both lists are appended to in lockstep. The encoder numbers
        # references by the order of `ref_items`; the DiT indexes `ref_blocks`.
        # They must not drift - see check_reference_order.
        ref_items: list[dict] = []
        ref_blocks: list[dict] = []
        geo_notes: list[str] = []
        n_images = n_videos = n_audios = 0

        batch_notes: list[str] = []
        for slot, img in (ref_images or {}).items():
            if img is None:
                continue
            count = int(img.shape[0]) if img.ndim == 4 else 1
            if count > 1 and image_batches != IMAGE_BATCHES[1]:
                batch_notes.append(f"{slot}: a batch of {count} images - only the first is used ({count - 1} left "
                                   "out). Set image_batches to 'every image' to use them all.")
            singles = [img[i:i + 1] for i in range(count)] if image_batches == IMAGE_BATCHES[1] else [img[:1]]
            for single in singles:
                _c2c_interrupt_check()  # L9.525 Stop button
                h, w = int(single.shape[1]), int(single.shape[2])
                scale = reference_scale(width, height, w, h, ref_image_size)
                tw, th = canvas_size(w, h, scale)
                resized = _resize_float(single, tw, th, "disabled")
                ref_items.append({"type": "image", "data": resized})
                ref_blocks.append({
                    "kind": "image",
                    "latent_h": th // LATENT_STRIDE,
                    "latent_w": tw // LATENT_STRIDE,
                    "latent": vae.encode(resized),
                })
                n_images += 1

        ref_video_audios = ref_video_audios or {}
        for name, video_frames in (ref_videos or {}).items():
            _c2c_interrupt_check()  # L9.525 Stop button
            if video_frames is None:
                continue
            soundtrack = ref_video_audios.get(soundtrack_key(name))
            vh, vw = int(video_frames.shape[1]), int(video_frames.shape[2])
            if ref_video_fit == REF_VIDEO_FITS[1] or (ref_video_fit == REF_VIDEO_FITS[2] and n_videos == 0):
                # target grid: every token on the output's token; cover-crop keeps the aspect honest
                cw, ch = int(width), int(height)
                frames = _resize_float(video_frames, cw, ch, "center")
                geo_notes.append(
                    f"<Video {n_videos + 1}>: {vw}x{vh} sized to the target grid {cw}x{ch}"
                    + ("" if abs(vw / vh - cw / ch) < 1e-3 else
                       f" (cover-cropped: aspect {vw / vh:.3f} -> {cw / ch:.3f})")
                    + " - offset 0 against the output")
            else:
                cw, ch = adapt_canvas(vw, vh)
                if vw * vh < cw * ch:
                    cw, ch = canvas_size(vw, vh, 1.0)
                frames = _resize_float(video_frames, cw, ch, "disabled")
                try:
                    off = geo.stream_offset_px((int(width), int(height)), (cw, ch))
                    geo_notes.append(f"<Video {n_videos + 1}>: encoded {cw}x{ch} on the core canvas; if it "
                                     f"shows the same shot as the {width}x{height} output it is "
                                     + geo.describe_offset(off)
                                     + ("" if off["same_grid"] else
                                        ". Set ref_video_fit to 'target grid (zero offset)' to remove it."))
                except geo.H3GeometryError as exc:
                    geo_notes.append(f"<Video {n_videos + 1}>: geometry not measured ({exc})")
            if frames.shape[0] > frame_count:
                frames = frames[:frame_count]
            frames = frames[:snap_to_latent_grid(int(frames.shape[0]))]

            z = vae.encode(frames)
            audio_latent, ref_audio_t = (None, 0)
            if soundtrack is not None:
                audio_latent, ref_audio_t = _encode_ref_audio(audio_vae, soundtrack)
                ref_items.append({"type": "audio"})
                n_audios += 1

            idx = sample_indices(int(frames.shape[0]))
            ref_items.append({
                "type": "video",
                "data": frames[idx],
                "timestamps": sample_timestamps(idx),
            })
            ref_blocks.append({
                "kind": "video_audio" if ref_audio_t else "video",
                "latent_t": z.shape[2],
                "latent_h": ch // LATENT_STRIDE,
                "latent_w": cw // LATENT_STRIDE,
                "ref_audio_t": ref_audio_t,
                "latent": z,
                "audio_latent": audio_latent,
            })
            n_videos += 1

        for audio in (ref_audios or {}).values():
            if audio is None:
                continue
            audio_latent, ref_audio_t = _encode_ref_audio(audio_vae, audio)
            ref_items.append({"type": "audio"})
            ref_blocks.append({"kind": "audio", "ref_audio_t": ref_audio_t,
                               "audio_latent": audio_latent})
            n_audios += 1

        check_reference_order(ref_items, ref_blocks)

        # Optional CLIP-only aligned guide video (<Video N> in Qwen vision context, zero sidecar DiT latent!).
        # Inserted right after existing video refs so <Picture 1..M> and <Video 1..n_videos> keep exact numbering!
        guide_ctx_items: list[dict] = []
        guide_ctx_note = ""
        if guide_video_0 is not None:
            _c2c_interrupt_check()
            g_vid = guide_video_0.unsqueeze(0) if guide_video_0.ndim == 3 else guide_video_0
            if int(g_vid.shape[0]) == 0:
                guide_ctx_note = "guide_video_0 empty — skipped"
            else:
                g_n = min(int(g_vid.shape[0]), int(frame_count))
                g_n = snap_to_latent_grid(g_n) if g_n >= 5 else g_n
                gh, gw = int(g_vid.shape[1]), int(g_vid.shape[2])
                gcw, gch = adapt_canvas(gw, gh)
                if gw * gh < gcw * gch:
                    gcw, gch = canvas_size(gw, gh, 1.0)
                raw_fps = 2.0 if clip_video_fps is None else float(clip_video_fps)
                if math.isnan(raw_fps) or math.isinf(raw_fps):
                    raw_fps = 2.0
                eff_fps = min(24.0, max(0.5, raw_fps))
                g_idx = sorted({
                    round(i * 24.0 / eff_fps)
                    for i in range(max(1, int((g_n / 24.0 * eff_fps) + 0.9999)))
                    if round(i * 24.0 / eff_fps) < g_n
                })
                if not g_idx:
                    g_idx = [0]
                capped_note = ""
                if len(g_idx) > 64:
                    step_i = (len(g_idx) - 1) / 63.0
                    g_idx = [g_idx[int(round(k * step_i))] for k in range(64)]
                    capped_note = " (capped at 64)"
                g_sel = _resize_float(g_vid[g_idx], gcw, gch, "disabled")
                g_ts = [idx_i / 24.0 for idx_i in g_idx]
                guide_ctx_items.append({"type": "video", "data": g_sel, "timestamps": g_ts})
                guide_vid_label = f"<Video {n_videos + 1}>"
                guide_ctx_note = (
                    f"guide_video_0 (CLIP-only {guide_vid_label}): {len(g_idx)} frames @ {eff_fps:g} fps{capped_note} "
                    f"({gcw}x{gch}, 0 sidecar video latents — pair with H3 Multi Guide)"
                )

        # Keyframe images go into the vision context AFTER the references, so
        # reference numbering stays stable: a prompt saying "<Picture 2>" or
        # "<Video 1>" keeps its exact meaning whether or not guide_video_0 / keyframes are wired.
        vid_cut = 0
        for ri, r_item in enumerate(ref_items):
            if r_item.get("type") in ("image", "video"):
                vid_cut = ri + 1
        encoder_items = (
            ref_items[:vid_cut]
            + guide_ctx_items
            + ref_items[vid_cut:]
            + [{"type": "image", "data": im} for im in images]
        )
        tokens = clip.tokenize(prompt, minimax_ref_items=encoder_items)
        cond = clip.encode_from_tokens_scheduled(tokens)

        payload: dict = {}
        if keyframes:
            for kf in keyframes:
                _c2c_interrupt_check()  # L9.525 Stop button
                kf["latent"] = vae.encode(kf.pop("image"))
            payload["minimax_keyframes"] = keyframes
        if ref_blocks:
            payload["minimax_refs"] = ref_blocks
        if visual_aug is not None:
            if not any(b.get("latent") is not None for b in ref_blocks):
                raise ReferencePrepError(
                    f"reference_strength {float(reference_strength):g} has no effect: no reference picture or video "
                    "is wired (audio-only references carry no visual latent). Set reference_strength to 1.0 or wire "
                    "a ref_image / ref_video.")
            payload[VISUAL_COND_AUG_KEY] = visual_aug
            payload[VISUAL_COND_AUG_WRITER_KEY] = (f"H3 Image + Reference to Video "
                                                   f"(reference_strength={float(reference_strength):g})")
        if payload:
            cond = node_helpers.conditioning_set_values(cond, payload)
        if frame_mask is not None:
            cond = node_helpers.conditioning_set_values(cond, {"mask": frame_mask, "set_area_to_bounds": False,
                                                               "mask_strength": 1.0})

        report = describe(len(keyframes), n_images, n_videos, n_audios,
                          ref_image_size, int(length), int(frame_count))
        if geo_notes:
            report += "\n\nGeometry (A16):\n  " + "\n  ".join(geo_notes)
        if batch_notes:
            report += "\n\nReference batches:\n  " + "\n  ".join(batch_notes)
        if guide_ctx_note:
            report += "\n\nAligned-guide CLIP context:\n  " + guide_ctx_note
        if visual_aug is not None:
            report += "\n\nReference strength (L9.468, experimental):\n  " + reference_strength_note(
                reference_strength, visual_aug, len(keyframes))
        if frame_mask is not None:
            spans = latent_rows(frame_count)
            report += "\n\nUsed on frames:\n  " + (", ".join(
                f"{spans[i][0]}-{spans[i][1]}" for i in frame_rows) or "none")
        return io.NodeOutput(cond, latent, report)


__all__ = ["MiniMaxH3_ImageAndReferenceToVideo", "ReferencePrepError"]
