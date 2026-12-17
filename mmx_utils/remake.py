# PORTED FROM: third_party/ComfyUI-Viggle-Remake/nodes.py (Apache-2.0, Viggle Remake authors) - the arithmetic
# (stamps, canvas, pins, audio padding, prefix rows, keyframe release); see CREDITS.md
"""Viggle Remake on H3: the pure part (torch only, no ComfyUI import, so it is tested on CPU without a model).

Remake (two rank-256 LoRAs on MiniMax H3) re-renders a source clip from 1 to 4 painted keyframes. What it does
differently from stock Reference to Video, reproduced from the reference nodes:

* the source clip is ``<Video 1>`` with a TEXT-ONLY presentation: one label per 2 fps block, no vision tokens;
* each image is ``<Picture N>``; with pins, also a keyframe at that real frame of the output;
* the source soundtrack is the clean target audio (noise_mask 0) for the whole denoise;
* a prefix (the previous take's frames) opens a render held clean, like the soundtrack.

The Suite adds one canvas rule for plate work (``framing_canvas``): the window's own framing, stretched, never cropped,
so the decoded frames map back onto the plate by the inverse stretch (docs/PLAN_h3_replacement_quality.md s3).
"""

from __future__ import annotations

from typing import Any, Callable

import torch

FPS, AUDIO_SR, AUDIO_LATENT_FPS = 24, 32000, 40
AUDIO_FRAME_SAMPLES = 800          # one audio latent frame: 32000 / 40
CANVAS = 32                        # H3 canvas multiple (2x2 DiT patch of a 16x VAE)
MAX_PICTURES = 4                   # Remake is trained on 1 to 4 painted keyframes


class RemakeError(ValueError):
    """A wrong input, said in words the node shows."""


def check_frames(nf: int) -> int:
    nf = int(nf)
    if nf < 5 or (nf - 5) % 17:
        legal = ", ".join(str(17 * k + 5) for k in (5, 6, 7, 8, 10, 15, 20))
        raise RemakeError(f"H3 needs 17n + 5 frames (e.g. {legal}); got {nf}. Trim the window or let the Job "
                          "Controller cut it.")
    return nf


def target_latent_t(nf: int) -> int:
    """Video latent frames of an nf-frame H3 target (core: 2 for the first 5 frames, then 5 per 17)."""
    return (int(nf) - 5) // 17 * 5 + 2


def stamps(nf: int) -> list[float]:
    """The conditioner's 2 fps block labels for an nf-frame clip: every 12th frame, merged in pairs, each pair labelled
    with its mean time ("%.1f" rounds half to even, so the first block is <0.2 seconds>)."""
    idx, cursor = [], 0.0
    while round(cursor) < nf:
        if not idx or round(cursor) > idx[-1]:
            idx.append(round(cursor))
        cursor += FPS / 2
    t = [i / 2 for i in range(len(idx))]
    t += t[-1:] * (len(t) % 2)
    return [(t[i] + t[i + 1]) / 2 for i in range(0, len(t), 2)]


def remake_segments(nf: int, n_refs: int, prompt: str) -> list[str]:
    """The text-only presentation, one string per separately tokenized segment."""
    return ["<Video 1>: ", *["<%.1f seconds>" % s for s in stamps(nf)],
            *["<Picture %d>: " % (i + 1) for i in range(int(n_refs))], str(prompt)]


def parse_pins(text: str, n_refs: int, nf: int) -> list[int]:
    try:
        pins = [int(p) for p in str(text or "").replace(",", " ").split()]
    except ValueError as exc:
        raise RemakeError(f"pins must be whole frame numbers separated by commas, e.g. '0, 120' ({exc}).") from exc
    if len(pins) not in (0, int(n_refs)):
        raise RemakeError(f"give one pin per reference image or none: {len(pins)} pins, {n_refs} references.")
    bad = [p for p in pins if not 0 <= p < int(nf)]
    if bad:
        raise RemakeError(f"pins must be output frames in [0, {nf}); got {bad}.")
    return pins


def viggle_canvas(h: int, w: int, se: int) -> tuple[int, int] | None:
    """Remake's canvas: None = the source is used as is (short edge == se, both sides multiples of 32); otherwise the
    (width, height) of the 16:9-class canvas it is cover-cropped onto (832x480, 1280x736)."""
    if min(h, w) == se and not h % CANVAS and not w % CANVAS:
        return None
    long = se * 16 // 9 // CANVAS * CANVAS
    return (long, se) if w >= h else (se, long)


def framing_canvas(h: int, w: int, se: int) -> tuple[int, int]:
    """The window's own framing on an H3 canvas: short edge = se, the long side rounded to a multiple of 32. A pure
    stretch (never a crop): (width, height)."""
    h, w, se = int(h), int(w), int(se)
    if h <= 0 or w <= 0:
        raise RemakeError(f"empty frame {w}x{h}.")
    if w >= h:
        return max(CANVAS, round(w * se / h / CANVAS) * CANVAS), se
    return se, max(CANVAS, round(h * se / w / CANVAS) * CANVAS)


MAX_SHORT_EDGE = 2048              # the short_edge inputs' max (H3 native ceiling): also bounds short_edge 0 (native)
CANVAS_MODES = ("preserve_aspect", "viggle_16_9 (legacy)")


def resolve_short_edge(h: int, w: int, se: int) -> int:
    """L9.569: se > 0 as given; se == 0 = the source's own short edge rounded to the 32 grid, capped at
    MAX_SHORT_EDGE (the same cap the short_edge input has)."""
    se = int(se)
    if se > 0:
        return se
    s = min(int(h), int(w), MAX_SHORT_EDGE)
    return max(CANVAS, round(s / CANVAS) * CANVAS)


ASPECT_TOLERANCE = 0.03           # L9.569 review: near-16:9 sources / pictures within 3% keep the reference's geometry
MAX_LONG_SIDE = 4096               # L9.569 review: a guard against absurd canvases only (e.g. 500x8000 at 2048 = 32768)
TRAINED_SHORT_EDGE = 480           # Remake was trained at 480 / 736


def near_aspect(w1: int, h1: int, w2: int, h2: int, tol: float = ASPECT_TOLERANCE) -> bool:
    """True when w1:h1 is within tol (relative) of w2:h2."""
    a, b = float(w1) / float(h1), float(w2) / float(h2)
    return abs(a - b) <= tol * b


def cap_long_side(cw: int, ch: int, cap: int = MAX_LONG_SIDE) -> tuple[int, int, str | None]:
    """A canvas whose long side exceeds cap, scaled down keeping its aspect (both sides multiples of 32, floored so
    the long side is <= cap). Returns (width, height, note or None)."""
    cw, ch = int(cw), int(ch)
    long = max(cw, ch)
    if long <= cap:
        return cw, ch, None
    f = cap / long
    nw = max(CANVAS, int(cw * f) // CANVAS * CANVAS)
    nh = max(CANVAS, int(ch * f) // CANVAS * CANVAS)
    return nw, nh, (f"canvas {cw}x{ch} exceeds the {cap} px long-side guard: scaled to {nw}x{nh} (aspect kept)")


def short_edge_notes(h: int, w: int, se: int) -> list[str]:
    """Report notes for the short_edge input (L9.569 review): below Remake's training range, and what 0 resolved to."""
    h, w, se = int(h), int(w), int(se)
    notes = []
    if 0 < se < TRAINED_SHORT_EDGE:
        notes.append(f"short_edge {se} is below Remake's training range (480 / 736): expect softer results")
    if se <= 0:
        r = resolve_short_edge(h, w, se)
        if min(h, w) > MAX_SHORT_EDGE:
            notes.append(f"short_edge 0: the {w}x{h} source is scaled to the {MAX_SHORT_EDGE} cap (short edge {r})")
        else:
            notes.append(f"short_edge 0: native {w}x{h} on the 32 grid (short edge {r})")
    return notes


def remake_canvas_info(h: int, w: int, se: int, mode: str = CANVAS_MODES[0]) -> tuple[tuple[int, int] | None, list[str]]:
    """L9.569: H3 Remake Conditioning's canvas, (width, height) or None = the source is used as is, plus report notes.

    viggle_16_9 (legacy): the reference's 16:9-class canvas (viggle_canvas).
    preserve_aspect (default): a source already on its canvas is None (as in legacy); a source within
    ASPECT_TOLERANCE of the legacy canvas's aspect (1920x1080, 1280x720, 3840x2160 ...) gets the legacy canvas, so
    near-16:9 clips are bit-identical to the reference; any other aspect (1:1, 4:3, portrait, ultrawide) gets its own
    aspect at short edge se (framing_canvas, cover-fit by the node), long side guarded by MAX_LONG_SIDE."""
    if mode not in CANVAS_MODES:
        raise RemakeError(f"canvas_mode must be one of {', '.join(CANVAS_MODES)}; got {mode!r}.")
    h, w = int(h), int(w)
    notes = short_edge_notes(h, w, se)
    se = resolve_short_edge(h, w, se)
    legacy = viggle_canvas(h, w, se)
    if mode == CANVAS_MODES[1] or legacy is None:
        return legacy, notes
    if near_aspect(w, h, legacy[0], legacy[1]):
        notes.append(f"near-16:9 source (within {ASPECT_TOLERANCE:.0%}): the Viggle canvas {legacy[0]}x{legacy[1]}")
        return legacy, notes
    cw, ch = framing_canvas(h, w, se)
    cw, ch, cap_note = cap_long_side(cw, ch)
    if cap_note:
        notes.append(cap_note)
    return (None if (cw, ch) == (w, h) else (cw, ch)), notes


def remake_canvas(h: int, w: int, se: int, mode: str = CANVAS_MODES[0]) -> tuple[int, int] | None:
    """remake_canvas_info without the notes."""
    return remake_canvas_info(h, w, se, mode)[0]


def scale_box(box: dict, img_w: int, img_h: int, plate_wh: tuple[int, int] | None) -> tuple[dict, str]:
    """L9.569: a box in PLATE pixels (H3 Subject Crop's bboxes) mapped onto an image of another size (an anchor or
    context frame upscaled / downscaled from the plate): x and y scaled by img / plate. Returns (box, note).

    plate_wh None (boxes without mmx_plate_size): the box is used as is - exactly the old behaviour (crop_box clamps);
    the plate size is never estimated. plate == image: the box as is. A box lying wholly outside the image raises
    RemakeError ("lies outside"). Clamping to the image is left to crop_box (unchanged)."""
    img_w, img_h = int(img_w), int(img_h)
    x, y, bw, bh = (float(box[k]) for k in ("x", "y", "width", "height"))
    scaled = ""
    if plate_wh is None:
        out, nx, ny, nw, nh = dict(box), x, y, bw, bh
        note = "boxes carry no plate size; anchor assumed plate-sized"
    else:
        pw, ph = int(plate_wh[0]), int(plate_wh[1])
        if pw <= 0 or ph <= 0:
            raise RemakeError(f"plate size {pw}x{ph} is empty.")
        if (pw, ph) == (img_w, img_h):
            out, nx, ny, nw, nh = dict(box), x, y, bw, bh
            note = f"box at the image's size (plate {pw}x{ph})"
        else:
            sx, sy = img_w / pw, img_h / ph
            nx, ny, nw, nh = x * sx, y * sy, bw * sx, bh * sy
            out = {**box, "x": nx, "y": ny, "width": nw, "height": nh}
            scaled = f" (scaled from plate {pw}x{ph} to ({nx:.1f},{ny:.1f} {nw:.1f}x{nh:.1f}))"
            note = (f"box scaled x{sx:.4f} / y{sy:.4f} (plate {pw}x{ph} -> image {img_w}x{img_h}): "
                    f"({x:g},{y:g} {bw:g}x{bh:g}) -> ({nx:.1f},{ny:.1f} {nw:.1f}x{nh:.1f})")
            if abs(sx - sy) > 0.01 * max(sx, sy):
                note += "; WARNING the image and the plate have different aspects (non-uniform scale)"
    if nw <= 0 or nh <= 0 or nx >= img_w or ny >= img_h or nx + nw <= 0 or ny + nh <= 0:
        raise RemakeError(f"the box {box}{scaled} lies outside the {img_w}x{img_h} image.")
    if nx < 0 or ny < 0 or nx + nw > img_w or ny + nh > img_h:
        note += "; clamped to the image"
    return out, note


def plate_size_of(boxes: list[dict]) -> tuple[int, int] | None:
    """The plate (width, height) H3 Subject Crop recorded in its boxes' metadata (mmx_plate_size), else None."""
    for b in boxes:
        meta = b.get("metadata") if isinstance(b, dict) else None
        size = meta.get("mmx_plate_size") if isinstance(meta, dict) else None
        if isinstance(size, (list, tuple)) and len(size) == 2 and int(size[0]) > 0 and int(size[1]) > 0:
            return int(size[0]), int(size[1])
    return None


def ref_canvas(rh: int, rw: int, se: int) -> tuple[int, int]:
    """A <Picture N>'s size: its own aspect at short edge se, each side rounded to 32, no area cap: (width, height)."""
    s = min(rh, rw)
    th = max(CANVAS, round(rh * se / s / CANVAS) * CANVAS)
    tw = max(CANVAS, round(rw * se / s / CANVAS) * CANVAS)
    return tw, th


def prefix_rows(k: int) -> int:
    """Latent frames that hold k prefix frames (k a multiple of 17: 5 latents per 17 frames)."""
    return int(k) // 17 * 5


def check_prefix(k: int, nf: int) -> None:
    if k <= 0 or k % 17:
        raise RemakeError(f"the prefix must be 17, 34, 51 ... frames; got {k}. In a job, set H3 Task Spec's context "
                          "to a multiple of 17 - the window's first context frames ARE the accepted frames, so a "
                          "shorter prefix would generate accepted frames again.")
    if prefix_rows(k) >= target_latent_t(nf):
        raise RemakeError(f"a {k}-frame prefix fills the whole {nf}-frame render - shorten the context.")


def prepare_wav(audio: dict | None, nf: int, resample: Callable[[torch.Tensor, int, int], torch.Tensor]) -> torch.Tensor:
    """The soundtrack the target holds clean: nf/24 s, padded to (nf+1)/24 s, stereo, at 32 kHz, then zero-padded to
    whole 800-sample latent frames (VAE.encode would centre-crop instead and shift the track by up to 400 samples).
    Silence when there is no audio. Returns [2, n]."""
    n = round((int(nf) + 1) / FPS * AUDIO_SR)
    wav = torch.zeros(2, n)
    if audio is not None:
        wav, sr = audio["waveform"][0].float(), int(audio["sample_rate"])
        wav = wav.repeat(2, 1) if wav.shape[0] == 1 else wav[:2]
        wav = wav[:, :round(int(nf) / FPS * sr)]
        wav = resample(wav, sr, AUDIO_SR) if sr != AUDIO_SR else wav
    wav = torch.nn.functional.pad(wav, (0, max(0, n - wav.shape[1])))[:, :n]
    return torch.nn.functional.pad(wav, (0, -n % AUDIO_FRAME_SAMPLES))


def audio_latent_len(nf: int) -> int:
    return round(int(nf) / FPS * AUDIO_LATENT_FPS)


def release_payload(p: dict) -> dict:
    """The H3 payload once the keyframes are released: only the references remain as condition latents; the layout
    is rebuilt by the model from the shapes (Remake's KeyframeUntil)."""
    refs = p.get("refs") or []
    return dict(p, keyframes=None, layout=None,
                cond_video_latents=[r["latent"] for r in refs if "latent" in r],
                cond_audio_latents=[r["audio_latent"] for r in refs if r.get("audio_latent") is not None])


def noise_skip_shapes(cond_extra: dict) -> list[tuple[int, ...]]:
    """Shapes the reference script draws noise for before the target's (refs, then keyframes)."""
    blocks = list(cond_extra.get("minimax_refs", [])) + list(cond_extra.get("minimax_keyframes", []))
    return [tuple(b["latent"].shape) for b in blocks if "latent" in b]


def is_placeholder_context(images: torch.Tensor | None) -> bool:
    """The Job Controller's 'no context' image ([1, 8, 8, 3] zeros) or nothing at all."""
    if images is None:
        return True
    if images.ndim == 4 and tuple(images.shape[:3]) == (1, 8, 8) and not bool(images.abs().sum() > 0):
        return True
    return False


def normalize_boxes(bboxes: Any, n: int) -> list[dict]:
    """A single box, a list of boxes, or a per-frame list of box lists -> one box dict per frame."""
    if isinstance(bboxes, dict):
        return [bboxes] * n
    if isinstance(bboxes, list) and bboxes:
        if all(isinstance(f, dict) for f in bboxes):
            frames = [[f] for f in bboxes]
        elif all(isinstance(f, list) and f and isinstance(f[0], dict) for f in bboxes):
            frames = bboxes
        else:
            frames = None
        if frames is not None:
            if len(frames) == 1:
                return [frames[0][0]] * n
            return [f[0] for f in frames]
    raise RemakeError("bboxes must be H3 Subject Crop's boxes: one box per frame.")


def crop_box(image: torch.Tensor, box: dict) -> torch.Tensor:
    """[1, H, W, C] cut to box {x, y, width, height} (clamped to the image)."""
    h, w = int(image.shape[1]), int(image.shape[2])
    x0, y0 = max(0, int(round(box["x"]))), max(0, int(round(box["y"])))
    x1, y1 = min(w, x0 + int(round(box["width"]))), min(h, y0 + int(round(box["height"])))
    if x1 <= x0 or y1 <= y0:
        raise RemakeError(f"the anchor box {box} lies outside the {w}x{h} anchor.")
    return image[:, y0:y1, x0:x1]


def full_boxes(n: int, w: int, h: int) -> list[list[dict]]:
    """One whole-window box per frame (H3 Plate Restore's per-frame box list)."""
    return [[{"x": 0, "y": 0, "width": int(w), "height": int(h)}] for _ in range(int(n))]


# ── bidirectional keyframe split / join (anchor at frame 0 in both branches) ─────────────────────────────────────

KEYFRAME_MODES = ("standard", "bidirectional")


def next_h3_frames(n: int, min_frames: int = 5) -> int:
    """Smallest valid H3 frame count (17k + 5) >= max(n, min_frames, 5)."""
    target = max(int(n), int(min_frames), 5)
    rem = (target - 5) % 17
    return target if rem == 0 else target + (17 - rem)


TAIL_PAD_MODES = ("repeat", "reflect", "ping-pong")


def _tail_indices(cur: int, pad_n: int, mode: str) -> list[int]:
    """L9.588: source frame indices of the pad_n padding frames after a cur-frame clip.
    repeat: the last frame (old behaviour). reflect: mirrored back once without repeating the edge frame
    (cur-2, cur-3, ..., 0), then frame 0 held. ping-pong: keeps bouncing (cur-2 .. 0, 1 .. cur-1, cur-2 ..) so the
    motion never freezes. A 1-frame clip can only repeat."""
    if mode == "repeat" or cur < 2:
        return [cur - 1] * pad_n
    if mode == "reflect":
        return [max(0, cur - 2 - k) for k in range(pad_n)]
    period = 2 * (cur - 1)                      # ping-pong: positions cur-1 .. 0 .. cur-1, edges once per bounce
    out = []
    for k in range(pad_n):
        p = (k + 1) % period                    # steps after the last frame
        out.append(cur - 1 - p if p <= cur - 1 else p - (cur - 1))
    return out


def _pad_tail(t: torch.Tensor, target_len: int, mode: str = "repeat") -> torch.Tensor:
    cur = int(t.shape[0])
    if cur >= target_len:
        return t[:target_len]
    pad_n = target_len - cur
    if mode == "repeat" or cur < 2:
        tail = t[-1:].repeat(pad_n, *([1] * (t.ndim - 1)))
    else:
        idx = torch.tensor(_tail_indices(cur, pad_n, mode), dtype=torch.long, device=t.device)
        tail = t.index_select(0, idx)
    return torch.cat([t, tail], dim=0)


def bidirectional_split_tensors(
    images: torch.Tensor,
    anchor_frame: int,
    mask: torch.Tensor | None = None,
    min_frames: int = 5,
    tail_pad: str = "repeat",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Split [N, H, W, C] at anchor_frame into two frame-0-anchored branches:
      - backward: [anchor, anchor-1, ..., 0] + tail-pad to 17k+5 (anchor is frame 0)
      - forward:  [anchor, anchor+1, ..., N-1] + tail-pad to 17k+5 (anchor is frame 0)
    Both branches put the edited keyframe at frame 0 (H3's dedicated 1-frame VAE token).
    When anchor_frame is 0 or N-1, meta['passes'] lists only the needed branch so GPU work isn't doubled.
    tail_pad (L9.588): how the padding frames are made (TAIL_PAD_MODES; 'repeat' = the old frozen last frame).
    The padding frames are generated, then dropped by the join.
    """
    n = int(images.shape[0])
    af = int(anchor_frame)
    if tail_pad not in TAIL_PAD_MODES:
        raise RemakeError(f"tail_pad must be one of {', '.join(TAIL_PAD_MODES)}; got {tail_pad!r}.")
    if n < 1:
        raise RemakeError("empty image batch.")
    if not 0 <= af < n:
        raise RemakeError(f"anchor_frame {af} is outside [0, {n}).")

    back_raw = torch.flip(images[:af + 1], dims=[0])     # [anchor .. 0]
    fwd_raw = images[af:]                                # [anchor .. N-1]
    back_real = int(back_raw.shape[0])
    fwd_real = int(fwd_raw.shape[0])
    back_padded = next_h3_frames(back_real, min_frames)
    fwd_padded = next_h3_frames(fwd_real, min_frames)

    back_img = _pad_tail(back_raw, back_padded, tail_pad)
    fwd_img = _pad_tail(fwd_raw, fwd_padded, tail_pad)

    if mask is None:
        h, w = int(images.shape[1]), int(images.shape[2])
        back_m = torch.ones((back_padded, h, w), dtype=torch.float32, device=images.device)
        fwd_m = torch.ones((fwd_padded, h, w), dtype=torch.float32, device=images.device)
    else:
        m = mask if mask.ndim == 3 else mask[None]
        if int(m.shape[0]) == 1:
            m = m.expand(n, -1, -1)
        if int(m.shape[0]) != n:
            raise RemakeError(f"mask has {int(m.shape[0])} frames, images has {n}.")
        back_m = _pad_tail(torch.flip(m[:af + 1], dims=[0]), back_padded, tail_pad)
        fwd_m = _pad_tail(m[af:], fwd_padded, tail_pad)

    if n == 1 or af == 0:
        passes = ["forward"]
    elif af == n - 1:
        passes = ["backward"]
    else:
        passes = ["backward", "forward"]

    meta: dict[str, Any] = {
        "bidirectional": True,
        "total_frames": n,
        "anchor_frame": af,
        "passes": passes,
        "back_real": back_real,
        "back_padded": back_padded,
        "fwd_real": fwd_real,
        "fwd_padded": fwd_padded,
    }
    if tail_pad != "repeat":                             # default: the meta (and report JSON) exactly as before
        meta["tail_pad"] = tail_pad
    return back_img, fwd_img, back_m, fwd_m, meta


BACKWARD_AUDIO_MODES = ("reversed", "silence")


def lock_anchor_latent(video: torch.Tensor, vmask: torch.Tensor, anchor_latent: torch.Tensor,
                       strength: float) -> tuple[torch.Tensor, torch.Tensor]:
    """L9.532: write the anchor's 1-frame latent into latent frame 0 (H3's dedicated 1-frame causal token) and set its
    noise mask to 1 - strength (1.0 = held clean, pin to pin). Latent frames k > 0 are never touched. Returns clones."""
    s = float(strength)
    if not 0.0 <= s <= 1.0:
        raise RemakeError(f"anchor_lock_strength {s} is outside [0, 1].")
    a = anchor_latent[:, :, :1]
    if tuple(a.shape[-2:]) != tuple(video.shape[-2:]) or int(a.shape[1]) != int(video.shape[1]):
        raise RemakeError(f"anchor latent {tuple(a.shape)} does not fit the video latent {tuple(video.shape)}.")
    video, vmask = video.clone(), vmask.clone()
    video[:, :, :1] = a.to(video)
    vmask[:, :, :1] = 1.0 - s
    return video, vmask


def fit_audio(audio: dict | None, total_frames: int) -> dict | None:
    """The original soundtrack cut / zero-padded to exactly total_frames at 24 fps (L9.532 re-attach)."""
    if audio is None:
        return None
    sr = int(audio["sample_rate"])
    wf = audio["waveform"]
    n = round(int(total_frames) / FPS * sr)
    wf = wf[..., :n] if wf.shape[-1] >= n else torch.nn.functional.pad(wf, (0, n - wf.shape[-1]))
    return {"waveform": wf.contiguous(), "sample_rate": sr}


def bidirectional_split_audio(
    audio: dict | None,
    anchor_frame: int,
    total_frames: int,
    backward_mode: str = "reversed",
) -> tuple[dict | None, dict | None]:
    """Slice and reverse/offset audio [B, C, S] to match backward ([anchor..0]) and forward ([anchor..N-1]) passes.
    backward_mode 'silence' (L9.532): the backward pass gets zeros of the same length (reversed speech never drives the
    lips); the forward pass always keeps the real audio."""
    if backward_mode not in BACKWARD_AUDIO_MODES:
        raise RemakeError(f"unknown backward_audio_mode {backward_mode!r}.")
    if audio is None:
        return None, None
    wf = audio["waveform"]
    sr = int(audio["sample_rate"])
    af = int(anchor_frame)
    n = int(total_frames)
    s_anchor_start = round(af / FPS * sr)
    s_back_end = round((af + 1) / FPS * sr)
    s_total_end = round(n / FPS * sr)
    total_s = int(wf.shape[-1])
    if total_s < s_total_end:
        wf = torch.nn.functional.pad(wf, (0, s_total_end - total_s))
    back_wf = torch.flip(wf[..., :s_back_end], dims=[-1]).contiguous()
    if backward_mode == "silence":
        back_wf = torch.zeros_like(back_wf)
    fwd_wf = wf[..., s_anchor_start:s_total_end].contiguous()
    return {"waveform": back_wf, "sample_rate": sr}, {"waveform": fwd_wf, "sample_rate": sr}


def bidirectional_join_tensors(
    backward_out: torch.Tensor,
    forward_out: torch.Tensor,
    meta: dict[str, Any],
    seam_blend: str = "average_keyframe",
) -> torch.Tensor:
    """Reassemble backward + forward Viggle outputs back into the exact original [0 .. N-1] order."""
    total = int(meta["total_frames"])
    af = int(meta["anchor_frame"])
    back_real = int(meta["back_real"])
    fwd_real = int(meta["fwd_real"])

    if int(backward_out.shape[0]) < back_real:
        raise RemakeError(f"backward_out has {int(backward_out.shape[0])} frames, need >= {back_real}.")
    if int(forward_out.shape[0]) < fwd_real:
        raise RemakeError(f"forward_out has {int(forward_out.shape[0])} frames, need >= {fwd_real}.")

    # Un-pad and reverse backward branch back to chronological [0 .. anchor]
    back_chrono = torch.flip(backward_out[:back_real], dims=[0])   # [0 .. anchor]
    fwd_chrono = forward_out[:fwd_real]                             # [anchor .. N-1]

    if af == 0:
        out = fwd_chrono
    elif af == total - 1:
        out = back_chrono
    else:
        if seam_blend == "use_forward":
            seam = fwd_chrono[0:1]
        elif seam_blend == "use_backward":
            seam = back_chrono[-1:]
        else:
            seam = 0.5 * (back_chrono[-1:] + fwd_chrono[0:1])
        out = torch.cat([back_chrono[:-1], seam, fwd_chrono[1:]], dim=0)

    if int(out.shape[0]) != total:
        raise RemakeError(f"joined frame count {int(out.shape[0])} != original {total}.")
    return out


def bidirectional_join_list(
    images_list: list[torch.Tensor],
    meta: dict[str, Any] | None,
    seam_blend: str = "average_keyframe",
) -> torch.Tensor:
    """Join a ComfyUI list of pass outputs using meta['passes']; passes through cleanly in standard mode."""
    if not images_list:
        raise RemakeError("no image batches received.")
    if not meta or not meta.get("bidirectional"):
        if len(images_list) == 1:
            return images_list[0]
        raise RemakeError(f"received {len(images_list)} image passes but report has no bidirectional metadata - "
                          "connect the `report` output of H3 Remake Replace / Conditioning.")
    passes = list(meta.get("passes", ["backward", "forward"]))
    if len(images_list) != len(passes):
        raise RemakeError(f"expected {len(passes)} pass(es) ({passes}), got {len(images_list)}.")
    if passes == ["forward"]:
        fwd_real = int(meta["fwd_real"])
        if int(images_list[0].shape[0]) < fwd_real:
            raise RemakeError(f"forward_out has {int(images_list[0].shape[0])} frames, need >= {fwd_real}.")
        return images_list[0][:fwd_real]
    if passes == ["backward"]:
        back_real = int(meta["back_real"])
        if int(images_list[0].shape[0]) < back_real:
            raise RemakeError(f"backward_out has {int(images_list[0].shape[0])} frames, need >= {back_real}.")
        return torch.flip(images_list[0][:back_real], dims=[0])
    if passes == ["backward", "forward"]:
        return bidirectional_join_tensors(images_list[0], images_list[1], meta, seam_blend=seam_blend)
    raise RemakeError(f"unsupported bidirectional passes {passes!r}.")


def bidirectional_join_audio(
    audio_list: list[dict] | None,
    meta: dict[str, Any] | None,
) -> dict:
    """Reassemble a ComfyUI list of decoded audio passes back into original chronological order."""
    if not audio_list or all(a is None for a in audio_list):
        n = int(meta["total_frames"]) if (meta and "total_frames" in meta) else 1
        return {"waveform": torch.zeros(1, 2, max(1, round(n / FPS * AUDIO_SR))), "sample_rate": AUDIO_SR}
    items = [a for a in audio_list if a is not None]
    if not meta or not meta.get("bidirectional"):
        return items[0]
    passes = list(meta.get("passes", ["backward", "forward"]))
    if len(items) != len(passes):
        return items[0]
    sr = int(items[0]["sample_rate"])
    af = int(meta["anchor_frame"])
    total = int(meta["total_frames"])
    back_real = int(meta["back_real"])
    fwd_real = int(meta["fwd_real"])

    def _fit(wf: torch.Tensor, samples: int) -> torch.Tensor:
        if wf.shape[-1] >= samples:
            return wf[..., :samples]
        return torch.nn.functional.pad(wf, (0, samples - wf.shape[-1]))

    if passes == ["forward"]:
        return {"waveform": _fit(items[0]["waveform"], round(fwd_real / FPS * sr)).contiguous(), "sample_rate": sr}
    if passes == ["backward"]:
        b = torch.flip(_fit(items[0]["waveform"], round(back_real / FPS * sr)), dims=[-1])
        return {"waveform": b.contiguous(), "sample_rate": sr}
    # ["backward", "forward"]: keep [0 .. anchor) from un-reversed backward + [anchor .. N) from forward
    b_full = torch.flip(_fit(items[0]["waveform"], round(back_real / FPS * sr)), dims=[-1])
    b_head = b_full[..., :round(af / FPS * sr)]
    f_tail = _fit(items[1]["waveform"], round(fwd_real / FPS * sr))
    joined = torch.cat([b_head, f_tail], dim=-1)
    return {"waveform": _fit(joined, round(total / FPS * sr)).contiguous(), "sample_rate": sr}


def parse_bidirectional_meta(report_text: str | None) -> dict[str, Any] | None:
    """Extract the bidirectional metadata dict from H3 Remake Replace's JSON report or Remake Conditioning's report."""
    import json

    if not report_text:
        return None
    s = str(report_text).strip()
    if not s:
        return None
    # Direct JSON (H3 Remake Replace report or raw split_meta)
    try:
        data = json.loads(s)
        if isinstance(data, dict):
            if isinstance(data.get("bidirectional"), dict):
                return data["bidirectional"]
            if data.get("bidirectional") is True and "total_frames" in data and "anchor_frame" in data:
                return data
            if "total_frames" in data and "anchor_frame" in data and "back_real" in data:
                return {**data, "bidirectional": True}
            return None
    except ValueError:
        pass
    # Embedded JSON line at end of H3 Remake Conditioning's text report
    for line in reversed(s.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                data = json.loads(line)
                if isinstance(data, dict):
                    if isinstance(data.get("bidirectional"), dict):
                        return data["bidirectional"]
                    if data.get("bidirectional") is True:
                        return data
            except ValueError:
                continue
    return None


# ── L9.588: report warnings (text only) and the Join's optional detail match ────────────────────────────────────────

def ref_edge_notes(ref_se: int, canvas_se: int, pic_short_edges: list[int]) -> list[str]:
    """Warnings for ref_short_edge (no behaviour change). ref_se <= 0 (the default) = no notes. Otherwise: a
    ref_short_edge below the canvas's short edge encodes <Picture N> below the video's resolution, and a picture
    whose own short edge is below ref_short_edge is upscaled to it - either way the reference carries soft detail."""
    r, c = int(ref_se), int(canvas_se)
    if r <= 0:
        return []
    notes = []
    if r < c:
        notes.append(f"WARNING ref_short_edge {r} is smaller than the canvas short edge {c}: <Picture N> are encoded "
                     f"below the video's resolution (softer reference detail); use 0 or >= {c}")
    for i, s in enumerate(pic_short_edges):
        if int(s) < r:
            notes.append(f"WARNING picture {i + 1} is {int(s)} px on its short edge, upscaled to ref_short_edge {r}: "
                         "an upscaled reference carries no extra detail")
    return notes


# Keyframe Until calibration. The reference node says keyframe_until 0.9 = "the last two of six forwards". With H3's
# trained video shift 12 (core supported_models.MiniMaxH3) sigma = 12t / (1 + 11t) >= 0.9 iff t >= 0.4286, so six
# simple steps (t = 1, .833, .667, .5 | .333, .167) hold the keyframes for exactly 4 forwards and release them for 2.
# The value is therefore calibrated for 6 steps at shift 12; other schedules give another split.
KFU_CALIBRATED_STEPS = 6
KFU_CALIBRATED_SHIFT = 12.0
KFU_CALIBRATED_HELD = 4 / 6


def keyframe_until_schedule_notes(keyframe_until: float, sigmas) -> list[str]:
    """Warnings for a sampling schedule (1-D sigmas, final 0 included) used with Keyframe Until. Empty when the
    schedule has <= 6 steps and holds the keyframes for at most 4/6 of them (the calibration). More steps, or a larger
    held share (what a shift above 12 does), get one note with the actual held / released split."""
    s = [float(x) for x in (sigmas.flatten().tolist() if isinstance(sigmas, torch.Tensor) else sigmas)]
    steps = len(s) - 1
    if steps < 1:
        return []
    kf = float(keyframe_until)
    step_s = s[:-1]
    held_s = [x for x in step_s if x >= kf]
    held = len(held_s)
    released = steps - held
    why = []
    if steps > KFU_CALIBRATED_STEPS:
        why.append(f"{steps} steps > {KFU_CALIBRATED_STEPS}")
    if held > KFU_CALIBRATED_HELD * steps + 1e-9:
        why.append(f"held share {held}/{steps} > 4/6 (a shift above {KFU_CALIBRATED_SHIFT:g} does this)")
    if not why:
        return []
    low_held = f"{min(held_s):.3f}" if held_s else "none"
    rel = [x for x in step_s if x < kf]
    first_rel = f"{max(rel):.3f}" if rel else "none"
    return [f"WARNING keyframe_until {kf:g}: keyframes held for {held} of {steps} forwards, released for {released} "
            f"(lowest held sigma {low_held}, first released sigma {first_rel}); {'; '.join(why)}. 0.9 is calibrated "
            f"for {KFU_CALIBRATED_STEPS} steps at shift {KFU_CALIBRATED_SHIFT:g} (4 held / 2 released): this schedule "
            "is not calibrated - A/B before trusting it; a lower keyframe_until keeps the keyframes for more forwards."]


def keyframe_until_shift_note(keyframe_until: float, shift) -> str | None:
    """A note when the model's video shift is above the calibration's 12 (the keyframes are then held longer)."""
    try:
        sh = float(shift)
    except (TypeError, ValueError):
        return None
    if sh > KFU_CALIBRATED_SHIFT + 1e-9:
        t = float(keyframe_until) / (sh - (sh - 1.0) * float(keyframe_until)) if sh > 0 else 0.0
        kf = float(keyframe_until)
        return (f"WARNING keyframe_until {kf:g} with video shift {sh:g} (> {KFU_CALIBRATED_SHIFT:g}, "
                f"the calibration): keyframes are held until t = {t:.3f} instead of 0.429, so fewer forwards run "
                "without them; not calibrated - A/B before trusting it.")
    return None


def _box3(x: torch.Tensor) -> torch.Tensor:
    """3x3 box low-pass of [1, C, H, W] with replicate padding."""
    return torch.nn.functional.avg_pool2d(torch.nn.functional.pad(x, (1, 1, 1, 1), mode="replicate"), 3, stride=1)


def _hf_sd(x: torch.Tensor) -> float:
    return float((x - _box3(x)).pow(2).mean().sqrt())


def match_detail_to_anchor(frames: torch.Tensor, anchor_idx: int, amount: float,
                           max_gain: float = 4.0) -> tuple[torch.Tensor, list[float]]:
    """L9.588 (experimental): raise each frame's fine detail (3x3 high-pass, the energy measure of
    mmx_utils/face_refine._match_detail) toward the anchor frame's, so frames far from the anchor do not drift waxy.
    Whole frame, boost only (a frame sharper than the anchor is never smoothed), gain clamped to max_gain; float-safe:
    each frame is clamped to its own original [min, max], never to [0, 1]. amount 0 = the input itself, unchanged.
    Only the first 3 channels are touched. Returns (frames, per-frame gains)."""
    a = float(amount)
    n = int(frames.shape[0])
    if a <= 0.0 or n == 0:
        return frames, [1.0] * n
    ai = min(max(0, int(anchor_idx)), n - 1)
    out = frames.clone()
    to = lambda i: frames[i:i + 1, ..., :3].float().movedim(-1, 1)   # noqa: E731
    sd_a = _hf_sd(to(ai))
    gains = []
    for i in range(n):
        if i == ai:
            gains.append(1.0)
            continue
        x = to(i)
        ratio = min(max(sd_a / max(_hf_sd(x), 1e-6), 1.0), float(max_gain))
        g = 1.0 + (ratio - 1.0) * min(a, 1.0)
        gains.append(g)
        if g == 1.0:
            continue
        lo = _box3(x)
        y = (lo + (x - lo) * g).clamp(float(x.min()), float(x.max()))
        out[i, ..., :3] = y.movedim(1, -1)[0].to(frames.dtype)
    return out, gains


# ── default prompts (six sections, docs/PLAN_h3_replacement_quality.md s3) ────────────────────────────────────────

MODES = ("character", "face / head", "item / prop")


def default_sections(mode: str, subject: str, anchor_frame: int) -> dict[str, str]:
    subject = str(subject or "").strip() or ("the new object" if mode == MODES[2] else "the new character")
    pic = (f"<Picture 1> is frame {int(anchor_frame)} of <Video 1> repainted: it shows exactly how the result must "
           "look.")
    plate = ("<Video 1> is the source video: it defines framing, camera motion, timing, light and composition.")
    keep = ("<Video 1> (everything not named above): fully_preserved - background, other people, lighting, grain, "
            "camera, framing and timing are retained.")
    sound = "Copied from <Video 1>."
    if mode == MODES[1]:
        return {
            "subject_definitions": (f"<Subject 1> is {subject}: the head and face shown in <Picture 1>.\n"
                                    f"{pic}\n<Subject 2> is the performer in <Video 1>, whose head is replaced.\n"
                                    f"{plate}"),
            "summary": ("[video editing + reference generation] The target video is <Video 1> with only the head and "
                        "face of <Subject 2> replaced by those of <Subject 1>, inside the masked region. Expression, "
                        "eye and lip movement, head pose and timing follow <Subject 2>."),
            "retention_analysis": ("<Subject 1> (head and face): attribute_transfer - identity from <Picture 1> in "
                                   "every frame.\n<Subject 2> (body, wardrobe, performance): fully_preserved.\n" + keep),
            "detailed_description": ("The target video matches the live-action plate in lens, lighting and grade.\n"
                                     "[Shot 1] Continuous take from <Video 1>; only the head is <Subject 1>, lit by the "
                                     "plate's light."),
            "overall_soundscape": sound, "non_diegetic_music": "none.",
        }
    if mode == MODES[2]:
        return {
            "subject_definitions": (f"<Subject 1> is {subject} as shown in <Picture 1>.\n{pic}\n"
                                    f"<Subject 2> is the object in the masked region of <Video 1>; it is replaced.\n"
                                    f"{plate}"),
            "summary": ("[video editing + reference generation] The target video is <Video 1> with only the masked "
                        "object replaced by <Subject 1>, in its place, scale, perspective and motion, held and moved "
                        "exactly as <Subject 2> was."),
            "retention_analysis": ("<Subject 1> (the object): attribute_transfer - look from <Picture 1>.\n"
                                   "Hands and people touching it: fully_preserved.\n" + keep),
            "detailed_description": ("The target video matches the live-action plate in lens, lighting and grade.\n"
                                     "[Shot 1] Continuous take from <Video 1>; <Subject 1> sits where <Subject 2> was, "
                                     "with the plate's light, shadows and reflections."),
            "overall_soundscape": sound, "non_diegetic_music": "none.",
        }
    return {
        "subject_definitions": (f"<Subject 1> is {subject} as shown in <Picture 1>.\n{pic}\n"
                                f"<Subject 2> is the performer in <Video 1>; the performer is replaced.\n{plate}"),
        "summary": ("[video editing + reference generation] The target video is <Video 1> with <Subject 2> replaced by "
                    "<Subject 1> in every frame, the same person throughout. Pose, expression, lip movement and "
                    "timing follow <Subject 2>."),
        "retention_analysis": ("<Subject 1> (appears in [Shot 1], every frame): attribute_transfer - identity and "
                               "appearance from <Picture 1>.\n<Subject 2> (performance): partially_preserved - pose, "
                               "expression and timing kept; identity replaced.\n" + keep),
        "detailed_description": ("The target video matches the live-action plate in lens, lighting and grade.\n"
                                 "[Shot 1] Continuous take from <Video 1>; <Subject 1> performs exactly as <Subject 2> "
                                 "did, lit by the plate's light."),
        "overall_soundscape": sound, "non_diegetic_music": "none.",
    }
