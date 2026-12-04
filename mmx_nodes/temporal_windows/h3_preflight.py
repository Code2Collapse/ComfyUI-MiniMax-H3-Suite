# Original implementation (Code2Collapse, 2026-12-03), GPL-3.0: H3 zero-offset plan slice S1
# (docs/research/h3tw_zero_offset_plan_2026-12-03.md, sections 2-3: O1, O2, O3, O5, O6, O7, N1, N2, N3, N7).
"""Pre-flight geometry and noise report for the MiniMax H3 V2V / Long Generation windows sampler.

Read-only. Turns every offset / noise hypothesis of the plan into a printed number at the start of a run, so the
owner's first GPU queue answers them: per window the A/V skew of its start and the reference span it gets; per
reference / plate piece the RoPE displacement against the target (mmx_utils.h3_geometry.stream_offset_px); which
pieces take a latent bilinear resample; how start_frames are registered; whether a turbo LoRA on a pruned base drops
its adaLN delta (row-count check against core's own unique-timestep rows); whether core's H3 ``_forward`` is
replaced by another pack; cfg / shift / sigma ladder against what a distilled LoRA was tuned on.

Every line that needs action starts with "!!". Nothing here changes sampling.
"""

from __future__ import annotations

import os

from . import h3_plate

WARN = "!! "
TURBO_KEY = "h3turbo"
TURBO_SHIFT = 12.0
OK_PX = h3_plate.MAX_OFFSET_PX


def av_skew_ms(frame0):
    """Audio-vs-video offset (ms) of a window starting at pixel frame frame0: its audio starts on tick
    round(frame0 * 5/3) while the exact tick is frame0 * 5/3 (40 ticks/s, 24 fps). Negative = sound early."""
    exact = frame0 * 5.0 / 3.0
    return (round(exact) - exact) * 25.0


def _hw():
    from . import h3_windows
    return h3_windows


def window_lines(windows, latent_t, ref_ts, tail="keep"):
    """Per window: frames, A/V skew of its start, and each reference video's span (O6/O7). (lines, data)."""
    hw = _hw()
    lines, data = [], []
    for wi, (t0, tn) in enumerate(windows):
        f0, f1 = hw.frames_for_tokens(t0), hw.frames_for_tokens(t0 + tn)
        skew = 0.0 if t0 == 0 else av_skew_ms(f0)
        row = {"window": wi + 1, "tokens": (t0, tn), "frames": (f0, f1 - 1), "av_skew_ms": round(skew, 2), "refs": []}
        txt = "window {}: frames {}-{} ({} frames), audio start {:+.2f} ms".format(wi + 1, f0, f1 - 1, f1 - f0, skew)
        for name, ref_t in ref_ts:
            s, e = hw.ref_window_span(ref_t, t0, t0 + tn, tail)
            shifted = s != t0
            short = (e - s) < tn
            row["refs"].append({"ref": name, "span": (s, e), "shifted_tokens": t0 - s, "short_tokens": tn - (e - s)})
            if shifted or short:
                txt += "; {} span {}-{}{}{}".format(
                    name, s, e, " shifted {} frames early".format(f0 - hw.frames_for_tokens(s)) if shifted else "",
                    " ({} tokens short)".format(tn - (e - s)) if short else "")
        if abs(skew) > 1e-6:
            txt = WARN + txt + " (av_exact_windows snaps starts to 51 frames)"
        lines.append(txt)
        data.append(row)
    return lines, data


def ref_tail_lines(latent_t, ref_ts, tail):
    hw = _hw()
    lines = []
    for name, ref_t in ref_ts:
        if ref_t < latent_t:
            missing = hw.frames_for_tokens(latent_t) - hw.frames_for_tokens(ref_t)
            lines.append(WARN + "{} covers {} frames, the generation {} ({} frames missing; core trims references DOWN "
                         "to 17k+5 frames). ref_tail={}: {}. Fix: pad the plate with H3 Frame Handles (then "
                         "undo_handles), or ref_tail=pad_last.".format(
                             name, hw.frames_for_tokens(ref_t), hw.frames_for_tokens(latent_t), missing, tail,
                             "the last window(s) get a shorter / earlier reference" if tail == "keep"
                             else "the reference's last token is held to the end"))
    return lines


def ref_offset_lines(refs, canvas_px, tiled, plate_connected):
    """O1 for reference videos on their own canvas, and O5 (latent bilinear crop per tile)."""
    lines, data = [], []
    vi = 0
    for blk in refs or ():
        if blk.get("kind") not in ("video", "video_audio"):
            continue
        vi += 1
        rw, rh = int(blk["latent_w"]) * 16, int(blk["latent_h"]) * 16
        off = h3_plate.offset_px(canvas_px[0], canvas_px[1], rw, rh)
        data.append({"ref": "video {}".format(vi), "ref_px": (rw, rh), "max_abs_px": off})
        txt = "reference video {}: canvas {}x{} vs target {}x{}: RoPE offset {:.2f} px".format(
            vi, rw, rh, canvas_px[0], canvas_px[1], off)
        if off > OK_PX:
            txt = WARN + txt + " (Reference to Video HiRes ref_video_size=exact puts it on the target canvas: 0 px)"
        lines.append(txt)
        if tiled and (rw, rh) != tuple(canvas_px) and not (plate_connected and vi == 1):
            lines.append(WARN + "reference video {}: tiles take a BILINEAR resample of its latent (another grid than the "
                         "canvas); connect plate (video 1) or use ref_video_size=exact".format(vi))
    return lines, data


def keyframe_lines(keyframes, lat_h, lat_w, tiled):
    lines = []
    for kf in keyframes or ():
        lat = kf.get("latent")
        if lat is not None and tuple(lat.shape[-2:]) != (lat_h, lat_w):
            lines.append((WARN if tiled else "") + "guide at frame {}: latent {}x{} on a {}x{} canvas{}".format(
                kf.get("resolved_frame_index"), lat.shape[-1], lat.shape[-2], lat_w, lat_h,
                ": tiles resize it BILINEARLY in latent space; encode guides at the canvas size" if tiled else ""))
    return lines


def plate_lines(infos, lat_h, lat_w):
    """O1/O2 for the tile plate pieces that plate_latent built (text_cache[PLATE_INFO])."""
    lines, data = [], []
    seen = set()
    for info in (infos or {}).values():
        if not info:
            continue
        key = (info["tile_px"], info["piece_px"], info["note"])
        if key in seen:
            continue
        seen.add(key)
        off = h3_plate.offset_px(info["tile_px"][0], info["tile_px"][1], info["piece_px"][0], info["piece_px"][1])
        data.append({"tile_px": info["tile_px"], "piece_px": info["piece_px"], "note": info["note"], "max_abs_px": off})
        txt = "plate piece: tile {}x{} -> piece {}x{} ({}), RoPE offset {:.2f} px".format(
            info["tile_px"][0], info["tile_px"][1], info["piece_px"][0], info["piece_px"][1], info["note"], off)
        lines.append((WARN + txt) if off > OK_PX else txt)
    first = next((i for i in (infos or {}).values() if i), None)
    if first is not None:
        pw, ph = first["plate_px"]
        cw, ch = lat_w * 16, lat_h * 16
        diff = abs((pw / ph) / (cw / ch) - 1.0) * 100.0
        txt = "plate {}x{} on canvas {}x{}: aspect differs {:.2f} %, plate_fit={}".format(pw, ph, cw, ch, diff, first["fit"])
        if diff > 0.05 and first["fit"] == "stretch":
            ay, by, ax, bx = h3_plate.plate_axes(ph, pw, lat_h, lat_w, "crop")
            edge = max(abs(ax), abs(ay)) * max(cw / pw, ch / ph)
            txt = WARN + txt + (" - if the canvas was made by centre crop (core's VAE crops to 16 px; a 1080 plate on "
                                "1072/1088), the box is up to {:.1f} canvas px off at the edges: use plate_fit=crop "
                                "(or pad)".format(edge))
        lines.append(txt)
        data.append({"plate_px": (pw, ph), "canvas_px": (cw, ch), "aspect_diff_pct": round(diff, 3), "fit": first["fit"]})
    return lines, data


def start_lines(start, start_fit, lat_h, lat_w):
    """O3: how start_frames of another size are registered against the canvas (and the plate)."""
    if start is None:
        return [], None
    images = start[0]
    h, w = int(images.shape[1]), int(images.shape[2])
    cw, ch = lat_w * 16, lat_h * 16
    if (w, h) == (cw, ch):
        return ["start_frames: at the canvas size, frozen as they are"], 0.0
    shift = 0.0
    if start_fit != "stretch":
        old_a, new_a = w / h, cw / ch
        if old_a > new_a:
            x = round((w - w * (new_a / old_a)) / 2)
            shift = x * cw / (w - 2 * x)
        elif old_a < new_a:
            y = round((h - h * (old_a / new_a)) / 2)
            shift = y * ch / (h - 2 * y)
    txt = "start_frames {}x{} -> canvas {}x{} (start_fit={}): up to {:.2f} canvas px off the plate / reference " \
          "geometry at the edges".format(w, h, cw, ch, start_fit, shift)
    return [(WARN + txt + "; start_fit=stretch registers them like the plate") if shift > 0.25 else txt], shift


def core_rows(sigma, refs, keyframes, video_mask, latent_t, lat_h, lat_w, audio_t, shift_v, shift_a):
    """Core's unique adaLN timestep rows for one forward (comfy/ldm/minimax/model.py MiniMaxH3Model._forward, read
    2026-12-03 at e8665ca8): text/video/audio, the segments' cond rows, and every denoise-mask level."""
    import torch
    import comfy.ldm.minimax.model as M
    lay = M.PackedLayout(1, latent_t, lat_h, lat_w, audio_t, keyframes=keyframes or None, refs=refs or None)
    sv = torch.tensor(float(sigma)).clamp(min=1e-6)
    t_v = float(1.0 - sv)
    t_a = float(1.0 - M.time_shift_sigma(sv, shift_v, shift_a))
    seg_t = {"text": t_v, "video": t_v, "audio": t_a, "cond": max(t_v, M.VISUAL_COND_TIMESTEP),
             "ref_img": max(t_v, M.VISUAL_COND_TIMESTEP), "cond_audio": max(t_a, M.AUDIO_COND_TIMESTEP),
             "ref_audio": max(t_a, M.AUDIO_COND_TIMESTEP)}
    rows = set()
    if video_mask is not None:
        m = M.mask_row_values(video_mask.float(), latent_t, lat_h, lat_w)
        if m is not None:
            r = (1.0 - m * sv).clamp(max=max(t_v, M.VISUAL_COND_TIMESTEP))
            if r.unique().numel() == 1:
                seg_t["video"] = float(r[0])
            else:
                rows = set(r.unique().tolist())
    return sorted({t_v, t_a} | {seg_t[k] for _, _, k in lay.segments} | rows)


def turbo_wrapper(model_patcher):
    try:
        import comfy.patcher_extension as pe
        found = model_patcher.wrappers.get(pe.WrappersMP.DIFFUSION_MODEL, {}).get(TURBO_KEY) or []
    except Exception:  # noqa: BLE001
        return None
    return found[0] if found else None


def turbo_lines(model_patcher, cases, sigma_list):
    """N1. cases = [(name, refs, keyframes, video_mask, latent_t, lat_h, lat_w, audio_t)]."""
    wrap = turbo_wrapper(model_patcher)
    if wrap is None:
        return ["turbo LoRA (h3turbo wrapper): not on this model"], {"turbo": False}
    dm = model_patcher.model.diffusion_model
    pruned = bool(getattr(dm, "use_adaln_curves", False))
    data = {"turbo": True, "pruned": pruned}
    if not pruned:
        return ["turbo LoRA on a full base: its adaLN delta is a weight patch, every row gets it"], data
    table = getattr(dm, "adaln_t_table", None)
    g = getattr(wrap, "__globals__", {})
    egrid = g.get("_EGRID")
    n_grid = int(egrid.shape[0]) if egrid is not None else 1025
    rows = int(table.shape[0]) if table is not None else None
    data["adaln_t_table_rows"] = rows
    if rows == n_grid:
        return ["turbo LoRA on a pruned base with a {}-row adaln_t_table: every timestep row is looked up, "
                "adaLN delta applied".format(rows)], data
    unique_t = g.get("_unique_t")
    if unique_t is None:
        return [WARN + "turbo LoRA on a pruned base without a matching adaln_t_table ({} rows, grid {}); its row "
                "function was not found, so the adaLN row check could not run".format(rows, n_grid)], data
    import torch
    shift_v = float(getattr(dm, "sigma_shift_video", TURBO_SHIFT))
    shift_a = float(getattr(dm, "sigma_shift_audio", 3.0))
    lines, mism = [], []
    for name, refs, kfs, mask, lt, lh, lw, at in cases:
        for s in sigma_list:
            core = core_rows(s, refs, kfs, mask, lt, lh, lw, at, shift_v, shift_a)
            payload = {"refs": refs} if refs else {}
            if kfs:
                payload["keyframes"] = kfs
            turbo = unique_t(torch.tensor([float(s) * 1000.0]), shift_v, shift_a, payload)
            ok = len(core) == len(turbo)
            data.setdefault("cases", []).append({"case": name, "sigma": float(s), "core_M": len(core),
                                                  "turbo_M": len(turbo), "match": ok})
            if not ok:
                mism.append("{} at sigma {:.3f}: core {} rows, turbo {}".format(name, float(s), len(core), len(turbo)))
    if mism:
        lines.append(WARN + "turbo LoRA on a pruned base without a matching adaln_t_table: the LoRA's adaLN delta is "
                     "SKIPPED on these steps (row count differs): " + "; ".join(mism) +
                     ". Expect under-converged, grainy output (plan N1).")
    else:
        lines.append("turbo LoRA on a pruned base: row counts match core on every checked step")
    data["mismatch"] = bool(mism)
    return lines, data


def forward_lines(model_patcher):
    """N3: is core's MiniMaxH3Model._forward the one that runs? (the old H3 Cache pack replaced it and ignored
    per-row mask timesteps: noise on every masked / prefix window)."""
    try:
        import comfy.ldm.minimax.model as M
    except Exception as exc:  # noqa: BLE001
        return [WARN + "core MiniMax H3 model code not importable: {}".format(exc)], None
    dm = model_patcher.model.diffusion_model
    if not isinstance(dm, M.MiniMaxH3Model):
        return [], None
    fn = type(dm)._forward
    code = getattr(fn, "__code__", None)
    core_file = os.path.normcase(os.path.abspath(M.__file__))
    same = code is not None and os.path.normcase(os.path.abspath(code.co_filename)) == core_file
    own = "_forward" not in vars(dm)
    if same and own:
        return ["H3 _forward: core's own"], True
    where = code.co_filename if code is not None else repr(fn)
    return [WARN + "H3 _forward is replaced by another pack ({}): per-row mask timesteps may be ignored, which "
            "adds noise to every masked and prefix window. Remove that pack or update it.".format(where)], False


def sampling_lines(guider, model_patcher, sigmas, turbo):
    """N2 / N7: cfg, shift, steps and the sigma ladder against a distilled LoRA's trained ladders (4/6/8 steps)."""
    lines, data = [], {}
    sig = [float(v) for v in sigmas.flatten().tolist()] if sigmas is not None else []
    cfg = getattr(guider, "cfg", None)
    try:
        ms = model_patcher.get_model_object("model_sampling")
    except Exception:  # noqa: BLE001
        ms = None
    shift = getattr(ms, "shift", None)
    steps = max(0, len(sig) - 1)
    start = sig[0] if sig else None
    data.update({"guider": type(guider).__name__, "cfg": cfg, "shift": shift, "steps": steps, "start_sigma": start})
    off = None
    if ms is not None and sig:
        try:
            import comfy.samplers
            ladder = set()
            for n in (4, 6, 8):
                ladder.update(round(float(v), 3) for v in comfy.samplers.simple_scheduler(ms, n).tolist())
            off = sum(1 for v in sig[:-1] if not any(abs(v - l) <= 2e-3 for l in ladder))
        except Exception:  # noqa: BLE001
            off = None
    data["off_ladder_sigmas"] = off
    txt = "sampling: {} cfg {}, shift {}, {} steps from sigma {}".format(
        type(guider).__name__, cfg, shift, steps, "{:.3f}".format(start) if start is not None else "?")
    lines.append(txt)
    if turbo:
        if cfg is not None and float(cfg) > 1.0 + 1e-6:
            lines.append(WARN + "turbo LoRA with cfg {} (> 1): a distilled model burns / grains; use cfg 1".format(cfg))
        if shift is not None and abs(float(shift) - TURBO_SHIFT) > 1e-3:
            lines.append(WARN + "turbo LoRA with sigma shift {} (tuned at {})".format(shift, TURBO_SHIFT))
        if off:
            lines.append(WARN + "turbo LoRA: {} of {} sigmas are not on a trained 4/6/8-step ladder{} (partial denoise "
                         "samples sigmas the LoRA never saw: grain)".format(
                             off, steps, ", start {:.3f}".format(start) if start is not None and start < 0.999 else ""))
    return lines, data


def _first_cond(conds):
    for kind in ("positive", "negative"):
        for c in (conds or {}).get(kind) or []:
            return c
    return {}


def build_report(wrapper, guider, windows, ys, xs, latent_shapes, sigmas, denoise_mask, text_cache, conds=None):
    """The whole report as text; the numbers in wrapper.last_report_data."""
    import torch
    hw = _hw()
    vshape, ashape = latent_shapes[0], latent_shapes[1]
    latent_t, lat_h, lat_w, audio_t = vshape[2], vshape[3], vshape[4], ashape[-1]
    canvas = (lat_w * 16, lat_h * 16)
    conds = conds if conds is not None else getattr(guider, "conds", {})
    c0 = _first_cond(conds)
    refs = list(c0.get("minimax_refs") or [])
    kfs = list(c0.get("minimax_keyframes") or [])
    tiled = len(ys) * len(xs) > 1
    vrefs = [b for b in refs if b.get("kind") in ("video", "video_audio")]
    ref_ts = [("reference video {}".format(i + 1), int(b["latent_t"])) for i, b in enumerate(vrefs)]
    data = {"canvas_px": canvas, "windows": len(windows), "tiles": (len(xs), len(ys))}
    lines = ["{} window(s) x {} tile(s) ({} x {}), {} frames, canvas {}x{}{}".format(
        len(windows), len(ys) * len(xs), len(xs), len(ys), hw.frames_for_tokens(latent_t), canvas[0], canvas[1],
        ", tiles sync (guider's own predict_noise per tile)" if tiled and getattr(wrapper, "tile_sync", False) else "")]
    wl, wd = window_lines(windows, latent_t, ref_ts, getattr(wrapper, "ref_tail", "keep"))
    lines += wl
    data["window_rows"] = wd
    lines += ref_tail_lines(latent_t, ref_ts, getattr(wrapper, "ref_tail", "keep"))
    rl, rd = ref_offset_lines(refs, canvas, tiled, getattr(wrapper, "plate", None) is not None)
    lines += rl
    data["refs"] = rd
    lines += keyframe_lines(kfs, lat_h, lat_w, tiled)
    infos = (text_cache or {}).get(hw.PLATE_INFO) if text_cache else None
    pl, pd = plate_lines(infos, lat_h, lat_w)
    lines += pl
    data["plate"] = pd
    sl, sd = start_lines(getattr(wrapper, "start", None), getattr(wrapper, "start_fit", "center"), lat_h, lat_w)
    lines += sl
    data["start_shift_px"] = sd
    mp = getattr(guider, "model_patcher", None)
    turbo = False
    if mp is not None:
        sig = [float(v) for v in sigmas.flatten().tolist()][:-1] if sigmas is not None else []
        pick = sorted({sig[0], sig[len(sig) // 2]}) if sig else []
        w0 = windows[0][1]
        mask1 = None
        if denoise_mask is not None:
            try:
                import comfy.utils
                mv = comfy.utils.unpack_latents(denoise_mask, latent_shapes)[0]
                mask1 = mv.expand(vshape)[0, 0, :w0].float().cpu()
            except Exception:  # noqa: BLE001
                mask1 = None
        start = getattr(wrapper, "start", None)
        if start is not None:
            n_start = 1 if start[0].shape[0] < 5 else hw.tokens_for_frames(start[0].shape[0])
            mask1 = (torch.ones(w0, lat_h, lat_w) if mask1 is None else mask1.clone())
            mask1[:n_start] = 0
        cases = [("window 1", refs, kfs, mask1, w0, lat_h, lat_w, audio_t)]
        if len(windows) > 1 and getattr(wrapper, "carry_mode", "") == "prefix":
            t0, tn = windows[1]
            carry = max(0, windows[0][0] + windows[0][1] - t0)
            m2 = torch.ones(tn, lat_h, lat_w)
            m2[:carry] = 0
            cases.append(("window 2 (prefix)", hw.window_refs(refs, t0, t0 + tn), [], m2, tn, lat_h, lat_w, audio_t))
        try:
            tl, td = turbo_lines(mp, cases, pick)
        except Exception as exc:  # noqa: BLE001
            tl, td = ["turbo check could not run: {}: {}".format(type(exc).__name__, exc)], {"turbo": None}
        lines += tl
        data["turbo"] = td
        turbo = bool(td.get("turbo"))
        fl, fd = forward_lines(mp)
        lines += fl
        data["core_forward"] = fd
    sml, smd = sampling_lines(guider, mp, sigmas, turbo) if mp is not None else ([], {})
    lines += sml
    data["sampling"] = smd
    n_warn = sum(1 for l in lines if l.startswith(WARN))
    data["warnings"] = n_warn
    wrapper.last_report_data = data
    return "{} warning(s)\n".format(n_warn) + "\n".join(lines)


__all__ = ["av_skew_ms", "build_report", "core_rows", "forward_lines", "keyframe_lines", "plate_lines",
           "ref_offset_lines", "ref_tail_lines", "sampling_lines", "start_lines", "turbo_lines", "window_lines"]
