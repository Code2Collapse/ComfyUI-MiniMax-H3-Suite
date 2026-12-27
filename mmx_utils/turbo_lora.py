# Apache License 2.0 — MiniMax-H3 Turbo LoRA reference
# PORTED FROM: comfyui-minimax-h3-turbo :: __init__.py @ 4274783a23afcfdbea3b4876cb79effd6c510785

"""H3 Turbo LoRA application — bypass/merge paths and pruned-base adaln injection."""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from mmx_utils.sigma_schedule import TRAINED_SHIFT_AUDIO, TRAINED_SHIFT_VIDEO, time_shift_sigma

log = logging.getLogger(__name__)

SHIFT_V = TRAINED_SHIFT_VIDEO
SHIFT_A = TRAINED_SHIFT_AUDIO

TURBO_STEP_CONTRACT_KEY = "minimax_h3_turbo_step_contract"
TURBO_STEP_CONTRACT = (4, 8, 16)  # (target_steps, warn_above, refuse_above)

_EGRID = None
_EGRID_SEARCH = (
    # shipped in this pack since C2C L9.39 (it was found only on the dev box): silu(time_embedder(t)) on a 1025-step
    # grid, from Larryvrh/ComfyUI-MiniMax-H3-Turbo v1.2.3 (Apache-2.0, THIRD_PARTY_LICENSES/)
    Path(__file__).resolve().parent / "h3_silu_temb_grid.safetensors",
    Path(__file__).resolve().parents[2]
    / "third_party"
    / "comfyui-minimax-h3-turbo"
    / "h3_silu_temb_grid.safetensors",
)


class TurboGridUnavailableError(RuntimeError):
    """Bundled silu(t_emb) grid missing — pruned-base adaln injection cannot run."""


class TurboPrunedBaseUnavailableError(RuntimeError):
    """Pruned H3 base or grid weights required but not present on this machine."""


def resolve_egrid_path() -> Path | None:
    for p in _EGRID_SEARCH:
        if p.is_file():
            return p
    return None


def _egrid():
    global _EGRID
    if _EGRID is not None:
        return _EGRID
    path = resolve_egrid_path()
    if path is None:
        raise TurboGridUnavailableError(
            "h3_silu_temb_grid.safetensors is not on this machine. "
            "Copy it from the comfyui-minimax-h3-turbo release into mmx_utils/ "
            "or third_party/comfyui-minimax-h3-turbo/. "
            "Pruned-base Turbo LoRA adaln injection cannot run without it."
        )
    try:
        import comfy.utils
    except Exception as exc:
        raise TurboPrunedBaseUnavailableError(
            "MiniMaxH3_TurboLoRA needs ComfyUI (comfy.utils) to load the adaln grid."
        ) from exc
    _EGRID = comfy.utils.load_torch_file(str(path))["silu_t_emb_grid"]
    return _EGRID


def _unique_t(timestep, shift_v, shift_a, payload):
    sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
    t_v = float(1.0 - sigma_v)
    t_a = float(1.0 - time_shift_sigma(sigma_v, shift_v, shift_a))
    s = {t_v, t_a}
    refs = payload.get("refs") or ()
    if payload.get("keyframes") or any(r.get("kind") == "image" for r in refs):
        s.add(max(t_v, float(payload.get("visual_cond_noise_aug", 0.999))))
    if any(r.get("kind") == "audio" and r.get("ref_audio_t", 0) > 0 for r in refs):
        s.add(max(t_a, float(payload.get("audio_cond_noise_aug", 1.0))))
    return sorted(s)


# --- C2C S7 (N1): the core time-row set --------------------------------------------------------------------------
# PORTED FROM: ComfyUI comfy/ldm/minimax/model.py MiniMaxH3Model._forward (GPL-3.0, core e8665ca8), the unique_t
# block. _unique_t above leaves out the 0.999 ref_img row of VIDEO refs, the ref_audio row of video_audio refs and
# every denoise-mask level, so on a pruned base whose adaln_t_table is not the 1025-row grid the row counts differ
# and _make_adaln_forward drops the LoRA's adaLN delta without a word (measured: core 5 vs turbo 2 rows at sigma 0.5
# for ref2va + prefix mask; docs/evidence/h3tw_2026-12-03/h3tw_checks.json M1).

_VISUAL_COND_T = 0.999
_AUDIO_COND_T = 1.0


def _mask_row_values(mask, latent_t, lat_h, lat_w):
    """Core mask_row_values: [T,H,W] denoise mask -> per-2x2-patch-row value, None when every row generates."""
    m = F.pad(mask, (0, lat_w - mask.shape[-1], 0, lat_h - mask.shape[-2]), mode="replicate")
    m = m.reshape(latent_t, lat_h // 2, 2, lat_w // 2, 2).amax(dim=(2, 4))
    values = m.reshape(-1)
    if bool((values >= 1.0 - 1e-3).all()):
        return None
    return values


def _segment_kinds(payload, layout_signature=None):
    """Segment kinds of the packed sequence: the prebuilt layout's when it matches, else derived like PackedLayout."""
    layout = payload.get("layout")
    if layout is not None and getattr(layout, "segments", None) is not None and (
            layout_signature is None or getattr(layout, "signature", layout_signature) == layout_signature):
        return {k for _a, _b, k in layout.segments}
    kinds = {"text", "audio", "video"}
    for kf in payload.get("keyframes") or ():
        if kf.get("latent") is not None:
            kinds.add("cond")
        if kf.get("audio_latent") is not None:
            kinds.add("cond_audio")
    for blk in payload.get("refs") or ():
        kind = blk.get("kind")
        if kind == "image":
            kinds.add("ref_img")
        elif kind == "audio":
            if blk.get("ref_audio_t", 0) > 0:
                kinds.add("ref_audio")
        elif kind in ("video", "video_audio"):
            kinds.add("ref_img")
            if blk.get("ref_audio_t", 0) > 0:
                kinds.add("ref_audio")
    return kinds


def core_unique_t(timestep, payload, *, shift_v, shift_a, denoise_mask=None, audio_denoise_mask=None,
                  video_shape=None, text_len=None, audio_t=None):
    """The sorted unique timestep rows core builds t_emb from (refs, video_audio refs, mask levels included)."""
    sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
    t_v = float(1.0 - sigma_v)
    t_a = float(1.0 - time_shift_sigma(sigma_v, shift_v, shift_a))
    vis_aug = float(payload.get("visual_cond_noise_aug", _VISUAL_COND_T))
    aud_aug = float(payload.get("audio_cond_noise_aug", _AUDIO_COND_T))
    seg_t = {"text": t_v, "video": t_v, "audio": t_a,
             "cond": max(t_v, vis_aug), "ref_img": max(t_v, vis_aug),
             "cond_audio": max(t_a, aud_aug), "ref_audio": max(t_a, aud_aug)}
    t_pin_v = max(t_v, _VISUAL_COND_T)
    t_pin_a = max(t_a, _AUDIO_COND_T)
    lt = lh = lw = None
    if video_shape is not None:
        lt, h, w = int(video_shape[2]), int(video_shape[3]), int(video_shape[4])
        lh, lw = h + (-h % 2), w + (-w % 2)              # pad_to_patch_size (1, 2, 2)
    extra = set()
    if denoise_mask is not None and lt is not None:
        m = _mask_row_values(denoise_mask[0, 0].to(torch.float32), lt, lh, lw)
        if m is not None:
            rows_t = (1.0 - m * sigma_v.to(m.device)).clamp(max=t_pin_v)
            if rows_t.unique().numel() == 1:
                seg_t["video"] = float(rows_t[0])
            else:
                extra |= set(rows_t.unique().tolist())
    if audio_denoise_mask is not None:
        m = audio_denoise_mask[0, 0].to(torch.float32).reshape(-1)
        if not bool((m >= 1.0 - 1e-3).all()):
            rows_t = (1.0 - m * (1.0 - t_a)).clamp(max=t_pin_a)
            if rows_t.unique().numel() == 1:
                seg_t["audio"] = float(rows_t[0])
            else:
                extra |= set(rows_t.unique().tolist())
    sig = (text_len, lt, lh, lw, audio_t) if None not in (text_len, lt, audio_t) else None
    kinds = _segment_kinds(payload, sig)
    return sorted({t_v, t_a} | {seg_t[k] for k in kinds if k in seg_t} | extra)


def t_from_curve(t_emb, table):
    """Invert core's lerp on the adaln_t_table curve: each t_emb row -> its t in [0, 1] (any table size).
    Nearest grid row, then the exact fraction on the better of its two neighbouring segments."""
    te = t_emb.detach().float()
    tb = table.to(te.device, torch.float32)
    g = tb.shape[0]
    i = torch.cdist(te, tb).argmin(dim=1)
    best_t = best_r = None
    for j0 in ((i - 1).clamp(0, g - 2), i.clamp(0, g - 2)):
        a, b = tb[j0], tb[j0 + 1]
        v = b - a
        f = ((te - a) * v).sum(-1) / (v * v).sum(-1).clamp_min(1e-20)
        f = f.clamp(0.0, 1.0)
        r = (te - (a + f.unsqueeze(1) * v)).norm(dim=-1)
        t = (j0.float() + f) / float(g - 1)
        if best_t is None:
            best_t, best_r = t, r
        else:
            better = r < best_r
            best_t = torch.where(better, t, best_t)
            best_r = torch.where(better, r, best_r)
    return best_t.tolist()


def _interp_egrid(unique_t, egrid, device, dtype):
    egrid = egrid.to(device)
    n = egrid.shape[0]
    rows = []
    for t in unique_t:
        pos = min(max(t, 0.0), 1.0) * (n - 1)
        i0 = min(int(math.floor(pos)), n - 2)
        rows.append(torch.lerp(egrid[i0].float(), egrid[i0 + 1].float(), pos - i0))
    return torch.stack(rows).to(dtype)


def _warn_once(shared, key, msg):
    stats = shared.setdefault("stats", {})
    stats[key] = stats.get(key, 0) + 1
    if stats[key] == 1:
        log.warning("%s", msg)


def _row_mismatch(shared, st, t_emb, x):
    """The time-row set handed in does not match the model's rows. Fix off: warn (the delta is skipped, as upstream).
    Fix on: recover the rows from the model's own curve table (any size); None when that is impossible."""
    if not shared.get("fix"):
        _warn_once(shared, "skipped", (
            f"[H3 Turbo LoRA] time-row MISMATCH: the model built {x.shape[0]} timestep rows, the turbo row set has "
            f"{st.shape[0]} - the LoRA's adaLN (time-modulation) update is SKIPPED on these steps (refs / masks / "
            "prefix windows on a pruned base). Switch on fix_time_rows on H3 Turbo LoRA to apply it."))
        return st
    table, egrid = shared.get("curve_table"), shared.get("egrid")
    if table is not None and egrid is not None:
        try:
            key = (t_emb.data_ptr(), tuple(t_emb.shape))
            cached = shared.get("recovered_cache")
            if cached is not None and cached[0] == key:      # one inversion per forward, not one per block
                return cached[1]
            ts = t_from_curve(t_emb, table)
            stats = shared.setdefault("stats", {})
            stats["recovered"] = stats.get("recovered", 0) + 1
            if stats["recovered"] == 1:
                log.info("[H3 Turbo LoRA] fix_time_rows: rows recovered from the %d-row adaln_t_table", table.shape[0])
            st = _interp_egrid(ts, egrid, t_emb.device, t_emb.dtype)
            shared["recovered_cache"] = (key, st)
            return st
        except Exception as exc:  # noqa: BLE001 - reported below, the delta is then skipped
            log.warning("[H3 Turbo LoRA] could not recover time rows from adaln_t_table: %s", exc)
    _warn_once(shared, "skipped_fix_on", (
        f"[H3 Turbo LoRA] fix_time_rows is ON but the rows still differ (model {x.shape[0]}, set {st.shape[0]}) and "
        "the model has no adaln_t_table to recover them from - the adaLN update is SKIPPED on these steps."))
    return st


def _make_adaln_forward(base, a, b, shared, table=None, egrid=None):
    def forward(t_emb):
        x = base.linear(F.silu(t_emb) if base.apply_silu else t_emb)
        st = None
        if table is not None and egrid is not None and not base.apply_silu:
            try:
                tb = table.to(t_emb.device, torch.float32)
                idx = torch.cdist(t_emb.detach().float(), tb).argmin(dim=1)
                st = egrid.to(t_emb.device)[idx]
            except Exception:
                st = None
        if st is None:
            st = shared.get("silu_temb")
            if st is not None and st.shape[0] != x.shape[0]:
                st = _row_mismatch(shared, st, t_emb, x)
        if st is not None and st.shape[0] == x.shape[0]:
            av = a.to(x.device, x.dtype)
            bv = b.to(x.device, x.dtype)
            sv = st.to(x.device, x.dtype)
            x = x + (bv @ (av @ sv.T)).T
        x = x.view(x.shape[0] * base.modalities, base.expand * base.hidden)
        return x.chunk(base.expand, dim=-1)

    return forward


def _FrugalLoRAClass():
    try:
        import comfy.lora
        import comfy.weight_adapter
    except Exception as exc:
        raise RuntimeError("Turbo LoRA needs comfy.lora and comfy.weight_adapter.") from exc

    class FrugalLoRA(comfy.weight_adapter.LoRAAdapter):
        """In-place additive LoRA bypass — see upstream docstring."""

        def bypass_forward(self, org_forward, x, *args, **kwargs):
            base_out = org_forward(x, *args, **kwargs)
            if getattr(self, "is_conv", False):
                return super().bypass_forward(org_forward, x, *args, **kwargs)
            up, down, alpha = self.weights[0], self.weights[1], self.weights[2]
            rank = down.shape[0]
            scale = (alpha / rank if alpha is not None else 1.0) * getattr(self, "multiplier", 1.0)
            down = down.to(device=x.device, dtype=x.dtype)
            up = up.to(device=x.device, dtype=x.dtype)
            return base_out.add_(F.linear(F.linear(x, down), up), alpha=scale)

    return FrugalLoRA


def _apply_bypass_lora(new_model, lora, modules, strength):
    import comfy.lora
    import comfy.weight_adapter

    FrugalLoRA = _FrugalLoRAClass()
    key_map = {m: f"diffusion_model.{m}.weight" for m in modules}
    loaded = comfy.lora.load_lora(lora, key_map, log_missing=False)
    manager = comfy.weight_adapter.BypassInjectionManager()
    sd_keys = set(new_model.model.state_dict().keys())
    n = 0
    for key, adapter in loaded.items():
        if key not in sd_keys:
            continue
        if isinstance(adapter, comfy.weight_adapter.LoRAAdapter):
            adapter = FrugalLoRA(adapter.loaded_keys, adapter.weights)
        elif not isinstance(adapter, comfy.weight_adapter.WeightAdapterBase):
            continue
        manager.add_adapter(key, adapter, strength=strength)
        n += 1
    injections = manager.create_injections(new_model.model)
    if manager.get_hook_count() > 0:
        existing = getattr(new_model, "injections", None) or {}
        key = "bypass_lora"
        if key in existing:
            idx = 2
            while f"bypass_lora_{idx}" in existing:
                idx += 1
            key = f"bypass_lora_{idx}"
        _eject_before(new_model, injections)
        new_model.set_injections(key, injections)
    return n


def _eject_before(new_model, injections) -> None:
    """Make every injection already on the patcher eject `injections` first.

    Core ejects in insertion order. Two hooks on one module then leave the first one behind: the last eject restores
    the forward it found, which is the first hook's. A second eject of the same hook does nothing."""
    from comfy.patcher_extension import PatcherInjection

    def chained(old):
        def eject(model_patcher):
            for new in reversed(injections):
                new.eject(model_patcher)
            old.eject(model_patcher)
        return PatcherInjection(inject=old.inject, eject=eject)

    for key, entries in list((getattr(new_model, "injections", None) or {}).items()):
        new_model.injections[key] = [chained(old) for old in entries]


def _apply_merge_lora(new_model, lora, modules, strength):
    import comfy.lora

    key_map = {m: f"diffusion_model.{m}.weight" for m in modules}
    loaded = comfy.lora.load_lora(lora, key_map, log_missing=False)
    return len(new_model.add_patches(loaded, strength))


def _int8_fused_fc2(dm, modules):
    import comfy.utils

    fused = []
    for m in modules:
        if not m.endswith(".mlp.fc2"):
            continue
        try:
            w = comfy.utils.get_attr(dm, m + ".weight")
        except Exception:
            continue
        if (
            getattr(w, "_layout_cls", None) == "TensorWiseINT8Layout"
            and not getattr(getattr(w, "_params", None), "transposed", False)
        ):
            fused.append(m)
    return fused


def find_adaln_t_table(dm):
    for _n, _t in list(dm.named_buffers()) + list(dm.named_parameters()):
        if _n.endswith("adaln_t_table"):
            return _t
    return None


def time_rows_for_forward(args, kwargs, shift_v, shift_a, fix=False):
    """The t values the turbo injector interpolates silu(t_emb) at for one diffusion-model forward.
    fix=False: upstream _unique_t (today). fix=True: core's row set; when it equals _unique_t's (same length, values
    within 1e-6) the legacy list is returned verbatim, so runs whose counts already match stay bit-identical."""
    ts = args[1] if len(args) > 1 else kwargs.get("timestep")
    payload = kwargs.get("minimax_payload") or {}
    to = args[3] if len(args) > 3 else (kwargs.get("transformer_options") or {})
    sv = float((to or {}).get("minimax_h3_sigma_shift_video", shift_v))
    sa = float((to or {}).get("minimax_h3_sigma_shift_audio", shift_a))
    legacy = _unique_t(ts, sv, sa, payload)
    if not fix:
        return legacy
    x = args[0] if args else kwargs.get("x")
    ctx = args[2] if len(args) > 2 else kwargs.get("context")
    try:
        video_shape = tuple(x[0].shape) if x is not None else None
        audio_t = int(x[1].shape[-1]) if x is not None else None
    except Exception:  # noqa: BLE001 - a non-H3 x: no mask geometry
        video_shape, audio_t = None, None
    text_len = int(ctx.shape[1]) if ctx is not None and getattr(ctx, "ndim", 0) >= 2 else None
    core = core_unique_t(ts, payload, shift_v=sv, shift_a=sa, denoise_mask=kwargs.get("denoise_mask"),
                         audio_denoise_mask=kwargs.get("audio_denoise_mask"), video_shape=video_shape,
                         text_len=text_len, audio_t=audio_t)
    if len(core) == len(legacy) and all(abs(p - q) <= 1e-6 for p, q in zip(core, legacy)):
        return legacy
    return core


def _inject_adaln_egrid(new_model, dm, lora, adaln, strength, fix_time_rows=False):
    import comfy.patcher_extension

    egrid = _egrid()
    curve = find_adaln_t_table(dm)
    shared = {"silu_temb": None, "fix": bool(fix_time_rows), "egrid": egrid, "curve_table": curve, "stats": {}}
    shift_v = float(getattr(dm, "sigma_shift_video", SHIFT_V))
    shift_a = float(getattr(dm, "sigma_shift_audio", SHIFT_A))

    tt = curve
    if tt is not None and tt.shape[0] != egrid.shape[0]:
        tt = None

    def wrap(executor, *args, **kwargs):
        ctx = args[2] if len(args) > 2 else kwargs.get("context")
        us = time_rows_for_forward(args, kwargs, shift_v, shift_a, fix=shared["fix"])
        shared["recovered_cache"] = None
        shared["silu_temb"] = _interp_egrid(us, egrid, ctx.device, ctx.dtype)
        return executor(*args, **kwargs)

    new_model.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "h3turbo", wrap
    )
    for name in adaln:
        a = lora[name + ".lora_A.weight"]
        # C2C 2026-12-04 (RE bug #8): the same alpha / rank scale the bypass / merge paths apply (1.0 without .alpha)
        alpha = lora.get(name + ".alpha")
        scale = float(alpha) / a.shape[0] if alpha is not None else 1.0
        b = lora[name + ".lora_B.weight"] * (strength * scale)
        key = "diffusion_model." + name.rsplit(".linear", 1)[0]
        new_model.add_object_patch(
            key + ".forward",
            _make_adaln_forward(new_model.get_model_object(key), a, b, shared, tt, egrid),
        )


def _add_dbg_wrapper(new_model, dm, tag, mode):
    import comfy.patcher_extension

    st = {"n": 0}

    def wrap(executor, *args, **kwargs):
        if st["n"] < 6:
            st["n"] += 1
        return executor(*args, **kwargs)

    new_model.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "h3turbo_dbg", wrap
    )


def stash_turbo_step_contract(model) -> Any:
    """Attach turbo step contract to transformer_options; return cloned model."""
    new_model = model.clone()
    to = new_model.model_options.get("transformer_options", {}).copy()
    to[TURBO_STEP_CONTRACT_KEY] = TURBO_STEP_CONTRACT
    new_model.model_options["transformer_options"] = to
    return new_model


def read_turbo_step_contract(model) -> tuple[int, int, int] | None:
    if model is None:
        return None
    opts = getattr(model, "model_options", {}) or {}
    to = opts.get("transformer_options", {}) or {}
    contract = to.get(TURBO_STEP_CONTRACT_KEY)
    if contract is None:
        return None
    return tuple(int(x) for x in contract)


def apply_turbo_lora(
    model,
    lora_path: str,
    strength: float,
    *,
    low_vram: bool = False,
    fix_time_rows: bool = False,
    block_strengths: str = "",
) -> Any:
    """Apply turbo LoRA to a ComfyUI MODEL patcher. Raises on pruned path without grid."""
    try:
        import comfy.utils
    except Exception as exc:
        raise RuntimeError("MiniMaxH3_TurboLoRA needs ComfyUI.") from exc

    if not lora_path or not os.path.isfile(lora_path):
        raise FileNotFoundError(f"Turbo LoRA weights not found: {lora_path!r}")

    lora = comfy.utils.load_torch_file(lora_path, safe_load=True)
    # C2C 2026-12-04 (RE bug #8): keys saved with a "diffusion_model." prefix used to match nothing (the key map adds
    # that prefix again) while the node still said "applied". Strip it; a LoRA that matches nothing now raises.
    pref = "diffusion_model."
    if any(k.startswith(pref) for k in lora):
        lora = {(k[len(pref):] if k.startswith(pref) else k): v for k, v in lora.items()}
    dm = model.model.diffusion_model
    # kohya-style names: core's loader reads both, the pruned-base adaLN path below only lora_A / lora_B (L9.447)
    for old, new in ((".lora_down.weight", ".lora_A.weight"), (".lora_up.weight", ".lora_B.weight")):
        if any(k.endswith(old) for k in lora):
            lora = {(k[:-len(old)] + new if k.endswith(old) else k): v for k, v in lora.items()}
    if (block_strengths or "").strip():  # L8.65: "" keeps the LoRA dict untouched (identical output)
        from mmx_utils.lora_block_weights import num_blocks_of, parse_block_strengths, scale_lora_by_block

        lora = scale_lora_by_block(lora, parse_block_strengths(block_strengths, num_blocks_of(dm)))
    pruned = bool(getattr(dm, "use_adaln_curves", False))
    modules = sorted({k.rsplit(".lora_", 1)[0] for k in lora if ".lora_" in k})

    if pruned and resolve_egrid_path() is None:
        raise TurboPrunedBaseUnavailableError(
            "This checkpoint uses the pruned H3 base (adaln curves), but "
            "h3_silu_temb_grid.safetensors is not on this machine. "
            "Copy the grid file from comfyui-minimax-h3-turbo into mmx_utils/ "
            "and ensure the pruned H3 base weights are loaded. "
            "Cannot apply Turbo LoRA without both."
        )

    new_model = stash_turbo_step_contract(model)
    mode = "merge" if low_vram else "bypass"

    if pruned:
        backbone = [m for m in modules if "adaln_proj" not in m]
        adaln = [m for m in modules if "adaln_proj" in m]
    else:
        backbone, adaln = modules, []

    n_fc2 = 0
    if low_vram:
        n = _apply_merge_lora(new_model, lora, backbone, strength)
    else:
        fc2_fused = set(_int8_fused_fc2(dm, backbone))
        bypass_mods = [m for m in backbone if m not in fc2_fused]
        n = _apply_bypass_lora(new_model, lora, bypass_mods, strength)
        if fc2_fused:
            n_fc2 = _apply_merge_lora(new_model, lora, sorted(fc2_fused), strength)
            n += n_fc2

    if n == 0 and not (pruned and adaln):
        raise ValueError(
            f"H3 Turbo LoRA: {os.path.basename(lora_path)} matched no module of this model ({len(modules)} LoRA "
            f"modules, e.g. {modules[0] if modules else 'none'}). Connect a MiniMax H3 model, or pick the H3 Turbo "
            "LoRA file."
        )

    if pruned and adaln:
        _inject_adaln_egrid(new_model, dm, lora, adaln, strength, fix_time_rows=fix_time_rows)

    _add_dbg_wrapper(new_model, dm, "pruned" if pruned else "full", mode)
    return new_model


def time_row_status(dm, fix_time_rows: bool) -> str:
    """Report line: which time-row path the pruned-base adaLN injection takes and whether it can skip the update."""
    if not bool(getattr(dm, "use_adaln_curves", False)):
        return ("time rows: full base - the adaLN update is a normal weight patch; fix_time_rows has no effect.")
    table = find_adaln_t_table(dm)
    path = resolve_egrid_path()
    n_grid = None
    if path is not None:
        try:
            n_grid = int(_egrid().shape[0])
        except Exception:  # noqa: BLE001 - grid unreadable: reported as unknown
            n_grid = None
    if table is not None and n_grid is not None and int(table.shape[0]) == n_grid:
        return (f"time rows: pruned base, adaln_t_table has {int(table.shape[0])} rows = the turbo grid - every row "
                "is matched from the table; no update is skipped.")
    tdesc = "no adaln_t_table" if table is None else f"adaln_t_table has {int(table.shape[0])} rows (grid {n_grid})"
    if fix_time_rows:
        return (f"time rows: pruned base, {tdesc} -> fix_time_rows ON: the core row set (refs, video+audio refs, "
                "mask / prefix levels) is used, recovered from the curve table if it still differs.")
    return (f"time rows: WARNING pruned base, {tdesc} -> legacy row set: on runs with references, masks or prefix "
            "windows the row count differs from the model's and the LoRA's adaLN update is SKIPPED on those steps "
            "(a log warning names it at run time). Switch on fix_time_rows.")
