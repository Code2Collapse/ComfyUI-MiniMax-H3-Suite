"""Graph-time sampling safety checks — P10 protected layers, P11 accelerator conflicts."""

from __future__ import annotations

import logging
from typing import Any

from .attention_chain import is_core_backend

CACHE_KEY = "minimax_h3_block_cache_t8"
# The first-block cache patches EVERY block, which is legitimate for it and a
# conflict for anything else. Named here so the guard can tell the two apart.
FIRST_BLOCK_CACHE_KEY = "minimax_h3_first_block_cache"
SPECTRUM_BINDING_KEY = "spectrum_h3_binding"
WRAPPER_BLOCK_CACHE = "minimax_h3_block_cache_t8"

PROTECTED_UNION_BLOCK_INDICES = frozenset({0, 10, 20, 30, 40})
FINAL_LAYER_PATH_FRAGMENTS = (
    "final_layer",
    "norm_out",
    "proj_out",
    "audio_proj_out",
)


def _dit_replacements(transformer_options: dict) -> dict:
    pr = transformer_options.get("patches_replace") or {}
    if not isinstance(pr, dict):
        return {}
    dit = pr.get("dit") or {}
    return dit if isinstance(dit, dict) else {}


def check_accelerator_conflicts(
    model_options: dict,
    *,
    total_blocks: int | None = None,
    wrappers: dict | None = None,
) -> None:
    """P11 — fail loud on incompatible accelerator combinations.

    ``wrappers`` is ModelPatcher.wrappers: ModelPatcher.add_wrapper_with_key stores there, not in model_options.
    """
    to = model_options.get("transformer_options") or {}
    if not isinstance(to, dict):
        to = {}
    all_wrappers = _merged_wrappers(to, wrappers)

    if model_options.get(SPECTRUM_BINDING_KEY) is not None and CACHE_KEY in to:
        raise ValueError(
            "MiniMax H3: Spectrum binding and Block Cache T8 cannot run together — "
            "use only one acceleration path."
        )
    if "easycache" in to and CACHE_KEY in to:
        raise ValueError(
            "MiniMax H3: EasyCache/LazyCache cannot combine with Block Cache T8 — "
            "the audio stream needs dual-metric skip decisions."
        )
    if "easycache" in to and "lazycache" in to:
        raise ValueError("MiniMax H3: EasyCache and LazyCache cannot both be active.")

    # Two block-level caches on one model do not error at runtime - they
    # produce a quietly wrong image, because each assumes it owns the blocks
    # it patched.
    if FIRST_BLOCK_CACHE_KEY in to:
        if CACHE_KEY in to:
            raise ValueError(
                "MiniMax H3: First-Block Cache and Block Cache T8 cannot run "
                "together — both replace DiT blocks and each assumes it owns "
                "them. Use one."
            )
        if "easycache" in to or "lazycache" in to:
            raise ValueError(
                "MiniMax H3: First-Block Cache cannot combine with "
                "EasyCache/LazyCache — they cache the same thing by different "
                "metrics and stack their errors."
            )
        if model_options.get(SPECTRUM_BINDING_KEY) is not None:
            raise ValueError(
                "MiniMax H3: Spectrum binding and First-Block Cache cannot run "
                "together — use only one acceleration path."
            )

    _check_community_fbc(model_options, to)
    _check_duckyshell_fbc(model_options, to, all_wrappers)
    _check_slg_same_index(model_options, to, total_blocks, all_wrappers)

    dit = _dit_replacements(to)
    if not dit:
        return

    # Block cache legitimately occupies block 0 and last; anything else is a conflict.
    allowed_cache = set()
    if CACHE_KEY in to and total_blocks is not None and total_blocks >= 2:
        allowed_cache = {("double_block", 0), ("double_block", total_blocks - 1)}
    # The first-block cache is the one accelerator that legitimately patches
    # every block: block 0 decides, the last one restores the tail, and the
    # ones between are what it skips. Without this it looks like a pack of
    # colliding nodes to the loop below.
    if (FIRST_BLOCK_CACHE_KEY in to or duckyshell_fbc_active(to, all_wrappers)) and total_blocks is not None:
        allowed_cache |= {("double_block", i) for i in range(total_blocks)}

    # Two nodes that replace the SAME block cannot be told apart here: the second overwrites the first in this dict.
    # What can be seen is a cache whose own hook is gone (L9.447).
    lost = sorted(k[1] for k in allowed_cache & set(dit) if CACHE_KEY in to and not _is_block_cache_patch(dit[k])
                  ) if CACHE_KEY in to and FIRST_BLOCK_CACHE_KEY not in to else []
    if lost:
        # a warning, not an error: saved workflows that run with this combination must keep running (L9.661)
        logging.getLogger(__name__).warning(
            "MiniMax H3: another patch sits on double_block %s, where Block Cache T8 keeps its own hooks - the cache "
            "may skip blocks wrongly. Put that node on other blocks, or drop one.", lost)


# --- L8.63 / L8.67: third-party accelerators, keys verified in their code ---
#
# Comfy-WaveSpeed ApplyFBCacheOnModel (fbcache_nodes.py) installs itself with
# set_model_unet_function_wrapper -> model_options["model_function_wrapper"],
# a closure named "ApplyFBCacheOnModel.patch.<locals>.model_unet_function_wrapper".
COMMUNITY_FBC_QUALNAME = "ApplyFBCacheOnModel."
# Core comfy_api/torch_helpers/torch_compile.py and KJNodes both use
# WrappersMP.APPLY_MODEL ("apply_model") with key "torch.compile".
TORCH_COMPILE_KEY = "torch.compile"
# KJNodes PathchSageAttentionKJ / core attention.py: one override slot.
ATTENTION_OVERRIDE_KEY = "optimized_attention_override"
# Core comfy_extras/nodes_slg.py: SkipLayerGuidanceDiT -> post_cfg function,
# SkipLayerGuidanceDiTSimple -> calc_cond_batch function; both close over
# `double_layers` and patch ("dit", "double_block", layer) with a skip.
SLG_QUALNAME = "SkipLayerGuidanceDiT"


# duckyshell/ComfyUI-MiniMaxH3-FirstBlockCache (MIT; nodes.py, ApplyMiniMaxH3FirstBlockCache.apply, read 2026-12-05)
# - the "community First-Block Cache" of docs/research/minimax_parity.md (G19). It sets NO transformer_options key.
# It does: set_model_patch_replace(make_block_patch(...), "dit", "double_block", i) for EVERY block, and
# add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL / OUTER_SAMPLE, f"minimax_h3_first_block_cache_{id(cache)}", ...).
# Its own apply() refuses easycache / cache_dit_turbo / minimax_h3_block_cache_t8 / any existing dit replace, but
# only for nodes BEFORE it; a cache added after it is not seen there.
DUCKYSHELL_FBC_WRAPPER_PREFIX = "minimax_h3_first_block_cache_"
DUCKYSHELL_FBC_PATCH_QUALNAME = "make_block_patch.<locals>.patch"
# T8mars/comfyui-minimax-h3-audio-T8 (GPL-3.0-or-later; sol_attn_minimax_v2.py _apply_patch, read 2026-12-05) - the
# "T8 sol attention" (G4). Node SolAttnMiniMax sets transformer_options["sol_compose"] (dict) and
# ["optimized_attention_override"] = make_override(..., previous=<existing override>) - it CHAINS a previous override;
# with morton on also ["sol_morton"] / ["sol_morton_curve"]. No dit replace, no wrapper.
SOL_COMPOSE_KEY = "sol_compose"
SOL_OVERRIDE_QUALNAME = "make_override.<locals>.override"
CACHE_DIT_TURBO_KEY = "cache_dit_turbo"
# Core comfy_extras/nodes_sparse_attention.py (node BlockSparseAttention, "Model Sparse Attention"; read 2027-01-01 in
# core 0.46.3 and on a newer build): on H3 it puts make_h3_block_patch(...) on EVERY double_block. A block that runs
# sparse gets its own attention function, which never reaches optimized_attention and so never calls an override.
CORE_SPARSE_PATCH_QUALNAME = "make_h3_block_patch.<locals>.block_patch"
# Suite nodes that work through the attention override, by the key each leaves in transformer_options.
TARA_KEY = "mmx_tara_attention"
ATTENTION_HOOK_NODES = (
    ("mmx_identity_fusion", "H3 Identity Fusion (identity weighting)"),
    (TARA_KEY, "H3 Identity Fusion (TARA lip timing)"),
    ("minimax_h3_negpip", "H3 NegPiP"),
    ("h3_tst_tau", "H3 TST attention"),
)
FLOW_EDIT_WRAPPER_KEY = "mmx_flow_sync_edit"      # Q/K lock: installs its override while sampling


def _merged_wrappers(to: dict, patcher_wrappers: dict | None) -> dict:
    """{wrapper_type: {key: [...]}} from transformer_options['wrappers'] and ModelPatcher.wrappers."""
    out: dict = {}
    for src in (to.get("wrappers"), patcher_wrappers):
        if not isinstance(src, dict):
            continue
        for wtype, by_key in src.items():
            if isinstance(by_key, dict):
                out.setdefault(wtype, {}).update(by_key)
    return out


def duckyshell_fbc_active(to: dict, wrappers: dict) -> bool:
    for wtype in ("diffusion_model", "outer_sample"):
        for k, fns in (wrappers.get(wtype) or {}).items():
            if not str(k).startswith(DUCKYSHELL_FBC_WRAPPER_PREFIX):
                continue
            # Ignore our own Suite FBC module so H3 First-Block Cache never self-conflicts!
            fn_list = fns if isinstance(fns, (list, tuple)) else [fns]
            if any(
                "mmx_nodes" in str(getattr(f, "__module__", ""))
                or "mmx_utils" in str(getattr(f, "__module__", ""))
                for f in fn_list
            ):
                continue
            return True
    # fallback when only the transformer_options were copied: its block patches
    return any(
        DUCKYSHELL_FBC_PATCH_QUALNAME == str(getattr(fn, "__qualname__", ""))
        and "firstblockcache" in str(getattr(fn, "__module__", "")).lower().replace("-", "").replace("_", "")
        and "mmx_nodes" not in str(getattr(fn, "__module__", ""))
        and "mmx_utils" not in str(getattr(fn, "__module__", ""))
        for fn in _dit_replacements(to).values()
    )


def _check_duckyshell_fbc(model_options: dict, to: dict, wrappers: dict) -> None:
    if not duckyshell_fbc_active(to, wrappers):
        return
    others = []
    if CACHE_KEY in to:
        others.append("Block Cache T8")
    if FIRST_BLOCK_CACHE_KEY in to:
        others.append("H3 First-Block Cache")
    if model_options.get(SPECTRUM_BINDING_KEY) is not None:
        others.append("Spectrum")
    if "easycache" in to or "lazycache" in to:
        others.append("EasyCache/LazyCache")
    if CACHE_DIT_TURBO_KEY in to:
        others.append("CacheDiT")
    if _is_community_fbc(model_options.get("model_function_wrapper")):
        others.append("WaveSpeed First-Block Cache")
    if others:
        raise ValueError(
            "MiniMax H3: community First-Block Cache (duckyshell ApplyMiniMaxH3FirstBlockCache) cannot run "
            f"together with {', '.join(others)} — it replaces every DiT block and each cache assumes it owns "
            "them. Use one."
        )


def _is_community_fbc(fn: Any) -> bool:
    return COMMUNITY_FBC_QUALNAME in str(getattr(fn, "__qualname__", ""))


def _check_community_fbc(model_options: dict, to: dict) -> None:
    if not _is_community_fbc(model_options.get("model_function_wrapper")):
        return
    others = []
    if CACHE_KEY in to:
        others.append("Block Cache T8")
    if FIRST_BLOCK_CACHE_KEY in to:
        others.append("H3 First-Block Cache")
    if model_options.get(SPECTRUM_BINDING_KEY) is not None:
        others.append("Spectrum")
    if "easycache" in to or "lazycache" in to:
        others.append("EasyCache/LazyCache")
    if others:
        raise ValueError(
            "MiniMax H3: community First-Block Cache (WaveSpeed ApplyFBCacheOnModel) "
            f"cannot run together with {', '.join(others)} — two caches skip the same "
            "blocks by different rules. Use one."
        )


def _closure_value(fn: Any, name: str) -> Any:
    code = getattr(fn, "__code__", None)
    cells = getattr(fn, "__closure__", None) or ()
    if code is None:
        return None
    for var, cell in zip(code.co_freevars, cells):
        if var == name:
            try:
                return cell.cell_contents
            except ValueError:
                return None
    return None


def slg_double_layers(model_options: dict) -> set[int]:
    """Block indices that core Skip Layer Guidance will replace with a skip."""
    fns = list(model_options.get("sampler_post_cfg_function") or [])
    fns.append(model_options.get("sampler_calc_cond_batch_function"))
    layers: set[int] = set()
    for fn in fns:
        if fn is None or SLG_QUALNAME not in str(getattr(fn, "__qualname__", "")):
            continue
        val = _closure_value(fn, "double_layers")
        if isinstance(val, (list, tuple, set)):
            layers |= {int(i) for i in val if isinstance(i, int)}
    return layers


def _check_slg_same_index(model_options: dict, to: dict, total_blocks: int | None,
                          wrappers: dict | None = None) -> None:
    layers = slg_double_layers(model_options)
    if not layers:
        return
    owned: set[int] = set()
    owner = ""
    if FIRST_BLOCK_CACHE_KEY in to:
        owned = set(range(total_blocks)) if total_blocks is not None else set(layers)
        owner = "H3 First-Block Cache"
    elif duckyshell_fbc_active(to, wrappers or {}):
        owned = set(range(total_blocks)) if total_blocks is not None else set(layers)
        owner = "community First-Block Cache"
    elif CACHE_KEY in to and total_blocks is not None and total_blocks >= 2:
        owned = {0, total_blocks - 1}
        owner = "Block Cache T8"
    hit = sorted(layers & owned)
    if hit:
        raise ValueError(
            f"MiniMax H3: Skip Layer Guidance skips double_block {hit} which {owner} "
            "owns — the SLG pass replaces the cache hook on that block and the cache "
            "state goes wrong. Move SLG to other block indices or drop one."
        )


def attention_hook_warnings(model_options: dict, *, wrappers: dict | None = None) -> list[str]:
    """Suite attention nodes that another node on this model silently switches off. Order of the nodes does not matter
    for sparse attention: core puts it back on top at every step."""
    to = model_options.get("transformer_options") or {}
    if not isinstance(to, dict):
        return []
    hooked = [name for key, name in ATTENTION_HOOK_NODES if to.get(key) is not None]
    out = []
    # the backend node has one slot and does not chain: placed later, it removes the override that was there
    if hooked and is_core_backend(to.get(ATTENTION_OVERRIDE_KEY)):
        out.append(f"WARNING: Model Attention Backend was placed after {', '.join(hooked)} and replaced the attention "
                   "hook, so that does nothing now. Put Model Attention Backend before it.")
    if FLOW_EDIT_WRAPPER_KEY in (_merged_wrappers(to, wrappers).get("sampler_sample") or {}):
        hooked.append("H3 Identity Fusion (Q/K motion lock)")
    sparse = [fn for fn in _dit_replacements(to).values()
              if str(getattr(fn, "__qualname__", "")) == CORE_SPARSE_PATCH_QUALNAME]
    if hooked and sparse:
        patch = _closure_value(sparse[0], "patch")
        where = ""
        try:
            where = f" (sigma {float(patch.sigma_start):.3g} down to {float(patch.sigma_end):.3g}"
            if patch.dense_blocks:
                where += f", except blocks {', '.join(str(b) for b in sorted(patch.dense_blocks))}"
            where += ")"
        except (AttributeError, TypeError, ValueError):
            where = ""
        out.append(f"WARNING: Model Sparse Attention switches off {', '.join(hooked)} on every step and block that runs "
                   f"sparse{where}: the sparse kernel never calls the attention hook. Remove Model Sparse Attention for "
                   "lip or identity work.")
    return out


def accelerator_notes(model_options: dict, *, wrappers: dict | None = None) -> list[str]:
    """Non-fatal observations for the report (no wrong-output conflict known)."""
    to = model_options.get("transformer_options") or {}
    if not isinstance(to, dict):
        to = {}
    notes = []
    all_wrappers = _merged_wrappers(to, wrappers)
    # core set_torch_compile_wrapper -> ModelPatcher.add_wrapper_with_key: lands in ModelPatcher.wrappers
    compiled = TORCH_COMPILE_KEY in (all_wrappers.get("apply_model") or {})
    caching = (CACHE_KEY in to or FIRST_BLOCK_CACHE_KEY in to or model_options.get(SPECTRUM_BINDING_KEY) is not None
               or duckyshell_fbc_active(to, all_wrappers))
    if compiled and caching:
        notes.append("torch.compile + a step cache: cache branches can cause graph breaks/recompiles (speed, not output).")
    if SOL_COMPOSE_KEY in to:
        ov = to.get(ATTENTION_OVERRIDE_KEY)
        if ov is not None and str(getattr(ov, "__qualname__", "")) != SOL_OVERRIDE_QUALNAME:
            notes.append("T8 Sol-Attn was installed, but a later node replaced the attention override - Sol-Attn "
                         "is not active (put Sol-Attn after the other attention node; it chains a previous one).")
        else:
            notes.append("T8 Sol-Attn active (sparse attention: approximate; chains any earlier override).")
    elif ATTENTION_OVERRIDE_KEY in to:
        notes.append("attention override active (e.g. SageAttention): one slot, the last node wins.")
    return notes


def check_dit_replace_conflicts_before_install(
    existing_dit: dict,
    requested_keys: list[tuple],
) -> None:
    """Refuse to overwrite an existing dit patch (P9 install guard)."""
    for key in requested_keys:
        if key in existing_dit:
            raise ValueError(
                f"MiniMax H3: cannot patch {key!r} — already occupied by another dit replace. "
                "Only one block-replace accelerator per branch."
            )


def _is_block_cache_patch(fn) -> bool:
    """The hook Block Cache T8 itself installs. By name: the pack can be imported under two module names."""
    return type(fn).__name__ == "H3BlockPatch"


def check_protected_layers(
    model_options: dict,
    *,
    total_blocks: int,
    object_patches: dict | None = None,
) -> None:
    """P10 — ensure protected DiT blocks and FinalLayer paths are not hijacked."""
    if total_blocks < 1:
        raise ValueError("MiniMax H3 protected-layer check: total_blocks must be >= 1")

    to = model_options.get("transformer_options") or {}
    to_dict = to if isinstance(to, dict) else {}
    dit = _dit_replacements(to_dict)

    protected_indices = {0, total_blocks - 1} | {
        i for i in PROTECTED_UNION_BLOCK_INDICES if i < total_blocks
    }

    for key, patch_fn in dit.items():
        if not isinstance(key, tuple) or len(key) != 2:
            continue
        kind, idx = key
        if kind != "double_block":
            label = f"{kind}:{idx}"
            for frag in FINAL_LAYER_PATH_FRAGMENTS:
                if frag in str(label).lower():
                    raise ValueError(
                        f"MiniMax H3: protected path {label!r} must stay native — "
                        "remove the patch on FinalLayer / proj_out / audio_proj_out."
                    )
            continue
        if idx not in protected_indices:
            continue
        # Block cache is allowed on 0 and last when CACHE_KEY present; Suite FBC owns all blocks legitimately.
        if FIRST_BLOCK_CACHE_KEY in to_dict:
            continue
        if CACHE_KEY in to_dict and idx in (0, total_blocks - 1):
            continue
        # Exempt Fun / Mask-Aware ControlNet patches on Union injection blocks (10, 20, 30, 40) ONLY (never block 0).
        if idx in (PROTECTED_UNION_BLOCK_INDICES - {0}):
            owner = getattr(patch_fn, "__self__", None)
            oname = type(owner).__name__ if owner is not None else type(patch_fn).__name__
            if (
                "control" in oname.lower()
                or "control" in str(getattr(patch_fn, "__qualname__", "")).lower()
                or "control" in str(getattr(patch_fn, "__module__", "")).lower()
            ):
                continue
        raise ValueError(
            f"MiniMax H3: protected DiT block index {idx} has a patches_replace entry {key!r}. "
            "Block 0, the last block, and Union injection blocks must not be skipped or replaced "
            "except by the official Block Cache T8 first/last hooks."
        )

    op = object_patches if isinstance(object_patches, dict) else (
        model_options.get("object_patches") or model_options.get("model_patches") or {}
    )
    if isinstance(op, dict):
        for path in op:
            low = str(path).lower()
            if low == "diffusion_model.final_layer.adaln_proj.forward":
                continue
            for frag in FINAL_LAYER_PATH_FRAGMENTS:
                if frag in low:
                    raise ValueError(
                        f"MiniMax H3: object_patch on protected path '{path}' — "
                        "FinalLayer / norm_out / proj_out / audio_proj_out must stay native."
                    )


def infer_total_blocks(model: Any) -> int:
    """Best-effort block count from a MODEL or diffusion_model."""
    dm = getattr(getattr(model, "model", None), "diffusion_model", None)
    if dm is None:
        blocks = getattr(model, "blocks", None)
        if blocks is not None:
            return len(blocks)
        raise ValueError("Cannot infer DiT block count from MODEL")
    blocks = getattr(dm, "blocks", None)
    if blocks is None:
        raise ValueError("MODEL diffusion_model has no blocks attribute")
    return len(blocks)
