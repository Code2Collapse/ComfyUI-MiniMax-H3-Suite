"""Graph-time sampling safety checks — P10 protected layers, P11 accelerator conflicts."""

from __future__ import annotations

from typing import Any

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
) -> None:
    """P11 — fail loud on incompatible accelerator combinations."""
    to = model_options.get("transformer_options") or {}
    if not isinstance(to, dict):
        to = {}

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
    _check_slg_same_index(model_options, to, total_blocks)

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
    if FIRST_BLOCK_CACHE_KEY in to and total_blocks is not None:
        allowed_cache |= {("double_block", i) for i in range(total_blocks)}

    occupied: set[tuple] = set()
    for key in dit:
        if key in allowed_cache:
            continue
        if key in occupied:
            raise ValueError(
                f"MiniMax H3: duplicate patches_replace['dit'] key {key!r} — "
                "two nodes wrote the same block index."
            )
        occupied.add(key)

    if total_blocks is not None:
        for idx in range(total_blocks):
            key = ("double_block", idx)
            if key in dit and key not in allowed_cache:
                # Installing block cache is pre-checked in block_cache node; other replaces warn here
                pass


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


def _check_slg_same_index(model_options: dict, to: dict, total_blocks: int | None) -> None:
    layers = slg_double_layers(model_options)
    if not layers:
        return
    owned: set[int] = set()
    owner = ""
    if FIRST_BLOCK_CACHE_KEY in to:
        owned = set(range(total_blocks)) if total_blocks is not None else set(layers)
        owner = "H3 First-Block Cache"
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


def accelerator_notes(model_options: dict) -> list[str]:
    """Non-fatal observations for the report (no wrong-output conflict known)."""
    to = model_options.get("transformer_options") or {}
    if not isinstance(to, dict):
        to = {}
    notes = []
    wrappers = to.get("wrappers") or {}
    compiled = isinstance(wrappers, dict) and TORCH_COMPILE_KEY in (wrappers.get("apply_model") or {})
    caching = CACHE_KEY in to or FIRST_BLOCK_CACHE_KEY in to or model_options.get(SPECTRUM_BINDING_KEY) is not None
    if compiled and caching:
        notes.append("torch.compile + a step cache: cache branches can cause graph breaks/recompiles (speed, not output).")
    if ATTENTION_OVERRIDE_KEY in to:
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


def check_protected_layers(
    model_options: dict,
    *,
    total_blocks: int,
) -> None:
    """P10 — ensure protected DiT blocks and FinalLayer paths are not hijacked."""
    if total_blocks < 1:
        raise ValueError("MiniMax H3 protected-layer check: total_blocks must be >= 1")

    to = model_options.get("transformer_options") or {}
    dit = _dit_replacements(to if isinstance(to, dict) else {})

    protected_indices = {0, total_blocks - 1} | {
        i for i in PROTECTED_UNION_BLOCK_INDICES if i < total_blocks
    }

    for key in dit:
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
        # Block cache is allowed on 0 and last when CACHE_KEY present
        if CACHE_KEY in (to if isinstance(to, dict) else {}):
            if idx in (0, total_blocks - 1):
                continue
        raise ValueError(
            f"MiniMax H3: protected DiT block index {idx} has a patches_replace entry {key!r}. "
            "Block 0, the last block, and Union injection blocks must not be skipped or replaced "
            "except by the official Block Cache T8 first/last hooks."
        )

    object_patches = model_options.get("object_patches") or model_options.get("model_patches") or {}
    if isinstance(object_patches, dict):
        for path in object_patches:
            low = str(path).lower()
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
