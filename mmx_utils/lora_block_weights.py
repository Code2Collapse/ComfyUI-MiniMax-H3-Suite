"""Per-block LoRA strengths for MiniMax H3 (L8.65, written for this suite; no code ported).

Math: W_b' = W_b + strength * s_b * (B_b A_b). The per-block factor s_b is folded into the LoRA's up/B matrix of
every module under the H3 DiT block ``blocks.<b>.`` (core 0.46.3 comfy/ldm/minimax/model.py: MiniMaxH3Model.blocks,
an nn.ModuleList of DiTBlock). ``token_refiner.blocks.<i>`` and every non-block module (projections, final layer)
keep factor 1.0. Folding into B works the same for the merge, bypass and adaLN-injection paths.

Syntax (comma or semicolon separated, whitespace ignored):
    ""                      -> no change (identical output)
    "<preset>"              -> one of PRESETS
    "12:0.5"                -> block 12 at 0.5
    "0-9:0.0"               -> blocks 0..9 inclusive at 0.0
    "*:0.8, 40-49:1.2"      -> '*' sets every block not named later; later entries win
"""

from __future__ import annotations

import re
from typing import Mapping

DEFAULT_NUM_BLOCKS = 50  # MiniMaxH3Model(num_layers=50)

_BLOCK_RE = re.compile(r"^(?:diffusion_model\.)?blocks\.(\d+)\.")
_ENTRY_RE = re.compile(r"^(\*|\d+|\d+-\d+):([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)$")
_UP_MARKERS = (".lora_B.", ".lora_up.")


def _thirds(n: int) -> tuple[int, int]:
    return n // 3, (2 * n) // 3


def _preset(name: str, n: int) -> dict[int, float]:
    a, b = _thirds(n)
    if name == "all":
        return {i: 1.0 for i in range(n)}
    if name == "early":
        return {i: (1.0 if i < a else 0.0) for i in range(n)}
    if name == "mid":
        return {i: (1.0 if a <= i < b else 0.0) for i in range(n)}
    if name == "late":
        return {i: (1.0 if i >= b else 0.0) for i in range(n)}
    if name == "no_early":
        return {i: (0.0 if i < a else 1.0) for i in range(n)}
    if name == "no_late":
        return {i: (0.0 if i >= b else 1.0) for i in range(n)}
    if name == "ramp_up":
        return {i: (i / (n - 1) if n > 1 else 1.0) for i in range(n)}
    if name == "ramp_down":
        return {i: (1.0 - i / (n - 1) if n > 1 else 1.0) for i in range(n)}
    raise KeyError(name)


PRESETS = ("all", "early", "mid", "late", "no_early", "no_late", "ramp_up", "ramp_down")


def parse_block_strengths(spec: str, num_blocks: int = DEFAULT_NUM_BLOCKS) -> dict[int, float] | None:
    """Return {block_index: factor} or None for the empty spec. Raises ValueError with a plain message."""
    text = (spec or "").strip()
    if not text:
        return None
    n = int(num_blocks)
    if text.lower() in PRESETS:
        return _preset(text.lower(), n)
    out: dict[int, float] = {}
    for raw in re.split(r"[,;\n]", text):
        entry = re.sub(r"\s+", "", raw)
        if not entry:
            continue
        m = _ENTRY_RE.match(entry)
        if not m:
            raise ValueError(
                f"block_strengths: cannot read {raw.strip()!r}. Use a preset ({', '.join(PRESETS)}) or entries like "
                "'12:0.5', '0-9:0', '*:0.8' separated by commas.")
        target, value = m.group(1), float(m.group(2))
        if target == "*":
            idx = range(n)
        elif "-" in target:
            lo, hi = (int(x) for x in target.split("-"))
            if lo > hi:
                raise ValueError(f"block_strengths: range {target!r} runs backwards; write it low-high.")
            idx = range(lo, hi + 1)
        else:
            idx = range(int(target), int(target) + 1)
        for i in idx:
            if i >= n:
                raise ValueError(f"block_strengths: block {i} does not exist; this model has blocks 0-{n - 1}.")
            out[i] = value
    if not out:
        raise ValueError("block_strengths: no entries found. Leave it empty for no change.")
    return out


def block_index(lora_key: str) -> int | None:
    m = _BLOCK_RE.match(lora_key)
    return int(m.group(1)) if m else None


def scale_lora_by_block(lora: Mapping, factors: Mapping[int, float] | None) -> dict:
    """Return a new LoRA dict whose up/B weights under blocks.<b>. are multiplied by factors[b] (unnamed blocks: 1)."""
    if not factors:
        return dict(lora)
    out = {}
    for k, v in lora.items():
        b = block_index(k)
        if b is not None and b in factors and factors[b] != 1.0 and any(s in k for s in _UP_MARKERS):
            v = v * factors[b]
        out[k] = v
    return out


def num_blocks_of(dm) -> int:
    blocks = getattr(dm, "blocks", None)
    try:
        return len(blocks) if blocks is not None else DEFAULT_NUM_BLOCKS
    except TypeError:
        return DEFAULT_NUM_BLOCKS
