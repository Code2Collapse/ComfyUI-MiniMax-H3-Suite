"""Reference binding and missing-VAE warnings (L9.468 H1, ours).

Two checks, both warnings only (they never change a prompt, a conditioning or a latent):

* binding: a connected reference the prompt never names as <Picture N> / <Video N> / <Audio N> is used weakly by H3,
  and a label the prompt names without a connected reference points at nothing.
* missing VAE: core MiniMaxH3ReferenceToVideo only attaches reference latents (conditioning key ``minimax_refs``,
  one block with a ``latent`` per picture / video, comfy_extras/nodes_minimax_h3.py) when a VAE is connected. Without
  them the references reach the text encoder only (core model_base._cond_latents reads ``r["latent"]``). The check
  inspects the conditioning itself, so it works for any upstream node, not only the Suite's.
"""

from __future__ import annotations

from typing import Any, Iterable

from .references import reference_tags


def _label_kind(label: str) -> str:
    return label.strip("<>").split(" ")[0]


def prompt_binding_warnings(prompt: str, connected: Iterable[str]) -> list[str]:
    """Warnings for connected labels the prompt never names and named labels nothing is connected to.

    ``connected`` = the native labels of the connected references, e.g. ["<Picture 1>", "<Video 1>"].
    """
    connected = list(dict.fromkeys(connected))
    named = reference_tags(str(prompt or ""))
    out: list[str] = []
    for label in connected:
        if label not in named:
            out.append(f"binding: {label} is connected but the prompt never names it - H3 uses an unnamed reference "
                       f"weakly. Name it as {label} in the brief and give it a role.")
    for label in sorted(named - set(connected)):
        kind = _label_kind(label)
        have = sum(1 for c in connected if _label_kind(c) == kind)
        out.append(f"binding: the prompt names {label} but only {have} {kind.lower()} reference(s) are connected - "
                   f"it points at nothing. Connect it or remove {label} from the prompt.")
    return out


def reference_latent_count(conditioning: Any) -> tuple[int, int]:
    """(visual reference blocks with a latent, all reference blocks) over every conditioning entry (max per entry)."""
    best_lat, best_all = 0, 0
    for item in conditioning or []:
        try:
            extra = item[1]
        except (TypeError, IndexError, KeyError):
            continue
        if not isinstance(extra, dict):
            continue
        refs = extra.get("minimax_refs") or []
        lat = sum(1 for r in refs if isinstance(r, dict) and r.get("latent") is not None)
        best_lat, best_all = max(best_lat, lat), max(best_all, len(refs))
    return best_lat, best_all


def conditioning_vae_warnings(conditioning: Any, prompt: str) -> list[str]:
    """Missing-VAE warning from the conditioning: the prompt names pictures / videos but no reference latent is
    attached (or fewer than the prompt names)."""
    if conditioning is None:
        return []
    named = {t for t in reference_tags(str(prompt or "")) if _label_kind(t) in ("Picture", "Video")}
    if not named:
        return []
    lat, _ = reference_latent_count(conditioning)
    if lat == 0:
        return [f"missing VAE: the prompt names {', '.join(sorted(named))} but the conditioning carries no reference "
                f"latent - the references reach the text encoder only. Connect the H3 video VAE to Reference to "
                f"Video (or H3 Tagged Reference to Video)."]
    if lat < len(named):
        return [f"missing VAE: the prompt names {len(named)} pictures / videos but the conditioning carries only "
                f"{lat} reference latent(s). Check that every reference reaches Reference to Video with its VAE."]
    return []


def labels_of(refs: Iterable[Any]) -> list[str]:
    """Native labels of Writer references (media.Reference) in order."""
    return [r.ref for r in refs if getattr(r, "ref", None)]
