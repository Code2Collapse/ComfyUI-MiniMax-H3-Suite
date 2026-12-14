"""Does anything in this prompt read the running node? (L9.447)

A node that became an output node also runs when nothing is wired to it. In saved workflows such a leftover node was
skipped before, so it must not start to decode for nobody or to stop the run with an error.
"""
from __future__ import annotations


def output_is_wired(cls) -> bool:
    """True when another node takes an output of this one. A prompt that cannot be read (or a node inside an expanded
    graph) counts as wired. The node must declare the hidden inputs prompt and unique_id."""
    hid = getattr(cls, "hidden", None)
    prompt, uid = getattr(hid, "prompt", None), str(getattr(hid, "unique_id", None) or "")
    if not isinstance(prompt, dict) or uid not in prompt:
        return True
    return any(isinstance(v, (list, tuple)) and len(v) == 2 and str(v[0]) == uid
               for node in prompt.values() if isinstance(node, dict)
               for v in (node.get("inputs") or {}).values())
