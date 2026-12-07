"""Merged-away MiniMax node ids -> their successor (owner D0.14 / D0.48: old nodes are removed, saved work migrates).

API prompts: an on_prompt handler (core runs those before validation and before its own NodeReplace step) rewrites a
node that still names an old id, in place. Inputs are carried over BY NAME, so an optional input the prompt omits
simply stays omitted and the successor's default applies (core's apply_replacements indexes every mapped input and
raised KeyError on such prompts, measured in CNP L2.02). Saved workflows: web/mmx_legacy_ids.js does the same to the
graph JSON before it is configured, so the old type is never "missing". Keep the two in step.

Rows (web/mmx_legacy_ids.json):
  old_node_id / new_node_id, note (said once on load)
  values  {input name: {old value: new value}} - a saved value that is spelled differently on the successor
  old_widget_ids_by  {widget, cases: {saved value: [old widget names in saved order]}} - front end only
  move_last / defaults  widget names that sit last in the successor's order, and values for ones the old node lacked
             (front end only; an API prompt names its inputs, and a missing one takes the successor's default)
  set_inputs  {input name: value} set on every migrated node (both sides), e.g. the successor mode that IS the
             old node (slice 11: mode "t8")
  old_widget_ids / new_widget_order  front end: a fixed old saved layout (no case widget) and the successor's
             saved order (missing ones from set_inputs, then defaults); inputs are re-ordered by name to match, links
             follow
Successor outputs start with the old node's outputs in the same order and types (slice 11 appends a report output), so links keep their slots.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

_LOG = logging.getLogger("MiniMaxH3.legacy")

# One table for both sides: web/mmx_legacy_ids.json (the front end fetches the same file).
TABLE_PATH = Path(__file__).resolve().parents[1] / "web" / "mmx_legacy_ids.json"
with open(TABLE_PATH, encoding="utf-8") as _f:
    ROWS: list[dict[str, Any]] = json.load(_f)
BY_OLD = {r["old_node_id"]: r for r in ROWS}


def _is_link(v: Any) -> bool:
    return isinstance(v, list) and len(v) == 2 and isinstance(v[1], int)


def migrate_api_prompt(prompt: Any, registered: Any = None) -> int:
    """Rewrite old ids in an API prompt in place; returns how many nodes changed. ``registered``: live node ids - an
    old id that is still registered runs as itself, a successor that is not registered is left alone."""
    if not isinstance(prompt, dict):
        return 0
    n = 0
    for node in prompt.values():
        if not isinstance(node, dict):
            continue
        row = BY_OLD.get(node.get("class_type"))
        if row is None:
            continue
        if registered is not None and (node["class_type"] in registered or row["new_node_id"] not in registered):
            continue
        inputs = dict(node.get("inputs") or {})
        for name, table in row.get("values", {}).items():
            v = inputs.get(name)
            if not _is_link(v) and isinstance(v, (str, int, float, bool)) and str(v) in table:
                inputs[name] = table[str(v)]
        for name, value in row.get("set_inputs", {}).items():
            inputs[name] = value
        node["class_type"] = row["new_node_id"]
        node["inputs"] = inputs
        n += 1
    return n


def _on_prompt(json_data: Any) -> Any:
    try:
        import nodes as core_nodes

        registered = set(core_nodes.NODE_CLASS_MAPPINGS)
        n = migrate_api_prompt((json_data or {}).get("prompt"), registered)
        if n:
            _LOG.info("MiniMax: %d node(s) with a merged-away id run on their successor (D0.48)", n)
    except Exception as exc:  # noqa: BLE001 - a migration must never block a prompt
        _LOG.warning("MiniMax legacy id migration skipped: %s", exc)
    return json_data


_REGISTERED = False


def register_on_prompt(server: Any) -> bool:
    global _REGISTERED
    if _REGISTERED or server is None or not hasattr(server, "add_on_prompt_handler"):
        return _REGISTERED
    server.add_on_prompt_handler(_on_prompt)
    _REGISTERED = True
    return True
