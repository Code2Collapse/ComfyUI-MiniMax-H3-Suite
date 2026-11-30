# PORTED FROM: https://github.com/seesee75-commits/ComfyUI-MiniMaxH3-Director ng/nodes/__init__.py (GPL-3.0) commit 6664d75
"""Thin V3 nodes. They read inputs, call core and adapters, and return; no domain logic lives here."""
# Suite: every module on its own guard, so one failing NG module (a missing optional dependency, a ComfyUI build without
# an API it uses) costs only its own nodes or routes, never the rest of NG or the pack. Upstream imported them unguarded.
import importlib
import logging

_log = logging.getLogger(__name__)

ROUTE_MODULES = ("routes", "context_routes", "analysis_routes")
NODE_MODULES = ("context_nodes", "director_node", "chunk_node", "render_node", "studio_node", "provider_node",
                "connector_node", "product_director_node", "output_node", "preview_node", "ai_nodes", "control_node",
                "storyboard_node", "still_node", "guide_node")
IMPORT_ERRORS = {}

for _name in ROUTE_MODULES:
    try:
        importlib.import_module("." + _name, __name__)
    except Exception as _error:  # noqa: BLE001
        IMPORT_ERRORS[_name] = _error
        _log.warning("[MiniMaxSuite] NG routes %s unavailable: %s", _name, _error)

NODES = []
for _name in NODE_MODULES:
    try:
        NODES += list(importlib.import_module("." + _name, __name__).NODES)
    except Exception as _error:  # noqa: BLE001
        IMPORT_ERRORS[_name] = _error
        _log.warning("[MiniMaxSuite] NG nodes %s unavailable: %s", _name, _error)
