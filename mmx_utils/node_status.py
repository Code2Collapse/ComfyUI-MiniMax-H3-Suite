"""Per-node-type status for the front-end layout engine (A28, ORDERS 29; web/mmx_node_layout.js).

PORTED FROM: ComfyUI-CustomNodePacks nodes/_node_status.py (Code2Collapse, Apache-2.0; same author).

An input declared with ``extra_dict={"c2c_show_if_status": "<key>"}`` is shown only while the node-status route answers
``{"status": {"<key>": true}}`` for its node type. A node module registers a provider with ``register_status``; the
provider must only LOOK (file checks through the node's own resolvers): it never downloads, never loads a model and
never walks a model tree, because the front end asks on page load and after every run.

Route: ``GET /mmx/node_status?type=<NodeType>``. CNP serves ``/c2c/node_status`` for its own providers; the two paths
never collide, so both packs load together in any order. The Suite's engine copy asks ``/c2c/node_status`` first and
``/mmx/node_status`` on a 404 (docs/audit/A28/MMX_ENGINE_PORT.md in the C2C workspace). No Suite node declares
``c2c_show_if_status`` yet; the route exists so the Suite works alone once one does.
"""
from __future__ import annotations

import logging
from typing import Callable, Dict

LOG = logging.getLogger("MiniMaxH3.NodeStatus")

ROUTE = "/mmx/node_status"

_PROVIDERS: Dict[str, Callable[[], dict]] = {}
_REGISTERED_ON: set[int] = set()


def register_status(node_type: str, provider: Callable[[], dict]) -> None:
    _PROVIDERS[str(node_type)] = provider
    mirror_into_cnp()


def _cnp_registry():
    """CNP's provider dict (its ``nodes/_node_status.py``) when that pack is loaded, else None. Found by module shape
    in sys.modules - never imported (the Suite must work alone)."""
    import sys

    for name, mod in list(sys.modules.items()):
        if mod is None or mod is sys.modules.get(__name__) or not name.endswith("nodes._node_status"):
            continue
        reg = getattr(mod, "_PROVIDERS", None)
        if isinstance(reg, dict) and callable(getattr(mod, "register_status", None)):
            return reg
    return None


def mirror_into_cnp() -> int:
    """agy plan s2 #5: when CNP's engine copy owns the page it asks only ``/c2c/node_status``, so a Suite provider
    must also be answerable there. Copies Suite providers into CNP's registry (never replacing CNP's own entry).
    Runs on every register_status and once at server start (every pack loaded by then, any load order).
    Returns how many were added."""
    reg = _cnp_registry()
    if reg is None:
        return 0
    added = 0
    for k, fn in _PROVIDERS.items():
        if k not in reg:
            reg[k] = fn
            added += 1
    return added


def status_of(node_type: str) -> dict:
    """The provider's answer; KeyError for a type without one."""
    out = _PROVIDERS[str(node_type)]()
    return {str(k): v for k, v in dict(out).items()}


def register_routes(server) -> bool:
    """Add ``GET /mmx/node_status`` to ``server.routes`` once per server. Returns True when it was added now."""
    if server is None or id(server) in _REGISTERED_ON:
        return False
    from aiohttp import web

    @server.routes.get(ROUTE)
    async def _mmx_node_status(request: "web.Request") -> "web.Response":
        node_type = request.rel_url.query.get("type", "")
        if node_type not in _PROVIDERS:
            return web.json_response({"error": f"no status for node type {node_type!r}"}, status=404)
        try:
            return web.json_response({"type": node_type, "status": status_of(node_type)})
        except Exception as exc:  # noqa: BLE001 - the front end then shows the control (honest default)
            LOG.warning("node status %s failed: %s", node_type, exc)
            return web.json_response({"error": str(exc)}, status=500)

    _REGISTERED_ON.add(id(server))
    try:  # after every pack has loaded (CNP may load after the Suite)
        async def _mirror_on_startup(_app) -> None:
            mirror_into_cnp()

        server.app.on_startup.append(_mirror_on_startup)
    except Exception as exc:  # noqa: BLE001 - a stub server / frozen app: register_status still mirrors
        LOG.debug("node status startup mirror not hooked: %s", exc)
    return True
