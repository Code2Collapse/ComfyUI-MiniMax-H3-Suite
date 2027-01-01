"""Show a node's warnings on the node (L9.700).

Many nodes say "not applied", "refused" or "WARNING" only in their report socket, which the page never sees when nothing
is connected to it. At registration every such node is wrapped once: when its report holds a line of that kind and the
node sends no text of its own, those lines go to the page, where web/mmx_node_layout.js shows them. Outputs, caching
and nodes without a warning are unchanged.
"""
from __future__ import annotations

import functools
import inspect
import logging
import re

_LOG = logging.getLogger("MiniMaxSuite.notices")
# the same lines web/mmx_node_layout.js extractExecNotices() shows
_NOTICE = re.compile(r"^[^:\n]+:\s*(?:not applied|refused)\b|\bframes\s+\d+-\d+:\s*(?:not applied|refused)\b|"
                     r"\b(?:not applied|refused)\s*[-\u2013\u2014:]|^WARNING\b[:\s-]", re.I)
_REFERENCE = re.compile(r"\breference only,\s*not applied\b", re.I)


def notice_lines(text) -> list[str]:
    if not isinstance(text, str):
        return []
    return [s for s in (ln.strip() for ln in text.splitlines()) if _NOTICE.search(s) and not _REFERENCE.search(s)]


def _report_slots(schema) -> list[int]:
    return [i for i, o in enumerate(schema.outputs or [])
            if "report" in f"{getattr(o, 'id', '') or ''} {getattr(o, 'display_name', '') or ''}".lower()]


def _with_notices(out, slots):
    args = getattr(out, "args", None)
    if args is None or getattr(out, "ui", None) is not None:      # a plain tuple, or the node shows its own text
        return out
    lines = list(dict.fromkeys(s for i in slots if i < len(args) for s in notice_lines(args[i])))
    if lines:
        out.ui = {"text": ["\n".join(lines)]}
    return out


def attach(classes) -> int:
    """Wrap each V3 node that has a report output; returns how many."""
    done = 0
    for cls in classes:
        try:
            if cls.__dict__.get("_mmx_notices"):
                continue
            slots = _report_slots(cls.define_schema())
            if not slots:
                continue
            run, schema_of = cls.execute.__func__, cls.define_schema.__func__
            if inspect.iscoroutinefunction(run):
                async def execute(c, *a, _run=run, _slots=slots, **k):
                    return _with_notices(await _run(c, *a, **k), _slots)
            else:
                def execute(c, *a, _run=run, _slots=slots, **k):
                    return _with_notices(_run(c, *a, **k), _slots)

            def define_schema(c, _of=schema_of):
                s = _of(c)
                if not s.is_output_node:                          # core sends the text again when the node is cached
                    s.has_intermediate_output = True              # (an output node gets that anyway)
                return s
            cls.execute = classmethod(functools.wraps(run)(execute))
            cls.define_schema = classmethod(functools.wraps(schema_of)(define_schema))
            cls._mmx_notices = True
            done += 1
        except Exception as exc:  # noqa: BLE001 - a notice must never cost a node
            _LOG.warning("no on-node warnings for %s: %s", getattr(cls, "__name__", cls), exc)
    return done
