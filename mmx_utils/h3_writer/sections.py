"""An H3 prompt as its sections (ours): cut it up without losing a letter, compare two, put one together from parts."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Any

from .audit import BASE_SECTIONS, REFERENCE_SECTIONS

NAMES = tuple(dict.fromkeys(("integrated_multimodal_description", *REFERENCE_SECTIONS, *BASE_SECTIONS)))
OPENING = "opening"                             # what stands before the first section
ORDER = {n: i for i, n in enumerate((OPENING, *NAMES))}
_HEAD = re.compile(rf"(?im)^[ \t]*({'|'.join(NAMES)})[ \t]*:[ \t]*\n?")
_WORD = re.compile(r"\s+|(?:<\s*\w+\s+\d+\s*>|\[[^\]\n]{1,40}\]|[\w'’-]+|[^\w\s])[^\S\n]*\n?")


@dataclass(frozen=True)
class Part:
    name: str
    start: int                                  # of the line with the name
    body: int                                   # where its text starts
    end: int                                    # where the next section starts


def split(text: str) -> list[Part]:
    """The sections in the order of the text. A name that comes twice counts once, like in the format audit."""
    heads, seen = [], set()
    for m in _HEAD.finditer(text):
        if m[1].lower() not in seen:
            seen.add(m[1].lower())
            heads.append(m)
    ends = [m.start() for m in heads[1:]] + [len(text)]
    return [Part(m[1].lower(), m.start(), m.end(), end) for m, end in zip(heads, ends)]


def bodies(text: str) -> dict[str, str]:
    """{section: its text}; "opening" only when there is one."""
    parts = split(text)
    opening = text[:parts[0].start] if parts else text
    out = {OPENING: opening.strip()} if opening.strip() else {}
    return {**out, **{p.name: text[p.body:p.end].strip() for p in parts}}


def words(a: str, b: str) -> list[dict[str, str]]:
    """[{op, text}]: same + del gives a, same + add gives b, letter for letter."""
    x, y = _WORD.findall(a), _WORD.findall(b)
    out: list[dict[str, str]] = []

    def put(op: str, pieces: list[str]) -> None:
        if pieces:
            out.append({"op": op, "text": "".join(pieces)})
    # without autojunk the time grows with the product of the lengths
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, x, y, len(x) * len(y) > 4_000_000).get_opcodes():
        if op == "equal":
            put("same", x[i1:i2])
        else:
            put("del", x[i1:i2])
            put("add", y[j1:j2])
    return out


def compare(a: str, b: str) -> dict[str, Any]:
    x, y = bodies(a), bodies(b)
    both = [n for n in x if n in y]
    places = {n: i for i, n in enumerate(n for n in y if n in x)}
    rows, added, removed = [], 0, 0
    for name in sorted({*x, *y}, key=ORDER.__getitem__):
        old, new = x.get(name), y.get(name)
        state = "added" if old is None else "removed" if new is None else "same" if old == new else "changed"
        diff = [] if state == "same" else words(old or "", new or "")
        added += sum(len(w["text"].split()) for w in diff if w["op"] == "add")
        removed += sum(len(w["text"].split()) for w in diff if w["op"] == "del")
        rows.append({"name": name, "state": state, "a": old or "", "b": new or "",
                     "moved": name in places and both.index(name) != places[name], "words": diff})
    return {"same": a.strip() == b.strip(), "sections": rows,
            "counts": {"added": added, "removed": removed, "sections_changed": sum(r["state"] != "same" for r in rows)}}


def place_for(text: str, name: str) -> int:
    """Where a missing section belongs: before the first one that comes after it in the official order."""
    return next((p.start for p in split(text) if ORDER[p.name] > ORDER[name]), len(text))


def put(text: str, name: str, body: str) -> str:
    """text with the body of one section replaced, or the section added at its official place."""
    parts = split(text)
    body = body.strip()
    if name == OPENING:
        rest = text[parts[0].start:] if parts else ""
        return "\n\n".join(filter(None, (body, rest)))
    for p in parts:
        if p.name == name:
            old = text[p.body:p.end]
            lead = old[:len(old) - len(old.lstrip())]
            return text[:p.body] + lead + body + old[len(old.rstrip()):] + text[p.end:] if old.strip() else \
                text[:p.body] + body + "\n\n" + text[p.end:]
    at = place_for(text, name)
    return text[:at] + section_text(text, at, name, body) + text[at:]


def section_text(text: str, at: int, name: str, body: str) -> str:
    """A whole new section to insert at ``at``, with one empty line around it."""
    before = "" if at == 0 or text[:at].endswith("\n\n") else "\n" if text[:at].endswith("\n") else "\n\n"
    return f"{before}{name}:{chr(10) if chr(10) in body else ' '}{body}" + ("\n\n" if at < len(text) else "")
