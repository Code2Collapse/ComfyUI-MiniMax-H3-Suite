"""An H3 prompt as its sections (ours): cut it up without losing a letter, compare two, put one together from parts."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from itertools import accumulate
from typing import Any

from .audit import BASE_SECTIONS, REFERENCE_SECTIONS

NAMES = tuple(dict.fromkeys(("integrated_multimodal_description", *REFERENCE_SECTIONS, *BASE_SECTIONS)))
OPENING = "opening"                             # what stands before the first section
MOST_CELLS = 200_000_000                        # 25 MB for _common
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


class _TooMuch(Exception):
    pass


class _Matcher(difflib.SequenceMatcher):
    """difflib with a limit on its work: a text that repeats a word makes it take cubic time."""
    def __init__(self, x: list[str], y: list[str], junk: bool):
        super().__init__(None, x, y, junk)
        self.left = 4_000_000                               # steps; about a third of a second
        self.steps = [0, *accumulate(1 + len(self.b2j.get(w, ())) for w in x)]

    def find_longest_match(self, alo=0, ahi=None, blo=0, bhi=None):
        self.left -= self.steps[len(self.a) if ahi is None else ahi] - self.steps[alo]
        if self.left < 0:
            raise _TooMuch
        return super().find_longest_match(alo, ahi, blo, bhi)


def _opcodes(x: list[str], y: list[str]) -> list[tuple[str, int, int, int, int]]:
    for junk in (False, True):
        try:
            return _Matcher(x, y, junk).get_opcodes()
        except _TooMuch:
            if not junk and len(x) * len(y) <= MOST_CELLS:
                return _common(x, y)
    a, b = 0, 0                                             # very long and very repetitive: one change in the middle
    while a < min(len(x), len(y)) and x[a] == y[a]:
        a += 1
    while b < min(len(x), len(y)) - a and x[-1 - b] == y[-1 - b]:
        b += 1
    i, j = len(x) - b, len(y) - b
    return [("equal", 0, a, 0, a), ("replace", a, i, a, j), ("equal", i, len(x), j, len(y))]


def _common(x: list[str], y: list[str]) -> list[tuple[str, int, int, int, int]]:
    """Opcodes of a longest common subsequence. One row of the table is one whole number, so the time hardly grows."""
    at: dict[str, int] = {}
    for j, w in enumerate(y):
        at[w] = at.get(w, 0) | 1 << j
    full = (1 << len(y)) - 1
    rows = [full]                                           # bit j is 0 where the row's length grows at j
    for w in x:
        v = rows[-1]
        u = v & at.get(w, 0)
        rows.append((v + u | v - u) & full)
    i, j, pairs = len(x), len(y), []
    while i and j:
        if rows[i] >> j - 1 & 1:
            j -= 1
        elif not rows[i - 1] >> j - 1 & 1:
            i -= 1
        else:
            i, j = i - 1, j - 1
            pairs.append((i, j))
    out, i, j = [], 0, 0
    for a, b in [*reversed(pairs), (len(x), len(y))]:
        if (a, b) != (i, j) or not out:
            out.append(("replace", i, a, j, b))
        if a < len(x) and b < len(y):
            out.append(("equal", a, a + 1, b, b + 1))
        i, j = a + 1, b + 1
    return out


def words(a: str, b: str) -> list[dict[str, str]]:
    """[{op, text}]: same + del gives a, same + add gives b, letter for letter."""
    x, y = _WORD.findall(a), _WORD.findall(b)
    out: list[dict[str, str]] = []

    def put(op: str, pieces: list[str]) -> None:
        if pieces and out and out[-1]["op"] == op:
            out[-1]["text"] += "".join(pieces)
        elif pieces:
            out.append({"op": op, "text": "".join(pieces)})
    for op, i1, i2, j1, j2 in _opcodes(x, y):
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
