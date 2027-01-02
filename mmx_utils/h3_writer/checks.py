"""Live checks beside the prompt text (ours): findings with their place and an exact, tried fix. No model, no disk.

    check(text, mode, ...) -> {"findings": [...], "notes": [...], "counts": {...}}

_find lists what is wrong, with the fixes worth trying. check then tries them: a fix is offered only when this finding is
gone after it and nothing new came. The rules are those of the format audit (audit.py) and the lip guide (lip_guide.py),
plus the lessons of real renders: words for teeth, a fixed mouth pose and wet or hairy detail words.
"""

from __future__ import annotations

import re
import time
import zlib
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from . import lip_guide as LG
from . import sections as SE
from . import template
from .audit import (AUDIO_MARKERS, BASE_SECTIONS, INTERNAL_VIDEO_REPRESENTATION, REFERENCE_SECTIONS, VISIBLE_MARKERS,
                    audit_prompt)
from .media import Reference
from .modes import Mode, WriterError, mode_for, task_label

Edit = tuple[int, int, str]                     # start, end, new text
ERROR, WARNING, HINT = "error", "warning", "hint"
MOST = 100                                      # findings in one reply
LONGEST = 40_000                                # characters; an H3 prompt has 2000 to 5000
TRY_SECONDS = 0.25                              # for trying fixes; a normal prompt needs about a tenth of it
_TAG = re.compile(r"<\s*(Missing\s+)?(Picture|Video|Audio)\s*(\d+)\s*>", re.I)
CANONICAL = re.compile(r"<(?:Picture|Video|Audio) [1-9]\d?>")
_SUBJECT = re.compile(r"<\s*Subject\s*(\d+)\s*>", re.I)
_LABEL_LINE = re.compile(r"(?im)^[ \t\-*`]*(<\s*(Subject|Picture|Video|Audio)\s+(\d+)\s*>).*$")
_SPEECH = re.compile(r'(?is)<d>.*?</d>|"[^"\n]*"|\u201c[^\u201d\n]*\u201d')
_PLAIN = {"Picture": "the picture", "Video": "the video", "Audio": "the sound"}
_SOUND = ("overall_soundscape", "non_diegetic_music")


@dataclass
class Ask:
    """What the checks may know besides the text."""
    mode: Mode
    seconds: float | None = None
    tags: list[str] | None = None               # the connected references; None = not known
    lips: bool = False
    brief: str = ""
    teeth: bool | None = None                   # False: the frames show no teeth


@dataclass
class Found:
    rule: str
    severity: str
    item: str                                   # what it is about: two findings with the same rule and item are the same one
    spans: list[tuple[int, int]]
    message: str
    tries: list[tuple[str, list[Edit]]] = field(default_factory=list)
    refine: str = ""


def apply(text: str, edits: Iterable[Any]) -> str:
    """The text with the edits done, from the last to the first."""
    for e in sorted(((e["start"], e["end"], e["text"]) if isinstance(e, dict) else tuple(e) for e in edits), reverse=True):
        text = text[:e[0]] + e[2] + text[e[1]:]
    return text


def check(text: str, ask: Ask, trigger_line: str = "") -> dict[str, Any]:
    notes: list[str] = []
    if not text.strip():
        return _reply([], notes, 0.0)
    if text.lstrip().startswith("{"):
        return _reply([], ["The text is JSON, so it is not checked. Write it as text to see the checks."], 0.0)
    low = text.lower()
    if len(text) > LONGEST or low.count("<d>") > low.count("</d>") + 20:        # the speech search would take seconds
        return _reply([], [f"The text is too long to check ({LONGEST} characters at most)." if len(text) > LONGEST else
                           "Many <d> have no </d>, so the text is not checked. Close them."], 0.0)
    if ask.tags is None:
        notes.append("No references are prepared, so the Picture, Video and Audio tags are not checked.")
    t0 = time.perf_counter()
    skip = _trigger_length(text, trigger_line)
    body = text[skip:]
    found = _find(body, ask)
    once = time.perf_counter() - t0                         # trying a fix costs as much again
    was = Counter((f.rule, f.item) for f in found)
    if len(found) > MOST:
        notes.append(f"{len(found)} places were found. The first {MOST} are shown; correct them, then the rest follows.")
        del found[MOST:]
    fixes = [_first_good(body, ask, f, was) if time.perf_counter() - t0 + once < TRY_SECONDS else None for f in found]
    at = _utf16(text)
    rows, count = [], Counter()
    for f, fix in sorted(zip(found, fixes), key=lambda x: (x[0].spans[0], x[0].rule)):
        (a, b), *more = [(at(x + skip), at(y + skip)) for x, y in f.spans]
        key = f"{f.rule}-{zlib.crc32(f.item.encode('utf-8', 'replace')):08x}"
        rows.append({
            "id": f"{key}-{count[key]}", "rule": f.rule, "severity": f.severity, "start": a, "end": b,
            "more": [list(s) for s in more], "quote": body[slice(*f.spans[0])][:200], "message": f.message,
            "fix": fix and {"label": fix[0], "edits": [{"start": at(x + skip), "end": at(y + skip), "text": new}
                                                       for x, y, new in sorted(fix[1])]},
            "refine": "" if fix else f.refine or f.message})
        count[key] += 1
    return _reply(rows, notes, (time.perf_counter() - t0) * 1000)


def _reply(rows: list[dict], notes: list[str], ms: float) -> dict[str, Any]:
    return {"ms": round(ms, 1), "notes": notes, "findings": rows,
            "counts": {s: sum(r["severity"] == s for r in rows) for s in (ERROR, WARNING, HINT)}}


def _trigger_length(text: str, trigger_line: str) -> int:
    """The LoRA trigger is added after writing and is no part of the H3 form."""
    line, first = " ".join(trigger_line.split()), re.match(r"\s*(\S[^\n]*)\n\s*", text)
    return first.end() if line and first and first[1].strip() == line else 0


def _utf16(text: str) -> Callable[[int], int]:
    """Places as JavaScript counts them."""
    far = [i for i, c in enumerate(text) if ord(c) > 0xFFFF]
    if not far:
        return lambda i: i
    return lambda i: i + bisect_left(far, i)


def _first_good(text: str, ask: Ask, f: Found, was: Counter) -> tuple[str, list[Edit]] | None:
    key = (f.rule, f.item)
    for label, edits in f.tries:
        new = apply(text, edits)
        now = Counter((g.rule, g.item) for g in _find(new, ask, tries=False)) if new.strip() else was
        if now[key] < was[key] and now <= was:
            return label, edits
    return None


# -- cutting and mending text ---------------------------------------------------------------------------------------
def _quiet(text: str) -> str:
    """The same length, with speech and quoted text blanked out."""
    return _SPEECH.sub(lambda m: "\x01" * len(m[0]), text)


def _sentences(text: str, a: int, b: int) -> list[tuple[int, int]]:
    """Spans of the sentences in text[a:b], without the spaces around them."""
    out, at = [], a
    for m in [*re.finditer(r"(?<=[.!?;])\s+|\n+", text[a:b])] + [None]:
        end = b if m is None else a + m.start()
        x = at + len(text[at:end]) - len(text[at:end].lstrip())
        y = at + len(text[at:end].rstrip())
        if y > x:
            out.append((x, y))
        at = b if m is None else a + m.end()
    return out


def _around(spans: list[tuple[int, int]], at: int) -> tuple[int, int]:
    return next(((a, b) for a, b in spans if a <= at < b), (at, at))


def _without_sentence(text: str, a: int, b: int) -> list[Edit]:
    """Take one sentence out, but leave a [Shot N], [label] or "<Subject 1> (..): marker -" in front of it."""
    lead = re.match(r"\s*(?:\[[^\]\n]+\]\s*|[a-z_]+:\s*)+", text[a:b])
    a += lead.end() if lead else 0
    while b < len(text) and text[b] == " ":
        b += 1
    if b >= len(text) or text[b] == "\n":                   # the last one of its line: take the space before it
        while a and text[a - 1] == " " and not re.search(r"[:\]] $", text[max(0, a - 2):a]):
            a -= 1
    return [(a, b, "")]


_ITEM_END = re.compile(r"\s*(?:[,.;:!?\n]|$|\band\b|\bor\b|\bbut\b)", re.I)


def _without_item(text: str, a: int, b: int) -> list[Edit] | None:
    """Take one item out of a list: "pores and fine short hairs." -> "pores.", "tone, fine creases, pores" -> "tone, pores".
    None when it is no list item."""
    end = _ITEM_END.match(text, b)
    if not end:
        return None
    left = text[max(0, a - 12):a]
    if m := re.search(r"(,?\s+(?:and|or)|,)\s+$", left):
        return [(a - len(m[0]), b, "")]
    if m := re.search(r"(?:\s+(?:with|has|have|showing|plus))\s+$", left, re.I):
        more = re.match(r"(?:\s*,\s*(?:and\s+)?|\s+and\s+)(?=\S)", text[b:])
        if more:                                            # "with X and Y": only X goes
            return [(a, b + more.end(), "")]
        if m[0].strip().lower() in ("with", "showing", "plus"):
            return [(a - len(m[0]), b, "")]
    return None


def _with_article(text: str, x: int, y: int, new: str) -> Edit:
    """The edit, with an "a" or "an" in front of it that fits the next word: "an open mouth" -> "a mouth"."""
    m = re.search(r"\b(a|an|A|An) $", text[max(0, x - 3):x])
    after = (new + text[y:y + 2]).lstrip()
    if m is None or not after[:1].isalnum():
        return x, y, new
    return x - len(m[0]), y, f"{m[1][0]}{'n' if after[0].lower() in 'aeiou8' else ''} {new}"


# what may go with the words: the rest of a sentence that says nothing of its own
_SAYS_NOTHING = re.compile(
    r"(?i)\[[^\]\n]*\]|[a-z_]+:|\b(?:he|she|it|they|there|this|that|his|her|its|their|the|an?|has|have|had|is|are|was|with|"
    r"and|in|on|of|shows?|showing|sheet|video|picture|image|frames?|mouth|lips?|jaws?|muzzle|visible|seen|very|all|some)\b|[\W_]+")


def _cut(text: str, a: int, b: int, spans: list[tuple[int, int]], about: bool = False) -> list[tuple[str, list[Edit]]]:
    """The ways to take words out and nothing else, the smaller one first. about: the whole sentence is about them."""
    item = _without_item(text, a, b)
    out = [(f"Take out '{_short(text[a:b])}'", item)] if item else []
    x, y = _around(spans, a)
    if y > x and (about or not _SAYS_NOTHING.sub("", text[x:a] + "\n" + text[b:y])):
        out.append(("Take out this sentence", _without_sentence(text, x, y)))
    return out


def _short(text: str, most: int = 40) -> str:
    text = " ".join(text.split())
    return text if len(text) <= most else text[:most - 3].rstrip() + "..."


def _insert_line(text: str, p: SE.Part, line: str) -> Edit:
    """A new last line of a section."""
    at = p.body + len(text[p.body:p.end].rstrip())
    return (at, at, ("\n" if at > p.body else "") + line)


def _insert_sentence(text: str, p: SE.Part, sentence: str) -> Edit:
    at = p.body + len(text[p.body:p.end].rstrip())
    return (at, at, (" " if at > p.body else "") + sentence)


# -- the checks -----------------------------------------------------------------------------------------------------
def _find(text: str, ask: Ask, tries: bool = True) -> list[Found]:
    """tries False: only what is wrong (used to try a fix)."""
    c = _Checker(text, ask, tries)
    c.tags()
    c.form()
    c.times()
    c.mouth()
    c.specks()
    return c.out


class _Checker:
    def __init__(self, text: str, ask: Ask, tries: bool):
        self.text, self.ask, self.tries, self.out = text, ask, tries, []
        self.parts = SE.split(text)
        self.at = {p.name: p for p in self.parts}
        self.quiet = _quiet(text)
        self.reference = ask.mode.guide == "reference"
        self.spans = [s for a, b in self._blocks() for s in _sentences(text, a, b)]
        self.audit = audit_prompt(text, ask.mode.key, ask.seconds, brief=ask.brief, lip_guide=ask.lips)

    def _blocks(self) -> list[tuple[int, int]]:
        first = self.parts[0].start if self.parts else len(self.text)
        return [(0, first)] + [(p.body, p.end) for p in self.parts]

    def add(self, rule: str, severity: str, item: str, spans: list[tuple[int, int]], message: str,
            tries: Callable[[], list] | None = None, refine: str = "") -> None:
        self.out.append(Found(rule, severity, item, spans, message, tries() if tries and self.tries and len(self.out) < MOST else [],
                              refine))

    def body(self, name: str) -> str:
        p = self.at.get(name)
        return self.text[p.body:p.end] if p else ""

    def end_of(self, name: str) -> list[tuple[int, int]]:
        """A place at the end of a section, or of the text."""
        p = self.at.get(name)
        at = p.body + len(self.text[p.body:p.end].rstrip()) if p else len(self.text)
        return [(at, at)]

    def part_at(self, at: int) -> str:
        return next((p.name for p in self.parts if p.start <= at < p.end), SE.OPENING)

    # -- tags -------------------------------------------------------------------------------------------------------
    def tags(self) -> None:
        here: dict[str, list[tuple[int, int]]] = {}
        loose: dict[str, list[tuple[int, int]]] = {}
        known = self.ask.tags
        for m in _TAG.finditer(self.text):
            tag = f"<{m[2].title()} {int(m[3])}>"
            lost = bool(m[1]) or known is not None and tag not in known
            here.setdefault(tag, [])
            if lost:
                here[tag].append(m.span())
            elif m[0] != tag:
                loose.setdefault(tag, []).append(m.span())
        for tag, spans in here.items():
            if spans:
                self._unknown_tag(tag, spans)
        subjects = self._subjects(loose)
        for tag, spans in loose.items():
            self.add("tag_form", WARNING, tag, spans, f"This tag is not written the way H3 reads it. Write {tag}.",
                     lambda: [(f"Write {tag}", [(a, b, tag) for a, b in spans])])
        if self.reference:
            for tag in known or []:
                if tag not in here:
                    self._unused_tag(tag)
            self._unused_subjects(subjects)

    def _unknown_tag(self, tag: str, spans: list[tuple[int, int]]) -> None:
        kind, n = tag[1:-1].split()
        same = [int(t[1:-1].split()[1]) for t in self.ask.tags or [] if t.startswith(f"<{kind} ")]
        near = f"<{kind} {max((i for i in same if i <= int(n)), default=min(same))}>" if same else ""
        word = _PLAIN[kind]

        def tries() -> list:
            out = [(f"Use {near}", [(a, b, near) for a, b in spans])] if near else []
            lines = self._label_lines(spans)
            plain = [(a, b, word) for a, b in spans if not any(x <= a < y for x, y in lines)]
            return [*out, (f"Write '{word}' instead", plain + [(x, y, "") for x, y in lines]),
                    (f"Write '{word}' instead", [(a, b, word) for a, b in spans])]
        self.add("tag_unknown", ERROR, tag, spans, f"{tag} is not connected, so H3 cannot use it. "
                 + (f"Use {near}, or connect it." if near else "Take it out, or connect it."), tries,
                 f"Do not use {tag}; it does not exist.")

    def _label_lines(self, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """The whole lines (with their line break) that are about one of these labels."""
        return [(m.start(), min(len(self.text), m.end() + 1)) for m in _LABEL_LINE.finditer(self.text) if m.span(1) in spans]

    def _unused_tag(self, tag: str) -> None:
        p = self.at.get("subject_definitions")
        line = f"{tag} is a reference for the target video."
        other = self.at.get("detailed_description") or self.at.get("summary")
        self.add("tag_unused", HINT if tag.startswith("<Audio") else WARNING, tag, self.end_of("subject_definitions"),
                 f"{tag} is connected, but the prompt never names it, so H3 uses it only weakly. Name it and say what it is for.",
                 lambda: [(f"Name {tag}", [_insert_line(self.text, p, line) if p else
                                           _insert_sentence(self.text, other, line)])] if p or other else [],
                 f"Use {tag} and say what it is for.")

    def _subjects(self, loose: dict) -> dict[str, tuple[int, int]]:
        """Report undefined subjects; {defined subject: its first place}."""
        where: dict[str, list[tuple[int, int]]] = {}
        for m in _SUBJECT.finditer(self.text):
            tag = f"<Subject {int(m[1])}>"
            where.setdefault(tag, []).append(m.span())
            if m[0] != tag:
                loose.setdefault(tag, []).append(m.span())
        p = self.at.get("subject_definitions")
        defined = {t: next(s for s in spans if p.body <= s[0] < p.end) for t, spans in where.items()
                   if p and any(p.body <= s[0] < p.end for s in spans)}
        if p or not self.reference:                         # without the section, section_missing says it all
            for tag in where.keys() - defined.keys():
                self._unknown_subject(tag, where[tag], sorted(defined), p)
                loose.pop(tag, None)
        self.where = where
        return defined

    def _unknown_subject(self, tag: str, spans: list[tuple[int, int]], defined: list[str], p: SE.Part | None) -> None:
        def tries() -> list:
            out = [(f"Use {defined[0]}", [(a, b, defined[0]) for a, b in spans])] if len(defined) == 1 else []
            if p:
                out.append((f"Define {tag}", [_insert_line(self.text, p, f"{tag} is a subject of the target video.")]))
            return [*out, ("Write 'the subject' instead", [(a, b, "the subject") for a, b in spans])]
        self.add("subject_unknown", ERROR, tag, spans, f"{tag} is used, but nothing says who it is. "
                 + ("Define it in subject_definitions, or use a defined one." if p else "Write plain words instead."), tries,
                 f"Define {tag} in subject_definitions, or do not use it.")

    def _unused_subjects(self, defined: dict[str, tuple[int, int]]) -> None:
        p, r = self.at.get("subject_definitions"), self.at.get("retention_analysis")
        if not re.search(r"\w", self.body("retention_analysis")):       # the missing section is the reason
            return
        for tag, span in defined.items():
            if any(not p.body <= a < p.end for a, _ in self.where[tag]):
                continue
            marker = "attribute_transfer" if self.ask.lips else "fully_preserved"
            self.add("subject_unused", HINT, tag, [span], f"{tag} is defined, but the prompt never uses it. Say what happens "
                     "with it.", lambda: [(f"Use {tag} in retention_analysis", [_insert_line(
                         self.text, r, f"{tag} ([Shot 1]): {marker} - used as defined.")])],
                     f"Say in [Shot 1] what {tag} does.")

    # -- the H3 form ------------------------------------------------------------------------------------------------
    def form(self) -> None:
        a, text = self.audit, self.text
        names = REFERENCE_SECTIONS if self.reference else BASE_SECTIONS
        for name in names:
            p = self.at.get(name)
            if p and re.search(r"\w", text[p.body:p.end]):
                continue
            spans = [(p.start, p.start + len(name))] if p else [(SE.place_for(text, name),) * 2]
            self.add("section_empty" if p else "section_missing", ERROR, name, spans,
                     f"The section {name} is {'empty' if p else 'missing'}. H3 needs it. Fill it in.",
                     lambda: [(f"Add {name}" if not p else f"Fill {name}", [e]) for e in self._fill(name, p)],
                     f"Add the section {name} and keep everything else.")
        order = [p.name for p in self.parts if p.name in names]
        if order != sorted(order, key=names.index):
            self.add("section_order", ERROR, "", [(self.parts[0].start, self.parts[0].start + len(self.parts[0].name))],
                     f"The sections are in the wrong order. H3 needs: {', '.join(names)}.",
                     lambda: [("Put them in order", self._ordered())])
        self._opening(a)
        if a.get("missing_task_label") and re.search(r"\w", self.body("summary")):
            p = self.at["summary"]
            at = p.body + len(self.body("summary")) - len(self.body("summary").lstrip())
            label = task_label(self.ask.mode.key, False, "<Audio " in text)
            self.add("task_label", ERROR, "", [(at, at)], f"The summary does not start with its task in brackets. Add {label}.",
                     lambda: [(f"Add {label}", [(at, at, label + " ")])])
        self._shot_marker(a)
        if a.get("missing_dialogue_source"):
            spoken = [m.start() for m in re.finditer(r"(?i)<d>", text)]
            self.add("speaker_id", ERROR, "", [(i, i + 3) for i in spoken], "The spoken words have no speaker. Put (S1) before "
                     "them.", lambda: [("Add (S1)", [(i, i, "(S1) ") for i in spoken])])
        for m in INTERNAL_VIDEO_REPRESENTATION.finditer(text):
            self.add("sheet_words", ERROR, m[0].lower(), [m.span()], f"'{m[0]}' talks about how the video was shown to the "
                     "prompt model. H3 does not know that. Take it out.", lambda: _cut(text, *m.span(), self.spans))
        if self.reference:
            self._retention(a)
            self._replacement(a)

    def _opening(self, a: dict) -> None:
        line = re.match(r"\s*[^\n]*(?:\n\s*)?", self.text)
        if a.get("missing_instruction_line"):
            first = self._template("")
            first = first[:first.index("\n\n")] if first and "\n\n" in first else ""
            self.add("opening_line", ERROR, "", [(0, 0)], f"{self.ask.mode.key} needs its alignment line at the top. Add it.",
                     lambda: [("Add the line", [(0, 0, first + "\n\n")])] if first and self.ask.seconds else [],
                     f"Start with the alignment line of {self.ask.mode.key}.")
        if a.get("unexpected_instruction_line"):
            self.add("opening_line", ERROR, "", [(0, len(line[0].rstrip()))], "T2VA has no pictures, so it has no alignment "
                     "line. Take the first line out.", lambda: [("Take the line out", [(0, line.end(), "")])])

    def _shot_marker(self, a: dict) -> None:
        name = "detailed_description" if self.reference else "integrated_multimodal_description"
        if not a.get("missing_shot_marker") or not re.search(r"\w", self.body(name)):
            return
        p, body = self.at[name], self.body(name)
        at = p.body + len(body) - len(body.lstrip())
        later = re.search(r"\[Shot\s+1\]\s*", body, re.I)

        def tries() -> list:
            put = [(at, at, "[Shot 1] ")]
            if not later:
                return [("Add [Shot 1]", put)]
            x, y = p.body + later.start(), p.body + later.end()
            return [("Put [Shot 1] on its own line", [(x, x, "\n")])] * self.reference + [
                ("Move [Shot 1] to the start", put + [(x, y, "")])]
        self.add("shot_marker", ERROR, "", [(at, at)], f"{name} does not start with [Shot 1]. Add it.", tries)

    def _ordered(self) -> list[Edit]:
        blocks = sorted(self.parts, key=lambda p: SE.ORDER[p.name])
        new = "\n\n".join(self.text[p.start:p.end].strip() for p in blocks)
        end = self.parts[-1].start + len(self.text[self.parts[-1].start:].rstrip())
        return [(self.parts[0].start, end, new)]

    def _template(self, default_brief: str) -> str:
        """The offline text for this request, to fill a hole with. '' when it cannot be written."""
        refs = [Reference({"Picture": "image"}.get(k := t[1:-1].split()[0], k.lower()), t, "connected")
                for t in self.ask.tags or []]
        try:
            return template.write(self.ask.mode, self.ask.brief.strip() or default_brief or "The scene plays.",
                                  self.ask.seconds or 5.0, refs, self.ask.lips)
        except (WriterError, IndexError):                   # no picture for a replacement, an empty brief
            return ""

    def _fill(self, name: str, p: SE.Part | None) -> list[Edit]:
        """New text for a missing or empty section, best first."""
        ours = SE.bodies(self._template(""))
        defined = [t for t in self.where if "subject_definitions" in self.at and t in self.body("subject_definitions")]
        texts = [ours.get(name, "")]
        if name == "non_diegetic_music":
            texts = ["N/A"]
        elif name == "subject_definitions":
            have = [t for t in self.where if t not in texts[0]]
            texts = ["\n".join(filter(None, [texts[0], *(f"{t} is a subject of the target video." for t in have)])),
                     "\n".join([f"{t} is a subject of the target video." for t in self.where]
                               + [f"{t} is a reference for the target video." for t in self.ask.tags or []])]
        elif name == "retention_analysis":
            texts.append("\n".join(
                [f"{t} ([Shot 1]): {'attribute_transfer' if self.ask.lips else 'fully_preserved'} - used as defined."
                 for t in defined]
                + [f"{t}: {'reference' if t.startswith('<Audio') else 'partially_preserved'} - used as the brief says."
                   for t in self.ask.tags or [] if not t.startswith("<Picture")]))
        elif name == "summary":
            edited = "The target video is an edited version of <Video 1>. " if self.ask.mode.needs_video else ""
            texts.append(f"{task_label(self.ask.mode.key, False, '<Audio ' in self.text)} {edited}"
                         f"{' '.join(self.ask.brief.split()) or 'The target video follows the description below.'}")
        elif name in ("detailed_description", "integrated_multimodal_description") and not self.ask.brief.strip():
            return []                                       # only the user knows what happens
        out = []
        for body in filter(str.strip, texts):
            if p:
                gap = "\n\n" if p.end < len(self.text) else ""
                out.append((p.body, p.end, ("" if self.text[:p.body].endswith(("\n", " ")) else " ") + body + gap))
            else:
                at = SE.place_for(self.text, name)
                out.append((at, at, SE.section_text(self.text, at, name, body)))
        return out

    def _retention(self, a: dict) -> None:
        p = self.at.get("retention_analysis")
        if p is None or not re.search(r"\w", self.body("retention_analysis")):
            return
        if a["retention_without_labels"]:
            self.add("retention_marker", ERROR, "", self.end_of("retention_analysis"), "retention_analysis has no line that "
                     "starts with a tag. Add one line for each, like '<Video 1>: partially_preserved - what is kept'.",
                     lambda: [("Add the lines", [(at, at, "\n" + e[2].strip())]) for at, _ in self.end_of("retention_analysis")
                              for e in self._fill("retention_analysis", p)],
                     "Write retention_analysis as one line per tag: tag, marker, reason.")
        for tag in a["bad_retention_lines"]:
            m = next((m for m in _LABEL_LINE.finditer(self.text, p.body, p.end)
                      if f"<{m[2].title()} {int(m[3])}>" == tag), None)
            if m is None:
                continue
            marker = ("reference" if m[2].lower() == "audio" else "partially_preserved" if m[2].lower() == "video" else
                      "attribute_transfer" if self.ask.lips else "fully_preserved")
            allowed = AUDIO_MARKERS if m[2].lower() == "audio" else VISIBLE_MARKERS
            a1 = m.end(1)
            paren = re.match(r"\s*\([^()\n]*(?:\([^()\n]*\)[^()\n]*)*\)", self.text[a1:m.end()])
            a2 = a1 + (paren.end() if paren else 0)
            colon = re.match(r"[ \t]*:[ \t]*", self.text[a2:m.end()])
            put = (a2, a2 + colon.end(), f": {marker} - ") if colon else (a2, a2, f": {marker} -" if a2 < m.end() else
                                                                          f": {marker} - used as defined.")
            self.add("retention_marker", ERROR, tag, [m.span(1)], f"The line of {tag} in retention_analysis does not say how much "
                     f"is kept. Put one of these after the colon: {', '.join(allowed)}.",
                     lambda: [(f"Add {marker}", [put])])

    def _replacement(self, a: dict) -> None:
        text, mode = self.text, self.ask.mode.key
        if mode != "Replacement":
            return
        defs = self.at.get("subject_definitions")
        if a["missing_subject_definition"] and re.search(r"\w", self.body("subject_definitions")):
            pictures = [t for t in self.ask.tags or [] if t.startswith("<Picture")] or ["<Picture 1>"]
            r = self.at.get("retention_analysis")
            line = f"<Subject 1> is the replacement shown in {template._and(pictures)}: its anatomy, shape and surface look."
            keep = f"<Subject 1> ([Shot 1]): {'attribute_transfer' if self.ask.lips else 'fully_preserved'} - used as defined."
            self.add("subject_unknown", ERROR, "none", self.end_of("subject_definitions"), "Nothing says what the replacement is. "
                     "Define it as <Subject 1>.", lambda: [("Define <Subject 1>", [_insert_line(text, defs, line), *(
                         [_insert_line(text, r, keep)] if r else [])])], "Define the replacement as <Subject 1>.")
        for words in a["morph_wording"]:
            i = text.lower().find(words.lower())
            if i < 0:
                continue
            x, y = _around(self.spans, i)
            state = template._as_a_state(text[x:y])
            self.add("change_words", ERROR, words.lower(), [(i, i + len(words))], f"'{words}' shows the replacement happening on "
                     "screen. Say what is there from the first frame.", lambda: [("Say it as a state", [(x, y, state)])]
                     if state != text[x:y] else [], f"Do not say '{words}'. Say what is there from the first frame.")
        if a["missing_first_frame_lock"] and not (self.at.keys() & {"detailed_description"} and not
                                                  re.search(r"\w", self.body("detailed_description"))):
            p = self.at.get("detailed_description")
            shot = p and re.compile(r"\[Shot\s+1\][ \t]*", re.I).search(text, p.body, p.end)
            one = next(iter(sorted(t for t in self.where if t in self.body("subject_definitions"))), "")
            at = shot.end() if shot else self.end_of("detailed_description")[0][0]
            say = (f"{'' if shot and text[:at].endswith(' ') else ' '}On the first frame {one} is already fully in place, and "
                   f"stays so to the last frame. ")
            self.add("first_frame", ERROR, "", [(at, at)], "The prompt does not say that the replacement is there from the first "
                     "frame, so H3 may start on the original. Say it at the start of [Shot 1].",
                     lambda: [("Add the sentence", [(at, at, say)])] if one else [],
                     "Say at the start of [Shot 1] that the replacement is already fully in place on the first frame.")

    # -- times ------------------------------------------------------------------------------------------------------
    def times(self) -> None:
        limit, good = self.ask.seconds, []
        for m in _TIME.finditer(self.quiet):
            (a, b), said, (value, exact) = m.span(), m[0], _seconds(m[0])
            if "." not in said and said.split(":")[0].strip("0") and not self._shot_before(a):
                continue                                    # 16:9, half past ten: no time in the clip
            if exact or value is not None and limit is not None and value > limit + .001:
                good.append((a, b, value))
                continue
            self.add("time_form", ERROR, said, [(a, b)], f"'{said}' is not a time H3 reads. "
                     + ("Write MM:SS.mmm." if value is None else f"Write {_stamp(value)}."),
                     lambda: [(f"Write {_stamp(value)}", [(a, b, _stamp(value))])] if value is not None else [],
                     "Write every time as MM:SS.mmm.")
        if limit is not None:                               # "at 7.5s": no form H3 knows, but its value can be wrong
            first = self.parts[0].start if self.parts else 0
            good = sorted([*good, *((*m.span(1), float(m[2])) for m in _PLAIN_TIME.finditer(self.quiet, first))])
        for a, b, v, x, y, w in self._ranges(good):
            if w < v - .0005:
                self.add("time_order", ERROR, self.text[a:y], [(a, y)], f"This time ends at {_stamp(w)}, before it starts at "
                         f"{_stamp(v)}. Turn the two around.", lambda: [("Turn the two around", [
                             (a, b, self.text[x:y]), (x, y, self.text[a:b])])], "Write every time range from its start to its end.")
        shots = self._shots(good)
        if limit is not None:
            starts = {s["a"] for s in shots if s["n"] > 1}
            for a, b, value in good:
                if value > limit + .001 or value >= limit - .001 and a in starts:
                    self.add("time_outside", ERROR, self.text[a:b], [(a, b)], f"{self.text[a:b]} is "
                             f"{'after' if value > limit + .001 else 'at'} the end of the clip ({limit:g} seconds). Use an earlier "
                             "time.", lambda: self._earlier(good, a, b, a in starts),
                             f"Keep every time within {limit:g} seconds.")
        for s, t in zip(shots, shots[1:]):
            end = s["end"] if s["end"] is not None else s["start"]
            if t["start"] < end - .0005 or s["end"] is None and t["start"] <= end + .0005:
                self.add("shot_overlap", ERROR, t["name"], [(t["a"], t["b"])], f"{t['name']} starts at {_stamp(t['start'])}, before "
                         f"{s['name']} is over. Start it later.", lambda: self._later(shots, s, t, end),
                         "Give the shots times that follow one another.")

    def _shot_before(self, at: int) -> bool:
        return bool(re.search(r"\[Shot[^\]\n]*\]?[^\w\n]*(?:at\s+)?$", self.text[max(0, at - 30):at], re.I))

    def _ranges(self, good: list[tuple[int, int, float]]) -> list[tuple[int, int, float, int, int, float]]:
        return [(*s, *t) for s, t in zip(good, good[1:])
                if re.fullmatch(r"\s{0,4}(?:-|\u2013|\u2014|to|until)\s{0,4}", self.text[s[1]:t[0]])]

    def _shots(self, good: list[tuple[int, int, float]]) -> list[dict[str, Any]]:
        """Each shot with the time right behind its marker, else with its first range, and its end when it gives one."""
        out, ranges = [], self._ranges(good)
        marks = [*re.finditer(r"\[Shot\s+(\d+)", self.quiet, re.I)]
        for m, end in zip(marks, [*(n.start() for n in marks[1:]), len(self.text)]):
            i = bisect_left(good, (m.end(),))
            first = good[i] if i < len(good) and good[i][0] < end else None
            if first is None:
                continue
            inside = ranges[bisect_left(ranges, (m.end(),)):bisect_left(ranges, (end,))]
            if not re.fullmatch(r"[^\w\n]{0,20}(?:(?:at|from|starts? at)\s+)?", self.text[m.end():min(first[0], m.end() + 40)], re.I):
                if not inside:
                    continue
                first = inside[0][:3]
            a, b, value = first
            ends = [max(v, w) for _, _, v, _, _, w in inside]
            start = min(value, *(v for x, *_, v in inside if x == a)) if inside else value
            out.append({"n": int(m[1]), "name": f"[Shot {int(m[1])}]", "a": a, "b": b, "start": start,
                        "end": max(ends) if ends else None})
        return out

    def _earlier(self, good: list, a: int, b: int, is_start: bool) -> list:
        """The end of the clip for one time, or all times pressed together in step."""
        limit = self.ask.seconds
        out = [] if is_start else [(f"Write {_stamp(limit)}", [(a, b, _stamp(limit))])]
        most = max(v for *_, v in good)
        for share in (1.0, .8) if len(good) <= MOST else ():
            out.append(("Fit all times into the clip", [(x, y, _stamp(v * limit * share / most)) for x, y, v in good]))
        return out

    def _later(self, shots: list, s: dict, t: dict, end: float) -> list:
        later = [u["start"] for u in shots if u["start"] > end + .001]
        stop = min([*later, *([t["end"]] if t["end"] else []), *([self.ask.seconds] if self.ask.seconds else [end + 2])])
        places = [end] if s["end"] is not None else []
        return [(f"Start it at {_stamp(v)}", [(t["a"], t["b"], _stamp(v))]) for v in (*places, (end + stop) / 2)]

    # -- the mouth --------------------------------------------------------------------------------------------------
    def mouth(self) -> None:
        known = self.ask.tags
        video = self.ask.mode.key == "Replacement" and (known is None or "<Video 1>" in known)
        lips = self.ask.lips or video
        for a, b in self.spans:
            quiet = self.quiet[a:b]
            if not _MOUTHISH.search(quiet.lower()):                 # cheap: most sentences end here
                continue
            part = self.part_at(a)
            if part in _SOUND:
                continue
            with_video, denied = bool(LG._VIDEO.search(quiet)), bool(LG._NOT.search(quiet))
            if self.ask.teeth is False and not with_video:
                self._teeth(quiet, a)
            if not lips:
                continue
            for m in () if denied else LG._FROM_PICTURE.finditer(quiet):
                picture = LG._PICTURE.search(m[0])
                x, y = a + m.start() + picture.start(), a + m.start() + picture.end()
                self.add("lips_from_picture", ERROR, m[0].lower(), [(a + m.start(), a + m.end())], "The lips take their movement "
                         "from a picture here. A picture does not move. Take it from <Video 1>.",
                         lambda: [("Use <Video 1>", [(x, y, "<Video 1>")])],
                         "Take every lip movement from <Video 1>, never from a picture.")
            self._from_picture(quiet, a)
            self._ignored(quiet, a)
            self._pose(quiet, a, denied)
            if not with_video and not denied:
                self._expression(quiet, a, part)
        if self.ask.lips and self.reference:
            self._lip_rules()

    def _teeth(self, quiet: str, a: int) -> None:
        spans: list[list[int]] = []
        for m in _TEETH.finditer(quiet):
            if m[0].lower() == "canines" and not _MOUTH.search(quiet):
                continue                                    # a pack of canines
            if spans and re.fullmatch(r"[\s,]*(?:and\s+)?", quiet[spans[-1][1]:m.start()]):
                spans[-1][1] = m.end()                      # "strong teeth with long, pointed canines" is one wish
            else:
                spans.append([*m.span()])
        if not spans and not _TOOLS.search(quiet):
            for m in _BARE_TEETH.finditer(quiet):
                named = _PARTS_BEFORE.search(quiet[max(0, m.start() - 30):m.start()]) or _PARTS_AFTER.match(quiet, m.end())
                if re.match(r"(?i)\s+(?:(?:is|are|stays?|remains?)\s+)?(?:\w+ly\s+)?(?:hidden|covered)\b", quiet[m.end():m.end() + 40]):
                    continue
                if not named or _SEEN.search(quiet):        # "mouth, lips and teeth" only names the parts
                    spans.append([*m.span()])
                    break                                   # one wish in one sentence
        for i, j in spans:
            if LG._NOT.search(_PIECE.split(quiet[:i])[-1]):
                continue
            x, y = a + i, a + j
            self.add("teeth", WARNING, self.text[x:y].lower(), [(x, y)], f"'{_short(self.text[x:y])}' asks for teeth, but the "
                     "frames show none. H3 then opens the mouth. Take it out.", lambda: _cut(
                         self.text, x, y, self.spans, bool(_ABOUT_TEETH.fullmatch(quiet))),
                     "Do not ask for teeth. Teeth are visible only in the frames where they are visible in <Video 1>.")

    def _from_picture(self, quiet: str, a: int) -> None:
        for m in _LIKE_PICTURE.finditer(quiet):
            if LG._NOT.search(quiet[:m.end()]):
                continue
            x, y = a + m.start(1), a + m.end(1)
            self.add("lips_from_picture", ERROR, m[0].lower(), [(a + m.start(), a + m.end())], "The lips take their movement "
                     "from a picture here. A picture does not move. Take it from <Video 1>.",
                     lambda: [("Use <Video 1>", [(x, y, "<Video 1>")])],
                     "Take every lip movement from <Video 1>, never from a picture.")

    def _ignored(self, quiet: str, a: int) -> None:
        """An order not to follow the lips of <Video 1>."""
        for m in (*_IGNORE.finditer(quiet), *_NOT_LIKE_VIDEO.finditer(quiet), *_APART.finditer(quiet)):
            if m.re is _IGNORE and re.search(r"(?i)(?:\bnot|\bnever|n't)\s+$", quiet[max(0, m.start() - 8):m.start()]):
                continue
            said, edits = self.text[a + m.start():a + m.end()], []
            if m.re is not _APART:
                x, y = a + m.start(1), a + m.end(1)
                new = "follow" if m.re is _IGNORE else m[2] if "does" not in m[1].lower() else (
                    m[2] + ("es" if m[2].lower().endswith("ch") else "s"))
                edits = [("Follow <Video 1>", [(x, y, _as_written(self.text[x:y], new))])]
            self.add("lips_ignored", ERROR, said.lower(), [(a + m.start(), a + m.end())], "This tells H3 not to follow the lips of "
                     "<Video 1>. Let <Video 1> lead.", lambda: edits,
                     "Take every lip movement from <Video 1>. Take out the words that say otherwise.")

    def _pose(self, quiet: str, a: int, denied: bool) -> None:
        taken: list[tuple[int, int]] = []
        for m in sorted((*(() if denied else LG._POSE.finditer(quiet)), *_HELD.finditer(quiet)), key=lambda m: (m.start(), -m.end())):
            if any(i < m.end() and m.start() < j for i, j in taken) or _led_by_video(quiet, *m.span()):
                continue
            taken.append(m.span())
            x, y, said = a + m.start(), a + m.end(), self.text[a + m.start():a + m.end()]
            if re.search(r"(?i)(?:\bnot|\bnever|n't)\s+$", quiet[max(0, m.start() - 8):m.start()]):
                continue                                    # "he does not keep his mouth shut"
            who = m.groupdict().get("who") or (re.match(r"(?i)(?:mouth|lips|jaws?|muzzle)\s+(?:is|are|hangs?|stands?)\b", said)
                                               and said.split()[0])
            keep = re.match(r"(?i)(\w+)\s+(?:\w+ing\s+)?((?:his|her|its|their|the)\s+(?:mouth|lips|jaws?|muzzle))\b", said)
            if keep:
                verb = {"with": "with", "without": "moving"}.get(keep[1].lower(), "moves" if keep[1].lower().endswith("s") else
                                                                 "moving" if keep[1].lower().endswith("ing") else "move")
                new = f"{_as_written(said, verb)} {keep[2]} as in <Video 1>"
            elif who:
                new = f"{who} move{'' if re.match(r'(?i)(?:lips|jaws)', who) else 's'} as in <Video 1>"
            else:
                new = said.split()[-1]
            self.add("lips_pose", WARNING, said.lower(), [(x, y)], f"'{said}' holds the mouth still. It fights the lips of "
                     "<Video 1>. Let <Video 1> lead.", lambda: [(f"Write '{new}'", [_with_article(self.text, x, y, new)]), *_cut(
                         self.text, x, y, self.spans)], "Do not describe how far the mouth is open. It follows <Video 1>.")

    def _expression(self, quiet: str, a: int, part: str) -> None:
        if part in ("subject_definitions", "retention_analysis"):
            return
        for m in _EXPRESSION.finditer(quiet):
            x, y, said = a + m.start(), a + m.end(), self.text[a + m.start():a + m.end()]
            loose = said.lower().endswith("ing") and not re.match(r"(?i)(?:is|are)\s", said)
            edit = _with_article(self.text, x, y + (self.text[y:y + 1] == " "), "") if loose else (x, y, "performs as in <Video 1>")
            self.add("lips_expression", HINT, said.lower(), [(x, y)], f"'{said}' sets the mouth in words. When <Video 1> does "
                     "something else, they fight. Let <Video 1> lead.", lambda: [
                         ("Take it out" if loose else "Write 'performs as in <Video 1>'", [edit])],
                     "Describe no expression. The face performs as in <Video 1>.")

    def _lip_rules(self) -> None:
        a, text = self.audit, self.text
        detail, defs, keep = (self.at.get(n) for n in ("detailed_description", "subject_definitions", "retention_analysis"))
        pictures = [t for t in self.ask.tags or [] if t.startswith("<Picture")] or ["<Picture 1>"]
        who = next(iter(sorted(t for t in self.where if defs and t in self.body("subject_definitions"))), "<Subject 1>")
        wrong = any(f.rule == "lips_from_picture" for f in self.out)
        filled = {n for n in self.at if re.search(r"\w", self.body(n))}
        if a["lips_not_tied_to_video"] and not wrong and "detailed_description" in filled:
            self.add("lips_not_tied", ERROR, "", self.end_of("detailed_description"), "[Shot 1] does not say that the lips follow "
                     "<Video 1>. Add that sentence.", lambda: [("Add the sentence", [_insert_sentence(
                         text, detail, "Every opening, narrowing, pressing together and closing of the lips follows <Video 1> frame "
                                       "by frame, with the same width, height and timing.")])])
        if a["look_not_tied_to_picture"] and "subject_definitions" in filled:
            self.add("look_not_tied", ERROR, "", self.end_of("subject_definitions"), "Nothing says that the look comes from a "
                     f"picture. Say that {who} has the look of {template._and(pictures)}.",
                     lambda: [("Add the sentence", [_insert_line(text, defs, f"{who} has the surface look of "
                                                                 f"{template._and(pictures)}.")])])
        if a["lip_guide_marker"] and "retention_analysis" in filled:
            line = next((m for m in _LABEL_LINE.finditer(text, keep.body, keep.end) if m[2].lower() == "subject"), None)
            old = line and re.search(r"(?i)\b(?:fully_preserved|partially_preserved|weak_reference)\b", line[0])
            edit = ((line.start() + old.start(), line.start() + old.end(), "attribute_transfer") if old else
                    _insert_line(text, keep, f"{who} (every frame of [Shot 1]): attribute_transfer - the surface look of "
                                             f"{template._and(pictures)} goes onto the person in <Video 1>."))
            self.add("lip_marker", ERROR, "", [edit[:2]], "retention_analysis does not say that only the look moves over. Use "
                     f"attribute_transfer for {who}.", lambda: [("Use attribute_transfer", [edit])])
        for m in LG._GUIDE_WORDS.finditer(self.quiet):
            new = _instead(m[0])
            x, y = m.span()
            grey = re.search(r"(?i)\bgr[ea]y\s+$", text[max(0, x - 8):x])    # "the grey mesh": grey names the drawing too
            gone = _with_article(text, x - len(grey[0]) if grey else x, y + (not new and text[y:y + 1] == " "), new)
            self.add("lip_words", ERROR, m[0].lower(), [(x, y)], f"'{m[0]}' names the drawn mouth. H3 may then show the drawing. "
                     "Describe the finished picture.", lambda: [(f"Write '{new}'" if new else f"Take out '{m[0]}'", [gone]), *_cut(
                         text, x, y, self.spans)], f"Do not use the word '{m[0]}'. Describe the finished picture.")
        if a["crop_place_note"] and "detailed_description" in filled:
            self.add("lip_place", WARNING, "", self.end_of("detailed_description"), "The prompt does not say that the subject keeps "
                     "its size and position in <Video 1>. Add it, so the face does not move in the crop.",
                     lambda: [("Add the sentence", [_insert_sentence(text, detail, f"{who} keeps the size and position it has in "
                                                                     "<Video 1> on every frame.")])])

    # -- sparkling specks -------------------------------------------------------------------------------------------
    def specks(self) -> None:
        found = [(a + m.start(), a + m.end()) for a, b in self.spans if _SPECKISH.search(self.quiet[a:b].lower())
                 for m in _SPECKS.finditer(self.quiet[a:b])]
        for x, y in found:
            if self.part_at(x) in _SOUND:
                continue
            said = _short(self.text[x:y])
            self.add("specks", WARNING, said.lower(), [(x, y)], f"'{said}' made bright specks that sparkle from frame to frame in "
                     "our renders. Take it out.", lambda: self._plain_words(x, y),
                     f"Do not ask for {said}.")

    def _plain_words(self, x: int, y: int) -> list:
        """Take the words out, or write plain ones that fit the verb and the capital letter."""
        words = re.match(_SPECK_NAME, self.text[x:y])[0]
        if "hair" in words.lower():
            many = words.lower().endswith("s") and (
                re.search(r"(?i)\b(?:are|were|these|those|many|few|several)\s+$", self.text[max(0, x - 12):x])
                or re.match(r"\s+(?!(?:and|or|on|in|at|with|around|along|over|near|under|of|across|above|below)\b)\w", self.text[y:y + 12]))
            new, end = "" if many else "hair", y
        else:
            new, end = ("soft folds" if "crease" in words.lower() else "soft tones" if words.lower().endswith("s") else
                        "soft light"), x + len(words)
        new = _as_written(words, new)
        return [*_cut(self.text, x, y, self.spans), *([(f"Write '{new}'", [(x, end, new)])] if new else [])]


def _as_written(old: str, new: str) -> str:
    """new with the capital letter of old."""
    return new[:1].upper() + new[1:] if old[:1].isupper() else new


def _led_by_video(quiet: str, i: int, j: int) -> bool:
    """Is the mouth at quiet[i:j] tied to <Video 1> in the same thought? "..., exactly as in <Video 1>"."""
    for m in LG._VIDEO.finditer(quiet):
        if m.start() >= j and not _OTHER_THOUGHT.search(quiet[j:m.start()]):
            return True
        if m.end() <= i and not re.search(r"(?i);|\b(?:and|but|while)\b", quiet[m.end():i]):
            return True
    return False


_TIME = re.compile(r"(?<![\d:.])\d{1,2}:\d{1,3}(?:\.\d{1,3})?(?![\d:])")

_PLAIN_TIME = re.compile(r"(?i)\b(?:at|from|until|to|after)\s+((\d{1,5}(?:\.\d{1,3})?)\s?(?:s|secs?|seconds?))\b(?!\s+(?:per|mark|later|apart)\b|/)")


def _seconds(said: str) -> tuple[float | None, bool]:
    """(seconds or None, written exactly as MM:SS.mmm)."""
    m = re.fullmatch(r"(\d{1,2}):(\d{1,3})(?:\.(\d{1,3}))?", said)
    minutes, seconds, rest = int(m[1]), int(m[2]), m[3] or ""
    if seconds >= 60 or len(m[2]) > 2:
        return None, False
    return minutes * 60 + seconds + float(f"0.{rest or 0}"), bool(re.fullmatch(r"\d\d:\d\d\.\d{3}", said))


def _stamp(seconds: float) -> str:
    ms = int(seconds * 1000 + 1e-6)                         # down, never past the end of the clip
    return f"{ms // 60000:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"


def _instead(word: str) -> str:
    """A word for the finished picture; '' = the word can simply go."""
    low = word.lower()
    if low.startswith(("gray", "grey")):
        return {"material": "surface", "shape": "mouth", "mask": "mouth", "model": "mouth", "area": "area"}.get(
            low.split()[-1], word.split()[-1])
    return next((new for start, new in (("mesh", "shape"), ("wire", "shape"), ("guide", "reference"), ("overlays", "shapes"),
                                        ("overlay", "shape"), ("renders", "pictures")) if low.startswith(start) and low != "overlaid"),
                "")


# teeth that are described or shown; a bare "mouth, lips and teeth" only names the part
_TEETH = re.compile(
    r"(?i)(?<![\w-])(?:(?:(?:long|longer|short|big|large|huge|strong|sharp|pointed|jagged|white|yellow\w*|visible|bared|exposed|"
    r"prominent|simian|animal|ape|monkey|upper|lower|front|top|bottom|gleaming|shiny|healthy|crooked|protruding|powerful|"
    r"clean|bright|stained|wet)(?:\s*,\s*|\s+and\s+|\s+))+(?:canine\s+|eye|front\s+)?(?:teeth|tooth)|"
    r"(?:(?:long|sharp|big|large|pointed|strong|upper|lower|visible|white|simian)(?:\s*,\s*|\s+and\s+|\s+))*"
    r"(?:canines|canine\s+(?:teeth|tooth)|fangs?|tusks?|incisors?)|(?:(?:long|sharp|pointed|upper|lower)[\s,]+)+"
    r"canine(?=\s*(?:[.,;]|$|(?:and|is|shows?|visible)\b))|"
    r"(?:bar(?:es?|ing)|show(?:s|ing)?|reveal(?:s|ing)?|flash(?:es|ing)?|expos(?:es?|ing))\s+(?:(?:his|her|its|their|the)\s+)?"
    r"(?:teeth|tooth\s+row)|teeth\s+(?:(?:are|is)\s+)?(?:show(?:s|ing)?|visible|bared|exposed))"
    r"(?:\s+(?:with|that|which)\b[^.,;\n]*)?(?![\w-])")
_MOUTH = re.compile(r"(?i)\b(?:mouth|lips?|jaws?|muzzle|gums?|teeth|tongue|his|her|its)\b|\b(?:long|sharp|pointed)\b")
_BARE_TEETH = re.compile(r"(?i)(?:\b(?:(?:full|upper|lower|top|bottom)\s+)?(?:set|rows?)\s+of\s+)?(?<![\w-])(?:teeth|tooth)(?![\w-])"
                         r"(?!\s+(?:surface|texture|colou?r|shape|material|anatomy|movement)\b)")
_PART = r"(?:mouth|lips?|gums?|tongue|jaws?|nose|muzzle|face|head|snout|chin|beak|eyes?|ears?|cheeks?|skin|hair|fur)"
_PARTS_BEFORE = re.compile(rf"(?i)\b{_PART}(?:\s*,\s*(?:and\s+)?|\s+(?:and|or)\s+)(?:the\s+)?$")
_PARTS_AFTER = re.compile(rf"(?i)(?:\s*,\s*(?:and\s+)?|\s+(?:and|or)\s+)(?:the\s+)?{_PART}\b")
_SEEN = re.compile(r"(?i)\b(?:appear\w*|visible|seen|show\w*|glint\w*|glisten\w*|gleam\w*|shin(?:e|es|ing)|reveal\w*|expos\w*|bar(?:es?|ed|ing))\b")
_TOOLS = re.compile(r"(?i)\b(?:saws?|combs?|gears?|cogs?|zips?|zippers?|rakes?)\b")
_PIECE = re.compile(r"(?i);|\b(?:but|while|although)\b")
_THOUGHT = r"(?:and|but|while|as|when|where|who|which|that)"
# "His teeth are sharp and yellow.": nothing else is in the sentence
_ABOUT_TEETH = re.compile(
    rf"(?i)\s*(?:\[[^\]\n]*\]\s*)?(?:(?:the|his|her|its|their|an?|one|gums?|and|upper|lower|front|long|sharp|white|large|big|gold|"
    rf"full|set|rows?|of)\s+){{0,6}}(?:teeth|tooth|canines?|fangs?)\b(?![^.]*(?:[,;<]|\b{_THOUGHT}\s+(?:the|an?|he|she|it|they|his|her|"
    rf"its|their|who)\b|\b(?:while|as|when|where|who|which|that)\b))[^.]*[.!?]?\s*")
_L = r"(?:mouth|lips?|jaws?|muzzle)"
# "the lips of <Subject 1>", "his lips, dark and dry,"
_LS = rf"{_L}(?:\s+of\s+(?:<\s*Subject\s+\d+\s*>|(?:the|this|that)\s+\w+))?(?:\s*,[^,.;\n]{{1,40}},)?"
_SET = (r"(?:(?:wide\s+)?open|closed|shut|sealed|parted|gaping|agape|ajar|motionless|frozen|apart|pressed\s+together|together|"
        r"still(?=\s*(?:[.,;]|$|(?:and|for|the\s+whole|throughout|all)\b)))")
_HELD = re.compile(
    rf"(?i)\b(?:(?P<who>{_LS})\s+(?:(?:(?:must|should|will|can)\s+)?(?:\w+ly\s+)?(?:(?:stay|remain|keep|rest|hang|stand|fall|drop|snap)s?|is|are)\s+(?:(?:kept|held)\s+)?"
    rf"(?:(?!not\b|never\b)\w+\s+)?{_SET}|"
    rf"(?:do(?:es)?\s+not|don't|doesn't|never|cannot|can't|must\s+not|should\s+not|will\s+not|barely|hardly)\s+(?:\w+ly\s+)?"
    rf"(?:moves?|opens?|closes?|parts?)|(?:is|are)\s+(?:not|never)\s+(?:moving|open|closed))|"
    rf"(?:keep|keeps|keeping|kept|hold|holds|holding|with)\s+(?:his|her|its|their|the)\s+{_L}\s+(?:\w+ly\s+)?{_SET}|"
    rf"without\s+(?:moving|opening|closing)\s+(?:his|her|its|their|the)\s+{_L}|(?:open|closed)-mouthed)\b")
_OTHER_THOUGHT = re.compile(
    rf"(?i);|\b(?:and|but|while)\s+(?:(?:the|his|her|its|their|an?)\s+(?!{_L}\b)|<\s*(?:Subject|Picture)\b|(?:he|she|it|they)\b)")
_OF_LIPS = rf"(?:the\s+(?:{_L}|(?:lip\s+)?movements?)\s+(?:of|in|from)\s+)?"
_LIKE_PICTURE = re.compile(
    rf"(?i)\b{_LS}\s+(?:\w+ly\s+)?(?:(?:follow|mirror|cop(?:y|ie)|imitate)s?|(?:move|open|close|perform|speak)s?\s+(?:\w+ly\s+|just\s+)?"
    rf"(?:like|as\s+in|as|from|with))\s+{_OF_LIPS}(<\s*Picture\s+\d+\s*>)")
_IGNORE = re.compile(
    rf"(?i)\b(ignore|disregard|do\s+not\s+(?:use|follow|copy|match|take)|don't\s+(?:use|follow|copy|match|take)|"
    rf"never\s+(?:use|follow|copy|match|take))\s+(?:(?!look|skin|surface|texture|colou?r|appearance)\w+\s+){{0,6}}?"
    rf"{_L}\b(?:\s+(?!look|skin|surface|texture|colou?r)\w+){{0,4}}?\s+(?:of|in|from)\s+<\s*Video\s+1\s*>")
_NOT_LIKE_VIDEO = re.compile(
    rf"(?i)\b{_LS}(?:\s+movements?)?\s+((?:do(?:es)?\s+not|do(?:es)?n't|must\s+not|should\s+not|never)\s+(follow|match|copy|mirror))\b"
    r"(?:\s+(?!look|skin|surface|texture|colou?r)\w+){0,5}?\s+<\s*Video\s+1\s*>")
_APART = re.compile(
    rf"(?i)\b{_LS}\s+(?:\w+ly\s+)?(?:move|open|close|perform)s?\s+(?:\w+\s+){{0,3}}?(?:unlike|instead\s+of|rather\s+than|"
    r"independent(?:ly)?\s+(?:of|from))\s+(?:\w+\s+){0,4}?<\s*Video\s+1\s*>")
_EXPRESSION = re.compile(
    r"(?i)\b(?:(?:is|are)\s+)?(?:smil|grin|snarl|roar|yawn|scream|laugh|grimac|pout|growl)(?:e?s|ing)\b(?!\s+(?:of|from|sound))|"
    r"\bpurses\s+(?:his|her|its|their)\s+lips\b")
_MOUTHISH = re.compile(r"teeth|tooth|canine|fang|tusk|incisor|mouth|lips?\b|jaw|muzzle|smil|grin|snarl|roar|yawn|scream|laugh|"
                       r"grimac|pout|growl")
_SPECKISH = re.compile(r"hairs|creases|highlight|glint|reflection|sparkle|hair")
_SPECKS = re.compile(
    r"(?i)\b(?:(?:small|tiny|subtle|little|fine|soft|bright)\s+)*(?:wet|moist|glossy|glistening|sparkling|specular)\s+"
    r"(?:highlights?|glints?|reflections?|sparkles?)\b(?:\s+on\s+(?:the\s+)?(?:lips?|gums?|nose|teeth|skin|muzzle))?|"
    r"\b(?:(?:sparse|short|tiny|soft|visible|individual)\s*,?\s+)*fine\s*,?\s+(?:(?:short|sparse|soft|tiny|facial|individual)\s*,?\s+"
    r"(?:(?:short|sparse|soft|tiny|facial|individual)\s*,?\s+)*hair|(?:(?:short|sparse|soft|tiny|facial|individual)\s*,?\s+)*hairs)\b(?:\s+that\s+[^.,;\n]*)?|"
    r"\b(?:(?:small|deep|soft)\s+)?fine\s+(?:\w+\s+)?creases\b(?:\s+(?:around|on|in)\s+(?:the\s+)?(?:\w+\s+)?(?:lips?|mouth|muzzle|skin|"
    r"nose|eyes))?")

_SPECK_NAME = re.compile(r"(?i).*?(?:highlights?|glints?|reflections?|sparkles?|hairs?|creases)\b", re.S)


def tags_of(cap: Any, mode_key: str) -> list[str] | None:
    """The tags a prepared capture gives this mode; None when they are not known yet."""
    from . import capture as C
    from .problems import Problem
    try:
        return [r.ref for r in C.refs_of(cap, mode_key)]
    except Problem:
        used = C.used_sockets(cap.sockets, mode_key)
        if any(s.keyframe for s in used):
            return None
        return [tag for s, _, tag in C.numbered(cap.sockets) if s in used]


def settle(mode: str, lips: bool) -> Mode:
    """A lip guide turns V2V edit into Replacement, as when writing."""
    m = mode_for(mode)
    return mode_for("Replacement") if lips and m.key == "V2VEdit" else m
