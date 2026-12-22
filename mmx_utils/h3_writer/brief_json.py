"""Creative brief -> structured JSON -> final prompt (L9.468 H3, ours).

The brief is split into a small, explicit JSON (C2C schema ``c2c.h3_brief.v1``):

    subjects   - [{"reference": "<Picture 1>" | null, "description": str}]   sentences that bind a reference
    bindings   - [{"reference": "<Picture 1>", "kind": "image", "role": str}]  every connected reference + its role
    beats      - [{"start": float | null, "end": float | null, "action": str}] the action, in time order
    camera     - [str]                                                       framing and camera movement
    lighting   - [str]                                                       light, colour, grade
    audio      - {"soundscape": [str], "dialogue": [str], "music": [str]}
    negatives  - {"terms": [str], "negpip": "term : 1.0\\n..."}               NegPiP node 'terms' syntax

The final prompt is rendered FROM the JSON (render_brief -> the mode's official structure), so every clause can be
checked one by one (bench / judge). The parser is deterministic and never adds a fact the brief does not state.
A model may write the JSON instead (llm_messages); its reply is repaired and validated like any other JSON.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .media import Reference
from .modes import Mode, WriterError
from .references import reference_tags

SCHEMA = "c2c.h3_brief.v1"
DIRECT = "direct (as before)"
STRUCTURED = "brief -> JSON -> prompt"
STRUCTURES = (DIRECT, STRUCTURED)
KEYS = ("schema", "mode", "duration_seconds", "subjects", "bindings", "beats", "camera", "lighting", "audio",
        "negatives")

_SEC = r"(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds)?"
# "0-2s: ...", "from 0 to 2 s, ...", "at 3s ...", "between 1 and 2 seconds ..."
_RANGE = re.compile(r"(?i)^\s*(?:from\s+|between\s+)?" + _SEC + r"\s*(?:-|–|to|and)\s*" + _SEC + r"\s*[:,]?\s*")
_RANGE_IN = re.compile(r"(?i)\b(?:from|between)\s+" + _SEC + r"\s*(?:-|–|to|and)\s*" + _SEC + r"\b\s*,?\s*")
_AT = re.compile(r"(?i)^\s*at\s+" + _SEC + r"\s*[:,]?\s*")
_AT_IN = re.compile(r"(?i)\bat\s+(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds)\b\s*,?\s*")
_CAMERA = re.compile(r"(?i)\b(?:camera|close-?up|wide shot|medium shot|long shot|framing|framed|angle|dolly|"
                     r"pans?\s+(?:left|right|up|down|across|over|to)|panning|tracking|zooms?|zooming|handheld|pov|static shot|crane|orbit\w*|tilt\w*|"
                     r"push(?:es)?\s+in|pull(?:s)?\s+back|over-the-shoulder|shot on|lens|\d+\s*mm)\b")
_LIGHT = re.compile(r"(?i)\b(?:\w*light\w*|lit|glow\w*|shadows?|sunset|sunrise|golden hour|neon|colou?r\w*|palette|"
                    r"hues?|tones?|grade|graded|grading|teal|amber|backlit|rim light|candlelit|moonlit|overcast|"
                    r"saturat\w*|contrast|exposure|warm|cool|monochrome|black and white)\b")
_SOUND = re.compile(r"(?i)\b(?:sounds?|noises?|hums?|humming|roars?|footsteps|ambience|ambient|silence|silent|"
                    r"audible|hears?|echo(?:es)?|thunder|crackl\w*|rustl\w*|clatter\w*|bangs?|thuds?|howl\w*|"
                    r"laugh\w*|sizzl\w*|crunch\w*|squeak\w*|crash\w*|rumbl\w*|hiss\w*|whirr\w*|buzz\w*|"
                    r"splash\w*|chirp\w*|bark\w*|creak\w*|whistl\w*)\b")
_MUSIC = re.compile(r"(?i)\b(?:music|score|song|soundtrack|melody|orchestra\w*|piano|guitar|beat|drums?)\b")
_NO_MUSIC = re.compile(r"(?i)\b(?:no|without|not any|avoid)\b[^.;]{0,20}\b(?:music|score|soundtrack|song)\b")
_DIALOGUE = re.compile(r"(?i)<d>|\b(?:says?|said|saying|speaks?|whispers?|shouts?|asks?|replies|sings?)\b")
_NEG_SENT = re.compile(r"(?i)^\s*(?:no|avoid|never|without|don't show|do not show|do not include)\b\s*(.+)$")
_NEG_INLINE = re.compile(r"(?i)\b(?:avoid|never show|without any|do not show|don't show)\s+([^.;,]+)")
_AUDIO_TERMS = re.compile(r"(?i)\b(?:music|score|soundtrack|song|sound|audio|dialogue|speech|voice)\b")


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?;])\s+|(?<=</d>)\s+(?=[A-Z<])|\n+", (text or "").strip())
    return [p.strip() for p in parts if p.strip()]


def _clean(s: str) -> str:
    s = re.sub(r"\s+", " ", (s or "").strip()).strip(" ,;")
    if s and s[-1] not in ".!?\"'>":
        s += "."
    return s[0].upper() + s[1:] if s else s


def _num(x: str | None) -> float | None:
    return None if x is None else float(x)


def _split_terms(text: str) -> list[str]:
    text = re.sub(r"(?i)^(?:any|a|an|the)\s+", "", text.strip().rstrip(".!;"))
    parts = re.split(r"\s*(?:,|\bor\b|\band\b|\bnor\b)\s*", text)
    return [p.strip() for p in parts if p.strip() and len(p.strip()) > 1]


def _beat(sentence: str) -> dict | None:
    for rx in (_RANGE, _RANGE_IN):
        m = rx.search(sentence)
        if m:
            action = (sentence[:m.start()] + sentence[m.end():]).strip()
            return {"start": _num(m.group(1)), "end": _num(m.group(2)), "action": _clean(action)}
    for rx in (_AT, _AT_IN):
        m = rx.search(sentence)
        if m:
            action = (sentence[:m.start()] + sentence[m.end():]).strip()
            return {"start": _num(m.group(1)), "end": None, "action": _clean(action)}
    return None


def _kind_word(kind: str) -> str:
    return {"image": "picture", "video": "video", "audio": "audio"}.get(kind, kind)


def parse_brief(brief: str, mode: Mode, duration: float, refs: list[Reference]) -> dict:
    """Deterministic brief -> JSON. A brief that already IS a c2c.h3_brief.v1 object is taken as written."""
    obj = from_text(brief)
    if obj is not None:
        return obj
    subjects: list[dict] = []
    beats: list[dict] = []
    camera: list[str] = []
    lighting: list[str] = []
    audio = {"soundscape": [], "dialogue": [], "music": []}
    terms: list[str] = []
    roles: dict[str, str] = {}
    for s in _sentences(brief):
        neg = _NEG_SENT.match(s)
        if neg and not _NO_MUSIC.search(s):
            terms += [t for t in _split_terms(neg.group(1)) if not _AUDIO_TERMS.search(t)]
            continue
        for m in _NEG_INLINE.finditer(s):
            terms += [t for t in _split_terms(m.group(1)) if not _AUDIO_TERMS.search(t)]
            s = (s[:m.start()] + s[m.end():]).strip(" ,;") or s
        tags = sorted(reference_tags(s))
        if _DIALOGUE.search(s):
            audio["dialogue"].append(_clean(s))
            continue
        if _MUSIC.search(s):
            if not _NO_MUSIC.search(s):
                audio["music"].append(_clean(s))
            continue
        if _SOUND.search(s) and not tags:
            audio["soundscape"].append(_clean(s))
            continue
        timed = _beat(s)
        if timed is not None:
            beats.append(timed)
            continue
        if tags:
            for t in tags:
                roles.setdefault(t, _clean(s))
            subjects.append({"reference": tags[0] if len(tags) == 1 else None, "description": _clean(s)})
            continue
        cam = _CAMERA.search(s)
        # a camera sentence leads with its camera term ("Slow dolly in", "The camera pans left"); "She walks toward
        # the camera" is an action
        if cam and len(s[:cam.start()].split()) <= 2:
            camera.append(_clean(s))
            continue
        if _LIGHT.search(s):
            lighting.append(_clean(s))
            continue
        beats.append({"start": None, "end": None, "action": _clean(s)})
    beats = _order_beats(beats)
    bindings = [{"reference": r.ref, "kind": r.kind, "role": roles.get(r.ref, "")} for r in refs]
    terms = list(dict.fromkeys(t.lower() for t in terms))
    return {
        "schema": SCHEMA,
        "mode": mode.key,
        "duration_seconds": float(duration),
        "subjects": subjects,
        "bindings": bindings,
        "beats": beats,
        "camera": camera,
        "lighting": lighting,
        "audio": audio,
        "negatives": {"terms": terms, "negpip": negpip_terms(terms)},
    }


def _order_beats(beats: list[dict]) -> list[dict]:
    """Timed beats in start order; untimed beats keep their place relative to each other (stable)."""
    if not any(b.get("start") is not None for b in beats):
        return beats
    timed = sorted((b for b in beats if b.get("start") is not None), key=lambda b: b["start"])
    untimed = [b for b in beats if b.get("start") is None]
    return untimed[:1] + timed + untimed[1:] if untimed else timed


def negpip_terms(terms: list[str], weight: float = 1.0) -> str:
    """The NegPiP node's 'terms' syntax: one phrase per line, 'phrase : weight' (mmx_utils/negpip.parse_terms)."""
    return "\n".join(f"{t} : {weight:g}" for t in terms)


def from_text(text: str) -> dict | None:
    """A c2c.h3_brief.v1 object written as the brief (round trip), else None."""
    s = (text or "").strip()
    if not s.startswith("{"):
        return None
    try:
        obj = json.loads(s)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) and obj.get("schema") == SCHEMA else None


def validate(obj: Any, refs: list[Reference], duration: float) -> list[str]:
    """Problems with a brief JSON, in words. Every named <Picture N> / <Video N> / <Audio N> must be connected."""
    if not isinstance(obj, dict):
        return ["the brief JSON is not an object"]
    errs = [f"missing key {k!r}" for k in KEYS if k not in obj]
    if obj.get("schema") != SCHEMA:
        errs.append(f"schema must be {SCHEMA!r}")
    for k in ("subjects", "bindings", "beats", "camera", "lighting"):
        if k in obj and not isinstance(obj[k], list):
            errs.append(f"{k} must be a list")
    if "audio" in obj and not isinstance(obj["audio"], dict):
        errs.append("audio must be an object")
    if "negatives" in obj and not isinstance(obj["negatives"], dict):
        errs.append("negatives must be an object")
    if errs:
        return errs
    for b in obj["beats"]:
        if not isinstance(b, dict) or not isinstance(b.get("action", ""), str):
            errs.append("each beat must be an object with an 'action' string")
            continue
        for key in ("start", "end"):
            v = b.get(key)
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0):
                errs.append(f"beat {key} must be a number of seconds >= 0 or null")
            elif v is not None and v > float(duration) + 1e-6:
                errs.append(f"a beat at {v:g} s is after the end of the {float(duration):g} s video")
    connected = {r.ref for r in refs}
    named = reference_tags(json.dumps(obj, ensure_ascii=False))
    for tag in sorted(named - connected):
        kind = tag.strip("<>").split(" ")[0]
        have = sum(1 for r in refs if r.ref.startswith(f"<{kind} "))
        errs.append(f"the brief JSON names {tag} but only {have} {kind.lower()} reference(s) are connected")
    return errs


def require_valid(obj: Any, refs: list[Reference], duration: float) -> dict:
    errs = validate(obj, refs, duration)
    if errs:
        raise WriterError("brief JSON: " + "; ".join(errs) + ". Connect the missing reference or fix the brief.")
    return obj


def _ts(seconds: float) -> str:
    """The official timestamp form mm:ss.mmm (audit.VALID_TIMESTAMP)."""
    ms = int(round(float(seconds) * 1000))
    return f"{ms // 60000:02d}:{(ms // 1000) % 60:02d}.{ms % 1000:03d}"


def render_brief(obj: dict) -> str:
    """The JSON as an ordered plain brief (subjects, action beats with timing, camera, lighting, sound).

    Negatives are NOT rendered into the positive text: they go to the NEGATIVE output and the NegPiP terms."""
    lines: list[str] = []
    bound = set()
    for s in obj.get("subjects", []):
        if s.get("description"):
            lines.append(_clean(s["description"]))
            bound.update(reference_tags(s["description"]))
    for b in obj.get("bindings", []):
        if b.get("role") and b.get("reference") not in bound and b["role"] not in lines:
            lines.append(_clean(b["role"]))
    for b in obj.get("beats", []):
        act = _clean(b.get("action", ""))
        if not act:
            continue
        st, en = b.get("start"), b.get("end")
        if st is not None and en is not None:
            lines.append(f"From {_ts(st)} to {_ts(en)}, {act[0].lower() + act[1:]}")
        elif st is not None:
            lines.append(f"At {_ts(st)}, {act[0].lower() + act[1:]}")
        else:
            lines.append(act)
    lines += [_clean(x) for x in obj.get("camera", []) if x]
    lines += [_clean(x) for x in obj.get("lighting", []) if x]
    a = obj.get("audio") or {}
    # dialogue last: the template keeps a sentence holding <d> out of overall_soundscape, so a sound sentence
    # glued after "</d>" would be lost there
    for key in ("soundscape", "music", "dialogue"):
        lines += [_clean(x) for x in a.get(key, []) if x]
    return " ".join(lines)


def negative_with_terms(negative: str, obj: dict) -> str:
    terms = [t for t in ((obj.get("negatives") or {}).get("terms") or []) if t]
    have = {t.strip().lower() for t in negative.split(",")}
    extra = [t for t in terms if t.lower() not in have]
    return negative + (", " + ", ".join(extra) if extra else "")


def dumps(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


SYSTEM = (
    "You turn a creative brief for a MiniMax H3 video into JSON. Return ONLY one JSON object with exactly these "
    "keys: schema (the string \"" + SCHEMA + "\"), mode, duration_seconds, subjects (list of {reference, "
    "description}), bindings (list of {reference, kind, role}), beats (list of {start, end, action}; seconds or "
    "null), camera (list of strings), lighting (list of strings), audio ({soundscape, dialogue, music}: lists of "
    "strings), negatives ({terms: list of strings, negpip: one 'term : 1' per line}). Copy the brief's facts; never "
    "add a subject, action, camera move, sound or reference the brief does not state. Only use the reference labels "
    "listed in the manifest."
)


def llm_messages(brief: str, mode: Mode, duration: float, refs: list[Reference]) -> list[dict]:
    manifest = "\n".join(f"{r.ref}: {_kind_word(r.kind)}" for r in refs) or "None"
    user = (f"Mode: {mode.key}\nDuration: {float(duration):g} seconds\nReference manifest:\n{manifest}\n\n"
            f"Creative brief:\n{brief.strip()}")
    return [{"role": "system", "parts": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "parts": [{"type": "text", "text": user}]}]


def normalize(obj: dict, mode: Mode, duration: float) -> dict:
    """Fill the request facts and defaults a model may leave out, keeping its content."""
    out = dict(obj)
    out["schema"] = SCHEMA
    out.setdefault("mode", mode.key)
    out.setdefault("duration_seconds", float(duration))
    for k in ("subjects", "bindings", "beats", "camera", "lighting"):
        out.setdefault(k, [])
    a = out.get("audio") if isinstance(out.get("audio"), dict) else {}
    out["audio"] = {k: list(a.get(k) or []) for k in ("soundscape", "dialogue", "music")}
    n = out.get("negatives") if isinstance(out.get("negatives"), dict) else {}
    terms = [str(t) for t in (n.get("terms") or [])]
    out["negatives"] = {"terms": terms, "negpip": negpip_terms(terms)}
    return out


# ---- brief-adherence check (bench; deterministic, no LLM) ----------------------------------------------------------

_STOP = frozenset("the a an and or of to in on at with from into onto over under by for as is are was were be been "
                  "her his their its it this that these those then while she he they them who which".split())


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) > 2 and w not in _STOP]


def elements(obj: dict) -> list[dict]:
    """Each checkable brief element: {"kind", "text", "target": "prompt" | "negative"}."""
    out: list[dict] = []
    for s in obj.get("subjects", []):
        out.append({"kind": "subject", "text": s.get("description", ""), "target": "prompt"})
    for b in obj.get("bindings", []):
        out.append({"kind": "binding", "text": b.get("reference", ""), "target": "prompt"})
    for b in obj.get("beats", []):
        out.append({"kind": "beat", "text": b.get("action", ""), "target": "prompt"})
        if b.get("start") is not None:
            out.append({"kind": "timing", "text": _ts(b["start"]), "target": "prompt"})
    out += [{"kind": "camera", "text": x, "target": "prompt"} for x in obj.get("camera", [])]
    out += [{"kind": "lighting", "text": x, "target": "prompt"} for x in obj.get("lighting", [])]
    a = obj.get("audio") or {}
    for k in ("soundscape", "dialogue", "music"):
        out += [{"kind": k, "text": x, "target": "prompt"} for x in a.get(k, [])]
    out += [{"kind": "negative", "text": t, "target": "negative"}
            for t in (obj.get("negatives") or {}).get("terms", [])]
    return [e for e in out if e["text"]]


def present(element: dict, prompt: str, negative: str = "", threshold: float = 0.8) -> bool:
    hay = negative if element["target"] == "negative" else prompt
    text = element["text"]
    if element["kind"] in ("binding", "timing"):
        return text in hay
    want = _words(text)
    if not want:
        return True
    have = set(_words(hay))
    return sum(1 for w in want if w in have) / len(want) >= threshold


def check(obj: dict, prompt: str, negative: str = "") -> dict:
    els = elements(obj)
    missing = [e for e in els if not present(e, prompt, negative)]
    return {"elements": len(els), "present": len(els) - len(missing),
            "score": 1.0 if not els else round((len(els) - len(missing)) / len(els), 4),
            "missing": [f"{e['kind']}: {e['text']}" for e in missing]}
