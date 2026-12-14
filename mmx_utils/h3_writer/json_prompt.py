"""JSON prompt output for the H3 Prompt Writer (L9.470).

No community JSON prompt schema for H3 Image was found (research 2026-12-07: NOT FOUND); this is C2C's own schema
("c2c.h3_prompt.v1"). It does not invent fields: it splits the official text prompt into its own section keys
(integrated_multimodal_description, subject_definitions, summary, ...) and adds the request facts. The JSON is
validated after it is built; a model reply that already is JSON (fenced, trailing commas, prose around it) is repaired.
"""

from __future__ import annotations

import json
import re

TEXT = "text"
JSON_IMAGE = "json (H3 image)"
FORMATS = (TEXT, JSON_IMAGE)
SCHEMA = "c2c.h3_prompt.v1"
REQUIRED = ("schema", "mode", "sections", "prompt_text")

_SECTION = re.compile(r"^([a-z][a-z0-9_]*):[ \t]*(.*)$")
_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*\n(.*?)\n\s*```\s*$", re.S)
_TRAILING_COMMA = re.compile(r",(\s*[}\]])")


def split_sections(text: str) -> tuple[str, dict]:
    """(preamble, {section: body}) from an official-format text prompt; order kept."""
    pre: list[str] = []
    sections: dict[str, list[str]] = {}
    cur = None
    for line in (text or "").splitlines():
        m = _SECTION.match(line)
        if m and m.group(1) not in sections:
            cur = m.group(1)
            sections[cur] = [m.group(2)] if m.group(2) else []
        elif cur is None:
            pre.append(line)
        else:
            sections[cur].append(line)
    out = {k: "\n".join(v).strip() for k, v in sections.items()}
    return "\n".join(pre).strip(), out


def repair(text: str) -> tuple[dict | None, list[str]]:
    """Parse text as a JSON object, repairing fences, prose around it and trailing commas. (obj|None, notes)."""
    notes: list[str] = []
    s = (text or "").strip()
    m = _FENCE.match(s)
    if m:
        s = m.group(1).strip()
        notes.append("removed code fence")
    try:
        obj = json.loads(s)
        return (obj, notes) if isinstance(obj, dict) else (None, notes + ["not a JSON object"])
    except ValueError:
        pass
    a, b = s.find("{"), s.rfind("}")
    if a < 0 or b <= a:
        return None, notes + ["no JSON object found"]
    if a > 0 or b < len(s) - 1:
        notes.append("removed text around the JSON object")
    s = s[a:b + 1]
    fixed = _TRAILING_COMMA.sub(r"\1", s)
    if fixed != s:
        notes.append("removed trailing commas")
    try:
        obj = json.loads(fixed)
    except ValueError as e:
        return None, notes + [f"unrepairable JSON: {e}"]
    return (obj, notes) if isinstance(obj, dict) else (None, notes + ["not a JSON object"])


def validate(obj) -> list[str]:
    if not isinstance(obj, dict):
        return ["not a JSON object"]
    errs = [f"missing key: {k}" for k in REQUIRED if k not in obj]
    if obj.get("schema") not in (None, SCHEMA) and "schema" in obj:
        errs.append(f"schema is {obj.get('schema')!r}, expected {SCHEMA!r}")
    if "sections" in obj and not (isinstance(obj["sections"], dict)
                                  and all(isinstance(v, str) for v in obj["sections"].values())):
        errs.append("sections must map names to strings")
    if "prompt_text" in obj and not isinstance(obj["prompt_text"], str):
        errs.append("prompt_text must be a string")
    return errs


def build(prompt: str, mode_label: str, duration: float, aspect_ratio: str, refs, negative: str) -> tuple[str, list[str]]:
    """Return (json_string, notes). A prompt that already is a JSON object is repaired and kept as the sections."""
    notes: list[str] = []
    parsed, rnotes = repair(prompt) if (prompt or "").lstrip().startswith(("{", "```")) else (None, [])
    if parsed is not None:
        notes += ["json repair: " + n for n in rnotes]
        sections = {str(k): v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                    for k, v in parsed.items()}
        preamble = ""
        text = "\n\n".join(f"{k}: {v}" for k, v in sections.items())
    else:
        preamble, sections = split_sections(prompt)
        text = prompt
        if not sections:
            notes.append("json: no 'name:' section found; whole prompt kept in sections.prompt")
            sections = {"prompt": (prompt or "").strip()}
    obj = {
        "schema": SCHEMA,
        "mode": mode_label,
        "duration_seconds": float(duration),
        "aspect_ratio": aspect_ratio,
        "references": [{"ref": r.ref, "kind": r.kind} for r in refs],
        "instruction": preamble,
        "sections": sections,
        "negative": negative,
        "prompt_text": text,
    }
    out = json.dumps(obj, ensure_ascii=False, indent=2)
    errs = validate(json.loads(out))
    if errs:
        raise ValueError("JSON prompt failed validation: " + "; ".join(errs))
    notes.append(f"json: {SCHEMA} valid ({len(sections)} section(s))")
    return out, notes
