"""Prompt-adherence judge for the H3 Prompt Writer (ledger L9.468; plan docs/research/
h3_reference_prompt_adherence_plan_2026-12-06.md part b, adversarial review items 10-11).

A vision model looks at N frames sampled evenly from a rendered clip and rates each clause of the prompt as present,
partial or absent with a short reason. Everything here is deterministic except the model's reply:

    split_clauses(prompt)                -> clauses (subject / action / camera / style / reference)
    sample_indices(total, n)             -> evenly spaced frame indices
    judge_messages(clauses, prompt, jpegs)
    parse_reply(text, clauses)           -> per-clause verdicts, or NOT RUN with the reason
    score(verdicts)                      -> 0..1 over the scored clauses, or None (NOT RUN)
    repaired_prompt(prompt, clauses, verdicts, suggestion)

Rules from the adversarial review: an unparseable reply or zero frames is NOT RUN (never 0 or 1); camera clauses are
low-confidence for a small VLM on a few frames and stay out of the score; a judge that also wrote the prompt grades
itself, which the report says. Stdlib only at module level (the pack-import invariant).
"""

from __future__ import annotations

import json
import re
from typing import Any

TASKS = ("write prompt", "judge adherence")
WRITE, JUDGE = TASKS
NOT_RUN = "NOT RUN"
NOT_RUN_SCORE = -1.0
VERDICTS = {"present": 1.0, "partial": 0.5, "absent": 0.0}
KINDS = ("subject", "action", "camera", "style", "reference")
LOW_CONFIDENCE = ("camera",)
MAX_CLAUSES = 24

_TAG = re.compile(r"<(?:Picture|Video|Audio) \d+>")
_LABEL = re.compile(r"^\s*([A-Za-z_][A-Za-z _/-]{0,40}):\s*(.*)$")
_SPLIT = re.compile(r"(?<=[.!?;])\s+|\n+")
_CAMERA = re.compile(r"\b(camera (moves|pans|tilts|tracks|orbits|follows|pushes|pulls|rises|drops)|pan(s|ning)?|tilt(s|ing)?|dolly|zoom(s|ing)?|close-?up|wide shot|medium shot|"
                     r"tracking|orbit(s|ing)?|handheld|push(es)? in|pull(s)? back|crane|aerial|overhead|"
                     r"low angle|high angle|pov|static shot|lens)\b", re.I)
_STYLE = re.compile(r"\b(style|lighting|lit|light|colou?r|palette|cinematic|mood|tone|film|grain|aesthetic|"
                    r"photoreal\w*|anime|painterly|render(ed)?|golden hour|neon|moody|contrast|saturated)\b", re.I)
_LABEL_KIND = {"subject": "subject", "subjects": "subject", "character": "subject", "characters": "subject",
               "action": "action", "actions": "action", "motion": "action", "beats": "action",
               "camera": "camera", "shot": "camera", "camera movement": "camera",
               "style": "style", "lighting": "style", "look": "style", "visual style": "style", "mood": "style"}


def _kind_of(text: str, label: str | None) -> str | None:
    if label and label.strip().lower() in _LABEL_KIND:
        return _LABEL_KIND[label.strip().lower()]
    if _CAMERA.search(text):
        return "camera"
    if _STYLE.search(text):
        return "style"
    return None


def split_clauses(prompt: str) -> list[dict[str, Any]]:
    """Deterministic: sentences and lines, a known 'label:' prefix picks the kind, keywords pick camera and style,
    every <Picture N>/<Video N>/<Audio N> tag gets its own reference clause, the first other clause is the subject and
    the rest are actions. Bare section headers and duplicates are dropped; at most MAX_CLAUSES."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    have_subject = False
    for raw in _SPLIT.split(prompt or ""):
        piece = raw.strip().strip("-*• ").strip()
        if not piece:
            continue
        label = None
        m = _LABEL.match(piece)
        if m and "<" not in m.group(1):
            label, piece = m.group(1), m.group(2).strip()
            if not piece:
                continue                                    # a bare section header
        piece = piece.rstrip(".;!? ").strip()
        if len(re.sub(r"\W", "", piece)) < 3:
            continue
        key = piece.lower()
        if key in seen:
            continue
        seen.add(key)
        tags = list(dict.fromkeys(_TAG.findall(piece)))
        for t in tags:
            out.append({"kind": "reference", "text": piece, "ref": t})
        if tags:
            continue
        kind = _kind_of(piece, label)
        if kind is None:
            kind = "action" if have_subject else "subject"
        have_subject = have_subject or kind == "subject"
        out.append({"kind": kind, "text": piece})
    out = out[:MAX_CLAUSES]
    for i, c in enumerate(out, 1):
        c["id"] = f"c{i}"
        c["low_confidence"] = c["kind"] in LOW_CONFIDENCE
    return out


def sample_indices(total: int, n: int) -> list[int]:
    """n frame indices spread evenly over [0, total-1], first and last included, no repeats."""
    total, n = int(total), int(n)
    if total < 1 or n < 1:
        return []
    if n == 1 or total == 1:
        return [0]
    n = min(n, total)
    return list(dict.fromkeys(round(i * (total - 1) / (n - 1)) for i in range(n)))


SYSTEM = (
    "You are a strict video-prompt adherence judge. You see frames sampled evenly from one generated clip, in time "
    "order, and a numbered checklist of the clauses of the prompt that made it. For each clause decide from the "
    "frames only: present (clearly visible), partial (only partly or ambiguously visible) or absent (not visible or "
    "contradicted). A reference clause such as <Picture 1> is present when its subject or object, as the clause "
    "describes it, appears. Give a reason of at most 15 words for each. Then write repaired_prompt: the same prompt "
    "with the absent and partial clauses made more explicit and moved earlier, everything else kept. Reply with "
    "JSON only, no prose: {\"clauses\": [{\"id\": \"c1\", \"verdict\": \"present|partial|absent\", "
    "\"reason\": \"...\"}], \"repaired_prompt\": \"...\"}"
)


def judge_messages(clauses: list[dict[str, Any]], prompt: str, jpegs: list[bytes]) -> list[dict[str, Any]]:
    lines = [f"{c['id']} [{c['kind']}{' ' + c['ref'] if c.get('ref') else ''}]: {c['text']}" for c in clauses]
    text = (f"Prompt:\n{prompt.strip()}\n\nChecklist:\n" + "\n".join(lines)
            + f"\n\n{len(jpegs)} frame(s) follow in time order.")
    parts: list[dict[str, Any]] = [{"type": "text", "text": text}]
    parts += [{"type": "image", "data": j, "mime": "image/jpeg"} for j in jpegs]
    return [{"role": "system", "parts": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "parts": parts}]


def _json_objects(text: str):
    dec = json.JSONDecoder()
    i = text.find("{")
    while i != -1:
        try:
            obj, _ = dec.raw_decode(text, i)
            if isinstance(obj, dict):
                yield obj
        except ValueError:
            pass
        i = text.find("{", i + 1)


def parse_reply(text: str, clauses: list[dict[str, Any]]) -> dict[str, Any]:
    """{'status': 'ok'|NOT_RUN, 'reason', 'verdicts': {id: {verdict, reason}}, 'suggestion'}. Tolerates code fences,
    a thinking block and prose around the JSON; an unknown verdict word or an id missing from the reply leaves that
    clause unjudged. No usable verdict at all is NOT RUN, never a score."""
    from .text import strip_thinking
    body = strip_thinking(text or "")
    ids = {c["id"] for c in clauses}
    for obj in _json_objects(body):
        items = obj.get("clauses")
        if not isinstance(items, list):
            continue
        verdicts: dict[str, dict[str, str]] = {}
        for it in items:
            if not isinstance(it, dict):
                continue
            cid, v = str(it.get("id", "")).strip(), str(it.get("verdict", "")).strip().lower()
            if cid in ids and v in VERDICTS and cid not in verdicts:
                verdicts[cid] = {"verdict": v, "reason": " ".join(str(it.get("reason", "")).split())[:200]}
        if verdicts:
            sug = obj.get("repaired_prompt")
            return {"status": "ok", "reason": "", "verdicts": verdicts,
                    "suggestion": sug.strip() if isinstance(sug, str) else ""}
    excerpt = " ".join(body.split())[:160]
    return {"status": NOT_RUN, "reason": f"the judge reply had no usable clause verdicts (reply starts: {excerpt!r})",
            "verdicts": {}, "suggestion": ""}


def score(clauses: list[dict[str, Any]], verdicts: dict[str, dict[str, str]],
          include_low_confidence: bool = False) -> float | None:
    vals = [VERDICTS[verdicts[c["id"]]["verdict"]] for c in clauses
            if c["id"] in verdicts and (include_low_confidence or not c["low_confidence"])]
    return round(sum(vals) / len(vals), 4) if vals else None


def repaired_prompt(prompt: str, clauses: list[dict[str, Any]], verdicts: dict[str, dict[str, str]],
                    suggestion: str = "") -> tuple[str, str]:
    """(prompt, source). The model's suggestion when it gave one; otherwise the failed clauses restated first, then
    the original prompt. No failed clause = the prompt unchanged."""
    failed = [c for c in clauses if verdicts.get(c["id"], {}).get("verdict") in ("absent", "partial")]
    if not failed:
        return prompt, "unchanged (no absent or partial clause)"
    if suggestion:
        return suggestion, "judge model suggestion"
    lead = " ".join(f"Clearly show: {c['text']}." for c in failed)
    return f"{lead}\n{prompt.strip()}", "deterministic (failed clauses restated first)"


def report(clauses, parsed, sc, *, judge_model: str, frames: int, total_frames: int, source: str) -> dict[str, Any]:
    rows = []
    for c in clauses:
        v = parsed["verdicts"].get(c["id"])
        rows.append({**c, "verdict": v["verdict"] if v else "unjudged", "reason": v["reason"] if v else "",
                     "scored": bool(v) and not c["low_confidence"]})
    return {
        "status": parsed["status"] if sc is not None or parsed["status"] == NOT_RUN else NOT_RUN,
        "reason": parsed["reason"] or ("" if sc is not None else "no scored clause was judged"),
        "score": sc,
        "judge_model": judge_model,
        "frames_judged": frames,
        "frames_total": total_frames,
        "repaired_prompt_source": source,
        "notes": ["camera clauses are low-confidence for a vision model on a few still frames and are not scored",
                  "if this model also wrote the prompt the score is self-graded and biased upward; judge with a "
                  "different model family"],
        "clauses": rows,
    }


def not_run(reason: str, clauses: list[dict[str, Any]] | None = None, judge_model: str = "") -> dict[str, Any]:
    return {"status": NOT_RUN, "reason": reason, "score": None, "judge_model": judge_model, "frames_judged": 0,
            "clauses": [{**c, "verdict": "unjudged", "reason": "", "scored": False} for c in (clauses or [])]}


def dumps(rep: dict[str, Any]) -> str:
    return json.dumps(rep, ensure_ascii=False, indent=1)
