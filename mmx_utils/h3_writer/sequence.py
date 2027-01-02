# PORTED FROM: https://github.com/duckyshell/ComfyUI-MiniMaxH3-Prompt-Writer backend/sequence.py, sequence_plan.py,
#   sequence_repair.py, sequence_routes.py (MIT, Copyright (c) 2026 H3 Prompt Writer contributors)
"""Sequence: several connected H3 prompts from one brief, one per clip.

    save(body, host) / show(data)       the sequence as the page edits it
    write(sid, body, host)              a writing job: plan, missing, all, one, refine, repair

Changed here: a sequence is saved on the server after every clip, so a stop or a restart keeps what is done; the plan is
kept and can be edited; references are the tags of a capture, from the graph or from files; clips may be up to 20 s and
need no whole seconds; the work runs as one job of this pack (queue or "now" lane).
"""

from __future__ import annotations

import json
import re
import secrets
from dataclasses import dataclass, replace
from typing import Any

from . import assembly, capture as C, jobs, media, service, sequence_store as store
from . import options as O
from .guides import FL2VA_INSTRUCTION, I2VA_INSTRUCTION, L2VA_INSTRUCTION, reference_base_excerpt
from .host import Host
from .modes import ASPECT_RATIOS, REFERENCE_LIMITS, WriterError, mode_for
from .problems import Problem
from .sequence_check import COMPACT_CONTRACT, Invalid, advice, check_clip, normalize_local_timestamps, preserve_content
from .session import Model, begin, model_request
from .studio_texts import COMPACT_INSTRUCTIONS, OFFICIAL_INSTRUCTIONS, PLAN_INSTRUCTIONS

ACTIONS = ("plan", "missing", "all", "one", "refine", "repair")
LIMITS = {"clips": 60, "seconds": list(O.SECONDS), "brief": O.TEXT_LIMITS["brief"], "instructions": 32000, "direction": 4000,
          "prompt": O.TEXT_LIMITS["prompt"], "name": 120}
HISTORY = 10
REFERENCE, FIRST, LAST = "Reference", "First frame", "Last frame"
_TAG = re.compile(r"<(Picture|Video|Audio) [1-9]\d?>|first frame|last frame")
_KIND = {"Picture": "image", "Video": "video", "Audio": "audio"}


def defaults() -> dict[str, str]:
    return {"official": OFFICIAL_INSTRUCTIONS, "compact": COMPACT_INSTRUCTIONS}


# -- the sequence as data -------------------------------------------------------------------------------------------
def _tags(value: Any, item: str) -> list[str] | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) > 40 or not all(isinstance(t, str) and _TAG.fullmatch(t) for t in value):
        raise Problem("bad_request", f"{item} must be null or a list of tags such as <Picture 1>.", item)
    return list(dict.fromkeys(value))


def _whole_text(value: str, item: str) -> str:
    """Half an emoji (a lone surrogate) cannot be written into a file or sent to a model."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise Problem("bad_request", f"{item} holds half of an emoji or another broken character. Delete it, then save again.",
                      item) from None
    return value


def _word(d: dict, key: str, most: int) -> str:
    from . import routes as R
    return _whole_text(R._word(d, key, most=most), key)


def _seconds(value: Any, item: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= O.SECONDS[1]:
        raise Problem("bad_request", f"{item} must be more than 0 and at most {O.SECONDS[1]} seconds.", item)
    return int(value) if float(value).is_integer() else round(float(value), 3)


def _plan(value: Any) -> dict | None:
    if value is None:
        return None
    if not isinstance(value, dict) or not all(isinstance(value.get(k), str) and len(value[k]) <= 4000
                                              for k in ("progression", "ending")):
        raise Problem("bad_request", "plan needs progression and ending as text, or null.", "plan")
    return {k: _whole_text(value[k], "plan") for k in ("progression", "ending")} if (value["progression"] + value["ending"]).strip() else None


def _clip(c: Any, old: dict[str, dict]) -> dict[str, Any]:
    if not isinstance(c, dict):
        raise Problem("bad_request", "Every clip must be an object.", "clips")
    cid = c.get("id") or secrets.token_hex(6)
    if not isinstance(cid, str) or not re.fullmatch(r"[\w-]{1,64}", cid):
        raise Problem("bad_request", "A clip id holds only letters, numbers, - and _.", "clips")
    was = old.get(cid, {})
    prompt = _word(c, "prompt", LIMITS["prompt"])
    same = prompt == was.get("prompt")
    history = list(was.get("history", []))
    if not same and was.get("prompt", "").strip():
        history = [was["prompt"], *history][:HISTORY]
    return {"id": cid, "seconds": _seconds(c.get("seconds"), "clips.seconds"), "direction": _word(c, "direction", LIMITS["direction"]),
            "prompt": prompt, "references": _tags(c.get("references"), "clips.references"), "plan": _plan(c.get("plan")),
            "attention": was.get("attention", "") if same else "", "todo": bool(was.get("todo")) and same, "history": history}


def _clips_for(total: Any, each: Any) -> list[dict]:
    each = _seconds(5 if each is None else each, "clip_seconds")
    if isinstance(total, bool) or not isinstance(total, (int, float)) or not 0 < total <= LIMITS["clips"] * each:
        raise Problem("bad_request", f"Give clips, or total_seconds from above 0 to {LIMITS['clips'] * each:g} for clips of {each:g} s.",
                      "total_seconds")
    out, left = [], round(float(total), 3)
    while left > 0.001:
        out.append({"seconds": min(each, left)})
        left = round(left - each, 3)
    return out


def save(body: dict, host: Host) -> dict[str, Any]:
    s = body.get("sequence")
    if not isinstance(s, dict):
        raise Problem("bad_request", "sequence must be an object.", "sequence")
    with store.LOCK:
        was = store.load(body["id"]) if body.get("id") else None
        if was is not None:
            _not_running(was["id"], host)
            _same_revision(was, body)
        old = {c["id"]: c for c in was["sequence"]["clips"]} if was else {}
        rows = s.get("clips")
        rows = _clips_for(s.get("total_seconds"), s.get("clip_seconds")) if rows is None else rows
        if not isinstance(rows, list) or not 1 <= len(rows) <= LIMITS["clips"]:
            raise Problem("bad_request", f"A sequence has 1 to {LIMITS['clips']} clips.", "clips")
        clips = [_clip(c, old) for c in rows]
        if len({c["id"] for c in clips}) != len(clips):
            raise Problem("bad_request", "Two clips have the same id.", "clips")
        form, ratio = s.get("format", "official"), s.get("ratio", ASPECT_RATIOS[0])
        if not isinstance(form, str) or form not in defaults():
            raise Problem("bad_request", "format must be official or compact.", "format")
        if ratio not in ASPECT_RATIOS:
            raise Problem("bad_request", f"ratio must be one of {', '.join(ASPECT_RATIOS)}.", "ratio")
        own = _word(s, "instructions", LIMITS["instructions"])
        own = "" if own.strip() in (t.strip() for t in defaults().values()) else own    # so it follows the format
        ends = {}
        for key in ("first", "last"):
            tag = s.get(key) or None
            if tag is not None and not (isinstance(tag, str) and re.fullmatch(r"<Picture [1-9]\d?>|first frame|last frame", tag)):
                raise Problem("bad_request", f"{key} must be null or the tag of a picture.", key)
            ends[key] = tag
        tags = was["tags"] if was else []
        if body.get("capture_id"):
            tags = list(_references(C.get(_word(body, "capture_id", 64))))
        data = {"id": was["id"] if was else secrets.token_hex(16), "revision": was["revision"] if was else 0, "tags": tags,
                "sequence": {
                    "name": " ".join(_word(s, "name", LIMITS["name"]).split()) or "Sequence", "brief": _word(s, "brief", LIMITS["brief"]),
                    "instructions": own, "format": form, "ratio": ratio,
                    "trigger_line": " ".join(_word(s, "trigger_line", O.TEXT_LIMITS["trigger_line"]).split()),
                    "files": _files(s.get("files")), "references": _tags(s.get("references"), "references"), **ends, "clips": clips}}
        for i in range(len(clips)):                     # before the file is written, so a refused save changes nothing
            assets_of(conditioning(data["sequence"], i, tags)[1], i)
        return show(store.save(data), host)


def _files(value: Any) -> list[dict]:
    """Kept for the page only: to prepare the same references again after a restart. They are checked when they are read."""
    keys = {"kind": str, "name": str, "subfolder": str, "type": str, "sound": bool}
    value = [] if value is None else value
    if not isinstance(value, list) or len(value) > REFERENCE_LIMITS["total"] or not all(
            isinstance(f, dict) and all(isinstance(v, keys.get(k, ())) and len(str(v)) <= 1024 for k, v in f.items()) for f in value):
        raise Problem("bad_request", "files must be the list that was sent to /capture/files.", "files")
    for v in (v for f in value for v in f.values() if isinstance(v, str)):
        _whole_text(v, "files")
    return value


def _same_revision(data: dict, body: dict) -> None:
    if body.get("revision") is not None and body["revision"] != data["revision"]:
        raise Problem("sequence_changed", "This sequence was changed somewhere else. Load it again, then repeat your change.",
                      data["id"], "reload", "Load again")


_RUNNING: dict[str, str] = {}           # sequence -> its last writing job


def _job_of(sid: str, host: Host) -> str | None:
    try:
        job = jobs.get(_RUNNING.get(sid, ""))
    except Problem:
        return None
    jobs.refresh(job, host)
    return job.id if job.state in jobs.OPEN else None


def _not_running(sid: str, host: Host) -> None:
    job = _job_of(sid, host)
    if job:
        raise Problem("queue_busy", "This sequence is being written. Wait for it, or stop it first.", sid, "cancel_job", "Stop it",
                      job_id=job)


def remove(sid: str, host: Host) -> dict:
    with store.LOCK:
        _not_running(sid, host)
        store.remove(sid)
    return {}


def timeline(seq: dict) -> list[dict]:
    out, start = [], 0
    for i, c in enumerate(seq["clips"]):
        end = round(start + c["seconds"], 3)
        end = int(end) if float(end).is_integer() else end
        out.append({**c, "index": i + 1, "start": start, "end": end})
        start = end
    return out


def conditioning(seq: dict, index: int, tags: list[str]) -> tuple[str, list[tuple[str, str]]]:
    """(H3 mode of this clip, [(tag in the capture, role)])."""
    clip, ends = seq["clips"][index], (seq["first"], seq["last"])
    chosen = clip["references"] if clip["references"] is not None else seq["references"] if seq["references"] is not None else \
        [t for t in tags if t.startswith("<") and t not in ends]
    items = [(t, REFERENCE) for t in chosen]
    if index == 0 and seq["first"]:
        items.insert(0, (seq["first"], FIRST))
    if index == len(seq["clips"]) - 1 and seq["last"]:
        items.append((seq["last"], LAST))
    roles = {r for _, r in items}
    mode = "Reference" if chosen else "FL2VA" if {FIRST, LAST} <= roles else "I2VA" if FIRST in roles else \
        "L2VA" if LAST in roles else "T2VA"
    return mode, items


def assets_of(items: list[tuple[str, str]], index: int) -> list[dict[str, Any]]:
    """The references of one clip with the numbers they have in that clip's prompt, or a Problem when H3 cannot take them."""
    out = _numbered(items)
    if len(out) > REFERENCE_LIMITS["total"] or any(sum(a["type"] == k for a in out) > REFERENCE_LIMITS[k] for k in _KIND.values()):
        raise Problem("too_many_references", f"Clip {index + 1} has {len(out)} references. H3 takes at most 9 pictures, 3 videos and "
                      "3 sounds, 12 in total. Take some out.", "references")
    return out


def _numbered(items: list[tuple[str, str]]) -> list[dict[str, Any]]:
    count = {"Picture": 0, "Video": 0, "Audio": 0}
    out = []
    for tag, role in items:
        label = tag[1:].split()[0] if tag.startswith("<") else "Picture"
        count[label] += 1
        out.append({"reference": f"<{label} {count[label]}>", "from": tag, "conditioning": role, "type": _KIND[label]})
    return out


def with_trigger(prompt: str, line: str) -> str:
    return f"{line}\n\n{prompt}" if line and prompt.strip() else prompt


def show(data: dict, host: Host) -> dict[str, Any]:
    seq, rows = data["sequence"], []
    compact = seq["format"] == "compact"
    for i, c in enumerate(timeline(seq)):
        mode, items = conditioning(seq, i, data["tags"])
        assets, problem = _numbered(items), ""
        try:
            assets_of(items, i)
            if c["prompt"].strip():
                check_clip(c["prompt"], mode, c["seconds"], assets, seq["format"])
        except Invalid as e:
            problem = advice(e, assets, c["seconds"], compact)
        except Problem as e:                            # shown, not raised: it must load to be repaired
            problem = e.message
        text = with_trigger(c["prompt"], seq["trigger_line"])
        rows.append({**c, "mode": mode, "problem": problem, "text": text,
                     "text_for_dynamic_box": jobs.box_text(text)["prompt_for_dynamic_box"],
                     "media": [{"tag": a["reference"], "from": a["from"], "role": a["conditioning"]} for a in assets]})
    return {"id": data["id"], "revision": data["revision"], "changed": data["changed"], "job_id": _job_of(data["id"], host),
            "total_seconds": rows[-1]["end"], "unfinished": [c["id"] for c in rows if _unfinished(c)], "tags": data["tags"],
            "sequence": {**seq, "instructions": seq["instructions"].strip() or defaults()[seq["format"]], "clips": rows}}


def _unfinished(c: dict) -> bool:
    return c["todo"] or not c["prompt"].strip() or bool(c["attention"])


# -- the conversations ----------------------------------------------------------------------------------------------
def _references(cap: C.Capture) -> dict[str, media.Reference]:
    """tag -> reference, keyframes as "first frame" / "last frame"."""
    out = {}
    for s, k, tag in C.shown(cap.sockets):
        if not s.items:
            raise Problem("capture_not_ready", "The references are not prepared yet.", "", "prepare", "Prepare references")
        source = f"the sound of {s.soundtrack_of}" if s.soundtrack_of else {"image": "images", "video": "video"}.get(s.kind, "audio")
        out[tag] = replace(s.items[k], ref=tag, source=source, timestamps=list(s.items[k].timestamps), sent=False)
    return out


@dataclass
class Clip:
    """One clip ready to be asked for."""
    system: str
    parts: list[dict]
    mode: str
    seconds: float
    assets: list[dict]
    format: str

    def check(self, text: str) -> str:
        return check_clip(text, self.mode, self.seconds, self.assets, self.format)


class Writer:
    """Builds the questions of one job. refs: tag in the capture -> reference."""

    def __init__(self, data: dict, req: service.Request, refs: dict[str, media.Reference], visual: bool, audio: bool, report: list):
        self.data, self.req, self.refs, self.visual, self.audio, self.report = data, req, refs, visual, audio, report
        self._guides: dict[str, str] = {}

    @property
    def seq(self) -> dict:
        return self.data["sequence"]

    def guide(self, mode: str) -> str:
        m = mode_for(mode)
        if m.guide not in self._guides:
            texts = service.guide_texts(self.req, m, self.report)
            parts = [texts["reference"]] + ([reference_base_excerpt(texts["base"])] if texts["base_official"] else []) \
                if m.guide == "reference" else [texts["base"]]
            self._guides[m.guide] = "\n\n".join(p for p in parts if p)
        return self._guides[m.guide]

    def clip(self, index: int, action: str = "", instruction: str = "") -> Clip:
        seq, rows = self.seq, timeline(self.seq)
        compact, c, n, total = seq["format"] == "compact", rows[index], len(rows), rows[-1]["end"]
        mode, items = conditioning(seq, index, self.data["tags"])
        assets = assets_of(items, index)
        parts, bindings = [], []
        for a in assets:
            r = replace(self.refs[a["from"]], ref=a["reference"])
            r.sent = bool(r.data) and (self.audio if r.kind == "audio" else self.visual)
            what = r.manifest_line().split(": ", 1)[1]
            named = f" (the brief calls it {a['from']})" if a["from"] != a["reference"] else ""
            bindings.append(f"{a['reference']}{named}, {a['conditioning']}: {what}")
            if r.sent:
                parts += [{"type": "text", "text": f"{assembly._binding(r)} Role: {a['conditioning']}."},
                          {"type": "audio" if r.kind == "audio" else "image", "mime": r.mime, "data": r.data, "ref": r.ref}]
        seconds, start = c["seconds"], c["start"]
        position = "only / final" if n == 1 else "first" if index == 0 else "final" if index == n - 1 else "middle"
        before = next((r for r in reversed(rows[:index]) if r["prompt"].strip() and not r["todo"]), None)
        after = next((r for r in rows[index + 1:] if r["prompt"].strip() and not r["todo"]), None)
        text = f"SEQUENCE INSTRUCTIONS FOR THIS REQUEST\n{seq['instructions'].strip() or defaults()[seq['format']]}\n\n"
        text += ("PRECEDING CLIP CONTEXT — continue its end state; do not replay it. "
                 "Its labels and times belong to that preceding clip, not the current target.\n"
                 + (f"Preceding global end: {before['end']:g}s. Gap before current clip: {start - before['end']:g}s.\n" if before else "")
                 + f"<preceding_clip>\n{before['prompt'] if before else 'None — establish the opening.'}\n</preceding_clip>")
        if after:
            text += (f"\n\nFOLLOWING KEEP CLIP — approach its opening; do not perform its actions now. Global start: {after['start']:g}s; "
                     f"gap after current clip: {after['start'] - c['end']:g}s. Its media labels and times belong to its own request.\n"
                     f"<following_clip>\n{after['prompt']}\n</following_clip>")
        if action == "refine":
            text += f"\n\nCURRENT PROMPT\n{c['prompt']}\n\nREFINE INSTRUCTION\n{instruction}"
        outline = "\n".join(f"C{r['index']} · {r['start']:g}–{r['end']:g}s · {r['direction']}" for r in rows)
        text += (f"\n\nCREATIVE BRIEF (whole sequence)\n{seq['brief']}\n\n"
                 f"SEQUENCE HORIZON — context only, not output\n"
                 f"Total duration: {total:g}s. Current chunk: {index + 1} of {n} ({position}).\n"
                 f"Global range: {start:g}–{c['end']:g}s. Remaining after this clip: {total - c['end']:g}s.\n"
                 f"Local target duration: {seconds:g}s; output timeline: 0–{seconds:g}s.\n"
                 "Timestamp syntax is MM:SS.mmm (minutes:seconds.milliseconds). Five seconds is 00:05.000; "
                 "05:00.000 means five minutes. These short clips always use 00 minutes. "
                 "For an event within the opening shot, write its time inside the action prose, for example: "
                 "[Shot 1] She walks. At 00:05.000, she turns. Do not put a cut timestamp on [Shot 1].\n"
                 f"Absolute event time t maps to local t - {start:g} only when it falls in this interval.\n"
                 f"Global first frame: {'assigned to opening only' if seq['first'] else 'none'}. "
                 f"Global last frame: {'reserved for final clip only' if seq['last'] else 'none'}.\n"
                 f"SEQUENCE OUTLINE (global intervals and user directions)\n{outline}\n\n"
                 f"CURRENT TARGET\nChunk Direction: {c['direction'] or 'None'}\n"
                 f"Aspect ratio: {seq['ratio']}\nH3 profile: {mode}\n\n"
                 "CURRENT EFFECTIVE CONDITIONING — only these assets are supplied\n" + ("\n".join(bindings) or "None") + "\n\n"
                 f"WRITE THIS TARGET ONLY: {seconds:g} seconds, local 0–{seconds:g}s, {position} interval of the sequence; "
                 f"{n - index - 1} clips remain afterward. "
                 + ("Use plain descriptive prose for this target. " if compact else
                    "Use [Shot 1] for this continuous target unless the user requested cuts. ")
                 + "Honor explicit camera requests but otherwise add no camera moves. "
                 + ("Match the supplied last frame at this target's end. " if index == n - 1 and seq["last"] else "")
                 + "Continue from the preceding clip's end state without replaying it. Use only current media labels. "
                 + ("Return a standalone natural-language description followed by overall_soundscape and non_diegetic_music. " if compact
                    else "Return the official guide's complete sections for this local clip only. "
                    + ("Include standalone Picture definitions for supplied first/last keyframes; other images define Subjects. "
                       if mode == "Reference" else "Use the three Base fields and the selected profile's exact alignment instruction. ")))
        if c["plan"] and action != "refine":
            text += _interval(c["plan"], [r["plan"] for r in rows[index + 1:] if r["plan"]], compact)
        text += "\nCamera continuity: retain the existing viewpoint; no tracking, zoom, pan, dolly or cut unless explicitly requested by the user.\n"
        if mode == "Reference" and not compact:
            text += ("Accepted neighboring prompts supply scene context, not a source video. Classify this target using only its effective media: "
                     "video editing/continuation requires an actual Video asset; keyframe completion applies when First or Last is supplied.\n")
        text += (COMPACT_CONTRACT if compact else media_contract(mode, assets, seconds)) + "\n"
        example = min(5, int(seconds)) or 0
        text += (f"FINAL LOCAL CHECK: all output times belong to 0–{seconds:g} seconds, never the global sequence clock. "
                 f"For this {start:g}–{c['end']:g}s interval, global {start + example:g}s would be local 00:{example:02d}.000, after "
                 f"subtracting {start:g}s. Translate any actual requested event accordingly; this conversion example does not request a new "
                 "event. Keep media roles exactly as listed for this target. An appearance reference is not a first/last frame, even if a "
                 "neighboring prompt used the same Picture number for a frame.\n")
        return Clip(COMPACT_CONTRACT if compact else self.guide(mode), [*parts, {"type": "text", "text": text}], mode, seconds, assets,
                    seq["format"])

    def repair(self, clip: Clip, prompt: str, failure: Invalid) -> tuple[str, list[dict]]:
        payload = json.dumps({"original_prompt": prompt, "validator_problems": failure.problems, "mode": clip.mode,
                              "output_format": clip.format, "duration_seconds": clip.seconds,
                              "references": [{k: a[k] for k in ("reference", "conditioning", "type")} for a in clip.assets]},
                             ensure_ascii=False)
        if clip.format == "compact":
            ask = ("This is the only format correction attempt. Remove official section headings from the original prompt. "
                   "Keep all scene descriptions, dialogue, timing, sound, camera intent and style verbatim. Do not plan, add content, or rewrite the scene. "
                   "Keep overall_soundscape and non_diegetic_music as the final two fields, with their content unchanged. Return the full Compact prompt.\n")
        else:
            ask = ("Correct only objective H3 contract/format violations in the supplied model output. This is the sole repair attempt. "
                   "Preserve scene facts, actions, progression, dialogue/monologue verbatim, timing intent, camera intent and style. "
                   "Do not add events or visual facts, move actions between intervals, invent missing prose, or creatively improve the prompt. "
                   "Keep the entire narrative, overall_soundscape and non_diegetic_music fields unchanged. "
                   "Do not plan or generate another scene. Use existing descriptions for missing definitions; if a binding cannot be established "
                   "without guessing, leave it unresolved. Return the full corrected H3 prompt only.\n"
                   + media_contract(clip.mode, clip.assets, clip.seconds) + "\n")
        return clip.system, [*clip.parts[:-1], {"type": "text", "text": ask + payload}]

    def plan(self, targets: list[int]) -> tuple[str, list[dict]]:
        seq, intervals = self.seq, []
        for i, row in enumerate(timeline(seq)):
            item = {"interval": i + 1, "global_seconds": [row["start"], row["end"]], "direction": row["direction"], "generate": i in targets}
            if i not in targets and row["prompt"].strip():
                item["KEEP existing prompt"] = row["prompt"]
            elif i not in targets and row["plan"]:
                item["KEEP existing plan"] = row["plan"]
            intervals.append(item)
        text = json.dumps({
            "brief": seq["brief"], "sequence_instructions": seq["instructions"].strip() or defaults()[seq["format"]],
            "first_frame": "opening only, pixels not supplied to this planning call" if seq["first"] else None,
            "last_frame": "final only, pixels not supplied to this planning call" if seq["last"] else None,
            "intervals": intervals, "required_step_count": len(targets),
            "planning_task": "Use the supplied Sequence Instructions for creative constraints, not their final H3 output format. "
                             "This call only allocates time. Return exactly {\"steps\":[{\"progression\":\"development or sustained activity\","
                             "\"ending\":\"state at the boundary\"}]} "
                             f"with exactly {len(targets)} steps, one per generate=true interval. Do not combine or omit intervals even for a "
                             "sparse brief; allocate continued development or a sustained state. Do not write H3 prompts."}, ensure_ascii=False)
        return PLAN_INSTRUCTIONS, [{"type": "text", "text": text}]


def media_contract(mode: str, assets: list[dict], seconds: float) -> str:
    if mode != "Reference":
        line = {"I2VA": I2VA_INSTRUCTION, "FL2VA": FL2VA_INSTRUCTION, "L2VA": L2VA_INSTRUCTION}.get(mode)
        return "Use the selected Base profile's exact frame alignment and three required fields." + (
            f" The first line must be exactly this sentence, where N is the number of the final shot: {line.replace('S.SS', f'{seconds:.2f}')}"
            if line else "")
    types = ["reference generation"]
    if any(a["conditioning"] in (FIRST, LAST) for a in assets):
        types.insert(0, "keyframe completion")
    if any(a["type"] == "video" for a in assets):
        types += ["video editing", "video continuation"]
    if any(a["type"] == "audio" for a in assets):
        types += ["audio reuse", "audio reference"]
    return ("Allowed summary task types for this request: " + ", ".join(types) + ". "
            "No other task types are possible with these inputs. Include keyframe completion when a First or Last frame is supplied. "
            "Neighboring prompt text is not a Video input. Define every supplied First/Last Picture on its own line in subject_definitions; "
            "bind other used reference labels to their subjects there before using them in the narrative.")


def _interval(step: dict, later: list[dict], compact: bool) -> str:
    pending = "\n".join(f"- {p['progression']} → {p['ending']}" for p in later) or "None"
    return ("\n\nTEMPORAL PLAN — internal allocation, not output sections\n"
            f"This interval: {step['progression']}\nIntended ending: {step['ending']}\n"
            f"Reserved for later generated intervals:\n{pending}\n"
            "Start from the actual preceding clip's ending, or establish the opening from the brief and supplied first frame. "
            "Accepted prompts and effective media are evidence; this plan is only an allocation. If a planned event has already happened, "
            "continue its achieved state without replay. Fit any following KEEP prompt's opening. "
            + ("Write the development and ending in natural-language prose, with enough scene context to stand alone.\n" if compact else
               "Write the development and ending inside the official H3 fields, with enough scene context to stand alone.\n"))


def parse_plan(text: str, intervals: list[int]) -> list[dict[str, str]]:
    """The steps of a plan, one per interval, or a WriterError. A gap is never filled by guessing."""
    def no(why: str) -> WriterError:
        return WriterError(f"The model gave no usable plan: {why}. No clip was changed. Try again, or write the plan yourself.")
    value = text.strip()
    if fence := re.fullmatch(r"```(?:json)?\s*\n([\s\S]*?)\n```", value):
        value = fence[1]
    try:
        steps = json.loads(value)["steps"]
    except (ValueError, KeyError, TypeError, RecursionError):
        raise no("its answer is not the JSON that was asked for") from None
    if not isinstance(steps, list) or len(steps) != len(intervals):
        raise no(f"it has {len(steps) if isinstance(steps, list) else 0} steps for {len(intervals)} clips")
    out = []
    for n, step in zip(intervals, steps):
        if not isinstance(step, dict) or step.get("interval", n) != n or not all(
                isinstance(step.get(k), str) and 0 < len(step[k].strip()) <= 4000 for k in ("progression", "ending")):
            raise no(f"the step for clip {n} is not complete")
        out.append({k: step[k].strip() for k in ("progression", "ending")})
    return out


# -- the job --------------------------------------------------------------------------------------------------------
def write(sid: str, body: dict, host: Host) -> dict[str, Any]:
    action = body.get("action")
    if action not in ACTIONS:
        raise Problem("bad_request", f"action must be one of: {', '.join(ACTIONS)}.", "action")
    data = store.load(sid)
    _not_running(sid, host)
    _same_revision(data, body)
    clips = data["sequence"]["clips"]
    if not data["sequence"]["brief"].strip():
        raise Problem("empty_brief", "Write one line that says what happens in the whole sequence.", "brief")
    instruction = _word(body, "instruction", O.TEXT_LIMITS["instruction"]).strip()
    targets = _targets(clips, action, body, instruction)
    request = body.get("request")
    cap = C.get(_word(request if isinstance(request, dict) else {}, "capture_id", 64))
    refs = _references(cap)
    data["tags"] = list(refs)
    used = [tag for i in targets for tag, _ in conditioning(data["sequence"], i, data["tags"])[1]] if action != "plan" else []
    for i in range(len(clips)):
        for tag, _ in conditioning(data["sequence"], i, data["tags"])[1]:
            if tag not in refs:
                raise Problem("unknown_reference", f"Clip {i + 1} uses {tag}, but the prepared references do not have it. Add it, or "
                              "take it out of the clip.", tag)
    sent = [replace(refs[t]) for t in dict.fromkeys(used)]
    for i in targets if action != "plan" else []:
        assets_of(conditioning(data["sequence"], i, data["tags"])[1], i)
    req, to = model_request(request, host, sent)

    def start(d: dict) -> None:
        d["tags"] = list(refs)

    def work(job: jobs.Job, hooks: service.Hooks) -> service.Result:
        return _work(sid, action, targets, instruction, body.get("replan") is True, start, refs, job, hooks)
    ids = [clips[i]["id"] for i in targets]
    with store.LOCK:                                    # model_request can take a while, and a save was possible until here
        _not_running(sid, host)
        if store.load(sid)["revision"] != data["revision"]:
            raise Problem("sequence_changed", "This sequence was saved again while the writing was prepared, so nothing was written. "
                          "Load it again, then press Write again.", sid, "reload", "Load again")
        out = begin("sequence", work, req, sent, to, body, host, {"sequence": _progress(sid, action, None, 0, len(ids), [])}, cap)
        _RUNNING[sid] = out["job_id"]
        while len(_RUNNING) > 100:
            del _RUNNING[next(iter(_RUNNING))]
    return {**out, "clips": ids}


def _targets(clips: list[dict], action: str, body: dict, instruction: str) -> list[int]:
    everyone = range(len(clips))
    if action == "all":
        return list(everyone)
    if action in ("missing", "plan"):
        out = [i for i in everyone if (_unfinished(clips[i]) if action == "missing" else
                                       body.get("replan") is True or not clips[i]["prompt"].strip())]
        if not out:
            raise Problem("bad_request", "Every clip is written. Use all to write them again." if action == "missing" else
                          "Every clip has a text, so nothing is left to plan. Send replan to plan all of them again.", "action")
        return out
    i = next((i for i in everyone if clips[i]["id"] == body.get("clip_id")), None)
    if i is None:
        raise Problem("bad_request", "This clip is not in the sequence any more. Load the sequence again.", "clip_id", "reload",
                      "Load again")
    if action in ("refine", "repair") and not clips[i]["prompt"].strip():
        raise Problem("bad_request", "This clip has no text yet. Write it first.", "clip_id")
    if action == "refine" and not instruction:
        raise Problem("bad_request", "Say what should change in this clip.", "instruction")
    return [i]


def _progress(sid: str, action: str, clip_id: str | None, index: int, of: int, done: list[str], stopped: str = "") -> dict:
    return {"id": sid, "action": action, "clip_id": clip_id, "index": index, "of": of, "done": list(done), "stopped": stopped}


def _keep(sid: str, clip_id: str, prompt: str, attention: str = "") -> dict:
    """Save the new text of one clip; the old one goes to its history."""
    def how(d: dict) -> None:
        c = next(c for c in d["sequence"]["clips"] if c["id"] == clip_id)
        if c["prompt"].strip() and c["prompt"] != prompt:
            c["history"] = [c["prompt"], *c["history"]][:HISTORY]
        c.update(prompt=prompt, attention=attention, todo=False)
    return store.change(sid, how)


def _work(sid, action, targets, instruction, replan, start, refs, job, hooks) -> service.Result:
    data = store.change(sid, start)
    clips = data["sequence"]["clips"]
    done: list[str] = []

    def at(k: int, stopped: str = "") -> None:
        job.extra = {"sequence": _progress(sid, action, clips[targets[k]]["id"], k + 1, len(targets), done, stopped)}
    with Model(job, hooks) as model:
        writer = Writer(data, job.request, refs, model.visual, model.audio, model.report)
        need = [i for i in targets if replan or not clips[i]["plan"]] if action in ("plan", "missing", "all", "one") else []
        if need and (action == "plan" or len(clips) > 1):
            steps = parse_plan(model.ask(*writer.plan(need), "planning", live=False,
                                         max_tokens=max(job.request.max_tokens, min(16384, 500 + 250 * len(need)))), [i + 1 for i in need])

            def planned(d: dict) -> None:
                for i, step in zip(need, steps):
                    d["sequence"]["clips"][i]["plan"] = step
            writer.data = data = store.change(sid, planned)
            clips = data["sequence"]["clips"]
        if action == "plan":
            done += [clips[i]["id"] for i in targets]
            at(len(targets) - 1)
            return model.result("\n".join(f"{i + 1}. {clips[i]['plan']['progression']} -> {clips[i]['plan']['ending']}" for i in targets
                                          if clips[i]["plan"]))
        if action == "all":                             # only now: until the plan is there, no clip is changed
            def again(d: dict) -> None:
                for c in d["sequence"]["clips"]:
                    c["todo"] = bool(c["prompt"].strip())
            writer.data = data = store.change(sid, again)
            clips = data["sequence"]["clips"]
        for k, i in enumerate(targets):
            at(k)
            text, attention = _one(writer, model, hooks, sid, clips[i], i, action, instruction)
            writer.data = data = _keep(sid, clips[i]["id"], text, attention)
            clips = data["sequence"]["clips"]
            if attention:
                at(k, f"Clip {i + 1} needs a look, so the next clips were not written. {attention}")
                break
            done.append(clips[i]["id"])
            at(k)
        return model.result("\n\n".join(with_trigger(clips[i]["prompt"], data["sequence"]["trigger_line"]) for i in targets
                                        if clips[i]["id"] in done))


def _one(writer: Writer, model: Model, hooks, sid: str, c: dict, index: int, action: str, instruction: str) -> tuple[str, str]:
    """(text, what needs a look or '') of one clip: ask, check, correct the format once."""
    clip = writer.clip(index, action, instruction)
    raw = c["prompt"] if action == "repair" else model.ask(clip.system, clip.parts)
    hooks.phase("checking")
    try:
        text = clip.check(raw)
        if action == "repair":
            raise WriterError(f"The format of clip {index + 1} is fine, so there is nothing to repair. Use refine to change what it says.")
        return text, ""
    except Invalid as e:
        failure = e
    compact = clip.format == "compact"
    if not (failure.repairable or action == "repair") or not (writer.req.repair or action == "repair"):
        return raw, advice(failure, clip.assets, clip.seconds, compact)
    try:
        fixed = model.ask(*writer.repair(clip, raw, failure), "repairing", 0.3)
        hooks.phase("checking")
    except WriterError:
        if action != "repair":                          # the text itself is there: keep it, then report the error
            _keep(sid, c["id"], raw, advice(failure, clip.assets, clip.seconds, compact))
        raise
    try:
        text = clip.check(fixed)
        if failure.repairable:
            preserve_content(_times(raw, clip.seconds), text, clip.mode, clip.format)
        return text, ""
    except Invalid as e:
        return raw, advice(e, clip.assets, clip.seconds, compact)


def _times(raw: str, seconds: float) -> str:
    try:
        return normalize_local_timestamps(raw, seconds)
    except Invalid:
        return raw
