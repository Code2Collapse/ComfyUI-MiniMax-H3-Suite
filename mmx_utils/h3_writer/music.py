# PORTED FROM: https://github.com/duckyshell/ComfyUI-MiniMaxH3-Prompt-Writer backend/assembly.py
#   (MIT, Copyright (c) 2026 H3 Prompt Writer contributors): the Music3 parts of assemble_request, assemble_refinement and
#   assemble_lyrics_request.
"""Music 3: a structured caption or lyrics for MiniMax Music 3, from words only.

Changed here: the headings and the "never copy lyrics" rule of the guide are checked, and a caption that breaks them is
corrected once. Any text model will do; no picture or sound is sent.
"""

from __future__ import annotations

import re
from typing import Any

from . import jobs, service
from .host import Host
from .problems import Problem
from .session import Model, begin, model_request
from .studio_texts import MUSIC3_LYRICS_SYSTEM_WRAPPER, MUSIC3_SYSTEM_WRAPPER
from .text import normalize_unicode_text, strip_fences

HEADINGS = ("### Global Metadata", "### Vocal Details", "### Arrangement")
LIMITS = {"brief": 2000, "lyrics": 4000, "caption": 20000, "instruction": 2000}
WORDS = (250, 450)
# node, its text inputs; read from comfy_extras/nodes_minimax_music.py and comfy_api_nodes/nodes_comfy_cloud.py
TARGETS = (("MiniMaxMusic3TextEncode", "caption", "lyrics", False),
           ("ComfyCloudMiniMaxMusic3TextToAudioNode", "prompt", "lyrics", True))
MUST_FIX = ("heading", "order", "extra_heading", "empty_part", "lyrics_copied", "token", "fence")


def describe(host: Host) -> dict[str, Any]:
    return {"guide": {"id": "music3-caption-contract", "title": "MiniMax Music 3 Structured Caption",
                      "text": MUSIC3_SYSTEM_WRAPPER},
            "lyrics_guide": {"id": "music3-lyrics-contract", "title": "MiniMax Music 3 Lyrics",
                             "text": MUSIC3_LYRICS_SYSTEM_WRAPPER},
            "headings": list(HEADINGS), "limits": {**LIMITS, "words": list(WORDS)},
            "targets": [{"class": name, "caption": caption, "lyrics": lyrics, "paid": paid,
                         "dynamic": bool(host.input_options(name, caption).get("dynamicPrompts")),
                         "installed": host.node_class(name) is not None} for name, caption, lyrics, paid in TARGETS]}


def _plain(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def check_caption(caption: str, lyrics: str = "", brief: str = "") -> tuple[list[dict], list[dict]]:
    """(problems, warnings) of a caption against the guide."""
    bad, warn = [], []

    def say(out: list, code: str, message: str) -> None:
        out.append({"code": code, "where": "caption", "message": message})
    if "```" in caption:
        say(bad, "fence", "The caption has ``` marks. Remove them.")
    if "<|" in caption:
        say(bad, "token", "The caption has <| |> marks, which the music model reads as commands. Remove them.")
    found = re.findall(r"(?m)^[ \t]*(#{1,6}[ \t]*[^\n]*?)[ \t]*$", caption)
    for h in HEADINGS:
        if h not in found:
            say(bad, "heading", f"The heading {h} is missing. Add it, or press Write again.")
    known = [h for h in found if h in HEADINGS]
    if sorted(set(known), key=known.index) != [h for h in HEADINGS if h in known] or len(set(known)) != len(known):
        say(bad, "order", "The headings must come once each, in this order: " + ", ".join(HEADINGS) + ".")
    for h in found:
        if h not in HEADINGS:
            say(bad, "extra_heading", f"The heading {h[:60]} is not one of the three. Remove it.")
    first = caption.find(HEADINGS[0])
    if first > 0 and caption[:first].strip():
        say(bad, "extra_heading", f"There is text before {HEADINGS[0]}. Remove it.")
    for h, part in zip(known, re.split("|".join(r"(?m:^[ \t]*" + re.escape(h) + r"[ \t]*$)" for h in HEADINGS), caption)[1:]):
        if not part.strip():
            say(bad, "empty_part", f"There is no text under {h}. Write some.")
    body, asked = f" {_plain(caption)} ", f" {_plain(brief)} "
    for line in lyrics.splitlines():
        words = _plain(re.sub(r"\[[^\]]*\]", " ", line))
        if len(words.split()) >= 4 and f" {words} " in body and f" {words} " not in asked:
            say(bad, "lyrics_copied", f"The caption repeats a lyric line: {line.strip()[:80]}. Describe the music instead.")
            break
    words = len(re.findall(r"\b[\w'-]+\b", caption))
    if not WORDS[0] <= words <= WORDS[1]:
        say(warn, "length", f"The caption has {words} words. {WORDS[0]} to {WORDS[1]} work best.")
    if len(caption) > LIMITS["caption"]:
        say(bad, "too_long", f"The caption is longer than {LIMITS['caption']} characters. Shorten it.")
    return bad, warn


def check_lyrics(lyrics: str) -> tuple[list[dict], list[dict]]:
    bad, warn = [], []
    if len(lyrics) > LIMITS["lyrics"]:
        bad.append({"code": "too_long", "where": "lyrics", "message": f"The lyrics have {len(lyrics)} characters; "
                    f"{LIMITS['lyrics']} is the most. Shorten them."})
    if "<|" in lyrics:
        bad.append({"code": "token", "where": "lyrics", "message": "The lyrics have <| |> marks, which the music model reads as "
                    "commands. Remove them."})
    if "```" in lyrics:
        bad.append({"code": "fence", "where": "lyrics", "message": "The lyrics have ``` marks. Remove them."})
    if lyrics.strip() and not re.search(r"\[[^\]]+\]", lyrics):
        warn.append({"code": "tag", "where": "lyrics", "message": "The lyrics have no part names. Lines such as [Verse] and "
                     "[Chorus] help the model with the form of the song."})
    return bad, warn


def _text(body: dict, key: str, most: int) -> str:
    from . import routes as R
    return normalize_unicode_text(R._word(body, key, most=most)).strip()


def check(body: dict) -> dict[str, Any]:
    from . import routes as R
    caption, lyrics = (R._word(body, k, most=40000) for k in ("caption", "lyrics"))
    bad, warn = check_caption(caption, lyrics, R._word(body, "brief", most=LIMITS["brief"])) if caption.strip() else ([], [])
    more_bad, more_warn = check_lyrics(lyrics)
    return {"pass": not bad and not more_bad, "caption_words": len(re.findall(r"\b[\w'-]+\b", caption)),
            "lyrics_characters": len(lyrics), "problems": bad + more_bad, "warnings": warn + more_warn,
            "caption_for_dynamic_box": jobs.box_text(caption)["prompt_for_dynamic_box"],
            "lyrics_for_dynamic_box": jobs.box_text(lyrics)["prompt_for_dynamic_box"]}


def _question(target: str, brief: str, lyrics: str, current: str, instruction: str) -> str:
    if target == "lyrics":
        if current and not instruction:
            raise Problem("bad_request", "Say how the lyrics should change.", "instruction")
        if not current and not instruction and not brief:
            raise Problem("empty_brief", "Write a brief or an instruction for the lyrics.", "brief")
        task = "Rewrite the Current Lyrics according to the revision instruction." if current else "Create complete new Lyrics."
        return (f"Task: {task}\n\nMusic Brief:\n{brief or 'Not included.'}\n\nCurrent Lyrics:\n{current or 'None provided.'}\n\n"
                f"Revision instruction:\n{instruction or 'None provided.'}")
    if not brief:
        raise Problem("empty_brief", "Write one line that says how the music should sound.", "brief")
    if bool(current) != bool(instruction):
        raise Problem("bad_request", "To change a caption, send the current caption and say what should change.",
                      "instruction" if current else "current")
    lyrics = lyrics or "None provided."
    if not current:
        return f"Music brief:\n{brief}\n\nLyrics:\n{lyrics}"
    return (f"Original music brief:\n{brief}\n\nLyrics:\n{lyrics}\n\nCurrent caption:\n{current}\n\n"
            f"Revision instruction:\n{instruction}\n\nRevise the current caption according to the revision instruction.")


def write(body: dict, host: Host) -> dict:
    target = body.get("target", "caption")
    if target not in ("caption", "lyrics"):
        raise Problem("bad_request", "target must be caption or lyrics.", "target")
    use_brief = body.get("use_brief", True)
    if not isinstance(use_brief, bool):
        raise Problem("bad_request", "use_brief must be true or false.", "use_brief")
    brief = _text(body, "brief", LIMITS["brief"]) if use_brief or target == "caption" else ""
    lyrics = _text(body, "lyrics", LIMITS["lyrics"]) if target == "caption" else ""
    question = _question(target, brief, lyrics, _text(body, "current", LIMITS[target]),
                         _text(body, "instruction", LIMITS["instruction"]))
    data = body.get("request")
    req, to = model_request({**data, "media": "labels"} if isinstance(data, dict) else data, host)
    system = req.system_prompt_override.strip() or (MUSIC3_SYSTEM_WRAPPER if target == "caption" else MUSIC3_LYRICS_SYSTEM_WRAPPER)

    def checked(text: str) -> tuple[list, list]:
        return check_caption(text, lyrics, brief) if target == "caption" else check_lyrics(text)

    def work(job: jobs.Job, hooks: service.Hooks) -> service.Result:
        with Model(job, hooks) as model:
            text = strip_fences(model.ask(system, [{"type": "text", "text": question}]))
            hooks.phase("checking")
            bad, warn = checked(text)
            if req.repair and any(p["code"] in MUST_FIX for p in bad):
                fix = (f"{question}\n\nYour last answer:\n{text}\n\nIt breaks these rules:\n"
                       + "\n".join("- " + p["message"] for p in bad)
                       + "\n\nReturn the complete corrected text only. Keep everything else as it is.")
                again = strip_fences(model.ask(system, [{"type": "text", "text": fix}], "repairing", 0.3))
                bad_2, warn_2 = checked(again)
                if len(bad_2) < len(bad):
                    text, bad, warn = again, bad_2, warn_2
        job.extra = {"music": {"target": target, "pass": not bad, "problems": bad, "warnings": warn}}
        return model.result(text)
    return begin("music", work, req, [], to, body, host,
                 {"music": {"target": target, "pass": None, "problems": [], "warnings": []}})
