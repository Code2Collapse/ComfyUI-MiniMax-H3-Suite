"""Offline H3 prompt in the guide structure, without any model (ours).

It lays the brief out in the mode's official structure and assigns every connected reference its role. It never adds
facts the brief does not state: it is a correct skeleton to edit or to hand to a model, not a rich description.
"""

from __future__ import annotations

import re

from .guides import FL2VA_INSTRUCTION, I2VA_INSTRUCTION, L2VA_INSTRUCTION
from .media import PLATE_AUDIO_SOURCE, Reference
from . import lip_guide as LG
from .change_words import change_wording, on_screen_change
from .modes import Mode, mode_for, task_label
from .references import canonical_reference_tags

# overall_soundscape takes ambience and physical / non-verbal sounds; speech stays in the description (guide 4.6)
_SOUND_WORDS = re.compile(r"(?i)\b(?:sounds?|noises?|hums?|humming|roars?|footsteps|ambience|ambient|silence|silent|"
                          r"audible|hears?|echo(?:es)?|thunder|crackl\w*|rustl\w*|clatter\w*|bangs?|thuds?)\b")
_MUSIC_WORDS = re.compile(r"(?i)\b(?:music|score|song|soundtrack|melody|orchestra\w*|piano|guitar|beat|drums?)\b")


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?;])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _sentence(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return text
    text = text[0].upper() + text[1:]
    text = text[:-1] + "." if text[-1] == ";" else text
    return text if text[-1] in ".!?\"'>" else text + "."


def _speaker_ids(text: str) -> str:
    """Guide 4.4: a speaker ID before every <d>...</d>. The template has one speaker unless the brief already
    numbers them."""
    if re.search(r"\(S\d+", text):
        return text
    return re.sub(r"(?i)(?<!\) )<d>", "(S1) <d>", text)


def _soundscape(brief: str) -> str:
    picked = [s for s in _sentences(brief)
              if _SOUND_WORDS.search(s) and not _MUSIC_WORDS.search(s) and "<d>" not in s.lower()]
    if picked:
        return " ".join(_sentence(s) for s in picked)
    return "Ambient sound consistent with the described scene, with no sound events beyond those in the brief."


_NO_MUSIC = re.compile(r"(?i)\b(?:no|without|not any|avoid)\b[^.;]{0,20}\b(?:music|score|soundtrack|song)\b")


def _music(brief: str) -> str:
    picked = [s for s in _sentences(brief) if _MUSIC_WORDS.search(s) and not _NO_MUSIC.search(s)]
    return " ".join(_sentence(s) for s in picked) if picked else "N/A"


_FACE_WORDS = re.compile(
    r"(?i)\b(?:faces?|heads?|mouths?|lips?|muzzles?|snouts?|jaws?|noses?|beaks?|eyes?|teeth|m[ae]n|wom[ae]n|persons?|people|"
    r"boys?|girls?|child(?:ren)?|kids?|bab(?:y|ies)|infants?|actors?|actress(?:es)?|performers?|characters?|humans?|"
    r"singers?|dancers?|speakers?|animals?|creatures?|monsters?|apes?|monkeys?|dogs?|cats?|horses?)\b")
_KEYFRAME_WORDS = re.compile(r"(?i)\b(?:first|last|opening|final|key)[\s-]*frame\b|\bkeyframe\b|\bstoryboard\b|"
                             r"\bcomposition\b")
# a part, not a whole subject: its look goes onto the subject in the plate (guide 4.1 attribute_transfer)
_PARTS = (r"(?:faces?|heads?|mouths?|lips?|muzzles?|snouts?|jaws?|noses?|beaks?|eyes?|ears?|hair|hands?|arms?|legs?|feet|"
          r"skin|clothes|clothing|costumes?|outfits?|shirts?|jackets?|hats?|masks?|teeth|tails?)\b")
_HOLDS = r"with|wearing|holding|carrying|covering|touching|hiding|showing|raising|waving|scratching|rubbing|who|whose|that"
_PART_REPLACED = re.compile(
    r"(?i)\b(?:replac\w*|swap|change|exchange|switch|substitute)\s+(?:only\s+)?(?:(?!(?:by|from|in|into|to|of|on|for|" + _HOLDS
    + r")\b)[\w'-]+\s+){0,5}?" + _PARTS + r"|\b(?:face|head)[\s-]*swap|"
    r"\b" + _PARTS + r"(?:\s*\b(?:of|in)\s+(?:[\w'-]+\s+|<Video \d+>\s*){1,3}){0,2}\s*\b(?:is|are|gets?|be)\s+(?:replaced|swapped)")
_PART_HELD = re.compile(r"(?i)\b(?:" + _HOLDS + r")\s+(?:[\w'-]+\s+){0,3}$")
_NEGATED = re.compile(r"(?i)\b(?:no|not|never|without|\w+n't)\s+(?:\w+\s+)?$")


# "the actor's mouth becomes the ape mouth": a part on both sides ("his face becomes sad" is no replacement)
_PART_BECOMES = re.compile(
    r"(?i)\b" + _PARTS + r"(?:\s+(?:of|in)\s+(?:[\w'-]+\s+|<Video \d+>\s*){1,3})?\s*\b(?:becomes?|(?:turns?|changes?|"
    r"transforms?|morphs?)\s+into)\s+(?:(?!(?:" + _HOLDS + r")\b)[\w'-]+\s+){0,6}?(?:" + _PARTS + r"|<Picture \d+>)")
# "give the man the simian mouth of <Picture 1>"
_PART_GIVEN = re.compile(
    r"(?i)\b(?:give|gives|put|puts|add|apply|transfer|use|copy|paste|place|gets?|has|have)\s+(?:(?!(?:" + _HOLDS
    + r")\b)[\w'-]+\s+){0,7}?" + _PARTS + r"(?:\s+and\s+(?:[\w'-]+\s+){0,2}" + _PARTS + r")?\s+(?:(?:shown|seen)\s+)?"
    r"(?:of|from|in)\s+(?:[\w'-]+\s+){0,4}<Picture \d+>")
# "lips come from <Video 1>, look comes from <Picture 1>"
_LIPS_FROM_VIDEO = re.compile(r"(?i)\b(?:lips?|mouths?|jaws?|muzzles?)\b[^.;\n<]{0,40}\bfrom\s+<Video \d+>")
_LOOK_FROM_PICTURE = re.compile(r"(?i)\b(?:looks?|appearance|surface|skin|anatomy|texture)\b[^.;\n<]{0,40}\bfrom\s+"
                                r"<Picture \d+>")
# a whole person or creature is replaced: the two wordings above then only describe how
_WHOLE_REPLACED = re.compile(
    r"(?i)\b(?:replac\w*|swap|exchange|substitute|turn|transform)\s+(?:[\w-]+\s+){0,4}?(?:him|her|them|m[ae]n|wom[ae]n|"
    r"persons?|people|boys?|girls?|child(?:ren)?|actors?|actress(?:es)?|performers?|characters?|humans?|singers?|dancers?|"
    r"speakers?|subjects?|animals?|creatures?|dogs?|cats?|horses?)\b(?!'|\s+(?:head|face)\b)")


def _replaces_a_part(brief: str) -> bool:
    text = brief.replace("\u2019", "'")

    def said(pattern: re.Pattern[str]) -> bool:
        return any(not _PART_HELD.search(text[:m.start()]) and not _NEGATED.search(text[:m.start()])
                   for m in pattern.finditer(text))
    if said(_PART_REPLACED) or said(_PART_BECOMES):
        return True
    return not _WHOLE_REPLACED.search(text) and (
        said(_PART_GIVEN) or bool(_LIPS_FROM_VIDEO.search(text) and _LOOK_FROM_PICTURE.search(text)))


_EVENT = re.compile(r"(?i)\b(?:becomes|(?:turns|changes|transforms|morphs)\s+into)\b")
_BARE_EVENT = re.compile(r"(?i)\b(?:become|(?:turn|change|transform|morph)\s+into)\b")


def _as_a_state(text: str) -> str:
    """'His mouth becomes the ape mouth' -> 'His mouth is already the ape mouth': the replacement is there from the first
    frame, and the format audit fails wording that shows it happening. Other wording stays as the brief has it."""
    if not any(not negated for _, negated in change_wording(text)):
        return text
    parts = re.split(r'(?is)(<d>.*?</d>|"[^"\n]*")', text)
    for i in range(0, len(parts), 2):
        s = _EVENT.sub("is already", parts[i])
        parts[i] = _BARE_EVENT.sub(
            lambda m: "be" if re.search(r"(?i)\b(?:make|let|have|must|should|will|shall|can|to)\b[^.;\n]*$", s[:m.start()])
            else "are already", s)
    return "".join(parts)


_SWAPS = re.compile(r"(?i)\b(?:with|by|into|to)\s+(?:[\w',-]+\s+){0,8}(<Picture \d+>)")


def _subjects(mode: Mode, brief: str, refs: list[Reference]) -> list[tuple[str, list[str]]]:
    """[(label, its pictures)]: pictures that only show content become <Subject N> (guide 2.2). In Replacement all
    pictures show one new subject, unless the brief gives each its own "... with <Picture N>"."""
    pictures = [r.ref for r in refs if r.kind == "image" and not _is_frame_anchor(mode, brief, r.ref)]
    if mode.key == "Replacement" and len(pictures) > 1 and len(set(_SWAPS.findall(brief)) & set(pictures)) < len(pictures):
        return [("<Subject 1>", pictures)]
    return [(f"<Subject {i}>", [p]) for i, p in enumerate(pictures, 1)]


def _is_frame_anchor(mode: Mode, brief: str, ref: str) -> bool:
    return mode.key != "Replacement" and any(ref in s and _KEYFRAME_WORDS.search(s) for s in _sentences(brief))


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _follows(brief: str) -> str:
    """What the replacement takes from <Video 1>, frame by frame."""
    face = ("lip opening, every lip closure, visible teeth and tongue, jaw, cheeks, eyes, head pose, "
            if _FACE_WORDS.search(brief) else "")
    return f"its {face}position, motion, timing, light and haze"


def _role(mode: Mode, ref: Reference) -> str:
    if ref.kind == "audio":
        if ref.source == PLATE_AUDIO_SOURCE:
            if mode.key == "Continuation":
                return "the synchronized audio track of <Video 1>, referenced so the new sound continues it"
            return "the synchronized audio track of <Video 1>, reused in the target video"
        return "an audio reference; its role comes only from the brief"
    if ref.kind == "video" and ref.ref == "<Video 1>":
        if mode.key in ("V2VEdit", "Replacement"):
            return "the source plate that the target video edits"
        if mode.key == "Continuation":
            return "the source video that the target video continues"
    if ref.kind == "image":
        return "a frame reference in the place the brief gives it"
    return "a reference for the elements the brief assigns to it"


def _retention(mode: Mode, ref: Reference) -> str:
    if ref.kind == "audio":
        if ref.source == PLATE_AUDIO_SOURCE:
            if mode.key == "Continuation":
                return f"{ref.ref}: reference - the target's sound continues its audible character."
            return f"{ref.ref}: fully_copy - it is reused as the target video's sound."
        return f"{ref.ref}: reference - it is used in the role the brief gives it."
    if ref.kind == "video" and ref.ref == "<Video 1>" and mode.key == "V2VEdit":
        return (f"{ref.ref} (source plate): partially_preserved - composition, camera, motion, timing, setting and "
                f"lighting are kept; only what the brief changes is edited.")
    if ref.kind == "video" and ref.ref == "<Video 1>" and mode.key == "Continuation":
        return f"{ref.ref} (starting state): fully_preserved - the target continues from its final moment."
    if ref.kind == "image":
        return f"{ref.ref} (frame reference): fully_preserved - it is applied where the brief places it."
    return f"{ref.ref} (reference): partially_preserved - only the elements the brief assigns to it are used."


def _write_replacement(brief: str, body: str, refs: list[Reference]) -> tuple[list[str], str, list[str], str]:
    """(definitions, summary, retention, Shot 1). The replacement is stated as already there on the first frame, and the
    plate owns the performance; every statement is positive (H3 also reacts to what a negation names)."""
    subjects = _subjects(mode_for("Replacement"), brief, refs)
    names = _and([s for s, _ in subjects])
    one = len(subjects) == 1
    be = "is" if one else "are"
    pictures = [p for _, ps in subjects for p in ps]
    part = _replaces_a_part(brief)
    definitions = [f"{s} is the replacement shown in {_and(ps)}: its anatomy, shape and surface look." for s, ps in subjects]
    first = _sentence(_sentences(brief)[0])
    if not on_screen_change(brief):
        body, first = _as_a_state(body), _as_a_state(first)
    marker = ("attribute_transfer - its look goes onto the subject in <Video 1>" if part else
              "fully_preserved - its look replaces the original subject")
    retention = [f"{s} (every frame of [Shot 1]): {marker}, complete from the first frame to the last." for s, _ in subjects]
    retention.append(f"<Video 1> (source plate): partially_preserved - everything outside the replacement is kept; {names} "
                     f"{'fills' if one else 'fill'} the replaced area on every frame, and <Video 1> alone sets "
                     f"{_follows(brief)}.")
    if on_screen_change(brief):
        lock = opening = ""
    else:
        lock = f" From the very first frame {names} {be} already fully in place."
        opening = f"On the first frame {names} {be} already fully in place, and {'stays' if one else 'stay'} so to the last frame. "
    summary = lock + (" " + first if "<d>" not in first.lower() else "")
    shot = (f"{opening}{body} On every frame {names} {'performs' if one else 'perform'} exactly what <Video 1> shows at the "
            f"same moment, in its light and haze; {_and(pictures)} {'gives' if len(pictures) == 1 else 'give'} only the look.")
    return definitions, summary, retention, shot


def _write_lip_guide(brief: str, body: str, refs: list[Reference]) -> tuple[list[str], str, list[str], str]:
    """_write_replacement for a <Video 1> whose mouth is a drawn guide: shape, opening and timing from the video, the look
    from the pictures. The drawing is never named."""
    pictures = _and([r.ref for r in refs if r.kind == "image"])
    parts = LG.replaced_parts(brief)
    kept = _as_a_state(body)
    definitions = [
        f"<Subject 1> is the person in the frame of <Video 1>, whose {parts} have the look of {pictures} and whose complete "
        f"facial performance and lip movement come from <Video 1>.",
        "<Video 1> is the source video being edited. It provides the framing, camera, light, timing and head movement, and "
        "the exact shape and opening of the mouth on every frame."]
    retention = [
        f"<Subject 1> (every frame of [Shot 1]): attribute_transfer - the surface look of the {parts} in {pictures} goes onto "
        f"the person in <Video 1>, complete from the first frame to the last.",
        f"<Video 1> (source video): partially_preserved - framing, camera, light, background, eyes, head movement and mouth "
        f"shape are kept; the {parts} have the surface look of {pictures} on every frame."]
    summary = (f" From the very first frame <Subject 1> already has the {parts} of {pictures}, and the performance is the one "
               f"in <Video 1>.")
    shot = (f"From the very first frame <Subject 1> already has the {parts} of {pictures}, joined to the skin and hair around "
            f"them.{' ' + kept if kept else ''} Every opening, narrowing, pressing together and closing of the lips follows "
            f"<Video 1> frame by frame, with the same width, height and timing, and the teeth show on exactly the frames where "
            f"they show in <Video 1>. The skin, hair, wetness and tooth surface come from {pictures} and are lit by the light "
            f"of <Video 1>. <Subject 1> keeps the size and position it has in <Video 1> on every frame.")
    return definitions, summary, retention, shot


def write(mode: Mode, brief: str, duration: float, refs: list[Reference], lip_guide: bool = False) -> str:
    if lip_guide:
        brief = LG.without_guide_words(brief)
    body = _speaker_ids(_sentence(brief))
    sound = _soundscape(brief)
    music = _music(brief)
    if mode.guide == "base":
        dur = f"{float(duration):.2f}"
        head = {
            "I2VA": I2VA_INSTRUCTION,
            "FL2VA": FL2VA_INSTRUCTION.replace("Shot N", "Shot 1").replace("S.SS", dur),
            "L2VA": L2VA_INSTRUCTION.replace("[Shot N]", "[Shot 1]").replace("S.SS", dur),
        }.get(mode.key)
        lines = [head, ""] if head else []
        lines += [
            f"integrated_multimodal_description: [Shot 1] {body}",
            "",
            f"overall_soundscape: {sound}",
            "",
            f"non_diegetic_music: {music}",
        ]
        return "\n".join(lines)

    plate_audio = any(r.source == PLATE_AUDIO_SOURCE for r in refs)
    brief_audio = bool(canonical_reference_tags(brief, "Audio") & {r.ref for r in refs if r.kind == "audio"})
    label = task_label(mode.key, plate_audio, has_audio_ref=brief_audio)
    edited = " The target video is an edited version of <Video 1>." if mode.key in ("V2VEdit", "Replacement") else ""
    subjects = _subjects(mode, brief, refs)
    in_subject = {p for _, pictures in subjects for p in pictures}
    others = [r for r in refs if r.ref not in in_subject]
    if mode.key == "Replacement" and lip_guide:
        subject_defs, summary_body, subject_keep, shot = _write_lip_guide(brief, body, refs)
        others = [r for r in others if r.kind != "image" and r.ref != "<Video 1>"]
        others_keep = others
    elif mode.key == "Replacement":
        subject_defs, summary_body, subject_keep, shot = _write_replacement(brief, body, refs)
        others_keep = [r for r in others if r.ref != "<Video 1>"]
    else:
        subject_defs = [f"{s} is the visible content of {_and(ps)} that the brief uses." for s, ps in subjects]
        subject_keep = [f"{s} ([Shot 1]): fully_preserved - applied in the role the brief gives {_and(ps)}."
                        for s, ps in subjects]
        summary_body, shot, others_keep = f" {body}", body, others
    definitions = "\n".join(subject_defs + [f"{r.ref} is {_role(mode, r)}." for r in others])
    retention = "\n".join(subject_keep + [_retention(mode, r) for r in others_keep])
    mentions = ", ".join(r.ref for r in refs if r.kind != "audio")
    n_vis = sum(1 for r in refs if r.kind != "audio")
    role = "its assigned role" if n_vis == 1 else "their assigned roles"
    style = (f"The target video follows the brief and uses {mentions} in {role}." if mentions
             else "The target video follows the brief.")
    if mode.key == "Replacement":
        style = "The target video keeps the visual style of <Video 1>."
    return "\n".join([
        f"subject_definitions:\n{definitions}",
        "",
        f"summary: {label}{edited}{summary_body}",
        "",
        f"retention_analysis:\n{retention}",
        "",
        f"detailed_description:\n{style}\n[Shot 1] {shot}",
        "",
        f"overall_soundscape: {sound}",
        "",
        f"non_diegetic_music: {music}",
    ])
