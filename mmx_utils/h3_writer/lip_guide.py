"""<Video 1> as a lip guide: the plate with a shaped mouth drawn over the actor's own (ours).

The drawing gives the shape, opening and timing of the mouth; the pictures give what the mouth is made of. H3 sees the
drawing itself, so the finished prompt never names it: H3 also reacts to a thing it is told to avoid. This module holds
the rules for the prompt model, the offline text and the objective checks. Wording cannot promise exact lips: it only
binds the roles. Stdlib only.
"""

from __future__ import annotations

import re

AUTO = "auto"
SOURCE_PLATE = "source plate"
LIP_GUIDE = "lip guide on the plate"
VIDEO_ROLES: tuple[str, ...] = (AUTO, SOURCE_PLATE, LIP_GUIDE)

RULES = (
    "Lip-guide rules; where they differ from the replacement rules, they win. "
    "a. The mouth area in <Video 1> is a drawn guide on top of the real footage. Take only the shape, size, opening and "
    "timing of the mouth from it. Never describe its material or colour, and never say or hint that it is drawn. "
    "b. Define <Subject 1> as the person in the frame of <Video 1>, whose replaced parts have the look of <Picture N> and "
    "whose complete facial performance and lip movement come from <Video 1>. Its retention marker is attribute_transfer. "
    "c. In [Shot 1] tie every opening, narrowing, pressing together and closing of the lips, and every moment teeth show, to "
    "<Video 1>, frame by frame. You see only a few sampled frames: never list single mouth movements or their times. "
    "d. Skin, hair, wetness and tooth surface come from <Picture N>, lit by the light of <Video 1>. Never describe how far "
    "the mouth in <Picture N> is open. "
    "e. Describe only what the frames of <Video 1> show, which is often a tight crop of the face. State that the subject "
    "keeps the size and position it has in <Video 1> on every frame. "
    "f. Never use these words, not even in a negation: mesh, guide, render, grey surface, 3D, CGI, overlay, drawn. "
)

_LIP = r"(?:lips?|mouths?|muzzles?|jaws?)"
_MOVE = (r"(?:open\w*|clos\w*|narrow\w*|press\w*|movements?|motions?|moves?|shapes?|timing|performance|performs?|"
         r"speech|articulation)")
_LIP_AND_MOVE = re.compile(rf"(?is)(?=.*\b{_LIP}\b)(?=.*\b{_MOVE}\b)")
# the comma part that names <Video 1> must be about the lips, or say that they follow it: "..., matching <Video 1>"
_TIED = re.compile(rf"(?i)\b(?:{_LIP}|{_MOVE}|follow\w*|match\w*|mirror\w*|identical\w*|same|copy|copies|copied|sync\w*)\b")
_VIDEO = re.compile(r"(?i)<\s*Video\s+1\s*>")
_PICTURE = re.compile(r"(?i)<\s*Picture\s+\d+\s*>")
_FROM_PICTURE = re.compile(
    rf"(?i)\b{_LIP}(?:'s)?\s+(?:movements?|motions?|opening|closing|closures?|timing|performance)\b[^.;<\n]{{0,60}}"
    r"\b(?:from|of|in|follows?|following|by|as)\s+<\s*Picture\s+\d+\s*>")
_LOOK = re.compile(r"(?i)\b(?:looks?|appearance|surface|skin|texture|anatomy|material)\b")
_GUIDE_WORDS = re.compile(
    r"(?i)\b(?:mesh(?:es)?|wire-?frames?|guides?|render(?:s|ed|ing)?|CGI|3-?D|overlays?|overlaid|drawn|composited?|"
    r"gr[ea]y\s+(?:\w+\s+)?(?:surface|material|mouth|lips?|muzzle|shape|mask|model|area))\b")
_POSE = re.compile(
    r"(?i)\b(?:(?:wide[\s-]+)?open|closed|parted|gaping|bared|half[\s-]open)[\s-]+(?:mouth|lips|jaws?|muzzle|teeth)\b|"
    r"\b(?:mouth|lips|jaws?|muzzle)\s+(?:is|are|hangs?|stands?)\s+(?:\w+\s+)?(?:open|closed|parted|gaping)\b")
_NOT = re.compile(r"(?i)\b(?:no|not|never|without|\w+n't)\b")
_PLACE = re.compile(r"(?i)\b(?:size|scale)\b[^.;\n]{0,40}\bposition\b|\bposition\b[^.;\n]{0,40}\b(?:size|scale)\b")
_ATTRIBUTE = re.compile(r"(?im)^[\s\-*`]*<\s*Subject\s+\d+\s*>.*\battribute_transfer\b")

_MOUTH_PARTS = re.compile(r"(?i)\b(faces?|heads?|noses?|snouts?|muzzles?|beaks?|jaws?|mouths?|lips?|teeth)\b(?!\s+(?:swap|"
                          r"movements?|motions?|shapes?|timing|performance|sync))")
_KEPT = re.compile(r"(?i)\b(?:keep|keeps|kept|unchanged|except|preserve\w*|same)\b")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?;])\s+|\n+", text or "") if s.strip()]


def _spoken_out(text: str) -> str:
    return re.sub(r'(?is)<d>.*?</d>|"[^"\n]*"|\u201c[^\u201d\n]*\u201d', " ", text or "")


def guide_words(text: str) -> list[str]:
    """Words that name the drawing, outside speech and quoted text."""
    return list(dict.fromkeys(m.group(0) for m in _GUIDE_WORDS.finditer(_spoken_out(text))))


def without_guide_words(brief: str) -> str:
    """The brief without the sentences that talk about the drawing (for the offline text, which copies the brief)."""
    return " ".join(s for s in _sentences(brief) if not guide_words(s))


def replaced_parts(brief: str) -> str:
    """'nose, mouth and lips': the parts of the face the brief replaces, else 'mouth, lips and teeth'."""
    found: list[str] = []
    for s in _sentences(brief):
        for clause in re.split(r"(?i),|\bbut\b|\bwhile\b", s):
            if not _KEPT.search(clause):
                found += [w.lower() for w in _MOUTH_PARTS.findall(clause)]
    parts = [w for i, w in enumerate(found) if w not in found[:i] and w.rstrip("s") not in [x.rstrip("s") for x in found[:i]]]
    parts = parts or ["mouth", "lips", "teeth"]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _ties_lips(sentence: str) -> bool:
    return bool(_LIP_AND_MOVE.match(sentence)) and any(_VIDEO.search(c) and _TIED.search(c) for c in sentence.split(","))


def check(sections: dict[str, str], prompt: str) -> dict:
    """The objective checks of a finished lip-guide prompt. Every value but the *_note ones asks for a repair."""
    shot = _sentences(_spoken_out(sections.get("detailed_description", "")))
    defined = _sentences(_spoken_out(sections.get("subject_definitions", "")))
    everything = _sentences(_spoken_out(prompt))
    wrong = any(_FROM_PICTURE.search(s) and not _NOT.search(s) for s in everything)
    return {
        "lips_not_tied_to_video": wrong or not any(_ties_lips(s) for s in shot),
        "look_not_tied_to_picture": not any(_LOOK.search(s) and _PICTURE.search(s) for s in defined),
        "lip_guide_marker": not _ATTRIBUTE.search(sections.get("retention_analysis", "")),
        "lip_guide_words": guide_words(prompt),
        "picture_mouth_pose_note": any(_PICTURE.search(s) and _POSE.search(s) and not _VIDEO.search(s) and not _NOT.search(s)
                                       for s in everything),
        "crop_place_note": not any(_PLACE.search(s) and _VIDEO.search(s) for s in everything),
    }


def failures(audit: dict) -> list[str]:
    out: list[str] = []
    if audit.get("lips_not_tied_to_video"):
        out.append("[Shot 1] does not tie the opening, closing and timing of the lips to <Video 1> (the lip movement comes "
                   "only from <Video 1>, never from a <Picture N>)")
    if audit.get("look_not_tied_to_picture"):
        out.append("subject_definitions does not say that the look of the replaced part comes from <Picture N>")
    if audit.get("lip_guide_marker"):
        out.append("retention_analysis needs attribute_transfer for the <Subject N> that takes over the look")
    if audit.get("lip_guide_words"):
        out.append("words that name the drawn mouth: " + ", ".join(audit["lip_guide_words"]) + " (describe the finished "
                   "picture instead)")
    return out


def warnings(audit: dict) -> list[str]:
    out: list[str] = []
    if audit.get("picture_mouth_pose_note"):
        out.append("the mouth pose of the picture is described; H3 may copy it instead of the lips of <Video 1>")
    if audit.get("crop_place_note"):
        out.append("the prompt does not say that the subject keeps its size and position in <Video 1>")
    return out
