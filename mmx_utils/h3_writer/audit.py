# PORTED FROM: third_party/ComfyUI-MiniMaxH3-Prompt-Writer/backend/prompt_audit.py (MIT, H3 Prompt Writer contributors)
"""Objective checks of a written H3 prompt.

audit_prompt is the Writer's full-reference audit (applied to every reference-guide mode here). audit_base_prompt
is this pack's addition for T2VA / I2VA / FL2VA / L2VA, where the Writer did no structural check.
"""

from __future__ import annotations

import re
from typing import Any

from . import lip_guide as LG
from .change_words import change_wording, on_screen_change
from .modes import is_reference_mode

REFERENCE_SECTIONS = (
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
)
BASE_SECTIONS = ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music")


TIMESTAMP_CANDIDATE = re.compile(r"(?<!\d)\d{2}:\d{2,3}(?:\.\d{1,3})?(?!\d)")
VALID_TIMESTAMP = re.compile(r"^(\d{2}):(\d{2})\.(\d{3})$")
CAMERA_DIRECTION = re.compile(
    r"(?i)\b(?:cut(?:s)?\s+to|zoom(?:s|ed|ing)?(?:-in|-out|\s+in|\s+out)?|"
    r"pan(?:s|ned|ning)?(?:\s+(?:up|down|left|right|across))?|doll(?:y|ies|ied|ying)|"
    r"tracking shot|camera\s+(?:moves?|pulls?|pushes?|pans?|zooms?|tracks?|dollies?))\b"
)
INTERNAL_VIDEO_REPRESENTATION = re.compile(
    r"(?i)\b(?:contact sheet|sheet cell(?:s)?|sampled frame(?:s)?|sample frame(?:s)?|"
    r"\d+(?:\.\d+)?s\s+mark)\b"
)


def invalid_timestamps(prompt: str, duration_seconds: float | None = None) -> list[str]:
    invalid: list[str] = []
    for value in TIMESTAMP_CANDIDATE.findall(prompt):
        match = VALID_TIMESTAMP.fullmatch(value)
        if not match:
            invalid.append(value)
            continue
        minutes, seconds, milliseconds = (int(part) for part in match.groups())
        total = minutes * 60 + seconds + milliseconds / 1000
        if seconds >= 60 or (duration_seconds is not None and total > duration_seconds + 0.001):
            invalid.append(value)
    return list(dict.fromkeys(invalid))


def camera_structure_requested(intent_text: str) -> bool:
    return bool(re.search(
        r"(?i)\b(?:camera|framing|shot|cut|zoom|pan|dolly|tracking|handheld|pov|"
        r"temporal structure|whole video|entire video)\b",
        intent_text,
    ))


def unsupported_camera_directions(prompt: str, allowed: bool) -> list[str]:
    if allowed:
        return []
    return list(dict.fromkeys(match.group(0) for match in CAMERA_DIRECTION.finditer(prompt)))


def internal_video_representation_terms(prompt: str) -> list[str]:
    return list(dict.fromkeys(match.group(0) for match in INTERNAL_VIDEO_REPRESENTATION.finditer(prompt)))


# ---- ours (L9.680): labels, retention markers and the replacement contract -------------------------------------------

VISIBLE_MARKERS = ("fully_preserved", "partially_preserved", "attribute_transfer", "weak_reference")   # guide 4.1
AUDIO_MARKERS = ("fully_copy", "partially_copy", "reference", "weak_reference")                        # guide 4.2
_LABEL = re.compile(r"<\s*(Subject|Picture|Video|Audio)\s+(\d+)\s*>", re.IGNORECASE)
_LABEL_LINE = re.compile(r"^[\s\-*`]*<\s*(Subject|Picture|Video|Audio)\s+(\d+)\s*>(.*)$", re.IGNORECASE)
_FIRST_FRAME = re.compile(
    r"(?i)\b(?:first|opening|initial)\s+(?:visible\s+)?frame\b|\bframe\s+(?:0|zero|one|1)\b|\b00:00\.000\b|"
    r"\b(?:from|at)\s+the\s+(?:very\s+)?(?:start|beginning|outset)\b")
_IN_PLACE = re.compile(r"(?i)\balready\b|\bin place\b|\bfully\b|\breplaced\b|\bpresent\b|\bis\s+<|"
                       r"\b(?:fills?|occup(?:y|ies)|takes?\s+the\s+place)\b")
_NOT_IN_PLACE = re.compile(r"(?i)\boff[\s-]?(?:screen|frame|camera)\b|\bnot\s+(?:yet|in\s+place|visible)\b|\babsent\b|"
                           r"\bstill\s+(?:the\s+)?(?:human|original|present|visible)\b")


def without_dialogue(text: str) -> str:
    return re.sub(r"(?is)<d>.*?</d>", " ", text or "")


def subject_labels(text: str) -> set[str]:
    return {f"<Subject {int(n)}>" for kind, n in _LABEL.findall(text or "") if kind.lower() == "subject"}


def bad_retention_lines(section: str) -> list[str]:
    """Labels whose retention_analysis line has no official marker right after its colon."""
    bad: list[str] = []
    for line in section.splitlines():
        m = _LABEL_LINE.match(line)
        if not m:
            continue
        rest, depth = m.group(3), -1
        while depth != len(rest):                       # nested parentheses, innermost first
            depth, rest = len(rest), re.sub(r"\([^()]*\)", " ", rest)
        rest = re.sub(r"\d:\d", "0", rest)              # the colon of a time code is not the label's colon
        marker = re.match(r"[^:]*:[\s*`\[]*([A-Za-z_]+)", rest)
        allowed = AUDIO_MARKERS if m.group(1).lower() == "audio" else VISIBLE_MARKERS
        if not marker or marker.group(1).lower() not in allowed:
            bad.append(f"<{m.group(1).title()} {int(m.group(2))}>")
    return list(dict.fromkeys(bad))


def morph_wording(text: str) -> tuple[list[str], list[str]]:
    """(wording that makes the replacement happen on screen, the same words inside a negation)."""
    found = change_wording(text)
    return (list(dict.fromkeys(w for w, negated in found if not negated)),
            list(dict.fromkeys(w for w, negated in found if negated)))


def has_first_frame_lock(text: str) -> bool:
    """True when one sentence says the replacement is there on the first frame."""
    text = without_dialogue(text).replace("00:00.000", "first frame")
    return any(_FIRST_FRAME.search(s) and _IN_PLACE.search(s) and not _NOT_IN_PLACE.search(s)
               for s in re.split(r"(?<=[.!?;])\s+|\n+", text))


def _reference_contract(prompt: str, mode: str, sections: dict[str, str], brief: str) -> dict[str, Any]:
    out: dict[str, Any] = {"bad_retention_lines": [], "retention_without_labels": False, "undefined_subjects": [],
                           "missing_subject_definition": False, "morph_wording": [], "negated_morph_wording": [],
                           "missing_first_frame_lock": False}
    retention = sections.get("retention_analysis")
    if retention is not None:
        out["bad_retention_lines"] = bad_retention_lines(retention)
        out["retention_without_labels"] = not any(_LABEL_LINE.match(line) for line in retention.splitlines())
    if "subject_definitions" in sections:
        defined = subject_labels(sections["subject_definitions"])
        out["undefined_subjects"] = sorted(subject_labels(prompt) - defined)
        out["missing_subject_definition"] = mode == "Replacement" and not defined
    if mode == "Replacement" and not on_screen_change(brief):
        out["morph_wording"], out["negated_morph_wording"] = morph_wording(prompt)
        opening = [sections[s] for s in ("summary", "detailed_description") if s in sections]
        out["missing_first_frame_lock"] = bool(opening) and not any(has_first_frame_lock(t) for t in opening)
    return out


def audit_prompt(
    prompt: str,
    mode: str = "Reference",
    duration_seconds: float | None = None,
    camera_structure_allowed: bool = True,
    brief: str = "",
    lip_guide: bool = False,
) -> dict[str, Any]:
    if not is_reference_mode(mode):
        return audit_base_prompt(prompt, mode, duration_seconds)
    positions: dict[str, re.Match[str]] = {}
    for section in REFERENCE_SECTIONS:
        match = re.search(rf"(?im)^[^\S\n]*{re.escape(section)}\s*:\s*", prompt)
        if match:
            positions[section] = match

    missing = [section for section in REFERENCE_SECTIONS if section not in positions]
    ordered = sorted(positions.items(), key=lambda item: item[1].start())
    section_order = [name for name, _ in ordered]
    order_valid = section_order == [section for section in REFERENCE_SECTIONS if section in positions]

    starts = [match.start() for _, match in ordered] + [len(prompt)]
    sections = {name: prompt[match.end():starts[i + 1]] for i, (name, match) in enumerate(ordered)}
    detailed_match = positions.get("detailed_description")
    detailed = sections.get("detailed_description", "")
    detailed_for_count = re.sub(r"\[Shot\s+\d+\]", "", detailed, flags=re.IGNORECASE)
    detailed_words = len(re.findall(r"[A-Za-z]+(?:[-'][A-Za-z]+)*", detailed_for_count))
    has_shot_marker = bool(re.search(r"(?im)^[^\S\n]*\[Shot\s+1\]", detailed))

    summary_match = positions.get("summary")
    task_label = None
    if summary_match:
        label_match = re.match(r"\s*\[([^\]]+)\]", prompt[summary_match.end():], re.IGNORECASE)
        if label_match:
            task_label = label_match.group(1).strip()
    missing_task_label = summary_match is not None and task_label is None
    missing_shot_marker = detailed_match is not None and not has_shot_marker
    # guide 5.2: descriptions of video edits scale with the source and do not follow the generation range
    generation_word_target = bool(task_label and "generation" in task_label.lower()
                                  and "video editing" not in task_label.lower())
    word_target_met = 350 <= detailed_words <= 500 if generation_word_target else None
    if not generation_word_target:
        length_status = "not_applicable"
    elif detailed_words < 250:
        length_status = "severely_short_internal_warning"
    elif detailed_words < 300:
        length_status = "short_internal_warning"
    elif detailed_words < 350:
        length_status = "acceptable_below_target"
    elif detailed_words <= 500:
        length_status = "official_target"
    else:
        length_status = "above_target"
    structure_pass = not missing and order_valid
    invalid_timestamp_values = invalid_timestamps(prompt, duration_seconds)
    unsupported_camera_values = unsupported_camera_directions(prompt, camera_structure_allowed)
    internal_video_terms = internal_video_representation_terms(prompt)
    has_dialogue = bool(re.search(r"(?is)<d>.*?</d>", prompt))
    dialogue_source_valid = bool(
        re.search(r"\(S\d+(?:\s*,\s*S\d+)*\)", prompt)
        or re.search(r"<Audio\s+\d+>", prompt, re.IGNORECASE)
    )
    missing_dialogue_source = has_dialogue and not dialogue_source_valid
    quality_warnings = []
    if length_status == "severely_short_internal_warning":
        quality_warnings.append("severely short detailed_description")
    elif length_status == "short_internal_warning":
        quality_warnings.append("short detailed_description")
    contract = _reference_contract(prompt, mode, sections, brief)
    if contract["negated_morph_wording"]:
        quality_warnings.append("a negation still names the change (" + ", ".join(contract["negated_morph_wording"])
                                + "): say what is there from the first frame instead")
    contract_failed = any(contract[k] for k in contract if k != "negated_morph_wording")
    if lip_guide:
        lips = LG.check(sections, prompt)
        contract_failed = contract_failed or bool(LG.failures(lips))
        quality_warnings.extend(LG.warnings(lips))
        contract.update(lips)
    repair_required = (
        not structure_pass
        or bool(invalid_timestamp_values)
        or bool(internal_video_terms)
        or missing_dialogue_source
        or missing_task_label
        or missing_shot_marker
        or contract_failed
    )

    return {
        **contract,
        "mode": mode,
        "on_screen_change_requested": mode == "Replacement" and on_screen_change(brief),
        "required_sections": list(REFERENCE_SECTIONS),
        "missing_sections": missing,
        "section_order_valid": order_valid,
        "task_label": task_label,
        "missing_task_label": missing_task_label,
        "missing_shot_marker": missing_shot_marker,
        "detailed_description_words": detailed_words,
        "generation_word_target_applies": generation_word_target,
        "generation_word_target_met": word_target_met,
        "detailed_description_length_status": length_status,
        "structure_pass": structure_pass,
        "invalid_timestamps": invalid_timestamp_values,
        "unsupported_camera_directions": unsupported_camera_values,
        "quality_warnings": quality_warnings,
        "internal_video_representation_terms": internal_video_terms,
        "missing_dialogue_source": missing_dialogue_source,
        "repair_required": repair_required,
        "official_format_pass": (
            structure_pass
            and not invalid_timestamp_values
            and not internal_video_terms
            and not missing_dialogue_source
            and not missing_task_label
            and not missing_shot_marker
            and not contract_failed
        ),
        "quality_target_pass": not quality_warnings,
        "reference_understanding": "manual_review_required",
    }


# ---- ours: the base modes -------------------------------------------------------------------------------------------

_INSTRUCTION_START = {
    "I2VA": "For the target video, at 0.00 seconds",
    "FL2VA": "How the reference pictures align with the target video",
    "L2VA": "How the reference pictures align with the target video",
}


def audit_base_prompt(prompt: str, mode_key: str, duration_seconds: float | None = None) -> dict[str, Any]:
    lines = [line.strip() for line in prompt.splitlines() if line.strip()]
    first = lines[0] if lines else ""
    starts = tuple(_INSTRUCTION_START.values())
    if mode_key in _INSTRUCTION_START:
        missing_instruction = not first.startswith(_INSTRUCTION_START[mode_key])
    else:
        missing_instruction = False
    unexpected_instruction = mode_key == "T2VA" and first.startswith(starts)

    positions: dict[str, re.Match[str]] = {}
    for section in BASE_SECTIONS:
        match = re.search(rf"(?im)^[^\S\n]*{re.escape(section)}\s*:\s*", prompt)
        if match:
            positions[section] = match
    missing = [s for s in BASE_SECTIONS if s not in positions]
    ordered = [name for name, _ in sorted(positions.items(), key=lambda item: item[1].start())]
    order_valid = ordered == [s for s in BASE_SECTIONS if s in positions]
    imd = positions.get("integrated_multimodal_description")
    missing_shot_marker = bool(imd) and not re.match(r"\s*\[Shot\s+1\]", prompt[imd.end():], re.IGNORECASE)
    invalid_ts = invalid_timestamps(prompt, duration_seconds)
    has_dialogue = bool(re.search(r"(?is)<d>.*?</d>", prompt))
    missing_dialogue_source = has_dialogue and not re.search(r"\(S\d+(?:\s*,\s*S\d+)*\)", prompt)
    structure_pass = not missing and order_valid and not missing_instruction and not unexpected_instruction
    repair_required = (not structure_pass or missing_shot_marker or bool(invalid_ts) or missing_dialogue_source)
    return {
        "mode": mode_key,
        "required_sections": list(BASE_SECTIONS),
        "missing_sections": missing,
        "section_order_valid": order_valid,
        "missing_instruction_line": missing_instruction,
        "unexpected_instruction_line": unexpected_instruction,
        "missing_shot_marker": missing_shot_marker,
        "invalid_timestamps": invalid_ts,
        "missing_dialogue_source": missing_dialogue_source,
        "structure_pass": structure_pass,
        "quality_warnings": [],
        "repair_required": repair_required,
        "official_format_pass": not repair_required,
    }
