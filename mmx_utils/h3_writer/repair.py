# PORTED FROM: third_party/ComfyUI-MiniMaxH3-Prompt-Writer/backend/prompt_repair.py (MIT, H3 Prompt Writer contributors)
"""The repair pass: what failed, and the narrow or multimodal correction messages.

Changed here: messages use the node's neutral format ({"role", "parts"}); audit_failures also reports the base-mode
checks this pack added (instruction line, base sections).
"""

from __future__ import annotations

import re
from typing import Any

from . import lip_guide as LG
from .audit import AUDIO_MARKERS, VISIBLE_MARKERS, morph_wording
from .change_words import quotes


def dialogue_lines(text: str) -> list[str]:
    return [value.strip() for value in re.findall(r"(?is)<d>.*?</d>", text)]


def quoted_texts(text: str) -> list[str]:
    """Quoted speech and on-screen text outside <d>: a correction must keep every one of them word for word. Words that
    are only put in quotation marks and are themselves the audit's fault (he "morphs into" ...) may go."""
    return [q for q, spoken, (a, b) in quotes(text)
            if spoken or not re.search(r"(?i)\b(?:morph|transform|metamorphos|transition|turn|chang|becom|evolv|dissolv|fad|"
                                       r"melt)", q)
            or morph_wording(text[:a] + " " + text[b:])[0] == morph_wording(text)[0]]


def unexpected_audio_task(task_label: str | None, expected_tags: set[str]) -> bool:
    if any(tag.startswith("<Audio ") for tag in expected_tags):
        return False
    return bool(task_label and re.search(r"\baudio\s+(?:reuse|reference)\b", task_label, re.IGNORECASE))


CAMERA_MOVEMENT = re.compile(
    r"(?i)\b(?:zoom(?:s|ed|ing)?|pan(?:s|ned|ning)?|doll(?:y|ies|ied|ying)|tracking shot|"
    r"camera\s+(?:moves?|pulls?|pushes?|pans?|zooms?|tracks?|dollies?))\b"
)


def explicit_constraint_violations(creative_brief: str, prompt: str, edited_plate: bool = False) -> list[str]:
    """`edited_plate`: <Video 1> is the plate being edited (Replacement, V2VEdit). It always supplies the light, setting
    and so on, so "that area gives only the movement" in the brief does not make it a motion-only video."""
    violations: list[str] = []
    if re.search(r"(?i)\b(?:no cuts?|without cuts?|single continuous shot|one continuous shot)\b", creative_brief):
        if re.search(r"(?i)\[Shot\s+[2-9]\d*\]|\bcut(?:s)?\s+to\b", prompt):
            violations.append("the user explicitly requested one continuous shot without cuts")
    if re.search(r"(?i)\b(?:static|locked(?:-off)?|fixed)\s+camera\b|\bno camera movement\b", creative_brief):
        if CAMERA_MOVEMENT.search(prompt):
            violations.append("the user explicitly requested a static camera")

    motion_only_videos: set[str] = set()
    for clause in re.split(r"[.\n;]+", creative_brief):
        if re.search(r"(?i)\b(?:only|solely)\b", clause) and re.search(
            r"(?i)\b(?:motion|movement|dance|choreograph\w*)\b", clause
        ):
            motion_only_videos.update(re.findall(r"(?i)\bVideo\s+([1-3])\b", clause))
    excluded_trait = (
        r"(?:environment|background|setting|location|lighting|performer|identity|clothing|wardrobe|"
        r"outfit|audio|soundtrack)"
    )
    if edited_plate:
        motion_only_videos.discard("1")
    for number in sorted(motion_only_videos, key=int):
        tag = rf"<\s*Video\s+{re.escape(number)}\s*>"
        provenance = re.compile(
            rf"(?i)\b{excluded_trait}\b[^.\n]{{0,90}}\b(?:from|of|in)\s*{tag}|"
            rf"{tag}[^.\n]{{0,90}}\b(?:provides?|defines?|supplies?|is used for)\s+(?:the\s+)?{excluded_trait}\b"
        )
        if provenance.search(prompt):
            violations.append(f"<Video {number}> is assigned only to motion but supplies an excluded source trait")
    return violations


def audit_failures(audit: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    if audit.get("missing_instruction_line"):
        failures.append("missing the mode's alignment instruction as the first line")
    if audit.get("unexpected_instruction_line"):
        failures.append("T2VA must not start with an alignment instruction")
    if audit.get("missing_sections"):
        failures.append("missing required sections: " + ", ".join(audit["missing_sections"]))
    if audit.get("section_order_valid") is False:
        failures.append("incorrect section order")
    if audit.get("missing_task_label"):
        failures.append("missing summary task label")
    if audit.get("missing_shot_marker"):
        failures.append("missing [Shot 1] marker")
    if audit.get("invalid_timestamps"):
        failures.append("invalid target timestamps")
    if audit.get("internal_video_representation_terms"):
        failures.append("internal contact-sheet language")
    if audit.get("missing_dialogue_source"):
        failures.append("dialogue without a stable speaker ID")
    if audit.get("missing_subject_definition"):
        failures.append("no <Subject N> defined for the replaced visible content (<Subject N> is a label, not a media "
                        "tag: define it in subject_definitions with its <Picture N> source and use it afterwards)")
    if audit.get("undefined_subjects"):
        failures.append("used but not defined in subject_definitions: " + ", ".join(audit["undefined_subjects"]))
    if audit.get("retention_without_labels"):
        failures.append("retention_analysis has no '<label> (where): marker - reason' line")
    if audit.get("bad_retention_lines"):
        failures.append("retention_analysis without an official marker after the colon for "
                        + ", ".join(audit["bad_retention_lines"]) + " (visible content: " + ", ".join(VISIBLE_MARKERS)
                        + "; audio: " + ", ".join(AUDIO_MARKERS) + ")")
    if audit.get("morph_wording"):
        failures.append("wording that shows the replacement happening on screen: " + ", ".join(audit["morph_wording"])
                        + " (state what is there from the first frame instead)")
    if audit.get("missing_first_frame_lock"):
        failures.append("the summary and [Shot 1] do not say that the replacement is already fully in place from the "
                        "very first frame")
    failures.extend(LG.failures(audit))
    if audit.get("missing_reference_tags"):
        failures.append("generated draft is missing required reference tags: " + ", ".join(audit["missing_reference_tags"]))
    if audit.get("unexpected_reference_tags"):
        failures.append("unexpected reference tags: " + ", ".join(audit["unexpected_reference_tags"]))
    if audit.get("unexpected_audio_task"):
        failures.append("audio reference/reuse declared without a canonically requested uploaded audio reference")
    failures.extend(audit.get("explicit_constraint_violations") or [])
    return failures


def narrow_repair_messages(
    user_text: str,
    draft: str,
    violations: list[str],
    expected_tags: set[str],
    duration_seconds: float | int | None,
    allowed_reference_tags: set[str] | None = None,
) -> list[dict[str, Any]]:
    required_tags = ", ".join(sorted(expected_tags)) or "none"
    allowed_tags = ", ".join(sorted(allowed_reference_tags if allowed_reference_tags is not None else expected_tags)) or "none"
    system = (
        "This is a narrow correction pass, not a new prompt-generation pass. Correct only the exact violations "
        "listed below and preserve every other supported fact, reference role, action, dialogue line, shot, and "
        "creative choice unchanged. Return the complete corrected prompt with no commentary. The required "
        f"numbered media tags are: {required_tags}. The exact allowed numbered media tags are: {allowed_tags}. "
        "Do not add any other media tag. Requested music without a canonically assigned uploaded audio "
        "reference belongs only in non_diegetic_music and is not audio reference or reuse. Target "
        f"timestamps must use MM:SS.mmm and remain within {duration_seconds} seconds. Violations: "
        + "; ".join(violations)
    )
    return [
        {"role": "system", "parts": [{"type": "text", "text": system}]},
        {"role": "user", "parts": [{"type": "text",
                                    "text": f"ORIGINAL REQUEST:\n{user_text}\n\nDRAFT TO CORRECT:\n{draft}"}]},
    ]


def multimodal_repair_messages(
    original_messages: list[dict[str, Any]],
    draft: str,
    violations: list[str],
    expected_tags: set[str],
    duration_seconds: float | int | None,
    allowed_reference_tags: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Continue the original multimodal conversation for one constrained repair pass."""
    required_tags = ", ".join(sorted(expected_tags)) or "none"
    allowed_tags = ", ".join(sorted(allowed_reference_tags if allowed_reference_tags is not None else expected_tags)) or "none"
    correction = (
        "CORRECTION PASS: The draft above failed only the objective checks listed below. "
        "Re-read the same uploaded reference media and original request, then return the complete corrected prompt "
        "with no commentary. Every required uploaded reference must be accounted for with its exact numbered media "
        "tag, but it does not need to become a primary scene element. Preserve every supported fact, reference role, "
        "action, dialogue line, shot, and creative choice that does not conflict with the listed checks. The exact "
        f"required numbered media tags are: {required_tags}. The exact allowed numbered media tags are: {allowed_tags}. "
        "Do not add any other media tag. Requested music without a canonically assigned uploaded audio reference "
        "belongs only in non_diegetic_music and is not audio reference or reuse. Target "
        f"timestamps must use MM:SS.mmm and remain within {duration_seconds} seconds. Objective failures: "
        + "; ".join(violations)
    )
    return [
        *original_messages,
        {"role": "assistant", "parts": [{"type": "text", "text": draft}]},
        {"role": "user", "parts": [{"type": "text", "text": correction}]},
    ]
