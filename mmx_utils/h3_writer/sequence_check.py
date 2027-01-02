# PORTED FROM: https://github.com/duckyshell/ComfyUI-MiniMaxH3-Prompt-Writer backend/sequence_output.py,
#   sequence_format.py, sequence_repair.py, sequence.py (MIT, Copyright (c) 2026 H3 Prompt Writer contributors)
"""The format checks of one clip of a sequence: is this text a complete H3 prompt for this clip alone?

Changed here: one exception class (Invalid) instead of the original's ModelError, and plain sentences for the page
(advice). The rules themselves are the original's.
"""

from __future__ import annotations

import re

from .audit import REFERENCE_SECTIONS


class Invalid(Exception):
    def __init__(self, detail: str, repairable: bool = False, problems: list[str] | None = None):
        super().__init__(detail)
        self.detail, self.repairable, self.problems = detail, repairable, problems or [detail]


def invalid(detail: str, repairable: bool = False) -> None:
    raise Invalid(detail, repairable)


LITERAL = re.compile(r'''<d>[\s\S]*?</d>|"(?:\\.|[^"\\])*"|“[^”]*”|‘[^’]*’|(?<!\w)'[^'\r\n]*'(?!\w)''')
LABEL = re.compile(r"<(Subject|Picture|Video|Audio) (\d+)>")
STAMP = re.compile(r"(?<![\d:])(\d{2}):(\d{2})\.(\d{3})(?![\d:])")


def without_literals(text):
    return LITERAL.sub(lambda m: re.sub(r"[^\r\n]", " ", m[0]), text)


def validate_output(prompt, mode, duration, assets=None):
    """Validate the supplied guide's syntax against this request's local namespace.

    Literals are excluded from syntax checks. Word counts and story consistency
    remain model-quality concerns; neither missing prose nor times are invented.
    """
    text = without_literals(prompt)
    if "```" in text or re.search(r"(?i)\bChunk\s+\d+\b", text):
        invalid("output contains a wrapper or sequence chunk label")
    dialogue = LITERAL.sub(lambda m: m[0] if m[0].startswith("<d>") else "", prompt)
    if dialogue.count("<d>") != dialogue.count("</d>") or re.search(r"<d>(?:(?!</d>)[\s\S])*<d>", dialogue):
        invalid("incomplete dialogue markup")
    for m in re.finditer(r"<(?:Subject|Picture|Video|Audio)\b", text, re.IGNORECASE):
        if not LABEL.match(text, m.start()):
            invalid("malformed H3 reference label")
    field = "detailed_description" if mode == "Reference" else "integrated_multimodal_description"
    def section(name, following):
        return re.search(r"(?ms)^\s*" + name + r"\s*:[ \t]*(.*?)^\s*" + following + r"\s*:", text)[1].strip()
    narrative = section(field, "overall_soundscape")
    labels = list(re.finditer(r"\[Shot (\d+)\]", narrative))
    if not labels or labels[0][1] != "1":
        invalid("the local narrative must start with [Shot 1]")
    if mode != "Reference" and narrative[:labels[0].start()].strip():
        invalid("the Base narrative must begin with [Shot 1]")
    headers = [labels[0]] + [m for m in labels[1:] if re.match(r"\s+At\b", narrative[m.end():]) or not narrative[:m.start()].split("\n")[-1].strip()]
    if [int(m[1]) for m in headers] != list(range(1, len(headers) + 1)):
        invalid("shot numbering must be consecutive and request-local")
    if any(int(m[1]) > len(headers) or int(m[1]) < 1 for m in labels):
        invalid("an undefined local shot is referenced")
    previous_cut = 0
    for i, header in enumerate(headers):
        cut = re.match(r"\s+At\s+(\d{2}:\d{2}\.\d{3})\b", narrative[header.end():])
        if i == 0:
            if cut:
                invalid("the first shot must not have a cut timestamp")
        else:
            if not cut:
                invalid("each later shot needs its local cut timestamp")
            m = STAMP.fullmatch(cut[1])
            seconds = int(m[1]) * 60 + int(m[2]) + int(m[3]) / 1000
            if not previous_cut < seconds < duration:
                invalid("cut times must increase strictly inside the local duration")
            previous_cut = seconds
    for m in STAMP.finditer(narrative):
        if int(m[2]) >= 60 or int(m[1]) * 60 + int(m[2]) + int(m[3]) / 1000 > duration:
            invalid("a narrative timestamp exceeds the local duration")
    # Bare 9:16 is an aspect ratio, not a timestamp. Decimal timestamps and
    # two-digit minute notation remain syntax; prose time cues are checked by cleanup.
    for m in re.finditer(r"(?<![\d:])(?:\d{2,3}:\d{2,3}(?:\.\d+)?|\d:\d{2,3}\.\d+)(?![\d:])", narrative):
        if not STAMP.fullmatch(m[0]):
            invalid("ambiguous or noncanonical narrative timestamp " + m[0])

    if mode in {"I2VA", "FL2VA", "L2VA"}:
        final = len(headers)
        alignment = {
            "I2VA": "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.",
            "FL2VA": f"How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot {final}) aligns with the {duration:.2f}-second mark of the target video.",
            "L2VA": f"How the reference pictures align with the target video — <Picture 1> (from [Shot {final}]) aligns with the {duration:.2f}-second mark of the target video.",
        }[mode]
        if prompt.splitlines()[0].strip() != alignment:
            invalid("the Base frame-alignment instruction does not match this local target", True)

    if assets is not None:
        available = {a["reference"] for a in assets}
        for m in LABEL.finditer(text):
            if m[1] != "Subject" and m[0] not in available:
                invalid(f"{m[0]} is absent from current effective media")
        if mode != "Reference":
            for m in re.finditer(r"\bPicture (\d+)\b", text):
                if f"<Picture {m[1]}>" not in available:
                    invalid(f"Picture {m[1]} is absent from current effective media")
        if mode != "Reference" and re.search(r"<Subject \d+>", text):
            invalid("Subject labels require Reference mode definitions")
    if mode == "Reference":
        problems = []
        def problem(detail, repairable=True):
            problems.append(detail)
        definitions = section("subject_definitions", "summary")
        defined = set(re.findall(r"(?m)^\s*(<Subject [1-9]\d*>)", definitions))
        if any(m[0] not in defined for m in LABEL.finditer(text) if m[1] == "Subject"):
            problem("a Subject is used without its own definition", True)
        sources = {m[0] for m in LABEL.finditer(definitions)}
        if any(m[0] not in sources for m in LABEL.finditer(text)):
            problem("a reference label is used without a definition or source binding", True)
        for asset in assets or []:
            if asset.get("conditioning") in {"First frame", "Last frame"}:
                if not re.search(r"(?m)^\s*" + re.escape(asset["reference"]) + r"\s", definitions):
                    problem(f"{asset['reference']} needs a standalone frame definition", True)
        summary = section("summary", "retention_analysis")
        if not re.match(r"\[(?:keyframe completion|reference generation|video editing|video continuation|audio reuse|audio reference)(?: \+ (?:keyframe completion|reference generation|video editing|video continuation|audio reuse|audio reference))*\]", summary):
            problem("Reference summary needs the official task-type prefix", True)
        task_types = summary.split("]", 1)[0][1:].split(" + ")
        if assets is not None:
            if any(t in task_types for t in ("video editing", "video continuation")) and not any(a["reference"].startswith("<Video ") for a in assets):
                problem("a source-video task requires an effective Video asset", True)
            if any(a.get("conditioning") in {"First frame", "Last frame"} for a in assets) and "keyframe completion" not in task_types:
                problem("the supplied frame anchor requires keyframe completion in the task prefix", True)
            if any(t in task_types for t in ("audio reuse", "audio reference")) and not any(a["reference"].startswith("<Audio ") for a in assets):
                problem("an audio-reference task requires an effective Audio asset", True)
        if problems:
            raise Invalid("; ".join(problems), True, problems)
    return prompt


# -- compact prompts --------------------------------------------------------------------------------------------------
COMPACT_CONTRACT = """Write one complete, self-contained descriptive video prompt in natural language.
Use clear paragraphs describing the scene, subjects, action and camera intent. Be concise without removing necessary detail.
This is Compact output: do not use the official Base/Reference section schema, task-type prefix, subject_definitions, retention_analysis or frame-alignment boilerplate. Do not return JSON, commentary or Markdown fences. This output contract overrides formatting directions in Sequence Instructions and neighboring prompts; retain their creative constraints.
Retain useful request-local <Picture N>, <Video N> or <Audio N> literals when they identify actual supplied media, explaining each used role naturally in prose. First constrains only the supplied opening and Last only the supplied ending. An appearance reference does not supply a new scene. Do not invent media labels. Audio is declared context, not analyzed sound.
Local timing still runs from zero to the target duration. Use a timestamp only where timing matters; never output global chunk labels. A chunk boundary is not a cut. Preserve requested dialogue, progression, camera intent and style.
After the standalone description, end with exactly these two fields, each on its own line:
overall_soundscape:
A short natural description of scene-grounded audible sounds. Modest obvious sounds such as footsteps, fabric rustle or room ambience are appropriate; do not add events or elaborate sound design. Preserve requested speech or singing as sound from the scene.
non_diegetic_music:
N/A unless the raw brief or instructions request music; then briefly describe only the requested music. An explicit no-music request means N/A. Singing or scene sound alone does not request background music. These two sound fields are required, including for quiet scenes.
Start from the current preceding prompt, develop this interval's allocation and reach its intended ending. Establish enough scene context for this prompt to work independently. Never replay a completed event just because the temporal plan mentions it."""


def validate_compact(prompt, duration, assets):
    text = without_literals(prompt)
    if not prompt.strip():
        invalid("the model returned no descriptive prompt")
    if "```" in text or re.match(r"\s*[\[{]", text) and not re.match(r"\s*\[Shot 1\]", text):
        invalid("the model returned a wrapper instead of a descriptive prompt")
    compact_parts(text)
    if re.search(r"(?mi)^\s*(?:subject_definitions|retention_analysis|integrated_multimodal_description|detailed_description|summary)\s*:", text):
        invalid("the model used official section markup instead of Compact prose", True)
    available = {a["reference"] for a in assets or []}
    for match in re.finditer(r"<(?:Subject|Picture|Video|Audio)\b", text, re.I):
        label = LABEL.match(text, match.start())
        if not label:
            invalid("the model returned a malformed reference label")
        if label[1] != "Subject" and label[0] not in available:
            invalid(f"the model used {label[0]}, which is absent from this chunk's media")
    for match in STAMP.finditer(text):
        if int(match[2]) >= 60 or int(match[1]) * 60 + int(match[2]) + int(match[3]) / 1000 > duration:
            invalid("the model returned a timestamp outside this chunk's duration")
    shots = re.findall(r"\[Shot (\d+)\]", text)
    if shots and shots[0] != "1":
        invalid("the model did not start local shot numbering at Shot 1")
    if prompt.count("<d>") != prompt.count("</d>"):
        invalid("the model returned incomplete dialogue markup")
    return prompt


def compact_parts(text):
    """Require prose and two nonempty sound fields, without inferring sound intent."""
    names = re.findall(r"(?mi)^\s*(overall_soundscape|non_diegetic_music)\s*:", text)
    match = re.fullmatch(r"(?s)\s*(.+?)\n[ \t]*overall_soundscape[ \t]*:[ \t]*(.+?)\n[ \t]*non_diegetic_music[ \t]*:[ \t]*(.+?)\s*", text)
    if names != ["overall_soundscape", "non_diegetic_music"] or not match or any(not value.strip() for value in match.groups()):
        invalid("the model omitted or malformed the Compact description, overall_soundscape or non_diegetic_music")
    return match.groups()


def compact_content(text):
    """Only section-heading removal is eligible for a Compact format correction."""
    description, soundscape, music = compact_parts(text)
    description = re.sub(r"(?mi)^\s*(?:subject_definitions|summary|retention_analysis|integrated_multimodal_description|detailed_description)\s*:[ \t]*", "", description)
    return tuple(re.sub(r"\s+", " ", value).strip() for value in (description, soundscape, music))


# -- repair, times, the whole check -----------------------------------------------------------------------------------
def normalize_image_task_prefix(prompt, mode, assets):
    """Project impossible source-media task labels onto known image-only roles.

    Only the summary's official task metadata changes. Unknown labels, missing
    media, and every word of scene content still go through normal validation.
    """
    if mode != "Reference" or not assets or any(not a["reference"].startswith("<Picture ") for a in assets):
        return prompt
    roles = {a.get("conditioning") for a in assets}
    if not roles <= {"Reference", "First frame", "Last frame"} or "Reference" not in roles:
        return prompt
    match = re.search(r"(?m)^\s*summary\s*:\s*\[([^\]\r\n]+)\]", prompt)
    if not match:
        return prompt
    tasks = set(match[1].split(" + "))
    impossible = {"video editing", "video continuation", "audio reuse", "audio reference"}
    if not tasks & impossible or not tasks <= impossible | {"keyframe completion", "reference generation"}:
        return prompt
    canonical = (["keyframe completion"] if roles & {"First frame", "Last frame"} else []) + ["reference generation"]
    return prompt[:match.start(1)] + " + ".join(canonical) + prompt[match.end(1):]


def preserve_content(original, candidate, mode, output_format="official"):
    """Contract repair may edit bindings and task metadata, never the actual scene."""
    fields = ["detailed_description" if mode == "Reference" else "integrated_multimodal_description",
              "overall_soundscape", "non_diegetic_music"]
    def content(text, index):
        text = re.sub(r"\n```\s*$", "", text)
        end = r"(?=^\s*" + fields[index + 1] + r"\s*:)" if index < 2 else r"\Z"
        match = re.search(r"(?ms)^\s*" + fields[index] + r"\s*:[ \t]*(.*?)" + end, text)
        return re.sub(r"\s+", " ", match[1]).strip() if match else None
    changed = compact_content(original) != compact_content(candidate) if output_format == "compact" else any(content(original, i) != content(candidate, i) for i in range(3))
    if (changed
            or LITERAL.findall(original) != LITERAL.findall(candidate)):
        raise Invalid("the format correction changed narrative or sound content")


def normalize_local_timestamps(prompt, duration):
    """Normalize an unambiguous seconds:milliseconds typo in temporal prose only.

    Quoted visible text and dialogue are content, never timestamp syntax. Unknown
    notation or out-of-interval values fail rather than being shifted or guessed.
    """
    protected = LITERAL
    temporal = re.compile(r"(?i)\b(at|by|between|from|until|to|and)\s+(\d{2}:\d{2,3}(?:\.\d{1,3})?)(?![\d:])")
    def clean(text):
        def replace(match):
            raw = match[2]
            canonical = re.fullmatch(r"(\d{2}):(\d{2})\.(\d{3})", raw)
            short = re.fullmatch(r"(\d{2}):(\d{3})", raw)
            two_part = re.fullmatch(r"(\d{2}):(\d{2})", raw)
            if canonical:
                minutes, seconds, milliseconds = map(int, canonical.groups())
                value = minutes * 60 + seconds + milliseconds / 1000
                if seconds < 60 and value <= duration:
                    return match[0]
            elif short:
                seconds, milliseconds = map(int, short.groups())
                if seconds + milliseconds / 1000 <= duration:
                    return match[0][:match.start(2)-match.start()] + f"00:{seconds:02d}.{milliseconds:03d}"
            elif two_part:
                first, second = map(int, two_part.groups())
                # MM:SS and malformed seconds:fraction are plausible. Different
                # fractional widths must agree; never guess a decimal position.
                candidates = {first * 1000 + second * 10, first * 1000 + second}
                if second < 60:
                    candidates.add((first * 60 + second) * 1000)
                candidates = {value for value in candidates if value <= duration * 1000}
                if len(candidates) == 1:
                    value = candidates.pop()
                    minutes, rest = divmod(value, 60000)
                    seconds, milliseconds = divmod(rest, 1000)
                    return match[0][:match.start(2)-match.start()] + f"{minutes:02d}:{seconds:02d}.{milliseconds:03d}"
            raise Invalid(f"ambiguous or out-of-range local timestamp {raw}")
        return temporal.sub(replace, text)
    parts, start = [], 0
    for match in protected.finditer(prompt):
        parts.extend((clean(prompt[start:match.start()]), match[0]))
        start = match.end()
    parts.append(clean(prompt[start:]))
    return "".join(parts)


def check_clip(text, mode, duration, assets=None, output_format="official"):
    """Lossless cleanup followed by objective H3 validation, never semantic repair."""
    fence = re.fullmatch(r"\s*```(?:text)?[ \t]*\r?\n([\s\S]*?)\r?\n```\s*", text)
    prompt = fence[1] if fence else text
    if output_format == "compact":
        return validate_compact(normalize_local_timestamps(prompt, duration), duration, assets)
    fields = REFERENCE_SECTIONS if mode == "Reference" else (
        "integrated_multimodal_description", "overall_soundscape", "non_diegetic_music")
    matches = list(re.finditer(r"(?m)^\s*(" + "|".join(fields) + r")\s*:[ \t]*", without_literals(prompt)))
    def invalid():
        raise Invalid("it has text around the H3 sections, or a section is missing, empty or in the wrong order")
    if [m[1] for m in matches] != list(fields):
        invalid()
    prefix = prompt[:matches[0].start()].strip()
    if mode in {"T2VA", "Reference"}:
        if prefix:
            invalid()
    for i, match in enumerate(matches):
        end = matches[i+1].start() if i+1 < len(matches) else len(prompt)
        if not prompt[match.end():end].strip():
            invalid()
    prompt = normalize_image_task_prefix(prompt, mode, assets)
    return validate_output(normalize_local_timestamps(prompt, duration), mode, duration, assets)


def advice(failure: Invalid, assets: list[dict], duration: float, compact: bool) -> str:
    """What the page shows at the clip: what is wrong, then what to do."""
    out = []
    for problem in failure.problems:
        low = problem.lower()
        if "timestamp" in low or "cut time" in low:
            fix = f"Times look like 00:05.000 (minutes:seconds.milliseconds) and lie inside this clip, 0 to {duration:g} s."
        elif "absent" in low or "malformed" in low:
            fix = "This clip has: " + (", ".join(a["reference"] for a in assets) or "no references") + ". Use only these tags."
        elif "definition" in low or "binding" in low:
            fix = "Define it in subject_definitions, for example: <Subject 1> is the person from <Picture 1>."
        elif "source-video task" in low or "audio-reference task" in low or "prefix" in low:
            fix = "Start summary with a task that fits the references, for example [reference generation]."
        elif "alignment" in low:
            fix = "The first line must be the fixed sentence that ties the picture to its time. Press Repair."
        elif compact:
            fix = "Expected: the description, then overall_soundscape: and non_diegetic_music: with text after each."
        else:
            fix = "Press Repair, write the clip again, or correct the text."
        out.append(f"{problem[:1].upper()}{problem[1:].rstrip('.')}. {fix}")
    return "\n".join(dict.fromkeys(out))
