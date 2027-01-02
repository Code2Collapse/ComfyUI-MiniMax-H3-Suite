"""Does a text say that a replacement HAPPENS on screen (ours, L9.680)?

Used twice: on the brief (does the user ask for a visible change, so the "already there from the first frame" rule must
step aside) and on a written prompt (does it show a morph nobody asked for). "The car turns into the driveway", "the
camera transitions from a wide shot" and "his smile turns into a frown" are ordinary directions, so a verb counts only
with a person, a body part or a label as what changes, or with a body, a label or a gradual word on the other side.
English word patterns, no parser: unusual wording can slip through. Stdlib only.
"""

from __future__ import annotations

import re
from functools import lru_cache

_BODY = frozenset(
    "tagtag he she it they him her them i we someone somebody who man men woman women person persons people boy boys girl "
    "girls child children kid kids baby actor actress performer character characters human humans singer dancer animal "
    "animals creature creatures monster monsters ape apes monkey monkeys gorilla chimp chimpanzee dog dogs wolf wolves "
    "cat cats horse horses lion tiger bear robot alien zombie vampire werewolf subject subjects original".split())
_PART = frozenset(
    "face faces head heads mouth mouths lip lips muzzle muzzles snout snouts jaw jaws nose noses beak eyes eye ears ear "
    "teeth skin hair fur feathers scales hand hands arm arms leg legs foot feet body bodies tail torso".split())
# what a scene, a mood, a place or a movement is called: "turns into <one of these>" is not a replacement
_ORDINARY = frozenset(
    # light, picture, sound
    "light lights lighting haze fog mist smoke sky sun sunlight shadow shadows darkness dark glow gold color colors colour "
    "colours tone mood atmosphere scene scenery background foreground distance camera focus shot shots view frame framing "
    "angle closeup close-up profile silhouette blur music sound sounds song score voice volume day night dawn dusk "
    "evening morning sunset sunrise weather rain snow wind storm water "
    # expression
    "expression expressions emotion emotions smile smiles frown grin grimace smirk laugh laughter scowl sneer pout yawn "
    "scream shout whisper sob sigh anger fear joy sadness calm calmness surprise shock disgust happiness sorrow "
    "tears gaze stare glance look "
    # movement and pose
    "run walk jog sprint trot gallop crouch jump leap turn spin roll dance pose stance gesture fist gait stride kneel bow "
    "motion movement speed pace rhythm action "
    # place
    "driveway street road alley lane avenue highway path trail track track corner junction intersection room hall hallway "
    "corridor kitchen bathroom bedroom office lobby garage lot yard garden park field forest woods crowd traffic tunnel "
    "bridge building house shop store door doorway gate entrance exit aisle parking harbour harbor bay curve bend square "
    "station village town city valley space area direction side left right "
    # clothes put on
    "suit dress uniform costume jacket coat shirt clothes outfit robe gown".split())
_DETERMINERS = frozenset("a an the his her its their another some".split())
_STOP = frozenset("in on at with of by for from as while when and or but under over near behind beside before after during "
                  "until so because that which who then where through toward towards".split())
_AUX = frozenset("is are was be been being has have begins starts begin start to then also and will can does do still "
                 "just suddenly".split())
_GRADUAL = r"(?:gradually|slowly|progressively)"

_VERB = re.compile(
    r"(?i)(?<![-\w])(?:(?P<strong>morph(?:s|ed|ing)?|transform(?:s|ing)?|metamorphos(?:es?|ing))|"
    r"(?P<weak>turn(?:s|ing)?|chang(?:es?|ing)|evolv(?:es?|ing)|dissolv(?:es?|ing)|fad(?:es?|ing)|melt(?:s|ing)?|"
    r"transition(?:s|ing)?)|(?P<become>becom(?:es?|ing)))(?![-\w])")
_INTO = re.compile(r"(?i)\s+(?P<middle>[^.,;:\n]{0,60}?)(?<!\w)(?P<prep>into|to)\s+")
_NOUN = re.compile(
    r"(?i)(?<![-\w])(?:(?:gradual|slow|smooth|progressive|visible|on-screen|seamless)\s+(?:transformation|morph|"
    r"metamorphosis|(?P<trans>transition))|(?:transformation|metamorphosis)\s+(?:from|into|starts?|begins?|happens?|"
    r"takes\s+place))(?!\w)")
_GRADUAL_REPLACE = re.compile(r"(?i)\b" + _GRADUAL + r"\s+replac\w+")
_STORY = re.compile(
    r"(?i)\b(?:at first|initially|originally|in the beginning)\b[^.\n]{0,60}\b(?:human|original)\b[^.\n]{0,60}"
    r"\b(?:then|before|until|later)\b[^.\n]{0,60}\b(?:appears?|emerges?|takes over|becom\w+|replac\w+|is revealed)\b")

_NEG_BEFORE = re.compile(r"(?i)\b(?:no|not|never|without|zero|avoid\w*|prevent\w*|eliminat\w*|cannot|\w+n't|free of|instead of|rather than)\b"
                         r"([^.;\n]{0,60})$")
_NEG_AFTER = re.compile(r"(?i)^[^.,;\n]{0,60}?\b(?:(?:must|should|may|can|is|are|does|do|will|shall)(?:\s+(?:never|not)\b|"
                        r"n't\b)|(?:is|are)\s+(?:forbidden|banned|unwanted|prohibited))")
_DONE = re.compile(r"(?i)^\s+(?:is|are)\s+(?:already\s+)?(?:fully\s+)?(?:complete|completed|done|finished|over)\b")

_QUOTE = re.compile(r'"([^"\n]{2,})"|\u201c([^\u201d\n]{2,})\u201d')
_SPEECH = (r"(?:says?|said|saying|reads?|reading|shouts?|whispers?|asks?|answers?|repl(?:y|ies)|speaks?|sings?|mutters?|"
           r"yells?|signs?|text|captions?|titles?|labels?|words?|posters?|banners?|subtitles?|written|line)")
_SPOKEN_BEFORE = re.compile(r"(?i)\b" + _SPEECH + r"\b\W*(?:\w+\W+){0,3}$")
_SPOKEN_AFTER = re.compile(r"(?i)^\W*(?:\w+\s+){0,2}" + _SPEECH + r"\b")


def quotes(text: str) -> list[tuple[str, bool, tuple[int, int]]]:
    """[(quoted text, is it speech or on-screen text, span)]. The rest are words put in quotation marks."""
    return [(m.group(1) or m.group(2), bool(_SPOKEN_BEFORE.search(text[max(0, m.start() - 60):m.start()])
                                            or _SPOKEN_AFTER.search(text[m.end():m.end() + 40])), m.span())
            for m in _QUOTE.finditer(text)]


def _plain(text: str) -> str:
    """Same length as text: speech blanked, labels as one word, straight apostrophes, no quotation marks."""
    def blank(m):
        return " " * len(m.group(0))
    text = re.sub(r"(?is)<d>.*?</d>|\[Shot\s+\d+\]", blank, text or "")
    for _, spoken, (a, b) in quotes(text):
        if spoken:
            text = text[:a] + " " * (b - a) + text[b:]
    text = re.sub(r"(?i)<\s*(?:Subject|Picture)\s+\d+\s*>", lambda m: "tagtag".ljust(len(m.group(0)), "_"), text)
    return re.sub(r'["\u201c\u201d*`]', " ", text.replace("\u2019", "'"))


def _words(text: str) -> list[str]:
    return [re.sub(r"_+$|'s?$|_+'s$", "", w) for w in re.findall(r"[a-z][\w'-]*", text.lower())]


def _changing(before: str) -> list[str]:
    """The words that name what changes: the nearest clause before the verb, without what hangs on it."""
    for clause in reversed(re.split(r"(?i)[,:]|\b(?:and|while|as|then|when|but|who|which|that)\b",
                                    re.split(r"[.;\n]", before)[-1])):
        words = _words(clause)
        while words and (words[-1] in _AUX or words[-1].endswith("ly")):
            words.pop()
        if words:
            cut = next((i for i, w in enumerate(words) if i and w in _STOP), len(words))
            return words[:cut] if words[0] not in _STOP else words
    return []


def _ordinary(words: list[str]) -> bool:
    return bool(set(words) & _ORDINARY) and words[-1] not in _BODY | _PART


def _negated(text: str, start: int, end: int, finite: bool) -> bool:
    m = _NEG_BEFORE.search(text[max(0, start - 90):start])
    if m and not (finite and "," in m.group(1)):         # "without cuts, he morphs" is no negation of the morph
        return True
    return not finite and bool(_NEG_AFTER.match(text[end:end + 90]))


def change_wording(text: str, brief: bool = False) -> list[tuple[str, bool]]:
    """[(wording, inside a negation)] for every place that lets one body become another on screen. brief=True asks for
    more: a bare "morph" or "becomes" is no request for a visible change."""
    plain = _plain(text)
    hits: list[tuple[int, int, bool]] = []

    def add(start: int, end: int, finite: bool = False) -> None:
        hits.append((start, end, _negated(plain, start, end, finite)))

    for m in _VERB.finditer(plain):
        verb = m.group(0).lower()
        gradual = re.search(r"(?i)\b" + _GRADUAL + r"\s+(?:\w+\s+)?$", plain[max(0, m.start() - 40):m.start()])
        start = m.start() - len(gradual.group(0)) if gradual else m.start()
        slow = bool(gradual)
        bare = not verb.endswith(("s", "ing", "ed"))      # "Turn him into ...": an instruction, not an event
        what = _changing(plain[max(0, m.start() - 160):m.start()])
        source: list[str] = []
        moved = False
        if m.group("become"):
            end = m.end()
            if not gradual and re.search(r"(?i)\bedit\w*\b[^.;\n]*$", plain[max(0, m.start() - 160):m.start()]):
                continue                                  # "the only edit is the performer, who becomes <Subject 1>"
        else:
            into = _INTO.match(plain, m.end())
            middle = _words(into.group("middle")) if into else []
            slow = slow or bool(re.search(r"(?i)\b" + _GRADUAL + r"\b", into.group("middle") if into else ""))
            middle = [w for w in middle if not w.endswith("ly")]
            if middle and middle[0] == "from":
                source = middle[1:]
            elif middle:                                  # "turns him into": the object is what changes
                what, moved = middle, True
            if into and into.group("prep").lower() == "to" and not m.group("strong") and not (
                    verb.startswith("transition") or (source and verb.startswith("chang"))):
                into = None
            if into is None:
                if (m.group("strong") and verb.startswith("morph") and not bare and not _DONE.match(plain[m.end():m.end() + 60])
                        and not (what and _ordinary(what))
                        and (not brief or (verb == "morphs" and set(what) & (_BODY | _PART)))):
                    add(start, m.end(), verb.endswith("s"))
                continue
            end = into.end()
        if what and _ordinary(what) or source and _ordinary(source):
            continue
        after = re.match(r"[^.,;:\n]{0,80}", plain[end:end + 80]).group(0)
        near = _words(after)
        while near and near[0].endswith("ly"):
            near.pop(0)
        cut = next((i for i, w in enumerate(near) if w in _STOP), len(near))
        target = near[:min(cut, 6)]
        if not target or _ordinary(target) or set(target) & _ORDINARY and "tagtag" not in target or \
                target[0].endswith("ing"):
            continue
        tag = "tagtag" in near[:7]
        body = bool(set(target) & (_BODY | _PART)) or bool(set(source) & (_BODY | _PART))
        named = target[0] in _DETERMINERS
        who = bool(set(what) & (_BODY | _PART))
        part = bool(set(what) & _PART)
        if bare and (moved or not who):
            hit = slow and (tag or body or named)
        elif m.group("become"):
            hit = slow and (tag or named or body) or not brief and (tag or who and body)
        elif verb.startswith(("transition", "chang")) and plain[:end].rstrip().lower().endswith(" to"):
            hit = tag or body
        elif m.group("strong"):
            hit = True
        elif moved or brief:                              # "turns into the ballroom": the rule stays on in doubt
            hit = tag or body
        else:
            hit = tag or slow and (named or body) or who and (named or body or part)
        if hit:
            words = re.match(r"\s*(?:[^\s.,;:]+\s*){1,%d}" % len(target), plain[end:end + 90])
            add(start, end + (len(words.group(0).rstrip()) if words else 0), verb.endswith("s"))

    for m in _NOUN.finditer(plain):
        near = _words(re.match(r"[^.;\n]{0,80}", plain[m.end():m.end() + 80]).group(0))[:10]
        body = bool(set(near) & (_BODY | _PART))
        if (m.group("trans") and not body) or (set(near) & _ORDINARY and (m.group("trans") or not body)):
            continue
        add(m.start(), m.end())
    for m in _GRADUAL_REPLACE.finditer(plain):
        near = _words(plain[m.end():m.end() + 80])[:7]
        if set(near) & (_BODY | _PART) or set(_changing(plain[max(0, m.start() - 160):m.start()])) & (_BODY | _PART):
            add(m.start(), m.end())
    for m in _STORY.finditer(plain):
        add(*m.span(), finite=True)
    return [(" ".join(text[a:b].split()), negated) for a, b, negated in sorted(hits)]


_FIRST = re.compile(r"(?i)\b(?:first|opening|initial)\s+frame\b|\bframe\s+(?:0|zero|one|1)\b")
_THERE = re.compile(r"(?i)\b(?:is|are|be|stays?|already|complete|in place|replaced|present)\b")
_NOT_YET = re.compile(r"(?i)\b(?:still|original|then|after|starts?|begins?|until|later)\b|(?<!never )(?<!not )\bhuman\b")
_ALREADY = re.compile(r"(?i)\balready\s+(?:(?:fully|completely|entirely)\s+)?(?:an?\s|the\s|tagtag|complete|done|finished|"
                      r"in place|replaced|transformed|there\b|present\b)")


@lru_cache(64)                                 # the live checks ask about the same brief again and again
def on_screen_change(brief: str) -> bool:
    """True when the brief itself asks for a visible change over time. It is not enough to name one: a brief that rules
    it out, or says the replacement is there on the first frame, keeps the first-frame rule."""
    if not any(not negated for _, negated in change_wording(brief, brief=True)):
        return False
    for sentence in re.split(r"(?<=[.!?;])\s+|\n+", brief):
        plain = _plain(sentence)
        there = _ALREADY.search(plain) or (_FIRST.search(plain) and _THERE.search(plain) and not _NOT_YET.search(plain))
        if there and not any(not negated for _, negated in change_wording(sentence, brief=True)):
            return False
    return True
