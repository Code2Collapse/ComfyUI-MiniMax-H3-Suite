/**
 * mmx_h3_writer_highlights.js — Editable H3 prompt syntax highlighter, hover-peek hit-test,
 * and caret reference insertion for the Floating H3 Prompt Writer studio window.
 *
 * Adapted token grammar & single-text-node CSS.highlights mirror concept from
 * ComfyUI-MiniMaxH3-Prompt-Writer v0.4.9 (MIT License).
 * Zero innerHTML for untrusted text; uses .mmx-hw-* / mmx-hw-hl-* registry names only.
 * License: GPL-3.0 (ComfyUI-MiniMaxSuite)
 */

const OFFICIAL_PATTERN = new RegExp(
    [
        "(?<dialogue><d>[\\s\\S]*?</d>)",
        "(?<media>@(?:Image|Video|Audio)\\d+|<(?:Picture|Video|Audio)\\s+\\d+>)",
        "(?<subject><Subject\\s+\\d+>)",
        "(?<section>^[ \\t]*(?:(?:subject_definitions|summary|retention_analysis|detailed_description|integrated_multimodal_description|overall_soundscape|non_diegetic_music)[ \\t]*:|###\\s+(?:Global Metadata|Vocal Details|Arrangement)\\s*$))",
        "(?<shot>\\[(?:Shot\\s+\\d+|Intro|Verse(?:\\s+\\d+)?|Pre-Chorus|Chorus(?:\\s+\\d+)?|Bridge|Instrumental|Final Chorus|Outro)\\])",
        "(?<time>\\b(?:\\d{1,2}:\\d{2}(?:\\.\\d{1,3})?|\\d+(?:\\.\\d+)?\\s+seconds?)\\b)",
    ].join("|"),
    "gim",
);

const COMPACT_PATTERN = new RegExp(
    "(?<media><Picture\\s+\\d+>)|(?<section>^[ \\t]*(?:overall_soundscape|non_diegetic_music)[ \\t]*:)",
    "gim",
);

export const HIGHLIGHT_KINDS = [
    "image",
    "video",
    "audio",
    "subject",
    "section",
    "shot",
    "time",
    "dialogue",
];

/**
 * Normalize a matched media token (@Image1 / <Picture 1>) into { mediaKind, canonicalTag }.
 */
export function parseMediaReference(raw) {
    const m = String(raw || "").match(
        /@(?<legacy>Image|Video|Audio)(?<legacyNum>\d+)|<(?<official>Picture|Video|Audio)\s+(?<officialNum>\d+)>/i,
    );
    if (!m?.groups) return null;
    const rawType = m.groups.official || (m.groups.legacy?.toLowerCase() === "image" ? "Picture" : m.groups.legacy);
    if (!rawType) return null;
    const type = rawType.charAt(0).toUpperCase() + rawType.slice(1).toLowerCase();
    const num = m.groups.officialNum || m.groups.legacyNum;
    const mediaKind = type === "Picture" ? "image" : type.toLowerCase();
    return { mediaKind, canonicalTag: `<${type} ${num}>`, number: Number(num) };
}

/**
 * Tokenize H3 prompt text into non-overlapping highlighted spans [{ start, end, kind, text, ref }].
 * Pure function; never mutates input text.
 */
export function tokenizePrompt(text, format = "official") {
    const src = String(text ?? "");
    if (!src) return [];
    const re = new RegExp(
        format === "compact" ? COMPACT_PATTERN.source : OFFICIAL_PATTERN.source,
        "gim",
    );
    const out = [];
    let m;
    while ((m = re.exec(src)) !== null) {
        if (!m[0]) {
            re.lastIndex += 1;
            continue;
        }
        const g = m.groups || {};
        let kind = "dialogue";
        let ref = null;
        if (g.media) {
            const parsed = parseMediaReference(m[0]);
            kind = parsed?.mediaKind || "image";
            ref = parsed?.canonicalTag || null;
        } else if (g.subject) {
            kind = "subject";
        } else if (g.section) {
            kind = "section";
        } else if (g.shot) {
            kind = "shot";
        } else if (g.time) {
            kind = "time";
        }
        out.push({
            start: m.index,
            end: m.index + m[0].length,
            kind,
            text: m[0],
            ref,
        });
    }
    return out;
}

/**
 * Find the canonical media tag (<Picture N>, <Video N>, <Audio N>) covering a character offset.
 */
export function findRefTagAtOffset(text, offset, format = "official") {
    const pos = Number(offset);
    if (!Number.isFinite(pos) || pos < 0) return null;
    const tokens = tokenizePrompt(text, format);
    for (const tok of tokens) {
        if (tok.ref && pos >= tok.start && pos <= tok.end) {
            return tok.ref;
        }
    }
    return null;
}

/**
 * Insert a reference tag (e.g. "<Picture 1>") at the textarea caret with smart spacing.
 * Preserves selection/scroll and dispatches an input event so listeners stay synced.
 */
export function insertReferenceAtCaret(textarea, tag) {
    if (!textarea || !tag) return false;
    const val = String(textarea.value || "");
    const start = Number.isInteger(textarea.selectionStart) ? textarea.selectionStart : val.length;
    const end = Number.isInteger(textarea.selectionEnd) ? textarea.selectionEnd : start;
    const before = val.slice(0, start);
    const after = val.slice(end);
    const needLead = before.length > 0 && !/[\s([{"']$/.test(before);
    const needTrail = after.length > 0 && !/^[\s.,;:!?)\]}"']/.test(after);
    const insert = `${needLead ? " " : ""}${tag}${needTrail ? " " : ""}`;
    textarea.value = before + insert + after;
    const nextPos = start + insert.length;
    try {
        textarea.focus();
        textarea.setSelectionRange(nextPos, nextPos);
    } catch (_e) { /* headless/mock textarea */ }
    try {
        textarea.dispatchEvent(new Event("input", { bubbles: true }));
    } catch (_e) { /* mock */ }
    return true;
}

/**
 * Single-text-node CSS Custom Highlight API mirror painter.
 * Keeping the mirror as ONE text node prevents Chromium sub-pixel line-wrap drift between
 * the visible highlight layer and the transparent editable textarea caret.
 * Falls back safely to DOM text/mark nodes (zero innerHTML) if CSS.highlights is unavailable.
 */
export function createPromptHighlighter(doc, idPrefix = "mmx-hw-hl") {
    const win = doc?.defaultView;
    const registry = win?.CSS?.highlights || null;
    const HighlightCtor = win?.Highlight || null;
    const groups = new Map();
    const diagGroups = new Map();

    function clearDiagnostics() {
        for (const [name, group] of diagGroups) {
            try {
                if (registry?.get(name) === group) registry.delete(name);
            } catch (_e) { /* ignore */ }
        }
        diagGroups.clear();
    }

    function clear() {
        clearDiagnostics();
        for (const [name, group] of groups) {
            try {
                if (registry?.get(name) === group) registry.delete(name);
            } catch (_e) { /* ignore */ }
        }
        groups.clear();
    }

    function applyDiagnosticRanges(layer, diagRanges = []) {
        clearDiagnostics();
        if (!registry || !HighlightCtor || !layer) return;
        const textNode = layer.firstChild;
        if (!textNode || textNode.nodeType !== 3) return;
        const maxLen = textNode.nodeValue?.length || 0;
        for (const d of Array.isArray(diagRanges) ? diagRanges : []) {
            const start = Number(d?.start);
            const end = Number(d?.end);
            if (!Number.isInteger(start) || !Number.isInteger(end) || end <= start || start < 0 || end > maxLen) continue;
            const sev = d.severity === "error" ? "error" : d.severity === "warning" ? "warning" : "hint";
            const name = `${idPrefix}-diag-${sev}`;
            let group = diagGroups.get(name);
            if (!group) {
                group = new HighlightCtor();
                diagGroups.set(name, group);
                registry.set(name, group);
            }
            const range = doc.createRange();
            range.setStart(textNode, start);
            range.setEnd(textNode, end);
            group.add(range);
        }
    }

    function paint(layer, text, format = "official", diagRanges = null) {
        if (!layer) return;
        const raw = String(text ?? "");
        const display = `${raw}\n`;
        const tokens = tokenizePrompt(raw, format);

        if (registry && HighlightCtor) {
            for (const [name, group] of groups) {
                try {
                    if (registry.get(name) === group) registry.delete(name);
                } catch (_e) { /* ignore */ }
            }
            groups.clear();
            if (layer.textContent !== display || layer.childNodes.length !== 1 || layer.firstChild?.nodeType !== 3) {
                layer.textContent = display;
            }
            const textNode = layer.firstChild;
            if (textNode && tokens.length) {
                for (const tok of tokens) {
                    if (tok.end <= tok.start || tok.end > display.length) continue;
                    const name = `${idPrefix}-${tok.kind}`;
                    let group = groups.get(name);
                    if (!group) {
                        group = new HighlightCtor();
                        groups.set(name, group);
                        registry.set(name, group);
                    }
                    const range = doc.createRange();
                    range.setStart(textNode, tok.start);
                    range.setEnd(textNode, tok.end);
                    group.add(range);
                }
            }
            if (diagRanges !== null) applyDiagnosticRanges(layer, diagRanges);
            return;
        }

        // Safe DOM fallback (zero innerHTML)
        const frag = doc.createDocumentFragment();
        let cursor = 0;
        for (const tok of tokens) {
            if (tok.start > cursor) {
                frag.appendChild(doc.createTextNode(raw.slice(cursor, tok.start)));
            }
            const mark = doc.createElement("mark");
            mark.className = `mmx-hw-hl--${tok.kind}`;
            if (tok.ref) mark.dataset.promptReference = tok.ref;
            mark.textContent = raw.slice(tok.start, tok.end);
            frag.appendChild(mark);
            cursor = tok.end;
        }
        if (cursor < raw.length) {
            frag.appendChild(doc.createTextNode(raw.slice(cursor)));
        }
        frag.appendChild(doc.createTextNode("\n"));
        layer.textContent = "";
        layer.appendChild(frag);
    }

    return { clear, clearDiagnostics, setDiagnostics: applyDiagnosticRanges, paint };
}
