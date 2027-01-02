/**
 * mmx_h3_writer_p2_core.js — Pure, zero-DOM logic for Writer Studio v2 Phases 2–4 & Music 3:
 *   - Live checks & last-to-first UTF-16 fix application (POST /check)
 *   - Versions, word-diff verification & section picking (GET/POST /versions*)
 *   - Presets partial merge & server drafts payload (GET/POST /presets*, /drafts*)
 *   - Variants request validation (POST /variants)
 *   - Judge result summary (POST /judge)
 *   - Sequence autosave-lock helper (POST /sequence/*)
 *   - Music 3 Apply target discovery (incl. UUID subgraph template & wired-input guard)
 *
 * Zero DOM / ComfyUI imports so every helper is unit-testable in Node.
 * License: GPL-3.0 (ComfyUI-MiniMaxSuite)
 */

export const PRESET_MERGE_KEYS = Object.freeze([
    "mode",
    "video_role",
    "media",
    "brief",
    "negative",
    "trigger_line",
    "instruction",
    "seconds",
    "ratio",
    "provider",
    "model",
    "options",
]);

/**
 * Stable workflow identifier sent on every job, version & draft call (<= 200 chars).
 */
export function computeWorkflowId(appObj) {
    const raw = appObj?.rootGraph?.id ?? appObj?.graph?.id ?? "";
    return String(raw || "").trim().slice(0, 200);
}

/**
 * Normalize audit objects from both new (`{ pass, failures, warnings }`) and legacy
 * (`{ ok, issues, warnings }`) backend shapes.
 */
export function normalizeAudit(audit) {
    if (!audit || typeof audit !== "object") return null;
    const failures = Array.isArray(audit.failures)
        ? audit.failures
        : (Array.isArray(audit.issues) ? audit.issues : []);
    const warnings = Array.isArray(audit.warnings) ? audit.warnings : [];
    const pass = typeof audit.pass === "boolean"
        ? audit.pass
        : (typeof audit.ok === "boolean" ? audit.ok : failures.length === 0);
    return { pass, failures, warnings };
}

/**
 * Apply UTF-16 edits from `POST /check` from LAST to FIRST (`API_writer_core.md` §3).
 * Refuses out-of-bounds or overlapping edits without corrupting the source string.
 *
 * @param {string} text
 * @param {Array<{ start: number, end: number, text: string }>} edits
 * @returns {{ ok: boolean, text: string, applied: number, error?: string }}
 */
export function applyCheckEdits(text, edits) {
    const src = String(text ?? "");
    if (!Array.isArray(edits) || edits.length === 0) {
        return { ok: false, text: src, applied: 0, error: "No edits provided." };
    }
    const normalized = [];
    for (const e of edits) {
        if (!e || typeof e !== "object") {
            return { ok: false, text: src, applied: 0, error: "Invalid edit entry." };
        }
        const start = Number(e.start);
        const end = Number(e.end);
        if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end < start || end > src.length) {
            return { ok: false, text: src, applied: 0, error: `Edit range [${start}, ${end}] out of bounds (len ${src.length}).` };
        }
        normalized.push({ start, end, text: String(e.text ?? "") });
    }
    // Sort ascending to verify non-overlap, then apply descending (last to first)
    const asc = [...normalized].sort((a, b) => (a.start - b.start) || (a.end - b.end));
    for (let i = 1; i < asc.length; i++) {
        if (asc[i].start < asc[i - 1].end) {
            return { ok: false, text: src, applied: 0, error: "Overlapping edits refused." };
        }
    }
    let out = src;
    for (let i = asc.length - 1; i >= 0; i--) {
        const { start, end, text: rep } = asc[i];
        out = out.slice(0, start) + rep + out.slice(end);
    }
    return { ok: true, text: out, applied: asc.length };
}

/**
 * Filter check findings against ignored finding IDs, tally counts by severity,
 * and produce diagnostic underline spans (including `finding.more` spans).
 */
export function summarizeCheckFindings(findings = [], ignoredIds = new Set()) {
    const ignored = ignoredIds instanceof Set ? ignoredIds : new Set(ignoredIds || []);
    const visible = [];
    const hidden = [];
    const counts = { error: 0, warning: 0, hint: 0 };
    const ranges = [];

    for (const f of Array.isArray(findings) ? findings : []) {
        if (!f || typeof f !== "object") continue;
        const id = String(f.id || "");
        if (id && ignored.has(id)) {
            hidden.push(f);
            continue;
        }
        visible.push(f);
        const sev = f.severity === "error" ? "error" : f.severity === "warning" ? "warning" : "hint";
        counts[sev] += 1;
        const pushSpan = (s, e) => {
            if (Number.isInteger(s) && Number.isInteger(e) && e > s && s >= 0) {
                ranges.push({ start: s, end: e, severity: sev, id });
            }
        };
        pushSpan(f.start, f.end);
        if (Array.isArray(f.more)) {
            for (const pair of f.more) {
                if (Array.isArray(pair) && pair.length >= 2) pushSpan(pair[0], pair[1]);
            }
        }
    }
    return { visible, hidden, counts, ranges };
}

/**
 * Merge a preset's partial `values` onto the current studio state.
 * Only keys present in `presetValues` are touched; all other fields remain unchanged (`API_writer_core.md` §4).
 */
export function mergePresetValues(currentState, presetValues) {
    const next = {
        ...(currentState || {}),
        options: { ...(currentState?.options || {}) },
    };
    const vals = presetValues && typeof presetValues === "object" ? presetValues : {};
    const changed = [];
    for (const key of PRESET_MERGE_KEYS) {
        if (!(key in vals) || vals[key] === undefined) continue;
        if (key === "options" && vals.options && typeof vals.options === "object") {
            next.options = { ...next.options, ...vals.options };
            changed.push("options");
        } else if (key === "seconds") {
            next.seconds = vals.seconds === null || vals.seconds === "" ? "" : String(vals.seconds);
            changed.push("seconds");
        } else {
            next[key] = vals[key];
            changed.push(key);
        }
    }
    return { next, changed };
}

/**
 * Build the `values` object sent to `POST /drafts` and `POST /drafts/file` (`API_writer_core.md` §6).
 * Never includes `api_key_env` or secrets.
 */
export function buildDraftValues(state, promptText = null) {
    const refs = Array.isArray(state?.refs)
        ? state.refs.map((r) => String(r?.shown || r?.name || r?.tag || "").trim()).filter(Boolean)
        : [];
    const values = {
        mode: String(state?.mode || "Replacement"),
        video_role: String(state?.video_role || "auto"),
        media: String(state?.media || "no_audio"),
        brief: String(state?.brief || ""),
        negative: String(state?.negative || ""),
        trigger_line: String(state?.trigger_line || ""),
        ratio: String(state?.ratio || ""),
        provider: String(state?.provider || "ollama"),
        model: String(state?.model || ""),
        prompt: String(promptText !== null ? promptText : (state?.last_prompt || "")),
        references: refs,
        options: { ...(state?.options || {}) },
    };
    if (state?.seconds !== "" && state?.seconds != null && Number.isFinite(Number(state.seconds))) {
        values.seconds = Number(state.seconds);
    }
    if (state?.instruction) {
        values.instruction = String(state.instruction);
    }
    return values;
}

/**
 * Build `POST /versions/pick` payload from base version id and `{ sectionName: versionId }` map.
 */
export function buildPickPayload(baseId, sectionMap) {
    const base = String(baseId || "").trim();
    const parts = {};
    for (const [sec, vid] of Object.entries(sectionMap || {})) {
        const s = String(sec || "").trim();
        const v = String(vid || "").trim();
        if (s && v && v !== base) parts[s] = v;
    }
    return { base, parts };
}

/**
 * Reconstruct A and B text from `POST /versions/diff` word operations (`same` + `del` = a, `same` + `add` = b).
 */
export function reconstructDiffSides(section) {
    if (!section || !Array.isArray(section.words) || section.words.length === 0) {
        return { a: String(section?.a ?? ""), b: String(section?.b ?? "") };
    }
    let a = "";
    let b = "";
    for (const w of section.words) {
        const t = String(w?.text ?? "");
        if (w?.op === "same") { a += t; b += t; }
        else if (w?.op === "del") { a += t; }
        else if (w?.op === "add") { b += t; }
    }
    return { a, b };
}

/**
 * Validate and build a `POST /variants` request body (`API_writer_core.md` §2).
 * Enforces count 1–6 (or variants list 1–6), parallel 1–4, and distinct styles when provider === "template".
 */
export function buildVariantsRequest(baseRequest, {
    count = 3,
    variantsList = null,
    parallel = 2,
    graph = {},
    workflow = "",
    clientId = "",
    allowNow = false,
} = {}) {
    const par = Math.max(1, Math.min(4, Math.round(Number(parallel) || 2)));
    const body = {
        request: baseRequest,
        graph,
        workflow: String(workflow || "").slice(0, 200),
        client_id: String(clientId || ""),
        allow_now: Boolean(allowNow),
        parallel: par,
    };

    const isTemplate = String(baseRequest?.provider || "") === "template";

    if (Array.isArray(variantsList) && variantsList.length > 0) {
        if (variantsList.length > 6) {
            return { ok: false, error: "At most 6 variants can be generated at once." };
        }
        const cleaned = variantsList.map((v) => {
            const item = {};
            if (v.seed !== "" && v.seed !== null && v.seed !== undefined && Number.isFinite(Number(v.seed))) {
                item.seed = Math.round(Number(v.seed));
            }
            if (v.style != null && String(v.style).trim()) {
                item.style = String(v.style).trim().slice(0, 300);
            }
            if (v.temperature !== "" && v.temperature !== null && v.temperature !== undefined && Number.isFinite(Number(v.temperature))) {
                item.temperature = Number(v.temperature);
            }
            return item;
        });
        if (isTemplate) {
            const styles = cleaned.map((v) => (v.style || "").toLowerCase());
            if (new Set(styles).size !== styles.length) {
                return { ok: false, error: "Template provider ignores seeds — give each variant a distinct Style." };
            }
        }
        body.variants = cleaned;
        return { ok: true, body };
    }

    const n = Math.max(1, Math.min(6, Math.round(Number(count) || 3)));
    if (isTemplate && n > 1) {
        return { ok: false, error: "Template provider ignores seeds — use custom variant rows with distinct Styles." };
    }
    body.count = n;
    return { ok: true, body };
}

/**
 * Normalize a `GET /job/{id}` judge result (`API_writer_core.md` §5).
 * CRITICAL: `status === "NOT RUN"` has `score === null` and must NEVER be displayed as 0.
 */
export function summarizeJudgePayload(judge) {
    if (!judge || typeof judge !== "object") {
        return {
            notRun: true,
            scoreLabel: "NOT RUN",
            scorePct: null,
            reason: "No judge result.",
            stability: null,
            warnings: [],
            clauses: [],
            suggestion: null,
        };
    }
    const status = String(judge.status || "");
    const notRun = status.toUpperCase() === "NOT RUN" || judge.score === null || judge.score === undefined;
    const scoreNum = !notRun && Number.isFinite(Number(judge.score)) ? Number(judge.score) : null;
    const scorePct = scoreNum !== null ? Math.round(scoreNum * 100) : null;
    const scoreLabel = notRun ? "NOT RUN" : `${scorePct}%`;
    const warnings = Array.isArray(judge.warnings) ? judge.warnings.map(String).filter(Boolean) : [];
    const clauses = Array.isArray(judge.clauses)
        ? judge.clauses.map((c) => ({
            id: String(c.id || ""),
            kind: String(c.kind || ""),
            text: String(c.text || ""),
            ref: String(c.ref || ""),
            verdict: String(c.verdict || "unjudged"),
            reason: String(c.reason || (c.kind === "sound" ? "Pictures do not show sound." : "")),
            scored: Boolean(c.scored),
        }))
        : [];
    const suggestion = judge.suggestion && typeof judge.suggestion === "object"
        ? {
            instruction: String(judge.suggestion.instruction || ""),
            clauses: Array.isArray(judge.suggestion.clauses) ? judge.suggestion.clauses.map(String) : [],
            prompt: String(judge.suggestion.prompt || ""),
        }
        : null;
    return {
        notRun,
        scoreLabel,
        scorePct,
        scored: Number(judge.scored ?? 0),
        framesJudged: Number(judge.frames_judged ?? 0),
        framesTotal: Number(judge.frames_total ?? 0),
        judgeModel: String(judge.judge_model || ""),
        reason: String(judge.reason || ""),
        stability: judge.stability != null && Number.isFinite(Number(judge.stability)) ? Number(judge.stability) : null,
        warnings,
        clauses,
        suggestion,
    };
}

/**
 * Autosave gate for Sequence mode (`CLAUDE n166` #3 & `API_writer_media.md` §3):
 * Holds autosave while `POST /sequence/{id}/write` is in flight so it never triggers `409 sequence_changed`.
 */
export function createSequenceSaveGate() {
    let writeInFlight = false;
    let pendingFlush = false;
    return {
        beginWrite() { writeInFlight = true; },
        endWrite() {
            writeInFlight = false;
            const shouldFlush = pendingFlush;
            pendingFlush = false;
            return shouldFlush;
        },
        canAutosaveNow() {
            if (writeInFlight) {
                pendingFlush = true;
                return false;
            }
            return true;
        },
        isWriteInFlight() { return writeInFlight; },
    };
}

/**
 * Discover MiniMax Music 3 Apply targets across rootGraph + nested subgraphs (`API_writer_media.md` §4).
 * Matches:
 *  1. Known server targets (`MiniMaxMusic3TextEncode`, `ComfyCloudMiniMaxMusic3TextToAudioNode`)
 *  2. ComfyUI's official "Text to Music (MiniMax Music 3)" UUID subgraph node (identified by having
 *     BOTH `caption` and `lyrics` widgets together, regardless of class UUID).
 * Marks each widget as writable ONLY when it is NOT fed by an incoming wire.
 */
export function collectMusicTargets(rootGraph, serverTargets = []) {
    if (!rootGraph) return [];
    const byClass = new Map((Array.isArray(serverTargets) ? serverTargets : []).map((t) => [String(t.class), t]));
    const out = [];

    const isInputWired = (node, name) => {
        const inp = (node?.inputs || []).find((i) => i && i.name === name);
        return Boolean(inp && inp.link != null);
    };
    const hasWidget = (node, name) => (node?.widgets || []).some((w) => w && w.name === name && w.type !== "converted-widget");

    const walk = (g, idPrefix, titlePrefix) => {
        for (const n of (g?._nodes || g?.nodes || [])) {
            if (!n) continue;
            const idStr = String(n.id);
            const execId = idPrefix.length ? `${idPrefix.join(":")}:${idStr}` : idStr;
            const cls = String(n.type || n.comfyClass || "");
            const spec = byClass.get(cls);
            const isSubgraphMusic = !spec && hasWidget(n, "caption") && hasWidget(n, "lyrics");

            if (spec || isSubgraphMusic) {
                const captionField = spec ? String(spec.caption || "caption") : "caption";
                const lyricsField = spec ? String(spec.lyrics || "lyrics") : "lyrics";
                const captionWritable = hasWidget(n, captionField) && !isInputWired(n, captionField);
                const lyricsWritable = hasWidget(n, lyricsField) && !isInputWired(n, lyricsField);
                const prefixStr = titlePrefix.length ? `${titlePrefix.join(" › ")} › ` : "";
                const title = String(n.title || (isSubgraphMusic ? "Text to Music (Subgraph)" : cls));
                out.push({
                    id: execId,
                    title,
                    class: cls,
                    captionField,
                    lyricsField,
                    dynamic: spec ? Boolean(spec.dynamic) : true,
                    paid: spec ? Boolean(spec.paid) : false,
                    isSubgraphTemplate: isSubgraphMusic,
                    captionWritable,
                    lyricsWritable,
                    label: `${prefixStr}${title} [${execId}]${spec?.paid ? " (Cloud · paid)" : ""}`,
                });
            }

            const sub = n.subgraph || (typeof n.isSubgraphNode === "function" && n.isSubgraphNode() ? n.subgraph : null);
            if (sub) {
                const subName = String(n.title || n.type || `Subgraph ${idStr}`);
                walk(sub, [...idPrefix, idStr], [...titlePrefix, subName]);
            }
        }
    };
    walk(rootGraph, [], []);
    return out;
}
