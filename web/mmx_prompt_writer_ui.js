/**
 * mmx_prompt_writer_ui.js — L9.468 round 2 UI for H3 Prompt Writer & H3 Tagged Reference to Video.
 *
 *  - MiniMaxH3_H3PromptWriter:
 *      * When provider === "core CLIP (connected text encoder)": hides `model_id`, keeps `downloads`
 *        visible (official guide fetch), and shows/emphasises the `clip` input socket hint.
 *      * Renders a compact `BRIEF_JSON` (c2c.h3_brief.v1) viewer with action beats laid out on a
 *        duration timeline + a 1-click Copy button for `negatives.negpip`.
 *      * Renders execution `REPORT` lines with lines starting with `WARNING` highlighted in amber/crimson.
 *  - MiniMaxH3_TaggedReferenceToVideo:
 *      * Renders execution `report` (`ui.text[0]`) with `WARNING` lines highlighted cleanly.
 *
 * Zero INPUT_TYPES mutation, non-serialized DOM widget, zero ctx.shadowBlur.
 * License: Apache-2.0
 */
import { app } from "../../scripts/app.js";
import { openH3WriterWindow } from "./mmx_h3_writer_window.js";

const WRITER = "MiniMaxH3_H3PromptWriter";
const TAGGED = "MiniMaxH3_TaggedReferenceToVideo";
const IMG_REF = "MiniMaxH3_ImageAndReferenceToVideo";
const SPLIT_UP = "MiniMaxH3_SplitUpscale";
const CORE_CLIP = "core CLIP (connected text encoder)";
const STYLE_ID = "mmx-prompt-writer-l9468-v2";

function ensureStyles() {
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = `
.mmx-pw-hud{display:flex;flex-direction:column;gap:6px;padding:7px 8px;border-radius:7px;box-sizing:border-box;
  background:var(--cu-ground);border:1px solid var(--cu-edge);color:var(--cu-ink);
  font:500 11px/1.35 system-ui,-apple-system,Segoe UI,sans-serif;width:100%;overflow:hidden}
.mmx-pw-row{display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap}
.mmx-pw-hdr{font:700 11px/1 ui-monospace,monospace;letter-spacing:.05em;text-transform:uppercase;color:var(--cu-ink-soft)}
.mmx-pw-pill{padding:2px 6px;border-radius:4px;font:700 11px/1.1 ui-monospace,monospace;
  border:1px solid var(--cu-edge-strong);background:var(--cu-panel);color:var(--cu-ink-soft)}
.mmx-pw-pill--clip{border-color:var(--cu-accent);background:rgba(225, 29, 72,.22);color:var(--cu-ink)}
.mmx-pw-pill--ok{border-color:rgba(74,222,128,.55);background:rgba(74,222,128,.16);color:var(--cu-ok, rgb(134, 239, 172))}
.mmx-pw-pill--warn{border-color:var(--cu-danger);background:rgba(255,42,85,.18);color:var(--cu-series-4)}
.mmx-pw-pill--amber{border-color:rgba(245,194,107,.65);background:rgba(245,194,107,.16);color:var(--cu-warn)}
.mmx-pw-chips{display:flex;flex-wrap:wrap;gap:3px}
.mmx-pw-chip{padding:1px 5px;border-radius:3px;font:600 11px/1.25 ui-monospace,monospace;
  border:1px solid var(--cu-edge);background:var(--cu-panel);color:var(--cu-ink-soft)}
.mmx-pw-chip--ok{border-color:rgba(74,222,128,.45);background:rgba(74,222,128,.13);color:var(--cu-ok, rgb(134, 239, 172))}
.mmx-pw-chip--bad{border-color:rgba(255,42,85,.55);background:rgba(255,42,85,.16);color:var(--cu-series-4)}
.mmx-pw-chip--mid{border-color:rgba(245,194,107,.55);background:rgba(245,194,107,.14);color:var(--cu-warn)}
.mmx-pw-pre{margin:0;padding:5px 6px;border-radius:4px;background:var(--cu-panel);border:1px solid var(--cu-edge);
  color:var(--cu-ink-soft);font:500 11px/1.35 ui-monospace,monospace;white-space:pre-wrap;word-break:break-word;
  max-height:110px;overflow-y:auto}
.mmx-pw-btn{padding:2px 7px;border-radius:4px;cursor:pointer;border:1px solid var(--cu-edge-strong);
  background:rgba(225, 29, 72,.18);color:var(--cu-ink);font:600 11px/1.2 ui-monospace,monospace}
.mmx-pw-btn:hover{border-color:var(--cu-accent-hi);background:rgba(225, 29, 72,.32);color:var(--cu-ink)}
.mmx-pw-tl{display:flex;flex-direction:column;gap:4px;padding:5px 6px;border-radius:5px;
  background:var(--cu-sunken);border:1px solid var(--cu-edge)}
.mmx-pw-bar{position:relative;height:14px;border-radius:3px;background:var(--cu-panel);overflow:hidden;border:1px solid var(--cu-edge)}
.mmx-pw-seg{position:absolute;top:1px;bottom:1px;border-radius:2px;background:rgba(225, 29, 72,.55);
  border:1px solid var(--cu-accent-hi);min-width:6px;box-sizing:border-box}
.mmx-pw-beats{display:flex;flex-direction:column;gap:2px;max-height:92px;overflow-y:auto}
.mmx-pw-beat{display:grid;grid-template-columns:56px 1fr;gap:5px;font:500 11px/1.3 ui-monospace,monospace;color:var(--cu-ink-soft)}
.mmx-pw-bt{color:var(--cu-accent-hi);font-weight:700;white-space:nowrap}
.mmx-pw-rep{display:flex;flex-direction:column;gap:2px;max-height:110px;overflow-y:auto;padding:5px 6px;
  border-radius:5px;background:var(--cu-sunken);border:1px solid var(--cu-edge);font:500 11px/1.35 ui-monospace,monospace}
.mmx-pw-line{color:var(--cu-ink-soft);word-break:break-word}
.mmx-pw-line--warn{padding:2px 5px;border-radius:3px;background:rgba(245,194,107,.14);
  border-left:2px solid var(--cu-danger);color:var(--cu-warn);font-weight:600}
.mmx-pw-line--ref{padding:2px 5px;border-radius:3px;background:rgba(225, 29, 72,.16);
  border-left:2px solid var(--cu-accent-hi);color:var(--cu-ink);font-weight:600}
.mmx-pw-line--note{color:var(--cu-series-2)}
.mmx-pw-pill--exp{border-color:rgba(245,194,107,.65);background:rgba(245,194,107,.15);color:var(--cu-warn)}
.mmx-pw-hint{padding:4px 7px;border-radius:5px;background:rgba(245,194,107,.12);
  border-left:2px solid var(--cu-warn);color:var(--cu-warn);font:500 11px/1.35 system-ui,sans-serif}
.mmx-pw-empty{color:var(--cu-ink-dim);font-style:italic;font-size:11px}
`;
    document.head.appendChild(s);
}

function getW(node, name) {
    return (node.widgets || []).find((w) => w && w.name === name) || null;
}

function setHidden(w, hide) {
    if (!w) return;
    if (hide) {
        if (!w.__mmxPwSaved) w.__mmxPwSaved = { computeSize: w.computeSize, computeLayoutSize: w.computeLayoutSize, draw: w.draw };
        w.hidden = true;
        w.options = w.options || {};
        w.options.hidden = true;
        w.computeSize = () => [0, -4];
        w.computeLayoutSize = () => ({ minWidth: 0, minHeight: 0 });
        w.draw = () => {};
    } else if (w.__mmxPwSaved) {
        w.hidden = false;
        if (w.options) w.options.hidden = false;
        if (w.__mmxPwSaved.computeSize) w.computeSize = w.__mmxPwSaved.computeSize;
        else delete w.computeSize;
        if (w.__mmxPwSaved.computeLayoutSize) w.computeLayoutSize = w.__mmxPwSaved.computeLayoutSize;
        else delete w.computeLayoutSize;
        if (w.__mmxPwSaved.draw) w.draw = w.__mmxPwSaved.draw;
        else delete w.draw;
        delete w.__mmxPwSaved;
    } else {
        w.hidden = false;
        if (w.options) w.options.hidden = false;
    }
}

function tryParseBrief(raw) {
    if (!raw) return null;
    if (typeof raw === "object") return raw.schema === "c2c.h3_brief.v1" || Array.isArray(raw.beats) ? raw : null;
    const s = String(raw).trim();
    if (!s.startsWith("{")) return null;
    try {
        const j = JSON.parse(s);
        if (j && typeof j === "object" && (j.schema === "c2c.h3_brief.v1" || Array.isArray(j.beats) || j.negatives)) {
            return j;
        }
    } catch (_) { /* not JSON */ }
    return null;
}

function tryParseJson(raw) {
    if (!raw) return null;
    if (typeof raw === "object") return raw;
    const s = String(raw).trim();
    if (!s.startsWith("{")) return null;
    try { return JSON.parse(s); } catch (_) { return null; }
}

const REF_SECTIONS = [
    ["subject_definitions", "subjects"],
    ["summary", "summary"],
    ["retention_analysis", "retention"],
    ["detailed_description", "detailed"],
    ["overall_soundscape", "soundscape"],
    ["non_diegetic_music", "music"],
];
const BASE_SECTIONS = [
    ["integrated_multimodal_description", "description"],
    ["overall_soundscape", "soundscape"],
    ["non_diegetic_music", "music"],
];

function parseWriterMeta(reportText, promptText) {
    const rep = String(reportText || "");
    const pr = String(promptText || "");
    let guideKind = null;
    const gMatch = rep.match(/^guide:\s*(.+)$/im);
    if (gMatch) {
        const gVal = gMatch[1].toLowerCase();
        guideKind = gVal.includes("official") ? "official" : (gVal.includes("built-in") ? "builtin" : gVal.slice(0, 18));
    }
    let auditPass = null;
    const aMatch = rep.match(/^format audit:\s*(pass|fail)/im);
    if (aMatch) auditPass = aMatch[1].toLowerCase() === "pass";

    let sections = [];
    if (pr.trim()) {
        const isRef = /^\s*(subject_definitions|retention_analysis|detailed_description)\s*:/im.test(pr);
        const defs = isRef ? REF_SECTIONS : BASE_SECTIONS;
        sections = defs.map(([key, short]) => ({
            key,
            short,
            present: new RegExp(`^\\s*${key}\\s*:`, "im").test(pr),
        }));
    }
    const words = pr.trim() ? (pr.match(/[A-Za-z]+(?:[-'][A-Za-z]+)*/g) || []).length : 0;
    return { guideKind, auditPass, sections, words };
}

function retentionLabel(score) {
    const n = Number(score);
    if (!Number.isFinite(n) || n < 0) return null;
    if (n >= 0.9) return { label: "fully_preserved", cls: "mmx-pw-pill--ok" };
    if (n >= 0.5) return { label: "partially_preserved", cls: "mmx-pw-pill--amber" };
    return { label: "weak_reference", cls: "mmx-pw-pill--warn" };
}

function renderReportLines(box, text, opts = {}) {
    box.innerHTML = "";
    const lines = String(text || "").split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    if (!lines.length) {
        box.style.display = "none";
        return 0;
    }
    box.style.display = "flex";
    let warnCount = 0;
    let inRefBlock = false;
    for (const line of lines) {
        const div = document.createElement("div");
        const isWarn = /^WARNING\b/i.test(line) || (opts.warnVisualAug && /^WARNING\s+visual\s+cond\s+noise\s+aug/i.test(line));
        if (opts.highlightRefStrength && /^Reference strength\b/i.test(line)) {
            inRefBlock = true;
        } else if (inRefBlock && /^[A-Z][a-zA-Z0-9 _-]+:/.test(line) && !/^Reference strength\b/i.test(line)) {
            inRefBlock = false;
        }
        if (isWarn) {
            div.className = "mmx-pw-line mmx-pw-line--warn";
            warnCount++;
        } else if (inRefBlock) {
            div.className = "mmx-pw-line mmx-pw-line--ref";
        } else if (/^NOTE:/i.test(line)) {
            div.className = "mmx-pw-line mmx-pw-line--note";
        } else {
            div.className = "mmx-pw-line";
        }
        div.textContent = line;
        box.appendChild(div);
    }
    return warnCount;
}

function attachWriterUI(node) {
    if (node.__mmxPwUI) return;
    ensureStyles();

    const root = document.createElement("div");
    root.className = "mmx-pw-hud";
    root.addEventListener("pointerdown", (e) => e.stopPropagation());

    const topRow = document.createElement("div");
    topRow.className = "mmx-pw-row";
    const hdr = document.createElement("span");
    hdr.className = "mmx-pw-hdr";
    hdr.textContent = "H3 Prompt & Audit";
    const statusPill = document.createElement("span");
    statusPill.className = "mmx-pw-pill";
    statusPill.textContent = "direct";
    const openWinBtn = document.createElement("button");
    openWinBtn.type = "button";
    openWinBtn.className = "mmx-pw-btn";
    openWinBtn.textContent = "Open Window";
    openWinBtn.onclick = (e) => {
        e.stopPropagation();
        openH3WriterWindow({ writerNode: node });
    };
    const topRight = document.createElement("div");
    topRight.style.display = "flex";
    topRight.style.alignItems = "center";
    topRight.style.gap = "5px";
    topRight.append(statusPill, openWinBtn);
    topRow.append(hdr, topRight);

    // Official guide + 6-section format audit strip
    const auditWrap = document.createElement("div");
    auditWrap.className = "mmx-pw-tl";
    auditWrap.style.display = "none";
    const auditHdr = document.createElement("div");
    auditHdr.className = "mmx-pw-row";
    const guidePill = document.createElement("span");
    guidePill.className = "mmx-pw-pill";
    const formatPill = document.createElement("span");
    formatPill.className = "mmx-pw-pill";
    auditHdr.append(guidePill, formatPill);
    const secChips = document.createElement("div");
    secChips.className = "mmx-pw-chips";
    auditWrap.append(auditHdr, secChips);

    // Collapsible generated prompt preview + 1-click Copy button
    const promptWrap = document.createElement("div");
    promptWrap.className = "mmx-pw-tl";
    promptWrap.style.display = "none";
    const promptHdr = document.createElement("div");
    promptHdr.className = "mmx-pw-row";
    const promptTitle = document.createElement("span");
    promptTitle.className = "mmx-pw-hdr";
    promptTitle.textContent = "Prompt";
    const promptBtns = document.createElement("div");
    promptBtns.style.display = "flex";
    promptBtns.style.gap = "4px";
    const togglePromptBtn = document.createElement("button");
    togglePromptBtn.type = "button";
    togglePromptBtn.className = "mmx-pw-btn";
    togglePromptBtn.textContent = "Show";
    const copyPromptBtn = document.createElement("button");
    copyPromptBtn.type = "button";
    copyPromptBtn.className = "mmx-pw-btn";
    copyPromptBtn.textContent = "Copy Prompt";
    promptBtns.append(togglePromptBtn, copyPromptBtn);
    promptHdr.append(promptTitle, promptBtns);
    const promptPre = document.createElement("pre");
    promptPre.className = "mmx-pw-pre";
    promptPre.style.display = "none";
    promptWrap.append(promptHdr, promptPre);

    // Judge Adherence scorecard (Char-Eval retention vocabulary)
    const judgeWrap = document.createElement("div");
    judgeWrap.className = "mmx-pw-tl";
    judgeWrap.style.display = "none";
    const judgeHdr = document.createElement("div");
    judgeHdr.className = "mmx-pw-row";
    const judgeTitle = document.createElement("span");
    judgeTitle.className = "mmx-pw-hdr";
    judgeTitle.textContent = "Judge Adherence";
    const judgePill = document.createElement("span");
    judgePill.className = "mmx-pw-pill";
    judgeHdr.append(judgeTitle, judgePill);
    const judgeChips = document.createElement("div");
    judgeChips.className = "mmx-pw-chips";
    judgeWrap.append(judgeHdr, judgeChips);

    const tlWrap = document.createElement("div");
    tlWrap.className = "mmx-pw-tl";
    tlWrap.style.display = "none";
    const tlHdr = document.createElement("div");
    tlHdr.className = "mmx-pw-row";
    const tlTitle = document.createElement("span");
    tlTitle.className = "mmx-pw-hdr";
    tlTitle.textContent = "Beats Timeline";
    const copyNegBtn = document.createElement("button");
    copyNegBtn.type = "button";
    copyNegBtn.className = "mmx-pw-btn";
    copyNegBtn.textContent = "Copy NegPiP";
    copyNegBtn.style.display = "none";
    tlHdr.append(tlTitle, copyNegBtn);

    const bar = document.createElement("div");
    bar.className = "mmx-pw-bar";
    const beatsList = document.createElement("div");
    beatsList.className = "mmx-pw-beats";
    tlWrap.append(tlHdr, bar, beatsList);

    const repBox = document.createElement("div");
    repBox.className = "mmx-pw-rep";
    repBox.style.display = "none";

    root.append(topRow, auditWrap, promptWrap, judgeWrap, tlWrap, repBox);

    let lastPrompt = "";
    togglePromptBtn.onclick = (e) => {
        e.stopPropagation();
        const open = promptPre.style.display !== "none";
        promptPre.style.display = open ? "none" : "block";
        togglePromptBtn.textContent = open ? "Show" : "Hide";
        node.setDirtyCanvas?.(true, true);
    };
    copyPromptBtn.onclick = async (e) => {
        e.stopPropagation();
        if (!lastPrompt) return;
        try {
            await navigator.clipboard.writeText(lastPrompt);
            copyPromptBtn.textContent = "Copied";
            setTimeout(() => { copyPromptBtn.textContent = "Copy Prompt"; }, 1400);
        } catch (_) {
            copyPromptBtn.textContent = "Copy failed";
            setTimeout(() => { copyPromptBtn.textContent = "Copy Prompt"; }, 1400);
        }
    };

    const renderAuditAndPrompt = (repText, promptText) => {
        const meta = parseWriterMeta(repText, promptText);
        const hasAudit = meta.guideKind !== null || meta.auditPass !== null || meta.sections.length > 0;
        auditWrap.style.display = hasAudit ? "flex" : "none";
        if (hasAudit) {
            if (meta.guideKind === "official") {
                guidePill.textContent = "OFFICIAL GUIDE";
                guidePill.className = "mmx-pw-pill mmx-pw-pill--ok";
                guidePill.style.display = "inline-block";
            } else if (meta.guideKind === "builtin") {
                guidePill.textContent = "BUILT-IN GUIDE";
                guidePill.className = "mmx-pw-pill mmx-pw-pill--amber";
                guidePill.style.display = "inline-block";
            } else {
                guidePill.style.display = "none";
            }
            if (meta.auditPass === true) {
                formatPill.textContent = "FORMAT PASS";
                formatPill.className = "mmx-pw-pill mmx-pw-pill--ok";
                formatPill.style.display = "inline-block";
            } else if (meta.auditPass === false) {
                formatPill.textContent = "FORMAT FAIL";
                formatPill.className = "mmx-pw-pill mmx-pw-pill--warn";
                formatPill.style.display = "inline-block";
            } else {
                formatPill.style.display = "none";
            }
            secChips.innerHTML = "";
            for (const s of meta.sections) {
                const c = document.createElement("span");
                c.className = "mmx-pw-chip " + (s.present ? "mmx-pw-chip--ok" : "mmx-pw-chip--bad");
                c.textContent = s.short;
                c.title = `${s.key}: ${s.present ? "present" : "MISSING"}`;
                secChips.appendChild(c);
            }
        }
        lastPrompt = String(promptText || "").trim();
        if (lastPrompt) {
            promptWrap.style.display = "flex";
            promptTitle.textContent = `Prompt (${meta.words}w)`;
            promptPre.textContent = lastPrompt;
        } else {
            promptWrap.style.display = "none";
            promptPre.style.display = "none";
            togglePromptBtn.textContent = "Show";
        }
    };

    const renderJudge = (judgeRaw, scoreRaw) => {
        const obj = tryParseJson(judgeRaw);
        const sc = scoreRaw != null && Number.isFinite(Number(scoreRaw)) ? Number(scoreRaw) : (obj?.score ?? -1);
        const ret = retentionLabel(sc);
        const clauses = Array.isArray(obj?.clauses) ? obj.clauses : [];
        if (!ret && !clauses.length) {
            judgeWrap.style.display = "none";
            return;
        }
        judgeWrap.style.display = "flex";
        const stab = Number.isFinite(Number(obj?.stability)) ? ` · stab ${(Number(obj.stability) * 100).toFixed(0)}%` : "";
        judgeTitle.textContent = `Judge${stab}`;
        if (ret) {
            judgePill.textContent = `${(sc * 100).toFixed(0)}% · ${ret.label}`;
            judgePill.className = "mmx-pw-pill " + ret.cls;
        } else {
            judgePill.textContent = String(obj?.status || "NOT RUN");
            judgePill.className = "mmx-pw-pill";
        }
        judgeChips.innerHTML = "";
        for (const cl of clauses.slice(0, 16)) {
            const v = String(cl?.verdict || "unjudged").toLowerCase();
            const c = document.createElement("span");
            const cls = v === "present" ? "mmx-pw-chip--ok" : (v === "partial" ? "mmx-pw-chip--mid" : (v === "absent" || v === "unsure" ? "mmx-pw-chip--bad" : ""));
            c.className = "mmx-pw-chip" + (cls ? " " + cls : "");
            c.textContent = `${cl?.id || "?"}:${v}`;
            c.title = `${cl?.text || ""}${cl?.reason ? " — " + cl.reason : ""}`;
            judgeChips.appendChild(c);
        }
    };

    let lastNegpip = "";
    copyNegBtn.onclick = async (e) => {
        e.stopPropagation();
        if (!lastNegpip) return;
        try {
            await navigator.clipboard.writeText(lastNegpip);
            copyNegBtn.textContent = "Copied NegPiP";
            setTimeout(() => { copyNegBtn.textContent = "Copy NegPiP"; }, 1400);
        } catch (_) {
            copyNegBtn.textContent = "Copy failed";
            setTimeout(() => { copyNegBtn.textContent = "Copy NegPiP"; }, 1400);
        }
    };

    const renderBrief = (briefObj) => {
        if (!briefObj) {
            tlWrap.style.display = "none";
            lastNegpip = "";
            return;
        }
        tlWrap.style.display = "flex";
        const dur = Math.max(0.5, Number(briefObj.duration_seconds) || Number(getW(node, "duration_seconds")?.value) || 5);
        const beats = Array.isArray(briefObj.beats) ? briefObj.beats : [];
        bar.innerHTML = "";
        beatsList.innerHTML = "";
        if (!beats.length) {
            const em = document.createElement("div");
            em.className = "mmx-pw-empty";
            em.textContent = "No timed beats in BRIEF_JSON.";
            beatsList.appendChild(em);
        } else {
            const segW = 100 / Math.max(1, beats.length);
            beats.forEach((b, idx) => {
                const st = Number.isFinite(Number(b?.start)) ? Number(b.start) : (idx * dur) / beats.length;
                const en = Number.isFinite(Number(b?.end)) ? Number(b.end) : Math.min(dur, st + dur / beats.length);
                const leftPct = Math.max(0, Math.min(96, (st / dur) * 100));
                const widthPct = Math.max(4, Math.min(100 - leftPct, ((Math.max(en - st, 0.2)) / dur) * 100 || segW));
                const seg = document.createElement("div");
                seg.className = "mmx-pw-seg";
                seg.style.left = `${leftPct.toFixed(1)}%`;
                seg.style.width = `${widthPct.toFixed(1)}%`;
                seg.title = `${st.toFixed(1)}–${en.toFixed(1)}s: ${b?.action || ""}`;
                bar.appendChild(seg);

                const row = document.createElement("div");
                row.className = "mmx-pw-beat";
                const tEl = document.createElement("span");
                tEl.className = "mmx-pw-bt";
                tEl.textContent = `${st.toFixed(1)}–${en.toFixed(1)}s`;
                const aEl = document.createElement("span");
                aEl.textContent = String(b?.action || "");
                row.append(tEl, aEl);
                beatsList.appendChild(row);
            });
        }
        lastNegpip = String(briefObj?.negatives?.negpip || "").trim();
        copyNegBtn.style.display = lastNegpip ? "inline-block" : "none";
        tlTitle.textContent = `Beats (${beats.length}) · ${dur.toFixed(1)}s`;
    };

    const syncVisibility = () => {
        const prov = String(getW(node, "provider")?.value || "");
        const isCoreClip = prov === CORE_CLIP;
        const struct = String(getW(node, "prompt_structure")?.value || "");
        const isStruct = /json/i.test(struct);

        // L9.468 r2: hide model_id for core CLIP, KEEP downloads visible (official guide fetch)
        if (isCoreClip) {
            setHidden(getW(node, "model_id"), true);
            setHidden(getW(node, "downloads"), false);
        } else if (prov && !/^template/i.test(prov)) {
            setHidden(getW(node, "model_id"), false);
        }
        const taskVal = String(getW(node, "task")?.value || "");
        setHidden(getW(node, "window_job"), taskVal !== "window job");
        if (prov === "ollama") {
            setHidden(getW(node, "unload_after"), false);
        }

        // Toggle clip input socket label/visibility cleanly without mutating slot indices
        const clipIn = (node.inputs || []).find((i) => i && i.name === "clip");
        if (clipIn) {
            clipIn.label = isCoreClip ? "clip (core CLIP)" : (clipIn.link != null ? "clip (linked)" : "clip (core CLIP only)");
            clipIn.color_off = isCoreClip ? "rgb(155, 92, 255)" : "rgb(46, 40, 68)";
            clipIn.color_on = "rgb(192, 132, 252)";
        }

        const pillParts = [];
        if (isCoreClip) pillParts.push("CORE CLIP");
        if (isStruct) pillParts.push("BRIEF JSON");
        if (!pillParts.length) pillParts.push("DIRECT");
        statusPill.textContent = pillParts.join(" · ");
        statusPill.className = "mmx-pw-pill" + (isCoreClip ? " mmx-pw-pill--clip" : "");

        const liveBrief = tryParseBrief(getW(node, "brief")?.value);
        if (liveBrief) renderBrief(liveBrief);
        node.setDirtyCanvas?.(true, true);
    };

    const w = node.addDOMWidget("mmx_pw_brief_hud", "div", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => {
            let h = 34;
            if (auditWrap.style.display !== "none") h += 46;
            if (promptWrap.style.display !== "none") h += promptPre.style.display !== "none" ? 142 : 34;
            if (judgeWrap.style.display !== "none") h += 56;
            if (tlWrap.style.display !== "none") h += 72;
            if (repBox.style.display !== "none") h += 84;
            return Math.min(h, 340);
        },
    });
    if (w) w.serialize = false;

    for (const wName of ["provider", "prompt_structure", "brief", "duration_seconds"]) {
        const wid = getW(node, wName);
        if (wid && !wid.__mmxPwHooked) {
            wid.__mmxPwHooked = true;
            const orig = wid.callback;
            wid.callback = function (...args) {
                const r = orig?.apply(this, args);
                syncVisibility();
                return r;
            };
        }
    }

    node.__mmxPwUI = {
        syncVisibility,
        onExecuted(out) {
            const bRaw = out?.brief_json?.[0] ?? out?.brief?.[0];
            const parsed = tryParseBrief(bRaw) || tryParseBrief(getW(node, "brief")?.value);
            if (parsed) renderBrief(parsed);
            const rep = out?.report?.[0] ?? out?.text?.[0] ?? "";
            const pr = out?.prompt?.[0] ?? "";
            renderAuditAndPrompt(rep, pr);
            renderJudge(out?.judge_json?.[0], out?.adherence_score?.[0]);
            const warns = renderReportLines(repBox, rep);
            if (warns > 0) {
                statusPill.textContent = `${warns} WARNING${warns > 1 ? "S" : ""}`;
                statusPill.className = "mmx-pw-pill mmx-pw-pill--warn";
            }
            node.setDirtyCanvas?.(true, true);
        },
    };
    syncVisibility();
}

function attachTaggedReportUI(node) {
    if (node.__mmxTaggedUI) return;
    ensureStyles();

    const root = document.createElement("div");
    root.className = "mmx-pw-hud";
    root.style.display = "none";
    root.addEventListener("pointerdown", (e) => e.stopPropagation());

    const row = document.createElement("div");
    row.className = "mmx-pw-row";
    const hdr = document.createElement("span");
    hdr.className = "mmx-pw-hdr";
    hdr.textContent = "Reference Audit";
    const pill = document.createElement("span");
    pill.className = "mmx-pw-pill";
    row.append(hdr, pill);

    const repBox = document.createElement("div");
    repBox.className = "mmx-pw-rep";
    root.append(row, repBox);

    const w = node.addDOMWidget("mmx_tagged_audit_hud", "div", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => (root.style.display === "none" ? 0 : 96),
    });
    if (w) w.serialize = false;

    node.__mmxTaggedUI = {
        onExecuted(out) {
            const rep = out?.text?.[0] ?? out?.report?.[0] ?? "";
            const warns = renderReportLines(repBox, rep);
            if (!rep) {
                root.style.display = "none";
                return;
            }
            root.style.display = "flex";
            pill.textContent = warns > 0 ? `${warns} WARNING${warns > 1 ? "S" : ""}` : "OK";
            pill.className = "mmx-pw-pill" + (warns > 0 ? " mmx-pw-pill--warn" : "");
            node.setDirtyCanvas?.(true, true);
        },
    };
}

function attachImgRefUI(node) {
    if (node.__mmxImgRefUI) return;
    ensureStyles();

    const root = document.createElement("div");
    root.className = "mmx-pw-hud";
    root.style.display = "none";
    root.addEventListener("pointerdown", (e) => e.stopPropagation());

    const row = document.createElement("div");
    row.className = "mmx-pw-row";
    const hdr = document.createElement("span");
    hdr.className = "mmx-pw-hdr";
    hdr.textContent = "References · Strength";
    const badgeWrap = document.createElement("div");
    badgeWrap.style.display = "flex";
    badgeWrap.style.gap = "4px";
    const expPill = document.createElement("span");
    expPill.className = "mmx-pw-pill mmx-pw-pill--exp";
    expPill.textContent = "EXP";
    const valPill = document.createElement("span");
    valPill.className = "mmx-pw-pill";
    valPill.textContent = "1.00";
    badgeWrap.append(expPill, valPill);
    row.append(hdr, badgeWrap);

    const kfHint = document.createElement("div");
    kfHint.className = "mmx-pw-hint";
    kfHint.style.display = "none";
    kfHint.textContent = "Global reference_strength < 1.0 also weakens connected first_frame / last_frame keyframes.";

    const repBox = document.createElement("div");
    repBox.className = "mmx-pw-rep";
    repBox.style.display = "none";

    root.append(row, kfHint, repBox);

    const sync = () => {
        const rsW = getW(node, "reference_strength");
        const val = rsW ? Number(rsW.value) : 1.0;
        const weakened = Number.isFinite(val) && val < 0.999;
        const hasKf = (node.inputs || []).some((i) => (i?.name === "first_frame" || i?.name === "last_frame") && i.link != null);
        if (rsW && !rsW.__mmxExpLabeled) {
            rsW.__mmxExpLabeled = true;
            rsW.label = "reference_strength [EXP]";
        }
        valPill.textContent = Number.isFinite(val) ? val.toFixed(2) : "1.00";
        valPill.className = "mmx-pw-pill" + (weakened ? " mmx-pw-pill--clip" : "");
        kfHint.style.display = (weakened && hasKf) ? "block" : "none";
        const hasRep = repBox.style.display !== "none";
        root.style.display = (weakened || hasRep) ? "flex" : "none";
        node.setDirtyCanvas?.(true, true);
    };

    const w = node.addDOMWidget("mmx_imgref_strength_hud", "div", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => {
            if (root.style.display === "none") return 0;
            if (repBox.style.display !== "none") return 118;
            return kfHint.style.display !== "none" ? 68 : 34;
        },
    });
    if (w) w.serialize = false;

    const rsW = getW(node, "reference_strength");
    if (rsW && !rsW.__mmxRefHooked) {
        rsW.__mmxRefHooked = true;
        const orig = rsW.callback;
        rsW.callback = function (...args) {
            const r = orig?.apply(this, args);
            sync();
            return r;
        };
    }

    const origConn = node.onConnectionsChange;
    node.onConnectionsChange = function () {
        const r = origConn?.apply(this, arguments);
        sync();
        return r;
    };

    node.__mmxImgRefUI = {
        sync,
        onExecuted(out) {
            const rep = out?.report?.[0] ?? out?.text?.[0] ?? "";
            renderReportLines(repBox, rep, { highlightRefStrength: true });
            sync();
        },
    };
    sync();
}

function attachSplitUpscaleReportUI(node) {
    if (node.__mmxSplitUpUI) return;
    ensureStyles();

    const root = document.createElement("div");
    root.className = "mmx-pw-hud";
    root.style.display = "none";
    root.addEventListener("pointerdown", (e) => e.stopPropagation());

    const row = document.createElement("div");
    row.className = "mmx-pw-row";
    const hdr = document.createElement("span");
    hdr.className = "mmx-pw-hdr";
    hdr.textContent = "Split Upscale Audit";
    const pill = document.createElement("span");
    pill.className = "mmx-pw-pill";
    row.append(hdr, pill);

    const repBox = document.createElement("div");
    repBox.className = "mmx-pw-rep";
    root.append(row, repBox);

    const w = node.addDOMWidget("mmx_splitup_audit_hud", "div", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => (root.style.display === "none" ? 0 : 96),
    });
    if (w) w.serialize = false;

    node.__mmxSplitUpUI = {
        onExecuted(out) {
            const rep = out?.report?.[0] ?? out?.text?.[0] ?? "";
            const warns = renderReportLines(repBox, rep, { warnVisualAug: true });
            if (!rep) {
                root.style.display = "none";
                return;
            }
            root.style.display = "flex";
            pill.textContent = warns > 0 ? `${warns} WARNING${warns > 1 ? "S" : ""}` : "OK";
            pill.className = "mmx-pw-pill" + (warns > 0 ? " mmx-pw-pill--warn" : "");
            node.setDirtyCanvas?.(true, true);
        },
    };
}

app.registerExtension({
    name: "MMX.L9468PromptWriterUI",
    beforeRegisterNodeDef(nodeType, nodeData) {
        const name = nodeData?.name;
        if (name !== WRITER && name !== TAGGED && name !== IMG_REF && name !== SPLIT_UP) return;

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origCreated?.apply(this, arguments);
            if (name === WRITER) attachWriterUI(this);
            else if (name === TAGGED) attachTaggedReportUI(this);
            else if (name === IMG_REF) attachImgRefUI(this);
            else if (name === SPLIT_UP) attachSplitUpscaleReportUI(this);
            return r;
        };

        const origCfg = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = origCfg?.apply(this, arguments);
            if (name === WRITER) {
                attachWriterUI(this);
                this.__mmxPwUI?.syncVisibility();
            } else if (name === TAGGED) {
                attachTaggedReportUI(this);
            } else if (name === IMG_REF) {
                attachImgRefUI(this);
                this.__mmxImgRefUI?.sync();
            } else if (name === SPLIT_UP) {
                attachSplitUpscaleReportUI(this);
            }
            return r;
        };

        const origExec = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (output) {
            const r = origExec?.apply(this, arguments);
            if (name === WRITER) this.__mmxPwUI?.onExecuted(output);
            else if (name === TAGGED) this.__mmxTaggedUI?.onExecuted(output);
            else if (name === IMG_REF) this.__mmxImgRefUI?.onExecuted(output);
            else if (name === SPLIT_UP) this.__mmxSplitUpUI?.onExecuted(output);
            return r;
        };
    },
});
