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

const WRITER = "MiniMaxH3_H3PromptWriter";
const TAGGED = "MiniMaxH3_TaggedReferenceToVideo";
const CORE_CLIP = "core CLIP (connected text encoder)";
const STYLE_ID = "mmx-prompt-writer-l9468-v1";

function ensureStyles() {
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = `
.mmx-pw-hud{display:flex;flex-direction:column;gap:6px;padding:7px 8px;border-radius:7px;box-sizing:border-box;
  background:#08070f;border:1px solid #2e244c;color:#e8e2f8;
  font:500 10.5px/1.35 system-ui,-apple-system,Segoe UI,sans-serif;width:100%;overflow:hidden}
.mmx-pw-row{display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap}
.mmx-pw-hdr{font:700 9.5px/1 ui-monospace,monospace;letter-spacing:.05em;text-transform:uppercase;color:#c9b4ff}
.mmx-pw-pill{padding:2px 6px;border-radius:4px;font:700 9.5px/1.1 ui-monospace,monospace;
  border:1px solid #443375;background:#140f26;color:#d6c7ff}
.mmx-pw-pill--clip{border-color:#9b5cff;background:rgba(155,92,255,.22);color:#f3e8ff}
.mmx-pw-pill--warn{border-color:#ff2a55;background:rgba(255,42,85,.18);color:#ff9ab0}
.mmx-pw-btn{padding:2px 7px;border-radius:4px;cursor:pointer;border:1px solid #59399c;
  background:rgba(155,92,255,.18);color:#ede3ff;font:600 9.5px/1.2 ui-monospace,monospace}
.mmx-pw-btn:hover{border-color:#c084fc;background:rgba(155,92,255,.32);color:#fff}
.mmx-pw-tl{display:flex;flex-direction:column;gap:4px;padding:5px 6px;border-radius:5px;
  background:#0e0b1b;border:1px solid #241c3d}
.mmx-pw-bar{position:relative;height:14px;border-radius:3px;background:#161129;overflow:hidden;border:1px solid #281f45}
.mmx-pw-seg{position:absolute;top:1px;bottom:1px;border-radius:2px;background:rgba(155,92,255,.55);
  border:1px solid #a855f7;min-width:6px;box-sizing:border-box}
.mmx-pw-beats{display:flex;flex-direction:column;gap:2px;max-height:92px;overflow-y:auto}
.mmx-pw-beat{display:grid;grid-template-columns:56px 1fr;gap:5px;font:500 10px/1.3 ui-monospace,monospace;color:#d8d0f0}
.mmx-pw-bt{color:#b794ff;font-weight:700;white-space:nowrap}
.mmx-pw-rep{display:flex;flex-direction:column;gap:2px;max-height:110px;overflow-y:auto;padding:5px 6px;
  border-radius:5px;background:#0c0918;border:1px solid #231b3a;font:500 9.8px/1.35 ui-monospace,monospace}
.mmx-pw-line{color:#b6add6;word-break:break-word}
.mmx-pw-line--warn{padding:2px 5px;border-radius:3px;background:rgba(245,194,107,.14);
  border-left:2px solid #ff2a55;color:#ffdca0;font-weight:600}
.mmx-pw-line--note{color:#9fd3ff}
.mmx-pw-empty{color:#7c739e;font-style:italic;font-size:10px}
`;
    document.head.appendChild(s);
}

function getW(node, name) {
    return (node.widgets || []).find((w) => w && w.name === name) || null;
}

function setHidden(w, hide) {
    if (!w) return;
    if (hide) {
        if (!w.__mmxPwSaved) w.__mmxPwSaved = { type: w.type, computeSize: w.computeSize };
        w.hidden = true;
        w.type = "converted-widget";
        w.computeSize = () => [0, -4];
    } else if (w.__mmxPwSaved) {
        w.hidden = false;
        w.type = w.__mmxPwSaved.type;
        if (w.__mmxPwSaved.computeSize) w.computeSize = w.__mmxPwSaved.computeSize;
        else delete w.computeSize;
        delete w.__mmxPwSaved;
    } else {
        w.hidden = false;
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

function renderReportLines(box, text) {
    box.innerHTML = "";
    const lines = String(text || "").split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    if (!lines.length) {
        box.style.display = "none";
        return 0;
    }
    box.style.display = "flex";
    let warnCount = 0;
    for (const line of lines) {
        const div = document.createElement("div");
        if (/^WARNING\b/i.test(line)) {
            div.className = "mmx-pw-line mmx-pw-line--warn";
            warnCount++;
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
    hdr.textContent = "H3 Brief & Audit";
    const statusPill = document.createElement("span");
    statusPill.className = "mmx-pw-pill";
    statusPill.textContent = "direct";
    topRow.append(hdr, statusPill);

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

    root.append(topRow, tlWrap, repBox);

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

        // Toggle clip input socket label/visibility cleanly without mutating slot indices
        const clipIn = (node.inputs || []).find((i) => i && i.name === "clip");
        if (clipIn) {
            clipIn.label = isCoreClip ? "clip (core CLIP)" : (clipIn.link != null ? "clip (linked)" : "clip (core CLIP only)");
            clipIn.color_off = isCoreClip ? "#9b5cff" : "#2e2844";
            clipIn.color_on = "#c084fc";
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
        getMinHeight: () => (tlWrap.style.display === "none" && repBox.style.display === "none" ? 36 : 165),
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

app.registerExtension({
    name: "MMX.L9468PromptWriterUI",
    beforeRegisterNodeDef(nodeType, nodeData) {
        const name = nodeData?.name;
        if (name !== WRITER && name !== TAGGED) return;

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origCreated?.apply(this, arguments);
            if (name === WRITER) attachWriterUI(this);
            else if (name === TAGGED) attachTaggedReportUI(this);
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
            }
            return r;
        };

        const origExec = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (output) {
            const r = origExec?.apply(this, arguments);
            if (name === WRITER) this.__mmxPwUI?.onExecuted(output);
            else if (name === TAGGED) this.__mmxTaggedUI?.onExecuted(output);
            return r;
        };
    },
});
