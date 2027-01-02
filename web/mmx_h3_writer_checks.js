/**
 * mmx_h3_writer_checks.js — Live debounced prompt checks (POST /check),
 * diagnostic editor underlines, one-click UTF-16 fixes (last-to-first),
 * Refine fallback handoff, and per-finding Ignore memory.
 *
 * Implements `suite_design/API_writer_core.md` §3.
 * Zero innerHTML, zero raw #hex, zero timers after destroy().
 * License: GPL-3.0 (ComfyUI-MiniMaxSuite)
 */
import { createIcon } from "./mmx_h3_writer_icons.js";
import { applyCheckEdits, summarizeCheckFindings } from "./mmx_h3_writer_p2_core.js";

export function createChecksController(ctx) {
    const {
        state,
        promptTa,
        apiCall,
        onPromptMutated,
        onDiagnosticsChanged,
        openRefineWith,
    } = ctx;

    const root = document.createElement("div");
    root.className = "mmx-hw__checks-bar";

    const topRow = document.createElement("div");
    topRow.className = "mmx-hw__checks-top";

    const leftRow = document.createElement("div");
    leftRow.className = "mmx-hw__row";
    const btnToggle = document.createElement("button");
    btnToggle.type = "button";
    btnToggle.className = "mmx-hw__btn mmx-hw__btn--sm";
    btnToggle.setAttribute("aria-expanded", "false");
    const statusPill = document.createElement("span");
    statusPill.className = "mmx-hw__pill";
    statusPill.textContent = "Live check ready";
    const msSpan = document.createElement("span");
    msSpan.className = "mmx-hw__subcopy";
    leftRow.append(btnToggle, statusPill, msSpan);

    const rightRow = document.createElement("div");
    rightRow.className = "mmx-hw__row";
    const teethLbl = document.createElement("label");
    teethLbl.className = "mmx-hw__row";
    teethLbl.style.fontSize = "11px";
    teethLbl.style.cursor = "pointer";
    teethLbl.title = "When checked, tells live checks the video frames show no teeth (flags sentences showing teeth)";
    const teethChk = document.createElement("input");
    teethChk.type = "checkbox";
    teethChk.checked = false;
    teethLbl.append(teethChk, document.createTextNode("No teeth in frames"));

    const btnRestoreIgnored = document.createElement("button");
    btnRestoreIgnored.type = "button";
    btnRestoreIgnored.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
    btnRestoreIgnored.hidden = true;
    rightRow.append(teethLbl, btnRestoreIgnored);

    topRow.append(leftRow, rightRow);

    const notesWrap = document.createElement("div");
    notesWrap.style.display = "none";
    notesWrap.style.flexDirection = "column";
    notesWrap.style.gap = "4px";

    const listEl = document.createElement("div");
    listEl.className = "mmx-hw__checks-list";
    listEl.hidden = true;

    root.append(topRow, notesWrap, listEl);

    let debounceTimer = null;
    let reqSeq = 0;
    let expanded = false;
    let lastCheckedText = "";
    let lastFindings = [];
    let lastNotes = [];
    let lastMs = null;
    const ignoredIds = new Set();

    const setToggleLabel = () => {
        btnToggle.textContent = "";
        btnToggle.append(createIcon("check_list", 14), document.createTextNode(expanded ? "Hide checks" : "Checks"));
        btnToggle.setAttribute("aria-expanded", String(expanded));
        listEl.hidden = !expanded;
    };
    setToggleLabel();

    btnToggle.onclick = () => {
        expanded = !expanded;
        setToggleLabel();
    };

    teethChk.onchange = () => runCheckNow();

    btnRestoreIgnored.onclick = () => {
        ignoredIds.clear();
        render();
    };

    function render() {
        const { visible, hidden, counts, ranges } = summarizeCheckFindings(lastFindings, ignoredIds);
        onDiagnosticsChanged?.(ranges);

        if (!String(promptTa.value || "").trim()) {
            statusPill.textContent = "Live check ready";
            statusPill.dataset.tone = "";
        } else if (counts.error > 0) {
            statusPill.textContent = `${counts.error} error${counts.error === 1 ? "" : "s"}${counts.warning ? ` · ${counts.warning} warn` : ""}`;
            statusPill.dataset.tone = "danger";
        } else if (counts.warning > 0) {
            statusPill.textContent = `${counts.warning} warning${counts.warning === 1 ? "" : "s"}${counts.hint ? ` · ${counts.hint} hint` : ""}`;
            statusPill.dataset.tone = "warn";
        } else if (counts.hint > 0) {
            statusPill.textContent = `${counts.hint} hint${counts.hint === 1 ? "" : "s"}`;
            statusPill.dataset.tone = "";
        } else {
            statusPill.textContent = "No issues";
            statusPill.dataset.tone = "ok";
        }

        msSpan.textContent = lastMs != null ? `${Number(lastMs).toFixed(1)} ms` : "";

        if (hidden.length > 0) {
            btnRestoreIgnored.hidden = false;
            btnRestoreIgnored.textContent = `Show ${hidden.length} ignored`;
        } else {
            btnRestoreIgnored.hidden = true;
        }

        notesWrap.textContent = "";
        if (lastNotes.length > 0) {
            notesWrap.style.display = "flex";
            for (const noteText of lastNotes) {
                const n = document.createElement("div");
                n.className = "mmx-hw__note";
                n.textContent = String(noteText);
                notesWrap.appendChild(n);
            }
        } else {
            notesWrap.style.display = "none";
        }

        listEl.textContent = "";
        if (!visible.length) {
            const okEl = document.createElement("div");
            okEl.className = "mmx-hw__subcopy";
            okEl.textContent = String(promptTa.value || "").trim()
                ? "All live checks passed."
                : "Write or paste a prompt to run live checks.";
            listEl.appendChild(okEl);
            return;
        }

        for (const f of visible) {
            const card = document.createElement("div");
            card.className = "mmx-hw__finding";
            const sev = f.severity === "error" ? "error" : f.severity === "warning" ? "warning" : "hint";
            card.dataset.sev = sev;

            const hdr = document.createElement("div");
            hdr.className = "mmx-hw__finding-hdr";
            const meta = document.createElement("div");
            meta.className = "mmx-hw__row";
            const sevPill = document.createElement("span");
            sevPill.className = "mmx-hw__pill";
            sevPill.dataset.tone = sev === "error" ? "danger" : sev === "warning" ? "warn" : "";
            sevPill.textContent = sev.toUpperCase();
            const ruleSpan = document.createElement("span");
            ruleSpan.className = "mmx-hw__subcopy";
            ruleSpan.textContent = String(f.rule || "check");
            meta.append(sevPill, ruleSpan);

            const acts = document.createElement("div");
            acts.className = "mmx-hw__row";

            if (f.fix && Array.isArray(f.fix.edits) && f.fix.edits.length > 0) {
                const btnFix = document.createElement("button");
                btnFix.type = "button";
                btnFix.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--accent-soft";
                btnFix.textContent = String(f.fix.label || "Fix");
                btnFix.onclick = () => {
                    if (promptTa.value !== lastCheckedText) {
                        runCheckNow();
                        return;
                    }
                    const applied = applyCheckEdits(promptTa.value, f.fix.edits);
                    if (!applied.ok) {
                        runCheckNow();
                        return;
                    }
                    promptTa.value = applied.text;
                    onPromptMutated?.(applied.text);
                    runCheckNow();
                };
                acts.appendChild(btnFix);
            } else if (f.refine && String(f.refine).trim()) {
                const btnRef = document.createElement("button");
                btnRef.type = "button";
                btnRef.className = "mmx-hw__btn mmx-hw__btn--sm";
                btnRef.append(createIcon("refine", 13), document.createTextNode("Refine"));
                btnRef.title = String(f.refine);
                btnRef.onclick = () => openRefineWith?.(String(f.refine));
                acts.appendChild(btnRef);
            }

            if (f.id) {
                const btnIgn = document.createElement("button");
                btnIgn.type = "button";
                btnIgn.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
                btnIgn.textContent = "Ignore";
                btnIgn.onclick = () => {
                    ignoredIds.add(String(f.id));
                    render();
                };
                acts.appendChild(btnIgn);
            }

            hdr.append(meta, acts);

            const msg = document.createElement("div");
            msg.className = "mmx-hw__finding-msg";
            msg.textContent = String(f.message || "");
            card.append(hdr, msg);

            if (f.quote || (Number.isInteger(f.start) && Number.isInteger(f.end))) {
                const qBtn = document.createElement("button");
                qBtn.type = "button";
                qBtn.className = "mmx-hw__finding-quote";
                const moreCount = Array.isArray(f.more) ? f.more.length : 0;
                qBtn.textContent = (f.quote ? String(f.quote) : `offset ${f.start}`) + (moreCount ? ` (+${moreCount} more)` : "");
                qBtn.title = "Jump to location in prompt editor";
                qBtn.onclick = () => {
                    const s = Math.max(0, Math.min(promptTa.value.length, Number(f.start) || 0));
                    const e = Math.max(s, Math.min(promptTa.value.length, Number(f.end) || s));
                    promptTa.focus();
                    try { promptTa.setSelectionRange(s, e); } catch (_err) { /* ignore */ }
                };
                card.appendChild(qBtn);
            }

            listEl.appendChild(card);
        }
    }

    async function runCheckNow() {
        if (debounceTimer) {
            clearTimeout(debounceTimer);
            debounceTimer = null;
        }
        const text = String(promptTa.value || "");
        if (!text.trim()) {
            lastCheckedText = "";
            lastFindings = [];
            lastNotes = [];
            lastMs = null;
            render();
            return;
        }
        const mySeq = ++reqSeq;
        const body = {
            text,
            mode: String(state.mode || "Replacement"),
            video_role: String(state.video_role || "auto"),
            brief: String(state.brief || ""),
            trigger_line: String(state.trigger_line || ""),
        };
        if (state.seconds !== "" && state.seconds != null && Number.isFinite(Number(state.seconds))) {
            body.seconds = Number(state.seconds);
        }
        if (state.capture_id) {
            body.capture_id = String(state.capture_id);
        } else if (Array.isArray(state.refs)) {
            body.tags = state.refs.map((r) => r?.tag).filter(Boolean);
        }
        if (teethChk.checked) {
            body.teeth_in_frames = false;
        }

        try {
            const res = await apiCall("/check", { method: "POST", body });
            if (mySeq !== reqSeq) return;
            if (!res.ok) {
                // Server might not have Phase 2 routes yet; stay quiet and clear underlines
                lastFindings = [];
                lastNotes = [];
                lastMs = null;
                render();
                return;
            }
            lastCheckedText = text;
            lastFindings = Array.isArray(res.findings) ? res.findings : [];
            lastNotes = Array.isArray(res.notes) ? res.notes : [];
            lastMs = res.ms ?? null;
            if (lastFindings.some((f) => f.severity === "error") && !expanded) {
                expanded = true;
                setToggleLabel();
            }
            render();
        } catch (_err) {
            if (mySeq !== reqSeq) return;
        }
    }

    function scheduleCheck(delayMs = 300) {
        if (debounceTimer) clearTimeout(debounceTimer);
        debounceTimer = setTimeout(() => {
            debounceTimer = null;
            runCheckNow();
        }, delayMs);
    }

    function destroy() {
        if (debounceTimer) {
            clearTimeout(debounceTimer);
            debounceTimer = null;
        }
        reqSeq += 1;
        onDiagnosticsChanged?.([]);
    }

    render();
    return {
        el: root,
        scheduleCheck,
        runCheckNow,
        destroy,
    };
}
