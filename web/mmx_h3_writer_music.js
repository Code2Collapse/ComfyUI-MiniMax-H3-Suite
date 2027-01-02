/**
 * mmx_h3_writer_music.js — MiniMax Music 3 Studio workspace (`API_writer_media.md` §4):
 *   - `GET /music` (guide, lyrics_guide, headings, limits, targets)
 *   - Live debounced 300 ms `POST /music/check` (caption words 250–450, lyrics chars, problems, warnings)
 *   - `POST /music/write` (`target: "caption" | "lyrics"`, refine, `use_brief`, consent, queue)
 *   - Smart Apply supporting `MiniMaxMusic3TextEncode` (dynamic safe), `ComfyCloudMiniMaxMusic3TextToAudioNode`
 *     (paid cloud label), and ComfyUI's UUID subgraph template (matched by `caption` + `lyrics` widgets,
 *     skipping wired inputs, wrapped in native Ctrl+Z undo transaction).
 *
 * Zero innerHTML, zero raw #hex, zero timers after destroy().
 * License: GPL-3.0 (ComfyUI-MiniMaxSuite)
 */
import { createIcon } from "./mmx_h3_writer_icons.js";
import { findNodeByExecId } from "./mmx_h3_writer_core.js";
import { collectMusicTargets } from "./mmx_h3_writer_p2_core.js";

function writeMusicWidget(node, graph, widgetName, value, appObj) {
    const w = (node?.widgets || []).find((x) => x && x.name === widgetName);
    if (!w) return false;
    const canvas = appObj?.canvas;
    try { canvas?.emitBeforeChange?.(); } catch (_e) { /* ignore */ }
    try { graph?.beforeChange?.(); } catch (_e) { /* ignore */ }
    try {
        w.value = value;
        if (w.inputEl && "value" in w.inputEl) w.inputEl.value = value;
        try { w.callback?.(value, canvas, node, [0, 0], null); } catch (_e) { /* ignore */ }
        node?.setDirtyCanvas?.(true, true);
        graph?.setDirtyCanvas?.(true, true);
        return true;
    } finally {
        try { graph?.afterChange?.(); } catch (_e) { /* ignore */ }
        try { canvas?.emitAfterChange?.(); } catch (_e) { /* ignore */ }
    }
}

export function createMusicWorkspace(ctx) {
    const {
        state,
        app,
        api,
        apiCall,
        queuePartial,
        canRunNow,
        onError,
        onStatus,
    } = ctx;

    const root = document.createElement("div");
    root.className = "mmx-hw__ws-pane";
    root.hidden = true;

    const left = document.createElement("div");
    left.className = "mmx-hw__pane mmx-hw__pane--left";
    const right = document.createElement("div");
    right.className = "mmx-hw__pane mmx-hw__pane--right";
    root.append(left, right);

    // ── Left Pane: Target Picker + Brief + Lyrics Editor ──────────────────────────────────
    const hdr = document.createElement("div");
    hdr.className = "mmx-hw__sec-hdr";
    const titles = document.createElement("div");
    const k = document.createElement("div");
    k.className = "mmx-hw__kicker";
    k.textContent = "MiniMax Music 3";
    const h = document.createElement("div");
    h.className = "mmx-hw__heading";
    h.textContent = "Structured Caption & Lyrics";
    titles.append(k, h);
    const btnRefreshTargets = document.createElement("button");
    btnRefreshTargets.type = "button";
    btnRefreshTargets.className = "mmx-hw__btn mmx-hw__btn--sm";
    btnRefreshTargets.textContent = "Refresh nodes";
    hdr.append(titles, btnRefreshTargets);

    const targetRow = document.createElement("div");
    targetRow.className = "mmx-hw__row";
    const targetSel = document.createElement("select");
    targetSel.className = "mmx-hw__select";
    targetSel.style.flex = "1 1 auto";
    targetSel.style.maxWidth = "none";
    const paidPill = document.createElement("span");
    paidPill.className = "mmx-hw__pill";
    paidPill.dataset.tone = "warn";
    paidPill.textContent = "Cloud paid node";
    paidPill.hidden = true;
    targetRow.append(targetSel, paidPill);

    const briefLbl = document.createElement("div");
    briefLbl.className = "mmx-hw__kicker";
    briefLbl.textContent = "Song brief (mood, genre, tempo, vocal character)";
    const briefTa = document.createElement("textarea");
    briefTa.className = "mmx-hw__ta";
    briefTa.rows = 4;
    briefTa.placeholder = "Describe the track (e.g. Reflective indie folk ballad, fingerpicked acoustic guitar, warm intimate female vocal, 84 BPM)…";

    const lyricsHdr = document.createElement("div");
    lyricsHdr.className = "mmx-hw__row";
    lyricsHdr.style.justifyContent = "space-between";
    const lyricsLbl = document.createElement("span");
    lyricsLbl.className = "mmx-hw__kicker";
    lyricsLbl.textContent = "Lyrics ([Intro], [Verse], [Chorus], [Bridge], [Outro])";
    const useBriefLbl = document.createElement("label");
    useBriefLbl.className = "mmx-hw__row";
    useBriefLbl.style.fontSize = "11px";
    useBriefLbl.style.cursor = "pointer";
    const useBriefChk = document.createElement("input");
    useBriefChk.type = "checkbox";
    useBriefChk.checked = true;
    useBriefLbl.append(useBriefChk, document.createTextNode("Use brief"));
    lyricsHdr.append(lyricsLbl, useBriefLbl);

    const lyricsTa = document.createElement("textarea");
    lyricsTa.className = "mmx-hw__ta";
    lyricsTa.rows = 8;
    lyricsTa.style.flex = "1 1 150px";
    lyricsTa.placeholder = "[Verse]\nWrite or generate structured lyrics here…";

    const lyricsActRow = document.createElement("div");
    lyricsActRow.className = "mmx-hw__row";
    const lyricsInstrInp = document.createElement("input");
    lyricsInstrInp.type = "text";
    lyricsInstrInp.className = "mmx-hw__input";
    lyricsInstrInp.style.flex = "1 1 auto";
    lyricsInstrInp.placeholder = "Lyrics instruction (new or revise)…";
    const btnWriteLyrics = document.createElement("button");
    btnWriteLyrics.type = "button";
    btnWriteLyrics.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--accent-soft";
    btnWriteLyrics.append(createIcon("music", 14), document.createTextNode("Write lyrics"));
    lyricsActRow.append(lyricsInstrInp, btnWriteLyrics);

    left.append(hdr, targetRow, briefLbl, briefTa, lyricsHdr, lyricsTa, lyricsActRow);

    // ── Right Pane: Structured Caption + Live /music/check + Refine + Smart Apply ─────────
    const capHdr = document.createElement("div");
    capHdr.className = "mmx-hw__row";
    capHdr.style.justifyContent = "space-between";
    const capLbl = document.createElement("span");
    capLbl.className = "mmx-hw__kicker";
    capLbl.textContent = "Structured Caption (### Global Metadata · ### Vocal Details · ### Arrangement)";
    const capStats = document.createElement("span");
    capStats.className = "mmx-hw__subcopy";
    capStats.textContent = "0 words (target 250–450)";
    capHdr.append(capLbl, capStats);

    const captionTa = document.createElement("textarea");
    captionTa.className = "mmx-hw__ta";
    captionTa.style.flex = "1 1 240px";
    captionTa.style.fontFamily = "var(--cu-font-mono)";
    captionTa.placeholder = "### Global Metadata\n...\n\n### Vocal Details\n...\n\n### Arrangement\n...";

    const checkBox = document.createElement("div");
    checkBox.className = "mmx-hw__checks-bar";
    const checkTop = document.createElement("div");
    checkTop.className = "mmx-hw__row";
    const checkPill = document.createElement("span");
    checkPill.className = "mmx-hw__pill";
    checkPill.textContent = "Ready";
    checkTop.appendChild(checkPill);
    const checkList = document.createElement("div");
    checkList.style.display = "flex";
    checkList.style.flexDirection = "column";
    checkList.style.gap = "4px";
    checkBox.append(checkTop, checkList);

    const capRefRow = document.createElement("div");
    capRefRow.className = "mmx-hw__row";
    const capInstrInp = document.createElement("input");
    capInstrInp.type = "text";
    capInstrInp.className = "mmx-hw__input";
    capInstrInp.style.flex = "1 1 auto";
    capInstrInp.placeholder = "Caption refine instruction (blank = write new caption)…";
    const btnWriteCap = document.createElement("button");
    btnWriteCap.type = "button";
    btnWriteCap.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--primary";
    btnWriteCap.append(createIcon("generate", 14), document.createTextNode("Write caption"));
    const btnCancel = document.createElement("button");
    btnCancel.type = "button";
    btnCancel.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--danger";
    btnCancel.textContent = "Cancel";
    btnCancel.hidden = true;
    capRefRow.append(capInstrInp, btnWriteCap, btnCancel);

    const applyRow = document.createElement("div");
    applyRow.className = "mmx-hw__row";
    applyRow.style.justifyContent = "space-between";
    const copyActs = document.createElement("div");
    copyActs.className = "mmx-hw__row";
    const btnCopyCap = document.createElement("button");
    btnCopyCap.type = "button";
    btnCopyCap.className = "mmx-hw__btn mmx-hw__btn--sm";
    btnCopyCap.textContent = "Copy caption";
    const btnCopyLyr = document.createElement("button");
    btnCopyLyr.type = "button";
    btnCopyLyr.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
    btnCopyLyr.textContent = "Copy lyrics";
    copyActs.append(btnCopyCap, btnCopyLyr);

    const btnApplyMusic = document.createElement("button");
    btnApplyMusic.type = "button";
    btnApplyMusic.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--accent-soft";
    btnApplyMusic.append(createIcon("check", 14), document.createTextNode("Apply to Music node"));
    applyRow.append(copyActs, btnApplyMusic);

    right.append(capHdr, captionTa, checkBox, capRefRow, applyRow);

    let musicMeta = null;
    let musicTargets = [];
    let checkTimer = null;
    let pollTimer = null;
    let activeJobId = null;
    let activeWriteTarget = "caption";
    let lastDynCaption = "";
    let lastDynLyrics = "";

    const clearPoll = () => { if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; } };
    const clearCheckTimer = () => { if (checkTimer) { clearTimeout(checkTimer); checkTimer = null; } };

    function refreshTargets() {
        const rootG = app.rootGraph || app.graph;
        musicTargets = collectMusicTargets(rootG, musicMeta?.targets || []);
        targetSel.textContent = "";
        if (!musicTargets.length) {
            const o = document.createElement("option");
            o.value = "";
            o.textContent = "No MiniMax Music 3 node in graph";
            targetSel.appendChild(o);
            paidPill.hidden = true;
            btnApplyMusic.disabled = true;
            return;
        }
        for (const t of musicTargets) {
            const o = document.createElement("option");
            o.value = t.id;
            o.textContent = t.label;
            targetSel.appendChild(o);
        }
        btnApplyMusic.disabled = false;
        syncSelectedTargetBadge();
    }

    function selectedTarget() {
        return musicTargets.find((t) => t.id === targetSel.value) || musicTargets[0] || null;
    }

    function syncSelectedTargetBadge() {
        const t = selectedTarget();
        paidPill.hidden = !t?.paid;
    }
    targetSel.onchange = syncSelectedTargetBadge;
    btnRefreshTargets.onclick = refreshTargets;

    async function loadMeta() {
        try {
            const res = await apiCall("/music");
            if (res.ok) musicMeta = res;
        } catch (_e) { /* older server */ }
        refreshTargets();
    }

    async function runMusicCheck() {
        clearCheckTimer();
        const cap = captionTa.value;
        const lyr = lyricsTa.value;
        if (!cap.trim() && !lyr.trim()) {
            checkPill.textContent = "Ready";
            checkPill.dataset.tone = "";
            checkList.textContent = "";
            capStats.textContent = "0 words (target 250–450)";
            return;
        }
        try {
            const res = await apiCall("/music/check", {
                method: "POST",
                body: { caption: cap, lyrics: lyr, brief: briefTa.value },
            });
            if (!res.ok) return;
            lastDynCaption = res.caption_for_dynamic_box ?? cap;
            lastDynLyrics = res.lyrics_for_dynamic_box ?? lyr;
            const probs = Array.isArray(res.problems) ? res.problems : [];
            const warns = Array.isArray(res.warnings) ? res.warnings : [];
            capStats.textContent = `${res.caption_words ?? 0} words (250–450) · ${res.lyrics_characters ?? 0} lyrics chars`;
            if (probs.length) {
                checkPill.textContent = `${probs.length} problem${probs.length === 1 ? "" : "s"}`;
                checkPill.dataset.tone = "danger";
            } else if (warns.length) {
                checkPill.textContent = `Pass · ${warns.length} warning${warns.length === 1 ? "" : "s"}`;
                checkPill.dataset.tone = "warn";
            } else {
                checkPill.textContent = "Music check PASS";
                checkPill.dataset.tone = "ok";
            }
            checkList.textContent = "";
            for (const p of probs) {
                const d = document.createElement("div");
                d.className = "mmx-hw__finding-msg";
                d.style.color = "var(--cu-danger)";
                d.textContent = `[${p.where || "caption"}] ${p.message || p.code}`;
                checkList.appendChild(d);
            }
            for (const w of warns) {
                const d = document.createElement("div");
                d.className = "mmx-hw__note";
                d.textContent = `[${w.where || "caption"}] ${w.message || w.code}`;
                checkList.appendChild(d);
            }
        } catch (_e) { /* ignore */ }
    }

    function scheduleMusicCheck() {
        clearCheckTimer();
        checkTimer = setTimeout(() => { checkTimer = null; runMusicCheck(); }, 300);
    }
    captionTa.oninput = scheduleMusicCheck;
    lyricsTa.oninput = scheduleMusicCheck;

    function pollMusicJob(jobId) {
        clearPoll();
        const step = async () => {
            if (!root.isConnected || activeJobId !== jobId) return;
            const res = await apiCall(`/job/${encodeURIComponent(jobId)}`);
            if (!res.ok) {
                activeJobId = null;
                btnCancel.hidden = true;
                onError?.(res.error);
                return;
            }
            if (res.text && res.state === "running") {
                if (activeWriteTarget === "lyrics") lyricsTa.value = res.text;
                else captionTa.value = res.text;
            }
            if (res.state === "done") {
                const r = res.result || {};
                const finalTxt = r.prompt || res.prompt || "";
                if (activeWriteTarget === "lyrics") {
                    lyricsTa.value = finalTxt;
                    lastDynLyrics = r.prompt_for_dynamic_box || finalTxt;
                } else {
                    captionTa.value = finalTxt;
                    lastDynCaption = r.prompt_for_dynamic_box || finalTxt;
                }
                activeJobId = null;
                btnCancel.hidden = true;
                runMusicCheck();
                onStatus?.(`Music ${activeWriteTarget} ready`, "ok");
                return;
            }
            if (res.state === "failed" || res.state === "cancelled") {
                activeJobId = null;
                btnCancel.hidden = true;
                if (res.error) onError?.(res.error);
                return;
            }
            pollTimer = setTimeout(step, 500);
        };
        pollTimer = setTimeout(step, 400);
    }

    async function startMusicWrite(target, consentHost = "") {
        onError?.(null);
        if (state.provider === "template") {
            onError?.({ message: "Pick an LLM model for Music 3 writing (Template is not supported)." });
            return;
        }
        const isLyrics = target === "lyrics";
        const instruction = isLyrics ? lyricsInstrInp.value.trim() : capInstrInp.value.trim();
        const current = isLyrics ? lyricsTa.value : (instruction ? captionTa.value : "");
        const p = await app.graphToPrompt();
        const req = {
            provider: state.provider,
            model: state.model,
            base_url: state.base_url,
            api_key_env: state.api_key_env,
            options: { ...(state.options || {}) },
        };
        if (consentHost) req.consent_host = String(consentHost);

        const body = {
            target,
            brief: briefTa.value,
            lyrics: lyricsTa.value,
            current,
            instruction,
            use_brief: useBriefChk.checked,
            request: req,
            graph: p.output,
            client_id: api.clientId || "",
            allow_now: canRunNow(state.provider),
        };
        const res = await apiCall("/music/write", { method: "POST", body });
        if (!res.ok) {
            onError?.(res.error, (host) => startMusicWrite(target, host || ""));
            return;
        }
        activeJobId = res.job_id;
        activeWriteTarget = target;
        btnCancel.hidden = false;

        if (res.lane !== "now" && res.queue) {
            try {
                const qRes = await queuePartial(p, res.queue);
                await apiCall(`/job/${encodeURIComponent(res.job_id)}/queued`, {
                    method: "POST",
                    body: { prompt_id: qRes.prompt_id },
                });
            } catch (err) {
                await apiCall(`/job/${encodeURIComponent(res.job_id)}/cancel`, { method: "POST", body: {} });
                activeJobId = null;
                btnCancel.hidden = true;
                onError?.({ message: String(err?.message || err) });
                return;
            }
        }
        pollMusicJob(res.job_id);
    }

    btnWriteCap.onclick = () => startMusicWrite("caption");
    btnWriteLyrics.onclick = () => startMusicWrite("lyrics");
    btnCancel.onclick = async () => {
        if (!activeJobId) return;
        await apiCall(`/job/${encodeURIComponent(activeJobId)}/cancel`, { method: "POST", body: {} });
        pollMusicJob(activeJobId);
    };

    btnCopyCap.onclick = async () => {
        try { await navigator.clipboard.writeText(captionTa.value); onStatus?.("Caption copied", "ok"); } catch (_e) { /* ignore */ }
    };
    btnCopyLyr.onclick = async () => {
        try { await navigator.clipboard.writeText(lyricsTa.value); onStatus?.("Lyrics copied", "ok"); } catch (_e) { /* ignore */ }
    };

    btnApplyMusic.onclick = () => {
        const t = selectedTarget();
        if (!t) { onError?.({ message: "No MiniMax Music 3 node found in graph." }); return; }
        const hit = findNodeByExecId(app.rootGraph || app.graph, t.id);
        if (!hit) { onError?.({ message: `Node ${t.id} no longer exists in graph.` }); return; }
        const capVal = t.dynamic ? (lastDynCaption || captionTa.value) : captionTa.value;
        const lyrVal = t.dynamic ? (lastDynLyrics || lyricsTa.value) : lyricsTa.value;
        const wrote = [];
        const skipped = [];
        if (capVal.trim()) {
            if (t.captionWritable && writeMusicWidget(hit.node, hit.graph, t.captionField, capVal, app)) wrote.push(t.captionField);
            else skipped.push(`${t.captionField} (wired)`);
        }
        if (lyrVal.trim()) {
            if (t.lyricsWritable && writeMusicWidget(hit.node, hit.graph, t.lyricsField, lyrVal, app)) wrote.push(t.lyricsField);
            else skipped.push(`${t.lyricsField} (wired)`);
        }
        if (!wrote.length) {
            onError?.({ message: skipped.length ? `Skipped wired inputs: ${skipped.join(", ")}` : "Nothing to apply." });
            return;
        }
        onStatus?.(`Applied ${wrote.join(" + ")} to ${t.title}${skipped.length ? ` (skipped ${skipped.join(", ")})` : ""}`, "ok");
    };

    return {
        el: root,
        open() { loadMeta(); },
        destroy() {
            clearCheckTimer();
            clearPoll();
        },
    };
}
