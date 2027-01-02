/**
 * mmx_h3_writer_sequence.js — Multi-clip Sequence workspace (`API_writer_media.md` §3):
 *   - Saved sequences list (`GET /sequences`, `POST /sequence/save`, `POST /sequence/{id}/remove`)
 *   - Autosave gate held while `POST /sequence/{id}/write` is in flight (`CLAUDE n166` #3 -> prevents 409)
 *   - Plan / Missing ("Go on") / All / One / Refine / Repair actions with consent & queue support
 *   - Live clip progress polling (`GET /job/{id}` + reload `GET /sequence/{id}` when `done` grows)
 *   - Per-clip wiring order (`media[].tag <- from`), `attention`, `problem`, `history`, `text_for_dynamic_box`
 *
 * Zero innerHTML, zero raw #hex, zero timers after destroy().
 * License: GPL-3.0 (ComfyUI-MiniMaxSuite)
 */
import { createIcon } from "./mmx_h3_writer_icons.js";
import { WRITER_RATIOS } from "./mmx_h3_writer_core.js";
import { createSequenceSaveGate } from "./mmx_h3_writer_p2_core.js";

export function createSequenceWorkspace(ctx) {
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

    // ── Left Pane: Saved list + Sequence Settings & Brief ─────────────────────────────────
    const listHdr = document.createElement("div");
    listHdr.className = "mmx-hw__sec-hdr";
    const listTitle = document.createElement("div");
    const listK = document.createElement("div");
    listK.className = "mmx-hw__kicker";
    listK.textContent = "Sequence Studio";
    const listH = document.createElement("div");
    listH.className = "mmx-hw__heading";
    listH.textContent = "Multi-clip H3 sequences";
    listTitle.append(listK, listH);

    const listActs = document.createElement("div");
    listActs.className = "mmx-hw__row";
    const btnRefresh = document.createElement("button");
    btnRefresh.type = "button";
    btnRefresh.className = "mmx-hw__btn mmx-hw__btn--sm";
    btnRefresh.textContent = "Refresh";
    const btnNew = document.createElement("button");
    btnNew.type = "button";
    btnNew.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--accent-soft";
    btnNew.append(createIcon("plus", 14), document.createTextNode("New"));
    listActs.append(btnRefresh, btnNew);
    listHdr.append(listTitle, listActs);

    const seqPicker = document.createElement("select");
    seqPicker.className = "mmx-hw__select";
    seqPicker.style.maxWidth = "none";

    const newRow = document.createElement("div");
    newRow.className = "mmx-hw__ver-card";
    newRow.hidden = true;
    const newNameInp = document.createElement("input");
    newNameInp.type = "text";
    newNameInp.className = "mmx-hw__input";
    newNameInp.placeholder = "Sequence name (e.g. Tram stop)";
    newNameInp.maxLength = 120;
    const newDurRow = document.createElement("div");
    newDurRow.className = "mmx-hw__row";
    const newTotalInp = document.createElement("input");
    newTotalInp.type = "number";
    newTotalInp.className = "mmx-hw__input";
    newTotalInp.style.width = "88px";
    newTotalInp.value = "15";
    newTotalInp.min = "1";
    newTotalInp.max = "300";
    newTotalInp.title = "Total seconds";
    const newClipInp = document.createElement("input");
    newClipInp.type = "number";
    newClipInp.className = "mmx-hw__input";
    newClipInp.style.width = "88px";
    newClipInp.value = "5";
    newClipInp.min = "1";
    newClipInp.max = "20";
    newClipInp.title = "Seconds per clip";
    const btnCreateGo = document.createElement("button");
    btnCreateGo.type = "button";
    btnCreateGo.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--primary";
    btnCreateGo.textContent = "Create";
    newDurRow.append(document.createTextNode("Total s:"), newTotalInp, document.createTextNode("Clip s:"), newClipInp, btnCreateGo);
    newRow.append(newNameInp, newDurRow);

    const metaForm = document.createElement("div");
    metaForm.style.display = "flex";
    metaForm.style.flexDirection = "column";
    metaForm.style.gap = "8px";

    const nameRow = document.createElement("div");
    nameRow.className = "mmx-hw__row";
    const seqNameInp = document.createElement("input");
    seqNameInp.type = "text";
    seqNameInp.className = "mmx-hw__input";
    seqNameInp.style.flex = "1 1 auto";
    seqNameInp.placeholder = "Sequence title";
    const fmtSel = document.createElement("select");
    fmtSel.className = "mmx-hw__select";
    fmtSel.style.width = "110px";
    for (const f of ["official", "compact"]) {
        const o = document.createElement("option");
        o.value = f;
        o.textContent = f;
        fmtSel.appendChild(o);
    }
    const ratioSel = document.createElement("select");
    ratioSel.className = "mmx-hw__select";
    ratioSel.style.width = "86px";
    for (const r of WRITER_RATIOS) {
        const o = document.createElement("option");
        o.value = r;
        o.textContent = r || "auto";
        ratioSel.appendChild(o);
    }
    nameRow.append(seqNameInp, fmtSel, ratioSel);

    const refRow = document.createElement("div");
    refRow.className = "mmx-hw__row";
    const firstInp = document.createElement("input");
    firstInp.type = "text";
    firstInp.className = "mmx-hw__input";
    firstInp.style.flex = "1 1 0";
    firstInp.placeholder = "First frame tag (e.g. <Picture 1>)";
    const lastInp = document.createElement("input");
    lastInp.type = "text";
    lastInp.className = "mmx-hw__input";
    lastInp.style.flex = "1 1 0";
    lastInp.placeholder = "Last frame tag (optional)";
    const trigInp = document.createElement("input");
    trigInp.type = "text";
    trigInp.className = "mmx-hw__input";
    trigInp.style.flex = "1 1 0";
    trigInp.placeholder = "Trigger line";
    refRow.append(firstInp, lastInp, trigInp);

    const briefTa = document.createElement("textarea");
    briefTa.className = "mmx-hw__ta";
    briefTa.rows = 6;
    briefTa.placeholder = "Sequence creative brief — describe the full multi-clip story and timing…";

    const instrDetails = document.createElement("details");
    instrDetails.className = "mmx-hw__details";
    const instrSum = document.createElement("summary");
    instrSum.textContent = "Sequence instructions (blank = default)";
    const instrTa = document.createElement("textarea");
    instrTa.className = "mmx-hw__ta";
    instrTa.rows = 3;
    instrTa.placeholder = "Custom per-clip instructions (leave blank for built-in format default)";
    instrDetails.append(instrSum, instrTa);

    const seqFootRow = document.createElement("div");
    seqFootRow.className = "mmx-hw__row";
    seqFootRow.style.justifyContent = "space-between";
    const saveStateEl = document.createElement("span");
    saveStateEl.className = "mmx-hw__subcopy";
    const btnRemoveSeq = document.createElement("button");
    btnRemoveSeq.type = "button";
    btnRemoveSeq.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
    btnRemoveSeq.textContent = "Remove sequence";
    seqFootRow.append(saveStateEl, btnRemoveSeq);

    metaForm.append(nameRow, refRow, briefTa, instrDetails, seqFootRow);
    left.append(listHdr, seqPicker, newRow, metaForm);

    // ── Right Pane: Action Bar + Clips Timeline ───────────────────────────────────────────
    const actBar = document.createElement("div");
    actBar.className = "mmx-hw__row";
    actBar.style.justifyContent = "space-between";
    actBar.style.flexWrap = "wrap";

    const actLeft = document.createElement("div");
    actLeft.className = "mmx-hw__row";
    const seqSummaryPill = document.createElement("span");
    seqSummaryPill.className = "mmx-hw__pill";
    seqSummaryPill.textContent = "No sequence";
    const replanLbl = document.createElement("label");
    replanLbl.className = "mmx-hw__row";
    replanLbl.style.fontSize = "11px";
    replanLbl.style.cursor = "pointer";
    const replanChk = document.createElement("input");
    replanChk.type = "checkbox";
    replanLbl.append(replanChk, document.createTextNode("Replan"));
    actLeft.append(seqSummaryPill, replanLbl);

    const actRight = document.createElement("div");
    actRight.className = "mmx-hw__row";
    actRight.style.flexWrap = "wrap";
    const btnAddClip = document.createElement("button");
    btnAddClip.type = "button";
    btnAddClip.className = "mmx-hw__btn mmx-hw__btn--sm";
    btnAddClip.textContent = "+ Clip";
    const btnPlan = document.createElement("button");
    btnPlan.type = "button";
    btnPlan.className = "mmx-hw__btn mmx-hw__btn--sm";
    btnPlan.textContent = "Plan";
    const btnGoOn = document.createElement("button");
    btnGoOn.type = "button";
    btnGoOn.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--accent-soft";
    btnGoOn.textContent = "Go on";
    btnGoOn.hidden = true;
    const btnWriteAll = document.createElement("button");
    btnWriteAll.type = "button";
    btnWriteAll.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--primary";
    btnWriteAll.textContent = "Write all";
    const btnCancelJob = document.createElement("button");
    btnCancelJob.type = "button";
    btnCancelJob.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--danger";
    btnCancelJob.textContent = "Cancel";
    btnCancelJob.hidden = true;
    actRight.append(btnAddClip, btnPlan, btnGoOn, btnWriteAll, btnCancelJob);
    actBar.append(actLeft, actRight);

    const liveBanner = document.createElement("div");
    liveBanner.className = "mmx-hw__note";
    liveBanner.style.display = "none";

    const clipsWrap = document.createElement("div");
    clipsWrap.className = "mmx-hw__seq-clips";
    clipsWrap.style.flex = "1 1 auto";
    clipsWrap.style.overflowY = "auto";

    right.append(actBar, liveBanner, clipsWrap);

    const saveGate = createSequenceSaveGate();
    let seqList = [];
    let current = null; // { id, revision, total_seconds, unfinished, job_id, sequence }
    let saveTimer = null;
    let pollTimer = null;
    let activeJobId = null;
    let lastDoneCount = 0;
    let confirmRemove = false;

    const clearPoll = () => {
        if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
    };
    const clearSaveTimer = () => {
        if (saveTimer) { clearTimeout(saveTimer); saveTimer = null; }
    };

    function syncFormFromCurrent() {
        confirmRemove = false;
        btnRemoveSeq.textContent = "Remove sequence";
        const seq = current?.sequence;
        metaForm.style.display = seq ? "flex" : "none";
        if (!seq) {
            seqSummaryPill.textContent = "No sequence selected";
            btnGoOn.hidden = true;
            clipsWrap.textContent = "";
            return;
        }
        seqNameInp.value = seq.name || "";
        fmtSel.value = seq.format || "official";
        ratioSel.value = seq.ratio || "";
        firstInp.value = seq.first || "";
        lastInp.value = seq.last || "";
        trigInp.value = seq.trigger_line || "";
        briefTa.value = seq.brief || "";
        instrTa.value = seq.instructions || "";

        const unfinished = Array.isArray(current.unfinished) ? current.unfinished : [];
        seqSummaryPill.textContent = `${seq.clips?.length || 0} clips · ${current.total_seconds ?? 0}s · rev ${current.revision ?? 0}`;
        btnGoOn.hidden = unfinished.length === 0;
        btnGoOn.textContent = `Go on (${unfinished.length})`;
        renderClips();
    }

    function renderClips() {
        clipsWrap.textContent = "";
        const clips = current?.sequence?.clips || [];
        if (!clips.length) {
            const empty = document.createElement("div");
            empty.className = "mmx-hw__subcopy";
            empty.textContent = "No clips yet. Click + Clip to add one.";
            clipsWrap.appendChild(empty);
            return;
        }
        clips.forEach((c, idx) => {
            const card = document.createElement("div");
            card.className = "mmx-hw__seq-clip";

            const top = document.createElement("div");
            top.className = "mmx-hw__row";
            top.style.justifyContent = "space-between";
            top.style.flexWrap = "wrap";

            const meta = document.createElement("div");
            meta.className = "mmx-hw__row";
            const idxPill = document.createElement("span");
            idxPill.className = "mmx-hw__pill";
            idxPill.textContent = `Clip ${c.index ?? (idx + 1)} · ${c.start ?? 0}–${c.end ?? c.seconds}s`;
            const modePill = document.createElement("span");
            modePill.className = "mmx-hw__pill";
            modePill.textContent = String(c.mode || "T2VA");
            const secInp = document.createElement("input");
            secInp.type = "number";
            secInp.className = "mmx-hw__input";
            secInp.style.width = "58px";
            secInp.min = "1";
            secInp.max = "20";
            secInp.value = String(c.seconds ?? 5);
            secInp.title = "Clip duration (seconds)";
            secInp.onchange = () => {
                c.seconds = Math.max(1, Math.min(20, Number(secInp.value) || 5));
                scheduleSave();
            };
            meta.append(idxPill, modePill, secInp);

            const acts = document.createElement("div");
            acts.className = "mmx-hw__row";
            const btnOne = document.createElement("button");
            btnOne.type = "button";
            btnOne.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--accent-soft";
            btnOne.textContent = "Write";
            btnOne.onclick = () => startWrite("one", c.id);

            const btnRep = document.createElement("button");
            btnRep.type = "button";
            btnRep.className = "mmx-hw__btn mmx-hw__btn--sm";
            btnRep.textContent = "Repair";
            btnRep.onclick = () => startWrite("repair", c.id);

            const btnCopy = document.createElement("button");
            btnCopy.type = "button";
            btnCopy.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
            btnCopy.textContent = "Copy";
            btnCopy.onclick = async () => {
                try {
                    await navigator.clipboard.writeText(c.text_for_dynamic_box || c.text || c.prompt || "");
                    onStatus?.(`Copied clip ${c.index ?? (idx + 1)}`, "ok");
                } catch (_e) { /* ignore */ }
            };

            const btnDel = document.createElement("button");
            btnDel.type = "button";
            btnDel.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
            btnDel.textContent = "×";
            btnDel.disabled = clips.length <= 1;
            btnDel.onclick = () => {
                clips.splice(idx, 1);
                renderClips();
                scheduleSave();
            };
            acts.append(btnOne, btnRep, btnCopy, btnDel);
            top.append(meta, acts);
            card.appendChild(top);

            // Wiring order pills (media[].tag <- from)
            if (Array.isArray(c.media) && c.media.length) {
                const mRow = document.createElement("div");
                mRow.className = "mmx-hw__row";
                mRow.style.flexWrap = "wrap";
                for (const m of c.media) {
                    const mp = document.createElement("span");
                    mp.className = "mmx-hw__pill";
                    mp.textContent = `${m.tag} ← ${m.from}${m.role ? ` (${m.role})` : ""}`;
                    mRow.appendChild(mp);
                }
                card.appendChild(mRow);
            }

            if (c.attention) {
                const att = document.createElement("div");
                att.className = "mmx-hw__note";
                att.textContent = `Attention: ${c.attention}`;
                card.appendChild(att);
            }
            if (c.problem) {
                const pr = document.createElement("div");
                pr.className = "mmx-hw__finding-msg";
                pr.style.color = "var(--cu-danger)";
                pr.textContent = `Check: ${c.problem}`;
                card.appendChild(pr);
            }

            const dirInp = document.createElement("input");
            dirInp.type = "text";
            dirInp.className = "mmx-hw__input";
            dirInp.placeholder = "Clip direction (optional)";
            dirInp.value = c.direction || "";
            dirInp.oninput = () => { c.direction = dirInp.value; scheduleSave(); };

            const pTa = document.createElement("textarea");
            pTa.className = "mmx-hw__ta";
            pTa.rows = 4;
            pTa.placeholder = "Clip prompt…";
            pTa.value = c.prompt || c.text || "";
            pTa.oninput = () => { c.prompt = pTa.value; scheduleSave(); };

            // Inline refine row + history restore
            const refBar = document.createElement("div");
            refBar.className = "mmx-hw__row";
            const rInp = document.createElement("input");
            rInp.type = "text";
            rInp.className = "mmx-hw__input";
            rInp.style.flex = "1 1 auto";
            rInp.placeholder = "Refine instruction for this clip…";
            const btnRef = document.createElement("button");
            btnRef.type = "button";
            btnRef.className = "mmx-hw__btn mmx-hw__btn--sm";
            btnRef.textContent = "Refine clip";
            btnRef.onclick = () => {
                if (!rInp.value.trim()) return;
                startWrite("refine", c.id, rInp.value.trim());
            };
            refBar.append(rInp, btnRef);

            if (Array.isArray(c.history) && c.history.length) {
                const histSel = document.createElement("select");
                histSel.className = "mmx-hw__select";
                histSel.style.maxWidth = "130px";
                const defO = document.createElement("option");
                defO.value = "";
                defO.textContent = `History (${c.history.length})`;
                histSel.appendChild(defO);
                c.history.forEach((hTxt, hi) => {
                    const o = document.createElement("option");
                    o.value = String(hi);
                    o.textContent = `Prev #${hi + 1}`;
                    histSel.appendChild(o);
                });
                histSel.onchange = () => {
                    if (histSel.value === "") return;
                    const chosen = c.history[Number(histSel.value)];
                    if (typeof chosen === "string") {
                        c.prompt = chosen;
                        pTa.value = chosen;
                        scheduleSave();
                    }
                    histSel.value = "";
                };
                refBar.appendChild(histSel);
            }

            card.append(dirInp, pTa, refBar);
            clipsWrap.appendChild(card);
        });
    }

    async function saveNow() {
        clearSaveTimer();
        if (!current?.id || !current.sequence) return;
        if (!saveGate.canAutosaveNow()) {
            saveStateEl.textContent = "Save held while writing…";
            return;
        }
        const seq = current.sequence;
        const body = {
            id: current.id,
            revision: current.revision,
            ...(state.capture_id ? { capture_id: state.capture_id } : {}),
            sequence: {
                name: seq.name,
                brief: seq.brief,
                instructions: seq.instructions || "",
                format: seq.format || "official",
                ratio: seq.ratio || "",
                trigger_line: seq.trigger_line || "",
                files: state.pickedFiles || seq.files || [],
                references: seq.references ?? null,
                first: seq.first || null,
                last: seq.last || null,
                clips: (seq.clips || []).map((c) => ({
                    id: c.id,
                    seconds: Number(c.seconds) || 5,
                    direction: c.direction || "",
                    prompt: c.prompt || "",
                    references: c.references ?? null,
                    plan: c.plan ?? null,
                })),
            },
        };
        saveStateEl.textContent = "Saving…";
        const res = await apiCall("/sequence/save", { method: "POST", body });
        if (!res.ok) {
            if (res.error?.code === "sequence_changed") {
                saveStateEl.textContent = "Reloading latest revision…";
                await loadSequence(current.id);
                return;
            }
            saveStateEl.textContent = res.error?.message || "Save failed";
            onError?.(res.error);
            return;
        }
        current = res;
        saveStateEl.textContent = `Saved (rev ${current.revision})`;
        syncFormFromCurrent();
    }

    function scheduleSave() {
        if (!current?.sequence) return;
        const seq = current.sequence;
        seq.name = seqNameInp.value;
        seq.format = fmtSel.value;
        seq.ratio = ratioSel.value;
        seq.first = firstInp.value.trim() || null;
        seq.last = lastInp.value.trim() || null;
        seq.trigger_line = trigInp.value;
        seq.brief = briefTa.value;
        seq.instructions = instrTa.value;
        saveStateEl.textContent = "Unsaved…";
        clearSaveTimer();
        saveTimer = setTimeout(() => { saveTimer = null; saveNow(); }, 900);
    }

    for (const el of [seqNameInp, firstInp, lastInp, trigInp, briefTa, instrTa]) el.oninput = scheduleSave;
    fmtSel.onchange = scheduleSave;
    ratioSel.onchange = scheduleSave;

    async function loadList() {
        try {
            const res = await apiCall("/sequences");
            if (!res.ok) return;
            seqList = Array.isArray(res.sequences) ? res.sequences : [];
            seqPicker.textContent = "";
            if (!seqList.length) {
                const o = document.createElement("option");
                o.value = "";
                o.textContent = "No saved sequences — click New";
                seqPicker.appendChild(o);
                current = null;
                syncFormFromCurrent();
                return;
            }
            for (const s of seqList) {
                const o = document.createElement("option");
                o.value = s.id;
                o.textContent = `${s.name} (${s.written ?? 0}/${s.clips ?? 0} written)`;
                seqPicker.appendChild(o);
            }
            const wantId = current?.id && seqList.some((s) => s.id === current.id) ? current.id : seqList[0].id;
            seqPicker.value = wantId;
            await loadSequence(wantId);
        } catch (_e) { /* older server */ }
    }

    async function loadSequence(id) {
        if (!id) return;
        const res = await apiCall(`/sequence/${encodeURIComponent(id)}`);
        if (!res.ok) { onError?.(res.error); return; }
        current = res;
        syncFormFromCurrent();
        if (current.job_id && !activeJobId) {
            activeJobId = current.job_id;
            btnCancelJob.hidden = false;
            pollSeqJob(current.job_id);
        }
    }

    seqPicker.onchange = () => { if (seqPicker.value) loadSequence(seqPicker.value); };
    btnRefresh.onclick = () => loadList();
    btnNew.onclick = () => { newRow.hidden = !newRow.hidden; if (!newRow.hidden) newNameInp.focus(); };

    btnCreateGo.onclick = async () => {
        const name = newNameInp.value.trim() || "Untitled sequence";
        const res = await apiCall("/sequence/save", {
            method: "POST",
            body: {
                ...(state.capture_id ? { capture_id: state.capture_id } : {}),
                total_seconds: Math.max(1, Math.round(Number(newTotalInp.value) || 15)),
                clip_seconds: Math.max(1, Math.min(20, Math.round(Number(newClipInp.value) || 5))),
                sequence: {
                    name,
                    brief: state.brief || "",
                    instructions: "",
                    format: "official",
                    ratio: state.ratio || "16:9",
                    trigger_line: state.trigger_line || "",
                    files: state.pickedFiles || [],
                    references: null,
                    first: null,
                    last: null,
                },
            },
        });
        if (!res.ok) { onError?.(res.error); return; }
        newRow.hidden = true;
        newNameInp.value = "";
        current = res;
        await loadList();
        onStatus?.(`Created sequence "${name}"`, "ok");
    };

    btnAddClip.onclick = () => {
        if (!current?.sequence) return;
        const id = `c${Date.now().toString(36).slice(-4)}`;
        current.sequence.clips.push({ id, seconds: 5, direction: "", prompt: "", references: null, plan: null });
        renderClips();
        scheduleSave();
    };

    btnRemoveSeq.onclick = async () => {
        if (!current?.id) return;
        if (!confirmRemove) {
            confirmRemove = true;
            btnRemoveSeq.textContent = "Confirm remove";
            return;
        }
        confirmRemove = false;
        const res = await apiCall(`/sequence/${encodeURIComponent(current.id)}/remove`, { method: "POST", body: {} });
        if (!res.ok) { onError?.(res.error); return; }
        current = null;
        await loadList();
        onStatus?.("Sequence removed", "");
    };

    async function ensureCaptureId() {
        if (state.capture_id) return state.capture_id;
        // Per API_writer_media §3: text-only sequence uses POST /capture/files with {files:[]}
        const res = await apiCall("/capture/files", { method: "POST", body: { files: state.pickedFiles || [] } });
        if (res.ok && res.capture_id) {
            state.capture_id = res.capture_id;
            return res.capture_id;
        }
        return "";
    }

    function pollSeqJob(jobId) {
        clearPoll();
        const step = async () => {
            if (!root.isConnected || activeJobId !== jobId) return;
            const res = await apiCall(`/job/${encodeURIComponent(jobId)}`);
            if (!res.ok) {
                activeJobId = null;
                btnCancelJob.hidden = true;
                liveBanner.style.display = "none";
                onError?.(res.error);
                return;
            }
            const sq = res.sequence || {};
            const doneArr = Array.isArray(sq.done) ? sq.done : [];
            liveBanner.style.display = "";
            liveBanner.textContent = `Sequence ${sq.action || "writing"} (${res.phase || res.state}) — clip ${sq.index ?? "?"}/${sq.of ?? "?"} · ${doneArr.length} done${sq.stopped ? ` · stopped: ${sq.stopped}` : ""}`;
            if (doneArr.length > lastDoneCount && current?.id) {
                lastDoneCount = doneArr.length;
                await loadSequence(current.id);
            }
            if (res.state === "done" || res.state === "failed" || res.state === "cancelled") {
                activeJobId = null;
                btnCancelJob.hidden = true;
                if (current?.id) await loadSequence(current.id);
                if (res.error) onError?.(res.error);
                onStatus?.(`Sequence ${res.state}`, res.state === "done" ? "ok" : "warn");
                return;
            }
            pollTimer = setTimeout(step, 600);
        };
        pollTimer = setTimeout(step, 500);
    }

    async function startWrite(action, clipId = "", instruction = "", consentHost = "") {
        if (!current?.id) return;
        if (state.provider === "template") {
            onError?.({ message: "Sequence writing needs an LLM model (Template is not supported)." });
            return;
        }
        // Flush any pending edit BEFORE locking autosave!
        if (saveTimer) await saveNow();

        // CRITICAL (CLAUDE n166 #3): hold autosave while POST /sequence/{id}/write is in flight!
        saveGate.beginWrite();
        let res;
        let p;
        try {
            const captureId = await ensureCaptureId();
            p = await app.graphToPrompt();
            const req = {
                capture_id: captureId,
                provider: state.provider,
                model: state.model,
                base_url: state.base_url,
                api_key_env: state.api_key_env,
                media: state.media,
                options: { ...(state.options || {}) },
            };
            if (consentHost) req.consent_host = String(consentHost);
            const body = {
                action,
                revision: current.revision,
                ...(clipId ? { clip_id: clipId } : {}),
                ...(instruction ? { instruction } : {}),
                ...(replanChk.checked ? { replan: true } : {}),
                request: req,
                graph: p.output,
                client_id: api.clientId || "",
                allow_now: canRunNow(state.provider),
            };
            res = await apiCall(`/sequence/${encodeURIComponent(current.id)}/write`, { method: "POST", body });
        } finally {
            const needFlush = saveGate.endWrite();
            if (needFlush && (!res || !res.ok)) scheduleSave();
        }

        if (!res.ok) {
            if (res.error?.code === "sequence_changed") {
                await loadSequence(current.id);
                onError?.({ message: "Sequence was updated — reloaded latest revision. Press Write again." });
                return;
            }
            onError?.(res.error, (host) => startWrite(action, clipId, instruction, host || ""));
            return;
        }

        activeJobId = res.job_id;
        lastDoneCount = 0;
        btnCancelJob.hidden = false;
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
                btnCancelJob.hidden = true;
                onError?.({ message: String(err?.message || err) });
                return;
            }
        }
        pollSeqJob(res.job_id);
    }

    btnPlan.onclick = () => startWrite("plan");
    btnGoOn.onclick = () => startWrite("missing");
    btnWriteAll.onclick = () => startWrite("all");
    btnCancelJob.onclick = async () => {
        if (!activeJobId) return;
        await apiCall(`/job/${encodeURIComponent(activeJobId)}/cancel`, { method: "POST", body: {} });
        pollSeqJob(activeJobId);
    };

    return {
        el: root,
        open() { loadList(); },
        destroy() {
            clearSaveTimer();
            clearPoll();
        },
    };
}
