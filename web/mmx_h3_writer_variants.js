/**
 * mmx_h3_writer_variants.js — Multi-variant prompt generation (`POST /variants`),
 * 500 ms polling on `GET /job/{id}` (since WS sends no variant text), cancel-until-final,
 * consent flow, and live comparison cards (Use / Diff / Mix).
 *
 * Implements `suite_design/API_writer_core.md` §2 & `CLAUDE n166` #3.
 * Zero innerHTML, zero raw #hex, zero timers after destroy().
 * License: GPL-3.0 (ComfyUI-MiniMaxSuite)
 */
import { createIcon } from "./mmx_h3_writer_icons.js";
import { buildVariantsRequest, normalizeAudit } from "./mmx_h3_writer_p2_core.js";

const PARALLEL_PREF_KEY = "mmx.h3_writer.variantsParallel.v1";

function loadParallelPref() {
    try {
        const v = Number(localStorage.getItem(PARALLEL_PREF_KEY));
        return Number.isFinite(v) && v >= 1 && v <= 4 ? Math.round(v) : 2;
    } catch (_e) {
        return 2;
    }
}

function saveParallelPref(v) {
    try { localStorage.setItem(PARALLEL_PREF_KEY, String(v)); } catch (_e) { /* ignore */ }
}

export function createVariantsController(ctx) {
    const {
        state,
        app,
        api,
        apiCall,
        buildBaseRequest,
        queuePartial,
        canRunNow,
        getWorkflowId,
        onUseVariant,
        onDiffVariant,
        onPickVariant,
        onError,
        onStatus,
        onRefreshVersions,
    } = ctx;

    const root = document.createElement("div");
    root.className = "mmx-hw__subpane";
    root.hidden = true;

    const topBar = document.createElement("div");
    topBar.className = "mmx-hw__row";
    topBar.style.justifyContent = "space-between";
    topBar.style.flexWrap = "wrap";

    const cfgRow = document.createElement("div");
    cfgRow.className = "mmx-hw__row";
    cfgRow.style.flexWrap = "wrap";

    const countLbl = document.createElement("label");
    countLbl.className = "mmx-hw__row";
    countLbl.style.fontSize = "11px";
    const countInp = document.createElement("input");
    countInp.type = "number";
    countInp.className = "mmx-hw__input";
    countInp.min = "1";
    countInp.max = "6";
    countInp.value = "3";
    countInp.style.width = "54px";
    countLbl.append(document.createTextNode("Count:"), countInp);

    const parLbl = document.createElement("label");
    parLbl.className = "mmx-hw__row";
    parLbl.style.fontSize = "11px";
    const parInp = document.createElement("input");
    parInp.type = "number";
    parInp.className = "mmx-hw__input";
    parInp.min = "1";
    parInp.max = "4";
    parInp.value = String(loadParallelPref());
    parInp.style.width = "54px";
    parInp.onchange = () => {
        const clamped = Math.max(1, Math.min(4, Math.round(Number(parInp.value) || 2)));
        parInp.value = String(clamped);
        saveParallelPref(clamped);
    };
    parLbl.append(document.createTextNode("Parallel:"), parInp);

    const customLbl = document.createElement("label");
    customLbl.className = "mmx-hw__row";
    customLbl.style.fontSize = "11px";
    customLbl.style.cursor = "pointer";
    const customChk = document.createElement("input");
    customChk.type = "checkbox";
    customLbl.append(customChk, document.createTextNode("Custom styles / seeds"));

    cfgRow.append(countLbl, parLbl, customLbl);

    const runActs = document.createElement("div");
    runActs.className = "mmx-hw__row";
    const effParPill = document.createElement("span");
    effParPill.className = "mmx-hw__pill";
    effParPill.hidden = true;
    const btnRun = document.createElement("button");
    btnRun.type = "button";
    btnRun.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--primary";
    btnRun.append(createIcon("layers", 14), document.createTextNode("Run variants"));
    runActs.append(effParPill, btnRun);

    topBar.append(cfgRow, runActs);

    // Custom rows editor (up to 6 rows)
    const rowsWrap = document.createElement("div");
    rowsWrap.style.display = "none";
    rowsWrap.style.flexDirection = "column";
    rowsWrap.style.gap = "6px";
    let customRows = [
        { seed: "", style: "calm, observational", temperature: "" },
        { seed: "", style: "tense, handheld", temperature: "" },
        { seed: "", style: "intimate, dramatic", temperature: "" },
    ];

    function renderCustomRows() {
        rowsWrap.textContent = "";
        customRows.forEach((row, idx) => {
            const rEl = document.createElement("div");
            rEl.className = "mmx-hw__row";
            const styleInp = document.createElement("input");
            styleInp.type = "text";
            styleInp.className = "mmx-hw__input";
            styleInp.style.flex = "1 1 auto";
            styleInp.maxLength = 300;
            styleInp.placeholder = `Variant ${idx + 1} style (optional)`;
            styleInp.value = row.style;
            styleInp.oninput = () => { row.style = styleInp.value; };

            const seedInp = document.createElement("input");
            seedInp.type = "number";
            seedInp.className = "mmx-hw__input";
            seedInp.style.width = "74px";
            seedInp.placeholder = "seed";
            seedInp.value = row.seed;
            seedInp.oninput = () => { row.seed = seedInp.value; };

            const tempInp = document.createElement("input");
            tempInp.type = "number";
            tempInp.step = "0.05";
            tempInp.min = "0";
            tempInp.max = "2";
            tempInp.className = "mmx-hw__input";
            tempInp.style.width = "64px";
            tempInp.placeholder = "temp";
            tempInp.value = row.temperature;
            tempInp.oninput = () => { row.temperature = tempInp.value; };

            const rmBtn = document.createElement("button");
            rmBtn.type = "button";
            rmBtn.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
            rmBtn.textContent = "×";
            rmBtn.disabled = customRows.length <= 1;
            rmBtn.onclick = () => { customRows.splice(idx, 1); renderCustomRows(); };
            rEl.append(styleInp, seedInp, tempInp, rmBtn);
            rowsWrap.appendChild(rEl);
        });
        if (customRows.length < 6) {
            const addBtn = document.createElement("button");
            addBtn.type = "button";
            addBtn.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
            addBtn.textContent = "+ Add variant row";
            addBtn.onclick = () => {
                customRows.push({ seed: "", style: "", temperature: "" });
                renderCustomRows();
            };
            rowsWrap.appendChild(addBtn);
        }
    }

    customChk.onchange = () => {
        const on = customChk.checked;
        countLbl.style.display = on ? "none" : "flex";
        rowsWrap.style.display = on ? "flex" : "none";
        if (on) renderCustomRows();
    };

    const warnWrap = document.createElement("div");
    warnWrap.style.display = "none";
    warnWrap.style.flexDirection = "column";
    warnWrap.style.gap = "4px";

    const grid = document.createElement("div");
    grid.className = "mmx-hw__var-grid";

    root.append(topBar, rowsWrap, warnWrap, grid);

    let activeJobId = null;
    let cancelling = false;
    let pollTimer = null;
    let lastVariants = [];

    const clearPoll = () => {
        if (pollTimer) {
            clearTimeout(pollTimer);
            pollTimer = null;
        }
    };

    function syncRunButton() {
        btnRun.textContent = "";
        if (activeJobId) {
            btnRun.classList.remove("mmx-hw__btn--primary");
            btnRun.classList.add("mmx-hw__btn--danger");
            btnRun.textContent = cancelling ? "Cancelling…" : "Cancel variants";
        } else {
            btnRun.classList.remove("mmx-hw__btn--danger");
            btnRun.classList.add("mmx-hw__btn--primary");
            btnRun.append(createIcon("layers", 14), document.createTextNode("Run variants"));
        }
    }

    function renderGrid() {
        grid.textContent = "";
        if (!lastVariants.length) {
            const empty = document.createElement("div");
            empty.className = "mmx-hw__subcopy";
            empty.textContent = "Run 2–6 variants to compare seeds, temperatures, or styles side-by-side. Finished variants are automatically saved to Versions.";
            grid.appendChild(empty);
            return;
        }
        for (const v of lastVariants) {
            const card = document.createElement("div");
            card.className = "mmx-hw__var-card";

            const hdr = document.createElement("div");
            hdr.className = "mmx-hw__row";
            hdr.style.justifyContent = "space-between";
            hdr.style.flexWrap = "wrap";

            const meta = document.createElement("div");
            meta.className = "mmx-hw__row";
            const stPill = document.createElement("span");
            stPill.className = "mmx-hw__pill";
            stPill.textContent = `#${(v.n ?? 0) + 1} · ${v.state || "waiting"}`;
            stPill.dataset.tone = v.state === "done" ? "ok" : v.state === "failed" ? "danger" : v.state === "running" ? "warn" : "";
            const info = document.createElement("span");
            info.className = "mmx-hw__subcopy";
            const bits = [];
            if (v.seed != null) bits.push(`seed ${v.seed}`);
            if (v.temperature != null) bits.push(`temp ${v.temperature}`);
            if (v.style) bits.push(v.style);
            if (v.seconds != null) bits.push(`${Number(v.seconds).toFixed(1)}s`);
            info.textContent = bits.join(" · ");
            meta.append(stPill, info);

            const normAudit = normalizeAudit(v.audit);
            if (normAudit) {
                const ap = document.createElement("span");
                ap.className = "mmx-hw__pill";
                ap.dataset.tone = normAudit.pass ? "ok" : "warn";
                ap.textContent = normAudit.pass ? "Audit PASS" : `${normAudit.failures.length} issue(s)`;
                meta.appendChild(ap);
            }

            const acts = document.createElement("div");
            acts.className = "mmx-hw__row";
            if (v.state === "done" && (v.prompt || v.text)) {
                const btnUse = document.createElement("button");
                btnUse.type = "button";
                btnUse.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--accent-soft";
                btnUse.textContent = "Use";
                btnUse.onclick = () => onUseVariant?.(v);
                acts.appendChild(btnUse);
                if (v.version_id) {
                    const btnDiff = document.createElement("button");
                    btnDiff.type = "button";
                    btnDiff.className = "mmx-hw__btn mmx-hw__btn--sm";
                    btnDiff.textContent = "Diff";
                    btnDiff.onclick = () => onDiffVariant?.(v);
                    const btnMix = document.createElement("button");
                    btnMix.type = "button";
                    btnMix.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
                    btnMix.textContent = "Mix";
                    btnMix.onclick = () => onPickVariant?.(v);
                    acts.append(btnDiff, btnMix);
                }
            }
            hdr.append(meta, acts);
            card.appendChild(hdr);

            if (v.version_note) {
                const vn = document.createElement("div");
                vn.className = "mmx-hw__note";
                vn.textContent = String(v.version_note);
                card.appendChild(vn);
            }
            if (v.error) {
                const er = document.createElement("div");
                er.className = "mmx-hw__finding-msg";
                er.style.color = "var(--cu-danger)";
                er.textContent = String(v.error.message || v.error);
                card.appendChild(er);
            }
            const bodyTxt = v.prompt || v.text || "";
            if (bodyTxt) {
                const pre = document.createElement("div");
                pre.className = "mmx-hw__ver-preview";
                pre.style.maxHeight = "120px";
                pre.textContent = bodyTxt;
                card.appendChild(pre);
            }
            grid.appendChild(card);
        }
    }

    function pollVariants(jobId) {
        clearPoll();
        const step = async () => {
            if (!root.isConnected || activeJobId !== jobId) return;
            const res = await apiCall(`/job/${encodeURIComponent(jobId)}`);
            if (!res.ok) {
                activeJobId = null;
                cancelling = false;
                syncRunButton();
                onError?.(res.error);
                return;
            }
            if (Array.isArray(res.variants)) lastVariants = res.variants;
            if (res.parallel != null) {
                effParPill.hidden = false;
                effParPill.textContent = `Parallel: ${res.parallel}`;
            }
            renderGrid();

            if (res.state === "done" || res.state === "failed" || res.state === "cancelled") {
                activeJobId = null;
                cancelling = false;
                syncRunButton();
                if (res.error) onError?.(res.error);
                onStatus?.(`Variants ${res.state} (${res.done_count ?? 0} done, ${res.failed_count ?? 0} failed)`, res.state === "done" ? "ok" : "warn");
                onRefreshVersions?.();
                return;
            }
            // Per CLAUDE n166 #3 & API_writer_core §2: poll variants every 500 ms (WS has no text)
            pollTimer = setTimeout(step, 500);
        };
        pollTimer = setTimeout(step, 500);
    }

    async function startVariants(consentHost = "") {
        onError?.(null);
        const p = await app.graphToPrompt();
        const req = buildBaseRequest({ consentHost });
        const built = buildVariantsRequest(req, {
            count: Number(countInp.value) || 3,
            variantsList: customChk.checked ? customRows : null,
            parallel: Number(parInp.value) || 2,
            graph: p.output,
            workflow: getWorkflowId(),
            clientId: api.clientId || "",
            allowNow: canRunNow(state.provider),
        });
        if (!built.ok) {
            onError?.({ message: built.error });
            return;
        }
        const res = await apiCall("/variants", { method: "POST", body: built.body });
        if (!res.ok) {
            onError?.(res.error, (host) => startVariants(host || ""));
            return;
        }
        activeJobId = res.job_id;
        cancelling = false;
        lastVariants = Array.isArray(res.variants) ? res.variants.map((v) => ({ ...v, state: "waiting", text: "" })) : [];
        if (res.parallel != null) {
            effParPill.hidden = false;
            effParPill.textContent = `Parallel: ${res.parallel}`;
        }
        warnWrap.textContent = "";
        if (Array.isArray(res.warnings) && res.warnings.length) {
            warnWrap.style.display = "flex";
            for (const w of res.warnings) {
                const n = document.createElement("div");
                n.className = "mmx-hw__note";
                n.textContent = String(w);
                warnWrap.appendChild(n);
            }
        } else {
            warnWrap.style.display = "none";
        }
        syncRunButton();
        renderGrid();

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
                syncRunButton();
                onError?.({ message: String(err?.message || err) });
                return;
            }
        }
        pollVariants(res.job_id);
    }

    btnRun.onclick = async () => {
        if (activeJobId) {
            if (cancelling) return;
            cancelling = true;
            syncRunButton();
            await apiCall(`/job/${encodeURIComponent(activeJobId)}/cancel`, { method: "POST", body: {} });
            // Keep polling until state is final!
            pollVariants(activeJobId);
            return;
        }
        startVariants();
    };

    renderGrid();
    return {
        el: root,
        destroy() { clearPoll(); },
    };
}
