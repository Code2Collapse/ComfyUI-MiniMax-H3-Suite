/**
 * mmx_h3_writer_versions.js — Prompt version history, word-level section diff,
 * section mixing (Pick), manual snapshots, deletion with confirm, and persistent
 * `before_refine` restore across ComfyUI restarts.
 *
 * Implements `suite_design/API_writer_core.md` §1 & §6 (`GET /drafts/before_refine`).
 * Zero innerHTML, zero raw #hex, zero timers.
 * License: GPL-3.0 (ComfyUI-MiniMaxSuite)
 */
import { createIcon } from "./mmx_h3_writer_icons.js";
import { buildPickPayload } from "./mmx_h3_writer_p2_core.js";

function formatShortTime(ts) {
    if (!Number.isFinite(Number(ts))) return "";
    try {
        const d = new Date(Number(ts) * 1000);
        return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    } catch (_e) {
        return "";
    }
}

export function createVersionsController(ctx) {
    const {
        state,
        apiCall,
        getWorkflowId,
        getPrompt,
        setPromptAndMeta,
        applySettingsFromVersion,
        onError,
        onStatus,
        onBeforeRefineLoaded,
        runLiveCheck,
    } = ctx;

    const root = document.createElement("div");
    root.className = "mmx-hw__subpane";
    root.hidden = true;

    const bar = document.createElement("div");
    bar.className = "mmx-hw__row";
    bar.style.justifyContent = "space-between";
    bar.style.flexWrap = "wrap";

    const barLeft = document.createElement("div");
    barLeft.className = "mmx-hw__row";
    const allModesLbl = document.createElement("label");
    allModesLbl.className = "mmx-hw__row";
    allModesLbl.style.fontSize = "11px";
    allModesLbl.style.cursor = "pointer";
    const allModesChk = document.createElement("input");
    allModesChk.type = "checkbox";
    allModesLbl.append(allModesChk, document.createTextNode("All modes for target"));
    const countLbl = document.createElement("span");
    countLbl.className = "mmx-hw__subcopy";
    barLeft.append(allModesLbl, countLbl);

    const barRight = document.createElement("div");
    barRight.className = "mmx-hw__row";
    const btnSave = document.createElement("button");
    btnSave.type = "button";
    btnSave.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--accent-soft";
    btnSave.append(createIcon("save", 14), document.createTextNode("Save snapshot"));
    const btnRefresh = document.createElement("button");
    btnRefresh.type = "button";
    btnRefresh.className = "mmx-hw__btn mmx-hw__btn--sm";
    btnRefresh.append(createIcon("pull", 14), document.createTextNode("Refresh"));
    barRight.append(btnSave, btnRefresh);
    bar.append(barLeft, barRight);

    const diffHost = document.createElement("div");
    diffHost.hidden = true;

    const pickHost = document.createElement("div");
    pickHost.hidden = true;

    const listEl = document.createElement("div");
    listEl.className = "mmx-hw__ver-list";

    root.append(bar, diffHost, pickHost, listEl);

    let versions = [];
    let compareAId = null;
    let confirmDeleteId = null;

    allModesChk.onchange = () => refresh();
    btnRefresh.onclick = () => refresh();

    btnSave.onclick = async () => {
        const text = String(getPrompt() || "");
        if (!text.trim()) {
            onError?.({ message: "Prompt editor is empty — nothing to save as a version." });
            return;
        }
        const body = {
            workflow: getWorkflowId(),
            target: String(state.target?.id || ""),
            target_title: String(state.target?.title || ""),
            mode: String(state.mode || "Replacement"),
            text,
            negative: String(state.negative || ""),
            brief: String(state.brief || ""),
            settings: {
                provider: state.provider,
                model: state.model,
                base_url: state.base_url,
                media: state.media,
                video_role: state.video_role,
                trigger_line: state.trigger_line,
                ratio: state.ratio,
                ...(state.seconds !== "" && Number.isFinite(Number(state.seconds)) ? { seconds: Number(state.seconds) } : {}),
                options: { ...(state.options || {}) },
            },
        };
        const res = await apiCall("/versions", { method: "POST", body });
        if (!res.ok) {
            onError?.(res.error);
            return;
        }
        onStatus?.("Snapshot saved", "ok");
        await refresh();
    };

    async function runDiff(aRef, bRef, titleLabel) {
        diffHost.textContent = "";
        diffHost.hidden = false;
        const box = document.createElement("div");
        box.className = "mmx-hw__diff-box";
        const hdr = document.createElement("div");
        hdr.className = "mmx-hw__row";
        hdr.style.justifyContent = "space-between";
        const t = document.createElement("strong");
        t.style.fontSize = "12px";
        t.textContent = titleLabel;
        const closeBtn = document.createElement("button");
        closeBtn.type = "button";
        closeBtn.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
        closeBtn.textContent = "Close diff";
        closeBtn.onclick = () => { diffHost.hidden = true; diffHost.textContent = ""; };
        hdr.append(t, closeBtn);
        box.appendChild(hdr);

        const loading = document.createElement("div");
        loading.className = "mmx-hw__subcopy";
        loading.textContent = "Comparing…";
        box.appendChild(loading);
        diffHost.appendChild(box);

        const res = await apiCall("/versions/diff", { method: "POST", body: { a: aRef, b: bRef } });
        loading.remove();
        if (!res.ok) {
            onError?.(res.error);
            diffHost.hidden = true;
            return;
        }
        const counts = res.counts || {};
        const summary = document.createElement("div");
        summary.className = "mmx-hw__subcopy";
        summary.textContent = res.same
            ? "Identical text."
            : `${counts.sections_changed ?? 0} section(s) changed · +${counts.added ?? 0} / -${counts.removed ?? 0} words`;
        box.appendChild(summary);

        for (const sec of (Array.isArray(res.sections) ? res.sections : [])) {
            const secEl = document.createElement("div");
            secEl.className = "mmx-hw__diff-sec";
            const sh = document.createElement("div");
            sh.className = "mmx-hw__row";
            const sName = document.createElement("strong");
            sName.style.fontSize = "11px";
            sName.textContent = String(sec.name || "opening");
            const sState = document.createElement("span");
            sState.className = "mmx-hw__pill";
            sState.dataset.tone = sec.state === "same" ? "" : sec.state === "added" ? "ok" : sec.state === "removed" ? "danger" : "warn";
            sState.textContent = String(sec.state || "same");
            sh.append(sName, sState);
            if (sec.moved) {
                const mv = document.createElement("span");
                mv.className = "mmx-hw__pill";
                mv.textContent = "moved";
                sh.appendChild(mv);
            }
            secEl.appendChild(sh);

            if (sec.state !== "same") {
                const wordsEl = document.createElement("div");
                wordsEl.className = "mmx-hw__diff-words";
                if (Array.isArray(sec.words) && sec.words.length > 0) {
                    for (const w of sec.words) {
                        const sp = document.createElement("span");
                        if (w.op === "del") sp.className = "mmx-hw__diff-del";
                        else if (w.op === "add") sp.className = "mmx-hw__diff-add";
                        sp.textContent = String(w.text ?? "");
                        wordsEl.appendChild(sp);
                    }
                } else {
                    if (sec.a) {
                        const d = document.createElement("span");
                        d.className = "mmx-hw__diff-del";
                        d.textContent = String(sec.a);
                        wordsEl.appendChild(d);
                    }
                    if (sec.b) {
                        const a = document.createElement("span");
                        a.className = "mmx-hw__diff-add";
                        a.textContent = String(sec.b);
                        wordsEl.appendChild(a);
                    }
                }
                secEl.appendChild(wordsEl);
            }
            box.appendChild(secEl);
        }
    }

    async function openPickBuilder(baseId) {
        pickHost.textContent = "";
        pickHost.hidden = false;
        const res = await apiCall(`/versions/${encodeURIComponent(baseId)}`);
        if (!res.ok || !res.version) {
            onError?.(res.error || { message: "Could not load version sections." });
            pickHost.hidden = true;
            return;
        }
        const baseVer = res.version;
        const sections = Array.isArray(baseVer.sections) ? baseVer.sections : [];
        if (!sections.length) {
            onStatus?.("This version has no H3 sections to mix.", "warn");
            pickHost.hidden = true;
            return;
        }

        const box = document.createElement("div");
        box.className = "mmx-hw__diff-box";
        const hdr = document.createElement("div");
        hdr.className = "mmx-hw__row";
        hdr.style.justifyContent = "space-between";
        const title = document.createElement("strong");
        title.style.fontSize = "12px";
        title.textContent = `Mix sections (base ${baseId.slice(0, 8)})`;
        const closeBtn = document.createElement("button");
        closeBtn.type = "button";
        closeBtn.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
        closeBtn.textContent = "Cancel";
        closeBtn.onclick = () => { pickHost.hidden = true; pickHost.textContent = ""; };
        hdr.append(title, closeBtn);
        box.appendChild(hdr);

        const selections = {};
        const sameModeVersions = versions.filter((v) => v.mode === baseVer.mode);

        for (const sec of sections) {
            const row = document.createElement("div");
            row.className = "mmx-hw__row";
            row.style.justifyContent = "space-between";
            const lbl = document.createElement("span");
            lbl.className = "mmx-hw__subcopy";
            lbl.textContent = sec;
            const sel = document.createElement("select");
            sel.className = "mmx-hw__select";
            sel.style.maxWidth = "260px";
            for (const v of sameModeVersions) {
                const opt = document.createElement("option");
                opt.value = v.id;
                opt.textContent = `${v.id === baseId ? "[Base] " : ""}${v.kind} · ${formatShortTime(v.time)}${v.seed != null ? ` · seed ${v.seed}` : ""}`;
                sel.appendChild(opt);
            }
            sel.value = baseId;
            sel.onchange = () => { selections[sec] = sel.value; };
            row.append(lbl, sel);
            box.appendChild(row);
        }

        const goBtn = document.createElement("button");
        goBtn.type = "button";
        goBtn.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--primary";
        goBtn.textContent = "Create mixed version & load";
        goBtn.onclick = async () => {
            const payload = buildPickPayload(baseId, selections);
            const pRes = await apiCall("/versions/pick", { method: "POST", body: payload });
            if (!pRes.ok) {
                onError?.(pRes.error);
                return;
            }
            pickHost.hidden = true;
            pickHost.textContent = "";
            if (pRes.version) {
                setPromptAndMeta?.({
                    prompt: pRes.version.text || "",
                    negative: pRes.version.negative || "",
                    prompt_for_dynamic_box: pRes.version.prompt_for_dynamic_box || pRes.version.text || "",
                    dynamic_box_note: pRes.version.dynamic_box_note || "",
                });
                // Spec §1: run /check on pick result (<Subject N> may arrive without definition)
                runLiveCheck?.();
            }
            onStatus?.("Mixed version loaded — live check updated", "ok");
            refresh();
        };
        box.appendChild(goBtn);
        pickHost.appendChild(box);
    }

    function renderList() {
        listEl.textContent = "";
        countLbl.textContent = `${versions.length} saved`;
        if (!versions.length) {
            const empty = document.createElement("div");
            empty.className = "mmx-hw__subcopy";
            empty.textContent = "No saved versions yet for this target. Finished Write, Refine, and Variant runs appear here automatically.";
            listEl.appendChild(empty);
            return;
        }
        for (const v of versions) {
            const card = document.createElement("div");
            card.className = "mmx-hw__ver-card";

            const top = document.createElement("div");
            top.className = "mmx-hw__row";
            top.style.justifyContent = "space-between";
            top.style.flexWrap = "wrap";

            const meta = document.createElement("div");
            meta.className = "mmx-hw__row";
            const kPill = document.createElement("span");
            kPill.className = "mmx-hw__pill";
            kPill.textContent = String(v.kind || "write");
            const aPill = document.createElement("span");
            aPill.className = "mmx-hw__pill";
            if (v.audit_pass === true) { aPill.textContent = "Audit PASS"; aPill.dataset.tone = "ok"; }
            else if (v.audit_pass === false) { aPill.textContent = "Audit FAIL"; aPill.dataset.tone = "danger"; }
            else { aPill.textContent = "Not audited"; }
            const info = document.createElement("span");
            info.className = "mmx-hw__subcopy";
            const bits = [formatShortTime(v.time), v.mode, v.model || v.provider, v.words ? `${v.words}w` : ""];
            if (v.seed != null) bits.push(`seed ${v.seed}`);
            if (v.style) bits.push(String(v.style).slice(0, 28));
            info.textContent = bits.filter(Boolean).join(" · ");
            meta.append(kPill, aPill, info);

            const acts = document.createElement("div");
            acts.className = "mmx-hw__row";

            const btnLoad = document.createElement("button");
            btnLoad.type = "button";
            btnLoad.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--accent-soft";
            btnLoad.textContent = "Load";
            btnLoad.onclick = async () => {
                const res = await apiCall(`/versions/${encodeURIComponent(v.id)}`);
                if (!res.ok || !res.version) { onError?.(res.error); return; }
                setPromptAndMeta?.({
                    prompt: res.version.text || "",
                    negative: res.version.negative || "",
                    prompt_for_dynamic_box: res.version.prompt_for_dynamic_box || res.version.text || "",
                    dynamic_box_note: res.version.dynamic_box_note || "",
                });
                runLiveCheck?.();
                onStatus?.(`Loaded ${v.kind} (${formatShortTime(v.time)})`, "ok");
            };

            const btnLoadSet = document.createElement("button");
            btnLoadSet.type = "button";
            btnLoadSet.className = "mmx-hw__btn mmx-hw__btn--sm";
            btnLoadSet.textContent = "+Settings";
            btnLoadSet.title = "Load prompt text AND restore its provider/model/shot settings";
            btnLoadSet.onclick = async () => {
                const res = await apiCall(`/versions/${encodeURIComponent(v.id)}`);
                if (!res.ok || !res.version) { onError?.(res.error); return; }
                setPromptAndMeta?.({
                    prompt: res.version.text || "",
                    negative: res.version.negative || "",
                    prompt_for_dynamic_box: res.version.prompt_for_dynamic_box || res.version.text || "",
                    dynamic_box_note: res.version.dynamic_box_note || "",
                });
                if (res.version.settings) applySettingsFromVersion?.(res.version.settings, res.version.brief);
                runLiveCheck?.();
                onStatus?.("Loaded prompt & settings", "ok");
            };

            const btnDiffEd = document.createElement("button");
            btnDiffEd.type = "button";
            btnDiffEd.className = "mmx-hw__btn mmx-hw__btn--sm";
            btnDiffEd.append(createIcon("diff", 13), document.createTextNode("Diff"));
            btnDiffEd.title = "Diff this version against current editor text";
            btnDiffEd.onclick = () => runDiff(v.id, { text: String(getPrompt() || "") }, `Diff: ${v.id.slice(0, 8)} → Editor`);

            const btnCmp = document.createElement("button");
            btnCmp.type = "button";
            btnCmp.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
            btnCmp.textContent = compareAId === v.id ? "A ✓" : (compareAId ? "vs A" : "Set A");
            btnCmp.onclick = () => {
                if (!compareAId) {
                    compareAId = v.id;
                    renderList();
                } else if (compareAId === v.id) {
                    compareAId = null;
                    renderList();
                } else {
                    const a = compareAId;
                    compareAId = null;
                    renderList();
                    runDiff(a, v.id, `Diff: ${a.slice(0, 8)} → ${v.id.slice(0, 8)}`);
                }
            };

            const btnPick = document.createElement("button");
            btnPick.type = "button";
            btnPick.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
            btnPick.textContent = "Mix";
            btnPick.title = "Pick sections from multiple versions";
            btnPick.onclick = () => openPickBuilder(v.id);

            const btnDel = document.createElement("button");
            btnDel.type = "button";
            btnDel.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
            btnDel.textContent = confirmDeleteId === v.id ? "Confirm delete" : "Delete";
            if (confirmDeleteId === v.id) btnDel.classList.add("mmx-hw__btn--danger");
            btnDel.onclick = async () => {
                if (confirmDeleteId !== v.id) {
                    confirmDeleteId = v.id;
                    renderList();
                    return;
                }
                confirmDeleteId = null;
                const dRes = await apiCall(`/versions/${encodeURIComponent(v.id)}/delete`, {
                    method: "POST",
                    body: { confirm: true },
                });
                if (!dRes.ok) { onError?.(dRes.error); return; }
                onStatus?.("Version deleted", "");
                refresh();
            };

            acts.append(btnLoad, btnLoadSet, btnDiffEd, btnCmp, btnPick, btnDel);
            top.append(meta, acts);

            const prev = document.createElement("div");
            prev.className = "mmx-hw__ver-preview";
            prev.textContent = String(v.preview || "");

            card.append(top, prev);
            listEl.appendChild(card);
        }
    }

    async function refresh() {
        const q = new URLSearchParams();
        q.set("workflow", getWorkflowId());
        q.set("target", String(state.target?.id || ""));
        if (!allModesChk.checked && state.mode) q.set("mode", String(state.mode));
        try {
            const res = await apiCall(`/versions?${q.toString()}`);
            if (!res.ok) return;
            versions = Array.isArray(res.versions) ? res.versions : [];
            renderList();
        } catch (_e) { /* older server */ }
    }

    async function loadBeforeRefine() {
        const q = new URLSearchParams({
            workflow: getWorkflowId(),
            target: String(state.target?.id || ""),
            mode: String(state.mode || "Replacement"),
        });
        try {
            const res = await apiCall(`/drafts/before_refine?${q.toString()}`);
            if (res.ok && res.before?.text) {
                onBeforeRefineLoaded?.(res.before);
            }
        } catch (_e) { /* older server */ }
    }

    return {
        el: root,
        refresh,
        runDiff,
        openPickBuilder,
        loadBeforeRefine,
        destroy() { /* no timers */ },
    };
}
