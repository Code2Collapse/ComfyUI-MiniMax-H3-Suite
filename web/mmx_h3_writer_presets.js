/**
 * mmx_h3_writer_presets.js — Built-in & user Presets popover (`GET/POST /presets*`)
 * plus 1-second debounced Server Drafts autosave, older-draft recovery (`older=1..9`),
 * and draft file Export/Import (`POST /drafts/file`, `POST /drafts/load`).
 *
 * Implements `suite_design/API_writer_core.md` §4 & §6.
 * Zero innerHTML, zero raw #hex, zero timers after destroy().
 * License: GPL-3.0 (ComfyUI-MiniMaxSuite)
 */
import { createIcon } from "./mmx_h3_writer_icons.js";
import { buildDraftValues, mergePresetValues } from "./mmx_h3_writer_p2_core.js";

function downloadTextFile(filename, content) {
    const blob = new Blob([String(content ?? "")], { type: "application/json;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename || "h3-draft.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function createPresetsDraftsController(ctx) {
    const {
        state,
        apiCall,
        getWorkflowId,
        getPrompt,
        applyStatePatch,
        onError,
        onStatus,
        closeOtherMenus,
    } = ctx;

    const bar = document.createElement("div");
    bar.className = "mmx-hw__preset-bar";

    // Presets Popover
    const presetWrap = document.createElement("div");
    presetWrap.className = "mmx-hw__picker-wrap";
    const btnPresets = document.createElement("button");
    btnPresets.type = "button";
    btnPresets.className = "mmx-hw__btn mmx-hw__btn--sm";
    btnPresets.setAttribute("aria-expanded", "false");
    btnPresets.append(createIcon("bookmark", 14), document.createTextNode("Presets"), createIcon("chevron", 13));

    const presetMenu = document.createElement("div");
    presetMenu.className = "mmx-hw__menu mmx-hw__preset-pop";
    presetMenu.hidden = true;

    const presetSaveRow = document.createElement("div");
    presetSaveRow.className = "mmx-hw__row";
    const presetNameInp = document.createElement("input");
    presetNameInp.type = "text";
    presetNameInp.className = "mmx-hw__input";
    presetNameInp.placeholder = "New preset name…";
    presetNameInp.maxLength = 80;
    presetNameInp.style.flex = "1 1 auto";
    const btnSavePreset = document.createElement("button");
    btnSavePreset.type = "button";
    btnSavePreset.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--accent-soft";
    btnSavePreset.textContent = "Save";
    presetSaveRow.append(presetNameInp, btnSavePreset);

    const presetList = document.createElement("div");
    presetList.style.display = "flex";
    presetList.style.flexDirection = "column";
    presetList.style.gap = "6px";
    presetMenu.append(presetSaveRow, presetList);
    presetWrap.append(btnPresets, presetMenu);

    // Drafts Popover
    const draftWrap = document.createElement("div");
    draftWrap.className = "mmx-hw__picker-wrap";
    const btnDrafts = document.createElement("button");
    btnDrafts.type = "button";
    btnDrafts.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
    btnDrafts.setAttribute("aria-expanded", "false");
    btnDrafts.append(createIcon("history", 14), document.createTextNode("Drafts"), createIcon("chevron", 13));

    const draftMenu = document.createElement("div");
    draftMenu.className = "mmx-hw__menu mmx-hw__menu--right mmx-hw__preset-pop";
    draftMenu.hidden = true;

    const draftStatusEl = document.createElement("div");
    draftStatusEl.className = "mmx-hw__subcopy";
    draftStatusEl.textContent = "Autosave: ready";

    const draftActions = document.createElement("div");
    draftActions.className = "mmx-hw__row";
    draftActions.style.flexWrap = "wrap";
    const btnExportDraft = document.createElement("button");
    btnExportDraft.type = "button";
    btnExportDraft.className = "mmx-hw__btn mmx-hw__btn--sm";
    btnExportDraft.append(createIcon("download", 14), document.createTextNode("Save file"));
    const btnImportDraft = document.createElement("button");
    btnImportDraft.type = "button";
    btnImportDraft.className = "mmx-hw__btn mmx-hw__btn--sm";
    btnImportDraft.append(createIcon("upload", 14), document.createTextNode("Load file"));
    const draftFileInp = document.createElement("input");
    draftFileInp.type = "file";
    draftFileInp.accept = ".json,application/json,text/plain";
    draftFileInp.style.display = "none";
    draftActions.append(btnExportDraft, btnImportDraft, draftFileInp);

    const olderLbl = document.createElement("div");
    olderLbl.className = "mmx-hw__kicker";
    olderLbl.textContent = "Recover older autosave";
    const olderRow = document.createElement("div");
    olderRow.className = "mmx-hw__row";
    olderRow.style.flexWrap = "wrap";
    for (let k = 1; k <= 5; k++) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
        b.textContent = `-${k}`;
        b.title = `Load autosave ${k} step(s) older`;
        b.onclick = () => loadDraftForMode(state.mode, k);
        olderRow.appendChild(b);
    }

    draftMenu.append(draftStatusEl, draftActions, olderLbl, olderRow);
    draftWrap.append(btnDrafts, draftMenu);

    const draftPill = document.createElement("span");
    draftPill.className = "mmx-hw__subcopy";
    draftPill.textContent = "";

    bar.append(presetWrap, draftPill, draftWrap);

    let presets = [];
    let confirmDelPresetId = null;
    let draftTimer = null;
    let dirty = false;

    function closeMenus() {
        presetMenu.hidden = true;
        btnPresets.setAttribute("aria-expanded", "false");
        draftMenu.hidden = true;
        btnDrafts.setAttribute("aria-expanded", "false");
    }

    btnPresets.onclick = async (e) => {
        e.stopPropagation();
        const open = presetMenu.hidden;
        closeOtherMenus?.();
        closeMenus();
        if (open) {
            presetMenu.hidden = false;
            btnPresets.setAttribute("aria-expanded", "true");
            await loadPresets();
        }
    };

    btnDrafts.onclick = (e) => {
        e.stopPropagation();
        const open = draftMenu.hidden;
        closeOtherMenus?.();
        closeMenus();
        if (open) {
            draftMenu.hidden = false;
            btnDrafts.setAttribute("aria-expanded", "true");
        }
    };

    function renderPresets() {
        presetList.textContent = "";
        if (!presets.length) {
            const empty = document.createElement("div");
            empty.className = "mmx-hw__subcopy";
            empty.textContent = "No presets loaded.";
            presetList.appendChild(empty);
            return;
        }
        for (const p of presets) {
            const item = document.createElement("div");
            item.className = "mmx-hw__preset-item";
            const top = document.createElement("div");
            top.className = "mmx-hw__row";
            top.style.justifyContent = "space-between";
            const nm = document.createElement("strong");
            nm.style.fontSize = "12px";
            nm.textContent = String(p.name || p.id);
            const acts = document.createElement("div");
            acts.className = "mmx-hw__row";
            if (p.built_in) {
                const bi = document.createElement("span");
                bi.className = "mmx-hw__pill";
                bi.textContent = "Built-in";
                acts.appendChild(bi);
            }
            const btnUse = document.createElement("button");
            btnUse.type = "button";
            btnUse.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--accent-soft";
            btnUse.textContent = "Apply";
            btnUse.onclick = () => {
                const { next } = mergePresetValues(state, p.values || {});
                applyStatePatch?.(next, { fromPreset: p });
                closeMenus();
                onStatus?.(`Applied preset "${p.name}"`, "ok");
            };
            acts.appendChild(btnUse);
            if (!p.built_in) {
                const btnDel = document.createElement("button");
                btnDel.type = "button";
                btnDel.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
                btnDel.textContent = confirmDelPresetId === p.id ? "Confirm" : "Del";
                if (confirmDelPresetId === p.id) btnDel.classList.add("mmx-hw__btn--danger");
                btnDel.onclick = async () => {
                    if (confirmDelPresetId !== p.id) {
                        confirmDelPresetId = p.id;
                        renderPresets();
                        return;
                    }
                    confirmDelPresetId = null;
                    const dRes = await apiCall(`/presets/${encodeURIComponent(p.id)}/delete`, {
                        method: "POST",
                        body: { confirm: true },
                    });
                    if (!dRes.ok) { onError?.(dRes.error); return; }
                    await loadPresets();
                };
                acts.appendChild(btnDel);
            }
            top.append(nm, acts);
            item.appendChild(top);
            if (p.note) {
                const nt = document.createElement("div");
                nt.className = "mmx-hw__subcopy";
                nt.textContent = String(p.note);
                item.appendChild(nt);
            }
            if (Array.isArray(p.needs) && p.needs.length) {
                const needsRow = document.createElement("div");
                needsRow.className = "mmx-hw__row";
                for (const tag of p.needs) {
                    const pill = document.createElement("span");
                    pill.className = "mmx-hw__pill";
                    pill.textContent = `Needs ${tag}`;
                    needsRow.appendChild(pill);
                }
                item.appendChild(needsRow);
            }
            presetList.appendChild(item);
        }
    }

    async function loadPresets() {
        try {
            const res = await apiCall("/presets");
            if (!res.ok) return;
            presets = Array.isArray(res.presets) ? res.presets : [];
            renderPresets();
        } catch (_e) { /* older server */ }
    }

    btnSavePreset.onclick = async () => {
        const name = presetNameInp.value.trim();
        if (!name) {
            onError?.({ message: "Enter a name for the preset first." });
            return;
        }
        const values = buildDraftValues(state, getPrompt());
        delete values.prompt;
        delete values.references;
        const res = await apiCall("/presets", { method: "POST", body: { name, note: "", values } });
        if (!res.ok) { onError?.(res.error); return; }
        presetNameInp.value = "";
        onStatus?.(`Saved preset "${res.preset?.name || name}"`, "ok");
        await loadPresets();
    };

    async function flushDraftSave() {
        if (draftTimer) {
            clearTimeout(draftTimer);
            draftTimer = null;
        }
        if (!dirty) return;
        dirty = false;
        const wf = getWorkflowId();
        const body = {
            workflow: wf,
            mode: String(state.mode || "Replacement"),
            values: buildDraftValues(state, getPrompt()),
        };
        draftStatusEl.textContent = "Autosave: saving…";
        try {
            const res = await apiCall("/drafts", { method: "POST", body });
            if (res.ok) {
                draftStatusEl.textContent = "Autosave: saved";
                draftPill.textContent = "Draft saved";
            } else {
                draftStatusEl.textContent = res.error?.message || "Autosave skipped";
            }
        } catch (_e) {
            draftStatusEl.textContent = "Autosave offline";
        }
    }

    function scheduleDraftSave() {
        dirty = true;
        draftPill.textContent = "Unsaved…";
        if (draftTimer) clearTimeout(draftTimer);
        draftTimer = setTimeout(() => {
            draftTimer = null;
            flushDraftSave();
        }, 1000);
    }

    async function loadDraftForMode(mode, older = 0) {
        const q = new URLSearchParams({
            workflow: getWorkflowId(),
            mode: String(mode || state.mode || "Replacement"),
        });
        if (older > 0) q.set("older", String(older));
        try {
            const res = await apiCall(`/drafts?${q.toString()}`);
            if (!res.ok || !res.draft?.values) {
                if (older > 0) onStatus?.(`No older draft (-${older}) found`, "warn");
                return false;
            }
            const { next } = mergePresetValues(state, res.draft.values);
            if (typeof res.draft.values.prompt === "string") next.last_prompt = res.draft.values.prompt;
            applyStatePatch?.(next, { fromDraft: true });
            dirty = false;
            draftPill.textContent = older > 0 ? `Loaded draft -${older}` : "Draft loaded";
            closeMenus();
            return true;
        } catch (_e) {
            return false;
        }
    }

    btnExportDraft.onclick = async () => {
        const res = await apiCall("/drafts/file", {
            method: "POST",
            body: {
                mode: String(state.mode || "Replacement"),
                values: buildDraftValues(state, getPrompt()),
            },
        });
        if (!res.ok) { onError?.(res.error); return; }
        downloadTextFile(res.filename, res.content);
        closeMenus();
        onStatus?.(`Exported ${res.filename}`, "ok");
    };

    btnImportDraft.onclick = () => draftFileInp.click();
    draftFileInp.onchange = async () => {
        const file = draftFileInp.files?.[0];
        draftFileInp.value = "";
        if (!file) return;
        try {
            const content = await file.text();
            const res = await apiCall("/drafts/load", { method: "POST", body: { content } });
            if (!res.ok) { onError?.(res.error); return; }
            const { next } = mergePresetValues(state, { ...(res.values || {}), ...(res.mode ? { mode: res.mode } : {}) });
            if (typeof res.values?.prompt === "string") next.last_prompt = res.values.prompt;
            applyStatePatch?.(next, { fromDraft: true });
            scheduleDraftSave();
            closeMenus();
            const noteMsg = Array.isArray(res.notes) && res.notes.length ? ` (${res.notes.join("; ")})` : "";
            onStatus?.(`Loaded draft file${noteMsg}`, "ok");
        } catch (err) {
            onError?.({ message: `Could not read draft file: ${err?.message || err}` });
        }
    };

    function destroy() {
        if (draftTimer) {
            clearTimeout(draftTimer);
            draftTimer = null;
        }
        closeMenus();
    }

    return {
        el: bar,
        closeMenus,
        loadPresets,
        scheduleDraftSave,
        flushDraftSave,
        loadDraftForMode,
        destroy,
    };
}
