/**
 * mmx_h3_writer_window.js — Floating H3 Prompt Writer studio window + openers (L9.693).
 *
 * Non-modal draggable/resizable floating window backed by /mmx/h3_writer/* routes.
 * Zero hex literals, zero px fonts < 11px, zero polling timers when closed, zero innerHTML for server data.
 * License: GPL-3.0 (ComfyUI-MiniMaxSuite)
 */
import { app, api } from "./shared.js";
import { ensureStyles } from "./c2c_ui/theme.js";
import {
    WRITER_ROUTE_PREFIX,
    WRITER_MODES,
    WRITER_PROVIDERS,
    WRITER_MEDIA_OPTIONS,
    WRITER_RATIOS,
    REF2VA_CLASSES,
    isLikelySecretKey,
    providerControlVisibility,
    promptWidgetsOfNode,
    collectPromptTargets,
    findExecIdForNode,
    findNodeByExecId,
    centerOnExecId,
    canQueuePartialExecution,
    parseApiResponse,
    buildRequestObject,
    applyPromptToTarget,
    copySettingsToWriterNode,
    restoreUndoSnapshot,
    applyWsEvent,
    saveWorkflowMeta,
    loadWorkflowMeta,
    extractKeyframeWarning,
    buildCopyValueMap,
} from "./mmx_h3_writer_core.js";

const STYLE_ID = "mmx-h3-writer-win-css";
const TOPBAR_BTN_ID = "mmx-h3-writer-topbar-btn";
const WIN_PREF_KEY = "mmx.h3_writer.window.v1";
const MODEL_PREF_KEY = "mmx.h3_writer.modelPrefs.v1";
const TARGET_CLASSES = new Set([
    "MiniMaxH3ReferenceToVideo",
    "MiniMaxH3_ImageAndReferenceToVideo",
    "MiniMaxH3_TaggedReferenceToVideo",
    "MiniMaxH3_H3PromptWriter",
    "CLIPTextEncode",
    "CLIPTextEncodeSDXL",
    "CLIPTextEncodeFlux",
]);

const CSS = `
.mmx-hw {
  position: fixed;
  z-index: 10020;
  display: flex;
  flex-direction: column;
  min-width: 720px;
  min-height: 460px;
  border-radius: 9px;
  background: var(--cu-ground);
  border: 1px solid var(--cu-edge-strong);
  color: var(--cu-ink);
  font-family: var(--cu-font-ui);
  font-size: 12px;
  line-height: 1.35;
  box-shadow: 0 12px 36px rgba(0, 0, 0, 0.55);
  overflow: hidden;
  box-sizing: border-box;
}
.mmx-hw--shaded {
  min-height: 0 !important;
  height: auto !important;
}
.mmx-hw__hdr {
  flex-shrink: 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 7px 10px;
  background: var(--cu-raised);
  border-bottom: 1px solid var(--cu-edge);
  cursor: move;
  user-select: none;
}
.mmx-hw__hdr-left, .mmx-hw__hdr-right {
  display: flex;
  align-items: center;
  gap: 6px;
  min-width: 0;
}
.mmx-hw__title {
  font-weight: 700;
  font-size: 12px;
  letter-spacing: 0.02em;
  white-space: nowrap;
}
.mmx-hw__btn {
  all: unset;
  box-sizing: border-box;
  cursor: pointer;
  padding: 3px 8px;
  border-radius: 5px;
  font-size: 11px;
  font-weight: 600;
  background: var(--cu-panel);
  border: 1px solid var(--cu-edge-strong);
  color: var(--cu-ink);
  white-space: nowrap;
}
.mmx-hw__btn:hover:not(:disabled) {
  border-color: var(--cu-accent);
  background: color-mix(in srgb, var(--cu-accent) 18%, var(--cu-panel));
}
.mmx-hw__btn:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}
.mmx-hw__btn--primary {
  border-color: var(--cu-accent);
  background: color-mix(in srgb, var(--cu-accent) 26%, var(--cu-panel));
}
.mmx-hw__btn--danger {
  border-color: var(--cu-danger);
  background: color-mix(in srgb, var(--cu-danger) 20%, var(--cu-panel));
  color: var(--cu-danger);
}
.mmx-hw__pill {
  padding: 2px 6px;
  border-radius: 4px;
  font-family: var(--cu-font-mono);
  font-size: 11px;
  background: var(--cu-sunken);
  border: 1px solid var(--cu-edge);
  color: var(--cu-ink-soft);
  white-space: nowrap;
}
.mmx-hw__pill[data-tone="ok"] { border-color: var(--cu-ok); color: var(--cu-ok); }
.mmx-hw__pill[data-tone="warn"] { border-color: var(--cu-warn); color: var(--cu-warn); }
.mmx-hw__pill[data-tone="danger"] { border-color: var(--cu-danger); color: var(--cu-danger); }
.mmx-hw__err {
  flex-shrink: 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 6px 10px;
  background: color-mix(in srgb, var(--cu-danger) 14%, var(--cu-ground));
  border-bottom: 1px solid var(--cu-danger);
  color: var(--cu-danger);
  font-size: 11px;
}
.mmx-hw__err-msg {
  flex: 1 1 auto;
  min-width: 0;
  word-break: break-word;
}
.mmx-hw__err-actions {
  display: flex;
  align-items: center;
  gap: 5px;
  flex-shrink: 0;
}
.mmx-hw__body {
  flex: 1 1 auto;
  min-height: 0;
  display: grid;
  grid-template-columns: 270px minmax(0, 1.35fr) 310px;
  gap: 8px;
  padding: 8px;
  overflow: hidden;
}
.mmx-hw__col {
  display: flex;
  flex-direction: column;
  gap: 7px;
  min-width: 0;
  min-height: 0;
  overflow-y: auto;
  padding: 7px;
  border-radius: 7px;
  background: var(--cu-sunken);
  border: 1px solid var(--cu-edge);
}
.mmx-hw__sec-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--cu-ink-soft);
}
.mmx-hw__row {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.mmx-hw__field {
  display: flex;
  flex-direction: column;
  gap: 3px;
  font-size: 11px;
  color: var(--cu-ink-soft);
}
.mmx-hw__input, .mmx-hw__select, .mmx-hw__textarea {
  box-sizing: border-box;
  width: 100%;
  padding: 4px 6px;
  border-radius: 5px;
  border: 1px solid var(--cu-edge-strong);
  background: var(--cu-panel);
  color: var(--cu-ink);
  font-family: var(--cu-font-ui);
  font-size: 11px;
}
.mmx-hw__textarea {
  resize: vertical;
  min-height: 64px;
  font-family: var(--cu-font-mono);
  line-height: 1.35;
}
.mmx-hw__textarea--prompt {
  flex: 1 1 auto;
  min-height: 150px;
}
.mmx-hw__ref {
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding: 6px;
  border-radius: 6px;
  background: var(--cu-ground);
  border: 1px solid var(--cu-edge);
}
.mmx-hw__ref-img {
  width: 100%;
  max-height: 120px;
  object-fit: contain;
  border-radius: 4px;
  background: var(--cu-panel);
  cursor: pointer;
}
.mmx-hw__ref-img--zoom {
  max-height: 360px;
}
.mmx-hw__note {
  padding: 4px 6px;
  border-radius: 5px;
  background: color-mix(in srgb, var(--cu-warn) 12%, var(--cu-ground));
  border-left: 2px solid var(--cu-warn);
  color: var(--cu-warn);
  font-size: 11px;
}
.mmx-hw__tabs {
  display: flex;
  gap: 4px;
}
.mmx-hw__tab {
  all: unset;
  cursor: pointer;
  padding: 3px 8px;
  border-radius: 5px;
  font-size: 11px;
  font-weight: 600;
  background: var(--cu-panel);
  border: 1px solid var(--cu-edge);
  color: var(--cu-ink-soft);
}
.mmx-hw__tab[aria-selected="true"] {
  border-color: var(--cu-accent);
  color: var(--cu-ink);
  background: color-mix(in srgb, var(--cu-accent) 18%, var(--cu-panel));
}
.mmx-hw__mcard {
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding: 5px 6px;
  border-radius: 5px;
  background: var(--cu-ground);
  border: 1px solid var(--cu-edge);
  font-size: 11px;
}
.mmx-hw__mcard--pick {
  cursor: pointer;
}
.mmx-hw__mcard--pick:hover {
  border-color: var(--cu-accent);
}
.mmx-hw__mcard[data-selected="true"] {
  border-color: var(--cu-accent);
  background: color-mix(in srgb, var(--cu-accent) 14%, var(--cu-ground));
}
.mmx-hw__resize {
  position: absolute;
  right: 2px;
  bottom: 2px;
  width: 14px;
  height: 14px;
  cursor: nwse-resize;
  border-right: 2px solid var(--cu-edge-strong);
  border-bottom: 2px solid var(--cu-edge-strong);
}
.mmx-hw-topbar-btn {
  box-sizing: border-box;
  display: inline-flex;
  align-items: center;
  align-self: center;
  height: 28px;
  cursor: pointer;
  padding: 4px 9px;
  margin: 0 4px;
  border-radius: 6px;
  border: 1px solid var(--cu-edge-strong);
  background: var(--cu-panel);
  color: var(--cu-ink);
  font-family: var(--cu-font-ui);
  font-size: 11px;
  font-weight: 600;
  line-height: 1.2;
  white-space: nowrap;
}
.mmx-hw-topbar-btn:hover {
  border-color: var(--cu-accent);
  background: color-mix(in srgb, var(--cu-accent) 18%, var(--cu-panel));
}
.mmx-hw-topbar-btn[data-open="true"] {
  border-color: var(--cu-accent);
  background: color-mix(in srgb, var(--cu-accent) 26%, var(--cu-panel));
}
`;

function ensureWinStyles() {
    ensureStyles();
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = CSS;
    document.head.appendChild(s);
}

function loadWinPrefs() {
    try {
        const raw = localStorage.getItem(WIN_PREF_KEY);
        if (!raw) return null;
        const d = JSON.parse(raw);
        return d && typeof d === "object" ? d : null;
    } catch (_e) { return null; }
}

function saveWinPrefs(rect) {
    try { localStorage.setItem(WIN_PREF_KEY, JSON.stringify(rect)); } catch (_e) { /* ignore */ }
}

function loadModelPrefs() {
    try {
        const raw = localStorage.getItem(MODEL_PREF_KEY);
        if (!raw) return null;
        const d = JSON.parse(raw);
        return d && typeof d === "object" ? d : null;
    } catch (_e) { return null; }
}

function saveModelPrefs(state) {
    try {
        localStorage.setItem(MODEL_PREF_KEY, JSON.stringify({
            provider: String(state?.provider || "ollama"),
            model: String(state?.model || ""),
            base_url: String(state?.base_url || ""),
        }));
    } catch (_e) { /* ignore */ }
}

function clampRect(r) {
    const vw = window.innerWidth || 1280;
    const vh = window.innerHeight || 800;
    const w = Math.max(Math.min(720, vw - 16), Math.min(vw - 16, Math.round(r?.w || Math.min(1120, vw * 0.86))));
    const h = Math.max(Math.min(460, vh - 16), Math.min(vh - 16, Math.round(r?.h || Math.min(720, vh * 0.82))));
    const x = Math.max(8, Math.min(vw - w - 8, Math.round(r?.x ?? (vw - w) / 2)));
    const y = Math.max(8, Math.min(vh - Math.min(h, 48) - 8, Math.round(r?.y ?? (vh - h) / 2)));
    return { x, y, w, h };
}

async function apiCall(path, { method = "GET", body = null } = {}) {
    const opts = { method, cache: "no-store" };
    if (body !== null) {
        opts.headers = { "Content-Type": "application/json" };
        opts.body = JSON.stringify(body);
    }
    const resp = await api.fetchApi(`${WRITER_ROUTE_PREFIX}${path}`, opts);
    const raw = await resp.text().catch(() => "");
    return parseApiResponse(resp, raw);
}

let activeWindow = null;

function setTopbarOpenState(isOpen) {
    const btn = typeof document !== "undefined" ? document.getElementById(TOPBAR_BTN_ID) : null;
    if (btn) btn.dataset.open = isOpen ? "true" : "false";
}

export function toggleH3WriterWindow(opts = {}) {
    if (activeWindow && !opts.targetNode && !opts.writerNode) {
        activeWindow.close();
        return null;
    }
    return openH3WriterWindow(opts);
}

export function openH3WriterWindow({ targetNode = null, targetWidget = "", writerNode = null } = {}) {
    ensureWinStyles();
    if (activeWindow) {
        activeWindow.focusWith({ targetNode, targetWidget, writerNode });
        return activeWindow;
    }

    const win = document.createElement("div");
    win.className = "mmx-hw";
    win.tabIndex = -1;
    let rect = clampRect(loadWinPrefs());
    let shaded = false;
    let maximized = false;
    let preMaxRect = null;

    const applyRect = () => {
        if (maximized) {
            win.style.left = "8px";
            win.style.top = "8px";
            win.style.width = `${Math.max(720, (window.innerWidth || 1280) - 16)}px`;
            win.style.height = shaded ? "auto" : `${Math.max(460, (window.innerHeight || 800) - 16)}px`;
        } else {
            rect = clampRect(rect);
            win.style.left = `${rect.x}px`;
            win.style.top = `${rect.y}px`;
            win.style.width = `${rect.w}px`;
            win.style.height = shaded ? "auto" : `${rect.h}px`;
        }
    };
    applyRect();

    const state = {
        epoch: "",
        supports_partial_execution: false,
        targets: [],
        serverTargets: [],
        target_id: "",
        target_widget: "",
        ref_source_id: "",
        usingDefaultSize: false,
        defaultSizeTarget: null,
        copyMap: null,
        target: null,
        capture_id: "",
        refs: [],
        keyframe_error: "",
        video_samples: 12,
        brief: "",
        mode: "Replacement",
        video_role: "auto",
        trigger_line: "",
        negative: "",
        provider: "ollama",
        model: "",
        base_url: "",
        api_key_env: "",
        media: "no_audio",
        seconds: "",
        ratio: "",
        vram_gb: "",
        options: {
            temperature: 0.7,
            max_tokens: 2048,
            seed: 0,
            timeout_s: 180,
            retries: 1,
            repair: true,
            unload_after: true,
            free_vram_first: true,
        },
        job: null,
        last_prompt: "",
        last_negative: "",
        audit: null,
        repaired: false,
        usage: null,
        dynamic_box_note: "",
        prompt_for_dynamic_box: "",
        modelsData: null,
        assembleData: null,
        held: [],
        undo: null,
        error: null,
        lastAction: null,
        stopRequestedDuringQueue: false,
        rightTab: "models",
    };

    const mPrefs = loadModelPrefs();
    if (mPrefs) {
        if (mPrefs.provider) state.provider = mPrefs.provider;
        if (mPrefs.model) state.model = mPrefs.model;
        if (mPrefs.base_url) state.base_url = mPrefs.base_url;
    }

    const meta = loadWorkflowMeta(app.rootGraph || app.graph);
    if (meta) {
        if (meta.brief) state.brief = meta.brief;
        if (meta.video_role) state.video_role = meta.video_role;
        if (meta.trigger_line) state.trigger_line = meta.trigger_line;
        if (meta.mode) state.mode = meta.mode;
        if (meta.last_prompt) state.last_prompt = meta.last_prompt;
        if (meta.last_negative) state.last_negative = meta.last_negative;
        if (meta.target_id) state.target_id = meta.target_id;
        if (meta.target_widget) state.target_widget = meta.target_widget;
    }

    let pollTimer = null;
    const clearPoll = () => {
        if (pollTimer) {
            clearTimeout(pollTimer);
            pollTimer = null;
        }
    };

    // Header
    const hdr = document.createElement("div");
    hdr.className = "mmx-hw__hdr";
    const hdrLeft = document.createElement("div");
    hdrLeft.className = "mmx-hw__hdr-left";
    const titleEl = document.createElement("span");
    titleEl.className = "mmx-hw__title";
    titleEl.textContent = "H3 Prompt Writer";
    const targetSel = document.createElement("select");
    targetSel.className = "mmx-hw__select";
    targetSel.style.width = "190px";
    const btnPull = document.createElement("button");
    btnPull.type = "button";
    btnPull.className = "mmx-hw__btn";
    btnPull.textContent = "Pull from workflow";
    const queuePill = document.createElement("span");
    queuePill.className = "mmx-hw__pill";
    queuePill.textContent = "idle";
    hdrLeft.append(titleEl, targetSel, btnPull, queuePill);

    const hdrRight = document.createElement("div");
    hdrRight.className = "mmx-hw__hdr-right";
    const heldPill = document.createElement("span");
    heldPill.className = "mmx-hw__pill";
    heldPill.style.display = "none";
    const btnUnload = document.createElement("button");
    btnUnload.type = "button";
    btnUnload.className = "mmx-hw__btn";
    btnUnload.textContent = "Unload";
    btnUnload.style.display = "none";
    const btnShade = document.createElement("button");
    btnShade.type = "button";
    btnShade.className = "mmx-hw__btn";
    btnShade.textContent = "Shade";
    const btnMax = document.createElement("button");
    btnMax.type = "button";
    btnMax.className = "mmx-hw__btn";
    btnMax.textContent = "Max";
    const btnClose = document.createElement("button");
    btnClose.type = "button";
    btnClose.className = "mmx-hw__btn";
    btnClose.textContent = "Close";
    hdrRight.append(heldPill, btnUnload, btnShade, btnMax, btnClose);
    hdr.append(hdrLeft, hdrRight);

    // Error / fix banner
    const errBar = document.createElement("div");
    errBar.className = "mmx-hw__err";
    errBar.style.display = "none";
    const errMsg = document.createElement("span");
    errMsg.className = "mmx-hw__err-msg";
    const errActions = document.createElement("div");
    errActions.className = "mmx-hw__err-actions";
    errBar.append(errMsg, errActions);

    // 3-column body
    const body = document.createElement("div");
    body.className = "mmx-hw__body";

    const colLeft = document.createElement("div");
    colLeft.className = "mmx-hw__col";
    const colMid = document.createElement("div");
    colMid.className = "mmx-hw__col";
    const colRight = document.createElement("div");
    colRight.className = "mmx-hw__col";
    body.append(colLeft, colMid, colRight);

    const resizeHandle = document.createElement("div");
    resizeHandle.className = "mmx-hw__resize";

    win.append(hdr, errBar, body, resizeHandle);
    win.addEventListener("pointerdown", (e) => { e.stopPropagation(); });
    win.addEventListener("keydown", (e) => {
        if (e.key === "Escape") {
            e.preventDefault();
            e.stopPropagation();
            close();
            return;
        }
        // Prevent graph shortcuts (e.g. Delete/Backspace) while typing inside the window
        e.stopPropagation();
    });

    // Dragging & resizing
    hdr.addEventListener("pointerdown", (e) => {
        if (e.target.closest("button,select,input")) return;
        if (maximized) return;
        const startX = e.clientX;
        const startY = e.clientY;
        const origX = rect.x;
        const origY = rect.y;
        const onMove = (ev) => {
            rect = clampRect({ ...rect, x: origX + (ev.clientX - startX), y: origY + (ev.clientY - startY) });
            applyRect();
        };
        const onUp = () => {
            window.removeEventListener("pointermove", onMove);
            window.removeEventListener("pointerup", onUp);
            saveWinPrefs(rect);
        };
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
    });

    resizeHandle.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        if (maximized || shaded) return;
        const startX = e.clientX;
        const startY = e.clientY;
        const origW = rect.w;
        const origH = rect.h;
        const onMove = (ev) => {
            rect = clampRect({ ...rect, w: origW + (ev.clientX - startX), h: origH + (ev.clientY - startY) });
            applyRect();
        };
        const onUp = () => {
            window.removeEventListener("pointermove", onMove);
            window.removeEventListener("pointerup", onUp);
            saveWinPrefs(rect);
        };
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
    });

    btnShade.onclick = () => {
        shaded = !shaded;
        body.style.display = shaded ? "none" : "grid";
        win.classList.toggle("mmx-hw--shaded", shaded);
        btnShade.textContent = shaded ? "Unshade" : "Shade";
        applyRect();
    };
    btnMax.onclick = () => {
        maximized = !maximized;
        if (maximized) preMaxRect = { ...rect };
        else if (preMaxRect) rect = preMaxRect;
        btnMax.textContent = maximized ? "Restore" : "Max";
        applyRect();
    };

    // Left column elements
    const leftHdr = document.createElement("div");
    leftHdr.className = "mmx-hw__sec-hdr";
    const leftTitle = document.createElement("span");
    leftTitle.textContent = "References";
    const samplesWrap = document.createElement("label");
    samplesWrap.className = "mmx-hw__row";
    samplesWrap.textContent = "Samples ";
    const samplesInp = document.createElement("input");
    samplesInp.type = "number";
    samplesInp.min = "2";
    samplesInp.max = "24";
    samplesInp.className = "mmx-hw__input";
    samplesInp.style.width = "52px";
    samplesInp.value = String(state.video_samples);
    samplesInp.onchange = () => {
        state.video_samples = Math.max(2, Math.min(24, Math.round(Number(samplesInp.value) || 12)));
        samplesInp.value = String(state.video_samples);
    };
    samplesWrap.appendChild(samplesInp);
    leftHdr.append(leftTitle, samplesWrap);

    const shotInfo = document.createElement("div");
    shotInfo.className = "mmx-hw__pill";
    shotInfo.style.whiteSpace = "normal";
    shotInfo.textContent = "Click Pull from workflow to read Ref2VA.";

    const prepRow = document.createElement("div");
    prepRow.className = "mmx-hw__row";
    const btnPrep = document.createElement("button");
    btnPrep.type = "button";
    btnPrep.className = "mmx-hw__btn mmx-hw__btn--primary";
    btnPrep.textContent = "Prepare references";
    const btnPrepCancel = document.createElement("button");
    btnPrepCancel.type = "button";
    btnPrepCancel.className = "mmx-hw__btn mmx-hw__btn--danger";
    btnPrepCancel.textContent = "Cancel prep";
    btnPrepCancel.style.display = "none";
    prepRow.append(btnPrep, btnPrepCancel);

    const kfWarn = document.createElement("div");
    kfWarn.className = "mmx-hw__note";
    kfWarn.style.display = "none";

    const refsList = document.createElement("div");
    refsList.style.display = "flex";
    refsList.style.flexDirection = "column";
    refsList.style.gap = "6px";
    colLeft.append(leftHdr, shotInfo, prepRow, kfWarn, refsList);

    // Middle column elements
    const midTop = document.createElement("div");
    midTop.className = "mmx-hw__row";
    const modeSel = document.createElement("select");
    modeSel.className = "mmx-hw__select";
    modeSel.style.width = "130px";
    for (const m of WRITER_MODES) {
        const opt = document.createElement("option");
        opt.value = m;
        opt.textContent = m;
        modeSel.appendChild(opt);
    }
    modeSel.value = state.mode;
    modeSel.onchange = () => { state.mode = modeSel.value; persistMeta(); };

    const trigInp = document.createElement("input");
    trigInp.type = "text";
    trigInp.className = "mmx-hw__input";
    trigInp.style.flex = "1 1 120px";
    trigInp.placeholder = "trigger_line (e.g. FaceSwap)";
    trigInp.value = state.trigger_line;
    trigInp.oninput = () => { state.trigger_line = trigInp.value; persistMeta(); };
    midTop.append(modeSel, trigInp);

    const briefFld = document.createElement("label");
    briefFld.className = "mmx-hw__field";
    briefFld.textContent = "Brief";
    const briefTa = document.createElement("textarea");
    briefTa.className = "mmx-hw__textarea";
    briefTa.placeholder = "Describe the edit, e.g. Give the man the simian mouth of <Picture 1>.";
    briefTa.value = state.brief;
    briefTa.oninput = () => { state.brief = briefTa.value; persistMeta(); };
    briefFld.appendChild(briefTa);

    const negDetails = document.createElement("details");
    const negSum = document.createElement("summary");
    negSum.style.cursor = "pointer";
    negSum.style.fontSize = "11px";
    negSum.style.color = "var(--cu-ink-soft)";
    negSum.textContent = "Negative prompt (optional)";
    const negTa = document.createElement("textarea");
    negTa.className = "mmx-hw__textarea";
    negTa.style.minHeight = "44px";
    negTa.value = state.negative;
    negTa.oninput = () => { state.negative = negTa.value; };
    negDetails.append(negSum, negTa);

    const actionRow = document.createElement("div");
    actionRow.className = "mmx-hw__row";
    const btnWrite = document.createElement("button");
    btnWrite.type = "button";
    btnWrite.className = "mmx-hw__btn mmx-hw__btn--primary";
    btnWrite.textContent = "Write";
    const btnStop = document.createElement("button");
    btnStop.type = "button";
    btnStop.className = "mmx-hw__btn mmx-hw__btn--danger";
    btnStop.textContent = "Stop";
    btnStop.style.display = "none";
    const btnSee = document.createElement("button");
    btnSee.type = "button";
    btnSee.className = "mmx-hw__btn";
    btnSee.textContent = "What model sees";
    const draftPill = document.createElement("span");
    draftPill.className = "mmx-hw__pill";
    draftPill.style.display = "none";
    actionRow.append(btnWrite, btnStop, btnSee, draftPill);

    const promptTa = document.createElement("textarea");
    promptTa.className = "mmx-hw__textarea mmx-hw__textarea--prompt";
    promptTa.placeholder = "Generated prompt streams here...";
    promptTa.value = state.last_prompt;
    const syncApplyButtons = () => {
        const empty = !promptTa.value.trim();
        btnApply.disabled = empty;
        btnCopyP.disabled = empty;
    };
    promptTa.oninput = () => { state.last_prompt = promptTa.value; syncApplyButtons(); persistMeta(); };

    const auditStrip = document.createElement("div");
    auditStrip.className = "mmx-hw__row";
    const dynNote = document.createElement("div");
    dynNote.className = "mmx-hw__note";
    dynNote.style.display = "none";

    const refineRow = document.createElement("div");
    refineRow.className = "mmx-hw__row";
    const refineInp = document.createElement("input");
    refineInp.type = "text";
    refineInp.className = "mmx-hw__input";
    refineInp.style.flex = "1 1 160px";
    refineInp.placeholder = "Refine instruction (e.g. Make the lips darker.)";
    const btnRefine = document.createElement("button");
    btnRefine.type = "button";
    btnRefine.className = "mmx-hw__btn";
    btnRefine.textContent = "Refine";
    refineRow.append(refineInp, btnRefine);

    const applyRow = document.createElement("div");
    applyRow.className = "mmx-hw__row";
    const btnApply = document.createElement("button");
    btnApply.type = "button";
    btnApply.className = "mmx-hw__btn mmx-hw__btn--primary";
    btnApply.textContent = "Apply";
    const btnUndo = document.createElement("button");
    btnUndo.type = "button";
    btnUndo.className = "mmx-hw__btn";
    btnUndo.textContent = "Undo";
    btnUndo.disabled = true;
    const btnCopyP = document.createElement("button");
    btnCopyP.type = "button";
    btnCopyP.className = "mmx-hw__btn";
    btnCopyP.textContent = "Copy Prompt";
    const btnCopyN = document.createElement("button");
    btnCopyN.type = "button";
    btnCopyN.className = "mmx-hw__btn";
    btnCopyN.textContent = "Copy Negative";
    const applyStatus = document.createElement("span");
    applyStatus.className = "mmx-hw__pill";
    applyStatus.style.display = "none";
    applyRow.append(btnApply, btnUndo, btnCopyP, btnCopyN, applyStatus);
    syncApplyButtons();

    colMid.append(midTop, briefFld, negDetails, actionRow, promptTa, auditStrip, dynNote, refineRow, applyRow);

    // Right column: tabs + privacy pill
    const rightHdr = document.createElement("div");
    rightHdr.className = "mmx-hw__row";
    rightHdr.style.justifyContent = "space-between";
    const tabs = document.createElement("div");
    tabs.className = "mmx-hw__tabs";
    const tabModels = document.createElement("button");
    tabModels.type = "button";
    tabModels.className = "mmx-hw__tab";
    tabModels.textContent = "Models & GPU";
    const tabSees = document.createElement("button");
    tabSees.type = "button";
    tabSees.className = "mmx-hw__tab";
    tabSees.textContent = "What model sees";
    tabs.append(tabModels, tabSees);
    const privacyPill = document.createElement("span");
    privacyPill.className = "mmx-hw__pill";
    privacyPill.textContent = "Local only";
    rightHdr.append(tabs, privacyPill);

    const modelsPane = document.createElement("div");
    modelsPane.style.display = "flex";
    modelsPane.style.flexDirection = "column";
    modelsPane.style.gap = "6px";

    const seesPane = document.createElement("div");
    seesPane.style.display = "none";
    seesPane.style.flexDirection = "column";
    seesPane.style.gap = "6px";

    colRight.append(rightHdr, modelsPane, seesPane);

    // Models pane controls
    const provSel = document.createElement("select");
    provSel.className = "mmx-hw__select";
    for (const p of WRITER_PROVIDERS) {
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = p.label;
        provSel.appendChild(opt);
    }
    provSel.value = state.provider;
    provSel.onchange = () => {
        state.provider = provSel.value;
        saveModelPrefs(state);
        syncRelevantControls();
    };

    const modelInp = document.createElement("input");
    modelInp.type = "text";
    modelInp.className = "mmx-hw__input";
    modelInp.placeholder = "model (blank = server default)";
    modelInp.value = state.model;
    modelInp.oninput = () => { state.model = modelInp.value.trim(); saveModelPrefs(state); };

    const baseInp = document.createElement("input");
    baseInp.type = "text";
    baseInp.className = "mmx-hw__input";
    baseInp.placeholder = "base_url (blank = default)";
    baseInp.value = state.base_url;
    baseInp.oninput = () => { state.base_url = baseInp.value.trim(); saveModelPrefs(state); };

    const keyEnvInp = document.createElement("input");
    keyEnvInp.type = "text";
    keyEnvInp.className = "mmx-hw__input";
    keyEnvInp.placeholder = "api_key_env (env var NAME only, e.g. OPENAI_API_KEY)";
    keyEnvInp.value = state.api_key_env;
    keyEnvInp.oninput = () => {
        const val = keyEnvInp.value.trim();
        if (val && isLikelySecretKey(val)) {
            keyEnvInp.value = "";
            state.api_key_env = "";
            setError({
                message: "Enter only the environment variable NAME (e.g. OPENAI_API_KEY), never paste the secret API key.",
                fix: { action: "none", label: "" },
            });
            return;
        }
        state.api_key_env = val;
    };

    const mediaSel = document.createElement("select");
    mediaSel.className = "mmx-hw__select";
    for (const m of WRITER_MEDIA_OPTIONS) {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = m.label;
        mediaSel.appendChild(opt);
    }
    mediaSel.value = state.media;
    mediaSel.onchange = () => { state.media = mediaSel.value; };

    const vramRow = document.createElement("div");
    vramRow.className = "mmx-hw__row";
    const vramInp = document.createElement("input");
    vramInp.type = "number";
    vramInp.step = "0.5";
    vramInp.className = "mmx-hw__input";
    vramInp.style.width = "88px";
    vramInp.placeholder = "VRAM GB";
    vramInp.value = state.vram_gb;
    vramInp.onchange = () => { state.vram_gb = vramInp.value.trim(); fetchModels(); };
    const btnRefreshModels = document.createElement("button");
    btnRefreshModels.type = "button";
    btnRefreshModels.className = "mmx-hw__btn";
    btnRefreshModels.textContent = "Refresh GPU/Models";
    btnRefreshModels.onclick = () => fetchModels();
    vramRow.append(vramInp, btnRefreshModels);

    const gpuSummary = document.createElement("div");
    gpuSummary.className = "mmx-hw__mcard";
    const modelsList = document.createElement("div");
    modelsList.style.display = "flex";
    modelsList.style.flexDirection = "column";
    modelsList.style.gap = "4px";

    const optsDetails = document.createElement("details");
    const optsSum = document.createElement("summary");
    optsSum.style.cursor = "pointer";
    optsSum.style.fontSize = "11px";
    optsSum.style.color = "var(--cu-ink-soft)";
    optsSum.textContent = "Options (temperature, tokens, unload)";
    const optsBox = document.createElement("div");
    optsBox.style.display = "grid";
    optsBox.style.gridTemplateColumns = "1fr 1fr";
    optsBox.style.gap = "4px";
    optsBox.style.paddingTop = "4px";
    const mkNumOpt = (label, key, min, max, step) => {
        const w = document.createElement("label");
        w.className = "mmx-hw__field";
        w.textContent = label;
        const i = document.createElement("input");
        i.type = "number";
        i.min = String(min);
        i.max = String(max);
        i.step = String(step);
        i.className = "mmx-hw__input";
        i.value = String(state.options[key]);
        i.onchange = () => { state.options[key] = Number(i.value); };
        w.appendChild(i);
        optsBox.appendChild(w);
        return i;
    };
    const tempInp = mkNumOpt("Temperature", "temperature", 0, 2, 0.05);
    mkNumOpt("Max tokens", "max_tokens", 256, 16384, 128);
    mkNumOpt("Seed", "seed", 0, 2147483647, 1);
    mkNumOpt("Timeout (s)", "timeout_s", 5, 1800, 5);
    const mkChkOpt = (label, key) => {
        const w = document.createElement("label");
        w.className = "mmx-hw__row";
        w.style.fontSize = "11px";
        const c = document.createElement("input");
        c.type = "checkbox";
        c.checked = Boolean(state.options[key]);
        c.onchange = () => { state.options[key] = c.checked; };
        w.append(c, document.createTextNode(label));
        optsBox.appendChild(w);
    };
    mkChkOpt("Repair", "repair");
    mkChkOpt("Unload after", "unload_after");
    mkChkOpt("Free VRAM first", "free_vram_first");
    optsDetails.append(optsSum, optsBox);

    modelsPane.append(provSel, modelInp, baseInp, keyEnvInp, mediaSel, vramRow, gpuSummary, modelsList, optsDetails);

    function syncRelevantControls() {
        const vis = providerControlVisibility(state.provider);
        modelInp.style.display = vis.showModel ? "" : "none";
        baseInp.style.display = vis.showBaseUrl ? "" : "none";
        keyEnvInp.style.display = vis.showApiKeyEnv ? "" : "none";
        mediaSel.style.display = vis.showMedia ? "" : "none";
        vramRow.style.display = vis.showLocalGpu ? "flex" : "none";
        gpuSummary.style.display = vis.showLocalGpu ? "" : "none";
        modelsList.style.display = vis.showLocalGpu ? "flex" : "none";
        optsDetails.style.display = vis.showSamplingOpts ? "" : "none";
    }
    syncRelevantControls();

    function persistMeta() {
        saveWorkflowMeta(app.rootGraph || app.graph, state);
    }

    function setError(errObj, retryFn = null) {
        state.error = errObj || null;
        state.lastAction = retryFn;
        renderError();
    }

    function renderError() {
        errActions.textContent = "";
        if (!state.error) {
            errBar.style.display = "none";
            return;
        }
        errBar.style.display = "flex";
        errMsg.textContent = String(state.error.message || "Error");
        const fix = state.error.fix;
        if (!fix || fix.action === "none") return;

        if (fix.action === "pick_role" && Array.isArray(fix.choices)) {
            for (const ch of fix.choices) {
                const b = document.createElement("button");
                b.type = "button";
                b.className = "mmx-hw__btn";
                b.textContent = ch === "lip_guide" ? "Lip guide (mouth drawn)" : "Plain source plate";
                b.onclick = () => {
                    state.video_role = ch;
                    persistMeta();
                    setError(null);
                    if (state.lastAction) state.lastAction();
                };
                errActions.appendChild(b);
            }
            return;
        }

        if (fix.action === "pick_target" && Array.isArray(fix.targets)) {
            for (const t of fix.targets.slice(0, 4)) {
                const b = document.createElement("button");
                b.type = "button";
                b.className = "mmx-hw__btn";
                b.textContent = `${t.title || t.class} [${t.id}]`;
                b.onclick = () => {
                    state.ref_source_id = t.id;
                    if (!state.target_id) state.target_id = t.id;
                    setError(null);
                    pullFromWorkflow();
                };
                errActions.appendChild(b);
            }
            return;
        }

        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "mmx-hw__btn";
        btn.textContent = fix.label || fix.action;
        btn.onclick = async () => {
            if (fix.action === "prepare") {
                setError(null);
                await pullFromWorkflow(true);
            } else if (fix.action === "pick_model") {
                state.rightTab = "models";
                renderTabs();
                modelInp.focus();
            } else if (fix.action === "show_node") {
                centerOnExecId(app, fix.node_id || fix.node_ids?.[0]);
            } else if (fix.action === "cancel_job") {
                const jid = fix.job_id || state.job?.job_id;
                if (jid) await apiCall(`/job/${encodeURIComponent(jid)}/cancel`, { method: "POST", body: {} });
                setError(null);
                await refreshStatus();
            } else if (fix.action === "consent") {
                const host = fix.host || "";
                setError(null);
                if (state.lastAction) await state.lastAction(host);
            } else if (fix.action === "start_ollama" || fix.action === "retry") {
                setError(null);
                if (state.lastAction) await state.lastAction();
            }
        };
        errActions.appendChild(btn);
    }

    function renderTabs() {
        const isModels = state.rightTab === "models";
        tabModels.setAttribute("aria-selected", String(isModels));
        tabSees.setAttribute("aria-selected", String(!isModels));
        modelsPane.style.display = isModels ? "flex" : "none";
        seesPane.style.display = isModels ? "none" : "flex";
    }
    tabModels.onclick = () => { state.rightTab = "models"; renderTabs(); };
    tabSees.onclick = () => { state.rightTab = "sees"; renderTabs(); };
    renderTabs();

    function targetKey(t) {
        return `${t.id}::${t.widgetName || "prompt"}`;
    }

    function refreshGraphTargets() {
        const root = app.rootGraph || app.graph;
        const local = collectPromptTargets(root);
        const byId = new Map((state.serverTargets || []).map((st) => [String(st.id), st]));
        const merged = local.map((t) => {
            const st = byId.get(String(t.id));
            return st ? { ...st, ...t, prompt: st.prompt ?? t.prompt, supported: st.supported } : t;
        });
        for (const st of (state.serverTargets || [])) {
            if (!merged.some((t) => String(t.id) === String(st.id))) {
                merged.push({
                    ...st,
                    widgetName: "prompt",
                    isRef2VA: REF2VA_CLASSES.has(st.class),
                    label: `${st.title || st.class} [${st.id}].prompt`,
                });
            }
        }
        state.targets = merged;
        let active = merged.find(
            (t) => String(t.id) === String(state.target_id)
                && (!state.target_widget || t.widgetName === state.target_widget),
        );
        if (!active && state.target_id) {
            active = merged.find((t) => String(t.id) === String(state.target_id)) || null;
        }
        if (!active && merged.length) {
            active = merged[0];
        }
        if (active) {
            state.target_id = active.id;
            state.target_widget = active.widgetName || "prompt";
            state.target = active;
        } else {
            state.target = null;
        }
        const firstRef = merged.find((t) => t.isRef2VA) || null;
        state.ref_source_id = active?.isRef2VA ? active.id : (firstRef ? firstRef.id : "");
    }

    function updateApplyLabel() {
        const t = state.target;
        if (!t) {
            btnApply.textContent = "Apply";
            return;
        }
        const shortTitle = String(t.title || t.class || t.id).slice(0, 22);
        btnApply.textContent = `Apply to ${shortTitle}.${t.widgetName || "prompt"}`;
    }

    function renderTargets() {
        targetSel.textContent = "";
        if (!state.targets.length) {
            const o = document.createElement("option");
            o.value = "";
            o.textContent = "No prompt box in graph";
            targetSel.appendChild(o);
            targetSel.value = "";
            updateApplyLabel();
            return;
        }
        for (const t of state.targets) {
            const o = document.createElement("option");
            o.value = targetKey(t);
            o.textContent = t.label || `${t.title || t.class} [${t.id}].${t.widgetName || "prompt"}`;
            targetSel.appendChild(o);
        }
        if (state.target) targetSel.value = targetKey(state.target);
        updateApplyLabel();
    }
    targetSel.onchange = () => {
        const [tid, tw] = String(targetSel.value || "").split("::");
        state.target_id = tid || "";
        state.target_widget = tw || "";
        refreshGraphTargets();
        updateApplyLabel();
        persistMeta();
        pullFromWorkflow();
    };

    function renderRefs() {
        refsList.textContent = "";
        const t = state.target;
        if (state.usingDefaultSize && state.defaultSizeTarget) {
            const dt = state.defaultSizeTarget;
            const fStr = dt.length ? `${dt.length}f` : "124f";
            const sStr = dt.seconds ? ` / ${dt.seconds}s` : "";
            const whStr = dt.width && dt.height ? ` · ${dt.width}×${dt.height}` : "";
            const rStr = dt.ratio ? ` · ${dt.ratio}` : "";
            shotInfo.textContent = `No Ref2VA node — start defaults (${fStr}${sStr}${whStr}${rStr}), not read from workflow.`;
        } else if (t) {
            const fStr = t.length ? `Frames used by H3: 1-${t.length}` : "Frames: unknown";
            const sStr = t.seconds ? ` (${t.seconds}s)` : "";
            const whStr = t.width && t.height ? ` · ${t.width}×${t.height}` : "";
            const rStr = t.ratio ? ` · ${t.ratio}` : "";
            const lStr = Array.isArray(t.loras) && t.loras.length ? ` · LoRA: ${t.loras.join(", ")}` : "";
            shotInfo.textContent = `${fStr}${sStr}${whStr}${rStr}${lStr}`;
        }
        const anyNotReady = state.refs.some((r) => !r.ready);
        btnPrep.textContent = anyNotReady ? "Prepare references" : "Prepare again";
        if (state.keyframe_error) {
            kfWarn.style.display = "";
            kfWarn.textContent = `Keyframe warning (references ready): ${state.keyframe_error}`;
        } else {
            kfWarn.style.display = "none";
            kfWarn.textContent = "";
        }

        for (const r of state.refs) {
            const card = document.createElement("div");
            card.className = "mmx-hw__ref";
            const top = document.createElement("div");
            top.className = "mmx-hw__row";
            const tag = document.createElement("span");
            tag.className = "mmx-hw__pill";
            tag.textContent = r.tag || r.socket;
            const fromLbl = r.maybe_stale ? "out of date"
                : r.from === "file" ? "from file"
                : r.from === "last_run" ? "from last run"
                : r.ready ? "prepared now" : "needs run";
            const srcPill = document.createElement("span");
            srcPill.className = "mmx-hw__pill";
            srcPill.dataset.tone = r.maybe_stale ? "warn" : (r.ready ? "ok" : "");
            srcPill.textContent = fromLbl;
            top.append(tag, srcPill);
            card.appendChild(top);

            if (r.asset && r.ready && r.kind !== "audio") {
                const img = document.createElement("img");
                img.className = "mmx-hw__ref-img";
                img.alt = "";
                img.src = api.apiURL ? api.apiURL(r.asset) : r.asset;
                img.onclick = () => img.classList.toggle("mmx-hw__ref-img--zoom");
                card.appendChild(img);
            }
            const metaLine = document.createElement("div");
            metaLine.style.fontSize = "11px";
            metaLine.style.color = "var(--cu-ink-dim)";
            const dims = r.width && r.height ? `${r.width}×${r.height}` : "";
            const frames = r.used_frames ? ` · ${r.used_frames}/${r.total_frames}f` : "";
            metaLine.textContent = `${dims}${frames} · ${r.role || "unknown"}`;
            card.appendChild(metaLine);

            if (r.kind === "image") {
                const tip = document.createElement("div");
                tip.style.fontSize = "11px";
                tip.style.color = "var(--cu-ink-soft)";
                tip.textContent = "Tip: a closed-mouth reference picture keeps lip closures best.";
                card.appendChild(tip);
            }

            if (r.role_needed && state.video_role === "auto") {
                const ask = document.createElement("div");
                ask.className = "mmx-hw__note";
                ask.textContent = "Is a mouth drawn on this video, or is it the plain plate?";
                const brow = document.createElement("div");
                brow.className = "mmx-hw__row";
                const bLip = document.createElement("button");
                bLip.type = "button";
                bLip.className = "mmx-hw__btn";
                bLip.textContent = "Lip guide (drawn)";
                bLip.onclick = () => {
                    state.video_role = "lip_guide";
                    for (const vr of state.refs) {
                        if (vr.kind === "video") { vr.role = "lip_guide"; vr.role_needed = false; }
                    }
                    persistMeta();
                    renderRefs();
                };
                const bPlate = document.createElement("button");
                bPlate.type = "button";
                bPlate.className = "mmx-hw__btn";
                bPlate.textContent = "Plain source plate";
                bPlate.onclick = () => {
                    state.video_role = "source_plate";
                    for (const vr of state.refs) {
                        if (vr.kind === "video") { vr.role = "source_plate"; vr.role_needed = false; }
                    }
                    persistMeta();
                    renderRefs();
                };
                brow.append(bLip, bPlate);
                card.append(ask, brow);
            }
            refsList.appendChild(card);
        }
    }

    function renderModels() {
        const d = state.modelsData;
        gpuSummary.textContent = "";
        modelsList.textContent = "";
        if (!d) {
            gpuSummary.textContent = "Loading GPU and Ollama status...";
            return;
        }
        const gpus = Array.isArray(d.gpus) ? d.gpus : [];
        if (gpus.length) {
            const g = gpus[0];
            const l1 = document.createElement("div");
            l1.textContent = `${g.name}: ${g.free_now_gb} GB free now · ${g.free_after_release_gb} GB after release${g.estimate ? " (est.)" : ""}`;
            gpuSummary.appendChild(l1);
        }
        const l2 = document.createElement("div");
        l2.style.color = "var(--cu-ink-dim)";
        l2.textContent = d.free_gb === null
            ? (d.free_gb_from || "Enter VRAM GB manually")
            : `RAM free: ${d.ram_free_gb} GB · Ollama ${d.ollama?.reachable ? `v${d.ollama.version}` : (d.ollama?.error || "unreachable")}`;
        gpuSummary.appendChild(l2);

        if (d.recommended) {
            const rec = document.createElement("div");
            rec.className = "mmx-hw__mcard mmx-hw__mcard--pick";
            rec.dataset.selected = String(state.model === d.recommended.id);
            rec.textContent = `Recommended: ${d.recommended.id} (${d.recommended.why || d.recommended.fits})`;
            rec.onclick = () => { state.model = d.recommended.id; modelInp.value = state.model; renderModels(); };
            modelsList.appendChild(rec);
        }
        for (const m of (d.installed || [])) {
            const mc = document.createElement("div");
            mc.className = "mmx-hw__mcard mmx-hw__mcard--pick";
            mc.dataset.selected = String(state.model === m.id);
            mc.textContent = `${m.id} · ${m.size_gb} GB · fits: ${m.fits}${m.loaded ? " · loaded" : ""}`;
            mc.onclick = () => {
                state.model = m.id;
                modelInp.value = state.model;
                renderModels();
            };
            modelsList.appendChild(mc);
        }
        for (const s of (d.suggested || [])) {
            const sc = document.createElement("div");
            sc.className = "mmx-hw__mcard";
            const blocked = s.blocked ? ` · ${s.blocked}` : "";
            const txt = document.createElement("div");
            txt.textContent = `Suggested (not installed): ${s.label || s.id} · need ${s.need_gb} GB · dl ${s.download_gb} GB · ${s.licence}${blocked}`;
            sc.appendChild(txt);
            if (s.id) {
                const cpBtn = document.createElement("button");
                cpBtn.type = "button";
                cpBtn.className = "mmx-hw__btn";
                cpBtn.style.alignSelf = "flex-start";
                cpBtn.textContent = `Copy: ollama pull ${s.id}`;
                cpBtn.onclick = async () => {
                    try {
                        await navigator.clipboard.writeText(`ollama pull ${s.id}`);
                        cpBtn.textContent = "Copied!";
                        setTimeout(() => { cpBtn.textContent = `Copy: ollama pull ${s.id}`; }, 1200);
                    } catch (_e) { /* ignore */ }
                };
                sc.appendChild(cpBtn);
            }
            modelsList.appendChild(sc);
        }
        if (d.disk_note) {
            const dn = document.createElement("div");
            dn.style.fontSize = "11px";
            dn.style.color = "var(--cu-ink-dim)";
            dn.textContent = d.disk_note;
            modelsList.appendChild(dn);
        }
    }

    function renderSees() {
        seesPane.textContent = "";
        const d = state.assembleData;
        if (!d) {
            const p = document.createElement("div");
            p.className = "mmx-hw__mcard";
            p.textContent = "Click 'What model sees' to inspect the exact prompt, images, and token estimate.";
            seesPane.appendChild(p);
            return;
        }
        privacyPill.textContent = d.sends_outside ? `Sends outside -> ${d.sends_to}` : "Local only";
        privacyPill.dataset.tone = d.sends_outside ? "warn" : "ok";

        const hdrCard = document.createElement("div");
        hdrCard.className = "mmx-hw__mcard";
        const tok = d.context ? `${d.tokens_estimate} / ${d.context} tok` : `${d.tokens_estimate} tok`;
        hdrCard.textContent = `Guide: ${d.guide_source} · ${tok} · H3 text encoder sees 2 fps; VAE gets every used frame.`;
        seesPane.appendChild(hdrCard);

        for (const part of (d.parts || [])) {
            const pc = document.createElement("div");
            pc.className = "mmx-hw__mcard";
            if (part.type === "image" && part.asset) {
                const lbl = document.createElement("div");
                lbl.textContent = part.tag || "image";
                const img = document.createElement("img");
                img.className = "mmx-hw__ref-img";
                img.alt = "";
                img.src = api.apiURL ? api.apiURL(part.asset) : part.asset;
                pc.append(lbl, img);
            } else {
                pc.textContent = part.text || "";
            }
            seesPane.appendChild(pc);
        }
    }

    function renderJobState() {
        const j = state.job;
        const active = j && (j.state === "waiting" || j.state === "running");
        btnWrite.disabled = Boolean(active);
        btnRefine.disabled = Boolean(active);
        btnStop.style.display = active ? "" : "none";
        draftPill.style.display = active ? "" : "none";
        if (active) {
            draftPill.textContent = `DRAFT · ${j.phase || j.state}${j.runs_after ? ` (after ${j.runs_after})` : ""}`;
            draftPill.dataset.tone = "warn";
        }
        auditStrip.textContent = "";
        if (state.audit) {
            const ap = document.createElement("span");
            ap.className = "mmx-hw__pill";
            ap.dataset.tone = state.audit.pass ? "ok" : "warn";
            ap.textContent = state.audit.pass ? "Audit PASS" : `Audit FAIL (${(state.audit.failures || []).length})`;
            auditStrip.appendChild(ap);
        }
        if (state.repaired) {
            const rp = document.createElement("span");
            rp.className = "mmx-hw__pill";
            rp.textContent = "Repaired";
            auditStrip.appendChild(rp);
        }
        if (state.dynamic_box_note) {
            dynNote.style.display = "";
            dynNote.textContent = state.dynamic_box_note;
        } else {
            dynNote.style.display = "none";
        }
    }

    function renderHeld() {
        if (!state.held.length) {
            heldPill.style.display = "none";
            btnUnload.style.display = "none";
            return;
        }
        heldPill.style.display = "";
        heldPill.textContent = `Held: ${state.held[0].model}`;
        btnUnload.style.display = "";
    }

    async function refreshStatus() {
        const res = await apiCall("/status");
        if (!res.ok) { setError(res.error); return res; }
        if (state.epoch && res.epoch && state.epoch !== res.epoch) {
            state.capture_id = "";
            state.job = null;
        }
        state.epoch = res.epoch || "";
        state.supports_partial_execution = Boolean(res.supports_partial_execution);
        state.held = Array.isArray(res.held) ? res.held : [];
        const q = res.queue || {};
        queuePill.textContent = q.running ? `running ${q.running}, pending ${q.pending || 0}` : "idle";
        renderHeld();
        if (res.job && !state.job) {
            state.job = res.job;
            renderJobState();
            pollJob(res.job.job_id);
        }
        return res;
    }

    async function fetchOptions() {
        try {
            const res = await apiCall("/options");
            if (!res.ok) return;
            const built = buildCopyValueMap(res);
            if (built) state.copyMap = built;
        } catch (_e) { /* older server without /options */ }
    }

    async function fetchModels() {
        const q = new URLSearchParams();
        if (state.base_url) q.set("base_url", state.base_url);
        if (state.vram_gb) q.set("vram_gb", state.vram_gb);
        const res = await apiCall(`/models?${q.toString()}`);
        if (!res.ok) { setError(res.error); return; }
        state.modelsData = res;
        if (!state.model && res.recommended?.id) {
            state.model = res.recommended.id;
            modelInp.value = state.model;
        }
        renderModels();
    }

    async function queuePartial(p, queue) {
        const st = await refreshStatus();
        const chk = canQueuePartialExecution(st, api);
        if (!chk.ok) throw new Error(chk.message);
        return api.queuePrompt(
            queue.number ?? -1,
            { output: { ...p.output, ...queue.nodes }, workflow: p.workflow },
            { partialExecutionTargets: queue.targets },
        );
    }

    async function pullFromWorkflow(force = false, retriedMissing = false) {
        setError(null);
        state.keyframe_error = "";
        refreshGraphTargets();
        renderTargets();
        const p = await app.graphToPrompt();
        const refTargetId = state.ref_source_id || "";
        const targetHit = refTargetId ? findNodeByExecId(app.rootGraph || app.graph, refTargetId)?.node : null;
        const body = {
            graph: p.output,
            target_id: refTargetId,
            video_samples: state.video_samples,
            force,
            allow_no_target: true,
        };
        if (targetHit && targetHit.mode !== undefined) body.target_mode = targetHit.mode;
        const plan = await apiCall("/capture/plan", { method: "POST", body });
        if (!plan.ok) {
            if (plan.error?.code === "target_missing" && refTargetId && !retriedMissing) {
                state.ref_source_id = "";
                return pullFromWorkflow(force, true);
            }
            if (plan.error?.code === "target_missing" || plan.error?.code === "target_unsupported") {
                state.serverTargets = [];
                state.refs = [];
                state.capture_id = "";
                state.usingDefaultSize = false;
                state.defaultSizeTarget = null;
                refreshGraphTargets();
                renderTargets();
                renderRefs();
                shotInfo.textContent = state.target
                    ? `Target: ${state.target.label} (${plan.error?.message || "no H3 Ref2VA node for reference media"}).`
                    : (plan.error?.message || "No prompt box or Ref2VA node found in graph.");
                return;
            }
            setError(plan.error, () => pullFromWorkflow(force));
            return;
        }

        state.serverTargets = Array.isArray(plan.targets) ? plan.targets : [];
        if (plan.capture_id === null && state.serverTargets.filter((x) => x.supported !== false).length > 1) {
            state.capture_id = "";
            state.refs = [];
            state.usingDefaultSize = false;
            state.defaultSizeTarget = null;
            refreshGraphTargets();
            renderTargets();
            renderRefs();
            setError({
                message: "Multiple H3 Reference to Video nodes found. Pick which one supplies reference media:",
                fix: { action: "pick_target", label: "Pick", targets: state.serverTargets.filter((x) => x.supported !== false) },
            });
            return;
        }
        if (plan.target) {
            state.capture_id = plan.capture_id || "";
            state.refs = Array.isArray(plan.refs) ? plan.refs : [];
            state.keyframe_error = extractKeyframeWarning(plan);
            const isNoRefTarget = plan.target.id === null || plan.target.id === undefined;
            state.usingDefaultSize = isNoRefTarget;
            state.defaultSizeTarget = isNoRefTarget ? plan.target : null;
            if (!state.trigger_line && plan.target.trigger_guess) {
                state.trigger_line = plan.target.trigger_guess;
                trigInp.value = state.trigger_line;
            }
            if (plan.target.seconds) state.seconds = plan.target.seconds;
            if (plan.target.ratio) state.ratio = plan.target.ratio;
            if (!isNoRefTarget && !state.target_id) {
                state.target_id = plan.target.id;
                state.target_widget = "prompt";
            }
        } else {
            state.usingDefaultSize = false;
            state.defaultSizeTarget = null;
        }
        refreshGraphTargets();
        if (plan.target && plan.target.id != null && state.target && String(state.target.id) === String(plan.target.id)) {
            state.target = { ...plan.target, ...state.target, prompt: plan.target.prompt };
        }
        persistMeta();
        renderTargets();
        renderRefs();

        if (plan.queue) {
            try {
                btnPrepCancel.style.display = "";
                const qRes = await queuePartial(p, plan.queue);
                await apiCall(`/capture/${encodeURIComponent(plan.capture_id)}/queued`, {
                    method: "POST",
                    body: { prompt_id: qRes.prompt_id },
                });
                pollCapture(plan.capture_id);
            } catch (err) {
                btnPrepCancel.style.display = "none";
                await apiCall(`/capture/${encodeURIComponent(plan.capture_id)}/cancel`, { method: "POST", body: {} });
                setError({ message: String(err?.message || err), fix: { action: "prepare", label: "Prepare again" } });
            }
        }
    }

    function pollCapture(captureId) {
        clearPoll();
        const step = async () => {
            if (!win.isConnected) return;
            const res = await apiCall(`/capture/${encodeURIComponent(captureId)}`);
            if (!res.ok) { btnPrepCancel.style.display = "none"; setError(res.error); return; }
            state.refs = Array.isArray(res.refs) ? res.refs : state.refs;
            state.keyframe_error = extractKeyframeWarning(res);
            if (res.target) state.target = res.target;
            renderRefs();
            if (res.state === "ready") {
                btnPrepCancel.style.display = "none";
                return;
            }
            if (res.state === "failed" || res.state === "cancelled") {
                btnPrepCancel.style.display = "none";
                if (res.error) setError(res.error);
                return;
            }
            pollTimer = setTimeout(step, 800);
        };
        pollTimer = setTimeout(step, 500);
    }

    async function runAssemble() {
        setError(null);
        const req = buildRequestObject(state);
        const res = await apiCall("/assemble", { method: "POST", body: req });
        if (!res.ok) { setError(res.error, () => runAssemble()); return; }
        state.assembleData = res;
        state.rightTab = "sees";
        renderTabs();
        renderSees();
    }

    async function runJob(kind, consentHost = "") {
        setError(null);
        state.stopRequestedDuringQueue = false;
        const p = await app.graphToPrompt();
        const req = buildRequestObject(state, { consentHost });
        const body = { kind, request: req, graph: p.output };
        if (kind === "refine") {
            body.prompt = promptTa.value;
            body.instruction = refineInp.value;
        }
        const job = await apiCall("/job", { method: "POST", body });
        if (!job.ok) {
            setError(job.error, (host) => runJob(kind, host || ""));
            return;
        }
        state.job = { job_id: job.job_id, state: "waiting", phase: "queued", seq: 0, text: "" };
        renderJobState();
        if (job.waiting_for?.text) queuePill.textContent = job.waiting_for.text;

        try {
            const qRes = await queuePartial(p, job.queue);
            if (state.stopRequestedDuringQueue) {
                await apiCall(`/job/${encodeURIComponent(job.job_id)}/cancel`, {
                    method: "POST",
                    body: { prompt_id: qRes.prompt_id },
                });
                return;
            }
            await apiCall(`/job/${encodeURIComponent(job.job_id)}/queued`, {
                method: "POST",
                body: { prompt_id: qRes.prompt_id },
            });
            pollJob(job.job_id);
        } catch (err) {
            await apiCall(`/job/${encodeURIComponent(job.job_id)}/cancel`, { method: "POST", body: {} });
            state.job = null;
            renderJobState();
            setError({ message: String(err?.message || err), fix: { action: "retry", label: "Retry" } }, () => runJob(kind));
        }
    }

    function pollJob(jobId) {
        clearPoll();
        const step = async () => {
            if (!win.isConnected) return;
            const res = await apiCall(`/job/${encodeURIComponent(jobId)}`);
            if (!res.ok) { setError(res.error); return; }
            state.job = res;
            if (res.text && (res.state === "running" || res.state === "waiting")) {
                promptTa.value = res.text;
            }
            if (res.state === "done") {
                state.last_prompt = res.prompt || res.text || "";
                state.last_negative = res.negative || "";
                state.audit = res.audit || null;
                state.repaired = Boolean(res.repaired);
                state.usage = res.usage || null;
                state.dynamic_box_note = res.dynamic_box_note || "";
                state.prompt_for_dynamic_box = res.prompt_for_dynamic_box || "";
                promptTa.value = state.last_prompt;
                syncApplyButtons();
                if (state.last_negative && !negTa.value) {
                    state.negative = state.last_negative;
                    negTa.value = state.last_negative;
                }
                persistMeta();
                renderJobState();
                refreshStatus();
                return;
            }
            if (res.state === "failed" || res.state === "cancelled") {
                renderJobState();
                if (res.error) setError(res.error, (host) => runJob(res.kind || "write", host || ""));
                refreshStatus();
                return;
            }
            renderJobState();
            pollTimer = setTimeout(step, 1000);
        };
        pollTimer = setTimeout(step, 1000);
    }

    const onWsJob = (ev) => {
        const detail = ev?.detail;
        if (!state.job) return;
        const { matched, needsResync } = applyWsEvent(state.job, detail);
        if (!matched) return;
        promptTa.value = state.job.text;
        syncApplyButtons();
        renderJobState();
        if (needsResync || state.job.done) {
            pollJob(state.job.job_id);
        }
    };
    api.addEventListener("mmx.h3_writer.job", onWsJob);

    btnPull.onclick = () => pullFromWorkflow(false);
    btnPrep.onclick = () => pullFromWorkflow(true);
    btnPrepCancel.onclick = async () => {
        if (state.capture_id) await apiCall(`/capture/${encodeURIComponent(state.capture_id)}/cancel`, { method: "POST", body: {} });
        btnPrepCancel.style.display = "none";
    };
    btnWrite.onclick = () => runJob("write");
    btnRefine.onclick = () => runJob("refine");
    btnSee.onclick = () => runAssemble();
    btnStop.onclick = async () => {
        state.stopRequestedDuringQueue = true;
        if (state.job?.job_id) {
            await apiCall(`/job/${encodeURIComponent(state.job.job_id)}/cancel`, { method: "POST", body: {} });
        }
    };
    btnUnload.onclick = async () => {
        const h = state.held[0];
        if (!h) return;
        await apiCall("/unload", { method: "POST", body: { provider: h.provider, model: h.model, base_url: h.base_url || "" } });
        refreshStatus();
    };

    btnApply.onclick = () => {
        refreshGraphTargets();
        const res = applyPromptToTarget(app.rootGraph || app.graph, state.target, {
            prompt: promptTa.value,
            prompt_for_dynamic_box: state.prompt_for_dynamic_box,
            dynamic_box_note: state.dynamic_box_note,
        }, { app });
        applyStatus.style.display = "";
        if (res.ok) {
            state.undo = res.undo;
            btnUndo.disabled = false;
            applyStatus.dataset.tone = "ok";
            applyStatus.textContent = `Applied to ${res.writtenTo} (Ctrl+Z to undo)`;
        } else if (res.reason === "wired_writer" && res.writerNode) {
            const cRes = copySettingsToWriterNode(res.writerNode, state, { app, copyMap: state.copyMap });
            state.undo = cRes.undo;
            btnUndo.disabled = !cRes.undo.length;
            applyStatus.dataset.tone = "ok";
            applyStatus.textContent = cRes.skipped?.length
                ? `Copied to H3 Prompt Writer (skipped: ${cRes.skipped.join(", ")})`
                : "Copied settings to H3 Prompt Writer";
        } else {
            applyStatus.dataset.tone = "warn";
            applyStatus.textContent = res.message || "Use Copy instead";
        }
    };
    btnUndo.onclick = () => {
        if (restoreUndoSnapshot(state.undo, { app })) {
            state.undo = null;
            btnUndo.disabled = true;
            applyStatus.style.display = "";
            applyStatus.dataset.tone = "";
            applyStatus.textContent = "Undone";
        }
    };
    btnCopyP.onclick = async () => {
        try { await navigator.clipboard.writeText(promptTa.value); applyStatus.style.display = ""; applyStatus.textContent = "Prompt copied"; }
        catch (_e) { /* ignore */ }
    };
    btnCopyN.onclick = async () => {
        try { await navigator.clipboard.writeText(negTa.value || state.last_negative); applyStatus.style.display = ""; applyStatus.textContent = "Negative copied"; }
        catch (_e) { /* ignore */ }
    };

    const close = () => {
        clearPoll();
        api.removeEventListener("mmx.h3_writer.job", onWsJob);
        win.remove();
        activeWindow = null;
        setTopbarOpenState(false);
    };
    btnClose.onclick = close;

    document.body.appendChild(win);
    setTopbarOpenState(true);

    const focusWith = ({ targetNode: tNode, targetWidget: tWidget, writerNode: wNode } = {}) => {
        if (tNode) {
            const eid = findExecIdForNode(app.rootGraph || app.graph, tNode);
            if (eid) {
                state.target_id = eid;
                const wList = promptWidgetsOfNode(tNode);
                state.target_widget = tWidget || wList[0] || "prompt";
            }
        }
        if (wNode) {
            const b = wNode.widgets?.find((w) => w?.name === "brief")?.value;
            if (b && !state.brief) { state.brief = String(b); briefTa.value = state.brief; }
        }
        refreshGraphTargets();
        renderTargets();
        syncRelevantControls();
        refreshStatus();
        fetchOptions();
        fetchModels();
        pullFromWorkflow(false);
    };

    activeWindow = { win, close, focusWith };
    focusWith({ targetNode, targetWidget, writerNode });
    return activeWindow;
}

function mountTopbarButton(allowFallback = false) {
    if (typeof document === "undefined") return true;
    const allExisting = document.querySelectorAll(`#${TOPBAR_BTN_ID}`);
    if (allExisting.length > 1) {
        for (let i = 1; i < allExisting.length; i++) allExisting[i].remove();
    }
    const existing = allExisting[0] || null;
    if (existing) {
        if (existing.isConnected && existing.getBoundingClientRect().width > 0) return true;
        existing.remove();
    }
    ensureWinStyles();
    const sgEl = app.menu?.settingsGroup?.element;
    const sgReady = Boolean(sgEl && sgEl.parentElement && sgEl.isConnected);
    const fallbackHost = (!sgReady && allowFallback)
        ? document.querySelector(".actionbar-container, .comfyui-menu-right, .comfyui-menu, .top-menu-container")
        : null;
    if (!sgReady && !fallbackHost) return false;
    const btn = document.createElement("button");
    btn.id = TOPBAR_BTN_ID;
    btn.type = "button";
    btn.className = "mmx-hw-topbar-btn";
    btn.textContent = "H3 Prompt";
    btn.title = "Open H3 Prompt Writer floating window (Alt+Shift+P)";
    btn.dataset.open = activeWindow ? "true" : "false";
    btn.addEventListener("click", () => toggleH3WriterWindow());
    if (sgReady) {
        // Insert as sibling before settingsGroup.element (like ComfyUI-Manager / rgthree)
        // so ComfyButtonGroup.update() never wipes it.
        sgEl.before(btn);
    } else {
        fallbackHost.appendChild(btn);
    }
    return Boolean(btn.isConnected && btn.getBoundingClientRect().width > 0);
}

app.registerExtension({
    name: "MMX.H3PromptWriterWindow",
    commands: [
        {
            id: "MMX.OpenH3PromptWriter",
            label: "Open H3 Prompt Writer Window",
            function: () => toggleH3WriterWindow(),
        },
    ],
    keybindings: [
        {
            combo: { key: "p", alt: true, shift: true },
            commandId: "MMX.OpenH3PromptWriter",
        },
    ],
    menuCommands: [
        {
            path: ["MiniMax H3"],
            commands: ["MMX.OpenH3PromptWriter"],
        },
    ],
    setup() {
        let tries = 0;
        const tryMount = () => {
            const isLast = tries >= 9;
            if (mountTopbarButton(isLast)) return;
            if (++tries >= 10) return;
            setTimeout(tryMount, 200);
        };
        tryMount();
    },
    beforeRegisterNodeDef(nodeType, nodeData) {
        const name = nodeData?.name;
        const origMenu = nodeType.prototype.getExtraMenuOptions;
        nodeType.prototype.getExtraMenuOptions = function (canvas, options) {
            const r = origMenu?.apply(this, arguments);
            const node = this;
            const isWriter = name === "MiniMaxH3_H3PromptWriter" || name === "MiniMaxH3_PromptWriter";
            const canTarget = isWriter || TARGET_CLASSES.has(name) || promptWidgetsOfNode(node).length > 0;
            if (canTarget) {
                options?.push?.({
                    content: "Write H3 Prompt…",
                    callback: () => openH3WriterWindow(
                        isWriter ? { writerNode: node } : { targetNode: node },
                    ),
                });
            }
            return r;
        };
    },
});
