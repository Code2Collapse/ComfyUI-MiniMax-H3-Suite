/**
 * mmx_h3_writer_window.js — Refined 2-pane Floating H3 Prompt Writer studio window (Phase 1 v2).
 *
 * Non-modal movable/resizable/shadable floating studio (with optional fullscreen) using our
 * Cinema-UI (--cu-*) Obsidian Crimson palette, single-text-node CSS.highlights syntax colouring,
 * visual media card grid (graph-pulled + drag/drop POST /capture/files + keyframes),
 * collapsible 1-row model bar (with GET /keys status + quiet GPU advice), instant allow_now
 * cloud/template lane during renders, hover-peek thumbnails, restore-before-Refine,
 * and native Ctrl+Z undo across root + nested subgraphs.
 *
 * Zero hex literals, zero px fonts < 11px, zero polling timers when closed, zero innerHTML for untrusted data.
 * License: GPL-3.0 (ComfyUI-MiniMaxSuite)
 */
import { app, api } from "./shared.js";
import { ensureStyles } from "./c2c_ui/theme.js";
import { WRITER_STYLE_ID, WRITER_STUDIO_CSS } from "./mmx_h3_writer_styles.js";
import { createIcon } from "./mmx_h3_writer_icons.js";
import {
    createPromptHighlighter,
    findRefTagAtOffset,
    insertReferenceAtCaret,
} from "./mmx_h3_writer_highlights.js";
import {
    WRITER_ROUTE_PREFIX,
    WRITER_MODES,
    WRITER_MODE_GROUPS,
    OFFICIAL_GUIDES,
    WRITER_PROVIDERS,
    WRITER_MEDIA_OPTIONS,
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
    rewriteReferenceTagsInText,
    canRunNowLane,
    formatTargetOptionLabel,
    formatApplyButtonLabel,
    formatCardCaption,
    clampFabPosition,
    targetSyncStatus,
} from "./mmx_h3_writer_core.js";
import { computeWorkflowId, normalizeAudit } from "./mmx_h3_writer_p2_core.js";
import { createChecksController } from "./mmx_h3_writer_checks.js";
import { createVersionsController } from "./mmx_h3_writer_versions.js";
import { createPresetsDraftsController } from "./mmx_h3_writer_presets.js";
import { createMediaToolsController } from "./mmx_h3_writer_media.js";
import { createVariantsController } from "./mmx_h3_writer_variants.js";
import { createJudgeController } from "./mmx_h3_writer_judge.js";
import { createSequenceWorkspace } from "./mmx_h3_writer_sequence.js";
import { createMusicWorkspace } from "./mmx_h3_writer_music.js";

const FAB_BTN_ID = "mmx-h3-writer-fab";
const FAB_PREF_KEY = "mmx.h3_writer.fab.v1";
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

const ASPECT_OPTIONS = [
    ["16:9", "Widescreen"],
    ["9:16", "Vertical"],
    ["1:1", "Square"],
    ["4:3", "Classic"],
    ["3:4", "Portrait"],
    ["3:2", "Landscape"],
    ["2:3", "Vertical 2:3"],
    ["21:9", "CinemaScope"],
];

const MODE_LABELS = {
    T2VA: "T2VA",
    I2VA: "I2VA",
    FL2VA: "FL2VA",
    L2VA: "L2VA",
    Reference: "Reference",
    V2VEdit: "V2V Edit",
    Replacement: "Replacement",
    Continuation: "Continuation",
};

const REFERENCE_LIMITS = { image: 9, video: 3, audio: 3, total: 12 };

function ensureWinStyles() {
    ensureStyles();
    if (typeof document === "undefined" || document.getElementById(WRITER_STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = WRITER_STYLE_ID;
    s.textContent = WRITER_STUDIO_CSS;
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
    const w = Math.max(Math.min(780, vw - 16), Math.min(vw - 16, Math.round(r?.w || Math.min(1260, vw * 0.88))));
    const h = Math.max(Math.min(520, vh - 16), Math.min(vh - 16, Math.round(r?.h || Math.min(780, vh * 0.84))));
    const x = Math.max(8, Math.min(vw - w - 8, Math.round(r?.x ?? (vw - w) / 2)));
    const y = Math.max(8, Math.min(vh - Math.min(h, 48) - 8, Math.round(r?.y ?? (vh - h) / 2)));
    return { x, y, w, h };
}

function guessMediaKind(file) {
    const mime = String(file?.type || "").toLowerCase();
    const name = String(file?.name || "").toLowerCase();
    if (mime.startsWith("video/") || /\.(mp4|mov|mkv|webm|avi|m4v)$/.test(name)) return "video";
    if (mime.startsWith("audio/") || /\.(wav|mp3|flac|ogg|m4a|aac)$/.test(name)) return "audio";
    return "image";
}

function formatCountMeta(text, usage) {
    const s = String(text || "");
    const chars = s.length;
    const words = s.trim() ? s.trim().split(/\s+/).length : 0;
    const bits = [`${chars.toLocaleString()} chars`, `${words.toLocaleString()} words`];
    if (usage?.elapsed_s) bits.push(`${Number(usage.elapsed_s).toFixed(1)}s`);
    if (usage?.tok_s) bits.push(`${Number(usage.tok_s).toFixed(1)} tok/s`);
    return bits.join(" · ");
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
let fabStatus = "idle";

function loadFabPrefs() {
    try {
        const raw = localStorage.getItem(FAB_PREF_KEY);
        if (!raw) return null;
        const d = JSON.parse(raw);
        return d && typeof d === "object" ? d : null;
    } catch (_e) { return null; }
}

function saveFabPrefs(pos) {
    try {
        localStorage.setItem(FAB_PREF_KEY, JSON.stringify({
            side: pos.side === "left" ? "left" : "right",
            yPct: Number(pos.yPct ?? 0.14),
        }));
    } catch (_e) { /* ignore */ }
}

function updateFabState({ open = null, status = null } = {}) {
    if (status !== null) fabStatus = status;
    const btn = typeof document !== "undefined" ? document.getElementById(FAB_BTN_ID) : null;
    if (!btn) return;
    if (open !== null) {
        btn.dataset.open = open ? "true" : "false";
        btn.setAttribute("aria-expanded", open ? "true" : "false");
    }
    const dot = btn.querySelector(".mmx-hw-fab__dot");
    if (dot) dot.dataset.status = fabStatus;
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
    win.setAttribute("role", "dialog");
    win.setAttribute("aria-label", "H3 Prompt Writer");

    let rect = clampRect(loadWinPrefs());
    let shaded = false;
    let maximized = false;
    let preMaxRect = null;

    const applyRect = () => {
        win.classList.toggle("mmx-hw--full", maximized && !shaded);
        win.classList.toggle("mmx-hw--shaded", shaded);
        if (maximized && !shaded) return;
        rect = clampRect(rect);
        win.style.left = `${rect.x}px`;
        win.style.top = `${rect.y}px`;
        win.style.width = `${rect.w}px`;
        win.style.height = shaded ? "auto" : `${rect.h}px`;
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
        source: "graph",
        refs: [],
        keyframes: [],
        warnings: [],
        pickedFiles: [],
        mediaFilter: "all",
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
        seconds: "6",
        ratio: "16:9",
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
        prev_prompt_before_refine: "",
        draftsByMode: {},
        audit: null,
        repaired: false,
        usage: null,
        dynamic_box_note: "",
        prompt_for_dynamic_box: "",
        modelsData: null,
        keysStatus: {},
        assembleData: null,
        held: [],
        queueRunning: 0,
        undo: null,
        error: null,
        lastAction: null,
        stopRequestedDuringQueue: false,
        rightView: "prompt",
        workspace: "single",
        modelDrawerOpen: false,
        refineOpen: false,
        dragPickedIdx: null,
        diagRanges: [],
        cancelling: false,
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

    const highlighter = createPromptHighlighter(document, "mmx-hw-hl");

    // ── Header (56px studio bar with custom Target Picker, Guides, Settings & 16px icons) ─
    const hdr = document.createElement("div");
    hdr.className = "mmx-hw__hdr";

    const hdrLeft = document.createElement("div");
    hdrLeft.className = "mmx-hw__hdr-left";
    const brand = document.createElement("div");
    brand.className = "mmx-hw__brand";
    const brandMark = document.createElement("span");
    brandMark.className = "mmx-hw__brand-mark";
    brandMark.textContent = "H3";
    const titleEl = document.createElement("span");
    titleEl.className = "mmx-hw__title";
    titleEl.textContent = "H3 Prompt Writer";
    brand.append(brandMark, titleEl);

    // Custom styled Target Picker (replaces raw browser <select>)
    const targetWrap = document.createElement("div");
    targetWrap.className = "mmx-hw__picker-wrap";
    const targetBtn = document.createElement("button");
    targetBtn.type = "button";
    targetBtn.className = "mmx-hw__target-btn";
    targetBtn.dataset.action = "target-picker";
    targetBtn.setAttribute("aria-haspopup", "listbox");
    targetBtn.setAttribute("aria-expanded", "false");
    const syncDot = document.createElement("span");
    syncDot.className = "mmx-hw__sync-dot";
    const targetBtnLbl = document.createElement("span");
    targetBtnLbl.className = "mmx-hw__target-btn-lbl";
    targetBtnLbl.textContent = "No prompt box";
    const syncTag = document.createElement("span");
    syncTag.className = "mmx-hw__sync-tag";
    syncTag.textContent = "";
    syncTag.style.display = "none";
    targetBtn.append(syncDot, targetBtnLbl, syncTag, createIcon("chevron", 14));
    const targetMenu = document.createElement("div");
    targetMenu.className = "mmx-hw__menu";
    targetMenu.setAttribute("role", "listbox");
    targetMenu.hidden = true;
    targetWrap.append(targetBtn, targetMenu);

    // Top-level Studio workspace switcher (Single | Sequence | Music 3)
    const wsTabs = document.createElement("div");
    wsTabs.className = "mmx-hw__ws-tabs";
    wsTabs.setAttribute("role", "tablist");
    const wsButtons = new Map();
    for (const [wsId, wsIcon, wsLabel] of [
        ["single", "generate", "Single"],
        ["sequence", "film", "Sequence"],
        ["music", "music", "Music 3"],
    ]) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "mmx-hw__ws-tab";
        b.setAttribute("role", "tab");
        b.dataset.workspace = wsId;
        b.setAttribute("aria-selected", String(wsId === "single"));
        b.append(createIcon(wsIcon, 13), document.createTextNode(wsLabel));
        b.onclick = () => setWorkspace(wsId);
        wsButtons.set(wsId, b);
        wsTabs.appendChild(b);
    }

    const btnPull = document.createElement("button");
    btnPull.type = "button";
    btnPull.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
    btnPull.append(createIcon("pull", 15), document.createTextNode("Pull workflow"));
    btnPull.title = "Read connected references and shot settings from the active workflow";
    hdrLeft.append(brand, wsTabs, targetWrap, btnPull);

    const hdrRight = document.createElement("div");
    hdrRight.className = "mmx-hw__hdr-right";

    // Official Guides dropdown
    const guidesWrap = document.createElement("div");
    guidesWrap.className = "mmx-hw__picker-wrap";
    const btnGuides = document.createElement("button");
    btnGuides.type = "button";
    btnGuides.className = "mmx-hw__btn mmx-hw__btn--sm";
    btnGuides.dataset.action = "guides";
    btnGuides.setAttribute("aria-expanded", "false");
    btnGuides.append(createIcon("book", 15), document.createTextNode("Official guides"), createIcon("chevron", 13));
    const guidesMenu = document.createElement("div");
    guidesMenu.className = "mmx-hw__menu mmx-hw__menu--right";
    guidesMenu.hidden = true;
    for (const g of OFFICIAL_GUIDES) {
        const a = document.createElement("a");
        a.className = "mmx-hw__menu-item";
        a.href = g.url;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        const main = document.createElement("div");
        main.className = "mmx-hw__menu-item-main";
        const st = document.createElement("strong");
        st.textContent = g.title;
        const sm = document.createElement("small");
        sm.textContent = g.modes;
        main.append(st, sm);
        a.append(main, createIcon("external", 14));
        guidesMenu.appendChild(a);
    }
    guidesWrap.append(btnGuides, guidesMenu);

    // Settings popover button
    const settingsWrap = document.createElement("div");
    settingsWrap.className = "mmx-hw__picker-wrap";
    const btnSettings = document.createElement("button");
    btnSettings.type = "button";
    btnSettings.className = "mmx-hw__btn mmx-hw__btn--sm";
    btnSettings.dataset.action = "settings";
    btnSettings.setAttribute("aria-expanded", "false");
    btnSettings.append(createIcon("settings", 15), document.createTextNode("Settings"));
    const settingsMenu = document.createElement("div");
    settingsMenu.className = "mmx-hw__menu mmx-hw__menu--right mmx-hw__settings-pop";
    settingsMenu.hidden = true;
    const settingsTitle = document.createElement("div");
    settingsTitle.className = "mmx-hw__kicker";
    settingsTitle.textContent = "Studio & Model Settings";
    const settingsHost = document.createElement("div");
    settingsHost.style.display = "flex";
    settingsHost.style.flexDirection = "column";
    settingsHost.style.gap = "9px";
    settingsMenu.append(settingsTitle, settingsHost);
    settingsWrap.append(btnSettings, settingsMenu);

    // Uniform 32px icon window controls
    const btnShade = document.createElement("button");
    btnShade.type = "button";
    btnShade.className = "mmx-hw__icon-btn";
    btnShade.setAttribute("aria-label", "Collapse window");
    btnShade.title = "Collapse window";
    btnShade.appendChild(createIcon("shade", 16));

    const btnMax = document.createElement("button");
    btnMax.type = "button";
    btnMax.className = "mmx-hw__icon-btn";
    btnMax.setAttribute("aria-label", "Maximize window");
    btnMax.title = "Maximize window";
    btnMax.appendChild(createIcon("maximize", 15));

    const btnClose = document.createElement("button");
    btnClose.type = "button";
    btnClose.className = "mmx-hw__icon-btn";
    btnClose.setAttribute("aria-label", "Close");
    btnClose.title = "Close (Esc)";
    btnClose.appendChild(createIcon("close", 16));

    hdrRight.append(guidesWrap, settingsWrap, btnShade, btnMax, btnClose);
    hdr.append(hdrLeft, hdrRight);

    // ── Unified Sub-Toolbar (48px): Grouped Mode Tabs (left) + Output Header (right) ─────
    const subBar = document.createElement("div");
    subBar.className = "mmx-hw__subbar";
    const modeBar = document.createElement("div");
    modeBar.className = "mmx-hw__modes";
    modeBar.setAttribute("role", "tablist");
    const modeButtons = new Map();
    WRITER_MODE_GROUPS.forEach((group, gIdx) => {
        if (gIdx > 0) {
            const div = document.createElement("span");
            div.className = "mmx-hw__mode-divider";
            div.setAttribute("aria-hidden", "true");
            modeBar.appendChild(div);
        }
        for (const m of group) {
            const b = document.createElement("button");
            b.type = "button";
            b.className = "mmx-hw__mode-tab";
            b.setAttribute("role", "tab");
            b.dataset.mode = m;
            b.textContent = MODE_LABELS[m] || m;
            b.setAttribute("aria-selected", String(m === state.mode));
            b.onclick = () => switchMode(m);
            modeButtons.set(m, b);
            modeBar.appendChild(b);
        }
    });

    const outBar = document.createElement("div");
    outBar.className = "mmx-hw__out-bar";
    const rightTitle = document.createElement("span");
    rightTitle.className = "mmx-hw__kicker";
    rightTitle.textContent = "Generated prompt";
    const rightTabs = document.createElement("div");
    rightTabs.className = "mmx-hw__seg";
    const tabPromptBtn = document.createElement("button");
    tabPromptBtn.type = "button";
    tabPromptBtn.className = "mmx-hw__seg-btn";
    tabPromptBtn.setAttribute("aria-pressed", "true");
    tabPromptBtn.textContent = "Prompt";
    const tabVersionsBtn = document.createElement("button");
    tabVersionsBtn.type = "button";
    tabVersionsBtn.className = "mmx-hw__seg-btn";
    tabVersionsBtn.setAttribute("aria-pressed", "false");
    tabVersionsBtn.textContent = "Versions";
    const tabVariantsBtn = document.createElement("button");
    tabVariantsBtn.type = "button";
    tabVariantsBtn.className = "mmx-hw__seg-btn";
    tabVariantsBtn.setAttribute("aria-pressed", "false");
    tabVariantsBtn.textContent = "Variants";
    const tabJudgeBtn = document.createElement("button");
    tabJudgeBtn.type = "button";
    tabJudgeBtn.className = "mmx-hw__seg-btn";
    tabJudgeBtn.setAttribute("aria-pressed", "false");
    tabJudgeBtn.textContent = "Judge";
    const tabSeesBtn = document.createElement("button");
    tabSeesBtn.type = "button";
    tabSeesBtn.className = "mmx-hw__seg-btn";
    tabSeesBtn.setAttribute("aria-pressed", "false");
    tabSeesBtn.textContent = "What model sees";
    rightTabs.append(tabPromptBtn, tabVersionsBtn, tabVariantsBtn, tabJudgeBtn, tabSeesBtn);
    outBar.append(rightTitle, rightTabs);
    subBar.append(modeBar, outBar);

    // ── Error / Warning Stack ────────────────────────────────────────────────────────────
    const bannerStack = document.createElement("div");
    bannerStack.className = "mmx-hw__banner-stack";
    const errBar = document.createElement("div");
    errBar.className = "mmx-hw__err";
    errBar.style.display = "none";
    const errMsg = document.createElement("span");
    errMsg.className = "mmx-hw__err-msg";
    const errActions = document.createElement("div");
    errActions.className = "mmx-hw__err-actions";
    errBar.append(errMsg, errActions);
    bannerStack.appendChild(errBar);

    // ── 2-Pane Workbench ─────────────────────────────────────────────────────────────────
    const body = document.createElement("div");
    body.className = "mmx-hw__body";

    const paneLeft = document.createElement("div");
    paneLeft.className = "mmx-hw__pane mmx-hw__pane--left";
    const paneRight = document.createElement("div");
    paneRight.className = "mmx-hw__pane mmx-hw__pane--right";
    body.append(paneLeft, paneRight);

    // ── Left Pane: Media Cards + Controls + Brief + Collapsible Model Row ────────────────
    const mediaSecHdr = document.createElement("div");
    mediaSecHdr.className = "mmx-hw__sec-hdr";
    const mediaTitles = document.createElement("div");
    const mediaKicker = document.createElement("div");
    mediaKicker.className = "mmx-hw__kicker";
    mediaKicker.textContent = "Media";
    const mediaHeading = document.createElement("div");
    mediaHeading.className = "mmx-hw__heading";
    mediaHeading.textContent = "Images, video & audio";
    mediaTitles.append(mediaKicker, mediaHeading);

    const mediaRightTools = document.createElement("div");
    mediaRightTools.className = "mmx-hw__row";
    const btnPrep = document.createElement("button");
    btnPrep.type = "button";
    btnPrep.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--accent-soft";
    btnPrep.textContent = "Prepare";
    const btnPrepCancel = document.createElement("button");
    btnPrepCancel.type = "button";
    btnPrepCancel.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--danger";
    btnPrepCancel.textContent = "Cancel";
    btnPrepCancel.style.display = "none";
    const btnCollage = document.createElement("button");
    btnCollage.type = "button";
    btnCollage.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
    btnCollage.textContent = "Collage";
    btnCollage.title = "Combine 1–9 dropped pictures into a collage (live layout preview)";
    btnCollage.style.display = "none";
    const btnClearMedia = document.createElement("button");
    btnClearMedia.type = "button";
    btnClearMedia.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
    btnClearMedia.textContent = "Clear";
    mediaRightTools.append(btnPrep, btnPrepCancel, btnCollage, btnClearMedia);
    mediaSecHdr.append(mediaTitles, mediaRightTools);

    const shotInfo = document.createElement("div");
    shotInfo.className = "mmx-hw__subcopy";
    shotInfo.textContent = "Pull from workflow or drop files below.";

    const mediaFilters = document.createElement("div");
    mediaFilters.className = "mmx-hw__media-filters";

    const kfWarn = document.createElement("div");
    kfWarn.className = "mmx-hw__note";
    kfWarn.style.display = "none";

    const warningsWrap = document.createElement("div");
    warningsWrap.style.display = "none";
    warningsWrap.style.flexDirection = "column";
    warningsWrap.style.gap = "4px";

    const mediaGrid = document.createElement("div");
    mediaGrid.className = "mmx-hw__media-grid";

    const keyframesWrap = document.createElement("div");
    keyframesWrap.style.display = "none";
    keyframesWrap.style.flexDirection = "column";
    keyframesWrap.style.gap = "6px";

    const fileInput = document.createElement("input");
    fileInput.type = "file";
    fileInput.multiple = true;
    fileInput.accept = "image/*,video/*,audio/*,.exr,.dpx";
    fileInput.style.display = "none";

    // Duration slider + Aspect ratio popover
    const controlsGrid = document.createElement("div");
    controlsGrid.className = "mmx-hw__controls-grid";

    const durField = document.createElement("div");
    durField.className = "mmx-hw__field";
    const durTop = document.createElement("div");
    durTop.className = "mmx-hw__field-top";
    const durLbl = document.createElement("span");
    durLbl.className = "mmx-hw__kicker";
    durLbl.textContent = "Duration";
    const durOut = document.createElement("span");
    durOut.className = "mmx-hw__subcopy";
    durOut.textContent = `${state.seconds || 6} seconds`;
    durTop.append(durLbl, durOut);
    const durBox = document.createElement("div");
    durBox.className = "mmx-hw__slider-box";
    const durRange = document.createElement("input");
    durRange.type = "range";
    durRange.className = "mmx-hw__range";
    durRange.min = "1";
    durRange.max = "15";
    durRange.step = "1";
    durRange.value = String(Math.max(1, Math.min(15, Number(state.seconds) || 6)));
    const syncDurTrack = () => {
        const v = Number(durRange.value) || 6;
        const pct = ((v - 1) / 14) * 100;
        durRange.style.setProperty("--mmx-range-pct", `${pct.toFixed(1)}%`);
        durOut.textContent = `${v} seconds`;
    };
    syncDurTrack();
    durRange.oninput = () => {
        state.seconds = String(durRange.value);
        syncDurTrack();
        checksCtrl?.scheduleCheck(300);
        presetsCtrl?.scheduleDraftSave();
    };
    durBox.appendChild(durRange);
    durField.append(durTop, durBox);

    const ratioField = document.createElement("div");
    ratioField.className = "mmx-hw__field mmx-hw__choice";
    const ratioLbl = document.createElement("span");
    ratioLbl.className = "mmx-hw__kicker";
    ratioLbl.textContent = "Aspect ratio";
    const ratioBtn = document.createElement("button");
    ratioBtn.type = "button";
    ratioBtn.className = "mmx-hw__choice-btn";
    ratioBtn.setAttribute("aria-expanded", "false");
    const ratioValB = document.createElement("strong");
    const ratioDescEm = document.createElement("em");
    const ratioCaret = document.createElement("span");
    ratioCaret.textContent = "▾";
    ratioBtn.append(ratioValB, ratioDescEm, ratioCaret);
    const ratioMenu = document.createElement("div");
    ratioMenu.className = "mmx-hw__popover";
    ratioMenu.hidden = true;
    const syncRatioBtn = () => {
        const hit = ASPECT_OPTIONS.find(([v]) => v === state.ratio) || ASPECT_OPTIONS[0];
        ratioValB.textContent = hit[0];
        ratioDescEm.textContent = hit[1];
        for (const item of ratioMenu.querySelectorAll(".mmx-hw__popover-item")) {
            item.setAttribute("aria-pressed", String(item.dataset.ratio === hit[0]));
        }
    };
    for (const [val, desc] of ASPECT_OPTIONS) {
        const item = document.createElement("button");
        item.type = "button";
        item.className = "mmx-hw__popover-item";
        item.dataset.ratio = val;
        const b = document.createElement("strong");
        b.textContent = val;
        const em = document.createElement("em");
        em.textContent = desc;
        item.append(b, em);
        item.onclick = () => {
            state.ratio = val;
            ratioMenu.hidden = true;
            ratioBtn.setAttribute("aria-expanded", "false");
            syncRatioBtn();
            presetsCtrl?.scheduleDraftSave();
        };
        ratioMenu.appendChild(item);
    }
    ratioBtn.onclick = () => {
        ratioMenu.hidden = !ratioMenu.hidden;
        ratioBtn.setAttribute("aria-expanded", String(!ratioMenu.hidden));
    };
    syncRatioBtn();
    ratioField.append(ratioLbl, ratioBtn, ratioMenu);
    controlsGrid.append(durField, ratioField);

    // Creative Brief + Counter (flex-fills remaining vertical space in left pane)
    const briefField = document.createElement("div");
    briefField.className = "mmx-hw__brief-field";
    const briefTop = document.createElement("div");
    briefTop.className = "mmx-hw__field-top";
    const briefKicker = document.createElement("span");
    briefKicker.className = "mmx-hw__kicker";
    briefKicker.textContent = "Creative brief";
    const briefHint = document.createElement("span");
    briefHint.className = "mmx-hw__subcopy";
    briefHint.textContent = "Describe what should happen in the video";
    briefTop.append(briefKicker, briefHint);
    const briefTa = document.createElement("textarea");
    briefTa.className = "mmx-hw__ta";
    briefTa.rows = 4;
    briefTa.placeholder = "Describe what should happen in the video (e.g. Give <Subject 1> the simian mouth of <Picture 1> while preserving <Video 1> performance).";
    briefTa.value = state.brief;
    const briefCount = document.createElement("div");
    briefCount.className = "mmx-hw__brief-foot";
    const syncBriefCount = () => {
        briefCount.textContent = `${briefTa.value.length.toLocaleString()} / 2,000`;
    };
    syncBriefCount();
    briefTa.oninput = () => {
        state.brief = briefTa.value;
        syncBriefCount();
        persistMeta();
        presetsCtrl?.scheduleDraftSave();
    };
    briefField.append(briefTop, briefTa, briefCount);

    // Collapsible Extra Prompt Options (Trigger, Negative, Video Samples)
    const extraDetails = document.createElement("details");
    extraDetails.className = "mmx-hw__details";
    const extraSum = document.createElement("summary");
    extraSum.textContent = "Trigger line, negative prompt & sampling";
    const extraBody = document.createElement("div");
    extraBody.style.display = "flex";
    extraBody.style.flexDirection = "column";
    extraBody.style.gap = "7px";

    const trigInp = document.createElement("input");
    trigInp.type = "text";
    trigInp.className = "mmx-hw__input";
    trigInp.placeholder = "Trigger line (e.g. FaceSwap)";
    trigInp.value = state.trigger_line;
    trigInp.oninput = () => { state.trigger_line = trigInp.value; persistMeta(); presetsCtrl?.scheduleDraftSave(); };

    const negTa = document.createElement("textarea");
    negTa.className = "mmx-hw__ta";
    negTa.rows = 2;
    negTa.style.minHeight = "48px";
    negTa.placeholder = "Negative prompt (optional)";
    negTa.value = state.negative;
    negTa.oninput = () => { state.negative = negTa.value; presetsCtrl?.scheduleDraftSave(); };

    const samplesRow = document.createElement("div");
    samplesRow.className = "mmx-hw__row";
    const samplesLbl = document.createElement("span");
    samplesLbl.className = "mmx-hw__subcopy";
    samplesLbl.textContent = "Video keyframes sampled:";
    const samplesInp = document.createElement("input");
    samplesInp.type = "number";
    samplesInp.min = "2";
    samplesInp.max = "24";
    samplesInp.className = "mmx-hw__input";
    samplesInp.style.width = "64px";
    samplesInp.value = String(state.video_samples);
    samplesInp.onchange = () => {
        state.video_samples = Math.max(2, Math.min(24, Math.round(Number(samplesInp.value) || 12)));
        samplesInp.value = String(state.video_samples);
    };
    samplesRow.append(samplesLbl, samplesInp);
    extraBody.append(trigInp, negTa, samplesRow);
    extraDetails.append(extraSum, extraBody);

    // Compact 1-row Collapsible Model & GPU Card (with 16px model icon)
    const modelCard = document.createElement("div");
    modelCard.className = "mmx-hw__model-card";
    const modelRowBtn = document.createElement("button");
    modelRowBtn.type = "button";
    modelRowBtn.className = "mmx-hw__model-row";
    modelRowBtn.setAttribute("aria-expanded", "false");
    const modelIcoWrap = document.createElement("span");
    modelIcoWrap.className = "mmx-hw__model-ico";
    modelIcoWrap.appendChild(createIcon("model", 16));
    const modelRowMain = document.createElement("div");
    modelRowMain.className = "mmx-hw__model-row-main";
    const modelRowSub = document.createElement("span");
    modelRowSub.className = "mmx-hw__model-row-sub";
    const modelRowName = document.createElement("span");
    modelRowName.className = "mmx-hw__model-row-name";
    modelRowMain.append(modelRowSub, modelRowName);
    const modelRowRight = document.createElement("div");
    modelRowRight.className = "mmx-hw__row";
    const privacyPill = document.createElement("span");
    privacyPill.className = "mmx-hw__pill";
    const modelChevron = createIcon("chevron", 15);
    modelRowRight.append(privacyPill, modelChevron);
    modelRowBtn.append(modelIcoWrap, modelRowMain, modelRowRight);

    const modelDrawer = document.createElement("div");
    modelDrawer.className = "mmx-hw__model-drawer";
    modelDrawer.hidden = true;

    const provSel = document.createElement("select");
    provSel.className = "mmx-hw__select";
    provSel.style.maxWidth = "none";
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
        renderModelSummary();
        renderFooterState();
    };

    const modelInp = document.createElement("input");
    modelInp.type = "text";
    modelInp.className = "mmx-hw__input";
    modelInp.placeholder = "Model ID (blank = server default)";
    modelInp.value = state.model;
    modelInp.oninput = () => {
        state.model = modelInp.value.trim();
        saveModelPrefs(state);
        renderModelSummary();
    };

    const baseInp = document.createElement("input");
    baseInp.type = "text";
    baseInp.className = "mmx-hw__input";
    baseInp.placeholder = "Server URL (blank = default)";
    baseInp.value = state.base_url;
    baseInp.oninput = () => { state.base_url = baseInp.value.trim(); saveModelPrefs(state); };

    const keyEnvWrap = document.createElement("div");
    keyEnvWrap.style.display = "flex";
    keyEnvWrap.style.flexDirection = "column";
    keyEnvWrap.style.gap = "5px";
    const keyEnvInp = document.createElement("input");
    keyEnvInp.type = "text";
    keyEnvInp.className = "mmx-hw__input";
    keyEnvInp.placeholder = "API key env var NAME (e.g. OPENAI_API_KEY)";
    keyEnvInp.value = state.api_key_env;
    keyEnvInp.oninput = () => {
        const val = keyEnvInp.value.trim();
        if (val && isLikelySecretKey(val)) {
            keyEnvInp.value = "";
            state.api_key_env = "";
            setError({ message: "Do not paste a raw API key here — enter the environment variable NAME (e.g. OPENAI_API_KEY)." });
            return;
        }
        state.api_key_env = val;
    };
    const keysChipsRow = document.createElement("div");
    keysChipsRow.className = "mmx-hw__keys-row";
    keyEnvWrap.append(keyEnvInp, keysChipsRow);

    const mediaSel = document.createElement("select");
    mediaSel.className = "mmx-hw__select";
    mediaSel.style.maxWidth = "none";
    for (const m of WRITER_MEDIA_OPTIONS) {
        const o = document.createElement("option");
        o.value = m.id;
        o.textContent = m.label;
        mediaSel.appendChild(o);
    }
    mediaSel.value = state.media;
    mediaSel.onchange = () => { state.media = mediaSel.value; };

    const gpuRow = document.createElement("div");
    gpuRow.className = "mmx-hw__row";
    const vramInp = document.createElement("input");
    vramInp.type = "number";
    vramInp.min = "0";
    vramInp.max = "2000";
    vramInp.step = "1";
    vramInp.className = "mmx-hw__input";
    vramInp.style.width = "88px";
    vramInp.placeholder = "VRAM GB";
    vramInp.value = state.vram_gb;
    vramInp.onchange = () => { state.vram_gb = vramInp.value.trim(); fetchModels(); };
    const btnRefreshModels = document.createElement("button");
    btnRefreshModels.type = "button";
    btnRefreshModels.className = "mmx-hw__btn mmx-hw__btn--sm";
    btnRefreshModels.textContent = "Refresh GPU / Models";
    btnRefreshModels.onclick = () => fetchModels();
    gpuRow.append(vramInp, btnRefreshModels);

    const gpuBox = document.createElement("div");
    gpuBox.className = "mmx-hw__gpu-box";
    gpuBox.textContent = "Checking local GPU & Ollama…";

    // Sampling options collapsible
    const optsDetails = document.createElement("details");
    optsDetails.className = "mmx-hw__details";
    const optsSum = document.createElement("summary");
    optsSum.textContent = "Sampling options (temperature, max tokens, unload)";
    const optsGrid = document.createElement("div");
    optsGrid.style.display = "grid";
    optsGrid.style.gridTemplateColumns = "1fr 1fr";
    optsGrid.style.gap = "6px";
    const mkNum = (lbl, key, min, max, step) => {
        const w = document.createElement("label");
        w.className = "mmx-hw__field";
        const s = document.createElement("span");
        s.className = "mmx-hw__subcopy";
        s.textContent = lbl;
        const inp = document.createElement("input");
        inp.type = "number";
        inp.className = "mmx-hw__input";
        inp.min = String(min);
        inp.max = String(max);
        inp.step = String(step);
        inp.value = String(state.options[key]);
        inp.onchange = () => { state.options[key] = Number(inp.value); };
        w.append(s, inp);
        return w;
    };
    const mkChk = (lbl, key) => {
        const w = document.createElement("label");
        w.className = "mmx-hw__row";
        w.style.fontSize = "11px";
        const c = document.createElement("input");
        c.type = "checkbox";
        c.checked = Boolean(state.options[key]);
        c.onchange = () => { state.options[key] = c.checked; };
        w.append(c, document.createTextNode(lbl));
        return w;
    };
    optsGrid.append(
        mkNum("Temperature", "temperature", 0, 2, 0.05),
        mkNum("Max tokens", "max_tokens", 256, 16384, 128),
        mkNum("Seed", "seed", 0, 2147483647, 1),
        mkNum("Timeout (s)", "timeout_s", 5, 1800, 10),
        mkChk("Repair invalid output", "repair"),
        mkChk("Unload Ollama after", "unload_after"),
        mkChk("Free ComfyUI VRAM first", "free_vram_first"),
    );
    optsDetails.append(optsSum, optsGrid);

    modelDrawer.append(provSel, modelInp, baseInp, keyEnvWrap, mediaSel, gpuRow, gpuBox, optsDetails);
    modelCard.append(modelRowBtn, modelDrawer);

    const toggleModelDrawer = (forceOpen = null) => {
        state.modelDrawerOpen = forceOpen === null ? !state.modelDrawerOpen : Boolean(forceOpen);
        modelDrawer.hidden = !state.modelDrawerOpen;
        modelRowBtn.setAttribute("aria-expanded", String(state.modelDrawerOpen));
        modelChevron.style.transform = state.modelDrawerOpen ? "rotate(180deg)" : "";
        if (state.modelDrawerOpen) {
            fetchKeys();
            if (!state.modelsData) fetchModels();
        }
    };
    modelRowBtn.onclick = () => toggleModelDrawer();

    // Populate Settings popover with quick settings summary + open-model-drawer shortcut & key status
    const settingsNote = document.createElement("div");
    settingsNote.className = "mmx-hw__subcopy";
    settingsNote.textContent = "Configure provider, server URL, API key env var, or sampling options.";
    const settingsOpenModel = document.createElement("button");
    settingsOpenModel.type = "button";
    settingsOpenModel.className = "mmx-hw__btn mmx-hw__btn--sm";
    settingsOpenModel.append(createIcon("model", 15), document.createTextNode("Open model & GPU settings"));
    settingsOpenModel.onclick = () => {
        closeAllMenus();
        toggleModelDrawer(true);
        modelCard.scrollIntoView?.({ block: "nearest" });
    };
    const settingsOpenExtra = document.createElement("button");
    settingsOpenExtra.type = "button";
    settingsOpenExtra.className = "mmx-hw__btn mmx-hw__btn--sm";
    settingsOpenExtra.append(createIcon("settings", 15), document.createTextNode("Trigger line, negative & keyframes"));
    settingsOpenExtra.onclick = () => {
        closeAllMenus();
        extraDetails.open = true;
        extraDetails.scrollIntoView?.({ block: "nearest" });
    };
    const settingsResetFab = document.createElement("button");
    settingsResetFab.type = "button";
    settingsResetFab.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
    settingsResetFab.textContent = "Reset floating button position";
    settingsResetFab.onclick = () => {
        try { localStorage.removeItem(FAB_PREF_KEY); } catch (_e) { /* ignore */ }
        window.dispatchEvent(new Event("resize"));
        closeAllMenus();
    };
    settingsHost.append(settingsNote, settingsOpenModel, settingsOpenExtra, settingsResetFab);

    const presetsSlot = document.createElement("div");

    paneLeft.append(
        mediaSecHdr,
        shotInfo,
        mediaFilters,
        kfWarn,
        warningsWrap,
        mediaGrid,
        keyframesWrap,
        fileInput,
        presetsSlot,
        controlsGrid,
        briefField,
        extraDetails,
        modelCard,
    );

    // ── Right Pane: Highlighted Prompt Studio + Insert Chips + Hover-Peek + Refine ───────
    const chipsBar = document.createElement("div");
    chipsBar.className = "mmx-hw__chips-bar";
    chipsBar.style.display = "none";

    const editorWrap = document.createElement("div");
    editorWrap.className = "mmx-hw__editor-wrap";
    const editorMirror = document.createElement("div");
    editorMirror.className = "mmx-hw__editor-mirror";
    editorMirror.setAttribute("aria-hidden", "true");
    const promptTa = document.createElement("textarea");
    promptTa.className = "mmx-hw__editor-ta";
    promptTa.spellcheck = false;
    promptTa.placeholder = "Generated MiniMax H3 prompt appears here. Fully editable with live syntax highlights — Apply writes to your selected target node.";
    promptTa.value = state.last_prompt;

    const peekCard = document.createElement("div");
    peekCard.className = "mmx-hw__peek";
    peekCard.hidden = true;
    const peekImg = document.createElement("img");
    peekImg.alt = "";
    const peekCopy = document.createElement("div");
    peekCopy.className = "mmx-hw__peek-copy";
    const peekTag = document.createElement("strong");
    const peekMeta = document.createElement("span");
    peekCopy.append(peekTag, peekMeta);
    peekCard.append(peekImg, peekCopy);

    editorWrap.append(editorMirror, promptTa, peekCard);

    const seesPane = document.createElement("div");
    seesPane.className = "mmx-hw__sees-pane";
    seesPane.hidden = true;
    seesPane.textContent = "Click 'What model sees' to inspect the exact system/user payload sent to the prompt model.";

    const metaStrip = document.createElement("div");
    metaStrip.className = "mmx-hw__meta-strip";
    const metaCounts = document.createElement("span");
    const auditStrip = document.createElement("div");
    auditStrip.className = "mmx-hw__row";
    metaStrip.append(metaCounts, auditStrip);

    const dynNote = document.createElement("div");
    dynNote.className = "mmx-hw__note";
    dynNote.style.display = "none";

    // Inline Refine bar + Restore before Refine
    const refineControlsRow = document.createElement("div");
    refineControlsRow.className = "mmx-hw__row";
    refineControlsRow.style.justifyContent = "space-between";
    const refineLeft = document.createElement("div");
    refineLeft.className = "mmx-hw__row";
    const btnToggleRefine = document.createElement("button");
    btnToggleRefine.type = "button";
    btnToggleRefine.className = "mmx-hw__btn mmx-hw__btn--sm";
    btnToggleRefine.append(createIcon("refine", 15), document.createTextNode("Refine"));
    const btnRestoreRefine = document.createElement("button");
    btnRestoreRefine.type = "button";
    btnRestoreRefine.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
    btnRestoreRefine.textContent = "Restore previous";
    btnRestoreRefine.style.display = "none";
    const applyStatus = document.createElement("span");
    applyStatus.className = "mmx-hw__pill";
    applyStatus.style.display = "none";
    refineLeft.append(btnToggleRefine, btnRestoreRefine, applyStatus);

    const refineRight = document.createElement("div");
    refineRight.className = "mmx-hw__row";
    const btnCopyP = document.createElement("button");
    btnCopyP.type = "button";
    btnCopyP.className = "mmx-hw__btn mmx-hw__btn--sm";
    btnCopyP.append(createIcon("copy", 15), document.createTextNode("Copy prompt"));
    const btnCopyN = document.createElement("button");
    btnCopyN.type = "button";
    btnCopyN.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
    btnCopyN.append(createIcon("copy", 14), document.createTextNode("Copy negative"));
    refineRight.append(btnCopyP, btnCopyN);
    refineControlsRow.append(refineLeft, refineRight);

    const refineBar = document.createElement("div");
    refineBar.className = "mmx-hw__refine-bar";
    refineBar.hidden = true;
    const refineInp = document.createElement("input");
    refineInp.type = "text";
    refineInp.className = "mmx-hw__input";
    refineInp.style.flex = "1 1 auto";
    refineInp.placeholder = "Refine instruction (e.g. Keep lips closed on quiet frames, remove wet highlights.)";
    const btnRefineGo = document.createElement("button");
    btnRefineGo.type = "button";
    btnRefineGo.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--accent-soft";
    btnRefineGo.textContent = "Apply refine";
    refineBar.append(refineInp, btnRefineGo);

    const checksSlot = document.createElement("div");
    const versionsSlot = document.createElement("div");
    versionsSlot.style.display = "none";
    versionsSlot.style.flex = "1 1 auto";
    versionsSlot.style.minHeight = "0";
    versionsSlot.style.flexDirection = "column";

    const variantsSlot = document.createElement("div");
    variantsSlot.style.display = "none";
    variantsSlot.style.flex = "1 1 auto";
    variantsSlot.style.minHeight = "0";
    variantsSlot.style.flexDirection = "column";

    const judgeSlot = document.createElement("div");
    judgeSlot.style.display = "none";
    judgeSlot.style.flex = "1 1 auto";
    judgeSlot.style.minHeight = "0";
    judgeSlot.style.flexDirection = "column";

    paneRight.append(chipsBar, editorWrap, versionsSlot, variantsSlot, judgeSlot, seesPane, metaStrip, checksSlot, dynNote, refineControlsRow, refineBar);

    // ── Footer Bar (58px: Free ComfyUI VRAM + plain status left | Undo + Apply + Generate right)
    const ftr = document.createElement("div");
    ftr.className = "mmx-hw__ftr";
    const ftrLeft = document.createElement("div");
    ftrLeft.className = "mmx-hw__ftr-left";
    const btnFreeVram = document.createElement("button");
    btnFreeVram.type = "button";
    btnFreeVram.className = "mmx-hw__btn mmx-hw__btn--sm";
    btnFreeVram.dataset.action = "free-vram";
    btnFreeVram.append(createIcon("vram", 15), document.createTextNode("Free ComfyUI VRAM"));
    btnFreeVram.title = "Unload ComfyUI models from GPU memory (POST /free)";
    const btnUnload = document.createElement("button");
    btnUnload.type = "button";
    btnUnload.className = "mmx-hw__btn mmx-hw__btn--sm";
    btnUnload.textContent = "Unload Ollama";
    btnUnload.style.display = "none";
    const queuePill = document.createElement("span");
    queuePill.className = "mmx-hw__pill";
    queuePill.textContent = "Ready";
    const lanePill = document.createElement("span");
    lanePill.className = "mmx-hw__pill";
    lanePill.style.display = "none";
    ftrLeft.append(btnFreeVram, btnUnload, queuePill, lanePill);

    const ftrRight = document.createElement("div");
    ftrRight.className = "mmx-hw__ftr-right";
    const btnUndo = document.createElement("button");
    btnUndo.type = "button";
    btnUndo.className = "mmx-hw__btn mmx-hw__btn--ghost";
    btnUndo.dataset.action = "undo";
    btnUndo.append(createIcon("undo", 15), document.createTextNode("Undo"));
    btnUndo.disabled = true;
    btnUndo.style.display = "none";
    const btnApply = document.createElement("button");
    btnApply.type = "button";
    btnApply.className = "mmx-hw__btn mmx-hw__btn--lg mmx-hw__btn--accent-soft";
    btnApply.dataset.action = "apply";
    const btnApplyLbl = document.createElement("span");
    btnApplyLbl.textContent = "Apply";
    btnApply.append(createIcon("check", 16), btnApplyLbl);
    const btnGenerate = document.createElement("button");
    btnGenerate.type = "button";
    btnGenerate.className = "mmx-hw__btn mmx-hw__btn--lg mmx-hw__btn--primary";
    btnGenerate.dataset.action = "generate";
    btnGenerate.append(createIcon("generate", 16), document.createTextNode("Generate prompt"));
    ftrRight.append(btnUndo, btnApply, btnGenerate);
    ftr.append(ftrLeft, ftrRight);

    const resizeHandle = document.createElement("div");
    resizeHandle.className = "mmx-hw__resize";

    win.append(hdr, subBar, bannerStack, body, ftr, resizeHandle);

    function closeAllMenus() {
        targetMenu.hidden = true;
        targetBtn.setAttribute("aria-expanded", "false");
        guidesMenu.hidden = true;
        btnGuides.setAttribute("aria-expanded", "false");
        settingsMenu.hidden = true;
        btnSettings.setAttribute("aria-expanded", "false");
        ratioMenu.hidden = true;
        ratioBtn.setAttribute("aria-expanded", "false");
        presetsCtrl?.closeMenus?.();
        for (const cm of win.querySelectorAll(".mmx-hw__card-menu")) cm.hidden = true;
    }

    targetBtn.onclick = (e) => {
        e.stopPropagation();
        const next = targetMenu.hidden;
        closeAllMenus();
        if (next) {
            renderTargets();
            targetMenu.hidden = false;
            targetBtn.setAttribute("aria-expanded", "true");
        }
    };
    btnGuides.onclick = (e) => {
        e.stopPropagation();
        const next = guidesMenu.hidden;
        closeAllMenus();
        guidesMenu.hidden = !next;
        btnGuides.setAttribute("aria-expanded", String(next));
    };
    btnSettings.onclick = (e) => {
        e.stopPropagation();
        const next = settingsMenu.hidden;
        closeAllMenus();
        settingsMenu.hidden = !next;
        btnSettings.setAttribute("aria-expanded", String(next));
    };

    // Prevent canvas shortcuts while interacting inside window & close popovers on outside click
    win.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        if (!e.target.closest(".mmx-hw__picker-wrap, .mmx-hw__choice, .mmx-hw__card-more, .mmx-hw__card-menu")) {
            closeAllMenus();
        }
    });
    win.addEventListener("keydown", (e) => {
        if (e.key === "Escape") {
            const anyOpen = !ratioMenu.hidden || !targetMenu.hidden || !guidesMenu.hidden || !settingsMenu.hidden
                || Array.from(win.querySelectorAll(".mmx-hw__card-menu")).some((m) => !m.hidden);
            if (anyOpen) {
                closeAllMenus();
                e.stopPropagation();
                return;
            }
            e.preventDefault();
            e.stopPropagation();
            close();
            return;
        }
        e.stopPropagation();
    });

    // Drag & Resize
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
        btnShade.textContent = "";
        btnShade.appendChild(createIcon(shaded ? "unshade" : "shade", 16));
        btnShade.setAttribute("aria-label", shaded ? "Expand window" : "Collapse window");
        btnShade.title = shaded ? "Expand window" : "Collapse window";
        applyRect();
    };
    btnMax.onclick = () => {
        maximized = !maximized;
        if (maximized) preMaxRect = { ...rect };
        else if (preMaxRect) rect = preMaxRect;
        btnMax.textContent = "";
        btnMax.appendChild(createIcon(maximized ? "restore" : "maximize", 15));
        btnMax.setAttribute("aria-label", maximized ? "Restore window size" : "Maximize window");
        btnMax.title = maximized ? "Restore window size" : "Maximize window";
        applyRect();
    };

    // ── Highlighting + Scroll Sync + Hover-Peek ──────────────────────────────────────────
    function syncEditorHighlights() {
        highlighter.paint(editorMirror, promptTa.value, "official", state.diagRanges);
        editorMirror.scrollTop = promptTa.scrollTop;
        editorMirror.scrollLeft = promptTa.scrollLeft;
        metaCounts.textContent = formatCountMeta(promptTa.value, state.usage);
        syncApplyAndSyncDot();
    }

    function showStatusPill(text, tone = "") {
        applyStatus.style.display = text ? "" : "none";
        applyStatus.dataset.tone = tone;
        applyStatus.textContent = String(text || "");
    }

    function applyStatePatch(next, { fromPreset = null, fromDraft = false } = {}) {
        if (!next || typeof next !== "object") return;
        const prevMode = state.mode;
        if (next.mode && WRITER_MODES.includes(next.mode) && next.mode !== prevMode) {
            state.mode = next.mode;
            for (const [m, b] of modeButtons) b.setAttribute("aria-selected", String(m === state.mode));
        }
        if (typeof next.brief === "string") {
            state.brief = next.brief;
            briefTa.value = state.brief;
            syncBriefCount();
        }
        if (typeof next.negative === "string") {
            state.negative = next.negative;
            negTa.value = state.negative;
        }
        if (typeof next.trigger_line === "string") {
            state.trigger_line = next.trigger_line;
            trigInp.value = state.trigger_line;
        }
        if (typeof next.video_role === "string") state.video_role = next.video_role;
        if (typeof next.media === "string") {
            state.media = next.media;
            mediaSel.value = state.media;
        }
        if (typeof next.ratio === "string") {
            state.ratio = next.ratio;
            syncRatioBtn();
        }
        if (next.seconds !== undefined && next.seconds !== "") {
            state.seconds = String(next.seconds);
            durRange.value = String(Math.max(1, Math.min(15, Number(state.seconds) || 6)));
            syncDurTrack();
        }
        if (typeof next.provider === "string") {
            state.provider = next.provider;
            provSel.value = state.provider;
        }
        if (typeof next.model === "string") {
            state.model = next.model;
            modelInp.value = state.model;
        }
        if (next.options && typeof next.options === "object") {
            state.options = { ...state.options, ...next.options };
        }
        if (typeof next.instruction === "string" && next.instruction) {
            refineInp.value = next.instruction;
        }
        if (typeof next.last_prompt === "string" && (fromDraft || !fromPreset)) {
            state.last_prompt = next.last_prompt;
            promptTa.value = next.last_prompt;
        }
        syncRelevantControls();
        renderModelSummary();
        renderRefs();
        syncEditorHighlights();
        renderFooterState();
        persistMeta();
        checksCtrl.scheduleCheck(150);
    }

    const checksCtrl = createChecksController({
        state,
        promptTa,
        apiCall,
        onPromptMutated: (nextText) => {
            state.last_prompt = nextText;
            state.prompt_for_dynamic_box = nextText;
            syncEditorHighlights();
            persistMeta();
            presetsCtrl.scheduleDraftSave();
        },
        onDiagnosticsChanged: (ranges) => {
            state.diagRanges = ranges || [];
            highlighter.setDiagnostics(editorMirror, state.diagRanges);
        },
        openRefineWith: (sentence) => {
            state.refineOpen = true;
            refineBar.hidden = false;
            refineInp.value = sentence;
            refineInp.focus();
        },
    });
    checksSlot.appendChild(checksCtrl.el);

    const versionsCtrl = createVersionsController({
        state,
        apiCall,
        getWorkflowId: () => computeWorkflowId(app),
        getPrompt: () => promptTa.value,
        setPromptAndMeta: ({ prompt, negative, prompt_for_dynamic_box, dynamic_box_note }) => {
            state.last_prompt = prompt || "";
            state.last_negative = negative || "";
            state.prompt_for_dynamic_box = prompt_for_dynamic_box || state.last_prompt;
            state.dynamic_box_note = dynamic_box_note || "";
            promptTa.value = state.last_prompt;
            if (negative != null) { state.negative = negative; negTa.value = negative; }
            setRightView("prompt");
            syncEditorHighlights();
            renderAudit();
            renderFooterState();
            persistMeta();
            presetsCtrl.scheduleDraftSave();
        },
        applySettingsFromVersion: (settings, brief) => {
            const patch = { ...(settings || {}) };
            if (typeof brief === "string" && brief) patch.brief = brief;
            applyStatePatch(patch);
        },
        onError: (err) => setError(err),
        onStatus: (msg, tone) => showStatusPill(msg, tone),
        onBeforeRefineLoaded: (before) => {
            if (before?.text && !state.prev_prompt_before_refine) {
                state.prev_prompt_before_refine = String(before.text);
                renderFooterState();
            }
        },
        runLiveCheck: () => checksCtrl.runCheckNow(),
    });
    versionsSlot.appendChild(versionsCtrl.el);
    versionsCtrl.el.hidden = false;

    const presetsCtrl = createPresetsDraftsController({
        state,
        apiCall,
        getWorkflowId: () => computeWorkflowId(app),
        getPrompt: () => promptTa.value,
        applyStatePatch,
        onError: (err) => setError(err),
        onStatus: (msg, tone) => showStatusPill(msg, tone),
        closeOtherMenus: () => {
            targetMenu.hidden = true;
            guidesMenu.hidden = true;
            settingsMenu.hidden = true;
            ratioMenu.hidden = true;
        },
    });
    presetsSlot.appendChild(presetsCtrl.el);

    const mediaToolsCtrl = createMediaToolsController({
        state,
        api,
        apiCall,
        onError: (err) => setError(err),
        onStatus: (msg, tone) => showStatusPill(msg, tone),
        onAddGeneratedFile: async (fileObj) => {
            if (!fileObj?.name) return;
            state.pickedFiles.push({
                kind: fileObj.kind || "image",
                name: fileObj.name,
                subfolder: fileObj.subfolder ?? "",
                type: fileObj.type || "output",
                sound: true,
            });
            await syncPickedFilesToServer();
            showStatusPill(`Added ${fileObj.name}`, "ok");
        },
        onSendToLoader: (result) => {
            const cls = result?.loader?.class;
            const inpName = result?.loader?.input;
            const val = result?.value;
            const rootG = app.rootGraph || app.graph;
            const nodes = rootG?._nodes || rootG?.nodes || [];
            const hit = nodes.find((n) => String(n?.type || n?.comfyClass || "") === cls);
            const w = hit?.widgets?.find((x) => x && x.name === inpName);
            if (hit && w && val) {
                w.value = val;
                w.callback?.(val, app.canvas, hit);
                hit.setDirtyCanvas?.(true, true);
                showStatusPill(`Set ${cls}.${inpName}`, "ok");
            } else {
                showStatusPill(`Add a ${cls || "Loader"} node or paste: ${val || ""}`, "warn");
            }
        },
    });
    win.appendChild(mediaToolsCtrl.el);
    btnCollage.onclick = () => mediaToolsCtrl.openCollageModal();

    const variantsCtrl = createVariantsController({
        state,
        app,
        api,
        apiCall,
        buildBaseRequest: (opts) => buildRequestObject(state, opts),
        queuePartial: (p, q) => queuePartial(p, q),
        canRunNow: (prov) => canRunNowLane(prov),
        getWorkflowId: () => computeWorkflowId(app),
        onUseVariant: (v) => {
            state.last_prompt = v.prompt || v.text || "";
            state.last_negative = v.negative || "";
            state.prompt_for_dynamic_box = v.prompt_for_dynamic_box || state.last_prompt;
            state.dynamic_box_note = v.dynamic_box_note || "";
            state.audit = v.audit || null;
            promptTa.value = state.last_prompt;
            setRightView("prompt");
            syncEditorHighlights();
            renderAudit();
            persistMeta();
            checksCtrl.runCheckNow();
            presetsCtrl.scheduleDraftSave();
            showStatusPill(`Loaded variant #${(v.n ?? 0) + 1}`, "ok");
        },
        onDiffVariant: (v) => {
            setRightView("versions");
            versionsCtrl.runDiff(v.version_id, { text: promptTa.value }, `Diff: Variant #${(v.n ?? 0) + 1} → Editor`);
        },
        onPickVariant: (v) => {
            setRightView("versions");
            versionsCtrl.openPickBuilder(v.version_id);
        },
        onError: (err, retry) => setError(err, retry),
        onStatus: (msg, tone) => showStatusPill(msg, tone),
        onRefreshVersions: () => versionsCtrl.refresh(),
    });
    variantsSlot.appendChild(variantsCtrl.el);
    variantsCtrl.el.hidden = false;

    const judgeCtrl = createJudgeController({
        state,
        app,
        api,
        apiCall,
        getPrompt: () => promptTa.value,
        queuePartial: (p, q) => queuePartial(p, q),
        canRunNow: (prov) => canRunNowLane(prov),
        openRefineWith: (sentence) => {
            setRightView("prompt");
            state.refineOpen = true;
            refineBar.hidden = false;
            refineInp.value = sentence;
            refineInp.focus();
        },
        onError: (err, retry) => setError(err, retry),
        onStatus: (msg, tone) => showStatusPill(msg, tone),
    });
    judgeSlot.appendChild(judgeCtrl.el);
    judgeCtrl.el.hidden = false;

    const sequenceWs = createSequenceWorkspace({
        state,
        app,
        api,
        apiCall,
        queuePartial: (p, q) => queuePartial(p, q),
        canRunNow: (prov) => canRunNowLane(prov),
        onError: (err, retry) => setError(err, retry),
        onStatus: (msg, tone) => showStatusPill(msg, tone),
    });
    const musicWs = createMusicWorkspace({
        state,
        app,
        api,
        apiCall,
        queuePartial: (p, q) => queuePartial(p, q),
        canRunNow: (prov) => canRunNowLane(prov),
        onError: (err, retry) => setError(err, retry),
        onStatus: (msg, tone) => showStatusPill(msg, tone),
    });
    win.insertBefore(sequenceWs.el, ftr);
    win.insertBefore(musicWs.el, ftr);

    function setWorkspace(ws) {
        state.workspace = ws;
        const isSingle = ws === "single";
        const isSeq = ws === "sequence";
        const isMusic = ws === "music";
        win.classList.toggle("mmx-hw--alt-ws", !isSingle);
        subBar.style.display = isSingle ? "" : "none";
        body.style.display = isSingle ? "" : "none";
        ftr.style.display = isSingle ? "" : "none";
        targetWrap.style.display = isSingle ? "" : "none";
        btnPull.style.display = isSingle ? "" : "none";
        sequenceWs.el.hidden = !isSeq;
        musicWs.el.hidden = !isMusic;
        for (const [id, b] of wsButtons) b.setAttribute("aria-selected", String(id === ws));
        if (isSeq) sequenceWs.open();
        if (isMusic) musicWs.open();
    }

    function updatePeekAtCaret() {
        const tag = findRefTagAtOffset(promptTa.value, promptTa.selectionStart);
        if (!tag) {
            peekCard.hidden = true;
            return;
        }
        const hit = [...state.refs, ...state.keyframes].find(
            (r) => String(r.tag || "").toLowerCase() === tag.toLowerCase(),
        );
        if (!hit) {
            peekCard.hidden = true;
            return;
        }
        peekTag.textContent = hit.tag || tag;
        const dims = hit.width && hit.height ? `${hit.width}×${hit.height}` : (hit.kind || "ref");
        peekMeta.textContent = `${dims}${hit.role ? ` · ${hit.role}` : ""}`;
        if (hit.asset && hit.ready && hit.kind !== "audio") {
            peekImg.src = api.apiURL ? api.apiURL(hit.asset) : hit.asset;
            peekImg.style.display = "";
        } else {
            peekImg.style.display = "none";
        }
        peekCard.hidden = false;
    }

    promptTa.oninput = () => {
        state.last_prompt = promptTa.value;
        state.prompt_for_dynamic_box = promptTa.value;
        syncEditorHighlights();
        updatePeekAtCaret();
        persistMeta();
        checksCtrl.scheduleCheck(300);
        presetsCtrl.scheduleDraftSave();
    };
    promptTa.onscroll = () => {
        editorMirror.scrollTop = promptTa.scrollTop;
        editorMirror.scrollLeft = promptTa.scrollLeft;
    };
    promptTa.addEventListener("keyup", updatePeekAtCaret);
    promptTa.addEventListener("click", updatePeekAtCaret);
    promptTa.addEventListener("blur", () => { peekCard.hidden = true; });

    function setRightView(view) {
        state.rightView = view;
        const isPrompt = view === "prompt";
        const isVersions = view === "versions";
        const isVariants = view === "variants";
        const isJudge = view === "judge";
        const isSees = view === "sees";
        editorWrap.style.display = isPrompt ? "" : "none";
        chipsBar.style.display = (isPrompt && chipsBar.childElementCount > 0) ? "flex" : "none";
        checksSlot.style.display = isPrompt ? "" : "none";
        versionsSlot.style.display = isVersions ? "flex" : "none";
        variantsSlot.style.display = isVariants ? "flex" : "none";
        judgeSlot.style.display = isJudge ? "flex" : "none";
        seesPane.hidden = !isSees;
        tabPromptBtn.setAttribute("aria-pressed", String(isPrompt));
        tabVersionsBtn.setAttribute("aria-pressed", String(isVersions));
        tabVariantsBtn.setAttribute("aria-pressed", String(isVariants));
        tabJudgeBtn.setAttribute("aria-pressed", String(isJudge));
        tabSeesBtn.setAttribute("aria-pressed", String(isSees));
        if (isVersions) versionsCtrl.refresh();
    }
    tabPromptBtn.onclick = () => setRightView("prompt");
    tabVersionsBtn.onclick = () => setRightView("versions");
    tabVariantsBtn.onclick = () => setRightView("variants");
    tabJudgeBtn.onclick = () => setRightView("judge");
    tabSeesBtn.onclick = () => runAssemble();

    // ── Mode Switching (with per-mode in-memory drafts) ──────────────────────────────────
    function switchMode(nextMode) {
        if (!nextMode || nextMode === state.mode) return;
        state.draftsByMode[state.mode] = {
            brief: state.brief,
            prompt: promptTa.value,
            negative: state.negative,
        };
        state.mode = nextMode;
        for (const [m, b] of modeButtons) {
            b.setAttribute("aria-selected", String(m === state.mode));
        }
        const saved = state.draftsByMode[state.mode];
        if (saved) {
            state.brief = saved.brief;
            briefTa.value = state.brief;
            syncBriefCount();
            state.last_prompt = saved.prompt;
            promptTa.value = state.last_prompt;
            state.negative = saved.negative;
            negTa.value = state.negative;
            syncEditorHighlights();
        }
        renderRefs();
        persistMeta();
        checksCtrl.scheduleCheck(200);
        presetsCtrl.scheduleDraftSave();
        versionsCtrl.loadBeforeRefine();
        if (state.rightView === "versions") versionsCtrl.refresh();
    }

    // ── Helpers ──────────────────────────────────────────────────────────────────────────
    function persistMeta() {
        saveWorkflowMeta(app.rootGraph || app.graph, state);
    }

    function targetKey(t) {
        return t ? `${t.id}::${t.widgetName || "prompt"}` : "";
    }

    function syncApplyAndSyncDot() {
        const empty = !String(promptTa.value || "").trim();
        btnApply.disabled = empty || !state.target?.id;
        btnCopyP.disabled = empty;
        const status = targetSyncStatus(app.rootGraph || app.graph, state.target, promptTa.value);
        syncDot.dataset.state = status;
        syncTag.dataset.state = status;
        if (status === "synced") {
            syncTag.textContent = "Synced";
            syncTag.style.display = "";
        } else if (status === "dirty") {
            syncTag.textContent = "Modified";
            syncTag.style.display = "";
        } else {
            syncTag.textContent = "";
            syncTag.style.display = "none";
        }
        syncDot.title = status === "synced"
            ? "Prompt matches target node"
            : status === "dirty"
                ? "Modified — click Apply to write to target node"
                : "No target widget loaded";
    }

    function updateApplyLabel() {
        const t = state.target;
        btnApplyLbl.textContent = formatApplyButtonLabel(t);
        btnApply.title = t ? `Write prompt to ${formatTargetOptionLabel(t)}` : "Select a target prompt box";
        targetBtnLbl.textContent = t ? formatTargetOptionLabel(t) : "No prompt box in graph";
        syncApplyAndSyncDot();
    }

    function refreshGraphTargets() {
        const root = app.rootGraph || app.graph;
        const graphTargets = collectPromptTargets(root);
        const serverById = new Map((state.serverTargets || []).map((st) => [String(st.id), st]));
        state.targets = graphTargets.map((gt) => {
            const st = serverById.get(String(gt.id));
            return st ? { ...st, ...gt, prompt: st.prompt } : gt;
        });

        let selected = state.targets.find(
            (t) => String(t.id) === String(state.target_id)
                && (!state.target_widget || t.widgetName === state.target_widget),
        );
        if (!selected && state.targets.length) selected = state.targets[0];
        if (selected) {
            state.target = selected;
            state.target_id = String(selected.id);
            state.target_widget = selected.widgetName || "prompt";
        } else {
            state.target = null;
        }
        if (state.target?.isRef2VA) {
            state.ref_source_id = String(state.target.id);
        } else if (!state.targets.some((t) => t.isRef2VA && String(t.id) === String(state.ref_source_id))) {
            const firstRef = state.targets.find((t) => t.isRef2VA);
            state.ref_source_id = firstRef ? String(firstRef.id) : "";
        }
        updateApplyLabel();
    }

    function renderTargets() {
        targetMenu.textContent = "";
        if (!state.targets.length) {
            const empty = document.createElement("div");
            empty.className = "mmx-hw__subcopy";
            empty.style.padding = "8px 10px";
            empty.textContent = "No prompt box found in current workflow.";
            targetMenu.appendChild(empty);
            updateApplyLabel();
            return;
        }
        const root = app.rootGraph || app.graph;
        for (const t of state.targets) {
            const item = document.createElement("button");
            item.type = "button";
            item.className = "mmx-hw__menu-item";
            item.setAttribute("role", "option");
            const k = targetKey(t);
            item.dataset.targetKey = k;
            const isSel = state.target && targetKey(state.target) === k;
            item.setAttribute("aria-selected", String(Boolean(isSel)));

            const main = document.createElement("div");
            main.className = "mmx-hw__menu-item-main";
            const st = document.createElement("strong");
            st.textContent = formatTargetOptionLabel(t);
            const sm = document.createElement("small");
            const bits = [`Widget: ${t.widgetName || "prompt"}`];
            if (t.useOnFrames) bits.push(`Frames: ${t.useOnFrames}`);
            if (t.inSubgraph) bits.push("Inside subgraph");
            sm.textContent = bits.join(" · ");
            main.append(st, sm);

            const stVal = targetSyncStatus(root, t, promptTa.value);
            const tag = document.createElement("span");
            tag.className = "mmx-hw__sync-tag";
            tag.dataset.state = stVal;
            tag.textContent = stVal === "synced" ? "Synced" : stVal === "dirty" ? "Modified" : "";
            if (!tag.textContent) tag.style.display = "none";

            item.append(main, tag);
            item.onclick = () => {
                state.target_id = String(t.id);
                state.target_widget = String(t.widgetName || "prompt");
                closeAllMenus();
                refreshGraphTargets();
                renderTargets();
                persistMeta();
                pullFromWorkflow();
            };
            targetMenu.appendChild(item);
        }
        updateApplyLabel();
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
        if (fix && fix.action !== "none") {
            if (fix.action === "pick_role" && Array.isArray(fix.choices)) {
                for (const c of fix.choices) {
                    const b = document.createElement("button");
                    b.type = "button";
                    b.className = "mmx-hw__btn mmx-hw__btn--sm";
                    b.textContent = c === "lip_guide" ? "Lip guide (drawn)" : "Plain source plate";
                    b.onclick = () => {
                        state.video_role = c;
                        setError(null);
                        if (state.lastAction) state.lastAction();
                    };
                    errActions.appendChild(b);
                }
            } else if (fix.action === "consent_external") {
                const b = document.createElement("button");
                b.type = "button";
                b.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--primary";
                b.textContent = fix.label || `Send to ${fix.host || "host"}`;
                b.onclick = () => {
                    const host = fix.host || "";
                    setError(null);
                    if (state.lastAction) state.lastAction(host);
                };
                errActions.appendChild(b);
            } else if (fix.action === "pick_target" && Array.isArray(fix.targets)) {
                for (const t of fix.targets) {
                    const b = document.createElement("button");
                    b.type = "button";
                    b.className = "mmx-hw__btn mmx-hw__btn--sm";
                    b.textContent = `${t.title || t.class} [${t.id}]`;
                    b.onclick = () => {
                        state.ref_source_id = String(t.id);
                        setError(null);
                        pullFromWorkflow();
                    };
                    errActions.appendChild(b);
                }
            } else if (fix.action === "prepare" || fix.action === "pull") {
                const b = document.createElement("button");
                b.type = "button";
                b.className = "mmx-hw__btn mmx-hw__btn--sm";
                b.textContent = fix.label || "Pull again";
                b.onclick = () => { setError(null); pullFromWorkflow(fix.action === "prepare"); };
                errActions.appendChild(b);
            } else if (fix.action === "open_models" || fix.action === "pick_model") {
                const b = document.createElement("button");
                b.type = "button";
                b.className = "mmx-hw__btn mmx-hw__btn--sm";
                b.textContent = fix.label || "Open model settings";
                b.onclick = () => { setError(null); toggleModelDrawer(true); };
                errActions.appendChild(b);
            }
        }
        const dismiss = document.createElement("button");
        dismiss.type = "button";
        dismiss.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--ghost";
        dismiss.textContent = "Dismiss";
        dismiss.onclick = () => setError(null);
        errActions.appendChild(dismiss);
    }

    function syncRelevantControls() {
        const vis = providerControlVisibility(state.provider);
        modelInp.style.display = vis.showModel ? "" : "none";
        baseInp.style.display = vis.showBaseUrl ? "" : "none";
        keyEnvWrap.style.display = vis.showApiKeyEnv ? "flex" : "none";
        mediaSel.style.display = vis.showMedia ? "" : "none";
        gpuRow.style.display = vis.showLocalGpu ? "flex" : "none";
        gpuBox.style.display = vis.showLocalGpu ? "flex" : "none";
        optsDetails.style.display = vis.showSamplingOpts ? "" : "none";
    }

    function renderModelSummary() {
        const pInfo = WRITER_PROVIDERS.find((p) => p.id === state.provider) || WRITER_PROVIDERS[0];
        modelRowSub.textContent = pInfo.label;
        modelRowName.textContent = state.provider === "template"
            ? "Template (no LLM, instant)"
            : (state.model || "Server default model");
        if (state.provider === "template") {
            privacyPill.textContent = "No LLM";
            privacyPill.dataset.tone = "ok";
        } else if (state.provider === "ollama") {
            const freeGb = state.modelsData?.gpu?.free_gb;
            privacyPill.textContent = freeGb != null ? `Local · ${freeGb} GB free` : "Local only";
            privacyPill.dataset.tone = "ok";
        } else {
            privacyPill.textContent = "Cloud";
            privacyPill.dataset.tone = "warn";
        }
    }

    function renderKeysChips() {
        keysChipsRow.textContent = "";
        const entries = Object.entries(state.keysStatus || {});
        if (!entries.length) return;
        for (const [kName, isSet] of entries) {
            const chip = document.createElement("button");
            chip.type = "button";
            chip.className = "mmx-hw__key-chip";
            chip.dataset.set = String(Boolean(isSet));
            chip.textContent = `${isSet ? "●" : "○"} ${kName}`;
            chip.title = isSet ? `${kName} is configured in server environment (click to use)` : `${kName} is not set in server environment`;
            chip.onclick = () => {
                state.api_key_env = kName;
                keyEnvInp.value = kName;
            };
            keysChipsRow.appendChild(chip);
        }
    }

    function renderFooterState() {
        const running = Boolean(state.job && (state.job.state === "running" || state.job.state === "waiting"));
        btnGenerate.textContent = "";
        if (running) {
            const sp = document.createElement("span");
            sp.className = "mmx-hw__spinner";
            const lbl = document.createElement("span");
            lbl.textContent = state.cancelling
                ? "Cancelling…"
                : (state.job.state === "waiting" ? "Cancel (queued)" : "Cancel");
            btnGenerate.append(sp, lbl);
            btnGenerate.classList.remove("mmx-hw__btn--primary");
            btnGenerate.classList.add("mmx-hw__btn--danger");
            updateFabState({ status: "writing" });
        } else {
            btnGenerate.append(createIcon("generate", 16), document.createTextNode("Generate prompt"));
            btnGenerate.classList.remove("mmx-hw__btn--danger");
            btnGenerate.classList.add("mmx-hw__btn--primary");
            if (fabStatus === "writing") updateFabState({ status: "idle" });
        }
        btnRefineGo.disabled = running || state.provider === "template";
        btnToggleRefine.disabled = state.provider === "template" || !String(promptTa.value || "").trim();
        btnRestoreRefine.style.display = state.prev_prompt_before_refine ? "" : "none";
        btnUndo.style.display = state.undo ? "" : "none";
        btnUndo.disabled = !state.undo;
        btnCopyN.style.display = String(negTa.value || state.last_negative || "").trim() ? "" : "none";

        if (state.queueRunning > 0 && canRunNowLane(state.provider)) {
            lanePill.style.display = "";
            lanePill.dataset.tone = "ok";
            lanePill.textContent = "Writes at once (cloud / template)";
        } else if (state.queueRunning > 0) {
            lanePill.style.display = "";
            lanePill.dataset.tone = "warn";
            lanePill.textContent = "Queues behind render";
        } else {
            lanePill.style.display = "none";
        }
    }

    function renderChipsBar() {
        chipsBar.textContent = "";
        const tags = [];
        for (const r of state.refs) {
            if (r.tag && !tags.includes(r.tag)) tags.push(r.tag);
        }
        if (!tags.length) {
            chipsBar.style.display = "none";
            return;
        }
        if (!tags.includes("<Subject 1>")) tags.push("<Subject 1>");
        for (const tag of tags) {
            const c = document.createElement("button");
            c.type = "button";
            c.className = "mmx-hw__chip";
            c.textContent = `+ ${tag}`;
            c.title = `Insert ${tag} at cursor`;
            c.onclick = () => insertReferenceAtCaret(promptTa, tag);
            chipsBar.appendChild(c);
        }
        chipsBar.style.display = state.rightView === "prompt" ? "flex" : "none";
    }

    function renderMediaCard(ref, idxInPicked = -1) {
        const card = document.createElement("div");
        card.className = "mmx-hw__card";
        const isPicked = state.source === "files" && idxInPicked >= 0;

        if (isPicked) {
            card.draggable = true;
            card.addEventListener("dragstart", (ev) => {
                state.dragPickedIdx = idxInPicked;
                card.classList.add("is-dragging");
                try { ev.dataTransfer?.setData("text/plain", String(idxInPicked)); } catch (_e) { /* ignore */ }
            });
            card.addEventListener("dragend", () => {
                state.dragPickedIdx = null;
                card.classList.remove("is-dragging");
                for (const el of mediaGrid.querySelectorAll(".is-drop-target")) el.classList.remove("is-drop-target");
            });
            card.addEventListener("dragover", (ev) => {
                if (state.dragPickedIdx === null || state.dragPickedIdx === idxInPicked) return;
                ev.preventDefault();
                card.classList.add("is-drop-target");
            });
            card.addEventListener("dragleave", () => card.classList.remove("is-drop-target"));
            card.addEventListener("drop", (ev) => {
                if (state.dragPickedIdx === null || state.dragPickedIdx === idxInPicked) return;
                ev.preventDefault();
                ev.stopPropagation();
                card.classList.remove("is-drop-target");
                reorderPickedFiles(state.dragPickedIdx, idxInPicked);
            });
        }

        const prev = document.createElement("div");
        prev.className = "mmx-hw__card-preview";
        if (ref.asset && ref.ready && ref.kind !== "audio") {
            const url = api.apiURL ? api.apiURL(ref.asset) : ref.asset;
            const bg = document.createElement("div");
            bg.className = "mmx-hw__card-bg";
            bg.style.backgroundImage = `url("${url.replace(/"/g, "%22")}")`;
            const img = document.createElement("img");
            img.className = "mmx-hw__card-img";
            img.alt = ref.tag || "";
            img.src = url;
            img.title = `Click to insert ${ref.tag || "reference"} at cursor`;
            img.onclick = () => { if (ref.tag) insertReferenceAtCaret(promptTa, ref.tag); };
            prev.append(bg, img);
        } else {
            const ph = document.createElement("div");
            ph.className = "mmx-hw__card-placeholder";
            ph.textContent = ref.kind === "audio" ? "Audio reference" : (ref.ready ? (ref.kind || "media") : "Needs Prepare");
            prev.appendChild(ph);
        }

        card.append(prev);
        if (!isPicked && (ref.maybe_stale || !ref.ready)) {
            const badge = document.createElement("span");
            badge.className = "mmx-hw__card-badge";
            badge.textContent = ref.maybe_stale ? "stale" : "needs prep";
            card.append(badge);
        } else if (!isPicked) {
            const badge = document.createElement("span");
            badge.className = "mmx-hw__card-badge";
            badge.textContent = "wired";
            badge.title = "Connected from workflow (tag locked to socket)";
            card.append(badge);
        }

        const metaBox = document.createElement("div");
        metaBox.className = "mmx-hw__card-meta";
        const metaTop = document.createElement("div");
        metaTop.className = "mmx-hw__card-meta-top";
        const tagBtn = document.createElement("button");
        tagBtn.type = "button";
        tagBtn.className = "mmx-hw__card-tag";
        tagBtn.textContent = ref.tag || ref.socket || "Media";
        tagBtn.title = `Insert ${ref.tag || ""} at cursor`;
        tagBtn.onclick = () => { if (ref.tag) insertReferenceAtCaret(promptTa, ref.tag); };

        const moreBtn = document.createElement("button");
        moreBtn.type = "button";
        moreBtn.className = "mmx-hw__card-more";
        moreBtn.setAttribute("aria-label", `Actions for ${ref.tag || "media"}`);
        moreBtn.title = "Card actions";
        moreBtn.appendChild(createIcon("more", 15));

        const cardMenu = document.createElement("div");
        cardMenu.className = "mmx-hw__card-menu";
        cardMenu.hidden = true;

        const mIns = document.createElement("button");
        mIns.type = "button";
        mIns.append(createIcon("plus", 14), document.createTextNode(`Insert ${ref.tag || "tag"}`));
        mIns.onclick = (ev) => {
            ev.stopPropagation();
            cardMenu.hidden = true;
            if (ref.tag) insertReferenceAtCaret(promptTa, ref.tag);
        };
        const mCopy = document.createElement("button");
        mCopy.type = "button";
        mCopy.append(createIcon("copy", 14), document.createTextNode("Copy tag"));
        mCopy.onclick = async (ev) => {
            ev.stopPropagation();
            cardMenu.hidden = true;
            try { if (ref.tag) await navigator.clipboard.writeText(ref.tag); } catch (_e) { /* ignore */ }
        };
        cardMenu.append(mIns, mCopy);
        if (ref.kind !== "audio" && state.capture_id && ref.n != null) {
            const mSees = document.createElement("button");
            mSees.type = "button";
            mSees.append(createIcon("eye", 14), document.createTextNode("What model sees"));
            mSees.onclick = (ev) => {
                ev.stopPropagation();
                cardMenu.hidden = true;
                mediaToolsCtrl.openSeesModal(ref);
            };
            cardMenu.appendChild(mSees);
        }
        if (isPicked || ref.file || ref.name) {
            const mEdit = document.createElement("button");
            mEdit.type = "button";
            mEdit.append(createIcon(ref.kind === "video" ? "scissors" : "crop", 14),
                document.createTextNode(ref.kind === "video" ? "Trim / Crop / Frame…" : ref.kind === "audio" ? "Trim audio…" : "Crop image…"));
            mEdit.onclick = (ev) => {
                ev.stopPropagation();
                cardMenu.hidden = true;
                mediaToolsCtrl.openMediaOpModal(ref, idxInPicked, ref.kind === "video" ? "trim" : ref.kind === "audio" ? "audio" : "crop");
            };
            cardMenu.appendChild(mEdit);
        }
        if (isPicked) {
            const mRm = document.createElement("button");
            mRm.type = "button";
            mRm.append(createIcon("trash", 14), document.createTextNode("Remove file"));
            mRm.onclick = (ev) => {
                ev.stopPropagation();
                cardMenu.hidden = true;
                removePickedFile(idxInPicked);
            };
            cardMenu.appendChild(mRm);
        } else {
            const lockedNote = document.createElement("span");
            lockedNote.textContent = "Locked to workflow socket";
            cardMenu.appendChild(lockedNote);
        }

        moreBtn.onclick = (ev) => {
            ev.stopPropagation();
            const open = cardMenu.hidden;
            closeAllMenus();
            cardMenu.hidden = !open;
        };

        metaTop.append(tagBtn, moreBtn);
        const sub = document.createElement("span");
        sub.className = "mmx-hw__card-sub";
        const pickedName = isPicked ? state.pickedFiles[idxInPicked]?.name : "";
        sub.textContent = formatCardCaption(pickedName && !ref.shown && !ref.name ? { ...ref, name: pickedName } : ref);
        sub.title = sub.textContent;
        metaBox.append(metaTop, sub);
        card.append(metaBox, cardMenu);

        return card;
    }

    function renderRefs() {
        const t = state.target;
        if (state.source === "files") {
            shotInfo.textContent = `Dropped files (${state.pickedFiles.length}) — drag cards to reorder; tags update automatically.`;
        } else if (t && t.length) {
            const sStr = t.seconds ? ` (${t.seconds}s)` : "";
            const whStr = t.width && t.height ? ` · ${t.width}×${t.height}` : "";
            const rStr = t.ratio ? ` · ${t.ratio}` : "";
            const lStr = Array.isArray(t.loras) && t.loras.length ? ` · LoRA: ${t.loras.join(", ")}` : "";
            shotInfo.textContent = `Frames 1–${t.length}${sStr}${whStr}${rStr}${lStr}`;
        } else {
            shotInfo.textContent = "Add up to 9 images, 3 videos and 3 audio files.";
        }

        const anyNotReady = state.refs.some((r) => !r.ready);
        btnPrep.textContent = anyNotReady ? "Prepare references" : "Refresh media";
        btnPrep.style.display = (state.source === "files" || (!anyNotReady && state.refs.length === 0)) ? "none" : "";
        btnCollage.style.display = state.pickedFiles.some((f) => f.kind === "image") ? "" : "none";

        if (state.keyframe_error) {
            kfWarn.style.display = "";
            kfWarn.textContent = `Keyframe warning (references ready): ${state.keyframe_error}`;
        } else {
            kfWarn.style.display = "none";
            kfWarn.textContent = "";
        }

        warningsWrap.textContent = "";
        if (Array.isArray(state.warnings) && state.warnings.length) {
            warningsWrap.style.display = "flex";
            for (const w of state.warnings) {
                const n = document.createElement("div");
                n.className = "mmx-hw__note";
                n.textContent = String(w);
                warningsWrap.appendChild(n);
            }
        } else {
            warningsWrap.style.display = "none";
        }

        // Counters + Filter pills
        const counts = { image: 0, video: 0, audio: 0 };
        for (const r of state.refs) {
            if (counts[r.kind] !== undefined) counts[r.kind] += 1;
        }
        const total = counts.image + counts.video + counts.audio;
        mediaFilters.textContent = "";
        const filterDefs = [
            ["all", "all", `All ${total}/${REFERENCE_LIMITS.total}`],
            ["image", "image", `Images ${counts.image}/${REFERENCE_LIMITS.image}`],
            ["video", "video", `Video ${counts.video}/${REFERENCE_LIMITS.video}`],
            ["audio", "audio", `Audio ${counts.audio}/${REFERENCE_LIMITS.audio}`],
        ];
        for (const [k, icoName, label] of filterDefs) {
            const b = document.createElement("button");
            b.type = "button";
            b.className = "mmx-hw__filter-btn";
            b.setAttribute("aria-pressed", String(state.mediaFilter === k));
            b.append(createIcon(icoName, 14), document.createTextNode(label));
            b.onclick = () => { state.mediaFilter = k; renderRefs(); };
            mediaFilters.appendChild(b);
        }

        mediaGrid.textContent = "";
        const visibleRefs = state.refs.filter((r) => state.mediaFilter === "all" || r.kind === state.mediaFilter);
        for (const r of visibleRefs) {
            let pickedIdx = -1;
            if (state.source === "files") {
                const m = String(r.socket || "").match(/^files\[(\d+)\]$/);
                if (m) pickedIdx = Number(m[1]);
            }
            mediaGrid.appendChild(renderMediaCard(r, pickedIdx));
        }

        // "+ Add media" dropzone card with 20px plus icon
        const addCard = document.createElement("button");
        addCard.type = "button";
        addCard.className = "mmx-hw__add-card";
        const plus = document.createElement("strong");
        plus.textContent = "Add media";
        const hint = document.createElement("span");
        hint.textContent = "Drop files here";
        addCard.append(createIcon("plus", 20), plus, hint);
        addCard.onclick = () => fileInput.click();
        mediaGrid.appendChild(addCard);

        // Role prompt for unknown video role
        const needRoleRef = state.refs.find((r) => r.role_needed && state.video_role === "auto");
        if (needRoleRef) {
            const roleBox = document.createElement("div");
            roleBox.className = "mmx-hw__note";
            roleBox.style.gridColumn = "1 / -1";
            roleBox.textContent = "What is in this video? ";
            const bLip = document.createElement("button");
            bLip.type = "button";
            bLip.className = "mmx-hw__btn mmx-hw__btn--sm";
            bLip.textContent = "Painted guide";
            bLip.onclick = () => { state.video_role = "lip_guide"; needRoleRef.role_needed = false; persistMeta(); renderRefs(); };
            const bPlate = document.createElement("button");
            bPlate.type = "button";
            bPlate.className = "mmx-hw__btn mmx-hw__btn--sm";
            bPlate.textContent = "Original video";
            bPlate.onclick = () => { state.video_role = "source_plate"; needRoleRef.role_needed = false; persistMeta(); renderRefs(); };
            roleBox.append(bLip, document.createTextNode(" "), bPlate);
            mediaGrid.appendChild(roleBox);
        }

        // Keyframes (first frame / last frame from capture.py:724)
        keyframesWrap.textContent = "";
        if (Array.isArray(state.keyframes) && state.keyframes.length) {
            keyframesWrap.style.display = "flex";
            const kHdr = document.createElement("span");
            kHdr.className = "mmx-hw__kicker";
            kHdr.textContent = "Keyframes (first / last frame)";
            const kGrid = document.createElement("div");
            kGrid.className = "mmx-hw__media-grid";
            for (const kf of state.keyframes) {
                kGrid.appendChild(renderMediaCard(kf, -1));
            }
            keyframesWrap.append(kHdr, kGrid);
        } else {
            keyframesWrap.style.display = "none";
        }

        renderChipsBar();
    }

    // ── Drag & Drop / Upload to POST /capture/files ──────────────────────────────────────
    async function uploadAndCaptureFiles(fileList) {
        const incoming = Array.from(fileList || []);
        if (!incoming.length) return;
        setError(null);
        const nextFiles = [...state.pickedFiles];
        for (const f of incoming) {
            const kind = guessMediaKind(f);
            const curKindCount = nextFiles.filter((x) => x.kind === kind).length;
            if (curKindCount >= REFERENCE_LIMITS[kind]) {
                setError({ message: `At most ${REFERENCE_LIMITS[kind]} ${kind} files can be added.` });
                continue;
            }
            try {
                const fd = new FormData();
                fd.append("image", f, f.name);
                fd.append("type", "input");
                fd.append("subfolder", "h3_writer_picks");
                fd.append("overwrite", "true");
                const upResp = await api.fetchApi("/upload/image", { method: "POST", body: fd });
                if (!upResp.ok) throw new Error(`Upload failed (${upResp.status})`);
                const upJson = await upResp.json();
                nextFiles.push({
                    kind,
                    name: upJson.name || f.name,
                    subfolder: upJson.subfolder ?? "h3_writer_picks",
                    type: upJson.type || "input",
                    sound: true,
                });
            } catch (err) {
                setError({ message: `Could not upload ${f.name}: ${err?.message || err}` });
            }
        }
        state.pickedFiles = nextFiles;
        await syncPickedFilesToServer();
    }

    async function syncPickedFilesToServer() {
        const body = {
            files: state.pickedFiles,
            video_samples: state.video_samples,
        };
        const res = await apiCall("/capture/files", { method: "POST", body });
        if (!res.ok) {
            setError(res.error);
            return;
        }
        state.source = "files";
        state.capture_id = res.capture_id || "";
        state.refs = Array.isArray(res.refs) ? res.refs : [];
        state.keyframes = Array.isArray(res.keyframes) ? res.keyframes : [];
        state.warnings = Array.isArray(res.warnings) ? res.warnings : [];
        state.keyframe_error = extractKeyframeWarning(res);
        renderRefs();
    }

    async function removePickedFile(idx) {
        if (idx < 0 || idx >= state.pickedFiles.length) return;
        const removed = state.pickedFiles[idx];
        const kind = removed.kind;
        const beforeOfKind = state.pickedFiles
            .map((f, i) => ({ f, i }))
            .filter((x) => x.f.kind === kind);
        state.pickedFiles.splice(idx, 1);
        const afterIndices = beforeOfKind.filter((x) => x.i !== idx).map((x) => x.i);
        const oldToNew = new Map();
        beforeOfKind.forEach((entry, oldPos) => {
            const newPos = afterIndices.indexOf(entry.i);
            oldToNew.set(oldPos + 1, newPos >= 0 ? newPos + 1 : null);
        });
        state.brief = rewriteReferenceTagsInText(state.brief, kind, oldToNew);
        briefTa.value = state.brief;
        syncBriefCount();
        await syncPickedFilesToServer();
    }

    async function reorderPickedFiles(fromIdx, toIdx) {
        if (fromIdx === toIdx || fromIdx < 0 || toIdx < 0 || fromIdx >= state.pickedFiles.length || toIdx >= state.pickedFiles.length) return;
        const moved = state.pickedFiles[fromIdx];
        const kind = moved.kind;
        const beforeOfKind = state.pickedFiles.filter((f) => f.kind === kind);
        state.pickedFiles.splice(fromIdx, 1);
        state.pickedFiles.splice(toIdx, 0, moved);
        const afterOfKind = state.pickedFiles.filter((f) => f.kind === kind);
        const oldToNew = new Map();
        beforeOfKind.forEach((item, oldPos) => {
            const newPos = afterOfKind.indexOf(item);
            if (newPos >= 0) oldToNew.set(oldPos + 1, newPos + 1);
        });
        state.brief = rewriteReferenceTagsInText(state.brief, kind, oldToNew);
        briefTa.value = state.brief;
        syncBriefCount();
        await syncPickedFilesToServer();
    }

    fileInput.onchange = () => {
        if (fileInput.files?.length) uploadAndCaptureFiles(fileInput.files);
        fileInput.value = "";
    };
    mediaGrid.addEventListener("dragover", (e) => {
        if (state.dragPickedIdx !== null) return;
        if (e.dataTransfer?.types?.includes?.("Files")) {
            e.preventDefault();
            mediaGrid.classList.add("is-dragover");
        }
    });
    mediaGrid.addEventListener("dragleave", () => mediaGrid.classList.remove("is-dragover"));
    mediaGrid.addEventListener("drop", (e) => {
        mediaGrid.classList.remove("is-dragover");
        if (state.dragPickedIdx !== null) return;
        if (e.dataTransfer?.files?.length) {
            e.preventDefault();
            e.stopPropagation();
            uploadAndCaptureFiles(e.dataTransfer.files);
        }
    });

    btnClearMedia.onclick = () => {
        state.pickedFiles = [];
        state.refs = [];
        state.keyframes = [];
        state.warnings = [];
        state.keyframe_error = "";
        state.capture_id = "";
        state.source = "graph";
        renderRefs();
    };

    // ── Backend API Calls ────────────────────────────────────────────────────────────────
    function renderHeld() {
        if (!state.held.length) {
            btnUnload.style.display = "none";
            return;
        }
        btnUnload.style.display = "";
        btnUnload.textContent = `Unload ${state.held[0].model}`;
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
        state.queueRunning = Number(q.running || 0);
        queuePill.textContent = state.queueRunning ? "A render is running" : "Ready";
        queuePill.dataset.tone = state.queueRunning ? "warn" : "ok";
        renderHeld();
        renderFooterState();
        if (res.job && !state.job) {
            state.job = res.job;
            renderFooterState();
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
        } catch (_e) { /* older server */ }
    }

    async function fetchKeys() {
        try {
            const res = await apiCall("/keys");
            if (res.ok && res.keys && typeof res.keys === "object") {
                state.keysStatus = res.keys;
                renderKeysChips();
            }
        } catch (_e) { /* ignore */ }
    }

    async function fetchModels() {
        const q = new URLSearchParams();
        if (state.base_url) q.set("base_url", state.base_url);
        if (state.vram_gb) q.set("vram_gb", state.vram_gb);
        const res = await apiCall(`/models?${q.toString()}`);
        if (!res.ok) {
            gpuBox.textContent = res.error?.message || "Could not read GPU / Ollama info.";
            return;
        }
        state.modelsData = res;
        renderModelsAdvice();
        renderModelSummary();
    }

    function renderModelsAdvice() {
        gpuBox.textContent = "";
        const d = state.modelsData;
        if (!d) return;
        const g = d.gpu || {};
        const line = document.createElement("div");
        line.textContent = g.name
            ? `${g.name}: ${g.free_gb ?? "?"} GB free now · ${g.after_release_gb ?? "?"} GB after unload · Ollama ${d.ollama?.version || "not running"}`
            : `RAM free: ${d.ram_free_gb ?? "?"} GB · Ollama ${d.ollama?.version || "not running"}`;
        gpuBox.appendChild(line);

        const installed = Array.isArray(d.installed) ? d.installed : [];
        if (installed.length) {
            for (const m of installed.slice(0, 6)) {
                const row = document.createElement("div");
                row.className = "mmx-hw__model-pick";
                row.textContent = `${m.name} (${m.size_gb ?? "?"} GB · fits: ${m.fits || "?"})`;
                row.onclick = () => {
                    state.provider = "ollama";
                    provSel.value = "ollama";
                    state.model = m.name;
                    modelInp.value = m.name;
                    saveModelPrefs(state);
                    syncRelevantControls();
                    renderModelSummary();
                    renderFooterState();
                };
                gpuBox.appendChild(row);
            }
        }
        if (d.recommended?.name && !state.model && state.provider === "ollama") {
            state.model = d.recommended.name;
            modelInp.value = state.model;
            renderModelSummary();
        }
    }

    async function queuePartial(promptObj, queue) {
        const chk = canQueuePartialExecution({ supports_partial_execution: state.supports_partial_execution }, api);
        if (!chk.ok) throw new Error(chk.message);
        return api.queuePrompt(
            queue.number ?? -1,
            { output: { ...promptObj.output, ...queue.nodes }, workflow: promptObj.workflow },
            { partialExecutionTargets: queue.targets },
        );
    }

    async function pullFromWorkflow(force = false, retriedMissing = false) {
        setError(null);
        state.keyframe_error = "";
        state.warnings = [];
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
                state.keyframes = [];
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
            state.keyframes = [];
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
            state.source = plan.source || "graph";
            state.capture_id = plan.capture_id || "";
            state.refs = Array.isArray(plan.refs) ? plan.refs : [];
            state.keyframes = Array.isArray(plan.keyframes) ? plan.keyframes : [];
            state.warnings = Array.isArray(plan.warnings) ? plan.warnings : [];
            state.keyframe_error = extractKeyframeWarning(plan);
            const isNoRefTarget = plan.target.id === null || plan.target.id === undefined;
            state.usingDefaultSize = isNoRefTarget;
            state.defaultSizeTarget = isNoRefTarget ? plan.target : null;
            if (!state.trigger_line && plan.target.trigger_guess) {
                state.trigger_line = plan.target.trigger_guess;
                trigInp.value = state.trigger_line;
            }
            if (plan.target.seconds) {
                state.seconds = String(Math.round(Number(plan.target.seconds) || 6));
                durRange.value = String(Math.max(1, Math.min(15, Number(state.seconds) || 6)));
                durOut.textContent = `${state.seconds} seconds`;
            }
            if (plan.target.ratio) {
                state.ratio = plan.target.ratio;
                syncRatioBtn();
            }
            if (!isNoRefTarget && !state.target_id) {
                state.target_id = String(plan.target.id);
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
            state.keyframes = Array.isArray(res.keyframes) ? res.keyframes : state.keyframes;
            state.warnings = Array.isArray(res.warnings) ? res.warnings : state.warnings;
            state.keyframe_error = extractKeyframeWarning(res);
            if (res.target) state.target = { ...state.target, ...res.target };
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
        setRightView("sees");
        seesPane.textContent = "";
        const info = document.createElement("div");
        info.className = "mmx-hw__row";
        const p1 = document.createElement("span");
        p1.className = "mmx-hw__pill";
        p1.textContent = `Sends to: ${res.sends_to || "local"}`;
        p1.dataset.tone = res.sends_outside ? "warn" : "ok";
        const p2 = document.createElement("span");
        p2.className = "mmx-hw__pill";
        p2.textContent = `~${res.tokens_estimate || 0} tokens · ${res.guide_source || "built-in"}`;
        info.append(p1, p2);
        seesPane.appendChild(info);
        if (Array.isArray(res.warnings)) {
            for (const w of res.warnings) {
                const n = document.createElement("div");
                n.className = "mmx-hw__note";
                n.textContent = String(w);
                seesPane.appendChild(n);
            }
        }
        const sysPre = document.createElement("pre");
        sysPre.className = "mmx-hw__sees-pre";
        sysPre.textContent = `SYSTEM:\n${res.system || ""}`;
        const usrPre = document.createElement("pre");
        usrPre.className = "mmx-hw__sees-pre";
        usrPre.textContent = `USER:\n${res.user || ""}`;
        seesPane.append(sysPre, usrPre);
    }

    async function runJob(kind, consentHost = "") {
        setError(null);
        state.stopRequestedDuringQueue = false;
        if (kind === "refine") {
            state.prev_prompt_before_refine = promptTa.value;
        }
        const p = await app.graphToPrompt();
        const req = buildRequestObject(state, { consentHost });
        const body = {
            kind,
            request: req,
            graph: p.output,
            workflow: computeWorkflowId(app),
            allow_now: canRunNowLane(state.provider),
            client_id: api.clientId || "",
        };
        if (kind === "refine") {
            body.prompt = promptTa.value;
            body.instruction = refineInp.value;
        }
        const job = await apiCall("/job", { method: "POST", body });
        if (!job.ok) {
            setError(job.error, (host) => runJob(kind, host || ""));
            return;
        }
        state.job = { job_id: job.job_id, state: job.lane === "now" ? "running" : "waiting", phase: job.lane === "now" ? "running" : "queued", seq: 0, text: "" };
        renderFooterState();

        // Instant "now" lane (cloud & template): backend already started it; skip ComfyUI queuePartial!
        if (job.lane === "now" || !job.queue) {
            pollJob(job.job_id);
            return;
        }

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
            renderFooterState();
            setError({ message: String(err?.message || err) });
        }
    }

    function pollJob(jobId) {
        clearPoll();
        const step = async () => {
            if (!win.isConnected) return;
            const res = await apiCall(`/job/${encodeURIComponent(jobId)}`);
            if (!res.ok) { state.job = null; renderFooterState(); setError(res.error); return; }
            state.job = { ...(state.job || {}), ...res, job_id: jobId };
            if (res.text && res.state === "running") {
                promptTa.value = res.text;
                syncEditorHighlights();
            }
            if (res.state === "done") {
                const r = res.result || {};
                state.last_prompt = r.prompt || "";
                state.last_negative = r.negative || "";
                state.prompt_for_dynamic_box = r.prompt_for_dynamic_box || state.last_prompt;
                const extraNotes = [
                    r.dynamic_box_note,
                    res.version_note,
                    ...(Array.isArray(res.notes) ? res.notes : []),
                    ...(Array.isArray(r.notes) ? r.notes : []),
                ].filter(Boolean);
                state.dynamic_box_note = extraNotes.join(" · ");
                state.audit = r.audit || null;
                state.repaired = Boolean(r.repaired);
                state.usage = r.usage || null;
                state.cancelling = false;
                promptTa.value = state.last_prompt;
                setRightView("prompt");
                syncEditorHighlights();
                renderAudit();
                persistMeta();
                state.job = null;
                updateFabState({ status: "ready" });
                renderFooterState();
                refreshStatus();
                checksCtrl.runCheckNow();
                versionsCtrl.refresh();
                presetsCtrl.scheduleDraftSave();
                return;
            }
            if (res.state === "failed" || res.state === "cancelled") {
                state.job = null;
                state.cancelling = false;
                renderFooterState();
                if (res.error) setError(res.error, (host) => runJob(res.kind || "write", host || ""));
                refreshStatus();
                return;
            }
            renderFooterState();
            pollTimer = setTimeout(step, 800);
        };
        pollTimer = setTimeout(step, 400);
    }

    function renderAudit() {
        auditStrip.textContent = "";
        const norm = normalizeAudit(state.audit);
        if (norm) {
            const p = document.createElement("span");
            p.className = "mmx-hw__pill";
            p.dataset.tone = norm.pass ? (norm.warnings.length ? "warn" : "ok") : "danger";
            p.textContent = norm.pass
                ? (norm.warnings.length ? `Audit PASS (${norm.warnings.length} warn)` : "Audit PASS")
                : `Audit: ${norm.failures.length} issue(s)`;
            auditStrip.appendChild(p);
        }
        if (state.repaired) {
            const p = document.createElement("span");
            p.className = "mmx-hw__pill";
            p.textContent = "Repaired";
            auditStrip.appendChild(p);
        }
        if (state.dynamic_box_note) {
            dynNote.style.display = "";
            dynNote.textContent = state.dynamic_box_note;
        } else {
            dynNote.style.display = "none";
        }
    }

    const onWsJob = (ev) => {
        if (!state.job) return;
        const { matched, needsResync } = applyWsEvent(state.job, ev.detail);
        if (!matched) return;
        if (state.job.text) {
            promptTa.value = state.job.text;
            syncEditorHighlights();
        }
        renderFooterState();
        if (needsResync || state.job.done) pollJob(state.job.job_id);
    };
    api.addEventListener("mmx.h3_writer.job", onWsJob);

    // ── Button Actions ───────────────────────────────────────────────────────────────────
    btnPull.onclick = () => pullFromWorkflow(false);
    btnPrep.onclick = () => pullFromWorkflow(true);
    btnPrepCancel.onclick = async () => {
        if (state.capture_id) await apiCall(`/capture/${encodeURIComponent(state.capture_id)}/cancel`, { method: "POST", body: {} });
        clearPoll();
        btnPrepCancel.style.display = "none";
    };
    btnGenerate.onclick = async () => {
        const running = Boolean(state.job && (state.job.state === "running" || state.job.state === "waiting"));
        if (running) {
            if (state.cancelling) return;
            state.stopRequestedDuringQueue = true;
            state.cancelling = true;
            renderFooterState();
            const jobId = state.job.job_id;
            const cRes = await apiCall(`/job/${encodeURIComponent(jobId)}/cancel`, { method: "POST", body: {} });
            // Per API_writer_core / CLAUDE n166 #3: keep polling until state is final ("running" means too late)
            if (cRes.ok && (cRes.state === "cancelled" || cRes.state === "done" || cRes.state === "failed")) {
                pollJob(jobId);
            } else {
                pollJob(jobId);
            }
            return;
        }
        runJob("write");
    };
    btnToggleRefine.onclick = () => {
        state.refineOpen = !state.refineOpen;
        refineBar.hidden = !state.refineOpen;
        if (state.refineOpen) refineInp.focus();
    };
    btnRefineGo.onclick = () => runJob("refine");
    btnRestoreRefine.onclick = () => {
        if (!state.prev_prompt_before_refine) return;
        promptTa.value = state.prev_prompt_before_refine;
        state.last_prompt = promptTa.value;
        state.prev_prompt_before_refine = "";
        syncEditorHighlights();
        renderFooterState();
        persistMeta();
    };
    btnFreeVram.onclick = async () => {
        if (state.queueRunning > 0) {
            setError({ message: "A render is running — wait for it to finish before freeing ComfyUI VRAM." });
            return;
        }
        btnFreeVram.disabled = true;
        try {
            const resp = await api.fetchApi("/free", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ unload_models: true, free_memory: true }),
            });
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            applyStatus.style.display = "";
            applyStatus.dataset.tone = "ok";
            applyStatus.textContent = "ComfyUI VRAM freed";
            fetchModels();
        } catch (err) {
            setError({ message: `Could not free ComfyUI VRAM: ${err?.message || err}` });
        } finally {
            btnFreeVram.disabled = false;
        }
    };

    btnUnload.onclick = async () => {
        const h = state.held[0];
        if (!h) return;
        const res = await apiCall("/unload", { method: "POST", body: { provider: h.provider, model: h.model, base_url: h.base_url } });
        if (!res.ok) setError(res.error);
        refreshStatus();
        fetchModels();
    };

    btnApply.onclick = () => {
        setError(null);
        const res = applyPromptToTarget(
            app.rootGraph || app.graph,
            state.target,
            { prompt: promptTa.value, prompt_for_dynamic_box: state.prompt_for_dynamic_box || promptTa.value },
            { app },
        );
        if (res.ok) {
            state.undo = res.undo;
            updateFabState({ status: "idle" });
            renderFooterState();
            applyStatus.style.display = "";
            applyStatus.dataset.tone = "ok";
            applyStatus.textContent = `Applied (Ctrl+Z to undo)`;
            syncApplyAndSyncDot();
            return;
        }
        if (res.reason === "wired_writer" && res.writerNode) {
            const cRes = copySettingsToWriterNode(res.writerNode, state, {
                app,
                graph: res.writerNode.graph || app.rootGraph || app.graph,
                copyMap: state.copyMap,
            });
            state.undo = cRes.undo;
            updateFabState({ status: "idle" });
            renderFooterState();
            applyStatus.style.display = "";
            applyStatus.dataset.tone = cRes.skipped?.length ? "warn" : "ok";
            applyStatus.textContent = cRes.skipped?.length
                ? `Copied to H3 Prompt Writer (skipped: ${cRes.skipped.join(", ")})`
                : "Copied settings to H3 Prompt Writer";
            centerOnExecId(app, res.linked_from?.node_id);
            return;
        }
        setError({ message: res.message || "Could not apply prompt." });
    };

    btnUndo.onclick = () => {
        if (restoreUndoSnapshot(state.undo, { app })) {
            state.undo = null;
            renderFooterState();
            applyStatus.style.display = "";
            applyStatus.dataset.tone = "";
            applyStatus.textContent = "Undone";
            syncApplyAndSyncDot();
        }
    };
    btnCopyP.onclick = async () => {
        try {
            await navigator.clipboard.writeText(promptTa.value);
            applyStatus.style.display = "";
            applyStatus.dataset.tone = "ok";
            applyStatus.textContent = "Prompt copied";
        } catch (_e) { /* ignore */ }
    };
    btnCopyN.onclick = async () => {
        try {
            await navigator.clipboard.writeText(negTa.value || state.last_negative);
            applyStatus.style.display = "";
            applyStatus.dataset.tone = "ok";
            applyStatus.textContent = "Negative copied";
        } catch (_e) { /* ignore */ }
    };

    const close = () => {
        presetsCtrl.flushDraftSave();
        presetsCtrl.destroy();
        checksCtrl.destroy();
        versionsCtrl.destroy();
        mediaToolsCtrl.destroy();
        variantsCtrl.destroy();
        judgeCtrl.destroy();
        sequenceWs.destroy();
        musicWs.destroy();
        clearPoll();
        highlighter.clear();
        api.removeEventListener("mmx.h3_writer.job", onWsJob);
        win.remove();
        activeWindow = null;
        updateFabState({ open: false });
    };
    btnClose.onclick = close;

    document.body.appendChild(win);
    updateFabState({ open: true, status: fabStatus === "ready" ? "idle" : fabStatus });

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
            if (b && !state.brief) {
                state.brief = String(b);
                briefTa.value = state.brief;
                syncBriefCount();
            }
        }
        refreshGraphTargets();
        renderTargets();
        syncRelevantControls();
        renderModelSummary();
        syncEditorHighlights();
        renderFooterState();
        refreshStatus();
        fetchOptions();
        fetchKeys();
        fetchModels();
        pullFromWorkflow(false);
        versionsCtrl.loadBeforeRefine();
        checksCtrl.scheduleCheck(150);
        if (!String(state.brief || "").trim() && !String(promptTa.value || "").trim()) {
            presetsCtrl.loadDraftForMode(state.mode);
        }
    };

    activeWindow = { win, close, focusWith };
    focusWith({ targetNode, targetWidget, writerNode });
    return activeWindow;
}

function mountFloatingLauncher() {
    if (typeof document === "undefined") return;
    // Remove any legacy topbar launcher if present
    document.getElementById("mmx-h3-writer-topbar-btn")?.remove();
    const allExisting = document.querySelectorAll(`#${FAB_BTN_ID}`);
    if (allExisting.length > 1) {
        for (let i = 1; i < allExisting.length; i++) allExisting[i].remove();
    }
    if (allExisting[0]?.isConnected) return;

    ensureWinStyles();
    const btn = document.createElement("button");
    btn.id = FAB_BTN_ID;
    btn.type = "button";
    btn.className = "mmx-hw-fab";
    btn.setAttribute("aria-label", "Open H3 Prompt Writer (Alt+Shift+P)");
    btn.setAttribute("aria-expanded", activeWindow ? "true" : "false");
    btn.title = "Open H3 Prompt Writer (Alt+Shift+P) — drag to snap to edge";
    btn.dataset.open = activeWindow ? "true" : "false";

    const mark = document.createElement("span");
    mark.className = "mmx-hw-fab__mark";
    mark.textContent = "H3";
    const lbl = document.createElement("span");
    lbl.className = "mmx-hw-fab__lbl";
    lbl.textContent = "Prompt";
    const dot = document.createElement("span");
    dot.className = "mmx-hw-fab__dot";
    dot.dataset.status = fabStatus;
    dot.setAttribute("aria-hidden", "true");
    btn.append(mark, lbl, dot);
    document.body.appendChild(btn);

    let saved = loadFabPrefs() || { side: "right", yPct: 0.50 };
    const placeFab = (opts = {}) => {
        const w = btn.offsetWidth || 92;
        const h = btn.offsetHeight || 38;
        const pos = clampFabPosition({
            side: saved.side,
            yPct: saved.yPct,
            viewportW: window.innerWidth,
            viewportH: window.innerHeight,
            fabW: w,
            fabH: h,
            snap: true,
            ...opts,
        });
        btn.style.left = `${pos.left}px`;
        btn.style.top = `${pos.top}px`;
        btn.dataset.side = pos.side;
        return pos;
    };
    placeFab();

    let suppressClick = false;
    btn.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        const startX = e.clientX;
        const startY = e.clientY;
        const startRect = btn.getBoundingClientRect();
        let didDrag = false;
        const onMove = (ev) => {
            const dx = ev.clientX - startX;
            const dy = ev.clientY - startY;
            if (!didDrag && Math.hypot(dx, dy) > 5) {
                didDrag = true;
                btn.classList.add("is-dragging");
            }
            if (!didDrag) return;
            placeFab({
                x: startRect.left + dx,
                y: startRect.top + dy,
                snap: false,
            });
        };
        const onUp = (ev) => {
            window.removeEventListener("pointermove", onMove);
            window.removeEventListener("pointerup", onUp);
            window.removeEventListener("pointercancel", onUp);
            if (!didDrag) return;
            btn.classList.remove("is-dragging");
            suppressClick = true;
            setTimeout(() => { suppressClick = false; }, 120);
            const dx = ev.clientX - startX;
            const dy = ev.clientY - startY;
            const snapped = placeFab({
                x: startRect.left + dx,
                y: startRect.top + dy,
                snap: true,
            });
            saved = { side: snapped.side, yPct: snapped.yPct };
            saveFabPrefs(saved);
        };
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
        window.addEventListener("pointercancel", onUp);
    });

    btn.addEventListener("click", (e) => {
        if (suppressClick) {
            e.preventDefault();
            e.stopPropagation();
            return;
        }
        toggleH3WriterWindow();
    });

    window.addEventListener("resize", () => {
        if (btn.isConnected) placeFab();
    });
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
        mountFloatingLauncher();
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
