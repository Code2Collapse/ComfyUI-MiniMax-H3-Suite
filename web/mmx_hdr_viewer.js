/**
 * mmx_hdr_viewer.js — 32-bit Float EXR HDR Tonemap Viewer Studio Window.
 *
 * Wired directly to CONTRACT B (`POST /c2c/hdr/tonemap_preview`):
 *   Request:  { source: { type:"file", path, root? } | { type:"node_cache", key },
 *               exposure_ev: float (-32..32), gamma: float (0..10],
 *               view_transform: "sRGB"|"Rec709"|"ACES-filmic"|"none" }
 *   Response: 200 image/png + headers X-C2C-Min, X-C2C-Max, X-C2C-Clip-Pct, X-C2C-Render-Ms
 *
 * Accessible via:
 *   - Right-click any MiniMax H3 / HDR node -> "Open HDR 32-bit Tonemap Viewer"
 *   - "Open HDR Viewer" button on H3 HDR / EXR nodes
 *
 * License: Apache-2.0
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { openEditor, createWindowViewState, registerWindowEditor, addOpenEditorButton } from "./c2c_ui/editor.js";
import { section, selectRow, sliderRow, button } from "./c2c_ui/components.js";

const EXT_NAME = "MiniMaxH3.HDRTonemapViewer";
const STYLE_ID = "mmx-hdr-viewer-v1";
const VIEW_TRANSFORMS = ["ACES-filmic", "sRGB", "Rec709", "none"];

function ensureStyles() {
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = `
.mmx-hdr-stage{display:flex;flex-direction:column;width:100%;height:100%;gap:8px;padding:10px;box-sizing:border-box;min-height:0}
.mmx-hdr-canvas-wrap{flex:1 1 auto;min-height:0;display:flex;align-items:center;justify-content:center;
  border-radius:8px;border:1px solid var(--cu-edge);background:var(--cu-ground);overflow:hidden;position:relative}
.mmx-hdr-img{max-width:100%;max-height:100%;object-fit:contain;display:block;user-select:none}
.mmx-hdr-empty{color:var(--cu-ink-dim);font:12px/1.4 var(--cu-font-ui,sans-serif);text-align:center;padding:24px}
.mmx-hdr-telemetry{display:flex;flex-wrap:wrap;align-items:center;gap:8px;padding:6px 10px;border-radius:7px;
  border:1px solid var(--cu-edge);background:var(--cu-sunken);
  font:600 11px/1.3 var(--cu-font-mono,monospace);color:var(--cu-ink-soft);font-variant-numeric:tabular-nums}
.mmx-hdr-stat{display:inline-flex;align-items:center;gap:5px;padding:2px 7px;border-radius:5px;
  background:var(--cu-ground);border:1px solid color-mix(in srgb,var(--cu-edge) 75%,transparent)}
.mmx-hdr-stat.is-hdr-headroom{border-color:rgba(251, 113, 133,.65);color:var(--cu-ink);background:rgba(251, 113, 133,.14)}
.mmx-hdr-stat.is-clip-warn{border-color:rgba(217,169,98,.7);color:var(--cu-warn);background:rgba(217,169,98,.12)}
.mmx-hdr-stat.is-clip-high{border-color:rgba(255,42,75,.85);color:var(--cu-series-4);background:rgba(255,42,75,.18)}
.mmx-hdr-path{width:100%;padding:5px 8px;border-radius:5px;border:1px solid var(--cu-edge);
  background:var(--cu-ground);color:var(--cu-ink);font:11.5px var(--cu-font-mono,monospace);
  box-sizing:border-box}
.mmx-hdr-ev-bar{display:grid;grid-template-columns:repeat(4,1fr);gap:5px}
.mmx-hdr-ev-btn{padding:4px 0;border-radius:5px;border:1px solid var(--cu-edge);
  background:var(--cu-ground);color:var(--cu-ink-soft);
  font:600 11px/1.2 var(--cu-font-mono,monospace);cursor:pointer;transition:border-color .12s,background .12s,color .12s}
.mmx-hdr-ev-btn:hover{border-color:var(--cu-accent);color:var(--cu-ink)}
.mmx-hdr-ev-btn.is-stress{border-color:rgba(255,42,75,.5);color:var(--cu-series-4)}
.mmx-hdr-ev-btn.is-active{border-color:var(--cu-accent);background:rgba(251, 113, 133,.22);color:var(--cu-ink)}
.mmx-hdr-scope-wrap{display:flex;flex-direction:column;gap:5px;padding:6px 8px;border-radius:7px;
  border:1px solid var(--cu-edge);background:var(--cu-ground)}
.mmx-hdr-scope-head{display:flex;align-items:center;justify-content:space-between;gap:6px;
  font:600 11px/1.2 var(--cu-font-mono,monospace);color:var(--cu-ink-dim);text-transform:uppercase;letter-spacing:.05em}
.mmx-hdr-scope-toggle{padding:2px 6px;border-radius:4px;border:1px solid var(--cu-edge);
  background:var(--cu-sunken);color:var(--cu-accent);font:600 11px var(--cu-font-mono,monospace);cursor:pointer}
.mmx-hdr-scope-canvas{width:100%;height:74px;display:block;border-radius:4px;background:var(--cu-ground)}
`;
    document.head.appendChild(s);
}

function guessExrPath(node) {
    if (!node) return "";
    for (const w of node.widgets || []) {
        if (!w || typeof w.value !== "string") continue;
        if (/\.exr$/i.test(w.value.trim())) return w.value.trim();
    }
    return "";
}

export function openHdrTonemapViewer(node = null) {
    ensureStyles();
    const viewState = createWindowViewState(node, {
        path: guessExrPath(node),
        root: "output",
        exposure_ev: 0.0,
        gamma: 1.0,
        view_transform: "ACES-filmic",
        windowMode: "floating",
    });
    const st = viewState.read();
    if (!st.path && node) st.path = guessExrPath(node);

    let ed = null;
    let aborter = null;
    let debounceTimer = null;
    let objectUrl = null;

    // Centre viewport
    const centre = document.createElement("div");
    centre.className = "mmx-hdr-stage";

    const wrap = document.createElement("div");
    wrap.className = "mmx-hdr-canvas-wrap";
    const img = document.createElement("img");
    img.className = "mmx-hdr-img";
    img.hidden = true;
    const empty = document.createElement("div");
    empty.className = "mmx-hdr-empty";
    empty.textContent = "Enter a relative .exr path (in ComfyUI input/ or output/) to inspect 32-bit float HDR linear values.";
    wrap.append(img, empty);

    const telemetry = document.createElement("div");
    telemetry.className = "mmx-hdr-telemetry";
    const minEl = document.createElement("span"); minEl.className = "mmx-hdr-stat"; minEl.textContent = "Min: —";
    const maxEl = document.createElement("span"); maxEl.className = "mmx-hdr-stat"; maxEl.textContent = "Max: —";
    const stopsEl = document.createElement("span"); stopsEl.className = "mmx-hdr-stat"; stopsEl.textContent = "Headroom: —";
    const clipEl = document.createElement("span"); clipEl.className = "mmx-hdr-stat"; clipEl.textContent = "Clip >1.0: —";
    const msEl = document.createElement("span"); msEl.className = "mmx-hdr-stat"; msEl.textContent = "Render: —";
    telemetry.append(minEl, maxEl, stopsEl, clipEl, msEl);

    centre.append(wrap, telemetry);

    // Client-side histogram scope (Linear / 16-Stop Log) — draws once per preview load, 0% idle CPU
    let scopeMode = st.scopeMode === "linear" ? "linear" : "log16";
    let lastHdrStats = { min: null, max: null, clip: null };
    const scopeWrap = document.createElement("div");
    scopeWrap.className = "mmx-hdr-scope-wrap";
    const scopeHead = document.createElement("div");
    scopeHead.className = "mmx-hdr-scope-head";
    const scopeTitle = document.createElement("span");
    scopeTitle.textContent = scopeMode === "log16" ? "16-Stop Log Scope" : "Linear Scope";
    const scopeToggle = document.createElement("button");
    scopeToggle.type = "button";
    scopeToggle.className = "mmx-hdr-scope-toggle";
    scopeToggle.textContent = scopeMode === "log16" ? "Log 16-EV" : "Linear";
    scopeHead.append(scopeTitle, scopeToggle);
    const scopeCanvas = document.createElement("canvas");
    scopeCanvas.className = "mmx-hdr-scope-canvas";
    scopeCanvas.width = 256;
    scopeCanvas.height = 74;
    scopeWrap.append(scopeHead, scopeCanvas);

    const sampleCanvas = document.createElement("canvas");
    sampleCanvas.width = 160;
    sampleCanvas.height = 90;

    function drawHistogramScope() {
        const sctx = scopeCanvas.getContext("2d");
        if (!sctx) return;
        const W = scopeCanvas.width, H = scopeCanvas.height;
        sctx.clearRect(0, 0, W, H);
        sctx.fillStyle = "rgb(3, 2, 6)";
        sctx.fillRect(0, 0, W, H);
        // Subtle 4-stop grid
        sctx.strokeStyle = "rgba(67,52,102,0.35)";
        sctx.lineWidth = 1;
        for (let i = 1; i < 4; i++) {
            const gx = Math.round((W * i) / 4) + 0.5;
            sctx.beginPath(); sctx.moveTo(gx, 0); sctx.lineTo(gx, H); sctx.stroke();
        }
        if (img.hidden || !img.naturalWidth) return;
        try {
            const bctx = sampleCanvas.getContext("2d", { willReadFrequently: true });
            bctx.drawImage(img, 0, 0, sampleCanvas.width, sampleCanvas.height);
            const data = bctx.getImageData(0, 0, sampleCanvas.width, sampleCanvas.height).data;
            const bins = 64;
            const luma = new Float32Array(bins);
            const red = new Float32Array(bins);
            const violet = new Float32Array(bins);
            for (let i = 0; i < data.length; i += 4) {
                const r = data[i] / 255, g = data[i + 1] / 255, b = data[i + 2] / 255;
                const y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                const mapPos = (v) => {
                    if (scopeMode === "linear") return Math.min(bins - 1, Math.max(0, Math.floor(v * (bins - 1))));
                    // 16-stop log compression matching perceptual highlight distribution
                    const lv = Math.log2(1 + v * 65535) / 16;
                    return Math.min(bins - 1, Math.max(0, Math.floor(lv * (bins - 1))));
                };
                luma[mapPos(y)] += 1;
                red[mapPos(r)] += 1;
                violet[mapPos(b)] += 1;
            }
            let peak = 1;
            for (let i = 0; i < bins; i++) {
                const v = scopeMode === "log16" ? Math.log1p(luma[i]) : luma[i];
                if (v > peak) peak = v;
            }
            const bw = W / bins;
            for (let i = 0; i < bins; i++) {
                const lv = scopeMode === "log16" ? Math.log1p(luma[i]) : luma[i];
                const bh = Math.max(0, (lv / peak) * (H - 6));
                const isClipBin = i >= bins - 2 && (lastHdrStats.clip ?? 0) > 0.5;
                sctx.fillStyle = isClipBin ? "rgba(255,42,75,0.88)" : "rgba(251, 113, 133,0.72)";
                sctx.fillRect(i * bw, H - bh, Math.max(1, bw - 0.8), bh);
            }
            // Top rim line
            sctx.strokeStyle = "rgba(221,214,254,0.85)";
            sctx.lineWidth = 1;
            sctx.beginPath();
            for (let i = 0; i < bins; i++) {
                const lv = scopeMode === "log16" ? Math.log1p(luma[i]) : luma[i];
                const y = H - (lv / peak) * (H - 6);
                const x = i * bw + bw * 0.5;
                if (i === 0) sctx.moveTo(x, y); else sctx.lineTo(x, y);
            }
            sctx.stroke();
        } catch (_e) { /* ignore tainted canvas */ }
    }

    scopeToggle.addEventListener("click", () => {
        scopeMode = scopeMode === "log16" ? "linear" : "log16";
        scopeTitle.textContent = scopeMode === "log16" ? "16-Stop Log Scope" : "Linear Scope";
        scopeToggle.textContent = scopeMode === "log16" ? "Log 16-EV" : "Linear";
        viewState.write({ scopeMode });
        drawHistogramScope();
    });
    img.addEventListener("load", drawHistogramScope);

    // Right sidebar controls
    const right = document.createElement("div");
    right.style.cssText = "display:flex; flex-direction:column; gap:12px;";

    const pathInput = document.createElement("input");
    pathInput.type = "text";
    pathInput.className = "mmx-hdr-path";
    pathInput.placeholder = "e.g. shot_010_v001.exr";
    pathInput.value = st.path || "";
    pathInput.addEventListener("change", () => {
        st.path = pathInput.value.trim();
        viewState.write({ path: st.path });
        scheduleRender(true);
    });
    pathInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
            e.preventDefault();
            st.path = pathInput.value.trim();
            viewState.write({ path: st.path });
            scheduleRender(true);
        }
    });

    const rootRow = selectRow("Folder", {
        options: [
            { value: "output", label: "output/" },
            { value: "input", label: "input/" },
            { value: "", label: "auto (input → output)" },
        ],
        value: st.root ?? "output",
        onChange: (v) => { st.root = v; viewState.write({ root: v }); scheduleRender(true); },
    });

    const evRow = sliderRow("Exposure (EV)", {
        min: -8, max: 8, step: 0.1, value: Number(st.exposure_ev ?? 0),
        onChange: (v) => { st.exposure_ev = Number(v); viewState.write({ exposure_ev: st.exposure_ev }); syncEvButtons(); scheduleRender(false); },
    });
    // Quick EV stress presets (PDF §4: -4 EV Highlight Stress reveals speculars/sun/neon without washout)
    const evBar = document.createElement("div");
    evBar.className = "mmx-hdr-ev-bar";
    const evPresets = [
        { ev: -4, label: "-4 EV", stress: true, title: "Highlight Stress View (-4 EV): inspect speculars & clipped sources" },
        { ev: -2, label: "-2 EV", stress: false, title: "-2 EV exposure" },
        { ev: 0, label: "0 EV", stress: false, title: "Nominal 0 EV exposure" },
        { ev: 2, label: "+2 EV", stress: false, title: "+2 EV shadow inspection" },
    ];
    const evButtons = evPresets.map((p) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "mmx-hdr-ev-btn" + (p.stress ? " is-stress" : "");
        b.textContent = p.label;
        b.title = p.title;
        b.addEventListener("click", () => {
            st.exposure_ev = p.ev;
            viewState.write({ exposure_ev: p.ev });
            for (const inp of evRow.querySelectorAll("input")) inp.value = String(p.ev);
            syncEvButtons();
            scheduleRender(true);
        });
        evBar.appendChild(b);
        return { btn: b, ev: p.ev };
    });
    function syncEvButtons() {
        const cur = Number(st.exposure_ev ?? 0);
        for (const item of evButtons) {
            item.btn.classList.toggle("is-active", Math.abs(cur - item.ev) < 0.05);
        }
    }
    syncEvButtons();

    const gammaRow = sliderRow("Gamma", {
        min: 0.2, max: 4.0, step: 0.05, value: Number(st.gamma ?? 1.0),
        onChange: (v) => { st.gamma = Number(v); viewState.write({ gamma: st.gamma }); scheduleRender(false); },
    });
    const vtRow = selectRow("View Transform", {
        options: VIEW_TRANSFORMS.map((v) => ({ value: v, label: v })),
        value: st.view_transform || "ACES-filmic",
        onChange: (v) => { st.view_transform = v; viewState.write({ view_transform: v }); scheduleRender(true); },
    });

    const resetBtn = button("Reset 0 EV / 1.0 γ", {
        onClick: () => {
            st.exposure_ev = 0.0;
            st.gamma = 1.0;
            viewState.write({ exposure_ev: 0.0, gamma: 1.0 });
            const evInputs = evRow.querySelectorAll("input");
            for (const inp of evInputs) inp.value = "0";
            const gInputs = gammaRow.querySelectorAll("input");
            for (const inp of gInputs) inp.value = "1";
            syncEvButtons();
            scheduleRender(true);
        },
    });
    const refreshBtn = button("Render Preview", { primary: true, onClick: () => scheduleRender(true) });

    right.append(
        section("EXR Source", pathInput, rootRow),
        section("32-bit Tonemap", evRow, evBar, gammaRow, vtRow, resetBtn, refreshBtn),
        section("HDR Scope", scopeWrap),
    );

    async function renderPreview() {
        const cleanPath = String(st.path || "").trim();
        if (!cleanPath) {
            img.hidden = true;
            empty.hidden = false;
            return;
        }
        if (aborter) aborter.abort();
        aborter = new AbortController();
        ed?.clearError?.();
        ed?.setBusy?.(true, `Tonemapping ${cleanPath} (${st.exposure_ev >= 0 ? "+" : ""}${Number(st.exposure_ev).toFixed(1)} EV)…`, null);

        const source = { type: "file", path: cleanPath };
        if (st.root === "input" || st.root === "output") source.root = st.root;

        try {
            const resp = await api.fetchApi("/c2c/hdr/tonemap_preview", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    source,
                    exposure_ev: Number(st.exposure_ev ?? 0),
                    gamma: Number(st.gamma ?? 1.0),
                    view_transform: st.view_transform || "ACES-filmic",
                }),
                signal: aborter.signal,
            });
            if (!resp.ok) {
                let msg = `HTTP ${resp.status}`;
                try { const j = await resp.json(); if (j?.error) msg = j.error; } catch (_e) { /* ignore */ }
                ed?.showError?.(`HDR preview failed: ${msg}`);
                return;
            }
            const mn = resp.headers.get("X-C2C-Min");
            const mx = resp.headers.get("X-C2C-Max");
            const clip = resp.headers.get("X-C2C-Clip-Pct");
            const ms = resp.headers.get("X-C2C-Render-Ms");

            const blob = await resp.blob();
            if (objectUrl) URL.revokeObjectURL(objectUrl);
            objectUrl = URL.createObjectURL(blob);
            img.src = objectUrl;
            img.hidden = false;
            empty.hidden = true;

            minEl.textContent = `Min: ${mn != null ? Number(mn).toFixed(4) : "—"}`;
            const mxVal = mx != null ? Number(mx) : null;
            maxEl.textContent = `Max: ${mxVal != null ? mxVal.toFixed(4) : "—"}`;
            const stopsAbove = mxVal != null && mxVal > 1.0 ? Math.log2(mxVal) : 0;
            stopsEl.textContent = mxVal != null ? `Headroom: +${stopsAbove.toFixed(2)} EV` : "Headroom: —";
            stopsEl.classList.toggle("is-hdr-headroom", stopsAbove >= 0.5);
            const clipVal = clip != null ? Number(clip) : 0;
            lastHdrStats = { min: mn != null ? Number(mn) : null, max: mxVal, clip: clipVal };
            clipEl.textContent = `Clip >1.0: ${clip != null ? clipVal.toFixed(2) + "%" : "—"}`;
            clipEl.classList.toggle("is-clip-warn", clipVal >= 0.5 && clipVal < 5.0);
            clipEl.classList.toggle("is-clip-high", clipVal >= 5.0);
            msEl.textContent = `Render: ${ms != null ? Number(ms).toFixed(1) + " ms" : "—"}`;
            ed?.setStatus?.(`${cleanPath} · ${st.view_transform} · ${st.exposure_ev >= 0 ? "+" : ""}${Number(st.exposure_ev).toFixed(1)} EV`);
        } catch (err) {
            if (err?.name !== "AbortError") {
                ed?.showError?.(`HDR preview error: ${err?.message || err}`);
            }
        } finally {
            ed?.setBusy?.(false);
        }
    }

    function scheduleRender(immediate = false) {
        if (debounceTimer) clearTimeout(debounceTimer);
        if (immediate) renderPreview();
        else debounceTimer = setTimeout(renderPreview, 90);
    }

    ed = openEditor({
        title: "HDR 32-bit Tonemap Viewer (EXR)",
        node: node || undefined,
        centre,
        right,
        windowMode: st.windowMode || "floating",
        hints: ["+ / -: ±0.5 EV", "Enter: Render", "F: Fullscreen", "P: Peek", "Esc: Close"],
        onClickMode: (dir) => {
            st.exposure_ev = Math.max(-8, Math.min(8, Number((Number(st.exposure_ev || 0) + dir * 0.5).toFixed(2))));
            viewState.write({ exposure_ev: st.exposure_ev });
            for (const inp of evRow.querySelectorAll("input")) inp.value = String(st.exposure_ev);
            syncEvButtons();
            scheduleRender(false);
        },
        onPrimaryAction: () => scheduleRender(true),
        onSave: () => true,
        onClose: () => {
            if (debounceTimer) clearTimeout(debounceTimer);
            if (aborter) aborter.abort();
            if (objectUrl) URL.revokeObjectURL(objectUrl);
            try {
                const isFull = ed?.el?.classList?.contains("c2c-ui-editor--fullscreen");
                viewState.write({ windowMode: isFull ? "fullscreen" : "floating" });
            } catch (_e) { /* ignore */ }
        },
    });

    if (st.path) scheduleRender(true);
}

const HDR_GAIN_EPS_WIDGETS = ["eps"];
const HDR_GAIN_GUIDE_WIDGETS = ["radius", "guide_eps"];
const HDR_GAIN_MASK_WIDGETS = ["mask_threshold", "mask_grow_px", "mask_blur_sigma", "sdr_clip_mask"];
const HDR_GAIN_DUAL_END_WIDGETS = ["black_floor_clean", "shadow_blend_knee", "highlight_color_purity", "shadow_depth"];
const HDR_GAIN_HEADROOM_WIDGETS = ["highlight_headroom_stops"];

function isPromotedInSubgraph(node, widgetName) {
    try {
        const g = node?.graph;
        if (!g || !g.inputNode) return false;
        const inp = (node.inputs || []).find((i) => i?.name === widgetName || i?.widget?.name === widgetName);
        if (!inp || inp.link == null) return false;
        const link = g.links instanceof Map ? g.links.get(inp.link) : g.links?.[inp.link];
        return !!link && link.origin_id === g.inputNode.id;
    } catch (_e) {
        return false;
    }
}

function setWidgetVisible(node, w, visible) {
    if (!w) return;
    if (!visible && isPromotedInSubgraph(node, w.name)) visible = true;
    if (w.__c2cCard && !w.__c2cCard.disposed) {
        w.__c2cWanted = !!visible;
        if (visible) delete w.__mec_hidden;
        else w.__mec_hidden = true;
        w.__c2cCard.refreshSoon?.();
        return;
    }
    if (!w._mmxOrigComputeSize && typeof w.computeSize === "function") w._mmxOrigComputeSize = w.computeSize;
    if (!w._mmxOrigComputeLayoutSize && typeof w.computeLayoutSize === "function") w._mmxOrigComputeLayoutSize = w.computeLayoutSize;
    if (!w._mmxOrigDraw && typeof w.draw === "function") w._mmxOrigDraw = w.draw;
    if (visible) {
        w.hidden = false;
        if (w.options) w.options.hidden = false;
        if (w._mmxOrigComputeSize) w.computeSize = w._mmxOrigComputeSize;
        else delete w.computeSize;
        if (w._mmxOrigComputeLayoutSize) w.computeLayoutSize = w._mmxOrigComputeLayoutSize;
        else delete w.computeLayoutSize;
        if (w._mmxOrigDraw) w.draw = w._mmxOrigDraw;
        else delete w.draw;
    } else {
        w.hidden = true;
        if (w.options) w.options.hidden = true;
        w.computeSize = () => [0, -4];
        w.computeLayoutSize = () => ({ minWidth: 0, minHeight: 0 });
        w.draw = () => {};
    }
}

function attachGainMapJoinVisibility(node) {
    if (!node || node._mmxGainMapVisAttached) return;
    node._mmxGainMapVisAttached = true;
    let savedH = Number(node.__c2cSavedH) || Number(node.size?.[1]) || 0, savedUntil = savedH > 0 ? Date.now() + 2500 : 0;
    const sync = () => {
        const hm = (node.widgets || []).find((w) => w?.name === "hybrid_mode");
        if (!hm) return;
        const mode = String(hm.value || "full_gain");
        const isDualEnd = mode === "dual_end_32bit_creative";
        const isModelLight = mode === "model_light" || mode === "model_light_plate_colour";
        const isMasked = mode === "masked_luminance_only" || mode === "masked_full_color";
        const toggle = (names, show) => {
            for (const name of names) {
                const w = (node.widgets || []).find((x) => x?.name === name);
                if (w) setWidgetVisible(node, w, show);
            }
        };
        toggle(HDR_GAIN_EPS_WIDGETS, !isDualEnd && !isModelLight);
        toggle(HDR_GAIN_GUIDE_WIDGETS, !isModelLight);
        toggle(HDR_GAIN_MASK_WIDGETS, isMasked);
        toggle(HDR_GAIN_DUAL_END_WIDGETS, isDualEnd);
        toggle(HDR_GAIN_HEADROOM_WIDGETS, isDualEnd || isModelLight);
        try {
            const sz = node.computeSize?.();
            if (sz && node.size) {
                const vue = !!globalThis.LiteGraph?.vueNodesMode;
                const keepH = Math.max(Number(node.__c2cSavedH) || 0, savedH > 0 && Date.now() < savedUntil ? Math.max(node.size[1], savedH) : 0);
                node.setSize?.([Math.max(node.size[0], sz[0]), vue ? node.size[1] : Math.max(keepH, sz[1])]);
            }
            node.setDirtyCanvas?.(true, true);
        } catch (_e) { /* ignore */ }
    };
    const hm = (node.widgets || []).find((w) => w?.name === "hybrid_mode");
    if (hm) {
        const origCb = hm.callback;
        hm.callback = function () {
            savedH = 0;
            savedUntil = 0;
            delete node.__c2cSavedH;
            const r = origCb?.apply(this, arguments);
            sync();
            return r;
        };
    }
    const origCfg = node.onConfigure;
    node.onConfigure = function () {
        const r = origCfg?.apply(this, arguments);
        const sh = Number(arguments[0]?.size?.[1] ?? node.size?.[1]);
        if (Number.isFinite(sh) && sh > 0) {
            savedH = sh;
            savedUntil = Date.now() + 2000;
        }
        setTimeout(sync, 0);
        return r;
    };
    sync();
}

if (!(app.extensions || []).some((e) => e?.name === EXT_NAME)) {
    app.registerExtension({
        name: EXT_NAME,
        beforeRegisterNodeDef(nodeType, nodeData) {
            const mod = String(nodeData?.python_module || "").toLowerCase();
            if (!mod.includes("minimax")) return;
            const name = String(nodeData?.name || "");
            const isHdrNode = /hdr|exr|tonemap/i.test(name);
            if (isHdrNode) {
                registerWindowEditor(name, (node) => openHdrTonemapViewer(node));
            }
            const origMenu = nodeType.prototype.getExtraMenuOptions;
            nodeType.prototype.getExtraMenuOptions = function (canvas, options) {
                const r = origMenu?.apply(this, arguments);
                options?.push?.({
                    content: "Open HDR 32-bit Tonemap Viewer (EXR)",
                    callback: () => openHdrTonemapViewer(this),
                });
                return r;
            };
        },
        nodeCreated(node) {
            const cls = String(node?.comfyClass || node?.type || "");
            if (/hdr|exr|tonemap/i.test(cls) && cls.startsWith("MiniMaxH3")) {
                setTimeout(() => {
                    if (node.graph || node.widgets) addOpenEditorButton(node, "Open HDR Viewer");
                    if (cls === "MiniMaxH3_HDRGainMapJoin") attachGainMapJoinVisibility(node);
                }, 40);
            }
        },
    });
}
