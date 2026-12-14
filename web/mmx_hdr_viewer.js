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
  border-radius:8px;border:1px solid var(--cu-edge,#2e2c61);background:#05060e;overflow:hidden;position:relative}
.mmx-hdr-img{max-width:100%;max-height:100%;object-fit:contain;display:block;user-select:none}
.mmx-hdr-empty{color:var(--cu-ink-dim,#9c99cc);font:12px/1.4 var(--cu-font-ui,sans-serif);text-align:center;padding:24px}
.mmx-hdr-telemetry{display:flex;flex-wrap:wrap;align-items:center;gap:8px;padding:6px 10px;border-radius:7px;
  border:1px solid var(--cu-edge,#2e2c61);background:var(--cu-sunken,#0a0b20);
  font:600 11px/1.3 var(--cu-font-mono,monospace);color:var(--cu-ink-soft,#bab7db);font-variant-numeric:tabular-nums}
.mmx-hdr-stat{display:inline-flex;align-items:center;gap:5px;padding:2px 7px;border-radius:5px;
  background:var(--cu-ground,#07081a);border:1px solid color-mix(in srgb,var(--cu-edge,#2e2c61) 70%,transparent)}
.mmx-hdr-stat.is-clip-warn{border-color:rgba(242,184,75,.7);color:#ffd580;background:rgba(242,184,75,.12)}
.mmx-hdr-stat.is-clip-high{border-color:rgba(255,59,92,.8);color:#ffb3c1;background:rgba(255,59,92,.18)}
.mmx-hdr-path{width:100%;padding:5px 8px;border-radius:5px;border:1px solid var(--cu-edge,#2e2c61);
  background:var(--cu-ground,#07081a);color:var(--cu-ink,#eceaf8);font:11.5px var(--cu-font-mono,monospace);
  box-sizing:border-box}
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
    const clipEl = document.createElement("span"); clipEl.className = "mmx-hdr-stat"; clipEl.textContent = "Clip >1.0: —";
    const msEl = document.createElement("span"); msEl.className = "mmx-hdr-stat"; msEl.textContent = "Render: —";
    telemetry.append(minEl, maxEl, clipEl, msEl);

    centre.append(wrap, telemetry);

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
        onChange: (v) => { st.exposure_ev = Number(v); viewState.write({ exposure_ev: st.exposure_ev }); scheduleRender(false); },
    });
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
            scheduleRender(true);
        },
    });
    const refreshBtn = button("Render Preview", { primary: true, onClick: () => scheduleRender(true) });

    right.append(
        section("EXR Source", pathInput, rootRow),
        section("32-bit Tonemap", evRow, gammaRow, vtRow, resetBtn, refreshBtn),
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
            maxEl.textContent = `Max: ${mx != null ? Number(mx).toFixed(4) : "—"}`;
            const clipVal = clip != null ? Number(clip) : 0;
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
                }, 40);
            }
        },
    });
}
