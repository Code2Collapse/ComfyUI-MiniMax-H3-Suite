/**
 * mmx_mask_windows.js — Unified C2C Floating / Resizable / Fullscreen / Peek Studio Window
 * integration for MiniMax H3 Suite masking & pose nodes.
 *
 * Registers H3 masking/pose UI nodes with C2C's shared window registry (`Alt+Shift+J` +
 * on-node "Open Studio Window" button) so previews and editors can pop out into a large
 * resizable / fullscreen window and re-dock cleanly on close.
 *
 * License: Apache-2.0
 */
import { app } from "../../scripts/app.js";
import { openEditor, registerWindowEditor, addOpenEditorButton } from "./c2c_ui/editor.js";

const EXT_NAME = "MMX.MaskStudioWindows";

const POPOUT_NODES = {
    MiniMaxH3_MaskPrep: "H3 Mask Prep — Studio",
    MiniMaxH3_MaskAwareControlNet: "H3 Mask-Aware ControlNet — Studio",
    MiniMaxH3_SwapControl: "H3 Swap Control — Studio",
    MiniMaxH3_SubjectCrop: "H3 Subject Crop — Studio",
};

const IGNORED_WIDGETS = new Set(["c2c_open_editor", "mmx_status", "_c2c_layout_sections", "c2c_widget_card"]);

function findPanelEl(node) {
    let fallback = null;
    for (const w of node.widgets || []) {
        if (!w?.element || w.serialize !== false || IGNORED_WIDGETS.has(w.name)) continue;
        if (w.element.classList?.contains?.("c2c-ui-panel") || w.element.querySelector?.(".c2c-ui-panel")) {
            return w.element;
        }
        if (!fallback) fallback = w.element;
    }
    return fallback;
}

function openMmxPopout(node, title) {
    const el = findPanelEl(node);
    const centre = document.createElement("div");
    centre.style.cssText = "display:flex; flex-direction:column; width:100%; height:100%; padding:12px; box-sizing:border-box; min-height:0; overflow:auto;";

    let origParent = el?.parentNode || null;
    let origNext = el?.nextSibling || null;
    let origCss = el ? el.style.cssText : "";
    let placeholder = null;

    if (el && origParent) {
        placeholder = document.createElement("div");
        placeholder.style.cssText = "display:flex; align-items:center; justify-content:center; min-height:96px; color:var(--cu-ink-dim); font-size:12px; border:1px dashed var(--cu-edge-strong); border-radius:6px;";
        placeholder.textContent = "Viewing in C2C Studio Window…";
        origParent.insertBefore(placeholder, origNext);
        el.style.width = "100%";
        el.style.height = "100%";
        el.style.flex = "1 1 auto";
        centre.appendChild(el);
    } else {
        const msg = document.createElement("div");
        msg.style.cssText = "display:flex; align-items:center; justify-content:center; height:100%; color:var(--cu-ink-dim); font-size:13px;";
        msg.textContent = "Run this node once to populate its live mask preview.";
        centre.appendChild(msg);
    }

    const redock = () => {
        if (el && origParent) {
            el.style.cssText = origCss;
            if (placeholder && placeholder.parentNode === origParent) {
                origParent.insertBefore(el, placeholder);
                placeholder.remove();
            } else {
                origParent.appendChild(el);
            }
            requestAnimationFrame(() => {
                try { window.dispatchEvent(new Event("resize")); } catch (_e) { /* ignore */ }
                try { node.setDirtyCanvas?.(true, true); } catch (_e) { /* ignore */ }
            });
        }
    };

    openEditor({
        title: `${node.title || title}`,
        node,
        centre,
        hints: ["Window: drag & resize", "Double-click header: Fullscreen", "Peek: inspect graph", "Esc: close"],
        onResize: () => { try { window.dispatchEvent(new Event("resize")); } catch (_e) { /* ignore */ } },
        onSave: () => true,
        onClose: () => redock(),
    });
}

for (const [nodeType, title] of Object.entries(POPOUT_NODES)) {
    registerWindowEditor(nodeType, (node) => openMmxPopout(node, title));
}

// Register Alt+Shift+J for MiniMaxH3_PosePuppeteer (triggers its existing Edit button / openEditor)
registerWindowEditor("MiniMaxH3_PosePuppeteer", (node) => {
    const el = findPanelEl(node);
    const btn = el?.querySelector?.("button");
    if (btn) btn.click();
});

if (!(app.extensions || []).some((e) => e?.name === EXT_NAME)) {
    app.registerExtension({
        name: EXT_NAME,
        nodeCreated(node) {
            const cls = node?.comfyClass || node?.type;
            if (!cls || !POPOUT_NODES[cls]) return;
            setTimeout(() => {
                if (!node.graph && !node.widgets) return;
                addOpenEditorButton(node, "Open Studio Window");
                node.setDirtyCanvas?.(true, true);
            }, 60);
        },
    });
}
