/**
 * mmx_open_regen_hdr.js — Fresh-node `hdr = "auto"` default and first-line `WARNING:`
 * display for `MiniMaxH3_OpenRegen` (`CLAUDE n170`, owner: "no exemptions").
 *
 * Guarantees:
 * - Python default stays `"off"` so saved workflows & API calls never change.
 * - A FRESH user-added `MiniMaxH3_OpenRegen` node starts with `hdr = "auto"`.
 * - Workflow load (`app.configuringGraph`), API-JSON load (`beforeLoadGraph`/`afterLoadGraph`),
 *   paste, undo, duplicate, and subgraph convert all cancel the pending fresh-node flip so
 *   existing workflows keep their saved value (or `"off"` when absent).
 * - When `ui.text[0]` starts with `WARNING:`, shows that first line on the node (reusing
 *   `_c2c_exec_notice` when already shown by `mmx_node_layout.js`, else a compact amber strip).
 *
 * Zero raw #hex literals, min 11px font, zero innerHTML, serialize: false.
 * License: GPL-3.0 (ComfyUI-MiniMaxSuite)
 */
import {
    app,
    chainOnRemoved,
    disposeState,
    firstUiString,
    setWidgetVisible,
    vueFitNodeHeight,
    vueNodesActive,
    vueSyncNodeWidgets,
    widgetByName,
} from "./shared.js";
import { ensureStyles as ensureCuStyles } from "./c2c_ui/theme.js";

const NODE = "MiniMaxH3_OpenRegen";
const ST_KEY = "_mmxOpenRegenHdrUi";
const STYLE_ID = "mmx-open-regen-hdr-v1";
const WARN_WIDGET = "_mmx_open_regen_warn";
const LAYOUT_NOTICE_WIDGET = "_c2c_exec_notice";

let _graphLoading = false;

/**
 * Set/read module-level graph-load guard driven by ComfyUI 1.53's
 * `beforeLoadGraph` / `afterLoadGraph` / `onGraphLoadError` hooks.
 */
export function setGraphLoading(active) {
    _graphLoading = Boolean(active);
}

export function isGraphLoading() {
    return _graphLoading;
}

/**
 * Pure helper: extract the first line of `ui.text[0]` (or `report`) iff it starts with `WARNING:`.
 */
export function extractOpenRegenWarning(output) {
    const raw = firstUiString(output, "text") ?? firstUiString(output, "report");
    if (typeof raw !== "string") return null;
    const firstLine = raw.split(/\r?\n/, 1)[0]?.trim() || "";
    return firstLine.startsWith("WARNING:") ? firstLine : null;
}

/**
 * Pure helper: flip a fresh node's `hdr` widget from `"off"` to `"auto"` (handling both
 * plain string DynamicCombo values and `{ hdr: "off" }` object shapes).
 */
export function setFreshHdrAuto(node, appObj) {
    const w = widgetByName(node, "hdr");
    if (!w) return false;
    const opts = w.options?.values;
    if (Array.isArray(opts) && opts.length > 0 && !opts.includes("auto")) return false;

    const val = w.value;
    if (val && typeof val === "object") {
        if (val.hdr !== "off" && val.hdr !== undefined) return false;
        w.value = { ...val, hdr: "auto" };
    } else {
        if (val !== "off" && val !== undefined && val !== null && val !== "") return false;
        w.value = "auto";
    }
    try { w.callback?.(w.value, appObj?.canvas, node); } catch (_e) { /* ignore */ }
    if (vueNodesActive()) {
        try { vueSyncNodeWidgets(node); } catch (_e) { /* ignore */ }
    }
    node?.setDirtyCanvas?.(true, true);
    return true;
}

/**
 * Mark a node as configured (load, paste, undo, duplicate, subgraph convert) so a pending
 * fresh-node `hdr = "auto"` flip is cancelled before the microtask runs.
 */
export function markConfigured(node) {
    if (node) node.__mmxOpenRegenFresh = false;
}

/**
 * Schedule `hdr = "auto"` ONLY for a genuinely fresh user-added node.
 * - During workflow or API-JSON loads, `beforeLoadGraph` sets `_graphLoading = true`
 *   (cleared by `afterLoadGraph` / `onGraphLoadError`), so we bail synchronously.
 * - LiteGraph calls `onConfigure` synchronously after `onNodeCreated` on load, paste,
 *   undo, duplicate, and subgraph convert, cancelling the pending microtask.
 * - As a secondary guard (e.g., older ComfyUI without `beforeLoadGraph`), if `hdr.callback`
 *   fires synchronously before the microtask, the flip is also cancelled.
 */
export function scheduleFreshHdrDefault(node, appObj, scheduleFn = queueMicrotask) {
    if (!node || appObj?.configuringGraph || _graphLoading) {
        markConfigured(node);
        return false;
    }
    node.__mmxOpenRegenFresh = true;

    const hdrW = widgetByName(node, "hdr");
    let unhookHdr = null;
    if (hdrW && !hdrW.__mmxOpenRegenCbGuarded) {
        const origCb = hdrW.callback;
        const guardedCb = function (...args) {
            if (node.__mmxOpenRegenFresh) node.__mmxOpenRegenFresh = false;
            return origCb?.apply(this, args);
        };
        hdrW.callback = guardedCb;
        hdrW.__mmxOpenRegenCbGuarded = true;
        unhookHdr = () => {
            if (hdrW.callback === guardedCb) hdrW.callback = origCb;
            delete hdrW.__mmxOpenRegenCbGuarded;
        };
    }

    scheduleFn(() => {
        try { unhookHdr?.(); } catch (_e) { /* ignore */ }
        if (!node.__mmxOpenRegenFresh || appObj?.configuringGraph || _graphLoading) return;
        node.__mmxOpenRegenFresh = false;
        setFreshHdrAuto(node, appObj);
    });
    return true;
}

function ensureLocalStyles() {
    ensureCuStyles();
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = `
.mmx-or-warn{padding:4px 8px;border-radius:5px;box-sizing:border-box;width:100%;
  border:1px solid color-mix(in srgb,var(--cu-warn) 65%,var(--cu-edge));
  border-left:3px solid var(--cu-warn);
  background:color-mix(in srgb,var(--cu-warn) 14%,var(--cu-panel));
  color:var(--cu-warn);font:600 11px/1.35 var(--cu-font-ui,system-ui,sans-serif);
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
`;
    document.head.appendChild(s);
}

function hasVisibleLayoutNotice(node) {
    const w = widgetByName(node, LAYOUT_NOTICE_WIDGET);
    return Boolean(w && !w.hidden && !w.__mec_hidden && w.element?.textContent?.trim());
}

function updateWarningBanner(node, warningLine) {
    let st = node[ST_KEY];
    // Avoid duplicating mmx_node_layout.js's amber execution notice when it is already visible
    const shouldShow = Boolean(warningLine) && !hasVisibleLayoutNotice(node);
    if (!shouldShow) {
        if (st?.widget) {
            setWidgetVisible(st.widget, false);
            if (st.el) {
                st.el.textContent = "";
                st.el.title = "";
            }
            if (vueNodesActive()) {
                vueSyncNodeWidgets(node);
                vueFitNodeHeight(node);
            } else {
                node.setDirtyCanvas?.(true, true);
            }
        }
        return;
    }

    ensureLocalStyles();
    if (!st) {
        const el = document.createElement("div");
        el.className = "c2c-ui mmx-or-warn";
        const widget = node.addDOMWidget(WARN_WIDGET, "div", el, { serialize: false, margin: 4 });
        if (widget) {
            widget.serialize = false;
            widget.computeSize = (width) => [Math.max(width || 0, node.size?.[0] || 0), widget.hidden ? 0 : 28];
        }
        st = { el, widget };
        node[ST_KEY] = st;
        chainOnRemoved(node, () => disposeState(node, ST_KEY));
    }

    st.el.textContent = warningLine;
    st.el.title = warningLine;
    setWidgetVisible(st.widget, true);
    if (vueNodesActive()) {
        vueSyncNodeWidgets(node);
        vueFitNodeHeight(node);
    } else if (node.size && typeof node.computeSize === "function") {
        const min = node.computeSize();
        if (min) node.setSize?.([Math.max(node.size[0], min[0]), Math.max(node.size[1], min[1])]);
        node.setDirtyCanvas?.(true, true);
    }
}

app.registerExtension({
    name: "MMX.OpenRegenHDR",
    beforeLoadGraph() {
        setGraphLoading(true);
    },
    afterLoadGraph() {
        setGraphLoading(false);
    },
    onGraphLoadError() {
        setGraphLoading(false);
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE) return;

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origCreated?.apply(this, arguments);
            scheduleFreshHdrDefault(this, app);
            return r;
        };

        const origConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            markConfigured(this);
            return origConfigure?.apply(this, arguments);
        };

        const origExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (output) {
            const r = origExecuted?.apply(this, arguments);
            const warnLine = extractOpenRegenWarning(output);
            // Defer 1 microtask so mmx_node_layout.js updates _c2c_exec_notice first (no double banner)
            queueMicrotask(() => {
                try { updateWarningBanner(this, warnLine); } catch (_e) { /* never break graph */ }
            });
            return r;
        };
    },
});
