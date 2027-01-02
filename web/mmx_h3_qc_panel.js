/**
 * mmx_h3_qc_panel.js — Unified front-end panel, grouped mode picker, conditional
 * input hiding, output dimming, and wire safety for `MiniMaxH3_QC` ("H3 QC").
 *
 * Implements `suite_design/UI_qc-node.md` §1–§8 in both Classic LiteGraph and Nodes 2.0,
 * including inside subgraphs. Reuses the 6 existing specialised panels via their exported
 * view factories without breaking any legacy standalone node.
 *
 * License: Apache-2.0
 */
import {
  app,
  bindExecutionLifecycle,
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
import { installZoomRepaint, mountPanel } from "./c2c_ui/index.js";
import { createColorQcView } from "./mmx_color_qc_panel.js";
import { createDriftCurveView } from "./w4_drift_curve.js";
import { createSigmaPlotView } from "./w3_sigma_plot.js";
import { createQcGateView } from "./mmx_qc_gate_ui.js";
import {
  QC_MODES,
  classifyReportLines,
  evaluateQcBadge,
  getModeSpec,
  groupModesByPrefix,
  planModeSwitchCleanup,
  shouldDimOutput,
  shouldShowInput,
  stripModePrefix,
} from "./mmx_h3_qc_core.js";

const NODE = "MiniMaxH3_QC";
const ST_KEY = "_mmxH3QcUi";
const STYLE_ID = "mmx-h3qc-panel-v1";
const PANEL_MIN_H = 220;
const NODE_MIN_W = 400;

let _graphLoading = false;

globalThis.__c2cVisibilityOwners = globalThis.__c2cVisibilityOwners || new Set();
globalThis.__c2cVisibilityOwners.add(NODE);

function ensureStyles() {
  ensureCuStyles();
  if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
  const s = document.createElement("style");
  s.id = STYLE_ID;
  s.textContent = `
.mmx-h3qc{display:flex;flex-direction:column;gap:6px;width:100%;height:100%;min-height:0;
  padding:6px 8px;box-sizing:border-box;border-radius:7px;
  background:color-mix(in srgb,var(--cu-sunken) 94%,var(--cu-ground));
  border:1px solid color-mix(in srgb,var(--cu-edge) 85%,transparent);
  color:var(--cu-ink);font:500 11px/1.35 var(--cu-font-ui,system-ui,sans-serif)}
.mmx-h3qc__head{display:flex;align-items:center;gap:6px;flex-wrap:wrap;flex:0 0 auto}
.mmx-h3qc__badge{display:inline-flex;align-items:center;padding:2px 7px;border-radius:4px;
  font:700 11px/1.2 var(--cu-font-mono,monospace);letter-spacing:.04em;text-transform:uppercase;
  white-space:nowrap;border:1px solid var(--cu-edge);background:var(--cu-raised);color:var(--cu-ink-soft)}
.mmx-h3qc__badge--pass{border-color:color-mix(in srgb,var(--cu-ok) 65%,var(--cu-edge));
  background:color-mix(in srgb,var(--cu-ok) 16%,var(--cu-panel));color:var(--cu-ok)}
.mmx-h3qc__badge--warn{border-color:color-mix(in srgb,var(--cu-warn) 70%,var(--cu-edge));
  background:color-mix(in srgb,var(--cu-warn) 16%,var(--cu-panel));color:var(--cu-warn)}
.mmx-h3qc__badge--fail{border-color:color-mix(in srgb,var(--cu-danger) 70%,var(--cu-edge));
  background:color-mix(in srgb,var(--cu-danger) 18%,var(--cu-panel));color:var(--cu-danger)}
.mmx-h3qc__badge--measured{border-color:var(--cu-edge-strong);
  background:color-mix(in srgb,var(--cu-raised) 88%,var(--cu-ground));color:var(--cu-ink-soft)}
.mmx-h3qc__badge--stale{border-style:dashed;border-color:var(--cu-edge-strong);
  background:color-mix(in srgb,var(--cu-ground) 86%,transparent);color:var(--cu-ink-dim)}
.mmx-h3qc__headline{flex:1 1 120px;min-width:0;font:500 11px/1.3 var(--cu-font-ui,system-ui,sans-serif);
  color:var(--cu-ink);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.mmx-h3qc__btn{padding:2px 7px;border-radius:4px;cursor:pointer;flex:0 0 auto;
  font:600 11px/1.3 var(--cu-font-ui,system-ui,sans-serif);
  border:1px solid color-mix(in srgb,var(--cu-edge) 90%,transparent);
  background:color-mix(in srgb,var(--cu-raised) 90%,transparent);color:var(--cu-ink)}
.mmx-h3qc__btn:hover{border-color:var(--cu-accent);
  background:color-mix(in srgb,var(--cu-accent) 18%,var(--cu-raised))}
.mmx-h3qc__btn--warn{border-color:color-mix(in srgb,var(--cu-warn) 65%,var(--cu-edge));
  background:color-mix(in srgb,var(--cu-warn) 14%,var(--cu-panel));color:var(--cu-warn)}
.mmx-h3qc__warnings{display:flex;flex-direction:column;gap:4px;padding:5px 7px;border-radius:5px;
  background:color-mix(in srgb,var(--cu-warn) 10%,var(--cu-panel));
  border:1px solid color-mix(in srgb,var(--cu-warn) 45%,var(--cu-edge));
  max-height:110px;overflow:auto;flex:0 0 auto}
.mmx-h3qc__warnings[hidden]{display:none}
.mmx-h3qc__warning-item{font:500 11px/1.35 var(--cu-font-ui,system-ui,sans-serif);
  color:var(--cu-warn);user-select:text;word-break:break-word}
.mmx-h3qc__body{flex:1 1 auto;min-height:0;overflow:auto;display:flex;flex-direction:column;gap:4px}
.mmx-h3qc__plain{display:flex;flex-direction:column;gap:2px;padding:6px 8px;border-radius:5px;
  background:color-mix(in srgb,var(--cu-ground) 90%,transparent);
  border:1px solid color-mix(in srgb,var(--cu-edge) 70%,transparent);
  user-select:text;cursor:text;flex:1 1 auto;min-height:0;overflow:auto;
  font:500 11px/1.4 var(--cu-font-ui,system-ui,sans-serif);color:var(--cu-ink)}
.mmx-h3qc__plain--mono{font-family:var(--cu-font-mono,monospace);white-space:pre;overflow-x:auto}
.mmx-h3qc__line{white-space:pre-wrap;word-break:break-word}
.mmx-h3qc__plain--mono .mmx-h3qc__line{white-space:pre;word-break:normal}
.mmx-h3qc__line--fail{color:var(--cu-danger);font-weight:600}
.mmx-h3qc__line--warn{color:var(--cu-warn)}
.mmx-h3qc__empty{display:flex;align-items:center;justify-content:center;flex:1 1 auto;
  padding:14px 10px;border-radius:5px;text-align:center;
  background:color-mix(in srgb,var(--cu-ground) 72%,transparent);
  border:1px dashed color-mix(in srgb,var(--cu-edge) 75%,transparent);
  color:var(--cu-ink-dim);font:500 11px/1.4 var(--cu-font-ui,system-ui,sans-serif)}
.mmx-h3qc__menu{position:fixed;z-index:10050;min-width:240px;max-width:340px;max-height:380px;
  overflow:auto;padding:6px;border-radius:8px;box-sizing:border-box;
  background:var(--cu-panel);border:1px solid var(--cu-edge-strong);
  box-shadow:0 12px 28px color-mix(in srgb,var(--cu-ground) 85%,transparent);
  color:var(--cu-ink);font:500 11px/1.35 var(--cu-font-ui,system-ui,sans-serif)}
.mmx-h3qc__menu-group{padding:5px 6px 2px;font:700 11px/1.2 var(--cu-font-mono,monospace);
  letter-spacing:.05em;text-transform:uppercase;color:var(--cu-ink-dim)}
.mmx-h3qc__menu-item{display:block;width:100%;text-align:left;padding:4px 8px;border:0;border-radius:4px;
  background:transparent;color:var(--cu-ink);cursor:pointer;font:500 11px/1.35 var(--cu-font-ui,system-ui,sans-serif)}
.mmx-h3qc__menu-item:hover{background:color-mix(in srgb,var(--cu-accent) 20%,var(--cu-raised))}
.mmx-h3qc__menu-item--active{background:color-mix(in srgb,var(--cu-accent) 26%,var(--cu-raised));
  color:var(--cu-on-accent);font-weight:600}
`;
  document.head.appendChild(s);
}

function getCurrentMode(node) {
  const w = widgetByName(node, "mode");
  if (!w) return QC_MODES[0].key;
  const v = w.value;
  if (v && typeof v === "object" && typeof v.mode === "string") return v.mode;
  return String(v || QC_MODES[0].key);
}

function setCurrentMode(node, key) {
  const w = widgetByName(node, "mode");
  if (!w) return;
  if (w.value && typeof w.value === "object") {
    w.value = { ...w.value, mode: key };
  } else {
    w.value = key;
  }
  w.callback?.(w.value, app?.canvas, node);
  node.setDirtyCanvas?.(true, true);
}

function collectInputContext(node) {
  const values = {};
  const linked = new Set();
  for (const w of node.widgets || []) {
    if (!w || !w.name) continue;
    values[w.name] = w.value;
    values[stripModePrefix(w.name)] = w.value;
  }
  for (const inp of node.inputs || []) {
    if (!inp || !inp.name) continue;
    if (inp.link != null) {
      linked.add(inp.name);
      linked.add(stripModePrefix(inp.name));
    }
  }
  return { values, linked };
}

function applyConditionalVisibility(node) {
  const modeKey = getCurrentMode(node);
  const ctx = collectInputContext(node);
  let changed = false;
  for (const w of node.widgets || []) {
    if (!w || !w.name || w.name === "mode" || w.name === "mmx_h3_qc_panel") continue;
    if (!w.name.startsWith("mode.")) continue;
    const want = shouldShowInput(modeKey, w.name, ctx);
    const curHidden = Boolean(w.__mec_hidden || w.hidden);
    if (want === curHidden) {
      setWidgetVisible(w, want);
      changed = true;
    }
  }
  if (changed) {
    if (vueNodesActive()) {
      vueSyncNodeWidgets(node);
      vueFitNodeHeight(node);
    } else {
      try {
        const min = node.computeSize?.();
        if (min && node.size) {
          node.setSize?.([Math.max(node.size[0], min[0], NODE_MIN_W), Math.max(node.size[1], min[1])]);
        }
      } catch (_e) { /* ignore detached node */ }
      node.setDirtyCanvas?.(true, true);
    }
  }
}

function applyOutputDimming(node) {
  const modeKey = getCurrentMode(node);
  const outs = node.outputs || [];
  for (const out of outs) {
    if (!out || !out.name) continue;
    const dim = shouldDimOutput(modeKey, out.name);
    if (!("__mmxOrigColorOn" in out)) out.__mmxOrigColorOn = out.color_on;
    if (!("__mmxOrigColorOff" in out)) out.__mmxOrigColorOff = out.color_off;
    out.__mmxDimmed = dim;
    if (dim) {
      out.color_on = "rgba(128, 128, 140, 0.28)";
      out.color_off = "rgba(128, 128, 140, 0.22)";
    } else {
      if (out.__mmxOrigColorOn === undefined) delete out.color_on;
      else out.color_on = out.__mmxOrigColorOn;
      if (out.__mmxOrigColorOff === undefined) delete out.color_off;
      else out.color_off = out.__mmxOrigColorOff;
    }
  }
  node.setDirtyCanvas?.(true, true);
}

function snapshotModeInputs(node) {
  const wired = [];
  const graph = node.graph;
  for (const inp of node.inputs || []) {
    if (!inp || !inp.name || inp.link == null) continue;
    const link = graph?.links?.[inp.link];
    wired.push({
      name: inp.name,
      linkId: inp.link,
      originId: link?.origin_id ?? null,
      originSlot: link?.origin_slot ?? null,
    });
  }
  const values = {};
  for (const w of node.widgets || []) {
    if (!w || !w.name || !w.name.startsWith("mode.")) continue;
    values[w.name] = w.value;
  }
  return { wired, values };
}

function reconcileAfterModeSwitch(node, snap) {
  if (!node || !snap) return;
  const graph = node.graph;
  const newInputs = (node.inputs || []).filter((i) => i && i.name);
  const newInputNames = new Set([
    ...newInputs.map((i) => i.name),
    ...(node.widgets || []).filter((w) => w?.name?.startsWith("mode.")).map((w) => w.name),
  ]);

  const newAllowedOptions = {};
  for (const w of node.widgets || []) {
    if (!w?.name?.startsWith("mode.")) continue;
    const opts = w.options?.values;
    if (Array.isArray(opts) && opts.length > 0) {
      newAllowedOptions[stripModePrefix(w.name)] = opts;
    }
  }
  if (!newAllowedOptions.signal) {
    const fallbackChoices = getModeSpec(getCurrentMode(node))?.signalChoices;
    if (Array.isArray(fallbackChoices) && fallbackChoices.length > 0) {
      newAllowedOptions.signal = fallbackChoices;
    }
  }

  const plan = planModeSwitchCleanup(snap.wired, newInputNames, snap.values, newAllowedOptions);

  // Disconnect wires that should not survive the switch (or jumped to an unrelated slot)
  if (graph) {
    const allowedOriginByBase = new Map();
    for (const pw of plan.preserveWires) {
      if (pw.originId != null) allowedOriginByBase.set(pw.baseName, `${pw.originId}:${pw.originSlot}`);
    }
    const dropSet = new Set(plan.disconnect.map((d) => `${d.originId}:${d.originSlot}`));
    for (let idx = 0; idx < (node.inputs || []).length; idx++) {
      const inp = node.inputs[idx];
      if (!inp || inp.link == null) continue;
      const base = stripModePrefix(inp.name);
      const link = graph.links?.[inp.link];
      const sig = link ? `${link.origin_id}:${link.origin_slot}` : null;
      if (base === "on_fail") {
        node.disconnectInput?.(idx);
      } else if (sig && dropSet.has(sig) && allowedOriginByBase.get(base) !== sig) {
        node.disconnectInput?.(idx);
      }
    }
    // Reconnect shared wires that DynamicCombo dropped during input swap
    for (const pw of plan.preserveWires) {
      if (pw.originId == null || pw.originSlot == null) continue;
      const targetIdx = (node.inputs || []).findIndex((i) => stripModePrefix(i?.name) === pw.baseName);
      if (targetIdx < 0) continue;
      if (node.inputs[targetIdx].link != null) continue;
      const srcNode = graph.getNodeById?.(pw.originId);
      if (srcNode) {
        try { srcNode.connect?.(pw.originSlot, node, targetIdx); } catch (_e) { /* ignore incompatible slot */ }
      }
    }
  }

  // Restore shared non-on_fail widget values ONLY when valid in the new mode's options
  let restoredAny = false;
  for (const [base, val] of Object.entries(plan.preserveValues)) {
    const w = widgetByName(node, `mode.${base}`);
    if (!w) continue;
    const opts = w.options?.values;
    if (Array.isArray(opts) && opts.length > 0 && !opts.includes(val)) continue;
    if (w.value !== val) {
      w.value = val;
      restoredAny = true;
    }
  }
  if (restoredAny && vueNodesActive()) {
    try { vueSyncNodeWidgets(node); } catch (_e) { /* ignore */ }
  }
}

function buildDom(node) {
  if (node[ST_KEY]) return node[ST_KEY];
  ensureStyles();

  const root = document.createElement("div");
  root.className = "mmx-h3qc";
  root.addEventListener("pointerdown", (e) => e.stopPropagation());

  const head = document.createElement("div");
  head.className = "mmx-h3qc__head";

  const badge = document.createElement("span");
  badge.className = "mmx-h3qc__badge";
  badge.textContent = "NOT RUN";

  const headline = document.createElement("span");
  headline.className = "mmx-h3qc__headline";
  headline.textContent = "Not run yet";

  const btnWarn = document.createElement("button");
  btnWarn.type = "button";
  btnWarn.className = "mmx-h3qc__btn mmx-h3qc__btn--warn";
  btnWarn.hidden = true;

  const btnModes = document.createElement("button");
  btnModes.type = "button";
  btnModes.className = "mmx-h3qc__btn";
  btnModes.textContent = "Modes ▾";
  btnModes.title = "Pick a check grouped by category";

  const btnCopy = document.createElement("button");
  btnCopy.type = "button";
  btnCopy.className = "mmx-h3qc__btn";
  btnCopy.textContent = "Copy";
  btnCopy.title = "Copy report text";

  head.append(badge, headline, btnWarn, btnModes, btnCopy);

  const warningsBox = document.createElement("div");
  warningsBox.className = "mmx-h3qc__warnings";
  warningsBox.hidden = true;

  const body = document.createElement("div");
  body.className = "mmx-h3qc__body";

  root.append(head, warningsBox, body);

  let openMenu = null;
  let closeMenuOutside = null;
  let copyTimer = 0;

  const closeModeMenu = () => {
    if (openMenu) {
      openMenu.remove();
      openMenu = null;
    }
    if (closeMenuOutside) {
      document.removeEventListener("pointerdown", closeMenuOutside, true);
      closeMenuOutside = null;
    }
  };

  const st = {
    node,
    root,
    badge,
    headline,
    btnWarn,
    btnModes,
    btnCopy,
    warningsBox,
    body,
    state: "empty",
    lastMeta: null,
    lastOutput: null,
    lastText: "",
    activeView: null,
    activeViewMode: null,
    apiOff: [],
    zoomOff: null,
    panelWidget: null,
    widgetUnhooks: [],
  };
  node[ST_KEY] = st;

  const unmountActiveView = () => {
    if (st.activeView) {
      try { st.activeView.destroy?.(); } catch (_e) { /* ignore */ }
      st.activeView = null;
      st.activeViewMode = null;
    }
    body.replaceChildren();
  };

  const renderEmpty = (msg = "Not run yet") => {
    unmountActiveView();
    const empty = document.createElement("div");
    empty.className = "mmx-h3qc__empty";
    empty.textContent = msg;
    body.appendChild(empty);
  };

  const renderPlainReport = (text, mono = false) => {
    unmountActiveView();
    const txt = String(text ?? "");
    if (!txt.trim()) {
      renderEmpty("Not run yet");
      return;
    }
    const box = document.createElement("div");
    box.className = "mmx-h3qc__plain" + (mono ? " mmx-h3qc__plain--mono" : "");
    for (const item of classifyReportLines(txt)) {
      const lineEl = document.createElement("div");
      lineEl.className = "mmx-h3qc__line" + (item.tone !== "plain" ? ` mmx-h3qc__line--${item.tone}` : "");
      lineEl.textContent = item.text || " ";
      box.appendChild(lineEl);
    }
    body.appendChild(box);
  };

  const createPanelForMode = (modeKey) => {
    const spec = getModeSpec(modeKey);
    if (!spec) return null;
    if (spec.panel === "color_qc") {
      return createColorQcView(node, {
        kind: "color_qc",
        widgetPrefix: "mode.",
        pinProp: "_mmxQcPinA_look",
        strictKey: true,
      });
    }
    if (spec.panel === "quality_ab") {
      return createColorQcView(node, {
        kind: "quality_ab",
        widgetPrefix: "mode.",
        pinProp: "_mmxQcPinA_ab",
        strictKey: true,
      });
    }
    if (spec.panel === "roundtrip") {
      return createColorQcView(node, {
        kind: "roundtrip",
        widgetPrefix: "mode.",
        pinProp: "_mmxQcPinA_roundtrip",
        strictKey: true,
      });
    }
    if (spec.panel === "drift") {
      return createDriftCurveView(node, {
        widgetPrefix: "mode.",
        strictKey: true,
        showPreviewImage: true,
      });
    }
    if (spec.panel === "sigma") {
      return createSigmaPlotView(node, {
        widgetPrefix: "mode.",
        strictKey: true,
      });
    }
    if (spec.panel === "qc_gate") {
      return createQcGateView(node, { allowTextFallback: false });
    }
    return null;
  };

  const updateBadgeUi = (info) => {
    badge.textContent = info.word;
    badge.className = "mmx-h3qc__badge" + (info.tone && info.tone !== "neutral" ? ` mmx-h3qc__badge--${info.tone}` : "");
    headline.textContent = info.headline || (info.state === "empty" ? "Not run yet" : "");
    headline.title = headline.textContent;
    warningsBox.replaceChildren();
    if (info.warnings.length > 0) {
      btnWarn.hidden = false;
      btnWarn.textContent = `${info.warnings.length} warning${info.warnings.length === 1 ? "" : "s"}`;
      for (const w of info.warnings) {
        const row = document.createElement("div");
        row.className = "mmx-h3qc__warning-item";
        row.textContent = w;
        warningsBox.appendChild(row);
      }
    } else {
      btnWarn.hidden = true;
      warningsBox.hidden = true;
    }
  };

  const renderForCurrentMode = () => {
    const modeKey = getCurrentMode(node);
    const spec = getModeSpec(modeKey);
    const info = evaluateQcBadge(st.lastMeta, modeKey);
    updateBadgeUi(info);

    if (info.state === "empty") {
      renderEmpty("Not run yet");
      return;
    }
    if (info.stale) {
      renderEmpty(`Last run was from "${info.sourceMode}". Queue again to check "${modeKey}".`);
      return;
    }

    const output = st.lastOutput || {};
    if (spec && spec.panel !== "plain") {
      if (!st.activeView || st.activeViewMode !== modeKey) {
        unmountActiveView();
        const view = createPanelForMode(modeKey);
        if (view) {
          st.activeView = view;
          st.activeViewMode = modeKey;
          body.appendChild(view.el);
        }
      }
      if (st.activeView) {
        const ok = st.activeView.update(output);
        if (ok) return;
        // Missing panel key (e.g., A against B on NaN clip): fall back to plain report view
        unmountActiveView();
      }
    }

    renderPlainReport(st.lastText, Boolean(spec?.mono));
  };

  btnWarn.addEventListener("click", (e) => {
    e.stopPropagation();
    warningsBox.hidden = !warningsBox.hidden;
  });

  btnCopy.addEventListener("click", async (e) => {
    e.stopPropagation();
    const txt = st.lastText || headline.textContent || "";
    if (!txt) return;
    try {
      await navigator.clipboard?.writeText(txt);
      btnCopy.textContent = "Copied";
      clearTimeout(copyTimer);
      copyTimer = setTimeout(() => { btnCopy.textContent = "Copy"; }, 1200);
    } catch (_e) { /* clipboard blocked */ }
  });

  btnModes.addEventListener("click", (e) => {
    e.stopPropagation();
    if (openMenu) {
      closeModeMenu();
      return;
    }
    const modeW = widgetByName(node, "mode");
    const rawOpts = Array.isArray(modeW?.options?.values)
      ? modeW.options.values
      : QC_MODES.map((m) => m.key);
    const groups = groupModesByPrefix(rawOpts);
    const activeKey = getCurrentMode(node);

    const menu = document.createElement("div");
    menu.className = "c2c-ui mmx-h3qc__menu";
    menu.addEventListener("pointerdown", (ev) => ev.stopPropagation());

    for (const g of groups) {
      const h = document.createElement("div");
      h.className = "mmx-h3qc__menu-group";
      h.textContent = g.heading;
      menu.appendChild(h);
      for (const item of g.items) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "mmx-h3qc__menu-item" + (item.key === activeKey ? " mmx-h3qc__menu-item--active" : "");
        btn.textContent = item.label;
        btn.title = item.key;
        btn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          closeModeMenu();
          if (item.key !== getCurrentMode(node)) {
            setCurrentMode(node, item.key);
          }
        });
        menu.appendChild(btn);
      }
    }

    const r = btnModes.getBoundingClientRect();
    menu.style.left = `${Math.max(8, Math.min(window.innerWidth - 260, r.left))}px`;
    menu.style.top = `${Math.max(8, Math.min(window.innerHeight - 390, r.bottom + 4))}px`;
    document.body.appendChild(menu);
    openMenu = menu;

    closeMenuOutside = (ev) => {
      if (!menu.contains(ev.target) && ev.target !== btnModes) closeModeMenu();
    };
    document.addEventListener("pointerdown", closeMenuOutside, true);
  });

  const bindWatchedWidgets = () => {
    for (const off of st.widgetUnhooks) {
      try { off(); } catch (_e) { /* ignore */ }
    }
    st.widgetUnhooks.length = 0;

    const hook = (widget, onChange) => {
      if (!widget) return;
      const orig = widget.callback;
      const wrapped = function (...args) {
        const r = orig?.apply(this, args);
        try { onChange(...args); } catch (_e) { /* never break graph */ }
        return r;
      };
      widget.callback = wrapped;
      st.widgetUnhooks.push(() => {
        if (widget.callback === wrapped) widget.callback = orig;
      });
    };

    const modeW = widgetByName(node, "mode");
    if (modeW && !modeW.__mmxModeHooked) {
      const desc = Object.getOwnPropertyDescriptor(modeW, "value")
        || Object.getOwnPropertyDescriptor(Object.getPrototypeOf(modeW), "value");
      let handledInSetter = false;
      const schedulePostSwitch = (snap) => {
        queueMicrotask(() => {
          if (!node[ST_KEY]) return;
          if (snap) reconcileAfterModeSwitch(node, snap);
          bindWatchedWidgets();
          applyConditionalVisibility(node);
          applyOutputDimming(node);
          renderForCurrentMode();
        });
      };

      if (desc && typeof desc.get === "function" && typeof desc.set === "function" && desc.configurable !== false) {
        Object.defineProperty(modeW, "value", {
          configurable: true,
          enumerable: desc.enumerable ?? true,
          get() {
            return desc.get.call(this);
          },
          set(nextVal) {
            const prevVal = desc.get.call(this);
            const changed = prevVal !== nextVal;
            const snap = (changed && !app?.configuringGraph && !_graphLoading)
              ? snapshotModeInputs(node)
              : null;
            desc.set.call(this, nextVal);
            if (changed) {
              handledInSetter = true;
              schedulePostSwitch(snap);
            }
          },
        });
        st.modeUnhook = () => {
          try { Object.defineProperty(modeW, "value", desc); } catch (_e) { /* ignore */ }
          delete modeW.__mmxModeHooked;
        };
      }

      const origCb = modeW.callback;
      const wrappedCb = function (...args) {
        const wasHandled = handledInSetter;
        handledInSetter = false;
        const snap = (!wasHandled && !app?.configuringGraph && !_graphLoading)
          ? snapshotModeInputs(node)
          : null;
        const r = origCb?.apply(this, args);
        if (!wasHandled) schedulePostSwitch(snap);
        return r;
      };
      modeW.callback = wrappedCb;
      const prevModeUnhook = st.modeUnhook;
      st.modeUnhook = () => {
        if (modeW.callback === wrappedCb) modeW.callback = origCb;
        prevModeUnhook?.();
        delete modeW.__mmxModeHooked;
      };
      modeW.__mmxModeHooked = true;
    }

    for (const watchName of ["mode.signal", "mode.timing", "mode.golden_mode"]) {
      const w = widgetByName(node, watchName);
      if (w) {
        hook(w, () => {
          applyConditionalVisibility(node);
          if (st.activeView?.render) st.activeView.render();
        });
      }
    }
  };

  st.renderForCurrentMode = renderForCurrentMode;
  st.bindWatchedWidgets = bindWatchedWidgets;
  st.refreshUiState = () => {
    bindWatchedWidgets();
    applyConditionalVisibility(node);
    applyOutputDimming(node);
    renderForCurrentMode();
  };

  st.panelWidget = mountPanel(node, "mmx_h3_qc_panel", root, { minHeight: PANEL_MIN_H, fill: true });
  st.panelWidget.onPanelResize = () => st.activeView?.redraw?.();
  st.zoomOff = installZoomRepaint(node, () => st.activeView?.redraw?.(), "_mmxH3QcZoom");

  st.apiOff.push(bindExecutionLifecycle(node, st, {
    onStart: () => {
      st.state = "loading";
      badge.textContent = "RUNNING";
      badge.className = "mmx-h3qc__badge mmx-h3qc__badge--measured";
      headline.textContent = "Checking…";
    },
    onAbort: (msg) => {
      st.state = "error";
      const errText = String(msg || "Check stopped the run.");
      st.lastMeta = {
        mode: getCurrentMode(node),
        verdict: "fail",
        headline: errText.split(/\r?\n/)[0].slice(0, 140),
        warnings: [],
      };
      st.lastOutput = { text: [errText] };
      st.lastText = errText;
      updateBadgeUi(evaluateQcBadge(st.lastMeta, getCurrentMode(node)));
      renderPlainReport(errText, false);
    },
  }));

  chainOnRemoved(node, () => {
    clearTimeout(copyTimer);
    closeModeMenu();
    try { st.modeUnhook?.(); } catch (_e) { /* ignore */ }
    st.modeUnhook = null;
    for (const off of st.widgetUnhooks) {
      try { off(); } catch (_e) { /* ignore */ }
    }
    st.widgetUnhooks.length = 0;
    unmountActiveView();
    try { st.zoomOff?.(); } catch (_e) { /* ignore */ }
    disposeState(node, ST_KEY);
  });

  bindWatchedWidgets();
  applyConditionalVisibility(node);
  applyOutputDimming(node);
  renderEmpty("Not run yet");
  return st;
}

function handleExecuted(node, output) {
  const st = buildDom(node);
  st.state = "ready";
  const rawMeta = Array.isArray(output?.mmx_qc) ? output.mmx_qc[0] : output?.mmx_qc;
  const text = firstUiString(output, "text") || "";
  st.lastOutput = output || {};
  st.lastText = String(text);
  st.lastMeta = rawMeta && typeof rawMeta === "object"
    ? rawMeta
    : {
        mode: getCurrentMode(node),
        verdict: "measured only",
        headline: String(text).split(/\r?\n/)[0].slice(0, 140),
        warnings: [],
      };
  st.renderForCurrentMode();
}

app.registerExtension({
  name: "MiniMaxH3.H3QCPanel",
  beforeLoadGraph() {
    _graphLoading = true;
  },
  afterLoadGraph() {
    _graphLoading = false;
  },
  onGraphLoadError() {
    _graphLoading = false;
  },
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE) return;

    const origCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = origCreated?.apply(this, arguments);
      if (this.size && this.size[0] < NODE_MIN_W) this.size[0] = NODE_MIN_W;
      buildDom(this);
      return r;
    };

    const origCfg = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = origCfg?.apply(this, arguments);
      const st = buildDom(this);
      queueMicrotask(() => {
        if (this[ST_KEY] === st) st.refreshUiState();
      });
      return r;
    };

    const origConn = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function () {
      const r = origConn?.apply(this, arguments);
      if (this[ST_KEY]) applyConditionalVisibility(this);
      return r;
    };

    const origExec = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (output) {
      const r = origExec?.apply(this, arguments);
      try { handleExecuted(this, output || {}); } catch (_e) { /* never break graph */ }
      return r;
    };
  },
});
