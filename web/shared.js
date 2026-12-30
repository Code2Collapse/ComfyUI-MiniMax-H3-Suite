/**
 * MiniMax H3 Suite — shared DOM-widget helpers.
 * Theme vars read from comfyui_frontend_package 1.45.21:
 *   groupNode-CZraG87T.css — --bg-color, --fg-color, --comfy-menu-bg,
 *   --comfy-input-bg, --border-color, --input-text
 *   GraphView-hWkD98Et.css — --p-primary-color, --text-primary
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// Each entry is a CHAIN, most specific first:
//   1. --c2c-*   published on :root by CustomNodePacks' theme, which owns the
//                house palette and its variants. When that pack is installed -
//                the normal case here - this suite follows it, so a node from
//                one pack and a node from another stop looking like they came
//                from different products.
//   2. a ComfyUI core var, so a MiniMaxSuite-only install still follows
//      whatever palette the user picked in ComfyUI itself.
//   3. a literal, which is the colour this pack already shipped.
//
// Nothing is IMPORTED from the other pack. A cross-pack import would 404 the
// moment someone installed this suite on its own, and a 404 on a module import
// takes down the whole pack's front-end, not just one widget.
export const THEME_VARS = {
  bg: ["--c2c-bg", "--bg-color", "#1a1a1a"],
  fg: ["--c2c-fg", "--fg-color", "#ddd"],
  menuBg: ["--c2c-panelBg", "--comfy-menu-bg", "#353535"],
  inputBg: ["--c2c-surface0", "--comfy-input-bg", "#222"],
  border: ["--c2c-border", "--border-color", "#4a4a4a"],
  inputText: ["--c2c-fg", "--input-text", "#ccc"],
  primary: ["--c2c-mauve", "--p-primary-color", "#4cc3ff"],
  textPrimary: ["--c2c-fg", "--text-primary", "#e8e8e8"],
  dim: ["--c2c-dim", "--descrip-text", "#999"],
  ok: ["--c2c-ok", null, "#7ee0a8"],
  warn: ["--c2c-warn", null, "#ffd166"],
  danger: ["--c2c-danger", null, "#f87171"],
  well: ["--c2c-surface1", "--comfy-input-bg", "#222"],
};

export function themeVar(name) {
  // Accepts EITHER a short key from THEME_VARS ("inputBg") or a raw custom
  // property ("--comfy-input-bg"). It used to accept only the short key and
  // fall back to --fg-color for anything else, silently: on 2026-09-20 that
  // painted the mask-gate plot's background with the FOREGROUND colour, i.e.
  // a white slab in a dark theme, and nothing anywhere reported a problem.
  // A name that resolves to nothing now returns "" so the caller's own
  // `|| "#1e1e1e"` fallback takes effect instead of a wrong colour.
  const entry = THEME_VARS[name];
  if (!entry) {
    // A raw custom property, which callers do pass.
    if (typeof document === "undefined" || !String(name).startsWith("--")) return "";
    return read(name);
  }
  const fallback = entry[entry.length - 1];
  if (typeof document === "undefined") return fallback;
  for (const key of entry.slice(0, -1)) {
    if (!key) continue;
    const v = read(key);
    if (v) return v;
  }
  return fallback;
}

function read(prop) {
  try {
    return getComputedStyle(document.documentElement)
      .getPropertyValue(prop).trim();
  } catch {
    return "";
  }
}

export function rafThrottle(fn) {
  let raf = 0;
  let lastArgs = null;
  const run = () => {
    raf = 0;
    const args = lastArgs;
    lastArgs = null;
    if (args) fn(...args);
  };
  return (...args) => {
    lastArgs = args;
    if (!raf) raf = requestAnimationFrame(run);
  };
}

export function cancelRaf(handle) {
  if (handle) cancelAnimationFrame(handle);
}

/** Chain onRemoved — F-INV4: never replace, always wrap. */
export function chainOnRemoved(node, cleanup) {
  const orig = node.onRemoved;
  node.onRemoved = function (...a) {
    try { cleanup?.(); } catch (_) { /* never break graph */ }
    return orig?.apply(this, a);
  };
}

export function disposeState(node, key) {
  const st = node[key];
  if (!st) return;
  stopLoadingLoop(st);
  if (st.resizeObs) {
    try { st.resizeObs.disconnect(); } catch (_) {}
  }
  if (st.apiOff) {
    for (const off of st.apiOff) {
      try { off(); } catch (_) {}
    }
  }
  delete node[key];
}

export function setupDpiCanvas(canvas, cssW, cssH) {
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const w = Math.max(1, Math.floor(cssW * dpr));
  const h = Math.max(1, Math.floor(cssH * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  canvas.style.width = `${cssW}px`;
  canvas.style.height = `${cssH}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

export function widgetByName(node, name) {
  return (node.widgets || []).find((w) => w.name === name);
}

/**
 * Append DOM widget LAST — built-in schema widgets are already present when JS runs.
 * Never call addWidget after addDOMWidget (Comfy-Org/ComfyUI_frontend#7942).
 */
/** Repaint when `el` changes size - the node was resized. Without it a viewer
 *  kept the width it was first painted at and the rest of a widened node was
 *  dead space. Disconnected when the node is removed. */
export function observeResize(node, el, repaint) {
  if (typeof ResizeObserver !== "function" || !el) return;
  const ro = new ResizeObserver(() => repaint());
  ro.observe(el);
  chainOnRemoved(node, () => ro.disconnect());
}

export function addDomWidgetLast(node, id, el, computeHeight) {
  const w = node.addDOMWidget(id, "div", el, { serialize: false });
  w.computeSize = (width) => [0, computeHeight(width)];
  return w;
}

export function bindExecutionLifecycle(node, st, { onStart, onAbort }) {
  const offs = [];
  const add = (type, fn) => {
    api.addEventListener(type, fn);
    offs.push(() => api.removeEventListener(type, fn));
  };

  // fe 1.53 sends the executing node's id ITSELF as the detail ("12" or "12:5" inside a subgraph), not {node}
  // (L9.259: the loading state never started and errors never reached the panels)
  // execution id only: a bare local-id fallback made a subgraph node "5" answer for root node "5" (agy plan s2 #1)
  const isMe = (id) => isExecIdOf(node, id);
  add("executing", (e) => {
    const d = e.detail;
    const id = d != null && typeof d === "object" ? d.node : d;
    if (isMe(id)) {
      onStart?.();
      return;
    }
    if (id == null && st.state === "loading") {
      onAbort?.("Execution finished without a UI update for this node.");
    }
  });

  add("execution_error", (e) => {
    const d = e.detail || {};
    const nid = d.node_id ?? d.node;
    if (nid != null && !isMe(nid)) return;
    onAbort?.(d.exception_message || d.exception_type || "Execution error.");
  });

  add("execution_interrupted", () => {
    if (st.state === "loading") {
      onAbort?.("Execution interrupted.");
    }
  });

  return () => { for (const off of offs) off(); };
}

export function startLoadingLoop(st, paintFn) {
  stopLoadingLoop(st);
  const tick = () => {
    if (st.state !== "loading") {
      st.raf = 0;
      return;
    }
    paintFn();
    st.raf = requestAnimationFrame(tick);
  };
  st.raf = requestAnimationFrame(tick);
}

export function stopLoadingLoop(st) {
  cancelRaf(st.raf);
  st.raf = 0;
}

export function firstUiString(output, key) {
  const v = output?.[key];
  if (Array.isArray(v)) return v[0];
  return v;
}

export function imageUrlFromUi(ui, key = "images") {
  return maskFromOutput(ui, key);
}

export function maskFromOutput(output, key) {
  const v = output?.[key];
  const meta = Array.isArray(v) ? v[0] : v;
  if (!meta) return null;
  if (meta.filename) {
    const params = new URLSearchParams({
      filename: meta.filename,
      subfolder: meta.subfolder || "",
      type: meta.type || "temp",
      rand: String(Date.now()),
    });
    return api.apiURL(`/view?${params}`);
  }
  return null;
}

export function parseJsonSafe(text) {
  if (text == null) return null;
  const s = String(text).trim();
  if (!s) return null;
  try { return JSON.parse(s); } catch (_) { return null; }
}

/** Split `text` into lines no wider than `maxW` in ctx's current font.
 *  Explicit "\n" breaks are kept; a single word wider than maxW gets its own line. */
export function wrapText(ctx, text, maxW) {
  const out = [];
  for (const para of String(text || "").split("\n")) {
    let line = "";
    for (const word of para.split(/\s+/).filter(Boolean)) {
      const next = line ? `${line} ${word}` : word;
      if (line && ctx.measureText(next).width > maxW) {
        out.push(line);
        line = word;
      } else {
        line = next;
      }
    }
    out.push(line);
  }
  return out;
}

export function drawPlaceholder(ctx, w, h, message, state = "empty") {
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = themeVar("menuBg");
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = themeVar("border");
  ctx.strokeRect(0.5, 0.5, w - 1, h - 1);
  ctx.fillStyle = state === "error" ? "#f87171" : themeVar("inputText");
  ctx.font = "12px sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  // Word-wrapped to the box: centred single lines ran off both edges of any
  // box narrower than the hint (Mask Prep's half-width pane, Pose Puppeteer).
  const lines = wrapText(ctx, message, Math.max(40, w - 16));
  const lh = 16;
  const y0 = h / 2 - ((lines.length - 1) * lh) / 2;
  lines.forEach((ln, i) => ctx.fillText(ln, w / 2, y0 + i * lh));
}

export function drawLoadingSpinner(ctx, w, h) {
  drawPlaceholder(ctx, w, h, "Running…", "loading");
  const t = Date.now() / 1000;
  const cx = w / 2;
  const cy = h / 2 - 20;
  const r = 10;
  ctx.strokeStyle = themeVar("primary");
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(cx, cy, r, t * 6, t * 6 + Math.PI * 1.2);
  ctx.stroke();
}

// ── show / hide a widget in both renderers ──────────────────────────────────
// PORTED FROM: ComfyUI-CustomNodePacks js/_widget_visibility.js (Code2Collapse, Apache-2.0; same author) - copied,
// not imported, for the reason at the top of this file. Classic: type "hidden" + a collapsed computeSize, and the
// DOM element / .dom-widget wrapper hidden too (DOM widgets otherwise stay drawn over the node). Nodes 2.0 decides
// from options.hidden and only rebuilds its rows when a widget is ADDED, so vueSyncNodeWidgets mirrors the state and
// nudges a rebuild; vueFitNodeHeight then fits the node to its content.

export function setWidgetVisible(widget, visible) {
  if (!widget) return;
  // L9.426 / 1.61.21: a widget card (c2c_ui/widget_card.js) stands in for this widget. Route owner intent to the card
  // row so mmx_node_layout.js never leaves folded rows expanded or unhides raw LiteGraph widgets over the card.
  if (widget.__c2cCard && !widget.__c2cCard.disposed) {
    widget.__c2cWanted = !!visible;
    if (visible) delete widget.__mec_hidden;
    else widget.__mec_hidden = true;
    widget.__c2cCard.refreshSoon?.();
    return;
  }
  if (visible) {
    if ("__mec_origType" in widget) {
      const t = widget.__mec_origType;
      if (t === undefined) delete widget.type; else widget.type = t;
      delete widget.__mec_origType;
    }
    if ("__mec_origComputeSize" in widget) {
      const cs = widget.__mec_origComputeSize;
      if (cs === undefined) delete widget.computeSize; else widget.computeSize = cs;
      delete widget.__mec_origComputeSize;
    }
    if ("__mec_origComputeLayoutSize" in widget) {
      const cls = widget.__mec_origComputeLayoutSize;
      if (cls === undefined) delete widget.computeLayoutSize; else widget.computeLayoutSize = cls;
      delete widget.__mec_origComputeLayoutSize;
    }
    if ("__mec_origDraw" in widget) {
      const dr = widget.__mec_origDraw;
      if (dr === undefined) delete widget.draw; else widget.draw = dr;
      delete widget.__mec_origDraw;
    }
    widget.hidden = false;
    const el = widget.element;
    if (el) {
      el.style.display = ("__mec_origElDisplay" in widget) ? (widget.__mec_origElDisplay ?? "") : "";
      delete widget.__mec_origElDisplay;
      const wrap = el.parentElement;
      if (wrap && wrap.classList?.contains("dom-widget")) {
        wrap.style.display = ("__mec_origWrapDisplay" in widget) ? (widget.__mec_origWrapDisplay ?? "") : "";
        delete widget.__mec_origWrapDisplay;
      }
    }
    delete widget.__mec_hidden;
    if (widget.options) widget.options.hidden = false;
  } else {
    // Preserve widget.type so Convert-to-Input & GetNode/SetNode wiring stay available on ALL H3-Suite nodes!
    if (!("__mec_origComputeSize" in widget)) widget.__mec_origComputeSize = widget.computeSize;
    if (!("__mec_origComputeLayoutSize" in widget)) widget.__mec_origComputeLayoutSize = widget.computeLayoutSize;
    if (!("__mec_origDraw" in widget)) widget.__mec_origDraw = widget.draw;
    widget.computeSize = () => [0, -4];
    widget.computeLayoutSize = () => ({ minWidth: 0, minHeight: 0 });
    widget.draw = () => {};
    widget.hidden = true;
    widget.options = widget.options || {};
    widget.options.hidden = true;
    const el = widget.element;
    if (el) {
      if (!("__mec_origElDisplay" in widget)) widget.__mec_origElDisplay = el.style.display;
      el.style.display = "none";
      const wrap = el.parentElement;
      if (wrap && wrap.classList?.contains("dom-widget")) {
        if (!("__mec_origWrapDisplay" in widget)) widget.__mec_origWrapDisplay = wrap.style.display;
        wrap.style.display = "none";
      }
    }
    widget.__mec_hidden = true;
  }
}

export function vueNodesActive() {
  try {
    return app?.ui?.settings?.getSettingValue?.("Comfy.VueNodes.Enabled") === true;
  } catch (_e) { return false; }
}

export function vueSyncNodeWidgets(node) {
  if (!node?.widgets || !vueNodesActive()) return;
  for (const w of node.widgets) {
    if (!w) continue;
    w.options = w.options || {};
    w.options.hidden = String(w.type).includes("hidden") || w.hidden === true;
  }
  if (!vueNodeElement(node)) return;   // before the first mount (or not in the shown graph): nothing to nudge
  if (node.__mecVueNudgePending) return;
  node.__mecVueNudgePending = true;
  requestAnimationFrame(() => requestAnimationFrame(() => {
    node.__mecVueNudgePending = false;
    try {
      const d = node.addWidget("number", "__mec_vue_sync__", 0, () => {}, { serialize: false });
      const i = node.widgets.indexOf(d);
      if (i >= 0) node.widgets.splice(i, 1);
    } catch (_e) { /* node may be mid-removal */ }
  }));
}

function _vueChromeHeight(el) {
  const fallback = globalThis.LiteGraph?.NODE_TITLE_HEIGHT ?? 30;
  if (!el) return fallback;
  const headerH = el.querySelector?.(".lg-node-header")?.offsetHeight || 0;
  let padBorder = 0;
  try {
    const cs = typeof getComputedStyle === "function" ? getComputedStyle(el) : null;
    if (cs) {
      padBorder = (parseFloat(cs.borderTopWidth) || 0) + (parseFloat(cs.borderBottomWidth) || 0)
        + (parseFloat(cs.paddingTop) || 0) + (parseFloat(cs.paddingBottom) || 0);
    }
  } catch (_e) { /* ignore */ }
  return headerH > 0 ? Math.round(headerH + padBorder) : fallback;
}

export function vueFitNodeHeight(node) {
  if (!node || !vueNodesActive() || node.__mecVueFitPending) return;
  if (app?.configuringGraph) return;
  if ((app?.canvas?.ds?.scale ?? 1) < 0.5) return;
  node.__mecVueFitPending = true;
  let wait = 60, settle = 2;
  const done = () => { node.__mecVueFitPending = false; };
  const step = () => {
    if (app?.configuringGraph || (app?.canvas?.ds?.scale ?? 1) < 0.5) { done(); return; }
    const el = vueNodeElement(node);
    if ((!el || node.__mecVueNudgePending) && --wait > 0) { requestAnimationFrame(step); return; }
    if (--settle > 0) { requestAnimationFrame(step); return; }
    if (!el || !node.graph || el.offsetParent === null || el.offsetWidth < 120) { done(); return; }
    const width = node.size[0];
    const before = node.size[1];
    const chrome = _vueChromeHeight(el);
    let targetH = 0;
    try {
      const prevHeight = el.style.height;
      const prevMinHeight = el.style.minHeight;
      el.style.height = "auto";
      el.style.minHeight = "0px";
      const measured = el.offsetHeight || 0;
      el.style.height = prevHeight;
      el.style.minHeight = prevMinHeight;
      if (measured > chrome) targetH = measured - chrome;
    } catch (_e) { /* keep current height on error */ }
    done();
    try {
      if (!node.graph) return;
      if (Number(node.__c2cSavedH) > 0) {
        if (targetH > 0) {
          const saved = Number(node.__c2cSavedH);
          const desired = saved > targetH + 1500 ? targetH : Math.max(targetH, saved);
          if (Math.abs(before - desired) >= 4) {
            node.setSize([width, desired]);
            node.setDirtyCanvas?.(true, true);
          }
        }
        return;
      }
      const nextH = targetH > 0 ? targetH : before;
      if (Math.abs(nextH - before) >= 4) {
        node.setSize([width, nextH]);
        node.setDirtyCanvas?.(true, true);
      }
    } catch (_e) { /* node may be mid-removal */ }
  };
  requestAnimationFrame(step);
}

// ── nodes inside subgraphs (C2C L2.47) ──────────────────────────────────────
// `app.graph` is the ROOT graph only. A node inside a subgraph is named by the server with a composite id
// ("12:5", "12:5:7" when nested) - Number() of that is NaN - and is not in app.graph._nodes.

/** The node a server event names: a plain id, or "outer:inner[:deeper]" through (nested) subgraphs. */
export function findNodeByExecId(idLike) {
  const root = app.graph;
  if (!root || idLike == null || idLike === "") return null;
  const byId = (g, id) => (g?._nodes || []).find((n) => String(n.id) === String(id)) || null;
  const parts = String(idLike).split(":");
  let g = root;
  let node = null;
  for (let i = 0; i < parts.length; i++) {
    node = byId(g, parts[i]);
    if (!node) return null;
    if (i < parts.length - 1) {
      g = node.subgraph;
      if (!g) return null;
    }
  }
  return node;
}

/** Whether a server event's node id (plain or "outer:inner") names exactly this node instance. No bare local-id
 *  fallback: ids are unique per graph only, so "5" inside a subgraph is not root node "5". */
export function isExecIdOf(node, idLike) {
  return !!node && idLike != null && idLike !== "" && findNodeByExecId(idLike) === node;
}

/** The Nodes 2.0 element of `node`, or null. Only the graph on screen is mounted and ids are unique per graph only:
 *  for a node of another graph (root "5" while subgraph "5" is shown) a document-wide [data-node-id] lookup returns
 *  the WRONG node's element, so that case answers null. */
export function vueNodeElement(node) {
  if (!node || node.id == null) return null;
  const shown = app?.canvas?.graph;
  if (shown && node.graph && node.graph !== shown) return null;
  const id = String(node.id);
  const sel = typeof CSS !== "undefined" && CSS.escape ? CSS.escape(id) : id.replace(/["\\]/g, "\\$&");
  try { return document.querySelector(`[data-node-id="${sel}"]`); } catch (_e) { return null; }
}

/** Every node of the workflow, subgraphs included (each subgraph definition visited once). */
export function forEachNode(fn) {
  const seen = new Set();
  const stack = [app.graph];
  while (stack.length) {
    const g = stack.pop();
    if (!g || seen.has(g)) continue;
    seen.add(g);
    for (const n of g._nodes || []) {
      fn(n, g);
      if (n.subgraph) stack.push(n.subgraph);
    }
  }
}

export { app, api };
