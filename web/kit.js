// kit.js — the house UI layer applied to EVERY MiniMaxH3_* node.
//
// WHY: this pack has 62 nodes and six widgets. The six that need a bespoke
// picture have one (box trajectory, token grid, sigma plot, drift curve, crop
// plan, context windows). The other 56 do not need a picture - they need the
// same three things every node needs, so those are implemented once here:
//
//   1. H3 errors in plain English. H3's failure modes are specific and
//      unhelpful raw: "No module named 'comfy.ldm.minimax'" means the ComfyUI
//      BUILD lacks H3, not that this pack is broken; a frame count that is not
//      n % 17 == 5 fails deep inside the layout with no mention of 17. See
//      h3_errors.js.
//   2. A stage badge - Spine / Sampling / Mask / Crop / Long / Face / Motion /
//      Prompt. 62 nodes across one prefix are otherwise indistinguishable.
//   3. Run status, so you can see which pass in a long chain actually ran.
//
// Sits UNDER the bespoke widgets; it adds a row and never replaces anything.
// Plain ES module, no Vue, nothing touches `window` at import time.

import { app, api, chainOnRemoved, findNodeByExecId, forEachNode, themeVar, vueFitNodeHeight, vueNodesActive } from "./shared.js";
import { humaniseH3Error } from "./h3_errors.js";

const PREFIX = "MiniMaxH3_";
const ST = "_mmxKit";

// Stage hues as PALETTE keys plus the literal this pack shipped, so the badges
// move with the theme instead of being eleven fixed colours that clash with
// whatever ground ends up behind them.
const STAGE_COLOR = {
  Spine:     ["blue",     "#5a8fc8"],
  Sampling:  ["peach",    "#c8894a"],
  Mask:      ["teal",     "#4fb3a5"],
  Crop:      ["green",    "#7db35a"],
  Long:      ["mauve",    "#a07cc8"],
  Face:      ["maroon",   "#c85a7d"],
  Motion:    ["yellow",   "#d1a33a"],
  Prompt:    ["overlay2", "#8a8a8a"],
  Spectrum:  ["sky",      "#5aa8c8"],
  Authoring: ["overlay2", "#8a8a8a"],
  QC:        ["red",      "#d16a6a"],
  Conditioning: ["lavender", "#9a8fd1"],
  // agy plan s2 #3: every shipped category gets a stage (pairs re-used from the rows above - no new hues).
  // Order matters for stageOf's substring fallback: DEPR before Regenerate ("DEPR/Regenerate IC").
  HDR:       ["yellow",   "#d1a33a"],
  Color:     ["lavender", "#9a8fd1"],
  Replace:   ["maroon",   "#c85a7d"],
  Subject:   ["maroon",   "#c85a7d"],
  Director:  ["mauve",    "#a07cc8"],
  Continuation: ["mauve", "#a07cc8"],
  "Temporal Windows": ["mauve", "#a07cc8"],
  Bridge:    ["teal",     "#4fb3a5"],
  Media:     ["teal",     "#4fb3a5"],
  Audio:     ["sky",      "#5aa8c8"],
  Control:   ["green",    "#7db35a"],
  Finish:    ["blue",     "#5a8fc8"],
  Latent:    ["peach",    "#c8894a"],
  Image:     ["peach",    "#c8894a"],
  Diagnostics: ["red",    "#d16a6a"],
  Job:       ["overlay2", "#8a8a8a"],
  DEPR:      ["overlay2", "#8a8a8a"],
  Regenerate: ["peach",   "#c8894a"],
};

function stageColor(stage) {
  const entry = STAGE_COLOR[stage];
  if (!entry) return themeVar("dim");
  return themeVar("--c2c-" + entry[0]) || entry[1];
}

function stageOf(nodeData) {
  const cat = String(nodeData?.category || "");
  const tail = cat.split("/").pop() || "";
  if (STAGE_COLOR[tail]) return tail;
  for (const k of Object.keys(STAGE_COLOR)) if (cat.includes(k)) return k;
  return "";
}

function buildStrip(stage) {
  const el = document.createElement("div");
  el.style.cssText =
    "display:flex;align-items:center;gap:6px;width:100%;box-sizing:border-box;" +
    `font:10px system-ui,sans-serif;color:${themeVar("inputText")};padding:1px 2px;min-height:14px;`;

  const badge = document.createElement("span");
  if (stage) {
    badge.textContent = stage;
    // a ghost chip: the stage hue tints the text, edge and ground of the chip -
    // a solid pastel pill read as a stock tag on the night body.
    // L9.321 (matrix R4): the text was the bare hue at 9 px over a 14 % see-through tint (4.1-4.4:1 on the night
    // body, 1.1-1.9:1 on core's light palette). Now an opaque C2C ground and the hue mixed into the C2C ink:
    // >= 8:1 for every family hue (computed), 10 px.
    const hue = stageColor(stage);
    const ink = "var(--c2c-fg, #e8e6f7)", ground = "var(--c2c-bg2, #0c0d23)";
    badge.style.cssText =
      "flex:0 0 auto;padding:0 6px;border-radius:4px;font-size:10px;font-weight:600;" +
      `letter-spacing:.06em;text-transform:uppercase;line-height:12px;color:color-mix(in srgb, ${hue} 40%, ${ink});` +
      `background:color-mix(in srgb, ${hue} 20%, ${ground});` +
      `border:1px solid color-mix(in srgb, ${hue} 55%, ${ground});`;
  }

  const status = document.createElement("span");
  status.style.cssText =
    "flex:1 1 auto;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;opacity:.7;";

  // L9 agy #5: copy the full error (message + traceback) - the 3-line strip and the hover both cut it
  const copy = document.createElement("button");
  copy.type = "button";
  copy.textContent = "copy";
  copy.title = "Copy the full error text";
  copy.style.cssText =
    "flex:0 0 auto;display:none;padding:0 5px;border-radius:4px;font:10px system-ui,sans-serif;line-height:12px;" +
    "cursor:pointer;color:var(--c2c-fg, #e8e6f7);background:var(--c2c-bg2, #0c0d23);" +
    "border:1px solid var(--c2c-surface2, #585b70);";
  // a stage-less node gets no badge element at all (an empty span still took the flex gap)
  if (stage) el.append(badge);
  el.append(status, copy);
  return { el, badge, status, copy };
}

/** Clipboard write with the textarea fallback (http:// LAN pages have no navigator.clipboard). Resolves true/false. */
function copyText(text) {
  const legacy = () => {
    try {
      const ta = document.createElement("textarea");
      ta.value = text; ta.style.cssText = "position:fixed;left:-9999px;top:0;";
      document.body.appendChild(ta); ta.select();
      const ok = document.execCommand("copy"); ta.remove(); return ok;
    } catch (_e) { return false; }
  };
  try {
    if (navigator.clipboard?.writeText) return navigator.clipboard.writeText(text).then(() => true, () => legacy());
  } catch (_e) { /* fall through */ }
  return Promise.resolve(legacy());
}

/** Hover text for an error: the plain-English message, then the exception's own first line (L9.259 - the hover used
 *  to be the raw traceback). Pure; tests/test_kit_error_row.py runs it. */
export function errorTooltip(plain, raw) {
  const line = String(raw || "").split("\n").map((l) => l.trim()).find(Boolean) || "";
  return line && line !== plain ? `${plain}\n\n${line}` : String(plain || "");
}

/** Strip height for a state: one 18 px row, or (an error) up to ERROR_LINES wrapped rows of the measured text. */
export const ERROR_LINES = 3;
export function stripHeight(state, textHeight) {
  if (state !== "error") return 18;
  return Math.max(18, Math.min(Math.ceil(textHeight || 0) + 4, ERROR_LINES * 13 + 4));
}

/** L9.290: strip text + hover for a node core serves from its cache. phase: "start" (listed in execution_cached),
 *  "shown" (core resent the last ui - has_intermediate_output nodes, at the end of a run that finishes) or "stopped"
 *  (the run ended with an error / cancel before that resend). hasUi: the node has a panel or report to refill. Pure;
 *  tests/test_kit_cached_status.py runs it. */
export function cachedStatus(phase, hasUi) {
  if (phase === "shown") {
    return { text: "cached · last result", title: "Inputs unchanged: ComfyUI reused this node's last result instead of running it again." };
  }
  if (phase === "stopped" && hasUi) {
    return {
      text: "cached · result not shown (run stopped)",
      title: "Inputs unchanged, so ComfyUI did not run this node. It sends a cached node's last result only when the " +
             "whole run finishes, and this run stopped first. Fix the error (or let the run finish) and queue again: " +
             "the node will not re-run, its result just comes back.",
    };
  }
  return { text: "cached", title: "Inputs unchanged: ComfyUI reused this node's last result instead of running it again." +
           (hasUi ? " Its panel refills when the run finishes." : "") };
}

function setStatus(st, text, tone) {
  const err = tone === "error";
  st.status.textContent = text || "";
  st.status.style.color = err ? themeVar("danger") : "";
  st.status.style.opacity = err ? "1" : ".7";
  // an error wraps to ERROR_LINES lines (it was one ellipsed row: cut to a few words, L9.259); other states stay one row
  st.status.style.whiteSpace = err ? "normal" : "nowrap";
  st.status.style.display = err ? "-webkit-box" : "";
  st.status.style.webkitBoxOrient = err ? "vertical" : "";
  st.status.style.webkitLineClamp = err ? String(ERROR_LINES) : "";
  st.status.style.lineHeight = err ? "13px" : "";
  st.status.style.overflowWrap = err ? "anywhere" : "";
  st.status.title = err ? errorTooltip(text, st.fullError) : "";
  st.ui.el.style.alignItems = err ? "flex-start" : "center";
  if (st.ui.copy) st.ui.copy.style.display = err ? "" : "none";
  refitStrip(st, err);
}

function showCached(st, phase) {
  const s = cachedStatus(phase, !!st.node?._mmxResendsUi);
  setStatus(st, s.text, phase === "shown" ? "ok" : "");
  st.status.title = s.title;          // setStatus clears the hover outside errors
}

/** Grow / shrink the node when the strip's height changes (never on a same-height status change). */
function refitStrip(st, err) {
  const node = st.node;
  if (!node) return;
  const h = stripHeight(err ? "error" : "", st.status.scrollHeight);
  const old = st.height || 18;
  if (h === old) return;
  st.height = h;
  try {
    if (vueNodesActive()) { vueFitNodeHeight(node); return; }
    // classic: add / remove only the strip's change, so a node the user sized by hand keeps its extra room
    if (node.graph) node.setSize([node.size[0], Math.max(node.computeSize?.()[1] ?? 0, node.size[1] + h - old)]);
    node.setDirtyCanvas?.(true, true);
  } catch (_e) { /* node may be mid-removal */ }
}

/** The saved values with one trailing placeholder when core's legacy migration would otherwise drop entries at
 *  forceInput positions (the mask below is the one frontend 1.53's migrateWidgetsValues builds); else `vals`
 *  itself. Pure, so tests/test_kit_configure_guard.py runs it against core's function. */
export function guardWidgetValues(defs, widgetNames, vals) {
  if (!defs || !Array.isArray(vals)) return vals;
  const names = new Set(widgetNames);
  const mask = Object.values(defs).filter((d) => names.has(d.name) || d.forceInput)
    .flatMap((d) => (d.control_after_generate ? [!!d.forceInput, false] : [!!d.forceInput]));
  return mask.some(Boolean) && mask.length === vals.length ? [...vals, null] : vals;
}

app.registerExtension({
  name: "MiniMaxH3.HouseKit",

  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!String(nodeData?.name || "").startsWith(PREFIX)) return;
    const stage = stageOf(nodeData);
    // Nodes 2.0 folds `advanced` inputs behind "Show advanced inputs" but keeps the node at the classic height that
    // counts them: fit it to what is shown (no-op on the classic canvas) - measured ~200 px of dead space (L8.26).
    const hasAdvanced = Object.values(nodeData?.input?.optional || {}).concat(Object.values(nodeData?.input?.required || {}))
      .some((spec) => Array.isArray(spec) && spec[1] && spec[1].advanced === true);

    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onCreated?.apply(this, arguments);
      try {
        if (!this[ST]) {
          const ui = buildStrip(stage);
          const st = { ui, status: ui.status, t0: 0, fullError: "", node: null, height: 18 };
          ui.copy.addEventListener("click", (ev) => {
            ev.stopPropagation();
            copyText(st.fullError || st.status.textContent || "").then((ok) => {
              ui.copy.textContent = ok ? "copied" : "copy failed";
              setTimeout(() => { ui.copy.textContent = "copy"; }, 1200);
            });
          });
          this[ST] = st;
          // ComfyUI insets a DOM widget by `margin` (default 10) on every side:
          // a 15px slot gave the strip no room and its badge spilled past the
          // node's bottom edge. 2px margin in an 18px slot fits the 14px strip.
          const w = this.addDOMWidget("mmx_status", "div", ui.el, { serialize: false, margin: 2 });
          // The option alone did not keep it out of widgets_values (saved as a trailing ""); the widget's own flag
          // is what serialize() and configure() read. Which length a save ends up with also decides whether core's
          // legacy migration fires - see the configure() guard below (C2C L8.21).
          w.serialize = false;
          w.computeSize = (width) => [width, st.height || 18];
          st.node = this;
          chainOnRemoved(this, () => { st.node = null; delete this[ST]; });
          setStatus(st, "", "");
        }
        if (hasAdvanced) requestAnimationFrame(() => vueFitNodeHeight(this));
      } catch (e) { /* a kit failure must never take the node down */ }
      return r;
    };

    // C2C L8.21: frontend 1.53's node configure() runs a legacy migration (migrateWidgetsValues) that, when the saved
    // widgets_values has exactly as many entries as "widget inputs + forceInput inputs", drops the entries at every
    // forceInput position - meant for old saves that stored values for converted widgets. Our nodes are V3 and never
    // wrote such values, so on any node with a force_input socket (Subject Uncrop's bboxes, Detail Match, ...) a
    // modern save whose length happened to match lost its first values on load (feather 16 came back ""). One
    // placeholder at the end makes the lengths differ, so the migration leaves the values alone; configure ignores
    // the extra entry. Measured on all 108 nodes: docs/evidence/L8.21/mmx_roundtrip_*.json (C2C workspace).
    const configure = nodeType.prototype.configure;
    if (typeof configure === "function") {
      nodeType.prototype.configure = function (info, ...rest) {
        try {
          const vals = guardWidgetValues(this.constructor?.nodeData?.inputs,
                                         (this.widgets ?? []).map((w) => w.name), info?.widgets_values);
          if (vals !== info?.widgets_values) info = { ...info, widgets_values: vals };
        } catch (e) { /* never block a load */ }
        return configure.call(this, info, ...rest);
      };
    }

    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (output) {
      const r = onExecuted?.apply(this, arguments);
      const st = this[ST];
      if (st) {
        const ms = st.t0 ? Date.now() - st.t0 : 0;
        st.fullError = "";
        if (st.state === "cached") {
          // L9.290: core's end-of-run resend of a cached node's ui (has_intermediate_output) - it did not run
          st.state = "done";
          showCached(st, "shown");
        } else {
          st.state = "done";
          setStatus(st, ms ? `ran in ${(ms / 1000).toFixed(2)}s` : "ran", "ok");
        }
      }
      return r;
    };
    // L9.290: /object_info says which nodes core resends from cache; read once per type, kept on the prototype
    nodeType.prototype._mmxResendsUi = !!(nodeData?.has_intermediate_output || nodeData?.output_node);
  },

  async setup() {
    // L9.259: core sends "executed" only for nodes with UI output, so most nodes stayed at "running…". The node
    // that is running is tracked; the next "executing" (or the end of the run) means it finished.
    let running = null;
    const finish = () => {
      const st = running;
      running = null;
      if (st && st.t0 && st.state === "running") {
        setStatus(st, `ran in ${((Date.now() - st.t0) / 1000).toFixed(2)}s`, "ok");
      }
      if (st) st.t0 = 0;
    };
    api.addEventListener("executing", ({ detail }) => {
      const id = detail != null && typeof detail === "object" ? detail.node : detail;
      finish();
      if (id == null) return;                      // the run ended
      const n = findNodeByExecId(id);              // "12:5" inside a subgraph (L2.47)
      const st = n && n[ST];
      if (st) {
        st.t0 = Date.now(); st.fullError = ""; st.state = "running"; setStatus(st, "running…", "");
        running = st;
      }
    });
    api.addEventListener("execution_success", () => finish());

    // L9.290: core lists the nodes it serves from its cache when a run starts; they never get "executing". Nodes with
    // a panel get their last ui back at the end of a run that finishes (onExecuted above -> "cached · last result");
    // if the run stops first, the strip says why the panel did not refill.
    let cachedRun = new Set();
    api.addEventListener("execution_start", () => { cachedRun = new Set(); });
    api.addEventListener("execution_cached", ({ detail }) => {
      for (const id of detail?.nodes || []) {
        const n = findNodeByExecId(id);
        const st = n && n[ST];
        if (!st) continue;
        st.t0 = 0; st.fullError = ""; st.state = "cached";
        showCached(st, "start");
        cachedRun.add(st);
      }
    });
    const stopped = () => {
      for (const st of cachedRun) if (st.state === "cached" && st.node) showCached(st, "stopped");
      cachedRun = new Set();
    };
    api.addEventListener("execution_error", stopped);
    api.addEventListener("execution_interrupted", stopped);

    api.addEventListener("execution_error", ({ detail }) => {
      const n = findNodeByExecId(detail?.node_id);
      const st = n && n[ST];
      if (!st) return;
      const raw = [detail?.exception_message, ...(detail?.traceback || [])]
        .filter(Boolean).join("\n");
      st.fullError = raw;                    // full text on hover
      st.state = "error";
      setStatus(st, humaniseH3Error(raw), "error");
      n.setDirtyCanvas?.(true, true);
    });

    api.addEventListener("execution_interrupted", () => {
      // only the node that was running is cancelled; nodes that finished earlier keep their status (L9.259)
      if (running) { setStatus(running, "cancelled", ""); running.t0 = 0; running.state = ""; running = null; }
    });
  },
});
