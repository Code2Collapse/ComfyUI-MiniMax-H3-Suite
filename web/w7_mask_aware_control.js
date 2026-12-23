/**
 * W7 — H3 Mask-Aware ControlNet gate profile.
 *
 * WHY: this node's whole job is deciding how much control reaches a row, as a
 * function of how much that row is being generated. That is a CURVE, and the
 * two widgets that define it read as numbers with no shape:
 *
 *   preserved_strength   what a fully-preserved row still receives
 *   boundary_softness    how wide the ramp between the two states is
 *
 * "0.0 and 1.0" does not tell a compositor whether their inpaint boundary will
 * show a seam. So the curve is drawn, with the preserved end and the generated
 * end labelled, and the node says in words which of the three regimes it is in.
 *
 * The one that matters most is the failure state: preserved_strength = 1.0
 * silently restores ComfyUI's behaviour, which is the bug this node exists to
 * fix. Somebody who set it to 1.0 while experimenting needs to be told, not
 * left wondering why the fix stopped working. That case is drawn in red and
 * named.
 *
 * Runtime row counts are NOT shown here. They depend on the mask actually
 * sampled with, which happens long after this node returns, and a number that
 * confident would be a guess. They go to the log instead.
 *
 * Plain ES module, no Vue, chained onRemoved.
 */
import {
  app,
  api,
  chainOnRemoved,
  disposeState,
  findNodeByExecId,
  vueFitNodeHeight,
  vueNodesActive,
  widgetByName,
} from "./shared.js";
import {
  lineChart,
  mountPanel,
  statusLine,
  installZoomRepaint,
  measureRootContent,
} from "./c2c_ui/index.js";

const NODE_ID = "MiniMaxH3_MaskAwareControlNet";
const STATE = "_mmxMaskGate";
const PANEL_MIN = 310;
const PANEL_MARGIN = 6;
const NODE_MIN_W = 380;

/** The gate the node actually applies, for one row's mask value in 0..1. */
function gateAt(maskValue, preservedStrength, softness) {
  let m = maskValue;
  if (softness > 0) {
    const w = Math.min(0.9, softness / 8);
    const lo = 0.5 - w / 2;
    const t = Math.min(1, Math.max(0, (m - lo) / Math.max(w, 1e-6)));
    m = t * t * (3 - 2 * t);
  } else {
    m = m >= 0.5 ? 1 : 0;
  }
  return preservedStrength + (1 - preservedStrength) * m;
}

/** Which of the 49 control channels are carrying real data. */
function channels(node) {
  const w = (n) => node.widgets?.find((x) => x.name === n);
  const inpaint = !!w("inpaint")?.value;
  const hasControl = node.inputs?.some(
    (i) => i.name === "control_video" && i.link != null);
  const hasMask = node.inputs?.some((i) => i.name === "mask" && i.link != null);
  return { inpaint, hasControl, hasMask: inpaint && hasMask };
}

function regime(preserved, softness) {
  if (preserved >= 0.999) {
    return {
      tone: "error",
      title: "the fix is switched off",
      body:
        "preserved_strength is 1.0, so the mask is ignored and the control " +
        "pushes every row - including the ones the sampler is holding still. " +
        "That is ComfyUI's own behaviour, contradiction included. Lower it.",
    };
  }
  if (preserved <= 0.001) {
    return {
      tone: "ok",
      title: "control is kept out of preserved rows",
      body:
        softness > 0
          ? `Rows the mask preserves receive nothing; the ramp spans about ` +
            `${softness.toFixed(1)} latent patches so the edge does not show.`
          : "Rows the mask preserves receive nothing. The edge is hard - if a " +
            "seam shows where the control stops, raise boundary_softness.",
    };
  }
  return {
    tone: "warn",
    title: "partial hold",
    body:
      `Preserved rows keep ${Math.round(preserved * 100)}% of the control. ` +
      "The control still informs them, but no longer overrides the mask.",
  };
}

function read(node, name, fallback) {
  const w = widgetByName(node, name);
  return w ? Number(w.value) : fallback;
}

function buildChannelChips() {
  const row = document.createElement("div");
  row.className = "c2c-ui-chart__chips";
  row.style.flexWrap = "wrap";
  const specs = [
    { id: "control", label: "control (24)", colour: "#6fa8d1" },
    { id: "vis", label: "vis (1)", colour: "#6fb36f" },
    { id: "masked", label: "masked (24)", colour: "#c89a4a" },
  ];
  const chips = {};
  for (const s of specs) {
    const chip = document.createElement("span");
    chip.className = "c2c-ui-chart__chip";
    chip.style.cursor = "default";
    chip.style.pointerEvents = "none";
    const dot = document.createElement("span");
    dot.className = "c2c-ui-chart__chip-dot";
    dot.style.background = s.colour;
    chip.appendChild(dot);
    const lbl = document.createElement("span");
    lbl.textContent = s.label;
    chip.appendChild(lbl);
    row.appendChild(chip);
    chips[s.id] = chip;
  }
  return { row, chips };
}

function updateChannelChips(st, ch) {
  const on = { control: ch.hasControl, vis: true, masked: ch.hasMask };
  // L9.321 (matrix D12): an absent channel is dimmed, not hidden; 0.18 left its name at 1.5:1. 0.55 keeps it >= 3:1
  // and aria-disabled says it is inactive.
  for (const [id, chip] of Object.entries(st.channelChips)) {
    chip.style.opacity = on[id] ? "1" : "0.55";
    chip.setAttribute("aria-disabled", String(!on[id]));
  }
}

function rebuild(st, node) {
  const preserved = read(node, "preserved_strength", 0);
  const softness = read(node, "boundary_softness", 1);
  const strength = read(node, "strength", 1);
  const lipBoost = read(node, "lip_boost_strength", 1);
  const hasLipMask = node.inputs?.some((i) => i.name === "lip_boost_mask" && i.link != null);
  const N = 64;
  const xs = [];
  const gate = [];
  const lips = [];
  for (let i = 0; i < N; i++) {
    const m = i / (N - 1);
    xs.push(m);
    const baseVal = gateAt(m, preserved, softness) * strength;
    gate.push(baseVal);
    lips.push(baseVal * (hasLipMask ? lipBoost : 1));
  }
  st.chart.setData(xs, hasLipMask && Math.abs(lipBoost - 1) > 0.001 ? { gate, lips } : { gate });

  const thresholds = [
    { axis: "y", value: preserved * strength, label: `preserved ${(preserved * strength).toFixed(2)}` },
    { axis: "y", value: strength, label: `base ${strength.toFixed(2)}` },
  ];
  if (hasLipMask && Math.abs(lipBoost - 1) > 0.001) {
    thresholds.push({ axis: "y", value: strength * lipBoost, label: `lips ${(strength * lipBoost).toFixed(2)}` });
  }
  if (softness > 0) {
    const w = Math.min(0.9, softness / 8);
    thresholds.push(
      { axis: "x", value: 0.5 - w / 2, label: "ramp start" },
      { axis: "x", value: 0.5 + w / 2, label: "ramp end" },
    );
  }
  st.chart.setThresholds(thresholds);
  st.chart.setMarkers([]);

  const info = regime(preserved, softness);
  st.regimeLine.setText(`${info.title}. ${info.body}`, info.tone);

  const ch = channels(node);
  updateChannelChips(st, ch);
  let mode = ch.inpaint
    ? "inpaint — all 49 channels carry data"
    : "structural only — inpaint channels empty";
  if (hasLipMask && Math.abs(lipBoost - 1) > 0.001) {
    mode += ` · lip boost ×${lipBoost.toFixed(2)} (${(strength * lipBoost).toFixed(2)} on mouth vs ${strength.toFixed(2)} base)`;
  }
  st.modeLine.setText(mode, hasLipMask && Math.abs(lipBoost - 1) > 0.001 ? "ok" : "default");

  st.chart.setState("ready");
  st.fit?.();
}

function build(node) {
  const root = document.createElement("div");
  root.style.display = "flex";
  root.style.flexDirection = "column";
  root.style.gap = "4px";
  root.style.width = "100%";

  const chart = lineChart({
    minHeight: 150,
    xLabel: "mask fraction (preserved → generated)",
    yLabel: "control strength",
    xFormat: (v) => v.toFixed(2),
    yFormat: (v) => v.toFixed(2),
    series: [
      { id: "gate", label: "base gate", color: "--cu-series-1", axis: "y" },
      { id: "lips", label: "lip boost", color: "--cu-series-6", axis: "y" },
    ],
  });

  const { row: channelRow, chips: channelChips } = buildChannelChips();
  const regimeLine = statusLine();
  const modeLine = statusLine();
  // C2C L9.39: what the gate actually did in the last run (sent while sampling; it was computed, never shown)
  const measuredLine = statusLine();

  root.appendChild(chart.el);
  root.appendChild(channelRow);
  root.appendChild(regimeLine.el);
  root.appendChild(modeLine.el);
  root.appendChild(measuredLine.el);

  const st = {
    dead: false,
    root,
    chart,
    channelChips,
    regimeLine,
    modeLine,
    measuredLine,
    zoomOff: null,
    resizeObs: null,
    fit: null,
  };
  node[STATE] = st;

  st.zoomOff = installZoomRepaint(node, () => chart.redraw(), "_c2cW7Zoom");
  const panelWidget = mountPanel(node, "mmx_mask_gate", root, { minHeight: PANEL_MIN, margin: PANEL_MARGIN });
  chart.el.style.flex = "0 0 auto";
  chart.el.querySelector(".c2c-ui-chart__plot-wrap").style.minHeight = "150px";
  chart.el.querySelector(".c2c-ui-chart__plot-wrap").style.height = "150px";

  let need = PANEL_MIN;
  let lastFitW = 0;
  panelWidget.computeSize = (w) => [w, need + 2 * PANEL_MARGIN];
  if (panelWidget.options) panelWidget.options.getMinHeight = () => need + 2 * PANEL_MARGIN;
  st.fit = () => {
    if (st.dead || !root.isConnected || root.offsetParent === null) return;
    if (root.offsetWidth < Math.min(160, (node.size?.[0] || 380) / 2)) return;
    // Measure natural stacked height of fixed-height children (zero flex-grow feedback loop!)
    let sum = 0;
    let vis = 0;
    for (const ch of root.children) {
      if (ch.hidden || ch.offsetParent === null) continue;
      sum += ch.offsetHeight || 0;
      vis += 1;
    }
    const h = Math.min(480, Math.max(PANEL_MIN, Math.ceil(sum + Math.max(0, vis - 1) * 4 + 6)));
    if (Math.abs(h - need) < 2) return;
    need = h;
    if (vueNodesActive()) { vueFitNodeHeight(node); return; }
    const min = node.computeSize?.();
    if (min && node.size[1] < min[1]) node.setSize([node.size[0], min[1]]);
    node.setDirtyCanvas?.(true, true);
  };
  if (typeof ResizeObserver !== "undefined") {
    st.resizeObs = new ResizeObserver(() => {
      const rw = Math.round(root.offsetWidth || 0);
      if (rw >= 160 && Math.abs(rw - lastFitW) >= 4) {
        lastFitW = rw;
        st.fit();
      }
    });
    st.resizeObs.observe(root);
  }

  const repaint = () => {
    if (st.dead) return;
    rebuild(st, node);
  };

  for (const w of node.widgets || []) {
    const prev = w.callback;
    w.callback = function (...args) {
      const r = prev?.apply(this, args);
      repaint();
      return r;
    };
  }

  chainOnRemoved(node, () => {
    st.dead = true;
    try { st.zoomOff?.(); } catch (_e) { /* ignore */ }
    try { st.resizeObs?.disconnect(); } catch (_e) { /* ignore */ }
    try { chart.destroy(); } catch (_e) { /* ignore */ }
    disposeState(node, STATE);
  });

  rebuild(st, node);
  return st;
}

const GATE_EVENT = "minimax_h3_gate_report";

app.registerExtension({
  name: "MiniMaxSuite.MaskAwareControlGate",

  async setup() {
    api.addEventListener(GATE_EVENT, ({ detail }) => {
      const node = findNodeByExecId(detail?.node_id);        // "12:5" inside a subgraph
      const st = node?.[STATE];
      if (!st || st.dead || !detail?.report) return;
      try { st.measuredLine.setText(`Last run: ${detail.report}`, "ok"); st.fit?.(); } catch (_e) { /* ignore */ }
    });
  },

  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (String(nodeData?.name || "") !== NODE_ID) return;

    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onCreated?.apply(this, arguments);
      if (this.size[0] < NODE_MIN_W) this.size[0] = NODE_MIN_W;
      try {
        build(this);
      } catch (_e) {
        /* a broken plot must never take the node down */
      }
      return r;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function (...args) {
      const r = onConfigure?.apply(this, args);
      if (this[STATE] && !this[STATE].dead) rebuild(this[STATE], this);   // L9.259: build() may have failed
      return r;
    };
  },
});
