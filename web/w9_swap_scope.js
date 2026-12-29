/**
 * W9 — H3 Swap Control: what is driving, and what is deliberately not.
 *
 * WHY: which landmarks drive a swap is the node's whole behaviour, and in a
 * list of dropdowns it is invisible. So it is drawn: each driving group lights
 * in the same colour the renderer actually uses, and changing swap_scope or
 * drive_jaw relights it.
 *
 * The jaw is the group worth seeing. It carries head POSE and the CHIN DROP
 * that lets the mouth open, as well as the dupe's skull SHAPE - so it is
 * driven by default, and turning drive_jaw off greys it out with the cost
 * spelled out in the caption rather than left to be discovered in a render.
 *
 * The mouth is the other one. With a locked audio track, the audio can shape
 * the lips itself - but only if the control is not already drawing the dupe's
 * mouth over the top of it. drive_mouth off greys the lips and hands them to
 * the audio; that is the DUB setting, and with no audio locked it leaves the
 * lips with nothing driving them at all, which the caption says outright.
 *
 * The face here is a SCHEMATIC, not a mean face shape. Drawing a real 68-point
 * mean face would imply a precision this diagram does not have; the groups are
 * at anatomically sensible places and that is all it claims.
 *
 * Colours mirror GROUP_COLOUR in mmx_utils/swap_control.py and are pinned by
 * tests/test_js_python_parity.py.
 *
 * Plain ES module, no Vue, chained onRemoved.
 */
import {
  app,
  chainOnRemoved,
  disposeState,
  vueFitNodeHeight,
  vueNodesActive,
  widgetByName,
} from "./shared.js";
import {
  button,
  mountPanel,
  statusLine,
  installZoomRepaint,
  canvasBackingScale,
  measureRootContent,
} from "./c2c_ui/index.js";

const NODE_ID = "MiniMaxH3_SwapControl";
const STATE = "_mmxSwapScope";
const PANEL_MIN = 220;
const PANEL_MARGIN = 4;          // mountPanel's default margin
// L9.321 (matrix D12): a group the scope does not drive is dimmed, not hidden; 0.22 left its name at 1.6:1. 0.55 keeps
// it >= 3:1 (computed on the night body and on core's light palette) and aria-disabled says it is inactive.
const OFF_OPACITY = "0.55";
const NODE_MIN_W = 380;
const PANEL_H = 148;

/** Mirrors GROUP_COLOUR in mmx_utils/swap_control.py. */
const GROUP_COLOUR = {
  jaw: "#8cbfff",
  pupils: "#ffffff",
  body: "#0099ff",
  feet: "#00d9bf",
  left_hand: "#ffb31a",
  right_hand: "#f2731a",
  brows: "#b373ff",
  nose: "#4de673",
  eyes: "#fff259",
  mouth: "#ff4d73",
};

/** Mirrors SWAP_SCOPES[*]["groups"] in mmx_utils/swap_regions.py. */
const SCOPE_GROUPS = {
  lips: ["mouth", "jaw"],
  face: ["jaw", "brows", "nose", "eyes", "pupils", "mouth"],
  head: ["jaw", "brows", "nose", "eyes", "pupils", "mouth"],
  body: ["body", "feet", "left_hand", "right_hand"],
  person: ["body", "feet", "left_hand", "right_hand",
           "jaw", "brows", "nose", "eyes", "pupils", "mouth"],
  lower_face: ["mouth", "jaw"],
};

const SCOPE_NOTE = {
  lips: "Only the mouth may change. The chin is locked, so the jaw cannot drop — choose lower_face when the chin must move.",
  lower_face: "Mouth, chin, jaw and lower cheeks may change (tinted), with room below the chin for the jaw to drop. Eyes and brows stay as filmed.",
  face: "The whole face drives it: jaw for head pose, pupils for gaze, mouth for lip movement. The region is masked too, so the skull can still move toward your reference.",
  head: "As face, with hair and skull inside the mask as well.",
  body: "Body, feet and hands. The face is left to the plate.",
  person: "Everything the dupe does — body, hands, face, gaze.",
};

const LEGEND_GROUPS = [
  "jaw", "brows", "nose", "eyes", "pupils", "mouth",
  "body", "feet", "left_hand", "right_hand",
];

function resolveCu(root, token, fallback) {
  try {
    const prop = token.startsWith("--") ? token : `--${token}`;
    const v = getComputedStyle(root).getPropertyValue(prop).trim();
    return v || fallback;
  } catch {
    return fallback;
  }
}

/** Schematic face in 0..1 box coordinates. Not a mean face — see the header. */
function facePaths() {
  return {
    jaw: [[0.16, 0.34], [0.17, 0.56], [0.26, 0.76], [0.42, 0.88],
          [0.58, 0.88], [0.74, 0.76], [0.83, 0.56], [0.84, 0.34]],
    brows: [[[0.24, 0.30], [0.32, 0.25], [0.42, 0.27]],
            [[0.58, 0.27], [0.68, 0.25], [0.76, 0.30]]],
    nose: [[0.50, 0.36], [0.50, 0.55], [0.43, 0.60], [0.50, 0.62], [0.57, 0.60]],
    eyes: [[0.26, 0.40], [0.44, 0.40]],
    mouth: [0.50, 0.73],
  };
}

/** The part of the schematic the mask lets change, for the two mouth scopes (the others are told in words). */
function maskOutline(scope, room) {
  if (scope === "lips") return [[0.34, 0.65], [0.66, 0.65], [0.68, 0.73], [0.66, 0.81], [0.34, 0.81], [0.32, 0.73]];
  if (scope !== "lower_face") return null;
  const drop = Math.min(0.14, 0.48 * room);      // eye line to chin is 0.48 of the drawing; more would leave the box
  return [[0.43, 0.56], [0.57, 0.56], [0.86, 0.50], [0.85, 0.60], [0.76, 0.78 + drop], [0.59, 0.90 + drop],
          [0.41, 0.90 + drop], [0.24, 0.78 + drop], [0.15, 0.60], [0.14, 0.50]];
}

// The last run's result per node id, for the node Convert to Subgraph or a workflow tab switch builds anew: ComfyUI sends
// nothing for a node it reuses from its cache.
const LAST = new Map();
const lastKey = (node) => `${(app.rootGraph ?? app.graph)?.id ?? ""}/${node.id}`;

/** What the last run really drew, from the node itself; with a one-click fix when the gate hid frames. */
function showResult(st, node, s) {
  if (!s || s.scope === "body") { st.result.style.display = "none"; return; }
  const of = `${s.frames} frame${s.frames === 1 ? "" : "s"}`;
  let text;
  let kind = "ok";
  if (!s.found) {
    text = "No face in the pose input, so no face lines were drawn. Check the face finder before this node.";
    kind = "danger";
  } else if (s.missed) {
    text = `Face found in ${s.found} of ${of}, but ${s.missed} have no lines: their points are below the gate (${s.gate.toFixed(2)}).`;
    kind = s.drawn ? "warn" : "danger";
    if (!s.drawn) text = `Nothing for H3 to follow. A face was found in ${s.found} of ${of}, but all its points are below the gate (${s.gate.toFixed(2)}).`;
  } else {
    text = `Face drawn in ${s.drawn} of ${of}.`;
    if (!s.drawn) { text = `Face found in ${s.found} of ${of}, but drive_jaw and drive_mouth are off, so nothing is drawn.`; kind = "warn"; }
    else if (s.drawn < s.frames) kind = "warn";
    else if (s.scope === "lips" && s.outside >= 0.2) {
      text += " The jaw line is outside the mask, so the chin stays as filmed. Choose lower_face to let it move.";
      kind = "warn";
    }
  }
  st.resultText.setText(text, kind);
  st.fixBtn.style.display = s.found && s.missed ? "" : "none";
  st.fixGate = s.fix_gate;
  st.result.style.display = "flex";
  if (st.lipWrap && Array.isArray(s.lip_aperture) && s.lip_aperture.length) {
    st.lipData = { aperture: s.lip_aperture, closed: s.lip_closed || [], closedN: s.closed_frames || 0, peak: s.peak_aperture || 0, frames: s.frames || s.lip_aperture.length };
    st.lipWrap.style.display = "flex";
    drawLipStrip(st);
  }
  st.fit?.();
}

function drawLipStrip(st) {
  const d = st.lipData;
  if (!d || !st.lipCanvas) return;
  const cssW = Math.max(160, st.lipCanvas.clientWidth || st.canvasWrap.clientWidth || 340);
  const cssH = 38;
  const sc = canvasBackingScale(cssW, cssH);
  if (st.lipCanvas.width !== Math.round(cssW * sc) || st.lipCanvas.height !== Math.round(cssH * sc)) {
    st.lipCanvas.width = Math.round(cssW * sc);
    st.lipCanvas.height = Math.round(cssH * sc);
  }
  const ctx = st.lipCanvas.getContext("2d");
  ctx.setTransform(sc, 0, 0, sc, 0, 0);
  ctx.fillStyle = "rgb(9, 7, 11)";
  ctx.fillRect(0, 0, cssW, cssH);

  const ap = d.aperture;
  const cl = d.closed;
  const n = ap.length;
  // Subtle closed-lip bands at bottom
  for (let i = 0; i < n; i++) {
    if (cl[i]) {
      const x0 = (i / Math.max(1, n)) * cssW;
      const bw = Math.max(1.5, cssW / Math.max(1, n));
      ctx.fillStyle = "rgba(110,201,155,0.22)";
      ctx.fillRect(x0, cssH - 6, bw, 6);
    }
  }
  // Crimson lip-aperture waveform
  ctx.beginPath();
  for (let i = 0; i < n; i++) {
    const x = n === 1 ? cssW * 0.5 : (i / (n - 1)) * cssW;
    const y = cssH - 7 - Math.max(0, Math.min(1, Number(ap[i]) || 0)) * (cssH - 12);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = "rgb(225, 29, 72)";
  ctx.lineWidth = 1.6;
  ctx.stroke();
  ctx.lineTo(cssW, cssH - 7);
  ctx.lineTo(0, cssH - 7);
  ctx.closePath();
  ctx.fillStyle = "rgba(225,29,72,0.18)";
  ctx.fill();

  if (st.lipLbl) {
    st.lipLbl.textContent = `VIDEO LIP APERTURE · peak ${(d.peak * 100).toFixed(0)}% · ${d.closedN}/${d.frames} closed (green)`;
  }
}

function syncLegend(st, active) {
  for (const g of LEGEND_GROUPS) {
    const chip = st.legendChips[g];
    if (!chip) continue;
    const on = active.has(g);
    chip.style.opacity = on ? "1" : OFF_OPACITY;
    chip.setAttribute("aria-disabled", String(!on));
    chip.querySelector(".c2c-ui-chart__chip-dot").style.opacity = on ? "1" : "0.4";
  }
}

function paint(st, node, allowFit = false) {
  const scope = String(widgetByName(node, "swap_scope")?.value ?? "face");
  const driveJaw = widgetByName(node, "drive_jaw")?.value !== false;
  const driveMouth = widgetByName(node, "drive_mouth")?.value !== false;
  const active = new Set(SCOPE_GROUPS[scope] || SCOPE_GROUPS.face);
  if (!driveJaw) active.delete("jaw");
  if (!driveMouth) active.delete("mouth");
  const facey = ["brows", "nose", "eyes", "mouth"].some((g) => active.has(g));
  const jawOn2 = active.has("jaw");

  st.pill.textContent = scope;
  syncLegend(st, active);

  const cssW = Math.max(160, st.canvasWrap.clientWidth || 360);
  const cssH = PANEL_H;
  const scale = canvasBackingScale(cssW, cssH);
  const bw = Math.max(1, Math.round(cssW * scale));
  const bh = Math.max(1, Math.round(cssH * scale));
  const canvas = st.canvas;
  if (canvas.width !== bw || canvas.height !== bh) {
    canvas.width = bw;
    canvas.height = bh;
  }
  canvas.style.width = `${cssW}px`;
  canvas.style.height = `${cssH}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(scale, 0, 0, scale, 0, 0);

  const ink = resolveCu(st.root, "--cu-ink", "rgb(232, 230, 247)");
  const dim = resolveCu(st.root, "--cu-ink-dim", "rgb(149, 147, 196)");
  const w = cssW;
  const h = cssH;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "rgba(255,255,255,0.04)";
  ctx.fillRect(0, 0, w, h);

  const size = scope === "lower_face" ? Math.min((h - 8) / 1.05, w * 0.55) : Math.min(h - 8, w * 0.55);
  const bx = 12;
  const by = scope === "lower_face" ? 2 : (h - size) / 2;
  const P = (p) => [bx + p[0] * size, by + p[1] * size];
  const F = facePaths();

  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  const region = maskOutline(scope, Number(widgetByName(node, "jaw_drop_margin")?.value ?? 0.25));
  if (region) {
    ctx.beginPath();
    region.forEach((p, i) => { const [x, y] = P(p); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    ctx.closePath();
    ctx.globalAlpha = 0.22;
    ctx.fillStyle = resolveCu(st.root, "--cu-ok", "rgb(127, 224, 171)");
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.fillStyle = dim;
    ctx.font = "11px 'Segoe UI', system-ui, sans-serif";
    ctx.textBaseline = "middle";
    ctx.fillText("Tinted: may change", bx + size * 0.98, by + size * 0.62);
    ctx.fillText("Lines: sent to H3", bx + size * 0.98, by + size * 0.62 + 16);
  }

  const jawOn = active.has("jaw");
  ctx.save();
  if (!jawOn) ctx.setLineDash([3, 3]);
  ctx.strokeStyle = jawOn ? GROUP_COLOUR.jaw : dim;
  if (!jawOn) ctx.globalAlpha = 0.42;
  ctx.lineWidth = jawOn ? 2.2 : 1.5;
  ctx.beginPath();
  F.jaw.forEach((p, i) => { const [x, y] = P(p); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
  ctx.stroke();
  ctx.globalAlpha = 1;
  ctx.restore();

  const stroke = (g, wdt = 2.2) => {
    const on = active.has(g);
    ctx.globalAlpha = on ? 1 : 0.20;
    ctx.strokeStyle = on ? GROUP_COLOUR[g] : dim;
    ctx.lineWidth = on ? wdt : 1.2;
  };

  stroke("brows");
  for (const arc of F.brows) {
    ctx.beginPath();
    arc.forEach((p, i) => { const [x, y] = P(p); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    ctx.stroke();
  }

  stroke("nose");
  ctx.beginPath();
  F.nose.forEach((p, i) => { const [x, y] = P(p); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
  ctx.stroke();

  stroke("eyes");
  for (const e of F.eyes) {
    const [x, y] = P(e);
    ctx.beginPath();
    ctx.ellipse(x + size * 0.04, y, size * 0.075, size * 0.036, 0, 0, Math.PI * 2);
    ctx.stroke();
  }

  for (const e of F.eyes) {
    const [x, y] = P(e);
    ctx.globalAlpha = active.has("pupils") ? 1 : 0.22;
    ctx.fillStyle = active.has("pupils") ? GROUP_COLOUR.pupils : dim;
    ctx.beginPath();
    ctx.arc(x + size * 0.04, y, Math.max(1.5, size * 0.014), 0, Math.PI * 2);
    ctx.fill();
  }

  const mouthInScope = (SCOPE_GROUPS[scope] || []).includes("mouth");
  const mouthToAudio = mouthInScope && !driveMouth;
  ctx.save();
  if (mouthToAudio) ctx.setLineDash([3, 3]);
  stroke("mouth", 2.6);
  if (mouthToAudio) {
    ctx.strokeStyle = "rgba(255,77,115,0.45)";
    ctx.lineWidth = 1.6;
  }
  const [mx, my] = P(F.mouth);
  ctx.beginPath();
  ctx.ellipse(mx, my, size * 0.135, size * 0.055, 0, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(mx - size * 0.135, my);
  ctx.lineTo(mx + size * 0.135, my);
  ctx.stroke();
  ctx.restore();

  const jl = jawOn ? "jaw — head pose + chin drop" : "jaw — not driven";
  const jawNote = !facey
    ? " No face group is driven in this scope."
    : jawOn2
      ? " Lines give H3 shape only, never skin folds. If the head takes the dupe's shape, lower the ControlNet strength."
      : " drive_jaw is off: the reference actor's skull is unopposed, but a profile will read as a front-on face and the mouth cannot open as far.";
  const mouthNote = mouthToAudio
    ? " drive_mouth is off: the lips are still masked, so they can change, but nothing is drawing them — lock an audio track or they have nothing to follow."
    : "";
  st.caption.setText(`${jl}. ${SCOPE_NOTE[scope] || ""}${jawNote}${mouthNote}`, "default");
  if (allowFit) st.fit?.();
}

function build(node) {
  disposeState(node, STATE);

  const root = document.createElement("div");
  root.style.display = "flex";
  root.style.flexDirection = "column";
  root.style.gap = "4px";
  root.style.width = "100%";

  const header = document.createElement("div");
  header.className = "c2c-ui-chart__header";
  const pill = document.createElement("span");
  pill.className = "c2c-ui-chart__pill";
  pill.textContent = "face";
  const summary = document.createElement("span");
  summary.className = "c2c-ui-chart__header-text";
  summary.textContent = "Groups lit in the colour the renderer uses";
  header.appendChild(pill);
  header.appendChild(summary);

  const legend = document.createElement("div");
  legend.className = "c2c-ui-chart__chips";
  legend.style.flexWrap = "wrap";
  const legendChips = {};
  for (const g of LEGEND_GROUPS) {
    const chip = document.createElement("span");
    chip.className = "c2c-ui-chart__chip";
    chip.style.pointerEvents = "none";
    const dot = document.createElement("span");
    dot.className = "c2c-ui-chart__chip-dot";
    dot.style.background = GROUP_COLOUR[g];
    chip.appendChild(dot);
    const lbl = document.createElement("span");
    lbl.textContent = g.replace("_", " ");
    chip.appendChild(lbl);
    legend.appendChild(chip);
    legendChips[g] = chip;
  }

  const canvasWrap = document.createElement("div");
  canvasWrap.style.cssText = `position:relative;min-height:${PANEL_H}px;`;
  const canvas = document.createElement("canvas");
  canvas.style.cssText = `display:block;width:100%;height:${PANEL_H}px;border-radius:4px;`;
  canvasWrap.appendChild(canvas);

  const caption = statusLine();
  const result = document.createElement("div");
  result.style.cssText = "display:none;align-items:center;gap:8px;";
  result.setAttribute("role", "status");
  const resultText = statusLine();
  resultText.el.style.flex = "1";
  const fixBtn = button("Use gate 0.05", { onClick: () => {
    const w = widgetByName(node, "confidence_gate");
    if (!w) return;
    w.value = st.fixGate ?? 0.05;
    w.callback?.(w.value);
    resultText.setText(`confidence_gate set to ${Number(w.value).toFixed(2)}. Run again.`, "ok");
    fixBtn.style.display = "none";
    node.setDirtyCanvas?.(true, true);
  } });
  fixBtn.style.flex = "0 0 auto";
  result.append(resultText.el, fixBtn);
  const lipWrap = document.createElement("div");
  lipWrap.style.cssText = "display:none;flex-direction:column;gap:3px;padding:4px 6px;border-radius:6px;background:var(--cu-panel);border:1px solid rgba(225,29,72,.26);";
  const lipLbl = document.createElement("div");
  lipLbl.style.cssText = "font:600 11px/1 var(--cu-font-mono,monospace);color:var(--cu-series-4);letter-spacing:.04em;";
  lipLbl.textContent = "VIDEO LIP APERTURE (AUDIO-FREE)";
  const lipCanvas = document.createElement("canvas");
  lipCanvas.style.cssText = "display:block;width:100%;height:38px;border-radius:4px;";
  lipWrap.append(lipLbl, lipCanvas);

  root.append(result, header, legend, canvasWrap, lipWrap, caption.el);

  const st = {
    root, canvasWrap, canvas, pill, caption, legendChips, result, resultText, fixBtn, fixGate: 0.05,
    lipWrap, lipLbl, lipCanvas, lipData: null,
    zoomOff: null, resizeObs: null,
  };
  node[STATE] = st;

  st.drawOnly = () => { paint(st, node, false); if (st.lipData) drawLipStrip(st); };
  st.paint = () => { paint(st, node, true); if (st.lipData) drawLipStrip(st); };

  const panelWidget = mountPanel(node, "mmx_swap_scope", root, { minHeight: PANEL_MIN, margin: PANEL_MARGIN });
  let need = PANEL_MIN;
  panelWidget.computeSize = (w) => [Number.isFinite(w) ? w : (node.size?.[0] || 380), need + 2 * PANEL_MARGIN];
  panelWidget.options.getMinHeight = () => need + 2 * PANEL_MARGIN;
  st.fit = () => {
    if (app?.configuringGraph || (app?.canvas?.ds?.scale ?? 1) < 0.5) return;
    if (!root.isConnected || root.offsetParent === null) return;      // hidden, collapsed or below the LOD zoom
    if (root.offsetWidth < Math.min(160, node.size[0] / 2)) return;
    const h = Math.max(PANEL_MIN, Math.ceil(measureRootContent(root)));
    if (Math.abs(h - need) < 4) return;
    need = h;
    if (vueNodesActive()) { vueFitNodeHeight(node); return; }
    const min = node.computeSize?.();
    if (min && node.size[1] < min[1]) node.setSize([node.size[0], min[1]]);   // grow only: a taller user size stays
    node.setDirtyCanvas?.(true, true);
  };
  // Pan/zoom & ResizeObserver ONLY redraw canvas backing pixels — NEVER call st.fit() / setSize()!
  panelWidget.onPanelResize = () => st.drawOnly();
  st.zoomOff = installZoomRepaint(node, () => st.drawOnly(), "_c2cW9Zoom");

  if (typeof ResizeObserver !== "undefined") {
    st.resizeObs = new ResizeObserver(() => st.drawOnly());
    st.resizeObs.observe(canvasWrap);
  }

  for (const name of ["swap_scope", "drive_jaw", "drive_mouth", "jaw_drop_margin"]) {
    const wdg = widgetByName(node, name);
    if (!wdg) continue;
    const prev = wdg.callback;
    wdg.callback = function (...a) {
      const r = prev?.apply(this, a);
      st.paint();
      return r;
    };
  }

  chainOnRemoved(node, () => {
    try { st.zoomOff?.(); } catch (_e) { /* ignore */ }
    try { st.resizeObs?.disconnect(); } catch (_e) { /* ignore */ }
    disposeState(node, STATE);
  });
  st.paint();
}

app.registerExtension({
  name: "MiniMaxSuite.SwapScope",

  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (String(nodeData?.name || "") !== NODE_ID) return;

    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onCreated?.apply(this, arguments);
      if (this.size[0] < NODE_MIN_W) this.size[0] = NODE_MIN_W;
      // L9.601: brand-new nodes from menu/search default to openpose_dots while restored/saved
      // workflows (which call onConfigure right after onNodeCreated) keep their saved swap_lines.
      queueMicrotask(() => {
        if (this.__c2cRestored) return;
        const w = widgetByName(this, "render_style");
        if (w && w.value === "swap_lines") {
          w.value = "openpose_dots";
          try { w.callback?.(w.value, app.canvas, this); } catch (_e) { /* ignore */ }
          this.setDirtyCanvas?.(true, true);
        }
      });
      try { build(this); } catch (_e) { /* a broken diagram must not kill the node */ }
      return r;
    };

    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (output) {
      const r = onExecuted?.apply(this, arguments);
      try {
        const s = output?.c2c_swap_status?.[0];
        if (s && this[STATE]) { LAST.set(lastKey(this), s); showResult(this[STATE], this, s); }
      } catch (_e) { /* display only */ }
      return r;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function (...a) {
      this.__c2cRestored = true;
      const r = onConfigure?.apply(this, a);
      this[STATE]?.paint?.();
      try { if (this[STATE] && LAST.has(lastKey(this))) showResult(this[STATE], this, LAST.get(lastKey(this))); } catch (_e) { /* display only */ }
      return r;
    };

    const onRemoved = nodeType.prototype.onRemoved;
    nodeType.prototype.onRemoved = function () {
      try { LAST.delete(lastKey(this)); } catch (_e) { /* ignore */ }
      return onRemoved?.apply(this, arguments);
    };
  },
});
