/**
 * L9.413 item 2 — H3 Color QC Metric Panel with Pin A / Diff B.
 *
 * Mounts an Obsidian/Nightcall metric HUD on:
 *   - MiniMaxH3_ColorQC         (KPI grid, per-frame sparkline, Pin A / Diff B, Copy MD)
 *   - MiniMaxH3_ColorRoundTripQC (PASS/FAIL pill, max_error vs tolerance, Pin A / Diff B)
 *   - MiniMaxH3_QualityAB        (structured A/B diff table & richer/pass verdict)
 *
 * Pin A persists in node.properties._mmxQcPinA so it survives workflow save/load & subgraphs.
 * Reads structured UI payloads when emitted (mmx_color_qc / metrics_json / verdict_json / text)
 * and also allows pasting metrics_json manually for immediate A/B inspection.
 *
 * License: Apache-2.0
 */
import {
  app,
  bindExecutionLifecycle,
  chainOnRemoved,
  disposeState,
  firstUiString,
  parseJsonSafe,
  widgetByName,
} from "./shared.js";
import { mountPanel } from "./c2c_ui/index.js";
import { parseRoundtripReport } from "./mmx_h3_qc_core.js";

export { parseRoundtripReport };

const TARGET_NODES = new Set([
  "MiniMaxH3_ColorQC",
  "MiniMaxH3_ColorRoundTripQC",
  "MiniMaxH3_QualityAB",
]);
const ST_KEY = "_mmxColorQcUi";
const STYLE_ID = "mmx-color-qc-panel-v1";
const PIN_PROP = "_mmxQcPinA";

// Metric display spec: dir = "up" (higher is better), "down" (lower is better), "neutral"
const COLOR_METRICS = [
  { key: "colourfulness", label: "Colourfulness", fmt: (v) => v.toFixed(1), dir: "up" },
  { key: "dynamic_range_stops", label: "Luma DR (stops)", fmt: (v) => v.toFixed(2), dir: "up" },
  { key: "clipped_fraction", label: "Clipped %", fmt: (v) => (v * 100).toFixed(2) + "%", dir: "down" },
  { key: "headroom", label: "Headroom", fmt: (v) => v.toFixed(3), dir: "up" },
  { key: "texture_energy", label: "Texture Energy", fmt: (v) => v.toFixed(3), dir: "up" },
  { key: "temporal_flicker", label: "Flicker", fmt: (v) => v.toFixed(4), dir: "down" },
  { key: "oklab_mean_dist", label: "Oklab ΔE", fmt: (v) => v.toFixed(4), dir: "down" },
  { key: "luma_p50", label: "Luma p50", fmt: (v) => v.toFixed(3), dir: "neutral" },
];

function ensureStyles() {
  if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
  const s = document.createElement("style");
  s.id = STYLE_ID;
  s.textContent = `
.mmx-qc{display:flex;flex-direction:column;gap:6px;width:100%;height:100%;padding:6px 8px;box-sizing:border-box;
  border-radius:7px;background:color-mix(in srgb,var(--cu-sunken) 94%,var(--cu-ground));
  border:1px solid color-mix(in srgb,var(--cu-edge) 80%,transparent);
  font:500 11px/1.3 var(--cu-font-ui,system-ui,sans-serif);color:var(--cu-ink);overflow:auto}
.mmx-qc__bar{display:flex;align-items:center;gap:5px;flex-wrap:wrap}
.mmx-qc__pill{padding:2px 7px;border-radius:4px;font:700 11px/1.2 var(--cu-font-mono,monospace);
  letter-spacing:.04em;text-transform:uppercase;border:1px solid rgba(251, 113, 133,.45);
  background:rgba(251, 113, 133,.14);color:var(--cu-series-4)}
.mmx-qc__pill--ok{border-color:rgba(61,214,140,.55);background:rgba(61,214,140,.14);color:var(--cu-ok)}
.mmx-qc__pill--fail{border-color:rgba(255,42,85,.65);background:rgba(255,42,85,.16);color:var(--cu-series-4)}
.mmx-qc__pill--pin{border-color:rgba(225, 29, 72,.7);background:rgba(225, 29, 72,.22);color:var(--cu-ink)}
.mmx-qc__spacer{flex:1}
.mmx-qc__btn{padding:2px 7px;border-radius:4px;cursor:pointer;font:600 11px/1.3 var(--cu-font-ui,sans-serif);
  border:1px solid color-mix(in srgb,var(--cu-edge) 90%,transparent);
  background:color-mix(in srgb,var(--cu-raised) 90%,transparent);color:var(--cu-ink)}
.mmx-qc__btn:hover{border-color:var(--cu-accent);background:rgba(225, 29, 72,.2)}
.mmx-qc__btn--active{border-color:var(--cu-danger);background:rgba(255,42,85,.22);color:var(--cu-on-accent)}
.mmx-qc__grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(108px,1fr));gap:5px}
.mmx-qc__card{display:flex;flex-direction:column;gap:2px;padding:5px 7px;border-radius:5px;
  background:color-mix(in srgb,var(--cu-ground) 88%,transparent);
  border:1px solid color-mix(in srgb,var(--cu-edge) 75%,transparent)}
.mmx-qc__lbl{font-size:11px;color:var(--cu-ink-dim);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.mmx-qc__val{font:700 12.5px/1.15 var(--cu-font-mono,monospace);color:var(--cu-ink)}
.mmx-qc__delta{font:600 11px/1.15 var(--cu-font-mono,monospace);color:var(--cu-ink-dim)}
.mmx-qc__delta--good{color:var(--cu-ok)}
.mmx-qc__delta--bad{color:var(--cu-danger)}
.mmx-qc__spark{width:100%;height:36px;display:block;border-radius:4px;
  background:color-mix(in srgb,var(--cu-ground) 90%,transparent);
  border:1px solid color-mix(in srgb,var(--cu-edge) 65%,transparent)}
.mmx-qc__paste{display:flex;flex-direction:column;gap:4px}
.mmx-qc__paste[hidden]{display:none}
.mmx-qc__ta{width:100%;min-height:52px;resize:vertical;box-sizing:border-box;padding:5px;border-radius:5px;
  background:var(--cu-ground);border:1px solid var(--cu-edge-strong);color:var(--cu-ink);font:11px/1.3 var(--cu-font-mono,monospace)}
.mmx-qc__note{font-size:11px;color:var(--cu-ink-dim);line-height:1.35;white-space:pre-wrap;word-break:break-word}
.mmx-qc__golden{display:flex;flex-direction:column;gap:4px;padding:5px 7px;border-radius:6px;
  background:rgba(225, 29, 72,.07);border:1px solid rgba(225, 29, 72,.26)}
.mmx-qc__golden[hidden]{display:none}
.mmx-qc__reg{display:flex;align-items:center;justify-content:space-between;gap:6px;padding:3px 5px;border-radius:4px;
  background:rgba(255,42,85,.12);border:1px solid rgba(255,42,85,.35);font:500 11px/1.3 var(--cu-font-mono,monospace);color:var(--cu-ink)}
`;
  document.head.appendChild(s);
}

function deltaCall(dir, delta) {
  if (!Number.isFinite(delta) || Math.abs(delta) < 1e-9 || dir === "neutral") return "neutral";
  if (dir === "up") return delta > 0 ? "good" : "bad";
  return delta < 0 ? "good" : "bad";
}

function formatDelta(spec, a, b) {
  const d = b - a;
  const sign = d > 0 ? "+" : "";
  if (spec.key === "clipped_fraction") return `${sign}${(d * 100).toFixed(2)}%`;
  const prec = Math.abs(d) < 0.01 ? 4 : Math.abs(d) < 1 ? 3 : 2;
  return `${sign}${d.toFixed(prec)}`;
}

function buildSparklineSvg(values, stroke = "rgb(155, 92, 255)") {
  if (!Array.isArray(values) || values.length < 2) return "";
  const nums = values.map(Number).filter(Number.isFinite);
  if (nums.length < 2) return "";
  const min = Math.min(...nums);
  const max = Math.max(...nums);
  const span = max - min || 1;
  const W = 240, H = 34, pad = 3;
  const pts = nums.map((v, i) => {
    const x = pad + (i / (nums.length - 1)) * (W - pad * 2);
    const y = H - pad - ((v - min) / span) * (H - pad * 2);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  return `<svg class="mmx-qc__spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
    <polyline fill="none" stroke="${stroke}" stroke-width="1.6" points="${pts}" />
  </svg>`;
}

function parseColorReportText(text) {
  if (!text) return null;
  const s = String(text);
  const grab = (re) => {
    const m = s.match(re);
    return m ? Number(m[1]) : null;
  };
  const out = {
    colourfulness: grab(/colourfulness[^0-9-]*([0-9.]+)/i),
    dynamic_range_stops: grab(/(?:luma\s*dr|dynamic[_ ]range)[^0-9-]*([0-9.]+)/i),
    clipped_fraction: grab(/clipped[^0-9-]*([0-9.]+)/i),
    headroom: grab(/headroom[^0-9-]*([0-9.]+)/i),
    texture_energy: grab(/texture[^0-9-]*([0-9.]+)/i),
    temporal_flicker: grab(/flicker[^0-9-]*([0-9.]+)/i),
    oklab_mean_dist: grab(/oklab[^0-9-]*([0-9.]+)/i),
  };
  return Object.values(out).some((v) => v != null && Number.isFinite(v)) ? out : null;
}

function toMarkdown(pinA, curB) {
  const rows = ["| Metric | Pin A | Current B | Delta (B-A) |", "|---|---:|---:|---:|"];
  for (const spec of COLOR_METRICS) {
    const a = pinA?.[spec.key];
    const b = curB?.[spec.key];
    if (a == null && b == null) continue;
    const sa = Number.isFinite(Number(a)) ? spec.fmt(Number(a)) : "—";
    const sb = Number.isFinite(Number(b)) ? spec.fmt(Number(b)) : "—";
    const sd = (Number.isFinite(Number(a)) && Number.isFinite(Number(b)))
      ? formatDelta(spec, Number(a), Number(b)) : "—";
    rows.push(`| ${spec.label} | ${sa} | ${sb} | ${sd} |`);
  }
  return rows.join("\n");
}

function makeCard(lblText, valText, deltaText = "", deltaCls = "") {
  const card = document.createElement("div");
  card.className = "mmx-qc__card";
  const lbl = document.createElement("span");
  lbl.className = "mmx-qc__lbl";
  lbl.textContent = lblText;
  const val = document.createElement("span");
  val.className = "mmx-qc__val";
  val.textContent = valText;
  card.append(lbl, val);
  if (deltaText) {
    const delta = document.createElement("span");
    delta.className = "mmx-qc__delta" + (deltaCls ? ` mmx-qc__delta--${deltaCls}` : "");
    delta.textContent = deltaText;
    card.appendChild(delta);
  }
  return card;
}

/**
 * Create a reusable Color QC / Quality A/B / Round-Trip view without attaching a DOM widget.
 * Used both by the legacy standalone nodes and by `MiniMaxH3_QC` (`web/mmx_h3_qc_panel.js`).
 */
export function createColorQcView(node, opts = {}) {
  ensureStyles();

  const nodeType = opts.nodeType || node.comfyClass || node.type || "";
  const kind = opts.kind || (
    nodeType === "MiniMaxH3_ColorRoundTripQC" ? "roundtrip"
      : nodeType === "MiniMaxH3_QualityAB" ? "quality_ab"
        : "color_qc"
  );
  const widgetPrefix = opts.widgetPrefix || "";
  const pinProp = opts.pinProp || PIN_PROP;
  const findWidget = (name) => widgetByName(node, widgetPrefix + name) || (widgetPrefix ? widgetByName(node, name) : null);

  const root = document.createElement("div");
  root.className = "mmx-qc";

  const bar = document.createElement("div");
  bar.className = "mmx-qc__bar";

  const statusPill = document.createElement("span");
  statusPill.className = "mmx-qc__pill";
  statusPill.textContent = "QC READY";

  const pinPill = document.createElement("span");
  pinPill.className = "mmx-qc__pill mmx-qc__pill--pin";
  pinPill.hidden = true;
  pinPill.textContent = "PIN A SET";

  const spacer = document.createElement("span");
  spacer.className = "mmx-qc__spacer";

  const btnPin = document.createElement("button");
  btnPin.type = "button";
  btnPin.className = "mmx-qc__btn";
  btnPin.textContent = "Pin A";
  btnPin.title = "Pin the current measurement as Baseline A to diff subsequent B runs";

  const btnClearPin = document.createElement("button");
  btnClearPin.type = "button";
  btnClearPin.className = "mmx-qc__btn";
  btnClearPin.textContent = "Clear A";
  btnClearPin.hidden = true;

  const btnPaste = document.createElement("button");
  btnPaste.type = "button";
  btnPaste.className = "mmx-qc__btn";
  btnPaste.textContent = "JSON";
  btnPaste.title = "Paste metrics_json or verdict_json directly for instant Pin A / Diff B";

  const btnCopy = document.createElement("button");
  btnCopy.type = "button";
  btnCopy.className = "mmx-qc__btn";
  btnCopy.textContent = "Copy MD";
  btnCopy.title = "Copy Pin A vs Current B Markdown comparison table";

  bar.append(statusPill, pinPill, spacer, btnPin, btnClearPin, btnPaste, btnCopy);

  const pasteBox = document.createElement("div");
  pasteBox.className = "mmx-qc__paste";
  pasteBox.hidden = true;
  const ta = document.createElement("textarea");
  ta.className = "mmx-qc__ta";
  ta.placeholder = "Paste H3 Color QC metrics_json or Quality A/B verdict_json...";
  const pasteRow = document.createElement("div");
  pasteRow.className = "mmx-qc__bar";
  const applyB = document.createElement("button");
  applyB.type = "button";
  applyB.className = "mmx-qc__btn";
  applyB.textContent = "Load as B";
  const applyA = document.createElement("button");
  applyA.type = "button";
  applyA.className = "mmx-qc__btn";
  applyA.textContent = "Load as Pin A";
  pasteRow.append(applyB, applyA);
  pasteBox.append(ta, pasteRow);

  const grid = document.createElement("div");
  grid.className = "mmx-qc__grid";

  const sparkWrap = document.createElement("div");

  // L9.450 #17: Golden-frame regression section on Quality A/B
  const goldenBox = document.createElement("div");
  goldenBox.className = "mmx-qc__golden";
  goldenBox.hidden = kind !== "quality_ab";
  const gBar = document.createElement("div");
  gBar.className = "mmx-qc__bar";
  const gPill = document.createElement("span");
  gPill.className = "mmx-qc__pill";
  gPill.textContent = "GOLDEN OFF";
  const gSp = document.createElement("span");
  gSp.className = "mmx-qc__spacer";
  const gModes = [
    ["off", "Off"],
    ["compare to golden", "Compare"],
    ["record golden", "Record"],
  ];
  const gBtns = [];
  for (const [val, lbl] of gModes) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "mmx-qc__btn";
    b.textContent = lbl;
    b.dataset.val = val;
    b.addEventListener("pointerdown", (e) => e.stopPropagation());
    b.addEventListener("click", (e) => {
      e.stopPropagation();
      const gm = findWidget("golden_mode");
      if (gm) {
        gm.value = val;
        gm.callback?.(val);
        const gp = findWidget("golden_path");
        if (val !== "off" && gp && !String(gp.value || "").trim()) {
          gp.value = "golden_qc.json";
          gp.callback?.(gp.value);
        }
        node.setDirtyCanvas?.(true, true);
        render();
      }
    });
    gBtns.push(b);
    gBar.appendChild(b);
  }
  gBar.prepend(gPill, gSp);
  const gPathHint = document.createElement("div");
  gPathHint.className = "mmx-qc__note";
  const gRegs = document.createElement("div");
  gRegs.style.cssText = "display:flex;flex-direction:column;gap:3px";
  goldenBox.append(gBar, gPathHint, gRegs);

  const note = document.createElement("div");
  note.className = "mmx-qc__note";

  root.append(bar, pasteBox, grid, sparkWrap, goldenBox, note);

  for (const el of [btnPin, btnClearPin, btnPaste, btnCopy, applyB, applyA, ta]) {
    el.addEventListener("pointerdown", (e) => e.stopPropagation());
  }

  let copyTimer = 0;
  const st = {
    el: root,
    root,
    nodeType,
    kind,
    statusPill,
    pinPill,
    btnPin,
    btnClearPin,
    grid,
    sparkWrap,
    note,
    current: null,
    golden: null,
    apiOff: [],
    panelWidget: null,
  };

  const getPinA = () => {
    const raw = node.properties?.[pinProp];
    return raw && typeof raw === "object" ? raw : null;
  };
  const setPinA = (val) => {
    node.properties = node.properties || {};
    if (val) node.properties[pinProp] = JSON.parse(JSON.stringify(val));
    else delete node.properties[pinProp];
    node.setDirtyCanvas?.(true, true);
  };

  const render = () => {
    const pinA = getPinA();
    const cur = st.current;
    pinPill.hidden = !pinA;
    btnClearPin.hidden = !pinA;
    btnPin.classList.toggle("mmx-qc__btn--active", Boolean(pinA && !cur));
    grid.replaceChildren();
    sparkWrap.innerHTML = "";

    // Round-trip QC view
    if (kind === "roundtrip" || cur?.kind === "roundtrip" || (!cur && pinA?.kind === "roundtrip")) {
      const active = cur || pinA;
      if (!active) {
        statusPill.textContent = "AWAITING RUN";
        statusPill.className = "mmx-qc__pill";
        note.textContent = "Run node to inspect colour round-trip error.";
        return;
      }
      statusPill.textContent = active.passed ? "PASS" : "FAILED";
      statusPill.className = "mmx-qc__pill " + (active.passed ? "mmx-qc__pill--ok" : "mmx-qc__pill--fail");
      const tol = active.tolerance ?? Number(findWidget("tolerance")?.value ?? 1e-4);
      const maxDelta = (cur && pinA && cur.max_error != null && pinA.max_error != null)
        ? {
            txt: `Δ ${(cur.max_error - pinA.max_error) >= 0 ? "+" : ""}${(cur.max_error - pinA.max_error).toExponential(2)}`,
            cls: cur.max_error <= pinA.max_error ? "good" : "bad",
          }
        : null;
      grid.appendChild(makeCard(
        "Max Error",
        active.max_error != null ? active.max_error.toExponential(2) : "—",
        maxDelta?.txt || "",
        maxDelta?.cls || "",
      ));
      grid.appendChild(makeCard("Tolerance", Number.isFinite(tol) ? tol.toExponential(1) : "—"));
      note.textContent = active.summary || "";
      return;
    }

    // Render Golden regression panel on Quality A/B (L9.450 #17)
    if (kind === "quality_ab") {
      goldenBox.hidden = false;
      const gMode = String(findWidget("golden_mode")?.value || "off");
      const gPath = String(findWidget("golden_path")?.value || "").trim();
      const gTol = Number(findWidget("golden_tolerance_pct")?.value ?? 5);
      for (const b of gBtns) b.classList.toggle("mmx-qc__btn--active", b.dataset.val === gMode);
      gRegs.replaceChildren();
      if (gMode === "off") {
        gPill.textContent = "GOLDEN OFF";
        gPill.className = "mmx-qc__pill";
        gPathHint.textContent = "Pick Compare or Record to track regressions against an output/*.json baseline.";
      } else if (st.golden) {
        const ok = Boolean(st.golden.golden_pass);
        const regs = Array.isArray(st.golden.regressions) ? st.golden.regressions : [];
        gPill.textContent = ok ? "GOLDEN PASS" : `GOLDEN FAIL (${regs.length})`;
        gPill.className = "mmx-qc__pill " + (ok ? "mmx-qc__pill--ok" : "mmx-qc__pill--fail");
        gPathHint.textContent = st.golden.summary || `output/${gPath || "golden_qc.json"} · tol ${gTol}%`;
        for (const r of regs.slice(0, 6)) {
          const row = document.createElement("div");
          row.className = "mmx-qc__reg";
          const metric = r.metric || "metric";
          const gVal = Number.isFinite(Number(r.golden)) ? Number(r.golden).toFixed(3) : String(r.golden ?? "—");
          const bVal = Number.isFinite(Number(r.b)) ? Number(r.b).toFixed(3) : String(r.b ?? "—");
          const leftSpan = document.createElement("span");
          leftSpan.textContent = `${metric}: ${gVal} → ${bVal}`;
          const rightSpan = document.createElement("span");
          rightSpan.textContent = r.reason || `+${Number(r.worsening || 0).toFixed(2)} > ${r.limit}`;
          row.append(leftSpan, rightSpan);
          gRegs.appendChild(row);
        }
      } else {
        gPill.textContent = gMode === "record golden" ? "RECORD READY" : "COMPARE READY";
        gPill.className = "mmx-qc__pill mmx-qc__pill--pin";
        const safePath = (gPath || "golden_qc.json").replace(/^\/+/, "").replace(/\.\./g, "");
        gPathHint.textContent = `output/${safePath.endsWith(".json") ? safePath : safePath + ".json"} · tol ${gTol}%`;
      }
    }

    // Quality A/B verdict table view
    if (cur && Array.isArray(cur.rows)) {
      const ok = Boolean(cur.pass);
      statusPill.textContent = cur.richer ? "RICHER + PASS" : (ok ? "PASS" : "GATE FAIL");
      statusPill.className = "mmx-qc__pill " + (ok ? "mmx-qc__pill--ok" : "mmx-qc__pill--fail");
      for (const r of cur.rows.slice(0, 8)) {
        const call = String(r.call || "neutral");
        const dCls = call === "better" ? "good" : call === "worse" ? "bad" : "";
        const valText = Number.isFinite(Number(r.b)) ? Number(r.b).toFixed(3) : String(r.b ?? "—");
        const aText = Number.isFinite(Number(r.a)) ? Number(r.a).toFixed(2) : "—";
        grid.appendChild(makeCard(String(r.metric || r.name || "metric"), valText, `A:${aText} (${call})`, dCls));
      }
      note.textContent = cur.summary || "";
      return;
    }

    // Color QC metrics view (Pin A / Diff B)
    const active = cur || pinA;
    if (!active) {
      statusPill.textContent = "AWAITING RUN";
      statusPill.className = "mmx-qc__pill";
      note.textContent = "Run node or click JSON to inspect metrics. Use Pin A to lock a baseline and compare subsequent B renders.";
      return;
    }

    const clipped = Number(active.clipped_fraction ?? 0);
    const flicker = Number(active.temporal_flicker ?? 0);
    const healthy = clipped <= 0.01 && flicker <= 0.05;
    statusPill.textContent = cur && pinA ? "DIFF B vs A" : (healthy ? "CLEAN" : "CHECK");
    statusPill.className = "mmx-qc__pill " + (cur && pinA ? "mmx-qc__pill--pin" : (healthy ? "mmx-qc__pill--ok" : "mmx-qc__pill--fail"));

    for (const spec of COLOR_METRICS) {
      const bRaw = cur?.[spec.key];
      const aRaw = pinA?.[spec.key];
      const valRaw = cur ? bRaw : aRaw;
      if (valRaw == null || !Number.isFinite(Number(valRaw))) continue;
      const valNum = Number(valRaw);
      let deltaTxt = "";
      let deltaCls = "";
      if (cur && pinA && aRaw != null && Number.isFinite(Number(aRaw))) {
        const aNum = Number(aRaw);
        const call = deltaCall(spec.dir, valNum - aNum);
        deltaCls = call === "good" ? "good" : call === "bad" ? "bad" : "";
        deltaTxt = `Δ ${formatDelta(spec, aNum, valNum)} (A ${spec.fmt(aNum)})`;
      }
      grid.appendChild(makeCard(spec.label, spec.fmt(valNum), deltaTxt, deltaCls));
    }

    const trend = active?.extra?.colourfulness_per_frame || active?.extra?.oklab_drift_per_frame;
    if (Array.isArray(trend) && trend.length >= 2) {
      sparkWrap.innerHTML = buildSparklineSvg(trend, cur && pinA ? "rgb(255, 42, 85)" : "rgb(155, 92, 255)");
    }
    const noteParts = [];
    if (active.measured_on) noteParts.push(`Measured on: ${active.measured_on}`);
    if (active.colourfulness_band) noteParts.push(`Band: ${active.colourfulness_band}`);
    if (cur && pinA) noteParts.push("Showing B − A deltas vs Pin A");
    note.textContent = noteParts.join(" · ");
  };

  btnPin.addEventListener("click", (e) => {
    e.stopPropagation();
    if (!st.current) {
      pasteBox.hidden = false;
      ta.focus();
      return;
    }
    setPinA(st.current);
    render();
  });

  btnClearPin.addEventListener("click", (e) => {
    e.stopPropagation();
    setPinA(null);
    render();
  });

  btnPaste.addEventListener("click", (e) => {
    e.stopPropagation();
    pasteBox.hidden = !pasteBox.hidden;
    if (!pasteBox.hidden) ta.focus();
  });

  const loadFromText = (asPinA) => {
    const parsed = parseJsonSafe(ta.value.trim()) || parseColorReportText(ta.value.trim());
    if (!parsed) {
      note.textContent = "Could not parse JSON or QC report text.";
      return;
    }
    if (asPinA) setPinA(parsed);
    else st.current = parsed;
    pasteBox.hidden = true;
    render();
  };
  applyB.addEventListener("click", (e) => { e.stopPropagation(); loadFromText(false); });
  applyA.addEventListener("click", (e) => { e.stopPropagation(); loadFromText(true); });

  btnCopy.addEventListener("click", async (e) => {
    e.stopPropagation();
    const md = toMarkdown(getPinA(), st.current || getPinA());
    try {
      await navigator.clipboard?.writeText(md);
      btnCopy.textContent = "Copied";
      clearTimeout(copyTimer);
      copyTimer = setTimeout(() => { btnCopy.textContent = "Copy MD"; }, 1200);
    } catch (_) {
      note.textContent = md;
    }
  });

  st.render = render;
  st.update = (output) => {
    const rawGolden = firstUiString(output, "mmx_quality_ab_golden");
    if (rawGolden) {
      const gParsed = parseJsonSafe(rawGolden);
      if (gParsed) st.golden = gParsed;
    } else if (kind === "quality_ab") {
      st.golden = null;
    }

    if (kind === "roundtrip") {
      const txt = firstUiString(output, "text") || firstUiString(output, "report");
      const parsed = txt ? parseRoundtripReport(txt) : null;
      if (!parsed) return false;
      st.current = parsed;
      render();
      return true;
    }

    if (kind === "quality_ab") {
      const rawAb = firstUiString(output, "mmx_quality_ab") || firstUiString(output, "verdict_json");
      const parsed = rawAb ? parseJsonSafe(rawAb) : null;
      if (!parsed) return false;
      st.current = parsed;
      render();
      return true;
    }

    const rawJson = firstUiString(output, "mmx_color_qc")
      || firstUiString(output, "metrics_json")
      || firstUiString(output, "mmx_quality_ab")
      || firstUiString(output, "verdict_json");
    if (rawJson) {
      const parsed = parseJsonSafe(rawJson);
      if (parsed) {
        st.current = parsed;
        render();
        return true;
      }
    }
    if (opts.strictKey) return false;
    const txt = firstUiString(output, "text") || firstUiString(output, "report");
    if (txt) {
      const parsed = parseJsonSafe(txt) || parseColorReportText(txt);
      if (parsed) {
        st.current = parsed;
        render();
        return true;
      }
    }
    return false;
  };
  st.destroy = () => {
    clearTimeout(copyTimer);
    root.remove();
  };

  render();
  return st;
}

function buildDom(node) {
  if (node[ST_KEY]) return node[ST_KEY];
  const st = createColorQcView(node);
  node[ST_KEY] = st;

  st.panelWidget = mountPanel(node, "mmx_color_qc_panel", st.root, { minHeight: 200, fill: true });

  st.apiOff.push(bindExecutionLifecycle(node, st, {
    onStart: () => {
      st.statusPill.textContent = "MEASURING...";
      st.statusPill.className = "mmx-qc__pill";
    },
    onAbort: (msg) => {
      st.statusPill.textContent = "ERROR";
      st.statusPill.className = "mmx-qc__pill mmx-qc__pill--fail";
      st.note.textContent = msg || "Execution aborted.";
    },
  }));

  chainOnRemoved(node, () => disposeState(node, ST_KEY));
  return st;
}

function handleExecuted(node, output) {
  const st = buildDom(node);
  st.update(output);
}

app.registerExtension({
  name: "MiniMaxH3.ColorQCPanel",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!TARGET_NODES.has(nodeData?.name)) return;
    const origCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = origCreated?.apply(this, arguments);
      buildDom(this);
      if ((this.size?.[0] || 0) < 360) this.size[0] = 360;
      return r;
    };
    const origCfg = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = origCfg?.apply(this, arguments);
      buildDom(this).render();
      return r;
    };
    const origExec = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (output) {
      const r = origExec?.apply(this, arguments);
      try { handleExecuted(this, output); } catch (_) { /* never break execution */ }
      return r;
    };
  },
});
