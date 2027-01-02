/**
 * W4 — H3 Drift QC curve + pass/fail badge (read-only).
 * Reads structured mmx_drift JSON from UI payload.
 */
import {
  app,
  bindExecutionLifecycle,
  chainOnRemoved,
  disposeState,
  firstUiString,
  imageUrlFromUi,
  parseJsonSafe,
  widgetByName,
} from "./shared.js";
import {
  lineChart,
  mountPanel,
  installZoomRepaint,
} from "./c2c_ui/index.js";
import { computeDriftStats, normalizeDriftSeries } from "./mmx_h3_qc_core.js";

export { computeDriftStats, normalizeDriftSeries };

const NODE = "MiniMaxH3_DriftQC";
const ST_KEY = "_mmxW4";
const PANEL_MIN = 230;
const NODE_MIN_W = 380;

function buildHeaderText(stats) {
  const { threshold, peakPx, peakFrame, over, missing, passed } = stats;
  const peakStr = Number(peakPx).toFixed(1);
  const thrStr = Number(threshold).toFixed(1);
  const frameStr = peakFrame >= 0 ? peakFrame : 0;
  const missNote = missing > 0 ? `, ${missing} frame${missing === 1 ? "" : "s"} unmeasured` : "";
  if (!passed) {
    const overNote = over > 0 ? ` (${over} frame${over === 1 ? "" : "s"} over)` : "";
    return `Peak ${peakStr} px at frame ${frameStr} is above ${thrStr} px${overNote}${missNote}`;
  }
  return `Peak ${peakStr} px at frame ${frameStr} stays under ${thrStr} px${missNote}`;
}

function setHeader(st, passed, text) {
  const pill = st.pill;
  pill.textContent = passed === true ? "PASS" : passed === false ? "FAIL" : "—";
  pill.classList.remove("c2c-ui-chart__pill--ok", "c2c-ui-chart__pill--danger");
  if (passed === true) pill.classList.add("c2c-ui-chart__pill--ok");
  else if (passed === false) pill.classList.add("c2c-ui-chart__pill--danger");
  st.summary.textContent = text || "";
}

function applyPayload(st, data, node, widgetPrefix = "") {
  const series = normalizeDriftSeries(data.drift_px);
  const thrWidget = widgetByName(node, widgetPrefix + "threshold_px") || (widgetPrefix ? widgetByName(node, "threshold_px") : null);
  const stats = computeDriftStats(series, data, thrWidget?.value ?? 2.0);
  const { threshold, peakPx, peakFrame, passed } = stats;

  st.series = series;
  st.threshold = threshold;
  st.passed = passed;

  const xs = series.map((_, i) => i);
  st.chart.setThresholds([{
    axis: "y",
    value: threshold,
    label: `${threshold.toFixed(1)} px`,
    kind: "danger",
  }]);
  st.chart.setData(xs, { drift: series });
  if (peakFrame >= 0 && series[peakFrame] != null) {
    st.chart.setMarkers([{
      x: peakFrame,
      seriesId: "drift",
      label: `peak ${peakPx.toFixed(1)} px · f${peakFrame}`,
    }]);
  } else {
    st.chart.setMarkers([]);
  }
  st.chart.setState("ready");
  setHeader(st, passed, buildHeaderText(stats));
}

/**
 * Reusable Drift QC chart view (no DOM widget attached). Used by `MiniMaxH3_DriftQC`
 * and `MiniMaxH3_QC` (`picture: background drift`).
 */
export function createDriftCurveView(node, opts = {}) {
  const widgetPrefix = opts.widgetPrefix || "";
  const root = document.createElement("div");
  root.style.display = "flex";
  root.style.flexDirection = "column";
  root.style.gap = "4px";
  root.style.width = "100%";
  root.style.height = "100%";

  const header = document.createElement("div");
  header.className = "c2c-ui-chart__header";

  const pill = document.createElement("span");
  pill.className = "c2c-ui-chart__pill";
  pill.textContent = "—";

  const summary = document.createElement("span");
  summary.className = "c2c-ui-chart__header-text";

  header.appendChild(pill);
  header.appendChild(summary);
  root.appendChild(header);

  const chart = lineChart({
    minHeight: 130,
    xLabel: "frame",
    yLabel: "drift px",
    xFormat: (v) => String(Math.round(v)),
    series: [
      { id: "drift", label: "drift", color: "--cu-series-2", axis: "y", points: true },
    ],
    empty: {
      title: "Drift QC",
      hint: "Run the node to see exterior drift.",
    },
  });
  chart.setState("empty");
  root.appendChild(chart.el);

  const previewImg = document.createElement("img");
  previewImg.alt = "Drift heatmap preview";
  previewImg.hidden = true;
  previewImg.style.cssText = "width:100%;max-height:140px;object-fit:contain;border-radius:4px;background:var(--cu-ground);border:1px solid var(--cu-edge)";
  if (opts.showPreviewImage) root.appendChild(previewImg);

  const st = {
    el: root,
    root,
    chart,
    header,
    pill,
    summary,
    previewImg,
    state: "empty",
    message: "Run the node to see exterior drift.",
    series: null,
    threshold: 2,
    passed: null,
    apiOff: [],
    zoomOff: null,
    panelWidget: null,
    update(output) {
      const raw = firstUiString(output, "mmx_drift");
      const data = parseJsonSafe(raw);
      if (!data || !Array.isArray(data.drift_px)) {
        if (opts.strictKey) return false;
        st.state = "error";
        st.message = raw ? "Malformed mmx_drift UI payload." : "No mmx_drift in UI output.";
        st.passed = null;
        chart.setState("error", st.message);
        setHeader(st, null, st.message);
        return false;
      }
      st.state = "ready";
      applyPayload(st, data, node, widgetPrefix);
      if (opts.showPreviewImage) {
        const url = imageUrlFromUi(output, "images");
        if (url) {
          previewImg.src = url;
          previewImg.hidden = false;
        } else {
          previewImg.hidden = true;
        }
      }
      return true;
    },
    redraw() {
      chart.redraw();
    },
    destroy() {
      try { st.zoomOff?.(); } catch (_e) { /* ignore */ }
      try { chart.destroy(); } catch (_e) { /* ignore */ }
      root.remove();
    },
  };

  return st;
}

function buildDom(node) {
  if (node[ST_KEY]) return node[ST_KEY];
  const st = createDriftCurveView(node);
  node[ST_KEY] = st;

  st.panelWidget = mountPanel(node, "mmx_drift_curve", st.root, { minHeight: PANEL_MIN });
  st.panelWidget.onPanelResize = () => st.chart.redraw();
  st.zoomOff = installZoomRepaint(node, () => st.chart.redraw(), "_c2cW4Zoom");

  st.apiOff.push(bindExecutionLifecycle(node, st, {
    onStart: () => {
      st.state = "loading";
      st.chart.setState("loading");
    },
    onAbort: (msg) => {
      if (st.state === "loading") {
        st.state = "error";
        st.message = msg || "Execution failed.";
        st.chart.setState("error", st.message);
        setHeader(st, null, st.message);
      }
    },
  }));

  chainOnRemoved(node, () => {
    st.destroy();
    disposeState(node, ST_KEY);
  });

  return st;
}

function handleExecuted(node, output) {
  const st = buildDom(node);
  st.update(output);
}

app.registerExtension({
  name: "MiniMaxH3.W4DriftCurve",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE) return;
    const _created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = _created?.apply(this, arguments);
      if (this.size[0] < NODE_MIN_W) this.size[0] = NODE_MIN_W;
      buildDom(this);
      return r;
    };
    const _executed = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (output) {
      const r = _executed?.apply(this, arguments);
      try { handleExecuted(this, output || {}); } catch (_) { /* never break graph */ }
      return r;
    };
  },
});
