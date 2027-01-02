/**
 * mmx_h3_qc_core.js — Pure, zero-DOM rules, mode catalogue, badge/report logic,
 * conditional input visibility, and wire-safety planners for `MiniMaxH3_QC`.
 *
 * Matches `mmx_nodes/h3_qc.py` (`MODES`, `OUTPUTS`) and `suite_design/UI_qc-node.md`.
 * License: Apache-2.0
 */

export const QC_OUTPUTS = Object.freeze([
  "passed",
  "report",
  "report_json",
  "picture",
  "chart",
  "images",
  "audio",
  "text",
  "model",
]);

export const QC_GROUP_ORDER = Object.freeze([
  "picture",
  "hdr",
  "sound",
  "before",
  "files",
  "job",
  "benchmark",
]);

export const QC_GROUP_LABELS = Object.freeze({
  picture: "Picture",
  hdr: "HDR",
  sound: "Sound",
  before: "Before a render",
  files: "Files",
  job: "Job",
  benchmark: "Benchmark",
});

/**
 * Inputs with the same name in two modes that keep wire and value across a mode switch
 * (UI_qc-node.md §7). `on_fail` is deliberately excluded because its safe default differs per mode.
 */
export const SHARED_CARRY_INPUTS = new Set([
  "images",
  "original",
  "edited",
  "signal",
  "primaries",
]);

const ALWAYS_FILLED = ["report", "report_json"];
export const SIGNAL_CHOICES_PICTURE = Object.freeze(["auto", "display 0-1", "scene-linear"]);
export const SIGNAL_CHOICES_HDR = Object.freeze(["scene-linear", "log code"]);

function defMode(key, panel, panelKey, gives = [], extra = {}) {
  const idx = key.indexOf(":");
  const group = idx >= 0 ? key.slice(0, idx).trim() : "other";
  const label = idx >= 0 ? key.slice(idx + 1).trim() : key;
  return Object.freeze({
    key,
    group,
    label,
    panel,
    panelKey,
    mono: Boolean(extra.mono),
    defaultSignal: extra.defaultSignal || null,
    signalChoices: extra.signalChoices || null,
    fills: Object.freeze([...ALWAYS_FILLED, ...gives]),
  });
}

/**
 * Complete 22-mode catalogue matching `mmx_nodes/h3_qc.py` `MODES` verbatim.
 * Mode keys are saved in workflows and must never be renamed or translated.
 */
export const QC_MODES = Object.freeze([
  defMode("picture: look", "color_qc", "mmx_color_qc", ["chart", "images"], { defaultSignal: "auto", signalChoices: SIGNAL_CHOICES_PICTURE }),
  defMode("picture: A against B", "quality_ab", "mmx_quality_ab", ["passed", "images"], { defaultSignal: "auto", signalChoices: SIGNAL_CHOICES_PICTURE }),
  defMode("picture: frame difference", "plain", null, ["passed", "picture", "chart", "images"], { defaultSignal: "auto", signalChoices: SIGNAL_CHOICES_PICTURE }),
  defMode("picture: background drift", "drift", "mmx_drift", ["passed", "picture", "images"], { defaultSignal: "auto", signalChoices: SIGNAL_CHOICES_PICTURE }),
  defMode("picture: lip sync", "plain", null, ["picture", "images"], { defaultSignal: "auto", signalChoices: SIGNAL_CHOICES_PICTURE }),
  defMode("hdr: range and detail", "plain", null, ["passed", "images"], { defaultSignal: "scene-linear", signalChoices: SIGNAL_CHOICES_HDR }),
  defMode("hdr: against the true HDR", "plain", null, ["images"], { mono: true }),
  defMode("hdr: colour round trip", "roundtrip", "text", ["passed", "picture", "images"]),
  defMode("sound: quality", "plain", null, ["passed", "audio"]),
  defMode("sound: join of two clips", "plain", null, ["audio"]),
  defMode("before: positions", "plain", null, ["passed"]),
  defMode("before: sigmas", "sigma", "mmx_sigma", []),
  defMode("before: model patches", "plain", null, ["passed", "model"]),
  defMode("before: prompt and notes", "plain", null, ["passed", "text"]),
  defMode("before: props", "plain", null, ["passed", "picture", "images", "text"]),
  defMode("before: audio mask", "plain", null, []),
  defMode("files: image sequence", "plain", null, ["passed", "chart"]),
  defMode("job: task spec", "plain", null, ["passed", "text"]),
  defMode("job: finished segment", "qc_gate", "mmx_qc_gate", ["passed", "images"], { defaultSignal: "display 0-1", signalChoices: SIGNAL_CHOICES_PICTURE }),
  defMode("benchmark: three clips", "plain", null, []),
  defMode("benchmark: one run at a time", "plain", null, []),
  defMode("benchmark: clear stored runs", "plain", null, []),
]);

export const QC_MODE_BY_KEY = Object.freeze(
  Object.fromEntries(QC_MODES.map((m) => [m.key, m])),
);

export function getModeSpec(modeKey) {
  return QC_MODE_BY_KEY[String(modeKey || "")] || null;
}

/**
 * Group mode keys by the word before the colon (UI_qc-node.md §7).
 * Preserves canonical group order and keeps each item's exact saved key.
 */
export function groupModesByPrefix(keys = QC_MODES.map((m) => m.key)) {
  const buckets = new Map();
  for (const rawKey of keys || []) {
    const key = String(rawKey);
    const idx = key.indexOf(":");
    const group = idx >= 0 ? key.slice(0, idx).trim() : "other";
    const label = idx >= 0 ? key.slice(idx + 1).trim() : key;
    if (!buckets.has(group)) buckets.set(group, []);
    buckets.get(group).push({ key, label });
  }
  const orderedGroups = [
    ...QC_GROUP_ORDER.filter((g) => buckets.has(g)),
    ...[...buckets.keys()].filter((g) => !QC_GROUP_ORDER.includes(g)),
  ];
  return orderedGroups.map((group) => ({
    group,
    heading: QC_GROUP_LABELS[group] || group,
    items: buckets.get(group),
  }));
}

/**
 * Evaluate badge presentation from `mmx_qc[0]` and the node's current mode (UI_qc-node.md §3).
 * Always supplies a human-readable `word` alongside `tone` so colour is never the only sign.
 */
export function evaluateQcBadge(payload, currentMode) {
  if (!payload || typeof payload !== "object") {
    return {
      state: "empty",
      tone: "neutral",
      word: "NOT RUN",
      headline: "Not run yet",
      warnings: [],
      stale: false,
      sourceMode: null,
    };
  }
  const warnings = Array.isArray(payload.warnings)
    ? payload.warnings.map((w) => String(w)).filter((w) => w.length > 0)
    : [];
  const headline = String(payload.headline || "");
  const sourceMode = payload.mode ? String(payload.mode) : null;

  if (sourceMode && currentMode && sourceMode !== currentMode) {
    return {
      state: "stale",
      tone: "stale",
      word: `FROM ${sourceMode}`,
      headline,
      warnings,
      stale: true,
      sourceMode,
    };
  }

  const verdict = String(payload.verdict || "").toLowerCase().trim();
  if (verdict === "fail") {
    return {
      state: "ready",
      tone: "fail",
      word: "FAIL",
      headline,
      warnings,
      stale: false,
      sourceMode,
    };
  }
  if (verdict === "measured only") {
    return {
      state: "ready",
      tone: "measured",
      word: "MEASURED ONLY",
      headline,
      warnings,
      stale: false,
      sourceMode,
    };
  }
  if (verdict === "pass") {
    if (warnings.length > 0) {
      return {
        state: "ready",
        tone: "warn",
        word: "PASS, LOOK",
        headline,
        warnings,
        stale: false,
        sourceMode,
      };
    }
    return {
      state: "ready",
      tone: "pass",
      word: "PASS",
      headline,
      warnings,
      stale: false,
      sourceMode,
    };
  }
  return {
    state: "ready",
    tone: "measured",
    word: verdict ? verdict.toUpperCase() : "MEASURED ONLY",
    headline,
    warnings,
    stale: false,
    sourceMode,
  };
}

/**
 * Classify plain report lines (UI_qc-node.md §5):
 * - Lines starting with `FAIL:` -> "fail" (red)
 * - Lines starting with `Look at:` or `Note:` -> "warn" (amber)
 * - Nothing else is coloured ("plain").
 */
export function classifyReportLines(reportText) {
  if (reportText == null) return [];
  return String(reportText).split(/\r?\n/).map((line) => {
    if (line.startsWith("FAIL:")) return { text: line, tone: "fail" };
    if (line.startsWith("Look at:") || line.startsWith("Note:")) {
      return { text: line, tone: "warn" };
    }
    return { text: line, tone: "plain" };
  });
}

/**
 * Parse a `hdr: colour round trip` / `MiniMaxH3_ColorRoundTripQC` report text,
 * ignoring unknown trailing `Note: ...` lines (UI_qc-node.md §4).
 */
export function parseRoundtripReport(text) {
  if (!text) return null;
  const rawLines = String(text).split(/\r?\n/);
  const bodyLines = [];
  for (const ln of rawLines) {
    const trimmed = ln.trim();
    if (!trimmed) continue;
    if (/^Note\s*:/i.test(trimmed)) continue;
    bodyLines.push(ln);
  }
  const s = bodyLines.join("\n").trim();
  if (!s) return null;
  const failed = bodyLines.some((ln) => /^FAILED\b/i.test(ln.trim()));
  const errMatch = s.match(/max[_ ]?error\s*[=:]\s*([0-9.eE+-]+)/i)
    || s.match(/max\s+abs\s+err[^0-9]*([0-9.eE+-]+)/i);
  const tolMatch = s.match(/tol(?:erance)?\s*[=:]\s*([0-9.eE+-]+)/i);
  return {
    kind: "roundtrip",
    passed: !failed,
    max_error: errMatch ? Number(errMatch[1]) : null,
    tolerance: tolMatch ? Number(tolMatch[1]) : null,
    summary: s.slice(0, 260),
  };
}

/**
 * Normalize drift_px preserving null / non-finite values as null so the chart
 * leaves a gap and never plots 0 for an unmeasured frame (UI_qc-node.md §4).
 */
export function normalizeDriftSeries(raw) {
  if (!Array.isArray(raw)) return [];
  return raw.map((v) => {
    if (v === null || v === undefined || v === "") return null;
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  });
}

/**
 * Compute finite-only summary statistics for drift_px series that may contain null gaps.
 */
export function computeDriftStats(series, data = {}, fallbackThreshold = 2.0) {
  const threshold = Number(data.threshold_px ?? fallbackThreshold);
  let maxVal = -Infinity;
  let maxIdx = -1;
  let over = 0;
  let missing = 0;
  for (let i = 0; i < series.length; i++) {
    const v = series[i];
    if (v == null || !Number.isFinite(v)) {
      missing += 1;
      continue;
    }
    if (v > threshold) over += 1;
    if (v > maxVal) {
      maxVal = v;
      maxIdx = i;
    }
  }
  const peakPx = data.peak_px != null && Number.isFinite(Number(data.peak_px))
    ? Number(data.peak_px)
    : (maxIdx >= 0 ? maxVal : 0);
  const peakFrame = data.peak_frame != null && Number.isFinite(Number(data.peak_frame))
    ? Number(data.peak_frame)
    : maxIdx;
  const passed = Boolean(data.passed);
  return { threshold, peakPx, peakFrame, over, missing, passed };
}

/**
 * Strip DynamicCombo `mode.` prefix to get the canonical unprefixed input name.
 */
export function stripModePrefix(name) {
  const s = String(name || "");
  return s.startsWith("mode.") ? s.slice(5) : s;
}

/**
 * Conditional input visibility rules (UI_qc-node.md §6).
 * Rule: hide, never delete, never change the value. A wired input ALWAYS stays visible.
 *
 * @param {string} modeKey
 * @param {string} rawInputName  Either `mode.<name>` or `<name>`
 * @param {{ values?: Record<string, any>, linked?: Set<string> | string[] }} ctx
 */
export function shouldShowInput(modeKey, rawInputName, ctx = {}) {
  const name = stripModePrefix(rawInputName);
  const linked = ctx.linked instanceof Set ? ctx.linked : new Set(ctx.linked || []);
  if (linked.has(name) || linked.has(rawInputName)) return true;

  const values = ctx.values || {};
  const spec = getModeSpec(modeKey);
  const getVal = (k, fallback) => {
    if (k in values && values[k] !== undefined) return values[k];
    const pk = `mode.${k}`;
    if (pk in values && values[pk] !== undefined) return values[pk];
    return fallback;
  };

  if (name === "primaries") {
    const sig = String(getVal("signal", spec?.defaultSignal || "auto"));
    return sig === "scene-linear" || sig === "auto";
  }
  if (modeKey === "hdr: range and detail" && name === "curve") {
    const sig = String(getVal("signal", "scene-linear"));
    return sig === "log code";
  }
  if (modeKey === "before: audio mask" && (name === "latents_per_second" || name === "layout")) {
    const timing = String(getVal("timing", "auto"));
    return timing === "manual";
  }
  if (modeKey === "picture: A against B" && (name === "golden_path" || name === "golden_tolerance_pct")) {
    const gm = String(getVal("golden_mode", "off"));
    return gm !== "off";
  }
  if (modeKey === "before: sigmas" && (name === "steps" || name === "shift_video" || name === "shift_audio")) {
    return !(linked.has("sigmas") || linked.has("mode.sigmas"));
  }
  if (modeKey === "hdr: range and detail" && name === "white_nits") {
    return linked.has("true_hdr") || linked.has("mode.true_hdr");
  }
  return true;
}

/**
 * Whether an output slot has no meaning in `modeKey` and should be dimmed (UI_qc-node.md §7).
 * `report` and `report_json` are always filled and never dimmed.
 */
export function shouldDimOutput(modeKey, outputName) {
  const out = String(outputName || "");
  if (out === "report" || out === "report_json") return false;
  const spec = getModeSpec(modeKey);
  if (!spec) return false;
  return !spec.fills.includes(out);
}

/**
 * Plan wire and value carry-over when switching from one mode to another (UI_qc-node.md §7):
 * - Wired inputs that disappear in the new mode must be disconnected cleanly (never left on a gone input
 *   or jumped onto a different input).
 * - Only inputs in `SHARED_CARRY_INPUTS` (`images`, `original`, `edited`, `signal`, `primaries`)
 *   that exist in both old and new modes keep their wire and value.
 * - `on_fail` is NEVER carried because its safe default differs per mode.
 * - Any choice/combo widget (`signal`, `primaries`, etc.) keeps its value ONLY when the new mode's
 *   options list includes that value; otherwise the new mode's default stands (UI_qc-node.md §7).
 *
 * @param {Array<{ name: string, linkId?: any, originId?: any, originSlot?: any }>} oldWiredInputs
 * @param {Set<string> | string[]} newInputNames  Canonical or `mode.*` names present in the new mode
 * @param {Record<string, any>} oldValues         Widget values from the old mode
 * @param {Record<string, readonly any[]>} newAllowedOptions  Allowed option lists for combo widgets in the new mode
 */
export function planModeSwitchCleanup(
  oldWiredInputs = [],
  newInputNames = [],
  oldValues = {},
  newAllowedOptions = {},
) {
  const nextSet = new Set([...(newInputNames || [])].map(stripModePrefix));
  const disconnect = [];
  const preserveWires = [];
  const preserveValues = {};

  for (const inp of oldWiredInputs || []) {
    if (!inp || !inp.name) continue;
    const base = stripModePrefix(inp.name);
    if (SHARED_CARRY_INPUTS.has(base) && nextSet.has(base)) {
      preserveWires.push({ ...inp, baseName: base });
    } else {
      disconnect.push({ ...inp, baseName: base });
    }
  }

  for (const [rawKey, val] of Object.entries(oldValues || {})) {
    const base = stripModePrefix(rawKey);
    if (base === "on_fail") continue;
    if (!SHARED_CARRY_INPUTS.has(base) || !nextSet.has(base) || val === undefined) continue;
    const allowed = newAllowedOptions?.[base] ?? newAllowedOptions?.[`mode.${base}`];
    if (Array.isArray(allowed) && allowed.length > 0 && !allowed.includes(val)) continue;
    preserveValues[base] = val;
  }

  return { disconnect, preserveWires, preserveValues };
}

/**
 * Extract the JSON QC gate payload from an onExecuted UI message (UI_qc-node.md §4).
 * Reads `mmx_qc_gate` first (MiniMaxH3_QC), falling back to `text` only when
 * `allowTextFallback` is true (legacy MiniMaxH3_QCGate).
 */
export function extractQcGatePayload(output, allowTextFallback = true) {
  const first = (key) => {
    const v = output?.[key];
    return Array.isArray(v) ? v[0] : v;
  };
  const structured = first("mmx_qc_gate");
  if (structured != null) return structured;
  return allowTextFallback ? first("text") : null;
}
