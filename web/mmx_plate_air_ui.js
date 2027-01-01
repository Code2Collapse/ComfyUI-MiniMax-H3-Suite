/**
 * mmx_plate_air_ui.js — L9.686 Plate Air presets & report readouts on MiniMaxH3_SubjectUncrop.
 *
 * - Provides 1-click preset pills ("Smoke & fire", "Haze only", "Off") writing the 4 real schema
 *   widgets (`haze_match`, `haze_mode`, `fire_in_front`, `match_softness`) and invoking their
 *   callbacks so `mmx_node_layout.js` remains the single visibility owner (`c2c_section` +
 *   `c2c_show_if`) across classic LiteGraph and Nodes 2.0.
 * - Parses `ui.text[0]` for `plate air: ...` (and legacy `haze match ...`) lines emitted by
 *   `MiniMaxH3_SubjectUncrop.execute` into compact tabular-num readout chips.
 *
 * Non-serialized DOM widget appended last, zero INPUT_TYPES mutation, zero hex literals,
 * all fonts >= 11px, zero setInterval.
 *
 * License: Apache-2.0
 */
import {
  app,
  chainOnRemoved,
  disposeState,
  firstUiString,
  widgetByName,
  vueNodesActive,
  vueSyncNodeWidgets,
  vueFitNodeHeight,
} from "./shared.js";
import { ensureStyles as ensureCuStyles } from "./c2c_ui/theme.js";
import { fillVueRow } from "./c2c_ui/node_panel.js";

const NODE = "MiniMaxH3_SubjectUncrop";
const ST_KEY = "_mmxPlateAirUI";
const STYLE_ID = "mmx-plate-air-ui-v1";
const WIDGET_NAME = "mmx_plate_air_ui";
const MARGIN = 4;

const AIR_WIDGETS = ["haze_match", "haze_mode", "fire_in_front", "match_softness", "haze_floor", "haze_floor_mode", "motion_blur"];
const HAZE_MODE_MIDDLE = "stronger towards the middle";
const HAZE_MODE_STEADY = "towards the middle, steady fit";
const HAZE_MODES_MIDDLE = new Set([HAZE_MODE_MIDDLE, HAZE_MODE_STEADY]);

const PRESETS = [
  {
    id: "smoke_fire",
    label: "Smoke & fire",
    title: "Follow drifting haze, keep plate fire in front, and match smoke softness (haze 1, follow, floor 0, blur 0, fire 1, softness 1).",
    values: {
      haze_match: 1.0,
      haze_mode: "follow the plate",
      haze_floor: 0.0,
      motion_blur: 0.0,
      fire_in_front: 1.0,
      match_softness: 1.0,
    },
  },
  {
    id: "haze_only",
    label: "Haze only",
    title: "Follow drifting haze and lift blacks to plate floor without fire cutout or blur (haze 1, follow, floor 1, blur 0, fire 0, softness 0).",
    values: {
      haze_match: 1.0,
      haze_mode: "follow the plate",
      haze_floor: 1.0,
      motion_blur: 0.0,
      fire_in_front: 0.0,
      match_softness: 0.0,
    },
  },
  {
    id: "deep_haze",
    label: "Large in haze",
    title: "Large replaced area in haze: haze 1, towards the middle (steady fit), floor 1, keep texture, motion blur 0.5, fire 0, softness 0. Wire painted_masks for best result.",
    values: {
      haze_match: 1.0,
      haze_mode: HAZE_MODE_STEADY,
      haze_floor: 1.0,
      haze_floor_mode: "keep texture",
      motion_blur: 0.5,
      fire_in_front: 0.0,
      match_softness: 0.0,
    },
  },
  {
    id: "off",
    label: "Off",
    title: "Turn off plate air matching (haze 0, floor 0, blur 0, fire 0, softness 0).",
    values: {
      haze_match: 0.0,
      haze_mode: "one value per shot",
      haze_floor: 0.0,
      motion_blur: 0.0,
      fire_in_front: 0.0,
      match_softness: 0.0,
    },
  },
];

function ensureLocalStyles() {
  ensureCuStyles();
  if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
  const s = document.createElement("style");
  s.id = STYLE_ID;
  s.textContent = `
.mmx-air{display:flex;flex-direction:column;gap:5px;width:100%;padding:5px 7px;box-sizing:border-box;
  border-radius:6px;background:var(--cu-sunken);border:1px solid var(--cu-edge);
  color:var(--cu-ink);font:500 11px/1.3 var(--cu-font-ui)}
.mmx-air__row{display:flex;flex:0 0 auto;align-items:center;gap:4px;flex-wrap:wrap}
.mmx-air__lbl{font:700 11px/1.1 var(--cu-font-mono);text-transform:uppercase;letter-spacing:.04em;
  color:var(--cu-ink-dim);margin-right:2px;white-space:nowrap}
.mmx-air__btn{padding:2px 7px;border-radius:4px;cursor:pointer;font:600 11px/1.2 var(--cu-font-ui);
  border:1px solid var(--cu-edge-strong);background:var(--cu-panel);color:var(--cu-ink-soft);
  white-space:nowrap;transition:border-color .12s,background .12s,color .12s}
.mmx-air__btn:hover{border-color:var(--cu-accent);color:var(--cu-ink);
  background:color-mix(in srgb,var(--cu-accent) 18%,var(--cu-panel))}
.mmx-air__btn.is-active{border-color:var(--cu-accent);background:var(--cu-accent);color:var(--cu-on-accent)}
.mmx-air__custom{padding:1px 6px;border-radius:4px;font:600 11px/1.2 var(--cu-font-mono);
  border:1px solid var(--cu-edge-strong);background:var(--cu-raised);color:var(--cu-ink-dim);
  white-space:nowrap;margin-left:auto}
.mmx-air__chips{display:flex;flex:0 0 auto;align-items:center;gap:4px;flex-wrap:wrap}
.mmx-air__chip{display:inline-flex;align-items:center;gap:4px;padding:1px 6px;border-radius:4px;
  border:1px solid var(--cu-edge);background:var(--cu-panel);font:500 11px/1.25 var(--cu-font-mono);
  font-variant-numeric:tabular-nums;white-space:nowrap}
.mmx-air__k{color:var(--cu-ink-dim)}
.mmx-air__v{color:var(--cu-ink);font-weight:600}
.mmx-air__chip--warn{border-color:color-mix(in srgb,var(--cu-warn) 65%,var(--cu-edge));
  background:color-mix(in srgb,var(--cu-warn) 12%,var(--cu-panel))}
.mmx-air__chip--warn .mmx-air__v{color:var(--cu-warn)}
.mmx-air__note{padding:2px 6px;border-radius:4px;font:500 11px/1.3 var(--cu-font-ui);
  border-left:2px solid var(--cu-warn);background:color-mix(in srgb,var(--cu-warn) 12%,var(--cu-panel));
  color:var(--cu-warn);word-break:break-word}
.mmx-air__hint{flex:0 0 auto;padding:2px 6px;border-radius:4px;font:500 11px/1.3 var(--cu-font-ui);
  border-left:2px solid var(--cu-accent);background:color-mix(in srgb,var(--cu-accent) 10%,var(--cu-panel));
  color:var(--cu-ink-soft);word-break:break-word}
`;
  document.head.appendChild(s);
}

function fmtSpan(raw) {
  return String(raw || "").trim().replace(/\s+to\s+/i, "–");
}

/**
 * Parse the `plate air:` (or legacy `haze match`) line from Subject Uncrop's execution report.
 * Returns `{ kind: "ok", chips: [{k, v, warn?}], raw }`, `{ kind: "warn", reason, raw }`, or `null`.
 */
export function parsePlateAirReport(reportText) {
  if (!reportText) return null;
  const lines = String(reportText).split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const chips = [];
  const warns = [];
  const rawLines = [];

  const airLine = lines.find((l) => /^plate air:/i.test(l));
  if (airLine) {
    rawLines.push(airLine);
    const notApplied = airLine.match(/^plate air:\s*not applied\s*[-–—:]\s*(.+)$/i);
    if (notApplied) {
      warns.push({ label: "Haze", reason: notApplied[1].trim(), line: airLine });
    } else {
      const cM = airLine.match(/\bcontrast\s+(x[\d.]+(?:\s+to\s+[\d.]+)?)/i);
      if (cM) chips.push({ k: "Contrast", v: fmtSpan(cM[1]), title: airLine });

      const hM = airLine.match(/\bhaze\s+([-+]?\d+(?:\.\d+)?(?:\s+to\s+[-+]?\d+(?:\.\d+)?)?)\s+of\s+255\b/i);
      if (hM) chips.push({ k: "Haze", v: `${fmtSpan(hM[1])}/255`, title: airLine });

      const sM = airLine.match(/\bsoftened by\s+([\d.]+(?:\s+to\s+[\d.]+)?)\s*px\b/i);
      if (sM) chips.push({ k: "Softness", v: `${fmtSpan(sM[1])} px`, title: airLine });

      const fM = airLine.match(/\bplate fire in front covers up to\s+(\d+)\s*%/i);
      if (fM) {
        const pct = Number(fM[1]);
        const noneFound = /\bnone found\b/i.test(airLine);
        chips.push({
          k: "Fire",
          v: noneFound ? "0% (none)" : `≤${pct}%`,
          warn: noneFound,
          title: airLine,
        });
      }
    }
  } else {
    const hazeLine = lines.find((l) => /^haze match\b/i.test(l));
    if (hazeLine) {
      rawLines.push(hazeLine);
      const notApplied = hazeLine.match(/^haze match:\s*not applied\s*[-–—:]\s*(.+)$/i);
      if (notApplied) {
        warns.push({ label: "Haze", reason: notApplied[1].trim(), line: hazeLine });
      } else {
        const cM = hazeLine.match(/\bcontrast\s+(x[\d.]+)/i);
        if (cM) chips.push({ k: "Contrast", v: cM[1], title: hazeLine });
        const rgbM = hazeLine.match(/\bhaze\s+(R\s*[-+][\d.]+\s+G\s*[-+][\d.]+\s+B\s*[-+][\d.]+)\s+of\s+255\b/i);
        if (rgbM) {
          const compact = rgbM[1].replace(/\s*([-+])/g, "$1").replace(/\s+/g, " ");
          chips.push({ k: "Haze", v: compact, title: hazeLine });
        }
      }
    }
  }

  const floorLine = lines.find((l) => /^haze floor\b/i.test(l));
  if (floorLine) {
    rawLines.push(floorLine);
    const notApplied = floorLine.match(/^haze floor:\s*not applied\s*[-–—:]\s*(.+)$/i);
    if (notApplied) {
      warns.push({ label: "Blacks", reason: notApplied[1].trim(), line: floorLine });
    } else {
      const plateM = floorLine.match(/\bblack of the plate\s+([\d/]+)\s+of\s+255\b/i);
      const tonesM = floorLine.match(/\bdarkest tones of the new part\s+([\d/-]+)\s*(?:->|→)\s*([\d/-]+)/i);
      const skipM = floorLine.match(/\((\d+)\s+of\s+(\d+)\s+frames left alone\b/i);
      if (tonesM && tonesM[1] !== "-" && tonesM[2] !== "-") {
        chips.push({
          k: "Blacks",
          v: `${tonesM[1]}→${tonesM[2]}`,
          warn: Boolean(skipM),
          title: floorLine,
        });
      }
      if (plateM) {
        chips.push({ k: "Plate blk", v: plateM[1], title: floorLine });
      }
      if (skipM) {
        chips.push({ k: "Floor skip", v: `${skipM[1]}/${skipM[2]}f`, warn: true, title: floorLine });
      }
    }
  }

  const blurLine = lines.find((l) => /^motion blur\b/i.test(l));
  if (blurLine) {
    rawLines.push(blurLine);
    const notApplied = blurLine.match(/^motion blur:\s*not applied\s*[-–—:]\s*(.+)$/i);
    if (notApplied) {
      warns.push({ label: "Motion blur", reason: notApplied[1].trim(), line: blurLine });
    } else {
      const medM = blurLine.match(/\bmedian frame\s+([\d.]+)/i);
      const maxM = blurLine.match(/\blongest\s+([\d.]+)\s+on frame\s+(\d+)/i);
      if (medM && maxM) {
        chips.push({
          k: "Motion blur",
          v: `${medM[1]}px (max ${maxM[1]}@f${maxM[2]})`,
          title: blurLine,
        });
      } else if (medM) {
        chips.push({ k: "Motion blur", v: `${medM[1]}px`, title: blurLine });
      }
    }
  }

  if (chips.length === 0 && warns.length > 0) {
    return { kind: "warn", reason: warns.map((w) => w.reason).join("; "), raw: rawLines.join("\n") };
  }
  if (chips.length > 0) {
    const warnChips = warns.map((w) => ({ k: w.label, v: "not applied", warn: true, title: w.line }));
    return { kind: "ok", chips: [...warnChips, ...chips], raw: rawLines.join("\n") };
  }
  return null;
}

function numVal(node, name, fallback = 0) {
  const v = Number(widgetByName(node, name)?.value);
  return Number.isFinite(v) ? v : fallback;
}

function strVal(node, name, fallback = "") {
  const v = widgetByName(node, name)?.value;
  return v == null ? fallback : String(v);
}

function isPaintedMasksLinked(node) {
  const inp = (node?.inputs || []).find((i) => i && i.name === "painted_masks");
  return Boolean(inp && inp.link != null);
}

function matchPresetId(node) {
  const haze = numVal(node, "haze_match", 0);
  const mode = strVal(node, "haze_mode", "one value per shot");
  const floor = numVal(node, "haze_floor", 0);
  const blur = numVal(node, "motion_blur", 0);
  const fire = numVal(node, "fire_in_front", 0);
  const soft = numVal(node, "match_softness", 0);

  if (haze <= 1e-6 && floor <= 1e-6 && blur <= 1e-6 && fire <= 1e-6 && soft <= 1e-6) return "off";
  if (
    Math.abs(haze - 1.0) < 0.01 &&
    mode === HAZE_MODE_STEADY &&
    Math.abs(floor - 1.0) < 0.01 &&
    strVal(node, "haze_floor_mode", "smooth curve") === "keep texture" &&
    Math.abs(blur - 0.5) < 0.01 &&
    fire <= 1e-6 &&
    soft <= 1e-6
  ) {
    return "deep_haze";
  }
  if (HAZE_MODES_MIDDLE.has(mode)) return "custom";
  if (
    Math.abs(haze - 1.0) < 0.01 &&
    mode === "follow the plate" &&
    floor <= 1e-6 &&
    blur <= 1e-6 &&
    Math.abs(fire - 1.0) < 0.01 &&
    Math.abs(soft - 1.0) < 0.01
  ) {
    return "smoke_fire";
  }
  if (
    Math.abs(haze - 1.0) < 0.01 &&
    mode === "follow the plate" &&
    Math.abs(floor - 1.0) < 0.01 &&
    blur <= 1e-6 &&
    fire <= 1e-6 &&
    soft <= 1e-6
  ) {
    return "haze_only";
  }
  return "custom";
}

export function estimateWrappedRows(items, availWidth, gap = 4) {
  if (!items || !items.length) return 0;
  const avail = Math.max(80, availWidth);
  let rows = 1;
  let x = 0;
  for (const item of items) {
    if (item.note) {
      const lines = Math.max(1, Math.ceil(((item.text || "").length * 6.5) / Math.max(80, avail - 14)));
      if (x > 0) { rows += 1; x = 0; }
      rows += lines - 1;
      x = avail;
      continue;
    }
    const cw = Math.ceil((item.text || "").length * 6.8 + 16);
    if (x > 0 && x + cw > avail) {
      rows += 1;
      x = 0;
    }
    x += cw + gap;
  }
  return rows;
}

export function estimateWidgetHeight(presetItems, readoutItems, width) {
  const w = Number.isFinite(width) && width > 0 ? width : 340;
  const avail = Math.max(80, w - 36);
  const pRows = Math.max(1, estimateWrappedRows(presetItems, avail));
  const rRows = readoutItems && readoutItems.length ? Math.max(1, estimateWrappedRows(readoutItems, avail)) : 0;
  const contentH = 12 + pRows * 20 + (pRows - 1) * 4 + (rRows ? 5 + rRows * 20 + (rRows - 1) * 4 : 0);
  return Math.min(220, contentH) + 2 * MARGIN;
}

function visibleItems(el) {
  if (!el || el.style.display === "none") return [];
  const out = [];
  for (const ch of el.children) {
    if (ch.style.display === "none") continue;
    out.push({
      text: ch.textContent || "",
      note: ch.classList?.contains("mmx-air__note") === true,
    });
  }
  return out;
}

function refitNode(node) {
  if (vueNodesActive()) {
    vueSyncNodeWidgets(node);
    vueFitNodeHeight(node);
    return;
  }
  try {
    const curW = node.size?.[0] || 0;
    const curH = node.size?.[1] || 0;
    const width = Math.max(curW, (node.computeSize?.()?.[0]) || 0);
    const min = node.computeSize?.([width, 0]) || node.computeSize?.();
    if (min) {
      const nextW = Math.max(width, min[0]);
      const nextH = Math.max(curH, min[1]);
      if (nextW > curW || nextH > curH) {
        node.setSize?.([nextW, nextH]);
      }
    }
  } catch (_e) {
    /* ignore layout errors on detached nodes */
  }
  node.setDirtyCanvas?.(true, true);
}

function buildDom(node) {
  if (node[ST_KEY]) return node[ST_KEY];
  ensureLocalStyles();

  const root = document.createElement("div");
  root.className = "c2c-ui mmx-air";
  fillVueRow(root);
  root.addEventListener("pointerdown", (e) => e.stopPropagation());

  const presetRow = document.createElement("div");
  presetRow.className = "mmx-air__row";

  const lbl = document.createElement("span");
  lbl.className = "mmx-air__lbl";
  lbl.textContent = "Plate air";
  presetRow.appendChild(lbl);

  const btnMap = new Map();
  for (const preset of PRESETS) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "mmx-air__btn";
    b.textContent = preset.label;
    b.title = preset.title;
    b.dataset.preset = preset.id;
    b.addEventListener("pointerdown", (e) => e.stopPropagation());
    presetRow.appendChild(b);
    btnMap.set(preset.id, b);
  }

  const customBadge = document.createElement("span");
  customBadge.className = "mmx-air__custom";
  customBadge.textContent = "Custom";
  customBadge.style.display = "none";
  presetRow.appendChild(customBadge);

  const hintEl = document.createElement("div");
  hintEl.className = "mmx-air__hint";
  hintEl.textContent = "Wire the mask of the sampler to painted_masks";
  hintEl.style.display = "none";

  const readoutWrap = document.createElement("div");
  readoutWrap.className = "mmx-air__chips";
  readoutWrap.style.display = "none";

  root.append(presetRow, hintEl, readoutWrap);

  const st = {
    node,
    root,
    presetRow,
    hintEl,
    readoutWrap,
    btnMap,
    customBadge,
    writing: false,
    hasHint: false,
    hasReadout: false,
    lastWidgetH: 0,
    rafId: 0,
    domWidget: null,
  };
  node[ST_KEY] = st;

  const scheduleRefit = () => {
    if (typeof requestAnimationFrame === "undefined") {
      if (node.graph) refitNode(node);
      return;
    }
    if (st.rafId) cancelAnimationFrame(st.rafId);
    st.rafId = requestAnimationFrame(() => {
      st.rafId = 0;
      if (node.graph) {
        st.lastWidgetH = measureWidgetHeight(node.size?.[0]);
        refitNode(node);
      }
    });
  };

  const syncPresets = () => {
    const active = matchPresetId(node);
    for (const [id, b] of btnMap.entries()) {
      b.classList.toggle("is-active", id === active);
    }
    const mode = strVal(node, "haze_mode", "one value per shot");
    const isMiddle = HAZE_MODES_MIDDLE.has(mode);
    customBadge.textContent = isMiddle ? "Middle haze" : "Custom";
    customBadge.style.display = active === "custom" ? "inline-flex" : "none";

    const showHint = isMiddle && !isPaintedMasksLinked(node);
    const prevHint = st.hasHint;
    st.hasHint = showHint;
    hintEl.style.display = showHint ? "block" : "none";
    if (prevHint !== showHint && st.domWidget) {
      st.lastWidgetH = measureWidgetHeight(node.size?.[0]);
      refitNode(node);
      scheduleRefit();
    }
  };

  const applyPreset = (preset) => {
    st.writing = true;
    try {
      for (const [name, val] of Object.entries(preset.values)) {
        const w = widgetByName(node, name);
        if (!w) continue;
        if (w.value !== val) {
          w.value = val;
          w.callback?.(val);
        }
      }
    } finally {
      st.writing = false;
    }
    syncPresets();
    node.setDirtyCanvas?.(true, true);
  };

  for (const preset of PRESETS) {
    const b = btnMap.get(preset.id);
    b.addEventListener("click", (e) => {
      e.stopPropagation();
      applyPreset(preset);
    });
  }

  const measureContentHeight = (width) => {
    const w = Number.isFinite(width) && width > 0 ? width : (node.size?.[0] || 340);
    const extraItems = [
      ...(st.hasHint ? [{ text: hintEl.textContent || "", note: true }] : []),
      ...(st.hasReadout ? visibleItems(readoutWrap) : []),
    ];
    const est = estimateWidgetHeight(
      visibleItems(presetRow),
      extraItems,
      w,
    ) - 2 * MARGIN;

    if (root.isConnected && root.clientWidth > 20) {
      const rr = root.getBoundingClientRect();
      const scale = rr.width > 0 ? rr.width / root.clientWidth : 1;
      if (scale > 0.05) {
        const pH = presetRow.getBoundingClientRect().height / scale;
        const hH = st.hasHint ? hintEl.getBoundingClientRect().height / scale : 0;
        const rH = st.hasReadout ? readoutWrap.getBoundingClientRect().height / scale : 0;
        const domH = Math.ceil(12 + pH + (hH > 0 ? 5 + hH : 0) + (rH > 0 ? 5 + rH : 0));
        if (Number.isFinite(domH) && domH > 0) {
          const settled = Math.abs(root.clientWidth - Math.max(80, w - 24)) <= 36;
          return Math.min(220, settled ? domH + 2 : Math.max(est, domH));
        }
      }
    }
    return Math.min(220, est);
  };

  const measureWidgetHeight = (width) => measureContentHeight(width) + 2 * MARGIN;

  const renderReport = (reportText) => {
    const parsed = parsePlateAirReport(reportText);
    readoutWrap.replaceChildren();
    const prevVisible = st.hasReadout;
    if (!parsed) {
      readoutWrap.style.display = "none";
      readoutWrap.title = "";
      st.hasReadout = false;
    } else if (parsed.kind === "warn") {
      const note = document.createElement("div");
      note.className = "mmx-air__note";
      note.textContent = `Not applied: ${parsed.reason}`;
      note.title = parsed.raw;
      readoutWrap.appendChild(note);
      readoutWrap.style.display = "flex";
      readoutWrap.title = parsed.raw;
      st.hasReadout = true;
    } else {
      for (const c of parsed.chips) {
        const chip = document.createElement("span");
        chip.className = "mmx-air__chip" + (c.warn ? " mmx-air__chip--warn" : "");
        if (c.title) chip.title = c.title;
        const kEl = document.createElement("span");
        kEl.className = "mmx-air__k";
        kEl.textContent = c.k;
        const vEl = document.createElement("span");
        vEl.className = "mmx-air__v";
        vEl.textContent = c.v;
        chip.append(kEl, vEl);
        readoutWrap.appendChild(chip);
      }
      readoutWrap.style.display = "flex";
      readoutWrap.title = parsed.raw;
      st.hasReadout = true;
    }
    if (prevVisible !== st.hasReadout || st.hasReadout) {
      st.lastWidgetH = measureWidgetHeight(node.size?.[0]);
      refitNode(node);
      scheduleRefit();
    }
  };

  const domWidget = node.addDOMWidget(WIDGET_NAME, "div", root, {
    serialize: false,
    hideOnZoom: false,
    margin: MARGIN,
    getMinHeight: () => measureWidgetHeight(node.size?.[0]),
  });
  if (domWidget) {
    domWidget.serialize = false;
    domWidget.computeSize = (width) => [
      Number.isFinite(width) && width > 0 ? width : (node.size?.[0] || 340),
      measureWidgetHeight(width),
    ];
  }
  st.domWidget = domWidget;
  st.measureWidgetHeight = measureWidgetHeight;
  st.scheduleRefit = scheduleRefit;
  st.lastWidgetH = measureWidgetHeight(node.size?.[0]);

  for (const name of AIR_WIDGETS) {
    const w = widgetByName(node, name);
    if (w && !w.__mmxAirHooked) {
      w.__mmxAirHooked = true;
      const orig = w.callback;
      w.callback = function (...args) {
        const r = orig?.apply(this, args);
        if (!st.writing) syncPresets();
        return r;
      };
    }
  }

  st.syncPresets = syncPresets;
  st.renderReport = renderReport;
  syncPresets();
  chainOnRemoved(node, () => {
    if (st.rafId && typeof cancelAnimationFrame !== "undefined") {
      cancelAnimationFrame(st.rafId);
      st.rafId = 0;
    }
    disposeState(node, ST_KEY);
  });
  return st;
}

app.registerExtension({
  name: "MiniMaxH3.PlateAirUI",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE) return;

    const origCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = origCreated?.apply(this, arguments);
      buildDom(this);
      return r;
    };

    const origCfg = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = origCfg?.apply(this, arguments);
      buildDom(this).syncPresets();
      return r;
    };

    const origExec = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (output) {
      const r = origExec?.apply(this, arguments);
      const st = buildDom(this);
      const rep = firstUiString(output, "text");
      if (rep != null) st.renderReport(rep);
      return r;
    };

    const origConn = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function () {
      const r = origConn?.apply(this, arguments);
      this[ST_KEY]?.syncPresets();
      return r;
    };

    const origResize = nodeType.prototype.onResize;
    nodeType.prototype.onResize = function () {
      const r = origResize?.apply(this, arguments);
      const st = this[ST_KEY];
      if (!st || vueNodesActive()) return r;
      const nextH = st.measureWidgetHeight(this.size?.[0]);
      if (nextH !== st.lastWidgetH) {
        st.lastWidgetH = nextH;
        st.scheduleRefit();
      }
      return r;
    };
  },
});
