/**
 * mmx_qc_gate_ui.js — L9.680 on-node QC Gate status and replacement-change chips.
 *
 * Reads the `h3.qc_report` JSON emitted in `ui.text[0]` by `MiniMaxH3_QCGate.execute`
 * (ba21dae) and renders compact Plate-Air-style readout chips (`QC`, `Checks`, `Change`,
 * `Plate`, `Mask`, `ID`) plus amber warning / crimson failure strips directly on the node.
 *
 * Starts hidden (0 px) before first execution so un-run nodes stay untouched.
 * Zero INPUT_TYPES mutation, serialize: false, zero hex literals, all fonts >= 11px,
 * zero setInterval.
 *
 * License: Apache-2.0
 */
import {
  app,
  chainOnRemoved,
  disposeState,
  firstUiString,
  setWidgetVisible,
  vueNodesActive,
  vueSyncNodeWidgets,
  vueFitNodeHeight,
} from "./shared.js";
import { ensureStyles as ensureCuStyles } from "./c2c_ui/theme.js";
import { fillVueRow } from "./c2c_ui/node_panel.js";
import { extractQcGatePayload } from "./mmx_h3_qc_core.js";

export { extractQcGatePayload };

const NODE = "MiniMaxH3_QCGate";
const ST_KEY = "_mmxQcGateUI";
const STYLE_ID = "mmx-qc-gate-ui-v1";
const WIDGET_NAME = "mmx_qc_gate_ui";
const MARGIN = 4;
const MAX_CHIPS = 6;

function ensureLocalStyles() {
  ensureCuStyles();
  if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
  const s = document.createElement("style");
  s.id = STYLE_ID;
  s.textContent = `
.mmx-qc{display:flex;flex-direction:column;gap:5px;width:100%;padding:5px 7px;box-sizing:border-box;
  border-radius:6px;background:var(--cu-sunken);border:1px solid var(--cu-edge);
  color:var(--cu-ink);font:500 11px/1.3 var(--cu-font-ui)}
.mmx-qc__chips{display:flex;flex:0 0 auto;align-items:center;gap:4px;flex-wrap:wrap}
.mmx-qc__chip{display:inline-flex;align-items:center;gap:4px;padding:1px 6px;border-radius:4px;
  border:1px solid var(--cu-edge);background:var(--cu-panel);font:500 11px/1.25 var(--cu-font-mono);
  font-variant-numeric:tabular-nums;white-space:nowrap}
.mmx-qc__k{color:var(--cu-ink-dim)}
.mmx-qc__v{color:var(--cu-ink);font-weight:600}
.mmx-qc__chip--ok{border-color:color-mix(in srgb,var(--cu-ok) 60%,var(--cu-edge));
  background:color-mix(in srgb,var(--cu-ok) 12%,var(--cu-panel))}
.mmx-qc__chip--ok .mmx-qc__v{color:var(--cu-ok)}
.mmx-qc__chip--warn{border-color:color-mix(in srgb,var(--cu-warn) 65%,var(--cu-edge));
  background:color-mix(in srgb,var(--cu-warn) 12%,var(--cu-panel))}
.mmx-qc__chip--warn .mmx-qc__v{color:var(--cu-warn)}
.mmx-qc__chip--bad{border-color:color-mix(in srgb,var(--cu-danger) 65%,var(--cu-edge));
  background:color-mix(in srgb,var(--cu-danger) 14%,var(--cu-panel))}
.mmx-qc__chip--bad .mmx-qc__v{color:var(--cu-danger)}
.mmx-qc__notes{display:flex;flex:0 0 auto;flex-direction:column;gap:4px}
.mmx-qc__note{padding:3px 6px;border-radius:4px;font:500 11px/1.35 var(--cu-font-ui);
  word-break:break-word}
.mmx-qc__note--warn{border-left:2px solid var(--cu-warn);
  background:color-mix(in srgb,var(--cu-warn) 12%,var(--cu-panel));color:var(--cu-warn)}
.mmx-qc__note--bad{border-left:2px solid var(--cu-danger);
  background:color-mix(in srgb,var(--cu-danger) 14%,var(--cu-panel));color:var(--cu-danger)}
`;
  document.head.appendChild(s);
}

function parseJson(raw) {
  if (raw && typeof raw === "object") return raw;
  if (typeof raw !== "string") return null;
  const s = raw.trim();
  if (!s) return null;
  try {
    return JSON.parse(s);
  } catch (_e) {
    return null;
  }
}

function fmt255(v) {
  return `${(Number(v) * 255).toFixed(1)}/255`;
}

function formatCheckFallback(c, limitKind) {
  const limit = limitKind === "min"
    ? (c.min ?? c.max ?? c.expected ?? null)
    : (c.max ?? c.min ?? c.expected ?? null);
  const valPart = c.value != null ? `: ${c.value}` : "";
  const limPart = limit != null ? ` (${limitKind} ${limit})` : "";
  return `${String(c.name || "check")}${valPart}${limPart}`;
}

/**
 * Parse a `MiniMaxH3_QCGate` JSON report into status, compact chips, and warning/failure notes.
 * Returns `{ status: "ok"|"warn"|"bad", chips, notes, summary }` or `null`.
 */
export function parseQcGateReport(reportText) {
  const rep = parseJson(reportText);
  if (!rep || typeof rep !== "object") return null;
  const checks = Array.isArray(rep.checks) ? rep.checks.filter((c) => c && typeof c === "object") : null;
  if (!checks || !checks.length) return null;

  const passed = checks.filter((c) => Boolean(c.ok)).length;
  const failed = checks.filter((c) => !c.ok);
  const warnings = checks.filter((c) => Boolean(c.ok) && Boolean(c.warning));

  const status = (failed.length > 0 || rep.verdict === "fail")
    ? "bad"
    : (warnings.length > 0 ? "warn" : "ok");
  const statusLabel = status === "bad" ? "FAIL" : status === "warn" ? "WARN" : "PASS";

  const chips = [];
  const chipped = new Set();
  const pushChip = (chip, checkObj = null) => {
    if (chips.length >= MAX_CHIPS) return;
    chips.push(chip);
    if (checkObj) chipped.add(checkObj);
  };

  pushChip({ k: "QC", v: statusLabel, tone: status });
  pushChip({
    k: "Checks",
    v: `${passed}/${checks.length}`,
    tone: failed.length ? "bad" : warnings.length ? "warn" : "neutral",
  });

  const changeCk = checks.find((c) => c.name === "the masked part was replaced");
  if (changeCk && Number.isFinite(Number(changeCk.value))) {
    const parts = [`mean ${fmt255(changeCk.value)}`];
    if (Number.isFinite(Number(changeCk.weakest))) parts.push(`weakest ${fmt255(changeCk.weakest)}`);
    if (Number.isFinite(Number(changeCk.min))) parts.push(`min ${fmt255(changeCk.min)}`);
    pushChip({
      k: "Change",
      v: fmt255(changeCk.value),
      tone: changeCk.warning ? "warn" : "ok",
      title: `Masked replacement change: ${parts.join(", ")}`,
    }, changeCk);
  }

  const plateCk = checks.find((c) => c.name === "keeps the plate outside the edit");
  if (plateCk && Number.isFinite(Number(plateCk.value))) {
    pushChip({
      k: "Plate",
      v: fmt255(plateCk.value),
      tone: !plateCk.ok ? "bad" : "neutral",
      title: `Outside-mask plate max diff: ${fmt255(plateCk.value)}`
        + (Number.isFinite(Number(plateCk.max)) ? ` (max ${fmt255(plateCk.max)})` : ""),
    }, plateCk);
  }

  const maskCk = checks.find((c) => c.name === "mask is steady");
  if (maskCk && (!maskCk.ok || maskCk.warning)) {
    const j = Array.isArray(maskCk.jumps) ? maskCk.jumps.length : 0;
    const d = Array.isArray(maskCk.dropouts) ? maskCk.dropouts.length : 0;
    pushChip({
      k: "Mask",
      v: `${j}j/${d}d`,
      tone: !maskCk.ok ? "bad" : "warn",
      title: `Mask stability: ${j} jump(s), ${d} dropout(s)`,
    }, maskCk);
  }

  const idCk = checks.find((c) => /identity/i.test(String(c.name || "")) && Number.isFinite(Number(c.value)));
  if (idCk) {
    pushChip({
      k: "ID",
      v: Number(idCk.value).toFixed(2),
      tone: !idCk.ok ? "bad" : "ok",
      title: `${String(idCk.name)}: ${Number(idCk.value).toFixed(3)}`,
    }, idCk);
  }

  for (const f of failed) {
    if (chipped.has(f) || chips.length >= MAX_CHIPS) continue;
    pushChip({
      k: String(f.name || "fail").slice(0, 14),
      v: f.value != null ? String(f.value) : "fail",
      tone: "bad",
      title: formatCheckFallback(f, "limit"),
    }, f);
  }

  const notes = [];
  for (const f of failed) {
    const text = (typeof f.message === "string" && f.message.trim())
      ? f.message.trim()
      : formatCheckFallback(f, "limit");
    notes.push({ tone: "bad", text });
  }
  for (const w of warnings) {
    const text = (typeof w.message === "string" && w.message.trim())
      ? w.message.trim()
      : formatCheckFallback(w, "min");
    notes.push({ tone: "warn", text });
  }

  return { status, chips, notes, summary: `${passed}/${checks.length}` };
}

export function estimateWrappedRows(items, availWidth, gap = 4) {
  if (!items || !items.length) return 0;
  const avail = Math.max(80, availWidth);
  let rows = 1;
  let x = 0;
  for (const item of items) {
    if (item.note) {
      const lines = Math.max(1, Math.ceil(((item.text || "").length * 6.3) / Math.max(80, avail - 14)));
      if (x > 0) {
        rows += 1;
        x = 0;
      }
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

export function estimateWidgetHeight(chipItems, noteItems, width) {
  const w = Number.isFinite(width) && width > 0 ? width : 340;
  const avail = Math.max(80, w - 36);
  const cRows = chipItems && chipItems.length ? Math.max(1, estimateWrappedRows(chipItems, avail)) : 0;
  let noteH = 0;
  if (noteItems && noteItems.length) {
    for (let i = 0; i < noteItems.length; i++) {
      const lines = Math.max(1, Math.ceil(((noteItems[i].text || "").length * 6.3) / Math.max(80, avail - 14)));
      noteH += lines * 15 + 6;
      if (i > 0) noteH += 4;
    }
  }
  const chipsH = cRows ? cRows * 20 + (cRows - 1) * 4 : 0;
  const gapH = chipsH > 0 && noteH > 0 ? 5 : 0;
  const contentH = 12 + chipsH + gapH + noteH;
  return Math.min(260, contentH) + 2 * MARGIN;
}

function visibleChipItems(el) {
  if (!el || el.style.display === "none") return [];
  const out = [];
  for (const ch of el.children) {
    if (ch.style.display === "none") continue;
    out.push({ text: ch.textContent || "", note: false });
  }
  return out;
}

function visibleNoteItems(el) {
  if (!el || el.style.display === "none") return [];
  const out = [];
  for (const ch of el.children) {
    if (ch.style.display === "none") continue;
    out.push({ text: ch.textContent || "", note: true });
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

/**
 * Reusable QC Gate chips + notes view (no DOM widget attached).
 * Used by `MiniMaxH3_QC` (`job: finished segment`).
 */
export function createQcGateView(_node, opts = {}) {
  ensureLocalStyles();
  const allowTextFallback = Boolean(opts.allowTextFallback);

  const root = document.createElement("div");
  root.className = "c2c-ui mmx-qc";
  root.addEventListener("pointerdown", (e) => e.stopPropagation());

  const chipsWrap = document.createElement("div");
  chipsWrap.className = "mmx-qc__chips";

  const notesWrap = document.createElement("div");
  notesWrap.className = "mmx-qc__notes";
  notesWrap.style.display = "none";

  root.append(chipsWrap, notesWrap);

  const renderReport = (reportText) => {
    const parsed = parseQcGateReport(reportText);
    chipsWrap.replaceChildren();
    notesWrap.replaceChildren();
    if (!parsed) {
      notesWrap.style.display = "none";
      return false;
    }
    for (const c of parsed.chips) {
      const chip = document.createElement("span");
      const toneCls = c.tone && c.tone !== "neutral" ? ` mmx-qc__chip--${c.tone}` : "";
      chip.className = `mmx-qc__chip${toneCls}`;
      if (c.title) chip.title = c.title;
      const kEl = document.createElement("span");
      kEl.className = "mmx-qc__k";
      kEl.textContent = c.k;
      const vEl = document.createElement("span");
      vEl.className = "mmx-qc__v";
      vEl.textContent = c.v;
      chip.append(kEl, vEl);
      chipsWrap.appendChild(chip);
    }
    if (parsed.notes.length) {
      for (const n of parsed.notes) {
        const note = document.createElement("div");
        note.className = `mmx-qc__note mmx-qc__note--${n.tone}`;
        note.textContent = n.text;
        note.title = n.text;
        notesWrap.appendChild(note);
      }
      notesWrap.style.display = "flex";
    } else {
      notesWrap.style.display = "none";
    }
    return true;
  };

  return {
    el: root,
    renderReport,
    update(output) {
      const raw = extractQcGatePayload(output, allowTextFallback);
      if (raw == null) return false;
      return renderReport(raw);
    },
    destroy() {
      root.remove();
    },
  };
}

function buildDom(node) {
  if (node[ST_KEY]) return node[ST_KEY];
  ensureLocalStyles();

  const root = document.createElement("div");
  root.className = "c2c-ui mmx-qc";
  fillVueRow(root);
  root.addEventListener("pointerdown", (e) => e.stopPropagation());

  const chipsWrap = document.createElement("div");
  chipsWrap.className = "mmx-qc__chips";

  const notesWrap = document.createElement("div");
  notesWrap.className = "mmx-qc__notes";
  notesWrap.style.display = "none";

  root.append(chipsWrap, notesWrap);

  const st = {
    node,
    root,
    chipsWrap,
    notesWrap,
    shown: null,
    hasNotes: false,
    lastWidgetH: 0,
    rafId: 0,
    domWidget: null,
  };
  node[ST_KEY] = st;

  const measureContentHeight = (width) => {
    if (!st.shown) return 0;
    const w = Number.isFinite(width) && width > 0 ? width : (node.size?.[0] || 340);
    const est = estimateWidgetHeight(
      visibleChipItems(chipsWrap),
      st.hasNotes ? visibleNoteItems(notesWrap) : [],
      w,
    ) - 2 * MARGIN;

    if (root.isConnected && root.clientWidth > 20) {
      const rr = root.getBoundingClientRect();
      const scale = rr.width > 0 ? rr.width / root.clientWidth : 1;
      if (scale > 0.05) {
        const cH = chipsWrap.getBoundingClientRect().height / scale;
        const nH = st.hasNotes ? notesWrap.getBoundingClientRect().height / scale : 0;
        const domH = Math.ceil(12 + cH + (nH > 0 ? 5 + nH : 0));
        if (Number.isFinite(domH) && domH > 0) {
          const settled = Math.abs(root.clientWidth - Math.max(80, w - 24)) <= 36;
          return Math.min(260, settled ? domH + 2 : Math.max(est, domH));
        }
      }
    }
    return Math.min(260, est);
  };

  const measureWidgetHeight = (width) => (st.shown ? measureContentHeight(width) + 2 * MARGIN : 0);

  const scheduleRefit = () => {
    if (typeof requestAnimationFrame === "undefined") {
      if (node.graph) refitNode(node);
      return;
    }
    if (st.rafId) cancelAnimationFrame(st.rafId);
    st.rafId = requestAnimationFrame(() => {
      st.rafId = 0;
      if (node.graph && st.shown) {
        st.lastWidgetH = measureWidgetHeight(node.size?.[0]);
        refitNode(node);
      }
    });
  };

  const setShown = (on) => {
    if (st.shown === on) return;
    const first = st.shown === null;
    st.shown = on;
    setWidgetVisible(st.domWidget, on);
    if (on && st.domWidget) {
      st.domWidget.computeSize = (width) => [
        Number.isFinite(width) && width > 0 ? width : (node.size?.[0] || 340),
        measureWidgetHeight(width),
      ];
    }
    if (!first) {
      st.lastWidgetH = measureWidgetHeight(node.size?.[0]);
      refitNode(node);
      if (on) scheduleRefit();
    }
  };

  const renderReport = (reportText) => {
    const parsed = parseQcGateReport(reportText);
    chipsWrap.replaceChildren();
    notesWrap.replaceChildren();
    if (!parsed) {
      notesWrap.style.display = "none";
      st.hasNotes = false;
      setShown(false);
      return;
    }
    for (const c of parsed.chips) {
      const chip = document.createElement("span");
      const toneCls = c.tone && c.tone !== "neutral" ? ` mmx-qc__chip--${c.tone}` : "";
      chip.className = `mmx-qc__chip${toneCls}`;
      if (c.title) chip.title = c.title;
      const kEl = document.createElement("span");
      kEl.className = "mmx-qc__k";
      kEl.textContent = c.k;
      const vEl = document.createElement("span");
      vEl.className = "mmx-qc__v";
      vEl.textContent = c.v;
      chip.append(kEl, vEl);
      chipsWrap.appendChild(chip);
    }
    if (parsed.notes.length) {
      for (const n of parsed.notes) {
        const note = document.createElement("div");
        note.className = `mmx-qc__note mmx-qc__note--${n.tone}`;
        note.textContent = n.text;
        note.title = n.text;
        notesWrap.appendChild(note);
      }
      notesWrap.style.display = "flex";
      st.hasNotes = true;
    } else {
      notesWrap.style.display = "none";
      st.hasNotes = false;
    }

    const wasShown = st.shown;
    setShown(true);
    if (wasShown) {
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
  st.renderReport = renderReport;

  setShown(false);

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
  name: "MiniMaxH3.QCGateUI",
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
      buildDom(this);
      return r;
    };

    const origExec = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (output) {
      const r = origExec?.apply(this, arguments);
      const st = buildDom(this);
      const rep = extractQcGatePayload(output, true);
      if (rep != null) st.renderReport(rep);
      return r;
    };

    const origResize = nodeType.prototype.onResize;
    nodeType.prototype.onResize = function () {
      const r = origResize?.apply(this, arguments);
      const st = this[ST_KEY];
      if (!st || !st.shown || vueNodesActive()) return r;
      const nextH = st.measureWidgetHeight(this.size?.[0]);
      if (nextH !== st.lastWidgetH) {
        st.lastWidgetH = nextH;
        st.scheduleRefit();
      }
      return r;
    };
  },
});
