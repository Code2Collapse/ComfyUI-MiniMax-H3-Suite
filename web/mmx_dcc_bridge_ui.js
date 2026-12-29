/**
 * L9.413 item 6 — Interactive H3 DCC Bridge HUD (MiniMaxH3_DCCBridge).
 *
 * Zero backend changes required — drives existing EXR/AOV/NaN widgets directly:
 *   - 1-click DCC presets (Blender Cycles, Houdini Karma, Maya/Arnold, Nuke)
 *   - 1-click AOV pass quick-pick chips (flat RGB, <root>, beauty, diffuse, specular, depth, N, motion, crypto)
 *   - Live EXR sequence path validator with 1-click %04d / #### -> * glob converter
 *   - Live telemetry summary + decoded report viewer when onExecuted sends mmx_dcc_report / text
 *
 * License: Apache-2.0
 */
import {
  app,
  bindExecutionLifecycle,
  chainOnRemoved,
  disposeState,
  firstUiString,
  widgetByName,
} from "./shared.js";
import { mountPanel } from "./c2c_ui/index.js";

const NODE = "MiniMaxH3_DCCBridge";
const ST_KEY = "_mmxDccBridge";
const STYLE_ID = "mmx-dcc-bridge-v1";

const DCC_PRESETS = [
  { id: "blender", label: "Blender", aov: "ViewLayer.Combined", nan: "zero", hint: "Blender Cycles/EEVEE multilayer EXR" },
  { id: "houdini", label: "Houdini", aov: "beauty", nan: "zero", hint: "Houdini Karma / Mantra AOVs" },
  { id: "maya", label: "Maya/Arnold", aov: "RGBA", nan: "zero", hint: "Arnold RGBA / diffuse / N / Z" },
  { id: "nuke", label: "Nuke", aov: "<root>", nan: "error", hint: "Nuke Write EXR (strict NaN gate)" },
];

const AOV_CHIPS = [
  { label: "flat RGB", value: "" },
  { label: "<root>", value: "<root>" },
  { label: "beauty", value: "beauty" },
  { label: "diffuse", value: "diffuse" },
  { label: "specular", value: "specular" },
  { label: "depth", value: "depth" },
  { label: "N", value: "N" },
  { label: "motion", value: "motion" },
  { label: "emission", value: "emission" },
  { label: "crypto", value: "crypto_object" },
];

function ensureStyles() {
  if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
  const s = document.createElement("style");
  s.id = STYLE_ID;
  s.textContent = `
.mmx-dcc{display:flex;flex-direction:column;gap:6px;width:100%;height:100%;padding:6px 8px;box-sizing:border-box;
  border-radius:7px;background:color-mix(in srgb,var(--cu-sunken) 94%,var(--cu-ground));
  border:1px solid color-mix(in srgb,var(--cu-edge) 80%,transparent);
  font:500 11px/1.3 var(--cu-font-ui,system-ui,sans-serif);color:var(--cu-ink);overflow:auto}
.mmx-dcc__sec{display:flex;flex-direction:column;gap:3px}
.mmx-dcc__lbl{font:700 11px/1 var(--cu-font-mono,monospace);letter-spacing:.06em;text-transform:uppercase;
  color:var(--cu-ink-dim)}
.mmx-dcc__row{display:flex;align-items:center;gap:4px;flex-wrap:wrap}
.mmx-dcc__chip{padding:2px 6px;border-radius:4px;cursor:pointer;font:600 11px/1.25 var(--cu-font-mono,monospace);
  border:1px solid color-mix(in srgb,var(--cu-edge) 85%,transparent);
  background:color-mix(in srgb,var(--cu-ground) 88%,transparent);color:var(--cu-ink-soft)}
.mmx-dcc__chip:hover{border-color:var(--cu-accent);color:var(--cu-on-accent);background:rgba(225, 29, 72,.18)}
.mmx-dcc__chip.is-active{border-color:var(--cu-danger);background:rgba(255,42,85,.22);color:var(--cu-on-accent)}
.mmx-dcc__path{display:flex;align-items:center;gap:6px;padding:4px 6px;border-radius:5px;
  background:var(--cu-ground);border:1px solid var(--cu-edge);font:500 11px/1.3 var(--cu-font-mono,monospace)}
.mmx-dcc__pill{flex:none;padding:1px 5px;border-radius:3px;font:700 11px/1.2 var(--cu-font-mono,monospace);
  text-transform:uppercase;border:1px solid rgba(225, 29, 72,.5);background:rgba(225, 29, 72,.16);color:var(--cu-series-4)}
.mmx-dcc__pill--warn{border-color:rgba(255,42,85,.65);background:rgba(255,42,85,.18);color:var(--cu-series-4)}
.mmx-dcc__pill--ok{border-color:rgba(61,214,140,.55);background:rgba(61,214,140,.14);color:var(--cu-ok)}
.mmx-dcc__txt{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--cu-ink-soft)}
.mmx-dcc__fix{flex:none;padding:1px 6px;border-radius:3px;cursor:pointer;font:600 11px var(--cu-font-ui,sans-serif);
  border:1px solid var(--cu-danger);background:rgba(255,42,85,.22);color:var(--cu-on-accent)}
.mmx-dcc__fix:hover{background:var(--cu-danger)}
.mmx-dcc__report{font:500 11px/1.35 var(--cu-font-mono,monospace);color:var(--cu-ink-soft);
  padding:4px 6px;border-radius:4px;background:rgba(225, 29, 72,.06);border:1px solid rgba(225, 29, 72,.18);
  white-space:pre-wrap;word-break:break-word}
`;
  document.head.appendChild(s);
}

function classifySequencePath(raw) {
  const s = String(raw || "").trim();
  if (!s) return { kind: "empty", pill: "EMPTY", cls: "warn", detail: "Set folder, glob (*.exr), or single EXR" };
  if (/%0?\d*d|#{2,}/i.test(s)) {
    return { kind: "printf", pill: "PATTERN", cls: "warn", detail: "Use glob (*) instead of %04d / ####", canFix: true };
  }
  if (/[*?[\]]/.test(s)) return { kind: "glob", pill: "GLOB", cls: "ok", detail: s };
  if (/\.(exr|sxr)$/i.test(s)) return { kind: "file", pill: "1 EXR", cls: "ok", detail: s };
  return { kind: "dir", pill: "FOLDER", cls: "ok", detail: s };
}

function setW(node, name, val) {
  const w = widgetByName(node, name);
  if (!w) return;
  w.value = val;
  w.callback?.(val);
  node.setDirtyCanvas?.(true, true);
}

function buildDom(node) {
  if (node[ST_KEY]) return node[ST_KEY];
  ensureStyles();

  const root = document.createElement("div");
  root.className = "mmx-dcc";

  // 1. DCC pipeline presets
  const secDcc = document.createElement("div");
  secDcc.className = "mmx-dcc__sec";
  const lblDcc = document.createElement("span");
  lblDcc.className = "mmx-dcc__lbl";
  lblDcc.textContent = "DCC Preset";
  const rowDcc = document.createElement("div");
  rowDcc.className = "mmx-dcc__row";
  for (const p of DCC_PRESETS) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "mmx-dcc__chip";
    b.textContent = p.label;
    b.title = p.hint;
    b.addEventListener("pointerdown", (e) => e.stopPropagation());
    b.addEventListener("click", (e) => {
      e.stopPropagation();
      setW(node, "aov_layer", p.aov);
      setW(node, "nan_policy", p.nan);
      refresh();
    });
    rowDcc.appendChild(b);
  }
  secDcc.append(lblDcc, rowDcc);

  // 2. AOV quick-pick chips
  const secAov = document.createElement("div");
  secAov.className = "mmx-dcc__sec";
  const lblAov = document.createElement("span");
  lblAov.className = "mmx-dcc__lbl";
  lblAov.textContent = "AOV Layer Quick-Pick";
  const rowAov = document.createElement("div");
  rowAov.className = "mmx-dcc__row";
  const aovBtns = [];
  for (const chip of AOV_CHIPS) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "mmx-dcc__chip";
    b.textContent = chip.label;
    b.dataset.val = chip.value;
    b.addEventListener("pointerdown", (e) => e.stopPropagation());
    b.addEventListener("click", (e) => {
      e.stopPropagation();
      setW(node, "aov_layer", chip.value);
      refresh();
    });
    rowAov.appendChild(b);
    aovBtns.push(b);
  }
  secAov.append(lblAov, rowAov);

  // 3. Sequence path status bar + printf->glob 1-click fix
  const pathBar = document.createElement("div");
  pathBar.className = "mmx-dcc__path";
  const pathPill = document.createElement("span");
  pathPill.className = "mmx-dcc__pill";
  const pathTxt = document.createElement("span");
  pathTxt.className = "mmx-dcc__txt";
  const fixBtn = document.createElement("button");
  fixBtn.type = "button";
  fixBtn.className = "mmx-dcc__fix";
  fixBtn.textContent = "To * glob";
  fixBtn.hidden = true;
  fixBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
  fixBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const cur = String(widgetByName(node, "exr_sequence")?.value || "");
    const fixed = cur.replace(/%0?\d*d|#{2,}/gi, "*");
    setW(node, "exr_sequence", fixed);
    refresh();
  });
  pathBar.append(pathPill, pathTxt, fixBtn);

  // 4. Live config / execution telemetry
  const reportEl = document.createElement("div");
  reportEl.className = "mmx-dcc__report";

  root.append(secDcc, secAov, pathBar, reportEl);

  const st = {
    root,
    lastReport: "",
    apiOff: [],
    panelWidget: null,
  };
  node[ST_KEY] = st;

  const refresh = () => {
    const seq = String(widgetByName(node, "exr_sequence")?.value || "");
    const aov = String(widgetByName(node, "aov_layer")?.value || "").trim();
    const sim = String(widgetByName(node, "sim_type")?.value || "fluid");
    const mode = String(widgetByName(node, "interaction_mode")?.value || "fully_preserved");
    const fps = Number(widgetByName(node, "fps")?.value ?? 24);
    const sub = Number(widgetByName(node, "subimage")?.value ?? 0);
    const nan = String(widgetByName(node, "nan_policy")?.value || "keep");

    const cls = classifySequencePath(seq);
    pathPill.textContent = cls.pill;
    pathPill.className = "mmx-dcc__pill mmx-dcc__pill--" + cls.cls;
    pathTxt.textContent = cls.detail;
    pathTxt.title = seq || cls.detail;
    fixBtn.hidden = !cls.canFix;

    for (const b of aovBtns) {
      b.classList.toggle("is-active", (b.dataset.val || "").toLowerCase() === aov.toLowerCase());
    }

    const cfgLine = `${sim} · ${mode} · ${fps.toFixed(2)} fps · AOV=${aov || "flat RGB"} · part=${sub} · NaN=${nan}`;
    reportEl.textContent = st.lastReport ? `${st.lastReport}\n${cfgLine}` : cfgLine;
  };

  for (const name of ["exr_sequence", "aov_layer", "sim_type", "interaction_mode", "fps", "subimage", "nan_policy"]) {
    const w = widgetByName(node, name);
    if (w && !w.__mmxDccHooked) {
      w.__mmxDccHooked = true;
      const orig = w.callback;
      w.callback = function (...args) {
        const r = orig?.apply(this, args);
        refresh();
        return r;
      };
    }
  }

  st.refresh = refresh;
  st.panelWidget = mountPanel(node, "mmx_dcc_bridge_hud", root, { minHeight: 195, fill: true });
  st.apiOff.push(bindExecutionLifecycle(node, st, {
    onStart: () => {
      pathPill.textContent = "LOADING";
      pathPill.className = "mmx-dcc__pill";
    },
    onAbort: (msg) => {
      pathPill.textContent = "ERROR";
      pathPill.className = "mmx-dcc__pill mmx-dcc__pill--warn";
      if (msg) reportEl.textContent = msg;
    },
  }));
  chainOnRemoved(node, () => disposeState(node, ST_KEY));
  refresh();
  return st;
}

app.registerExtension({
  name: "MiniMaxH3.DCCBridgeHUD",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE) return;
    const origCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = origCreated?.apply(this, arguments);
      buildDom(this);
      if ((this.size?.[0] || 0) < 380) this.size[0] = 380;
      return r;
    };
    const origCfg = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = origCfg?.apply(this, arguments);
      buildDom(this).refresh();
      return r;
    };
    const origExec = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (output) {
      const r = origExec?.apply(this, arguments);
      const st = buildDom(this);
      const rep = firstUiString(output, "mmx_dcc_report") || firstUiString(output, "text");
      if (rep) {
        st.lastReport = rep;
        st.refresh();
      }
      return r;
    };
  },
});
