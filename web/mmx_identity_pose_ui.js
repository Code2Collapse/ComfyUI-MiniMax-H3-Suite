/**
 * L9.450 #9 — Pose-Weighted Multi-Ref Identity UI on MiniMaxH3_IdentityFusion.
 *
 * Provides:
 *   - Per-picture angle tag picker (<Picture 1>..N: front, 3/4, +45, -45, profile, any, or custom deg)
 *     writing cleanly to `reference_angles`
 *   - Pose sharpness quick pills (15° Tight / 30° Balanced / 60° Soft)
 *   - Live per-frame yaw & dominant-picture preview strip parsed from `head_pose_json`
 *
 * License: Apache-2.0
 */
import {
  app,
  api,
  chainOnRemoved,
  disposeState,
  findNodeByExecId,
  parseJsonSafe,
  widgetByName,
} from "./shared.js";
import { mountPanel } from "./c2c_ui/index.js";

const NODE = "MiniMaxH3_IdentityFusion";
const ST_KEY = "_mmxIdPoseUI";
const STYLE_ID = "mmx-id-pose-ui-v2";
const ANGLE_TAGS = ["front", "3/4", "+45", "-45", "profile", "any"];
const PIC_RGB = ["225,29,72", "255,77,106", "56,189,248", "61,214,140", "245,158,11", "251,113,133"];

function ensureStyles() {
  if (typeof document === "undefined") return;
  document.getElementById("mmx-id-pose-ui-v1")?.remove();
  if (document.getElementById(STYLE_ID)) return;
  const s = document.createElement("style");
  s.id = STYLE_ID;
  s.textContent = `
.mmx-idp{display:flex;flex-direction:column;gap:5px;width:100%;height:100%;padding:6px 8px;box-sizing:border-box;
  border-radius:7px;background:color-mix(in srgb,var(--cu-sunken) 94%,var(--cu-ground));
  border:1px solid color-mix(in srgb,var(--cu-edge) 85%,transparent);
  font:500 11px/1.3 var(--cu-font-ui,system-ui,sans-serif);color:var(--cu-ink);overflow:auto}
.mmx-idp__row{display:flex;align-items:center;gap:4px;flex-wrap:wrap}
.mmx-idp__lbl{font:700 11px/1 var(--cu-font-mono,monospace);text-transform:uppercase;letter-spacing:.05em;color:var(--cu-ink-dim)}
.mmx-idp__sp{flex:1}
.mmx-idp__btn{padding:2px 6px;border-radius:4px;cursor:pointer;font:600 11px/1.25 var(--cu-font-mono,monospace);
  border:1px solid var(--cu-edge-strong);background:var(--cu-panel);color:var(--cu-ink-soft)}
.mmx-idp__btn:hover{border-color:var(--cu-accent);color:var(--cu-ink);background:rgba(225,29,72,.24)}
.mmx-idp__btn.is-active{border-color:var(--cu-accent-hi);background:var(--cu-accent);color:var(--cu-ink)}
.mmx-idp__pic{display:flex;align-items:center;gap:4px;padding:3px 5px;border-radius:5px;
  background:var(--cu-sunken);border:1px solid var(--cu-edge);flex-wrap:wrap}
.mmx-idp__dot{width:8px;height:8px;border-radius:50%;flex:none}
.mmx-idp__pname{font:700 11px var(--cu-font-mono,monospace);color:var(--cu-ink);min-width:44px}
.mmx-idp__strip{width:100%;height:42px;display:block;border-radius:5px;background:var(--cu-ground);border:1px solid var(--cu-edge)}
.mmx-idp__note{font:500 11px/1.25 var(--cu-font-mono,monospace);color:var(--cu-ink-dim)}
`;
  document.head.appendChild(s);
}

function tagToYaw(tag) {
  const s = String(tag || "").trim().toLowerCase();
  if (!s || s === "any") return null;
  if (s === "front") return 0;
  if (s === "3/4" || s === "three_quarter") return 45;
  if (s === "profile") return 90;
  const num = parseFloat(s.split(":")[0]);
  return Number.isFinite(num) ? num : null;
}

function parsePoseSeries(raw) {
  const parsed = parseJsonSafe(raw);
  if (!Array.isArray(parsed)) return [];
  return parsed.map((entry) => {
    if (entry == null) return null;
    if (typeof entry === "number" && Number.isFinite(entry)) return entry;
    if (Array.isArray(entry) && Number.isFinite(Number(entry[0]))) return Number(entry[0]);
    if (typeof entry === "object" && Number.isFinite(Number(entry.yaw))) return Number(entry.yaw);
    return null;
  });
}

function buildDom(node) {
  if (node[ST_KEY]) return node[ST_KEY];
  ensureStyles();

  const root = document.createElement("div");
  root.className = "mmx-idp";

  const hdr = document.createElement("div");
  hdr.className = "mmx-idp__row";
  const lbl = document.createElement("span");
  lbl.className = "mmx-idp__lbl";
  lbl.textContent = "Pose-Weighted Ref Angles (Exp)";
  const sp = document.createElement("span");
  sp.className = "mmx-idp__sp";
  const btnMinus = document.createElement("button");
  btnMinus.type = "button"; btnMinus.className = "mmx-idp__btn"; btnMinus.textContent = "− Pic";
  const btnPlus = document.createElement("button");
  btnPlus.type = "button"; btnPlus.className = "mmx-idp__btn"; btnPlus.textContent = "+ Pic";
  const btnClear = document.createElement("button");
  btnClear.type = "button"; btnClear.className = "mmx-idp__btn"; btnClear.textContent = "Off";
  btnClear.title = "Clear reference_angles (disables pose weighting)";
  hdr.append(lbl, sp, btnMinus, btnPlus, btnClear);

  const picList = document.createElement("div");
  picList.style.cssText = "display:flex;flex-direction:column;gap:4px";

  const sharpRow = document.createElement("div");
  sharpRow.className = "mmx-idp__row";
  const sLbl = document.createElement("span");
  sLbl.className = "mmx-idp__lbl";
  sLbl.textContent = "Sharpness";
  sharpRow.appendChild(sLbl);
  const sharpBtns = [];
  for (const [deg, txt] of [[15, "15° Tight"], [30, "30° Bal"], [60, "60° Soft"]]) {
    const b = document.createElement("button");
    b.type = "button"; b.className = "mmx-idp__btn"; b.textContent = txt; b.dataset.deg = String(deg);
    b.addEventListener("pointerdown", (e) => e.stopPropagation());
    b.addEventListener("click", (e) => {
      e.stopPropagation();
      const w = widgetByName(node, "pose_sharpness_deg");
      if (w) { w.value = deg; w.callback?.(deg); node.setDirtyCanvas?.(true, true); render(); }
    });
    sharpRow.appendChild(b);
    sharpBtns.push(b);
  }

  const canvas = document.createElement("canvas");
  canvas.className = "mmx-idp__strip";
  const note = document.createElement("div");
  note.className = "mmx-idp__note";

  root.append(hdr, picList, sharpRow, canvas, note);
  for (const el of [btnMinus, btnPlus, btnClear]) {
    el.addEventListener("pointerdown", (e) => e.stopPropagation());
  }

  const st = { root, tags: [], writing: false, panelWidget: null };
  node[ST_KEY] = st;

  const pull = () => {
    if (st.writing) return;
    const raw = String(widgetByName(node, "reference_angles")?.value || "").trim();
    st.tags = raw ? raw.split(",").map((t) => t.trim()).filter(Boolean) : [];
    render();
  };

  const push = () => {
    const w = widgetByName(node, "reference_angles");
    if (!w) return;
    st.writing = true;
    try {
      const next = st.tags.join(", ");
      if (w.value !== next) {
        w.value = next;
        w.callback?.(next);
        node.setDirtyCanvas?.(true, true);
      }
    } finally {
      st.writing = false;
    }
  };

  const drawStrip = () => {
    const rect = canvas.getBoundingClientRect();
    const W = Math.max(200, Math.round(rect.width || 300));
    const H = 42;
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, W, H);
    const yaws = parsePoseSeries(widgetByName(node, "head_pose_json")?.value || "");
    const refYaws = st.tags.map(tagToYaw);

    // Center 0° horizon line
    ctx.strokeStyle = "rgba(225, 29, 72,0.22)";
    ctx.beginPath(); ctx.moveTo(0, H / 2); ctx.lineTo(W, H / 2); ctx.stroke();

    if (!yaws.length) {
      ctx.fillStyle = "rgb(126, 118, 163)";
      ctx.font = "500 11px ui-monospace,monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(st.tags.length ? "Connect head_pose or paste head_pose_json for yaw strip" : "Click + Pic to enable pose-weighted refs", W / 2, H / 2);
      return;
    }

    const stepW = W / yaws.length;
    yaws.forEach((yaw, i) => {
      if (yaw == null) return;
      let best = -1, bestD = 1e9;
      refYaws.forEach((ry, ri) => {
        if (ry == null) return;
        const d = Math.min(Math.abs(yaw - ry), Math.abs(Math.abs(yaw) - Math.abs(ry)));
        if (d < bestD) { bestD = d; best = ri; }
      });
      if (best >= 0) {
        ctx.fillStyle = `rgba(${PIC_RGB[best % PIC_RGB.length]},0.22)`;
        ctx.fillRect(i * stepW, 0, Math.max(1, stepW), H);
      }
    });

    ctx.beginPath();
    let started = false;
    yaws.forEach((yaw, i) => {
      if (yaw == null) { started = false; return; }
      const x = (i + 0.5) * stepW;
      const y = H / 2 - Math.max(-1, Math.min(1, yaw / 90)) * (H / 2 - 4);
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "rgb(232, 227, 255)";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  };

  const render = () => {
    picList.innerHTML = "";
    st.tags.forEach((tag, idx) => {
      const row = document.createElement("div");
      row.className = "mmx-idp__pic";
      const dot = document.createElement("span");
      dot.className = "mmx-idp__dot";
      dot.style.background = `rgb(${PIC_RGB[idx % PIC_RGB.length]})`;
      const name = document.createElement("span");
      name.className = "mmx-idp__pname";
      name.textContent = `Pic ${idx + 1}`;
      row.append(dot, name);
      for (const opt of ANGLE_TAGS) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "mmx-idp__btn" + (tag.toLowerCase() === opt ? " is-active" : "");
        b.textContent = opt;
        b.addEventListener("pointerdown", (e) => e.stopPropagation());
        b.addEventListener("click", (e) => {
          e.stopPropagation();
          st.tags[idx] = opt;
          push();
          render();
        });
        row.appendChild(b);
      }
      picList.appendChild(row);
    });

    const curDeg = Number(widgetByName(node, "pose_sharpness_deg")?.value ?? 30);
    for (const b of sharpBtns) b.classList.toggle("is-active", Math.abs(Number(b.dataset.deg) - curDeg) < 1);
    note.textContent = st.tags.length
      ? `Active: ${st.tags.map((t, i) => `<Pic ${i + 1}>=${t}`).join(" · ")} · σ=${curDeg}°`
      : "Pose weighting OFF (empty reference_angles = bit-identical default)";
    drawStrip();
  };

  btnPlus.addEventListener("click", (e) => {
    e.stopPropagation();
    const defaults = ["front", "3/4", "profile", "-45", "+45", "any"];
    st.tags.push(defaults[st.tags.length % defaults.length]);
    push(); render();
  });
  btnMinus.addEventListener("click", (e) => {
    e.stopPropagation();
    if (!st.tags.length) return;
    st.tags.pop();
    push(); render();
  });
  btnClear.addEventListener("click", (e) => {
    e.stopPropagation();
    st.tags = [];
    push(); render();
  });

  for (const name of ["reference_angles", "head_pose_json", "pose_sharpness_deg"]) {
    const w = widgetByName(node, name);
    if (w && !w.__mmxIdpHooked) {
      w.__mmxIdpHooked = true;
      const orig = w.callback;
      w.callback = function (...args) {
        const r = orig?.apply(this, args);
        pull();
        return r;
      };
    }
  }

  const lipBadge = document.createElement("div");
  lipBadge.className = "mmx-idp__pic";
  lipBadge.style.cssText = "display:none;justify-content:space-between;border-color:rgba(225,29,72,.45);background:var(--cu-panel);";
  const lipTxt = document.createElement("span");
  lipTxt.className = "mmx-idp__note";
  lipTxt.style.color = "var(--cu-series-4)";
  lipBadge.appendChild(lipTxt);
  root.appendChild(lipBadge);

  st.lipBadge = lipBadge;
  st.lipTxt = lipTxt;
  st.pull = pull;
  st.panelWidget = mountPanel(node, "mmx_identity_pose_ui", root, { minHeight: 175, fill: true });
  st.panelWidget.onPanelResize = () => drawStrip();
  chainOnRemoved(node, () => disposeState(node, ST_KEY));
  pull();
  return st;
}

const LIP_QC_EVENT = "minimax_h3_lip_qc";

app.registerExtension({
  name: "MiniMaxH3.IdentityPoseUI",
  async setup() {
    api.addEventListener(LIP_QC_EVENT, ({ detail }) => {
      const node = findNodeByExecId(detail?.node_id);
      const st = node?.[ST_KEY];
      if (!st || !st.lipBadge || !st.lipTxt) return;
      const r = detail?.corr_r == null ? "n/a" : Number(detail.corr_r).toFixed(2);
      const boostVal = Number(detail?.mouth_cfg_boost ?? 0);
      const boostTag = detail?.boosted
        ? (boostVal > 0 ? ` · AUTO-BOOSTED (DS-CFG ${boostVal})` : " · DRIFT (DS-CFG 0 @ cfg 1)")
        : " · ON TRACK";
      st.lipTxt.textContent = `LIVE LIP QC @ ${detail?.step_pct ?? 0}% · corr r=${r}${boostTag}`;
      st.lipTxt.style.color = detail?.boosted ? "var(--cu-warn)" : "var(--cu-ok)";
      st.lipBadge.style.display = "flex";
    });
  },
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
      buildDom(this).pull();
      return r;
    };
  },
});
