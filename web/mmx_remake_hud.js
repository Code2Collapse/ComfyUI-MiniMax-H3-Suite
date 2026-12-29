/**
 * mmx_remake_hud.js — Live Bidirectional & 2-Stage Remake HUD (L9.524).
 *
 * Listens to PromptServer WebSocket event `mmx.remake.stage`:
 *   { node: str|null, stage: "conditioning"|"replace"|"join", pass: "backward"|"forward"|"seam_join", i: 1..3, n: 3 }
 *
 * Displays a compact Nightcall 3-stage pass indicator on MiniMaxH3_RemakeConditioning,
 * MiniMaxH3_RemakeReplace, and MiniMaxH3_BidirectionalJoin, plus a live 1-click guard warning
 * if `stage1_latent` is wired while `keyframe_mode === "bidirectional"`.
 *
 * License: Apache-2.0
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { isExecIdOf } from "./shared.js";

const EXT_NAME = "MiniMaxH3.RemakeHUD";
const STYLE_ID = "mmx-remake-hud-v1";
const TARGET_NODES = new Set([
    "MiniMaxH3_RemakeConditioning",
    "MiniMaxH3_RemakeReplace",
    "MiniMaxH3_BidirectionalJoin",
]);

const PASSES = [
    { key: "backward", label: "1 Backward ◀" },
    { key: "forward", label: "2 Forward ▶" },
    { key: "seam_join", label: "3 Seam Join ⇄" },
];

function ensureStyles() {
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = `
.mmx-remake-hud{display:flex;flex-direction:column;gap:5px;width:100%;padding:6px 8px;box-sizing:border-box;
  border-radius:7px;background:color-mix(in srgb,var(--cu-sunken) 92%,var(--cu-ground));
  border:1px solid color-mix(in srgb,var(--cu-edge) 75%,transparent);
  font:600 11px/1.25 var(--cu-font-mono,monospace);color:var(--cu-ink-soft)}
.mmx-remake-hud[hidden]{display:none}
.mmx-remake-hud__steps{display:grid;grid-template-columns:repeat(3,1fr);gap:4px}
.mmx-remake-hud__step{display:flex;align-items:center;justify-content:center;gap:4px;padding:3px 4px;border-radius:5px;
  border:1px solid color-mix(in srgb,var(--cu-edge) 70%,transparent);
  background:color-mix(in srgb,var(--cu-ground) 85%,transparent);
  color:var(--cu-ink-dim);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
  transition:border-color .15s,background .15s,color .15s,box-shadow .15s}
.mmx-remake-hud__step.is-active{color:var(--cu-on-accent);border-color:var(--c2c-node-stripe,var(--cu-danger));
  background:color-mix(in srgb,var(--c2c-node-stripe,var(--cu-danger)) 24%,var(--cu-ground));
  box-shadow:0 0 8px color-mix(in srgb,var(--c2c-node-stripe,var(--cu-danger)) 35%,transparent)}
.mmx-remake-hud__step.is-done{color:var(--cu-ok);border-color:rgba(61,214,140,.55);
  background:rgba(61,214,140,.12)}
.mmx-remake-hud__meta{display:flex;align-items:center;justify-content:space-between;gap:6px;
  font-size:11px;color:var(--cu-ink-dim)}
.mmx-remake-hud__warn{display:flex;align-items:center;justify-content:space-between;gap:6px;padding:4px 6px;
  border-radius:5px;border:1px solid rgba(255,59,92,.65);background:rgba(255,59,92,.14);color:var(--cu-ink);
  font:500 11px/1.3 var(--cu-font-ui,sans-serif)}
.mmx-remake-hud__warn[hidden]{display:none}
.mmx-remake-hud__fix{flex:none;padding:2px 7px;border-radius:4px;cursor:pointer;
  border:1px solid var(--cu-danger);background:rgba(255,59,92,.25);color:var(--cu-on-accent);font:600 11px var(--cu-font-ui,sans-serif)}
.mmx-remake-hud__fix:hover{background:var(--cu-danger)}
`;
    document.head.appendChild(s);
}

const LIVE_HUDS = new Set();

function mountRemakeHud(node) {
    if (node.__mmxRemakeHud) return;
    ensureStyles();

    const root = document.createElement("div");
    root.className = "mmx-remake-hud";

    const stepsRow = document.createElement("div");
    stepsRow.className = "mmx-remake-hud__steps";
    const stepEls = new Map();
    for (const p of PASSES) {
        const el = document.createElement("div");
        el.className = "mmx-remake-hud__step";
        el.textContent = p.label;
        stepsRow.appendChild(el);
        stepEls.set(p.key, el);
    }

    const metaRow = document.createElement("div");
    metaRow.className = "mmx-remake-hud__meta";
    const statusTxt = document.createElement("span");
    statusTxt.textContent = "Bidirectional ready (0/3)";
    const badgeTxt = document.createElement("span");
    badgeTxt.textContent = "L9.524";
    metaRow.append(statusTxt, badgeTxt);

    const warnRow = document.createElement("div");
    warnRow.className = "mmx-remake-hud__warn";
    warnRow.hidden = true;
    const warnMsg = document.createElement("span");
    warnMsg.textContent = "stage1_latent requires keyframe_mode = standard";
    const fixBtn = document.createElement("button");
    fixBtn.type = "button";
    fixBtn.className = "mmx-remake-hud__fix";
    fixBtn.textContent = "Switch to standard";
    fixBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
    fixBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const km = (node.widgets || []).find((w) => w?.name === "keyframe_mode");
        if (km) {
            km.value = "standard";
            km.callback?.("standard");
            node.setDirtyCanvas?.(true, true);
            syncVisibility();
        }
    });
    warnRow.append(warnMsg, fixBtn);

    root.append(stepsRow, metaRow, warnRow);

    const w = node.addDOMWidget("mmx_remake_hud", "div", root, { serialize: false, hideOnZoom: false });
    if (w) {
        w.serialize = false;
        if (w.options) w.options.serialize = false;
    }

    const isJoin = (node.comfyClass || node.type) === "MiniMaxH3_BidirectionalJoin";
    const getMode = () => {
        if (isJoin) return "bidirectional";
        return (node.widgets || []).find((x) => x?.name === "keyframe_mode")?.value || "standard";
    };
    const hasStage1Link = () => {
        const inp = (node.inputs || []).find((i) => i?.name === "stage1_latent");
        return !!(inp && inp.link != null);
    };

    const syncVisibility = () => {
        const mode = getMode();
        const conflict = mode === "bidirectional" && hasStage1Link();
        const show = mode === "bidirectional" || conflict;
        root.hidden = !show;
        warnRow.hidden = !conflict;
        if (w) {
            w.hidden = !show;
            if (w.options) w.options.hidden = !show;
            w.computeSize = show
                ? (width) => [Math.max(260, width || 280), conflict ? 84 : 54]
                : () => [0, -4];
        }
        node.setDirtyCanvas?.(true, true);
    };

    const setStage = (passKey, i, n) => {
        const order = ["backward", "forward", "seam_join"];
        const idx = order.indexOf(passKey);
        for (let k = 0; k < order.length; k++) {
            const el = stepEls.get(order[k]);
            if (!el) continue;
            el.classList.toggle("is-done", k < idx || (passKey === "seam_join" && k === idx));
            el.classList.toggle("is-active", k === idx && passKey !== "seam_join");
        }
        statusTxt.textContent = passKey === "seam_join"
            ? `Joined · ${i}/${n} complete`
            : `Pass ${i}/${n}: ${passKey}`;
        syncVisibility();
    };

    const reset = () => {
        for (const el of stepEls.values()) el.classList.remove("is-active", "is-done");
        statusTxt.textContent = "Bidirectional ready (0/3)";
    };

    const kmW = (node.widgets || []).find((x) => x?.name === "keyframe_mode");
    if (kmW) {
        const origCb = kmW.callback;
        kmW.callback = function (...args) {
            const r = origCb?.apply(this, args);
            syncVisibility();
            return r;
        };
    }
    const origConn = node.onConnectionsChange;
    node.onConnectionsChange = function (...args) {
        const r = origConn?.apply(this, args);
        syncVisibility();
        return r;
    };

    const hud = { node, setStage, reset, syncVisibility };
    node.__mmxRemakeHud = hud;
    LIVE_HUDS.add(hud);

    const origRemoved = node.onRemoved;
    node.onRemoved = function (...args) {
        LIVE_HUDS.delete(hud);
        return origRemoved?.apply(this, args);
    };
    syncVisibility();
}

let WS_WIRED = false;
function wireEvents() {
    if (WS_WIRED || !api?.addEventListener) return;
    WS_WIRED = true;
    api.addEventListener("mmx.remake.stage", (ev) => {
        const d = ev?.detail;
        if (!d || !d.pass) return;
        const hasNode = d.node != null && d.node !== "";
        for (const h of LIVE_HUDS) {
            if (!h.node?.graph) continue;
            const isJoin = (h.node.comfyClass || h.node.type) === "MiniMaxH3_BidirectionalJoin";
            if ((hasNode && isExecIdOf(h.node, d.node)) || (d.pass === "seam_join" && isJoin) || (!hasNode)) {
                h.setStage(d.pass, Number(d.i || 1), Number(d.n || 3));
            }
        }
    });
    api.addEventListener("execution_start", () => {
        for (const h of LIVE_HUDS) h.reset();
    });
}

if (!(app.extensions || []).some((e) => e?.name === EXT_NAME)) {
    app.registerExtension({
        name: EXT_NAME,
        setup() { wireEvents(); },
        nodeCreated(node) {
            const cls = node?.comfyClass || node?.type;
            if (!cls || !TARGET_NODES.has(cls)) return;
            wireEvents();
            setTimeout(() => {
                if (node.graph || node.widgets) mountRemakeHud(node);
            }, 30);
        },
    });
}
