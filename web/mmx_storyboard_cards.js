/**
 * L9.413 item 3 — Interactive Storyboard / Shot-Card Editor on ScriptSplit, MultishotSampler & Director.
 *
 * Zero backend changes required — reads & writes existing widgets non-destructively:
 *   - MiniMaxH3_ScriptSplit / MiniMaxH3_MultishotSampler: edits `script` (--- or JSON prompts) + `shot_count`
 *   - MiniMaxH3_Director / MiniMaxH3_DirectorAllInOne: edits `timeline_data.segments` (`start`, `length`, `prompt`)
 *     while preserving every other timeline_data field (images, audio, video, retake, refMode).
 *
 * Features: reorderable shot cards, + Add / Duplicate / Delete, live word count & H3 17k+5 frame badge,
 * auto-chain timing on Director, full state survival across save/load & subgraphs.
 *
 * License: Apache-2.0
 */
import {
  app,
  chainOnRemoved,
  disposeState,
  parseJsonSafe,
  widgetByName,
} from "./shared.js";
import { mountPanel } from "./c2c_ui/index.js";

const SCRIPT_NODES = new Set(["MiniMaxH3_ScriptSplit", "MiniMaxH3_MultishotSampler"]);
const DIRECTOR_NODES = new Set(["MiniMaxH3_Director", "MiniMaxH3_DirectorAllInOne", "MiniMaxH3_DirectorUnified"]);
const UNIFIED_STORYBOARD_JOBS = new Set(["timeline to sampler", "finished video (all-in-one)"]);
const ST_KEY = "_mmxShotCards";
const STYLE_ID = "mmx-shot-cards-v1";

function ensureStyles() {
  if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
  const s = document.createElement("style");
  s.id = STYLE_ID;
  s.textContent = `
.mmx-sc{display:flex;flex-direction:column;gap:6px;width:100%;height:100%;padding:6px 8px;box-sizing:border-box;
  border-radius:7px;background:color-mix(in srgb,var(--cu-sunken) 94%,var(--cu-ground));
  border:1px solid color-mix(in srgb,var(--cu-edge) 80%,transparent);
  font:500 11px/1.3 var(--cu-font-ui,system-ui,sans-serif);color:var(--cu-ink);overflow:hidden}
.mmx-sc__head{display:flex;align-items:center;gap:5px;flex-wrap:wrap;flex:none}
.mmx-sc__badge{padding:2px 6px;border-radius:4px;font:700 11px/1.2 var(--cu-font-mono,monospace);
  border:1px solid rgba(225, 29, 72,.5);background:rgba(225, 29, 72,.15);color:var(--cu-series-4)}
.mmx-sc__meta{font:500 11px/1.2 var(--cu-font-mono,monospace);color:var(--cu-ink-dim)}
.mmx-sc__sp{flex:1}
.mmx-sc__btn{padding:2px 7px;border-radius:4px;cursor:pointer;font:600 11px/1.3 var(--cu-font-ui,sans-serif);
  border:1px solid color-mix(in srgb,var(--cu-edge) 90%,transparent);
  background:color-mix(in srgb,var(--cu-raised) 90%,transparent);color:var(--cu-ink)}
.mmx-sc__btn:hover{border-color:var(--cu-accent);background:rgba(225, 29, 72,.22)}
.mmx-sc__btn--add{border-color:rgba(255,42,85,.6);background:rgba(255,42,85,.18);color:var(--cu-ink)}
.mmx-sc__btn--add:hover{background:var(--cu-danger);color:var(--cu-on-accent)}
.mmx-sc__list{display:flex;flex-direction:column;gap:5px;flex:1;min-height:0;overflow-y:auto;padding-right:2px}
.mmx-sc__card{display:flex;flex-direction:column;gap:4px;padding:6px 7px;border-radius:6px;
  background:color-mix(in srgb,var(--cu-ground) 90%,transparent);
  border:1px solid color-mix(in srgb,var(--cu-edge) 85%,transparent)}
.mmx-sc__card:focus-within{border-color:var(--cu-accent);box-shadow:0 0 0 1px rgba(225, 29, 72,.28)}
.mmx-sc__row{display:flex;align-items:center;gap:4px}
.mmx-sc__idx{font:700 11px/1 var(--cu-font-mono,monospace);padding:2px 5px;border-radius:3px;
  background:rgba(255,42,85,.18);color:var(--cu-series-4);border:1px solid rgba(255,42,85,.45)}
.mmx-sc__tc{font:600 11px/1 var(--cu-font-mono,monospace);color:var(--cu-ink-soft)}
.mmx-sc__len{width:46px;padding:1px 4px;border-radius:3px;background:var(--cu-sunken);border:1px solid var(--cu-edge-strong);
  color:var(--cu-ink);font:600 11px var(--cu-font-mono,monospace);text-align:right}
.mmx-sc__icon{padding:1px 5px;border-radius:3px;cursor:pointer;font:700 11px/1.2 monospace;
  border:1px solid rgba(120,110,165,.35);background:transparent;color:var(--cu-ink-soft)}
.mmx-sc__icon:hover{border-color:var(--cu-accent);color:var(--cu-on-accent);background:rgba(225, 29, 72,.2)}
.mmx-sc__icon--del:hover{border-color:var(--cu-danger);background:rgba(255,42,85,.25);color:var(--cu-ink)}
.mmx-sc__ta{width:100%;min-height:42px;max-height:110px;resize:vertical;box-sizing:border-box;
  padding:4px 6px;border-radius:4px;background:var(--cu-ground);border:1px solid var(--cu-edge);color:var(--cu-ink);
  font:400 11px/1.35 var(--cu-font-ui,sans-serif)}
.mmx-sc__ta:focus{outline:none;border-color:var(--cu-accent)}
`;
  document.head.appendChild(s);
}

function snapH3Frames(sec, fps = 24) {
  const raw = Math.max(5, Math.round(Number(sec || 5) * fps));
  const k = Math.max(0, Math.round((raw - 5) / 17));
  return 17 * k + 5;
}

function parseScriptShots(raw) {
  const text = String(raw ?? "").trim();
  if (!text) return { format: "sep", shots: [{ prompt: "" }] };
  if (text.startsWith("{") || text.startsWith("[")) {
    const j = parseJsonSafe(text);
    if (Array.isArray(j)) {
      return { format: "json_arr", shots: j.map((p) => ({ prompt: String(p ?? "") })) };
    }
    if (j && Array.isArray(j.prompts)) {
      return { format: "json_obj", extra: j, shots: j.prompts.map((p) => ({ prompt: String(p ?? "") })) };
    }
  }
  const parts = text.split(/\r?\n\s*---\s*\r?\n/).map((s) => s.trim());
  return { format: "sep", shots: (parts.length ? parts : [""]).map((p) => ({ prompt: p })) };
}

function serializeScriptShots(parsed) {
  const prompts = parsed.shots.map((s) => String(s.prompt ?? "").trim());
  if (parsed.format === "json_arr") return JSON.stringify(prompts, null, 2);
  if (parsed.format === "json_obj") return JSON.stringify({ ...(parsed.extra || {}), prompts }, null, 2);
  return prompts.join("\n---\n");
}

function parseDirectorSegments(raw) {
  const obj = parseJsonSafe(raw) || {};
  const segs = Array.isArray(obj.segments) ? obj.segments : [];
  return {
    rootObj: obj,
    shots: segs.map((s, idx) => ({
      ...s,
      start: Number.isFinite(Number(s?.start)) ? Number(s.start) : idx * 2.5,
      length: Number.isFinite(Number(s?.length)) && Number(s.length) > 0 ? Number(s.length) : 2.5,
      prompt: String(s?.prompt ?? ""),
    })),
  };
}

function serializeDirectorSegments(parsed) {
  const next = { ...(parsed.rootObj || {}), segments: parsed.shots };
  return JSON.stringify(next);
}

function buildDom(node) {
  if (node[ST_KEY]) return node[ST_KEY];
  ensureStyles();

  const nodeType = node.comfyClass || node.type || "";
  const isDirector = DIRECTOR_NODES.has(nodeType);

  const root = document.createElement("div");
  root.className = "mmx-sc";

  const head = document.createElement("div");
  head.className = "mmx-sc__head";
  const badge = document.createElement("span");
  badge.className = "mmx-sc__badge";
  const meta = document.createElement("span");
  meta.className = "mmx-sc__meta";
  const sp = document.createElement("span");
  sp.className = "mmx-sc__sp";

  const btnChain = document.createElement("button");
  btnChain.type = "button";
  btnChain.className = "mmx-sc__btn";
  btnChain.textContent = isDirector ? "Chain" : "Sync #";
  btnChain.title = isDirector
    ? "Pack segment start times back-to-back from 0.0s"
    : "Set shot_count widget to match current card count (or 0 = auto)";

  const btnAdd = document.createElement("button");
  btnAdd.type = "button";
  btnAdd.className = "mmx-sc__btn mmx-sc__btn--add";
  btnAdd.textContent = "+ Shot";

  head.append(badge, meta, sp, btnChain, btnAdd);

  const list = document.createElement("div");
  list.className = "mmx-sc__list";
  root.append(head, list);

  for (const el of [btnChain, btnAdd]) {
    el.addEventListener("pointerdown", (e) => e.stopPropagation());
  }

  const st = {
    root,
    isDirector,
    parsed: isDirector ? { rootObj: {}, shots: [] } : { format: "sep", shots: [] },
    writing: false,
    panelWidget: null,
  };
  node[ST_KEY] = st;

  const targetWidget = () => widgetByName(node, isDirector ? "timeline_data" : "script")
    || (node.comfyClass === "MiniMaxH3_DirectorUnified" ? widgetByName(node, "job.timeline_data") : null);

  const pullFromWidget = () => {
    if (st.writing) return;
    const w = targetWidget();
    const raw = w?.value ?? "";
    st.parsed = isDirector ? parseDirectorSegments(raw) : parseScriptShots(raw);
    render();
  };

  const pushToWidget = () => {
    const w = targetWidget();
    if (!w) return;
    st.writing = true;
    try {
      const next = isDirector ? serializeDirectorSegments(st.parsed) : serializeScriptShots(st.parsed);
      if (w.value !== next) {
        w.value = next;
        w.callback?.(next);
        node.setDirtyCanvas?.(true, true);
      }
    } finally {
      st.writing = false;
    }
  };

  const render = () => {
    const shots = st.parsed.shots || [];
    const secPer = Number(widgetByName(node, "seconds_per_shot")?.value ?? 5.0);
    badge.textContent = `${shots.length} SHOT${shots.length === 1 ? "" : "S"}`;
    if (isDirector) {
      const totalSec = shots.reduce((acc, s) => Math.max(acc, Number(s.start || 0) + Number(s.length || 0)), 0);
      meta.textContent = `${totalSec.toFixed(1)}s · H3 ${snapH3Frames(totalSec || 5)}f`;
    } else if (widgetByName(node, "seconds_per_shot")) {
      const fpsFrames = snapH3Frames(secPer);
      meta.textContent = `${secPer.toFixed(1)}s/shot · ${fpsFrames}f (17k+5)`;
    } else {
      meta.textContent = st.parsed.format === "sep" ? "--- mode" : "JSON mode";
    }

    list.innerHTML = "";
    shots.forEach((shot, i) => {
      const card = document.createElement("div");
      card.className = "mmx-sc__card";

      const row = document.createElement("div");
      row.className = "mmx-sc__row";

      const idx = document.createElement("span");
      idx.className = "mmx-sc__idx";
      idx.textContent = `S${String(i + 1).padStart(2, "0")}`;
      row.appendChild(idx);

      if (isDirector) {
        const tc = document.createElement("span");
        tc.className = "mmx-sc__tc";
        const s0 = Number(shot.start || 0);
        const ln = Number(shot.length || 2.5);
        tc.textContent = `${s0.toFixed(1)}s–${(s0 + ln).toFixed(1)}s`;
        const lenInp = document.createElement("input");
        lenInp.type = "number";
        lenInp.step = "0.25";
        lenInp.min = "0.25";
        lenInp.max = "30";
        lenInp.className = "mmx-sc__len";
        lenInp.value = String(ln);
        lenInp.title = "Shot length in seconds";
        lenInp.addEventListener("pointerdown", (e) => e.stopPropagation());
        lenInp.addEventListener("change", () => {
          const v = Math.max(0.25, Number(lenInp.value) || 2.5);
          shot.length = v;
          pushToWidget();
          render();
        });
        row.append(tc, lenInp);
      } else {
        const wc = document.createElement("span");
        wc.className = "mmx-sc__tc";
        const words = String(shot.prompt || "").trim().split(/\s+/).filter(Boolean).length;
        wc.textContent = `${words}w`;
        row.appendChild(wc);
      }

      const rSp = document.createElement("span");
      rSp.className = "mmx-sc__sp";
      row.appendChild(rSp);

      const mkBtn = (txt, title, cls, fn) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "mmx-sc__icon" + (cls ? " " + cls : "");
        b.textContent = txt;
        b.title = title;
        b.addEventListener("pointerdown", (e) => e.stopPropagation());
        b.addEventListener("click", (e) => { e.stopPropagation(); fn(); });
        return b;
      };

      row.append(
        mkBtn("▲", "Move up", "", () => {
          if (i === 0) return;
          [shots[i - 1], shots[i]] = [shots[i], shots[i - 1]];
          pushToWidget(); render();
        }),
        mkBtn("▼", "Move down", "", () => {
          if (i >= shots.length - 1) return;
          [shots[i + 1], shots[i]] = [shots[i], shots[i + 1]];
          pushToWidget(); render();
        }),
        mkBtn("⧉", "Duplicate shot", "", () => {
          const clone = { ...shot };
          if (isDirector) clone.start = Number(shot.start || 0) + Number(shot.length || 2.5);
          shots.splice(i + 1, 0, clone);
          pushToWidget(); render();
        }),
        mkBtn("×", "Delete shot", "mmx-sc__icon--del", () => {
          if (shots.length <= 1 && !isDirector) return;
          shots.splice(i, 1);
          pushToWidget(); render();
        }),
      );

      const ta = document.createElement("textarea");
      ta.className = "mmx-sc__ta";
      ta.value = String(shot.prompt ?? "");
      ta.placeholder = `Shot ${i + 1} visual action, camera move, lighting...`;
      ta.addEventListener("pointerdown", (e) => e.stopPropagation());
      ta.addEventListener("keydown", (e) => e.stopPropagation());
      ta.addEventListener("input", () => {
        shot.prompt = ta.value;
        pushToWidget();
        if (!isDirector) {
          const words = ta.value.trim().split(/\s+/).filter(Boolean).length;
          const tc = row.querySelector(".mmx-sc__tc");
          if (tc) tc.textContent = `${words}w`;
        }
      });

      card.append(row, ta);
      list.appendChild(card);
    });
  };

  btnAdd.addEventListener("click", (e) => {
    e.stopPropagation();
    const shots = st.parsed.shots;
    if (isDirector) {
      const end = shots.reduce((m, s) => Math.max(m, Number(s.start || 0) + Number(s.length || 0)), 0);
      shots.push({ start: Number(end.toFixed(2)), length: 2.5, prompt: "" });
    } else {
      shots.push({ prompt: `Shot ${shots.length + 1} prompt goes here.` });
    }
    pushToWidget();
    render();
  });

  btnChain.addEventListener("click", (e) => {
    e.stopPropagation();
    if (isDirector) {
      let t = 0;
      for (const s of st.parsed.shots) {
        s.start = Number(t.toFixed(2));
        t += Math.max(0.25, Number(s.length || 2.5));
      }
      pushToWidget();
      render();
    } else {
      const scW = widgetByName(node, "shot_count");
      if (scW) {
        const cap = nodeType === "MiniMaxH3_ScriptSplit" ? 4 : 64;
        const v = Math.min(cap, st.parsed.shots.length);
        scW.value = v;
        scW.callback?.(v);
        node.setDirtyCanvas?.(true, true);
      }
    }
  });

  // Hook the underlying widget callback so external edits also refresh cards
  const tw = targetWidget();
  if (tw && !tw.__mmxShotHooked) {
    tw.__mmxShotHooked = true;
    const origCb = tw.callback;
    tw.callback = function (...args) {
      const r = origCb?.apply(this, args);
      if (!st.writing) pullFromWidget();
      return r;
    };
  }

  st.pullFromWidget = pullFromWidget;
  st.panelWidget = mountPanel(node, "mmx_storyboard_cards", root, { minHeight: 220, fill: true });
  chainOnRemoved(node, () => disposeState(node, ST_KEY));
  pullFromWidget();
  return st;
}

app.registerExtension({
  name: "MiniMaxH3.StoryboardCards",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    const name = nodeData?.name;
    if (!SCRIPT_NODES.has(name) && !DIRECTOR_NODES.has(name)) return;
    const origCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = origCreated?.apply(this, arguments);
      const syncUnified = () => {
        if (name !== "MiniMaxH3_DirectorUnified") { buildDom(this); return; }
        const job = widgetByName(this, "job")?.value;
        if (UNIFIED_STORYBOARD_JOBS.has(job)) {
          buildDom(this);
          if (this[ST_KEY]?.root) this[ST_KEY].root.style.display = "";
        } else if (this[ST_KEY]?.root) {
          this[ST_KEY].root.style.display = "none";
        }
      };
      if (name === "MiniMaxH3_DirectorUnified") {
        const jw = widgetByName(this, "job");
        if (jw && !jw.__mmxScHooked) {
          jw.__mmxScHooked = true;
          const orig = jw.callback;
          jw.callback = function (...a) { const res = orig?.apply(this, a); syncUnified(); return res; };
        }
      }
      syncUnified();
      queueMicrotask(syncUnified);
      if ((this.size?.[0] || 0) < 380) this.size[0] = 380;
      return r;
    };
    const origCfg = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = origCfg?.apply(this, arguments);
      buildDom(this).pullFromWidget();
      return r;
    };
  },
});
