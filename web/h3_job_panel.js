/**
 * h3_job_panel.js - the job at a glance on the H3 Job Controller node (L9.99 slice 8): state, progress, the segment
 * bars, and the one or two buttons that fit now. Everything else lives in the H3 Jobs sidebar tab, one click away.
 *
 * The node shows the panel only when its job exists on the server; with no job yet, or a job name that arrives through
 * a link, the panel is hidden and takes no room. It asks the server when the node appears, when the job name changes,
 * on a "mmx.h3.job" push for this job and when a run starts or ends. No timer, and it never reads the graph.
 *
 * License: GPL-3.0 (ComfyUI-MiniMaxSuite)
 */
import { app, api, setWidgetVisible, vueFitNodeHeight, vueNodesActive, vueSyncNodeWidgets } from "./shared.js";
import { mountPanel, statusPill, button } from "./c2c_ui/index.js";
import { PUSH_EVENT, jobButtons, progressText, routeOf, runLine, safeJobName, statePill, timelineBars } from "./h3_jobs_core.js";
import { el, getJson, noteText, postAction } from "./h3_jobs_view.js";
import { showJob } from "./h3_jobs_dashboard.js";

const TYPE = "MiniMaxH3_JobController";
const WIDGET = "mmx_h3_job_panel";
const PANEL_H = 116;
const STYLE_ID = "mmx-h3-job-panel-css";
const CSS = `
.h3p { display:flex; flex-direction:column; gap:6px; width:100%; height:100%; box-sizing:border-box; padding:6px;
  font:11px var(--cu-font-ui); color:var(--cu-ink); overflow:hidden; }
.h3p-top { display:flex; align-items:center; gap:8px; min-width:0; }
.h3p-top span:last-child { margin-left:auto; color:var(--cu-ink-soft); white-space:nowrap; }
.h3p-line { color:var(--cu-ink-soft); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; min-height:14px; }
.h3p-line--bad { color:var(--cu-danger); }
.h3p-track { position:relative; height:12px; flex:none; border-radius:4px; background:var(--cu-sunken); overflow:hidden; }
.h3p-seg { position:absolute; top:1px; bottom:1px; padding:0; border:1px solid var(--cu-ground); border-radius:3px;
  box-sizing:border-box; cursor:pointer; }
.h3p-seg--planned { background:var(--cu-edge-strong); } .h3p-seg--active { background:var(--cu-accent); }
.h3p-seg--review { background:var(--cu-warn); } .h3p-seg--accepted { background:var(--cu-ok); }
.h3p-seg--dead { background:var(--cu-danger); } .h3p-seg--stale { background:var(--cu-edge); }
.h3p-acts { display:flex; gap:6px; } .h3p-acts > * { flex:1 1 auto; min-width:0; white-space:nowrap; padding-inline:6px; }
`;

const PANELS = new Set();                          // live panels; events are handled once and handed to these

class JobPanel {
    constructor(node) {
        this.node = node;
        this.view = null;
        this.name = "";
        this.msg = null;
        this.acting = false;
        this.shown = null;
        this.asked = 0;                            // only the newest answer counts
        this.timer = 0;
        if (!document.getElementById(STYLE_ID)) {
            const css = el("style", null, CSS);
            css.id = STYLE_ID;
            document.head.append(css);
        }
        this.root = el("div", "h3p");
        this.root.dataset.testid = "mmx-h3-job-panel";
        this.widget = mountPanel(node, WIDGET, this.root, { minHeight: PANEL_H });
        this.widget.serialize = false;             // display only: never in widgets_values
        this.setShown(false);
    }

    /** This node's job, or "" while its name comes through a link. */
    jobName() {
        if (this.node.inputs?.some((i) => i.widget?.name === "job" && i.link != null)) return "";
        return safeJobName(this.node.widgets?.find((w) => w.name === "job")?.value);
    }

    soon(ms = 250) {
        clearTimeout(this.timer);
        this.timer = setTimeout(() => this.refresh(), ms);
    }

    async refresh() {
        const name = this.jobName();
        if (name !== this.name) { this.name = name; this.view = null; this.msg = null; }
        if (!name) { this.draw(); return; }
        const ask = ++this.asked;
        let v = null;
        try { v = await getJson(`${routeOf(name)}?missing=ok`); } catch (_e) { v = null; }
        if (ask !== this.asked || !PANELS.has(this)) return;
        this.view = v && !v.missing ? v : null;
        this.draw();
    }

    async act(action) {
        if (!this.view || this.acting) return;
        this.acting = true;
        this.draw();
        try {
            const d = await postAction(this.view, action);
            this.view = d.job;
            this.msg = { text: noteText(d.note) };
        } catch (e) {
            this.msg = { text: e.message, bad: true };
            this.soon(0);
        }
        this.acting = false;
        this.draw();
    }

    draw() {
        const v = this.view;
        this.setShown(!!v);
        if (!v) return;
        const top = el("div", "h3p-top");
        top.append(statusPill(statePill(v.state), v.state), el("span", null, progressText(v.summary?.by_status,
            v.summary?.segments)));
        const line = el("div", `h3p-line${this.msg?.bad ? " h3p-line--bad" : ""}`, this.msg?.text || runLine(v)
            || `job ${v.name}`);
        line.title = line.textContent;
        const track = el("div", "h3p-track");
        for (const b of timelineBars(v.plan, v.segments).bars) {
            const s = el("button", `h3p-seg h3p-seg--${b.cls} c2c-ui-focusable`);
            s.type = "button";
            Object.assign(s.style, { left: `${b.left}%`, width: `${b.width}%` });
            s.title = `segment ${b.id}: ${b.status} - open it in H3 Jobs`;
            s.setAttribute("aria-label", s.title);
            s.addEventListener("click", () => showJob(v.name, b.id));
            track.append(s);
        }
        const acts = el("div", "h3p-acts");
        const held = v.actions?.held;
        if (held != null) {
            acts.append(button(`Review segment ${held}`, { primary: true, onClick: () => showJob(v.name, held) }));
        } else {
            const b = jobButtons(v).find((x) => x.action !== "cancel");
            if (b) acts.append(button(b.label, { primary: b.primary, disabled: this.acting,
                onClick: () => this.act(b.action) }));
        }
        acts.append(button("Open H3 Jobs", { onClick: () => showJob(v.name) }));
        this.root.replaceChildren(top, line, track, acts);
    }

    /** Show or hide the panel, and give the node the matching height in both renderers. */
    setShown(on) {
        if (this.shown === on) return;
        const first = this.shown === null;
        this.shown = on;
        setWidgetVisible(this.widget, on);
        if (first) return;                         // just mounted hidden: the node never had this height
        const n = this.node;
        if (vueNodesActive()) {
            vueSyncNodeWidgets(n);
            vueFitNodeHeight(n);
        } else {
            const size = n.computeSize();
            n.setSize([Math.max(n.size[0], size[0]), size[1]]);
        }
        n.setDirtyCanvas?.(true, true);
    }
}

app.registerExtension({
    name: "MiniMaxH3.H3JobPanel",
    async setup() {
        api.addEventListener(PUSH_EVENT, (e) => {
            for (const p of PANELS) {
                if (p.name && p.name === e?.detail?.name && p.view?.token !== e.detail.token) { p.msg = null; p.soon(60); }
            }
        });
        // a run that ends without saving the job (an interrupt) changes what the buttons should offer
        for (const t of ["execution_start", "execution_success", "execution_error", "execution_interrupted"]) {
            api.addEventListener(t, () => { for (const p of PANELS) p.soon(150); });
        }
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== TYPE) return;
        const chain = (key, fn) => {
            const orig = nodeType.prototype[key];
            nodeType.prototype[key] = function (...args) {
                const r = orig?.apply(this, args);
                try { fn(this); } catch (e) { console.warn("[MiniMaxH3.H3JobPanel]", e); }
                return r;
            };
        };
        chain("onNodeCreated", (node) => {
            const p = node.__mmxH3JobPanel = new JobPanel(node);
            PANELS.add(p);
            const w = node.widgets?.find((x) => x.name === "job");
            if (w) {
                const cb = w.callback;
                w.callback = function (...args) { const r = cb?.apply(this, args); p.soon(); return r; };
            }
            p.soon();
        });
        chain("onConfigure", (node) => node.__mmxH3JobPanel?.soon());
        chain("onConnectionsChange", (node) => node.__mmxH3JobPanel?.soon());
        chain("onRemoved", (node) => {
            const p = node.__mmxH3JobPanel;
            if (p) { clearTimeout(p.timer); PANELS.delete(p); }
        });
        // an undo or a move between graphs can add the same node again after onRemoved
        chain("onAdded", (node) => {
            const p = node.__mmxH3JobPanel;
            if (p) { PANELS.add(p); p.soon(); }
        });
    },
});
