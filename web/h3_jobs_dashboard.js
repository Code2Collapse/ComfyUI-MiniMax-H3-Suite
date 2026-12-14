/**
 * H3 Jobs - sidebar tab over the H3 job manifests (L9.99 slice 3; design docs/research/
 * l999_task_dashboard_design_2026-12-08.md, sections 2-4). READ ONLY: job list, status header, stage timeline
 * (history) and segment timeline. Routes: GET /mmx/h3/jobs and /mmx/h3/jobs/{name} (mmx_utils/h3_dashboard.py).
 *
 * Transport (design section 4): Job.save pushes a small "mmx.h3.job" event {name, state, token, seg?, status?};
 * the tab answers it with ONE GET of the shown job (and the list only when that job's row changed). Events while the
 * tab is hidden / collapsed / the browser tab is hidden only mark it dirty; it refetches once on show. Fallback poll:
 * a running job with no push for 10 s is polled every 3 s (job driven by another server); otherwise 8 s. Every request
 * carries ?since= and an unchanged answer is {unchanged: true}. Never reads app.graph.
 * Slice 5: click a segment for its detail (attempts, QC, retry history, takes, plan configuration, checkpoint) plus
 * the job's reference bank and configuration. READ ONLY - no action endpoints.
 *
 * License: GPL-3.0 (ComfyUI-MiniMaxSuite)
 */
import { app, api } from "./shared.js";
import { ensureStyles, statusPill, section, emptyState } from "./c2c_ui/index.js";
import {
    statePill, timelineBars, stageRows, pickJob, mayPoll, ago, progressText, routeOf,
    PUSH_EVENT, nextDelay, pushPlan, segmentDetail, configLines,
} from "./h3_jobs_core.js";

const TAB_ID = "mmx-h3-jobs";
const KEEP_KEY = "mmx.h3jobs.selected";
const STYLE_ID = "mmx-h3-jobs-css";
const CSS = `
.h3j { display:flex; flex-direction:column; gap:10px; padding:10px; height:100%; overflow:auto; box-sizing:border-box;
  color:var(--cu-ink); font:12px var(--cu-font-ui); background:var(--cu-ground); }
.h3j-title { display:flex; align-items:center; gap:8px; font-size:13px; font-weight:600; }
.h3j-title small { margin-left:auto; font-weight:400; color:var(--cu-ink-dim); }
.h3j-list { display:flex; flex-direction:column; gap:2px; max-height:220px; overflow:auto; }
.h3j-row { display:grid; grid-template-columns:1fr auto; gap:2px 8px; align-items:center; text-align:left;
  padding:6px 8px; border:1px solid transparent; border-radius:6px; background:var(--cu-sunken); color:inherit;
  cursor:pointer; font:inherit; }
.h3j-row:hover { border-color:var(--cu-edge-strong); }
.h3j-row[aria-current="true"] { border-color:var(--cu-accent); background:var(--cu-raised); }
.h3j-row__name { font-weight:600; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.h3j-row__meta { grid-column:1 / -1; color:var(--cu-ink-dim); font-size:11px; }
.h3j-kv { display:grid; grid-template-columns:auto 1fr; gap:3px 10px; }
.h3j-kv dt { color:var(--cu-ink-dim); } .h3j-kv dd { margin:0; overflow-wrap:anywhere; }
.h3j-track { position:relative; height:22px; border-radius:4px; background:var(--cu-sunken);
  border:1px solid var(--cu-edge); overflow:hidden; }
.h3j-seg { position:absolute; top:2px; bottom:2px; border-radius:3px; box-sizing:border-box;
  border:1px solid var(--cu-ground); font-size:10px; line-height:16px; text-align:center; overflow:hidden;
  color:var(--cu-on-accent); }
.h3j-seg--planned { background:var(--cu-edge-strong); color:var(--cu-ink-soft); }
.h3j-seg--active { background:var(--cu-accent); }
.h3j-seg--review { background:var(--cu-warn); }
.h3j-seg--accepted { background:var(--cu-ok); }
.h3j-seg--dead { background:var(--cu-danger); }
.h3j-seg--stale { background:var(--cu-edge); color:var(--cu-ink-dim); }
.h3j-axis { display:flex; justify-content:space-between; color:var(--cu-ink-dim); font-size:10px; margin-top:2px; }
.h3j-legend { display:flex; flex-wrap:wrap; gap:4px 10px; color:var(--cu-ink-soft); font-size:10px; margin-top:4px; }
.h3j-legend i { display:inline-block; width:9px; height:9px; border-radius:2px; margin-right:4px; vertical-align:-1px; }
.h3j-stage { display:grid; grid-template-columns:auto 1fr; gap:4px 8px; align-items:start; }
.h3j-stage__time { color:var(--cu-ink-dim); font-size:11px; grid-column:2; margin-top:-3px; }
.h3j-stage__reason { color:var(--cu-ink-soft); grid-column:2; overflow-wrap:anywhere; }
.h3j-note { color:var(--cu-ink-dim); font-size:11px; }
.h3j-err { color:var(--cu-danger); font-size:11px; overflow-wrap:anywhere; }
button.h3j-seg { padding:0; cursor:pointer; font-family:inherit; }
.h3j-seg[aria-pressed="true"] { outline:2px solid var(--cu-ink); outline-offset:-2px; z-index:1; }
.h3j-seg:focus-visible { outline:2px solid var(--cu-accent); outline-offset:1px; }
.h3j-hint { color:var(--cu-ink-dim); font-size:10px; margin-top:4px; }
.h3j-flags { display:flex; flex-wrap:wrap; gap:4px; }
.h3j-att { display:flex; flex-direction:column; gap:6px; }
.h3j-att__row { border:1px solid var(--cu-edge); border-radius:6px; padding:6px 8px; background:var(--cu-sunken);
  display:grid; grid-template-columns:auto 1fr; gap:2px 8px; }
.h3j-att__head { grid-column:1 / -1; display:flex; align-items:center; gap:8px; font-weight:600; }
.h3j-att__head small { margin-left:auto; font-weight:400; color:var(--cu-ink-dim); }
.h3j-att__row dt { color:var(--cu-ink-dim); } .h3j-att__row dd { margin:0; overflow-wrap:anywhere; }
.h3j-tbl { width:100%; border-collapse:collapse; font-size:11px; }
.h3j-tbl th { text-align:left; color:var(--cu-ink-dim); font-weight:400; padding:2px 6px 2px 0; }
.h3j-tbl td { padding:2px 6px 2px 0; border-top:1px solid var(--cu-edge); overflow-wrap:anywhere; vertical-align:top; }
.h3j-more > summary { cursor:pointer; color:var(--cu-ink-soft); font-size:11px; padding:2px 0; }
.h3j-more[open] > summary { margin-bottom:4px; }
`;

const LEGEND = [["planned", "planned"], ["active", "generating / QC"], ["review", "waiting review"],
    ["accepted", "accepted"], ["dead", "rejected / failed"], ["stale", "stale / superseded"]];

function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = String(text);
    return e;
}

async function getJson(path) {
    const r = await api.fetchApi(path, { cache: "no-store" });
    if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
    return r.json();
}

function readKept() {
    try { return localStorage.getItem(KEEP_KEY) || null; } catch { return null; }
}
function writeKept(v) {
    try { if (v) localStorage.setItem(KEEP_KEY, v); } catch { /* private mode */ }
}

class H3JobsTab {
    constructor(host) {
        ensureStyles();
        if (!document.getElementById(STYLE_ID)) {
            const s = el("style");
            s.id = STYLE_ID;
            s.textContent = CSS;
            document.head.appendChild(s);
        }
        this.host = host;
        this.root = el("div", "c2c-ui h3j");
        this.root.dataset.testid = "mmx-h3-jobs";
        this.listToken = null;
        this.jobToken = null;
        this.jobs = [];
        this.selected = readKept();
        this.view = null;
        this.timer = 0;
        this.busy = false;
        this.dead = false;
        this.requests = 0;            // counted for the live check (window.__mmxH3JobsStats)
        this.pushes = 0;
        this.lastPush = -Infinity;    // performance.now() of the last mmx.h3.job event
        this.dirty = false;           // a push arrived while hidden: refetch once on show
        this.segSel = null;           // segment shown in the detail (slice 5)

        const title = el("div", "h3j-title", "H3 Jobs");
        this.stamp = el("small");
        title.appendChild(this.stamp);
        this.listBox = el("div", "h3j-list");
        this.listBox.setAttribute("role", "listbox");
        this.listBox.setAttribute("aria-label", "H3 jobs");
        this.errBox = el("div");
        this.detail = el("div");
        this.root.append(title, this.listBox, this.errBox, this.detail);
        host.replaceChildren(this.root);
        this.onVis = () => { if (!document.hidden) this.kick(); };
        document.addEventListener("visibilitychange", this.onVis);
        this.onPush = (e) => this.push(e?.detail);
        api.addEventListener(PUSH_EVENT, this.onPush);
        window.__mmxH3JobsStats = () => ({ requests: this.requests, pushes: this.pushes, selected: this.selected,
            listToken: this.listToken, jobToken: this.jobToken, segSel: this.segSel, dirty: this.dirty });
        this.kick();
    }

    destroy() {
        this.dead = true;
        clearTimeout(this.timer);
        document.removeEventListener("visibilitychange", this.onVis);
        api.removeEventListener(PUSH_EVENT, this.onPush);
    }

    /** mmx.h3.job event: fetch only what changed; hidden -> remember and refetch on show. */
    async push(detail) {
        if (this.dead || !detail) return;
        this.pushes++;
        this.lastPush = performance.now();
        if (!this.canPoll() || this.busy) { this.dirty = true; return; }
        const plan = pushPlan(detail, { selected: this.selected, jobToken: this.jobToken, jobs: this.jobs });
        if (!plan.job && !plan.list) return;
        this.busy = true;
        try {
            if (plan.list) await this.refreshList();
            if (plan.job && this.selected === detail.name) await this.refreshJob();
            this.stamp.textContent = `updated ${new Date().toLocaleTimeString()} (push)`;
        } catch (e) {
            this.errBox.replaceChildren(el("div", "h3j-err", `H3 job routes unavailable: ${e.message}`));
        } finally {
            this.busy = false;
            this.schedule();
        }
    }

    canPoll() {
        return mayPoll({ connected: this.root.isConnected, laidOut: this.root.offsetParent !== null,
            docHidden: document.hidden });
    }

    kick() {
        clearTimeout(this.timer);
        this.timer = setTimeout(() => this.tick(), 0);
    }

    schedule() {
        clearTimeout(this.timer);
        if (this.dead) return;
        // A detached / hidden tab keeps only a cheap timer that does not fetch; visibilitychange kicks it at once.
        this.timer = setTimeout(() => this.tick(),
            this.dirty ? 0 : nextDelay(this.view?.state ?? null, performance.now() - this.lastPush));
    }

    async tick() {
        if (this.dead || this.busy) return;
        if (!this.canPoll()) {
            // not mounted / collapsed: re-check soon WITHOUT a request (render() hands over a detached element)
            clearTimeout(this.timer);
            this.timer = setTimeout(() => this.tick(), 500);
            return;
        }
        this.busy = true;
        this.dirty = false;
        try {
            await this.refreshList();
            if (this.selected) await this.refreshJob();
            this.stamp.textContent = `updated ${new Date().toLocaleTimeString()}`;
        } catch (e) {
            this.errBox.replaceChildren(el("div", "h3j-err", `H3 job routes unavailable: ${e.message}`));
        } finally {
            this.busy = false;
            this.schedule();
        }
    }

    async refreshList() {
        this.requests++;
        const d = await getJson(routeOf(null, this.listToken));
        if (d.unchanged) return;
        this.listToken = d.token;
        this.jobs = d.jobs || [];
        const pick = pickJob(this.jobs, this.selected);
        if (pick !== this.selected) { this.selected = pick; this.jobToken = null; this.view = null; }
        this.renderList();
        this.errBox.replaceChildren(...(d.errors || []).map((x) =>
            el("div", "h3j-err", `${x.name}: ${x.error}`)));
        if (!this.selected) {
            this.detail.replaceChildren(emptyState({ title: "No H3 jobs yet",
                hint: "Run a workflow with the H3 Job Controller; its jobs appear here (output/h3_jobs)." }));
        }
    }

    async refreshJob() {
        this.requests++;
        let d;
        try {
            d = await getJson(routeOf(this.selected, this.jobToken));
        } catch (e) {
            this.detail.replaceChildren(el("div", "h3j-err", `Job ${this.selected}: ${e.message}`));
            this.view = null;
            this.jobToken = null;
            return;
        }
        if (d.unchanged) return;
        this.jobToken = d.token;
        this.view = d;
        this.renderJob(d);
    }

    select(name) {
        if (name === this.selected) return;
        this.selected = name;
        writeKept(name);
        this.jobToken = null;
        this.view = null;
        this.segSel = null;
        this.renderList();
        this.kick();
    }

    selectSeg(id) {
        this.segSel = String(id);
        if (this.view) this.renderJob(this.view);
        this.detail.querySelector(`[data-seg="${window.CSS?.escape ? window.CSS.escape(this.segSel) : this.segSel}"]`)?.focus();
    }

    /** Default segment: the kept one, else the current, else the next to make, else the first. */
    pickSeg(v, bars) {
        const ids = bars.map((b) => String(b.id));
        if (this.segSel != null && ids.includes(this.segSel)) return this.segSel;
        for (const c of [v.current, v.summary?.next]) if (c != null && ids.includes(String(c))) return String(c);
        return ids[0] ?? null;
    }

    renderSegment(v, id) {
        const d = segmentDetail(v, id);
        if (!d) return section("Segment detail", el("div", "h3j-note", "Pick a segment on the timeline."));
        const kv = el("dl", "h3j-kv");
        const add = (k, val) => kv.append(el("dt", null, k), el("dd", null, val));
        add("status", "");
        kv.lastChild.appendChild(statusPill(d.cls === "accepted" ? "ready" : d.cls === "dead" ? "error"
            : d.cls === "review" ? "warn" : d.cls === "active" ? "info" : "idle", d.status));
        if (d.range) add("frames", `${d.range[0]}-${d.range[1] - 1} (${d.range[1] - d.range[0]})`);
        add("attempts", d.attempts.length);
        add("take", d.take ?? "-");
        const flags = [];
        if (d.current) flags.push("current");
        if (d.committed) flags.push("last committed");
        if (flags.length) add("checkpoint", flags.join(" · "));
        const parts = [kv];

        if (d.attempts.length) {
            const box = el("div", "h3j-att");
            for (const a of d.attempts) {
                const row = el("dl", "h3j-att__row");
                const head = el("div", "h3j-att__head", `attempt ${a.n}${a.alternate ? " (alternate)" : ""}`);
                head.appendChild(statusPill(a.verdict === "accepted" || a.verdict === "pass" ? "ready"
                    : a.verdict === "-" ? "idle" : /reject|fail/.test(a.verdict) ? "error" : "info", a.verdict));
                head.appendChild(el("small", null, a.started ? ago(a.started) : ""));
                row.appendChild(head);
                const r = (k, val) => { if (val !== "" && val != null) row.append(el("dt", null, k), el("dd", null, val)); };
                r("seed", a.seed);
                r("QC", a.qc);
                r("reason", a.reason);
                r("changes", a.changes);
                r("outputs", a.outputs.join(", "));
                box.appendChild(row);
            }
            parts.push(el("div", "h3j-note", "Attempts (newest first)"), box);
        } else {
            parts.push(el("div", "h3j-note", "No attempts yet."));
        }

        if (d.takes.length) {
            const t = el("table", "h3j-tbl");
            t.innerHTML = "<thead><tr><th>take</th><th>attempt</th><th></th></tr></thead>";
            const tb = el("tbody");
            for (const x of d.takes) {
                const tr = el("tr");
                tr.append(el("td", null, x.name), el("td", null, x.attempt), el("td", null, x.chosen ? "chosen" : ""));
                tb.appendChild(tr);
            }
            t.appendChild(tb);
            parts.push(el("div", "h3j-note", "Takes"), t);
        }

        if (d.retries.length) {
            const t = el("table", "h3j-tbl");
            t.innerHTML = "<thead><tr><th>when</th><th>retry reason</th></tr></thead>";
            const tb = el("tbody");
            for (const x of d.retries) {
                const tr = el("tr");
                tr.append(el("td", null, x.time ? ago(x.time) : ""), el("td", null, x.reason || "-"));
                tb.appendChild(tr);
            }
            t.appendChild(tb);
            parts.push(el("div", "h3j-note", "Retry history"), t);
        }

        const cfg = configLines(d.config);
        if (cfg.length) parts.push(this.kvDetails("Plan configuration", cfg));
        return section(`Segment ${d.id}`, ...parts);
    }

    kvDetails(title, lines, open = false) {
        const det = el("details", "h3j-more");
        det.open = open;
        det.appendChild(el("summary", null, title));
        const kv = el("dl", "h3j-kv");
        for (const [k, t] of lines) kv.append(el("dt", null, k), el("dd", null, t));
        det.appendChild(kv);
        return det;
    }

    renderJobExtras(v) {
        const parts = [];
        const bank = v.bank;
        if (bank != null && !(Array.isArray(bank) && !bank.length)) {
            const lines = Array.isArray(bank) ? bank.map((b, i) => [String(i + 1), typeof b === "object"
                ? JSON.stringify(b) : String(b)]) : configLines(typeof bank === "object" ? bank : { bank });
            parts.push(this.kvDetails(`Reference bank (${Array.isArray(bank) ? bank.length : lines.length})`, lines));
        } else {
            parts.push(el("div", "h3j-note", "Reference bank: none recorded."));
        }
        const spec = configLines(v.spec);
        if (spec.length) parts.push(this.kvDetails("Job configuration", spec));
        const rec = v.checkpoint?.recovered || [];
        if (rec.length) {
            parts.push(this.kvDetails(`Crash recoveries (${rec.length})`, rec.slice().reverse().map((h) =>
                [h.time ? ago(h.time) : "?", String(h.reason ?? "")])));
        }
        if (v.retry_total) parts.push(el("div", "h3j-note", `${v.retry_total} retries in this job.`));
        return section("Job details", ...parts);
    }

    renderList() {
        const rows = this.jobs.map((j) => {
            const b = el("button", "h3j-row c2c-ui-focusable");
            b.type = "button";
            b.setAttribute("role", "option");
            b.setAttribute("aria-current", j.name === this.selected ? "true" : "false");
            b.setAttribute("aria-selected", j.name === this.selected ? "true" : "false");
            b.append(el("span", "h3j-row__name", j.name), statusPill(statePill(j.state), j.state),
                el("span", "h3j-row__meta", `${progressText(j.by_status, j.segments)} · runs ${j.auto_runs ?? 0}` +
                    ` · ${ago(j.updated || j.created)}`));
            b.addEventListener("click", () => this.select(j.name));
            return b;
        });
        this.listBox.replaceChildren(...rows);
    }

    renderJob(v) {
        const s = v.summary || {};
        const lock = v.checkpoint?.lock || {};
        const kv = el("dl", "h3j-kv");
        const add = (k, val) => kv.append(el("dt", null, k), el("dd", null, val));
        add("state", "");
        kv.lastChild.appendChild(statusPill(statePill(v.state), v.state));
        add("segments", progressText(s.by_status, s.segments));
        add("next segment", s.next ?? "none (all accepted)");
        add("last committed", v.checkpoint?.last_committed ?? "none");
        add("auto runs", v.auto_runs ?? 0);
        if (v.state === "PAUSED" && v.paused_from) add("paused from", v.paused_from);
        add("lock", lock.held ? `${lock.held.owner} · ${Math.round(lock.held.age_s)} s${lock.held.stale ? " (stale)" : ""}`
            : "free");
        if (lock.stale_file) add("stale lock file", "yes");
        add("updated", ago(v.updated || v.created));

        const header = section(`Job ${v.name}`, kv);

        const tl = timelineBars(v.plan, v.segments);
        const track = el("div", "h3j-track");
        track.setAttribute("role", "group");
        const segSel = this.pickSeg(v, tl.bars);
        this.segSel = segSel;
        for (const b of tl.bars) {
            const seg = el("button", `h3j-seg h3j-seg--${b.cls}`, b.width > 6 ? b.id : "");
            seg.type = "button";
            seg.dataset.seg = String(b.id);
            seg.setAttribute("aria-pressed", String(b.id) === segSel ? "true" : "false");
            seg.addEventListener("click", () => this.selectSeg(b.id));
            seg.style.left = `${b.left}%`;
            seg.style.width = `${b.width}%`;
            seg.title = `segment ${b.id}: ${b.status} · frames ${b.range[0]}-${b.range[1] - 1}` +
                ` · ${b.attempts} attempt(s)${b.takes ? ` · ${b.takes} take(s)` : ""}`;
            track.appendChild(seg);
        }
        track.setAttribute("aria-label", tl.bars.map((b) => `segment ${b.id} ${b.status}`).join(", ") || "no plan");
        const axis = el("div", "h3j-axis");
        axis.append(el("span", null, `frame ${tl.first}`), el("span", null, `frame ${Math.max(tl.first, tl.last - 1)}`));
        const legend = el("div", "h3j-legend");
        for (const [cls, label] of LEGEND) {
            const it = el("span", null, label);
            const sw = el("i", `h3j-seg--${cls}`);
            it.prepend(sw);
            legend.appendChild(it);
        }
        const segSec = tl.bars.length ? section("Segment timeline", track, axis, legend,
            el("div", "h3j-hint", "Click a segment for its attempts, QC and retries."))
            : section("Segment timeline", el("div", "h3j-note", "No plan yet - the Segment Planner has not run."));

        const stage = el("div", "h3j-stage");
        for (const r of stageRows(v.history)) {
            stage.append(statusPill(r.pill, r.state), el("span", "h3j-stage__reason", r.reason || "-"),
                el("span", "h3j-stage__time", r.time ? `${new Date(r.time * 1000).toLocaleString()} · ${ago(r.time)}` : ""));
        }
        const more = (v.history_total || 0) > 12 ? el("div", "h3j-note", `${v.history_total} entries; newest 12 shown.`) : null;
        const stageSec = section("Stage timeline", stage, more);

        const segDetail = tl.bars.length && segSel != null ? this.renderSegment(v, segSel) : null;
        this.detail.replaceChildren(header, segSec, ...(segDetail ? [segDetail] : []), this.renderJobExtras(v),
            stageSec,
            el("div", "h3j-note", "Read only. Pause / resume / approve stay on the Job Controller for now."));
    }
}

let _tab = null;

app.registerExtension({
    name: "MiniMaxH3.H3JobsDashboard",
    async setup() {
        const em = app.extensionManager;
        // Register the event type once so the frontend dispatches it (and never warns "unknown message type")
        // while the tab is closed; the no-op costs nothing.
        api.addEventListener(PUSH_EVENT, () => {});
        if (!em?.registerSidebarTab) return;   // older frontend: no sidebar API, nothing to show
        em.registerSidebarTab({
            id: TAB_ID,
            icon: "pi pi-list-check",
            title: "H3 Jobs",
            tooltip: "H3 Jobs - job status, stage and segment timeline (read only)",
            type: "custom",
            render: (host) => { _tab?.destroy(); _tab = new H3JobsTab(host); },
            destroy: () => { _tab?.destroy(); _tab = null; },
        });
    },
});
