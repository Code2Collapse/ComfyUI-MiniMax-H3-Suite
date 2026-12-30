/**
 * H3 Jobs - sidebar tab over the H3 job manifests (L9.99 slice 3; design docs/research/
 * l999_task_dashboard_design_2026-12-08.md, sections 2-5): job list, status header, stage timeline (history) and
 * segment timeline. Routes: /mmx/h3/jobs... (mmx_utils/h3_dashboard.py).
 *
 * Transport (design section 4): Job.save pushes a small "mmx.h3.job" event {name, state, token, seg?, status?};
 * the tab answers it with ONE GET of the shown job (and the list only when that job's row changed). Events while the
 * tab is hidden / collapsed / the browser tab is hidden only mark it dirty; it refetches once on show. Fallback poll:
 * a running job with no push for 10 s is polled every 3 s (job driven by another server); otherwise 8 s. Every request
 * carries ?since= and an unchanged answer is {unchanged: true}. Never reads app.graph.
 * Slice 5: click a segment for its detail (attempts, QC, retry history, takes, plan configuration, checkpoint) plus
 * the job's reference bank and configuration.
 * Slices 6, 7, 9: pictures of every attempt that kept its frames, the actions (pause, resume, start, cancel, approve,
 * reject with a reason, redo, choose a take, use an older attempt, alternate take), the reference bank's pictures, and
 * the machine's free memory. The server says which actions fit (view.actions); only those are drawn.
 *
 * License: GPL-3.0 (ComfyUI-MiniMaxSuite)
 */
import { app, api } from "./shared.js";
import { ensureStyles, statusPill, section, emptyState, button, toggleRow } from "./c2c_ui/index.js";
import {
    statePill, timelineBars, stageRows, pickJob, mayPoll, ago, progressText, routeOf,
    PUSH_EVENT, nextDelay, pushPlan, segmentDetail, configLines, refRoute, runLine, previewAttempt, checkSummary,
    classCounts, resourceRows, fmtBytes,
} from "./h3_jobs_core.js";
import {
    el, getJson, postAction, noteText, startAfter, setStartAfter, jobActions, frameViewer,
} from "./h3_jobs_view.js";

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
  border:1px solid var(--cu-ground); font-size:11px; line-height:16px; text-align:center; overflow:hidden;
  color:var(--cu-on-accent); }
.h3j-seg--planned { background:var(--cu-edge-strong); color:var(--cu-ink-soft); }
.h3j-seg--active { background:var(--cu-accent); }
.h3j-seg--review { background:var(--cu-warn); }
.h3j-seg--accepted { background:var(--cu-ok); }
.h3j-seg--dead { background:var(--cu-danger); }
.h3j-seg--stale { background:var(--cu-edge); color:var(--cu-ink-dim); }
.h3j-axis { display:flex; justify-content:space-between; color:var(--cu-ink-dim); font-size:11px; margin-top:2px; }
.h3j-legend { display:flex; flex-wrap:wrap; gap:4px 10px; color:var(--cu-ink-soft); font-size:11px; margin-top:4px; }
.h3j-legend i { display:inline-block; width:9px; height:9px; border-radius:2px; margin-right:4px; vertical-align:-1px; }
.h3j-stage { display:grid; grid-template-columns:auto 1fr; gap:4px 8px; align-items:start; }
.h3j-stage__time { color:var(--cu-ink-dim); font-size:11px; grid-column:2; margin-top:-3px; }
.h3j-stage__reason { color:var(--cu-ink-soft); grid-column:2; overflow-wrap:anywhere; }
.h3j-note { color:var(--cu-ink-dim); font-size:11px; }
.h3j-err { color:var(--cu-danger); font-size:11px; overflow-wrap:anywhere; }
button.h3j-seg { padding:0; cursor:pointer; font-family:inherit; }
.h3j-seg[aria-pressed="true"] { outline:2px solid var(--cu-ink); outline-offset:-2px; z-index:1; }
.h3j-seg:focus-visible { outline:2px solid var(--cu-accent); outline-offset:1px; }
.h3j-hint { color:var(--cu-ink-dim); font-size:11px; margin-top:4px; }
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
.h3j-acts { display:flex; flex-wrap:wrap; gap:6px; }
.h3j-acts:empty { display:none; }
.h3j-acts--ask { padding:8px; border:1px solid var(--cu-danger); border-radius:6px; background:var(--cu-sunken); }
.h3j-ask { flex:1 1 100%; }
.h3j-msg { font-size:11px; color:var(--cu-ink-soft); overflow-wrap:anywhere; }
.h3j-msg:empty { display:none; }
.h3j-msg--bad { color:var(--cu-danger); }
.h3j-decide { display:flex; flex-direction:column; gap:6px; padding:8px; border:1px solid var(--cu-warn);
  border-radius:6px; background:var(--cu-sunken); }
.h3j-input { width:100%; box-sizing:border-box; min-width:0; padding:5px 7px; border-radius:6px; font:inherit;
  border:1px solid var(--cu-edge-strong); background:var(--cu-ground); color:var(--cu-ink); }
.h3j-input::placeholder { color:var(--cu-ink-dim); }
.h3j-view { display:flex; flex-direction:column; gap:4px; min-width:0; }
.h3j-view__img { width:100%; max-height:260px; min-height:80px; object-fit:contain; border-radius:6px;
  background:var(--cu-ground); border:1px solid var(--cu-edge); box-sizing:border-box; }
.h3j-view--bad .h3j-view__img { opacity:.25; }
.h3j-view__bar { display:flex; align-items:center; gap:8px; }
.h3j-view__bar input { flex:1; min-width:0; accent-color:var(--cu-accent); }
.h3j-view__n { font-size:11px; color:var(--cu-ink-soft); min-width:6em; text-align:right; }
.h3j-strip { display:grid; grid-template-columns:repeat(6,minmax(0,1fr)); gap:3px; }
.h3j-strip__b { padding:0; border:1px solid var(--cu-edge); border-radius:4px; overflow:hidden; cursor:pointer;
  background:var(--cu-ground); aspect-ratio:16/10; min-width:0; }
.h3j-strip__b:hover { border-color:var(--cu-accent); }
.h3j-strip__b img { width:100%; height:100%; object-fit:cover; display:block; }
.h3j-att__row > .h3j-acts { grid-column:1 / -1; margin-top:4px; }
.h3j-bad { color:var(--cu-danger); }
.h3j-warn { color:var(--cu-warn); }
.h3j-bank { display:grid; grid-template-columns:repeat(auto-fill,minmax(76px,1fr)); gap:6px; }
.h3j-bank figure { margin:0; min-width:0; }
.h3j-bank img, .h3j-bank__none { width:100%; aspect-ratio:1; object-fit:cover; border-radius:4px; display:block;
  background:var(--cu-ground); border:1px solid var(--cu-edge); box-sizing:border-box; }
.h3j-bank__none { display:grid; place-items:center; text-align:center; font-size:11px; color:var(--cu-ink-dim); }
.h3j-bank figcaption { font-size:11px; color:var(--cu-ink-soft); overflow:hidden; text-overflow:ellipsis; }
.h3j-res { display:grid; grid-template-columns:minmax(0,1fr); gap:6px; }
.h3j-res__top { display:flex; flex-wrap:wrap; justify-content:space-between; gap:0 8px; font-size:11px; }
.h3j-res__top span:last-child { color:var(--cu-ink-soft); }
.h3j-meter { height:6px; border-radius:3px; background:var(--cu-edge); overflow:hidden; }
.h3j-meter i { display:block; height:100%; background:var(--cu-accent); }
.h3j-meter--tight i { background:var(--cu-warn); }
`;

const RUN_EVENTS = ["execution_start", "execution_success", "execution_error", "execution_interrupted"];
const RES_MS = 5000;
const LEGEND = [["planned", "planned"], ["active", "generating / QC"], ["review", "waiting review"],
    ["accepted", "accepted"], ["dead", "rejected / failed"], ["stale", "stale / superseded"]];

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
        this.acting = false;          // an action is on its way: its buttons are off
        this.asking = false;          // the cancel question is open
        this.msg = null;              // {text, bad} of the last action
        this.opened = {};             // which detail blocks are open (kept over a redraw)
        this.viewAtt = {};            // segment id -> attempt whose pictures are shown
        this.viewer = null;           // {key, el}: kept while the same frames are shown, so it keeps its position
        this.reason = null;           // {key, el}: the reject reason being typed
        this.res = null;              // last GET /mmx/h3/resources
        this.resTimer = 0;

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
        // a run can end without saving the job (interrupt, error): look once when a run starts or ends
        this.onRun = () => { if (this.view) this.refetch(); };
        for (const t of RUN_EVENTS) api.addEventListener(t, this.onRun);
        this.kick();
    }

    /** Ask for the shown job again although its token may be the same (what the server does with it changed). */
    refetch() {
        this.jobToken = null;
        if (this.canPoll() && !this.busy) this.kick(); else this.dirty = true;
    }

    destroy() {
        this.dead = true;
        clearTimeout(this.resTimer);
        for (const t of RUN_EVENTS) api.removeEventListener(t, this.onRun);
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
        this.asking = false;
        this.msg = null;
        this.viewAtt = {};
        writeKept(name);
        this.jobToken = null;
        this.view = null;
        this.segSel = null;
        this.renderList();
        this.kick();
    }

    /** From the node panel: show this job, and this segment of it. */
    show(name, seg) {
        this.select(name);
        if (seg == null) return;
        this.segSel = String(seg);
        if (this.view) this.renderJob(this.view);
    }

    async act(action, extra) {
        const v = this.view;
        if (!v || this.acting) return;
        this.acting = true;
        this.msg = null;
        this.renderJob(v);
        try {
            const d = await postAction(v, action, extra);
            if (action === "reject") this.reason = null;
            if (this.selected === d.job.name) {
                this.view = d.job;
                this.jobToken = d.job.token;
                this.msg = { text: noteText(d.note) };
            }
        } catch (e) {
            this.msg = { text: e.message, bad: true };
            this.refetch();
        } finally {
            this.acting = false;
            this.asking = false;
            if (this.view && !this.dead) this.renderJob(this.view);
        }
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
        const seg = v.segments?.[String(d.id)] || {};
        const may = v.actions?.segments?.[String(d.id)] || {};
        const attempt = (n) => (seg.attempts || []).find((a) => a.n === n);
        if (may.reject) parts.push(this.renderDecision(v, d, may));
        const shown = attempt(this.viewAtt[d.id])?.frames ? this.viewAtt[d.id] : previewAttempt(seg);
        if (shown != null) {
            const a = attempt(shown);
            const version = a.outputs?.frames_sha256 || "";
            const key = [v.name, d.id, shown, version, a.frames].join("/");
            if (this.viewer?.key !== key) {
                this.viewer = { key, el: frameViewer({ job: v.name, seg: d.id, attempt: shown, count: a.frames,
                    first: d.range?.[0] ?? 0, version }) };
            }
            const inUse = seg.status === "accepted" && seg.takes?.[seg.take] === shown;
            parts.push(el("div", "h3j-note", `Pictures of attempt ${shown}${inUse ? " (in use)" : ""}`), this.viewer.el);
        }
        const acts = el("div", "h3j-acts");
        if (may.redo) {
            const later = (v.plan || []).filter((p) => p.id > d.id && v.segments?.[String(p.id)]?.status !== "planned");
            const b = button(later.length ? "Redo from here" : "Redo this segment", { disabled: this.acting,
                onClick: () => this.act("redo", { segment: d.id }) });
            b.title = later.length ? `Renders segment ${d.id} and the ${later.length} after it again with new seeds. `
                + "The old frames stay on disk." : "Renders this segment again with a new seed. The old frames stay.";
            acts.append(b);
        }
        if (may.alternate && v.run?.can_start && !v.run?.running) {
            const b = button("Render another take", { disabled: this.acting,
                onClick: () => this.act("alternate", { segment: d.id }) });
            b.title = "Renders an extra take with a new seed beside the one in use. Nothing else changes.";
            acts.append(b);
        }
        parts.push(acts);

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
                const raw = attempt(a.n);
                const ck = checkSummary(raw?.qc);
                if (ck) {
                    const dd = el("dd", null, ck.text);
                    dd.title = ck.passed.length ? `Passed: ${ck.passed.join(", ")}` : "";
                    for (const f of ck.failed) {
                        dd.append(el("div", "h3j-bad", `${f.name}${f.value != null ? `: ${f.value}` : ""}`
                            + `${f.limit != null ? ` (limit ${f.limit})` : ""}`));
                    }
                    for (const w of ck.warnings || []) {
                        const fallback = `${w.name}${w.value != null ? `: ${w.value}` : ""}`
                            + `${w.limit != null ? ` (min ${w.limit})` : ""}`;
                        dd.append(el("div", "h3j-warn", w.message || fallback));
                    }
                    row.append(el("dt", null, "checks"), dd);
                }
                r("reason", a.reason);
                r("changes", a.changes);
                if (a.verdict !== "-" || raw?.frames) r("frames", raw?.frames ? `${raw.frames} kept` : "not kept");
                const ra = el("div", "h3j-acts");
                if (raw?.frames && a.n !== shown) {
                    ra.append(button("Look", { onClick: () => { this.viewAtt[d.id] = a.n; this.renderJob(this.view); } }));
                }
                if (may.use_attempt?.includes(a.n)) {
                    const b = button("Use this attempt", { disabled: this.acting,
                        onClick: () => this.act("use_attempt", { segment: d.id, attempt: a.n }) });
                    b.title = "Makes it the take in use. Segments that continue from this one are rendered again.";
                    ra.append(b);
                }
                row.append(ra);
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
                tr.append(el("td", null, x.name), el("td", null, x.attempt), el("td", null, x.chosen ? "in use" : ""));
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

    /** Approve / reject of the held segment. The reason box survives redraws while it is being typed in. */
    renderDecision(v, d, may) {
        const box = el("div", "h3j-decide");
        box.append(el("strong", null, "This segment waits for your decision"));
        const why = v.segments?.[String(d.id)]?.note;
        if (why) box.append(el("div", "h3j-note", why));
        if (!may.approve) box.append(el("div", "h3j-note", "No frames were kept, so it can only be rendered again."));
        const key = `${v.name}/${d.id}/${d.attempts.length}`;
        if (this.reason?.key !== key) {
            const input = el("input", "h3j-input c2c-ui-focusable");
            Object.assign(input, { type: "text", maxLength: 500, placeholder: "If you reject it: what is wrong" });
            input.setAttribute("aria-label", "Reason for rejecting");
            for (const t of ["keydown", "keyup", "keypress"]) input.addEventListener(t, (e) => e.stopPropagation());
            this.reason = { key, el: input };
        }
        const acts = el("div", "h3j-acts");
        if (may.approve) {
            acts.append(button("Approve", { primary: true, disabled: this.acting,
                onClick: () => this.act("approve", { segment: d.id }) }));
        }
        acts.append(button("Reject, render again", { danger: true, disabled: this.acting,
            onClick: () => this.act("reject", { segment: d.id, reason: this.reason?.el.value || "" }) }));
        box.append(this.reason.el, acts);
        return box;
    }

    /** A <details> that stays open or closed over redraws. */
    details(key, title, open = false) {
        const det = el("details", "h3j-more");
        det.open = this.opened[key] ?? open;
        det.appendChild(el("summary", null, title));
        det.addEventListener("toggle", () => { this.opened[key] = det.open; });
        return det;
    }

    kvDetails(title, lines, open = false) {
        const det = this.details(title.replace(/ \(\d+\)$/, ""), title, open);
        const kv = el("dl", "h3j-kv");
        for (const [k, t] of lines) kv.append(el("dt", null, k), el("dd", null, t));
        det.appendChild(kv);
        return det;
    }

    renderJobExtras(v) {
        const parts = [];
        const bank = Array.isArray(v.bank) ? v.bank : [];
        if (bank.length) {
            const det = this.details("bank", `Reference bank (${bank.length})`);
            const grid = el("div", "h3j-bank");
            for (const b of bank) {
                const fig = el("figure");
                if (b.file) {
                    const im = el("img");
                    Object.assign(im, { loading: "lazy", decoding: "async", alt: `${b.role} reference ${b.id}` });
                    im.src = api.apiURL(refRoute(v.name, b.i, 160, b.v));
                    fig.append(im);
                } else fig.append(el("div", "h3j-bank__none", "file is gone"));
                const dup = b.duplicate_of ? ` · ${b.duplicate_of.kind} copy of ${b.duplicate_of.id}` : "";
                const cap = el("figcaption", null, `${b.role || b.id}${dup}`);
                cap.title = `${b.id}${b.width ? ` · ${b.width}x${b.height}` : ""}${dup}`;
                fig.append(cap);
                grid.append(fig);
            }
            det.append(grid);
            parts.push(det);
        } else {
            parts.push(el("div", "h3j-note", "Reference bank: none. Connect H3 Reference Bank to H3 Subject Memory to "
                + "see its pictures here."));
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
        const line = runLine(v);
        if (line) add("now", line);
        add("segments", progressText(s.by_status, s.segments));
        add("next segment", s.next ?? "none (all accepted)");
        add("last committed", v.checkpoint?.last_committed ?? "none");
        add("auto runs", v.auto_runs ?? 0);
        if (v.state === "PAUSED" && v.paused_from) add("paused from", v.paused_from);
        add("lock", lock.held ? `${lock.held.owner} · ${Math.round(lock.held.age_s)} s${lock.held.stale ? " (stale)" : ""}`
            : "free");
        if (lock.stale_file) add("stale lock file", "yes");
        add("updated", ago(v.updated || v.created));

        const acts = jobActions(v, { busy: this.acting, asking: this.asking, run: (a, x) => this.act(a, x),
            ask: (on) => { this.asking = on; this.renderJob(this.view); } });
        const msg = el("div", `h3j-msg${this.msg?.bad ? " h3j-msg--bad" : ""}`, this.msg?.text ?? "");
        msg.setAttribute("role", "status");
        const auto = v.state === "CANCELLED" ? null : toggleRow("Start the next run after a decision",
            { value: startAfter(), onChange: setStartAfter });
        if (auto) auto.title = "On: Resume, Approve, Reject, Redo and Use queue the job's next run themselves. "
            + "Off: they only change the job, and you queue the workflow.";
        const header = section(`Job ${v.name}`, kv, acts, msg, auto);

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
        const counts = classCounts(s.by_status);
        for (const [cls, label] of LEGEND) {
            const it = el("span", null, counts[cls] ? `${label}: ${counts[cls]}` : label);
            const sw = el("i", `h3j-seg--${cls}`);
            it.prepend(sw);
            legend.appendChild(it);
        }
        const segSec = tl.bars.length ? section("Segment timeline", track, axis, legend,
            el("div", "h3j-hint", "Click a segment for its pictures, attempts and QC."))
            : section("Segment timeline", el("div", "h3j-note", "No plan yet - the Segment Planner has not run."));

        const stage = el("div", "h3j-stage");
        for (const r of stageRows(v.history)) {
            stage.append(statusPill(r.pill, r.state), el("span", "h3j-stage__reason", r.reason || "-"),
                el("span", "h3j-stage__time", r.time ? `${new Date(r.time * 1000).toLocaleString()} · ${ago(r.time)}` : ""));
        }
        const more = (v.history_total || 0) > 12 ? el("div", "h3j-note", `${v.history_total} entries; newest 12 shown.`) : null;
        const stageSec = section("Stage timeline", stage, more);

        const segDetail = tl.bars.length && segSel != null ? this.renderSegment(v, segSel) : null;
        // keep what the person is doing: the scroll position, and the caret in the reason box
        const top = this.root.scrollTop;
        const typing = this.reason && document.activeElement === this.reason.el ? this.reason.el : null;
        const caret = typing ? [typing.selectionStart, typing.selectionEnd] : null;
        this.detail.replaceChildren(header, segSec, ...(segDetail ? [segDetail] : []), this.renderJobExtras(v),
            this.renderResources(), stageSec);
        this.root.scrollTop = top;
        if (typing?.isConnected) { typing.focus({ preventScroll: true }); typing.setSelectionRange(...caret); }
    }

    /** Free memory now: read when opened, and every 5 s only while open, on screen and a run renders this job. */
    renderResources() {
        const det = this.details("resources", "Free memory and disk");
        this.resBox = el("div", "h3j-res");
        det.append(this.resBox);
        this.drawResources();
        det.addEventListener("toggle", () => { if (det.isConnected) this.pollResources(); });
        return section("Machine", det);
    }

    async pollResources() {
        clearTimeout(this.resTimer);
        if (this.dead || !this.opened.resources) return;
        if (this.canPoll()) {
            try { this.res = await getJson("/mmx/h3/resources"); } catch (e) { this.res = { error: e.message }; }
            if (this.dead) return;
            this.drawResources();
        }
        clearTimeout(this.resTimer);
        if (this.opened.resources && this.view?.run?.running) {
            this.resTimer = setTimeout(() => this.pollResources(), RES_MS);
        }
    }

    drawResources() {
        const r = this.res;
        if (!r || r.error) {
            this.resBox.replaceChildren(el("div", "h3j-note", r ? `Not available: ${r.error}` : "Reading..."));
            return;
        }
        const out = resourceRows(r).map((x) => {
            const row = el("div");
            const top = el("div", "h3j-res__top");
            top.append(el("span", null, x.label), el("span", null, x.text));
            const m = el("div", `h3j-meter${x.tight ? " h3j-meter--tight" : ""}`);
            const i = el("i");
            i.style.width = `${(100 * x.used).toFixed(1)}%`;
            m.append(i);
            row.append(top, m);
            return row;
        });
        if (!(r.devices || []).some((d) => d.total)) out.unshift(el("div", "h3j-note", "ComfyUI uses no CUDA GPU here."));
        for (const m of r.models || []) out.push(el("div", "h3j-note", `Loaded: ${m.name}, ${fmtBytes(m.bytes)}`));
        for (const w of r.workers?.workers || []) {
            out.push(el("div", w.healthy ? "h3j-note" : "h3j-err", `Tile worker ${w.id} (${w.device}): `
                + `${w.healthy ? (w.busy ? "busy" : "free") : "not answering"}, ${w.completed} done, ${w.failed} failed`));
        }
        for (const n of r.notes || []) out.push(el("div", "h3j-note", `Could not read ${n}`));
        this.resBox.replaceChildren(...out);
    }
}

let _tab = null;
let _show = null;                     // {seg} asked for before the tab was open

/** Open the H3 Jobs tab on a job (and a segment). Used by the Job Controller's panel. */
export function showJob(name, seg = null) {
    writeKept(name);
    if (_tab && !_tab.dead && _tab.root.isConnected) { _tab.show(name, seg); return; }
    _show = { seg };
    const em = app.extensionManager;
    try {
        if (em?.sidebarTab && "activeSidebarTabId" in em.sidebarTab) em.sidebarTab.activeSidebarTabId = TAB_ID;
        else em?.command?.execute?.(`Workspace.ToggleSidebarTab.${TAB_ID}`);
    } catch (_e) { /* no sidebar: the job stays selected for when the tab is opened */ }
}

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
            tooltip: "H3 Jobs - status, segments, pictures and actions of every H3 job",
            type: "custom",
            render: (host) => {
                _tab?.destroy();
                _tab = new H3JobsTab(host);
                if (_show?.seg != null) _tab.segSel = String(_show.seg);
                _show = null;
            },
            destroy: () => { _tab?.destroy(); _tab = null; },
        });
    },
});
