/**
 * h3_jobs_core.js - pure helpers of the H3 Jobs sidebar tab (L9.99 slice 3). No DOM, no app, no fetch: unit-tested
 * under node (tests/test_h3_jobs_web.py). The view is web/h3_jobs_dashboard.js.
 *
 * License: GPL-3.0 (ComfyUI-MiniMaxSuite)
 */

/** Job states that stop by themselves (mmx_utils/h3_job.py STOPPED); everything else counts as running. */
export const STOPPED = new Set(["PAUSED", "CANCELLED", "FAILED", "COMPLETED", "WAITING_FOR_REVIEW",
    "WAITING_FOR_APPROVAL"]);

/** Poll delays (ms). A running job is re-asked often, a stopped one rarely; both use ?since= tokens. */
export const POLL_RUNNING_MS = 2000;
export const POLL_IDLE_MS = 8000;

/** Job state -> c2c_ui statusPill state (ready|info|warn|error|idle). */
export function statePill(state) {
    const s = String(state || "");
    if (s === "COMPLETED") return "ready";
    if (s === "FAILED" || s === "CANCELLED") return "error";
    if (s === "PAUSED" || s.startsWith("WAITING_")) return "warn";
    if (!s || s === "CREATED") return "idle";
    return "info";
}

/** Segment status -> CSS modifier (h3j-seg--<x>). Unknown statuses fall back to "planned". */
const SEG_CLASS = {
    planned: "planned", generating: "active", qc: "active", "waiting review": "review", accepted: "accepted",
    rejected: "dead", failed: "dead", stale: "stale", superseded: "stale",
};
export function segClass(status) {
    return SEG_CLASS[status] || "planned";
}

/** CREATED is not "running": a job nobody planned yet (often abandoned) must not be polled every 2 s. */
export function isRunning(state) {
    return !!state && state !== "CREATED" && !STOPPED.has(String(state));
}

/** Next poll delay for the shown job (null = no job shown: only the list poll runs). */
export function pollDelay(state) {
    if (state == null) return POLL_IDLE_MS;
    return isRunning(state) ? POLL_RUNNING_MS : POLL_IDLE_MS;
}

/** True when a poll tick may hit the server: the tab is mounted, laid out and the browser tab is visible. */
export function mayPoll({ connected, laidOut, docHidden }) {
    return !!connected && !!laidOut && !docHidden;
}

/** "12 s ago" / "4 min ago" / "3 h ago" / "2 d ago" from epoch seconds. */
export function ago(t, now = Date.now() / 1000) {
    if (!Number.isFinite(+t) || !t) return "";
    const d = Math.max(0, now - +t);
    if (d < 60) return `${Math.round(d)} s ago`;
    if (d < 3600) return `${Math.round(d / 60)} min ago`;
    if (d < 86400) return `${Math.round(d / 3600)} h ago`;
    return `${Math.round(d / 86400)} d ago`;
}

/** "accepted 3/8" from a by_status map + segment count. */
export function progressText(byStatus, total) {
    const n = +total || 0;
    const a = +(byStatus || {}).accepted || 0;
    return n ? `accepted ${a}/${n}` : "no plan yet";
}

/**
 * Segment timeline geometry: one bar per plan segment over its accepted global frame range.
 * plan: [{id, accepted: [start, end)}], segments: {id: {status, attempts[], takes{}}}.
 * Returns {first, last, bars: [{id, left, width, status, cls, attempts, takes, range}]} with left/width in percent.
 */
export function timelineBars(plan, segments) {
    const rows = [];
    for (const p of Array.isArray(plan) ? plan : []) {
        const r = Array.isArray(p?.accepted) ? p.accepted : (segments?.[String(p?.id)]?.range || null);
        if (!Array.isArray(r) || r.length < 2 || !Number.isFinite(+r[0]) || !Number.isFinite(+r[1])) continue;
        rows.push({ p, lo: +r[0], hi: +r[1] });
    }
    if (!rows.length) return { first: 0, last: 0, bars: [] };
    const first = Math.min(...rows.map((x) => x.lo));
    const last = Math.max(...rows.map((x) => x.hi));
    const span = Math.max(1, last - first);
    const bars = rows.map(({ p, lo, hi }) => {
        const s = segments?.[String(p.id)] || {};
        const status = s.status || "planned";
        return {
            id: p.id, status, cls: segClass(status), range: [lo, hi],
            left: (100 * (lo - first)) / span, width: Math.max(0.5, (100 * (hi - lo)) / span),
            attempts: Array.isArray(s.attempts) ? s.attempts.length : 0,
            takes: s.takes && typeof s.takes === "object" ? Object.keys(s.takes).length : 0,
        };
    });
    return { first, last, bars };
}

/** Stage timeline rows, newest first, at most `max`. */
export function stageRows(history, max = 12) {
    const h = Array.isArray(history) ? history : [];
    return h.slice(-max).reverse().map((e) => ({
        state: String(e?.state ?? "?"), time: +e?.time || 0, reason: String(e?.reason ?? ""), pill: statePill(e?.state),
    }));
}

/** Pick the job to show: the kept choice when it still exists, else the newest (the route sorts newest first). */
export function pickJob(jobs, kept) {
    const list = Array.isArray(jobs) ? jobs : [];
    if (kept && list.some((j) => j.name === kept)) return kept;
    return (list[0] || {}).name || null;
}

/** Path of a read route with its since token. */
export function routeOf(name, since) {
    const base = name == null ? "/mmx/h3/jobs" : `/mmx/h3/jobs/${encodeURIComponent(name)}`;
    return since ? `${base}?since=${encodeURIComponent(since)}` : base;
}

/* ── slice 3 push (mmx.h3.job) + fallback poll ─────────────────────────────────────────────────────────────────── */

/** Websocket event Job.save sends (mmx_utils/h3_job.py PUSH_EVENT). */
export const PUSH_EVENT = "mmx.h3.job";
/** Without a push for this long, a running job falls back to polling (design section 4). */
export const PUSH_QUIET_MS = 10000;
export const POLL_FALLBACK_MS = 3000;

/**
 * Next poll delay when pushes may arrive. sincePushMs = ms since the last push (Infinity = none yet).
 * Running job: wait until 10 s after the last push, then 3 s fallback polls. Otherwise the old idle rate.
 */
export function nextDelay(state, sincePushMs = Infinity) {
    if (state == null || !isRunning(state)) return POLL_IDLE_MS;
    const quiet = PUSH_QUIET_MS - (+sincePushMs || 0);
    return quiet > 0 ? Math.max(500, quiet) : POLL_FALLBACK_MS;
}

/**
 * What a push needs: {job: true} when it is the shown job with a new token; {list: true} when the list row is
 * missing or its state/token differs. Both false = nothing to fetch.
 */
export function pushPlan(detail, { selected, jobToken, jobs }) {
    const d = detail || {};
    if (!d.name) return { job: false, list: false };
    const job = d.name === selected && d.token !== jobToken;
    const row = (Array.isArray(jobs) ? jobs : []).find((j) => j.name === d.name);
    const list = !row || row.state !== d.state || (d.token != null && row.token !== d.token);
    return { job, list };
}

/* ── slice 5: segment detail ──────────────────────────────────────────────────────────────────────────────────── */

/** Short text of a QC summary ({verdict, score, reason(s), metric(s) ...}) or "" . */
export function qcText(qc) {
    if (qc == null) return "";
    if (typeof qc !== "object") return String(qc);
    const parts = [];
    if (qc.verdict != null) parts.push(String(qc.verdict));
    if (Number.isFinite(+qc.score) && qc.score !== null && qc.score !== "") parts.push(`score ${(+qc.score).toFixed(3)}`);
    if (qc.threshold != null) parts.push(`thr ${qc.threshold}`);
    const r = qc.reason ?? (Array.isArray(qc.reasons) ? qc.reasons.join("; ") : qc.reasons);
    if (r) parts.push(String(r));
    const m = qc.metrics ?? qc.metric;
    if (m && typeof m === "object") {
        for (const [k, v] of Object.entries(m).slice(0, 6)) {
            parts.push(`${k} ${Number.isFinite(+v) && typeof v !== "boolean" ? (+v).toFixed(3) : String(v)}`);
        }
    } else if (m != null) parts.push(String(m));
    return parts.join(" · ");
}

/**
 * Everything the segment detail shows, from a job view (GET /mmx/h3/jobs/{name}) and a segment id.
 * Returns null when the segment is not in plan nor segments.
 */
export function segmentDetail(view, id) {
    const v = view || {};
    const key = String(id);
    const s = (v.segments || {})[key];
    const p = (Array.isArray(v.plan) ? v.plan : []).find((x) => String(x?.id) === key);
    if (!s && !p) return null;
    const seg = s || {};
    const attempts = (Array.isArray(seg.attempts) ? seg.attempts : []).map((a) => ({
        n: a?.n ?? "?", seed: a?.seed ?? "", verdict: String(a?.verdict ?? "-"), reason: String(a?.reason ?? ""),
        qc: qcText(a?.qc), started: +a?.started || 0, alternate: !!a?.alternate,
        changes: a?.changes && typeof a.changes === "object" ? Object.entries(a.changes).map(([k, x]) => `${k}=${x}`)
            .join(", ") : (a?.changes ? String(a.changes) : ""),
        outputs: a?.outputs && typeof a.outputs === "object" ? Object.keys(a.outputs) : [],
    })).reverse();
    const retries = (Array.isArray(v.retry_history) ? v.retry_history : [])
        .filter((r) => String(r?.segment) === key)
        .map((r) => ({ time: +r?.time || 0, reason: String(r?.reason ?? "") })).reverse();
    const takes = seg.takes && typeof seg.takes === "object"
        ? Object.entries(seg.takes).map(([name, n]) => ({ name, attempt: n, chosen: seg.take === name })) : [];
    const range = Array.isArray(p?.accepted) ? p.accepted : (Array.isArray(seg.range) ? seg.range : null);
    const config = {};
    for (const [k, x] of Object.entries(p || {})) if (k !== "id" && k !== "accepted") config[k] = x;
    const committed = v.checkpoint?.last_committed;
    return {
        id: p?.id ?? id, status: seg.status || "planned", cls: segClass(seg.status || "planned"),
        range, take: seg.take ?? null, attempts, retries, takes, config,
        current: v.current != null && String(v.current) === key,
        committed: committed != null && String(committed) === key,
        bank: v.bank ?? null,
    };
}

/** Plain "k: v" lines for a small config object (nested values as compact JSON, long ones cut). */
export function configLines(obj, max = 40) {
    if (!obj || typeof obj !== "object") return [];
    return Object.entries(obj).slice(0, max).map(([k, x]) => {
        let t = typeof x === "object" ? JSON.stringify(x) : String(x);
        if (t && t.length > 160) t = `${t.slice(0, 157)}...`;
        return [k, t];
    });
}

/* ── slices 6-9: pictures, actions, resources ─────────────────────────────────────────────────────────────────── */

/** The job folder name for a typed job name (mmx_utils/h3_job.py safe_name); "" when nothing usable is left. */
export function safeJobName(name) {
    return String(name ?? "").trim().replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^[._]+|[._]+$/g, "").slice(0, 80);
}

/** Thumbnail of kept frame `i`. `v` (the frames' hash) lets the browser keep it. */
export function frameRoute(job, seg, attempt, i, w, v) {
    const q = new URLSearchParams({ seg, attempt, i, w });
    if (v) q.set("v", String(v).slice(0, 16));
    return `/mmx/h3/jobs/${encodeURIComponent(job)}/frame?${q}`;
}

export function refRoute(job, i, w, v) {
    const q = new URLSearchParams({ w });
    if (v) q.set("v", v);
    return `/mmx/h3/jobs/${encodeURIComponent(job)}/ref/${i}?${q}`;
}

/** `k` frame numbers spread over 0..n-1, first and last included. */
export function spread(n, k) {
    if (!(n > 0) || !(k > 0)) return [];
    if (n <= k) return Array.from({ length: n }, (_, i) => i);
    if (k === 1) return [0];
    return Array.from({ length: k }, (_, i) => Math.round((i * (n - 1)) / (k - 1)));
}

/**
 * The job's own buttons, most useful first: [{action, label, primary?, danger?}].
 * While a run renders or waits in the queue there is nothing to start; after a stop without a save (an interrupt, a
 * server restart) the job still says GENERATING and "start" is how to go on.
 */
export function jobButtons(view) {
    const a = view?.actions || {}, run = view?.run || {};
    const out = [];
    if (a.resume) out.push({ action: "resume", label: "Resume", primary: true });
    const idle = !run.running && !run.queued;
    if (a.start && idle && run.can_start) out.push({ action: "start", label: "Start next run", primary: true });
    if (a.pause && !(a.start && idle)) out.push({ action: "pause", label: "Pause" });
    if (a.cancel) out.push({ action: "cancel", label: "Cancel job...", danger: true });
    return out;
}

/** One line on what the server is doing with the job now; "" for a job that is simply over. */
export function runLine(view) {
    const run = view?.run || {}, a = view?.actions || {};
    const st = view?.state;
    if (run.running) return st === "PAUSED" ? "rendering - stops after this segment" : "rendering";
    if (run.queued) return `queued (${run.queued})`;
    if (st === "COMPLETED" || st === "CANCELLED") return "";
    if (a.held != null) return `stopped - segment ${a.held} waits for your decision`;
    if (st === "PAUSED") return "stopped - paused";
    return run.can_start ? "stopped - nothing is queued" : "stopped - queue its workflow to go on";
}

/** The attempt whose pictures to show first: the one in use, else the newest with kept frames. null = none kept. */
export function previewAttempt(seg) {
    const atts = (Array.isArray(seg?.attempts) ? seg.attempts : []).filter((a) => a?.frames > 0);
    if (!atts.length) return null;
    const used = seg?.status === "accepted" ? seg?.takes?.[seg?.take] : null;
    return (atts.find((a) => a.n === used) || atts[atts.length - 1]).n;
}

/** QC Gate checks -> {text, failed: [{name, value, limit}], warnings: [{name, value, limit, message}], passed: [name]} or null without a check list. */
export function checkSummary(qc) {
    const checks = Array.isArray(qc?.checks) ? qc.checks : null;
    if (!checks?.length) return null;
    const failed = checks.filter((c) => !c.ok).map((c) => ({ name: String(c.name), value: c.value ?? null,
        limit: c.max ?? c.min ?? c.expected ?? null }));
    const warnings = checks.filter((c) => c.ok && c.warning).map((c) => ({
        name: String(c.name),
        value: c.value ?? null,
        limit: c.min ?? c.max ?? c.expected ?? null,
        message: c.message ? String(c.message) : "",
    }));
    const passed = checks.filter((c) => c.ok).map((c) => String(c.name));
    const text = warnings.length
        ? `${passed.length} of ${checks.length} checks passed (${warnings.length} warning${warnings.length > 1 ? "s" : ""})`
        : `${passed.length} of ${checks.length} checks passed`;
    return { text, failed, warnings, passed };
}

/** Segment count per status class of the legend ({accepted: 3, dead: 1, ...}). */
export function classCounts(byStatus) {
    const out = {};
    for (const [st, n] of Object.entries(byStatus || {})) out[segClass(st)] = (out[segClass(st)] || 0) + (+n || 0);
    return out;
}

export function fmtBytes(n) {
    if (n == null || !Number.isFinite(+n)) return "?";
    const gb = +n / 2 ** 30;
    return gb >= 100 ? `${Math.round(gb)} GB` : gb >= 1 ? `${gb.toFixed(1)} GB` : `${Math.round(+n / 2 ** 20)} MB`;
}

/** [{label, used, text, tight}] for the resource bars; parts the server could not read are left out. */
export function resourceRows(r) {
    const rows = [];
    const add = (label, p, tightFree) => {
        if (!p || !(p.total > 0) || p.free == null) return;
        rows.push({ label, used: Math.min(1, Math.max(0, 1 - p.free / p.total)),
            text: `${fmtBytes(p.free)} free of ${fmtBytes(p.total)}`, tight: p.free < tightFree });
    };
    for (const d of r?.devices || []) add(d.name || d.device, d, 2 * 2 ** 30);
    add("RAM", r?.ram, 4 * 2 ** 30);
    add("Disk (jobs folder)", r?.disk, 10 * 2 ** 30);
    return rows;
}
