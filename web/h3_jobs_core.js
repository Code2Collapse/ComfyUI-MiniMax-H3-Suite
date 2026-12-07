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
