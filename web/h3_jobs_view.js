/**
 * h3_jobs_view.js - the H3 Jobs pieces used by both the sidebar tab (h3_jobs_dashboard.js) and the Job Controller's
 * node panel (h3_job_panel.js): requests, action buttons, the cancel question, and the picture viewer (L9.99 s6-s8).
 *
 * License: GPL-3.0 (ComfyUI-MiniMaxSuite)
 */
import { api } from "./shared.js";
import { button } from "./c2c_ui/index.js";
import { frameRoute, jobButtons, spread } from "./h3_jobs_core.js";

const START_KEY = "mmx.h3jobs.start";

export function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = String(text);
    return e;
}

export async function getJson(path) {
    const r = await api.fetchApi(path, { cache: "no-store" });
    if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
    return r.json();
}

/** "Start the next run after a decision" - on unless the person switched it off in this browser. */
export function startAfter() {
    try { return localStorage.getItem(START_KEY) !== "0"; } catch { return true; }
}
export function setStartAfter(on) {
    try { localStorage.setItem(START_KEY, on ? "1" : "0"); } catch { /* private mode */ }
}

/** Run an action. Returns {note, queued, interrupted, job: view}; throws an Error with a plain sentence and .code. */
export async function postAction(view, action, extra = {}) {
    let r, d;
    try {
        r = await api.fetchApi(`/mmx/h3/jobs/${encodeURIComponent(view.name)}/action`, { method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action, token: view.token, start: startAfter(), client_id: api.clientId ?? null,
                ...extra }) });
        d = await r.json();
    } catch (e) {
        throw Object.assign(new Error(`The server did not answer (${e.message}).`), { code: "network" });
    }
    if (!r.ok) throw Object.assign(new Error(d?.error || `${r.status} ${r.statusText}`), { code: d?.code });
    return d;
}

/** "paused; the next run is queued" -> "Paused; the next run is queued." */
export function noteText(note) {
    const s = String(note || "done");
    return `${s[0].toUpperCase()}${s.slice(1)}${/[.!?]$/.test(s) ? "" : "."}`;
}

/**
 * The job's buttons. `asking` = the cancel question is open. `run(action, extra)` performs; `ask(open)` toggles it.
 * Cancel cannot be undone, so it always asks, and it says what happens to the segment being rendered.
 */
export function jobActions(view, { busy, asking, run, ask }) {
    const row = el("div", "h3j-acts");
    if (asking && view.actions?.cancel) {
        const rendering = !!view.run?.running;
        row.classList.add("h3j-acts--ask");
        row.append(el("div", "h3j-ask", "Cancel this job for good? Finished segments stay on disk, but the job "
            + "cannot go on. Use Pause to stop for now."));
        row.append(button(rendering ? "Cancel and stop the render" : "Cancel job", { danger: true, disabled: busy,
            onClick: () => run("cancel", { now: true }) }));
        if (rendering) row.append(button("Cancel after this segment", { danger: true, disabled: busy,
            onClick: () => run("cancel", { now: false }) }));
        row.append(button("Keep the job", { disabled: busy, onClick: () => ask(false) }));
        return row;
    }
    for (const b of jobButtons(view)) {
        const x = button(b.label, { primary: b.primary, danger: b.danger, disabled: busy,
            onClick: () => (b.action === "cancel" ? ask(true) : run(b.action)) });
        x.dataset.action = b.action;
        row.append(x);
    }
    return row;
}

/**
 * Viewer of one attempt's kept frames: a picture, a frame slider and a strip. Frames load only when shown.
 * `first` = global number of frame 0. The element keeps its own position.
 */
export function frameViewer({ job, seg, attempt, count, first, version }) {
    const root = el("div", "h3j-view");
    const img = el("img", "h3j-view__img");
    img.decoding = "async";
    const bar = el("div", "h3j-view__bar");
    const slider = el("input", "c2c-ui-focusable");
    Object.assign(slider, { type: "range", min: "0", max: String(Math.max(0, count - 1)), step: "1", value: "0" });
    slider.setAttribute("aria-label", `Frame of segment ${seg}, attempt ${attempt}`);
    const label = el("span", "h3j-view__n");
    bar.append(slider, label);
    const strip = el("div", "h3j-strip");
    const url = (i, w) => api.apiURL(frameRoute(job, seg, attempt, i, w, version));
    let shown = -1, loading = false, want = 0;
    // one picture at a time: dragging the slider asks for the newest position only
    const load = () => {
        if (loading || want === shown) return;
        loading = true;
        shown = want;
        img.src = url(shown, 480);
    };
    const done = () => { loading = false; load(); };
    img.addEventListener("load", () => { root.classList.remove("h3j-view--bad"); done(); });
    img.addEventListener("error", () => { root.classList.add("h3j-view--bad"); done(); });
    const show = (i) => {
        want = Math.max(0, Math.min(count - 1, +i || 0));
        slider.value = String(want);
        label.textContent = `frame ${first + want}`;
        img.alt = `Segment ${seg}, attempt ${attempt}, frame ${first + want}`;
        load();
    };
    slider.addEventListener("input", () => show(slider.value));
    for (const i of spread(count, 6)) {
        const b = el("button", "h3j-strip__b c2c-ui-focusable");
        b.type = "button";
        b.title = `frame ${first + i}`;
        b.setAttribute("aria-label", `Show frame ${first + i}`);
        const t = el("img");
        t.loading = "lazy";
        t.decoding = "async";
        t.alt = "";
        t.src = url(i, 120);
        b.append(t);
        b.addEventListener("click", () => show(i));
        strip.append(b);
    }
    root.append(img, bar, strip);
    show(0);
    return root;
}
