/**
 * mmx_h3_writer_judge.js — Video prompt adherence Judge (`POST /judge`),
 * recent-output video picker, consent & queue support, cancel-until-final,
 * `NOT RUN` (never 0) score display, clause table, warnings, and Refine handoff.
 *
 * Implements `suite_design/API_writer_core.md` §5.
 * Zero innerHTML, zero raw #hex, zero timers after destroy().
 * License: GPL-3.0 (ComfyUI-MiniMaxSuite)
 */
import { createIcon } from "./mmx_h3_writer_icons.js";
import { summarizeJudgePayload } from "./mmx_h3_writer_p2_core.js";

export function createJudgeController(ctx) {
    const {
        state,
        app,
        api,
        apiCall,
        getPrompt,
        queuePartial,
        canRunNow,
        openRefineWith,
        onError,
        onStatus,
    } = ctx;

    const root = document.createElement("div");
    root.className = "mmx-hw__subpane";
    root.hidden = true;

    const form = document.createElement("div");
    form.style.display = "flex";
    form.style.flexDirection = "column";
    form.style.gap = "8px";

    const vidRow = document.createElement("div");
    vidRow.className = "mmx-hw__row";
    vidRow.style.flexWrap = "wrap";

    const typeSel = document.createElement("select");
    typeSel.className = "mmx-hw__select";
    typeSel.style.width = "96px";
    for (const t of ["output", "input", "temp"]) {
        const o = document.createElement("option");
        o.value = t;
        o.textContent = t;
        typeSel.appendChild(o);
    }
    const subInp = document.createElement("input");
    subInp.type = "text";
    subInp.className = "mmx-hw__input";
    subInp.style.width = "120px";
    subInp.placeholder = "subfolder";

    const nameInp = document.createElement("input");
    nameInp.type = "text";
    nameInp.className = "mmx-hw__input";
    nameInp.style.flex = "1 1 180px";
    nameInp.placeholder = "Video filename (e.g. h3_00012.mp4)";

    const btnRecent = document.createElement("button");
    btnRecent.type = "button";
    btnRecent.className = "mmx-hw__btn mmx-hw__btn--sm";
    btnRecent.textContent = "Latest output";
    btnRecent.title = "Fill from latest video output in ComfyUI history";

    vidRow.append(typeSel, subInp, nameInp, btnRecent);

    const optRow = document.createElement("div");
    optRow.className = "mmx-hw__row";
    optRow.style.justifyContent = "space-between";
    optRow.style.flexWrap = "wrap";

    const optLeft = document.createElement("div");
    optLeft.className = "mmx-hw__row";
    optLeft.style.flexWrap = "wrap";
    const sampLbl = document.createElement("label");
    sampLbl.className = "mmx-hw__row";
    sampLbl.style.fontSize = "11px";
    const sampInp = document.createElement("input");
    sampInp.type = "number";
    sampInp.className = "mmx-hw__input";
    sampInp.min = "1";
    sampInp.max = "24";
    sampInp.value = "8";
    sampInp.style.width = "54px";
    sampLbl.append(document.createTextNode("Frames:"), sampInp);

    const twoPassLbl = document.createElement("label");
    twoPassLbl.className = "mmx-hw__row";
    twoPassLbl.style.fontSize = "11px";
    twoPassLbl.style.cursor = "pointer";
    const twoPassChk = document.createElement("input");
    twoPassChk.type = "checkbox";
    twoPassChk.onchange = () => { sampInp.disabled = twoPassChk.checked; };
    twoPassLbl.append(twoPassChk, document.createTextNode("Two-pass stability"));

    const refsLbl = document.createElement("label");
    refsLbl.className = "mmx-hw__row";
    refsLbl.style.fontSize = "11px";
    refsLbl.style.cursor = "pointer";
    const refsChk = document.createElement("input");
    refsChk.type = "checkbox";
    refsChk.checked = true;
    refsLbl.append(refsChk, document.createTextNode("Include reference pictures"));

    optLeft.append(sampLbl, twoPassLbl, refsLbl);

    const btnRun = document.createElement("button");
    btnRun.type = "button";
    btnRun.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--primary";
    btnRun.append(createIcon("judge", 14), document.createTextNode("Judge video"));

    optRow.append(optLeft, btnRun);
    form.append(vidRow, optRow);

    const resHost = document.createElement("div");
    resHost.style.display = "flex";
    resHost.style.flexDirection = "column";
    resHost.style.gap = "8px";

    root.append(form, resHost);

    let activeJobId = null;
    let cancelling = false;
    let pollTimer = null;

    const clearPoll = () => {
        if (pollTimer) {
            clearTimeout(pollTimer);
            pollTimer = null;
        }
    };

    function syncBtn() {
        btnRun.textContent = "";
        if (activeJobId) {
            btnRun.classList.remove("mmx-hw__btn--primary");
            btnRun.classList.add("mmx-hw__btn--danger");
            btnRun.textContent = cancelling ? "Cancelling…" : "Cancel judge";
        } else {
            btnRun.classList.remove("mmx-hw__btn--danger");
            btnRun.classList.add("mmx-hw__btn--primary");
            btnRun.append(createIcon("judge", 14), document.createTextNode("Judge video"));
        }
    }

    btnRecent.onclick = async () => {
        try {
            const resp = await api.fetchApi("/history?max_items=15", { cache: "no-store" });
            const hist = await resp.json();
            const entries = Object.values(hist || {}).reverse();
            for (const entry of entries) {
                const outputs = entry?.outputs || {};
                for (const nodeOut of Object.values(outputs)) {
                    const list = nodeOut?.gifs || nodeOut?.videos || [];
                    const vid = list.find((x) => x && (x.filename || x.name));
                    if (vid) {
                        typeSel.value = vid.type || "output";
                        subInp.value = vid.subfolder || "";
                        nameInp.value = vid.filename || vid.name;
                        onStatus?.(`Selected ${nameInp.value}`, "ok");
                        return;
                    }
                }
            }
            onStatus?.("No video output found in recent ComfyUI history.", "warn");
        } catch (_e) {
            onStatus?.("Could not read ComfyUI history.", "warn");
        }
    };

    function renderJudgeResult(rawJudge) {
        resHost.textContent = "";
        const s = summarizeJudgePayload(rawJudge);

        const hdr = document.createElement("div");
        hdr.className = "mmx-hw__row";
        hdr.style.flexWrap = "wrap";

        const scorePill = document.createElement("span");
        scorePill.className = "mmx-hw__pill";
        scorePill.textContent = s.notRun ? "NOT RUN" : `Score: ${s.scoreLabel}`;
        if (!s.notRun) {
            scorePill.dataset.tone = s.scorePct >= 80 ? "ok" : s.scorePct >= 50 ? "warn" : "danger";
        }
        hdr.appendChild(scorePill);

        if (s.stability != null) {
            const stP = document.createElement("span");
            stP.className = "mmx-hw__pill";
            stP.textContent = `Stability: ${Math.round(s.stability * 100)}%`;
            hdr.appendChild(stP);
        }
        if (s.framesJudged > 0) {
            const fr = document.createElement("span");
            fr.className = "mmx-hw__subcopy";
            fr.textContent = `${s.framesJudged}/${s.framesTotal || "?"} frames · ${s.judgeModel || "model"}`;
            hdr.appendChild(fr);
        }
        resHost.appendChild(hdr);

        if (s.notRun && s.reason) {
            const rEl = document.createElement("div");
            rEl.className = "mmx-hw__note";
            rEl.textContent = s.reason;
            resHost.appendChild(rEl);
        }

        // Spec §5: always show warnings next to the score
        for (const w of s.warnings) {
            const wn = document.createElement("div");
            wn.className = "mmx-hw__note";
            wn.textContent = `Warning: ${w}`;
            resHost.appendChild(wn);
        }

        if (s.suggestion && s.suggestion.instruction) {
            const sugBox = document.createElement("div");
            sugBox.className = "mmx-hw__ver-card";
            const st = document.createElement("strong");
            st.style.fontSize = "12px";
            st.textContent = "Judge suggestion for Refine";
            const txt = document.createElement("div");
            txt.className = "mmx-hw__finding-msg";
            txt.textContent = s.suggestion.instruction;
            const btnRef = document.createElement("button");
            btnRef.type = "button";
            btnRef.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--accent-soft";
            btnRef.style.alignSelf = "flex-start";
            btnRef.append(createIcon("refine", 14), document.createTextNode("Send to Refine box"));
            btnRef.onclick = () => openRefineWith?.(s.suggestion.instruction);
            sugBox.append(st, txt, btnRef);
            resHost.appendChild(sugBox);
        }

        if (s.clauses.length) {
            const list = document.createElement("div");
            list.className = "mmx-hw__clause-list";
            for (const c of s.clauses) {
                const row = document.createElement("div");
                row.className = "mmx-hw__clause-row";
                const top = document.createElement("div");
                top.className = "mmx-hw__row";
                top.style.justifyContent = "space-between";
                const left = document.createElement("div");
                left.className = "mmx-hw__row";
                const vPill = document.createElement("span");
                vPill.className = "mmx-hw__pill";
                vPill.textContent = c.verdict;
                vPill.dataset.tone = c.verdict === "present" ? "ok" : c.verdict === "absent" ? "danger" : (c.verdict === "partial" || c.verdict === "unsure") ? "warn" : "";
                const kPill = document.createElement("span");
                kPill.className = "mmx-hw__pill";
                kPill.textContent = c.kind || "clause";
                left.append(vPill, kPill);
                if (c.ref) {
                    const rp = document.createElement("span");
                    rp.className = "mmx-hw__subcopy";
                    rp.textContent = c.ref;
                    left.appendChild(rp);
                }
                top.appendChild(left);
                const cText = document.createElement("div");
                cText.className = "mmx-hw__finding-msg";
                cText.textContent = c.text;
                row.append(top, cText);
                if (c.reason) {
                    const cReas = document.createElement("div");
                    cReas.className = "mmx-hw__subcopy";
                    cReas.textContent = c.reason;
                    row.appendChild(cReas);
                }
                list.appendChild(row);
            }
            resHost.appendChild(list);
        }
    }

    function pollJudge(jobId) {
        clearPoll();
        const step = async () => {
            if (!root.isConnected || activeJobId !== jobId) return;
            const res = await apiCall(`/job/${encodeURIComponent(jobId)}`);
            if (!res.ok) {
                activeJobId = null;
                cancelling = false;
                syncBtn();
                onError?.(res.error);
                return;
            }
            if (res.state === "done") {
                activeJobId = null;
                cancelling = false;
                syncBtn();
                renderJudgeResult(res.judge || res.result?.judge);
                return;
            }
            if (res.state === "failed" || res.state === "cancelled") {
                activeJobId = null;
                cancelling = false;
                syncBtn();
                if (res.error) onError?.(res.error, (host) => startJudge(host || ""));
                return;
            }
            pollTimer = setTimeout(step, 600);
        };
        pollTimer = setTimeout(step, 500);
    }

    async function startJudge(consentHost = "") {
        onError?.(null);
        const prompt = String(getPrompt() || "").trim();
        const vName = nameInp.value.trim();
        if (!prompt) { onError?.({ message: "Prompt editor is empty — nothing to judge." }); return; }
        if (!vName) { onError?.({ message: "Enter a video filename or click Latest output." }); return; }
        if (state.provider === "template") {
            onError?.({ message: "The Template provider cannot judge videos. Choose a vision-capable model." });
            return;
        }
        const p = await app.graphToPrompt();
        const req = {
            provider: state.provider,
            model: state.model,
            base_url: state.base_url,
            api_key_env: state.api_key_env,
            options: { ...(state.options || {}) },
        };
        if (consentHost) req.consent_host = String(consentHost);
        const body = {
            request: req,
            prompt,
            video: { name: vName, subfolder: subInp.value.trim(), type: typeSel.value },
            samples: Math.max(1, Math.min(24, Math.round(Number(sampInp.value) || 8))),
            two_pass: twoPassChk.checked,
            capture_id: refsChk.checked ? String(state.capture_id || "") : "",
            graph: p.output,
            client_id: api.clientId || "",
            allow_now: canRunNow(state.provider),
        };
        const res = await apiCall("/judge", { method: "POST", body });
        if (!res.ok) {
            onError?.(res.error, (host) => startJudge(host || ""));
            return;
        }
        activeJobId = res.job_id;
        cancelling = false;
        syncBtn();
        resHost.textContent = "Judging video against prompt clauses…";

        if (res.lane !== "now" && res.queue) {
            try {
                const qRes = await queuePartial(p, res.queue);
                await apiCall(`/job/${encodeURIComponent(res.job_id)}/queued`, {
                    method: "POST",
                    body: { prompt_id: qRes.prompt_id },
                });
            } catch (err) {
                await apiCall(`/job/${encodeURIComponent(res.job_id)}/cancel`, { method: "POST", body: {} });
                activeJobId = null;
                syncBtn();
                onError?.({ message: String(err?.message || err) });
                return;
            }
        }
        pollJudge(res.job_id);
    }

    btnRun.onclick = async () => {
        if (activeJobId) {
            if (cancelling) return;
            cancelling = true;
            syncBtn();
            await apiCall(`/job/${encodeURIComponent(activeJobId)}/cancel`, { method: "POST", body: {} });
            pollJudge(activeJobId);
            return;
        }
        startJudge();
    };

    const initHint = document.createElement("div");
    initHint.className = "mmx-hw__subcopy";
    initHint.textContent = "Compare a rendered output video against every clause in your prompt using a vision model.";
    resHost.appendChild(initHint);

    return {
        el: root,
        destroy() { clearPoll(); },
    };
}
