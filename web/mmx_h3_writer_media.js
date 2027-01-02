/**
 * mmx_h3_writer_media.js — Media Tools modal (Crop, Trim, Frame, Audio, Collage with live
 * plan_only layout preview, 300 ms /media/job polling, Send-to-Loader) AND
 * "What the model sees" video filmstrip inspector (GET /capture/{id}/sees/{n}).
 *
 * Implements `suite_design/API_writer_media.md` §1 & §2.
 * Zero innerHTML, zero raw #hex, zero timers after destroy().
 * License: GPL-3.0 (ComfyUI-MiniMaxSuite)
 */
import { createIcon } from "./mmx_h3_writer_icons.js";
import { WRITER_RATIOS, WRITER_ROUTE_PREFIX } from "./mmx_h3_writer_core.js";

export function createMediaToolsController(ctx) {
    const {
        state,
        api,
        apiCall,
        onError,
        onStatus,
        onAddGeneratedFile,
        onSendToLoader,
    } = ctx;

    const backdrop = document.createElement("div");
    backdrop.className = "mmx-hw__modal-backdrop";
    backdrop.hidden = true;

    const modal = document.createElement("div");
    modal.className = "mmx-hw__modal";
    modal.setAttribute("role", "dialog");
    modal.setAttribute("aria-modal", "true");
    backdrop.appendChild(modal);

    let mediaPollTimer = null;
    let activeMediaJobId = null;
    let cancellingMediaJob = false;

    const clearMediaPoll = () => {
        if (mediaPollTimer) {
            clearTimeout(mediaPollTimer);
            mediaPollTimer = null;
        }
    };

    const closeModal = () => {
        clearMediaPoll();
        backdrop.hidden = true;
        modal.textContent = "";
    };

    backdrop.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        if (e.target === backdrop) closeModal();
    });

    function buildModalHeader(titleText, subtitleText = "") {
        const hdr = document.createElement("div");
        hdr.className = "mmx-hw__row";
        hdr.style.justifyContent = "space-between";
        const left = document.createElement("div");
        const t = document.createElement("div");
        t.className = "mmx-hw__heading";
        t.textContent = titleText;
        left.appendChild(t);
        if (subtitleText) {
            const sub = document.createElement("div");
            sub.className = "mmx-hw__subcopy";
            sub.textContent = subtitleText;
            left.appendChild(sub);
        }
        const closeBtn = document.createElement("button");
        closeBtn.type = "button";
        closeBtn.className = "mmx-hw__icon-btn";
        closeBtn.setAttribute("aria-label", "Close dialog");
        closeBtn.appendChild(createIcon("close", 15));
        closeBtn.onclick = closeModal;
        hdr.append(left, closeBtn);
        return hdr;
    }

    function fileObjFromRef(ref, pickedIdx) {
        if (pickedIdx >= 0 && state.pickedFiles[pickedIdx]) {
            const f = state.pickedFiles[pickedIdx];
            return {
                kind: f.kind || ref.kind || "image",
                name: f.name,
                subfolder: f.subfolder ?? "",
                type: f.type || "input",
            };
        }
        if (ref?.file && ref.file.name) return ref.file;
        if (ref?.name) {
            return {
                kind: ref.kind || "image",
                name: ref.name,
                subfolder: ref.subfolder ?? "",
                type: ref.type || "input",
            };
        }
        return null;
    }

    function mediaViewUrl(file, { frame = 0, side = 1024 } = {}) {
        const q = new URLSearchParams({
            kind: String(file.kind || "image"),
            name: String(file.name || ""),
            subfolder: String(file.subfolder ?? ""),
            type: String(file.type || "input"),
            side: String(side),
        });
        if (file.kind === "video") q.set("frame", String(Math.max(0, Math.round(Number(frame) || 0))));
        const rel = `${WRITER_ROUTE_PREFIX}/media/view?${q.toString()}`;
        return api?.apiURL ? api.apiURL(rel) : rel;
    }

    // ── 1. "What the model sees" Filmstrip Modal (GET /capture/{id}/sees/{n}) ─────────────
    async function openSeesModal(ref) {
        if (!state.capture_id || ref?.n == null) {
            onError?.({ message: "Prepare or capture references first to inspect what the model sees." });
            return;
        }
        if (ref.kind === "audio") {
            onStatus?.("Audio references do not have visual frames.", "warn");
            return;
        }
        modal.textContent = "";
        backdrop.hidden = false;
        modal.appendChild(buildModalHeader(`What the model sees — ${ref.tag || "Reference"}`, "Loading exact frames sent to the prompt model…"));

        const body = document.createElement("div");
        body.style.display = "flex";
        body.style.flexDirection = "column";
        body.style.gap = "10px";
        modal.appendChild(body);

        const res = await apiCall(`/capture/${encodeURIComponent(state.capture_id)}/sees/${encodeURIComponent(ref.n)}`);
        if (!res.ok) {
            body.textContent = res.error?.message || "Could not load model view.";
            return;
        }

        const pills = document.createElement("div");
        pills.className = "mmx-hw__row";
        pills.style.flexWrap = "wrap";
        const addPill = (txt, tone = "") => {
            const p = document.createElement("span");
            p.className = "mmx-hw__pill";
            if (tone) p.dataset.tone = tone;
            p.textContent = txt;
            pills.appendChild(p);
        };
        if (res.sent_width && res.sent_height) addPill(`Sent: ${res.sent_width}×${res.sent_height}`);
        if (res.bytes) addPill(`${(res.bytes / 1024).toFixed(1)} KB`);
        if (res.used_frames != null && res.total_frames != null) {
            addPill(`Used ${res.used_frames} / ${res.total_frames} frames`);
        }
        if (res.columns && res.rows) addPill(`Sheet ${res.columns}×${res.rows}`);
        if (res.frame_sure === false) addPill("Estimated frame numbers (VFR)", "warn");
        body.appendChild(pills);

        if (res.note) {
            const nt = document.createElement("div");
            nt.className = "mmx-hw__note";
            nt.textContent = String(res.note);
            body.appendChild(nt);
        }

        const grid = document.createElement("div");
        grid.className = "mmx-hw__sees-grid";
        for (const f of (Array.isArray(res.frames) ? res.frames : [])) {
            const cell = document.createElement("div");
            cell.className = "mmx-hw__sees-cell";
            const img = document.createElement("img");
            img.src = api?.apiURL ? api.apiURL(f.image) : f.image;
            img.alt = f.label || `Frame ${f.k}`;
            const cap = document.createElement("div");
            cap.className = "mmx-hw__subcopy";
            const fTxt = f.frame != null ? `f${f.frame}` : "still";
            const sTxt = f.seconds != null ? ` · ${Number(f.seconds).toFixed(3)}s` : "";
            cap.textContent = `#${f.label ?? (f.k + 1)} · ${fTxt}${sTxt}`;
            cell.append(img, cap);
            grid.appendChild(cell);
        }
        body.appendChild(grid);
    }

    // ── Shared /media/make + /media/job/{id} runner (300 ms poll) ─────────────────────────
    async function runMediaJob(makeBody, statusEl, progressEl, resultHost, btnRun, btnCancel) {
        clearMediaPoll();
        resultHost.textContent = "";
        cancellingMediaJob = false;
        statusEl.textContent = "Starting media job…";
        btnRun.disabled = true;

        const res = await apiCall("/media/make", { method: "POST", body: makeBody });
        if (!res.ok) {
            btnRun.disabled = false;
            statusEl.textContent = res.error?.message || "Media job refused.";
            onError?.(res.error);
            return;
        }
        activeMediaJobId = res.job_id;
        btnCancel.style.display = "";

        const step = async () => {
            if (backdrop.hidden || !activeMediaJobId) return;
            const jRes = await apiCall(`/media/job/${encodeURIComponent(activeMediaJobId)}`);
            if (!jRes.ok) {
                btnRun.disabled = false;
                btnCancel.style.display = "none";
                statusEl.textContent = jRes.error?.message || "Media job error.";
                activeMediaJobId = null;
                return;
            }
            const pct = Math.round(Math.max(0, Math.min(1, Number(jRes.progress ?? 0))) * 100);
            progressEl.textContent = `${jRes.state} · ${pct}%`;
            if (jRes.state === "done" && jRes.result) {
                btnRun.disabled = false;
                btnCancel.style.display = "none";
                activeMediaJobId = null;
                statusEl.textContent = `Done: ${jRes.result.file?.name || ""}`;
                renderMediaResult(jRes.result, resultHost);
                return;
            }
            if (jRes.state === "failed" || jRes.state === "cancelled") {
                btnRun.disabled = false;
                btnCancel.style.display = "none";
                activeMediaJobId = null;
                statusEl.textContent = jRes.error?.message || `Job ${jRes.state}.`;
                return;
            }
            mediaPollTimer = setTimeout(step, 300);
        };
        mediaPollTimer = setTimeout(step, 300);
    }

    function renderMediaResult(result, host) {
        host.textContent = "";
        const card = document.createElement("div");
        card.className = "mmx-hw__ver-card";
        const info = result.info || {};
        const head = document.createElement("div");
        head.className = "mmx-hw__row";
        head.style.justifyContent = "space-between";
        head.style.flexWrap = "wrap";
        const title = document.createElement("strong");
        title.style.fontSize = "12px";
        title.textContent = `${result.file?.name || "Output"} ${info.width && info.height ? `(${info.width}×${info.height})` : ""}`;
        const acts = document.createElement("div");
        acts.className = "mmx-hw__row";
        const btnAdd = document.createElement("button");
        btnAdd.type = "button";
        btnAdd.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--primary";
        btnAdd.textContent = "Add to Media cards";
        btnAdd.onclick = async () => {
            await onAddGeneratedFile?.(result.file);
            closeModal();
        };
        const btnLoader = document.createElement("button");
        btnLoader.type = "button";
        btnLoader.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--accent-soft";
        btnLoader.textContent = `Send to ${result.loader?.class || "Loader"}`;
        btnLoader.onclick = () => {
            onSendToLoader?.(result);
        };
        acts.append(btnAdd, btnLoader);
        head.append(title, acts);
        card.appendChild(head);

        if (Array.isArray(result.notes) && result.notes.length) {
            for (const n of result.notes) {
                const nt = document.createElement("div");
                nt.className = "mmx-hw__note";
                nt.textContent = String(n);
                card.appendChild(nt);
            }
        }
        host.appendChild(card);
    }

    // ── 2. Media Op Modal (Crop / Trim / Frame / Audio) ───────────────────────────────────
    async function openMediaOpModal(ref, pickedIdx, initialOp = "crop") {
        const file = fileObjFromRef(ref, pickedIdx);
        if (!file) {
            onError?.({ message: "This reference is from a live graph tensor — drop or save it as a file to crop/trim it." });
            return;
        }
        modal.textContent = "";
        backdrop.hidden = false;
        modal.appendChild(buildModalHeader(`Media Tool — ${file.name}`, "Reads original full precision; writes a new file in output/h3_writer/"));

        const infoRow = document.createElement("div");
        infoRow.className = "mmx-hw__row";
        infoRow.style.flexWrap = "wrap";
        infoRow.textContent = "Inspecting media…";
        modal.appendChild(infoRow);

        const infoRes = await apiCall("/media/info", { method: "POST", body: { file } });
        infoRow.textContent = "";
        if (!infoRes.ok) {
            infoRow.textContent = infoRes.error?.message || "Could not inspect media.";
            return;
        }

        const addMetaPill = (txt, tone = "") => {
            const p = document.createElement("span");
            p.className = "mmx-hw__pill";
            if (tone) p.dataset.tone = tone;
            p.textContent = txt;
            infoRow.appendChild(p);
        };
        if (infoRes.width && infoRes.height) addMetaPill(`${infoRes.width}×${infoRes.height}`);
        if (infoRes.frames != null) addMetaPill(`${infoRes.frames} frames @ ${Number(infoRes.fps || 24).toFixed(3)} fps`);
        if (infoRes.seconds != null) addMetaPill(`${Number(infoRes.seconds).toFixed(2)}s`);
        if (infoRes.depth) addMetaPill(`${infoRes.depth}-bit`);
        if (infoRes.hdr) addMetaPill(`HDR (${infoRes.hdr})`, "warn");
        if (infoRes.has_alpha) addMetaPill("Alpha");
        if (infoRes.alpha_unread) addMetaPill("VP8/VP9 alpha cannot be read — output has no alpha", "warn");
        if (infoRes.browser_plays === false) addMetaPill("Server frame preview", "");

        const allowedOps = file.kind === "image"
            ? ["crop"]
            : file.kind === "audio"
                ? ["audio"]
                : ["trim", "crop", "frame", "audio"];
        let activeOp = allowedOps.includes(initialOp) ? initialOp : allowedOps[0];

        const opBar = document.createElement("div");
        opBar.className = "mmx-hw__seg";
        const opBtns = new Map();
        const opLabels = { crop: "Crop", trim: "Trim video", frame: "Extract frame", audio: "Extract / Trim audio" };
        for (const op of allowedOps) {
            const b = document.createElement("button");
            b.type = "button";
            b.className = "mmx-hw__seg-btn";
            b.textContent = opLabels[op];
            b.setAttribute("aria-pressed", String(op === activeOp));
            b.onclick = () => {
                activeOp = op;
                for (const [k, btn] of opBtns) btn.setAttribute("aria-pressed", String(k === op));
                syncOpControls();
            };
            opBtns.set(op, b);
            opBar.appendChild(b);
        }
        modal.appendChild(opBar);

        // Preview stage (for image/video)
        const stage = document.createElement("div");
        stage.className = "mmx-hw__media-stage";
        const previewImg = document.createElement("img");
        previewImg.alt = file.name;
        if (file.kind !== "audio") {
            previewImg.src = mediaViewUrl(file, { frame: 0, side: 1024 });
            stage.appendChild(previewImg);
            modal.appendChild(stage);
        }

        // Inputs
        const fullW = Number(infoRes.width || 1024);
        const fullH = Number(infoRes.height || 1024);
        const maxFrame = Math.max(0, Number(infoRes.frames || 1) - 1);
        const maxSec = Number(infoRes.seconds || 10);

        const mkField = (lbl, val, min, max, step = 1) => {
            const wrap = document.createElement("label");
            wrap.className = "mmx-hw__field";
            const s = document.createElement("span");
            s.className = "mmx-hw__subcopy";
            s.textContent = lbl;
            const inp = document.createElement("input");
            inp.type = "number";
            inp.className = "mmx-hw__input";
            inp.min = String(min);
            inp.max = String(max);
            inp.step = String(step);
            inp.value = String(val);
            wrap.append(s, inp);
            return { wrap, inp };
        };

        const cropBox = document.createElement("div");
        cropBox.style.display = "grid";
        cropBox.style.gridTemplateColumns = "repeat(4, 1fr)";
        cropBox.style.gap = "8px";
        const fX = mkField("Crop X", 0, 0, fullW - 1);
        const fY = mkField("Crop Y", 0, 0, fullH - 1);
        const fW = mkField("Crop W", fullW, 1, fullW);
        const fH = mkField("Crop H", fullH, 1, fullH);
        cropBox.append(fX.wrap, fY.wrap, fW.wrap, fH.wrap);

        const useCropLbl = document.createElement("label");
        useCropLbl.className = "mmx-hw__row";
        useCropLbl.style.fontSize = "11px";
        const useCropChk = document.createElement("input");
        useCropChk.type = "checkbox";
        useCropChk.checked = false;
        useCropLbl.append(useCropChk, document.createTextNode("Also apply crop box"));

        const trimBox = document.createElement("div");
        trimBox.style.display = "grid";
        trimBox.style.gridTemplateColumns = "1fr 1fr auto";
        trimBox.style.gap = "8px";
        trimBox.style.alignItems = "end";
        const fFirst = mkField("First frame (0-based)", 0, 0, maxFrame);
        const fLast = mkField("Last frame (included)", maxFrame, 0, maxFrame);
        const soundLbl = document.createElement("label");
        soundLbl.className = "mmx-hw__row";
        soundLbl.style.fontSize = "11px";
        const soundChk = document.createElement("input");
        soundChk.type = "checkbox";
        soundChk.checked = Boolean(infoRes.has_sound);
        soundLbl.append(soundChk, document.createTextNode("Keep sound"));
        trimBox.append(fFirst.wrap, fLast.wrap, soundLbl);

        const frameBox = document.createElement("div");
        frameBox.className = "mmx-hw__row";
        const fFrame = mkField("Frame number (0-based)", 0, 0, maxFrame);
        const btnPreviewFrame = document.createElement("button");
        btnPreviewFrame.type = "button";
        btnPreviewFrame.className = "mmx-hw__btn mmx-hw__btn--sm";
        btnPreviewFrame.textContent = "Preview frame";
        btnPreviewFrame.onclick = () => {
            previewImg.src = mediaViewUrl(file, { frame: Number(fFrame.inp.value) || 0, side: 1024 });
        };
        frameBox.append(fFrame.wrap, btnPreviewFrame);

        const audioSecBox = document.createElement("div");
        audioSecBox.style.display = "grid";
        audioSecBox.style.gridTemplateColumns = "1fr 1fr";
        audioSecBox.style.gap = "8px";
        const fStart = mkField("Start (seconds)", 0, 0, maxSec, 0.05);
        const fEnd = mkField("End (seconds)", Number(maxSec.toFixed(2)), 0, maxSec, 0.05);
        audioSecBox.append(fStart.wrap, fEnd.wrap);

        modal.append(cropBox, useCropLbl, trimBox, frameBox, audioSecBox);

        const syncOpControls = () => {
            const isCropOnly = activeOp === "crop";
            const isTrim = activeOp === "trim";
            const isFrame = activeOp === "frame";
            const isAudio = activeOp === "audio";
            useCropLbl.style.display = (isTrim || isFrame) ? "flex" : "none";
            cropBox.style.display = (isCropOnly || ((isTrim || isFrame) && useCropChk.checked)) ? "grid" : "none";
            trimBox.style.display = (isTrim || (isAudio && file.kind === "video")) ? "grid" : "none";
            soundLbl.style.display = isTrim ? "flex" : "none";
            frameBox.style.display = isFrame ? "flex" : "none";
            audioSecBox.style.display = (isAudio && file.kind === "audio") ? "grid" : "none";
        };
        useCropChk.onchange = syncOpControls;
        syncOpControls();

        const footer = document.createElement("div");
        footer.className = "mmx-hw__row";
        footer.style.justifyContent = "space-between";
        const statusEl = document.createElement("span");
        statusEl.className = "mmx-hw__subcopy";
        const progressEl = document.createElement("span");
        progressEl.className = "mmx-hw__pill";
        progressEl.textContent = "Ready";
        const acts = document.createElement("div");
        acts.className = "mmx-hw__row";
        const btnCancel = document.createElement("button");
        btnCancel.type = "button";
        btnCancel.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--danger";
        btnCancel.textContent = "Cancel job";
        btnCancel.style.display = "none";
        btnCancel.onclick = async () => {
            if (!activeMediaJobId || cancellingMediaJob) return;
            cancellingMediaJob = true;
            statusEl.textContent = "Cancelling…";
            await apiCall(`/media/job/${encodeURIComponent(activeMediaJobId)}/cancel`, { method: "POST", body: {} });
            // Keep polling until state is final ("running" means too late -> finishes as done)
        };
        const btnRun = document.createElement("button");
        btnRun.type = "button";
        btnRun.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--primary";
        btnRun.textContent = "Make new file";
        btnRun.onclick = () => {
            const cropObj = {
                x: Math.max(0, Math.round(Number(fX.inp.value) || 0)),
                y: Math.max(0, Math.round(Number(fY.inp.value) || 0)),
                w: Math.max(1, Math.round(Number(fW.inp.value) || fullW)),
                h: Math.max(1, Math.round(Number(fH.inp.value) || fullH)),
            };
            let makeBody = { op: activeOp, file };
            if (activeOp === "crop") {
                makeBody.crop = cropObj;
            } else if (activeOp === "trim") {
                makeBody.first = Math.max(0, Math.round(Number(fFirst.inp.value) || 0));
                makeBody.last = Math.max(makeBody.first, Math.round(Number(fLast.inp.value) || maxFrame));
                makeBody.crop = useCropChk.checked ? cropObj : null;
                makeBody.sound = soundChk.checked;
            } else if (activeOp === "frame") {
                makeBody.frame = Math.max(0, Math.round(Number(fFrame.inp.value) || 0));
                makeBody.crop = useCropChk.checked ? cropObj : null;
            } else if (activeOp === "audio") {
                if (file.kind === "video") {
                    makeBody.first = Math.max(0, Math.round(Number(fFirst.inp.value) || 0));
                    makeBody.last = Math.max(makeBody.first, Math.round(Number(fLast.inp.value) || maxFrame));
                } else {
                    makeBody.start = Math.max(0, Number(fStart.inp.value) || 0);
                    makeBody.end = Math.max(makeBody.start, Number(fEnd.inp.value) || maxSec);
                }
            }
            runMediaJob(makeBody, statusEl, progressEl, resultHost, btnRun, btnCancel);
        };
        acts.append(btnCancel, btnRun);
        footer.append(statusEl, progressEl, acts);

        const resultHost = document.createElement("div");
        modal.append(footer, resultHost);
    }

    // ── 3. Collage Builder Modal (with live plan_only: true layout preview) ───────────────
    async function openCollageModal() {
        const imgs = state.pickedFiles.filter((f) => f.kind === "image").slice(0, 9);
        if (!imgs.length) {
            onError?.({ message: "Add 1 to 9 dropped image files first to build a collage." });
            return;
        }
        modal.textContent = "";
        backdrop.hidden = false;
        modal.appendChild(buildModalHeader(`Collage Builder (${imgs.length} picture${imgs.length === 1 ? "" : "s"})`, "Never crops images; live layout preview via plan_only"));

        const ctrlRow = document.createElement("div");
        ctrlRow.style.display = "grid";
        ctrlRow.style.gridTemplateColumns = "repeat(4, 1fr)";
        ctrlRow.style.gap = "8px";

        const layoutSel = document.createElement("select");
        layoutSel.className = "mmx-hw__select";
        for (const opt of ["auto", "2", "3", "grid", "row", "column"]) {
            const o = document.createElement("option");
            o.value = opt;
            o.textContent = `Layout: ${opt}`;
            layoutSel.appendChild(o);
        }
        const ratioSel = document.createElement("select");
        ratioSel.className = "mmx-hw__select";
        for (const r of ["auto", ...WRITER_RATIOS.filter(Boolean)]) {
            const o = document.createElement("option");
            o.value = r;
            o.textContent = `Ratio: ${r}`;
            ratioSel.appendChild(o);
        }
        const gapInp = document.createElement("input");
        gapInp.type = "number";
        gapInp.className = "mmx-hw__input";
        gapInp.min = "0";
        gapInp.max = "64";
        gapInp.value = "16";
        gapInp.title = "Gap px (0–64)";

        const sideInp = document.createElement("input");
        sideInp.type = "number";
        sideInp.className = "mmx-hw__input";
        sideInp.min = "256";
        sideInp.max = "4096";
        sideInp.step = "64";
        sideInp.value = "1536";
        sideInp.title = "Longest side (256–4096)";

        ctrlRow.append(layoutSel, ratioSel, gapInp, sideInp);
        modal.appendChild(ctrlRow);

        const planCanvas = document.createElement("div");
        planCanvas.className = "mmx-hw__media-stage";
        planCanvas.style.minHeight = "200px";
        modal.appendChild(planCanvas);

        const makePayload = (planOnly) => ({
            op: "collage",
            items: imgs.map((f) => ({ file: { kind: "image", name: f.name, subfolder: f.subfolder ?? "", type: f.type || "input" }, weight: 1 })),
            layout: layoutSel.value,
            ratio: ratioSel.value,
            gap: Math.max(0, Math.min(64, Math.round(Number(gapInp.value) || 16))),
            background: "transparent",
            side: Math.max(256, Math.min(4096, Math.round(Number(sideInp.value) || 1536))),
            ...(planOnly ? { plan_only: true } : {}),
        });

        const refreshPlan = async () => {
            const pRes = await apiCall("/media/make", { method: "POST", body: makePayload(true) });
            planCanvas.textContent = "";
            if (!pRes.ok || !pRes.canvas) {
                planCanvas.textContent = pRes.error?.message || "Layout preview unavailable.";
                return;
            }
            const cw = Number(pRes.canvas.w || 1600);
            const ch = Number(pRes.canvas.h || 900);
            const scale = Math.min(520 / cw, 190 / ch);
            const box = document.createElement("div");
            box.style.position = "relative";
            box.style.width = `${Math.round(cw * scale)}px`;
            box.style.height = `${Math.round(ch * scale)}px`;
            box.style.border = "1px solid var(--cu-edge-strong)";
            box.style.background = "var(--cu-sunken)";
            (pRes.boxes || []).forEach((b, idx) => {
                const cell = document.createElement("div");
                cell.style.position = "absolute";
                cell.style.left = `${Math.round(b.x * scale)}px`;
                cell.style.top = `${Math.round(b.y * scale)}px`;
                cell.style.width = `${Math.max(8, Math.round(b.w * scale))}px`;
                cell.style.height = `${Math.max(8, Math.round(b.h * scale))}px`;
                cell.style.border = "1px solid var(--cu-accent)";
                cell.style.background = "color-mix(in srgb, var(--cu-accent) 18%, var(--cu-panel))";
                cell.style.display = "grid";
                cell.style.placeItems = "center";
                cell.style.fontSize = "11px";
                cell.textContent = `${idx + 1}`;
                cell.title = imgs[idx]?.name || `Item ${idx + 1}`;
                box.appendChild(cell);
            });
            planCanvas.appendChild(box);
        };

        layoutSel.onchange = refreshPlan;
        ratioSel.onchange = refreshPlan;
        gapInp.onchange = refreshPlan;
        sideInp.onchange = refreshPlan;
        refreshPlan();

        const footer = document.createElement("div");
        footer.className = "mmx-hw__row";
        footer.style.justifyContent = "space-between";
        const statusEl = document.createElement("span");
        statusEl.className = "mmx-hw__subcopy";
        const progressEl = document.createElement("span");
        progressEl.className = "mmx-hw__pill";
        progressEl.textContent = "Ready";
        const acts = document.createElement("div");
        acts.className = "mmx-hw__row";
        const btnCancel = document.createElement("button");
        btnCancel.type = "button";
        btnCancel.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--danger";
        btnCancel.textContent = "Cancel";
        btnCancel.style.display = "none";
        btnCancel.onclick = async () => {
            if (!activeMediaJobId || cancellingMediaJob) return;
            cancellingMediaJob = true;
            await apiCall(`/media/job/${encodeURIComponent(activeMediaJobId)}/cancel`, { method: "POST", body: {} });
        };
        const btnMake = document.createElement("button");
        btnMake.type = "button";
        btnMake.className = "mmx-hw__btn mmx-hw__btn--sm mmx-hw__btn--primary";
        btnMake.textContent = "Build collage";
        btnMake.onclick = () => runMediaJob(makePayload(false), statusEl, progressEl, resultHost, btnMake, btnCancel);
        acts.append(btnCancel, btnMake);
        footer.append(statusEl, progressEl, acts);

        const resultHost = document.createElement("div");
        modal.append(footer, resultHost);
    }

    return {
        el: backdrop,
        openSeesModal,
        openMediaOpModal,
        openCollageModal,
        closeModal,
        destroy() { closeModal(); },
    };
}
