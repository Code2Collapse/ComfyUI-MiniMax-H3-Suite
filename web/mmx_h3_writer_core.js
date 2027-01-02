/**
 * mmx_h3_writer_core.js — Pure JS helpers for the Floating H3 Prompt Writer window (L9.693).
 *
 * Zero DOM dependency so every helper can be unit-tested in Node.
 * License: GPL-3.0 (ComfyUI-MiniMaxSuite)
 */

export const WRITER_ROUTE_PREFIX = "/mmx/h3_writer";

export const WRITER_MODES = [
    "Reference",
    "Replacement",
    "V2VEdit",
    "Continuation",
    "T2VA",
    "I2VA",
    "FL2VA",
    "L2VA",
];

export const WRITER_MODE_GROUPS = [
    ["Reference", "Replacement", "V2VEdit", "Continuation"],
    ["T2VA", "I2VA", "FL2VA", "L2VA"],
];

export const OFFICIAL_GUIDES = [
    {
        id: "reference",
        title: "MiniMax H3 Reference Prompt Guide",
        modes: "Reference · Replacement · V2V Edit · Continuation",
        url: "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/bfc8ed0353f5a9733be73e6b2c98ec0948195b86/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md",
    },
    {
        id: "base",
        title: "MiniMax H3 Base Video Prompt Guide",
        modes: "T2VA · I2VA · FL2VA · L2VA",
        url: "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/bfc8ed0353f5a9733be73e6b2c98ec0948195b86/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md",
    },
];

export const WRITER_PROVIDERS = [
    { id: "ollama", label: "Ollama (local)" },
    { id: "template", label: "Template (no model)" },
    { id: "openai_compatible", label: "OpenAI-compatible" },
    { id: "openai", label: "OpenAI" },
    { id: "anthropic", label: "Anthropic" },
    { id: "gemini", label: "Gemini" },
];

export const WRITER_MEDIA_OPTIONS = [
    { id: "no_audio", label: "Send pictures, no sound" },
    { id: "send", label: "Send pictures + sound" },
    { id: "labels", label: "Labels only (no pictures leave)" },
];

export const WRITER_RATIOS = ["", "16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3", "21:9"];

export const REF2VA_CLASSES = new Set([
    "MiniMaxH3ReferenceToVideo",
    "MiniMaxH3_ImageAndReferenceToVideo",
]);

const KNOWN_PROMPT_WIDGETS = new Map([
    ["MiniMaxH3ReferenceToVideo", "prompt"],
    ["MiniMaxH3_ImageAndReferenceToVideo", "prompt"],
    ["MiniMaxH3_TaggedReferenceToVideo", "prompt"],
    ["CLIPTextEncode", "text"],
    ["CLIPTextEncodeSDXL", "text_g"],
    ["CLIPTextEncodeFlux", "clip_l"],
    ["PrimitiveStringMultiline", "value"],
    ["StringMultiline", "string"],
]);

const GENERIC_PROMPT_NAMES = new Set(["prompt", "text", "positive", "negative"]);
const ENV_VAR_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;
const SECRET_PREFIX_RE = /^(?:sk-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{16,}|gsk_[A-Za-z0-9_-]{12,}|hf_[A-Za-z0-9_-]{12,}|xai-[A-Za-z0-9_-]{12,}|Bearer\s+)/i;

/**
 * Detect whether a user accidentally pasted a raw API key instead of an env var name.
 * Empty string is allowed (uses server/provider default env var).
 */
export function isLikelySecretKey(value) {
    const s = String(value ?? "").trim();
    if (!s) return false;
    if (SECRET_PREFIX_RE.test(s)) return true;
    if (/\s/.test(s)) return true;
    if (!ENV_VAR_RE.test(s)) return true;
    return false;
}

/**
 * Return which right-pane controls are relevant for the selected provider.
 */
export function providerControlVisibility(provider) {
    const p = String(provider || "ollama");
    if (p === "template") {
        return {
            showModel: false,
            showBaseUrl: false,
            showApiKeyEnv: false,
            showMedia: false,
            showLocalGpu: false,
            showSamplingOpts: false,
        };
    }
    if (p === "ollama") {
        return {
            showModel: true,
            showBaseUrl: true,
            showApiKeyEnv: false,
            showMedia: true,
            showLocalGpu: true,
            showSamplingOpts: true,
        };
    }
    if (p === "openai_compatible") {
        return {
            showModel: true,
            showBaseUrl: true,
            showApiKeyEnv: true,
            showMedia: true,
            showLocalGpu: false,
            showSamplingOpts: true,
        };
    }
    // openai, anthropic, gemini
    return {
        showModel: true,
        showBaseUrl: false,
        showApiKeyEnv: true,
        showMedia: true,
        showLocalGpu: false,
        showSamplingOpts: true,
    };
}

function isWritableStringWidget(w) {
    if (!w || !w.name) return false;
    if (w.options?.hidden || w.disabled) return false;
    // Note: ComfyUI sets w.hidden = true on DOM-backed customtext widgets inside closed subgraphs;
    // allow customtext / multiline / known prompt names even when w.hidden is true.
    if (w.type === "converted-widget") return false;
    if (typeof w.value !== "string" && w.type !== "customtext") return false;
    if (w.type === "customtext" || w.options?.multiline) return true;
    return GENERIC_PROMPT_NAMES.has(String(w.name));
}

/**
 * Return writable prompt widget names on a single node (empty array if none).
 * Skips MiniMaxH3_H3PromptWriter internal widgets so it isn't mistaken for a target box.
 */
export function promptWidgetsOfNode(node) {
    if (!node) return [];
    const cls = String(node.type || node.comfyClass || "");
    if (cls === "MiniMaxH3_H3PromptWriter" || cls === "MiniMaxH3_PromptWriter") return [];
    const widgets = Array.isArray(node.widgets) ? node.widgets : [];
    const names = [];
    const preferred = KNOWN_PROMPT_WIDGETS.get(cls);
    if (preferred) {
        const pw = widgets.find((w) => w && w.name === preferred && !w.options?.hidden);
        if (pw) names.push(pw.name);
    }
    for (const w of widgets) {
        if (!isWritableStringWidget(w)) continue;
        if (!names.includes(w.name)) names.push(w.name);
    }
    return names;
}

/**
 * Walk rootGraph and nested subgraphs recursively to collect EVERY writable prompt box
 * (H3 Ref2VA .prompt, CLIPTextEncode .text, and other multiline prompt widgets).
 */
export function collectPromptTargets(rootGraph) {
    if (!rootGraph) return [];
    const out = [];
    const walk = (g, idPrefix, titlePrefix) => {
        const nodes = g?._nodes || g?.nodes || [];
        for (const n of nodes) {
            if (!n) continue;
            const idStr = String(n.id);
            const execId = idPrefix.length ? `${idPrefix.join(":")}:${idStr}` : idStr;
            const sub = n.subgraph || (typeof n.isSubgraphNode === "function" && n.isSubgraphNode() ? n.subgraph : null);
            if (sub) {
                const subName = String(n.title || n.type || `Subgraph ${idStr}`);
                walk(sub, [...idPrefix, idStr], [...titlePrefix, subName]);
                continue;
            }
            const cls = String(n.type || n.comfyClass || "");
            const wNames = promptWidgetsOfNode(n);
            const uofVal = String(widgetByName(n, "use_on_frames")?.value || "").trim();
            for (const widgetName of wNames) {
                const title = String(n.title || cls || `Node ${idStr}`);
                const inSubgraph = titlePrefix.length > 0;
                const prefixStr = inSubgraph ? `${titlePrefix.join(" › ")} › ` : "";
                const uofSuffix = uofVal ? ` [${uofVal.length > 22 ? `${uofVal.slice(0, 21)}…` : uofVal}]` : "";
                out.push({
                    id: execId,
                    nodeId: idStr,
                    title,
                    class: cls,
                    classType: cls,
                    widgetName,
                    isRef2VA: REF2VA_CLASSES.has(cls),
                    inSubgraph,
                    useOnFrames: uofVal,
                    label: `${prefixStr}${title} [${execId}].${widgetName}${uofSuffix}`,
                });
            }
        }
    };
    walk(rootGraph, [], []);
    // Put H3 Ref2VA nodes first, then CLIPTextEncode, then other prompt boxes
    out.sort((a, b) => {
        const rank = (t) => (t.isRef2VA ? 0 : t.classType.startsWith("CLIPTextEncode") ? 1 : 2);
        return rank(a) - rank(b);
    });
    return out;
}

/**
 * Walk rootGraph and nested subgraphs to compute the ComfyUI execution ID
 * (e.g. "18" at root, or "3:7:18" inside nested subgraphs) matching
 * app.graphToPrompt().output keys.
 */
export function findExecIdForNode(rootGraph, targetNode) {
    if (!rootGraph || !targetNode) return null;
    const walk = (g, prefix) => {
        const nodes = g?._nodes || g?.nodes || [];
        for (const n of nodes) {
            if (!n) continue;
            const idStr = String(n.id);
            const execId = prefix.length ? `${prefix.join(":")}:${idStr}` : idStr;
            if (n === targetNode) return execId;
            const sub = n.subgraph || (typeof n.isSubgraphNode === "function" && n.isSubgraphNode() ? n.subgraph : null);
            if (sub) {
                const found = walk(sub, [...prefix, idStr]);
                if (found) return found;
            }
        }
        return null;
    };
    return walk(rootGraph, []);
}

/**
 * Resolve a ":"-separated execution ID (e.g. "3:7:18") back to { node, graph, path }.
 */
export function findNodeByExecId(rootGraph, execId) {
    if (!rootGraph || execId === null || execId === undefined) return null;
    const parts = String(execId).split(":").filter(Boolean);
    if (!parts.length) return null;
    let curGraph = rootGraph;
    const path = [];
    for (let i = 0; i < parts.length; i++) {
        const part = parts[i];
        let node = curGraph?.getNodeById?.(part) || curGraph?.getNodeById?.(Number(part)) || null;
        if (!node) {
            const list = curGraph?._nodes || curGraph?.nodes || [];
            node = list.find((n) => n && String(n.id) === part) || null;
        }
        if (!node) return null;
        if (i === parts.length - 1) {
            return { node, graph: curGraph, path };
        }
        path.push(node);
        curGraph = node.subgraph || null;
        if (!curGraph) return null;
    }
    return null;
}

/**
 * Safely center the canvas on a node identified by execId (including inside subgraphs).
 */
export function centerOnExecId(appObj, execId) {
    const root = appObj?.rootGraph || appObj?.graph;
    const hit = findNodeByExecId(root, execId);
    if (!hit) return false;
    try {
        if (hit.path.length > 0 && typeof appObj?.canvas?.setGraph === "function") {
            appObj.canvas.setGraph(hit.graph);
        }
        if (typeof appObj?.canvas?.centerOnNode === "function") {
            appObj.canvas.centerOnNode(hit.node);
            return true;
        }
    } catch (_e) { /* ignore */ }
    return false;
}

/**
 * Verify both backend (GET /status) and frontend (api.queuePrompt or its prototype)
 * support partial_execution_targets.
 */
export function canQueuePartialExecution(statusData, apiOrFn) {
    if (statusData?.supports_partial_execution !== true) {
        return {
            ok: false,
            message: "This ComfyUI build does not support partial execution targets. Please update ComfyUI before using the H3 Prompt Writer window.",
        };
    }
    const fn = typeof apiOrFn === "function"
        ? apiOrFn
        : (Object.getPrototypeOf(apiOrFn || {})?.queuePrompt || apiOrFn?.queuePrompt);
    if (typeof fn !== "function" || !String(fn).includes("partial_execution_targets")) {
        return {
            ok: false,
            message: "This ComfyUI frontend does not pass partial_execution_targets. Please update ComfyUI before using the H3 Prompt Writer window.",
        };
    }
    return { ok: true, message: "" };
}

/**
 * Parse fetch response + raw text, treating an empty/non-JSON 403 as not_local.
 */
export function parseApiResponse(resp, rawText) {
    const status = Number(resp?.status ?? 0);
    const text = String(rawText ?? "").trim();
    if (status === 403 && !text) {
        return {
            v: 1,
            ok: false,
            error: {
                code: "not_local",
                message: "Access blocked (HTTP 403). Open ComfyUI on this machine via localhost or 127.0.0.1.",
                item: "",
                fix: { action: "none", label: "" },
            },
        };
    }
    if (text) {
        try {
            const data = JSON.parse(text);
            if (data && typeof data === "object") return data;
        } catch (_e) { /* fall through */ }
    }
    if (status === 403) {
        return {
            v: 1,
            ok: false,
            error: {
                code: "not_local",
                message: "Access blocked (HTTP 403). Open ComfyUI on this machine via localhost or 127.0.0.1.",
                item: "",
                fix: { action: "none", label: "" },
            },
        };
    }
    return {
        v: 1,
        ok: false,
        error: {
            code: "http_error",
            message: `HTTP ${status} ${resp?.statusText || ""}`.trim(),
            item: "",
            fix: { action: "retry", label: "Retry" },
        },
    };
}

/**
 * Build the Section 6 request object. consent_host is ONLY included when explicitly
 * passed for this single call; never read from persistent state.
 */
export function buildRequestObject(state, { consentHost = "" } = {}) {
    const opts = state?.options || {};
    const req = {
        capture_id: String(state?.capture_id || ""),
        brief: String(state?.brief || ""),
        mode: String(state?.mode || "Reference"),
        provider: String(state?.provider || "ollama"),
        model: String(state?.model || ""),
        base_url: String(state?.base_url || ""),
        api_key_env: String(state?.api_key_env || ""),
        media: String(state?.media || "no_audio"),
        video_role: String(state?.video_role || "auto"),
        trigger_line: String(state?.trigger_line || ""),
        negative: String(state?.negative || ""),
        options: {
            temperature: Number.isFinite(Number(opts.temperature)) ? Number(opts.temperature) : 0.7,
            max_tokens: Number.isFinite(Number(opts.max_tokens)) ? Math.round(Number(opts.max_tokens)) : 2048,
            seed: Number.isFinite(Number(opts.seed)) ? Math.round(Number(opts.seed)) : 0,
            timeout_s: Number.isFinite(Number(opts.timeout_s)) ? Math.round(Number(opts.timeout_s)) : 180,
            retries: Number.isFinite(Number(opts.retries)) ? Math.round(Number(opts.retries)) : 1,
            repair: opts.repair !== false,
            unload_after: opts.unload_after !== false,
            free_vram_first: opts.free_vram_first !== false,
        },
    };
    if (state?.seconds !== null && state?.seconds !== undefined && state?.seconds !== "" && Number.isFinite(Number(state.seconds))) {
        req.seconds = Number(state.seconds);
    }
    if (state?.ratio) {
        req.ratio = String(state.ratio);
    }
    if (consentHost) {
        req.consent_host = String(consentHost);
    }
    return req;
}

function widgetByName(node, name) {
    return (node?.widgets || []).find((w) => w && w.name === name) || null;
}

function writeWidgetValue(node, graph, widget, value, appObj) {
    const canvas = appObj?.canvas;
    try { canvas?.emitBeforeChange?.(); } catch (_e) { /* ignore */ }
    try { graph?.beforeChange?.(); } catch (_e) { /* ignore */ }
    try {
        widget.value = value;
        if (widget.inputEl && "value" in widget.inputEl) {
            widget.inputEl.value = value;
        }
        try { widget.callback?.(value, canvas, node, [0, 0], null); } catch (_e) { /* ignore */ }
        node?.setDirtyCanvas?.(true, true);
        graph?.setDirtyCanvas?.(true, true);
    } finally {
        try { graph?.afterChange?.(); } catch (_e) { /* ignore */ }
        try { canvas?.emitAfterChange?.(); } catch (_e) { /* ignore */ }
        try { appObj?.extensionManager?.workflow?.activeWorkflow?.changeTracker?.checkState?.(); } catch (_e) { /* ignore */ }
    }
}

/**
 * Apply generated prompt to the target node (any prompt widget, including inside subgraphs,
 * or its upstream editable text node). Never cuts a link silently.
 * Wraps the write in ComfyUI's native undo transaction when `app` is provided so Ctrl+Z works.
 */
export function applyPromptToTarget(rootGraph, targetInfo, result, { app: appObj = null } = {}) {
    if (!targetInfo?.id) {
        return { ok: false, reason: "missing", message: "No target node selected." };
    }
    const targetHit = findNodeByExecId(rootGraph, targetInfo.id);
    if (!targetHit) {
        return { ok: false, reason: "missing", message: `Target node ${targetInfo.id} no longer exists in the graph.` };
    }
    const widgetName = String(targetInfo.widgetName || "prompt");
    let linked = targetInfo.prompt?.linked_from || null;
    if (!linked) {
        const inp = targetHit.node.inputs?.find((i) => i && i.name === widgetName);
        if (inp && inp.link != null) {
            const links = targetHit.graph?.links;
            const linkObj = links instanceof Map ? links.get(inp.link) : links?.[inp.link];
            if (linkObj) {
                const srcNode = targetHit.graph?.getNodeById?.(linkObj.origin_id)
                    || (targetHit.graph?._nodes || targetHit.graph?.nodes || []).find((n) => String(n?.id) === String(linkObj.origin_id));
                if (srcNode) {
                    const srcClass = String(srcNode.type || srcNode.comfyClass || "");
                    const isWriter = srcClass === "MiniMaxH3_H3PromptWriter" || srcClass === "MiniMaxH3_PromptWriter";
                    const srcExecId = findExecIdForNode(rootGraph, srcNode) || String(srcNode.id);
                    linked = {
                        node_id: srcExecId,
                        class: srcClass,
                        title: String(srcNode.title || srcClass),
                        is_writer: isWriter,
                        input: isWriter ? null : (promptWidgetsOfNode(srcNode)[0] || null),
                    };
                }
            }
        }
    }
    const isDynamicTarget = Boolean(targetInfo.prompt?.dynamic);
    const promptPlain = String(result?.prompt || "");
    const promptDyn = String(result?.prompt_for_dynamic_box || promptPlain);
    if (!promptPlain.trim() && !promptDyn.trim()) {
        return { ok: false, reason: "empty", message: "Prompt is empty; nothing to apply." };
    }

    if (!linked) {
        const w = widgetByName(targetHit.node, widgetName);
        if (!w) {
            return { ok: false, reason: "no_widget", message: `Target node ${targetInfo.id} has no '${widgetName}' widget.` };
        }
        const textToWrite = (isDynamicTarget || w.dynamicPrompts) ? promptDyn : promptPlain;
        const undo = [{ node: targetHit.node, graph: targetHit.graph, widgetName, prevValue: w.value }];
        writeWidgetValue(targetHit.node, targetHit.graph, w, textToWrite, appObj);
        return { ok: true, undo, writtenTo: `${targetInfo.id}.${widgetName}` };
    }

    if (linked.is_writer) {
        const writerHit = findNodeByExecId(rootGraph, linked.node_id);
        return {
            ok: false,
            reason: "wired_writer",
            linked_from: linked,
            writerNode: writerHit?.node || null,
            message: `Prompt is wired from H3 Prompt Writer (${linked.title || linked.node_id}).`,
        };
    }

    if (linked.input) {
        const srcHit = findNodeByExecId(rootGraph, linked.node_id);
        const w = srcHit ? widgetByName(srcHit.node, linked.input) : null;
        if (!srcHit || !w) {
            return {
                ok: false,
                reason: "wired_computed",
                linked_from: linked,
                message: `Prompt is wired from ${linked.title || linked.class} (${linked.node_id}); use Copy instead.`,
            };
        }
        const textToWrite = (isDynamicTarget || w.dynamicPrompts) ? promptDyn : promptPlain;
        const undo = [{ node: srcHit.node, graph: srcHit.graph, widgetName: linked.input, prevValue: w.value }];
        writeWidgetValue(srcHit.node, srcHit.graph, w, textToWrite, appObj);
        return { ok: true, undo, writtenTo: `${linked.node_id}.${linked.input}` };
    }

    return {
        ok: false,
        reason: "wired_computed",
        linked_from: linked,
        message: `Prompt is wired from ${linked.title || linked.class} (${linked.node_id}) which has no single text box; use Copy instead.`,
    };
}

/**
 * Resolve a raw key (e.g. "Replacement", "template", "lip_guide") to a valid option
 * in a ComfyUI COMBO widget so copying settings into MiniMaxH3_H3PromptWriter never
 * writes an invalid combo value that fails prompt validation.
 */
export function resolveComboValue(widget, rawVal, wName, copyMap = null) {
    const vals = widget?.options?.values;
    if (!Array.isArray(vals) || !vals.length) {
        return { ok: true, value: rawVal };
    }
    if (vals.includes(rawVal)) return { ok: true, value: rawVal };
    const mapped = copyMap?.[wName]?.[String(rawVal)] ?? copyMap?.[wName]?.[rawVal];
    if (mapped !== undefined && vals.includes(mapped)) {
        return { ok: true, value: mapped };
    }
    const norm = (s) => String(s || "").toLowerCase().replace(/[_-]+/g, " ").trim();
    const target = norm(rawVal);
    if (!target) return { ok: false, value: null };
    const exactNorm = vals.filter((v) => norm(v) === target);
    if (exactNorm.length === 1) return { ok: true, value: exactNorm[0] };
    const prefix = vals.filter((v) => {
        const nv = norm(v);
        return nv.startsWith(`${target} `) || nv.startsWith(`${target}(`) || nv.startsWith(`${target} (`);
    });
    if (prefix.length === 1) return { ok: true, value: prefix[0] };
    return { ok: false, value: null };
}

/**
 * Copy window settings into a linked MiniMaxH3_H3PromptWriter node with undo snapshot.
 * Maps raw window keys through copyMap (from GET /options) or safe combo resolution
 * so combo widgets never receive values rejected by ComfyUI validation.
 */
export function copySettingsToWriterNode(writerNode, state, { app: appObj = null, graph = null, copyMap = null } = {}) {
    if (!writerNode) return { ok: false, undo: [], skipped: [] };
    const safeKeyEnv = (state?.api_key_env && !isLikelySecretKey(state.api_key_env))
        ? state.api_key_env
        : undefined;
    const map = {
        brief: state?.brief,
        video_role: state?.video_role,
        trigger_line: state?.trigger_line,
        mode: state?.mode,
        provider: state?.provider,
        model_id: state?.model,
        base_url: state?.base_url,
        api_key_env: safeKeyEnv,
        media_to_model: state?.media,
        negative: state?.negative,
    };
    const undo = [];
    const skipped = [];
    const canvas = appObj?.canvas;
    const g = graph || writerNode.graph || appObj?.rootGraph || appObj?.graph;
    try { canvas?.emitBeforeChange?.(); } catch (_e) { /* ignore */ }
    try { g?.beforeChange?.(); } catch (_e) { /* ignore */ }
    try {
        for (const [wName, val] of Object.entries(map)) {
            if (val === undefined || val === null) continue;
            const w = widgetByName(writerNode, wName);
            if (!w) continue;
            const resolved = resolveComboValue(w, val, wName, copyMap);
            if (!resolved.ok) {
                skipped.push(wName);
                continue;
            }
            undo.push({ node: writerNode, graph: g, widgetName: wName, prevValue: w.value });
            w.value = resolved.value;
            if (w.inputEl && "value" in w.inputEl) w.inputEl.value = resolved.value;
            try { w.callback?.(resolved.value, canvas, writerNode, [0, 0], null); } catch (_e) { /* ignore */ }
        }
        writerNode.setDirtyCanvas?.(true, true);
    } finally {
        try { g?.afterChange?.(); } catch (_e) { /* ignore */ }
        try { canvas?.emitAfterChange?.(); } catch (_e) { /* ignore */ }
        try { appObj?.extensionManager?.workflow?.activeWorkflow?.changeTracker?.checkState?.(); } catch (_e) { /* ignore */ }
    }
    return { ok: true, undo, skipped };
}

/**
 * Restore an undo snapshot produced by applyPromptToTarget or copySettingsToWriterNode.
 */
export function restoreUndoSnapshot(undoList, { app: appObj = null } = {}) {
    if (!Array.isArray(undoList) || !undoList.length) return false;
    const canvas = appObj?.canvas;
    const firstGraph = undoList[0]?.graph || undoList[0]?.node?.graph || appObj?.rootGraph || appObj?.graph;
    try { canvas?.emitBeforeChange?.(); } catch (_e) { /* ignore */ }
    try { firstGraph?.beforeChange?.(); } catch (_e) { /* ignore */ }
    try {
        for (const item of undoList) {
            const w = widgetByName(item?.node, item?.widgetName);
            if (!w) continue;
            w.value = item.prevValue;
            if (w.inputEl && "value" in w.inputEl) w.inputEl.value = item.prevValue;
            try { w.callback?.(item.prevValue, canvas, item.node, [0, 0], null); } catch (_e) { /* ignore */ }
            item.node.setDirtyCanvas?.(true, true);
        }
    } finally {
        try { firstGraph?.afterChange?.(); } catch (_e) { /* ignore */ }
        try { canvas?.emitAfterChange?.(); } catch (_e) { /* ignore */ }
        try { appObj?.extensionManager?.workflow?.activeWorkflow?.changeTracker?.checkState?.(); } catch (_e) { /* ignore */ }
    }
    return true;
}

/**
 * Apply an mmx.h3_writer.job WebSocket event to jobState.
 */
export function applyWsEvent(jobState, detail) {
    if (!jobState || !detail || detail.job_id !== jobState.job_id) {
        return { matched: false, needsResync: false };
    }
    const prevSeq = Number(jobState.seq || 0);
    const nextSeq = Number(detail.seq || 0);
    const needsResync = prevSeq > 0 && nextSeq > prevSeq + 1;
    const delta = String(detail.delta || "");
    jobState.text = detail.reset ? delta : (String(jobState.text || "") + delta);
    if (detail.phase) jobState.phase = String(detail.phase);
    if (detail.state) jobState.state = String(detail.state);
    if (nextSeq > 0) jobState.seq = nextSeq;
    jobState.done = Boolean(detail.done);
    return { matched: true, needsResync };
}

/**
 * Persist only safe workflow metadata in rootGraph.extra.mmx_h3_writer.
 * Never saves keys, base_url, consent_host, file paths, or images.
 */
export function saveWorkflowMeta(rootGraph, state) {
    if (!rootGraph) return;
    rootGraph.extra = rootGraph.extra || {};
    rootGraph.extra.mmx_h3_writer = {
        brief: String(state?.brief || ""),
        video_role: String(state?.video_role || "auto"),
        trigger_line: String(state?.trigger_line || ""),
        mode: String(state?.mode || "Replacement"),
        last_prompt: String(state?.last_prompt || ""),
        last_negative: String(state?.last_negative || ""),
        target_id: String(state?.target_id || ""),
        target_widget: String(state?.target_widget || ""),
    };
}

export function loadWorkflowMeta(rootGraph) {
    const m = rootGraph?.extra?.mmx_h3_writer;
    if (!m || typeof m !== "object") return null;
    return {
        brief: String(m.brief || ""),
        video_role: String(m.video_role || "auto"),
        trigger_line: String(m.trigger_line || ""),
        mode: String(m.mode || "Replacement"),
        last_prompt: String(m.last_prompt || ""),
        last_negative: String(m.last_negative || ""),
        target_id: String(m.target_id || ""),
        target_widget: String(m.target_widget || ""),
    };
}

/**
 * Extract a non-blocking keyframe warning returned alongside state === "ready"
 * on /capture/plan or /capture/{id} replies (L9.701).
 */
export function extractKeyframeWarning(reply) {
    const msg = reply && typeof reply.keyframe_error === "string" ? reply.keyframe_error.trim() : "";
    return msg;
}

/**
 * Convert GET /mmx/h3_writer/options response into a { [widgetName]: { [key]: node_value } }
 * lookup table for resolveComboValue() when copying settings into MiniMaxH3_H3PromptWriter.
 */
export function buildCopyValueMap(optionsRes) {
    if (!optionsRes || typeof optionsRes !== "object") return null;
    const cm = optionsRes.copy_map && typeof optionsRes.copy_map === "object" ? optionsRes.copy_map : {};
    const out = {};
    const pairs = [
        ["modes", cm.mode || "mode"],
        ["providers", cm.provider || "provider"],
        ["media", cm.media || "media_to_model"],
        ["roles", cm.video_role || "video_role"],
    ];
    for (const [listKey, widgetName] of pairs) {
        const arr = optionsRes[listKey];
        if (!Array.isArray(arr)) continue;
        const tbl = {};
        for (const item of arr) {
            if (item && item.key !== undefined && typeof item.node_value === "string") {
                tbl[String(item.key)] = item.node_value;
            }
        }
        if (Object.keys(tbl).length) out[widgetName] = tbl;
    }
    return Object.keys(out).length ? out : null;
}

/**
 * Single-pass tag renumbering for dropped/standalone media reorder (e.g. swap <Picture 1> <-> <Picture 2>
 * without cascading collisions). `oldToNew` maps 1-based old index -> 1-based new index (or null if removed).
 */
export function rewriteReferenceTagsInText(text, kind, oldToNew) {
    const src = String(text ?? "");
    if (!src || !oldToNew) return src;
    const tagWord = kind === "image" ? "Picture" : kind === "video" ? "Video" : kind === "audio" ? "Audio" : "";
    if (!tagWord) return src;
    const legacyWord = kind === "image" ? "Image" : tagWord;
    const map = oldToNew instanceof Map ? oldToNew : new Map(Object.entries(oldToNew).map(([k, v]) => [Number(k), v]));
    const re = new RegExp(`<${tagWord}\\s+(\\d+)>|@${legacyWord}(\\d+)\\b`, "gi");
    return src.replace(re, (full, nOfficial, nLegacy) => {
        const oldNum = Number(nOfficial || nLegacy);
        if (!map.has(oldNum)) return full;
        const nextNum = map.get(oldNum);
        if (nextNum == null) return full;
        return nOfficial ? `<${tagWord} ${nextNum}>` : `@${legacyWord}${nextNum}`;
    });
}

/**
 * Cloud providers and template can run on the backend's instant "now" lane even while
 * a ComfyUI GPU render is active (`allow_now: true`). Local Ollama stays on the queue lane.
 */
export function canRunNowLane(provider) {
    return String(provider || "ollama") !== "ollama";
}

/**
 * Format a compact, human-readable dropdown label for a target prompt box
 * (preserving subgraph path and use_on_frames when present).
 */
export function formatTargetOptionLabel(target) {
    if (!target) return "";
    let rawTitle = String(target.title || target.class || target.classType || "Node")
        .replace(/\s*\(Prompt\)\s*$/i, "")
        .trim();
    if (/^MiniMaxH3_(?:ImageAnd)?ReferenceToVideo$/i.test(target.classType || target.class || "")
        && /^H3 Image \+ Reference to Video$/i.test(rawTitle)) {
        rawTitle = "H3 Ref2VA";
    }
    const prefix = target.inSubgraph && target.label && target.label.includes("›")
        ? `${target.label.split("›")[0].trim()} › `
        : "";
    const wName = target.widgetName || "prompt";
    const base = `${prefix}${rawTitle} [${target.id}]${wName === "prompt" ? "" : ` · ${wName}`}`;
    const uof = String(target.useOnFrames || "").trim();
    return uof ? `${base} (${uof.length > 20 ? `${uof.slice(0, 19)}…` : uof})` : base;
}

/**
 * Clean readable Apply button label without raw truncated widget suffixes.
 */
export function formatApplyButtonLabel(target) {
    if (!target) return "Apply";
    const rawTitle = String(target.title || target.class || target.classType || "").trim();
    let shortName = rawTitle.replace(/\s*\(Prompt\)\s*$/i, "").trim();
    if (/^MiniMaxH3_(?:ImageAnd)?ReferenceToVideo$/i.test(target.classType || target.class || "")
        && /^H3 Image \+ Reference to Video$/i.test(shortName)) {
        shortName = "H3 Ref2VA";
    } else if (/^CLIPTextEncode/i.test(target.classType || target.class || "")
        && /^CLIP Text Encode$/i.test(shortName)) {
        shortName = "CLIP";
    }
    if (!shortName) shortName = "target";
    if (shortName.length > 18) shortName = `${shortName.slice(0, 17)}…`;
    return `Apply to ${shortName}`;
}

/**
 * Format a clean caption for a media reference card: filename basename + dims/frames.
 */
export function formatCardCaption(ref) {
    if (!ref) return "";
    const rawName = String(ref.shown || ref.name || "").trim();
    const base = rawName ? rawName.split(/[\\/]/).pop() : "";
    const dims = ref.width && ref.height ? `${ref.width}×${ref.height}` : "";
    const frames = ref.used_frames ? `${ref.used_frames}f` : "";
    const tech = [dims, frames].filter(Boolean).join(" · ");
    if (base && tech) return `${base} · ${tech}`;
    return base || tech || String(ref.kind || "");
}

/**
 * Clamp and optionally edge-snap the floating canvas launcher button within safe viewport bounds
 * so it never covers ComfyUI's left sidebar, topbar/toasts, or bottom-right minimap/zoom controls.
 */
export function clampFabPosition({
    side = "right",
    yPct = 0.50,
    x = null,
    y = null,
    viewportW = 1280,
    viewportH = 800,
    fabW = 92,
    fabH = 38,
    snap = true,
} = {}) {
    const vw = Math.max(320, Number(viewportW) || 1280);
    const vh = Math.max(240, Number(viewportH) || 800);
    const w = Math.max(32, Number(fabW) || 92);
    const h = Math.max(28, Number(fabH) || 38);
    const minLeft = vw >= 520 ? 86 : 10;
    const minRight = 14;
    const minTop = 72;
    const minBottom = 112;
    const maxLeft = Math.max(minLeft, vw - w - minRight);
    const maxTop = Math.max(minTop, vh - h - minBottom);

    let resolvedSide = side === "left" ? "left" : "right";
    let left;
    if (x != null && Number.isFinite(Number(x))) {
        const nx = Number(x);
        if (snap) {
            resolvedSide = (nx + w / 2) < (vw / 2) ? "left" : "right";
            left = resolvedSide === "left" ? minLeft : maxLeft;
        } else {
            left = Math.max(minLeft, Math.min(maxLeft, Math.round(nx)));
            resolvedSide = (left + w / 2) < (vw / 2) ? "left" : "right";
        }
    } else {
        left = resolvedSide === "left" ? minLeft : maxLeft;
    }

    let top;
    if (y != null && Number.isFinite(Number(y))) {
        top = Math.max(minTop, Math.min(maxTop, Math.round(Number(y))));
    } else {
        const p = Math.max(0, Math.min(1, Number.isFinite(Number(yPct)) ? Number(yPct) : 0.50));
        top = Math.round(minTop + p * (maxTop - minTop));
    }
    const resolvedYPct = maxTop > minTop ? Number(((top - minTop) / (maxTop - minTop)).toFixed(4)) : 0;
    return { side: resolvedSide, left, top, yPct: resolvedYPct };
}

/**
 * Compare current editor prompt text against a target node's live widget value.
 * Returns "synced", "dirty", or "none".
 */
export function targetSyncStatus(rootGraph, targetInfo, editorText) {
    if (!rootGraph || !targetInfo?.id) return "none";
    const hit = findNodeByExecId(rootGraph, targetInfo.id);
    if (!hit) return "none";
    const w = widgetByName(hit.node, targetInfo.widgetName || "prompt");
    if (!w) return "none";
    const cur = String(w.value ?? "").trim();
    const ed = String(editorText ?? "").trim();
    if (!ed && !cur) return "none";
    return cur === ed ? "synced" : "dirty";
}
