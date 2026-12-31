/**
 * mmx_h3_writer_core.js — Pure JS helpers for the Floating H3 Prompt Writer window (L9.693).
 *
 * Zero DOM dependency so every helper can be unit-tested in Node.
 * License: GPL-3.0 (ComfyUI-MiniMaxSuite)
 */

export const WRITER_ROUTE_PREFIX = "/mmx/h3_writer";

export const WRITER_MODES = [
    "Replacement",
    "Reference",
    "V2VEdit",
    "T2VA",
    "I2VA",
    "FL2VA",
    "L2VA",
    "Continuation",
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

/**
 * Apply generated prompt to the target node (or its upstream editable text node).
 * Never cuts a link silently. Returns an undo snapshot on success.
 */
export function applyPromptToTarget(rootGraph, targetInfo, result) {
    if (!targetInfo?.id) {
        return { ok: false, reason: "missing", message: "No target node selected." };
    }
    const targetHit = findNodeByExecId(rootGraph, targetInfo.id);
    if (!targetHit) {
        return { ok: false, reason: "missing", message: `Target node ${targetInfo.id} no longer exists in the graph.` };
    }
    const linked = targetInfo.prompt?.linked_from || null;
    const isDynamicTarget = Boolean(targetInfo.prompt?.dynamic);
    const promptPlain = String(result?.prompt || "");
    const promptDyn = String(result?.prompt_for_dynamic_box || promptPlain);
    if (!promptPlain.trim() && !promptDyn.trim()) {
        return { ok: false, reason: "empty", message: "Prompt is empty; nothing to apply." };
    }

    if (!linked) {
        const w = widgetByName(targetHit.node, "prompt");
        if (!w) {
            return { ok: false, reason: "no_widget", message: `Target node ${targetInfo.id} has no 'prompt' widget.` };
        }
        const textToWrite = (isDynamicTarget || w.dynamicPrompts) ? promptDyn : promptPlain;
        const undo = [{ node: targetHit.node, widgetName: "prompt", prevValue: w.value }];
        w.value = textToWrite;
        try { w.callback?.(textToWrite); } catch (_e) { /* ignore */ }
        targetHit.node.setDirtyCanvas?.(true, true);
        return { ok: true, undo, writtenTo: targetInfo.id };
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
        const undo = [{ node: srcHit.node, widgetName: linked.input, prevValue: w.value }];
        w.value = textToWrite;
        try { w.callback?.(textToWrite); } catch (_e) { /* ignore */ }
        srcHit.node.setDirtyCanvas?.(true, true);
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
 * Copy window settings into a linked MiniMaxH3_H3PromptWriter node with undo snapshot.
 */
export function copySettingsToWriterNode(writerNode, state) {
    if (!writerNode) return { ok: false, undo: [] };
    const map = {
        brief: state?.brief,
        video_role: state?.video_role,
        trigger_line: state?.trigger_line,
        mode: state?.mode,
        provider: state?.provider,
        model_id: state?.model,
        base_url: state?.base_url,
        negative_prompt: state?.negative,
    };
    const undo = [];
    for (const [wName, val] of Object.entries(map)) {
        if (val === undefined || val === null) continue;
        const w = widgetByName(writerNode, wName);
        if (!w) continue;
        undo.push({ node: writerNode, widgetName: wName, prevValue: w.value });
        w.value = val;
        try { w.callback?.(val); } catch (_e) { /* ignore */ }
    }
    writerNode.setDirtyCanvas?.(true, true);
    return { ok: true, undo };
}

/**
 * Restore an undo snapshot produced by applyPromptToTarget or copySettingsToWriterNode.
 */
export function restoreUndoSnapshot(undoList) {
    if (!Array.isArray(undoList) || !undoList.length) return false;
    for (const item of undoList) {
        const w = widgetByName(item?.node, item?.widgetName);
        if (!w) continue;
        w.value = item.prevValue;
        try { w.callback?.(item.prevValue); } catch (_e) { /* ignore */ }
        item.node.setDirtyCanvas?.(true, true);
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
    };
}
