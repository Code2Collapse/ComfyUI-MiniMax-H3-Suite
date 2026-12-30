// PORTED FROM: https://github.com/mo-akkakk/ComfyUI-MiniMaxH3-TemporalWindow-SpatialTiles@2dae4c4 js/multi_guide_ui.js (MIT,
// Copyright (c) 2026 Mohamed (mo-akkakk)). Modified by Code2Collapse 2026-11-26: Suite node ids, unique extension
// name (so it never collides with the upstream pack installed alongside). Part of a GPL-3.0 work.
// Minimax H3 Multi Guide (mo-akkakk): one frame index and one until_step per guide.
// - frame_idx_N / until_step_N are shown when guide_N is connected (guide_0's always);
//   audio_frame_idx_N / audio_until_step_N when audio_N is connected.
// - These settings belong to their connection: when a guide is disconnected, ComfyUI moves the guides below it
//   up one slot, and their settings move up with them.
// Widgets are only hidden, never removed or reordered, so saved workflows keep their values.
import { app } from "../../scripts/app.js";
import { setWidgetVisible, vueFitNodeHeight, vueNodesActive, vueSyncNodeWidgets } from "./shared.js";

const NODE = "MiniMaxH3_MultiGuide";
const GROUPS = [
    { slot: /^(?:guides\.)?guide_(\d+)$/, widgets: (i) => [`frame_idx_${i}`, `until_step_${i}`],
      wre: /^(?:frame_idx|until_step)_(\d+)$/, always: 0 },
    { slot: /^(?:audios\.)?audio_(\d+)$/, widgets: (i) => [`audio_frame_idx_${i}`, `audio_until_step_${i}`],
      wre: /^audio_(?:frame_idx|until_step)_(\d+)$/, always: -1 },
];

function setup(node) {
    if (node.__h3MultiGuideUi) return;
    node.__h3MultiGuideUi = true;
    const byLink = new Map(); // link id -> [frame index, until step] of the guide on that link
    let savedH = 0, savedUntil = 0;

    const find = (name) => node.widgets?.find((w) => w.name === name);
    const links = (g) => {
        const out = [];
        for (const inp of node.inputs ?? []) {
            const m = g.slot.exec(inp.name);
            if (m && inp.link != null) out.push([Number(m[1]), inp.link]);
        }
        return out;
    };
    const remember = () => {
        const live = new Set();
        for (const g of GROUPS) {
            for (const [i, l] of links(g)) {
                live.add(l);
                byLink.set(l, g.widgets(i).map((name) => find(name)?.value));
            }
        }
        for (const l of [...byLink.keys()]) if (!live.has(l)) byLink.delete(l);
    };

    const apply = () => {
        const used = GROUPS.map(() => new Set());
        GROUPS.forEach((g, k) => {
            for (const [i, l] of links(g)) {
                used[k].add(i);
                // a guide that moved to another slot brings its settings along
                if (!byLink.has(l)) continue;
                g.widgets(i).forEach((name, k) => {
                    const w = find(name);
                    const v = byLink.get(l)[k];
                    if (w && v !== undefined && w.value !== v) w.value = v;
                });
            }
        });
        remember();
        let changed = false;
        for (const w of node.widgets ?? []) {
            GROUPS.forEach((g, k) => {
                const m = g.wre.exec(w.name);
                if (!m) return;
                const i = Number(m[1]);
                const hide = !(i === g.always || used[k].has(i));
                if (w.hidden !== hide || w.options?.hidden !== hide) {
                    setWidgetVisible(w, !hide);
                    changed = true;
                }
            });
        }
        if (changed) {
            if (vueNodesActive()) {
                vueSyncNodeWidgets(node);
                vueFitNodeHeight(node);
            } else {
                const size = node.computeSize();
                const keepH = savedH > 0 && Date.now() < savedUntil ? Math.max(node.size?.[1] ?? 0, savedH) : 0;
                node.setSize([Math.max(node.size?.[0] ?? 0, size[0]), Math.max(keepH, size[1])]);
            }
        }
        (node.graph ?? app.graph)?.setDirtyCanvas?.(true, true);
    };

    // typing a frame index updates the guide it belongs to
    for (const w of node.widgets ?? []) {
        if (!GROUPS.some((g) => g.wre.test(w.name))) continue;
        const cb = w.callback;
        w.callback = function (...args) {
            const r = cb?.apply(this, args);
            remember();
            return r;
        };
    }
    const onConnectionsChange = node.onConnectionsChange;
    node.onConnectionsChange = function (...args) {
        const r = onConnectionsChange?.apply(this, args);
        setTimeout(apply, 0);
        return r;
    };
    // saved workflows restore links and widget values after the node is created
    const onConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
        const r = onConfigure?.apply(this, args);
        const sh = Number(args[0]?.size?.[1] ?? node.size?.[1]);
        if (Number.isFinite(sh) && sh > 0) {
            savedH = sh;
            savedUntil = Date.now() + 2000;
        }
        byLink.clear();
        setTimeout(() => { remember(); apply(); }, 0);
        return r;
    };
    apply();
}

app.registerExtension({
    name: "c2c.mmx.TemporalWindows.MultiGuideUI",
    async nodeCreated(node) {
        if (node.comfyClass === NODE) setup(node);
    },
});
