// PORTED FROM: https://github.com/mo-akkakk/ComfyUI-MiniMaxH3-TemporalWindow-SpatialTiles@2dae4c4 js/tile_mode_ui.js (MIT,
// Copyright (c) 2026 Mohamed (mo-akkakk)). Modified by Code2Collapse 2026-11-26: Suite node ids, unique extension
// name (so it never collides with the upstream pack installed alongside). Part of a GPL-3.0 work.
// Minimax H3 V2V and Long Generation nodes (mo-akkakk): show only the settings that belong to the chosen option.
//   tile_mode:  tile_size  -> tile_width / tile_height       tile_count -> tiles_across / tiles_down
//   carry_mode: carry_frames -> overlap_frames               prefix     -> (nothing extra)
// Widgets are only hidden, never removed or reordered, so saved workflows keep their values.
import { app } from "../../scripts/app.js";
import { setWidgetVisible, vueFitNodeHeight, vueNodesActive, vueSyncNodeWidgets } from "./shared.js";

const TILE_MODE = {
    tile_size: ["tile_width", "tile_height"],
    tile_count: ["tiles_across", "tiles_down"],
};
const CARRY_MODE = {
    carry_frames: ["overlap_frames"],
    prefix: [],
};
// node class -> { combo widget: { option: widgets shown only with that option } }
const RULES = {
    MiniMaxH3_V2VWindows: { tile_mode: TILE_MODE, carry_mode: CARRY_MODE },
    MiniMaxH3_LongGeneration: { carry_mode: CARRY_MODE },
};

function setup(node, rules) {
    if (node.__h3OptionUi) return;
    node.__h3OptionUi = true;
    const find = (name) => node.widgets?.find((w) => w.name === name);
    let savedH = 0, savedUntil = 0;

    const apply = () => {
        for (const [comboName, byValue] of Object.entries(rules)) {
            const combo = find(comboName);
            if (!combo) continue;
            for (const [value, names] of Object.entries(byValue)) {
                for (const name of names) {
                    const w = find(name);
                    if (w) setWidgetVisible(w, combo.value === value);
                }
            }
        }
        if (vueNodesActive()) {
            vueSyncNodeWidgets(node);
            vueFitNodeHeight(node);
        } else {
            const size = node.computeSize();
            const keepH = savedH > 0 && Date.now() < savedUntil ? Math.max(node.size?.[1] ?? 0, savedH) : 0;
            node.setSize([Math.max(node.size?.[0] ?? 0, size[0]), Math.max(keepH, size[1])]);
        }
        (node.graph ?? app.graph)?.setDirtyCanvas?.(true, true);
    };

    for (const comboName of Object.keys(rules)) {
        const combo = find(comboName);
        if (!combo) continue;
        const callback = combo.callback;
        combo.callback = function (...args) {
            savedH = 0;
            savedUntil = 0;
            const r = callback?.apply(this, args);
            apply();
            return r;
        };
    }
    // saved workflows set the widget values after the node is created
    const onConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
        const r = onConfigure?.apply(this, args);
        const sh = Number(args[0]?.size?.[1] ?? node.size?.[1]);
        if (Number.isFinite(sh) && sh > 0) {
            savedH = sh;
            savedUntil = Date.now() + 2000;
        }
        setTimeout(apply, 0);
        return r;
    };
    apply();
}

app.registerExtension({
    name: "c2c.mmx.TemporalWindows.TileModeUI",
    async nodeCreated(node) {
        const rules = RULES[node.comfyClass];
        if (rules) setup(node, rules);
    },
});
