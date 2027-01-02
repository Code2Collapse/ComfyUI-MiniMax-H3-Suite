/**
 * mmx_h3_writer_icons.js — Unified 16px outline SVG icon family for H3 Prompt Writer Studio.
 *
 * Strictly uses document.createElementNS (zero innerHTML).
 * License: GPL-3.0 (ComfyUI-MiniMaxSuite)
 */

const SVG_NS = "http://www.w3.org/2000/svg";

const ICON_SHAPES = {
    all: [
        ["rect", { x: "3", y: "3", width: "7", height: "7", rx: "1.5" }],
        ["rect", { x: "14", y: "3", width: "7", height: "7", rx: "1.5" }],
        ["rect", { x: "3", y: "14", width: "7", height: "7", rx: "1.5" }],
        ["rect", { x: "14", y: "14", width: "7", height: "7", rx: "1.5" }],
    ],
    image: [
        ["rect", { x: "3", y: "4", width: "18", height: "16", rx: "2" }],
        ["circle", { cx: "8.5", cy: "9.5", r: "1.5" }],
        ["path", { d: "M21 15l-4.5-4.5L9 18" }],
    ],
    video: [
        ["rect", { x: "2.5", y: "5", width: "13.5", height: "14", rx: "2" }],
        ["path", { d: "M16 10l5.5-3v10L16 14" }],
    ],
    audio: [
        ["path", { d: "M4 10v4" }],
        ["path", { d: "M8 7v10" }],
        ["path", { d: "M12 4v16" }],
        ["path", { d: "M16 8v8" }],
        ["path", { d: "M20 10v4" }],
    ],
    plus: [
        ["path", { d: "M12 5v14" }],
        ["path", { d: "M5 12h14" }],
    ],
    more: [
        ["circle", { cx: "5", cy: "12", r: "1.5", fill: "currentColor", stroke: "none" }],
        ["circle", { cx: "12", cy: "12", r: "1.5", fill: "currentColor", stroke: "none" }],
        ["circle", { cx: "19", cy: "12", r: "1.5", fill: "currentColor", stroke: "none" }],
    ],
    refine: [
        ["path", { d: "M12 3l1.7 4.3L18 9l-4.3 1.7L12 15l-1.7-4.3L6 9l4.3-1.7z" }],
        ["path", { d: "M18.5 15.5l.8 2 2 .8-2 .8-.8 2-.8-2-2-.8 2-.8z" }],
    ],
    copy: [
        ["rect", { x: "9", y: "9", width: "11", height: "11", rx: "2" }],
        ["path", { d: "M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" }],
    ],
    generate: [
        ["path", { d: "M12 2l2.1 5.4L19.5 9.5l-5.4 2.1L12 17l-2.1-5.4L4.5 9.5l5.4-2.1z" }],
        ["path", { d: "M19 16l1 2.4 2.4 1-2.4 1-1 2.4-1-2.4-2.4-1 2.4-1z" }],
    ],
    model: [
        ["rect", { x: "6", y: "6", width: "12", height: "12", rx: "2" }],
        ["rect", { x: "9.5", y: "9.5", width: "5", height: "5", rx: "0.8" }],
        ["path", { d: "M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4" }],
    ],
    vram: [
        ["rect", { x: "4", y: "5", width: "16", height: "14", rx: "2" }],
        ["path", { d: "M8 10h8M8 14h5" }],
        ["path", { d: "M9 2v3M15 2v3M9 19v3M15 19v3" }],
    ],
    book: [
        ["path", { d: "M4 5.5A2.5 2.5 0 0 1 6.5 3H20v17H6.5A2.5 2.5 0 0 0 4 22z" }],
        ["path", { d: "M4 19.5A2.5 2.5 0 0 1 6.5 17H20" }],
    ],
    settings: [
        ["path", { d: "M4 6h16M4 12h16M4 18h16" }],
        ["circle", { cx: "9", cy: "6", r: "2", fill: "var(--cu-panel)" }],
        ["circle", { cx: "15", cy: "12", r: "2", fill: "var(--cu-panel)" }],
        ["circle", { cx: "10", cy: "18", r: "2", fill: "var(--cu-panel)" }],
    ],
    shade: [
        ["path", { d: "M5 12h14" }],
    ],
    unshade: [
        ["path", { d: "M6 9l6 6 6-6" }],
    ],
    maximize: [
        ["rect", { x: "4", y: "4", width: "16", height: "16", rx: "2" }],
    ],
    restore: [
        ["rect", { x: "7", y: "7", width: "13", height: "13", rx: "2" }],
        ["path", { d: "M17 7V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v10a2 2 0 0 0 2 2h2" }],
    ],
    close: [
        ["path", { d: "M6 6l12 12M18 6L6 18" }],
    ],
    pull: [
        ["path", { d: "M20 11a8 8 0 0 0-14.5-4.5L3 9" }],
        ["path", { d: "M3 4v5h5" }],
        ["path", { d: "M4 13a8 8 0 0 0 14.5 4.5L21 15" }],
        ["path", { d: "M21 20v-5h-5" }],
    ],
    chevron: [
        ["path", { d: "M6 9l6 6 6-6" }],
    ],
    external: [
        ["path", { d: "M14 4h6v6" }],
        ["path", { d: "M10 14L20 4" }],
        ["path", { d: "M19 13v6a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1h6" }],
    ],
    check: [
        ["path", { d: "M5 12.5l4.5 4.5L19 7.5" }],
    ],
    undo: [
        ["path", { d: "M9 14L4 9l5-5" }],
        ["path", { d: "M4 9h10.5a5.5 5.5 0 0 1 0 11H11" }],
    ],
    trash: [
        ["path", { d: "M4 7h16" }],
        ["path", { d: "M9 7V4h6v3" }],
        ["path", { d: "M6 7l1 13h10l1-13" }],
    ],
    check_list: [
        ["path", { d: "M9 6h11M9 12h11M9 18h11" }],
        ["path", { d: "M3.5 6l1.5 1.5 2.5-2.5" }],
        ["path", { d: "M3.5 12l1.5 1.5 2.5-2.5" }],
        ["circle", { cx: "5", cy: "18", r: "1.2" }],
    ],
    history: [
        ["path", { d: "M3 12a9 9 0 1 0 3-6.7L3 8" }],
        ["path", { d: "M3 3v5h5" }],
        ["path", { d: "M12 7v5l3 2" }],
    ],
    diff: [
        ["path", { d: "M12 4v16" }],
        ["path", { d: "M5 9h4M7 7v4" }],
        ["path", { d: "M15 15h4" }],
    ],
    bookmark: [
        ["path", { d: "M6 4h12v17l-6-4-6 4z" }],
    ],
    download: [
        ["path", { d: "M12 4v11" }],
        ["path", { d: "M7 11l5 5 5-5" }],
        ["path", { d: "M4 19h16" }],
    ],
    upload: [
        ["path", { d: "M12 16V5" }],
        ["path", { d: "M7 9l5-5 5 5" }],
        ["path", { d: "M4 19h16" }],
    ],
    layers: [
        ["path", { d: "M12 3l9 4.5-9 4.5-9-4.5z" }],
        ["path", { d: "M3 12l9 4.5 9-4.5" }],
        ["path", { d: "M3 16.5l9 4.5 9-4.5" }],
    ],
    judge: [
        ["circle", { cx: "11", cy: "11", r: "7" }],
        ["path", { d: "M20 20l-3.8-3.8" }],
        ["path", { d: "M8.5 11.2l1.8 1.8 3.4-3.6" }],
    ],
    film: [
        ["rect", { x: "3", y: "4", width: "18", height: "16", rx: "2" }],
        ["path", { d: "M7 4v16M17 4v16M3 9h4M17 9h4M3 15h4M17 15h4" }],
    ],
    music: [
        ["path", { d: "M9 18V6l11-2v12" }],
        ["circle", { cx: "6.5", cy: "18", r: "2.5" }],
        ["circle", { cx: "17.5", cy: "16", r: "2.5" }],
    ],
    crop: [
        ["path", { d: "M6 2v14a2 2 0 0 0 2 2h14" }],
        ["path", { d: "M18 22V8a2 2 0 0 0-2-2H2" }],
    ],
    scissors: [
        ["circle", { cx: "6", cy: "6", r: "2.5" }],
        ["circle", { cx: "6", cy: "18", r: "2.5" }],
        ["path", { d: "M20 4L8.2 15.8" }],
        ["path", { d: "M14.5 14.5L20 20M8.2 8.2L12 12" }],
    ],
    eye: [
        ["path", { d: "M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6-10-6-10-6z" }],
        ["circle", { cx: "12", cy: "12", r: "2.5" }],
    ],
    save: [
        ["path", { d: "M5 4h11l3 3v13H5z" }],
        ["path", { d: "M8 4v5h7V4" }],
        ["rect", { x: "8", y: "13", width: "8", height: "7" }],
    ],
};

export function createIcon(name, size = 16) {
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("width", String(size));
    svg.setAttribute("height", String(size));
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "1.75");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    svg.classList.add("mmx-hw__ico");
    const shapes = ICON_SHAPES[name] || ICON_SHAPES.more;
    for (const [tag, attrs] of shapes) {
        const el = document.createElementNS(SVG_NS, tag);
        for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
        svg.appendChild(el);
    }
    return svg;
}
