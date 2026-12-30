/**
 * mmx_ref_picture_hint_ui.js — L9.680 lip-sync reference-picture hint on ref-image input nodes.
 *
 * Displays a compact non-serialized guidance strip and enriches matching reference-image input
 * socket tooltips on MiniMaxH3_ImageAndReferenceToVideo, MiniMaxH3_TaggedPicture, and
 * MiniMaxH3_AnchorStudio.
 *
 * Zero INPUT_TYPES mutation, serialize: false, zero hex literals, all fonts >= 11px,
 * zero setInterval, grow-only classic height refit (never shrinks multiline prompt nodes).
 *
 * License: Apache-2.0
 */
import {
  app,
  chainOnRemoved,
  disposeState,
  vueNodesActive,
  vueSyncNodeWidgets,
  vueFitNodeHeight,
} from "./shared.js";
import { ensureStyles as ensureCuStyles } from "./c2c_ui/theme.js";
import { fillVueRow } from "./c2c_ui/node_panel.js";

export const HINT_TEXT = "Lips slightly parted, teeth just visible. No closed-mouth picture.";
const BADGE_TEXT = "Lip sync ref";
const TOOLTIP_TEXT = `Lip-sync reference picture: ${HINT_TEXT}`;

const TARGET_SOCKETS = {
  MiniMaxH3_ImageAndReferenceToVideo: (name) => /^(ref_images\.)?ref_image_\d+$/.test(String(name || "")),
  MiniMaxH3_TaggedPicture: (name) => name === "image",
  MiniMaxH3_AnchorStudio: (name) => name === "references" || name === "candidates",
};

const ST_KEY = "_mmxRefPicHintUI";
const STYLE_ID = "mmx-ref-pic-hint-ui-v1";
const WIDGET_NAME = "mmx_lip_ref_hint";
const MARGIN = 4;

function ensureLocalStyles() {
  ensureCuStyles();
  if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
  const s = document.createElement("style");
  s.id = STYLE_ID;
  s.textContent = `
.mmx-rph{display:flex;align-items:flex-start;gap:6px;width:100%;padding:5px 7px;box-sizing:border-box;
  border-radius:6px;border:1px solid color-mix(in srgb,var(--cu-accent) 32%,var(--cu-edge));
  background:color-mix(in srgb,var(--cu-accent) 10%,var(--cu-sunken));
  color:var(--cu-ink-soft);font:500 11px/1.35 var(--cu-font-ui)}
.mmx-rph__badge{flex:0 0 auto;padding:1px 5px;border-radius:4px;white-space:nowrap;
  border:1px solid color-mix(in srgb,var(--cu-accent) 45%,var(--cu-edge));
  background:color-mix(in srgb,var(--cu-accent) 16%,var(--cu-panel));
  color:var(--cu-ink);font:700 11px/1.15 var(--cu-font-mono);letter-spacing:.02em}
.mmx-rph__text{flex:1 1 auto;min-width:0;color:var(--cu-ink-soft);word-break:break-word}
`;
  document.head.appendChild(s);
}

/**
 * Pure height estimator (in px, including 2 * MARGIN) for the hint widget at a given node width.
 */
export function estimateHintHeight(width) {
  const w = Number.isFinite(width) && width > 0 ? width : 340;
  const avail = Math.max(100, w - 34);
  const totalChars = `${BADGE_TEXT}  ${HINT_TEXT}`.length;
  const lines = Math.max(1, Math.ceil((totalChars * 6.4) / avail));
  const contentH = 10 + lines * 15;
  return Math.max(28, Math.min(120, contentH + 2 * MARGIN));
}

function enrichSockets(node, matcher) {
  if (!matcher || !Array.isArray(node.inputs)) return;
  for (const inp of node.inputs) {
    if (!inp || !matcher(inp.name) || inp.__mmxLipHintApplied) continue;
    inp.__mmxLipHintApplied = true;
    const prev = typeof inp.tooltip === "string" ? inp.tooltip.trim() : "";
    if (!prev) {
      inp.tooltip = TOOLTIP_TEXT;
    } else if (!prev.includes(HINT_TEXT)) {
      inp.tooltip = `${prev} ${TOOLTIP_TEXT}`;
    }
  }
}

/**
 * Grow-only refit in classic LiteGraph so tall multiline prompt nodes are never shrunk.
 */
function refitNode(node) {
  if (vueNodesActive()) {
    vueSyncNodeWidgets(node);
    vueFitNodeHeight(node);
    return;
  }
  try {
    const curW = node.size?.[0] || 0;
    const curH = node.size?.[1] || 0;
    const width = Math.max(curW, (node.computeSize?.()?.[0]) || 0);
    const min = node.computeSize?.([width, 0]) || node.computeSize?.();
    if (min) {
      const nextW = Math.max(width, min[0]);
      const nextH = Math.max(curH, min[1]);
      if (nextW > curW || nextH > curH) {
        node.setSize?.([nextW, nextH]);
      }
    }
  } catch (_e) {
    /* ignore layout errors on detached nodes */
  }
  node.setDirtyCanvas?.(true, true);
}

function buildDom(node, nodeName) {
  const matcher = TARGET_SOCKETS[nodeName];
  if (node[ST_KEY]) {
    enrichSockets(node, matcher);
    return node[ST_KEY];
  }
  ensureLocalStyles();

  const root = document.createElement("div");
  root.className = "c2c-ui mmx-rph";
  root.title = TOOLTIP_TEXT;
  fillVueRow(root);
  root.addEventListener("pointerdown", (e) => e.stopPropagation());

  const badge = document.createElement("span");
  badge.className = "mmx-rph__badge";
  badge.textContent = BADGE_TEXT;

  const textEl = document.createElement("span");
  textEl.className = "mmx-rph__text";
  textEl.textContent = HINT_TEXT;

  root.append(badge, textEl);

  const st = {
    node,
    root,
    badge,
    textEl,
    matcher,
    lastWidgetH: 0,
    rafId: 0,
    domWidget: null,
  };
  node[ST_KEY] = st;

  const measureWidgetHeight = (width) => {
    const w = Number.isFinite(width) && width > 0 ? width : (node.size?.[0] || 340);
    const est = estimateHintHeight(w);
    if (root.isConnected && root.clientWidth > 20) {
      const rr = root.getBoundingClientRect();
      const scale = rr.width > 0 ? rr.width / root.clientWidth : 1;
      if (scale > 0.05) {
        const bH = badge.getBoundingClientRect().height / scale;
        const tH = textEl.getBoundingClientRect().height / scale;
        const domH = Math.ceil(10 + Math.max(bH, tH)) + 2 * MARGIN;
        if (Number.isFinite(domH) && domH > 0) {
          const settled = Math.abs(root.clientWidth - Math.max(100, w - 24)) <= 36;
          return Math.max(28, Math.min(120, settled ? domH + 2 : Math.max(est, domH)));
        }
      }
    }
    return est;
  };

  const scheduleRefit = () => {
    if (typeof requestAnimationFrame === "undefined") {
      if (node.graph) refitNode(node);
      return;
    }
    if (st.rafId) cancelAnimationFrame(st.rafId);
    st.rafId = requestAnimationFrame(() => {
      st.rafId = 0;
      if (node.graph) {
        st.lastWidgetH = measureWidgetHeight(node.size?.[0]);
        refitNode(node);
      }
    });
  };

  const domWidget = node.addDOMWidget(WIDGET_NAME, "div", root, {
    serialize: false,
    hideOnZoom: false,
    margin: MARGIN,
    getMinHeight: () => measureWidgetHeight(node.size?.[0]),
  });
  if (domWidget) {
    domWidget.serialize = false;
    domWidget.computeSize = (width) => [
      Number.isFinite(width) && width > 0 ? width : (node.size?.[0] || 340),
      measureWidgetHeight(width),
    ];
  }

  st.domWidget = domWidget;
  st.measureWidgetHeight = measureWidgetHeight;
  st.scheduleRefit = scheduleRefit;
  st.lastWidgetH = measureWidgetHeight(node.size?.[0]);

  enrichSockets(node, matcher);
  scheduleRefit();

  chainOnRemoved(node, () => {
    if (st.rafId && typeof cancelAnimationFrame !== "undefined") {
      cancelAnimationFrame(st.rafId);
      st.rafId = 0;
    }
    disposeState(node, ST_KEY);
  });

  return st;
}

app.registerExtension({
  name: "MiniMaxH3.RefPictureHintUI",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    const nodeName = nodeData?.name;
    if (!nodeName || !Object.prototype.hasOwnProperty.call(TARGET_SOCKETS, nodeName)) return;

    const origCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = origCreated?.apply(this, arguments);
      buildDom(this, nodeName);
      return r;
    };

    const origCfg = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = origCfg?.apply(this, arguments);
      const st = buildDom(this, nodeName);
      st.scheduleRefit();
      return r;
    };

    const origConn = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function () {
      const r = origConn?.apply(this, arguments);
      enrichSockets(this, TARGET_SOCKETS[nodeName]);
      return r;
    };

    const origResize = nodeType.prototype.onResize;
    nodeType.prototype.onResize = function () {
      const r = origResize?.apply(this, arguments);
      const st = this[ST_KEY];
      if (!st || vueNodesActive()) return r;
      const nextH = st.measureWidgetHeight(this.size?.[0]);
      if (nextH !== st.lastWidgetH) {
        st.lastWidgetH = nextH;
        st.scheduleRefit();
      }
      return r;
    };
  },
});
