/**
 * mmx_h3_writer_styles.js — Scoped Cinema-UI (--cu-*) stylesheet for the Floating H3 Prompt Writer studio.
 *
 * Uses our Obsidian Crimson Cinema-UI design tokens (--cu-*) exclusively:
 * - Zero raw hex literals
 * - Zero font sizes below 11px
 * - Strictly .mmx-hw* / mmx-hw-hl-* namespace (zero collisions with third_party h3ps-*)
 * License: GPL-3.0 (ComfyUI-MiniMaxSuite)
 */

export const WRITER_STYLE_ID = "mmx-hw-studio-css-v2";

export const WRITER_STUDIO_CSS = `
.mmx-hw {
  position: fixed;
  z-index: 10020;
  display: grid;
  grid-template-rows: 48px 42px auto minmax(0, 1fr) 54px;
  min-width: 780px;
  min-height: 520px;
  border-radius: 12px;
  background: var(--cu-ground);
  border: 1px solid var(--cu-edge-strong);
  color: var(--cu-ink);
  font-family: var(--cu-font-ui);
  font-size: 12px;
  line-height: 1.4;
  box-shadow: 0 24px 64px color-mix(in srgb, var(--cu-ground) 80%, transparent);
  overflow: hidden;
  box-sizing: border-box;
}
.mmx-hw *, .mmx-hw *::before, .mmx-hw *::after {
  box-sizing: border-box;
}
.mmx-hw--shaded {
  min-height: 0 !important;
  height: auto !important;
  grid-template-rows: 48px;
}
.mmx-hw--shaded > :not(.mmx-hw__hdr) {
  display: none !important;
}
.mmx-hw--full {
  left: 10px !important;
  top: 10px !important;
  width: calc(100vw - 20px) !important;
  height: calc(100vh - 20px) !important;
  border-radius: 10px;
}

/* Header */
.mmx-hw__hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 0 12px 0 16px;
  background: var(--cu-panel);
  border-bottom: 1px solid var(--cu-edge);
  cursor: move;
  user-select: none;
  min-width: 0;
}
.mmx-hw__hdr-left, .mmx-hw__hdr-right {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
}
.mmx-hw__brand {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  flex-shrink: 0;
}
.mmx-hw__brand-mark {
  display: inline-grid;
  place-items: center;
  width: 28px;
  height: 24px;
  border-radius: 6px;
  background: color-mix(in srgb, var(--cu-accent) 22%, var(--cu-raised));
  border: 1px solid color-mix(in srgb, var(--cu-accent) 55%, var(--cu-edge));
  color: var(--cu-ink);
  font-size: 11px;
  font-weight: 800;
  letter-spacing: 0.03em;
}
.mmx-hw__title {
  font-weight: 700;
  font-size: 13px;
  letter-spacing: -0.01em;
  white-space: nowrap;
}
.mmx-hw__target-wrap {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  min-width: 0;
}
.mmx-hw__sync-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  flex-shrink: 0;
  background: var(--cu-edge-strong);
}
.mmx-hw__sync-dot[data-state="synced"] { background: var(--cu-ok); }
.mmx-hw__sync-dot[data-state="dirty"] { background: var(--cu-warn); }

/* Unified Sub-Toolbar: Mode tabs (left) + Output Header (right) matching studio layout */
.mmx-hw__subbar {
  display: grid;
  grid-template-columns: minmax(360px, 44%) minmax(0, 1fr);
  background: var(--cu-sunken);
  border-bottom: 1px solid var(--cu-edge);
  min-width: 0;
}
.mmx-hw__modes {
  display: flex;
  align-items: center;
  gap: 2px;
  padding: 0 12px;
  border-right: 1px solid var(--cu-edge);
  overflow-x: auto;
  scrollbar-width: none;
}
.mmx-hw__mode-tab {
  all: unset;
  box-sizing: border-box;
  position: relative;
  display: inline-flex;
  align-items: center;
  height: 30px;
  padding: 0 8px;
  border-radius: 6px;
  border: 1px solid transparent;
  font-size: 11px;
  font-weight: 600;
  color: var(--cu-ink-dim);
  cursor: pointer;
  white-space: nowrap;
  transition: color 120ms ease, border-color 120ms ease, background 120ms ease;
}
.mmx-hw__mode-tab:hover {
  color: var(--cu-ink);
  background: color-mix(in srgb, var(--cu-raised) 65%, transparent);
}
.mmx-hw__mode-tab[aria-selected="true"] {
  color: var(--cu-ink);
  background: var(--cu-panel);
  border-color: var(--cu-edge-strong);
  box-shadow: inset 0 -2px 0 var(--cu-accent);
}
.mmx-hw__out-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 0 20px;
  min-width: 0;
}
.mmx-hw__seg {
  display: inline-flex;
  align-items: center;
  padding: 2px;
  border-radius: 7px;
  background: var(--cu-ground);
  border: 1px solid var(--cu-edge);
  gap: 2px;
}
.mmx-hw__seg-btn {
  all: unset;
  box-sizing: border-box;
  display: inline-flex;
  align-items: center;
  height: 24px;
  padding: 0 9px;
  border-radius: 5px;
  font-size: 11px;
  font-weight: 600;
  color: var(--cu-ink-dim);
  cursor: pointer;
  transition: color 120ms ease, background 120ms ease;
}
.mmx-hw__seg-btn:hover {
  color: var(--cu-ink);
}
.mmx-hw__seg-btn[aria-pressed="true"] {
  background: var(--cu-raised);
  color: var(--cu-ink);
}

/* Error / warning strip */
.mmx-hw__banner-stack {
  display: flex;
  flex-direction: column;
}
.mmx-hw__err {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 7px 16px;
  background: color-mix(in srgb, var(--cu-danger) 16%, var(--cu-panel));
  border-bottom: 1px solid var(--cu-danger);
  color: var(--cu-ink);
  font-size: 12px;
}
.mmx-hw__err-msg {
  flex: 1 1 auto;
  min-width: 0;
  word-break: break-word;
}
.mmx-hw__err-actions {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-shrink: 0;
  flex-wrap: wrap;
}
.mmx-hw__note {
  padding: 6px 10px;
  border-radius: 6px;
  background: color-mix(in srgb, var(--cu-warn) 12%, var(--cu-panel));
  border-left: 2px solid var(--cu-warn);
  color: var(--cu-warn);
  font-size: 11px;
  line-height: 1.4;
}

/* 2-pane Studio Workbench */
.mmx-hw__body {
  display: grid;
  grid-template-columns: minmax(360px, 44%) minmax(0, 1fr);
  min-height: 0;
  overflow: hidden;
  background: var(--cu-ground);
}
.mmx-hw__pane {
  display: flex;
  flex-direction: column;
  gap: 13px;
  padding: 18px 20px;
  min-width: 0;
  min-height: 0;
  overflow-y: auto;
  scrollbar-width: thin;
}
.mmx-hw__pane--left {
  border-right: 1px solid var(--cu-edge);
  background: var(--cu-sunken);
}
.mmx-hw__pane--right {
  background: var(--cu-ground);
  overflow: hidden;
}

/* Shared controls */
.mmx-hw__sec-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.mmx-hw__kicker {
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--cu-ink-dim);
}
.mmx-hw__heading {
  font-size: 15px;
  font-weight: 650;
  color: var(--cu-ink);
  margin: 0;
}
.mmx-hw__subcopy {
  font-size: 11px;
  color: var(--cu-ink-dim);
}
.mmx-hw__row {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.mmx-hw__btn {
  all: unset;
  box-sizing: border-box;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  cursor: pointer;
  height: 30px;
  padding: 0 11px;
  border-radius: 6px;
  font-size: 12px;
  font-weight: 600;
  background: var(--cu-raised);
  border: 1px solid var(--cu-edge-strong);
  color: var(--cu-ink);
  white-space: nowrap;
  transition: border-color 120ms ease, background 120ms ease, color 120ms ease;
}
.mmx-hw__btn--sm {
  height: 26px;
  padding: 0 9px;
  font-size: 11px;
}
.mmx-hw__btn--ghost {
  background: transparent;
  border-color: transparent;
  color: var(--cu-ink-soft);
}
.mmx-hw__btn--ghost:hover:not(:disabled) {
  border-color: var(--cu-edge);
  background: var(--cu-raised);
  color: var(--cu-ink);
}
.mmx-hw__btn:hover:not(:disabled) {
  border-color: var(--cu-accent);
  background: color-mix(in srgb, var(--cu-accent) 16%, var(--cu-raised));
}
.mmx-hw__btn:disabled {
  opacity: 0.42;
  cursor: not-allowed;
}
.mmx-hw__btn--primary {
  background: var(--cu-accent);
  border-color: var(--cu-accent);
  color: var(--cu-on-accent);
}
.mmx-hw__btn--primary:hover:not(:disabled) {
  background: var(--cu-accent-hover);
  border-color: var(--cu-accent-hover);
}
.mmx-hw__btn--accent-soft {
  border-color: color-mix(in srgb, var(--cu-accent) 65%, var(--cu-edge));
  background: color-mix(in srgb, var(--cu-accent) 22%, var(--cu-panel));
  color: var(--cu-ink);
}
.mmx-hw__btn--danger {
  border-color: var(--cu-danger);
  background: color-mix(in srgb, var(--cu-danger) 18%, var(--cu-panel));
  color: var(--cu-ink);
}
.mmx-hw__btn:focus-visible,
.mmx-hw__select:focus-visible,
.mmx-hw__input:focus-visible,
.mmx-hw__ta:focus-visible {
  outline: 2px solid var(--cu-accent);
  outline-offset: 1px;
}
.mmx-hw__select, .mmx-hw__input, .mmx-hw__ta {
  font-family: var(--cu-font-ui);
  font-size: 12px;
  color: var(--cu-ink);
  background: var(--cu-panel);
  border: 1px solid var(--cu-edge-strong);
  border-radius: 6px;
  padding: 5px 9px;
}
.mmx-hw__select {
  height: 30px;
  max-width: 240px;
}
.mmx-hw__input {
  height: 30px;
}
.mmx-hw__ta {
  width: 100%;
  resize: vertical;
  min-height: 74px;
  line-height: 1.5;
}
.mmx-hw__pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 500;
  background: var(--cu-panel);
  border: 1px solid var(--cu-edge);
  color: var(--cu-ink-soft);
  white-space: nowrap;
}
.mmx-hw__pill[data-tone="ok"] {
  border-color: color-mix(in srgb, var(--cu-ok) 65%, var(--cu-edge));
  color: var(--cu-ok);
}
.mmx-hw__pill[data-tone="warn"] {
  border-color: color-mix(in srgb, var(--cu-warn) 65%, var(--cu-edge));
  color: var(--cu-warn);
}
.mmx-hw__pill[data-tone="danger"] {
  border-color: color-mix(in srgb, var(--cu-danger) 65%, var(--cu-edge));
  color: var(--cu-danger);
}

/* Media section & thumbnail card grid */
.mmx-hw__media-filters {
  display: flex;
  align-items: center;
  gap: 4px;
  flex-wrap: wrap;
}
.mmx-hw__filter-btn {
  all: unset;
  box-sizing: border-box;
  display: inline-flex;
  align-items: center;
  gap: 5px;
  height: 26px;
  padding: 0 9px;
  border-radius: 6px;
  border: 1px solid transparent;
  color: var(--cu-ink-soft);
  font-size: 11px;
  font-weight: 600;
  cursor: pointer;
}
.mmx-hw__filter-btn:hover {
  background: var(--cu-raised);
  color: var(--cu-ink);
}
.mmx-hw__filter-btn[aria-pressed="true"] {
  border-color: var(--cu-edge-strong);
  background: var(--cu-raised);
  color: var(--cu-ink);
}
.mmx-hw__media-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(156px, 1fr));
  gap: 10px;
}
.mmx-hw__media-grid.is-dragover {
  outline: 2px dashed var(--cu-accent);
  outline-offset: 3px;
  border-radius: 8px;
}
.mmx-hw__card, .mmx-hw__add-card {
  position: relative;
  height: 148px;
  border-radius: 9px;
  border: 1px solid var(--cu-edge);
  background: var(--cu-panel);
  overflow: hidden;
  transition: border-color 120ms ease, box-shadow 120ms ease;
}
.mmx-hw__card:hover, .mmx-hw__add-card:hover {
  border-color: color-mix(in srgb, var(--cu-accent) 65%, var(--cu-edge));
}
.mmx-hw__card.is-dragging {
  opacity: 0.45;
  border-style: dashed;
}
.mmx-hw__card.is-drop-target {
  border-color: var(--cu-accent);
  box-shadow: 0 0 0 2px color-mix(in srgb, var(--cu-accent) 28%, transparent);
}
.mmx-hw__card-preview {
  position: absolute;
  inset: 0 0 42px;
  overflow: hidden;
  background: var(--cu-ground);
  display: grid;
  place-items: center;
}
.mmx-hw__card-bg {
  position: absolute;
  inset: -10px;
  background-position: center;
  background-size: cover;
  filter: blur(10px) brightness(0.36);
  opacity: 0.72;
}
.mmx-hw__card-img {
  position: relative;
  z-index: 1;
  width: 100%;
  height: 100%;
  object-fit: contain;
  cursor: pointer;
}
.mmx-hw__card-placeholder {
  position: relative;
  z-index: 1;
  font-size: 11px;
  color: var(--cu-ink-dim);
  text-align: center;
  padding: 6px;
}
.mmx-hw__card-badge {
  position: absolute;
  z-index: 3;
  left: 6px;
  top: 6px;
  padding: 2px 6px;
  border-radius: 4px;
  font-size: 11px;
  font-weight: 600;
  background: color-mix(in srgb, var(--cu-ground) 84%, transparent);
  border: 1px solid var(--cu-edge-strong);
  color: var(--cu-ink-soft);
}
.mmx-hw__card-actions {
  position: absolute;
  z-index: 4;
  right: 6px;
  top: 6px;
  display: flex;
  gap: 4px;
  opacity: 0;
  transition: opacity 120ms ease;
}
.mmx-hw__card:hover .mmx-hw__card-actions,
.mmx-hw__card:focus-within .mmx-hw__card-actions {
  opacity: 1;
}
.mmx-hw__card-iconbtn {
  all: unset;
  box-sizing: border-box;
  display: inline-grid;
  place-items: center;
  width: 22px;
  height: 22px;
  border-radius: 5px;
  background: color-mix(in srgb, var(--cu-ground) 88%, transparent);
  border: 1px solid var(--cu-edge-strong);
  color: var(--cu-ink);
  font-size: 11px;
  font-weight: 700;
  cursor: pointer;
}
.mmx-hw__card-iconbtn:hover {
  border-color: var(--cu-accent);
  background: var(--cu-raised);
}
.mmx-hw__card-meta {
  position: absolute;
  left: 8px;
  right: 8px;
  bottom: 6px;
  display: flex;
  flex-direction: column;
  gap: 1px;
  min-width: 0;
}
.mmx-hw__card-tag {
  all: unset;
  font-size: 12px;
  font-weight: 650;
  color: var(--cu-ink);
  cursor: pointer;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.mmx-hw__card-tag:hover {
  color: var(--cu-accent-hover);
  text-decoration: underline;
}
.mmx-hw__card-sub {
  font-size: 11px;
  color: var(--cu-ink-dim);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.mmx-hw__add-card {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 4px;
  border-style: dashed;
  background: color-mix(in srgb, var(--cu-panel) 65%, transparent);
  color: var(--cu-ink-soft);
  cursor: pointer;
  text-align: center;
  padding: 8px;
}
.mmx-hw__add-card strong {
  font-size: 12px;
  color: var(--cu-ink);
}
.mmx-hw__add-card span {
  font-size: 11px;
  color: var(--cu-ink-dim);
}

/* Duration & Aspect Ratio row */
.mmx-hw__controls-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  gap: 12px;
  align-items: end;
}
.mmx-hw__field {
  display: flex;
  flex-direction: column;
  gap: 5px;
  min-width: 0;
}
.mmx-hw__field-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}
.mmx-hw__slider-box {
  display: flex;
  align-items: center;
  height: 34px;
  padding: 0 11px;
  border-radius: 7px;
  border: 1px solid var(--cu-edge-strong);
  background: var(--cu-panel);
}
.mmx-hw__range {
  width: 100%;
  height: 18px;
  margin: 0;
  appearance: none;
  background: transparent;
  accent-color: var(--cu-accent);
  cursor: pointer;
}
.mmx-hw__range::-webkit-slider-runnable-track {
  height: 3px;
  border-radius: 3px;
  background: linear-gradient(90deg, var(--cu-accent) 0 var(--mmx-range-pct, 36%), var(--cu-edge-strong) var(--mmx-range-pct, 36%) 100%);
}
.mmx-hw__range::-webkit-slider-thumb {
  width: 14px;
  height: 14px;
  margin-top: -5.5px;
  appearance: none;
  border-radius: 50%;
  border: 2px solid var(--cu-panel);
  background: var(--cu-accent);
  box-shadow: 0 0 0 1px color-mix(in srgb, var(--cu-accent) 65%, transparent);
}
.mmx-hw__range::-moz-range-track {
  height: 3px;
  border-radius: 3px;
  background: var(--cu-edge-strong);
}
.mmx-hw__range::-moz-range-progress {
  height: 3px;
  border-radius: 3px;
  background: var(--cu-accent);
}
.mmx-hw__range::-moz-range-thumb {
  width: 12px;
  height: 12px;
  border-radius: 50%;
  border: 2px solid var(--cu-panel);
  background: var(--cu-accent);
}
.mmx-hw__choice {
  position: relative;
}
.mmx-hw__choice-btn {
  all: unset;
  box-sizing: border-box;
  display: flex;
  align-items: center;
  justify-content: space-between;
  width: 100%;
  height: 34px;
  padding: 0 11px;
  border-radius: 7px;
  border: 1px solid var(--cu-edge-strong);
  background: var(--cu-panel);
  color: var(--cu-ink);
  font-size: 12px;
  cursor: pointer;
}
.mmx-hw__choice-btn:hover {
  border-color: var(--cu-accent);
}
.mmx-hw__choice-btn em {
  font-style: normal;
  color: var(--cu-ink-dim);
  font-size: 11px;
  margin-left: auto;
  margin-right: 6px;
}
.mmx-hw__popover {
  position: absolute;
  z-index: 40;
  top: calc(100% + 5px);
  right: 0;
  min-width: 220px;
  padding: 5px;
  border-radius: 8px;
  background: var(--cu-raised);
  border: 1px solid var(--cu-edge-strong);
  box-shadow: 0 14px 36px color-mix(in srgb, var(--cu-ground) 80%, transparent);
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.mmx-hw__popover[hidden] {
  display: none;
}
.mmx-hw__popover-item {
  all: unset;
  box-sizing: border-box;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 6px 9px;
  border-radius: 5px;
  font-size: 12px;
  color: var(--cu-ink);
  cursor: pointer;
}
.mmx-hw__popover-item:hover {
  background: color-mix(in srgb, var(--cu-accent) 18%, var(--cu-panel));
}
.mmx-hw__popover-item[aria-pressed="true"] {
  background: color-mix(in srgb, var(--cu-accent) 24%, var(--cu-panel));
  color: var(--cu-ink);
}
.mmx-hw__popover-item em {
  font-style: normal;
  color: var(--cu-ink-dim);
  font-size: 11px;
}

/* Collapsible 1-row Model bar + Drawer */
.mmx-hw__model-card {
  border-radius: 9px;
  border: 1px solid var(--cu-edge-strong);
  background: var(--cu-panel);
  overflow: hidden;
}
.mmx-hw__model-row {
  all: unset;
  box-sizing: border-box;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  width: 100%;
  padding: 9px 12px;
  cursor: pointer;
  background: var(--cu-panel);
}
.mmx-hw__model-row:hover {
  background: var(--cu-raised);
}
.mmx-hw__model-row-main {
  display: flex;
  flex-direction: column;
  min-width: 0;
}
.mmx-hw__model-row-sub {
  font-size: 11px;
  color: var(--cu-ink-dim);
}
.mmx-hw__model-row-name {
  font-size: 12px;
  font-weight: 650;
  color: var(--cu-ink);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.mmx-hw__model-drawer {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 10px 12px 12px;
  border-top: 1px solid var(--cu-edge);
  background: var(--cu-sunken);
}
.mmx-hw__model-drawer[hidden] {
  display: none;
}
.mmx-hw__keys-row {
  display: flex;
  align-items: center;
  gap: 5px;
  flex-wrap: wrap;
}
.mmx-hw__key-chip {
  all: unset;
  box-sizing: border-box;
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  border: 1px solid var(--cu-edge);
  background: var(--cu-panel);
  color: var(--cu-ink-soft);
  cursor: pointer;
}
.mmx-hw__key-chip[data-set="true"] {
  border-color: color-mix(in srgb, var(--cu-ok) 65%, var(--cu-edge));
  color: var(--cu-ok);
}
.mmx-hw__key-chip:hover {
  border-color: var(--cu-accent);
}
.mmx-hw__gpu-box {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 8px 10px;
  border-radius: 7px;
  border: 1px solid var(--cu-edge);
  background: var(--cu-panel);
  font-size: 11px;
  color: var(--cu-ink-soft);
}
.mmx-hw__model-pick {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 5px 8px;
  border-radius: 6px;
  border: 1px solid var(--cu-edge);
  background: var(--cu-raised);
  cursor: pointer;
  font-size: 11px;
  color: var(--cu-ink);
}
.mmx-hw__model-pick:hover {
  border-color: var(--cu-accent);
}

/* Right pane: Prompt Studio & Single-Text-Node Highlighter */
.mmx-hw__chips-bar {
  display: flex;
  align-items: center;
  gap: 5px;
  flex-wrap: wrap;
}
.mmx-hw__chip {
  all: unset;
  box-sizing: border-box;
  display: inline-flex;
  align-items: center;
  padding: 2px 8px;
  border-radius: 5px;
  font-family: var(--cu-font-mono);
  font-size: 11px;
  font-weight: 600;
  cursor: pointer;
  border: 1px solid var(--cu-edge-strong);
  background: var(--cu-raised);
  color: var(--cu-ink);
}
.mmx-hw__chip:hover {
  border-color: var(--cu-accent);
  background: color-mix(in srgb, var(--cu-accent) 18%, var(--cu-raised));
}
.mmx-hw__editor-wrap {
  position: relative;
  flex: 1 1 auto;
  min-height: 220px;
  border-radius: 9px;
  border: 1px solid var(--cu-edge-strong);
  background: var(--cu-panel);
  overflow: hidden;
}
.mmx-hw__editor-wrap:focus-within {
  border-color: var(--cu-accent);
}
.mmx-hw .mmx-hw__editor-mirror,
.mmx-hw textarea.mmx-hw__editor-ta {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  margin: 0 !important;
  padding: 16px 18px 44px !important;
  border: 0 !important;
  outline: none !important;
  box-sizing: border-box !important;
  font-family: var(--cu-font-mono) !important;
  font-size: 13px !important;
  font-weight: 400 !important;
  font-style: normal !important;
  font-variant-ligatures: none !important;
  line-height: 1.65 !important;
  letter-spacing: 0 !important;
  word-spacing: 0 !important;
  white-space: pre-wrap !important;
  overflow-wrap: break-word !important;
  word-break: break-word !important;
  tab-size: 2 !important;
  overflow-y: scroll !important;
  scrollbar-gutter: stable !important;
  scrollbar-width: thin;
}
.mmx-hw .mmx-hw__editor-mirror {
  z-index: 1;
  color: transparent !important;
  pointer-events: none;
  background: transparent !important;
}
.mmx-hw textarea.mmx-hw__editor-ta {
  z-index: 2;
  resize: none !important;
  background: transparent !important;
  color: var(--cu-ink) !important;
  caret-color: var(--cu-accent) !important;
}
/* CSS Custom Highlight API tokens (Cinema-UI Obsidian Crimson palette, zero hex literals) */
::highlight(mmx-hw-hl-section)  { background-color: color-mix(in srgb, var(--cu-accent) 18%, transparent); }
::highlight(mmx-hw-hl-subject)  { background-color: color-mix(in srgb, var(--cu-series-4) 20%, transparent); }
::highlight(mmx-hw-hl-image)    { background-color: color-mix(in srgb, var(--cu-ok) 20%, transparent); }
::highlight(mmx-hw-hl-video)    { background-color: color-mix(in srgb, var(--cu-series-1) 20%, transparent); }
::highlight(mmx-hw-hl-audio)    { background-color: color-mix(in srgb, var(--cu-warn) 20%, transparent); }
::highlight(mmx-hw-hl-shot)     { background-color: color-mix(in srgb, var(--cu-warn) 16%, transparent); }
::highlight(mmx-hw-hl-time)     { background-color: color-mix(in srgb, var(--cu-series-5) 24%, transparent); }
::highlight(mmx-hw-hl-dialogue) { background-color: color-mix(in srgb, var(--cu-series-2) 22%, transparent); }

/* Safe DOM fallback marks */
.mmx-hw__editor-mirror mark { color: transparent; border-radius: 3px; }
.mmx-hw__editor-mirror mark.mmx-hw-hl--section  { background: color-mix(in srgb, var(--cu-accent) 20%, transparent); }
.mmx-hw__editor-mirror mark.mmx-hw-hl--subject  { background: color-mix(in srgb, var(--cu-series-4) 22%, transparent); }
.mmx-hw__editor-mirror mark.mmx-hw-hl--image    { background: color-mix(in srgb, var(--cu-ok) 22%, transparent); }
.mmx-hw__editor-mirror mark.mmx-hw-hl--video    { background: color-mix(in srgb, var(--cu-series-1) 24%, transparent); }
.mmx-hw__editor-mirror mark.mmx-hw-hl--audio    { background: color-mix(in srgb, var(--cu-warn) 22%, transparent); }
.mmx-hw__editor-mirror mark.mmx-hw-hl--shot     { background: color-mix(in srgb, var(--cu-warn) 18%, transparent); }
.mmx-hw__editor-mirror mark.mmx-hw-hl--time     { background: color-mix(in srgb, var(--cu-series-5) 26%, transparent); }
.mmx-hw__editor-mirror mark.mmx-hw-hl--dialogue { background: color-mix(in srgb, var(--cu-series-2) 24%, transparent); }

/* Hover-peek reference thumbnail popover */
.mmx-hw__peek {
  position: absolute;
  z-index: 6;
  right: 14px;
  top: 12px;
  display: flex;
  align-items: center;
  gap: 9px;
  max-width: 240px;
  padding: 6px 8px;
  border-radius: 8px;
  background: var(--cu-raised);
  border: 1px solid var(--cu-accent);
  box-shadow: 0 10px 28px color-mix(in srgb, var(--cu-ground) 75%, transparent);
  pointer-events: none;
}
.mmx-hw__peek[hidden] { display: none; }
.mmx-hw__peek img {
  width: 56px;
  height: 42px;
  object-fit: cover;
  border-radius: 5px;
  background: var(--cu-ground);
  flex-shrink: 0;
}
.mmx-hw__peek-copy {
  display: flex;
  flex-direction: column;
  min-width: 0;
  font-size: 11px;
}
.mmx-hw__peek-copy strong {
  color: var(--cu-ink);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.mmx-hw__peek-copy span {
  color: var(--cu-ink-dim);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.mmx-hw__meta-strip {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-family: var(--cu-font-mono);
  font-size: 11px;
  color: var(--cu-ink-dim);
  flex-wrap: wrap;
}
.mmx-hw__sees-pane {
  flex: 1 1 auto;
  min-height: 220px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 12px;
  border-radius: 9px;
  border: 1px solid var(--cu-edge);
  background: var(--cu-panel);
}
.mmx-hw__sees-pane[hidden] { display: none; }
.mmx-hw__sees-pre {
  margin: 0;
  padding: 8px 10px;
  border-radius: 6px;
  background: var(--cu-sunken);
  border: 1px solid var(--cu-edge);
  font-family: var(--cu-font-mono);
  font-size: 11px;
  white-space: pre-wrap;
  word-break: break-word;
  color: var(--cu-ink-soft);
}
.mmx-hw__refine-bar {
  display: flex;
  align-items: center;
  gap: 6px;
}
.mmx-hw__refine-bar[hidden] { display: none; }

/* Footer */
.mmx-hw__ftr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 0 16px;
  background: var(--cu-panel);
  border-top: 1px solid var(--cu-edge);
}
.mmx-hw__ftr-left, .mmx-hw__ftr-right {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
}
.mmx-hw__spinner {
  display: inline-block;
  width: 12px;
  height: 12px;
  border-radius: 50%;
  border: 2px solid color-mix(in srgb, var(--cu-on-accent) 35%, transparent);
  border-top-color: var(--cu-on-accent);
  animation: mmx-hw-spin 0.7s linear infinite;
}
@keyframes mmx-hw-spin { to { transform: rotate(360deg); } }

.mmx-hw__resize {
  position: absolute;
  right: 2px;
  bottom: 2px;
  width: 14px;
  height: 14px;
  cursor: nwse-resize;
  border-right: 2px solid var(--cu-edge-strong);
  border-bottom: 2px solid var(--cu-edge-strong);
}

/* Collapsible details inside left pane */
.mmx-hw__details {
  border-radius: 7px;
  border: 1px solid var(--cu-edge);
  background: var(--cu-panel);
  padding: 6px 10px;
}
.mmx-hw__details summary {
  cursor: pointer;
  font-size: 11px;
  font-weight: 600;
  color: var(--cu-ink-soft);
  user-select: none;
}
.mmx-hw__details[open] summary {
  margin-bottom: 8px;
  color: var(--cu-ink);
}

/* Floating draggable edge-snapping canvas launcher button */
.mmx-hw-fab {
  position: fixed;
  z-index: 9990;
  box-sizing: border-box;
  display: inline-flex;
  align-items: center;
  gap: 7px;
  height: 38px;
  padding: 0 11px 0 7px;
  border-radius: 10px;
  border: 1px solid var(--cu-edge-strong);
  background: color-mix(in srgb, var(--cu-panel) 94%, var(--cu-ground));
  color: var(--cu-ink);
  font-family: var(--cu-font-ui);
  font-size: 12px;
  font-weight: 650;
  line-height: 1;
  letter-spacing: -0.01em;
  box-shadow: 0 8px 24px color-mix(in srgb, var(--cu-ground) 72%, transparent);
  cursor: grab;
  user-select: none;
  touch-action: none;
  transition: border-color 140ms ease, background 140ms ease, box-shadow 140ms ease, left 160ms ease, top 160ms ease;
}
.mmx-hw-fab.is-dragging {
  cursor: grabbing;
  transition: none;
  border-color: var(--cu-accent);
  box-shadow: 0 14px 32px color-mix(in srgb, var(--cu-ground) 84%, transparent);
}
.mmx-hw-fab:hover {
  border-color: var(--cu-accent);
  background: color-mix(in srgb, var(--cu-accent) 14%, var(--cu-panel));
}
.mmx-hw-fab[data-open="true"] {
  border-color: var(--cu-accent);
  background: color-mix(in srgb, var(--cu-accent) 22%, var(--cu-panel));
}
.mmx-hw-fab:focus-visible {
  outline: 2px solid var(--cu-accent);
  outline-offset: 2px;
}
.mmx-hw-fab__mark {
  display: inline-grid;
  place-items: center;
  width: 24px;
  height: 24px;
  border-radius: 6px;
  background: color-mix(in srgb, var(--cu-accent) 24%, var(--cu-raised));
  border: 1px solid color-mix(in srgb, var(--cu-accent) 60%, var(--cu-edge));
  color: var(--cu-ink);
  font-size: 11px;
  font-weight: 800;
  letter-spacing: 0.02em;
}
.mmx-hw-fab__lbl {
  white-space: nowrap;
}
.mmx-hw-fab__dot {
  position: absolute;
  top: -3px;
  right: -3px;
  width: 10px;
  height: 10px;
  border-radius: 50%;
  border: 2px solid var(--cu-ground);
  background: var(--cu-ok);
  pointer-events: none;
}
.mmx-hw-fab__dot[data-status="idle"] {
  display: none;
}
.mmx-hw-fab__dot[data-status="writing"] {
  background: var(--cu-accent);
  animation: mmx-hw-pulse 1.1s ease-in-out infinite;
}
.mmx-hw-fab__dot[data-status="ready"] {
  background: var(--cu-ok);
}
@keyframes mmx-hw-pulse {
  0%, 100% { transform: scale(1); opacity: 1; }
  50% { transform: scale(1.28); opacity: 0.65; }
}
`;
