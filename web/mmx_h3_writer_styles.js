/**
 * mmx_h3_writer_styles.js — Scoped Cinema-UI (--cu-*) stylesheet for Floating H3 Prompt Writer Studio v2.
 *
 * Uses our Obsidian Crimson Cinema-UI design tokens (--cu-*) + scoped hsl() syntax hues:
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
  grid-template-rows: 56px 48px auto minmax(0, 1fr) 58px;
  min-width: 820px;
  min-height: 540px;
  border-radius: 12px;
  background: var(--cu-ground);
  border: 1px solid var(--cu-edge-strong);
  color: var(--cu-ink);
  font-family: var(--cu-font-ui);
  font-size: 13px;
  line-height: 1.45;
  box-shadow: 0 24px 68px color-mix(in srgb, var(--cu-ground) 84%, transparent);
  overflow: hidden;
  box-sizing: border-box;
}
.mmx-hw *, .mmx-hw *::before, .mmx-hw *::after {
  box-sizing: border-box;
}
.mmx-hw--flat {
  border-radius: 0 !important;
}
.mmx-hw--shaded {
  min-height: 0 !important;
  height: auto !important;
  grid-template-rows: 56px;
}
.mmx-hw--shaded > :not(.mmx-hw__hdr) {
  display: none !important;
}
.mmx-hw--alt-ws {
  grid-template-rows: 56px auto minmax(0, 1fr);
}
.mmx-hw--full {
  left: 10px !important;
  top: 10px !important;
  width: calc(100vw - 20px) !important;
  height: calc(100vh - 20px) !important;
  border-radius: 10px;
}
.mmx-hw__ico {
  flex-shrink: 0;
  display: inline-block;
  vertical-align: middle;
}

/* Header (56px studio rhythm) */
.mmx-hw__hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 0 16px 0 20px;
  background: var(--cu-panel);
  border-bottom: 1px solid var(--cu-edge);
  cursor: move;
  user-select: none;
  min-width: 0;
}
.mmx-hw__hdr-left, .mmx-hw__hdr-right {
  display: flex;
  align-items: center;
  gap: 10px;
  min-width: 0;
}
.mmx-hw__hdr-left {
  flex: 1 1 auto;
}
.mmx-hw__hdr-right {
  flex: 0 0 auto;
}
.mmx-hw__brand {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  flex-shrink: 0;
}
.mmx-hw__brand-mark {
  display: inline-grid;
  place-items: center;
  width: 32px;
  height: 28px;
  border-radius: 7px;
  background: color-mix(in srgb, var(--cu-accent) 24%, var(--cu-raised));
  border: 1px solid color-mix(in srgb, var(--cu-accent) 60%, var(--cu-edge));
  color: var(--cu-ink);
  font-size: 12px;
  font-weight: 800;
  letter-spacing: 0.03em;
}
.mmx-hw__title {
  font-weight: 700;
  font-size: 15px;
  letter-spacing: -0.015em;
  white-space: nowrap;
}

/* Custom styled Target Picker & Header Popovers */
.mmx-hw__picker-wrap {
  position: relative;
  display: inline-flex;
  align-items: center;
  flex: 0 1 280px;
  min-width: 120px;
}
.mmx-hw__target-btn {
  all: unset;
  box-sizing: border-box;
  display: inline-flex;
  align-items: center;
  gap: 8px;
  height: 34px;
  max-width: 100%;
  min-width: 0;
  padding: 0 11px;
  border-radius: 7px;
  border: 1px solid var(--cu-edge-strong);
  background: var(--cu-raised);
  color: var(--cu-ink);
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  transition: border-color 120ms ease, background 120ms ease;
}
.mmx-hw__target-btn:hover {
  border-color: var(--cu-accent);
  background: color-mix(in srgb, var(--cu-accent) 12%, var(--cu-raised));
}
.mmx-hw__target-btn-lbl {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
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
.mmx-hw__sync-tag {
  font-size: 11px;
  font-weight: 600;
  padding: 1px 6px;
  border-radius: 4px;
  background: var(--cu-panel);
  color: var(--cu-ink-dim);
  flex-shrink: 0;
}
.mmx-hw__sync-tag[data-state="synced"] { color: var(--cu-ok); }
.mmx-hw__sync-tag[data-state="dirty"] { color: var(--cu-warn); }

.mmx-hw__menu {
  position: absolute;
  z-index: 60;
  top: calc(100% + 6px);
  left: 0;
  min-width: 290px;
  max-width: 390px;
  padding: 6px;
  border-radius: 9px;
  border: 1px solid var(--cu-edge-strong);
  background: var(--cu-raised);
  box-shadow: 0 18px 44px color-mix(in srgb, var(--cu-ground) 86%, transparent);
  display: flex;
  flex-direction: column;
  gap: 3px;
}
.mmx-hw__menu--right {
  left: auto;
  right: 0;
}
.mmx-hw__menu[hidden] {
  display: none;
}
.mmx-hw__menu-item {
  all: unset;
  box-sizing: border-box;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  width: 100%;
  padding: 8px 10px;
  border-radius: 6px;
  color: var(--cu-ink);
  font-size: 12px;
  cursor: pointer;
  text-decoration: none;
}
.mmx-hw__menu-item:hover {
  background: color-mix(in srgb, var(--cu-accent) 16%, var(--cu-panel));
}
.mmx-hw__menu-item[aria-selected="true"] {
  background: color-mix(in srgb, var(--cu-accent) 22%, var(--cu-panel));
}
.mmx-hw__menu-item-main {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
}
.mmx-hw__menu-item-main strong {
  font-size: 12px;
  font-weight: 620;
  color: var(--cu-ink);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.mmx-hw__menu-item-main small {
  font-size: 11px;
  color: var(--cu-ink-dim);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.mmx-hw__settings-pop {
  min-width: 340px;
  max-width: 400px;
  padding: 14px;
  gap: 10px;
  cursor: default;
}
.mmx-hw__icon-btn {
  all: unset;
  box-sizing: border-box;
  display: inline-grid;
  place-items: center;
  width: 32px;
  height: 32px;
  border-radius: 7px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--cu-ink-soft);
  cursor: pointer;
  transition: border-color 120ms ease, background 120ms ease, color 120ms ease;
}
.mmx-hw__icon-btn:hover {
  border-color: var(--cu-edge-strong);
  background: var(--cu-raised);
  color: var(--cu-ink);
}
.mmx-hw__icon-btn:focus-visible,
.mmx-hw__target-btn:focus-visible {
  outline: 2px solid var(--cu-accent);
  outline-offset: 1px;
}

/* Unified Sub-Toolbar (48px): Grouped Mode Tabs (left) + Output Header (right) */
.mmx-hw__subbar {
  display: grid;
  grid-template-columns: minmax(420px, 46%) minmax(0, 1fr);
  background: var(--cu-sunken);
  border-bottom: 1px solid var(--cu-edge);
  min-width: 0;
}
.mmx-hw__modes {
  display: flex;
  align-items: center;
  gap: 2px;
  padding: 0 14px;
  border-right: 1px solid var(--cu-edge);
  overflow-x: auto;
  scrollbar-width: none;
}
.mmx-hw__mode-divider {
  width: 1px;
  height: 20px;
  background: var(--cu-edge-strong);
  margin: 0 5px;
  flex-shrink: 0;
}
.mmx-hw__mode-tab {
  all: unset;
  box-sizing: border-box;
  position: relative;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  height: 34px;
  padding: 0 8px;
  border-radius: 7px;
  border: 1px solid transparent;
  font-size: 12px;
  font-weight: 650;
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
  padding: 0 22px;
  min-width: 0;
}
.mmx-hw__seg {
  display: inline-flex;
  align-items: center;
  padding: 3px;
  border-radius: 8px;
  background: var(--cu-ground);
  border: 1px solid var(--cu-edge);
  gap: 2px;
}
.mmx-hw__seg-btn {
  all: unset;
  box-sizing: border-box;
  display: inline-flex;
  align-items: center;
  height: 26px;
  padding: 0 10px;
  border-radius: 5px;
  font-size: 12px;
  font-weight: 600;
  color: var(--cu-ink-dim);
  cursor: pointer;
  transition: color 120ms ease, background 120ms ease;
}
.mmx-hw__seg-btn:hover { color: var(--cu-ink); }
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
  padding: 8px 20px;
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
  padding: 7px 11px;
  border-radius: 7px;
  background: color-mix(in srgb, var(--cu-warn) 12%, var(--cu-panel));
  border-left: 2px solid var(--cu-warn);
  color: var(--cu-warn);
  font-size: 12px;
  line-height: 1.4;
}

/* 2-pane Studio Workbench */
.mmx-hw__body {
  display: grid;
  grid-template-columns: minmax(420px, 46%) minmax(0, 1fr);
  min-height: 0;
  overflow: hidden;
  background: var(--cu-ground);
}
.mmx-hw__pane {
  display: flex;
  flex-direction: column;
  gap: 14px;
  padding: 20px 22px;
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

/* Shared controls (34px studio scale) */
.mmx-hw__sec-hdr {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 10px;
}
.mmx-hw__kicker {
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.085em;
  color: var(--cu-ink-dim);
}
.mmx-hw__heading {
  font-size: 16px;
  font-weight: 650;
  color: var(--cu-ink);
  letter-spacing: -0.01em;
  margin: 2px 0 0;
}
.mmx-hw__subcopy {
  font-size: 12px;
  color: var(--cu-ink-dim);
}
.mmx-hw__row {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.mmx-hw__btn {
  all: unset;
  box-sizing: border-box;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 7px;
  cursor: pointer;
  height: 34px;
  padding: 0 13px;
  border-radius: 7px;
  font-size: 12px;
  font-weight: 600;
  background: var(--cu-raised);
  border: 1px solid var(--cu-edge-strong);
  color: var(--cu-ink);
  white-space: nowrap;
  transition: border-color 120ms ease, background 120ms ease, color 120ms ease;
}
.mmx-hw__btn--sm {
  height: 30px;
  padding: 0 10px;
  font-size: 12px;
}
.mmx-hw__btn--lg {
  height: 36px;
  padding: 0 16px;
  font-size: 13px;
  font-weight: 650;
}
.mmx-hw__btn--ghost {
  background: transparent;
  border-color: transparent;
  color: var(--cu-ink-soft);
}
.mmx-hw__btn--ghost:hover:not(:disabled) {
  border-color: var(--cu-edge-strong);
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
  background: color-mix(in srgb, var(--cu-accent) 20%, var(--cu-panel));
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
  font-size: 13px;
  color: var(--cu-ink);
  background: var(--cu-panel);
  border: 1px solid var(--cu-edge-strong);
  border-radius: 7px;
  padding: 6px 10px;
}
.mmx-hw__select, .mmx-hw__input {
  height: 34px;
}
.mmx-hw__ta {
  width: 100%;
  resize: vertical;
  min-height: 92px;
  padding: 10px 12px;
  line-height: 1.5;
}
.mmx-hw__pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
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

/* Media section & unobstructed thumbnail card grid */
.mmx-hw__media-filters {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.mmx-hw__filter-btn {
  all: unset;
  box-sizing: border-box;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  height: 30px;
  padding: 0 10px;
  border-radius: 7px;
  border: 1px solid transparent;
  color: var(--cu-ink-soft);
  font-size: 12px;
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
  height: 156px;
  border-radius: 9px;
  border: 1px solid var(--cu-edge);
  background: var(--cu-panel);
  overflow: visible;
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
  top: 0;
  left: 0;
  right: 0;
  bottom: 46px;
  overflow: hidden;
  border-radius: 8px 8px 0 0;
  background: var(--cu-ground);
  display: block;
}
.mmx-hw__card-bg {
  position: absolute;
  inset: -12px;
  background-position: center;
  background-size: cover;
  filter: blur(12px) brightness(0.28);
  opacity: 0.65;
}
.mmx-hw__card-img {
  position: absolute;
  inset: 0;
  z-index: 1;
  width: 100%;
  height: 100%;
  object-fit: contain;
  cursor: pointer;
}
.mmx-hw__card-placeholder {
  position: absolute;
  inset: 0;
  z-index: 1;
  display: grid;
  place-items: center;
  font-size: 12px;
  color: var(--cu-ink-dim);
  text-align: center;
  padding: 8px;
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
.mmx-hw__card-meta {
  position: absolute;
  left: 9px;
  right: 7px;
  bottom: 6px;
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
}
.mmx-hw__card-meta-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 4px;
  min-width: 0;
}
.mmx-hw__card-tag {
  all: unset;
  font-size: 12px;
  font-weight: 680;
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
.mmx-hw__card-more {
  all: unset;
  box-sizing: border-box;
  display: inline-grid;
  place-items: center;
  width: 22px;
  height: 20px;
  border-radius: 4px;
  color: var(--cu-ink-dim);
  cursor: pointer;
  flex-shrink: 0;
}
.mmx-hw__card-more:hover {
  background: var(--cu-raised);
  color: var(--cu-ink);
}
.mmx-hw__card-sub {
  font-size: 11px;
  color: var(--cu-ink-dim);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.mmx-hw__card-menu {
  position: absolute;
  z-index: 50;
  right: 6px;
  bottom: 30px;
  min-width: 156px;
  padding: 5px;
  border-radius: 8px;
  border: 1px solid var(--cu-edge-strong);
  background: var(--cu-raised);
  box-shadow: 0 14px 36px color-mix(in srgb, var(--cu-ground) 86%, transparent);
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.mmx-hw__card-menu[hidden] { display: none; }
.mmx-hw__card-menu button {
  all: unset;
  box-sizing: border-box;
  display: flex;
  align-items: center;
  gap: 7px;
  padding: 6px 8px;
  border-radius: 5px;
  font-size: 12px;
  color: var(--cu-ink);
  cursor: pointer;
}
.mmx-hw__card-menu button:hover {
  background: color-mix(in srgb, var(--cu-accent) 18%, var(--cu-panel));
}
.mmx-hw__card-menu span {
  padding: 5px 8px;
  font-size: 11px;
  color: var(--cu-ink-dim);
}
.mmx-hw__add-card {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 6px;
  border-style: dashed;
  background: color-mix(in srgb, var(--cu-panel) 65%, transparent);
  color: var(--cu-ink-soft);
  cursor: pointer;
  text-align: center;
  padding: 10px;
}
.mmx-hw__add-card strong {
  font-size: 13px;
  color: var(--cu-ink);
}
.mmx-hw__add-card span {
  font-size: 11px;
  color: var(--cu-ink-dim);
}

/* Duration & Aspect Ratio row (36px uniform height) */
.mmx-hw__controls-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1.15fr);
  gap: 12px;
  align-items: end;
}
.mmx-hw__field {
  display: flex;
  flex-direction: column;
  gap: 6px;
  min-width: 0;
}
.mmx-hw__brief-field {
  flex: 1 1 auto;
  display: flex;
  flex-direction: column;
  gap: 6px;
  min-height: 108px;
}
.mmx-hw__brief-field .mmx-hw__ta {
  flex: 1 1 auto;
  min-height: 76px;
  resize: none;
}
.mmx-hw__brief-foot {
  display: flex;
  justify-content: flex-end;
  font-size: 11px;
  color: var(--cu-ink-dim);
}
.mmx-hw__field-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.mmx-hw__slider-box {
  display: flex;
  align-items: center;
  height: 36px;
  padding: 0 12px;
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
.mmx-hw__choice { position: relative; }
.mmx-hw__choice-btn {
  all: unset;
  box-sizing: border-box;
  display: flex;
  align-items: center;
  justify-content: space-between;
  width: 100%;
  height: 36px;
  padding: 0 12px;
  border-radius: 7px;
  border: 1px solid var(--cu-edge-strong);
  background: var(--cu-panel);
  color: var(--cu-ink);
  font-size: 13px;
  cursor: pointer;
}
.mmx-hw__choice-btn:hover { border-color: var(--cu-accent); }
.mmx-hw__choice-btn em {
  font-style: normal;
  color: var(--cu-ink-dim);
  font-size: 12px;
  margin-left: auto;
  margin-right: 8px;
}
.mmx-hw__popover {
  position: absolute;
  z-index: 45;
  top: calc(100% + 5px);
  right: 0;
  min-width: 240px;
  padding: 6px;
  border-radius: 9px;
  background: var(--cu-raised);
  border: 1px solid var(--cu-edge-strong);
  box-shadow: 0 16px 40px color-mix(in srgb, var(--cu-ground) 84%, transparent);
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.mmx-hw__popover[hidden] { display: none; }
.mmx-hw__popover-item {
  all: unset;
  box-sizing: border-box;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 7px 10px;
  border-radius: 6px;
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
  flex-shrink: 0;
}
.mmx-hw__model-row {
  all: unset;
  box-sizing: border-box;
  display: flex;
  align-items: center;
  gap: 11px;
  width: 100%;
  padding: 10px 12px;
  cursor: pointer;
  background: var(--cu-panel);
}
.mmx-hw__model-row:hover { background: var(--cu-raised); }
.mmx-hw__model-ico {
  display: inline-grid;
  place-items: center;
  width: 32px;
  height: 32px;
  border-radius: 7px;
  background: var(--cu-raised);
  border: 1px solid var(--cu-edge);
  color: var(--cu-ink-soft);
  flex-shrink: 0;
}
.mmx-hw__model-row-main {
  display: flex;
  flex-direction: column;
  flex: 1 1 auto;
  min-width: 0;
}
.mmx-hw__model-row-sub {
  font-size: 11px;
  color: var(--cu-ink-dim);
}
.mmx-hw__model-row-name {
  font-size: 13px;
  font-weight: 650;
  color: var(--cu-ink);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.mmx-hw__model-drawer {
  display: flex;
  flex-direction: column;
  gap: 9px;
  padding: 12px;
  border-top: 1px solid var(--cu-edge);
  background: var(--cu-sunken);
}
.mmx-hw__model-drawer[hidden] { display: none; }
.mmx-hw__keys-row {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.mmx-hw__key-chip {
  all: unset;
  box-sizing: border-box;
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 9px;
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
.mmx-hw__key-chip:hover { border-color: var(--cu-accent); }
.mmx-hw__gpu-box {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 9px 11px;
  border-radius: 7px;
  border: 1px solid var(--cu-edge);
  background: var(--cu-panel);
  font-size: 12px;
  color: var(--cu-ink-soft);
}
.mmx-hw__model-pick {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 6px 9px;
  border-radius: 6px;
  border: 1px solid var(--cu-edge);
  background: var(--cu-raised);
  cursor: pointer;
  font-size: 12px;
  color: var(--cu-ink);
}
.mmx-hw__model-pick:hover { border-color: var(--cu-accent); }

/* Right pane: Prompt Studio & Multi-Hue Single-Text-Node Highlighter */
.mmx-hw__chips-bar {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.mmx-hw__chip {
  all: unset;
  box-sizing: border-box;
  display: inline-flex;
  align-items: center;
  padding: 3px 9px;
  border-radius: 6px;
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
  min-height: 240px;
  border-radius: 10px;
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
  padding: 18px 20px 48px !important;
  border: 0 !important;
  outline: none !important;
  box-sizing: border-box !important;
  font-family: var(--cu-font-mono) !important;
  font-size: 13px !important;
  font-weight: 400 !important;
  font-style: normal !important;
  font-variant-ligatures: none !important;
  line-height: 1.68 !important;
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
/* Mirror paints visible text + multi-hue CSS.highlights; textarea stays interactive transparent caret layer */
.mmx-hw .mmx-hw__editor-mirror {
  z-index: 1;
  color: var(--cu-ink) !important;
  pointer-events: none;
  background: transparent !important;
}
.mmx-hw textarea.mmx-hw__editor-ta {
  z-index: 2;
  resize: none !important;
  background: transparent !important;
  color: transparent !important;
  -webkit-text-fill-color: transparent !important;
  caret-color: var(--cu-accent) !important;
}
.mmx-hw textarea.mmx-hw__editor-ta::placeholder {
  color: var(--cu-ink-dim) !important;
  -webkit-text-fill-color: var(--cu-ink-dim) !important;
}
.mmx-hw textarea.mmx-hw__editor-ta::selection {
  background: color-mix(in srgb, var(--cu-accent) 34%, transparent);
  color: transparent;
  -webkit-text-fill-color: transparent;
}

/* Multi-hue CSS Custom Highlight API tokens (high contrast on dark Obsidian Crimson ground, zero hex literals) */
::highlight(mmx-hw-hl-section)  { color: var(--cu-accent-hover); background-color: color-mix(in srgb, var(--cu-accent) 16%, transparent); }
::highlight(mmx-hw-hl-subject)  { color: hsl(24 94% 76%);        background-color: hsl(24 90% 58% / 0.16); }
::highlight(mmx-hw-hl-image)    { color: hsl(214 95% 78%);       background-color: hsl(214 90% 62% / 0.16); }
::highlight(mmx-hw-hl-video)    { color: hsl(276 92% 81%);       background-color: hsl(276 85% 66% / 0.17); }
::highlight(mmx-hw-hl-audio)    { color: var(--cu-ok);           background-color: color-mix(in srgb, var(--cu-ok) 16%, transparent); }
::highlight(mmx-hw-hl-shot)     { color: var(--cu-warn);         background-color: color-mix(in srgb, var(--cu-warn) 15%, transparent); }
::highlight(mmx-hw-hl-time)     { color: hsl(190 80% 74%);       background-color: hsl(190 75% 56% / 0.14); }
::highlight(mmx-hw-hl-dialogue) { color: hsl(330 85% 80%);       background-color: hsl(330 75% 64% / 0.15); }

/* Safe DOM fallback marks (matching exact foreground + background hues) */
.mmx-hw__editor-mirror mark { border-radius: 3px; }
.mmx-hw__editor-mirror mark.mmx-hw-hl--section  { color: var(--cu-accent-hover); background: color-mix(in srgb, var(--cu-accent) 16%, transparent); }
.mmx-hw__editor-mirror mark.mmx-hw-hl--subject  { color: hsl(24 94% 76%);        background: hsl(24 90% 58% / 0.16); }
.mmx-hw__editor-mirror mark.mmx-hw-hl--image    { color: hsl(214 95% 78%);       background: hsl(214 90% 62% / 0.16); }
.mmx-hw__editor-mirror mark.mmx-hw-hl--video    { color: hsl(276 92% 81%);       background: hsl(276 85% 66% / 0.17); }
.mmx-hw__editor-mirror mark.mmx-hw-hl--audio    { color: var(--cu-ok);           background: color-mix(in srgb, var(--cu-ok) 16%, transparent); }
.mmx-hw__editor-mirror mark.mmx-hw-hl--shot     { color: var(--cu-warn);         background: color-mix(in srgb, var(--cu-warn) 15%, transparent); }
.mmx-hw__editor-mirror mark.mmx-hw-hl--time     { color: hsl(190 80% 74%);       background: hsl(190 75% 56% / 0.14); }
.mmx-hw__editor-mirror mark.mmx-hw-hl--dialogue { color: hsl(330 85% 80%);       background: hsl(330 75% 64% / 0.15); }

/* Hover-peek reference thumbnail popover */
.mmx-hw__peek {
  position: absolute;
  z-index: 6;
  right: 16px;
  top: 14px;
  display: flex;
  align-items: center;
  gap: 10px;
  max-width: 250px;
  padding: 7px 9px;
  border-radius: 8px;
  background: var(--cu-raised);
  border: 1px solid var(--cu-accent);
  box-shadow: 0 12px 30px color-mix(in srgb, var(--cu-ground) 78%, transparent);
  pointer-events: none;
}
.mmx-hw__peek[hidden] { display: none; }
.mmx-hw__peek img {
  width: 58px;
  height: 44px;
  object-fit: contain;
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
  min-height: 240px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 14px;
  border-radius: 10px;
  border: 1px solid var(--cu-edge);
  background: var(--cu-panel);
}
.mmx-hw__sees-pane[hidden] { display: none; }
.mmx-hw__sees-pre {
  margin: 0;
  padding: 10px 12px;
  border-radius: 7px;
  background: var(--cu-sunken);
  border: 1px solid var(--cu-edge);
  font-family: var(--cu-font-mono);
  font-size: 12px;
  white-space: pre-wrap;
  word-break: break-word;
  color: var(--cu-ink-soft);
}
.mmx-hw__refine-bar {
  display: flex;
  align-items: center;
  gap: 8px;
}
.mmx-hw__refine-bar[hidden] { display: none; }

/* Footer (58px studio bar) */
.mmx-hw__ftr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 0 20px;
  background: var(--cu-panel);
  border-top: 1px solid var(--cu-edge);
}
.mmx-hw__ftr-left, .mmx-hw__ftr-right {
  display: flex;
  align-items: center;
  gap: 9px;
  min-width: 0;
}
.mmx-hw__spinner {
  display: inline-block;
  width: 13px;
  height: 13px;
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
  border-radius: 8px;
  border: 1px solid var(--cu-edge);
  background: var(--cu-panel);
  padding: 8px 12px;
  flex-shrink: 0;
}
.mmx-hw__details summary {
  cursor: pointer;
  font-size: 12px;
  font-weight: 600;
  color: var(--cu-ink-soft);
  user-select: none;
}
.mmx-hw__details[open] summary {
  margin-bottom: 9px;
  color: var(--cu-ink);
}

/* Floating draggable edge-snapping canvas launcher button (default mid-right edge) */
.mmx-hw-fab {
  position: fixed;
  z-index: 9990;
  box-sizing: border-box;
  display: inline-flex;
  align-items: center;
  gap: 7px;
  height: 38px;
  padding: 0 12px 0 7px;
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

/* Phase 2-4 & Music 3 — Diagnostic Underlines, Checks, Versions/Diff, Presets, Variants, Judge, Media, Sequence, Music */
::highlight(mmx-hw-hl-diag-error) {
  text-decoration: underline wavy var(--cu-danger);
  background-color: color-mix(in srgb, var(--cu-danger) 14%, transparent);
}
::highlight(mmx-hw-hl-diag-warning) {
  text-decoration: underline wavy var(--cu-warn);
  background-color: color-mix(in srgb, var(--cu-warn) 12%, transparent);
}
::highlight(mmx-hw-hl-diag-hint) {
  text-decoration: underline dotted var(--cu-ink-dim);
}

.mmx-hw__ws-tabs {
  display: inline-flex;
  align-items: center;
  flex-shrink: 0;
  gap: 3px;
  padding: 2px;
  border-radius: 8px;
  background: var(--cu-sunken);
  border: 1px solid var(--cu-edge);
}
.mmx-hw__ws-tab {
  display: inline-flex;
  align-items: center;
  flex-shrink: 0;
  gap: 5px;
  height: 26px;
  padding: 0 10px;
  border: 0;
  border-radius: 6px;
  background: transparent;
  color: var(--cu-ink-soft);
  font-family: var(--cu-font-ui);
  font-size: 12px;
  font-weight: 600;
  white-space: nowrap;
  cursor: pointer;
}
.mmx-hw__ws-tab:hover { color: var(--cu-ink); }
.mmx-hw__ws-tab[aria-selected="true"] {
  background: color-mix(in srgb, var(--cu-accent) 22%, var(--cu-raised));
  color: var(--cu-ink);
}

.mmx-hw__checks-bar {
  display: flex;
  flex-direction: column;
  gap: 6px;
  border-radius: 8px;
  border: 1px solid var(--cu-edge);
  background: var(--cu-panel);
  padding: 7px 10px;
  flex-shrink: 0;
}
.mmx-hw__checks-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}
.mmx-hw__checks-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
  max-height: 180px;
  overflow-y: auto;
  padding-top: 4px;
  border-top: 1px solid var(--cu-edge);
}
.mmx-hw__checks-list[hidden] { display: none; }
.mmx-hw__finding {
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding: 7px 9px;
  border-radius: 6px;
  background: var(--cu-sunken);
  border: 1px solid var(--cu-edge);
  border-left-width: 3px;
}
.mmx-hw__finding[data-sev="error"] { border-left-color: var(--cu-danger); }
.mmx-hw__finding[data-sev="warning"] { border-left-color: var(--cu-warn); }
.mmx-hw__finding[data-sev="hint"] { border-left-color: var(--cu-ink-dim); }
.mmx-hw__finding-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  flex-wrap: wrap;
}
.mmx-hw__finding-msg {
  font-size: 12px;
  line-height: 1.4;
  color: var(--cu-ink);
}
.mmx-hw__finding-quote {
  display: inline-block;
  max-width: 100%;
  padding: 1px 6px;
  border-radius: 4px;
  border: 1px solid var(--cu-edge);
  background: var(--cu-raised);
  color: var(--cu-ink-soft);
  font-family: var(--cu-font-mono);
  font-size: 11px;
  cursor: pointer;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.mmx-hw__finding-quote:hover { border-color: var(--cu-accent); color: var(--cu-ink); }

.mmx-hw__subpane {
  flex: 1 1 auto;
  min-height: 240px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 10px;
  padding: 12px 14px;
  border-radius: 10px;
  border: 1px solid var(--cu-edge);
  background: var(--cu-panel);
}
.mmx-hw__subpane[hidden] { display: none; }

.mmx-hw__ver-list, .mmx-hw__var-grid, .mmx-hw__clause-list, .mmx-hw__seq-clips {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.mmx-hw__ver-card, .mmx-hw__var-card, .mmx-hw__clause-row, .mmx-hw__seq-clip {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 9px 11px;
  border-radius: 8px;
  background: var(--cu-sunken);
  border: 1px solid var(--cu-edge);
}
.mmx-hw__ver-card:hover, .mmx-hw__var-card:hover {
  border-color: var(--cu-edge-strong);
}
.mmx-hw__ver-preview {
  font-family: var(--cu-font-mono);
  font-size: 11px;
  line-height: 1.4;
  color: var(--cu-ink-soft);
  white-space: pre-wrap;
  word-break: break-word;
  max-height: 54px;
  overflow: hidden;
}

.mmx-hw__diff-box {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 10px;
  border-radius: 8px;
  border: 1px solid var(--cu-edge-strong);
  background: var(--cu-ground);
}
.mmx-hw__diff-sec {
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding: 7px 9px;
  border-radius: 6px;
  border: 1px solid var(--cu-edge);
  background: var(--cu-sunken);
}
.mmx-hw__diff-words {
  font-family: var(--cu-font-mono);
  font-size: 12px;
  line-height: 1.5;
  white-space: pre-wrap;
  word-break: break-word;
  color: var(--cu-ink);
}
.mmx-hw__diff-del {
  background: color-mix(in srgb, var(--cu-danger) 24%, transparent);
  color: var(--cu-danger);
  text-decoration: line-through;
  border-radius: 3px;
  padding: 0 2px;
}
.mmx-hw__diff-add {
  background: color-mix(in srgb, var(--cu-ok) 22%, transparent);
  color: var(--cu-ok);
  border-radius: 3px;
  padding: 0 2px;
}

.mmx-hw__preset-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}
.mmx-hw__preset-pop {
  min-width: 310px;
  max-width: 400px;
  padding: 10px;
  gap: 8px;
}
.mmx-hw__preset-item {
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding: 7px 9px;
  border-radius: 7px;
  border: 1px solid var(--cu-edge);
  background: var(--cu-sunken);
}
.mmx-hw__preset-item:hover { border-color: var(--cu-edge-strong); }

.mmx-hw__modal-backdrop {
  position: absolute;
  inset: 0;
  z-index: 40;
  background: color-mix(in srgb, var(--cu-ground) 76%, transparent);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 18px;
}
.mmx-hw__modal-backdrop[hidden] { display: none; }
.mmx-hw__modal {
  width: min(860px, 100%);
  max-height: 100%;
  display: flex;
  flex-direction: column;
  gap: 10px;
  padding: 14px 16px;
  border-radius: 12px;
  border: 1px solid var(--cu-edge-strong);
  background: var(--cu-panel);
  overflow: auto;
}
.mmx-hw__media-stage {
  position: relative;
  width: 100%;
  min-height: 240px;
  max-height: 400px;
  display: flex;
  align-items: center;
  justify-content: center;
  border-radius: 8px;
  border: 1px solid var(--cu-edge);
  background: var(--cu-ground);
  overflow: hidden;
}
.mmx-hw__media-stage img {
  max-width: 100%;
  max-height: 396px;
  object-fit: contain;
  display: block;
}
.mmx-hw__sees-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
  gap: 8px;
}
.mmx-hw__sees-cell {
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding: 5px;
  border-radius: 7px;
  border: 1px solid var(--cu-edge);
  background: var(--cu-sunken);
}
.mmx-hw__sees-cell img {
  width: 100%;
  height: 92px;
  object-fit: contain;
  background: var(--cu-ground);
  border-radius: 4px;
}

.mmx-hw__ws-pane {
  flex: 1 1 auto;
  min-height: 0;
  display: grid;
  grid-template-columns: minmax(300px, 42%) minmax(0, 1fr);
  overflow: hidden;
}
.mmx-hw__ws-pane[hidden] { display: none; }
`;
