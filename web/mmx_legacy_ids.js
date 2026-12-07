/**
 * Merged-away MiniMax nodes migrate on load (owner D0.14 / D0.48). Table: mmx_legacy_ids.json (shared with the
 * server's API-prompt migration, mmx_utils/legacy_ids.py); logic: mmx_legacy_ids_core.js.
 */
import { app } from "../../scripts/app.js";
import { migrateWorkflow } from "./mmx_legacy_ids_core.js";

let _rows = null;
async function rows() {
  if (_rows) return _rows;
  try {
    const r = await fetch(new URL("./mmx_legacy_ids.json", import.meta.url));
    _rows = r.ok ? await r.json() : [];
  } catch (_e) {
    _rows = [];
  }
  return _rows;
}

app.registerExtension({
  name: "MiniMaxH3.LegacyIds",
  async beforeConfigureGraph(graphData) {
    try {
      const table = await rows();
      const registered = (t) => !!globalThis.LiteGraph?.registered_node_types?.[t];
      const r = migrateWorkflow(graphData, table, registered);
      if (r.migrated.length || r.problems.length) {
        const lines = [...r.notes];
        if (r.problems.length) lines.push(`Not migrated (unexpected saved layout): ${r.problems.join(", ")}`);
        console.info("[MiniMax] migrated old nodes:", r.migrated, r.problems);
        app.extensionManager?.toast?.add?.({
          severity: r.problems.length ? "warn" : "info",
          summary: `MiniMax: ${r.migrated.length} old node(s) updated`,
          detail: lines.join("\n"),
          life: 8000,
        });
      }
    } catch (e) {
      console.warn("[MiniMax] legacy id migration skipped", e);
    }
  },
});
