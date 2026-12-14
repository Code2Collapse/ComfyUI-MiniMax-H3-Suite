/**
 * Saved-workflow migration for merged-away MiniMax node ids (owner D0.14 / D0.48) - the pure part, tested under Node.
 * The table is web/mmx_legacy_ids.json, shared with mmx_utils/legacy_ids.py (API prompts). Applied to the saved JSON
 * BEFORE the graph is configured, so the old type is never "missing". A node whose saved layout does not match the
 * table is left alone and reported, never guessed at.
 */

const linkArr = (l) => Array.isArray(l);
const target = (l) => (linkArr(l) ? l[3] : l?.target_id);
const tslot = (l) => (linkArr(l) ? l[4] : l?.target_slot);
const setTslot = (l, v) => { if (linkArr(l)) l[4] = v; else l.target_slot = v; };

/** @returns {"migrated"|"problem"} */
export function migrateNode(node, row, links) {
  const vals = Array.isArray(node.widgets_values) ? node.widgets_values : null;
  const by = row.old_widget_ids_by;
  let names = null;
  if (vals && by) {
    const wi = 0; // the case widget is the first saved value (mode) in every row so far
    names = by.cases?.[String(vals[wi])] ?? null;
    if (!names || vals.length < names.length) return "problem";
  } else if (vals && Array.isArray(row.old_widget_ids)) {
    // A fixed old layout (no case widget). Re-ordered into new_widget_order; missing values come from set_inputs,
    // then defaults. Inputs are re-ordered by name to the same order and links follow (slice 11).
    names = row.old_widget_ids;
    if (vals.length < names.length) return "problem";
  }
  const move = row.move_last || [];
  if (names) {
    const saved = new Map(names.map((n, i) => [n, vals[i]]));
    for (const [w, table] of Object.entries(row.values || {})) {
      if (saved.has(w) && Object.prototype.hasOwnProperty.call(table, String(saved.get(w)))) {
        saved.set(w, table[String(saved.get(w))]);
      }
    }
    for (const [w, v] of Object.entries(row.set_inputs || {})) saved.set(w, v);
    const order = Array.isArray(row.new_widget_order)
      ? row.new_widget_order
      : names.filter((n) => !move.includes(n)).concat(move);
    node.widgets_values = order.map((n) => (saved.has(n) ? saved.get(n) : (row.defaults || {})[n]));
  }
  if (Array.isArray(node.inputs) && Array.isArray(row.new_widget_order)) {
    const rank = (inp) => {
      const i = row.new_widget_order.indexOf(inp?.name);
      return i < 0 ? -1 : i;
    };
    const next = node.inputs.map((inp, i) => [inp, i])
      .sort((a, b) => rank(a[0]) - rank(b[0]) || a[1] - b[1]).map((p) => p[0]);
    const remap = new Map(node.inputs.map((inp, i) => [i, next.indexOf(inp)]));
    for (const l of Array.isArray(links) ? links : []) {
      if (l && target(l) === node.id && remap.has(tslot(l))) setTslot(l, remap.get(tslot(l)));
    }
    node.inputs = next;
  }
  if (Array.isArray(node.inputs) && move.length) {
    const keep = node.inputs.filter((i) => !move.includes(i?.name));
    const last = move.map((m) => node.inputs.find((i) => i?.name === m)).filter(Boolean);
    const next = keep.concat(last);
    const remap = new Map(node.inputs.map((inp, i) => [i, next.indexOf(inp)]));
    for (const l of Array.isArray(links) ? links : []) {
      if (l && target(l) === node.id && remap.has(tslot(l))) setTslot(l, remap.get(tslot(l)));
    }
    node.inputs = next;
  }
  node.type = row.new_node_id;
  if (node.properties && node.properties["Node name for S&R"] === row.old_node_id) {
    node.properties["Node name for S&R"] = row.new_node_id;
  }
  return "migrated";
}

/** Migrates the root graph and every subgraph definition in place. */
export function migrateWorkflow(data, rows, isRegistered = () => false) {
  const out = { migrated: [], problems: [], notes: new Set() };
  if (!data || !Array.isArray(rows)) return out;
  const byOld = new Map(rows.map((r) => [r.old_node_id, r]));
  const graphs = [data, ...((data.definitions?.subgraphs) || [])];
  for (const g of graphs) {
    for (const node of Array.isArray(g?.nodes) ? g.nodes : []) {
      const row = byOld.get(node?.type);
      if (!row || isRegistered(node.type)) continue;
      const label = `#${node.id} ${node.type}`;
      if (migrateNode(node, row, g.links) === "migrated") {
        out.migrated.push(label);
        if (row.note) out.notes.add(row.note);
      } else {
        out.problems.push(label);
      }
    }
  }
  return out;
}
