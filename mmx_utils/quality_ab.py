"""A/B Quality Metric Lab (L9.422): compare two H3 Color QC metrics_json blobs.

Pure Python (no torch): used by the MiniMaxH3_QualityAB node and by tools/quality_ab.py.
delta = B - A; % change = delta / |A|. Every metric has a direction it is 'better' in; a change inside the neutral band
(max(abs_eps, neutral_pct % of |A|)) is 'neutral'. Guard metrics (clipping, banding, flicker, drift) have a maximum
allowed worsening; exceeding one fails the A/B. B is only called 'richer' when colourfulness or Oklab chroma p95 went
up AND no guard metric failed.
"""

from __future__ import annotations

import json
import math
from typing import Any

try:  # L9.525 Stop button inside ComfyUI; stand-alone CLI / CI (no mmx_utils on the path, no comfy) = no-op
    from mmx_utils.interrupt_check import check as _c2c_check_interrupt
except ImportError:
    def _c2c_check_interrupt() -> None:
        return None

# metric -> (direction, abs_eps, label). direction: "higher" | "lower".
METRICS: dict[str, tuple[str, float, str]] = {
    "colourfulness": ("higher", 0.05, "Hasler-Susstrunk colourfulness"),
    "oklab_chroma_p50": ("higher", 1e-4, "Oklab chroma p50"),
    "oklab_chroma_p95": ("higher", 1e-4, "Oklab chroma p95"),
    "oklab_chroma_p99": ("higher", 1e-4, "Oklab chroma p99"),
    "rms_contrast": ("higher", 1e-4, "RMS contrast (display luma std)"),
    "luma_entropy_bits": ("higher", 1e-3, "luma histogram entropy (bits)"),
    "dynamic_range_stops": ("higher", 0.01, "linear luma DR (stops p1..p99)"),
    "headroom": ("higher", 1e-4, "highlight headroom (1 - p99)"),
    "texture_energy": ("higher", 1e-6, "texture energy (Laplacian var / mean)"),
    "clipped_fraction": ("lower", 1e-4, "clipped highlights (max RGB >= 0.995)"),
    "shadow_clipped_fraction": ("lower", 1e-4, "crushed shadows (luma < 0.01)"),
    "banding_edges_per_10k_px": ("lower", 0.01, "banding contour edges / 10k px"),
    "banding_flatness_ratio": ("lower", 1e-3, "banding flatness ratio"),
    "temporal_flicker": ("lower", 1e-5, "temporal flicker (low-pass luma)"),
    "temporal_flicker_dL_mean": ("lower", 1e-5, "flicker dL (mean Oklab L)"),
    "temporal_flicker_dC_mean": ("lower", 1e-5, "flicker dC (mean Oklab chroma)"),
    "oklab_drift_mean": ("lower", 1e-5, "frame-to-frame Oklab drift"),
    "oklab_mean_dist": ("lower", 1e-4, "Oklab distance to reference"),
    "delta_e_ok_mean": ("lower", 0.01, "deltaE_OK to reference (mean)"),
}

# Guard metrics: maximum allowed worsening (absolute, in the metric's own unit). Owner-overridable via thresholds.
DEFAULT_MAX_WORSE: dict[str, float] = {
    "clipped_fraction": 0.002,
    "shadow_clipped_fraction": 0.002,
    "banding_edges_per_10k_px": 0.5,
    "banding_flatness_ratio": 0.02,
    "temporal_flicker": 0.002,
    "temporal_flicker_dL_mean": 0.002,
    "temporal_flicker_dC_mean": 0.002,
    "oklab_drift_mean": 0.002,
}
DEFAULT_NEUTRAL_PCT = 1.0
RICHNESS = ("colourfulness", "oklab_chroma_p95")


def flatten_metrics(metrics: dict | str) -> dict[str, float]:
    """Numeric scalars of a ColorQC metrics_json (top level + 'extra'); lists / strings / None are dropped."""
    if isinstance(metrics, str):
        metrics = json.loads(metrics) if metrics.strip() else {}
    if not isinstance(metrics, dict):
        raise ValueError("metrics_json must be a JSON object (a MiniMaxH3_ColorQC metrics_json output)")
    out: dict[str, float] = {}
    for src in (metrics, metrics.get("extra") or {}):
        for k, v in src.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            if math.isfinite(float(v)):
                out[k] = float(v)
    return out


def parse_thresholds(thresholds: dict | str | None) -> tuple[float, dict[str, float]]:
    """thresholds JSON: {"neutral_pct": 1.0, "max_worse": {"clipped_fraction": 0.002, ...}}. max_worse entries merge
    over the defaults; any metric in METRICS (or declared under "metrics", see parse_thresholds_ex) may be gated."""
    cfg = parse_thresholds_ex(thresholds)
    return cfg["neutral_pct"], cfg["max_worse"]


def parse_thresholds_ex(thresholds: dict | str | None) -> dict[str, Any]:
    """Full thresholds config (L9.422 W1.1). Every key is optional; absent keys = the defaults above, so the result of
    compare() is byte-identical to the plain form.

        {"neutral_pct": 1.0,
         "max_worse": {"clipped_fraction": 0.002},          # absolute worsening limit, metric units
         "max_worse_pct": {"colourfulness": 10},            # relative worsening limit, % of |A|
         "direction": {"texture_energy": "lower"},           # override which way is better
         "metrics": {"psnr_mean": {"direction": "higher", "eps": 0.01, "label": "PSNR (dB)"}}}  # extra metrics

    "metrics" declares numeric keys that are not ColorQC metrics (e.g. PSNR / SSIM / deltaE from any other tool that
    writes a flat JSON object), so the same A/B gate works for them. A gate on a metric that is in A but missing or
    not finite in B fails (as for the built-in guards).
    """
    if isinstance(thresholds, str):
        thresholds = json.loads(thresholds) if thresholds.strip() else {}
    thresholds = thresholds or {}
    if not isinstance(thresholds, dict):
        raise ValueError("thresholds must be a JSON object like {\"neutral_pct\": 1, \"max_worse\": {...}}")
    for key in ("metrics", "direction", "max_worse_pct"):
        if not isinstance(thresholds.get(key) or {}, dict):
            raise ValueError(f"thresholds.{key} must be a JSON object {{metric: ...}}")
    custom: dict[str, tuple[str, float, str]] = {}
    for k, spec in (thresholds.get("metrics") or {}).items():
        if not isinstance(spec, dict):
            raise ValueError(f"thresholds.metrics.{k}: must be an object like "
                             '{"direction": "higher", "eps": 0.01, "label": "..."}')
        d = spec.get("direction", "higher")
        if d not in ("higher", "lower"):
            raise ValueError(f"thresholds.metrics.{k}.direction must be 'higher' or 'lower', got {d!r}")
        custom[str(k)] = (d, float(spec.get("eps", 1e-6)), str(spec.get("label", k)))
    table = dict(METRICS)
    for k, v in custom.items():
        if k in METRICS:
            raise ValueError(f"thresholds.metrics.{k}: {k!r} is a built-in metric; use thresholds.direction to "
                             "change its direction")
        table[k] = v
    known = ", ".join(table)
    directions: dict[str, str] = {}
    for k, d in (thresholds.get("direction") or {}).items():
        if k not in table:
            raise ValueError(f"thresholds.direction: unknown metric {k!r}; known: {known}")
        if d not in ("higher", "lower"):
            raise ValueError(f"thresholds.direction.{k} must be 'higher' or 'lower', got {d!r}")
        directions[k] = d
        table[k] = (d, table[k][1], table[k][2])
    neutral = float(thresholds.get("neutral_pct", DEFAULT_NEUTRAL_PCT))
    max_worse = dict(DEFAULT_MAX_WORSE)
    for k, v in (thresholds.get("max_worse") or {}).items():
        if k not in table:
            raise ValueError(f"thresholds.max_worse: unknown metric {k!r}; known: {known}")
        max_worse[k] = float(v)
    max_worse_pct: dict[str, float] = {}
    for k, v in (thresholds.get("max_worse_pct") or {}).items():
        if k not in table:
            raise ValueError(f"thresholds.max_worse_pct: unknown metric {k!r}; known: {known}")
        if float(v) < 0:
            raise ValueError(f"thresholds.max_worse_pct.{k} must be >= 0, got {v!r}")
        max_worse_pct[k] = float(v)
    return {"neutral_pct": neutral, "max_worse": max_worse, "max_worse_pct": max_worse_pct,
            "direction": directions, "custom": custom, "table": table}


def _non_finite(metrics: dict | str) -> set[str]:
    """Keys whose value is a number that is NaN / inf (flatten_metrics drops them silently)."""
    if isinstance(metrics, str):
        metrics = json.loads(metrics) if metrics.strip() else {}
    out = set()
    if isinstance(metrics, dict):
        for src in (metrics, metrics.get("extra") or {}):
            for k, v in src.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isfinite(float(v)):
                    out.add(k)
    return out


def compare(metrics_a: dict | str, metrics_b: dict | str, thresholds: dict | str | None = None) -> dict[str, Any]:
    a, b = flatten_metrics(metrics_a), flatten_metrics(metrics_b)
    cfg = parse_thresholds_ex(thresholds)
    neutral_pct, max_worse, max_worse_pct = cfg["neutral_pct"], cfg["max_worse"], cfg["max_worse_pct"]
    table = cfg["table"]
    rows, failures = [], []
    # C2C 2026-12-04 (RE bug #6): a guard metric that B cannot vouch for (NaN / inf, or measured in A but missing in
    # B) fails the gate instead of being skipped; no comparable metric at all is not a pass either.
    bad_b = _non_finite(metrics_b)
    gated = set(max_worse) | set(max_worse_pct)
    unverified = sorted(k for k in gated if k in bad_b or (k in a and k not in b))
    for key, (direction, eps, label) in table.items():
        if key not in a or key not in b:
            continue
        va, vb = a[key], b[key]
        delta = vb - va
        pct = (delta / abs(va) * 100.0) if abs(va) > 1e-12 else None
        band = max(eps, abs(va) * neutral_pct / 100.0)
        improved = delta > 0 if direction == "higher" else delta < 0
        call = "neutral" if abs(delta) <= band else ("better" if improved else "worse")
        worsening = (-delta if direction == "higher" else delta)
        gate = max_worse.get(key)
        failed = gate is not None and worsening > gate + 1e-12
        gate_pct = max_worse_pct.get(key)
        if gate_pct is not None and worsening > max(eps, abs(va) * gate_pct / 100.0) + 1e-12:
            failed = True
        if failed:
            failures.append(key)
        row = {"metric": key, "label": label, "better_when": direction, "a": va, "b": vb, "delta": delta,
               "pct_change": pct, "call": call, "max_worse": gate, "gate_failed": failed}
        if max_worse_pct:  # L9.422 W1.1: key only present when relative gates are configured (default unchanged)
            row["max_worse_pct"] = gate_pct
        rows.append(row)
    failures += [k for k in unverified if k not in failures]
    calls = {r["metric"]: r["call"] for r in rows}
    richer_up = [k for k in RICHNESS if calls.get(k) == "better"]
    richer = bool(richer_up) and not failures
    out = {
        "rows": rows,
        "pass": bool(rows) and not failures,
        "unverified_guards": unverified,
        "gate_failures": failures,
        "richer": richer,
        "better": [r["metric"] for r in rows if r["call"] == "better"],
        "worse": [r["metric"] for r in rows if r["call"] == "worse"],
        "neutral_pct": neutral_pct,
        "max_worse": max_worse,
        "summary": _summary(rows, failures, richer_up, richer, table),
    }
    # L9.422 W1.1: the extended config is echoed only when used, so a default verdict_json stays byte-identical
    if max_worse_pct:
        out["max_worse_pct"] = max_worse_pct
    if cfg["direction"]:
        out["direction"] = cfg["direction"]
    if cfg["custom"]:
        out["custom_metrics"] = {m: {"direction": d, "eps": e, "label": lb} for m, (d, e, lb) in cfg["custom"].items()}
    return out


def _summary(rows: list[dict], failures: list[str], richer_up: list[str], richer: bool,
             table: dict[str, tuple[str, float, str]] | None = None) -> str:
    table = table or METRICS
    if not rows:
        return "No comparable metrics: both inputs must be MiniMaxH3_ColorQC metrics_json outputs."
    by = {r["metric"]: r for r in rows}
    parts = []
    if richer:
        parts.append("B is richer in colour than A (" + ", ".join(by[k]["label"] for k in richer_up)
                     + " up) without clipping, banding or flicker getting worse beyond the thresholds.")
    elif richer_up:
        parts.append("B has more colour (" + ", ".join(by[k]["label"] for k in richer_up)
                     + ") but is NOT called richer: " + ", ".join(
                         table[k][2] + (" got worse beyond the threshold" if k in by
                                          else " is not measurable in B (NaN / inf or missing)") for k in failures)
                     + ".")
    else:
        parts.append("B is not more colourful than A.")
    if failures and not richer_up:
        parts.append("Failed guards: " + ", ".join(
            f"{by[k]['label']} (+{_fmt(abs(by[k]['delta']))}, limit {_limit(by[k])})" if k in by
            else f"{table[k][2]} (not measurable in B: NaN / inf or missing)" for k in failures) + ".")
    better = [r["label"] for r in rows if r["call"] == "better" and r["metric"] not in richer_up]
    worse = [r["label"] for r in rows if r["call"] == "worse" and r["metric"] not in failures]
    if better:
        parts.append("Also better: " + ", ".join(better) + ".")
    if worse:
        parts.append("Worse (within limits or ungated): " + ", ".join(worse) + ".")
    parts.append("PASS" if not failures else "FAIL")
    return " ".join(parts)


def _limit(row: dict) -> str:
    """Gate limit text; a relative-only gate (max_worse_pct, L9.422 W1.1) reads '<pct>% of A'."""
    if row.get("max_worse") is None and row.get("max_worse_pct") is not None:
        return f"{row['max_worse_pct']:g}% of A"
    return _fmt(row.get("max_worse"))


def _fmt(v: float | None) -> str:
    if v is None:
        return "n/a"
    if v == 0:
        return "0"
    return f"{v:.4g}"


def to_markdown(result: dict[str, Any], name_a: str = "A", name_b: str = "B") -> str:
    lines = [f"| metric | better when | {name_a} | {name_b} | delta | % change | call |",
             "|---|---|---:|---:|---:|---:|---|"]
    for r in result["rows"]:
        pct = "n/a" if r["pct_change"] is None else f"{r['pct_change']:+.2f}%"
        call = r["call"] + (" (GATE FAIL)" if r["gate_failed"] else "")
        lines.append(f"| {r['label']} (`{r['metric']}`) | {r['better_when']} | {_fmt(r['a'])} | {_fmt(r['b'])} | "
                     f"{'+' if r['delta'] > 0 else ''}{_fmt(r['delta'])} | {pct} | {call} |")
    lines += ["", f"**Verdict: {'PASS' if result['pass'] else 'FAIL'}** - {result['summary']}"]
    return "\n".join(lines)


def verdict_json(result: dict[str, Any]) -> str:
    return json.dumps(result, sort_keys=True, indent=1)


# ── golden-frame regression mode (L9.450 idea #17) ────────────────────────────────────────────────────────────────
# A stored golden metrics JSON is the baseline; the candidate (B) fails when a guard metric breaks its max_worse gate
# (as in compare), when any known metric got worse than tolerance_pct of the golden value, or when a metric the golden
# measured is missing / NaN in B. The golden file is either a raw ColorQC metrics_json or the record wrapper
# {"c2c_golden": 1, "metrics": {...}, "created_utc": ...}.

GOLDEN_MODES = ("off", "compare to golden", "record golden")


def _json_path(path: str) -> str:
    import os

    p = str(path or "").strip()
    if not p:
        raise ValueError("golden_path is empty")
    if os.path.splitext(p)[1].lower() != ".json":
        raise ValueError(f"golden_path must be a .json file, got {p!r}")
    return p


def load_golden(path: str) -> dict:
    import os

    p = _json_path(path)
    if not os.path.isfile(p):
        raise ValueError(f"golden file {p!r} does not exist; record one first with golden_mode 'record golden'")
    with open(p, encoding="utf-8") as fh:
        try:
            data = json.load(fh)
        except ValueError as exc:
            raise ValueError(f"golden file {p!r} is not valid JSON ({exc})") from None
    if isinstance(data, dict) and data.get("c2c_golden") is not None:
        data = data.get("metrics")
    if not isinstance(data, dict):
        raise ValueError(f"golden file {p!r} holds no metrics object (a ColorQC metrics_json or a recorded golden)")
    return data


def golden_record(metrics_b: dict | str, path: str, allowed_root: str) -> str:
    """Write B as the golden. Only inside allowed_root (ComfyUI's output directory); never overwrites."""
    import datetime
    import os

    p = os.path.realpath(_json_path(path))
    root = os.path.realpath(allowed_root)
    if os.path.commonpath([p, root]) != root:
        raise ValueError(f"record golden writes only inside the output directory {root!r}; {p!r} is outside it")
    if os.path.exists(p):
        raise ValueError(f"golden file {p!r} already exists; record golden never overwrites - pick a new name or "
                         "use 'compare to golden'")
    metrics = json.loads(metrics_b) if isinstance(metrics_b, str) else metrics_b
    if not isinstance(metrics, dict) or not flatten_metrics(metrics):
        raise ValueError("metrics_json_b has no numeric metrics to record (a MiniMaxH3_ColorQC metrics_json output)")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    blob = {"c2c_golden": 1, "metrics": metrics,
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    with open(p, "x", encoding="utf-8") as fh:
        json.dump(blob, fh, sort_keys=True, indent=1)
    return f"Recorded golden {p} ({len(flatten_metrics(metrics))} numeric metrics)."


def golden_compare(golden: dict | str, metrics_b: dict | str, thresholds: dict | str | None = None,
                   tolerance_pct: float = 5.0) -> dict[str, Any]:
    res = compare(golden, metrics_b, thresholds)
    g, b = flatten_metrics(golden), flatten_metrics(metrics_b)
    tol = max(0.0, float(tolerance_pct))
    regressions: list[dict[str, Any]] = []
    rows = {r["metric"]: r for r in res["rows"]}
    for key in res["gate_failures"]:
        r = rows.get(key)
        regressions.append({"metric": key, "golden": g.get(key), "b": b.get(key),
                            "worsening": None if r is None else (-r["delta"] if r["better_when"] == "higher"
                                                                 else r["delta"]),
                            "limit": res["max_worse"].get(key),
                            "reason": "guard gate" if r is not None else "missing or not finite in B"})
    seen = {x["metric"] for x in regressions}
    for key, (direction, eps, _label) in parse_thresholds_ex(thresholds)["table"].items():
        if key not in g or key in seen:
            continue
        if key not in b:
            regressions.append({"metric": key, "golden": g[key], "b": None, "worsening": None, "limit": None,
                                "reason": "missing or not finite in B"})
            continue
        delta = b[key] - g[key]
        worsening = -delta if direction == "higher" else delta
        limit = max(eps, abs(g[key]) * tol / 100.0)
        if worsening > limit + 1e-12:
            regressions.append({"metric": key, "golden": g[key], "b": b[key], "worsening": worsening, "limit": limit,
                                "reason": f"worse than {tol:g}% of golden"})
    ok = bool(res["rows"]) and not regressions
    if not res["rows"]:
        summary = "GOLDEN FAIL: no comparable metrics between the golden file and B."
    elif ok:
        summary = f"GOLDEN PASS: {len(res['rows'])} metric(s) within {tol:g}% of the golden and inside the guards."
    else:
        summary = "GOLDEN FAIL: " + ", ".join(f"{x['metric']} ({x['reason']})" for x in regressions) + "."
    return {"golden_pass": ok, "regressions": regressions, "tolerance_pct": tol, "ab": res, "summary": summary}


# ── metrics-file A/B + suites + CLI (L9.422 W1.1) ─────────────────────────────────────────────────────────────────
# Two metrics files in, one deterministic pass / fail table out, exit code for CI:
#
#     python mmx_utils/quality_ab.py A.json B.json --out ab            # or: python -m mmx_utils.quality_ab ...
#     python mmx_utils/quality_ab.py A.json B.json --thresholds '{"max_worse_pct": {"colourfulness": 5}}'
#
# A file is one of: a raw MiniMaxH3_ColorQC metrics_json object (or any flat JSON object of numbers, with
# thresholds.metrics declaring the extra keys); a recorded golden ({"c2c_golden": 1, "metrics": {...}}); or a suite
# ({"c2c_metrics_suite": 1, "items": {"<name>": <metrics>, ...}}) - many clips A/B in one table, matched by name.
# Exit code: 0 = PASS, 1 = FAIL (a gate broke, an item is missing in B, or nothing was comparable), 2 = bad input.
# Pure Python, no torch: any CI (including another repo's, as a separate process) can call it on JSON files alone.

SUITE_KEY = "c2c_metrics_suite"
SUITE_VERSION = 1


def make_suite(items: dict[str, dict | str]) -> dict[str, Any]:
    """Wrap {name: metrics} as a suite object (metrics_json strings are parsed)."""
    out = {}
    for name, m in items.items():
        m = json.loads(m) if isinstance(m, str) else m
        if not isinstance(m, dict):
            raise ValueError(f"suite item {name!r}: metrics must be a JSON object")
        out[str(name)] = m
    return {SUITE_KEY: SUITE_VERSION, "items": out}


def unwrap_metrics(data: Any, where: str = "input") -> tuple[str, dict]:
    """('single', metrics) or ('suite', {name: metrics}) from a parsed metrics file."""
    if not isinstance(data, dict):
        raise ValueError(f"{where}: expected a JSON object (ColorQC metrics_json, golden or {SUITE_KEY} suite)")
    if data.get(SUITE_KEY) is not None:
        items = data.get("items")
        if not isinstance(items, dict) or not all(isinstance(v, dict) for v in items.values()):
            raise ValueError(f"{where}: a {SUITE_KEY} file needs \"items\": {{name: metrics object}}")
        return "suite", items
    if data.get("c2c_golden") is not None:
        data = data.get("metrics")
        if not isinstance(data, dict):
            raise ValueError(f"{where}: golden file holds no metrics object")
    return "single", data


def load_metrics_file(path: str) -> tuple[str, dict]:
    with open(path, encoding="utf-8") as fh:
        try:
            data = json.load(fh)
        except ValueError as exc:
            raise ValueError(f"{path}: not valid JSON ({exc})") from None
    return unwrap_metrics(data, str(path))


def compare_suite(items_a: dict[str, dict], items_b: dict[str, dict],
                  thresholds: dict | str | None = None) -> dict[str, Any]:
    """A/B every item of A against the same-named item of B (sorted by name). Suite PASS = every item passes, no
    item of A is missing in B, and at least one item was compared. Items only in B are listed, not gated."""
    parse_thresholds_ex(thresholds)  # validate once, before any item
    names = sorted(items_a)
    missing = [n for n in names if n not in items_b]
    extra = sorted(n for n in items_b if n not in items_a)
    items = []
    for n in names:
        _c2c_check_interrupt()  # L9.525 Stop button
        if n in missing:
            continue
        r = compare(items_a[n], items_b[n], thresholds)
        items.append({"name": n, "pass": r["pass"], "richer": r["richer"], "gate_failures": r["gate_failures"],
                      "better": r["better"], "worse": r["worse"], "summary": r["summary"], "result": r})
    failed = [x["name"] for x in items if not x["pass"]]
    ok = bool(items) and not failed and not missing
    if not items:
        summary = "FAIL: no item of A has a same-named item in B."
    else:
        summary = (f"{'PASS' if ok else 'FAIL'}: {len(items) - len(failed)}/{len(items)} item(s) pass"
                   + (f"; failed: {', '.join(failed)}" if failed else "")
                   + (f"; missing in B: {', '.join(missing)}" if missing else "") + ".")
    return {"suite": True, "pass": ok, "items": items, "failed": failed, "missing_in_b": missing,
            "extra_in_b": extra, "summary": summary}


def suite_to_markdown(res: dict[str, Any], name_a: str = "A", name_b: str = "B", details: bool = True) -> str:
    lines = [f"A/B suite: **{name_a}** (baseline) vs **{name_b}** (candidate)", "",
             "| item | verdict | richer | gate failures | better | worse |", "|---|---|---|---|---|---|"]
    for x in res["items"]:
        lines.append(f"| {x['name']} | {'PASS' if x['pass'] else 'FAIL'} | {'yes' if x['richer'] else 'no'} | "
                     f"{', '.join(x['gate_failures']) or '-'} | {len(x['better'])} | {len(x['worse'])} |")
    for n in res["missing_in_b"]:
        lines.append(f"| {n} | FAIL (missing in B) | - | - | - | - |")
    lines += ["", f"**Suite verdict: {'PASS' if res['pass'] else 'FAIL'}** - {res['summary']}"]
    if res["extra_in_b"]:
        lines.append(f"Only in B (not gated): {', '.join(res['extra_in_b'])}.")
    if details:
        for x in res["items"]:
            lines += ["", f"### {x['name']}", "", to_markdown(x["result"], name_a, name_b)]
    return "\n".join(lines)


def diff_files(path_a: str, path_b: str, thresholds: dict | str | None = None, name_a: str = "A",
               name_b: str = "B") -> tuple[dict[str, Any], str]:
    """(result, markdown) for two metrics files; both single or both suites."""
    kind_a, ma = load_metrics_file(path_a)
    kind_b, mb = load_metrics_file(path_b)
    if kind_a != kind_b:
        raise ValueError(f"cannot compare a {kind_a} file ({path_a}) with a {kind_b} file ({path_b}); both must be "
                         f"single metrics or both {SUITE_KEY} suites")
    if kind_a == "suite":
        res = compare_suite(ma, mb, thresholds)
        return res, suite_to_markdown(res, name_a, name_b)
    res = compare(ma, mb, thresholds)
    return res, to_markdown(res, name_a, name_b)


def read_thresholds_arg(value: str | None) -> str | None:
    """--thresholds: a JSON string or a path to a JSON file."""
    import os

    if value and os.path.isfile(value):
        with open(value, encoding="utf-8") as fh:
            return fh.read()
    return value or None


def main(argv: list[str] | None = None) -> int:
    import argparse
    import os
    import sys

    ap = argparse.ArgumentParser(prog="quality_ab", description="A/B two metrics JSON files (ColorQC metrics_json, "
                                 "golden or suite); exit 0 = PASS, 1 = FAIL, 2 = bad input.")
    ap.add_argument("a", help="baseline metrics JSON file")
    ap.add_argument("b", help="candidate metrics JSON file")
    ap.add_argument("--thresholds", default="", help="JSON string or path to a JSON file (see parse_thresholds_ex)")
    ap.add_argument("--out", help="output stem: writes <out>.md (table) and <out>.json (verdict)")
    ap.add_argument("--name-a", default=None, help="column name for A (default: file stem)")
    ap.add_argument("--name-b", default=None, help="column name for B (default: file stem)")
    ap.add_argument("--quiet", action="store_true", help="print only the verdict line")
    args = ap.parse_args(argv)
    name_a = args.name_a or os.path.splitext(os.path.basename(args.a))[0] or "A"
    name_b = args.name_b or os.path.splitext(os.path.basename(args.b))[0] or "B"
    try:
        res, md = diff_files(args.a, args.b, read_thresholds_arg(args.thresholds), name_a, name_b)
    except (ValueError, OSError) as exc:
        print(f"quality_ab: {exc}", file=sys.stderr)
        return 2
    if args.out:
        d = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(d, exist_ok=True)
        with open(args.out + ".md", "w", encoding="utf-8", newline="\n") as fh:
            fh.write(md + "\n")
        with open(args.out + ".json", "w", encoding="utf-8", newline="\n") as fh:
            fh.write(verdict_json(res) + "\n")
    text = res["summary"] if args.quiet else md
    sys.stdout.buffer.write((text + "\n").encode("utf-8"))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
