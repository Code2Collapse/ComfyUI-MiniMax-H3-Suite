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
    over the defaults; any metric in METRICS may be gated."""
    if isinstance(thresholds, str):
        thresholds = json.loads(thresholds) if thresholds.strip() else {}
    thresholds = thresholds or {}
    if not isinstance(thresholds, dict):
        raise ValueError("thresholds must be a JSON object like {\"neutral_pct\": 1, \"max_worse\": {...}}")
    neutral = float(thresholds.get("neutral_pct", DEFAULT_NEUTRAL_PCT))
    max_worse = dict(DEFAULT_MAX_WORSE)
    for k, v in (thresholds.get("max_worse") or {}).items():
        if k not in METRICS:
            raise ValueError(f"thresholds.max_worse: unknown metric {k!r}; known: {', '.join(METRICS)}")
        max_worse[k] = float(v)
    return neutral, max_worse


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
    neutral_pct, max_worse = parse_thresholds(thresholds)
    rows, failures = [], []
    # C2C 2026-12-04 (RE bug #6): a guard metric that B cannot vouch for (NaN / inf, or measured in A but missing in
    # B) fails the gate instead of being skipped; no comparable metric at all is not a pass either.
    bad_b = _non_finite(metrics_b)
    unverified = sorted(k for k in max_worse if k in bad_b or (k in a and k not in b))
    for key, (direction, eps, label) in METRICS.items():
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
        if failed:
            failures.append(key)
        rows.append({"metric": key, "label": label, "better_when": direction, "a": va, "b": vb, "delta": delta,
                     "pct_change": pct, "call": call, "max_worse": gate, "gate_failed": failed})
    failures += [k for k in unverified if k not in failures]
    calls = {r["metric"]: r["call"] for r in rows}
    richer_up = [k for k in RICHNESS if calls.get(k) == "better"]
    richer = bool(richer_up) and not failures
    return {
        "rows": rows,
        "pass": bool(rows) and not failures,
        "unverified_guards": unverified,
        "gate_failures": failures,
        "richer": richer,
        "better": [r["metric"] for r in rows if r["call"] == "better"],
        "worse": [r["metric"] for r in rows if r["call"] == "worse"],
        "neutral_pct": neutral_pct,
        "max_worse": max_worse,
        "summary": _summary(rows, failures, richer_up, richer),
    }


def _summary(rows: list[dict], failures: list[str], richer_up: list[str], richer: bool) -> str:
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
                         METRICS[k][2] + (" got worse beyond the threshold" if k in by
                                          else " is not measurable in B (NaN / inf or missing)") for k in failures)
                     + ".")
    else:
        parts.append("B is not more colourful than A.")
    if failures and not richer_up:
        parts.append("Failed guards: " + ", ".join(
            f"{by[k]['label']} (+{_fmt(abs(by[k]['delta']))}, limit {_fmt(by[k]['max_worse'])})" if k in by
            else f"{METRICS[k][2]} (not measurable in B: NaN / inf or missing)" for k in failures) + ".")
    better = [r["label"] for r in rows if r["call"] == "better" and r["metric"] not in richer_up]
    worse = [r["label"] for r in rows if r["call"] == "worse" and r["metric"] not in failures]
    if better:
        parts.append("Also better: " + ", ".join(better) + ".")
    if worse:
        parts.append("Worse (within limits or ungated): " + ", ".join(worse) + ".")
    parts.append("PASS" if not failures else "FAIL")
    return " ".join(parts)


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
    for key, (direction, eps, _label) in METRICS.items():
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
