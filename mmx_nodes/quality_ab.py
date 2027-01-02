"""H3 Quality A/B (L9.422) - compare two H3 Color QC metrics_json outputs with per-metric better/worse calls."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.quality_ab import GOLDEN_MODES, compare, golden_compare, golden_record, load_golden, to_markdown, verdict_json


class MiniMaxH3_QualityAB(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_QualityAB",
            has_intermediate_output=True,  # L9.290: core resends this ui when the node is served from cache
            display_name="DEPR · H3 Quality A/B",
            category="MiniMax H3/DEPR/QC",
            is_deprecated=True,
            description=(
                "Replaced by H3 QC, mode 'picture: A against B'. "
                "A/B Quality Metric Lab: compares two H3 Color QC metrics_json outputs (A = baseline, B = candidate). "
                "Per metric: A, B, delta, % change and a better / worse / neutral call in the direction that metric "
                "is better in. B is only called 'richer' when colourfulness or chroma went up WITHOUT clipping, "
                "banding or flicker getting worse beyond the thresholds."
            ),
            inputs=[
                io.String.Input("metrics_json_a", force_input=True,
                                tooltip="Baseline: the metrics_json output of an H3 Color QC run (render A)."),
                io.String.Input("metrics_json_b", force_input=True,
                                tooltip="Candidate: the metrics_json output of an H3 Color QC run (render B, same "
                                        "seed / prompt as A)."),
                io.String.Input("thresholds", multiline=True, default="", optional=True,
                                tooltip='Optional JSON: {"neutral_pct": 1.0, "max_worse": {"clipped_fraction": '
                                        '0.002, ...}}. max_worse = largest allowed worsening per guard metric (merged '
                                        'over the defaults: clipping, banding, flicker, drift). Empty = defaults. '
                                        'Also optional (L9.422): "max_worse_pct" {metric: % of A}, "direction" '
                                        '{metric: "higher"|"lower"}, "metrics" {name: {"direction", "eps", "label"}} '
                                        'for extra numeric keys.'),
                # L9.450 #17 - appended, optional; "off" = outputs and ui exactly as before
                io.Combo.Input("golden_mode", options=list(GOLDEN_MODES), default="off", optional=True,
                               tooltip="Golden-frame regression: 'compare to golden' checks B against a stored golden "
                                       "metrics JSON (golden_pass / golden_report); 'record golden' stores B as the "
                                       "golden (never overwrites). 'off' = no golden check. The A/B outputs never "
                                       "change."),
                io.String.Input("golden_path", default="", optional=True,
                                tooltip="Golden .json path. Relative paths resolve under ComfyUI's output directory; "
                                        "record golden writes only inside the output directory."),
                io.Float.Input("golden_tolerance_pct", default=5.0, min=0.0, max=100.0, step=0.5, optional=True,
                               tooltip="Largest allowed worsening of any metric versus the golden, in % of the golden "
                                       "value (each metric's own small absolute floor applies). The guard gates from "
                                       "thresholds apply as well."),
            ],
            outputs=[
                io.String.Output("table_markdown", tooltip="Markdown table: metric, better-when, A, B, delta, "
                                                           "% change, call, plus the plain-English verdict."),
                io.String.Output("verdict_json", tooltip="Machine-readable verdict: rows, pass, gate_failures, "
                                                         "richer, better / worse lists, summary."),
                io.Boolean.Output("pass", tooltip="True when no guard metric got worse beyond its max_worse "
                                                  "threshold."),
                io.Boolean.Output("golden_pass", tooltip="Golden regression result: True when B is within "
                                                         "golden_tolerance_pct of the golden and inside the guards "
                                                         "(True after a successful record). False when golden_mode is "
                                                         "off - nothing was checked."),
                io.String.Output("golden_report", tooltip="Golden regression details as JSON (regressions, summary, "
                                                          "the full A/B against the golden), or the record / off "
                                                          "message."),
            ],
        )

    @classmethod
    def execute(cls, metrics_json_a, metrics_json_b, thresholds="", golden_mode="off", golden_path="",
                golden_tolerance_pct=5.0) -> io.NodeOutput:
        for name, text in (("metrics_json_a", metrics_json_a), ("metrics_json_b", metrics_json_b)):
            try:
                text if isinstance(text, dict) else json.loads(text)
            except (TypeError, ValueError):
                raise ValueError(f"H3 Quality A/B: {name} is not a metrics report. Connect the metrics JSON output of "
                                 "a QC node to it.") from None
        try:
            result = compare(metrics_json_a, metrics_json_b, thresholds or None)
        except ValueError as exc:  # json.JSONDecodeError is a ValueError
            raise ValueError(f"H3 Quality A/B: {exc}") from exc
        vj = verdict_json(result)
        # L9.633: Neon's verdict grid renders on run (outputs unchanged)
        golden_ok, golden_report = cls._golden(metrics_json_b, thresholds, golden_mode, golden_path,
                                               golden_tolerance_pct)
        ui = {"mmx_quality_ab": [vj]}
        if golden_mode != "off":
            ui["mmx_quality_ab_golden"] = [golden_report]
        return io.NodeOutput(to_markdown(result), vj, bool(result["pass"]), golden_ok, golden_report, ui=ui)

    @staticmethod
    def _golden(metrics_json_b, thresholds, mode, path, tolerance_pct):
        """L9.450 #17: (golden_pass, golden_report)."""
        import json
        import os

        if mode in (None, "", "off"):
            return False, "Golden check off - golden_pass is False because nothing was compared."
        if mode not in GOLDEN_MODES:
            raise ValueError(f"H3 Quality A/B: unknown golden_mode {mode!r}; use one of {', '.join(GOLDEN_MODES)}")
        try:
            import folder_paths

            out_dir = folder_paths.get_output_directory()
            p = str(path or "").strip()
            if p and not os.path.isabs(p):
                p = os.path.join(out_dir, p)
            if mode == "record golden":
                return True, golden_record(metrics_json_b, p, out_dir)
            res = golden_compare(load_golden(p), metrics_json_b, thresholds or None, float(tolerance_pct))
        except ValueError as exc:
            raise ValueError(f"H3 Quality A/B: {exc}") from exc
        return bool(res["golden_pass"]), json.dumps(res, sort_keys=True, indent=1)
