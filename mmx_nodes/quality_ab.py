"""H3 Quality A/B (L9.422) - compare two H3 Color QC metrics_json outputs with per-metric better/worse calls."""

from __future__ import annotations

import sys
from pathlib import Path

from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.quality_ab import compare, to_markdown, verdict_json


class MiniMaxH3_QualityAB(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_QualityAB",
            display_name="H3 Quality A/B",
            category="MiniMax H3/QC",
            description=(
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
                                        'over the defaults: clipping, banding, flicker, drift). Empty = defaults.'),
            ],
            outputs=[
                io.String.Output("table_markdown", tooltip="Markdown table: metric, better-when, A, B, delta, "
                                                           "% change, call, plus the plain-English verdict."),
                io.String.Output("verdict_json", tooltip="Machine-readable verdict: rows, pass, gate_failures, "
                                                         "richer, better / worse lists, summary."),
                io.Boolean.Output("pass", tooltip="True when no guard metric got worse beyond its max_worse "
                                                  "threshold."),
            ],
        )

    @classmethod
    def execute(cls, metrics_json_a, metrics_json_b, thresholds="") -> io.NodeOutput:
        try:
            result = compare(metrics_json_a, metrics_json_b, thresholds or None)
        except ValueError as exc:  # json.JSONDecodeError is a ValueError
            raise ValueError(f"H3 Quality A/B: {exc}") from exc
        vj = verdict_json(result)
        # L9.633: Neon's verdict grid renders on run (outputs unchanged)
        return io.NodeOutput(to_markdown(result), vj, bool(result["pass"]), ui={"mmx_quality_ab": [vj]})
