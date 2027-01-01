"""H3 Film Grain Match — measure the plate's grain outside the mask, add it inside (L9.416)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.film_grain import grain_match, summary_text  # noqa: E402


class MiniMaxH3_FilmGrainMatch(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_FilmGrainMatch",
            display_name="H3 Film Grain Match",
            category="MiniMax H3/Finish",
            description=(
                "Measures the camera grain of the plate OUTSIDE the mask (size and strength per brightness band, "
                "luma and colour grain separately) and adds the grain the generated image is missing INSIDE the "
                "mask, so H3 patches stop looking plastic. Pixels away from the feathered mask are untouched."
            ),
            inputs=[
                io.Image.Input("plate", tooltip="The original camera footage; its grain is measured outside the mask."),
                io.Image.Input("generated", tooltip="The H3 output (same size as the plate)."),
                io.Mask.Input("mask", tooltip="White = where H3 regenerated; grain is added there."),
                io.Float.Input("strength", default=1.0, min=0.0, max=2.0, step=0.01,
                               tooltip="1.0 = match the plate; 0 = off."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFF, control_after_generate=True,
                             tooltip="Grain pattern seed (same seed = same grain)."),
                io.Boolean.Input("temporal", default=True,
                                 tooltip="On: fresh grain every frame (like film). Off: one static grain field."),
                io.Int.Input("feather_px", default=8, min=0, max=256,
                             tooltip="Soft edge of the grain region in pixels. It reaches outward too, so above 0 some "
                                     "pixels outside the mask get grain as well (the report says how many). 0 = every "
                                     "pixel outside the mask stays exactly as it is."),
                io.Combo.Input("plate_light", options=["auto", "display 0..1", "scene-linear"], default="auto", optional=True,
                               tooltip="What both clips hold. auto looks for light above 1. A dark camera EXR without "
                                       "a bright lamp looks like video to it: choose scene-linear there, or its dark "
                                       "grain is measured in one single band."),
            ],
            outputs=[
                io.Image.Output("images", tooltip="Generated image with matched grain inside the mask."),
                io.Image.Output("grain", tooltip="The grain that was added, offset to mid-grey (0.5) for viewing."),
                io.String.Output("report", tooltip="Measured grain profile (JSON) plus a summary."),
            ],
        )

    @classmethod
    def execute(cls, plate, generated, mask, strength=1.0, seed=0, temporal=True, feather_px=8,
                plate_light="auto") -> io.NodeOutput:
        out, grain, rep = grain_match(plate, generated, mask, float(strength), int(seed), bool(temporal),
                                      float(feather_px), linear={"display 0..1": False, "scene-linear": True}.get(plate_light))
        text = json.dumps(rep, separators=(",", ":")) + "\n\n" + summary_text(rep)
        return io.NodeOutput(out, (grain + 0.5).clamp(0.0, 1.0), text)
