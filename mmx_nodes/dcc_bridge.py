"""N14 — DCC bridge: ingest external EXR sim frames (R21: no solver)."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch

from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.dcc_bridge import (
    INTERACTION_MODES,
    NAN_POLICIES,
    SIM_TYPES,
    DCCSequenceError,
    build_retention_payload,
    load_exr_sequence,
    resolve_exr_paths,
    retention_json_text,
)
from mmx_utils.device import run_with_cpu_fallback

try:
    import comfy.model_management as mm
except Exception:  # not just ImportError: the comfy_kitchen skew raises AttributeError
    mm = None


def _sequence_stamp(exr_sequence: str) -> str:
    """Matched file names with size + mtime_ns (os.stat only), for fingerprint_inputs."""
    import os

    try:
        paths = resolve_exr_paths(exr_sequence)
    except Exception as exc:  # noqa: BLE001 - empty / missing: execute reports it
        return f"unresolved:{type(exc).__name__}"
    parts = [str(len(paths))]
    for p in paths:
        try:
            st = os.stat(p)
            parts.append(f"{p}|{st.st_size}|{st.st_mtime_ns}")
        except OSError:
            parts.append(f"{p}|missing")
    return "\n".join(parts)


class MiniMaxH3_DCCBridge(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_DCCBridge",
            has_intermediate_output=True,  # L9.290: core resends this ui when the node is served from cache
            display_name="H3 DCC Bridge",
            category="MiniMax H3/Bridge",
            description=(
                "Ingest externally-rendered EXR sim frames via OpenImageIO. "
                "Default: flat RGB or single-channel EXR; >3 channels raises — no silent truncation. Set aov_layer / "
                "subimage to pick a named AOV (Blender, Houdini, Maya/Arnold, Nuke naming) or a multipart part. "
                "HDR values above 1.0 are preserved (16f/32f). No solver — missing EXR raises."
            ),
            inputs=[
                io.String.Input("exr_sequence", default="", multiline=False,
                                tooltip="Rendered EXR frames to load: a folder (every .exr / .sxr, sorted), a glob "
                                        "such as D:/sim/smoke.*.exr, or one file. Read with OpenImageIO; empty or "
                                        "no match is an error."),
                io.Combo.Input("sim_type", options=list(SIM_TYPES), default="fluid",
                               tooltip="Kind of simulation. Only written as text into retention_json and the report "
                                       "(\"<Video 1>: <type> sim reference\"); it does not change the frames."),
                io.Combo.Input("interaction_mode", options=list(INTERACTION_MODES), default="fully_preserved",
                               tooltip="Only written as text into retention_json (the 'camera: <mode>' line) and the "
                                       "report; it does not change the frames."),
                io.Float.Input("fps", default=24.0, min=1.0, max=120.0, step=0.01,
                               tooltip="Rate of the external sim, only recorded in retention_json ('timing' line and "
                                       "fps field); frames are not retimed."),
                # L8.05: appended, optional; defaults keep the original flat-RGB subimage-0 behaviour.
                io.String.Input("aov_layer", default="", multiline=False, optional=True,
                                tooltip="AOV to load from multilayer / multipart EXRs. Empty = the original flat RGB "
                                        "read. Accepts the full layer ('ViewLayer.DiffCol') or its last part "
                                        "('diffcol', 'diffuse', 'depth', 'N', 'motion'), case-insensitive; Blender, "
                                        "Houdini, Maya/Arnold and Nuke channel names, or a multipart part name. "
                                        "Type <root> for the unprefixed R/G/B/A channels when a 'Combined' or "
                                        "'beauty' layer also exists. Layers with more than three colour channels "
                                        "(e.g. Vector X,Y,Z,W) use the first R/G/B or X/Y/Z slots; the report lists "
                                        "dropped channels. Not found or ambiguous lists the available layers."),
                io.Int.Input("subimage", default=0, min=0, max=255, optional=True,
                             tooltip="Multipart EXR part (subimage) to search for aov_layer. 0 = first part."),
                io.Combo.Input("nan_policy", options=list(NAN_POLICIES), default="keep", optional=True,
                               tooltip="NaN/Inf pixels: keep (original behaviour), zero them, or stop with an error "
                                       "naming the first bad frame."),
            ],
            outputs=[
                io.Image.Output("reference_video", tooltip="The EXR frames as an IMAGE batch, one per file in sorted "
                                                           "order, linear float with values above 1.0 kept "
                                                           "(no clamp); 1-channel EXRs become grey RGB."),
                io.String.Output("retention_json", tooltip="JSON: video_label <Video 1>, sim_type, interaction_mode, "
                                                           "fps and retention_analysis_lines (four text lines: "
                                                           "sim, camera, environment, timing)."),
                io.String.Output("report", tooltip="Text: frames loaded, size, peak value, sim type and mode."),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, exr_sequence="", sim_type="fluid", interaction_mode="fully_preserved", fps=24.0,
                           aov_layer="", subimage=0, nan_policy="keep", **_kwargs):
        key = f"{exr_sequence}|{sim_type}|{interaction_mode}|{fps}"
        if aov_layer or subimage or nan_policy not in ("", "keep", None):  # defaults keep the pre-L8.05 key
            key += f"|{aov_layer}|{subimage}|{nan_policy}"
        h = hashlib.md5(key.encode())
        # agy plan s2 #7: frames re-rendered in place (same path) must invalidate the cache. Listing + stat only,
        # never a pixel read; an unresolvable path hashes as such and execute() raises the real error.
        h.update(_sequence_stamp(exr_sequence).encode())
        return h.hexdigest()

    @classmethod
    def execute(
        cls,
        exr_sequence="",
        sim_type="fluid",
        interaction_mode="fully_preserved",
        fps=24.0,
        aov_layer="",
        subimage=0,
        nan_policy="keep",
        **_kwargs,
    ) -> io.NodeOutput:
        dev = torch.device("cpu")
        if mm is not None:
            try:
                dev = mm.get_torch_device()
            except Exception:
                pass

        def _work(device: torch.device) -> tuple[torch.Tensor, str, str]:
            try:
                video, info = load_exr_sequence(exr_sequence, aov_layer=aov_layer or "",
                                                 subimage=int(subimage or 0), nan_policy=nan_policy or "keep",
                                                 return_info=True)
            except DCCSequenceError as exc:
                raise ValueError(str(exc)) from exc
            except MemoryError as exc:
                raise ValueError(
                    "DCC Bridge ran out of RAM loading the EXR sequence. Load fewer frames (narrow the glob), "
                    "lower the render resolution, or pick one AOV with aov_layer."
                ) from exc
            except ValueError as exc:
                raise ValueError(
                    f"DCC Bridge could not decode the EXR sequence {exr_sequence!r}: {exc}. Check that every frame "
                    "is a complete, uncorrupted EXR with the same channels."
                ) from exc
            peak = float(video.max()) if video.numel() else 0.0
            payload = build_retention_payload(
                sim_type=sim_type,
                interaction_mode=interaction_mode,
                video_index=1,
                fps=float(fps),
            )
            ret = retention_json_text(payload)
            f0 = info["frames"][0] if info["frames"] else {}
            # Default (legacy) path keeps its original text; the AOV path describes what it really read.
            path_note = ("subimage=0 flat-RGB only (>3ch unsupported)" if not f0.get("channels")
                         else "named AOV read")
            report = (
                f"Loaded {int(video.shape[0])} EXR frames {video.shape[2]}x{video.shape[1]} "
                f"peak={peak:.4g} sim={sim_type} mode={interaction_mode} — "
                f"{path_note}; "
                f"{payload['video_label']} retention lines emitted; no clamp on HDR path."
            )
            if f0.get("channels"):
                report += (f" AOV layer={f0.get('layer') or '<root>'} subimage={f0.get('subimage')} "
                           f"channels={','.join(f0['channels'])} format={f0.get('format')}")
                if f0.get("dropped"):
                    report += f" dropped={','.join(f0['dropped'])}"
                if f0.get("colorspace"):
                    report += f" colorspace={f0['colorspace']}"
                report += "."
            if info["non_finite"]:
                report += f" {info['non_finite']} NaN/Inf values (nan_policy={nan_policy})."
            return video.to(device), ret, report

        video, ret, report = run_with_cpu_fallback(_work, device=dev, label="MiniMaxH3_DCCBridge")
        # L9.633: Neon's DCC Bridge HUD shows the load report on run (outputs unchanged)
        return io.NodeOutput(video, ret, report, ui={"mmx_dcc_report": [report]})
