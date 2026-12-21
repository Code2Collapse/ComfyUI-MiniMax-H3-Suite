"""N10 — Region mask from depth horizon or painted input (R18: MASK only)."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch

from comfy_api.latest import io


_c2c_mm = None  # L9.525: comfy.model_management after the first check; False = no ComfyUI (import tried only once)


def _c2c_interrupt_check():
    """L9.525: raise ComfyUI's InterruptProcessingException when Stop was pressed; no-op outside ComfyUI."""
    global _c2c_mm
    if _c2c_mm is None:
        try:
            import comfy.model_management as _m
        except Exception:  # noqa: BLE001 - stand-alone / tests without ComfyUI
            _m = False
        _c2c_mm = _m
    if _c2c_mm is not False:
        _c2c_mm.throw_exception_if_processing_interrupted()


_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.device import output_device, run_with_cpu_fallback
from mmx_utils.region_mask import (
    REGION_MODES,
    compute_clip_global_threshold,
    feather_mask_pixel_space,
    mask_preview,
    region_mask_from_mode,
)
from mmx_utils.transform_types import H3Transform, H3TransformType

try:
    import comfy.model_management as mm
except Exception:  # not just ImportError: the comfy_kitchen skew raises AttributeError
    mm = None


def _validate_depth_space(
    images: torch.Tensor,
    depth: torch.Tensor,
    transform: H3Transform | None,
) -> None:
    if transform is None:
        raise ValueError(
            "depth is connected but transform is not — depth from N9 Temporal Depth is in crop space. "
            "Connect the N1 H3_TRANSFORM so this node can verify plate vs crop alignment."
        )
    plate_h, plate_w = int(images.shape[-3]), int(images.shape[-2])
    src_h, src_w = int(transform.src_size[1]), int(transform.src_size[0])
    if (plate_h, plate_w) != (src_h, src_w):
        raise ValueError(
            f"images are {plate_w}x{plate_h} but transform.src_size is {src_w}x{src_h} — "
            "wire plate frames into Region Mask, not crops."
        )
    cw, ch = transform.canvas
    d_h, d_w = int(depth.shape[-3]), int(depth.shape[-2])
    if (d_h, d_w) == (ch, cw):
        return
    if (d_h, d_w) == (src_h, src_w):
        return
    raise ValueError(
        f"depth is {d_w}x{d_h} but transform canvas is {cw}x{ch} and plate is {src_w}x{src_h} — "
        "wire plate-space depth or N9 hints at crop resolution with matching transform."
    )


def depth_to_plate(depth: torch.Tensor, transform: H3Transform) -> torch.Tensor:
    """Crop-space depth [B,ch,cw,C] -> plate space [B,H,W,C] through each frame's crop box (the inverse of the
    crop). Outside the crop the depth's edge is extended. C2C L9.39: crop depth was stretched over the whole plate,
    so the horizon landed in the wrong place whenever the crop was not the full frame."""
    import torch.nn.functional as F

    from mmx_utils.affine_transform import inverse_affine_theta
    src_w, src_h = int(transform.src_size[0]), int(transform.src_size[1])
    n = int(depth.shape[0])
    boxes = [transform.boxes[min(i, len(transform.boxes) - 1)] for i in range(n)]
    th = inverse_affine_theta(boxes, src_w, src_h, depth.device)
    grid = F.affine_grid(th, (n, 3, src_h, src_w), align_corners=False)
    out = F.grid_sample(depth.movedim(-1, 1).float(), grid, mode="bilinear", padding_mode="border",
                        align_corners=False)
    return out.movedim(1, -1).to(depth.dtype)


class MiniMaxH3_RegionMask(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_RegionMask",
            display_name="H3 Region Mask",
            category="MiniMax H3/Control",
            description=(
                "Produces a pixel-space region MASK for the N2→N4→N5 spine (R18). "
                "Clip-global depth-horizon split (sky=far, ground=near). "
                "Modes: sky, ground, painted only — water/atmosphere removed (use painted_mask). "
                "When depth is connected, H3_TRANSFORM is required to validate plate vs crop space."
            ),
            inputs=[
                io.Image.Input("images", tooltip="Full-size PLATE frames (not crops). Sets the mask size and frame "
                                                 "count, and is the backdrop of the preview."),
                H3TransformType.Input("transform", optional=True,
                                      tooltip="H3_TRANSFORM from H3 Track + Crop. Required when depth is wired: "
                                              "checks images match its source size and maps crop-space depth "
                                              "back into the plate through the crop boxes."),
                io.Image.Input(
                    "depth",
                    optional=True,
                    tooltip="Depth from N9 (crop space) or plate depth — transform required when connected.",
                ),
                io.Combo.Input("mode", options=list(REGION_MODES), default="sky",
                               tooltip="sky: 1 where the depth value is ABOVE one clip-wide threshold (higher value "
                                       "read as far). ground: the rest. painted: painted_mask used as is. With no "
                                       "depth a top 1 (far) -> bottom 0 (near) ramp is the depth, so sky = upper part."),
                io.Mask.Input("painted_mask", optional=True,
                              tooltip="painted mode only (required there): your mask, 1 = region. Resized "
                                      "bilinearly to the plate. Frame i uses mask frame i; a shorter mask repeats "
                                      "its last frame."),
                io.Float.Input("horizon_bias", default=0.0, min=-1.0, max=1.0, step=0.01,
                               tooltip="sky / ground: moves the threshold. threshold = min + (0.5 + bias) x "
                                       "(max - min) of the clip's depth. Negative = more pixels count as far (sky); "
                                       "-0.5 / +0.5 reach all / none.",
                               extra_dict={"c2c_show_if": {"mode": ["sky", "ground"]}}),
                io.Int.Input("feather_px", default=4, min=0, max=128,
                             tooltip="Gaussian feather of the mask edge in plate pixels (kernel 2N+1). 0 = hard "
                                     "binary edge."),
            ],
            outputs=[
                io.Mask.Output("region_mask", tooltip="Pixel-space MASK at plate size, one per frame, 1 = the chosen "
                                                      "region (feathered). Feed to H3 Mask Prep."),
                io.Image.Output("preview", tooltip="Plate frames with the mask tinted blue (45% overlay) for "
                                                   "checking."),
                io.String.Output("report", tooltip="Plain-text summary: mode, bias, feather, frame size, and the "
                                                   "threshold used or the no-depth ramp fallback."),
            ],
        )

    @classmethod
    def execute(
        cls,
        images,
        transform=None,
        depth=None,
        mode="sky",
        painted_mask=None,
        horizon_bias=0.0,
        feather_px=4,
    ) -> io.NodeOutput:
        if images.ndim == 3:
            images = images.unsqueeze(0)
        b, h, w, _c = images.shape

        depth_note_space = ""
        if depth is not None:
            _validate_depth_space(images, depth, transform)
            if (int(depth.shape[-3]), int(depth.shape[-2])) != (h, w):
                depth = depth_to_plate(depth, transform)
                depth_note_space = " (crop-space depth mapped into the plate through the crop boxes)"

        dev = images.device
        if mm is not None:
            try:
                dev = mm.get_torch_device()
            except Exception:
                dev = images.device

        chunk = 4
        mode_l = (mode or "sky").lower()

        def _work(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, str]:
            depth_on_device = depth.to(device) if depth is not None else None
            thresh, used_fallback = compute_clip_global_threshold(
                height=h,
                width=w,
                depth_sequence=depth_on_device,
                horizon_bias=float(horizon_bias),
                device=device,
            )
            masks: list[torch.Tensor] = []
            for i in range(b):
                _c2c_interrupt_check()  # L9.525 Stop button
                d_plane = None
                if depth_on_device is not None:
                    di = min(i, depth_on_device.shape[0] - 1)
                    d_plane = depth_on_device[di]
                pm = None
                if painted_mask is not None:
                    # Frame i of a [B,H,W] batch (the last repeats). The index was computed and then dropped, so
                    # the whole batch went down and the util took its frame 0 for every frame (L9.312).
                    pm = (painted_mask[min(i, painted_mask.shape[0] - 1)] if painted_mask.ndim == 3
                          else painted_mask).to(device)
                m = region_mask_from_mode(
                    mode=mode_l,
                    height=h,
                    width=w,
                    depth=d_plane,
                    painted_mask=pm,
                    horizon_bias=float(horizon_bias),
                    threshold=thresh,
                    device=device,
                )
                m = feather_mask_pixel_space(m, int(feather_px))
                masks.append(m)
            mask_b = torch.stack(masks, dim=0)
            preview = mask_preview(images[:b].to(device), mask_b)
            depth_note = (
                "depth=absent — vertical-ramp fallback, assumes level centred horizon"
                if used_fallback
                else f"clip-global threshold={thresh:.4f} from depth sequence"
            )
            note = (
                f"mode={mode_l} horizon_bias={horizon_bias} feather_px={feather_px}px "
                f"frames={b} size={w}x{h} {depth_note}{depth_note_space} — pixel MASK for N2 mask_to_token"
            )
            return mask_b, preview, note

        mask_b, preview, note = run_with_cpu_fallback(_work, device=dev, label="MiniMaxH3_RegionMask")
        return io.NodeOutput(
            mask_b.to(output_device()),
            preview.to(device=output_device(), dtype=images.dtype),
            note,
        )
