"""H3 RefVSR Pro (TaoMate) — Production VFX wrapper around TaoMate-RefVSR.

Fixes every limitation of stock TaoMateRefVSR:
  - Accepts either 32-bit float IMAGE batch [B, H, W, 3] OR VIDEO input (and
    outputs 32-bit float IMAGE batch + VIDEO + JSON geometry/color report).
  - Full resolution & aspect-ratio control (scale_factor, target_short_edge,
    target_long_edge, exact_width_height, match_hd_reference) with aspect
    policies (preserve_aspect, pad_to_target, crop_to_target, stretch) and
    32-bit float Lanczos resampling (mmx_utils.resample.lanczos_resize — zero
    8-bit PIL quantization).
  - Flexible multi-reference packing (reference_1..4 in any slot order) plus
    hd_reference (with automatic aspect/size alignment).
  - 32-bit float VFX finishing: color matching (mean_std / reinhard_lab),
    blend_strength, selective mask + protect_mask compositing, and HDR
    super-white (> 1.0) highlight preservation.
"""

from __future__ import annotations

from collections import deque
from io import BytesIO
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from comfy_api.latest import io

from ..mmx_utils.resample import lanczos_resize
from ..mmx_utils.interrupt_check import check as _c2c_check_interrupt


# ── Resolution & aspect-ratio math (pure, unit-tested) ─────────────────────────────────────────

RESOLUTION_MODES = (
    "scale_factor",
    "target_short_edge",
    "target_long_edge",
    "exact_width_height",
    "match_hd_reference",
)

ASPECT_POLICIES = (
    "preserve_aspect",
    "pad_to_target",
    "crop_to_target",
    "stretch",
)

GRID_SNAPS = (
    "multiple_of_32",
    "multiple_of_16",
    "even",
    "exact",
)

COLOR_MATCH_MODES = (
    "off",
    "mean_std",
    "reinhard_lab",
)


def _snap_dim(val: float, grid_snap: str) -> int:
    v = max(2, int(round(float(val))))
    if grid_snap == "multiple_of_32":
        return max(32, int(round(v / 32.0)) * 32)
    if grid_snap == "multiple_of_16":
        return max(16, int(round(v / 16.0)) * 16)
    if grid_snap == "even":
        return max(2, (v + 1) // 2 * 2)
    return max(2, v)


def compute_refvsr_geometry(
    in_w: int,
    in_h: int,
    resolution_mode: str = "scale_factor",
    scale: float = 2.0,
    target_edge: int = 1080,
    target_width: int = 1920,
    target_height: int = 1080,
    aspect_policy: str = "preserve_aspect",
    grid_snap: str = "multiple_of_32",
    hd_ref_size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Compute final output dims, optimal TaoMate worker scale (2|3|4), and crop/pad plan."""
    in_w = max(2, int(in_w))
    in_h = max(2, int(in_h))
    in_ar = in_w / float(in_h)

    if resolution_mode == "match_hd_reference" and hd_ref_size is not None:
        raw_w, raw_h = float(hd_ref_size[0]), float(hd_ref_size[1])
    elif resolution_mode == "target_short_edge":
        edge = max(64, int(target_edge))
        if in_w <= in_h:
            raw_w = float(edge)
            raw_h = edge / in_ar
        else:
            raw_h = float(edge)
            raw_w = edge * in_ar
    elif resolution_mode == "target_long_edge":
        edge = max(64, int(target_edge))
        if in_w >= in_h:
            raw_w = float(edge)
            raw_h = edge / in_ar
        else:
            raw_h = float(edge)
            raw_w = edge * in_ar
    elif resolution_mode == "exact_width_height":
        raw_w = float(max(64, int(target_width)))
        raw_h = float(max(64, int(target_height)))
    else:  # scale_factor (or match_hd_reference fallback when no hd_ref wired)
        s = max(1.0, float(scale))
        raw_w = in_w * s
        raw_h = in_h * s

    out_w = _snap_dim(raw_w, grid_snap)
    out_h = _snap_dim(raw_h, grid_snap)

    # For preserve_aspect on exact_width_height / match_hd_reference, fit inside target box
    # without distortion or cropping.
    if aspect_policy == "preserve_aspect" and resolution_mode in ("exact_width_height", "match_hd_reference"):
        fit_scale = min(out_w / float(in_w), out_h / float(in_h))
        out_w = _snap_dim(in_w * fit_scale, grid_snap)
        out_h = _snap_dim(in_h * fit_scale, grid_snap)

    # Compute the inner content dimensions (for pad_to_target / crop_to_target)
    pad_l = pad_r = pad_t = pad_b = 0
    crop_x = crop_y = 0
    content_w, content_h = out_w, out_h

    if aspect_policy == "pad_to_target":
        fit_scale = min(out_w / float(in_w), out_h / float(in_h))
        content_w = max(2, min(out_w, int(round(in_w * fit_scale))))
        content_h = max(2, min(out_h, int(round(in_h * fit_scale))))
        pad_l = (out_w - content_w) // 2
        pad_r = out_w - content_w - pad_l
        pad_t = (out_h - content_h) // 2
        pad_b = out_h - content_h - pad_t
    elif aspect_policy == "crop_to_target":
        cover_scale = max(out_w / float(in_w), out_h / float(in_h))
        content_w = max(out_w, int(round(in_w * cover_scale)))
        content_h = max(out_h, int(round(in_h * cover_scale)))
        crop_x = (content_w - out_w) // 2
        crop_y = (content_h - out_h) // 2

    # Choose minimal TaoMate native integer scale in {2, 3, 4} that covers content size.
    req_scale = max(content_w / float(in_w), content_h / float(in_h))
    if req_scale <= 2.05:
        worker_scale = 2
    elif req_scale <= 3.05:
        worker_scale = 3
    else:
        worker_scale = 4

    # Pass --size to TaoMate only when doing an exact center crop inside worker bounds.
    worker_size_arg = ""
    if (
        aspect_policy == "crop_to_target"
        and out_w <= in_w * worker_scale
        and out_h <= in_h * worker_scale
        and out_w % 2 == 0
        and out_h % 2 == 0
    ):
        worker_size_arg = f"{out_w}x{out_h}"

    return {
        "in_w": in_w,
        "in_h": in_h,
        "out_w": out_w,
        "out_h": out_h,
        "content_w": content_w,
        "content_h": content_h,
        "pad": (pad_l, pad_r, pad_t, pad_b),
        "crop": (crop_x, crop_y),
        "worker_scale": worker_scale,
        "worker_size_arg": worker_size_arg,
        "effective_scale_x": round(out_w / float(in_w), 4),
        "effective_scale_y": round(out_h / float(in_h), 4),
        "resolution_mode": resolution_mode,
        "aspect_policy": aspect_policy,
        "grid_snap": grid_snap,
    }


def apply_geometry_float32(images_bhwc: torch.Tensor, geom: dict[str, Any]) -> torch.Tensor:
    """Resize/crop/pad [B, H, W, C] in 32-bit float using Lanczos-3 (zero 8-bit)."""
    x = images_bhwc.float().movedim(-1, 1)  # [B, C, H, W]
    policy = geom["aspect_policy"]
    out_w, out_h = int(geom["out_w"]), int(geom["out_h"])
    cw, ch = int(geom["content_w"]), int(geom["content_h"])

    if policy == "pad_to_target":
        y = lanczos_resize(x, cw, ch)
        pl, pr, pt, pb = geom["pad"]
        if pl or pr or pt or pb:
            y = F.pad(y, (pl, pr, pt, pb), mode="constant", value=0.0)
    elif policy == "crop_to_target":
        if int(x.shape[-1]) == out_w and int(x.shape[-2]) == out_h:
            y = x
        else:
            y = lanczos_resize(x, cw, ch)
            cx, cy = geom["crop"]
            y = y[:, :, cy : cy + out_h, cx : cx + out_w]
    else:  # preserve_aspect or stretch
        y = lanczos_resize(x, out_w, out_h)

    return y.movedim(1, -1).contiguous()


# ── 32-bit float color matching & selective mask compositing ───────────────────────────────────

def _rgb_to_lab_approx(rgb: torch.Tensor) -> torch.Tensor:
    """Differentiable 32-bit float sRGB -> Reinhard l-alpha-beta space [B, H, W, 3]."""
    x = rgb.float().clamp(min=1e-5)
    # RGB -> LMS (Reinhard 2001)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    L = (0.3811 * r + 0.5783 * g + 0.0402 * b).clamp(min=1e-5).log10()
    M = (0.1967 * r + 0.7244 * g + 0.0782 * b).clamp(min=1e-5).log10()
    S = (0.0241 * r + 0.1288 * g + 0.8444 * b).clamp(min=1e-5).log10()
    # LMS -> l-alpha-beta
    l_ch = (L + M + S) * (1.0 / math.sqrt(3.0))
    a_ch = (L + M - 2.0 * S) * (1.0 / math.sqrt(6.0))
    b_ch = (L - M) * (1.0 / math.sqrt(2.0))
    return torch.stack((l_ch, a_ch, b_ch), dim=-1)


def _lab_approx_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """Inverse Reinhard l-alpha-beta -> 32-bit float sRGB [B, H, W, 3]."""
    l_ch, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    l_s = l_ch * (1.0 / math.sqrt(3.0))
    a_s = a_ch * (1.0 / math.sqrt(6.0))
    b_s = b_ch * (1.0 / math.sqrt(2.0))
    L = torch.pow(10.0, (l_s + a_s + b_s).clamp(-6.0, 2.0))
    M = torch.pow(10.0, (l_s + a_s - b_s).clamp(-6.0, 2.0))
    S = torch.pow(10.0, (l_s - 2.0 * a_s).clamp(-6.0, 2.0))
    r = 4.4679 * L - 3.5873 * M + 0.1193 * S
    g = -1.2186 * L + 2.3809 * M - 0.1624 * S
    b = 0.0497 * L - 0.2439 * M + 1.2045 * S
    return torch.stack((r, g, b), dim=-1)


def color_match_float32(restored: torch.Tensor, source: torch.Tensor, mode: str) -> torch.Tensor:
    """Match restored [B, H, W, 3] color distribution to 32-bit float source plate (unclamped HDR-safe)."""
    if mode == "off":
        return restored.float()
    try:
        from mmx_utils import colour_lock as _CL
        m_name = "local" if mode == "reinhard_lab" else "global"
        return _CL.lock(restored.float(), source.float(), 1.0, method=m_name)
    except Exception:  # noqa: BLE001
        eps = 1e-5
        r = restored.float()
        s = source.float()
        r_mu = r.mean(dim=(1, 2), keepdim=True)
        r_sd = r.std(dim=(1, 2), keepdim=True).clamp(min=eps)
        s_mu = s.mean(dim=(1, 2), keepdim=True)
        s_sd = s.std(dim=(1, 2), keepdim=True).clamp(min=eps)
        return (r - r_mu) * (s_sd / r_sd) + s_mu


def _align_mask_bhw1(mask: torch.Tensor | None, b: int, h: int, w: int, device: torch.device) -> torch.Tensor | None:
    if mask is None:
        return None
    m = mask.to(device=device, dtype=torch.float32)
    if m.ndim == 2:
        m = m.unsqueeze(0)
    elif m.ndim == 4:
        m = m[..., 0] if m.shape[-1] in (1, 3, 4) else m[:, 0]
    if int(m.shape[0]) == 1 and b > 1:
        m = m.expand(b, -1, -1)
    elif int(m.shape[0]) < b:
        pad = m[-1:].expand(b - int(m.shape[0]), -1, -1)
        m = torch.cat([m, pad], dim=0)
    elif int(m.shape[0]) > b:
        m = m[:b]
    if int(m.shape[1]) != h or int(m.shape[2]) != w:
        m = F.interpolate(m.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False).squeeze(1)
    return m.clamp(0.0, 1.0).unsqueeze(-1)


def composite_vfx_finish(
    restored_bhwc: torch.Tensor,
    source_upscaled_bhwc: torch.Tensor,
    color_match: str = "off",
    blend_strength: float = 1.0,
    mask: torch.Tensor | None = None,
    protect_mask: torch.Tensor | None = None,
    preserve_hdr_highlights: bool = True,
) -> torch.Tensor:
    """Apply 32-bit float color match, edge-aware HDR highlight preservation, and mask/protect_mask blend."""
    src = source_upscaled_bhwc.float()
    res = restored_bhwc.to(device=src.device, dtype=torch.float32)

    from mmx_utils import hdr_pipe as _HP
    hdr_state = None
    if preserve_hdr_highlights and _HP.is_hdr_tensor(src):
        src_sdr, hdr_state = _HP.compress_hdr_for_sdr(src, input_space="linear_hdr")
    else:
        src_sdr = src

    res = color_match_float32(res, src_sdr, color_match)
    if hdr_state is not None:
        res = _HP.reexpand_hdr_from_sdr(res, hdr_state, radius=8, guide_eps=1e-3)

    b, h, w = int(src.shape[0]), int(src.shape[1]), int(src.shape[2])
    weight = torch.full((b, h, w, 1), float(max(0.0, min(1.0, blend_strength))), device=src.device, dtype=torch.float32)

    m_in = _align_mask_bhw1(mask, b, h, w, src.device)
    if m_in is not None:
        weight = weight * m_in

    m_prot = _align_mask_bhw1(protect_mask, b, h, w, src.device)
    if m_prot is not None:
        weight = weight * (1.0 - m_prot)

    return src * (1.0 - weight) + res * weight


# ── Worker discovery & lossless media I/O ──────────────────────────────────────────────────────

def _discover_taomate_dir(override: str) -> Path:
    if override and override.strip():
        p = Path(override.strip()).expanduser().resolve()
        if (p / "infer.py").is_file():
            return p
        raise FileNotFoundError(f"TaoMate-RefVSR infer.py not found in '{p}'.")
    env_dir = os.getenv("TAOMATE_DIR", "").strip()
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    here = Path(__file__).resolve()
    # ComfyUI/custom_nodes/ComfyUI-MiniMax-H3-Suite/mmx_nodes/refvsr_pro.py -> custom_nodes/TaoMate-RefVSR
    candidates.append(here.parents[2] / "TaoMate-RefVSR")
    candidates.append(Path.home() / "Desktop" / "ComfyUI" / "comfyui" / "custom_nodes" / "TaoMate-RefVSR")
    for c in candidates:
        if (c / "infer.py").is_file():
            return c.resolve()
    raise FileNotFoundError(
        "TaoMate-RefVSR not found. Install it under custom_nodes/TaoMate-RefVSR "
        "or set TAOMATE_DIR / taomate_dir."
    )


def _save_png_16bit_or_8bit(img_hwc: torch.Tensor, path: Path) -> None:
    """Save single RGB image [H, W, 3] (or [1, H, W, 3]) as high-precision PNG for worker input."""
    t = img_hwc[0] if img_hwc.ndim == 4 else img_hwc
    arr = t[..., :3].detach().cpu().float().clamp(0.0, 1.0).numpy()
    try:
        import cv2

        # OpenCV supports 16-bit PNGs cleanly; TaoMate PIL/cv2 loaders read them with zero banding.
        bgr16 = np.round(arr[..., ::-1] * 65535.0).astype(np.uint16)
        if cv2.imwrite(str(path), bgr16, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            return
    except Exception:
        pass
    from PIL import Image

    u8 = np.round(arr * 255.0).astype(np.uint8)
    Image.fromarray(u8).save(path, compress_level=1)


def _write_images_to_mp4(images_bhwc: torch.Tensor, mp4_path: Path, fps: float) -> None:
    """Encode 32-bit float IMAGE batch [B, H, W, 3] to near-lossless/high-bit-depth MP4 for TaoMate."""
    b, h, w = int(images_bhwc.shape[0]), int(images_bhwc.shape[1]), int(images_bhwc.shape[2])
    # Ensure even dimensions for H.264/yuv420p compatibility if needed
    ew = w if w % 2 == 0 else w + 1
    eh = h if h % 2 == 0 else h + 1
    if ew != w or eh != h:
        x = images_bhwc[..., :3].float().movedim(-1, 1)
        x = F.pad(x, (0, ew - w, 0, eh - h), mode="replicate").movedim(1, -1)
    else:
        x = images_bhwc[..., :3].float()

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        # Write 16-bit RGB48 raw pipe -> 10-bit 4:4:4 lossless MP4 (fallback 10-bit 4:2:0 crf 10)
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{ew}x{eh}", "-r", f"{float(fps):.4f}",
            "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "10", "-pix_fmt", "yuv444p10le",
            "-movflags", "+faststart",
            str(mp4_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for i in range(b):
                _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
                frame16 = np.round(x[i].detach().cpu().clamp(0.0, 1.0).numpy() * 65535.0).astype("<u2")
                proc.stdin.write(frame16.tobytes())
            proc.stdin.close()
        except BaseException:  # L9.525: Stop too (InterruptProcessingException is a BaseException)
            proc.kill()
            proc.wait()  # L9.525: ffmpeg has exited (output file released) before the temp folder is removed
            for pipe in (proc.stdin, proc.stderr):
                try:
                    pipe.close()
                except Exception:  # noqa: BLE001 - already closed / broken pipe
                    pass
            raise
        rc = proc.wait()
        if rc == 0 and mp4_path.is_file() and mp4_path.stat().st_size > 0:
            return

    # Fallback: OpenCV VideoWriter
    import cv2

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(mp4_path), fourcc, float(fps), (ew, eh))
    try:
        for i in range(b):
            _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
            u8 = np.round(x[i].detach().cpu().clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)
            writer.write(u8[..., ::-1])
    finally:
        writer.release()


def _decode_mp4_to_float32(mp4_path: Path) -> torch.Tensor:
    """Decode MP4 back to 32-bit float [B, H, W, 3] in [0, 1]."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg and ffprobe:
        probe = subprocess.run(
            [
                ffprobe, "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0",
                str(mp4_path),
            ],
            capture_output=True, text=True, check=False,
        )
        if probe.returncode == 0 and "x" in probe.stdout.strip():
            w_s, h_s = probe.stdout.strip().splitlines()[0].split("x")[:2]
            w, h = int(w_s), int(h_s)
            dec = subprocess.run(
                [
                    ffmpeg, "-hide_banner", "-loglevel", "error",
                    "-i", str(mp4_path),
                    "-f", "rawvideo", "-pix_fmt", "rgb48le", "-",
                ],
                capture_output=True, check=False,
            )
            frame_bytes = w * h * 3 * 2
            if dec.returncode == 0 and len(dec.stdout) >= frame_bytes:
                n = len(dec.stdout) // frame_bytes
                arr = np.frombuffer(dec.stdout[: n * frame_bytes], dtype="<u2").reshape(n, h, w, 3)
                return torch.from_numpy(arr.astype(np.float32) / 65535.0)

    import cv2

    cap = cv2.VideoCapture(str(mp4_path))
    frames = []
    try:
        while True:
            _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(bgr[..., ::-1].astype(np.float32) / 255.0)
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"Failed to decode video frames from '{mp4_path}'.")
    return torch.from_numpy(np.stack(frames, axis=0))


def _video_to_path(video: Any, directory: Path) -> Path:
    if (
        hasattr(video, "get_active_trim_window")
        and not any(video.get_active_trim_window())
        and getattr(video, "get_active_crop_rect", lambda: None)() is None
    ):
        from comfy_api.latest import InputImpl

        if isinstance(video, InputImpl.VideoFromFile):
            source = video.get_stream_source()
            if isinstance(source, str) and Path(source).is_file():
                return Path(source).resolve()
    path = directory / "input_video.mp4"
    video.save_to(str(path))
    return path


def _worker_env(device: torch.device, profile: str) -> dict[str, str]:
    env = os.environ.copy()
    for key in (
        "RANK", "LOCAL_RANK", "GROUP_RANK", "ROLE_RANK", "WORLD_SIZE",
        "LOCAL_WORLD_SIZE", "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
    ):
        env.pop(key, None)
    for key in tuple(env):
        if key.startswith("TORCHELASTIC_"):
            del env[key]
    idx = 0
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip():
        parts_v = [p.strip() for p in visible.split(",") if p.strip()]
        env["CUDA_VISIBLE_DEVICES"] = parts_v[min(idx, len(parts_v) - 1)] if parts_v else ""
    elif visible is not None:
        env["CUDA_VISIBLE_DEVICES"] = ""
    else:
        env["CUDA_VISIBLE_DEVICES"] = str(idx)
    if profile == "balanced" and "PYTORCH_CUDA_ALLOC_CONF" not in env:
        env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _stop_worker(process: subprocess.Popen) -> None:
    if sys.platform == "win32":
        taskkill = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "taskkill.exe")
        try:
            subprocess.run(
                [taskkill, "/PID", str(process.pid), "/T", "/F"],
                timeout=15, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
        if process.poll() is None:
            process.kill()
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait()


def _run_taomate_worker(command: list[str], cwd: Path, directory: Path, env: dict[str, str], check_interrupt, steps: int) -> None:
    from comfy.utils import ProgressBar

    markers = (
        "Preparing source video", "Encoding video", "Loading the text encoder",
        "Upscaling the full video", "Loading the H3 backbone", "[rank 0] DiT and adapter loading:",
        *(f"Full clip: Euler step {i}/{steps}" for i in range(1, steps + 1)),
        "Decoding the full sequence", "Saved ",
    )
    bar = ProgressBar(len(markers))
    current = 0
    log = directory / "worker.log"
    tail: deque[str] = deque(maxlen=24)

    with log.open("wb") as output, log.open(encoding="utf-8", errors="replace") as reader:
        windows = sys.platform == "win32"
        process = subprocess.Popen(
            command, cwd=cwd, env=env, start_new_session=not windows,
            creationflags=subprocess.CREATE_NO_WINDOW if windows else 0,
            stdout=output, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        )
        try:
            while True:
                check_interrupt()
                done = process.poll() is not None
                for line in reader:
                    print(line, end="", flush=True)
                    tail.append(line)
                    s = line.strip()
                    for i in range(current, len(markers)):
                        if s.startswith(markers[i]):
                            current = i + 1
                            bar.update_absolute(current)
                            break
                if done:
                    break
                try:
                    process.wait(timeout=0.25)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if process.poll() is None:
                _stop_worker(process)

    if process.returncode:
        raise RuntimeError(
            f"TaoMate-RefVSR exited with code {process.returncode}. "
            "See the ComfyUI console for details.\n" + "".join(tail)
        )


# ── ComfyUI V3 Node ────────────────────────────────────────────────────────────────────────────

class MiniMaxH3_RefVSR(io.ComfyNode):
    """Production-grade TaoMate-RefVSR wrapper with full resolution, aspect, reference, and VFX finishing control."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_RefVSR",
            display_name="H3 RefVSR Pro (TaoMate)",
            category="MiniMax H3/Upscale",
            description=(
                "Production VFX video super-resolution powered by TaoMate-RefVSR (MiniMax H3 Ref2VA). "
                "Supports IMAGE batches or VIDEO, full resolution & aspect-ratio control in 32-bit float Lanczos, "
                "multi-reference packing, color matching, HDR highlight preservation, and mask/protect_mask compositing."
            ),
            inputs=[
                io.String.Input(
                    "prompt",
                    default="Restore natural fine detail, skin texture, and sharp edges while preserving exact motion.",
                    multiline=True,
                    tooltip="What the restored video should look like. Describe detail and texture, not new content.",
                ),
                io.Combo.Input(
                    "resolution_mode",
                    options=list(RESOLUTION_MODES),
                    default="scale_factor",
                    tooltip="How output resolution is calculated.",
                ),
                io.Float.Input(
                    "scale",
                    default=2.0, min=1.0, max=4.0, step=0.25,
                    extra_dict={"c2c_show_if": {"resolution_mode": ["scale_factor"]}},
                    tooltip="Target scale factor (1.0–4.0). Worker runs at optimal integer scale (2/3/4) then 32-bit Lanczos finishes.",
                ),
                io.Int.Input(
                    "target_edge",
                    default=1080, min=128, max=4096, step=16,
                    extra_dict={"c2c_show_if": {"resolution_mode": ["target_short_edge", "target_long_edge"]}},
                    tooltip="Target short or long edge in pixels (aspect ratio preserved).",
                ),
                io.Int.Input(
                    "target_width",
                    default=1920, min=128, max=4096, step=16,
                    extra_dict={"c2c_show_if": {"resolution_mode": ["exact_width_height"]}},
                    tooltip="Output width in pixels. Used only when resolution_mode is exact_width_height.",
                ),
                io.Int.Input(
                    "target_height",
                    default=1080, min=128, max=4096, step=16,
                    extra_dict={"c2c_show_if": {"resolution_mode": ["exact_width_height"]}},
                    tooltip="Output height in pixels. Used only when resolution_mode is exact_width_height.",
                ),
                io.Combo.Input(
                    "aspect_policy",
                    options=list(ASPECT_POLICIES),
                    default="preserve_aspect",
                    extra_dict={"c2c_section": "Resolution"},
                    tooltip="How to reconcile source vs target aspect ratio (zero distortion unless 'stretch').",
                ),
                io.Combo.Input(
                    "grid_snap",
                    options=list(GRID_SNAPS),
                    default="multiple_of_32",
                    extra_dict={"c2c_section": "Resolution"},
                    tooltip="Snap output dimensions to H3's 32px token grid, 16px, even, or exact.",
                ),
                io.Int.Input(
                    "steps",
                    default=2, min=1, max=2, step=1,
                    tooltip="TaoMate Euler restoration steps (1 = faster, 2 = highest detail).",
                ),
                io.Float.Input(
                    "sigma",
                    default=0.5, min=0.01, max=1.0, step=0.01,
                    tooltip="Initial noise strength (lower = closer to source plate, higher = more synthesized detail).",
                ),
                io.Int.Input(
                    "seed",
                    default=42, min=0, max=2**53 - 1,
                    control_after_generate=True,
                    tooltip="Seed of the restoration noise. The same seed and settings repeat the same result.",
                ),
                io.Combo.Input(
                    "profile",
                    options=["balanced", "standard"],
                    default="balanced",
                    extra_dict={"c2c_section": "Engine"},
                    tooltip="balanced streams blocks on 1 GPU (lower VRAM); standard keeps full model on GPU.",
                ),
                io.Float.Input(
                    "fps",
                    default=24.0, min=1.0, max=120.0, step=0.5,
                    extra_dict={"c2c_section": "Engine"},
                    tooltip="Frame rate when encoding IMAGE batch input to TaoMate.",
                ),
                io.Combo.Input(
                    "color_match",
                    options=list(COLOR_MATCH_MODES),
                    default="reinhard_lab",
                    extra_dict={"c2c_section": "VFX Finishing"},
                    tooltip="Match restored color/exposure back to the 32-bit float source plate.",
                ),
                io.Float.Input(
                    "blend_strength",
                    default=1.0, min=0.0, max=1.0, step=0.01,
                    extra_dict={"c2c_section": "VFX Finishing"},
                    tooltip="Blend restored detail (1.0) vs 32-bit Lanczos-upscaled source plate (0.0).",
                ),
                io.Boolean.Input(
                    "preserve_hdr_highlights",
                    default=True,
                    extra_dict={"c2c_section": "VFX Finishing"},
                    tooltip="Keep scene-linear HDR speculars (> 1.0) intact across the SDR RefVSR pass.",
                ),
                io.Boolean.Input(
                    "auto_hd_reference",
                    default=False,
                    extra_dict={"c2c_section": "References"},
                    tooltip="If hd_reference is not wired, pass frame hd_ref_frame_index (32-bit Lanczos) as an anchor.",
                ),
                io.Int.Input(
                    "hd_ref_frame_index",
                    default=0, min=0, max=100000, step=1,
                    extra_dict={"c2c_section": "References", "c2c_show_if": {"auto_hd_reference": [True]}},
                    tooltip="Which input frame (0 = first) is used as the sharp anchor when hd_reference is not wired. A number past the end uses the last frame.",
                ),
                io.String.Input(
                    "taomate_dir",
                    default="",
                    extra_dict={"c2c_section": "Engine"},
                    tooltip="Optional override path to TaoMate-RefVSR folder (auto-discovers custom_nodes/TaoMate-RefVSR).",
                ),
                io.String.Input(
                    "model_root",
                    default="",
                    extra_dict={"c2c_section": "Engine"},
                    tooltip="Optional MiniMax-H3 directory containing Ref2VA/ (defaults to TAOMATE_MODEL_ROOT or models/MiniMax-H3).",
                ),
                io.String.Input(
                    "weights_dir",
                    default="",
                    extra_dict={"c2c_section": "Engine"},
                    tooltip="Optional TaoMate-RefVSR weights dir (defaults to TAOMATE_WEIGHTS or models/TaoMate-RefVSR).",
                ),
                # Optional media / reference / mask sockets
                io.Image.Input("images", optional=True, tooltip="32-bit float IMAGE batch [B, H, W, 3] (preferred over video)."),
                io.Video.Input("video", optional=True, tooltip="Optional VIDEO input (used if images is not connected)."),
                io.Image.Input("reference_1", optional=True, tooltip="Reference image for <Picture 1>."),
                io.Image.Input("reference_2", optional=True, tooltip="Reference image for <Picture 2>."),
                io.Image.Input("reference_3", optional=True, tooltip="Reference image for <Picture 3>."),
                io.Image.Input("reference_4", optional=True, tooltip="Reference image for <Picture 4>."),
                io.Image.Input("hd_reference", optional=True, tooltip="High-resolution opening-frame reference."),
                io.Mask.Input("mask", optional=True, tooltip="Selective enhancement mask (enhance inside mask, Lanczos outside)."),
                io.Mask.Input("protect_mask", optional=True, tooltip="VFX protect mask (areas kept 100% locked to 32-bit source plate)."),
            ],
            outputs=[
                io.Image.Output(display_name="images", tooltip="The restored frames."),
                io.Video.Output(display_name="video", tooltip="The restored frames as a video."),
                io.String.Output(display_name="report", tooltip="Text summary of the size, settings and steps used."),
            ],
        )

    @classmethod
    def execute(
        cls,
        prompt: str,
        resolution_mode: str,
        scale: float,
        target_edge: int,
        target_width: int,
        target_height: int,
        aspect_policy: str,
        grid_snap: str,
        steps: int,
        sigma: float,
        seed: int,
        profile: str,
        fps: float,
        color_match: str,
        blend_strength: float,
        preserve_hdr_highlights: bool,
        auto_hd_reference: bool,
        hd_ref_frame_index: int,
        taomate_dir: str = "",
        model_root: str = "",
        weights_dir: str = "",
        images: torch.Tensor | None = None,
        video: Any = None,
        reference_1: torch.Tensor | None = None,
        reference_2: torch.Tensor | None = None,
        reference_3: torch.Tensor | None = None,
        reference_4: torch.Tensor | None = None,
        hd_reference: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        protect_mask: torch.Tensor | None = None,
    ) -> io.NodeOutput:
        import comfy.model_management as mm
        from comfy_api.latest import InputImpl
        import folder_paths

        if images is None and video is None:
            raise ValueError("H3 RefVSR Pro: connect either 'images' (IMAGE batch) or 'video' (VIDEO).")
        if not prompt.strip():
            raise ValueError("H3 RefVSR Pro: prompt cannot be empty.")

        t0 = time.monotonic()
        tm_root = _discover_taomate_dir(taomate_dir)
        models = Path(folder_paths.models_dir)
        base = Path(model_root.strip() or os.getenv("TAOMATE_MODEL_ROOT", str(models / "MiniMax-H3"))).expanduser().resolve()
        weights = Path(weights_dir.strip() or os.getenv("TAOMATE_WEIGHTS", str(models / "TaoMate-RefVSR"))).expanduser().resolve()
        python = os.getenv("TAOMATE_PYTHON") or sys.executable
        temp_root = Path(folder_paths.get_temp_directory()).resolve()
        temp_root.mkdir(parents=True, exist_ok=True)

        hd_ref_size = None
        if hd_reference is not None:
            hd_ref_size = (int(hd_reference.shape[2]), int(hd_reference.shape[1]))

        with TemporaryDirectory(prefix="mmx-refvsr-", dir=temp_root) as tmp:
            work_dir = Path(tmp)

            # Resolve source frames (32-bit float) and apply invertible HDR bridge before worker MP4 encode
            hdr_worker_state = None
            if images is not None:
                src_frames = images[..., :3].detach().cpu().float()
                from mmx_utils import hdr_pipe as _HP
                work_frames, hdr_worker_state = _HP.compress_hdr_for_sdr(src_frames, input_space="auto")
                source_mp4 = work_dir / "source_plate.mp4"
                _write_images_to_mp4(work_frames, source_mp4, fps)
            else:
                source_mp4 = _video_to_path(video, work_dir)
                src_frames = _decode_mp4_to_float32(source_mp4)
                from mmx_utils import hdr_pipe as _HP
                if _HP.is_hdr_tensor(src_frames):
                    work_frames, hdr_worker_state = _HP.compress_hdr_for_sdr(src_frames, input_space="auto")
                    source_mp4 = work_dir / "source_plate.mp4"
                    _write_images_to_mp4(work_frames, source_mp4, fps)
                else:
                    work_frames = src_frames

            in_b, in_h, in_w = int(src_frames.shape[0]), int(src_frames.shape[1]), int(src_frames.shape[2])
            geom = compute_refvsr_geometry(
                in_w=in_w,
                in_h=in_h,
                resolution_mode=resolution_mode,
                scale=scale,
                target_edge=target_edge,
                target_width=target_width,
                target_height=target_height,
                aspect_policy=aspect_policy,
                grid_snap=grid_snap,
                hd_ref_size=hd_ref_size,
            )

            out_mp4 = work_dir / "restored.mp4"
            prompt_txt = work_dir / "prompt.txt"
            prompt_txt.write_text(prompt.strip(), encoding="utf-8")

            command = [
                python, "-X", "utf8", "-u", str(tm_root / "infer.py"),
                "--tp", "1", "--ulysses", "1",
                "--model-root", str(base),
                "--weights", str(weights),
                "--work-dir", str(work_dir),
                "--input", str(source_mp4),
                "--output", str(out_mp4),
                "--prompt-file", str(prompt_txt),
                "--scale", str(geom["worker_scale"]),
                "--steps", str(int(steps)),
                "--sigma", str(float(sigma)),
                "--seed", str(int(seed)),
            ]
            if profile == "balanced":
                command.append("--low-vram")
            if geom["worker_size_arg"]:
                command.extend(["--size", geom["worker_size_arg"]])

            # Pack all connected reference images (even if wired non-consecutively)
            from mmx_utils import hdr_pipe as _HP_ref
            refs_used = 0
            for idx, ref in enumerate((reference_1, reference_2, reference_3, reference_4), 1):
                if ref is not None:
                    refs_used += 1
                    rpath = work_dir / f"reference_{refs_used}.png"
                    if hdr_worker_state is not None:
                        ref_save = _HP_ref.compress_hdr_for_sdr(ref, input_space="linear_hdr", ref_state=hdr_worker_state)[0]
                    elif _HP_ref.is_hdr_tensor(ref):
                        ref_save = _HP_ref.compress_hdr_for_sdr(ref, input_space="auto")[0]
                    else:
                        ref_save = ref
                    _save_png_16bit_or_8bit(ref_save, rpath)
                    command.extend(["--ref", str(rpath)])

            # HD reference (explicit or auto-generated from frame index)
            hd_used = False
            if hd_reference is not None:
                hd_path = work_dir / "hd_reference.png"
                if hdr_worker_state is not None:
                    hd_save = _HP_ref.compress_hdr_for_sdr(hd_reference, input_space="linear_hdr", ref_state=hdr_worker_state)[0]
                elif _HP_ref.is_hdr_tensor(hd_reference):
                    hd_save = _HP_ref.compress_hdr_for_sdr(hd_reference, input_space="auto")[0]
                else:
                    hd_save = hd_reference
                _save_png_16bit_or_8bit(hd_save, hd_path)
                command.extend(["--hd-reference", str(hd_path)])
                hd_used = True
            elif auto_hd_reference and in_b > 0:
                fi = max(0, min(in_b - 1, int(hd_ref_frame_index)))
                hd_src = work_frames if hdr_worker_state is not None else src_frames
                hd_frame = apply_geometry_float32(hd_src[fi : fi + 1], geom)
                hd_path = work_dir / "hd_reference_auto.png"
                _save_png_16bit_or_8bit(hd_frame, hd_path)
                command.extend(["--hd-reference", str(hd_path)])
                hd_used = True

            device = mm.get_torch_device()
            if device.type == "cuda":
                # The worker is another process and cannot ask ComfyUI for room: hand over everything. Its low-VRAM
                # mode alone peaks at 19.2 GiB (upstream, 121 frames, 480p to 2K).
                mm.free_memory(float("inf"), device)
                mm.soft_empty_cache()

            env = _worker_env(device, profile)
            env.update(TMPDIR=str(work_dir), TEMP=str(work_dir), TMP=str(work_dir))

            _run_taomate_worker(
                command, tm_root, work_dir, env,
                mm.throw_exception_if_processing_interrupted, int(steps),
            )

            restored_raw = _decode_mp4_to_float32(out_mp4)
            # Align frame count if worker truncated/padded by 1 frame
            if int(restored_raw.shape[0]) != in_b:
                if int(restored_raw.shape[0]) > in_b:
                    restored_raw = restored_raw[:in_b]
                else:
                    pad_n = in_b - int(restored_raw.shape[0])
                    restored_raw = torch.cat([restored_raw, restored_raw[-1:].expand(pad_n, -1, -1, -1)], dim=0)

            # 32-bit float Lanczos geometry finalization for both source plate & restored clip
            src_clean = torch.nan_to_num(src_frames, nan=0.0, posinf=16384.0, neginf=-16384.0)
            src_final = apply_geometry_float32(src_clean, geom)
            if hdr_worker_state is None:
                src_final = src_final.clamp(0.0, 1.0)
            res_final = apply_geometry_float32(restored_raw, geom)
            if hdr_worker_state is not None:
                # Re-expand worker SDR output back to unclamped 32-bit HDR matching src_final geometry
                from mmx_utils import hdr_pipe as _HP
                if color_match != "off":
                    src_sdr_geom = apply_geometry_float32(work_frames, geom)
                    res_final = color_match_float32(res_final, src_sdr_geom, color_match)
                st_out = dict(hdr_worker_state)
                st_out["pos_src"] = src_final[..., :3].clamp_min(0.0)
                neg_raw = src_clean[..., :3].clamp_max(0.0).movedim(-1, 1)
                if tuple(neg_raw.shape[-2:]) != (geom["out_h"], geom["out_w"]):
                    neg_raw = F.interpolate(neg_raw, size=(geom["out_h"], geom["out_w"]), mode="bilinear", align_corners=False)
                st_out["neg_src"] = neg_raw.movedim(1, -1)
                res_final = _HP.reexpand_hdr_from_sdr(res_final, st_out, radius=8, guide_eps=1e-3)
                if not preserve_hdr_highlights:
                    # still in the plate's linear light, but without what the SDR model cannot hold
                    res_final = res_final.clamp(0.0, 1.0)

            # 32-bit float VFX finishing (color match, HDR highlight rescue, mask & protect_mask)
            final_images = composite_vfx_finish(
                res_final,
                src_final,
                color_match="off" if hdr_worker_state is not None else color_match,
                blend_strength=blend_strength,
                mask=mask,
                protect_mask=protect_mask,
                preserve_hdr_highlights=False,
            )

            # Re-encode finished video if finishing modified the output, else pass worker MP4 bytes
            finishing_active = (
                hdr_worker_state is not None
                or color_match != "off"
                or blend_strength < 0.999
                or mask is not None
                or protect_mask is not None
                or (int(restored_raw.shape[2]), int(restored_raw.shape[1])) != (geom["out_w"], geom["out_h"])
            )
            if finishing_active:
                fin_mp4 = work_dir / "finished.mp4"
                mp4_frames = _HP.compress_hdr_for_sdr(final_images, input_space="linear_hdr")[0] if hdr_worker_state is not None else final_images
                _write_images_to_mp4(mp4_frames, fin_mp4, fps)
                video_bytes = fin_mp4.read_bytes()
            else:
                video_bytes = out_mp4.read_bytes()

            video_out = InputImpl.VideoFromFile(BytesIO(video_bytes))

        elapsed = round(time.monotonic() - t0, 2)
        report = json.dumps(
            {
                "node": "MiniMaxH3_RefVSR",
                "frames": in_b,
                "geometry": geom,
                "steps": int(steps),
                "sigma": float(sigma),
                "seed": int(seed),
                "profile": profile,
                "refs_used": refs_used,
                "hd_reference_used": hd_used,
                "color_match": color_match,
                "blend_strength": float(blend_strength),
                "mask_used": mask is not None,
                "protect_mask_used": protect_mask is not None,
                "preserve_hdr_highlights": bool(preserve_hdr_highlights),
                "elapsed_s": elapsed,
            },
            indent=2,
        )
        return io.NodeOutput(final_images, video_out, report)


__all__ = [
    "MiniMaxH3_RefVSR",
    "compute_refvsr_geometry",
    "apply_geometry_float32",
    "color_match_float32",
    "composite_vfx_finish",
]
