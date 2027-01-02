# Colour-space utilities for plate fidelity (linear sRGB + Oklab).
#
# Oklab matrices and pipeline from Björn Ottosson:
#   https://bottosson.github.io/posts/oklab/
#   (public domain / MIT — no licence restriction on the published reference code)
#
# sRGB EOTF: IEC 61966-2-1 piecewise functions.

from __future__ import annotations

import torch

# Linear sRGB ↔ LMS (Oklab step 1)
_M1 = torch.tensor(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=torch.float32,
)
_M2 = torch.tensor(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=torch.float32,
)
_M1_INV = torch.tensor(
    [
        [4.0767416621, -3.3077115913, 0.2309699292],
        [-1.2684380046, 2.6097574011, -0.3413193965],
        [-0.0041960863, -0.7034186147, 1.7076147010],
    ],
    dtype=torch.float32,
)
_M2_INV = torch.tensor(
    [
        [0.9999999985, 0.3963377922, 0.2158037573],
        [1.0000000089, -0.1055613423, -0.0638541758],
        [1.0000000547, -0.0894841821, -1.2914855480],
    ],
    dtype=torch.float32,
)

_SRGB_BREAK = 0.04045
_SRGB_LINEAR_BREAK = 0.0031308


# A resize or sharpen with a ringing kernel leaves SDR frames a little outside 0..1 near hard edges: Lanczos and cubic
# reach about -0.2 .. 1.2. Anything past these limits is light, not ringing.
_RING_LO, _RING_HI = -0.25, 1.25
_FAR_SHARE, _NEAR_SHARE = 1e-5, 0.05


def holds_light(total: int, near: int, far: int) -> bool:
    """The one rule for "is this HDR": near = pixels just outside 0..1, far = beyond any resize overshoot, of total."""
    return far >= max(2, _FAR_SHARE * total) or (total > 0 and near >= _NEAR_SHARE * total)


def is_scene_linear(*images: torch.Tensor | None) -> bool:
    """Do these clips hold scene-linear HDR (True) or display-referred 0..1 frames with, at most, resize overshoot?

    One decision for everything passed in, from a SHARE of the pixels: call it once per clip. True when at least
    0.001 % of the pixels (and at least 2) lie beyond any resize overshoot, or 5 % lie outside 0..1 at all. A single
    pixel at 1.02 must not switch the colour maths of a clip."""
    total = far = near = 0
    for img in images:
        if img is None or (torch.is_tensor(img) and (not img.is_floating_point() or img.numel() == 0)):
            continue
        for frame in (img if img.ndim > 3 else img[None]):
            rgb = frame[..., :3]
            if float(rgb.max()) <= 1.01 and float(rgb.min()) >= -1e-3:
                total += int(rgb.shape[0]) * int(rgb.shape[1])
                continue
            hi, lo = rgb.amax(dim=-1), rgb.amin(dim=-1)
            total += hi.numel()
            near += int(((hi > 1.01) | (lo < -1e-3)).sum())
            far += int(((hi > _RING_HI) | (lo < _RING_LO)).sum())
    return holds_light(total, near, far)


def limit_new_values(new: torch.Tensor, old: torch.Tensor) -> torch.Tensor:
    """Clamp an edit of display-referred frames to 0..1 without cutting light that was already there: a pixel that was
    outside 0..1 before the edit may keep its old value. For 0..1 input this is clamp(0, 1), bit for bit."""
    return torch.minimum(torch.maximum(new, old.clamp(max=0.0)), old.clamp(min=1.0))


def _device_dtype(t: torch.Tensor) -> tuple[torch.device, torch.dtype]:
    return t.device, t.dtype


def _matrix_on_device(m: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return m.to(device=device, dtype=dtype)


def _sign_cbrt(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.abs(x).pow(1.0 / 3.0)


def srgb_to_linear(rgb: torch.Tensor) -> torch.Tensor:
    """sRGB-encoded [...,3] → linear light. Sign-preserving & unclamped (values <0 and >1 survive without NaN)."""
    x = rgb.float()
    ax = torch.abs(x)
    pos = torch.where(
        ax <= _SRGB_BREAK,
        ax / 12.92,
        ((ax + 0.055) / 1.055).pow(2.4),
    )
    return torch.sign(x) * pos


def linear_to_srgb(linear: torch.Tensor) -> torch.Tensor:
    """Linear light [...,3] → sRGB-encoded.

    Values above 1.0 use the standard high segment (no clamp).
    Negative linear values use a sign-preserving extension of the EOTF so HDR
    round-trips stay invertible without silently discarding sub-black data.
    """
    x = linear.float()
    sign = torch.sign(x)
    ax = torch.abs(x)
    pos = torch.where(
        ax <= _SRGB_LINEAR_BREAK,
        ax * 12.92,
        1.055 * ax.pow(1.0 / 2.4) - 0.055,
    )
    return sign * pos


def linear_srgb_to_oklab(linear: torch.Tensor) -> torch.Tensor:
    """Linear sRGB [...,3] → Oklab [...,3] (L, a, b)."""
    dev, _ = _device_dtype(linear)
    m1 = _matrix_on_device(_M1, dev, torch.float32)
    m2 = _matrix_on_device(_M2, dev, torch.float32)
    lms = torch.matmul(linear.float(), m1.T)
    lms_c = _sign_cbrt(lms)
    return torch.matmul(lms_c, m2.T)


def oklab_to_linear_srgb(oklab: torch.Tensor) -> torch.Tensor:
    """Oklab [...,3] → linear sRGB [...,3]."""
    dev, _ = _device_dtype(oklab)
    m2_inv = _matrix_on_device(_M2_INV, dev, torch.float32)
    m1_inv = _matrix_on_device(_M1_INV, dev, torch.float32)
    lms_c = torch.matmul(oklab.float(), m2_inv.T)
    lms = lms_c ** 3
    return torch.matmul(lms, m1_inv.T)


def linear_luma(linear_rgb: torch.Tensor) -> torch.Tensor:
    """Rec.709 luma from linear RGB [...,3] → [...]."""
    r, g, b = linear_rgb[..., 0], linear_rgb[..., 1], linear_rgb[..., 2]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b
