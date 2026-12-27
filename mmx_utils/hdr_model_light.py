"""Model-light join: the HDR draft gives light AND colour wherever the SDR plate is close to clipping; the plate gives the
picture everywhere else. No invented radiance, no per-colour masks."""
import torch
import torch.nn.functional as F
from . import hdr_math as HM

_E = 2e-3


def _blur(x, sigma):
    """Gaussian blur of [B,C,H,W]; large sigmas run on a smaller copy (a wide blur has no fine detail to lose)."""
    h, w = x.shape[-2:]
    k = 1
    while sigma / (k * 2) >= 4.0 and min(h, w) // (k * 2) >= 16:
        k *= 2
    y = F.interpolate(x, size=(max(1, h // k), max(1, w // k)), mode="area") if k > 1 else x
    s = sigma / k
    r = min(max(1, int(3 * s + 0.5)), min(y.shape[-2:]) - 1)
    g = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / s) ** 2)
    g = g / g.sum()
    c = y.shape[1]
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="replicate"), g.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), g.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
    return F.interpolate(y, size=(h, w), mode="bicubic", align_corners=False) if k > 1 else y


def _smooth(t):
    t = t.clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def deband(s, passes=(12.0, 6.0, 3.0), half=0.5 / 255.0):
    """Remove 8-bit steps from [B,3,H,W] sRGB code: a wide blur, held inside the range the 8-bit value stands for
    (+-half a code), only where the picture is smooth. Wider bands than a small window can see are covered."""
    x = s
    for sig in passes:
        b = _blur(x, sig)
        flat = _smooth((4.5 / 255.0 - _blur((s - b).abs().amax(1, keepdim=True), sig / 2)) / (2.5 / 255.0))
        x = s + ((x + (b - x) * flat) - s).clamp(-half, half)
    b = _blur(x, 1.5)                                  # rounds the corners left by the half-code limit
    flat = _smooth((2.5 / 255.0 - _blur((x - b).abs().amax(1, keepdim=True), 1.5)) / (1.5 / 255.0))
    return s + (x + (b - x) * flat - s).clamp(-1.4 * half, 1.4 * half)


def is_8bit(s):
    v = s.reshape(-1)[:: max(1, s.numel() // 65536)] * 255.0
    return float((v - v.round()).abs().max()) < 0.02


def model_light_join(draft_lin, base_srgb, clip_start=0.72, clip_end=0.94, headroom_stops=0.0):
    """[B,H,W,3] linear draft (any size) + [B,H,W,3] sRGB plate -> (linear HDR at plate size, report)."""
    P = torch.nan_to_num(base_srgb[..., :3].float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1).permute(0, 3, 1, 2)
    D = torch.nan_to_num(draft_lin[..., :3].float().to(P.device), nan=0.0, posinf=16384.0, neginf=0.0).clamp_min(0)
    D = D.permute(0, 3, 1, 2)
    h, w = P.shape[-2:]
    scale = (h * w / float(D.shape[-2] * D.shape[-1])) ** 0.5
    if D.shape[-2:] != (h, w):
        D = F.interpolate(D, size=(h, w), mode="bilinear", align_corners=False)
    eight = is_8bit(P)
    S = deband(P) if eight else P
    lin = HM.srgb_to_linear
    lp, ld = torch.log2(lin(S) + _E), torch.log2(D + _E)
    near = min(h, w)
    # how far the plate can be trusted: 1 = well exposed, 0 = a channel is at or close to the clip level
    mx = P.amax(1, keepdim=True)
    soft = max(1.5, near / 256.0)
    mx = _blur(mx, soft) + (0.5 * _blur((mx - _blur(mx, soft)).abs(), soft))   # no plate noise in the blend mask
    trust = 1.0 - _smooth((mx - clip_start) / (clip_end - clip_start))
    lum = lambda x: (x * x.new_tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)).sum(1, keepdim=True)
    diff = lp - ld
    m = trust * _smooth((lum(lin(P)) - 0.004) / 0.02) + 1e-5
    acc = num = 0.0
    for sig, k in ((near / 24.0, 1.0), (near / 6.0, 0.05), (near / 2.0, 0.002)):   # near pixels first, far ones only as a fallback
        num = num + k * _blur(diff * m, sig)
        acc = acc + k * _blur(m, sig)
    corr = num / acc.clamp_min(1e-7)
    # exposure follows the neighbourhood; colour balance is one small value for the frame, so the draft keeps its hues
    base = corr.mean(1, keepdim=True)
    w = m * trust
    tint = ((diff - diff.mean(1, keepdim=True)) * w).sum((2, 3), keepdim=True) / w.sum((2, 3), keepdim=True).clamp_min(1e-3)
    corr = base.clamp(-1.5, 1.5) + tint.clamp(-0.2, 0.2)
    ld = ld + corr
    # a draft smaller than the plate is soft: add the plate's fine texture, from channels that still carry some; the
    # same change on R, G and B, so no colour shift. At equal size the draft has its own texture.
    add = min(1.0, max(0.0, scale - 1.1) / 0.4)
    if add > 0:
        alive = _smooth((0.92 - P) / 0.10) * _smooth((P - 0.06) / 0.10)
        r = max(1.0, 0.8 * scale)
        tex = ((lp - _blur(lp, r)) - (ld - _blur(ld, r))) * alive
        ld = ld + add * (tex.sum(1, keepdim=True) / alive.sum(1, keepdim=True).clamp_min(1.0)).clamp(-0.5, 0.5)
    t = trust.clamp(0, 1)
    ld = ld + float(headroom_stops) * (1.0 - t)           # creative extra light, only where the plate is near clipping
    out = (torch.exp2(lp * t + ld * (1 - t)) - _E).clamp_min(0.0).permute(0, 2, 3, 1).contiguous()
    return out, "model-light join: %.1f%% of the picture takes light and colour from the draft, peak %.2fx, plate %s" % (
        100 * float((t < 0.5).float().mean()), float(out.max()), "8-bit (steps smoothed)" if eight else "more than 8-bit")
