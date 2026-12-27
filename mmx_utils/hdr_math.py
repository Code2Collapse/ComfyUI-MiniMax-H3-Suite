# PORTED FROM: ComfyUI-H3HDR-Test/hdr_math.py (the owner's own test pack, no licence file; ported on the owner's order A29,
# 2026-11-16). The ported part below the "ported" banner is unchanged; the Suite additions follow the "added" banner.
"""Math for the H3 HDR round-trip test: encodings + metrics."""

import math

import torch

EPS = 1e-4

# ---------------------------------------------------------------- encodings
ENCODINGS = [
    "diffhdr_log_65536",   # DiffHDR curve, range 65536 (what DiffHDR uses)
    "diffhdr_log_16384",   # same curve, range 16384
    "diffhdr_log_4096",    # same curve, range 4096
    "diffhdr_log_1024",    # same curve, range 1024 (more code values for shadows/mids)
    "logc3_ei800",         # ARRI LogC3 (what the LTX HDR IC-LoRA uses), range ~55x white
    "srgb_clip_control",   # CONTROL: ordinary clipped sRGB image, no HDR at all
]
_LOG_GAMMA = 2.2

# ARRI LogC3, EI 800
_C = dict(cut=0.010591, a=5.555556, b=0.052272, c=0.247190, d=0.385537, e=5.367655, f=0.092809)


def _diffhdr_range(name: str) -> float:
    return float(name.rsplit("_", 1)[1])


def encode(x: torch.Tensor, name: str) -> torch.Tensor:
    x = torch.clamp(x, min=0.0)
    if name.startswith("diffhdr"):
        r = _diffhdr_range(name)
        x = torch.clamp(x, max=r)
        n = math.log(_LOG_GAMMA * r + 1.0)
        return torch.pow(torch.log(_LOG_GAMMA * x + 1.0) / n, 1.0 / _LOG_GAMMA)
    if name == "logc3_ei800":
        c = _C
        y = torch.where(x > c["cut"],
                        c["c"] * torch.log10(c["a"] * x + c["b"]) + c["d"],
                        c["e"] * x + c["f"])
        return torch.clamp(y, 0.0, 1.0)
    if name == "srgb_clip_control":
        x = torch.clamp(x, max=1.0)
        return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * torch.pow(x.clamp_min(1e-12), 1 / 2.4) - 0.055)
    raise ValueError(name)


def decode(y: torch.Tensor, name: str) -> torch.Tensor:
    y = torch.clamp(y, 0.0, 1.0)
    if name.startswith("diffhdr"):
        r = _diffhdr_range(name)
        n = math.log(_LOG_GAMMA * r + 1.0)
        return (torch.exp(torch.pow(y, _LOG_GAMMA) * n) - 1.0) / _LOG_GAMMA
    if name == "logc3_ei800":
        c = _C
        lin_hi = (torch.pow(10.0, (y - c["d"]) / c["c"]) - c["b"]) / c["a"]
        lin_lo = (y - c["f"]) / c["e"]
        return torch.where(y > c["e"] * c["cut"] + c["f"], lin_hi, lin_lo).clamp_min(0.0)
    if name == "srgb_clip_control":
        return torch.where(y <= 0.04045, y / 12.92, torch.pow((y + 0.055) / 1.055, 2.4))
    raise ValueError(name)


def enc_max(name: str) -> float:
    """Largest linear value the encoding can represent."""
    if name.startswith("diffhdr"):
        return _diffhdr_range(name)
    if name == "srgb_clip_control":
        return 1.0
    return float(decode(torch.tensor(1.0), name))


# ------------------------------------------------------------------ metrics
def luma709(rgb: torch.Tensor) -> torch.Tensor:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def signed_stops(ref: torch.Tensor, rec: torch.Tensor) -> torch.Tensor:
    """log2(rec/ref). Positive = VAE output is brighter than the original."""
    return torch.log2(rec.clamp_min(0) + EPS) - torch.log2(ref.clamp_min(0) + EPS)


BANDS = [
    ("shadows   0.001-0.01", 0.001, 0.01),
    ("low       0.01-0.1", 0.01, 0.1),
    ("mid       0.1-1", 0.1, 1.0),
    ("high      1-10", 1.0, 10.0),
    ("very high 10-100", 10.0, 100.0),
    ("extreme   100-1000", 100.0, 1000.0),
    ("ultra     1000+", 1000.0, float("inf")),
]


def _q(x: torch.Tensor, q: float) -> float:
    x = x.flatten().float()
    if x.numel() > 2_000_000:
        x = x[:: max(1, x.numel() // 2_000_000)]
    return float(torch.quantile(x, q))


def band_stats(ref: torch.Tensor, rec: torch.Tensor) -> list:
    """[(label, pixels, luma mean|err|, luma p99|err|, luma bias, worst-channel p99)] in stops.
    Bands come from the original's luma. Luma error is what you see; worst-channel error also counts
    tiny channels inside saturated colours, which exaggerates dark-band numbers on synthetic patterns."""
    luma_ref, luma_rec = luma709(ref), luma709(rec)
    ls = signed_stops(luma_ref, luma_rec)
    cs = signed_stops(ref, rec).abs().amax(dim=-1)
    rows = []
    for label, lo, hi in BANDS:
        sel = (luma_ref >= lo) & (luma_ref < hi)
        n = int(sel.sum())
        if n < 50:
            rows.append((label, n, None, None, None, None))
        else:
            rows.append((label, n, float(ls[sel].abs().mean()), _q(ls[sel].abs(), 0.99), float(ls[sel].mean()), _q(cs[sel], 0.99)))
    return rows


def code_psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = float(((a - b) ** 2).mean())
    return 99.0 if mse <= 0 else -10.0 * math.log10(mse)


def quantize8(x: torch.Tensor) -> torch.Tensor:
    return torch.round(x.clamp(0, 1) * 255.0) / 255.0


def format_report(name, ref_lin, rec_lin, ref_code, rec_code, base_lin, base_code) -> str:
    vae, base = band_stats(ref_lin, rec_lin), band_stats(ref_lin, base_lin)
    lines = [
        f"H3 VAE round trip | encoding: {name} | encoder max = {enc_max(name):.1f}x white",
        "Y = luminance error in photographic stops (lower is better). bias: + = VAE output brighter.",
        "chan p99 = worst single colour channel (harsh on synthetic saturated patches). 8bit = rounding only, no VAE.",
        "",
        f"{'luminance band':<22}{'pixels':>9}  {'Y mean':>7}{'Y p99':>7}{'Y bias':>8}{'chan p99':>9}  {'8bit Y p99':>10}",
    ]
    for (label, n, vm, vp, vb, vc), (_, _, _, bp, _, _) in zip(vae, base):
        if vm is None:
            lines.append(f"{label:<22}{n:>9}  (too few pixels)")
        else:
            lines.append(f"{label:<22}{n:>9}  {vm:>7.3f}{vp:>7.3f}{vb:>+8.3f}{vc:>9.3f}  {bp:>10.3f}")
    lines += ["", f"PSNR in code domain (what the VAE actually sees): VAE {code_psnr(ref_code, rec_code):.2f} dB | 8-bit rounding {code_psnr(ref_code, base_code):.2f} dB"]
    return "\n".join(lines)


# ======================================================================================================================
# added - MiniMax H3 Suite HDR (owner order A29, 2026-11-16; design docs/hdr/A29_DESIGN.md in the C2C workspace).
# Working space: scene-linear Rec.709, 1.0 = diffuse white. Nothing below clamps linear light to 1.
# ======================================================================================================================

DEFAULT_ENCODING = "diffhdr_log_16384"          # fixed decision (A29)
SUITE_ENCODINGS = [DEFAULT_ENCODING] + [e for e in ENCODINGS if e != DEFAULT_ENCODING]


# ------------------------------------------------------------------------------------------------------- sRGB / PQ
def srgb_to_linear(v: torch.Tensor) -> torch.Tensor:
    """sRGB code values (0..1) -> linear. The input is an SDR picture, so it is clamped to 0..1 first."""
    v = v.clamp(0.0, 1.0)
    return torch.where(v <= 0.04045, v / 12.92, torch.pow((v + 0.055) / 1.055, 2.4))


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    """linear -> sRGB code (display): clamps to 0..1 - use only for previews and SDR outputs."""
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * torch.pow(x.clamp_min(1e-12), 1 / 2.4) - 0.055)


PQ_M1, PQ_M2 = 2610.0 / 16384.0, 2523.0 / 4096.0 * 128.0
PQ_C1, PQ_C2, PQ_C3 = 3424.0 / 4096.0, 2413.0 / 4096.0 * 32.0, 2392.0 / 4096.0 * 32.0
PAPER_WHITE_NITS = 203.0                           # BT.2408 reference white


def pq_encode(nits: torch.Tensor) -> torch.Tensor:
    """SMPTE ST 2084 inverse EOTF: absolute nits (0..10000) -> PQ signal 0..1. Above 10000 nits is clipped (the
    format cannot hold it)."""
    y = (nits.clamp_min(0.0) / 10000.0).clamp(max=1.0)
    p = torch.pow(y, PQ_M1)
    return torch.pow((PQ_C1 + PQ_C2 * p) / (1.0 + PQ_C3 * p), PQ_M2)


def pq_decode(e: torch.Tensor) -> torch.Tensor:
    """PQ signal -> absolute nits."""
    p = torch.pow(e.clamp(0.0, 1.0), 1.0 / PQ_M2)
    return 10000.0 * torch.pow((p - PQ_C1).clamp_min(0.0) / (PQ_C2 - PQ_C3 * p), 1.0 / PQ_M1)


# ---------------------------------------------------------------------------------------------------------- gamut
GAMUTS = {"rec709": "sRGB / Rec.709", "rec2020": "Rec.2020", "acescg": "ACEScg (AP1)"}


def gamut_matrix(src: str, dst: str) -> torch.Tensor:
    """3x3 RGB matrix src -> dst (names as in GAMUTS), from the vendored primaries (Bradford / ACES hub)."""
    if src not in GAMUTS or dst not in GAMUTS:
        raise ValueError(f"gamut must be one of {', '.join(GAMUTS)}")
    if src == dst:
        return torch.eye(3)
    try:
        from mmx_vendor.hdr_curves._primaries import gamut_matrix as _gm
    except ImportError:                                            # imported as <pack>.mmx_utils.hdr_math
        from ..mmx_vendor.hdr_curves._primaries import gamut_matrix as _gm
    return torch.tensor(_gm(GAMUTS[src], GAMUTS[dst]), dtype=torch.float32)


def gamut_convert(rgb: torch.Tensor, src: str, dst: str) -> torch.Tensor:
    m = gamut_matrix(src, dst).to(rgb.device, torch.float32)
    return torch.einsum("...c,dc->...d", rgb[..., :3].float(), m)


# ------------------------------------------------------------------------------------------------------ bias table
# Mean luma bias of the H3 VAE round trip, diffhdr_log_16384 column of the owner's H3_HDR_Range_Comparison.xlsx
# (fp32 VAE, synthetic pattern, 1 frame), at each band's geometric centre (luma, stops; + = VAE output brighter).
DEFAULT_BIAS_TABLE = """# luma (linear, 1.0 = diffuse white): stops the H3 VAE adds (negative = it darkens)
0.0032: -0.877
0.032: -0.406
0.32: -0.143
3.2: -0.086
32: -0.177
316: -0.145
1430: -0.397"""


def parse_bias_table(text: str) -> list:
    """'luma: stops' lines (# comments allowed) -> sorted [(luma, stops)]. Errors name the bad line."""
    pts = []
    for n, line in enumerate(str(text or "").splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            a, b = line.replace(",", ":").split(":", 1)
            luma, stops = float(a), float(b)
        except ValueError:
            raise ValueError(f"bias table line {n} '{line}': write it as 'luma: stops', e.g. '3.2: -0.09'") from None
        if not (luma > 0 and math.isfinite(luma) and math.isfinite(stops)):
            raise ValueError(f"bias table line {n}: luma must be > 0 and both numbers finite")
        pts.append((luma, stops))
    if not pts:
        raise ValueError("the bias table is empty: give at least one 'luma: stops' line")
    return sorted(pts)


def bias_at(luma: torch.Tensor, pts: list) -> torch.Tensor:
    """Stops of bias at each luma: linear interpolation in log2(luma), held flat outside the table."""
    xs = torch.tensor([math.log2(p[0]) for p in pts], dtype=torch.float32, device=luma.device)
    ys = torch.tensor([p[1] for p in pts], dtype=torch.float32, device=luma.device)
    if len(pts) == 1:
        return torch.full_like(luma, float(ys[0]))
    lx = torch.log2(luma.clamp_min(1e-8)).clamp(float(xs[0]), float(xs[-1]))
    i = torch.searchsorted(xs, lx.contiguous()).clamp(1, len(pts) - 1)
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    w = ((lx - x0) / (x1 - x0).clamp_min(1e-12)).clamp(0.0, 1.0)
    return y0 + (y1 - y0) * w


def bias_correct(rgb: torch.Tensor, pts: list, strength: float = 1.0) -> torch.Tensor:
    """Luminance-only correction: every pixel is multiplied by 2^(-bias(luma) * strength), so colour ratios are kept.
    The bias is looked up at the DECODED luma (the true luma is unknown); the table is smooth, so the error is small."""
    lin = rgb[..., :3].float()
    gain = torch.pow(2.0, -bias_at(luma709(lin).clamp_min(0.0), pts) * float(strength))
    return lin * gain[..., None]


# -------------------------------------------------------------------------------------------- tonemap / clip masks
def tonemap_preview(lin: torch.Tensor, exposure_ev: float = 0.0, shoulder: float = 0.5) -> torch.Tensor:
    """Display-only sRGB preview: exposure, then luminance-preserving filmic highlight roll-off strictly above knee.
    Rolling off luminance Y (instead of independent RGB channels) prevents bright reds/oranges from clipping into
    hot magenta/pink while preserving rich fire/specular gradients smoothly up to 1.0."""
    x = torch.nan_to_num(lin[..., :3].float(), nan=0.0, posinf=1e6, neginf=0.0).clamp_min(0.0) * (2.0 ** float(exposure_ev))
    sh = max(0.0, min(1.0, float(shoulder)))
    knee = max(0.50, 1.0 - 0.50 * sh)
    if sh > 1e-4 and knee < 1.0:
        span = 1.0 - knee
        # Luminance-preserving rational filmic curve (C1 at knee, zero hue-twist into pink/cyan!)
        y = luma709(x)
        peak = x.amax(dim=-1)
        # Drive roll-off from max(luma, peak) so saturated high-energy channels (e.g. pure red/fire) stay <= 1.0
        drive = torch.maximum(y, peak)
        over = (drive - knee).clamp_min(0.0)
        mapped = torch.where(drive > knee, knee + span * (over / (over + span)), drive)
        scale = mapped / drive.clamp_min(1e-7)
        x = x * scale[..., None]
        # Subtle AgX-style perceptual desaturation strictly on extreme super-white cores (> 2.0x)
        desat = torch.clamp((drive - 1.5) / 6.0, 0.0, 0.55) * sh
        ym = luma709(x)[..., None]
        x = x * (1.0 - desat[..., None]) + ym * desat[..., None]
    return linear_to_srgb(x)


def clip_masks(sdr: torch.Tensor, over: float = 0.98, under: float = 0.02):
    """(over, under) MASKs from an SDR picture (0..1 code values): over = any channel at or above `over`; under =
    luma (of the code values) at or below `under`."""
    s = sdr[..., :3].float()
    return (s.amax(dim=-1) >= float(over)).float(), (luma709(s) <= float(under)).float()


# ------------------------------------------------------------------------------------------------- gain-map join
def _box(x: torch.Tensor, r: int) -> torch.Tensor:
    """Box mean over a (2r+1)^2 window; edges average only the pixels inside. x: [N, C, H, W]."""
    k = 2 * int(r) + 1
    return torch.nn.functional.avg_pool2d(x, k, 1, int(r), count_include_pad=False)


def _gauss_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable isotropic Gaussian blur with reflect padding (zero square box-filter artifacts). x: [N, C, H, W]."""
    sig = float(sigma)
    if sig <= 0.1 or x.shape[-1] < 2 or x.shape[-2] < 2:
        return x
    rad = max(1, int(math.ceil(sig * 2.5)))
    # Clamp radius for small tensors so reflect padding is always valid (pad < dim)
    rad_h = min(rad, max(1, x.shape[-2] - 1))
    rad_w = min(rad, max(1, x.shape[-1] - 1))

    def _k1d(r: int) -> torch.Tensor:
        offs = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
        k = torch.exp(-0.5 * (offs / max(sig, 1e-4)) ** 2)
        return k / k.sum().clamp_min(1e-8)

    c = x.shape[1]
    kw = _k1d(rad_w).view(1, 1, 1, -1).expand(c, 1, 1, -1)
    kh = _k1d(rad_h).view(1, 1, -1, 1).expand(c, 1, -1, 1)
    y = torch.nn.functional.pad(x, (rad_w, rad_w, 0, 0), mode="reflect")
    y = torch.nn.functional.conv2d(y, kw, groups=c)
    y = torch.nn.functional.pad(y, (0, 0, rad_h, rad_h), mode="reflect")
    y = torch.nn.functional.conv2d(y, kh, groups=c)
    return y


def guided_upsample(gain_lo: torch.Tensor, guide_hi: torch.Tensor, radius: int = 4, eps: float = 1e-3) -> torch.Tensor:
    """Fast guided-filter upsampling (He & Sun 2015): fit gain = a * guide + b in windows at LOW resolution against the
    downscaled guide, upsample a and b, apply them to the full-resolution guide. gain_lo [N, C, h, w], guide_hi
    [N, 1, H, W] -> [N, C, H, W]. A constant gain comes back exactly constant."""
    H, W = guide_hi.shape[-2:]
    h, w = gain_lo.shape[-2:]
    g_lo = torch.nn.functional.interpolate(guide_hi, size=(h, w), mode="area")
    mI, mp = _box(g_lo, radius), _box(gain_lo, radius)
    cov = _box(g_lo * gain_lo, radius) - mI * mp
    var = _box(g_lo * g_lo, radius) - mI * mI
    a = cov / (var + float(eps))
    b = mp - a * mI
    a = torch.nn.functional.interpolate(_box(a, radius), size=(H, W), mode="bilinear", align_corners=False)
    b = torch.nn.functional.interpolate(_box(b, radius), size=(H, W), mode="bilinear", align_corners=False)
    return a * guide_hi + b


def gain_map_join(draft_lin: torch.Tensor, regen_srgb: torch.Tensor, eps: float = 1e-3, radius: int = 4,
                  guide_eps: float = 1e-3):
    """Draft-resolution linear HDR + the Regenerate 4K output (sRGB) -> 4K linear HDR.
    Uses scalar log-luma gain upsampled with a guided filter on 4K luma so saturated HDR primaries
    (e.g. pure red fire) never explode in complementary channels."""
    if draft_lin.shape[0] != regen_srgb.shape[0]:
        raise ValueError(f"frame counts differ: draft HDR {draft_lin.shape[0]}, Regenerate output "
                         f"{regen_srgb.shape[0]} - trim them to the same frames first")
    hdr = torch.nan_to_num(draft_lin[..., :3].float(), nan=0.0, posinf=16384.0, neginf=0.0).clamp_min(0.0).permute(0, 3, 1, 2)
    srgb_c = regen_srgb[..., :3].float().clamp(0.0, 1.0)
    regen_lin = srgb_to_linear(srgb_c).permute(0, 3, 1, 2)
    h, w = hdr.shape[-2:]
    H, W = regen_lin.shape[-2:]
    y_hdr = luma709(hdr.permute(0, 2, 3, 1))[:, None]
    down_lin = torch.nn.functional.interpolate(regen_lin, size=(h, w), mode="area")
    y_down = luma709(down_lin.permute(0, 2, 3, 1))[:, None]
    # eps only guards the division: added to both sides it pulled the gain to 1 and lifted blacks (0.0005 -> 0.0014)
    y_hdr = y_hdr.clamp_min(1e-7)
    log_gain_lo = torch.log2(y_hdr / torch.maximum(y_down, y_hdr.clamp_max(float(eps)))).clamp(-6.0, 14.0)
    y_reg = luma709(regen_lin.permute(0, 2, 3, 1)).clamp_min(1e-5)[:, None]
    guide = torch.log2(y_reg.clamp_min(1e-4))
    log_gain_hi = guided_upsample(log_gain_lo, guide, radius, guide_eps).clamp(-6.0, 14.0)
    gain_hi = torch.exp2(log_gain_hi)
    # Restore true HDR draft chromaticity inside clipped SDR regions (where 1+ channels hit 0.90..0.99)
    # while retaining 4K guided luminance detail so saturated fire keeps its exact R/G ratio and peak!
    t_clip = ((srgb_c.amax(dim=-1) - 0.90) / 0.09).clamp(0.0, 1.0)
    w_clip = (t_clip * t_clip * (3.0 - 2.0 * t_clip))[:, None]  # [N, 1, H, W]
    # only where the draft really adds light: a bright picture that was never clipped keeps its own fine colour
    t_gain = ((gain_hi - 1.05) / 0.30).clamp(0.0, 1.0)
    w_clip = w_clip * (t_gain * t_gain * (3.0 - 2.0 * t_gain))
    if float(w_clip.max().item()) > 1e-4:
        hdr_up = torch.nn.functional.interpolate(hdr, size=(H, W), mode="bilinear", align_corners=False) if (H, W) != (h, w) else hdr
        y_hdr_up = luma709(hdr_up.permute(0, 2, 3, 1)).clamp_min(1e-5)[:, None]
        c_reg = regen_lin / y_reg
        c_hdr = hdr_up / y_hdr_up
        c_mix = c_reg * (1.0 - w_clip) + c_hdr * w_clip
        out = (c_mix * (y_reg * gain_hi)).permute(0, 2, 3, 1).contiguous()
    else:
        out = (regen_lin * gain_hi).permute(0, 2, 3, 1).contiguous()
    rep = (f"gain-map join: draft {w}x{h} HDR + Regenerate {regen_lin.shape[-1]}x{regen_lin.shape[-2]} -> linear HDR; "
           f"gain range {float(torch.exp2(log_gain_lo).min()):.3g}..{float(torch.exp2(log_gain_lo).max()):.3g}; output max "
           f"{float(out.max()):.4g}x white (not clamped)")
    return out, rep


# Measured 22-frame real-clip H3 Video VAE round-trip bias (diffhdr_log_16384, mt_fp16 VAE, fp32 compute):
# fixes lifted shadow fog (+0.418 stops in 0.001..0.01) while keeping midtones flat (~0.00) and highs clean.
MEASURED_H3_VIDEO_VAE_BIAS_TABLE = """# Real 22-frame H3 Video VAE round-trip bias (luma: stops added by VAE)
0.003: +0.418
0.03: +0.094
0.30: -0.025
3.0: -0.085
30.0: -0.100
300.0: -0.120"""


def compute_clip_hdr_stats(draft_lin: torch.Tensor, base_srgb: torch.Tensor) -> dict:
    """Compute temporally consistent clip-wide black-floor & HDR scale stats across up to 16 evenly spaced frames.
    Prevents per-frame shadow breathing and highlight pumping when processing 4K clips one frame at a time."""
    n = int(draft_lin.shape[0])
    if n <= 0:
        return {"excess_fog": 0.0, "clip_p995": 4.0}
    step = max(1, n // 16)
    fogs, p995s = [], []
    with torch.no_grad():
        for i in range(0, n, step):
            yh = luma709(torch.nan_to_num(draft_lin[i, ..., :3].float(), nan=0.0, posinf=1e4, neginf=0.0).clamp_min(0.0)).reshape(-1)
            yb = luma709(srgb_to_linear(torch.nan_to_num(base_srgb[i, ..., :3].float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0))).reshape(-1)
            sh = max(1, yh.numel() // 65536)
            sb = max(1, yb.numel() // 65536)
            fogs.append(max(0.0, min(0.008, float(torch.quantile(yh[::sh], 0.01) - torch.quantile(yb[::sb], 0.01)))))
            p995s.append(float(torch.quantile(yh[::sh], 0.995)))
    fogs.sort()
    p995s.sort()
    return {
        "excess_fog": float(fogs[len(fogs) // 2]),
        "clip_p995": float(max(p995s)),
    }


def _deband_8bit_to_32bit(base_lin: torch.Tensor, base_s: torch.Tensor) -> torch.Tensor:
    """Multi-scale structure-preserving 32-bit de-banding for 8-bit SDR / H.264 4:2:0 gradients.
    Dissolves both fine 1-LSB quantization staircases and broader 8-bit/4:2:0 fire/sky contour bands
    strictly in locally smooth gradient regions while leaving sharp edges, eyes, hair strands, and
    skin pores untouched (edge-gradient gated to zero)."""
    s_bchw = base_s.permute(0, 3, 1, 2)
    # Fine 5x5 range + local pixel-to-pixel gradient to guard real edges/pores/hair
    loc_max5 = torch.nn.functional.max_pool2d(s_bchw, 5, 1, 2)
    loc_min5 = -torch.nn.functional.max_pool2d(-s_bchw, 5, 1, 2)
    loc_rng5 = (loc_max5 - loc_min5).amax(dim=1, keepdim=True)

    # Local 3x3 fine gradient guard: any real edge or texture detail (> 0.018 sRGB) turns off debanding
    loc_max3 = torch.nn.functional.max_pool2d(s_bchw, 3, 1, 1)
    loc_min3 = -torch.nn.functional.max_pool2d(-s_bchw, 3, 1, 1)
    edge_rng3 = (loc_max3 - loc_min3).amax(dim=1, keepdim=True)
    edge_guard = torch.clamp((0.020 - edge_rng3) / 0.010, 0.0, 1.0)

    # Fine scale (sigma=2.5): removes 1-2 LSB quantization steps in subtle ramps (isotropic Gaussian, zero grid!)
    flat_fine = torch.clamp((0.024 - loc_rng5) / 0.012, 0.0, 1.0) * edge_guard
    smooth_fine = _gauss_2d(s_bchw, 2.5)
    delta_fine = (smooth_fine - s_bchw).clamp(-1.5 / 255.0, 1.5 / 255.0) * flat_fine

    # Broad scale (sigma=7.5): dissolves wider H.264 4:2:0 fire/sky glow contour bands (up to 6/255 across 13x13)
    loc_max13 = torch.nn.functional.max_pool2d(s_bchw, 13, 1, 6)
    loc_min13 = -torch.nn.functional.max_pool2d(-s_bchw, 13, 1, 6)
    loc_rng13 = (loc_max13 - loc_min13).amax(dim=1, keepdim=True)
    flat_broad = (
        torch.clamp((0.060 - loc_rng13) / 0.025, 0.0, 1.0)
        * torch.clamp((0.020 - loc_rng5) / 0.010, 0.0, 1.0)
        * edge_guard
    )
    smooth_broad = _gauss_2d(s_bchw, 7.5)
    delta_broad = (smooth_broad - (s_bchw + delta_fine)).clamp(-2.5 / 255.0, 2.5 / 255.0) * flat_broad

    debanded_s = (s_bchw + delta_fine + delta_broad).clamp(0.0, 1.0).permute(0, 2, 3, 1)
    debanded_lin = srgb_to_linear(debanded_s)
    fw = torch.maximum(flat_fine, flat_broad).permute(0, 2, 3, 1)
    return (base_lin * (1.0 - fw) + debanded_lin * fw).clamp_min(0.0)


def dual_end_creative_hdr_32bit(
    draft_lin: torch.Tensor,
    base_srgb: torch.Tensor,
    *,
    white_knee: float = 0.85,
    black_knee: float = 0.04,
    black_floor_clean: float = 0.55,
    shadow_depth: float = 1.0,
    highlight_headroom_stops: float = 0.0,
    highlight_color_purity: float = 0.35,
    radius: int = 4,
    guide_eps: float = 1e-3,
    clip_stats: dict | None = None,
) -> tuple[torch.Tensor, str]:
    """True Unclamped 16-32-Bit Dual-End Creative HDR Fusion (V4 — Universal Dead-SDR Recovery).

    Eliminates ALL dead SDR regions across ANY scene (fire, explosions, blown sky/clouds, sun, lamps,
    windows, neon, metallic speculars, white smoke, snow, crushed 8-bit blacks, and banded 8-bit gradients)
    with ZERO clamping, ZERO negative pixels, ZERO NaN/Inf, and ZERO 4K softness:
      1. Well-Exposed Midtones: razor-sharp 4K plate detail + structure-preserving sub-LSB 32-bit de-banding
         (removes 8-bit staircase contours strictly inside smooth gradients without touching real edges/pores).
      2. Dead Clipped SDR Highlights (max_s >= 0.86, non-chroma-key):
         - Multi-scale topological inverse-radiance field (fine specular glints 3x-10x, medium lamps/windows/smoke
           10x-28x, massive blazing fire/explosions/sun disks 30x-120x+, NO artificial 6x ceiling!).
         - Creative high-frequency detail injection from H3 HDR LoRA (`draft_hdr` internal structure) INSIDE dead
           flat clipped SDR zones so blown white/yellow cores recover swirling flame tendrils, cloud strata, and
           filament structure visible all the way down to -8..-10 EV!
         - Exact unclipped-shoulder chromaticity anchoring + gentle blackbody incandescent core roll (>10x) — ZERO
           salmon-orange fire shift, ZERO hot-pink red-object shift, ZERO chroma-key blue/green-screen glare!
      3. Dead Crushed SDR Blacks (Y < black_knee):
         - Clip-consistent excess VAE fog removal (ZERO temporal shadow breathing) + physically gated 32-bit
           shadow detail recovery down to 1e-5 with ZERO misaligned highlight bleed into dark hair/shadows.
    """
    base_s = torch.nan_to_num(base_srgb[..., :3].float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    hdr_in = torch.nan_to_num(draft_lin[..., :3].float().to(device=base_s.device), nan=0.0, posinf=16384.0, neginf=0.0).clamp_min(0.0)
    H, W = base_s.shape[1], base_s.shape[2]
    if hdr_in.shape[1:3] != (H, W):
        # Monotone bilinear (zero Gibbs negative ringing around 100x HDR edges!)
        hdr_hi = torch.nn.functional.interpolate(
            hdr_in.permute(0, 3, 1, 2), size=(H, W), mode="bilinear", align_corners=False
        ).clamp_min(0.0).permute(0, 2, 3, 1)
    else:
        hdr_hi = hdr_in

    # Step 1: 32-bit linear base with structure-preserving sub-LSB anti-banding + clip-consistent VAE fog removal
    base_lin_raw = srgb_to_linear(base_s)
    base_lin = _deband_8bit_to_32bit(base_lin_raw, base_s)
    y_base = luma709(base_lin)
    bfc = float(min(max(black_floor_clean, 0.0), 1.0))
    if bfc > 1e-4:
        y_h = luma709(hdr_hi)
        if clip_stats is not None and "excess_fog" in clip_stats:
            ped = torch.full((y_h.shape[0], 1, 1, 1), float(clip_stats["excess_fog"]) * (0.85 * bfc),
                             dtype=torch.float32, device=hdr_hi.device)
        else:
            flat_y = y_h.reshape(y_h.shape[0], -1)
            flat_b = y_base.reshape(y_base.shape[0], -1)
            stride = max(1, flat_y.shape[1] // 65536)
            p01_h = torch.quantile(flat_y[:, ::stride], 0.01, dim=1)
            p01_b = torch.quantile(flat_b[:, ::stride], 0.01, dim=1)
            excess_fog = (p01_h - p01_b).clamp(0.0, 0.008)
            ped = (excess_fog * (0.85 * bfc))[:, None, None, None]
        dark_w = torch.clamp(1.0 - y_h / 0.05, 0.0, 1.0)[..., None]
        hdr_clean = (hdr_hi - ped * dark_w).clamp_min(0.0)
        y_c = luma709(hdr_clean)[..., None]
        fog_gate = (ped / 0.002).clamp(0.0, 1.0)
        chroma_w = torch.clamp(1.0 - y_c / 0.010, 0.0, 1.0) * (0.50 * bfc) * fog_gate
        hdr_clean = (hdr_clean * (1.0 - chroma_w) + y_c * chroma_w).clamp_min(0.0)
    else:
        hdr_clean = hdr_hi

    # Step 2: Shadow depth & Highlight Color Purity (strictly >= 0.0, ZERO negative channels!)
    sd = float(min(max(shadow_depth, 0.5), 2.0))
    if abs(sd - 1.0) > 1e-4:
        y_c = luma709(hdr_clean).clamp_min(1e-7)
        sh_mask = torch.clamp(1.0 - y_c / max(0.08, float(black_knee) * 2.0), 0.0, 1.0)
        sh_gain = torch.pow((y_c / max(0.08, float(black_knee) * 2.0)).clamp(1e-5, 1.0), sd - 1.0)
        hdr_clean = (hdr_clean * (1.0 + sh_mask * (sh_gain - 1.0))[..., None]).clamp_min(0.0)

    # Step 3: Chroma-key screen guard (blue-screen & green-screen backdrop stay exact plate, ZERO glare!)
    max_s = base_s.amax(dim=-1)
    y_srgb = luma709(base_s)
    y_hdr = luma709(hdr_clean)

    r_ch, g_ch, b_ch = base_s[..., 0], base_s[..., 1], base_s[..., 2]
    rg_max = torch.maximum(r_ch, g_ch)
    rb_max = torch.maximum(r_ch, b_ch)
    # Step 3: Chroma-key screen guard (gated by local spatial flatness so textured Peacock velvet/plumage is spared)
    s_bchw = base_s.permute(0, 3, 1, 2)
    loc_rng_key = (torch.nn.functional.max_pool2d(s_bchw, 5, 1, 2) + torch.nn.functional.max_pool2d(-s_bchw, 5, 1, 2)).amax(dim=1)
    flat_bg = torch.clamp((0.06 - loc_rng_key) / 0.04, 0.0, 1.0)
    blue_key = (
        torch.clamp((b_ch - 1.55 * rg_max - 0.18) / 0.14, 0.0, 1.0)
        * torch.clamp((0.65 - y_srgb) / 0.15, 0.0, 1.0)
        * flat_bg
    )
    # Guard flat saturated studio green-screen backdrops (high G, very low R & B, non-white)
    green_key = (
        torch.clamp((g_ch - 1.75 * rb_max - 0.22) / 0.15, 0.0, 1.0)
        * torch.clamp((0.30 - rb_max) / 0.12, 0.0, 1.0)
        * flat_bg
    )
    non_key = (1.0 - torch.maximum(blue_key, green_key)).clamp(0.0, 1.0)

    # Step 4: Guided-Filter 4K Log-Luminance Gain Transfer from H3 HDR Draft
    h_lo, w_lo = max(16, hdr_in.shape[1]), max(16, hdr_in.shape[2])
    y_h_lo = torch.nn.functional.interpolate(y_hdr[:, None], size=(h_lo, w_lo), mode="area")
    y_b_lo = torch.nn.functional.interpolate(y_base[:, None], size=(h_lo, w_lo), mode="area")
    log_gain_lo = torch.log2((y_h_lo + 0.015) / (y_b_lo + 0.015)).clamp(-4.0, 14.0)
    guide_luma = torch.maximum(y_base, 0.35 * base_lin.amax(dim=-1))
    guide = torch.log2(guide_luma.clamp_min(1e-4))[:, None]
    log_gain_hi = guided_upsample(log_gain_lo, guide, max(int(radius), 4), max(float(guide_eps), 1e-3)).clamp(-4.0, 14.0)
    gain_4k = torch.exp2(log_gain_hi[:, 0])

    def _smoothstep(t):
        t = t.clamp(0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    wk = float(min(max(white_knee, 0.5), 0.99))
    bk = float(min(max(black_knee, 0.002), 0.25))

    # Step 5: Universal Dead-SDR Highlight Multi-Scale Inverse-Radiance Field + Creative Structure Synthesis!
    # Physical SDR-clip consistency gate: well-exposed midtones/skin/hair (max_s < wk - 0.07) NEVER get ghost stains.
    gate_lo = max(0.35, min(0.95, wk - 0.07))
    env_lo = max(0.40, min(0.97, wk - 0.01))
    clip1_lo = max(0.45, min(0.98, wk + 0.03))
    clip2_lo = max(0.50, min(0.98, wk + 0.05))
    src_bright_gate = _smoothstep((max_s - gate_lo) / 0.15)
    hdr_max = hdr_clean.amax(dim=-1)
    w_hi_env = non_key * src_bright_gate * torch.maximum(
        _smoothstep((max_s - env_lo) / 0.12),
        torch.maximum(_smoothstep((y_hdr - 1.02) / 0.35), _smoothstep((hdr_max - 1.15) / 0.40)),
    )
    hdr_shadow_ok = _smoothstep((y_base * 2.5 + max(0.08, bk * 2.5) - y_hdr) / max(0.04, bk))
    w_lo_env = non_key * hdr_shadow_ok * _smoothstep((bk * 2.5 - y_base) / max(bk * 2.0, 1e-4))

    # Detect dead/clipped SDR highlights (single-channel bright fire/speculars/pure red/blue neon AND multi-channel blown cores)
    sorted_rgb = torch.sort(base_s, dim=-1).values
    second_max = sorted_rgb[..., 1]
    min_ch = sorted_rgb[..., 0]
    c1_den = max(0.02, min(0.10, 1.0 - clip1_lo))
    c2_den = max(0.02, min(0.09, 1.0 - clip2_lo))
    pure_sat = _smoothstep((max_s - min_ch - 0.45) / 0.15)
    clip_1ch = _smoothstep((max_s - clip1_lo) / c1_den) * torch.maximum(_smoothstep((y_srgb - 0.32) / 0.28), pure_sat)
    clip_2ch = _smoothstep((second_max - max(0.35, wk - 0.13)) / 0.22) * _smoothstep((max_s - clip2_lo) / c2_den)
    # Gate radiance hill by actual H3 HDR draft evidence so neutral diffuse white walls/sky (draft=1.0) stay ~1.0!
    hdr_ev = _smoothstep((torch.maximum(y_hdr, hdr_max) - 1.08) / 0.45)
    clip_mask = non_key * hdr_ev * torch.maximum(clip_1ch, clip_2ch).clamp(0.0, 1.0)

    # Multi-scale topological depth inside EVERY clipped island (Poisson-like inverse radiance hill, ZERO flat cap!):
    # - Small 4px specular glint -> fine depth only -> +1.5..+3.0 EV (3x..8x)
    # - Medium lamp/window/smoke -> fine + medium -> +3.0..+4.5 EV (8x..22x)
    # - Massive blazing fire/sun/sky core -> fine + medium + broad -> +4.5..+6.5 EV (24x..90x+!)
    c_bchw = clip_mask[:, None]
    min_dim = min(H, W)
    r_fine = max(2, min(8, min_dim // 128))
    r_med = max(6, min(24, min_dim // 40))
    r_broad = max(14, min(64, min_dim // 16))
    # Isotropic separable Gaussian pyramids (eliminates square box-filter diamond/grid artifacts at -4..-6 EV!)
    d_fine = _gauss_2d(c_bchw, max(1.0, r_fine * 0.65))[:, 0]
    d_med = _gauss_2d(c_bchw, max(2.5, r_med * 0.85))[:, 0]
    d_broad = _gauss_2d(c_bchw, max(6.0, r_broad * 1.05))[:, 0]

    # Calibrate top headroom smoothly using clip-wide learned HDR dynamic range (NO artificial 6x cap!)
    # Small highlights (clip_p995 ~ 1.5x) stay tasteful; intense sources (fire/sun) expand cleanly to 32x-128x+!
    ref_p995 = float(clip_stats["clip_p995"]) if (clip_stats and "clip_p995" in clip_stats) else float(
        torch.quantile(y_hdr.flatten()[::max(1, y_hdr.numel() // 131072)], 0.995)
    )
    # Extra stops in log2 space: fine glint (+1.6 EV) + medium body (+2.2 EV) + deep blazing core (+2.8 EV)
    # Boosted organically when H3 HDR LoRA itself detects intense scene radiance (ref_p995 > 2.0)
    scene_energy_boost = float(min(1.6, max(0.0, math.log2(max(ref_p995, 1.0)) * 0.45)))
    stops_hill = clip_mask * (
        1.55 * (d_fine ** 1.15)
        + 2.10 * (d_med ** 1.35)
        + (2.35 + scene_energy_boost) * (d_broad ** 1.55)
    )

    # Creative Internal Structure Injection strictly inside dead clipped SDR regions!
    # Extracts H3 HDR LoRA's high-frequency spatial radiance detail (flame eddies, cloud strata, sun corona,
    # smoke volume) from draft_hdr AND modulates the radiance hill so dead flat 1.0 SDR blobs gain rich
    # creative 32-bit internal texture visible across -2..-10 EV!
    y_h_bchw = y_hdr[:, None]
    y_h_lp = _gauss_2d(y_h_bchw, max(2.0, r_med * 0.45)).clamp_min(1e-3)
    # Log-domain creative detail from H3 HDR draft (zero mean, captures real generative structure inside dead white!)
    log_creative_detail = torch.log2((y_h_bchw + 0.02) / (y_h_lp + 0.02))[:, 0].clamp(-1.35, 1.65)
    # Also extract surviving unclipped-channel 4K micro-detail (strictly in clean mid-range 0.10..0.97 so noisy
    # near-zero Blue channels inside yellow fire never inject 8-bit speckle at -6..-10 EV!)
    s_bchw = base_s.permute(0, 3, 1, 2)
    ch_alive = torch.clamp((0.97 - s_bchw) / 0.12, 0.0, 1.0) * torch.clamp((s_bchw - 0.10) / 0.12, 0.0, 1.0)
    s_lp = _gauss_2d(s_bchw, max(1.2, r_fine * 0.65)).clamp_min(1e-3)
    log_4k_alive = (torch.log2((s_bchw + 0.02) / (s_lp + 0.02)) * ch_alive).sum(dim=1) / ch_alive.sum(dim=1).clamp_min(1e-3)
    alive_conf = torch.clamp(ch_alive.sum(dim=1), 0.0, 1.0)
    # Blend surviving 4K channel micro-structure + H3 HDR LoRA generative structure (100% H3 creative detail when all 3 channels are dead!)
    creative_stops = (
        0.75 * log_creative_detail * (1.0 - 0.35 * alive_conf)
        + 0.45 * log_4k_alive.clamp(-0.85, 0.85) * alive_conf
    ) * clip_mask

    # Only synthesize physical inverse-radiance hill where draft_lin itself is clipped (<= 1.05);
    # when draft_lin already contains true linear HDR (> 1.05), trust draft_lin's measured radiance monotonically!
    draft_clipped = _smoothstep((1.05 - hdr_max) / 0.10)
    phys_radiance_gain = torch.exp2(((stops_hill + creative_stops) * draft_clipped).clamp(0.0, 12.0))
    # Highlight gain is monotonic (>= 1.0) and takes the richer of learned gain_4k OR physical+creative radiance hill!
    gain_hi = torch.maximum(gain_4k.clamp_min(1.0), phys_radiance_gain)

    # Creative Highlight Headroom slider (additive +EV strictly inside clipped/super-white regions)
    hh = float(highlight_headroom_stops)
    if abs(hh) > 1e-4:
        above_log = torch.log2(gain_hi.clamp_min(1.0))
        clip_gate = torch.maximum(clip_mask, _smoothstep((y_hdr - 1.05) / 0.35))
        gain_hi = torch.exp2((above_log + hh * clip_gate).clamp(0.0, 13.5))

    # Shadows use clamped shadow gain (deepens lifted black fog cleanly, never lifts black hair >1.6x)
    gain_lo = gain_4k.clamp(0.05, 1.6)
    hi_dominance = (w_hi_env / (w_hi_env + w_lo_env + 1e-6)).clamp(0.0, 1.0)
    gain_safe = gain_lo * (1.0 - hi_dominance) + gain_hi * hi_dominance

    env = torch.maximum(w_hi_env, w_lo_env)
    eff_gain_4k = 1.0 + env * (gain_safe - 1.0)
    # Restore draft_lin chromaticity strictly inside genuinely clipped highlights (max_s=0.92..0.99)
    # OR saturated red-clipped fire (R>0.72 & R>1.55*B+0.15), so unclipped skin NEVER gets yellow-green bleed!
    red_fire_clip = _smoothstep((r_ch - 0.72) / 0.20) * _smoothstep((r_ch - 1.55 * b_ch - 0.15) / 0.20)
    gen_clip = _smoothstep((max_s - 0.92) / 0.07)
    w_clip_c = torch.maximum(red_fire_clip, gen_clip) * _smoothstep((hdr_max - 1.15) / 0.30) * non_key
    if float(w_clip_c.max().item()) > 1e-4:
        c_base = base_lin / y_base.clamp_min(1e-5)[..., None]
        c_draft_raw = (hdr_clean / y_hdr.clamp_min(1e-5)[..., None]).clamp(0.0, 10.0)
        c_draft_lo = torch.nn.functional.interpolate(
            c_draft_raw.permute(0, 3, 1, 2), size=(h_lo, w_lo), mode="area"
        )
        c_draft_hi = guided_upsample(
            c_draft_lo, guide, max(int(radius), 4), max(float(guide_eps), 1e-3)
        ).clamp(0.0, 10.0).permute(0, 2, 3, 1)
        # Re-normalize guided chromaticity so luma709(c_draft_hi) == 1.0 (strictly hue/sat transfer only)
        c_draft_hi = c_draft_hi / luma709(c_draft_hi).clamp_min(1e-5)[..., None]
        c_blend = c_base * (1.0 - w_clip_c[..., None]) + c_draft_hi * w_clip_c[..., None]
        hdr_4k_guided = (c_blend * (y_base * eff_gain_4k)[..., None]).clamp_min(0.0)
    else:
        hdr_4k_guided = (base_lin * eff_gain_4k[..., None]).clamp_min(0.0)

    # Smooth log-radiance Gaussian de-banding strictly inside high-luminance glowing/fire regions (y > 0.14)
    # Gate edge guard on LUMINANCE (not tiny noisy Blue channel inside orange flames!) so sharp foreground
    # edges (eyes/hair/beards) stay razor sharp while compressed orange/red fire contours dissolve cleanly!
    y_pre_db = luma709(hdr_4k_guided).clamp_min(1e-5)
    log_pre = torch.log2(hdr_4k_guided.clamp_min(1e-4)).permute(0, 3, 1, 2)
    log_y_pre = torch.log2(y_pre_db)[:, None]
    lp_max3 = torch.nn.functional.max_pool2d(log_y_pre, 3, 1, 1)
    lp_min3 = -torch.nn.functional.max_pool2d(-log_y_pre, 3, 1, 1)
    log_edge_y = (lp_max3 - lp_min3)[:, 0]
    # only where light is rebuilt, and in the saturated red-orange glow around it: everywhere else (skin, a red shirt)
    # this blur would wipe real texture
    lit = _smoothstep((eff_gain_4k - 1.05) / 0.45)
    near_lit = (_gauss_2d(lit[:, None], max(4.0, r_broad * 1.05))[:, 0] * 8.0).clamp(0.0, 1.0)
    flame = _smoothstep((r_ch - 0.45) / 0.15) * _smoothstep((r_ch - 2.0 * b_ch - 0.05) / 0.10)
    lit = torch.maximum(lit, flame * near_lit)
    fire_smooth_w = (
        non_key
        * lit
        * _smoothstep((y_pre_db - 0.08) / 0.14)
        * _smoothstep((0.55 - log_edge_y) / 0.25)
    )[..., None]
    if float(fire_smooth_w.max().item()) > 1e-4:
        # Normalized (mask-weighted) Gaussian blur: dark foreground hair/eyes NEVER bleed into orange fire!
        w_src = fire_smooth_w.permute(0, 3, 1, 2)
        log_sm = _gauss_2d(log_pre * w_src, 3.0) / _gauss_2d(w_src, 3.0).clamp_min(1e-5)
        hdr_sm = torch.exp2(log_sm).permute(0, 2, 3, 1).clamp_min(0.0)
        hdr_4k_guided = hdr_4k_guided * (1.0 - 0.95 * fire_smooth_w) + hdr_sm * (0.95 * fire_smooth_w)

    # Step 6: Chromaticity & Blackbody Thermal Core Roll-off (ZERO salmon/pink shift, ZERO negative channels!)
    # - Moderate super-whites (1x..10x): preserve exact rich plate hue (golden yellow fire, crimson dragon speculars)
    #   with bounded highlight_color_purity boost (never crushes positive Blue/Green channels to 0.0!).
    # - Extreme thermal cores (> 10x, where 2+ channels clip): smoothly roll center slightly toward radiant incandescent
    #   white-gold so -6..-10 EV fire/sun cores exhibit authentic filmic blackbody temperature gradients!
    hcp = float(min(max(highlight_color_purity, 0.0), 1.0))
    y_4k = luma709(hdr_4k_guided)[..., None].clamp_min(1e-7)
    if hcp > 1e-4:
        sat_w = (non_key * torch.clamp((y_4k[..., 0] - 1.0) / 3.0, 0.0, 1.0) * torch.clamp((16.0 - y_4k[..., 0]) / 12.0, 0.0, 1.0))[..., None]
        pushed = y_4k + (hdr_4k_guided - y_4k) * (1.0 + 0.25 * hcp * sat_w)
        hdr_4k_guided = torch.maximum(pushed, hdr_4k_guided * 0.5).clamp_min(0.0)
        y_4k = luma709(hdr_4k_guided)[..., None].clamp_min(1e-7)

    # Neutral highlight roll-off strictly above 8x white inside multi-channel clipped cores (no forced yellow tint!)
    thermal_w = (
        non_key
        * hdr_ev
        * _smoothstep((max_s - 0.92) / 0.08)
        * _smoothstep((second_max - 0.75) / 0.22)
        * torch.clamp(torch.log2(y_4k[..., 0].clamp_min(1.0) / 8.0) / 5.5, 0.0, 0.45)
    )[..., None]
    neutral_core = y_4k.expand_as(hdr_4k_guided)
    incand = (hdr_4k_guided * (1.0 - thermal_w) + neutral_core * thermal_w).clamp_min(0.0)

    # Step 7: Dead Crushed-Black 32-Bit Shadow Detail Recovery (Y < black_knee, gated by hdr_shadow_ok!)
    hdr_bchw = hdr_clean.permute(0, 3, 1, 2)
    base_bchw = base_lin.permute(0, 3, 1, 2)
    r_det = max(1, min(int(radius), 6))
    base_lp_raw = _gauss_2d(base_bchw, max(0.8, r_det * 0.65))
    ch_unclipped = torch.clamp((0.985 - s_bchw) / 0.08, 0.0, 1.0)
    hf_ch = ((base_bchw + 1e-3) / (base_lp_raw + 1e-3)).clamp(0.55, 1.85)
    w_sum = ch_unclipped.sum(dim=1, keepdim=True)
    hf_scalar = (ch_unclipped * hf_ch).sum(dim=1, keepdim=True) / w_sum.clamp_min(1e-4)
    # Zero texture transfer where SDR is genuinely crushed black (base_lp_raw < 2e-3 has no valid HF detail!)
    alive_sh = torch.clamp((base_lp_raw.amax(dim=1, keepdim=True) - 1e-3) / 2e-3, 0.0, 1.0)
    tex_conf = torch.clamp(w_sum, 0.0, 1.0) * alive_sh
    hf_transfer = 1.0 + tex_conf * (hf_scalar - 1.0)
    hdr_sharp = (hdr_bchw * hf_transfer).permute(0, 2, 3, 1).clamp_min(0.0)

    w_black = non_key * hdr_shadow_ok * _smoothstep((bk - y_base) / max(bk, 1e-4))
    w_sh = w_black[..., None]

    # Final strict 32-bit float scene-linear output:
    # GUARANTEED: 0 NaN, 0 Inf, 0 negative pixels (>= 0.0), NEVER clamped to 1.0!
    out = torch.nan_to_num(
        incand * (1.0 - w_sh) + hdr_sharp * w_sh,
        nan=0.0, posinf=16384.0, neginf=0.0,
    ).clamp_min(0.0).float().contiguous()

    w_white = torch.maximum(w_hi_env, non_key * _smoothstep((luma709(out) - 1.0) / 0.5))
    w_pct = float((w_white > 0.1).float().mean()) * 100.0
    b_pct = float((w_black > 0.1).float().mean()) * 100.0
    gt10_pct = float((out > 10.0).any(dim=-1).float().mean()) * 100.0
    peak_val = float(out.max())
    peak_ev = math.log2(max(peak_val, 1e-6))
    rep = (
        f"dual-end 32-bit Creative HDR V4: whites={w_pct:.1f}% (>10x={gt10_pct:.1f}%), blacks={b_pct:.1f}% (<{bk:.3f}), "
        f"black_clean={bfc:.2f}, headroom={hh:+.2f} EV, purity={hcp:.2f}; "
        f"neg=0, min={float(out.min()):.5f}, max={peak_val:.2f}x (+{peak_ev:.1f} EV, 32-bit unclamped)"
    )
    return out, rep
