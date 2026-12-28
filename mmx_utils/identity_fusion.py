"""H3 Identity Fusion Controller - the pure core (C2C L8.26, owner A12 s1.2).

WHERE, WHEN and HOW identity enters H3, at the attention level: per target-video query row, a multiplier on the
attention mass that goes to the identity-reference keys (and optionally to the performance reference, the cropped
plate). RefMod already scales reference LATENTS ("not an attention weight", C2C L8.29); this is the part it does not do.

Mechanism (design: C2C docs/research/l826_identity_fusion_controller.md s3). The bias a row needs is rank-1 per key
group, so it rides on extra head channels instead of a dense S x S mask (GBs at H3 sequence lengths, and refused by
flash / sage):

    q' = [q, log w_i, log p_i, a_i, 0...]   k' = [k, s*[j in ID], s*[j in PERF], s*[j in TARGET], 0...]   v' = [v, 0...]
    softmax(q'.k'^T / sqrt(d)) with s = sqrt(d)  ==  softmax(q.k^T / sqrt(d) + bias)        (exact)

Pure torch; no ComfyUI import, so it is tested on CPU without a model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn.functional as F

LOG_ZERO = -30.0          # e^-30 ~ 1e-13: "no attention" without an infinity in the channel
MAX_WEIGHT = 4.0
PAD = 8                   # extra head channels, a multiple of 8 for the attention kernels

VISUAL_KINDS = ("image", "video", "video_audio")


@dataclass
class RefGroups:
    """Key-column spans, in sequence rows."""
    identity: list[tuple[int, int]] = field(default_factory=list)       # <Picture N> image references
    performance: list[tuple[int, int]] = field(default_factory=list)    # <Video N> video references
    target: tuple[int, int] | None = None                               # the target video rows
    other: list[tuple[int, int]] = field(default_factory=list)          # the <Video N> that are not the performance
    refs: list[tuple[int, int]] = field(default_factory=list)          # every visual reference span (for asymmetry)
    problem: str = ""


def ref_groups(ref_kinds: Sequence[str], segments: Sequence[tuple[int, int, str]],
               performance_index: int = 0) -> RefGroups:
    """Map the conditioning's visual reference blocks (images first, then videos, as core 0.39's Reference to Video
    emits them) onto the layout's `ref_img` segments, which appear in the same order."""
    g = RefGroups()
    spans = [(a, b) for a, b, kind in segments if kind == "ref_img"]
    visual = [k for k in ref_kinds if k in VISUAL_KINDS]
    vid = [(a, b, kind) for a, b, kind in segments if kind == "video"]
    if vid:
        g.target = (vid[-1][0], vid[-1][1])
    if len(spans) != len(visual):
        g.problem = (f"the layout has {len(spans)} visual reference segment(s) but the conditioning lists "
                     f"{len(visual)} visual reference(s)")
        return g
    g.refs = spans
    videos = [s for s, k in zip(spans, visual) if k != "image"]
    g.identity = [s for s, k in zip(spans, visual) if k == "image"]
    if videos and 0 <= performance_index < len(videos):
        g.performance = [videos[performance_index]]
        g.other = [s for i, s in enumerate(videos) if i != performance_index]
    if not g.identity:
        g.problem = "no identity picture (<Picture N>) in the conditioning"
    return g


def token_mask(mask: torch.Tensor | None, latent_t: int, latent_h: int, latent_w: int) -> torch.Tensor | None:
    """A latent-space mask [T,H,W] (or [T,1,H,W] / [H,W]) -> one bool per target-video token row
    (frame-major, then the 2x2 patch grid row by row - core's PackedLayout order). Nearest resize to the layout's
    latent grid, then 2x2 max: a token touched by the mask counts."""
    if mask is None:
        return None
    m = mask.detach().float()
    if m.ndim == 2:
        m = m[None]
    if m.ndim == 4:
        m = m[:, 0] if m.shape[1] == 1 else m[..., 0]
    t = m.shape[0]
    from .h3_grid import h3_pixel_frame_groups
    h3_groups = h3_pixel_frame_groups(t) if t != latent_t else None
    if h3_groups is not None and len(h3_groups) == latent_t:
        # a PIXEL-frame mask on the H3 grid: each latent frame takes the max of its own pixel frames (1, 4, 4, 4, 4...),
        # so a frame where the head enters or leaves is never dropped (docs/PLAN_h3_replacement_quality.md R6)
        m = torch.stack([m[a:b].amax(0) for a, b in h3_groups])
    else:
        idx = torch.linspace(0, t - 1, latent_t).round().long() if t != latent_t else torch.arange(t)
        m = m[idx]
    m = F.interpolate(m[:, None], size=(latent_h, latent_w), mode="nearest")[:, 0]
    m = F.max_pool2d(m[:, None], kernel_size=2, stride=2)[:, 0]          # [T, H/2, W/2]
    return (m > 0.5).reshape(-1)


def _log(w: float) -> float:
    w = max(0.0, min(MAX_WEIGHT, float(w)))
    return LOG_ZERO if w <= 0.0 else math.log(w)


def row_logweights(seq_len: int, target: tuple[int, int], region: torch.Tensor | None,
                   expression: torch.Tensor | None, occluder: torch.Tensor | None, *,
                   w_inside: float = 1.0, w_outside: float = 0.0, w_expression: float = 0.6,
                   p_expression: float = 1.4, w_occluder: float = 0.0,
                   closed_frames: torch.Tensor | None = None,
                   tokens_per_frame: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """log-weights per sequence row for (identity keys, performance keys). Only target-video rows change;
    w = O ? w_occ : (R ? (E ? w_expr : w_in) : w_out); p = E ? p_expr : 1.

    When ``closed_frames`` ([latent_t] bool from video-driven lip_motion_json) and ``tokens_per_frame`` are given,
    expression rows on sealed closed-lip frames automatically ease identity attention (x0.40) and strengthen
    driving-plate attention (x1.35, capped at MAX_WEIGHT) so an open-snarl reference image cannot stamp teeth
    onto a closed-lip frame while non-lip muzzle anatomy stays at full ``w_inside``."""
    lw = torch.zeros(seq_len)
    lp = torch.zeros(seq_len)
    a, b = target
    n = b - a

    def fit(x):
        if x is None:
            return None
        x = x.bool()
        if x.numel() >= n:
            return x[:n]
        return torch.cat([x, torch.zeros(n - x.numel(), dtype=torch.bool)])

    R, E, O = fit(region), fit(expression), fit(occluder)
    w = torch.full((n,), _log(w_inside))
    if R is not None:
        w = torch.where(R, w, torch.tensor(_log(w_outside)))
    if E is not None:
        inside_e = E if R is None else (E & R)
        w = torch.where(inside_e, torch.tensor(_log(w_expression)), w)
        lp[a:b] = torch.where(inside_e, torch.tensor(_log(p_expression)), torch.tensor(0.0))
        if closed_frames is not None and int(tokens_per_frame) > 0 and bool(closed_frames.any().item()):
            cf = closed_frames.bool().cpu()
            tpf = max(1, int(tokens_per_frame))
            lt = int(cf.shape[0])
            frame_idx = (torch.arange(n) // tpf).clamp_max(max(0, lt - 1))
            cl_row = cf[frame_idx] & inside_e
            if bool(cl_row.any().item()):
                # Ease identity on sealed closed-lip frames (x0.45, floor 0.15) while boosting
                # driving plate (x1.35, floor 1.50) so an open-snarl ref cannot stamp teeth onto closed lips.
                w_cl = _log(max(0.15, float(w_expression) * 0.45))
                p_cl = _log(min(MAX_WEIGHT, max(float(p_expression) * 1.35, 1.50)))
                w = torch.where(cl_row, torch.tensor(w_cl), w)
                lp[a:b] = torch.where(cl_row, torch.tensor(p_cl), lp[a:b])
    if O is not None:
        w = torch.where(O, torch.tensor(_log(w_occluder)), w)
    lw[a:b] = w
    return lw, lp


def column_flags(seq_len: int, spans: Sequence[tuple[int, int]]) -> torch.Tensor:
    f = torch.zeros(seq_len)
    for a, b in spans:
        f[a:b] = 1.0
    return f


def biased_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, logw: torch.Tensor, id_cols: torch.Tensor,
                     logp: torch.Tensor | None = None, perf_cols: torch.Tensor | None = None,
                     asym_rows: torch.Tensor | None = None, tgt_cols: torch.Tensor | None = None,
                     pose_logw: torch.Tensor | None = None, pose_cols: torch.Tensor | None = None,
                     other_logw: torch.Tensor | None = None, other_cols: torch.Tensor | None = None,
                     attention=None, **attn_kwargs) -> torch.Tensor:
    """q,k,v [B, heads, S, d] -> [B, heads, S, d], with the per-row bias carried on padded channels.
    `attention(q, k, v, scale=..., **attn_kwargs)` must return the HEAD layout [B, heads, S, d+PAD] (ComfyUI's
    attention_pytorch with skip_reshape=True, skip_output_reshape=True); default torch SDPA. The padded output
    channels are cut off here, so the caller reshapes a plain d-wide result."""
    B, H, S, d = q.shape
    s = math.sqrt(d)
    other_at = 3 + (int(pose_logw.shape[-1]) if pose_logw is not None and pose_cols is not None else 0)
    use_other = other_logw is not None and other_cols is not None
    pad = PAD if not use_other or other_at < PAD else 2 * PAD
    pq = torch.zeros(B, H, S, pad, dtype=q.dtype, device=q.device)
    pk = torch.zeros(B, H, S, pad, dtype=k.dtype, device=k.device)
    pq[..., 0] = logw.to(q.device, q.dtype)
    pk[..., 0] = (id_cols * s).to(k.device, k.dtype)
    if logp is not None and perf_cols is not None:
        pq[..., 1] = logp.to(q.device, q.dtype)
        pk[..., 1] = (perf_cols * s).to(k.device, k.dtype)
    if asym_rows is not None and tgt_cols is not None:
        pq[..., 2] = (asym_rows * LOG_ZERO).to(q.device, q.dtype)
        pk[..., 2] = (tgt_cols * s).to(k.device, k.dtype)
    if pose_logw is not None and pose_cols is not None:          # L9.450 #9: one channel per identity picture
        n = int(pose_logw.shape[-1])
        pq[..., 3:3 + n] = pose_logw.to(q.device, q.dtype)
        pk[..., 3:3 + n] = (pose_cols * s).to(k.device, k.dtype)
    if use_other:                                                 # L9.672: the videos that are not the performance
        pq[..., other_at] = other_logw.to(q.device, q.dtype)
        pk[..., other_at] = (other_cols * s).to(k.device, k.dtype)
    q2 = torch.cat([q, pq], dim=-1)
    k2 = torch.cat([k, pk], dim=-1)
    v2 = torch.cat([v, torch.zeros(B, H, S, pad, dtype=v.dtype, device=v.device)], dim=-1)
    if attention is None:
        out = F.scaled_dot_product_attention(q2, k2, v2, scale=1.0 / s)
    else:
        out = attention(q2, k2, v2, scale=1.0 / s, **attn_kwargs)
    return out[..., :d]


def describe(groups: RefGroups, region_rows: int, expr_rows: int, occ_rows: int, cfg: dict[str, Any]) -> str:
    if groups.problem:
        return f"H3 Identity Fusion: inactive - {groups.problem}."
    lines = [
        f"H3 Identity Fusion (experimental): identity = {len(groups.identity)} picture(s), "
        "performance reference = "
        + (f"<Video {int(cfg.get('performance_index', 0)) + 1}>" if groups.performance else "none") + ".",
        f"replacement region {region_rows} token rows: identity x{cfg['w_inside']:.2f} inside, "
        f"x{cfg['w_outside']:.2f} outside.",
    ]
    if expr_rows:
        lines.append(f"expression rows {expr_rows}: identity x{cfg['w_expression']:.2f}, "
                     f"performance x{cfg['p_expression']:.2f}.")
        if float(cfg.get("p_other", 1.0)) != 1.0:
            lines.append(f"other reference videos on those rows: x{cfg['p_other']:.2f}.")
    if occ_rows:
        lines.append(f"occluder rows {occ_rows}: identity x{cfg['w_occluder']:.2f}.")
    if cfg.get("asymmetric"):
        lines.append("asymmetric flow: reference rows do not read the target video.")
    lines.append(f"blocks {cfg['block_start']}-{cfg['block_end']}, steps {cfg['start_percent']:.0%}-"
                 f"{cfg['end_percent']:.0%}. Not A/B-tested on H3 weights.")
    return "\n".join(lines)


# ── pose-weighted multi-reference identity (L9.450 idea #9, experimental, opt-in) ─────────────────────────────────
# Tagged identity pictures (front / three-quarter / profile) are weighted per target frame by how close the plate's
# head yaw (and pitch, when given) is to each picture's tag. Each picture gets its own padded head channel (3..7), so
# the bias stays exact and rank-1 per picture: q'[3+p] = log m_p(frame of row), k'[3+p] = s * [key in picture p].

POSE_MAX_PICTURES = PAD - 3
POSE_TAGS = {"front": 0.0, "three_quarter": 45.0, "3/4": 45.0, "profile": 90.0}
_ANGLE_FORMS = ("front, three_quarter (or 3/4), profile, any, or a yaw in degrees such as 45 / +45 / -45, "
                "each optionally followed by :pitch (e.g. front:15 or 0:-20)")


def parse_reference_angles(text: str, n_pictures: int) -> list[tuple[float | None, float | None, bool]] | None:
    """'front, 3/4, profile' -> [(yaw, pitch, signed), ...], one per identity picture in order; '' -> None (off).
    Named tags and unsigned numbers compare against |yaw|; a number with a leading + / - against the signed yaw.
    'any' -> (None, None, False): that picture keeps weight 1 on every frame."""
    if text is None or not str(text).strip():
        return None
    entries = [e.strip() for e in str(text).split(",")]
    if len(entries) != int(n_pictures):
        raise ValueError(f"reference_angles lists {len(entries)} entr{'y' if len(entries) == 1 else 'ies'} but the "
                         f"positive has {n_pictures} identity picture(s) (<Picture N>); give one per picture, in "
                         f"order: {_ANGLE_FORMS}.")
    if n_pictures > POSE_MAX_PICTURES:
        raise ValueError(f"pose-weighted identity handles at most {POSE_MAX_PICTURES} identity pictures; the positive "
                         f"has {n_pictures}. Clear reference_angles or use fewer pictures.")
    out: list[tuple[float | None, float | None, bool]] = []
    for e in entries:
        low = e.lower()
        if low == "any":
            out.append((None, None, False))
            continue
        head, _, tail = low.partition(":")
        head = head.strip()
        try:
            pitch = float(tail) if tail.strip() else None
            if head in POSE_TAGS:
                yaw, signed = POSE_TAGS[head], False
            else:
                yaw, signed = float(head), head[:1] in "+-"
            if not (math.isfinite(yaw) and (pitch is None or math.isfinite(pitch))):
                raise ValueError
        except ValueError:
            raise ValueError(f"reference_angles entry {e!r} is not understood; use {_ANGLE_FORMS}.") from None
        out.append((yaw, pitch, signed))
    return out


def yaw_from_pose_keypoint(pose_keypoint, person_index: int = 0, gate: float = 0.3):
    """POSE_KEYPOINT -> (yaw, pitch) per frame in degrees. APPROXIMATE: yaw is the nose-position ratio between the
    two jaw ends of the dlib-68 face (nose tip 30, jaw 0 and 16): asin(2r - 1), 0 = frontal, +-90 = profile. Not a
    solvePnP head pose. Pitch is always NaN here - a 2D 68-point face carries no reliable pitch; give pitch through
    head_pose_json. NaN yaw where a point is under the confidence gate or the face is missing."""
    import numpy as np

    from .pose_interop import pose_keypoint_to_wholebody
    from .swap_regions import FACE

    kps, _canvas = pose_keypoint_to_wholebody(pose_keypoint, person_index=int(person_index), canvas=None)
    t = int(kps.shape[0])
    yaw = np.full(t, np.nan)
    j0, j16, nose = FACE[0], FACE[0] + 16, FACE[0] + 30
    for i in range(t):
        a, b, n = kps[i, j0], kps[i, j16], kps[i, nose]
        if min(float(a[2]), float(b[2]), float(n[2])) <= gate:
            continue
        width = float(b[0]) - float(a[0])
        if abs(width) <= 1e-6:
            continue
        r = (float(n[0]) - float(a[0])) / width
        yaw[i] = math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * r - 1.0))))
    return yaw, np.full(t, np.nan)


def parse_head_pose_json(text: str):
    """Per-frame head pose JSON -> (yaw, pitch) arrays. Each frame: {"yaw": y, "pitch": p} (pitch optional / null),
    [y, p], or a number y. null yaw = no face on that frame."""
    import json

    import numpy as np

    try:
        data = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"head_pose_json is not valid JSON ({exc}).") from None
    if not isinstance(data, list) or not data:
        raise ValueError('head_pose_json must be a non-empty JSON list, one entry per frame: {"yaw": 30, "pitch": -5}, '
                         "[30, -5] or 30.")

    def num(v):
        if v is None:
            return float("nan")
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError
        return float(v)

    yaw, pitch = np.full(len(data), np.nan), np.full(len(data), np.nan)
    for i, f in enumerate(data):
        try:
            if isinstance(f, dict):
                yaw[i], pitch[i] = num(f.get("yaw")), num(f.get("pitch"))
            elif isinstance(f, (list, tuple)) and 1 <= len(f) <= 2:
                yaw[i] = num(f[0])
                pitch[i] = num(f[1]) if len(f) == 2 else float("nan")
            else:
                yaw[i] = num(f)
        except ValueError:
            raise ValueError(f"head_pose_json frame {i} ({f!r}) is not understood; use "
                             '{"yaw": 30, "pitch": -5}, [30, -5] or 30.') from None
    return yaw, pitch


def _to_latent_frames(x, latent_t: int):
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    t = int(x.shape[0])
    if t == latent_t:
        return x
    from .h3_grid import h3_pixel_frame_groups
    h3_groups = h3_pixel_frame_groups(t)
    if len(h3_groups) == latent_t:
        out = []
        for a, b in h3_groups:
            seg = x[a:b]
            seg = seg[np.isfinite(seg)]
            out.append(float(seg.mean()) if seg.size else float("nan"))
        return np.asarray(out)
    idx = torch.linspace(0, t - 1, latent_t).round().long().numpy()
    return x[idx]


def pose_frame_multipliers(yaw, pitch, ref_angles, latent_t: int, sigma_deg: float) -> torch.Tensor:
    """[latent_t, P] attention multipliers per identity picture. Pose-tagged pictures get a Gaussian kernel on the
    angle distance, normalised so their mean multiplier is 1 (identity mass kept, only shifted between pictures);
    'any' pictures stay 1; a frame without a pose keeps every multiplier at 1."""
    import numpy as np

    lt, P = int(latent_t), len(ref_angles)
    y = _to_latent_frames(yaw, lt)
    p = _to_latent_frames(pitch, lt) if pitch is not None else np.full(lt, np.nan)
    tagged = [i for i, a in enumerate(ref_angles) if a[0] is not None]
    out = torch.ones(lt, P, dtype=torch.float32)
    sig2 = 2.0 * float(sigma_deg) ** 2
    for f in range(lt):
        if not tagged or not math.isfinite(float(y[f])):
            continue
        k = []
        for i in tagged:
            ya, pa, signed = ref_angles[i]
            yy = float(y[f]) if signed else abs(float(y[f]))
            d2 = (yy - ya) ** 2
            if pa is not None and math.isfinite(float(p[f])):
                d2 += (float(p[f]) - pa) ** 2
            k.append(math.exp(-d2 / sig2))
        tot = sum(k)
        if tot < 1e-12:
            continue
        for i, kv in zip(tagged, k):
            out[f, i] = max(0.0, min(MAX_WEIGHT, len(tagged) * kv / tot))
    return out


def aperture_ref_multipliers(
    aperture_t: torch.Tensor | None,
    closed_t: torch.Tensor | None,
    n_pictures: int,
) -> torch.Tensor | None:
    """[latent_t, P] per-frame attention multipliers routing open (<Picture 1>) vs closed (<Picture 2>) refs.

    When 2+ identity pictures are wired and `lip_motion_json` provides driving-plate `aperture_t` in [0, 1]
    and `closed_t` bool:
      - Picture 0 (<Picture 1>, open/primary): 0.15 + 1.70 * a  (0.10 when strictly closed)
      - Picture 1 (<Picture 2>, closed/resting): 1.85 - 1.70 * a  (1.90 when strictly closed)
      - Pictures >= 2: 1.0 (untouched)
    Mean weight across Pictures 0..1 stays 1.0 on every frame so total identity attention mass is conserved.
    """
    P = int(n_pictures)
    if aperture_t is None or P < 2 or int(aperture_t.numel()) <= 0:
        return None
    ap = aperture_t.detach().float().clamp(0.0, 1.0).cpu().reshape(-1)
    lt = int(ap.shape[0])
    out = torch.ones((lt, P), dtype=torch.float32)
    w0 = 0.15 + 1.70 * ap
    w1 = 1.85 - 1.70 * ap
    if closed_t is not None and int(closed_t.numel()) == lt:
        cl = closed_t.detach().bool().cpu().reshape(-1)
        w0 = torch.where(cl, torch.full_like(w0, 0.10), w0)
        w1 = torch.where(cl, torch.full_like(w1, 1.90), w1)
    out[:, 0] = w0
    out[:, 1] = w1
    return out


def pose_row_logweights(seq_len: int, target: tuple[int, int], mult: torch.Tensor,
                        tokens_per_frame: int) -> torch.Tensor:
    """[S, P] log multipliers: target row -> its latent frame's multipliers; every other row 0."""
    lt, P = int(mult.shape[0]), int(mult.shape[1])
    out = torch.zeros(seq_len, P)
    a, b = target
    tpf = max(1, int(tokens_per_frame))
    frames = (torch.arange(b - a) // tpf).clamp_max(lt - 1)
    logm = torch.tensor([[_log(float(v)) for v in row] for row in mult.tolist()]).reshape(lt, P)
    out[a:b] = logm[frames]
    return out


def describe_pose(ref_angles, yaw, sigma_deg: float, source: str) -> str:
    import numpy as np

    y = np.asarray(yaw, dtype=np.float64)
    ok = np.isfinite(y)
    tags = ", ".join("any" if a[0] is None else (f"{'+' if a[2] and a[0] >= 0 else ''}{a[0]:g}"
                                                 + (f":{a[1]:g}" if a[1] is not None else ""))
                     for a in ref_angles)
    rng = f"yaw {np.min(y[ok]):.0f}..{np.max(y[ok]):.0f} deg" if ok.any() else "no yaw found"
    return (f"Pose-weighted identity (experimental): pictures tagged [{tags}] (deg), sharpness {sigma_deg:g} deg; "
            f"head pose from {source}: {int(ok.sum())}/{y.size} frame(s) with a pose, {rng}. Frames without a pose "
            "keep every picture at x1. Approximate yaw (nose-position ratio when from keypoints); not A/B-tested on "
            "H3 weights.")
