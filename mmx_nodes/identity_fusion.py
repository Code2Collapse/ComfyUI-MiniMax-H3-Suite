"""H3 Identity Fusion Controller (experimental) - C2C L8.26, owner A12 s1.2.

Controls WHERE, WHEN and HOW the character's identity enters H3 instead of HOW MUCH reference there is (RefMod's job,
C2C L8.29): per target-video token row, a multiplier on the attention that goes to the identity pictures
(<Picture N>), and optionally to the performance reference (the cropped plate, <Video 1>), in chosen blocks and a
sigma window. Inside the replacement region identity flows; outside it does not (no identity on the background or a
second person); on mouth / eye rows identity is eased and the plate's performance strengthened; on an occluder (a hand
over the face) identity is off.

Wiring follows NegPiP: an `optimized_attention_override` keyed off `transformer_options["minimax_h3_layout"]`, so no
DiT block is reserved and Block Cache / Spectrum keep working. Active blocks run ComfyUI's attention_pytorch with the
bias on padded head channels (exact; no S x S mask). Design: C2C docs/research/l826_identity_fusion_controller.md.
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

import torch
from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.identity_fusion import (  # noqa: E402
    POSE_MAX_PICTURES,
    aperture_ref_multipliers,
    biased_attention,
    column_flags,
    describe,
    describe_pose,
    parse_head_pose_json,
    parse_reference_angles,
    pose_frame_multipliers,
    pose_row_logweights,
    ref_groups,
    row_logweights,
    token_mask,
    yaw_from_pose_keypoint,
)
from mmx_utils.attention_chain import without_core_backend  # noqa: E402
from mmx_utils.negpip import in_sigma_window  # noqa: E402
from mmx_utils.sampling_guard import TARA_KEY, attention_hook_warnings  # noqa: E402
from mmx_utils.token_count import describe_tokens, latent_grid_of_mask, target_tokens  # noqa: E402

_LOG = logging.getLogger(__name__)
PLAN_KEY = "mmx_identity_fusion"


class _Plan:
    def __init__(self, ref_kinds, region, expression, occluder, cfg, sigmas, pose=None, lip_motion_json: str = ""):
        self.ref_kinds = list(ref_kinds)
        self.pose = pose                                        # L9.450 #9: (ref_angles, yaw, pitch, sigma) or None
        self.region, self.expression, self.occluder = region, expression, occluder
        self.cfg = cfg
        self.sigma_start, self.sigma_end, self.sigma_expr = sigmas
        self.lip_motion_json = str(lip_motion_json or "")


class _FusionAttention:
    """Stands in for `optimized_attention`. ComfyUI hands an override `(func, q, k, v, heads, **kwargs)` with the q/k/v
    containers already unwrapped (we have no `container_function`), `v` shaped [B, heads, S, d]."""

    def __init__(self, plan: _Plan, inner=None):
        self.plan = plan
        self.inner = inner
        self._cache: dict = {}
        self._warned = False
        self.stats = {"biased": 0, "passed": 0}

    def _bias(self, layout, device, dtype, with_expression: bool, no_pictures: bool = False):
        key = (getattr(layout, "signature", None), layout.seq_len, str(device), dtype, with_expression, no_pictures)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        p = self.plan
        # reference guidance's second pass has no pictures: the plate weights must be the same in both passes, or the
        # guidance also amplifies the plate's own mouth
        kinds = [k for k in p.ref_kinds if k != "image"] if no_pictures else p.ref_kinds
        groups = ref_groups(kinds, layout.segments, int(p.cfg.get("performance_index", 0)))
        problem = groups.problem and not (no_pictures and not groups.identity and groups.refs)
        if problem or groups.target is None:
            self._cache[key] = False
            return False
        _text_len, lt, lh, lw, _audio = layout.signature
        S = layout.seq_len
        region = token_mask(p.region, lt, lh, lw)
        expr = token_mask(p.expression, lt, lh, lw) if with_expression else None
        occ = token_mask(p.occluder, lt, lh, lw)
        c = p.cfg
        ap_t = None
        closed_t = None
        if p.lip_motion_json:
            from mmx_utils.lip_steering import parse_lip_signals
            ap_t, _, closed_t = parse_lip_signals(p.lip_motion_json, int(lt))
        # with an open and a closed picture the closed one is already chosen on those frames: easing it there and
        # raising the plate would bring the plate's own mouth back
        routed = p.pose is None and len(groups.identity) >= 2
        closed_for_expr = closed_t if with_expression and not routed else None
        tpf = (int(lh) // 2) * (int(lw) // 2)
        # Long-clip (<Video 1>) softmax dilution guard: scale ONLY w_inside (non-lip structure/skin) gently when a
        # driving video has > 28x more tokens than <Picture 1>. NEVER amplify w_expression on mouth/lip tokens,
        # otherwise a static snarling/open <Picture 1> stamps open teeth onto closed or rounded-'O' lip frames!
        w_in = float(c["w_inside"])
        w_ex = float(c["w_expression"])
        id_tok = sum(b - a for a, b in groups.identity)
        perf_tok = sum(b - a for a, b in groups.performance)
        if c.get("long_clip_boost", True) and id_tok > 0 and perf_tok > 28 * id_tok and w_in > 1.0:
            len_boost = min(2.0, math.sqrt(perf_tok / float(28 * id_tok)))
            w_in = w_in * len_boost
            _LOG.info("H3 Identity Fusion: identity_inside %.2f raised to %.2f (x%.2f, long_clip_boost: %d plate "
                      "tokens for %d identity tokens).", float(c["w_inside"]), w_in, len_boost, perf_tok, id_tok)
        logw, logp = row_logweights(S, groups.target, region, expr, occ, w_inside=w_in,
                                    w_outside=c["w_outside"], w_expression=w_ex,
                                    p_expression=c["p_expression"], w_occluder=c["w_occluder"],
                                    closed_frames=closed_for_expr, tokens_per_frame=tpf)
        bias = {
            "logw": logw.to(device, dtype), "id_cols": column_flags(S, groups.identity).to(device, dtype),
            "logp": logp.to(device, dtype) if groups.performance else None,
            "perf_cols": column_flags(S, groups.performance).to(device, dtype) if groups.performance else None,
            "asym_rows": column_flags(S, groups.refs).to(device, dtype) if c.get("asymmetric") else None,
            "tgt_cols": column_flags(S, [groups.target]).to(device, dtype) if c.get("asymmetric") else None,
        }
        bias["pose_logw"], bias["pose_cols"] = (None, None) if no_pictures else self._pose_bias(
            groups, layout, S, device, dtype, ap_t=ap_t, closed_t=closed_t)
        p_other = float(c.get("p_other", 1.0))
        if groups.other and expr is not None and p_other != 1.0:
            bias["other_logw"] = row_logweights(S, groups.target, region, expr, None, w_expression=1.0,
                                                p_expression=p_other)[1].to(device, dtype)
            bias["other_cols"] = column_flags(S, groups.other).to(device, dtype)
        if len(self._cache) >= 8:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = bias
        return bias

    def _pose_bias(self, groups, layout, S, device, dtype, ap_t=None, closed_t=None):
        pose = self.plan.pose
        if pose is None:
            if ap_t is not None and len(groups.identity) >= 2:
                spans = groups.identity[:POSE_MAX_PICTURES]
                mult = aperture_ref_multipliers(ap_t, closed_t, len(spans))
                if mult is not None:
                    _text_len, _lt, lh, lw, _audio = layout.signature
                    logw = pose_row_logweights(S, groups.target, mult, (int(lh) // 2) * (int(lw) // 2))
                    cols = torch.stack([column_flags(S, [span]) for span in spans], dim=-1)
                    return logw.to(device, dtype), cols.to(device, dtype)
            return None, None
        ref_angles, yaw, pitch, sigma = pose
        if len(groups.identity) != len(ref_angles):
            if not self._warned:
                self._warned = True
                _LOG.warning("H3 Identity Fusion: %d identity picture segment(s) but %d reference_angles; pose "
                             "weighting skipped.", len(groups.identity), len(ref_angles))
            return None, None
        _text_len, lt, lh, lw, _audio = layout.signature
        mult = pose_frame_multipliers(yaw, pitch, ref_angles, int(lt), float(sigma))
        logw = pose_row_logweights(S, groups.target, mult, (int(lh) // 2) * (int(lw) // 2))
        cols = torch.stack([column_flags(S, [span]) for span in groups.identity], dim=-1)
        return logw.to(device, dtype), cols.to(device, dtype)

    def _active(self, v: torch.Tensor, opts: dict):
        layout = opts.get("minimax_h3_layout")
        if layout is None or v.ndim != 4 or v.shape[2] != getattr(layout, "seq_len", -1):
            return None                                        # not the H3 DiT (the token refiner is shorter)
        cou = opts.get("cond_or_uncond")
        if cou is not None and 0 not in cou:
            return None                                        # the negative pass alone: never biased
        c = self.plan.cfg
        bi = opts.get("block_index")
        if bi is not None and not (c["block_start"] <= int(bi) <= (c["block_end"] if c["block_end"] >= 0 else 10 ** 6)):
            return None
        sigma = None
        sig = opts.get("sigmas")
        if sig is not None:
            try:
                sigma = float(torch.as_tensor(sig).flatten()[0].item())
            except Exception:  # noqa: BLE001 - a weird sigma must not kill sampling
                sigma = None
        if sigma is not None and not in_sigma_window(sigma, self.plan.sigma_start, self.plan.sigma_end):
            return None
        with_expr = self.plan.expression is not None and (sigma is None or sigma <= self.plan.sigma_expr + 1e-6)
        bias = self._bias(layout, v.device, v.dtype, with_expr, bool(opts.get("mmx_ref_guidance_noref", False)))
        return bias or None

    def __call__(self, func, *args, **kwargs):
        opts = kwargs.get("transformer_options") or {}
        bias = None
        if len(args) >= 4 and isinstance(args[2], torch.Tensor):
            try:
                bias = self._active(args[2], opts)
            except Exception as e:  # noqa: BLE001
                if not self._warned:
                    self._warned = True
                    _LOG.warning("H3 Identity Fusion disabled itself: %s", e)
                bias = None
        if bias is None:
            self.stats["passed"] += 1
            if self.inner is not None:
                return self.inner(func, *args, **kwargs)
            return func(*args, **kwargs)

        cou = list((kwargs.get("transformer_options") or {}).get("cond_or_uncond") or [0])
        if len(cou) > 1 and any(c != 0 for c in cou):
            # real CFG with the positive and the negative in ONE batch (R7, docs/PLAN_h3_replacement_quality.md): the
            # positive chunks get the bias, every other chunk runs the plain attention; the batch is put back in order
            q, k, v = args[0], args[1], args[2]
            n = int(q.shape[0]) // len(cou)
            if n * len(cou) != int(q.shape[0]):
                return self._plain(func, *args, **kwargs)
            parts = []
            for c_i, c in enumerate(cou):
                sl = slice(c_i * n, (c_i + 1) * n)
                sub = (q[sl], k[sl], v[sl]) + tuple(args[3:])
                # an inner override (NegPiP) sees its own chunk's cond_or_uncond, matching the tensors it gets
                kw = dict(kwargs, transformer_options=dict(kwargs.get("transformer_options") or {},
                                                           cond_or_uncond=[c]))
                parts.append(self._biased(bias, *sub, **kw) if c == 0 else self._plain(func, *sub, **kw))
            return torch.cat(parts, dim=0)
        return self._biased(bias, *args, **kwargs)

    def _plain(self, func, *args, **kwargs):
        if self.inner is not None:
            return self.inner(func, *args, **kwargs)
        return func(*args, **kwargs)

    def _biased(self, bias, *args, **kwargs):
        from comfy.ldm.modules.attention import attention_pytorch

        q, k, v, heads = args[0], args[1], args[2], args[3]
        want_heads_layout = bool(kwargs.get("skip_output_reshape"))
        kw = {key: val for key, val in kwargs.items() if key not in ("scale", "skip_reshape", "skip_output_reshape", "mask")}
        kw["_inside_attn_wrapper"] = True                      # never re-enter the override chain

        def attention(q2, k2, v2, scale, **_):
            call_kw = dict(kw, scale=scale, skip_reshape=True, skip_output_reshape=True)
            if self.inner is not None:                         # NegPiP & co. still see their rows (padded v)
                return self.inner(attention_pytorch, q2, k2, v2, heads, **call_kw)
            return attention_pytorch(q2, k2, v2, heads, **call_kw)

        out = biased_attention(q, k, v, logw=bias["logw"], id_cols=bias["id_cols"], logp=bias["logp"],
                               perf_cols=bias["perf_cols"], asym_rows=bias["asym_rows"], tgt_cols=bias["tgt_cols"],
                               pose_logw=bias.get("pose_logw"), pose_cols=bias.get("pose_cols"),
                               other_logw=bias.get("other_logw"), other_cols=bias.get("other_cols"),
                               attention=attention)
        self.stats["biased"] += 1
        if want_heads_layout:
            return out
        b, h, s, d = out.shape
        return out.transpose(1, 2).reshape(b, s, h * d)


def _visual_ref_kinds(positive) -> list[str]:
    for item in positive or []:
        extra = item[1] if isinstance(item, (list, tuple)) and len(item) > 1 else {}
        refs = (extra or {}).get("minimax_refs")
        if refs:
            return [str(r.get("kind", "")) for r in refs]
    return []


class MiniMaxH3_IdentityFusion(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_IdentityFusion",
            display_name="H3 Identity Fusion Controller (experimental)",
            category="MiniMax H3/Conditioning",
            description=(
                "Where, when and how the character's identity enters H3: identity attention only inside the "
                "replacement region, eased on mouth / eye rows (the plate's performance strengthened there), off on "
                "occluders, in chosen blocks and steps. Use with RefMod or plain references - it weights attention, "
                "not the reference latents. Experimental: not A/B-tested on H3 weights."
            ),
            inputs=[
                io.Model.Input("model", tooltip="The H3 model, after Mask-Aware ControlNet if you use one."),
                io.Conditioning.Input("positive", tooltip="The positive from Reference to Video: it tells which "
                                      "references are the identity pictures and which is the plate video."),
                io.Mask.Input("replacement_mask", tooltip="Latent-space mask of the region to replace - H3 Mask To "
                              "Latent Space of head_room_masks, the same one Masked Replace uses."),
                io.Mask.Input("expression_mask", optional=True,
                              tooltip="Latent-space mouth + eyes mask of the PLATE (e.g. H3 Swap Control render -> "
                                      "mask -> Mask To Latent Space). There identity is eased so the performance "
                                      "comes through."),
                io.Mask.Input("occluder_mask", optional=True,
                              tooltip="Latent-space mask of things in front of the face (hands, hair, props): no "
                                      "identity there."),
                io.Boolean.Input("enabled", default=True,
                                 tooltip="Switches only the identity weighting (identity_inside, plate_on_expression and "
                                         "the other weights). Off does not switch the whole node off: flow_sync_mode "
                                         "(TARA and the others), reference_guidance and the lip steering keep working "
                                         "when they are set. For a full bypass also set flow_sync_mode to off, or "
                                         "bypass the node."),
                io.Float.Input("identity_inside", default=1.0, min=0.0, max=4.0, step=0.05, optional=True,
                               tooltip="Multiplier on the attention to the identity pictures inside the region.",
                               extra_dict={"c2c_show_if": {"enabled": [True]}}),
                io.Float.Input("identity_outside", default=0.0, min=0.0, max=4.0, step=0.05, optional=True,
                               tooltip="Outside the region. 0 keeps identity off the background and other people.",
                               extra_dict={"c2c_show_if": {"enabled": [True]}}),
                io.Float.Input("identity_on_expression", default=0.6, min=0.0, max=4.0, step=0.05,
                               optional=True,
                               tooltip="Multiplier on the attention to the identity pictures on expression_mask "
                                       "rows inside the region, from expression_from on. 0 = no identity there; "
                                       "needs expression_mask.",
                               extra_dict={"c2c_section": "Expression", "c2c_show_if": {"enabled": [True]}}),
                io.Float.Input("plate_on_expression", default=1.4, min=0.0, max=4.0, step=0.05,
                               tooltip="Multiplier on the attention to the plate video (<Video 1>) on mouth / eye "
                                       "rows.",
                                       optional=True,
                                       extra_dict={"c2c_section": "Expression", "c2c_show_if": {"enabled": [True]}}),
                io.Float.Input("identity_on_occluder", default=0.0, min=0.0, max=4.0, step=0.05,
                               optional=True,
                               tooltip="Multiplier on the attention to the identity pictures on occluder_mask rows; "
                                       "overrides the region and expression values. 0 = no identity on occluders; "
                                       "needs occluder_mask.",
                               extra_dict={"c2c_section": "Expression", "c2c_show_if": {"enabled": [True]}}),
                io.Float.Input("expression_from", default=0.4, min=0.0, max=1.0, step=0.05,
                               tooltip="Expression easing starts at this fraction of the steps (fine detail is late).",
                               optional=True,
                               extra_dict={"c2c_section": "Expression", "c2c_show_if": {"enabled": [True]}}),
                io.Float.Input("start_percent", default=0.0, min=0.0, max=1.0, step=0.05,
                               optional=True,
                               tooltip="Fraction of the sampling schedule (0 = first, noisiest step) where the "
                                       "weighting starts; converted to a sigma by the model. Outside the "
                                       "start..end window attention is unchanged.",
                               extra_dict={"c2c_section": "Schedule", "c2c_show_if": {"enabled": [True]}}),
                io.Float.Input("end_percent", default=1.0, min=0.0, max=1.0, step=0.05,
                               optional=True,
                               tooltip="Fraction of the sampling schedule where the weighting stops (1 = through "
                                       "the last step); converted to a sigma by the model.",
                               extra_dict={"c2c_section": "Schedule", "c2c_show_if": {"enabled": [True]}}),
                io.Int.Input("block_start", default=0, min=0, max=200,
                             optional=True,
                             tooltip="First DiT block index (0-based) whose attention is weighted; earlier blocks "
                                     "run unchanged. Works with block_end.",
                             extra_dict={"c2c_section": "Blocks", "c2c_show_if": {"enabled": [True]}}),
                io.Int.Input("block_end", default=-1, min=-1, max=200, tooltip="-1 = the last block.",
                             optional=True, extra_dict={"c2c_section": "Blocks", "c2c_show_if": {"enabled": [True]}}),
                io.Boolean.Input("asymmetric_flow", default=False,
                                 tooltip="References do not read the noisy target video (ContextAnyone's idea; "
                                         "untested on H3).",
                                         optional=True,
                                         extra_dict={"c2c_section": "Blocks", "c2c_show_if": {"enabled": [True]}}),
                io.Float.Input("reference_guidance", default=0.0, min=0.0, max=3.0, step=0.05, optional=True,
                               tooltip="Decoupled reference guidance (experimental, opt-in): v + w * (v(with "
                                       "references) - v(without references)); keyframes / the I2V first frame stay "
                                       "in both passes. 0 = off, nothing installed. Above 0 costs one extra model "
                                       "pass per step inside the window; works at cfg 1 (turbo) and independently "
                                       "of 'enabled'. Not A/B-tested on H3 weights; high values may copy the "
                                       "reference's pose/background.",
                               extra_dict={"c2c_section": "Reference guidance"}),
                io.Float.Input("guidance_start_percent", default=0.0, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="Fraction of the schedule (0 = first, noisiest step) where reference guidance "
                                       "starts (guidance interval).",
                               extra_dict={"c2c_section": "Reference guidance"}),
                io.Float.Input("guidance_end_percent", default=1.0, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="Fraction of the schedule where reference guidance stops (1 = through the "
                                       "last step). Outside the window no extra pass runs.",
                               extra_dict={"c2c_section": "Reference guidance"}),
                # L9.450 #9 - appended, optional; empty reference_angles = off (bit-identical to before)
                io.String.Input("reference_angles", default="", optional=True,
                                tooltip="Experimental, opt-in. Tag each identity picture (<Picture N>, in order), "
                                        "comma-separated: front, three_quarter (or 3/4), profile, any, or a yaw in "
                                        "degrees (45 = either side, +45 / -45 = that side), optionally :pitch "
                                        "(front:15). Each target frame then weights the pictures by how close the "
                                        "plate's head pose is to their tag. Empty = off. Needs head_pose or "
                                        "head_pose_json. Not A/B-tested on H3 weights.",
                                extra_dict={"c2c_section": "Pose-weighted identity (experimental)", "c2c_show_if": {"enabled": [True]}}),
                io.Custom("POSE_KEYPOINT").Input("head_pose", optional=True,
                                                 tooltip="Plate pose (whole-body POSE_KEYPOINT with face points, the "
                                                         "one H3 Swap Control takes). Yaw is APPROXIMATE (nose "
                                                         "position between the jaw ends); no pitch from keypoints. "
                                                         "Used only with reference_angles.",
                                                 extra_dict={"c2c_section": "Pose-weighted identity (experimental)", "c2c_show_if": {"enabled": [True]}}),
                io.String.Input("head_pose_json", default="", optional=True,
                                tooltip='Per-frame head pose in degrees, a JSON list: {"yaw": 30, "pitch": -5}, '
                                        '[30, -5] or 30 per frame (null = no face). Wins over head_pose. Used only '
                                        "with reference_angles.",
                                extra_dict={"c2c_section": "Pose-weighted identity (experimental)", "c2c_show_if": {"enabled": [True]}}),
                io.Float.Input("pose_sharpness_deg", default=30.0, min=5.0, max=90.0, step=1.0, optional=True,
                               tooltip="Angle spread of each picture's weight (Gaussian sigma, degrees): small = "
                                       "the nearest picture dominates, large = a soft blend. Used only with "
                                       "reference_angles.",
                               extra_dict={"c2c_section": "Pose-weighted identity (experimental)", "c2c_show_if": {"enabled": [True]}}),
                # Audio-free Video Lip Steering (OmniSync DS-CFG + FlowDirector delta steer + Closed-Lip Lock + Live QC)
                io.String.Input("lip_motion_json", default="", optional=True,
                                tooltip="Optional 100% video-driven lip_motion_json from H3 Swap Control (audio-free). "
                                        "Drives dynamic OmniSync DS-CFG velocity modulation, closed-lip locking, and "
                                        "live mid-sampling lip correlation QC.",
                                extra_dict={"c2c_section": "Lip Sync Steering (Audio-Free)"}),
                io.Float.Input("mouth_cfg_boost", default=0.0, min=0.0, max=3.0, step=0.05, optional=True,
                               tooltip="OmniSync DS-CFG (NeurIPS 2025): extra CFG boost applied strictly inside "
                                       "expression_mask (mouth latent tokens), modulated per frame by video lip "
                                       "velocity. Works only when the sampler cfg is above 1; at cfg 1 it does nothing. "
                                       "0.0 = off. Useful range: 0.4 - 1.2.",
                               extra_dict={"c2c_section": "Lip Sync Steering (Audio-Free)"}),
                io.Latent.Input("driving_video_latent", optional=True,
                                tooltip="Optional VAE-encoded cropped driving plate LATENT for lip_flow_steer. Couples "
                                        "low-frequency temporal mouth opening deltas without copying human skin texture.",
                                extra_dict={"c2c_section": "Lip Sync Steering (Audio-Free)"}),
                io.Float.Input("lip_flow_steer", default=0.0, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="FlowDirector / TWiG low-frequency temporal mouth delta coupling on x0_hat "
                                       "inside expression_mask (needs driving_video_latent). 0.0 = off. Useful: 0.25-0.6.",
                               extra_dict={"c2c_section": "Lip Sync Steering (Audio-Free)"}),
                io.Float.Input("closed_lip_lock", default=0.0, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="Softens fine teeth / mouth-cavity detail where lip_motion_json reports sealed lips. It does "
                                       "not close the lips, and it acts only on time blocks (up to 4 frames) in which every "
                                       "frame is sealed, so very short closures are skipped. 0.0 = off. Useful: 0.4-0.8.",
                               extra_dict={"c2c_section": "Lip Sync Steering (Audio-Free)"}),
                io.Boolean.Input("live_lip_qc", default=False, optional=True,
                                 tooltip="At ~35-55% of sampling, measures live Pearson correlation r between x0_hat "
                                         "mouth activity and lip_motion_json (<1 ms), streams it to the node UI, and "
                                         "raises the mouth CFG boost for the remaining steps if r < 0.70. The raise needs a "
                                         "sampler cfg above 1; at cfg 1 it only measures.",
                                 extra_dict={"c2c_section": "Lip Sync Steering (Audio-Free)"}),
                # Native Non-Viggle 3D FlowSync Edit (TARA Redistribute Lip-Lock + TARA-H3 RoPE Align + FlowEdit + Q/K Lock)
                io.Combo.Input("flow_sync_mode", options=["off", "tara_redistribute", "tara_rope_align", "rope_align_only", "video_contrastive", "flow_edit_qk", "rf_inversion_qk", "guide_release", "guide_release_tara"],
                               default="off", optional=True,
                               tooltip="Zero-Viggle native 3D video editing & audio-free pin-to-pin lip-sync directly inside "
                                       "stock SamplerCustomAdvanced (works on pure base minimax_h3_ref2va_bf16 at 1x speed!). "
                                       "off = normal sampling (bit-identical). "
                                       "tara_redistribute = RECOMMENDED no-LoRA 1x-speed mass-conserving diagonal temporal attention "
                                       "on <Video 1> (keeps native RoPE so human skin/beard never bleeds, while locking "
                                       "every frame's lip parting, 'O'-rounding, and closures 1:1 to <Video 1>!). "
                                       "tara_rope_align = TRUE TARA-H3: translates <Video 1> temporal RoPE onto the target clock "
                                       "+ bounded quadratic temporal penalty (ideal with motion_transfer_tara_v1.0 LoRA!). "
                                       "rope_align_only = 1:1 <Video 1> RoPE alignment. "
                                       "video_contrastive = RoPE-aligned contrastive guidance. "
                                       "flow_edit_qk / rf_inversion_qk = FlowEdit / RF-Inversion + Q/K lock.",
                               extra_dict={"c2c_section": "FlowSync 3D Edit (Non-Viggle)"}),
                io.Conditioning.Input("source_positive", optional=True,
                                      tooltip="Unbiased source conditioning describing the original driving plate "
                                              "(with <Video 1> wired for video_contrastive, NO edit image). If unwired, "
                                              "automatically strips ONLY identity images (<Image N>) and keyframes from "
                                              "positive while KEEPING <Video 1> intact for 0-lag contrastive motion lock!",
                                      extra_dict={"c2c_section": "FlowSync 3D Edit (Non-Viggle)", "c2c_show_if": {"flow_sync_mode": ["video_contrastive", "flow_edit_qk", "rf_inversion_qk"]}}),
                io.Float.Input("flow_delta_scale", default=1.0, min=0.25, max=5.0, step=0.05, optional=True,
                               tooltip="Guidance / <Video 1> mass multiplier: for tara_redistribute use 1.15-1.65 "
                                       "(mass-conserving diagonal lip-lock weight); for video_contrastive use 2.0-3.5; "
                                       "for flow_edit_qk use 1.0-1.35.",
                               extra_dict={"c2c_section": "FlowSync 3D Edit (Non-Viggle)", "c2c_show_if": {"flow_sync_mode": ["tara_redistribute", "tara_rope_align", "guide_release_tara", "video_contrastive", "flow_edit_qk"]}}),
                io.Float.Input("qk_motion_lock", default=0.60, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="Motion lock tightness. For tara_redistribute it favours the video frames of the same moment, in "
                                       "steps of 4 frames: up to 0.75 the neighbouring steps count almost as much as before, 0.90 "
                                       "favours the same step clearly (start here for lips), 1.0 leaves only the same step. "
                                       "For flow_edit_qk controls DiT Q/K lock (0.55-0.75).",
                               extra_dict={"c2c_section": "FlowSync 3D Edit (Non-Viggle)", "c2c_show_if": {"flow_sync_mode": ["tara_redistribute", "tara_rope_align", "guide_release_tara", "video_contrastive", "flow_edit_qk", "rf_inversion_qk"]}}),
                io.Int.Input("qk_block_start", default=0, min=0, max=49, optional=True,
                             tooltip="First H3 DiT block receiving Q/K motion lock (0..49).",
                             extra_dict={"c2c_section": "FlowSync 3D Edit (Non-Viggle)", "c2c_show_if": {"flow_sync_mode": ["video_contrastive", "flow_edit_qk", "rf_inversion_qk"]}}),
                io.Int.Input("qk_block_end", default=24, min=0, max=49, optional=True,
                             tooltip="Last H3 DiT block receiving Q/K motion lock (0..24 covers geometry/motion; "
                                     "blocks 25..49 stay free for micro-texture & glossy teeth).",
                             extra_dict={"c2c_section": "FlowSync 3D Edit (Non-Viggle)", "c2c_show_if": {"flow_sync_mode": ["video_contrastive", "flow_edit_qk", "rf_inversion_qk"]}}),
                io.Float.Input("qk_sigma_end", default=0.25, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="Release Q/K motion lock below this sigma so late detail steps synthesize crisp "
                                       "teeth, pores, and specular highlights freely.",
                               extra_dict={"c2c_section": "FlowSync 3D Edit (Non-Viggle)", "c2c_show_if": {"flow_sync_mode": ["guide_release", "guide_release_tara", "video_contrastive", "flow_edit_qk", "rf_inversion_qk"]}}),
                io.Image.Input("anchor_image", optional=True,
                               tooltip="Optional repainted frame-0 anchor crop; when lock_anchor_frame=True, pins "
                                       "latent frame 0 inside the edit mask.",
                               extra_dict={"c2c_section": "FlowSync 3D Edit (Non-Viggle)", "c2c_show_if": {"flow_sync_mode": ["video_contrastive", "flow_edit_qk", "rf_inversion_qk"]}}),
                io.Vae.Input("vae", optional=True,
                             tooltip="H3 Video VAE (only needed when anchor_image is wired with lock_anchor_frame=True).",
                             extra_dict={"c2c_section": "FlowSync 3D Edit (Non-Viggle)", "c2c_show_if": {"flow_sync_mode": ["video_contrastive", "flow_edit_qk", "rf_inversion_qk"]}}),
                io.Boolean.Input("lock_anchor_frame", default=False, optional=True,
                                 tooltip="Lock latent frame 0 (H3's 1-frame VAE token) inside the mask to anchor_image.",
                                 extra_dict={"c2c_section": "FlowSync 3D Edit (Non-Viggle)", "c2c_show_if": {"flow_sync_mode": ["guide_release", "guide_release_tara", "video_contrastive", "flow_edit_qk", "rf_inversion_qk"]}}),
                # L9.666 - appended; on = the behaviour saved workflows were made with
                io.Boolean.Input("long_clip_boost", default=True, optional=True,
                                 tooltip="On: when identity_inside is above 1 and the plate video has more than "
                                         "28 times the pictures' tokens, identity_inside is raised by up to 2x (the used value is "
                                         "written to the log). Off: identity_inside is used exactly as set. No effect "
                                         "at identity_inside 1 or below.",
                                 extra_dict={"c2c_show_if": {"enabled": [True]}}),
                # L9.672 - appended; the defaults are the behaviour before
                io.Int.Input("performance_video", default=1, min=1, max=3, optional=True,
                             tooltip="Which <Video N> carries the lip and face performance: plate_on_expression and the "
                                     "tara timing modes work on this one. To REPLACE a mouth or head, wire a depth or pose "
                                     "clip of the same shot as <Video 2> and set 2, so the timing does not come with the "
                                     "original skin and lips.",
                             extra_dict={"c2c_show_if": {"enabled": [True]}}),
                io.Float.Input("other_videos_on_expression", default=1.0, min=0.0, max=4.0, step=0.05, optional=True,
                               tooltip="Attention from the expression_mask rows to the reference videos that are NOT "
                                       "performance_video. 1 = unchanged. Below 1 stops the original mouth of the full "
                                       "plate from being copied into the replaced area. Needs an expression_mask and a "
                                       "second reference video.",
                               extra_dict={"c2c_show_if": {"enabled": [True]}}),
                # RC2 - appended; not connected = nothing is installed
                io.Conditioning.Input("teeth_positive", optional=True,
                                      tooltip="A second conditioning with the teeth picture and the words for the teeth. It "
                                              "gets its own latent and can change only the area and frames set below, so it "
                                              "can not move the lips anywhere else. This holds for the latent: when it is "
                                              "decoded, pixels right next to that area can still change slightly. "
                                              "Needs teeth_mask or teeth_on_frames; leave use_on_frames on its "
                                              "own node empty. "
                                              "About twice the time per step; to save time, let it start later with "
                                              "ConditioningSetTimestepRange. Works with enabled off. Not connected = off. "
                                              "Experimental: not yet compared in a render.",
                                      extra_dict={"c2c_section": "Teeth Without Lip Motion"}),
                io.Mask.Input("teeth_mask", optional=True,
                              tooltip="Where teeth may appear, for example the inner mouth of the cropped picture: one frame, or "
                                      "one per frame of the clip. On frames with an empty mask no teeth are allowed. The area "
                                      "is rounded out to blocks of 32 pixels, and frames in a row share one area, so the "
                                      "teeth do not flicker; lips inside these blocks follow teeth_positive. Not connected: the whole picture on the frames in teeth_on_frames.",
                              extra_dict={"c2c_section": "Teeth Without Lip Motion"}),
                io.String.Input("teeth_on_frames", default="", optional=True,
                                tooltip="Frames that may show the teeth, for example 5-42, 52-85; start with 'not' for all "
                                        "others. Count the frames of the clip that is rendered, with held frames. H3 makes 1 "
                                        "or 4 frames at once; such a group is used only when all its frames are listed. "
                                        "Empty: every frame where teeth_mask is not empty.",
                                extra_dict={"c2c_section": "Teeth Without Lip Motion"}),
            ],
            outputs=[io.Model.Output(display_name="model",
                                     tooltip="Clone of the MODEL with the identity-attention override installed "
                                             "(the input model unchanged when enabled is off and flow_sync_mode, "
                                             "reference_guidance and the lip steering are off too). Wire to the sampler."),
                     io.String.Output(display_name="report",
                                      tooltip="Text summary: identity/plate reference counts, masked latent-pixel "
                                              "counts, the weights, schedule and blocks used, and whether another "
                                              "attention override runs inside this one, what still works when enabled is "
                                              "off, the token count and its cost per step.")],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, model, positive, replacement_mask, expression_mask=None, occluder_mask=None, enabled=True,
                identity_inside=1.0, identity_outside=0.0, identity_on_expression=0.6, plate_on_expression=1.4,
                identity_on_occluder=0.0, expression_from=0.4, start_percent=0.0, end_percent=1.0, block_start=0,
                block_end=-1, asymmetric_flow=False, reference_guidance=0.0, guidance_start_percent=0.0,
                guidance_end_percent=1.0, reference_angles="", head_pose=None, head_pose_json="",
                pose_sharpness_deg=30.0, lip_motion_json="", mouth_cfg_boost=0.0,
                driving_video_latent=None, lip_flow_steer=0.0, closed_lip_lock=0.0,
                live_lip_qc=False, flow_sync_mode="off", source_positive=None, flow_delta_scale=1.0,
                qk_motion_lock=0.60, qk_block_start=0, qk_block_end=24, qk_sigma_end=0.25,
                anchor_image=None, vae=None, lock_anchor_frame=False, long_clip_boost=True,
                performance_video=1, other_videos_on_expression=1.0,
                teeth_positive=None, teeth_mask=None, teeth_on_frames="") -> io.NodeOutput:
        model, report = cls._fusion(model, positive, replacement_mask, expression_mask, occluder_mask, enabled,
                                    identity_inside, identity_outside, identity_on_expression, plate_on_expression,
                                    identity_on_occluder, expression_from, start_percent, end_percent, block_start,
                                    block_end, asymmetric_flow, reference_angles, head_pose, head_pose_json,
                                    pose_sharpness_deg, lip_motion_json=lip_motion_json,
                                    long_clip_boost=long_clip_boost, performance_video=performance_video,
                                    other_videos_on_expression=other_videos_on_expression)
        cloned = bool(enabled)
        fusion_line = report
        if teeth_positive is not None:                          # not connected installs NOTHING (bit-identical)
            from mmx_utils import two_track

            if teeth_mask is None and not (teeth_on_frames or "").strip():
                raise ValueError("H3 Identity Fusion: teeth_positive needs to know where teeth may appear. Connect "
                                 "teeth_mask, or write the frames in teeth_on_frames, for example 5-42, 52-85.")
            if flow_sync_mode in ("video_contrastive", "flow_edit_qk", "rf_inversion_qk"):
                raise ValueError(f"H3 Identity Fusion: flow_sync_mode {flow_sync_mode} replaces the sampler, so "
                                 "teeth_positive can not work with it. Set flow_sync_mode to off.")
            two_track.check_teeth_conditioning(teeth_positive)
            if not cloned:
                model = model.clone()
                cloned = True
            two_track.install(model, teeth_positive, teeth_mask, teeth_on_frames)
            report += ("\nTeeth: a second latent with its own conditioning, allowed only in "
                       + ("teeth_mask" if teeth_mask is not None else "the whole picture")
                       + (f" on frames {teeth_on_frames.strip()}" if (teeth_on_frames or "").strip() else "")
                       + "; everywhere else the latent is the normal render (the decode can change pixels right next to "
                       "that area slightly). One more model pass per step.")
            more, lips_refs = two_track.extra_reference_tokens(positive, teeth_positive)
            if more > 0:
                warning = (f"teeth_positive has {more:,} more reference tokens than positive ({lips_refs:,}), so the teeth "
                           "pass needs more graphics memory than the lips pass, and ComfyUI does not plan for it. If memory "
                           "is tight, use fewer or smaller pictures there.")
                _LOG.warning("H3 Identity Fusion: %s", warning)
                report += "\nWarning: " + warning
            if enabled or flow_sync_mode != "off":
                report += (" The identity weights are made for the references of `positive`; with other references in "
                           "teeth_positive they may not act in the teeth pass.")
        elif teeth_mask is not None or (teeth_on_frames or "").strip():
            report += "\nTeeth: off - connect teeth_positive to use teeth_mask / teeth_on_frames."
        w_ref = float(reference_guidance or 0.0)
        if w_ref > 0.0:                                        # 0 installs NOTHING (bit-identical)
            from mmx_utils.ref_guidance import install

            ms = model.get_model_object("model_sampling")
            s0 = float(ms.percent_to_sigma(guidance_start_percent))
            s1 = float(ms.percent_to_sigma(guidance_end_percent))
            if not cloned:
                model = model.clone()
                cloned = True
            install(model, w_ref, s0, s1)
            kinds = _visual_ref_kinds(positive)
            pictures = kinds.count("image")
            report += (f"\nReference guidance: w_ref={w_ref:g}, window {guidance_start_percent:g}-"
                       f"{guidance_end_percent:g} of the steps")
            if pictures:
                report += (f" (+1 model pass per step inside it); {len(kinds)} reference(s) in the positive, "
                           f"{pictures} of them picture(s)")
            else:
                # a driving video stays in both passes, so without a picture the two passes are the same
                report += (f"; {len(kinds)} reference(s) in the positive, no picture - it does nothing (only picture "
                           "references are guided; a driving video or audio reference stays in both passes)")
                if kinds:
                    logging.getLogger(__name__).warning(
                        "H3 Identity Fusion: reference_guidance=%g has no effect, the positive has no picture "
                        "reference (only: %s).", w_ref, ", ".join(kinds))
            report += ". Experimental, not A/B-tested on H3 weights."

        want_lip_steer = (
            float(mouth_cfg_boost or 0.0) > 1e-6
            or (float(lip_flow_steer or 0.0) > 1e-6 and driving_video_latent is not None)
            or (float(closed_lip_lock or 0.0) > 1e-6 and bool(str(lip_motion_json or "").strip()))
            or bool(live_lip_qc)
        )
        if want_lip_steer:
            steer_mask = expression_mask if expression_mask is not None else replacement_mask
            if steer_mask is not None:
                import comfy.utils
                from mmx_utils.lip_steering import make_lip_steering_hook

                if not cloned:
                    model = model.clone()
                    cloned = True
                drv_samples = driving_video_latent.get("samples") if isinstance(driving_video_latent, dict) else None
                shapes_hint = None
                if drv_samples is not None:
                    if getattr(drv_samples, "is_nested", False):
                        shapes_hint = [tuple(t.shape) for t in drv_samples.unbind()]
                    elif isinstance(drv_samples, torch.Tensor):
                        shapes_hint = [tuple(drv_samples.shape)]
                hook = make_lip_steering_hook(
                    steer_mask,
                    lip_motion_json=str(lip_motion_json or ""),
                    mouth_cfg_boost=float(mouth_cfg_boost or 0.0),
                    driving_samples=drv_samples,
                    lip_flow_steer=float(lip_flow_steer or 0.0),
                    closed_lip_lock=float(closed_lip_lock or 0.0),
                    live_lip_qc=bool(live_lip_qc),
                    end_percent=0.95,
                    pack_fn=comfy.utils.pack_latents,
                    unpack_fn=comfy.utils.unpack_latents,
                    shapes_hint=shapes_hint,
                    node_id=str(getattr(cls.hidden, "unique_id", "") or ""),
                    logger=_LOG,
                )
                model.set_model_sampler_post_cfg_function(hook)
                report += (
                    f"\nVideo Lip Steering (audio-free): DS-CFG boost={float(mouth_cfg_boost or 0):.2f}, "
                    f"flow_steer={float(lip_flow_steer or 0):.2f}, closed_lock={float(closed_lip_lock or 0):.2f}, "
                    f"live_qc={'on' if live_lip_qc else 'off'} (end=0.95)."
                )
                if float(mouth_cfg_boost or 0.0) > 1e-6 or live_lip_qc:
                    report += " (The boost acts only when the sampler cfg is above 1.)"
                if str(flow_sync_mode or "off") in ("video_contrastive", "flow_edit_qk", "rf_inversion_qk"):
                    report += " (Note: FlowSync loop bypasses post_cfg_function; lip_steering is inactive in this mode.)"

        fs_mode = str(flow_sync_mode or "off")
        if fs_mode == "guide_release":
            import comfy.patcher_extension as pe
            from mmx_utils.flow_sync_edit import make_aligned_guide_wrapper

            if not cloned:
                model = model.clone()
                cloned = True
            ms = model.get_model_object("model_sampling")
            qk_val = max(0.0, min(1.0, float(qk_sigma_end if qk_sigma_end is not None else 0.25)))
            rel_s = 1.01 if qk_val >= 1.0 else (0.0 if qk_val <= 0.0 else float(ms.percent_to_sigma(1.0 - qk_val)))
            if hasattr(model, "remove_wrappers_with_key"):
                model.remove_wrappers_with_key(pe.WrappersMP.DIFFUSION_MODEL, "mmx_flow_sync_guide_release")
            model.add_wrapper_with_key(
                pe.WrappersMP.DIFFUSION_MODEL,
                "mmx_flow_sync_guide_release",
                make_aligned_guide_wrapper(
                    "guide_release",
                    release_sigma=rel_s,
                    keep_anchor_keyframe=bool(lock_anchor_frame),
                ),
            )
            report += (
                f"\nFlowSync GuideRelease (1x-speed 0-lag lip lock): holds AddGuide(frame_idx=0) while "
                f"sigma >= {rel_s:.4f}, then releases for pure ref_image_1/LoRA detail."
            )
            return cls._finish(model, report, fusion_line, positive, replacement_mask, enabled, cloned, fs_mode)

        if fs_mode in ("tara_redistribute", "tara_rope_align", "guide_release_tara"):
            from mmx_utils.tara_temporal import build_temporal_plan, tara_redistribute_attention

            kinds = _visual_ref_kinds(positive)
            if not any(k in ("video", "video_audio") for k in kinds):
                raise ValueError(f"H3 Identity Fusion ({fs_mode}) needs a driving video (<Video 1>) in positive.")
            if int(performance_video) > sum(1 for k in kinds if k in ("video", "video_audio")):
                raise ValueError(f"H3 Identity Fusion: performance_video is {int(performance_video)}, but the positive has "
                                 "fewer reference videos. Connect that ref_video, or set performance_video to 1.")
            if not cloned:
                model = model.clone()
                cloned = True
            ms = model.get_model_object("model_sampling")
            if fs_mode == "tara_rope_align":
                import comfy.patcher_extension as pe
                from mmx_utils.flow_sync_edit import make_aligned_guide_wrapper
                if hasattr(model, "remove_wrappers_with_key"):
                    model.remove_wrappers_with_key(pe.WrappersMP.DIFFUSION_MODEL, "mmx_flow_sync_rope_align")
                model.add_wrapper_with_key(
                    pe.WrappersMP.DIFFUSION_MODEL,
                    "mmx_flow_sync_rope_align",
                    make_aligned_guide_wrapper("rope_align_ref_video", release_sigma=0.0),
                )
            elif fs_mode == "guide_release_tara":
                import comfy.patcher_extension as pe
                from mmx_utils.flow_sync_edit import make_aligned_guide_wrapper
                qk_val = max(0.0, min(1.0, float(qk_sigma_end if qk_sigma_end is not None else 0.25)))
                rel_s = 1.01 if qk_val >= 1.0 else (0.0 if qk_val <= 0.0 else float(ms.percent_to_sigma(1.0 - qk_val)))
                if hasattr(model, "remove_wrappers_with_key"):
                    model.remove_wrappers_with_key(pe.WrappersMP.DIFFUSION_MODEL, "mmx_flow_sync_guide_release")
                model.add_wrapper_with_key(
                    pe.WrappersMP.DIFFUSION_MODEL,
                    "mmx_flow_sync_guide_release",
                    make_aligned_guide_wrapper(
                        "guide_release",
                        release_sigma=rel_s,
                        keep_anchor_keyframe=bool(lock_anchor_frame),
                    ),
                )
            s_start = float(ms.percent_to_sigma(start_percent))
            s_end = float(ms.percent_to_sigma(end_percent))
            # Calibrated to H3's 0.167s (4-frame) latent cadence: smooth roll-off for ql < 0.75,
            # and tight zero-bleed diagonal when ql >= 0.75.
            ql = float(qk_motion_lock if qk_motion_lock is not None else 0.75)
            if ql >= 0.75:
                u_ql = min(1.0, (ql - 0.75) / 0.25)
                t_window = 0.18 * (1.0 - u_ql) + 0.04 * u_ql
                t_falloff = 0.20 * (1.0 - u_ql) + 0.08 * u_ql
                t_cap = 3.0 * (1.0 - u_ql) + 7.0 * u_ql
                t_strength = max(0.5, ql * 3.0)
            else:
                t_window = 0.18
                t_falloff = max(0.18, 0.35 - 0.15 * ql)
                t_cap = max(0.5, min(3.0, ql * 3.0))
                t_strength = max(0.5, ql * 2.5)
            mass_val = max(0.25, min(4.0, float(flow_delta_scale or 1.0)))
            b_lo = int(block_start or 0)
            b_hi = int(block_end) if (block_end is not None and int(block_end) >= 0) else 10**6
            use_spatial_id = bool(enabled)
            id_in = float(identity_inside if identity_inside is not None else 1.0)
            id_out = float(identity_outside if identity_outside is not None else 0.0)
            id_ex = float(identity_on_expression if identity_on_expression is not None else 0.6)
            p_ex = float(plate_on_expression if plate_on_expression is not None else 1.0)
            id_occ = float(identity_on_occluder if identity_on_occluder is not None else 0.0)
            s_expr = float(ms.percent_to_sigma(expression_from))

            opts = model.model_options["transformer_options"].copy()
            prev_attn = opts.get("optimized_attention_override")
            # Avoid double-wrapping our own _FusionAttention (tara_redistribute composes spatial id_logw in one pass!)
            inner_attn = prev_attn.inner if isinstance(prev_attn, _FusionAttention) else prev_attn
            # TARA runs its own kernel. Core's Model Attention Backend at the end of the chain would only add a full pass
            # that is thrown away, and would hide what NegPiP / TST changed, so the capture runs without it.
            capture_attn = without_core_backend(inner_attn)
            plan_cache: dict = {}
            perf_index = max(0, int(performance_video) - 1)
            p_other = float(other_videos_on_expression)

            def _run_tara_with_inner(q_in, k_in, v_in, a_tail, kw_in, tplan, m_log, id_lw_tgt, pose_lw_map, asym_spans):
                if capture_attn is not None:
                    # Compose inner_attn (e.g. NegPiP V-sign-flip, TST Q-scale) by capturing its transformed q/k/v
                    captured = []
                    def _cap(qc, kc, vc, *ca, **ckw):
                        captured.append((qc, kc, vc))
                        return qc
                    try:
                        capture_attn(_cap, q_in, k_in, v_in, *a_tail, **kw_in)
                    except Exception:  # noqa: BLE001
                        captured.clear()
                    if captured:
                        q_in, k_in, v_in = captured[0]
                return tara_redistribute_attention(
                    q_in, k_in, v_in, tplan,
                    mass_log=m_log, id_logw=id_lw_tgt,
                    pose_span_logw=pose_lw_map,
                    asymmetric_ref_spans=asym_spans,
                )

            def _tara_override(func, *a, **kw):
                topts = kw.get("transformer_options") or {}
                layout = topts.get("minimax_h3_layout")
                if layout is None or len(a) < 4 or not isinstance(a[2], torch.Tensor):
                    return inner_attn(func, *a, **kw) if inner_attn is not None else func(*a, **kw)
                q_t, k_t, v_t, heads = a[0], a[1], a[2], a[3]
                if q_t.ndim != 4 or q_t.shape[2] != getattr(layout, "seq_len", -1):
                    return inner_attn(func, *a, **kw) if inner_attn is not None else func(*a, **kw)
                cou = topts.get("cond_or_uncond")
                if cou is not None and 0 not in cou:
                    return inner_attn(func, *a, **kw) if inner_attn is not None else func(*a, **kw)
                bi = topts.get("block_index")
                if bi is not None and not (b_lo <= int(bi) <= b_hi):
                    return inner_attn(func, *a, **kw) if inner_attn is not None else func(*a, **kw)
                sig = topts.get("sigmas")
                sigma = float(torch.as_tensor(sig).flatten()[0].item()) if sig is not None else None
                if sigma is not None and not in_sigma_window(sigma, s_start, s_end):
                    return inner_attn(func, *a, **kw) if inner_attn is not None else func(*a, **kw)

                with_expr = expression_mask is not None and (sigma is None or sigma <= s_expr + 1e-6)
                is_noref = bool(topts.get("mmx_ref_guidance_noref", False))
                ckey = (getattr(layout, "signature", None), layout.seq_len, with_expr, is_noref)
                entry = plan_cache.get(ckey)
                if entry is None:
                    eff_kinds = [k for k in kinds if k != "image"] if is_noref else kinds
                    groups = ref_groups(eff_kinds, layout.segments, perf_index)
                    missing_id_only = (
                        (not use_spatial_id or is_noref)
                        and not groups.identity
                        and bool(groups.problem)
                        and "no identity picture" in groups.problem
                    )
                    if groups.target is None or not groups.performance or (groups.problem and not missing_id_only):
                        if len(plan_cache) >= 8:
                            plan_cache.pop(next(iter(plan_cache)))
                        plan_cache[ckey] = False
                        entry = False
                    else:
                        tplan = build_temporal_plan(
                            layout.position_ids,
                            groups.performance[0],
                            groups.target,
                            identity_spans=groups.identity,
                            strength=t_strength,
                            window_seconds=t_window,
                            falloff_seconds=t_falloff,
                            max_penalty=t_cap,
                        )
                        if tplan is None:
                            _LOG.warning("H3 Identity Fusion (%s): timing alignment is OFF for this clip - <Video %d> "
                                         "must have the same number of frames as the output.", fs_mode, perf_index + 1)
                            if len(plan_cache) >= 8:
                                plan_cache.pop(next(iter(plan_cache)))
                            plan_cache[ckey] = False
                            entry = False
                        else:
                            id_lw_tgt = None
                            pose_lw_map = None
                            m_log: torch.Tensor | float = math.log(mass_val)
                            ta, tb = groups.target
                            ap_t_lip = None
                            closed_t_lip = None
                            if lip_motion_json:
                                _, lt_sig, _, _, _ = layout.signature
                                from mmx_utils.lip_steering import parse_lip_signals
                                ap_t_lip, _, closed_t_lip = parse_lip_signals(str(lip_motion_json), int(lt_sig))
                            if use_spatial_id:
                                _, lt, lh, lw, _ = layout.signature
                                reg_m = token_mask(replacement_mask, lt, lh, lw)
                                exp_m = token_mask(expression_mask, lt, lh, lw) if with_expr else None
                                occ_m = token_mask(occluder_mask, lt, lh, lw)
                                routed = len(groups.identity) >= 2 and not (
                                    isinstance(prev_attn, _FusionAttention) and prev_attn.plan.pose is not None)
                                closed_t = closed_t_lip if with_expr and not routed else None
                                tpf = (int(lh) // 2) * (int(lw) // 2)
                                eff_id_in = id_in
                                if id_in > 1.0:
                                    id_tok = sum(b - a for a, b in groups.identity)
                                    perf_tok = sum(b - a for a, b in groups.performance)
                                    if id_tok > 0 and perf_tok > 28 * id_tok:
                                        eff_id_in = id_in * min(2.0, math.sqrt(perf_tok / float(28 * id_tok)))
                                logw_full, logp_full = row_logweights(
                                    layout.seq_len, groups.target, reg_m, exp_m, occ_m,
                                    w_inside=eff_id_in, w_outside=id_out, w_expression=id_ex,
                                    p_expression=p_ex, w_occluder=id_occ,
                                    closed_frames=closed_t, tokens_per_frame=tpf,
                                )
                                id_lw_tgt = logw_full[ta:tb]
                                has_closed = closed_t is not None and bool(closed_t.any().item())
                                if exp_m is not None and (abs(p_ex - 1.0) > 1e-4 or has_closed):
                                    m_log = logp_full[ta:tb] + math.log(mass_val)
                            # Compose pose-weighted multi-ref identity when configured on _FusionAttention;
                            # otherwise route dual open/closed refs from lip_motion_json when 2+ pictures exist.
                            if isinstance(prev_attn, _FusionAttention) and prev_attn.plan.pose is not None and groups.identity:
                                ref_angles, yaw, pitch, p_sig = prev_attn.plan.pose
                                if len(groups.identity) == len(ref_angles):
                                    _, lt, lh, lw, _ = layout.signature
                                    tpf = (int(lh) // 2) * (int(lw) // 2)
                                    mult = pose_frame_multipliers(yaw, pitch, ref_angles, int(lt), float(p_sig))
                                    plog = pose_row_logweights(layout.seq_len, groups.target, mult, tpf)[ta:tb]
                                    pose_lw_map = {span: plog[:, idx] for idx, span in enumerate(groups.identity)}
                            elif ap_t_lip is not None and len(groups.identity) >= 2:
                                _, lt, lh, lw, _ = layout.signature
                                tpf = (int(lh) // 2) * (int(lw) // 2)
                                mult = aperture_ref_multipliers(ap_t_lip, closed_t_lip, len(groups.identity))
                                if mult is not None:
                                    plog = pose_row_logweights(layout.seq_len, groups.target, mult, tpf)[ta:tb]
                                    pose_lw_map = {span: plog[:, idx] for idx, span in enumerate(groups.identity)}
                            if use_spatial_id and groups.other and exp_m is not None and p_other != 1.0:
                                olog = row_logweights(layout.seq_len, groups.target, reg_m, exp_m, None,
                                                      w_expression=1.0, p_expression=p_other)[1][ta:tb]
                                pose_lw_map = {**(pose_lw_map or {}), **{span: olog for span in groups.other}}
                            asym_spans = list(groups.refs) if (asymmetric_flow and groups.refs) else None
                            entry = (tplan, id_lw_tgt, pose_lw_map, m_log, asym_spans)
                            if len(plan_cache) >= 8:
                                plan_cache.pop(next(iter(plan_cache)))
                            plan_cache[ckey] = entry
                if not entry:
                    fallback = prev_attn if prev_attn is not None else inner_attn
                    return fallback(func, *a, **kw) if fallback is not None else func(*a, **kw)
                tplan, id_lw_tgt, pose_lw_map, m_log, asym_spans = entry
                if cou is not None and len(cou) > 1 and any(c != 0 for c in cou):
                    # Split mixed CFG batches so only conditional entries (c == 0) receive TARA redistribution.
                    n_chunk = int(q_t.shape[0]) // len(cou)
                    if n_chunk * len(cou) == int(q_t.shape[0]):
                        parts = []
                        fallback = inner_attn
                        for ci, cv in enumerate(cou):
                            sl = slice(ci * n_chunk, (ci + 1) * n_chunk)
                            sub = (q_t[sl], k_t[sl], v_t[sl]) + tuple(a[3:])
                            sub_kw = dict(kw, transformer_options=dict(topts, cond_or_uncond=[cv]))
                            if cv == 0:
                                o_c = _run_tara_with_inner(
                                    q_t[sl], k_t[sl], v_t[sl], a[3:], sub_kw, tplan, m_log,
                                    id_lw_tgt, pose_lw_map, asym_spans,
                                )
                                if not bool(kw.get("skip_output_reshape")):
                                    bc, hc, sc, dc = o_c.shape
                                    o_c = o_c.transpose(1, 2).reshape(bc, sc, hc * dc)
                                parts.append(o_c)
                            else:
                                parts.append(fallback(func, *sub, **sub_kw) if fallback is not None else func(*sub, **sub_kw))
                        return torch.cat(parts, dim=0)
                out = _run_tara_with_inner(
                    q_t, k_t, v_t, a[3:], kw, tplan, m_log,
                    id_lw_tgt, pose_lw_map, asym_spans,
                )
                if bool(kw.get("skip_output_reshape")):
                    return out
                b, h_n, s_n, d_n = out.shape
                return out.transpose(1, 2).reshape(b, s_n, h_n * d_n)

            opts["optimized_attention_override"] = _tara_override
            opts[TARA_KEY] = fs_mode
            model.model_options["transformer_options"] = opts
            if hasattr(model, "add_callback_with_key"):
                import comfy.patcher_extension as _pe_cb
                if hasattr(_pe_cb, "CallbacksMP"):
                    model.add_callback_with_key(_pe_cb.CallbacksMP.ON_CLEANUP, "mmx_tara_cache_clear", lambda *a, **kw: plan_cache.clear())
            rope_note = "temporal RoPE aligned onto target clock (TARA-H3)" if fs_mode == "tara_rope_align" else "native RoPE preserved"
            report += (
                f"\nFlowSync {fs_mode} (1x-speed pin-to-pin lip lock): "
                f"strength={t_strength:.2f}, window={t_window:.2f}s, falloff={t_falloff:.2f}s, cap={t_cap:.1f}, "
                f"plate_mass={mass_val:.2f}, spatial_id={'on' if use_spatial_id else 'off'} ({rope_note})."
            )
            if not use_spatial_id:
                report += " (Spatial identity/expression/occluder masks inactive in TARA-only mode.)"
                report += (f"\nStill used with enabled off: blocks {b_lo}..{b_hi if b_hi < 10**6 else 'last'}, steps "
                           f"{float(start_percent):g}-{float(end_percent):g}, performance_video {int(performance_video)}, "
                           f"asymmetric_flow {'on' if asymmetric_flow else 'off'}.")
            if capture_attn is not inner_attn:
                report += ("\nModel Attention Backend is on this model. TARA blocks use TARA's own attention, so the backend "
                           "speeds up only the other blocks and steps.")
        elif fs_mode == "rope_align_only":
            import comfy.patcher_extension as pe
            from mmx_utils.flow_sync_edit import make_aligned_guide_wrapper

            if not cloned:
                model = model.clone()
                cloned = True
            ms = model.get_model_object("model_sampling")
            qk_val = max(0.0, min(1.0, float(qk_sigma_end if qk_sigma_end is not None else 0.0)))
            rel_s = 1.01 if qk_val >= 1.0 else (0.0 if qk_val <= 0.0 else float(ms.percent_to_sigma(1.0 - qk_val)))
            if hasattr(model, "remove_wrappers_with_key"):
                model.remove_wrappers_with_key(pe.WrappersMP.DIFFUSION_MODEL, "mmx_flow_sync_rope_align")
            model.add_wrapper_with_key(
                pe.WrappersMP.DIFFUSION_MODEL,
                "mmx_flow_sync_rope_align",
                make_aligned_guide_wrapper("rope_align_ref_video", release_sigma=rel_s),
            )
            report += f"\nFlowSync 3D Edit (Non-Viggle): 1x-speed 1:1 <Video 1> RoPE alignment active (release_sigma={rel_s:.4f})."
        elif fs_mode != "off":
            import comfy.patcher_extension as pe
            import comfy.sampler_helpers as sh
            import comfy.samplers as cs
            from mmx_utils.flow_sync_edit import run_flow_edit_loop

            if not cloned:
                model = model.clone()
                cloned = True

            # Build fallback source_positive if unwired:
            # Keep <Video 1> (driving plate performance!) intact while stripping ONLY identity images & keyframes!
            src_pos_raw = source_positive
            if src_pos_raw is None:
                src_pos_raw = []
                for item in (positive or []):
                    t_emb = item[0]
                    meta = dict(item[1]) if len(item) > 1 and isinstance(item[1], dict) else {}
                    refs = meta.get("minimax_refs")
                    if refs:
                        vid_only = [r for r in refs if str(r.get("kind", "")) in ("video", "video_audio")]
                        if vid_only:
                            meta["minimax_refs"] = vid_only
                        else:
                            meta.pop("minimax_refs", None)
                    meta.pop("minimax_keyframes", None)
                    src_pos_raw.append([t_emb, meta])

            anc_img = anchor_image[:1, ..., :3].clone() if (lock_anchor_frame and anchor_image is not None and vae is not None) else None
            vae_ref = vae if anc_img is not None else None
            ms = model.get_model_object("model_sampling")
            qk_pct = max(0.0, min(1.0, float(qk_sigma_end if qk_sigma_end is not None else 0.25)))
            qk_sigma_thresh = 1.01 if qk_pct >= 1.0 else (0.0 if qk_pct <= 0.0 else float(ms.percent_to_sigma(1.0 - qk_pct)))
            fs_cfg = {
                "mode": fs_mode,
                "delta_scale": float(flow_delta_scale or 1.0),
                "qk_motion_lock": float(qk_motion_lock if qk_motion_lock is not None else 0.60),
                "qk_block_start": int(qk_block_start or 0),
                "qk_block_end": int(qk_block_end if qk_block_end is not None else 24),
                "qk_sigma_end": qk_sigma_thresh,
                "lock_anchor_frame": bool(lock_anchor_frame and anc_img is not None),
            }

            def _flow_sync_sampler_wrapper(executor, guider, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
                if latent_image is None:
                    return executor(guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)
                latent_shapes = getattr(guider.inner_model, "latent_shapes", None)
                # Store source_positive under its own key so CFGGuider's real negative conditioning is NEVER clobbered.
                had_src_key = "mmx_src_positive" in guider.conds
                prev_src = guider.conds.get("mmx_src_positive")
                try:
                    raw_src = sh.convert_cond(src_pos_raw)
                    enc_src = cs.process_conds(
                        guider.inner_model, noise, {"negative": raw_src},
                        latent_image.device, latent_image, denoise_mask,
                        extra_args.get("seed"), latent_shapes=latent_shapes,
                    )["negative"]
                    guider.conds["mmx_src_positive"] = enc_src
                    anc_lat = None
                    if fs_cfg["lock_anchor_frame"] and anc_img is not None and vae_ref is not None:
                        img_use = anc_img
                        if latent_shapes and len(latent_shapes) >= 1:
                            v0s = latent_shapes[0]
                            th, tw = int(v0s[3]) * 16, int(v0s[4]) * 16
                            if (int(img_use.shape[1]), int(img_use.shape[2])) != (th, tw):
                                from mmx_utils.resample import common_upscale_float
                                img_use = common_upscale_float(img_use.movedim(-1, 1), tw, th, "lanczos", "disabled").movedim(1, -1)
                        anc_lat = vae_ref.encode(img_use)
                    return run_flow_edit_loop(
                        guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar,
                        anchor_video_latent=anc_lat,
                        **fs_cfg,
                    )
                finally:
                    if had_src_key:
                        guider.conds["mmx_src_positive"] = prev_src
                    else:
                        guider.conds.pop("mmx_src_positive", None)

            model.add_wrapper_with_key(pe.WrappersMP.SAMPLER_SAMPLE, "mmx_flow_sync_edit", _flow_sync_sampler_wrapper)
            report += (
                f"\nFlowSync 3D Edit (Non-Viggle): mode={fs_mode}, delta={fs_cfg['delta_scale']:.2f}, "
                f"qk_lock={fs_cfg['qk_motion_lock']:.2f} (blocks {fs_cfg['qk_block_start']}..{fs_cfg['qk_block_end']}, "
                f"pct={qk_pct:.2f}, sigma>={fs_cfg['qk_sigma_end']:.4f}), anchor_lock={'on' if fs_cfg['lock_anchor_frame'] else 'off'}."
            )
            if source_positive is None:
                report += " (Warning: source_positive unwired — reusing positive text prompt; wire a clean plate-description source_positive for stronger contrastive separation.)"
        return cls._finish(model, report, fusion_line, positive, replacement_mask, enabled, cloned, fs_mode)

    @staticmethod
    def _finish(model, report, fusion_line, positive, replacement_mask, enabled, cloned, fs_mode):
        """The closing report lines. Text only: the model is not touched."""
        if not enabled and cloned:
            still = f"flow_sync_mode {fs_mode} is still active" if fs_mode != "off" else "other parts of this node are still active"
            report = (f"H3 Identity Fusion: the identity weighting is off, but {still}, so the model is changed. For a full "
                      "bypass set flow_sync_mode to off, reference_guidance and the lip steering to 0, or bypass the "
                      "node." + report[len(fusion_line):])
        if enabled or cloned:
            try:
                grid = latent_grid_of_mask(replacement_mask)
                report += "\n" + describe_tokens(positive, target_tokens(*grid) if grid else None)
            except (KeyError, TypeError, ValueError, AttributeError) as e:      # a report line must not stop a render
                _LOG.debug("H3 Identity Fusion: token count skipped: %s", e)
            for warning in attention_hook_warnings(getattr(model, "model_options", None) or {}, wrappers=getattr(model, "wrappers", None)):
                _LOG.warning("H3 Identity Fusion: %s", warning)
                report += "\n" + warning
        return io.NodeOutput(model, report)

    @classmethod
    def _fusion(cls, model, positive, replacement_mask, expression_mask, occluder_mask, enabled, identity_inside,
                identity_outside, identity_on_expression, plate_on_expression, identity_on_occluder, expression_from,
                start_percent, end_percent, block_start, block_end, asymmetric_flow, reference_angles="",
                head_pose=None, head_pose_json="", pose_sharpness_deg=30.0, lip_motion_json="",
                long_clip_boost=True, performance_video=1, other_videos_on_expression=1.0):
        if not enabled:
            return model, "H3 Identity Fusion: disabled - the model passes through unchanged."
        kinds = _visual_ref_kinds(positive)
        if not any(k == "image" for k in kinds):
            raise ValueError("H3 Identity Fusion needs the positive from Reference to Video with at least one "
                             "reference image (<Picture 1>, the character).")
        n_videos = sum(1 for k in kinds if k in ("video", "video_audio"))
        if int(performance_video) > max(1, n_videos):
            raise ValueError(f"performance_video is {int(performance_video)}, but the positive has {n_videos} reference "
                             "video(s). Connect that ref_video on Reference to Video, or set performance_video to 1.")
        p_other = float(other_videos_on_expression)
        ms = model.get_model_object("model_sampling")
        sigmas = (float(ms.percent_to_sigma(start_percent)), float(ms.percent_to_sigma(end_percent)),
                  float(ms.percent_to_sigma(expression_from)))
        cfg = {"w_inside": identity_inside, "w_outside": identity_outside, "w_expression": identity_on_expression,
               "p_expression": plate_on_expression, "w_occluder": identity_on_occluder, "block_start": block_start,
               "block_end": block_end, "start_percent": start_percent, "end_percent": end_percent,
               "asymmetric": bool(asymmetric_flow), "performance_index": int(performance_video) - 1,
               "p_other": p_other, "long_clip_boost": bool(long_clip_boost)}
        pose, pose_line = cls._pose(kinds, reference_angles, head_pose, head_pose_json, pose_sharpness_deg)
        plan = _Plan(kinds, replacement_mask, expression_mask, occluder_mask, cfg, sigmas, pose=pose,
                     lip_motion_json=str(lip_motion_json or ""))

        model = model.clone()
        opts = model.model_options["transformer_options"].copy()
        existing = opts.get("optimized_attention_override")
        if isinstance(existing, _FusionAttention):
            raise ValueError("this model already has an Identity Fusion Controller; use one per model.")
        opts[PLAN_KEY] = plan
        opts["optimized_attention_override"] = _FusionAttention(plan, existing)
        model.model_options["transformer_options"] = opts

        def rows(m):
            return int((m.detach().float() > 0.5).sum().item()) if m is not None else 0

        from mmx_utils.identity_fusion import RefGroups
        g = RefGroups(identity=[(0, 1)] * kinds.count("image"),
                      performance=[(0, 1)] if any(k != "image" for k in kinds) else [])
        report = describe(g, rows(replacement_mask), rows(expression_mask), rows(occluder_mask), cfg)
        if (float(identity_on_expression) != 1.0 or float(plate_on_expression) != 1.0) and not rows(expression_mask):
            report += (f"\nNOTE: identity_on_expression x{float(identity_on_expression):.2f} and plate_on_expression "
                       f"x{float(plate_on_expression):.2f} are NOT used: "
                       + ("no expression_mask is connected" if expression_mask is None else "the expression_mask is empty")
                       + ". Connect a mask of the mouth / eyes (same latent space as replacement_mask) to hold the "
                       "actor's expression there.")
            if float(identity_inside) == 1.0 and pose is None and not str(lip_motion_json or "").strip():
                report += (" With identity_inside at 1.00 this node does not raise or lower any attention inside the "
                           "replacement region.")
        if p_other != 1.0 and (n_videos < 2 or expression_mask is None):
            report += ("\nother_videos_on_expression has no effect: it needs an expression_mask and a second reference "
                       "video.")
        if existing is not None:
            report += "\nAnother attention override (e.g. NegPiP) was installed first; it still runs inside this one."
        report += "\n(row counts are latent pixels of the masks; token rows are counted at run time)"
        if cfg["long_clip_boost"] and identity_inside > 1.0 and g.performance:
            report += ("\nlong_clip_boost is on: identity_inside is raised by up to 2x when the plate has more than "
                       "28 times the pictures' tokens; the used value is in the log.")
        if pose_line:
            report += "\n" + pose_line
        return model, report

    @staticmethod
    def _pose(kinds, reference_angles, head_pose, head_pose_json, sigma):
        """L9.450 #9: (plan.pose, report line), or (None, "") when reference_angles is empty (feature off)."""
        angles = parse_reference_angles(reference_angles or "", kinds.count("image"))
        if angles is None:
            return None, ""
        if head_pose_json and str(head_pose_json).strip():
            yaw, pitch = parse_head_pose_json(str(head_pose_json))
            source = "head_pose_json"
        elif head_pose is not None:
            yaw, pitch = yaw_from_pose_keypoint(head_pose)
            source = "head_pose keypoints"
        else:
            raise ValueError("reference_angles needs the plate's head pose: connect head_pose (POSE_KEYPOINT) or "
                             "fill head_pose_json, or clear reference_angles.")
        return (angles, yaw, pitch, float(sigma)), describe_pose(angles, yaw, float(sigma), source)
