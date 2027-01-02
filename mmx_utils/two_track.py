"""Two latents, one way only: a teeth conditioning may change chosen cells and can never reach the rest (RC2).

A frame mask on a conditioning weights only the OUTPUT of a pass. Every pass still reads the same latent, so what one
conditioning draws in one time slot is seen, and copied, by all the others in the next step. Here each conditioning has
its own latent, from the same noise:

    M (motion)  the normal conditioning. Runs exactly as without this option; it never sees T.
    T (teeth)   the teeth conditioning. Before every model call it is overwritten with M outside the allowed cells.
    result      M outside the allowed cells, T inside.

Multistep history: the SAME sampler function runs once on a batch of two rows (row 0 = M, row 1 = T). Everything such a
sampler remembers (res_multistep: the last denoised) is a tensor of that batch, so each row keeps its own history. Row
1's denoised is M's outside the cells too, so its history there is M's. That holds only for samplers that work on each
value alone and draw no noise, hence SAMPLERS. The model is still called with batch 1 (H3 accepts nothing else).

Limits. The guarantee is about the LATENT: the VAE decode looks at neighbouring cells, so pixels next to an allowed cell can
change slightly. A model patch that remembers something from one call to the next sees both passes; the known ones are
refused (step caches, APG with momentum), an unknown third-party one is not noticed.
"""
from __future__ import annotations

import copy
import logging

import torch
import torch.nn.functional as F

from .cond_frames import latent_rows, parse_frames

_LOG = logging.getLogger(__name__)
WRAPPER_KEY = "mmx_two_track"
COND_KEY = "mmx_teeth"
SAMPLERS = frozenset({"sample_res_multistep", "sample_euler", "sample_heun", "sample_heunpp2", "sample_dpm_2",
                      "sample_lms", "sample_dpmpp_2m", "sample_ipndm", "sample_ipndm_v", "sample_deis",
                      "sample_gradient_estimation", "turbo_sampler"})
NODE = "H3 Identity Fusion, teeth_positive"


def frame_total(latent_t: int) -> int:
    return sum(1 if i % 5 == 0 else 4 for i in range(latent_t))


def allowed_cells(video_shape, mask=None, frames_text: str = "") -> tuple[torch.Tensor, list[int], list[str]]:
    """bool [T, H, W] of the latent cells teeth may use; the allowed frames lost because their time slot also holds a frame
    that is not allowed (a slot is one state for up to 4 frames, so it counts only when ALL its frames do); log lines.

    Area: H3 reads the latent in 2x2 patches (32 px), so a patch is in or out as a whole. It is in when the mask touches
    it at all, and every slot of an unbroken run of allowed slots gets the union of the run. A coverage limit would drop a
    thin mouth or not, depending on where it lies on the grid, and without the union a mouth that drifts over a patch
    border would switch that patch between the two pictures in the middle of a shot: both are visible as flicker. The price
    is an area up to one patch larger than the mask, more when the mouth moves; that is logged."""
    t, h, w = (int(v) for v in video_shape[-3:])
    total = frame_total(t)
    spans = latent_rows(total)
    allowed = set(range(total))
    if (frames_text or "").strip():
        inverted, frames = parse_frames(frames_text, total, name="teeth_on_frames")
        allowed = allowed - frames if inverted else frames
    area = torch.ones(t, h, w, dtype=torch.bool)
    drawn = None                                      # share of the picture the mask itself covers, per slot
    notes: list[str] = []
    if mask is not None:
        m = mask.detach().float().cpu()
        m = m[None] if m.ndim == 2 else m.reshape(-1, *m.shape[-2:])
        n, mh, mw = m.shape
        if n not in (1, t, total):
            raise ValueError(f"teeth_mask has {n} frames, this clip has {total} ({t} time slots). Give it one frame, or "
                             f"{total}: send the mask through the same frame list as the video.")
        if abs(mw / mh - w / h) > 0.03 * (w / h):
            raise ValueError(f"teeth_mask is {mw}x{mh}, the render is {w * 16}x{h * 16}: another shape. Use the mask of the "
                             "cropped picture, not of the full plate.")
        faint = []
        drawn = torch.zeros(t)
        for i, (a, b) in enumerate(spans):
            part = m[a:b + 1] if n == total else m[0:1] if n == 1 else m[i:i + 1]
            on = part > 0.5
            drawn[i] = float(on.any(0).float().mean())
            frames_on = on.flatten(1).any(1).tolist()
            empty = {a + k for k, v in enumerate(frames_on) if not v} if n == total else \
                set() if frames_on[0] else set(range(a, b + 1))
            if not any(frames_on) and bool((part > 0).any()) and allowed & set(range(a, b + 1)):
                faint.append(f"{a}-{b}" if b > a else str(a))
            allowed -= empty
            cell = F.adaptive_max_pool2d(on.any(0).float()[None, None], (h, w))
            patch = F.max_pool2d(cell, 2, ceil_mode=True) > 0
            area[i] = patch[0, 0].repeat_interleave(2, 0).repeat_interleave(2, 1)[:h, :w]
        if faint:
            notes.append(f"no teeth on frames {', '.join(faint)}: teeth_mask is not empty there, but nowhere above 0.5. Make "
                         "the mask stronger, for example with H3 Mask Levels.")
    slots = [all(f in allowed for f in range(a, b + 1)) for a, b in spans]
    lost = sorted(f for (a, b), ok in zip(spans, slots) if not ok for f in range(a, b + 1) if f in allowed)
    at = 0
    while at < t:
        end = at + 1
        if slots[at]:
            while end < t and slots[end]:
                end += 1
            whole, mean = area[at:end].any(0), float(area[at:end].float().sum()) / (end - at)
            if int(whole.sum()) > 1.5 * mean:
                notes.append(f"teeth_mask moves during frames {spans[at][0]}-{spans[end - 1][1]}, and the whole path is used so "
                             f"that the teeth do not flicker: {int(whole.sum()) / max(mean, 1):.1f} times the area of one "
                             "moment. For a tighter area follow the face with the crop.")
            area[at:end] = whole
        at = end
    cells = area & torch.tensor(slots).view(t, 1, 1)
    used = cells.flatten(1).any(1)
    if drawn is not None and bool(used.any()):
        grown = float(cells[used].float().mean()) / max(float(drawn[used].mean()), 1e-6)
        if grown > 1.5:
            notes.append(f"the area used is {grown:.1f} times teeth_mask (blocks of 32 pixels, one area per run of frames). "
                         "Lips inside it follow teeth_positive, not the normal render. For a closer fit render the crop larger.")
    return cells, lost, notes


def pack_cells(cells: torch.Tensor, latent_shapes) -> torch.Tensor:
    """[T, H, W] -> the layout the sampler works on: core's flat video + audio row (sound never allowed), or 5-D."""
    video = cells[None, None]
    if len(latent_shapes) == 1:
        return video
    flat = [video.expand(1, *latent_shapes[0][1:]).reshape(1, 1, -1)]
    flat += [torch.zeros(1, 1, int(torch.Size(s[1:]).numel()), dtype=torch.bool) for s in latent_shapes[1:]]
    return torch.cat(flat, dim=-1)


def _active(conds, sigma: torch.Tensor) -> bool:
    """Core's own test (get_area_and_mult): is any of these conditionings switched on at this noise level? sigma must stay
    core's float32 tensor: a start such as .5 is exactly a step's sigma there, and just below it in float64."""
    return any(not ("timestep_start" in c and sigma > c["timestep_start"])
               and not ("timestep_end" in c and sigma < c["timestep_end"]) for c in conds)


class _Pair:
    """Stands in for the model of a core sampler: takes the two rows, calls the real model one row at a time."""

    def __init__(self, model_k, cells):
        self._model_k, self._cells = model_k, cells
        self.apart = False                        # T has had a prediction of its own
        self.calls = self.teeth_calls = 0

    def __getattr__(self, name):                  # samplers read model.inner_model...; only missing names land here
        return getattr(self.__dict__["_model_k"], name)

    def __call__(self, x, sigma, **kwargs):
        from comfy.model_management import throw_exception_if_processing_interrupted

        motion, s = x[:1], sigma[:1]
        den_m = self._model_k(motion, s, **kwargs)
        self.calls += 1
        conds = self._model_k.inner_model.conds
        on = _active(conds[COND_KEY], s[0])
        if not on and not self.apart:             # both rows are still the same latent: the same answer, no second call
            return torch.cat([den_m, den_m])
        throw_exception_if_processing_interrupted()
        teeth = torch.where(self._cells, x[1:], motion)
        kept = conds["positive"]
        try:
            if on:
                conds["positive"] = conds[COND_KEY]
            den_t = self._model_k(teeth, s, **kwargs)
        finally:
            conds["positive"] = kept
        self.apart = True
        self.teeth_calls += 1
        return torch.cat([den_m, torch.where(self._cells, den_t, den_m)])


def _paired(sampler_function, cells):
    def run(model_k, x, sigmas, extra_args=None, callback=None, disable=None, **options):
        here = cells.to(x.device)
        pair = _Pair(model_k, here)

        def shown(d):                             # preview and denoised_output: the combined picture, as one clip
            callback({**d, "x": d["x"][1:], "denoised": d["denoised"][1:]})

        out = sampler_function(pair, torch.cat([x, x]), sigmas, extra_args=extra_args,
                               callback=None if callback is None else shown, disable=disable, **options)
        _LOG.info("%s: %d model calls for the lips, %d more for the teeth.", NODE, pair.calls, pair.teeth_calls)
        return torch.where(here, out[1:], out[:1])

    run.__name__ = getattr(sampler_function, "__name__", "sampler")
    return run


def _refuse_step_caches(options: dict) -> None:
    """A step cache compares a call with the one before it. With two latents taking turns it would mix them."""
    from . import sampling_guard as sg

    to = options.get("transformer_options") or {}
    wrappers = sg._merged_wrappers(to, None)
    found = [name for name, hit in (
        ("Block Cache T8", sg.CACHE_KEY in to), ("First-Block Cache", sg.FIRST_BLOCK_CACHE_KEY in to),
        ("EasyCache / LazyCache", "easycache" in to or "lazycache" in to),
        ("Cache-DiT", sg.CACHE_DIT_TURBO_KEY in to), ("Spectrum", options.get(sg.SPECTRUM_BINDING_KEY) is not None),
        ("WaveSpeed First-Block Cache", sg._is_community_fbc(options.get("model_function_wrapper"))),
        ("First-Block Cache (duckyshell)", sg.duckyshell_fbc_active(to, wrappers))) if hit]
    if "minimax_h3_windows" in (wrappers.get("outer_sample") or {}):
        raise ValueError(f"{NODE} does not work inside H3 context windows, which swap the conditionings themselves. Bypass the "
                         "windows node, or disconnect teeth_positive.")
    if found:
        raise ValueError(f"{NODE}: {', '.join(found)} is on. It reuses the last step's result and would mix the lips "
                         "picture with the teeth picture. Bypass that node, or disconnect teeth_positive.")


def _refuse_momentum(options: dict, conds: dict, cfg: float | None = None) -> None:
    """Core's APG adds the guidance of earlier calls to this one. Without a negative it does nothing, nor at cfg 1, where
    core skips the negative (samplers.sampling_function)."""
    if not conds.get("negative"):
        return
    if cfg is not None and abs(float(cfg) - 1.0) < 1e-9 and not options.get("disable_cfg1_optimization", False):
        return
    for fn in options.get("sampler_pre_cfg_function") or []:
        if not getattr(fn, "__qualname__", "").startswith("APG."):
            continue
        kept = dict(zip(fn.__code__.co_freevars, (c.cell_contents for c in fn.__closure__ or ())))
        if kept.get("momentum", 0) != 0:
            raise ValueError(f"{NODE}: Adaptive Projected Guidance with momentum carries guidance from one model pass to the "
                             "next and would mix teeth into the lips. Set its momentum to 0.")


def check_teeth_conditioning(teeth) -> None:
    if any("mask" in c[1] for c in teeth):
        raise ValueError(f"{NODE}: this conditioning is limited to some frames or to an area (use_on_frames, or a Conditioning "
                         "Set Mask node). Where that is off there would be no picture at all. Leave use_on_frames empty and "
                         "write the frames in teeth_on_frames, and the area in teeth_mask.")
    for name, where in (("hooks", "a LoRA or model hook"), ("area", "an area")):
        if any(name in c[1] for c in teeth):
            raise ValueError(f"{NODE}: this conditioning carries {where}, which can not be limited to the teeth cells. "
                             "Remove that node from the teeth conditioning.")


def extra_reference_tokens(positive, teeth) -> tuple[int, int]:
    """(reference tokens the teeth pass has more than the lips pass, reference tokens of the lips pass)."""
    from .token_count import reference_tokens

    def refs(conditioning):                       # entries of a Combine run one by one or together: the largest counts
        each = [reference_tokens([c]) for c in conditioning or []]
        return max((sum(v for k, v in r.items() if k != "text") for r in each), default=0)

    lips = refs(positive)
    return refs(teeth) - lips, lips


def install(model, teeth, mask=None, frames_text: str = "") -> None:
    """Add the option to an already cloned MODEL."""
    import comfy.patcher_extension as pe

    def outer(executor, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None, disable_pbar=False,
              seed=None, latent_shapes=None):
        import comfy.sampler_helpers
        import comfy.samplers

        guider = executor.class_obj

        def go(s):
            return executor(noise, latent_image, s, sigmas, denoise_mask, callback, disable_pbar, seed,
                            latent_shapes=latent_shapes)

        shapes = latent_shapes or [latent_image.shape]
        if len(shapes[0]) != 5:
            raise ValueError(f"{NODE} needs an H3 video latent, got one of shape {tuple(shapes[0])}. Wire the latent of "
                             "an H3 node to the sampler.")
        cells, lost, notes = allowed_cells(shapes[0], mask, frames_text)
        for line in notes:
            _LOG.warning("%s: %s", NODE, line)
        if lost:
            _LOG.warning("%s: no teeth on frames %s: they share an H3 time slot (1 or 4 frames) with a frame that is not "
                         "allowed. Hold or repeat them so they fill their own slot.", NODE, lost)
        if not bool(cells.any()):
            _LOG.warning("%s: no cell is allowed, so this is the normal render. Check teeth_mask and teeth_on_frames.", NODE)
            return go(sampler)
        name = getattr(getattr(sampler, "sampler_function", None), "__name__", type(sampler).__name__)
        if not isinstance(sampler, comfy.samplers.KSAMPLER) or name not in SAMPLERS:
            raise ValueError(f"{NODE}: the sampler '{name}' adds noise or keeps its own state, so the lips would not stay "
                             "the same. Choose res_multistep or euler in KSamplerSelect.")
        if float(sampler.extra_options.get("s_churn", 0.0) or 0.0) > 0:
            raise ValueError(f"{NODE}: s_churn adds new noise in every step. Set s_churn to 0.")
        if noise.shape[0] != 1:
            raise ValueError(f"{NODE} works on one clip at a time, got a batch of {noise.shape[0]}. Set batch_size to 1.")
        if not guider.conds.get("positive"):
            raise ValueError(f"{NODE} needs a guider with a positive conditioning. Use Basic Guider or CFG Guider.")
        _refuse_step_caches(guider.model_options)
        _refuse_momentum(guider.model_options, guider.conds, getattr(guider, "cfg", None))
        packed = pack_cells(cells, shapes)
        if denoise_mask is not None and not bool((packed.to(denoise_mask.device) & (denoise_mask > 0)).any()):
            _LOG.warning("%s: every allowed cell lies where the latent keeps the plate, so no teeth can appear. The "
                         "sampler's mask must cover the mouth.", NODE)
        _LOG.info("%s: %d of %d latent cells in %d of %d time slots.", NODE, int(cells.sum()), cells.numel(),
                  int(cells.flatten(1).any(1).sum()), cells.shape[0])
        paired = copy.copy(sampler)
        paired.sampler_function = _paired(sampler.sampler_function, packed)
        # next to the others before the model loads, so core encodes it and loads the models it needs. Core's memory count
        # for H3 leaves all references out, so it does not reserve more when the teeth pass has more of them (see the report)
        guider.conds[COND_KEY] = [{"prompt_type": "positive", **c} for c in comfy.sampler_helpers.convert_cond(teeth)]
        try:
            return go(paired)
        finally:
            guider.conds.pop(COND_KEY, None)

    model.remove_wrappers_with_key(pe.WrappersMP.OUTER_SAMPLE, WRAPPER_KEY)
    model.add_wrapper_with_key(pe.WrappersMP.OUTER_SAMPLE, WRAPPER_KEY, outer)
