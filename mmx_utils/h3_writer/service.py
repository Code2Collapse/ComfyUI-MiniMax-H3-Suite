"""One prompt from one request (moved out of the node): the H3 Prompt Writer node calls this, and anything else that
writes H3 prompts should too, so that equal requests give equal text.

    write(request, refs, hooks) -> Result      # refs from media.collect_references
    refine(request, refs, prompt, instruction, hooks) -> Result
    preview(request, refs, sees, hears)        # the exact conversation a model would get, without asking it
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from mmx_utils.llm_http import OFFLINE_ENV, offline, scrub

from . import assembly, catalog, guides, media, pipeline, template, vram
from . import binding as BN
from . import brief_json as BJ
from . import downloads as dl
from . import json_prompt as JP
from . import lip_guide as LG
from .modes import ASPECT_RATIOS, MODES, Mode, NotAllowedOutside, WriterError, mode_for
from .providers import GGUF_LOCAL, HF_LOCAL, HTTP_PROVIDERS, TEMPLATE, Settings, open_provider
from .repair import audit_failures

_LOG = logging.getLogger(__name__)
DEFAULT_NEGATIVE = "blurry, low quality, distorted faces, extra limbs, flicker, watermark, subtitles, garbled text"


@dataclass
class Request:
    """The node's writing options, under the node's names and with its defaults."""
    mode: str = MODES[0]
    brief: str = ""
    duration_seconds: float = 5.0
    aspect_ratio: str = ASPECT_RATIOS[0]
    provider: str = TEMPLATE
    model_preset: str = catalog.CUSTOM
    model_id: str = ""
    base_url: str = ""
    api_key_env: str = ""
    device: str = "auto"
    dtype: str = "auto"
    quantization: str = "none"
    trust_remote_code: bool = False
    gguf_gpu_layers: int = -1
    context_tokens: int = 16384
    unload_after: bool = True
    downloads: str = dl.DOWNLOAD_CHOICES[0]
    media_to_model: str = pipeline.MEDIA_CHOICES[0]
    temperature: float = 1.0
    max_tokens: int = 2048
    seed: int = 0
    repair: bool = True
    timeout_s: float = 180
    retries: int = 1
    system_prompt_override: str = ""
    negative: str = ""
    keep_plate_audio: bool = True
    output_format: str = JP.TEXT
    prompt_structure: str = BJ.DIRECT
    clip: Any = None
    audit_conditioning: Any = None
    video_role: str = LG.AUTO
    trigger_line: str = ""
    free_vram_first: bool = True


@dataclass
class Hooks:
    """What the caller's surroundings supply."""
    check_interrupt: Callable[[], None] | None = None           # raises on ComfyUI's Stop
    node_id: str | None = None                                  # where progress text goes
    open_provider: Callable[..., Any] = open_provider
    phase: Callable[[str], None] = lambda name: None            # making_room, loading, reading, checking, ...
    on_text: Callable[[str | None], None] | None = None         # live text; None = a new text starts
    may_send_to: str | None = None                              # Settings.may_send_to; the node leaves it None
    may_stay: Callable[[], bool] = lambda: True                 # False: a render waits, so the prompt model must go


@dataclass
class Result:
    prompt: str
    negative: str
    report: str
    brief_json: str = ""
    audit: dict = field(default_factory=dict)
    repaired: bool = False
    usage: dict = field(default_factory=dict)


def room_maker(enabled: bool, progress: Callable[[str], None], check_interrupt: Callable[[], None] | None,
               phase: Callable[[str], None] = lambda name: None):
    """Settings.make_room for one run."""
    if not enabled:
        return None

    def make(need: int, other_process: bool) -> None:
        phase("making_room")
        vram.make_room(need, progress, check_interrupt, other_process)
    return make


def release(prov: Any, unload: bool) -> str | None:
    """Close the provider; a sentence for the report or None. Freeing never hides the real result."""
    try:
        said = prov.close(bool(unload))
    except Exception as e:  # noqa: BLE001
        _LOG.warning("H3 Prompt Writer: the prompt model could not be released (%s: %s)", type(e).__name__, e)
        return None
    if said:
        _LOG.info("H3 Prompt Writer: %s", said)
    return said


def _must_unload(req: Request, hooks: Hooks) -> bool:
    """unload_after, and also without it when the next render is already waiting for the GPU."""
    return bool(req.unload_after) or not hooks.may_stay()


def resolve_mode(req: Request, notes: list[str]) -> tuple[Mode, bool]:
    """(mode, is <Video 1> a lip guide). A lip guide is a replacement, so V2V edit becomes Replacement."""
    m = mode_for(req.mode)
    if req.video_role not in LG.VIDEO_ROLES:
        raise WriterError(f"Unknown video_role {req.video_role!r}. Pick one of: {', '.join(LG.VIDEO_ROLES)}.")
    if req.video_role != LG.LIP_GUIDE:
        return m, False
    if m.key not in ("V2VEdit", "Replacement"):
        notes.append(f"video role: '{LG.LIP_GUIDE}' is used only in Replacement and V2V edit; ignored in {m.key}")
        return m, False
    if m.key == "V2VEdit":
        m = mode_for("Replacement")
        notes.append("mode: V2V edit was written as Replacement, because the video role is a lip guide")
    notes.append("video role: lips and timing from <Video 1> (lip guide), look from the pictures")
    return m, True


def settle_references(req: Request, m: Mode, refs: list[media.Reference], notes: list[str]) -> list[media.Reference]:
    """Add the plate's own sound and check the inputs against the mode."""
    if m.key in ("V2VEdit", "Replacement", "Continuation") and req.keep_plate_audio:
        if media.add_plate_audio(refs) is not None:
            notes.append("plate audio: <Video 1> has sound; it is kept as an audio reference")
        elif any(r.ref == "<Video 1>" and r.has_audio for r in refs):
            notes.append("plate audio: not added - the 3-audio / 12-reference limit is reached")
    return assembly.validate(m, req.brief, float(req.duration_seconds), req.aspect_ratio, refs, notes)


def what_leaves(req: Request, refs: list[media.Reference]) -> str:
    """What a model on another machine gets, in words for the consent question: 'the text, 2 picture(s) and 1 sound(s)'.
    Counted like write() sends it: a video is one picture (its sheet), and only references with data count."""
    try:
        refs = settle_references(req, resolve_mode(req, [])[0], list(refs), [])
    except WriterError:                             # write() will stop on it; until then name everything
        pass
    pictures = sum(1 for r in refs if r.kind != "audio" and r.data) if req.media_to_model != pipeline.MEDIA_CHOICES[2] else 0
    sounds = sum(1 for r in refs if r.kind == "audio" and r.data) if req.media_to_model == pipeline.MEDIA_CHOICES[0] else 0
    parts = ["the text"] + [f"{n} {word}(s)" for n, word in ((pictures, "picture"), (sounds, "sound")) if n]
    return " and ".join(filter(None, (", ".join(parts[:-1]), parts[-1])))


def prepare(req: Request, m: Mode, refs: list[media.Reference], texts: dict, brief: str, lip_guide: bool = False,
            send_visual: bool = False, send_audio: bool = False, revise: tuple[str, str] | None = None) -> dict[str, Any]:
    return assembly.build(m, brief, float(req.duration_seconds), req.aspect_ratio, refs, texts,
                          req.system_prompt_override if req.provider != TEMPLATE else "", send_visual, send_audio,
                          lip_guide, revise)


def guide_texts(req: Request, m: Mode, report: list[str], may_fetch: bool = True) -> dict:
    """The official guide(s) of the mode, or the built-in summary, as assembly.build wants them. may_fetch False: only
    what is on the disk, whatever the request says."""
    gdir = dl.guide_dir()
    allow_fetch = may_fetch and dl.downloads_allowed(req.downloads)
    guide_notes: list[str] = []
    base_text, base_src = guides.load_guide("base", gdir, allow_fetch, notes=guide_notes)
    ref_text, ref_src = (guides.load_guide("reference", gdir, allow_fetch, notes=guide_notes)
                         if m.guide == "reference" else ("", ""))
    if not may_fetch and dl.downloads_allowed(req.downloads) and "built-in" in base_src + ref_src:
        guide_notes = [n for n in guide_notes if not n.endswith("downloads are off")] + [
            "the official guides (about 40 KB) are fetched when the job runs; this preview shows the built-in summary"]
    report.append(f"guide: {ref_src if m.guide == 'reference' else base_src}"
                  + (f" (+ shared base rules: {base_src})" if m.guide == "reference" else ""))
    report.extend("guide note: " + n for n in guide_notes)
    return {"base": base_text, "reference": ref_text, "base_official": base_src.startswith("official")}


def preview(req: Request, refs: list[media.Reference], sees: bool = True, hears: bool = False,
            revise: tuple[str, str] | None = None) -> tuple[dict[str, Any], list[str]]:
    """(the conversation write() would send, report lines). Asks no model, loads and downloads nothing. sees / hears:
    what the model takes. Marks each reference as sent or not."""
    notes: list[str] = []
    report: list[str] = []
    m, lips = resolve_mode(req, notes)
    refs = settle_references(req, m, refs, notes)

    class _Model:
        model = req.model_id or req.provider

        @staticmethod
        def capabilities():
            return {"images": sees, "audio": hears}
    send_visual, send_audio, media_notes = pipeline.media_plan(_Model, refs, req.media_to_model)
    texts = guide_texts(req, m, report, may_fetch=False)
    brief = req.brief
    if req.prompt_structure == BJ.STRUCTURED:
        if req.provider == TEMPLATE or BJ.from_text(brief) is not None:             # no model takes part in this
            _, brief, _ = _structure(None, brief, m, req.duration_seconds, refs, "", notes, req.max_tokens, req.seed)
        else:
            notes.append("brief JSON: the model first turns the brief into JSON, and the prompt is written from that; the "
                         "final text differs from this preview")
    return prepare(req, m, refs, texts, brief, lips, send_visual, send_audio, revise), report + notes + media_notes


def _with_trigger(prompt: str, trigger_line: str, report: list[str]) -> str:
    """The LoRA trigger as the first line. It is added after writing, so no model can reword it."""
    line = " ".join((trigger_line or "").split())
    if not line:
        return prompt
    if prompt.lstrip().startswith("{"):             # the model answered in JSON: a line before it would break it
        report.append(f"trigger line: {line!r} was NOT added, because the model answered in JSON; add it by hand")
        return prompt
    if prompt.split("\n", 1)[0].strip() == line:
        return prompt
    report.append(f"trigger line: {line!r} is the first line of the prompt (not sent to the prompt model)")
    return f"{line}\n\n{prompt}"


def _without_trigger(prompt: str, trigger_line: str) -> str:
    first, _, rest = prompt.strip().partition("\n")
    line = " ".join((trigger_line or "").split())
    return rest.strip() if line and first.strip() == line else prompt.strip()


def refine(req: Request, refs: list[media.Reference], prompt: str, instruction: str, hooks: Hooks | None = None,
           notes: list[str] | None = None) -> Result:
    """The prompt changed as the instruction says; audited and repaired like a new one."""
    if not (prompt or "").strip() or not (instruction or "").strip():
        raise WriterError("Refine needs the current prompt and an instruction that says what to change.")
    if req.provider == TEMPLATE:
        raise WriterError("The template (no LLM) cannot refine a prompt. Pick a model.")
    return write(req, refs, hooks, notes, (_without_trigger(prompt, req.trigger_line), instruction))


def write(req: Request, refs: list[media.Reference], hooks: Hooks | None = None, notes: list[str] | None = None,
          revise: tuple[str, str] | None = None) -> Result:
    """Raises WriterError (one plain sentence, keys removed)."""
    hooks = hooks or Hooks()
    notes = notes if notes is not None else []
    t0 = time.perf_counter()
    report: list[str] = []
    m, lips = resolve_mode(req, notes)
    refs = settle_references(req, m, refs, notes)
    negative_out = req.negative.strip() or DEFAULT_NEGATIVE
    if req.provider == TEMPLATE:
        return _write_template(req, m, lips, refs, negative_out, notes, report, t0)
    if req.provider in HTTP_PROVIDERS and offline():
        raise WriterError(f"{OFFLINE_ENV} is set (no network): {req.provider} is not used. Pick template (no LLM) "
                          f"or a local provider, or unset {OFFLINE_ENV}.")
    secret = ""
    prov = None
    try:
        progress = dl.Progress(hooks.node_id, report)
        settings = settings_for(req.provider, req.model_preset, req.model_id, req.base_url, req.api_key_env,
                                req.timeout_s, req.retries, req.device, req.dtype, req.quantization,
                                req.trust_remote_code, req.gguf_gpu_layers, req.context_tokens, req.downloads,
                                clip=req.clip,
                                make_room=room_maker(req.free_vram_first, progress, hooks.check_interrupt, hooks.phase))
        settings.may_send_to = hooks.may_send_to
        report.append(f"H3 Prompt Writer - {m.label} - {req.provider}")
        hooks.phase("loading")
        prov = hooks.open_provider(settings, progress)
        secret = getattr(getattr(prov, "cfg", None), "key", "") or ""
        visual = sum(1 for r in refs if r.kind in ("image", "video") and r.data)
        if visual and req.media_to_model != pipeline.MEDIA_CHOICES[2] and hasattr(prov, "prefer_vision"):
            prov.prefer_vision()
        send_visual, send_audio, media_notes = pipeline.media_plan(prov, refs, req.media_to_model)
        notes.extend(media_notes)
        if hasattr(prov, "prepare"):
            prov.prepare(visual if send_visual else 0, int(req.max_tokens))
        brief_obj, brief_for = None, req.brief
        if req.prompt_structure == BJ.STRUCTURED:
            brief_obj, brief_for, negative_out = _structure(prov, req.brief, m, req.duration_seconds, refs, negative_out,
                                                            notes, req.max_tokens, req.seed, hooks.check_interrupt)

        assembled = prepare(req, m, refs, guide_texts(req, m, report), brief_for, lips, send_visual, send_audio, revise)
        progress(f"writing with {prov.name}")
        # Ollama tells which: a model already in its memory only has to read; else it loads first
        hooks.phase("reading" if getattr(prov, "_ours", None) is False else "loading")
        result = pipeline.run(prov, assembled, repair=bool(req.repair), seed=int(req.seed),
                              temperature=float(req.temperature), max_tokens=int(req.max_tokens),
                              check_interrupt=hooks.check_interrupt, on_text=hooks.on_text, phase=hooks.phase)
        hooks.phase("releasing")
        done, prov = prov, None                         # released before the report, so the report can say so
        unload = _must_unload(req, hooks)
        released = release(done, unload)
        sent_imgs = sum(1 for r in refs if r.sent and r.kind == "image")
        sent_vids = sum(1 for r in refs if r.sent and r.kind == "video")
        sent_aud = sum(1 for r in refs if r.sent and r.kind == "audio")
        report.extend("reference: " + r.manifest_line() for r in refs)
        report.append(f"sent to the model: {sent_imgs} picture(s), {sent_vids} video sheet(s), "
                      f"{sent_aud} audio clip(s)" + (" ; custom system prompt" if assembled["system_custom"] else ""))
        report.extend(notes)
        report.append(_audit_line(result["audit"]))
        report.extend(_binding_lines(m, result["prompt"], refs, req.audit_conditioning))
        if result["repair_attempted"]:
            report.append(f"repair: {result['repair_method']} for {result['repair_reason']} - "
                          + ("applied" if result["repair_applied"] else f"not applied ({result['repair_failure']})"))
        u = result["usage"]
        report.append(f"tokens: {u.get('prompt_tokens', 0)} in, {u.get('completion_tokens', 0)} out; "
                      f"generation {result['seconds']:.1f} s; total {time.perf_counter() - t0:.1f} s")
        report.extend("http: " + line for line in getattr(done, "log", []))
        if released:
            report.append("prompt model: " + released)
            if unload and not req.unload_after:
                report.append("prompt model: unload_after is off, but a render is waiting, so it does not stay")
        report.append("a model reply is not deterministic: change seed for another (same inputs = cached)")
        prompt = _format(_with_trigger(result["prompt"], req.trigger_line, report), req.output_format, m,
                         req.duration_seconds, req.aspect_ratio, refs, negative_out, report)
        return Result(prompt, negative_out, "\n".join(scrub(line, secret) for line in report),
                      scrub(BJ.dumps(brief_obj), secret) if brief_obj is not None else "", result["audit"],
                      result["repair_applied"], u)
    except NotAllowedOutside:
        raise
    except WriterError as e:
        raise WriterError(scrub(e.message, secret)) from None
    finally:
        if prov is not None:                            # an error or Stop on the way
            release(prov, _must_unload(req, hooks))


def _write_template(req: Request, m: Mode, lips: bool, refs: list[media.Reference], negative_out: str,
                    notes: list[str], report: list[str], t0: float) -> Result:
    for r in refs:
        r.sent = False
    brief_obj, brief_for = None, req.brief
    if req.prompt_structure == BJ.STRUCTURED:
        brief_obj, brief_for, negative_out = _structure(None, req.brief, m, req.duration_seconds, refs, negative_out,
                                                        notes, req.max_tokens, req.seed)
    prompt = template.write(m, brief_for, float(req.duration_seconds), refs, lips)
    if lips and LG.guide_words(brief_for):
        notes.append("brief: sentences with " + ", ".join(LG.guide_words(brief_for)) + " were left out of the prompt, "
                     "because H3 should not read about the drawing")
    assembled = prepare(req, m, refs, {"base": guides.BUILTIN_BASE, "reference": guides.BUILTIN_REFERENCE}, brief_for,
                        lips)
    audit = pipeline.audit(prompt, assembled)
    report.append(f"H3 Prompt Writer - {m.label} - template (no LLM), deterministic, offline")
    report.extend("reference: " + r.manifest_line() for r in refs)
    report.extend(notes)
    report.append(_audit_line(audit))
    report.extend(_binding_lines(m, prompt, refs, req.audit_conditioning))
    prompt = _format(_with_trigger(prompt, req.trigger_line, report), req.output_format, m, req.duration_seconds,
                     req.aspect_ratio, refs, negative_out, report)
    report.append(f"time: {time.perf_counter() - t0:.2f} s")
    return Result(prompt, negative_out, "\n".join(report), BJ.dumps(brief_obj) if brief_obj is not None else "", audit)


def settings_for(provider, model_preset, model_id, base_url, api_key_env, timeout_s, retries, device, dtype,
              quantization, trust_remote_code, gguf_gpu_layers, context_tokens, downloads, clip=None, make_room=None) -> Settings:
    preset = catalog.lookup(model_preset) if provider in (HF_LOCAL, GGUF_LOCAL) else None
    if preset is not None and preset.get("provider") != ("hf" if provider == HF_LOCAL else "gguf"):
        raise WriterError(f"The preset {model_preset} is a {preset.get('provider').upper()} model; pick the "
                          f"matching provider or clear model_preset.")
    reason = catalog.unavailable_reason(preset)
    if reason:
        raise WriterError(f"The preset {model_preset} cannot run here: {reason}")
    return Settings(provider=provider, model_id=model_id, preset=preset, base_url=base_url,
                    api_key_env=api_key_env, timeout_s=float(timeout_s), retries=int(retries),
                    device=device, dtype=dtype, quantization=quantization,
                    trust_remote_code=bool(trust_remote_code), gguf_gpu_layers=int(gguf_gpu_layers),
                    context_tokens=int(context_tokens), downloads=downloads, clip=clip, make_room=make_room)


def _structure(prov, brief, m, duration, refs, negative_out, notes, max_tokens, seed, check_interrupt=None):
    """L9.468 H3: brief -> validated JSON -> rendered brief. (obj, rendered brief, negative with the JSON's terms)."""
    obj = BJ.from_text(brief)
    if obj is not None:
        notes.append("brief JSON: the brief is a c2c.h3_brief.v1 object - used as written")
    elif prov is None:
        obj = BJ.parse_brief(brief, m, float(duration), refs)
        notes.append("brief JSON: deterministic parser (no LLM)")
    else:
        r = prov.complete(BJ.llm_messages(brief, m, float(duration), refs), temperature=0.0, top_p=1.0,
                          max_tokens=int(max_tokens), seed=int(seed), check_interrupt=check_interrupt)
        parsed, fixes = JP.repair(r.get("text", ""))
        if parsed is None:
            obj = BJ.parse_brief(brief, m, float(duration), refs)
            notes.append(f"brief JSON: the model's reply is not JSON ({'; '.join(fixes)}) - the deterministic "
                         f"parser was used instead")
        else:
            obj = BJ.normalize(parsed, m, float(duration))
            notes.append("brief JSON: written by the model" + (f" (repaired: {', '.join(fixes)})" if fixes else ""))
    BJ.require_valid(obj, refs, float(duration))
    rendered = BJ.render_brief(obj)
    if not rendered.strip():
        raise WriterError("brief JSON: nothing to render - it has no subject, action, camera, light or sound. "
                          "Describe what happens in the brief.")
    terms = (obj.get("negatives") or {}).get("terms") or []
    if terms:
        notes.append(f"brief JSON: {len(terms)} negative term(s) added to NEGATIVE (NegPiP terms in BRIEF_JSON)")
    return obj, rendered, BJ.negative_with_terms(negative_out, obj)


def _binding_lines(m, prompt, refs, conditioning) -> list[str]:
    """L9.468 H1: warnings only. Reference modes name every reference; base-mode pictures are keyframes."""
    out = BN.prompt_binding_warnings(prompt, BN.labels_of(refs)) if m.guide == "reference" else []
    out += BN.conditioning_vae_warnings(conditioning, prompt)
    return ["WARNING " + w for w in out]


def _format(prompt, output_format, m, duration, aspect_ratio, refs, negative_out, report) -> str:
    if output_format != JP.JSON_IMAGE:
        return prompt
    try:
        out, notes = JP.build(prompt, m.label, float(duration), aspect_ratio, refs, negative_out)
    except ValueError as e:
        raise WriterError(str(e)) from None
    report.extend(notes)
    return out


def _audit_line(audit: dict) -> str:
    failures = audit_failures(audit)
    status = "pass" if audit.get("official_format_pass") else "FAIL"
    line = f"format audit: {status}"
    if failures:
        line += " - " + "; ".join(failures)
    if audit.get("quality_warnings"):
        line += " ; warnings: " + ", ".join(audit["quality_warnings"])
    if audit.get("on_screen_change_requested"):
        line += (" ; the brief asks for an on-screen change, so the first-frame rule is off (the replacement is not "
                 "locked in from the first frame)")
    if audit.get("detailed_description_words") is not None:
        line += f" ; detailed_description {audit['detailed_description_words']} words"
    return line
