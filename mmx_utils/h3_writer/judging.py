"""Judge adherence as one call (moved out of the node; L9.468, L9.680): a vision model rates each clause of a prompt against
frames of the clip it made. judge.py holds the questions, the scoring and the reports; this runs them.

    judge(request, frames, pictures, hooks) -> JudgeResult

Local or explicitly chosen providers only. It asks once (or two to three times with two_pass) and never starts a render.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from mmx_utils.llm_http import OFFLINE_ENV, offline, scrub

from . import downloads as dl
from . import judge as J
from . import media, service
from .modes import WriterError
from .providers import HTTP_PROVIDERS, TEMPLATE


@dataclass
class JudgeRequest:
    request: service.Request        # provider and its settings; brief stands in for a blank prompt
    prompt: str = ""                # the prompt that made the clip
    samples: int = 8
    two_pass: bool = False          # samples is not used then
    whole: bool = False             # every clause, in several questions when needed, and sound left out (the window)


@dataclass
class JudgeResult:
    prompt: str                     # repaired, or as it was
    negative: str
    report: str
    judge_json: str
    score: float                    # 0..1, J.NOT_RUN_SCORE = not judged


def judge(req: JudgeRequest, frames: Any, pictures: Any = (), hooks: service.Hooks | None = None,
          notes: list[str] | None = None) -> JudgeResult:
    """frames: the clip [T,H,W,C]. pictures: IMAGE batches the judge also sees as <Picture N>. Raises WriterError."""
    t0 = time.perf_counter()
    hooks, r = hooks or service.Hooks(), req.request
    negative_out = r.negative.strip() or service.DEFAULT_NEGATIVE
    prompt = (req.prompt or "").strip() or (r.brief or "").strip()
    head = f"H3 Prompt Writer - judge adherence - {r.provider}"
    if r.provider == TEMPLATE:
        raise WriterError("judge adherence needs a vision model: template (no LLM) cannot look at frames. Pick a "
                          "local vision model (for example Qwen3-VL or Gemma 4 with huggingface transformers) "
                          "or set task to 'write prompt'.")
    if not prompt:
        raise WriterError("judge adherence: judge_prompt and brief are both empty; connect the prompt that made "
                          "the clip.")
    clauses = J.split_clauses(prompt, req.whole)
    seen = [c for c in clauses if c["kind"] != J.SOUND]
    total = int(frames.shape[0]) if frames is not None and hasattr(frames, "shape") else 0

    def done(rep: dict, out_prompt: str, lines: list[str], secret: str = "") -> JudgeResult:
        sc = rep.get("score")
        lines = [head, *(notes or [])] + lines + [
            f"adherence: {rep['status'] if sc is None else f'{sc:.3f}'}" + (f" - {rep['reason']}" if rep.get("reason") else ""),
            f"time: {time.perf_counter() - t0:.2f} s"]
        return JudgeResult(out_prompt, negative_out, "\n".join(scrub(x, secret) for x in lines), scrub(J.dumps(rep), secret),
                           J.NOT_RUN_SCORE if sc is None else float(sc))

    if total < 1:
        return done(J.not_run("judge_frames is not connected or empty (zero frames)", clauses), prompt, [])
    if not seen:
        return done(J.not_run("the prompt has no clause that pictures can show" if clauses else
                              "the prompt has no clause to check", clauses), prompt, [])
    if r.provider in HTTP_PROVIDERS and offline():
        raise WriterError(f"{OFFLINE_ENV} is set (no network): {r.provider} is not used. Pick a local provider, or "
                          f"unset {OFFLINE_ENV}.")
    report: list[str] = []
    progress = dl.Progress(hooks.node_id, report)
    settings = service.settings_for(r.provider, r.model_preset, r.model_id, r.base_url, r.api_key_env, r.timeout_s, r.retries,
                                    r.device, r.dtype, r.quantization, r.trust_remote_code, r.gguf_gpu_layers,
                                    r.context_tokens, r.downloads, clip=r.clip,
                                    make_room=service.room_maker(r.free_vram_first, progress, hooks.check_interrupt))
    settings.may_send_to = hooks.may_send_to
    prov = hooks.open_provider(settings, progress)
    secret = getattr(getattr(prov, "cfg", None), "key", "") or ""
    try:
        if hasattr(prov, "prefer_vision"):
            prov.prefer_vision()
        name = getattr(prov, "model", "") or getattr(prov, "name", r.provider)
        if not prov.capabilities().get("images"):
            why = prov.why_no_images() + ". " if hasattr(prov, "why_no_images") else ""
            raise WriterError(f"judge adherence needs a vision model; {name} is text-only (it cannot take "
                              f"images). {why}Pick a vision model such as Qwen3-VL or Gemma 4.")
        references = ([(p.ref, p.data) for p in media.collect_references(*pictures) if p.kind == "image"]
                      if pictures else [])
        if hasattr(prov, "prepare"):
            prov.prepare(len(references) + (len(J.PASS_FRACTIONS["A"]) if req.two_pass else int(req.samples)),
                         int(r.max_tokens))

        def ask(idx: list[int], asked: list[dict]) -> dict:
            jpegs = [media.image_to_jpeg(frames[i])[0] for i in idx]
            lists = J.questions(asked)
            return J.join([ask_one(jpegs, some, len(seen) <= J.MAX_CLAUSES) for some in lists])

        def ask_one(jpegs: list[bytes], asked: list[dict], rewrite: bool) -> dict:
            reply = prov.complete(J.judge_messages(asked, prompt, jpegs, references, unsure=req.two_pass, rewrite=rewrite),
                                  temperature=0.0,
                                  top_p=1.0, max_tokens=int(r.max_tokens), seed=int(r.seed),
                                  check_interrupt=hooks.check_interrupt)
            got = J.parse_reply(reply.get("text", ""), asked)
            if got["status"] == J.NOT_RUN and reply.get("problem"):
                got["reason"] = reply["problem"]
            elif reply.get("finish_reason") == "length" and got["status"] == J.NOT_RUN:
                got["reason"] = "the judge reply was cut off at max_tokens: raise it; " + got["reason"]
            return got

        extra: dict = {}
        pass_lines: list[str] = []
        if req.two_pass:
            idx, parsed, extra, pass_lines = _two_passes(ask, total, seen)
        else:
            idx = J.sample_indices(total, int(req.samples))
            parsed = ask(idx, seen)
        closing, prov = prov, None                  # released before the report, so the report can say so
        released = service.release(closing, r.unload_after)
        if references:
            extra["reference_pictures"] = [label for label, _ in references]
            pass_lines.append(f"reference pictures shown to the judge: {', '.join(extra['reference_pictures'])}")
        sc = J.score(clauses, parsed["verdicts"], unsure_fails=req.two_pass) if parsed["status"] == "ok" else None
        out_prompt, source = (J.repaired_prompt(prompt, clauses, parsed["verdicts"], parsed["suggestion"],
                                                unsure_fails=req.two_pass)
                              if sc is not None else (prompt, "not repaired (NOT RUN)"))
        rep = J.report(clauses, parsed, sc, judge_model=str(name), frames=len(idx), total_frames=total,
                       source=source, unsure_fails=req.two_pass, extra=extra)
        lines = report + [f"frames: {len(idx)} of {total} ({'two passes' if req.two_pass else 'evenly sampled'}: {idx})",
                          f"clauses: {len(clauses)} ({sum(1 for c in clauses if c['low_confidence'])} "
                          f"low-confidence, not scored)",
                          f"repaired prompt: {source}"] + pass_lines + rep["notes"]
        if rep["retention_marker"]:
            lines.append(f"delivered retention: {rep['retention_marker']}")
        lines += ["http: " + x for x in getattr(closing, "log", [])]
        if released:
            lines.append("prompt model: " + released)
        return done(rep, out_prompt, lines, secret)
    except WriterError as e:
        raise WriterError(scrub(e.message, secret)) from None
    finally:
        if prov is not None:                        # an error or Stop on the way
            service.release(prov, r.unload_after)


def _two_passes(ask, total: int, clauses: list) -> tuple[list[int], dict, dict, list[str]]:
    """L9.680: pass A, pass B on other frames, pass C only for the clauses they disagree on.
    (frames used, merged reply, extra report keys, report lines)."""
    idx = J.pass_indices(total)
    a = ask(idx["A"], clauses)
    b = ask(idx["B"], clauses) if idx["B"] else {"status": J.NOT_RUN, "reason": "the clip is too short for a second "
                                                 "set of frames", "verdicts": {}, "suggestion": ""}
    used = idx["A"] + idx["B"]
    extra = {"passes": 2, "stability": None}
    good = [p for p in (a, b) if p["status"] == "ok"]
    if len(good) < 2:                       # one usable pass is a plain one-pass result, and it says so
        out = good[0] if good else a
        why = (b if a["status"] == "ok" else a)["reason"]
        return used, out, {**extra, "passes": len(good)}, [f"two-pass audit: only {len(good)} usable pass ({why}); "
                                                           f"stability was not measured"]
    split = J.disagreements(clauses, a["verdicts"], b["verdicts"])
    c: dict = {}
    third = "no clause was disputed"
    if split and not idx["C"]:
        third = f"{len(split)} disputed clause(s) stay unsure: the clip is too short for a third look"
    elif split:
        reply = ask(idx["C"], split)
        c, used = reply["verdicts"], used + idx["C"]
        if c:
            extra["passes"] = 3
            third = f"{len(c)} of {len(split)} disputed clause(s) judged a third time"
        else:
            third = f"{len(split)} disputed clause(s) stay unsure: the third look gave no usable verdict ({reply['reason']})"
    verdicts, extra["stability"] = J.merge_passes(clauses, a["verdicts"], b["verdicts"], c)
    extra["tie_break_clauses"] = [x["id"] for x in split]
    return used, {"status": "ok", "reason": "", "verdicts": verdicts, "suggestion": a["suggestion"] or b["suggestion"]}, \
        extra, [f"two-pass audit: stability {extra['stability']} ({third}); a score "
                f"difference smaller than 1 - stability is judge noise"]
