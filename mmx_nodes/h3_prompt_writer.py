"""H3 Prompt Writer (owner order 2026-11-23; design docs/PLAN_h3_prompt_writer_node.md).

The H3 Prompt Writer's prompt logic (third_party/ComfyUI-MiniMaxH3-Prompt-Writer, MIT, H3 Prompt Writer contributors)
as a workflow node: pictures, a video or an image sequence and audio come in as sockets, the mode picks the official
H3 prompt structure, the provider is any of a deterministic template, local Hugging Face transformers (any model id),
local GGUF, Ollama, an OpenAI-compatible server, or the OpenAI / Anthropic / Gemini APIs. The written prompt is audited
against the official format and repaired once when an objective check fails. The floating writer window is a second face of
this node: its jobs run through it (task "window job"), and its routes are in mmx_utils/h3_writer/routes.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.h3_writer import capture as C  # noqa: E402
from mmx_utils.h3_writer import catalog, guides, jobs, judging, media, pipeline, service  # noqa: E402, F401
from mmx_utils.h3_writer import brief_json as BJ  # noqa: E402
from mmx_utils.h3_writer import downloads as dl  # noqa: E402
from mmx_utils.h3_writer import judge as J  # noqa: E402
from mmx_utils.h3_writer import json_prompt as JP  # noqa: E402
from mmx_utils.h3_writer import lip_guide as LG  # noqa: E402
from mmx_utils.h3_writer.hf_local import DEVICES, DTYPES, QUANTIZATIONS  # noqa: E402
from mmx_utils.h3_writer.modes import ASPECT_RATIOS, MODES, WriterError, mode_for  # noqa: E402
from mmx_utils.h3_writer.providers import (  # noqa: E402
    CORE_CLIP,
    GGUF_LOCAL,
    HF_LOCAL,
    HTTP_PROVIDERS,
    PROVIDERS,
    TEMPLATE,
    open_provider,
)
from mmx_utils.h3_writer.service import settings_for as _settings  # noqa: E402, F401 - read by others under this name
from mmx_utils.llm_http import OLLAMA, pasted_key_note  # noqa: E402

_LLM = [p for p in PROVIDERS if p not in (TEMPLATE, CORE_CLIP)]
_GEN = _LLM + [CORE_CLIP]          # every provider that generates text (core_clip has no model_id / downloads)
_LOCAL = [HF_LOCAL, GGUF_LOCAL]
_HTTP = list(HTTP_PROVIDERS)
_LIP_MODES = [m for m in MODES if m.split(" - ")[0] in ("V2V edit", "Replacement")]
_EDIT_MODES = [m for m in MODES if m.split(" - ")[0] in ("V2V edit", "Replacement", "Continuation")]


def _show(*providers: str, section: str | None = None) -> dict:
    d: dict = {"c2c_show_if": {"provider": list(providers)}}
    if section:
        d["c2c_section"] = section
    return d


def _interrupt_check():
    try:
        import comfy.model_management as mm
        return mm.throw_exception_if_processing_interrupted
    except Exception:  # noqa: BLE001 - outside ComfyUI (tests)
        return None


def _node_id() -> str | None:
    try:
        from comfy_execution.utils import get_executing_context
        ctx = get_executing_context()
        return str(ctx.node_id) if ctx is not None else None
    except Exception:  # noqa: BLE001
        return None


def _ui(out: "io.NodeOutput") -> "io.NodeOutput":
    """L9.468 / L9.680 (Neon UI): prompt, report, judge_json, score and brief_json also go to the node as ui, so the
    front end draws them after every run; the outputs themselves are unchanged."""
    a = out.args
    out.ui = {"report": [a[2]], "brief_json": [a[5]], "prompt": [a[0]], "judge_json": [a[3]],
              "adherence_score": [a[4]]}
    return out


class MiniMaxH3_H3PromptWriter(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_H3PromptWriter",
            has_intermediate_output=True,  # L9.468: core resends the whole _ui() payload on a cache hit
            display_name="H3 Prompt Writer",
            category="MiniMax H3/Prompt",
            description=(
                "Writes a MiniMax H3 prompt in the official format for the chosen mode, looking at the connected "
                "pictures, video and audio. Any model: the offline template, local Hugging Face or GGUF models, "
                "Ollama, an OpenAI-compatible server, or the OpenAI / Anthropic / Gemini APIs."
            ),
            inputs=[
                io.Combo.Input("mode", options=list(MODES), default=MODES[0],
                               tooltip="The H3 task. It decides the prompt structure and which references it needs."),
                io.String.Input("brief", default="", multiline=True,
                                tooltip="What should happen, in plain words. Name references as <Picture 1>, "
                                        "<Video 1>, <Audio 1> to give each a role."),
                io.Float.Input("duration_seconds", default=5.0, min=1.0, max=20.0, step=0.5,
                               tooltip="Target video length in seconds."),
                io.Combo.Input("aspect_ratio", options=list(ASPECT_RATIOS), default=ASPECT_RATIOS[0],
                               tooltip="Aspect ratio stated to the model in the request (LLM providers; the template "
                                       "does not use it). Text only: nothing is resized."),
                io.Combo.Input("provider", options=list(PROVIDERS), default=TEMPLATE,
                               tooltip="template (no LLM) is offline and deterministic. The others write the prompt "
                                       "with a model: local (transformers, GGUF) or over HTTP."),
                io.Combo.Input("model_preset", options=list(catalog.preset_labels()), default=catalog.CUSTOM,
                               tooltip="A tested model list. model_id, when filled, wins.",
                               extra_dict=_show(*_LOCAL)),
                io.String.Input("model_id", default="",
                                tooltip="Any model: a Hugging Face repo id (Qwen/Qwen3-VL-4B-Instruct, "
                                        "google/gemma-4-E4B-it, Jackrong/Qwopus3.5-4B-v3 ...), a local folder or "
                                        ".gguf file, org/repo::file.gguf, an Ollama tag or an API model name.",
                                extra_dict=_show(*_LLM)),
                io.String.Input("base_url", default="", tooltip="Blank = the provider's default address.",
                                extra_dict=_show(*_HTTP, section="Provider")),
                io.String.Input("api_key_env", default="",
                                tooltip="The NAME of the environment variable holding the API key (blank = the "
                                        "provider's usual one). The key is never stored in the workflow.",
                                extra_dict=_show(*_HTTP, section="Provider")),
                io.Combo.Input("device", options=list(DEVICES), default="auto",
                               tooltip="Local transformers model only: where it runs. auto = CUDA when available, "
                                       "else CPU; cuda stops with an error when there is no GPU.",
                               extra_dict=_show(HF_LOCAL)),
                io.Combo.Input("dtype", options=list(DTYPES), default="auto",
                               tooltip="Local transformers model only: weight precision. auto = float32 on CPU, the "
                                       "checkpoint's own dtype on CUDA.", extra_dict=_show(HF_LOCAL)),
                io.Combo.Input("quantization", options=list(QUANTIZATIONS), default="none",
                               tooltip="8-bit / 4-bit need bitsandbytes and a CUDA GPU.", extra_dict=_show(HF_LOCAL)),
                io.Boolean.Input("trust_remote_code", default=False,
                                 tooltip="Run the model repo's own Python code. Only for repos you trust.",
                                 extra_dict=_show(HF_LOCAL)),
                io.Int.Input("gguf_gpu_layers", default=-1, min=-1, max=999,
                             tooltip="Layers on the GPU (-1 = all, 0 = CPU only).", extra_dict=_show(GGUF_LOCAL)),
                io.Int.Input("context_tokens", default=16384, min=2048, max=131072, step=1024,
                             tooltip="llama.cpp context size.", extra_dict=_show(GGUF_LOCAL)),
                io.Boolean.Input("unload_after", default=True,
                                 tooltip="Free the prompt model after the run (also after an error or Stop), so H3 has the "
                                         "GPU memory. Ollama: only a model this node loaded is released; one that was "
                                         "already in Ollama's memory stays.",
                                 extra_dict=_show(HF_LOCAL, OLLAMA)),
                io.Combo.Input("downloads", options=list(dl.DOWNLOAD_CHOICES),
                               default=dl.DOWNLOAD_CHOICES[0],
                               tooltip="Download a missing local model (and the two official H3 guides, 40 KB) into "
                                       "models/LLM when the node runs. The C2C setting 'Never download models' always "
                                       "wins.", extra_dict=_show(*_LLM)),
                io.Combo.Input("media_to_model", options=list(pipeline.MEDIA_CHOICES),
                               default=pipeline.MEDIA_CHOICES[0],
                               tooltip="What the model receives besides the reference labels.",
                               extra_dict=_show(*_GEN)),
                io.Int.Input("video_samples", default=6, min=2, max=24,
                             tooltip="Frames on each video's contact sheet."),
                io.Float.Input("temperature", default=1.0, min=0.0, max=2.0, step=0.05,
                               tooltip="Sampling temperature of the model's reply (top_p 0.95); the one repair "
                                       "request always uses 0.3.",
                               extra_dict=_show(*_GEN, section="Advanced")),
                io.Int.Input("max_tokens", default=2048, min=256, max=16384,
                             tooltip="Most tokens the model may reply with. A reply cut off at this limit is an "
                                     "error: raise it.",
                             extra_dict=_show(*_GEN, section="Advanced")),
                # control_after_generate=False: the frontend would otherwise add a "randomize" control to any
                # input named seed, so every queue would ask the model again and the prompt would never be cached.
                io.Int.Input("seed", default=0, min=0, max=2**31 - 1, control_after_generate=False,
                             tooltip="Change it for a different reply from the same inputs.",
                             extra_dict=_show(*_GEN, section="Advanced")),
                io.Boolean.Input("repair", default=True,
                                 tooltip="When an objective format check fails, ask the model for one correction.",
                                 extra_dict=_show(*_GEN, section="Advanced")),
                io.Int.Input("timeout_s", default=180, min=5, max=1800,
                             tooltip="Longest wait for one reply (HTTP request or llama.cpp child process).",
                             extra_dict=_show(*_HTTP, GGUF_LOCAL, section="Provider")),
                io.Int.Input("retries", default=1, min=0, max=3,
                             tooltip="Extra attempts after a timeout, 429 or 5xx.",
                             extra_dict=_show(*_HTTP, section="Provider")),
                io.String.Input("system_prompt_override", default="", multiline=True,
                                tooltip="Blank = the ported mode instructions.",
                                extra_dict=_show(*_GEN, section="Advanced")),
                io.String.Input("negative", default="", multiline=True,
                                tooltip="Blank = a short default negative.", extra_dict={"c2c_section": "Advanced"}),
                io.Boolean.Input("keep_plate_audio", default=True,
                                 tooltip="V2V edit / Replacement / Continuation: the source video's own sound is "
                                         "kept (audio reuse) when it has one.",
                                 extra_dict={"c2c_show_if": {"mode": _EDIT_MODES}}),
                io.Image.Input("images", optional=True, tooltip="Pictures: each batch item is the next <Picture N>."),
                io.Image.Input("images_2", optional=True, tooltip="More pictures (another size), numbered after images."),
                io.Image.Input("images_3", optional=True, tooltip="More pictures, numbered after images_2."),
                io.Video.Input("video", optional=True, tooltip="<Video 1>: the source or reference video."),
                io.Image.Input("video_frames", optional=True,
                               tooltip="A video as an IMAGE sequence: the next <Video N>."),
                io.Float.Input("video_frames_fps", default=24.0, min=1.0, max=240.0, optional=True,
                               tooltip="Frame rate of video_frames, for the timestamps."),
                io.Audio.Input("audio", optional=True,
                               tooltip="<Audio 1>. Mixed to mono, the first 30 s sent as 16 kHz WAV when "
                                       "media_to_model sends media and the model takes audio; otherwise only the "
                                       "label (its role comes from the brief)."),
                # L9.468 judge mode: appended last AND optional - the frontend lays out required widgets before optional ones, so a
                # required combo here would sit before video_frames_fps and take its saved value (live r3 bug).
                io.Combo.Input("task", options=[*J.TASKS, C.WINDOW_TASK], default=J.WRITE, optional=True,
                               tooltip="write prompt = the Writer as before. judge adherence = a vision model rates "
                                       "each clause of judge_prompt against judge_frames (present / partial / absent) "
                                       "and suggests a repaired prompt. Re-queue with the repair yourself (at most 2 "
                                       "rounds is a good limit); the node never loops. window job = used only by the "
                                       "writer window."),
                io.Image.Input("judge_frames", optional=True,
                               tooltip="Judge adherence: the rendered clip as an IMAGE sequence."),
                io.String.Input("judge_prompt", default="", multiline=True, optional=True,
                                tooltip="Judge adherence: the prompt that made the clip (blank = brief).",
                                extra_dict={"c2c_show_if": {"task": [J.JUDGE]}}),
                io.Int.Input("judge_samples", default=8, min=1, max=24, optional=True,
                             tooltip="Judge adherence: frames sampled evenly from judge_frames.",
                             extra_dict={"c2c_show_if": {"task": [J.JUDGE]}}),
                # L9.470: appended last AND optional (same reason as task); default "text" keeps the old output byte for byte.
                io.Combo.Input("output_format", options=list(JP.FORMATS), default=JP.TEXT, optional=True,
                               tooltip="text = the official text prompt (as before). json (H3 image) = the same "
                                       "prompt as validated JSON (C2C schema c2c.h3_prompt.v1: its own section "
                                       "names, mode, references, negative). No community JSON schema exists; "
                                       "a model reply that is already JSON is repaired (fences, trailing commas)."),
                # L9.468 (H3 / core_clip / H1): appended last AND optional, defaults keep every old output byte for byte.
                io.Combo.Input("prompt_structure", options=list(BJ.STRUCTURES), default=BJ.DIRECT, optional=True,
                               tooltip="direct = as before. brief -> JSON -> prompt = the brief is first split into "
                                       "JSON (subjects, <Picture N> bindings, action beats with timing, camera, "
                                       "lighting / colour, audio, negatives as NegPiP terms), then the prompt is "
                                       "written from that JSON (BRIEF_JSON output). A brief that is such a JSON is "
                                       "used as written."),
                io.Clip.Input("clip", optional=True,
                              tooltip="core CLIP provider: a complete Gemma 4 or Qwen3-VL text encoder that writes the "
                                      "prompt itself. The MiniMax H3 Qwen3-VL 32B encoder is cut down for conditioning "
                                      "and cannot write text; the node says so."),
                io.Conditioning.Input("audit_conditioning", optional=True,
                                      tooltip="Optional check: the Reference to Video conditioning. The report warns "
                                              "when the prompt names pictures / videos but no reference latent is "
                                              "attached (no VAE connected). Nothing is changed."),
                # L9.680: appended last AND optional; the defaults judge exactly as before.
                io.Combo.Input("judge_passes", options=list(J.PASSES), default=J.ONE_PASS, optional=True,
                               tooltip="Judge adherence: 1 pass = as before. 2 passes + tie-break = the clip is judged "
                                       "twice on different frames (5 each, judge_samples is not used); clauses on which "
                                       "the two differ are judged a third time and the majority wins. Reports a "
                                       "stability score; a clause that stays unsure counts as not shown.",
                               extra_dict={"c2c_show_if": {"task": [J.JUDGE]}}),
                io.Boolean.Input("judge_with_references", default=False, optional=True,
                                 tooltip="Judge adherence: also show the judge the connected pictures (images, "
                                         "images_2, images_3) as <Picture N>, so it can compare the clip with them.",
                                 extra_dict={"c2c_show_if": {"task": [J.JUDGE]}}),
                # 2027-01-01: appended last AND optional; the defaults write the same prompt as before.
                io.Combo.Input("video_role", options=list(LG.VIDEO_ROLES), default=LG.AUTO, optional=True,
                               tooltip="What <Video 1> is. auto and source plate = the footage to edit, as before. lip "
                                       "guide on the plate = the footage with a shaped mouth drawn over it: the prompt "
                                       "takes lips and timing from <Video 1> and the look from the pictures, and never "
                                       "names the drawing. It is written as a Replacement. Use a picture with a closed "
                                       "mouth. Wording alone cannot make lips exact.",
                               extra_dict={"c2c_show_if": {"mode": _LIP_MODES}}),
                io.String.Input("trigger_line", default="", optional=True,
                                tooltip="A LoRA trigger (for example FaceSwap), written as the first line of the prompt with "
                                        "an empty line after it. The prompt model never sees it, so it cannot be reworded.",
                                extra_dict={"c2c_show_if": {"task": [J.WRITE]}}),
                io.Boolean.Input("free_vram_first", default=True, optional=True,
                                 tooltip="Before a local prompt model loads: unload ComfyUI's models when the free GPU memory "
                                         "is too small for it. With enough room nothing is unloaded. The next render loads "
                                         "them again.",
                                 extra_dict=_show(HF_LOCAL, GGUF_LOCAL, OLLAMA)),
                # the writer window's jobs: appended last AND optional; blank = the node as before
                io.String.Input("window_job", default="", optional=True,
                                tooltip="Filled by the writer window when it queues a job. Leave it blank.",
                                extra_dict={"c2c_show_if": {"task": [C.WINDOW_TASK]}}),
            ],
            outputs=[
                io.String.Output("prompt", display_name="PROMPT",
                                 tooltip="The H3 prompt in the mode's official format: the template's text, or the "
                                         "model's reply (corrected once when repair is on and the format audit "
                                         "fails)."),
                io.String.Output("negative", display_name="NEGATIVE",
                                 tooltip="The negative input, or a short built-in default negative when it is blank."),
                io.String.Output("report", display_name="REPORT",
                                 tooltip="Text report: mode and provider, each reference and whether it was sent, "
                                         "guide source, format audit, repair, tokens and timing (API keys removed)."),
                io.String.Output("judge_json", display_name="JUDGE_JSON",
                                 tooltip="Judge adherence: per-clause verdicts and reasons as JSON (blank when "
                                         "writing)."),
                io.Float.Output("adherence_score", display_name="ADHERENCE",
                                tooltip="Judge adherence: 0..1 over the scored clauses (camera clauses are not "
                                        "scored). -1 = NOT RUN (no frames, unparseable reply, or writing)."),
                io.String.Output("brief_json", display_name="BRIEF_JSON",
                                 tooltip="prompt_structure = brief -> JSON -> prompt: the structured brief the prompt "
                                         "was written from (schema c2c.h3_brief.v1; negatives.negpip feeds the NegPiP "
                                         "node's terms). Blank otherwise."),
            ],
        )

    @classmethod
    def execute(cls, mode=MODES[0], brief="", duration_seconds=5.0, aspect_ratio=ASPECT_RATIOS[0], provider=TEMPLATE,
                model_preset=catalog.CUSTOM, model_id="", base_url="", api_key_env="", device="auto", dtype="auto",
                quantization="none", trust_remote_code=False, gguf_gpu_layers=-1, context_tokens=16384,
                unload_after=True, downloads=dl.DOWNLOAD_CHOICES[0], media_to_model=pipeline.MEDIA_CHOICES[0],
                video_samples=6, temperature=1.0, max_tokens=2048, seed=0, repair=True, timeout_s=180, retries=1,
                system_prompt_override="", negative="", keep_plate_audio=True, images=None, images_2=None,
                images_3=None, video=None, video_frames=None, video_frames_fps=24.0, audio=None, task=J.WRITE,
                judge_frames=None, judge_prompt="", judge_samples=8,
                output_format=JP.TEXT, prompt_structure=BJ.DIRECT, clip=None,
                audit_conditioning=None, judge_passes=J.ONE_PASS, judge_with_references=False,
                video_role=LG.AUTO, trigger_line="", free_vram_first=True, window_job="") -> io.NodeOutput:
        notes: list[str] = []
        pasted = pasted_key_note(api_key_env)
        try:
            if task == C.WINDOW_TASK:
                if C.parse_job(window_job)[1] == "job":
                    said = jobs.run(window_job, _interrupt_check(), _node_id(), open_provider)
                else:                                   # seed, max_tokens, context_tokens carry a linked size here
                    said = C.receive(window_job, images, video_frames, audio, int(video_samples), seed, max_tokens,
                                     context_tokens)
                return _ui(io.NodeOutput("", "", said, "", J.NOT_RUN_SCORE, ""))
            mode_for(mode)
            if pasted:
                notes.append(pasted)
            request = service.Request(
                mode=mode, brief=brief, duration_seconds=duration_seconds, aspect_ratio=aspect_ratio, provider=provider,
                model_preset=model_preset, model_id=model_id, base_url=base_url, api_key_env=api_key_env, device=device,
                dtype=dtype, quantization=quantization, trust_remote_code=trust_remote_code,
                gguf_gpu_layers=gguf_gpu_layers, context_tokens=context_tokens, unload_after=unload_after,
                downloads=downloads, media_to_model=media_to_model, temperature=temperature, max_tokens=max_tokens,
                seed=seed, repair=repair, timeout_s=timeout_s, retries=retries,
                system_prompt_override=system_prompt_override, negative=negative, keep_plate_audio=keep_plate_audio,
                output_format=output_format, prompt_structure=prompt_structure, clip=clip,
                audit_conditioning=audit_conditioning, video_role=video_role, trigger_line=trigger_line,
                free_vram_first=bool(free_vram_first))
            hooks = service.Hooks(_interrupt_check(), _node_id(), open_provider)
            if task == J.JUDGE:
                ask = judging.JudgeRequest(request, judge_prompt, int(judge_samples), judge_passes == J.TWO_PASS)
                pictures = (images, images_2, images_3) if judge_with_references else ()
                said = judging.judge(ask, judge_frames, pictures, hooks, notes)
                return _ui(io.NodeOutput(said.prompt, said.negative, said.report, said.judge_json, said.score, ""))
            refs = media.collect_references(images, images_2, images_3, video, video_frames, video_frames_fps, audio,
                                            int(video_samples), notes)
            done = service.write(request, refs, hooks, notes)
            return _ui(io.NodeOutput(done.prompt, done.negative, done.report, "", J.NOT_RUN_SCORE, done.brief_json))
        except WriterError as e:
            raise RuntimeError("H3 Prompt Writer: " + e.message + (f" {pasted}" if pasted else "")) from None


try:
    from mmx_utils.h3_writer import routes as _routes  # noqa: E402

    _routes.register_routes()       # GET / POST /mmx/h3_writer/...; no-op without a server
except Exception as _e:  # noqa: BLE001 - a route must never cost the node
    import logging

    logging.getLogger(__name__).warning("H3 Prompt Writer: the window's routes were not registered: %s", _e)
