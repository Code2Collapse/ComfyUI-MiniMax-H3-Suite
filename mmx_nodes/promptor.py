# PORTED FROM: 1038lab/ComfyUI-Minimax-H3-Promptor
# Comfyui-Minimax-H3-Promptor — author 1038lab, GPL-3.0
# V3 node wrappers: MiniMaxH3_Promptor, MiniMaxH3_Vision, MiniMaxH3_PromptEditor, MiniMaxH3_PromptComposer

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import torch

from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.promptor import PROMPTOR_ROOT
from mmx_utils.promptor.config_manager import get_config_manager
from mmx_utils.promptor.pipeline_engine import execute_director_pipeline, execute_vision_pipeline
from mmx_utils.promptor.task_detector import TASK_TYPE_OPTIONS
from mmx_utils.promptor.utils import log_error

try:
    import comfy.model_management as model_management
except Exception:  # noqa: BLE001
    model_management = None

_PROMPT_CATEGORY = "MiniMax H3/Prompt"

with open(PROMPTOR_ROOT / "vision_prompts.json", "r", encoding="utf-8") as _f:
    _PRESETS = json.load(_f)

IMAGE_MODES = list(_PRESETS.get("image_prompts", {}).keys())
VIDEO_MODES = list(_PRESETS.get("video_prompts", {}).keys())

COMPOSER_MODES = [
    "T2VA (Text to Video & Audio)",
    "I2VA (Image to Video & Audio)",
    "FL2VA (First & Last Frame)",
    "Ref2VA (Omni / Reference)",
    "V2VA (Video to Video)",
    "L2VA (Live Action / Extended)",
    "A2V (Audio to Video)",
    "Custom / Blank",
]

# Mode scaffolds PORTED FROM: 1038lab/Comfyui-Minimax-H3-Promptor web/js/prompt_composer.js TEMPLATES
# (GPL-3.0, rev bdbde80). Upstream inserts them from its JS editor; this port has no composer JS, so the
# node itself returns the selected mode's scaffold when the text is empty (A15: no control without effect).
COMPOSER_TEMPLATES = {
    'T2VA (Text to Video & Audio)': (
        'integrated_multimodal_description:\n'
        '[Shot 1] Cinematic, live-action medium shot. A gentle morning breeze moves across the scene with soft, natural lighting.\n'
        '\n'
        '[Shot 2] Slow tracking movement reveals detailed subject interactions with the surrounding environment.\n'
        '\n'
        'overall_soundscape:\n'
        'The ambient sounds of tranquil nature and quiet introspection, with subtle environmental rustles.\n'
        '\n'
        'non_diegetic_music:\n'
        'A gentle, cinematic acoustic score that complements the peaceful theme.'
    ),
    'I2VA (Image to Video & Audio)': (
        'For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n'
        '\n'
        'integrated_multimodal_description:\n'
        '[Shot 1] The scene begins exactly matching the composition, lighting, and subject of <Picture 1>. Subtle character movement begins with natural breathing and gentle eye motion.\n'
        '\n'
        '[Shot 2] The camera slowly pulls back, revealing broader environmental context while maintaining character continuity.\n'
        '\n'
        'overall_soundscape:\n'
        'Ambient environmental audio matching the scene setting with soft diegetic action details.\n'
        '\n'
        'non_diegetic_music:\n'
        'Subtle, atmospheric cinematic underscore.'
    ),
    'FL2VA (First & Last Frame)': (
        'How the reference pictures align with the target video — <Picture 1> (from [Shot 1]) aligns with the 0.00-second mark of the target video; <Picture 2> (from [Shot 2]) aligns with the 5.00-second mark of the target video.\n'
        '\n'
        'integrated_multimodal_description:\n'
        '[Shot 1] Begins from the exact composition of <Picture 1>, transitioning smoothly through continuous organic motion.\n'
        '\n'
        '[Shot 2] Concludes by settling seamlessly into the precise framing and lighting of <Picture 2>.\n'
        '\n'
        'overall_soundscape:\n'
        'Continuous ambient sound design that bridges the motion progression smoothly.\n'
        '\n'
        'non_diegetic_music:\n'
        'Elevating cinematic background score.'
    ),
    'Ref2VA (Omni / Reference)': (
        'How the reference pictures align with the target video — <Picture 1> (from [Shot 1]) aligns with the 0.00-second mark of the target video.\n'
        '\n'
        'integrated_multimodal_description:\n'
        '[Shot 1] The character featuring the identity and clothing of <Picture 1> engages naturally with the environment under cinematic lighting.\n'
        '\n'
        '[Shot 2] Dynamic camera motion frames the action, emphasizing emotional resonance.\n'
        '\n'
        'overall_soundscape:\n'
        'Rich environmental acoustics with realistic foley footsteps and wind.\n'
        '\n'
        'non_diegetic_music:\n'
        'Emotional, narrative-driven instrumental music.'
    ),
    'V2VA (Video to Video)': (
        'integrated_multimodal_description:\n'
        '[Shot 1] Following the reference video timing, cinematic live-action motion is maintained with refined visual fidelity and expressive details.\n'
        '\n'
        'overall_soundscape:\n'
        'Synchronized diegetic sound effects matching the on-screen physical motions.\n'
        '\n'
        'non_diegetic_music:\n'
        'Rhythmic background score.'
    ),
    'L2VA (Live Action / Extended)': (
        'integrated_multimodal_description:\n'
        '[Shot 1] Extended continuous long take establishing deep spatial atmosphere and slow, purposeful character interaction.\n'
        '\n'
        'overall_soundscape:\n'
        'Deep, immersive ambient nature soundscape.\n'
        '\n'
        'non_diegetic_music:\n'
        'Minimalist ambient soundtrack.'
    ),
    'A2V (Audio to Video)': (
        'integrated_multimodal_description:\n'
        '[Shot 1] Visual choreography precisely synchronized to the rhythmic beats and vocal delivery of <Audio 1>.\n'
        '\n'
        'overall_soundscape:\n'
        'Preserves the master timing and vocal track of <Audio 1> with complementary environmental sound design.\n'
        '\n'
        'non_diegetic_music:\n'
        'Driven by <Audio 1>.'
    ),
    'Custom / Blank': (
        'integrated_multimodal_description:\n'
        '[Shot 1] Write shot description here...\n'
        '\n'
        'overall_soundscape:\n'
        '[Ambience and sound effects]\n'
        '\n'
        'non_diegetic_music:\n'
        '[Background music description]'
    ),
}


def _provider_choices(default_key: str) -> tuple[list[str], str]:
    try:
        config = get_config_manager().load()
        active_providers: list[str] = []
        default_uuid = config.get("defaults", {}).get(default_key, "")
        default_choice = ""
        for k, v in config.get("providers", {}).items():
            if v.get("enabled", True) is not False:
                model_name = v.get("model", "").strip()
                raw_name = v.get("name", k)
                clean_raw = re.sub(r"\s*\([^)]*\)\s*$", "", raw_name).strip()
                name = f"{clean_raw} ({model_name})" if model_name else clean_raw
                active_providers.append(name)
                if k == default_uuid:
                    default_choice = name
        active_providers.sort()
        if not default_choice and active_providers:
            default_choice = active_providers[0]
        if not active_providers:
            active_providers = ["No Provider Configured"]
            default_choice = active_providers[0]
        return active_providers, default_choice
    except Exception:
        return ["Error Loading Providers"], "Error Loading Providers"


class MiniMaxH3_Promptor(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        active_providers, default_choice = _provider_choices("promptor_provider")
        return io.Schema(
            node_id="MiniMaxH3_Promptor",
            display_name="MiniMax H3 Promptor",
            category=_PROMPT_CATEGORY,
            description=(
                "Two-stage director pipeline for MiniMax H3 structured prompts. "
                "Ported from Comfyui-Minimax-H3-Promptor (1038lab, GPL-3.0)."
            ),
            inputs=[
                io.Combo.Input(
                    "task_type",
                    options=TASK_TYPE_OPTIONS,
                    default=TASK_TYPE_OPTIONS[0],
                    tooltip="Task format for MiniMax H3 or Auto detection from vision context.",
                ),
                io.String.Input(
                    "scene_direction",
                    multiline=True,
                    default="",
                    tooltip="Director instructions and scene plot.",
                ),
                io.Float.Input("duration", default=5.0, min=4.0, max=15.0, step=0.5,
                               tooltip="Target clip length in seconds. Given to the LLM for shot timing; LENGTH is "
                                       "this at 24 fps snapped up to H3's 17n+5 frame grid."),
                io.String.Input(
                    "vision_context",
                    multiline=True,
                    force_input=True,
                    default="",
                    optional=True,
                    tooltip="Connect VISION_CONTEXT from MiniMax H3 Vision.",
                ),
                io.Combo.Input(
                    "reference_images",
                    options=["Auto", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
                    default="Auto",
                    optional=True,
                    tooltip="How many reference pictures (<Picture N> tags) the prompt uses. Auto = 0, so "
                            "vision_context decides; a number is a minimum (the larger of it and vision_context's "
                            "count). Also feeds task detection when task_type = Auto.",
                    extra_dict={'c2c_section': 'References'},
                ),
                io.Combo.Input(
                    "reference_videos",
                    options=["Auto", "1", "2", "3"],
                    default="Auto",
                    optional=True,
                    tooltip="Any number marks a reference video as present (<Video 1> tag, task detection); the "
                            "count itself is not used further. Auto: only vision_context decides.",
                    extra_dict={'c2c_section': 'References'},
                ),
                io.Combo.Input(
                    "reference_audios",
                    options=["Auto", "1", "2", "3"],
                    default="Auto",
                    optional=True,
                    tooltip="Any number marks a reference audio as present (<Audio 1> tag, task detection); the "
                            "count itself is not used further. Auto: only vision_context decides.",
                    extra_dict={'c2c_section': 'References'},
                ),
                io.Combo.Input("output_language", options=["English", "Chinese"], default="English", optional=True,
                               tooltip="Language the LLM writes the prompt in."),
                io.Combo.Input("provider", options=active_providers, default=default_choice, optional=True,
                               tooltip="LLM provider from the Promptor config.json (enabled entries, 'name (model)'). "
                                       "Called twice per run (blueprint, then storyboard): a cloud API provider sends "
                                       "the text over the network; ollama / local run on this machine."),
                io.Float.Input("temperature", default=0.7, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="Sampling temperature of both LLM calls (0 = most repeatable).", extra_dict={'c2c_section': 'LLM'}),
                io.Int.Input("max_tokens", default=4096, min=256, max=8192, step=256, optional=True,
                             tooltip="Upper limit on the tokens each of the two LLM calls may return.", extra_dict={'c2c_section': 'LLM'}),
            ],
            outputs=[
                io.String.Output("prompt", display_name="PROMPT",
                                 tooltip="The H3 structured prompt after both LLM stages and clean-up (subject "
                                         "definitions, alignment line). On an LLM failure: the error text."),
                io.Float.Output("duration", display_name="DURATION",
                                tooltip="The duration input in seconds, unchanged."),
                io.Int.Output("length", display_name="LENGTH",
                              tooltip="Frame count: duration x 24 fps snapped up to H3's 17n+5 grid (5 s -> 124 "
                                      "frames). Wire to the video length."),
            ],
        )

    @classmethod
    def execute(
        cls,
        task_type: str,
        duration: float,
        scene_direction: str = "",
        vision_context: str = "",
        reference_images: str = "Auto",
        reference_videos: str = "Auto",
        reference_audios: str = "Auto",
        output_language: str = "English",
        provider: str = "",
        temperature: float = 0.7,
        max_tokens: int = 4096,
        **kwargs,
    ) -> io.NodeOutput:
        user_prompt = scene_direction or kwargs.get("scene_direction", "") or kwargs.get("description", "")
        result = execute_director_pipeline(
            task_type=task_type,
            description=user_prompt,
            duration=duration,
            vision_context=vision_context,
            reference_images=reference_images,
            reference_videos=reference_videos,
            reference_audios=reference_audios,
            output_language=output_language,
            provider=provider,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return io.NodeOutput(result["final_prompt"], float(result["duration"]), int(result["length"]))


class MiniMaxH3_Vision(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        active_providers, default_choice = _provider_choices("vision_provider")
        return io.Schema(
            node_id="MiniMaxH3_Vision",
            display_name="MiniMax H3 Vision",
            category=_PROMPT_CATEGORY,
            description=(
                "Multimodal vision analysis for H3 prompt pipelines. "
                "Ported from Comfyui-Minimax-H3-Promptor (1038lab, GPL-3.0). No custom JS."
            ),
            is_output_node=True,
            inputs=[
                io.Combo.Input("global_image_mode", options=IMAGE_MODES, default="Subject / Identity",
                               tooltip="Analysis preset (vision_prompts.json) the LLM gets for every reference image, "
                                       "e.g. Subject / Identity, Lighting & Camera. custom_prompt_override can "
                                       "replace it per image."),
                io.Combo.Input("global_video_mode", options=VIDEO_MODES, default="Comprehensive",
                               tooltip="Analysis preset for every reference video (up to 4 frames of each are sent), "
                                       "e.g. Motion Focus, Camera Tracking."),
                io.Combo.Input("output_language", options=["English", "Chinese"], default="English", optional=True,
                               tooltip="Language of the analysis text."),
                io.Combo.Input("provider", options=active_providers, default=default_choice, optional=True,
                               tooltip="LLM provider from the Promptor config.json. The images / video frames are "
                                       "sent to it (a cloud provider = network upload). With ollama, ComfyUI first "
                                       "unloads all its models and frees VRAM."),
                io.Float.Input("temperature", default=0.2, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="Sampling temperature of the vision LLM calls (0 = most repeatable).", extra_dict={'c2c_section': 'LLM'}),
                io.Int.Input("max_tokens", default=2048, min=256, max=8192, step=256, optional=True,
                             tooltip="Upper limit on the tokens each vision LLM call may return.", extra_dict={'c2c_section': 'LLM'}),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, optional=True,
                             control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="Not used by the analysis (discarded in execute); changing it only makes "
                                     "ComfyUI run the node again.", extra_dict={'c2c_hidden': True}),
                io.Autogrow.Input(
                    "ref_images",
                    optional=True,
                    tooltip="Up to 9 reference images, analysed in order as <Picture 1>, <Picture 2>... (sent to "
                            "the LLM in batches of the provider's batch_size, default 4).",
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Image.Input("image"),
                        prefix="image_",
                        min=0,
                        max=9,
                    ),
                ),
                io.Autogrow.Input(
                    "ref_videos",
                    optional=True,
                    tooltip="Up to 3 reference videos, each analysed as <Video N> from up to 4 of its frames.",
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Video.Input("video"),
                        prefix="video_",
                        min=0,
                        max=3,
                    ),
                ),
                io.Autogrow.Input(
                    "ref_audios",
                    optional=True,
                    tooltip="Up to 3 reference audios. Not analysed (no audio LLM path): each only adds an "
                            "<Audio N> entry so the Promptor knows audio is present.",
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Audio.Input("audio"),
                        prefix="audio_",
                        min=0,
                        max=3,
                    ),
                ),
                io.String.Input("custom_prompt_override", multiline=True, default="", optional=True,
                                tooltip="Per-item instructions replacing the preset, one 'key: text' per line, e.g. "
                                        "'<Picture 2>: describe the jacket' or 'video 0: ...' (image/video N without "
                                        "'<' counts from 0). Lines without a number are ignored.", extra_dict={'c2c_section': 'Prompt'}),
            ],
            outputs=[
                io.String.Output("vision_context", display_name="VISION_CONTEXT",
                                 tooltip="JSON: the analysis per tag (<Picture N>, <Video N>, <Audio N>) plus "
                                         "_media_keys; wire to MiniMax H3 Promptor's vision_context. '{}' when nothing "
                                         "was analysed; '[Analyzer Exception]: ...' on an error."),
                # is_output_list: the upstream node set OUTPUT_IS_LIST = (False, True); the port dropped it, so the
                # Python list reached the next node as ONE image (L9.312).
                io.Image.Output("ref_images_out", display_name="REF_IMAGES", is_output_list=True,
                                tooltip="The connected reference images passed through in input order, as a list "
                                        "(one IMAGE per reference, sizes may differ; a node downstream runs once "
                                        "per image unless it takes lists). A 64x64 black image after an error."),
            ],
        )

    @classmethod
    def execute(
        cls,
        global_image_mode: str,
        global_video_mode: str,
        output_language: str = "English",
        provider: str = "",
        custom_prompt_override: str = "",
        temperature: float = 0.2,
        max_tokens: int = 2048,
        seed: int = 0,
        ref_images: io.Autogrow.Type = None,
        ref_videos: io.Autogrow.Type = None,
        ref_audios: io.Autogrow.Type = None,
        **kwargs,
    ) -> io.NodeOutput:
        del seed
        try:
            ref_images_dict: dict[str, Any] = {}
            ref_videos_dict: dict[str, Any] = {}
            ref_audios_dict: dict[str, Any] = {}

            if ref_images is not None:
                if isinstance(ref_images, dict):
                    for key in sorted(ref_images.keys()):
                        if ref_images[key] is not None:
                            k_name = key if key.startswith("image_") else f"image_{key}"
                            ref_images_dict[k_name if k_name.startswith("image_") else f"image_{k_name}"] = ref_images[key]
                elif isinstance(ref_images, (list, tuple)):
                    for idx, img in enumerate(ref_images):
                        if img is not None:
                            ref_images_dict[f"image_{idx}"] = img
                else:
                    ref_images_dict["image_0"] = ref_images

            if ref_videos is not None:
                if isinstance(ref_videos, dict):
                    for key in sorted(ref_videos.keys()):
                        if ref_videos[key] is not None:
                            k_name = key if key.startswith("video_") else f"video_{key}"
                            ref_videos_dict[k_name] = ref_videos[key]
                elif isinstance(ref_videos, (list, tuple)):
                    for idx, vid in enumerate(ref_videos):
                        if vid is not None:
                            ref_videos_dict[f"video_{idx}"] = vid
                else:
                    ref_videos_dict["video_0"] = ref_videos

            if ref_audios is not None:
                if isinstance(ref_audios, dict):
                    for key in sorted(ref_audios.keys()):
                        if ref_audios[key] is not None:
                            k_name = key if key.startswith("audio_") else f"audio_{key}"
                            ref_audios_dict[k_name] = ref_audios[key]
                elif isinstance(ref_audios, (list, tuple)):
                    for idx, aud in enumerate(ref_audios):
                        if aud is not None:
                            ref_audios_dict[f"audio_{idx}"] = aud
                else:
                    ref_audios_dict["audio_0"] = ref_audios

            for k, v in kwargs.items():
                if v is None:
                    continue
                if k.startswith("image_"):
                    ref_images_dict[k] = v
                elif k.startswith("video_"):
                    ref_videos_dict[k] = v
                elif k.startswith("audio_"):
                    ref_audios_dict[k] = v

            config_manager = get_config_manager()
            provider_key = config_manager.find_provider_by_display_name(provider)
            provider_config = config_manager.get_provider_config(provider_key)
            batch_size = provider_config.get("batch_size")
            if batch_size is None:
                batch_size = 1 if provider_config.get("batch_vision") is False else 4

            if provider_key == "ollama" and model_management:
                model_management.unload_all_models()
                model_management.soft_empty_cache()

            final_dict, _media_keys = execute_vision_pipeline(
                provider_name_or_key=provider_key,
                ref_images=ref_images_dict or None,
                ref_videos=ref_videos_dict or None,
                ref_audios=ref_audios_dict or None,
                global_image_mode=global_image_mode,
                global_video_mode=global_video_mode,
                output_language=output_language,
                temperature=temperature,
                max_tokens=max_tokens,
                custom_prompt_override=custom_prompt_override,
                batch_size=batch_size,
            )

            out_images = list(ref_images_dict.values()) if ref_images_dict else []
            if not final_dict:
                return io.NodeOutput("{}", out_images)

            final_output = json.dumps(final_dict, indent=4, ensure_ascii=False)
            if provider_key == "ollama" and model_management:
                model_management.soft_empty_cache()
            return io.NodeOutput(final_output, out_images)
        except Exception as e:
            log_error(str(e))
            fallback = [torch.zeros((1, 64, 64, 3), dtype=torch.float32)]
            return io.NodeOutput(f"[Analyzer Exception]: {e}", fallback)


class MiniMaxH3_PromptEditor(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_PromptEditor",
            display_name="MiniMax H3 Prompt Preview & Edit",
            category=_PROMPT_CATEGORY,
            description="Shows the prompt that reaches H3 and lets you edit it: a wired PROMPT wins until you edit the text (use_edited_text).",
            is_output_node=True,
            inputs=[
                io.String.Input("prompt", multiline=True, force_input=True, default="", optional=True,
                                tooltip="A wired prompt (e.g. the Promptor's PROMPT). It is the output unless "
                                        "use_edited_text is on and the box has text; when it is empty the box "
                                        "text is used."),
                io.String.Input("_stored_prompt", multiline=True, default="", tooltip="Edited prompt storage."),
                # C2C L8.21 (owner 2026-10-13: the generated prompt stays editable). Appended, default off: saved
                # workflows behave exactly as before.
                io.Boolean.Input("use_edited_text", default=False, optional=True,
                                 tooltip="Off: a wired prompt wins, and after each run the box shows the prompt that "
                                         "was used. On: the text in the box wins - typing in the box turns this on. "
                                         "Turn it off to take a regenerated prompt again."),
            ],
            outputs=[io.String.Output("prompt", display_name="PROMPT",
                                      tooltip="The chosen prompt (wired or edited, see use_edited_text), trimmed of "
                                              "outer spaces; also shown on the node.")],
        )

    @staticmethod
    def _pick(prompt, _stored_prompt, use_edited_text) -> str:
        incoming = str(prompt).strip() if prompt else ""
        stored = str(_stored_prompt).strip() if _stored_prompt else ""
        if use_edited_text and stored:
            return stored
        return incoming if incoming else stored

    @classmethod
    def fingerprint_inputs(cls, prompt: str = "", _stored_prompt: str = "", use_edited_text: bool = False, **kwargs):
        return hashlib.md5(cls._pick(prompt, _stored_prompt, use_edited_text).encode("utf-8")).hexdigest()

    @classmethod
    def execute(cls, prompt: str = "", _stored_prompt: str = "", use_edited_text: bool = False,
                **kwargs) -> io.NodeOutput:
        value = cls._pick(prompt, _stored_prompt, use_edited_text)
        return io.NodeOutput(value, ui={"text": [value], "prompt": [value]})


class MiniMaxH3_PromptComposer(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_PromptComposer",
            display_name="MiniMax H3 Prompt Composer",
            category=_PROMPT_CATEGORY,
            description=("Write an H3 prompt by hand. Leave the text empty and the node returns the scaffold for "
                         "the selected mode (shot list, soundscape, music sections, the reference tags that mode "
                         "needs) - fill it in and run again."),
            is_output_node=True,
            inputs=[
                io.Combo.Input("mode", options=COMPOSER_MODES, default=COMPOSER_MODES[0],
                               tooltip="H3 task. With the text empty, the output is this mode's scaffold."),
                io.String.Input("_composer_prompt", multiline=True, default="",
                                tooltip="Your prompt. Empty = the selected mode's scaffold is output."),
            ],
            outputs=[io.String.Output("prompt", display_name="PROMPT",
                                      tooltip="Your text trimmed of outer spaces, or the selected mode's scaffold "
                                              "when the text is empty; also shown on the node.")],
        )

    @classmethod
    def fingerprint_inputs(cls, mode: str = COMPOSER_MODES[0], _composer_prompt: str = "", **kwargs):
        return hashlib.md5(f"{mode}|{_composer_prompt}".encode("utf-8")).hexdigest()

    @classmethod
    def execute(cls, mode: str = COMPOSER_MODES[0], _composer_prompt: str = "", **kwargs) -> io.NodeOutput:
        val = str(_composer_prompt).strip() if _composer_prompt else ""
        if not val:
            val = COMPOSER_TEMPLATES.get(mode) or COMPOSER_TEMPLATES["Custom / Blank"]
        return io.NodeOutput(val, ui={"text": [val], "prompt": [val]})
