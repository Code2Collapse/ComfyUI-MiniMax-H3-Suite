# PORTED FROM: https://github.com/seesee75-commits/ComfyUI-MiniMaxH3-Director ng/nodes/render_node.py (GPL-3.0) commit 6664d75
"""User-facing model ports and one render connection; the native graph does the work."""
from comfy_api.latest import io
from comfy.samplers import KSampler
from comfy_extras.nodes_custom_sampler import BasicScheduler, KSamplerSelect, RandomNoise

import json
import logging

from ..adapters import lora_fit, model_files, places, resume
from ..core.turbo_profiles import part_settings
from ..adapters.render_graph import render_sequence
from .chunk_node import _decode_video
from .context_nodes import CATEGORY
from .director_node import NGChunk


def model_inputs():
    return [io.Clip.Input("clip", raw_link=True, lazy=True, tooltip="The H3 text encoder."),
            io.Vae.Input("vae", raw_link=True, lazy=True, display_name="video_vae", tooltip="The H3 video VAE (not the preview VAE)."),
            io.Vae.Input("audio_vae", raw_link=True, lazy=True, tooltip="The H3 audio VAE (not the video VAE)."),
            io.Model.Input("model_fl2va", raw_link=True, lazy=True, optional=True, tooltip="H3 FL2VA model, for text and first/last frame parts. With only one H3 model connected, that one is used for every part."),
            io.Model.Input("model_ref2va", raw_link=True, lazy=True, optional=True, tooltip="H3 Ref2VA model, for parts with references. With only one H3 model connected, that one is used for every part.")]


def sampling_inputs():
    return [io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff,
                         control_after_generate=io.ControlAfterGenerate.fixed, tooltip="Base seed. Each render part adds its own number (part 1 = seed, part 2 = seed + 1)."),
            io.Int.Input("steps", default=20, min=1, max=100, advanced=True, tooltip="Sampling steps per render part. A turbo LoRA brings its own number."),
            io.Combo.Input("sampler_name", options=KSampler.SAMPLERS, default="res_multistep", advanced=True, tooltip="Sampler for every render part. A known turbo LoRA brings its own."),
            io.Combo.Input("scheduler", options=KSampler.SCHEDULERS, default="simple", advanced=True, tooltip="How the noise levels are spread over the steps. A known turbo LoRA brings its own."),
            io.Float.Input("shift_video", default=12.0, min=0.01, max=100.0, advanced=True, tooltip="H3 sigma shift for the picture. Higher spends more of the steps on layout and motion, lower on detail. 12 is the H3 default."),
            io.Float.Input("shift_audio", default=3.0, min=0.01, max=100.0, advanced=True, tooltip="H3 sigma shift for the sound. 3 is the H3 default.")]


def render_outputs():
    return [io.Video.Output(display_name="video"), io.Image.Output(display_name="images"),
            io.Audio.Output(display_name="audio"), io.String.Output(display_name="render_warnings")]


def split_render_inputs(values):
    names = ("chunks", "clip", "vae", "audio_vae", "model_fl2va", "model_ref2va")
    inputs = {name: values[name] for name in names if name in values}
    if not any(inputs.get(name) for name in ("model_fl2va", "model_ref2va")):
        raise ValueError("Connect an H3 model to model_fl2va (text/frames) or model_ref2va (references).")
    settings = {name: values[name] for name in ("seed", "steps", "sampler_name", "scheduler", "shift_video", "shift_audio")}
    return inputs, settings


class NGRenderSequence(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="NGRenderSequence", display_name="NG Chunk Sequence", category=CATEGORY + "/Custom loop",
                         description="Connect the Director's chunks and your models. Renders and joins the entire sequence using native sampling, progress and interrupt.",
                         inputs=[NGChunk.Input("chunks", raw_link=True, tooltip="The Director's chunks output: every render part of the project."),
                                 *model_inputs(), *sampling_inputs()],
                         outputs=render_outputs(), enable_expand=True)

    @classmethod
    def execute(cls, **values):
        inputs, settings = split_render_inputs(values)
        expanded, outputs = render_sequence(inputs, settings)
        return io.NodeOutput(*outputs, expand=expanded)


def _settings(text, node):
    """The render settings the H3 Director wrote into this node; anything else is said in words."""
    try:
        values = json.loads(text)
    except (TypeError, ValueError):
        values = None
    if not isinstance(values, dict) or not values:
        raise ValueError(f"{node.define_schema().display_name}: 'settings' holds no render settings. The H3 Director makes "
                         "this node itself while it renders; use the H3 Director or NG Chunk Sequence node instead.")
    return values


class NGChunkNoise(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="NGChunkNoise", display_name="NG Chunk Noise", category=CATEGORY + "/Technical", is_dev_only=True,
                         description="Noise for one render part: the base seed plus the part's number.",
                         inputs=[NGChunk.Input("chunk", tooltip="One render part, made by the Director: the list_item of the loop."),
                                 io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, tooltip="Base seed; the part's number is added to it.")],
                         outputs=[io.Noise.Output()])

    @classmethod
    def execute(cls, chunk, seed):
        job = chunk[0] if isinstance(chunk, list) else chunk
        return RandomNoise.execute(noise_seed=(int(seed) + job.index) % (1 << 64))


class NGChunkSampling(io.ComfyNode):
    """Sampler and sigmas of one render part: a known turbo LoRA on the part's model brings its own steps, sampler and
    scheduler (core/turbo_profiles.py), so a video mixing FL2VA and Ref2VA parts samples each with the values of its LoRA."""
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="NGChunkSampling", display_name="NG Chunk Sampling", category=CATEGORY + "/Technical", is_dev_only=True,
                         description="Sampler and noise levels for one render part. A known turbo LoRA brings its own steps, sampler and scheduler.",
                         inputs=[NGChunk.Input("chunk", tooltip="One render part, made by the Director: the list_item of the loop."),
                                 io.Model.Input("model", tooltip="The H3 model of this part; the noise levels are read from it."),
                                 io.String.Input("settings", tooltip="Written by the H3 Director while it renders: the sampling settings as JSON. Do not edit by hand.")],
                         outputs=[io.Sampler.Output(), io.Sigmas.Output()])

    @classmethod
    def execute(cls, chunk, model, settings):
        job = chunk[0] if isinstance(chunk, list) else chunk
        values = part_settings(job.compiled.mode, _settings(settings, cls))
        sampler = KSamplerSelect.execute(sampler_name=values["sampler_name"]).args[0]
        sigmas = BasicScheduler.execute(model=model, scheduler=values["scheduler"], steps=values["steps"], denoise=1.0).args[0]
        return io.NodeOutput(sampler, sigmas)


class NGResumeChunk(io.ComfyNode):
    """A finished render part comes from disk when the same plan is queued again (adapters/resume.py); its sampler then
    does not run at all."""
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="NGResumeChunk", display_name="NG Resume Chunk", category=CATEGORY + "/Technical", is_dev_only=True,
                         description="Keeps each finished render part on disk, so the same plan queued again renders only the missing parts.",
                         inputs=[NGChunk.Input("chunk", tooltip="One render part, made by the Director: the list_item of the loop."),
                                 io.String.Input("settings", tooltip="Written by the H3 Director while it renders: the sampling settings as JSON. Do not edit by hand."),
                                 io.Latent.Input("sampled", lazy=True, optional=True, tooltip="The part's sampled latent. Not computed when the finished part is already on disk.")],
                         outputs=[io.Latent.Output()])

    @classmethod
    def check_lazy_status(cls, chunk, settings, sampled=None):
        job = chunk[0] if isinstance(chunk, list) else chunk
        return [] if resume.has(resume.part_key(job, part_settings(job.compiled.mode, _settings(settings, cls)))) else ["sampled"]

    @classmethod
    def execute(cls, chunk, settings, sampled=None):
        job = chunk[0] if isinstance(chunk, list) else chunk
        key = resume.part_key(job, part_settings(job.compiled.mode, _settings(settings, cls)))
        if resume.has(key):
            logging.info("[H3 Director] render part %d comes from %s (resume)", job.index + 1, resume.folder())
            return io.NodeOutput(resume.load(key))
        resume.save(key, sampled)
        return io.NodeOutput(sampled)


class NGPlaceStill(io.ComfyNode):
    """After a part is sampled: the pictures later shots take their place from ("Place like Shot 1", core/places.py)."""
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="NGPlaceStill", display_name="NG Place Still", category=CATEGORY + "/Technical", is_dev_only=True,
                         description="Saves the pictures that later shots take their place from (\"Place like Shot 1\"). The latent passes through unchanged.",
                         inputs=[NGChunk.Input("chunk", tooltip="One render part, made by the Director: the list_item of the loop."),
                                 io.Latent.Input("sampled", tooltip="The part's sampled latent. It passes through unchanged."),
                                 io.Vae.Input("vae", tooltip="The H3 video VAE (not the preview VAE)."),
                                 io.String.Input("models", default="", optional=True, tooltip="The Studio's model choices for place pictures, as JSON. Empty = the official file names.")],
                         outputs=[io.Latent.Output()])

    @classmethod
    def execute(cls, chunk, sampled, vae, models=""):
        job = chunk[0] if isinstance(chunk, list) else chunk
        for path, how in places.write(job, sampled, lambda video: _decode_video(vae, video), model_files.chosen(models)):
            logging.info("[H3 Director] render part %d: place picture %s (%s)", job.index + 1, path, how)
        return io.NodeOutput(sampled)


class NGTurboLora(io.ComfyNode):
    """The Director's turbo LoRA, without the pieces that do not fit the model (see adapters/lora_fit.py)."""
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="NGTurboLora", display_name="NG Turbo LoRA", category=CATEGORY + "/Technical", is_dev_only=True,
                         description="Applies the turbo LoRA and leaves out pieces that do not fit the model; the log names them.",
                         inputs=[io.Model.Input("model", tooltip="The H3 model that gets the turbo LoRA."),
                                 io.String.Input("lora_name", tooltip="File name inside ComfyUI's loras folder. A missing file stops the render with a message."),
                                 io.Float.Input("strength", default=1.0, min=-10.0, max=10.0, tooltip="LoRA strength. 1 = as trained.")],
                         outputs=[io.Model.Output()])

    @classmethod
    def execute(cls, model, lora_name, strength):
        import comfy.utils
        import folder_paths
        path = folder_paths.get_full_path("loras", lora_name)
        if path is None:
            raise FileNotFoundError("Turbo LoRA not installed: %s. Download it (Director → Settings → Models) or choose another one "
                                    "in Settings → Turbo." % lora_name)
        lora = comfy.utils.load_torch_file(path, safe_load=True)
        patched, left_out = lora_fit.apply(model, lora, strength)
        if left_out:
            logging.warning("[H3 Director] turbo LoRA '%s': %d piece(s) do not fit this model and were left out (%s, ...). "
                            "A pruned H3 model takes the LoRA made for it (name with 'pruned').", lora_name, len(left_out), left_out[0])
        return io.NodeOutput(patched)


NODES = [NGRenderSequence, NGChunkNoise, NGChunkSampling, NGResumeChunk, NGPlaceStill, NGTurboLora]
