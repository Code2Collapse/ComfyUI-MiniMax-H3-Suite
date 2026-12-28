# PORTED FROM: https://github.com/seesee75-commits/ComfyUI-MiniMaxH3-Director ng/nodes/ai_nodes.py (GPL-3.0) commit 6664d75
"""Explicit AI output jobs, separate from the rendering graph."""
from comfy_api.latest import io

from ..adapters.ai_media import read_media
from ..adapters.native_ai import CONDITIONING_ONLY, conditioning_only, native_request, parse_result
from ..adapters.probe import file_stamp
from .provider_node import NGAI
from .context_nodes import CATEGORY


class NGAIRequest(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="NGAIRequest", display_name="H3 AI Request", category=CATEGORY + "/Technical", is_dev_only=True,
                         is_output_node=True, enable_expand=True,
                         description="Runs one AI request of the Studio (describe, direct, write, build, storyboard). The Studio makes this node itself.",
                         inputs=[NGAI.Input("ai_provider", tooltip="The H3 AI Loader that answers."),
                                 io.Combo.Input("action", options=["analyze", "direct", "write", "build", "storyboard"], tooltip="What the Studio asks for: analyze a file, direct, write or build the prompt, or make a storyboard."),
                                 io.String.Input("request_json", default="{}", tooltip="The request the Studio wrote, as JSON. Do not edit by hand.")], outputs=[io.String.Output()])

    @classmethod
    def fingerprint_inputs(cls, ai_provider, action, request_json):
        return float("nan")  # every click is a new request; see NGAIResult

    @classmethod
    def execute(cls, ai_provider, action, request_json):
        expanded, result = native_request(ai_provider, action, request_json)
        return io.NodeOutput(result, expand=expanded)


class NGAICheckEncoder(io.ComfyNode):
    """Stops an AI job at once when the connected CLIP cannot generate text."""
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="NGAICheckEncoder", display_name="H3 AI Encoder Check", category=CATEGORY + "/Technical", is_dev_only=True,
                         description="Stops an AI job at once when the connected text encoder cannot generate text.",
                         inputs=[io.Clip.Input("clip", tooltip="The text encoder to check. One that cannot generate text stops the AI job with a clear message.")], outputs=[io.Clip.Output()])

    @classmethod
    def execute(cls, clip):
        if conditioning_only(clip):
            raise ValueError(CONDITIONING_ONLY)
        return io.NodeOutput(clip)


class NGAIReadMedia(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="NGAIReadMedia", display_name="H3 AI Media", category=CATEGORY + "/Technical", is_dev_only=True,
                         description="Loads the picture, video frames or sound that an AI request talks about.",
                         inputs=[io.Combo.Input("media", options=["image", "video", "audio"], tooltip="What kind of file source is."),
                                 io.String.Input("source", tooltip="The file to read. A picture is made at most 1024 px; a video gives a few sample frames.")],
                         outputs=[io.Image.Output(), io.Audio.Output()])

    @classmethod
    def fingerprint_inputs(cls, media, source):
        return file_stamp(source)

    @classmethod
    def execute(cls, media, source):
        return io.NodeOutput(*read_media(media, source))


class NGAIResult(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="NGAIResult", display_name="H3 AI Suggestion", category=CATEGORY + "/Technical", is_dev_only=True,
                         is_output_node=True,
                         description="Reads the AI answer and sends it back to the Studio as a suggestion.",
                         inputs=[io.String.Input("text", force_input=True, tooltip="The answer of the text model."),
                                 io.String.Input("action", tooltip="The request this text answers (same names as H3 AI Request)."),
                                 io.String.Input("request_json", tooltip="The request it answers, used to read the reply. Do not edit by hand.")],
                         outputs=[io.String.Output()])

    @classmethod
    def fingerprint_inputs(cls, text, action, request_json):
        # Asking again with the same card or prompt is a new request: from ComfyUI's cache this node would not run,
        # send no suggestion, and the Studio reported "finished without a suggestion". Generate Text may stay cached.
        return float("nan")

    @classmethod
    def execute(cls, text, action, request_json):
        return io.NodeOutput(text, ui={"ng_suggestion": [parse_result(text, action, request_json)]})


NODES = [NGAIRequest, NGAICheckEncoder, NGAIReadMedia, NGAIResult]
