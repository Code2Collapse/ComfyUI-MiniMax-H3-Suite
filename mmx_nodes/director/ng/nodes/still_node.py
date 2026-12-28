# PORTED FROM: https://github.com/seesee75-commits/ComfyUI-MiniMaxH3-Director ng/nodes/still_node.py (GPL-3.0) commit 6664d75
"""The nodes of the Director's Pictures output (core/stills.py, adapters/stills.py): one latent frame per shot inside the
render loop, and the pictures after it."""
import logging

import torch
from comfy_api.latest import io

from ..adapters import stills
from ..adapters.media import MediaError
from .context_nodes import CATEGORY
from .director_node import NGChunk


_c2c_mm = None  # L9.525: comfy.model_management after the first check; False = no ComfyUI (import tried only once)


def _c2c_interrupt_check():
    """L9.525: raise ComfyUI's InterruptProcessingException when Stop was pressed; no-op outside ComfyUI."""
    global _c2c_mm
    if _c2c_mm is None:
        try:
            import comfy.model_management as _m
        except Exception:  # noqa: BLE001 - stand-alone / tests without ComfyUI
            _m = False
        _c2c_mm = _m
    if _c2c_mm is not False:
        _c2c_mm.throw_exception_if_processing_interrupted()



def _job(chunk):
    return chunk[0] if isinstance(chunk, list) else chunk


def _still(job):
    return job.project.stills[job.index]


class NGStillLatent(io.ComfyNode):
    """Inside the loop, after NG Chunk Conditioning: the part's clip latent replaced by one frame (with the source and its
    edit mask, when the shot changes a picture)."""
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="NGStillLatent", display_name="NG Still Latent", category=CATEGORY + "/Technical", is_dev_only=True,
                         description="Pictures output: swaps the part's clip latent for one frame, with the source picture and edit mask when a shot changes a picture.",
                         inputs=[NGChunk.Input("chunk", tooltip="One render part, made by the Director: the list_item of the loop."),
                                 io.Latent.Input("latent", tooltip="The part's clip latent; it is replaced by a single picture frame."),
                                 io.Vae.Input("vae", tooltip="The H3 video VAE (not the preview VAE). Encodes the source picture when a shot edits one.")],
                         outputs=[io.Latent.Output()])

    @classmethod
    def execute(cls, chunk, latent, vae):
        job = _job(chunk)
        still, context = _still(job), job.project.context
        try:
            source = stills.load_source(still) if still.source and still.mask else None
            mask = stills.load_mask(still.mask, context.width, context.height) if source is not None else None
        except MediaError as error:
            raise ValueError("picture %d: %s" % (job.index + 1, error)) from error
        return io.NodeOutput(stills.still_latent(context.width, context.height, vae, source, mask))


class NGStillCollect(io.ComfyNode):
    """After the loop: every picture decoded, the source kept outside an edit mask, and saved to input/h3-director-stills,
    where every Image card can choose it."""
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="NGStillCollect", display_name="NG Still Collect", category=CATEGORY + "/Technical", is_dev_only=True,
                         is_input_list=True,
                         description="Pictures output: decodes every picture, keeps the source outside the edit mask and saves to input/h3-director-stills.",
                         inputs=[io.Latent.Input("latents", tooltip="One sampled latent per picture, from the end of the loop."),
                                 NGChunk.Input("chunks", tooltip="The Director's render parts, in the same order as the latents."),
                                 io.Vae.Input("vae", tooltip="The H3 video VAE (not the preview VAE).")],
                         outputs=[io.Image.Output(display_name="images"), io.Audio.Output(display_name="audio"),
                                  io.String.Output(display_name="warnings")])

    @classmethod
    def execute(cls, latents, chunks, vae):
        vae = vae[0]
        pictures, saved = [], []
        for latent, job in zip(latents, chunks):
            _c2c_interrupt_check()  # L9.525 Stop button
            still, context = _still(job), job.project.context
            image = stills.decode(vae, latent)
            if still.source and still.mask:
                image = stills.paste_back(image, stills.load_source(still),
                                          stills.load_mask(still.mask, image.shape[2], image.shape[1]))
            name = stills.save(image, "shot%02d" % (job.index + 1))
            saved.append(name)
            logging.info("[H3 Director] picture %d saved as input/%s", job.index + 1, name)
            pictures.append(image)
        silent = {"waveform": torch.zeros(1, 2, 32000 * max(1, len(pictures))), "sample_rate": 32000}
        note = "Saved for the Image cards: " + ", ".join(saved)
        return io.NodeOutput(torch.cat(pictures), silent, note)


NODES = [NGStillLatent, NGStillCollect]
