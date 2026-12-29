# Code2Collapse, 2026-12-24. GPL-3.0 as part of ComfyUI-MiniMaxSuite.
"""MiniMax-H3 CrispVAE native loader (Sol-H3-VAE + Clip ContentAnchor2D + Causal DetailHead, 43.4 dB PSNR)."""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

import torch
from comfy_api.latest import io

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from mmx_utils.crisp_vae.crispvae import ENCODER_PREFIXES, decode_latent, load_crispvae

try:
    import folder_paths
except Exception:  # noqa: BLE001
    folder_paths = None
try:
    import comfy.model_management as _mm
except Exception:  # noqa: BLE001
    _mm = None
try:
    from mmx_utils.crisp_vae.comfy_fast import load_comfy_crispvae
except Exception:  # noqa: BLE001
    load_comfy_crispvae = None

_DECODE_VRAM_BYTES = 8 * 1024 ** 3


def _default_device() -> torch.device:
    if _mm is not None:
        return _mm.get_torch_device()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_encoder_vae(path: str):
    if _mm is None:
        return None
    import comfy.sd
    import comfy.utils
    sd = comfy.utils.load_torch_file(path)
    if "encoder.conv_in.weight" not in sd:
        return None
    vae = comfy.sd.VAE(sd={k: v for k, v in sd.items() if k.split(".")[0] in ENCODER_PREFIXES})
    vae.throw_exception_if_invalid()
    return vae


class H3CrispVAEWrapper:
    """Drop-in ComfyUI VAE wrapper: CrispVAE (ContentAnchor2D + DetailHead) for decode, stock H3 VAE for encode."""

    def __init__(self, model=None, device=None, encoder_vae=None, decoder_vae=None):
        if model is None and decoder_vae is None:
            raise ValueError("H3CrispVAEWrapper needs a model or a decoder_vae")
        self.model = model
        self.device = torch.device(device) if device is not None else _default_device()
        self._enc_vae = encoder_vae
        self._dec_vae = decoder_vae

    def __getattr__(self, name):
        if not name.startswith("__"):
            for vae in (self.__dict__.get("_dec_vae"), self.__dict__.get("_enc_vae")):
                if vae is not None and hasattr(vae, name):
                    return getattr(vae, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    @property
    def vae_dtype(self):
        target = self._dec_vae if self._dec_vae is not None else self._enc_vae
        return getattr(target, "vae_dtype", None)

    @vae_dtype.setter
    def vae_dtype(self, value):
        target = self._dec_vae if self._dec_vae is not None else self._enc_vae
        if target is not None:
            target.vae_dtype = value

    @property
    def first_stage_model(self):
        target = self._dec_vae if self._dec_vae is not None else self._enc_vae
        return getattr(target, "first_stage_model", None)

    @first_stage_model.setter
    def first_stage_model(self, value):
        target = self._dec_vae if self._dec_vae is not None else self._enc_vae
        if target is not None:
            target.first_stage_model = value

    def __copy__(self):
        cls = self.__class__
        dup = cls.__new__(cls)
        dup.__dict__.update(self.__dict__)
        if dup._dec_vae is not None:
            dup._dec_vae = copy.copy(dup._dec_vae)
        if dup._enc_vae is not None:
            dup._enc_vae = dup._dec_vae if dup._enc_vae is self._dec_vae else copy.copy(dup._enc_vae)
        return dup

    @property
    def patcher(self):
        target = self._dec_vae if self._dec_vae is not None else self._enc_vae
        return getattr(target, "patcher", None)

    def _encoder(self):
        if self._enc_vae is None:
            raise NotImplementedError(
                "This CrispVAE file is decode-only. Load minimax_h3_crispvae_enc_bf16.safetensors "
                "or minimax_h3_crispvae_enc_int8_convrot.safetensors for encode + decode."
            )
        return self._enc_vae

    def encode(self, pixel_samples):
        return self._encoder().encode(pixel_samples)

    def encode_tiled(self, pixel_samples, *args, **kwargs):
        return self._encoder().encode_tiled(pixel_samples, *args, **kwargs)

    def get_sd(self):
        raise NotImplementedError("CrispVAE cannot be re-saved from ComfyUI; copy the .safetensors file directly.")

    def clone(self):
        if self._enc_vae is None and self._dec_vae is None:
            return self
        enc = self._enc_vae.clone() if hasattr(self._enc_vae, "clone") else self._enc_vae
        dec = self._dec_vae.clone() if hasattr(self._dec_vae, "clone") else self._dec_vae
        return H3CrispVAEWrapper(self.model, self.device, encoder_vae=enc, decoder_vae=dec)

    def throw_exception_if_invalid(self):
        pass

    def decode(self, samples_in, vae_options=None):
        if getattr(samples_in, "is_nested", False):
            samples_in = samples_in.unbind()[0]
        opts = dict(vae_options or {})
        clamp_out = bool(opts.pop("clamp_output", True))
        if self._dec_vae is not None:
            fsm = getattr(self._dec_vae, "first_stage_model", None)
            if fsm is not None and not clamp_out:
                fsm._clamp_output_override = False
                try:
                    return self._dec_vae.decode(samples_in, vae_options=opts)
                finally:
                    fsm._clamp_output_override = None
            return self._dec_vae.decode(samples_in, vae_options=opts)
        on_block = None
        if _mm is not None:
            on_block = _mm.throw_exception_if_processing_interrupted
            if self.device.type == "cuda":
                _mm.free_memory(_DECODE_VRAM_BYTES, self.device)
        try:
            self.model.to(self.device)
            clamp_out = bool((vae_options or {}).get("clamp_output", True))
            return decode_latent(self.model, samples_in, on_block=on_block, clamp_output=clamp_out)
        finally:
            self.model.to("cpu")
            self.model._geo.clear()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def decode_tiled(self, samples_in, *args, **kwargs):
        return self.decode(samples_in, vae_options=kwargs.get("vae_options"))

    def spacial_compression_decode(self):
        return 16

    def temporal_compression_decode(self):
        return 4


def _crispvae_options() -> list[str]:
    names = []
    if folder_paths is not None:
        names = [n for n in folder_paths.get_filename_list("vae") if n.endswith(".safetensors")]
    ranked = sorted(names, key=lambda n: ("crispvae_enc" not in n.lower(), "crispvae" not in n.lower(), n))
    return ranked or ["minimax-h3/minimax_h3_crispvae_enc_bf16.safetensors"]


class MiniMaxH3_LoadCrispVAE(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3_LoadCrispVAE",
            display_name="H3 Load CrispVAE (Detail Head + Fast Decode)",
            category="MiniMax H3/Loaders",
            description=(
                "Loads MiniMax-H3 CrispVAE (indhic-ai/MiniMax-H3-CrispVAE) with its clip-wide ContentAnchor2D "
                "and causal DetailHead active (43.4 dB PSNR, ~2.8x faster than stock 36L FP16 VAE).\n\n"
                "Stock VAELoader silently drops CrispVAE's anchor & detail head tensors; this loader activates "
                "both heads natively via ComfyUI's ModelPatcher while keeping stock bit-exact encoding for "
                "MiniMaxH3_SourceAVLatent and MiniMaxH3_TaggedReferenceToVideo."
            ),
            inputs=[
                io.Combo.Input(
                    "vae_name",
                    options=_crispvae_options(),
                    tooltip="CrispVAE .safetensors file (use minimax_h3_crispvae_enc_bf16.safetensors for full encode+decode).",
                ),
            ],
            outputs=[
                io.Vae.Output("vae", tooltip="Drop-in H3 VAE with CrispVAE detail head active for VAEDecode & H3 nodes."),
                io.String.Output("report", tooltip="Active CrispVAE mode (native ComfyUI fast path vs PyTorch fallback)."),
            ],
        )

    @classmethod
    def execute(cls, vae_name: str) -> io.NodeOutput:
        path = folder_paths.get_full_path("vae", vae_name) if folder_paths is not None else vae_name
        if not path or not Path(path).is_file():
            fallback = Path("/mnt/data/comfyui-models/vae") / vae_name
            if fallback.is_file():
                path = str(fallback)
            else:
                raise FileNotFoundError(f"CrispVAE file '{vae_name}' not found in ComfyUI models/vae.")

        if load_comfy_crispvae is not None and (
            _default_device().type == "cuda" or os.environ.get("CRISPVAE_FORCE_COMFY_FAST") == "1"
        ):
            dec_vae, enc_vae = load_comfy_crispvae(path)
            wrapper = H3CrispVAEWrapper(encoder_vae=enc_vae, decoder_vae=dec_vae)
            mode = "ComfyUI native ModelPatcher (anchor + detail head active)"
        else:
            model = load_crispvae(path, device="cpu", dtype=torch.bfloat16)
            wrapper = H3CrispVAEWrapper(model, encoder_vae=_build_encoder_vae(path))
            mode = "PyTorch BF16 fallback (anchor + detail head active)"

        has_enc = wrapper._enc_vae is not None
        report = f"MiniMax-H3 CrispVAE loaded: {Path(path).name} [{mode}, encode={'yes' if has_enc else 'decode-only'}]."
        return io.NodeOutput(wrapper, report)
