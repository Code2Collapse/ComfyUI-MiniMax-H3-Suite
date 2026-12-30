"""core_clip provider (L9.468): write with the CLIP that is already loaded for H3 conditioning (ours).

Core ComfyUI exposes autoregressive generation on its text encoders (verified in the installed core 0.46.3,
D:/PROJECT/ComfyUI_windows_portable/ComfyUI):

    comfy/sd.py            CLIP.tokenize(text, return_word_ids=False, **kwargs)
                           CLIP.generate(tokens, do_sample=True, max_length=256, temperature=1.0, top_k=50,
                                         top_p=0.95, min_p=0.0, repetition_penalty=1.0, seed=None,
                                         presence_penalty=0.0, mtp=True) -> list of token ids
                           CLIP.decode(token_ids, skip_special_tokens=True) -> str
    comfy_extras/nodes_textgen.py  TextGenerateV2.execute: clip.tokenize(prompt, image=..., images=[...],
                           skip_template=..., min_length=1, thinking=..., system_prompt=...) -> generate -> decode

The encoder models that implement generate are Gemma 4 (text_encoders/gemma4.py), Qwen3-VL (qwen3vl.py), Qwen3.5
(qwen35.py) and the LTX / SenseNova / YuE ones; an encoder-only CLIP (T5, CLIP-L) has no language-model head. No
weights are loaded here: the CLIP comes in through the node's socket, already loaded by the user's loader.
"""

from __future__ import annotations

import inspect
import io as _io
from typing import Any, Callable

from .modes import WriterError
from .text import strip_thinking

CORE_CLIP = "core CLIP (connected text encoder)"
NO_CLIP = ("core CLIP needs a text encoder: connect the H3 CLIP (Gemma 4 or Qwen3-VL from your CLIP loader) to the "
           "Writer's clip input, or pick another provider.")


def _inner_encoders(clip: Any) -> list[Any]:
    csm = getattr(clip, "cond_stage_model", None)
    if csm is None:
        return []
    name = getattr(csm, "clip", None)
    inner = getattr(csm, name, None) if isinstance(name, str) else None
    return [inner] if inner is not None else [csm]


def _encoder_generates(enc: Any) -> bool:
    """True when the encoder has a language-model head: its class overrides generate (gemma4 / qwen3vl / qwen35
    style), or its transformer has generate (sd1_clip.SDClipModel.generate calls self.transformer.generate)."""
    for klass in type(enc).__mro__:
        if klass.__name__ in ("SDClipModel", "object"):
            break
        if "generate" in klass.__dict__:
            return True
    return callable(getattr(getattr(enc, "transformer", None), "generate", None))


def _conditioning_only(enc: Any) -> bool:
    """True for a checkpoint cut for conditioning: no final norm and no output head, e.g. the MiniMax H3 Qwen3-VL 32B
    encoder (core llama.py Qwen3VL_32BConfig: the first 50 of 64 layers). It inherits generate(), but its last hidden
    state is not a word prediction, so it would write noise."""
    cfg = getattr(getattr(getattr(enc, "transformer", None), "model", None), "config", None)
    return getattr(cfg, "final_norm", True) is False and getattr(cfg, "lm_head", True) is False


def unavailable_reason(clip: Any) -> str:
    """'' when this CLIP can write text, else a plain-English reason with the fix."""
    if clip is None:
        return NO_CLIP
    for attr in ("tokenize", "generate", "decode"):
        if not callable(getattr(clip, attr, None)):
            return (f"the connected CLIP has no {attr}() - this ComfyUI core is too old for text generation. Update "
                    f"ComfyUI, or pick another provider.")
    encs = _inner_encoders(clip)
    if encs and not any(_encoder_generates(e) for e in encs):
        kind = type(encs[0]).__name__
        return (f"the connected CLIP ({kind}) is an encoder without a language-model head and cannot write text. "
                f"Connect a Gemma 4, Qwen3-VL or Qwen3.5 text encoder, or pick another provider.")
    if encs and all(_conditioning_only(e) for e in encs):
        return (f"the connected CLIP ({type(encs[0]).__name__}) is a text encoder cut down for conditioning (its last "
                f"layers and word output are not in the file), so it cannot write text. Load a complete Gemma 4 or "
                f"Qwen3-VL 4B / 8B text encoder for the Writer, or pick another provider.")
    return ""


def _tokenizer_takes(clip: Any, *names: str) -> bool:
    tok = getattr(clip, "tokenizer", None)
    if tok is None:
        return False
    cands = [tok] + [v for v in getattr(tok, "__dict__", {}).values() if hasattr(v, "tokenize_with_weights")]
    for c in cands:
        fn = getattr(c, "tokenize_with_weights", None)
        try:
            params = inspect.signature(fn).parameters if fn is not None else {}
        except (TypeError, ValueError):
            continue
        if any(n in params for n in names):
            return True
    return False


def _takes_images(clip: Any) -> bool:
    return _tokenizer_takes(clip, "images", "image")


def _jpeg_to_image(data: bytes):
    import numpy as np
    import torch
    from PIL import Image
    arr = np.asarray(Image.open(_io.BytesIO(data)).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None]


class CoreClipProvider:
    name = "core CLIP"

    def __init__(self, clip: Any, progress: Callable[[str], None] | None = None):
        reason = unavailable_reason(clip)
        if reason:
            raise WriterError(reason)
        self.clip = clip
        encs = _inner_encoders(clip)
        self.model = type(encs[0]).__name__ if encs else type(clip).__name__
        self.name = f"core CLIP ({self.model})"
        self.log: list[str] = []
        if progress is not None:
            progress(f"writing with the connected CLIP: {self.model}")

    def capabilities(self) -> dict[str, bool]:
        return {"images": _takes_images(self.clip), "audio": False}

    def why_no_images(self) -> str:
        return f"{self.model}'s tokenizer takes no images"

    def complete(self, messages: list[dict[str, Any]], temperature: float = 1.0, top_p: float = 0.95,
                 max_tokens: int = 2048, seed: int | None = None,
                 check_interrupt: Callable[[], None] | None = None) -> dict[str, Any]:
        if check_interrupt is not None:
            check_interrupt()
        system = "\n\n".join(p["text"] for m in messages if m["role"] == "system" for p in m["parts"]
                             if p["type"] == "text")
        convo = [m for m in messages if m["role"] != "system"]
        text_parts: list[str] = []
        images = []
        for m in convo:
            for p in m["parts"]:
                if p["type"] == "text":
                    text_parts.append(p["text"])
                elif p["type"] == "image":
                    images.append(_jpeg_to_image(p["data"]))
                else:
                    raise WriterError(f"{self.name} cannot take audio; set media_to_model to 'images and video only "
                                      f"(audio as a label)'.")
        prompt = "\n\n".join(text_parts)
        kw: dict[str, Any] = {"skip_template": False, "min_length": 1, "thinking": False, "system_prompt": system}
        if system and _tokenizer_takes(self.clip, "minimax_ref_items"):
            # core's MiniMax tokenizers (minimax.py, Qwen vocabulary) silently drop system_prompt and add no chat
            # turns: the whole guide would be lost, so both go into the text itself
            prompt = (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n"
                      f"<|im_start|>assistant\n")
        if images:
            kw["images"] = images
        try:
            tokens = self.clip.tokenize(prompt, **kw)
            do_sample = float(temperature) > 0.0
            ids = self.clip.generate(tokens, do_sample=do_sample, max_length=int(max_tokens),
                                     temperature=max(float(temperature), 0.01), top_k=64, top_p=float(top_p),
                                     min_p=0.0, repetition_penalty=1.0, seed=None if seed is None else int(seed),
                                     presence_penalty=0.0)
            text = self.clip.decode(ids)
        except AttributeError as e:
            if "generate" in str(e):
                raise WriterError(f"{self.name} cannot write text (no language-model head: {e}). Connect a Gemma 4, "
                                  f"Qwen3-VL or Qwen3.5 text encoder, or pick another provider.") from None
            raise
        n = len(ids) if hasattr(ids, "__len__") else 0
        reasoning, sep, rest = str(text).partition("</think>")
        text = rest if sep else str(text)
        finish = "length" if n >= int(max_tokens) else "stop"
        self.log.append(f"generated {n} token(s)")
        return {"text": strip_thinking(text).strip(), "finish_reason": finish,
                "usage": {"prompt_tokens": 0, "completion_tokens": n}}

    def close(self, unload: bool = True) -> None:
        return None          # the CLIP belongs to the user's graph; core model management frees it
