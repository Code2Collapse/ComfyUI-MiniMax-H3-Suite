"""Pictures of the writer window (ours): read one as it is stored, cut it, and lay several out on one sheet.

A kept file never loses bits: EXR and .hdr stay half or float with all their channels, 16-bit PNG / TIFF stay 16 bits.
A half or float TIFF is linear light too. It becomes EXR, because ComfyUI's Load Image cuts a TIFF off at 1.
Only preview() tone-maps, and only for the screen.
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from typing import Any

from mmx_utils.hdr_a29_io import _oiio

from .problems import Problem

LINEAR = (".exr", ".hdr")
DEEP = (*LINEAR, ".png", ".tif", ".tiff")       # can hold more than 8 bits
MAX_PIXELS = 16384 * 16384


@dataclass
class Picture:
    pixels: Any                     # [H, W, 3 or 4] float32; alpha is straight, not multiplied in
    depth: str                      # "8" | "16" | "half" | "float"
    linear: bool = False

    @property
    def alpha(self) -> bool:
        return self.pixels.shape[2] == 4


def bad(shown: str, why: str) -> Problem:
    return Problem("bad_request", f"{shown}: {why}", shown, "pick_file", "Pick another file")


def _deep(path: str, shown: str) -> Any:
    """An OpenImageIO buffer when the picture holds more than 8 bits, upright and with straight alpha; else None."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in DEEP:
        return None
    oiio = _oiio()
    if oiio is None:
        if ext in LINEAR:
            raise bad(shown, "EXR needs OpenImageIO, which is not installed here. Install it (pip install OpenImageIO), or "
                             "use a PNG.")
        return None
    how = oiio.ImageSpec()
    how.attribute("oiio:UnassociatedAlpha", 1)          # else a PNG's colours are multiplied with its alpha
    buf = oiio.ImageBuf(path, 0, 0, how)
    if buf.has_error or not buf.initialized:
        raise bad(shown, "it could not be read. It can be broken; save it again and pick the new one.")
    spec = buf.nativespec()
    if spec.width * spec.height > MAX_PIXELS:
        raise bad(shown, "it is too large to edit here.")
    if spec.format.basetype in (oiio.UINT8, oiio.INT8) and ext not in LINEAR:
        return None
    if buf.orientation != 1:
        buf = oiio.ImageBufAlgo.reorient(buf)
    return buf


def _depth(buf: Any) -> str:
    oiio = _oiio()
    spec = buf.nativespec()
    kinds = {f.basetype for f in spec.channelformats} or {spec.format.basetype}
    return "half" if kinds == {oiio.HALF} else "float" if kinds & {oiio.HALF, oiio.FLOAT, oiio.DOUBLE} else "16"


def _linear(path: str, buf: Any) -> bool:
    return buf is not None and (os.path.splitext(path)[1].lower() in LINEAR or _depth(buf) != "16")


def _profile(buf: Any) -> bytes | None:
    data = buf.spec().getattribute("ICCProfile")
    return None if data is None else bytes(data)


def _rgb_profile(icc: bytes | None) -> bytes | None:
    """The new PNG is RGB, so a profile for grey or for inks would be wrong in it."""
    return icc if icc and icc[16:20] == b"RGB " else None


def _shallow(path: str) -> Any:
    from PIL import Image, ImageOps
    with Image.open(path) as image:
        image.load()                                    # the first frame of an animation
        icc = _rgb_profile(image.info.get("icc_profile"))
        image = ImageOps.exif_transpose(image)
        clear = "A" in image.getbands() or "transparency" in image.info
        out = image.convert("RGBA" if clear else "RGB")
        out.info = {"icc_profile": icc} if icc else {}
        return out


def read(path: str, shown: str) -> Picture:
    """Colour and alpha as float32. EXR: its own linear values."""
    import numpy as np
    buf = _deep(path, shown)
    if buf is None:
        return Picture(np.asarray(_shallow(path), np.float32) / 255.0, "8")
    oiio = _oiio()
    spec = buf.spec()
    lower = [n.lower() for n in spec.channelnames]
    rgb = [lower.index(c) for c in "rgb"] if {"r", "g", "b"} <= set(lower) else [0] * 3 if spec.nchannels < 3 else [0, 1, 2]
    a = spec.alpha_channel if spec.alpha_channel >= 0 else None
    full = oiio.ROI(spec.full_x, spec.full_x + spec.full_width, spec.full_y, spec.full_y + spec.full_height, 0, 1, 0,
                    spec.nchannels)
    px = buf.get_pixels(oiio.FLOAT, full)
    px = np.array(px, np.float32).reshape(spec.full_height, spec.full_width, spec.nchannels)
    px = px[..., rgb + ([a] if a is not None else [])]
    if os.path.splitext(path)[1].lower() in LINEAR and a is not None:                        # EXR keeps its colours multiplied with the alpha
        with np.errstate(divide="ignore", invalid="ignore"):
            px[..., :3] = np.where(px[..., 3:] > 0, px[..., :3] / px[..., 3:], px[..., :3])
    return Picture(np.ascontiguousarray(px), _depth(buf), _linear(path, buf))


def info(path: str, shown: str) -> dict[str, Any]:
    buf = _deep(path, shown)
    if buf is None:
        from PIL import Image
        with Image.open(path) as image:
            w, h = image.size
            if image.getexif().get(0x0112, 1) in (5, 6, 7, 8):
                w, h = h, w
            clear = "A" in image.getbands() or "transparency" in image.info
        return {"kind": "image", "width": w, "height": h, "depth": "8", "hdr": "", "has_alpha": clear}
    spec = buf.spec()
    return {"kind": "image", "width": spec.full_width, "height": spec.full_height, "depth": _depth(buf),
            "hdr": "linear" if _linear(path, buf) else "", "has_alpha": spec.alpha_channel >= 0}


def write(path: str, picture: Picture, icc: bytes | None = None) -> None:
    """PNG with 8 or 16 bits, or EXR for linear light (path says which)."""
    import numpy as np
    px = picture.pixels
    if path.endswith(".exr"):
        oiio = _oiio()
        spec = oiio.ImageSpec(px.shape[1], px.shape[0], px.shape[2], oiio.FLOAT if picture.depth == "float" else oiio.HALF)
        spec.channelnames = ("R", "G", "B", "A")[:px.shape[2]]
        if picture.alpha:
            spec.alpha_channel = 3
            px = np.concatenate([px[..., :3] * np.where(px[..., 3:] > 0, px[..., 3:], 1.0), px[..., 3:]], axis=2)
        spec.attribute("compression", "zip")
        _save(oiio.ImageBuf(np.ascontiguousarray(px, np.float32)), path, spec)
        return
    if picture.depth == "8":
        from PIL import Image
        code = np.round(np.clip(px, 0, 1) * 255).astype(np.uint8)
        Image.fromarray(code, "RGBA" if picture.alpha else "RGB").save(path, "PNG", **({"icc_profile": icc} if icc else {}))
        return
    import av
    code = np.round(np.clip(px, 0, 1) * 65535).astype(np.uint16)
    fmt = "rgba64" if picture.alpha else "rgb48"
    with av.open(path, "w", format="image2", options={"update": "1"}) as out:
        stream = out.add_stream("png", rate=1)
        stream.width, stream.height, stream.pix_fmt = px.shape[1], px.shape[0], fmt + "be"
        for packet in [*stream.encode(av.VideoFrame.from_ndarray(code, format=fmt + "le")), *stream.encode()]:
            out.mux(packet)
    if icc:
        _add_profile(path, icc)


def _add_profile(path: str, icc: bytes) -> None:
    """PyAV cannot write the profile of a PNG: put its chunk behind the header."""
    import struct
    import zlib
    body = b"iCCP" + b"icc\0\0" + zlib.compress(icc)
    with open(path, "r+b") as file:
        data = file.read()
        file.seek(33)                                   # 8 bytes of signature, 25 of IHDR
        file.write(struct.pack(">I", len(body) - 4) + body + struct.pack(">I", zlib.crc32(body)) + data[33:])


def _save(buf: Any, path: str, spec: Any) -> None:
    oiio = _oiio()
    out = oiio.ImageOutput.create(path)
    if out is None or not out.open(path, spec):
        raise OSError(oiio.geterror() if out is None else out.geterror())
    try:
        if not buf.write(out):
            raise OSError(buf.geterror())
    finally:
        out.close()


def inside(crop: Any, width: int, height: int) -> tuple[int, int, int, int] | None:
    """{x, y, w, h} in whole pixels inside the picture; None = no crop."""
    if crop is None:
        return None
    if not isinstance(crop, dict) or any(isinstance(crop.get(k), bool) or not isinstance(crop.get(k), int) for k in "xywh"):
        raise Problem("bad_request", "crop needs x, y, w and h as whole pixels.", "crop")
    x, y, w, h = (crop[k] for k in "xywh")
    if x < 0 or y < 0 or w < 1 or h < 1 or x + w > width or y + h > height:
        raise Problem("bad_request", f"The crop leaves the picture, which is {width} x {height}. Make it smaller or move it.",
                      "crop")
    return None if (x, y, w, h) == (0, 0, width, height) else (x, y, w, h)


def crop_ext(path: str, shown: str) -> str:
    buf = _deep(path, shown)
    return ".exr" if _linear(path, buf) else ".png"


def crop(path: str, shown: str, rect: tuple[int, int, int, int], target: str) -> None:
    x, y, w, h = rect
    buf = _deep(path, shown)
    if buf is None:
        image = _shallow(path)
        image.crop((x, y, x + w, y + h)).save(target, "PNG", **image.info)
        return
    if os.path.splitext(path)[1].lower() not in LINEAR:
        whole = read(path, shown)
        write(target, Picture(whole.pixels[y:y + h, x:x + w], whole.depth, whole.linear), _rgb_profile(_profile(buf)))
        return
    oiio = _oiio()
    spec = buf.spec()
    left, top = spec.full_x + x, spec.full_y + y
    cut = oiio.ImageBufAlgo.cut(buf, oiio.ROI(left, left + w, top, top + h, 0, 1, 0, spec.nchannels))
    if cut.has_error:
        raise OSError(cut.geterror())
    new = cut.spec().copy()
    new.set_format(oiio.HALF if _depth(buf) == "half" else oiio.FLOAT)
    new.attribute("compression", "zip")                 # lossless, whatever the source used
    _save(cut, target, new)


def preview(picture: Picture, side: int) -> tuple[bytes, str]:
    """(bytes, mime) for the screen. Linear light is tone-mapped here and nowhere else."""
    import numpy as np
    from PIL import Image
    px = picture.pixels
    if picture.linear:
        import torch
        from mmx_utils.hdr_math import tonemap_preview
        rgb = tonemap_preview(torch.from_numpy(px[..., :3].copy()), shoulder=1.0).numpy()
        px = np.concatenate([rgb, px[..., 3:]], axis=2)
    image = Image.fromarray(np.round(np.clip(np.nan_to_num(px), 0, 1) * 255).astype(np.uint8), "RGBA" if picture.alpha else "RGB")
    image.thumbnail((side, side), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    if picture.alpha:
        image.save(out, "PNG")
        return out.getvalue(), "image/png"
    image.save(out, "JPEG", quality=90)
    return out.getvalue(), "image/jpeg"
