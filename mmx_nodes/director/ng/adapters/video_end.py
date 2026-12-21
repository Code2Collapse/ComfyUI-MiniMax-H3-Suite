# PORTED FROM: https://github.com/seesee75-commits/ComfyUI-MiniMaxH3-Director ng/adapters/video_end.py (GPL-3.0) commit 6664d75
"""The selected video tail, preserving its actual final source frame."""
import av
import torch
from bisect import bisect_right

from ... import minimax_media as legacy
from ... import minimax_plan as plan
from .paths import input_path
from ..core.limits import FPS
from .probe import video_duration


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



def tail_frames(source, start_s, end_s, count):
    """Resample a bounded tail at H3's clock, including the actual final source frame."""
    path = input_path(source)
    if not path:
        raise ValueError("Choose an existing continuation video: %s" % source)
    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        origin = float(stream.start_time * stream.time_base) if stream.start_time is not None else (container.start_time or 0) / av.time_base
        if not end_s:
            end_s = video_duration(container)
        first = max(start_s, end_s - count / float(FPS))
        container.seek(int((origin + max(start_s, first - 1 / FPS)) / stream.time_base), stream=stream, backward=True)
        candidates, times = [], []
        for frame in container.decode(stream):
            _c2c_interrupt_check()  # L9.525 Stop button
            time = float(frame.time) - origin if frame.time is not None else None
            if time is None or time < start_s - 1e-7:
                continue
            if end_s and time >= end_s - 1e-7:
                break
            if time < first - 1 / FPS:
                continue
            candidates.append(frame)
            times.append(time)
        if not candidates:
            raise ValueError("No video frame in the selected range of '%s'; choose an earlier source end or a wider range." % source)
        indices = [max(0, bisect_right(times, first + n / float(FPS) + 1e-7) - 1) for n in range(count)]
        indices[-1] = len(candidates) - 1
        width, height = legacy._decode_target_size(candidates[-1].width, candidates[-1].height, plan.REF_VIDEO_SHORT_EDGE,
                                                   int(plan.REF_VIDEO_SHORT_EDGE ** 2 * plan.REF_VIDEO_ASPECT_BUDGET))
        images = [torch.from_numpy(legacy._video_frame_array(candidates[index], width, height)) for index in indices]
    return torch.stack(images)
