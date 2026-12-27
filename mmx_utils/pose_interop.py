"""POSE_KEYPOINT (OpenPose JSON) -> COCO-WholeBody 133.

Every pose node in the ecosystem - DWPose, SDPose's ComfyUI workflow,
controlnet_aux - hands over ComfyUI's POSE_KEYPOINT, which is OpenPose JSON.
That is NOT the COCO-WholeBody 133 array the swap tables index, and the
differences are the kind that produce a silently mirrored or shifted skeleton
rather than an error:

  body   OpenPose COCO-18 has a NECK at index 1 and orders the head points
         nose, neck, Rshoulder... COCO-17 has no neck and is
         nose, Leye, Reye, Lear, Rear, Lshoulder... So the mapping is a
         permutation AND a drop, not a slice. Getting it wrong swaps left and
         right, which on a face swap mirrors the expression.

  face   OpenPose emits 70 points: the dlib-68 followed by two PUPILS. The
         first 68 line up with the COCO-WholeBody face block. The pupils
         have no COCO slot, and they are the ONLY eye-DIRECTION signal in
         the array - the 68-point eye contours give the lid, never the gaze
         - so the array is extended to 135 to carry them rather than
         dropping them as an earlier version did.

  feet   OpenPose COCO-18 has none. Those six slots stay at score 0, so the
         confidence gate drops them and no foot line is invented.

  hands  21 each, same order. Direct copy.

Coordinates: ComfyUI's POSE_KEYPOINT is NORMALISED to 0..1 against
canvas_width/canvas_height. The renderer wants pixels, so they are scaled here
and the canvas is returned with them - a caller that assumes pixels gets a
skeleton in the top-left 1x1 pixel, which is exactly the bug this docstring
exists to prevent.
"""

from __future__ import annotations

import numpy as np

from .swap_regions import FACE, GROUPS, N_EXTENDED, N_WHOLEBODY, PUPILS, SwapRegionError

# COCO-17 slot -> OpenPose COCO-18 slot.
_OP18_TO_COCO17 = (0, 15, 14, 17, 16, 5, 2, 6, 3, 7, 4, 11, 8, 12, 9, 13, 10)

_N_OP_BODY = 18
_N_OP_FACE = 70          # dlib-68 + 2 pupils
_N_HAND = 21


class PoseInteropError(SwapRegionError):
    """Raised with a sentence naming the format that was actually received."""


def _triples(flat, expected, label):
    arr = np.asarray(flat, dtype=np.float32).reshape(-1, 3)
    if arr.shape[0] != expected:
        raise PoseInteropError(
            f"{label} has {arr.shape[0]} points, expected {expected}. This "
            "does not look like OpenPose JSON from a whole-body detector.")
    return arr


def person_to_wholebody(person: dict, canvas: tuple[int, int]) -> np.ndarray:
    """One POSE_KEYPOINT person -> [133, 3] in PIXELS."""
    w, h = float(canvas[0]), float(canvas[1])
    out = np.zeros((N_EXTENDED, 3), dtype=np.float32)

    body = person.get("pose_keypoints_2d")
    if body:
        b = _triples(body, _N_OP_BODY, "pose_keypoints_2d")
        for coco, op in enumerate(_OP18_TO_COCO17):
            out[coco] = b[op]

    face = person.get("face_keypoints_2d")
    if face:
        arr_f = np.asarray(face, dtype=np.float32).reshape(-1, 3)
        if arr_f.shape[0] == _N_OP_FACE:
            out[FACE[0]:FACE[1]] = arr_f[:68]
            out[PUPILS[0]:PUPILS[1]] = arr_f[68:70]   # eye direction
        elif arr_f.shape[0] == 68:
            # ViTPose / DWPose variants without pupils emit 68 face points — accept cleanly instead of crashing.
            out[FACE[0]:FACE[1]] = arr_f[:68]
        else:
            raise PoseInteropError(
                f"face_keypoints_2d has {arr_f.shape[0]} points, expected 70 (or 68). This "
                "does not look like OpenPose JSON from a whole-body detector.")

    for key, group in (("hand_left_keypoints_2d", "left_hand"),
                       ("hand_right_keypoints_2d", "right_hand")):
        raw = person.get(key)
        if raw:
            lo, hi = GROUPS[group]
            out[lo:hi] = _triples(raw, _N_HAND, key)

    # Normalised 0..1 -> pixels. A detector that already emits pixels would
    # have values far above 1, so only scale when it plainly has not.
    finite = out[out[:, 2] > 0][:, :2]
    if finite.size and float(np.nanmax(finite)) <= 1.5:
        out[:, 0] *= w
        out[:, 1] *= h
    return out


def max_people(pose_keypoint) -> int:
    """The largest number of people in any one frame of a POSE_KEYPOINT."""
    if isinstance(pose_keypoint, dict):
        pose_keypoint = [pose_keypoint]
    return max((len((frame or {}).get("people") or []) for frame in pose_keypoint or []), default=0)


def pose_keypoint_to_wholebody(
    pose_keypoint, *, person_index: int = 0, canvas: tuple[int, int] | None = None
) -> tuple[np.ndarray, tuple[int, int]]:
    """POSE_KEYPOINT (list of frames) -> ([T,135,3] pixels, (w, h))."""
    if isinstance(pose_keypoint, dict):
        pose_keypoint = [pose_keypoint]
    if not isinstance(pose_keypoint, (list, tuple)) or not pose_keypoint:
        raise PoseInteropError(
            "POSE_KEYPOINT is empty. Connect a whole-body pose detector - a "
            "body-only one cannot carry expression, it has no face points.")

    first = pose_keypoint[0]
    if canvas is None:
        w = int(first.get("canvas_width") or 0)
        h = int(first.get("canvas_height") or 0)
        if w <= 0 or h <= 0:
            raise PoseInteropError(
                "POSE_KEYPOINT carries no canvas_width/canvas_height, so "
                "normalised coordinates cannot be turned into pixels. Pass the "
                "width and height explicitly.")
        canvas = (w, h)

    # One frame without the person is a dropout (zeros, tolerated). A person who is in NO frame while others are
    # is a wrong number: without this check the whole pose is zeros and the swap silently does nothing.
    most = max_people(pose_keypoint)
    if 0 < most <= person_index:
        raise PoseInteropError(
            f"person_index {person_index} is out of range: the pose never holds more than {most} "
            f"{'person' if most == 1 else 'people'} in a frame. Use 0 to {most - 1}.")

    frames = []
    for i, frame in enumerate(pose_keypoint):
        people = frame.get("people") or []
        if not people or person_index >= len(people):
            frames.append(np.zeros((N_EXTENDED, 3), dtype=np.float32))
            continue
        frames.append(person_to_wholebody(people[person_index], canvas))
    return np.stack(frames), canvas


def extract_dense_facepoints_620(
    pose_keypoint, *, person_index: int = 0, src_canvas: tuple[int, int] | None = None,
    dst_canvas: tuple[int, int] | None = None,
) -> list[dict | None]:
    """Extract optional per-frame 620-point GNM dense face landmarks embedded by FacepointsLandmarksC2C.

    Returns a list of length T where each item is either None or {"points": [N,2] float64 in dst_canvas px,
    "conf": [N] float64, "classes": np.ndarray[str]}.
    """
    if isinstance(pose_keypoint, dict):
        pose_keypoint = [pose_keypoint]
    if not isinstance(pose_keypoint, (list, tuple)):
        return []
    sx = sy = 1.0
    if src_canvas and dst_canvas and src_canvas[0] > 0 and src_canvas[1] > 0:
        sx = float(dst_canvas[0]) / float(src_canvas[0])
        sy = float(dst_canvas[1]) / float(src_canvas[1])
    out: list[dict | None] = []
    for frame in pose_keypoint:
        people = (frame or {}).get("people") or []
        if not people or person_index >= len(people):
            out.append(None)
            continue
        payload = people[person_index].get("c2c_facepoints_620")
        if not isinstance(payload, dict) or not payload.get("points") or not payload.get("classes"):
            out.append(None)
            continue
        arr = np.asarray(payload["points"], dtype=np.float64).reshape(-1, 3)
        pts = arr[:, :2].copy()
        pts[:, 0] *= sx
        pts[:, 1] *= sy
        out.append({
            "points": pts,
            "conf": arr[:, 2].copy(),
            "classes": np.asarray(payload["classes"]),
        })
    return out


def has_pupils(keypoints: np.ndarray, gate: float = 0.3) -> bool:
    """Whether eye DIRECTION is available at all.

    Only OpenPose-family detectors emit pupils. Without them the eyes still
    blink and squint, but gaze cannot be driven - worth saying rather than
    letting someone wonder why the eyes look past the camera.
    """
    arr = np.asarray(keypoints)
    if arr.shape[-2] < N_EXTENDED:
        return False
    return bool((arr[..., PUPILS[0]:PUPILS[1], 2] >= gate).any())


def has_face(keypoints: np.ndarray, gate: float = 0.3) -> bool:
    """Whether any face landmark survived. A body-only pose silently produces
    a swap with no expression at all, which is worth saying out loud."""
    arr = np.asarray(keypoints)
    return bool((arr[..., FACE[0]:FACE[1], 2] >= gate).any())


def describe_source(keypoints: np.ndarray, canvas: tuple[int, int], gate: float = 0.3) -> str:
    arr = np.asarray(keypoints)
    face = int((arr[..., FACE[0]:FACE[1], 2] >= gate).sum())
    body = int((arr[..., :17, 2] >= gate).sum())
    n = max(1, arr.shape[0])
    lines = [
        f"{arr.shape[0]} frame(s) on a {canvas[0]}x{canvas[1]} canvas; "
        f"{body / n:.0f} body and {face / n:.0f} face landmarks per frame "
        "above the confidence gate."
    ]
    if not has_pupils(arr, gate):
        lines.append(
            "No pupils in this pose, so eye DIRECTION cannot be driven - the "
            "eyes will blink and squint but not look where the dupe looks. "
            "Pupils come from OpenPose-family face detection (70 face points, "
            "not 68).")
    if face == 0:
        lines.append(
            "NO face landmarks. The detector is body-only, so expression and "
            "lip movement cannot be driven - use a whole-body detector "
            "(SDPose or DWPose), not a 17-point body model.")
    return "\n".join(lines)
