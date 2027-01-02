"""The references of an H3 Reference to Video node, as the prompt model sees them (ours; writer window).

    plan(graph, target_id) -> what is wired, how H3 numbers it, and the extra nodes that prepare what is not a plain file
    receive(window_job, sockets) -> called by the Writer node inside ComfyUI's queue with the finished pictures
    refs_of(capture, mode) -> media.Reference list for service.write

``graph`` is ComfyUI's own API graph (the page's graphToPrompt), so Get / Set nodes and subgraphs are already resolved.
It is only read: the reply holds nothing but our own nodes, and the page queues them next to the full graph with
partial_execution_targets. The full graph matters: ComfyUI forgets the cached results of nodes a prompt leaves out.

Captures live in this process only: small JPEG / WAV bytes, never a file and never a full-size frame.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Any

from . import media
from .host import WRITER, Host, ending, locate
from .modes import ASPECT_RATIOS, REFERENCE_LIMITS, WriterError, is_reference_mode
from .problems import Problem

FPS = media.H3_FPS
MAX_NODES = 5000
MAX_DEPTH = 100
MAX_CAPTURES = 8
MAX_BYTES = 64 * 1024 ** 2
MAX_AGE = 24 * 3600.0
VIDEO_SAMPLES = 12
WINDOW_TASK = "window job"
_ID = re.compile(r"^w1:([0-9a-f]{32}):(\d{1,2}|size|job)$")
_SOCKET = re.compile(r"^(ref_images|ref_videos|ref_video_audios|ref_audios)\.\w*?_(\d+)$")

CORE = "MiniMaxH3ReferenceToVideo"
COMBINED = "MiniMaxH3_ImageAndReferenceToVideo"
TAGGED = "MiniMaxH3_TaggedReferenceToVideo"
IMAGE_TO_VIDEO = "MiniMaxH3ImageToVideo"
REFERENCE_NODES = (CORE, COMBINED)
TARGETS = (*REFERENCE_NODES, IMAGE_TO_VIDEO)
KEYFRAMES = {"first_frame": "first frame", "last_frame": "last frame"}      # input -> its tag; H3 takes them in this order
FILES = "files"                             # the source of a capture made from picked files
UNSUPPORTED = {TAGGED: "H3 Tagged Reference to Video sends only the references its prompt names with @tags, so a prompt "
                       "with <Picture 1> would send none of them. Use MiniMax H3 Reference to Video or H3 Image + "
                       "Reference to Video for this window."}
FACE_GUIDES = ("GNMFaceGuideC2C",)
LIP_GUIDE, SOURCE_PLATE, UNKNOWN = "lip_guide", "source_plate", "unknown"
_KIND = {"ref_images": "image", "ref_videos": "video", "ref_video_audios": "audio", "ref_audios": "audio"}


@dataclass
class Socket:
    """One wired reference input of the target."""
    name: str                               # "ref_videos.ref_video_0"
    kind: str                               # image | video | audio
    link: list                              # [node id, slot]
    way: str = "run"                        # file | run | last_run
    key: str = ""                           # what its result depends on
    maybe_stale: bool = False
    every_image: bool = False
    soundtrack_of: str = ""                 # the video socket this sound belongs to
    role: str = ""
    role_why: str = ""
    items: list[media.Reference] = field(default_factory=list)      # empty = not ready
    total_frames: int = 0
    used_frames: int = 0
    error: str = ""
    keyframe: bool = False                  # first / last frame: the base modes write about it, it is no <Picture N> in others


@dataclass
class Capture:
    id: str
    target: dict[str, Any]
    sockets: list[Socket]
    video_samples: int
    length: int | None
    size_key: str = ""
    sinks: list[str] = field(default_factory=list)                  # our output nodes
    prompt_id: str | None = None
    created: float = field(default_factory=time.monotonic)
    source: str = "graph"                                           # or FILES
    files: list[dict] = field(default_factory=list)                 # FILES: what was picked, with size and time

    @property
    def size_ready(self) -> bool:                                   # files: the request gives what is missing
        return self.source == FILES or all(self.target[k] is not None for k in ("width", "height", "length"))

    @property
    def ready(self) -> bool:
        return self.size_ready and all(s.items for s in self.sockets)

    def ready_for(self, mode_key: str) -> bool:
        return self.size_ready and all(s.items for s in used_sockets(self.sockets, mode_key))

    def bytes(self) -> int:
        return sum(len(r.data) for s in self.sockets for r in s.items)


_LOCK = threading.RLock()
_CAPTURES: dict[str, Capture] = {}
_ROLES: dict[str, str] = {}                 # what <Video 1> comes from -> the role the user gave it


def get(capture_id: str) -> Capture:
    with _LOCK:
        _drop_old()
        cap = _CAPTURES.get(capture_id) if re.fullmatch(r"[0-9a-f]{32}", str(capture_id or "")) else None
    if cap is None:
        raise Problem("unknown_capture", "These prepared references are gone (ComfyUI was restarted, or newer ones took "
                      "their place).", action="prepare", label="Prepare again")
    return cap


def _drop_old() -> None:
    now = time.monotonic()
    for cid in [c.id for c in _CAPTURES.values() if now - c.created > MAX_AGE]:
        del _CAPTURES[cid]
    while len(_CAPTURES) > MAX_CAPTURES or (len(_CAPTURES) > 1 and sum(c.bytes() for c in _CAPTURES.values()) > MAX_BYTES):
        del _CAPTURES[next(iter(_CAPTURES))]


# -- reading the graph ----------------------------------------------------------------------------------------------
def check_graph(graph: Any, empty_ok: bool = False) -> dict[str, dict]:
    if not isinstance(graph, dict) or not (graph or empty_ok):
        raise Problem("bad_request", "graph must be ComfyUI's API graph (the output of graphToPrompt).", "graph")
    if len(graph) > MAX_NODES:
        raise Problem("too_large", f"The graph has {len(graph)} nodes; at most {MAX_NODES} are read.", "graph")
    for i, n in graph.items():
        if not isinstance(n, dict) or not isinstance(n.get("class_type"), str) or not isinstance(n.get("inputs"), dict):
            raise Problem("bad_request", f"Node {i!r} of the graph has no class_type or inputs.", str(i))
        _check_values(str(i), n)
    return graph


def _check_values(node_id: str, node: dict) -> None:
    """Values no ComfyUI page sends, but Python's JSON reader lets through: NaN, Infinity, endless nesting."""
    level: list = [node]
    for _ in range(MAX_DEPTH):
        inner: list = []
        for v in level:
            if isinstance(v, (dict, list)):
                inner.extend(v.values() if isinstance(v, dict) else v)
            elif isinstance(v, (int, float)) and not abs(v) <= 1e300:       # also true for NaN
                raise Problem("bad_request", f"Node {node_id} of the graph holds a number that is not finite or far too "
                              f"large.", node_id)
        if not inner:
            return
        level = inner
    raise Problem("bad_request", f"Node {node_id} of the graph is nested more than {MAX_DEPTH} levels deep.", node_id)


def is_link(value: Any) -> bool:
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int)


def title(graph: dict, node_id: str) -> str:
    node = graph[node_id]
    meta = node.get("_meta")
    return str((meta.get("title") if isinstance(meta, dict) else "") or node["class_type"])[:120]


def require_known_nodes(graph: dict, host: Host) -> None:
    """ComfyUI refuses the whole graph when one node type is missing, even when that node would not run."""
    lost = host.missing(graph)
    if lost:
        i = lost[0]
        more = f" ({len(lost)} such nodes)" if len(lost) > 1 else ""
        raise Problem("missing_node_type", f"ComfyUI cannot run this graph: the node '{title(graph, i)}' (type "
                      f"{graph[i]['class_type']}, node {i}) is not installed{more}. If the render does not need it, mute it "
                      f"(Ctrl+M) or delete it; else install its pack.", title(graph, i), "show_node", "Show the node",
                      node_id=i, node_ids=lost[:20])


def upstream(graph: dict, start: str) -> list[str]:
    """Every node the start node depends on, itself last (children before parents)."""
    order: list[str] = []
    open_, done = {start}, set()

    def children(i: str):
        if i not in graph:
            raise Problem("bad_request", f"A link comes from node {i}, which is not in the graph.", i)
        return iter([v[0] for v in graph[i]["inputs"].values() if is_link(v)])
    stack = [(start, children(start))]
    while stack:
        i, rest = stack[-1]
        child = next((c for c in rest if c not in done), None)
        if child is None:
            stack.pop()
            open_.discard(i)
            done.add(i)
            order.append(i)
        elif child in open_:
            raise Problem("bad_request", f"The graph has a loop at node {child}.", child, "show_node", "Show the node",
                          node_id=child)
        else:
            open_.add(child)
            stack.append((child, children(child)))
    return order


def signature(graph: dict, link: list, host: Host, extra: Any = None) -> tuple[str, bool]:
    """(hash of everything the linked result depends on, can it change without a change of the hash)."""
    done: dict[str, str] = {}
    unsure = False
    for i in upstream(graph, link[0]):
        node, inputs, stamps = graph[i], [], []
        for name, v in sorted(node["inputs"].items()):
            if is_link(v):
                inputs.append([name, "link", done[v[0]], v[1]])
                continue
            inputs.append([name, v])
            path = host.file_of(v) if isinstance(v, str) else None
            if path:
                try:
                    st = os.stat(path)
                    stamps.append([name, st.st_size, st.st_mtime_ns])
                except OSError:
                    pass
        unsure = unsure or (not stamps and host.reads_outside(node["class_type"]))
        done[i] = _hash([node["class_type"], inputs, stamps])
    return _hash([done[link[0]], link[1], extra]), unsure


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8",
                                                                                                  "surrogatepass")).hexdigest()


def frames_used(total: int, length: int | None) -> int:
    """The frames of a reference video H3 uses: the length snaps up to 17k+5, a longer video is cut to it, and what is
    left is cut down to 17k+5."""
    n = total
    if length is not None:
        target = max(5, int(length))
        target += (5 - target) % 17
        n = min(n, target)
    if n < 5:
        raise WriterError(f"H3 needs at least 5 frames of a reference video; this one has {total}.")
    return n - (n - 5) % 17


def nearest_ratio(width: int | None, height: int | None) -> str | None:
    if (width or 0) <= 0 or (height or 0) <= 0:
        return None

    def off(label: str) -> float:
        a, b = label.split(":")
        return abs(math.log(width / height) - math.log(int(a) / int(b)))
    return min(ASPECT_RATIOS, key=off)


def _sockets(node: dict) -> list[Socket]:
    """The wired references in H3's order: pictures, then each video with its soundtrack before it, then other audio."""
    found: dict[str, dict[int, Socket]] = {k: {} for k in _KIND}
    for name, v in node["inputs"].items():
        m = _SOCKET.match(name)
        if m and is_link(v):
            found[m[1]][int(m[2])] = Socket(name, _KIND[m[1]], list(v))
    every = node["class_type"] == COMBINED and node["inputs"].get("image_batches") == "every image"
    out = [replace(s, every_image=every) for _, s in sorted(found["ref_images"].items())]
    for n, video in sorted(found["ref_videos"].items()):
        sound = found["ref_video_audios"].get(n)
        if sound is not None:
            sound.soundtrack_of = video.name
            out.append(sound)
        out.append(video)
    guide = node["inputs"].get("guide_video_0")
    if node["class_type"] == COMBINED and is_link(guide):
        out.append(Socket("guide_video_0", "video", list(guide)))       # the next <Video N>, text encoder only
    keys = [Socket(k, "image", list(node["inputs"][k]), keyframe=True) for k in KEYFRAMES
            if node["class_type"] != CORE and is_link(node["inputs"].get(k))]
    return out + [s for _, s in sorted(found["ref_audios"].items())] + keys


def used_sockets(sockets: list[Socket], mode_key: str = "") -> list[Socket]:
    """What a mode writes about: a base mode (I2VA, FL2VA, L2VA) the wired keyframes, every other case the references."""
    keys = [s for s in sockets if s.keyframe]
    return keys if keys and mode_key and not is_reference_mode(mode_key) else [s for s in sockets if not s.keyframe]


def shown(sockets: list[Socket]) -> list[tuple[Socket, int, str]]:
    """numbered(), then the keyframes as "first frame" / "last frame". The place in this list is the asset's number."""
    return numbered(sockets) + [(s, 0, KEYFRAMES[s.name]) for s in sockets if s.keyframe]


def suggested_mode(node_class: str, sockets: list[Socket]) -> str | None:
    """The mode the wired keyframes ask for; None when numbered references decide."""
    keys = tuple(s.name for s in sockets if s.keyframe)
    if node_class == CORE or len(keys) < len(sockets):
        return None
    return {(): "T2VA", ("first_frame",): "I2VA", ("last_frame",): "L2VA"}.get(keys, "FL2VA")


def numbered(sockets: list[Socket]) -> list[tuple[Socket, int, str]]:
    """(socket, item of the socket, "<Picture 1>") in H3's order. A socket that is not ready counts as one item. Keyframes
    have no number."""
    count = {"image": 0, "video": 0, "audio": 0}
    label = {"image": "Picture", "video": "Video", "audio": "Audio"}
    out = []
    for s in sockets:
        for k in range(0 if s.keyframe else max(1, len(s.items))):
            count[s.kind] += 1
            out.append((s, k, f"<{label[s.kind]} {count[s.kind]}>"))
    for kind, n in count.items():
        if n > REFERENCE_LIMITS[kind]:
            raise Problem("too_many_references", f"{n} {label[kind].lower()} references are connected; the writer takes at "
                          f"most {REFERENCE_LIMITS[kind]}. Disconnect some of them.", f"<{label[kind]} {n}>")
    if len(out) > REFERENCE_LIMITS["total"]:
        raise Problem("too_many_references", f"{len(out)} references are connected; the writer takes at most "
                      f"{REFERENCE_LIMITS['total']} in total. Disconnect some of them.")
    return out


def _roles(graph: dict, sockets: list[Socket], host: Host) -> None:
    videos = 0
    for s in sockets:
        if s.keyframe:
            s.role, s.role_why = "keyframe", f"the {KEYFRAMES[s.name]} of the new video"
        elif s.kind == "image":
            s.role, s.role_why = "look", "a picture gives the look"
        elif s.kind == "audio":
            s.role, s.role_why = ("soundtrack", f"the sound of {s.soundtrack_of}") if s.soundtrack_of else \
                ("voice", "a separate sound")
        else:
            videos += 1
            if videos > 1:
                s.role, s.role_why = "none", "only <Video 1> has a role"
                continue
            nodes = upstream(graph, s.link[0])
            guide = next((i for i in nodes if graph[i]["class_type"] in FACE_GUIDES), None)
            pasted = next((i for i in reversed(nodes) if "composite" in graph[i]["class_type"].lower()), None)
            answer = _ROLES.get(_role_key(graph, s, host))
            if answer:
                s.role, s.role_why = answer, "your earlier answer"
            elif guide is not None:
                s.role, s.role_why = LIP_GUIDE, f"a Face Guide draws on it ({title(graph, guide)}, node {guide})"
            else:
                s.role = UNKNOWN
                s.role_why = "the graph does not say whether a mouth is drawn on this video" + (
                    f"; something is pasted over it ({title(graph, pasted)}, node {pasted})" if pasted else "")


def _role_key(graph: dict, s: Socket, host: Host) -> str:
    return signature(graph, s.link, host, "role")[0]


def remember_role(cap: Capture, role: str) -> None:
    """The user said what <Video 1> is: the same video is not asked about again (until ComfyUI restarts)."""
    key = cap.target.get("role_key")
    if key and role in (LIP_GUIDE, SOURCE_PLATE):
        with _LOCK:
            _ROLES[key] = role
            while len(_ROLES) > 200:
                del _ROLES[next(iter(_ROLES))]
        for s in cap.sockets:
            if s.kind == "video":
                s.role, s.role_why = role, "your earlier answer"
                break


def role_of(cap: Capture) -> str:
    return next((s.role for s in cap.sockets if s.kind == "video"), "none")


# -- the target -----------------------------------------------------------------------------------------------------
def targets_of(graph: dict) -> list[dict]:
    out = []
    for i, n in graph.items():
        if n["class_type"] in TARGETS or n["class_type"] in UNSUPPORTED:
            out.append({"id": i, "class": n["class_type"], "title": title(graph, i),
                        "supported": n["class_type"] in TARGETS, "why": UNSUPPORTED.get(n["class_type"], "")})
    return out


def _prompt_of(graph: dict, node_id: str, host: Host) -> dict:
    """The current prompt text, and where to write a new one: the target's own box, or the node that feeds it."""
    node, key = graph[node_id], "prompt"
    value, linked = node["inputs"].get("prompt"), None
    if is_link(value) and value[0] in graph:
        node_id, node = value[0], graph[value[0]]
        linked = {"node_id": node_id, "class": node["class_type"], "title": title(graph, node_id),
                  "is_writer": node["class_type"] == WRITER, "input": None}
        texts = [k for k, v in node["inputs"].items() if isinstance(v, str)
                 and (host.input_options(node["class_type"], k).get("multiline") or k in ("text", "string", "value", "prompt"))]
        if len(texts) != 1 or linked["is_writer"]:
            return {"text": None, "linked_from": linked, "dynamic": False}
        key = linked["input"] = texts[0]
        value = node["inputs"][key]
    return {"text": value if isinstance(value, str) else None, "linked_from": linked,
            "dynamic": bool(host.input_options(node["class_type"], key).get("dynamicPrompts"))}


def _trigger_of(text: str | None) -> str:
    """'FaceSwap' from a prompt that starts with that line and an empty one."""
    m = re.match(r"\s*([^\n<>\[\]:.]{1,40})\n\s*\n", text or "")
    return m[1].strip() if m else ""


def _target(graph: dict, node_id: str, host: Host) -> dict:
    inputs = graph[node_id]["inputs"]
    size = {k: (int(inputs[k]) if isinstance(inputs.get(k), (int, float)) and not isinstance(inputs[k], bool) else None)
            for k in ("width", "height", "length")}
    prompt = _prompt_of(graph, node_id, host)
    loras = [n["inputs"]["lora_name"] for n in graph.values() if isinstance(n["inputs"].get("lora_name"), str)
             and n["inputs"].get("strength_model", 1) != 0]
    return {"id": node_id, "class": graph[node_id]["class_type"], "title": title(graph, node_id), **size, "prompt": prompt,
            "trigger_guess": _trigger_of(prompt["text"]), "loras": list(dict.fromkeys(loras))[:20]}


def _pick_target(graph: dict, target_id: Any, target_mode: Any) -> str:
    targets = targets_of(graph)
    found = next((t for t in targets if t["id"] == str(target_id)), None)
    if found is None:
        if target_mode in (2, 4):
            raise Problem("target_muted", f"Node {target_id} is {'muted' if target_mode == 2 else 'bypassed'}, so ComfyUI "
                          f"leaves it out. Switch it on, or pick another one.", str(target_id), "pick_target",
                          "Pick another node", targets=targets)
        raise Problem("target_missing", f"Node {target_id} is not an active Reference to Video or Image to Video node: it "
                      f"was deleted, muted or bypassed, or it is another kind of node.", str(target_id), "pick_target", "Pick a node",
                      targets=targets)
    if not found["supported"]:
        raise Problem("target_unsupported", found["why"], found["title"], "pick_target", "Pick another node",
                      targets=targets)
    return found["id"]


def _describe(graph: dict, node_id: str, video_samples: int, host: Host) -> tuple[dict, list[Socket], str]:
    """(target, sockets with their keys, key of the size)."""
    target = _target(graph, node_id, host)
    inputs = graph[node_id]["inputs"]
    sockets = _sockets(graph[node_id])
    length = signature(graph, inputs["length"], host)[0] if is_link(inputs.get("length")) else target["length"]
    for s in sockets:
        extra = [s.kind, s.every_image] + ([video_samples, length] if s.kind == "video" else [])
        s.key, s.maybe_stale = signature(graph, s.link, host, extra)
    size = [signature(graph, v, host)[0] if is_link(v) else v for v in (inputs.get(k) for k in ("width", "height", "length"))]
    return target, sockets, _hash(size)


def empty_target(node_id: str | None, kind: str) -> dict[str, Any]:
    """The target of a capture that belongs to no node."""
    return {"id": node_id, "class": kind, "title": "", "width": None, "height": None, "length": None,
            "prompt": {"text": None, "linked_from": None, "dynamic": False}, "trigger_guess": "", "loras": [],
            "suggested_mode": None}


def keep(cap: Capture) -> None:
    with _LOCK:
        _CAPTURES[cap.id] = cap
        _drop_old()


def _only_target(targets: list[dict]) -> str | None:
    """The node to take when the page names none: the one usable Reference to Video node; an Image to Video node only when
    there is no Reference to Video node of any kind."""
    usable = [t["id"] for t in targets if t["supported"] and t["class"] in REFERENCE_NODES]
    if not usable and all(t["supported"] for t in targets):
        usable = [t["id"] for t in targets]
    return usable[0] if len(usable) == 1 else None


def _without_target(graph: dict, video_samples: int, host: Host) -> dict[str, Any]:
    """A capture with no references, for a prompt box that no Reference to Video node uses (CLIP Text Encode, T2VA).
    Its size is only a start value: 124 frames is H3's own length for about 5 seconds."""
    target = {**empty_target(None, ""), "width": 1920, "height": 1080, "length": 124, "suggested_mode": "T2VA"}
    cap = Capture(secrets.token_hex(16), target, [], video_samples, target["length"])
    keep(cap)
    targets = targets_of(graph)
    return {"capture_id": cap.id, "targets": targets, **view(cap, host), "queue": None,
            "warnings": [t["why"] for t in targets][:1]}


def plan(graph: Any, target_id: Any = None, force: bool = False, video_samples: int = VIDEO_SAMPLES,
         target_mode: Any = None, host: Host | None = None, allow_no_target: bool = False) -> dict[str, Any]:
    """The reply of POST /capture/plan (without v and ok). allow_no_target: a graph without a usable Reference to Video
    node gives a capture without references instead of an error; a node asked for by id must still be there."""
    host = host or Host()
    graph = check_graph(graph, allow_no_target)
    if allow_no_target and target_id in (None, "") and not any(t["supported"] for t in targets_of(graph)):
        return _without_target(graph, max(2, min(24, int(video_samples))), host)
    if target_id in (None, ""):
        targets = targets_of(graph)
        target_id = _only_target(targets)
        if target_id is None:
            if not targets:
                raise Problem("target_missing", "The graph has no active MiniMax H3 Reference to Video node.", "",
                              "pick_target", "Pick a node", targets=[])
            if allow_no_target and not any(t["class"] in REFERENCE_NODES for t in targets):
                return _without_target(graph, max(2, min(24, int(video_samples))), host)     # the page offers no choice here
            return {"capture_id": None, "targets": targets, "target": None, "refs": [], "queue": None, "ready": False,
                    "warnings": []}
    node_id = _pick_target(graph, target_id, target_mode)
    require_known_nodes(graph, host)
    video_samples = max(2, min(24, int(video_samples)))
    target, sockets, size_key = _describe(graph, node_id, video_samples, host)
    target["suggested_mode"] = suggested_mode(target["class"], sockets)
    numbered(sockets)                                               # too many: say so before anything runs
    _roles(graph, sockets, host)
    first = next((s for s in sockets if s.kind == "video"), None)
    if first is not None:
        target["role_key"] = _role_key(graph, first, host)
    cap = Capture(secrets.token_hex(16), target, sockets, video_samples, target["length"], size_key)
    warnings = _warnings(graph, node_id, sockets)
    with _LOCK:
        _drop_old()
        old = list(_CAPTURES.values())
    for s in sockets:
        known = next((o for c in reversed(old) for o in c.sockets if o.key == s.key and o.items), None)
        if known is not None and not force:
            s.way, s.items = "last_run", [replace(r) for r in known.items]
            s.total_frames, s.used_frames = known.total_frames, known.used_frames
        elif s.kind == "image":
            _from_file(graph, s, host)
    if not cap.size_ready and not force:
        same = next((c for c in reversed(old) if c.size_key == size_key and c.size_ready), None)
        if same is not None:
            target.update({k: same.target[k] for k in ("width", "height", "length")})
            cap.length = target["length"]
    queue = _sinks(graph, node_id, cap, host, warnings)
    keep(cap)
    return {"capture_id": cap.id, "targets": targets_of(graph), **view(cap, host), "queue": queue, "warnings": warnings}


def _warnings(graph: dict, node_id: str, sockets: list[Socket]) -> list[str]:
    inputs, out = graph[node_id]["inputs"], []
    for s in sockets:
        key = s.name
        if s.keyframe and suggested_mode(graph[node_id]["class_type"], sockets) is None:    # references decide the mode
            out.append(f"{key} is a keyframe, not a numbered reference: the prompt model does not see it.")
    if any(s.name == "guide_video_0" for s in sockets):
        out.append("guide_video_0 reaches only H3's text encoder; it is numbered as the next <Video N>.")
    if any(s.every_image for s in sockets):
        out.append("image_batches is 'every image': the picture numbers are final only after preparing.")
    orphans = [n for n, v in inputs.items() if n.startswith("ref_video_audios.") and is_link(v)
               and n not in [s.name for s in sockets]]
    if any(s.kind == "image" and _exr_picture(graph[s.link[0]]) for s in sockets):
        out.append("An EXR picture is shown to the prompt model as it is stored (linear light), so it can look dark or "
                   "clipped to it. H3 gets the full picture.")
    out += [f"{n} has no video with the same number, so H3 does not use it." for n in orphans]
    return out


def _exr_picture(node: dict) -> bool:
    name = node["inputs"].get("image")
    return node["class_type"] == "LoadImage" and isinstance(name, str) and name.split(" [")[0].lower().endswith(".exr")


def _from_file(graph: dict, s: Socket, host: Host) -> None:
    """A picture straight from core's Load Image: read it here, nothing has to run."""
    node = graph[s.link[0]]
    name = node["inputs"].get("image")
    if node["class_type"] != "LoadImage" or s.link[1] != 0 or not isinstance(name, str):
        return
    path = host.file_of(name)
    if path is None:
        raise Problem("file_missing", f"The picture {name} of '{title(graph, s.link[0])}' (node {s.link[0]}) is not in "
                      f"ComfyUI's input folder.", name, "show_node", "Show the node", node_id=s.link[0])
    if not host.readable(path):
        return
    try:
        _fill_picture(s, host.load_image(name))
    except (OSError, ValueError, RuntimeError) as e:
        raise Problem("file_missing", f"The picture {name} could not be read ({type(e).__name__}).", name, "show_node",
                      "Show the node", node_id=s.link[0]) from None
    s.way = "file"


def _sinks(graph: dict, node_id: str, cap: Capture, host: Host, warnings: list[str]) -> dict | None:
    """Our Writer once per socket that is not ready, each with core's Preview as Text behind it, because ComfyUI starts
    only from output nodes. Linked numbers travel in three INT inputs the window job does not use otherwise."""
    waiting = [(n, s) for n, s in enumerate(cap.sockets) if not s.items]
    size: dict[str, list] = {}
    if not cap.size_ready:
        for key, carrier in (("width", "seed"), ("height", "max_tokens"), ("length", "context_tokens")):
            v = graph[node_id]["inputs"].get(key)
            if not is_link(v):
                continue
            if host.output_type(graph[v[0]]["class_type"], v[1]) not in ("INT", "*"):
                raise Problem("target_unsupported", f"{key} of '{cap.target['title']}' comes from "
                              f"'{title(graph, v[0])}' (node {v[0]}), which gives no whole number.", key, "show_node",
                              "Show the node", node_id=v[0])
            size[carrier] = v
    if not waiting and not size:
        return None
    base = {**host.writer_defaults(), "task": WINDOW_TASK}
    nodes: dict[str, dict] = {}
    socket_input = {"image": "images", "video": "video_frames", "audio": "audio"}
    jobs: list[tuple[str, dict]] = [(str(n), {socket_input[s.kind]: s.link, "video_samples": cap.video_samples,
                                              **({"context_tokens": size["context_tokens"]}
                                                 if s.kind == "video" and "context_tokens" in size else {})})
                                    for n, s in waiting]
    if size:
        jobs.append(("size", size))
    for n, extra in jobs:
        add_sink(nodes, cap.id, n, {**base, **extra})
    if any(i in graph for i in nodes):
        raise Problem("bad_request", "The graph already holds nodes of this window. Send graphToPrompt's own output.")
    cap.sinks = [i for i in nodes if i.endswith("_out")]
    return queue_of(nodes)


def add_sink(nodes: dict, item_id: str, n: str, inputs: dict) -> None:
    name = f"mmxw_{item_id[:8]}_{n}"
    nodes[name] = {"class_type": WRITER, "inputs": {**inputs, "window_job": f"w1:{item_id}:{n}"},
                   "_meta": {"title": "H3 Prompt Writer window"}}
    nodes[name + "_out"] = {"class_type": "PreviewAny", "inputs": {"source": [name, 2]},
                            "_meta": {"title": "H3 Prompt Writer window"}}


def queue_of(nodes: dict) -> dict:
    """number -1: ComfyUI's page then asks for the front of the queue, so the job runs right after the running render."""
    return {"nodes": nodes, "targets": [i for i in nodes if i.endswith("_out")], "number": -1}


# -- inside ComfyUI's queue -----------------------------------------------------------------------------------------
def parse_job(window_job: str) -> tuple[str, str]:
    m = _ID.match(str(window_job or "").strip())
    if not m:
        raise WriterError("The task 'window job' belongs to the H3 Prompt Writer window. Set task to 'write prompt'.")
    return m[1], m[2]


def _fill_picture(s: Socket, images: Any) -> None:
    batch = images.unsqueeze(0) if getattr(images, "ndim", 4) == 3 else images
    if int(batch.shape[0]) < 1:
        raise WriterError("the picture input is empty")
    s.items = media.collect_references(images=batch if s.every_image else batch[:1])


def receive(window_job: str, images: Any = None, video_frames: Any = None, audio: Any = None, video_samples: int = 6,
            width: int = 0, height: int = 0, length: int = 0) -> str:
    """The Writer node got the finished input of one socket. Returns a line for its report."""
    cid, n = parse_job(window_job)
    try:
        cap = get(cid)
    except Problem:
        raise WriterError("This prepared-references job is not known any more (ComfyUI was restarted). Prepare again in "
                          "the window.") from None
    if n == "size":
        linked = {"width": width, "height": height, "length": length}
        for key, v in linked.items():
            if cap.target[key] is None:
                cap.target[key] = int(v)
        return "size: {width} x {height}, {length} frames".format(**cap.target)
    s = cap.sockets[int(n)] if n.isdigit() and int(n) < len(cap.sockets) else None
    if s is None:
        raise WriterError(f"unknown window job {n}")
    try:
        if s.kind == "image":
            _fill_picture(s, _given(images, s))
        elif s.kind == "audio":
            s.items = media.collect_references(audio=_given(audio, s))
        else:
            frames = _given(video_frames, s)
            total = int(frames.shape[0])
            used = frames_used(total, cap.length if cap.length is not None else int(length))
            s.items = media.collect_references(video_frames=frames[:used], video_frames_fps=FPS,
                                               video_samples=int(video_samples))
            s.total_frames, s.used_frames = total, used
        s.way, s.error = "run", ""
    except WriterError as e:
        s.error = e.message
        return f"{s.name}: {e.message}"
    return f"{s.name}: prepared" + (f", frames 1-{s.used_frames} of {s.total_frames}" if s.kind == "video" else "")


def _given(value: Any, s: Socket) -> Any:
    if value is None:
        raise WriterError(f"{s.name} delivered nothing")
    return value


# -- what the window shows ------------------------------------------------------------------------------------------
def _jpeg_size(data: bytes) -> tuple[int, int]:
    import io
    from PIL import Image
    return Image.open(io.BytesIO(data)).size


def state_of(cap: Capture, host: Host) -> tuple[str, dict]:
    """(ready | waiting | running | failed | cancelled | not_queued, more keys for the reply)."""
    if cap.ready:
        return "ready", {}
    bad = next((s for s in cap.sockets if s.error and not s.keyframe), None)
    key = next((s for s in cap.sockets if s.error and s.keyframe), None)
    if bad is None and key is not None and not all(s.keyframe for s in cap.sockets) and cap.ready_for("Reference"):
        return "ready", {"keyframe_error": f"{key.name}: {key.error}"}      # the references alone decide the prompt
    bad = bad or key
    if bad is not None:
        return "failed", {"error": Problem("graph_failed", bad.error, bad.name, "prepare", "Prepare again").as_dict()}
    where, cap.prompt_id, before = locate(host, cap.sinks, cap.prompt_id)
    if where != "gone":
        return where, {"runs_after": before}
    how, message = ending(host, cap.prompt_id)
    if not how:
        return "not_queued", {}
    if how == "done":
        how, message = "failed", "ComfyUI finished without preparing every reference."
    code = "cancelled" if how == "cancelled" else "graph_failed"
    return how, {"error": Problem(code, message, "", "prepare", "Prepare again").as_dict()}


def view(cap: Capture, host: Host) -> dict[str, Any]:
    """target, refs and state, as GET /capture/{id} and POST /capture/plan send them."""
    t = {k: v for k, v in cap.target.items() if k != "role_key"}
    rows = [_row(cap, n, s, k, tag) for n, (s, k, tag) in enumerate(shown(cap.sockets))]
    first = next((s.items[0] for s in cap.sockets if s.kind == "video" and s.items and s.items[0].duration), None)
    length = t["length"]
    snapped = None if length is None else max(5, length) + (5 - max(5, length)) % 17
    t["seconds"] = None if snapped is None else round(snapped / FPS, 3)
    t["video_seconds"] = first.duration if first else None
    t["ratio"] = nearest_ratio(t["width"], t["height"])
    state, more = state_of(cap, host)
    plain = len(rows) - sum(s.keyframe for s in cap.sockets)
    return {"source": cap.source, "target": t, "refs": rows[:plain], "keyframes": rows[plain:], "ready": cap.ready,
            "ready_for": {"base": cap.ready_for("I2VA"), "reference": cap.ready_for("Reference")}, "state": state,
            "video_samples": cap.video_samples, **more}


def _row(cap: Capture, n: int, s: Socket, k: int, tag: str) -> dict[str, Any]:
    item = s.items[k] if s.items else None
    row: dict[str, Any] = {"n": n, "tag": tag, "tag_final": bool(s.items) or not s.every_image, "kind": s.kind,
                           "socket": s.name, "from": s.way, "ready": item is not None, "maybe_stale": s.maybe_stale,
                           "role": s.role, "role_why": s.role_why}
    if s.role == UNKNOWN:
        row["role_needed"] = True
    if item is not None:
        row["asset"] = f"/mmx/h3_writer/capture/{cap.id}/asset/{n}"
        row["bytes"] = len(item.data)
        if s.kind != "audio":
            row["width"], row["height"] = item.width, item.height
            row["sent_width"], row["sent_height"] = _jpeg_size(item.data)
        if s.kind != "image":
            row["seconds"] = item.duration
        if s.kind == "video":
            row.update(used_frames=s.used_frames, total_frames=s.total_frames, times=item.timestamps)
    return row


def refs_of(cap: Capture, mode_key: str = "") -> list[media.Reference]:
    """The references for service.write, named as the node names them when they are wired to it directly."""
    return [r for _, r in indexed_refs(cap, mode_key)]


def indexed_refs(cap: Capture, mode_key: str = "") -> list[tuple[int, media.Reference]]:
    """refs_of with the number of each one's asset. Keyframes are <Picture 1>, <Picture 2> of a base mode."""
    if not cap.ready_for(mode_key):
        raise Problem("capture_not_ready", "The references are not prepared yet.", "", "prepare", "Prepare references")
    chosen = [id(s) for s in used_sockets(cap.sockets, mode_key)]
    out: list[tuple[int, media.Reference]] = []
    pictures = 0
    for n, (s, k, tag) in enumerate(shown(cap.sockets)):
        if id(s) not in chosen:
            continue
        source = s.items[k].source if cap.source == FILES else "video_frames" if s.kind == "video" else "audio"
        if s.kind == "image":
            source, pictures = f"images[{pictures}]", pictures + 1
            tag = f"<Picture {pictures}>"                           # the same number for a reference, a new one for a keyframe
        elif s.soundtrack_of:
            video = next(t for v, _, t in numbered(cap.sockets) if v.name == s.soundtrack_of)
            source = f"audio track of {video}"
        out.append((n, replace(s.items[k], ref=tag, source=source, timestamps=list(s.items[k].timestamps), sent=False)))
    return out


def asset(cap: Capture, n: int) -> tuple[bytes, str]:
    items = shown(cap.sockets)
    if not 0 <= n < len(items) or not items[n][0].items:
        raise Problem("capture_not_ready", "This reference is not prepared yet.", "", "prepare", "Prepare references")
    s, k, _ = items[n]
    return s.items[k].data, s.items[k].mime


def require_fresh(cap: Capture, graph: Any, host: Host, mode_key: str = "") -> None:
    """The graph (or the picked files) still gives the references this mode uses; else say which one changed."""
    if cap.source == FILES:
        return _require_same_files(cap, host)
    if cap.target["id"] is None:
        return                                                      # nothing was taken from the graph
    graph = check_graph(graph)
    node_id = _pick_target(graph, cap.target["id"], None)
    _, now, size_key = _describe(graph, node_id, cap.video_samples, host)
    changed = ""
    was, now = used_sockets(cap.sockets, mode_key), used_sockets(now, mode_key)
    for old, new in zip(was, now):
        if (old.name, old.key) != (new.name, new.key):
            changed = next(tag for s, _, tag in shown(cap.sockets) if s is old)
            break
    if changed or len(now) != len(was) or size_key != cap.size_key:
        what = changed or ("the connected references" if len(now) != len(was) else "the size or length")
        raise Problem("capture_stale", f"The graph changed since the references were prepared: {what}.", changed, "prepare",
                      "Prepare again")


def _require_same_files(cap: Capture, host: Host) -> None:
    for f in cap.files:
        try:
            st = os.stat(host.picked_file(f["name"], f["subfolder"], f["type"], f["kind"]))
            same = (st.st_size, st.st_mtime_ns) == f["stamp"]
        except (Problem, OSError):
            same = False
        if not same:
            raise Problem("capture_stale", f"The file {f['shown']} changed since the references were prepared.", f["shown"],
                          "prepare", "Prepare again")
