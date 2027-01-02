"""What the writer window needs from the running ComfyUI (ours): node classes, files, the queue, live messages.

Everything ComfyUI-specific is behind this class, so the planner and the jobs can be tested with a plain stand-in. All
imports are inside the methods: this module costs nothing at start.
"""

from __future__ import annotations

import copy
import os
import re
from typing import Any, Callable, Iterable

from .problems import Problem

WRITER = "MiniMaxH3_H3PromptWriter"


class Host:
    # -- node classes -----------------------------------------------------------------------------------------------
    def node_class(self, name: str) -> Any:
        import nodes
        return nodes.NODE_CLASS_MAPPINGS.get(name)

    def missing(self, graph: dict[str, dict]) -> list[str]:
        """Node ids whose type this ComfyUI does not have. Names that ComfyUI replaces on its own do not count."""
        lost = [i for i, n in graph.items() if self.node_class(n["class_type"]) is None]
        if not lost:
            return []
        trial = copy.deepcopy(graph)
        try:
            from server import PromptServer
            from mmx_utils.legacy_ids import migrate_api_prompt
            migrate_api_prompt(trial)
            PromptServer.instance.node_replace_manager.apply_replacements(trial)
        except Exception:  # noqa: BLE001 - an older core has no replacement table: the names stay missing
            pass
        return [i for i in lost if self.node_class(trial[i]["class_type"]) is None]

    def output_type(self, name: str, slot: int) -> str:
        try:
            return str(self.node_class(name).RETURN_TYPES[slot])
        except Exception:  # noqa: BLE001 - unknown node or slot
            return ""

    def input_options(self, name: str, key: str) -> dict:
        """The options of one input (multiline, dynamicPrompts ...), {} when unknown."""
        try:
            types = self.node_class(name).INPUT_TYPES()
            spec = {**types.get("optional", {}), **types.get("required", {})}[key]
            return dict(spec[1]) if len(spec) > 1 else {}
        except Exception:  # noqa: BLE001
            return {}

    def reads_outside(self, name: str) -> bool:
        """The node has its own "did I change" test, so its result can change while its inputs stay the same."""
        c = self.node_class(name)
        if c is None:
            return False
        return hasattr(c, "IS_CHANGED") or "fingerprint_inputs" in {k for b in getattr(c, "__mro__", ())[:-1]
                                                                    if b.__module__.split(".")[0] != "comfy_api"
                                                                    for k in vars(b)}

    def writer_defaults(self) -> dict[str, Any]:
        """The Writer's required inputs with their defaults: ComfyUI refuses a node that leaves one out."""
        out = {}
        for key, spec in self.node_class(WRITER).INPUT_TYPES().get("required", {}).items():
            opts = spec[1] if len(spec) > 1 else {}
            out[key] = opts.get("default", spec[0][0] if isinstance(spec[0], (list, tuple)) and spec[0] else "")
        return out

    # -- files ------------------------------------------------------------------------------------------------------
    def file_of(self, value: str) -> str | None:
        """The file or folder an input value names: inside ComfyUI's folders or as a full path. Never a network path,
        because only looking at one makes Windows log in to that machine (\\\\host\\share, \\??\\UNC\\host\\share)."""
        if not value or len(value) > 1024 or "\n" in value or value[:2].replace("\\", "/") in ("//", "/?"):
            return None
        if os.path.isabs(value):
            return value if os.path.exists(value) else None
        try:
            import folder_paths
            path = folder_paths.get_annotated_filepath(value)
        except Exception:  # noqa: BLE001 - not a file name
            return None
        return path if path and os.path.isfile(path) else None

    def readable(self, path: str) -> bool:
        from mmx_vendor.c2c_core.media_roots import check_route_path
        return check_route_path(path) is None

    def load_image(self, name: str) -> Any:
        """ComfyUI's own Load Image, so the picture is the one the graph gets."""
        import nodes
        return nodes.LoadImage().load_image(name)[0]

    def picked_file(self, name: str, subfolder: str, folder: str, kind: str) -> str:
        """The path of a file picked in the window: inside ComfyUI's input, output or temp folder, of this kind (image,
        video, audio). The path is for reading only and is never shown. Everything that could name another place is
        refused before the disk is asked, because only looking at a network path makes Windows log in to that machine."""
        import folder_paths
        last = re.split(r"[\\/]", name)[-1][:120]
        for part in (name, subfolder):
            if (len(part) > 1024 or re.search(r"[\x00-\x1f:]", part) or part[:1] in ("/", "\\")
                    or ".." in re.split(r"[\\/]", part)):
                raise _not_allowed(f"{last!r} is not a file name inside ComfyUI's folders.", last)
        base = folder_paths.get_directory_by_type(folder) if folder in ("input", "output", "temp") else None
        if base is None or not last.strip():
            raise _not_allowed("A file is picked from ComfyUI's input, output or temp folder.", last)
        shown = "/".join(filter(None, (subfolder.replace("\\", "/").strip("/"), name)))[:200]
        path = os.path.realpath(os.path.join(base, subfolder, name))
        if not folder_paths.is_within_directory(base, path):
            raise _not_allowed(f"{shown} leads out of ComfyUI's folders.", shown)
        if not folder_paths.filter_files_content_types([name], ["audio", "video"] if kind == "audio" else [kind]):
            raise _not_allowed("This kind of file cannot be picked here. Load it with a Load Video or Load EXR node and use "
                               "Pull from workflow.", shown)
        if not os.path.isfile(path):
            raise Problem("file_missing", f"{shown} is not in ComfyUI's {folder} folder.", shown, "pick_file",
                          "Pick another file")
        return path

    def writer_folder(self) -> str | None:
        """Where the window keeps versions, drafts and presets: a part of ComfyUI's user folder that its web page cannot read.
        None without a running ComfyUI, so a test or a tool never writes there."""
        try:
            import folder_paths
            from server import PromptServer
            PromptServer.instance.prompt_queue  # noqa: B018
            own = getattr(folder_paths, "get_system_user_directory", None)
            return own("mmx_h3_writer") if own else os.path.join(folder_paths.get_user_directory(), "__mmx_h3_writer")
        except Exception:  # noqa: BLE001 - no server
            return None

    # -- the server ------------------------------------------------------------------------------------------------
    def listen_names(self) -> list[str]:
        """The names or addresses ComfyUI was told to listen on (--listen)."""
        try:
            from comfy.cli_args import args
            return [a.strip() for a in str(args.listen or "").split(",") if a.strip()]
        except Exception:  # noqa: BLE001 - no ComfyUI (tests, tools)
            return []

    def supports_partial_execution(self) -> bool:
        """Can this ComfyUI run only the outputs it is asked for? An older one would run the whole graph instead."""
        try:
            import inspect
            import sys
            return "partial_execution_list" in inspect.signature(sys.modules["execution"].validate_prompt).parameters
        except Exception:  # noqa: BLE001 - no ComfyUI, or a shape nobody knows: then it is not promised
            return False

    # -- queue ------------------------------------------------------------------------------------------------------
    def _queue(self) -> Any:
        try:
            from server import PromptServer
            return PromptServer.instance.prompt_queue
        except Exception:  # noqa: BLE001 - no server (tests, tools)
            return None

    def queue_items(self) -> tuple[list, list]:
        """(running, waiting) queue entries: (number, prompt id, graph, extra, outputs to run, ...)."""
        q = self._queue()
        if q is None:
            return [], []
        running, waiting = q.get_current_queue_volatile() if hasattr(q, "get_current_queue_volatile") else \
            q.get_current_queue()
        return list(running), sorted(waiting, key=lambda item: item[0])

    def history(self, prompt_id: str) -> dict | None:
        q = self._queue()
        return (q.get_history(prompt_id=prompt_id).get(prompt_id) if q is not None else None)

    def remove_waiting(self, prompt_id: str, ours: Callable[[Any], bool]) -> bool:
        """Both tests count: a client chooses its prompt id, so a render can carry the same one."""
        q = self._queue()
        return bool(q is not None and q.delete_queue_item(lambda item: item[1] == prompt_id and ours(item)))

    def interrupt(self, prompt_id: str) -> bool:
        """Stop this prompt if it is the running one. The test and the signal share the queue's lock, so the signal can
        never reach the render that starts next."""
        q = self._queue()
        if q is None:
            return False
        if hasattr(q, "interrupt_if_running"):
            return bool(q.interrupt_if_running(prompt_id))
        import nodes
        with q.mutex:
            for item in q.currently_running.values():
                if item[1] == prompt_id:
                    nodes.interrupt_processing()
                    return True
        return False

    def stop_exception(self) -> BaseException:
        try:
            import comfy.model_management as mm
            return mm.InterruptProcessingException()
        except Exception:  # noqa: BLE001
            return KeyboardInterrupt()

    def client(self) -> str | None:
        """The browser page that queued the running prompt."""
        try:
            from server import PromptServer
            return PromptServer.instance.client_id
        except Exception:  # noqa: BLE001
            return None

    def send(self, event: str, data: dict, client: str | None) -> None:
        if not client:                      # without an address ComfyUI would send it to every open page
            return
        try:
            from server import PromptServer
            PromptServer.instance.send_sync(event, data, client)
        except Exception:  # noqa: BLE001 - live text is an extra; the job goes on
            pass


HOST = Host()


def _not_allowed(message: str, item: str) -> Problem:
    return Problem("file_not_allowed", message, item, "pick_file", "Pick another file")


# -- finding our own prompts in the queue ---------------------------------------------------------------------------
def is_ours(item: Any, outputs: set[str]) -> bool:
    """Only a prompt that runs nothing but our nodes. A render that merely contains them is never touched."""
    try:
        return bool(item[4]) and set(item[4]) <= outputs
    except (IndexError, TypeError):
        return False


def locate(host: Host, outputs: Iterable[str], prompt_id: str | None) -> tuple[str, str | None, int]:
    """(running | waiting | gone, prompt id, how many prompts run before it)."""
    outputs = set(outputs)
    running, waiting = host.queue_items()
    for item in running:
        if is_ours(item, outputs):
            return "running", item[1], 0
    for n, item in enumerate(waiting):
        if is_ours(item, outputs):
            return "waiting", item[1], len(running) + n
    return "gone", prompt_id, 0


def ending(host: Host, prompt_id: str | None) -> tuple[str, str]:
    """How a prompt that left the queue ended: ("failed" | "cancelled" | "done" | "", message)."""
    entry = host.history(prompt_id) if prompt_id else None
    if entry is None:
        return ("cancelled", "It was removed from ComfyUI's queue.") if prompt_id else ("", "")
    status = entry.get("status") or {}
    for name, data in status.get("messages") or []:
        if name == "execution_error":
            return "failed", (f"{data.get('node_type', 'A node')} (node {data.get('node_id', '?')}) stopped with: "
                              f"{str(data.get('exception_message') or '').strip()[:500]}")
        if name == "execution_interrupted":
            return "cancelled", "It was stopped."
    return ("failed", "ComfyUI could not run it; see its log.") if status.get("status_str") == "error" else ("done", "")
