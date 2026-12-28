"""H3 Director (all jobs): one node, the job picks which Director runs (L7.153, owner D0.48).

The four Directors do different work (a project plan, one conditioning for your own sampler, a whole rendered video), so
nothing is merged or rewritten: each job SHOWS that Director's own inputs (taken from its schema, never copied by hand)
and EXPANDS into that Director. The result is the old node's result, and a fix in the old node is a fix here.
"project plan" calls its Director directly instead: it loads no model, and ComfyUI spreads a list output (chunks) of an
expanded node over the following outputs (execution.py, pending_subgraph_results; seen on 0.39).

Every other input is passed on as it stands (a wire stays a wire), so nothing upstream loads unless the chosen Director asks
for it: the timeline job still reads only the one ~21 GB checkpoint it needs.
"""
from __future__ import annotations

import copy
import math
from typing import Any

from comfy_api.latest import io

NODE_ID = "MiniMaxH3_DirectorUnified"
JOB = "job"

#: job -> old node id. The keys are saved in workflows: never rename one.
JOBS = {
    "project plan": "NGH3Director",
    "timeline to sampler": "MiniMaxH3_Director",
    "finished video": "NGDirectorStudio",
    "finished video (all-in-one)": "MiniMaxH3_DirectorAllInOne",
}

#: job -> this node's output name for each of the old node's outputs, in the old order (also the slot map for old saves)
OUTPUTS_OF = {
    "project plan": ("result", "chunks"),
    "timeline to sampler": ("model", "positive", "latent", "audio", "fps", "width", "height", "length", "prompt",
                            "retake_info"),
    "finished video": ("video", "images", "audio", "render_warnings", "plan", "plan_warnings"),
    "finished video (all-in-one)": ("images", "audio", "prompt"),
}

#: combos the old node itself accepts with a file that is not installed (NGH3Director.validate_inputs)
_UNCHECKED = {"turbo_lora_fl2va", "turbo_lora_ref2va"}


#: jobs that run in this node (see the module text); the others expand
DIRECT = {"project plan"}


def _output_list():
    from .ng.nodes.director_node import NGChunk
    from .ng.nodes.product_director_node import NGResult
    s = io.String.Output
    return [
        io.Video.Output("video", tooltip="finished video: the rendered video with its sound."),
        io.Image.Output("images", tooltip="finished video, all-in-one: the rendered frames."),
        io.Audio.Output("audio", tooltip="finished video, all-in-one: the sound. timeline to sampler: the timeline's own audio, mixed."),
        io.Model.Output("model", tooltip="timeline to sampler: the H3 model with the sigma shift set."),
        io.Conditioning.Output("positive", tooltip="timeline to sampler: the storyboard conditioning."),
        io.Latent.Output("latent", tooltip="timeline to sampler: the joint video + audio latent to sample."),
        io.Float.Output("fps", tooltip="timeline to sampler: frames per second."),
        io.Int.Output("width", tooltip="timeline to sampler: video width."),
        io.Int.Output("height", tooltip="timeline to sampler: video height."),
        io.Int.Output("length", tooltip="timeline to sampler: frame count."),
        s("prompt", tooltip="timeline to sampler, all-in-one: the prompt that was sent to H3."),
        s("retake_info", tooltip="timeline to sampler: for H3 Retake Stitch."),
        s("render_warnings", tooltip="finished video: what went wrong in single parts, if anything."),
        s("plan", tooltip="finished video: the plan in words."),
        s("plan_warnings", tooltip="finished video: planning warnings."),
        NGResult.Output("result", tooltip="project plan: connect to H3 Director Output or H3 Render Sequence."),
        NGChunk.Output("chunks", is_output_list=True, tooltip="project plan: one job per render part, for a loop."),
    ]


def _shown(inp):
    """The old node's input as this node shows it. A seed goes without its "control after generate" row: the front end
    (1.59) leaves that row behind at every job switch, one more each time. The seed stays fixed, the old default."""
    if isinstance(inp, io.Int.Input) and inp.id == "seed":
        inp = copy.copy(inp)
        inp.control_after_generate = False
    return inp


def _passed_on(inp):
    """The old node's input, unchanged except that a wire is handed over as a wire and nothing upstream runs early."""
    if isinstance(inp, io.Autogrow.Input):
        return inp                       # NGDirectorStudio's contexts already hand over raw wires
    inp = copy.copy(inp)
    inp.rawLink, inp.lazy = True, True
    return inp


def _is_link(v: Any) -> bool:
    return isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], (int, float))


def make(classes: dict[str, type]):
    """The node class over the old Directors that loaded (``classes``: old node id -> class); None when none did."""
    jobs = {job: classes[old] for job, old in JOBS.items() if old in classes}
    if not jobs:
        return None
    output_ids = [o.id for o in _output_list()]       # not from the schema in execute: ComfyUI locks the class there
    inputs_of = {job: [_shown(i) if job in DIRECT else _passed_on(_shown(i)) for i in cls.define_schema().inputs]
                 for job, cls in jobs.items()}

    class MiniMaxH3DirectorUnified(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id=NODE_ID, display_name="H3 Director (all jobs)", category="MiniMax H3/Director",
                description=("One Director for every H3 job. project plan: idea, scenes and contexts for H3 Director "
                             "Output / H3 Render Sequence. timeline to sampler: a storyboard as conditioning + latent "
                             "for your own sampler. finished video: plans and renders the whole project. finished "
                             "video (all-in-one): renders in chunks that continue each other. Only the chosen job's "
                             "inputs are shown; each job runs that Director exactly as its own node does."),
                inputs=[io.DynamicCombo.Input(
                    JOB, tooltip="What this node does. It also decides which outputs carry something.",
                    options=[io.DynamicCombo.Option(job, inputs) for job, inputs in inputs_of.items()])],
                outputs=_output_list(), enable_expand=True,
                # until the old Directors' saved workflows convert into it on load (front end)
                is_experimental=True)

        @classmethod
        def validate_inputs(cls, **kwargs):
            """ComfyUI's own list and range checks, made here because the turbo LoRA lists must not be checked: a
            project that uses no turbo LoRA was refused when the saved file was not installed (NGH3Director)."""
            job = kwargs.get(JOB) or {}
            for inp in inputs_of.get(job.get(JOB), ()):
                v = job.get(inp.id)
                if v is None or isinstance(v, (dict, list)) or inp.id in _UNCHECKED:
                    continue
                if isinstance(inp, io.Combo.Input):
                    if inp.options is not None and v not in inp.options:
                        return f"{inp.id}: {v!r} is not in the list. Pick one of: {', '.join(map(str, inp.options[:12]))}"
                elif isinstance(inp, (io.Int.Input, io.Float.Input)):
                    if not math.isfinite(v):
                        return f"{inp.id}: {v} is not a number."
                    if inp.min is not None and v < inp.min:
                        return f"{inp.id}: {v} is below the minimum {inp.min}."
                    if inp.max is not None and v > inp.max:
                        return f"{inp.id}: {v} is above the maximum {inp.max}."
            return True

        @classmethod
        def fingerprint_inputs(cls, **kwargs):
            """The old node's own "did a file change on disk" check; it runs inside, so it must reach this node's key."""
            job = dict(kwargs.get(JOB) or {})
            name = job.pop(JOB, None)
            old = jobs.get(name)
            if old is None or "fingerprint_inputs" not in vars(old):
                return name
            return [name, old.fingerprint_inputs(**{k: v for k, v in job.items() if v is not None and not _is_link(v)})]

        @classmethod
        def execute(cls, **kwargs):
            from comfy_execution.graph_utils import GraphBuilder
            values = {k: v for k, v in kwargs[JOB].items() if v is not None}     # empty stays absent, as on the old node
            job = values.pop(JOB)
            if job not in jobs:
                raise ValueError(f"H3 Director: the job {job!r} is not available here. Pick one of: {', '.join(jobs)}.")
            if job in DIRECT:
                made = dict(zip(OUTPUTS_OF[job], jobs[job].execute(**values).result))
                return io.NodeOutput(*cls._fill(job, made))
            passed = {}
            for name, v in values.items():
                if isinstance(v, dict):          # contexts: one socket per wire, "contexts.context_0"
                    passed.update({f"{name}.{k}": x for k, x in v.items() if x is not None})
                else:
                    passed[name] = v
            graph = GraphBuilder()
            node = graph.node(JOBS[job], "director", **passed)
            made = {out: node.out(i) for i, out in enumerate(OUTPUTS_OF[job])}
            return io.NodeOutput(*cls._fill(job, made), expand=graph.finalize())

        @classmethod
        def _fill(cls, job, made):
            """Every output in order; one that belongs to another job stops only what is wired to it, and says why."""
            from comfy_execution.graph_utils import ExecutionBlocker
            result = []
            for out in output_ids:
                if out in made:
                    result.append(made[out])
                    continue
                having = " or ".join(f"'{j}'" for j in jobs if out in OUTPUTS_OF[j])
                result.append(ExecutionBlocker(f"H3 Director: the output '{out}' is empty in the job '{job}'. Set job to "
                                               f"{having or 'another job'}, or disconnect it."))
            return result

    return MiniMaxH3DirectorUnified


def unified_nodes(nodes: list) -> list:
    """[the node] over the Directors in ``nodes``, or []."""
    wanted = set(JOBS.values())
    found = {}
    for cls in nodes:
        node_id = cls.define_schema().node_id
        if node_id in wanted:
            found[node_id] = cls
    node = make(found)
    return [node] if node is not None else []
