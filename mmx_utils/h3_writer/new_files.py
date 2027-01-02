"""New files of the writer window (ours): output/h3_writer/<source>_<what>_00001.<ext>. Never over an existing file, and
never half-written under the final name."""

from __future__ import annotations

import os
import re
import secrets
from contextlib import contextmanager
from typing import Iterator

from .problems import Problem

SUBFOLDER = "h3_writer"
LOADERS = {"image": ("LoadImage", "image"), "video": ("LoadVideo", "file"), "audio": ("LoadAudio", "audio")}


def folder() -> str:
    import folder_paths
    base = folder_paths.get_output_directory()
    path = os.path.join(base, SUBFOLDER)
    os.makedirs(path, exist_ok=True)
    if not folder_paths.is_within_directory(base, os.path.realpath(path)):
        raise Problem("file_not_allowed", f"The folder {SUBFOLDER} in ComfyUI's output folder leads to another place. Remove "
                      "that link, then try again.", SUBFOLDER)
    return path


class New:
    """One file to be: write to .part, then it gets its name."""

    def __init__(self, source: str, what: str, ext: str):
        stem = re.sub(r"[^\w.-]+", "_", os.path.splitext(os.path.basename(source.replace("\\", "/")))[0]).strip("._")[:60]
        self.folder, self.stem, self.ext = folder(), f"{stem or 'file'}_{what}", ext
        self.part = os.path.join(self.folder, f".{secrets.token_hex(8)}.part{ext}")
        self.name = ""

    def publish(self) -> None:
        for n in range(1, 100000):
            name = f"{self.stem}_{n:05d}{self.ext}"
            path = os.path.join(self.folder, name)
            try:
                with open(path, "xb"):                  # the name is ours from here on, whoever else asks for it
                    pass
            except FileExistsError:
                continue
            try:
                os.replace(self.part, path)
            except BaseException:
                os.unlink(path)
                raise
            self.name = name
            return
        raise Problem("internal", f"There are too many files named {self.stem} in {SUBFOLDER}. Remove some, then try again.")

    def result(self, kind: str, info: dict, notes: list[str], **more) -> dict:
        node, key = LOADERS[kind]
        return {"file": {"kind": kind, "name": self.name, "subfolder": SUBFOLDER, "type": "output"},
                "value": f"{SUBFOLDER}/{self.name} [output]", "loader": {"class": node, "input": key}, "info": info,
                "notes": notes, **more}


@contextmanager
def new_file(source: str, what: str, ext: str) -> Iterator[New]:
    """The body writes ``new.part``; without an error it then becomes the file ``new.name``."""
    new = New(source, what, ext)
    try:
        yield new
        new.publish()
    finally:
        if os.path.exists(new.part):
            os.unlink(new.part)
