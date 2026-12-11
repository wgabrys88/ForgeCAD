"""Simulations. Each run reads a build and writes out/<build>/<sim>/ with a result build
(state filled in, part paths relative to the result folder) and report.txt."""

from __future__ import annotations

import os
from pathlib import Path

from forgecad.model import save_build


def out_dir(build, sim: str) -> Path:
    folder = Path("out") / build.source_path.stem / sim
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_result(build, folder: Path) -> Path:
    path = folder / build.source_path.name
    base = build.source_path.parent
    for entry in build.boxes:
        if entry.part_ref:
            entry.part_ref = _rel(base / entry.part_ref, folder)
    if build.part:
        build.part = _rel(base / build.part, folder)
    build.source_path = path
    save_build(build, path)
    return path


def _rel(target: Path, folder: Path) -> str:
    return Path(os.path.relpath(target.resolve(), folder.resolve())).as_posix()
