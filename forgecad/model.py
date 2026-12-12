"""Load part files and build files. JSON stays the model."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from forgecad.quat import IDENTITY, as_unit

SIZE_TOL_MM = 0.01


@dataclass
class Material:
    name: str
    density: float


@dataclass
class Part:
    name: str
    shape: str
    size: tuple[float, float, float] | None
    material: Material
    path: Path | None = None


@dataclass
class Entry:
    name: str
    group: str
    x: float
    y: float
    z: float
    dx: float
    dy: float
    dz: float
    part: Part
    rotation: tuple[float, float, float, float] = IDENTITY
    color: str | None = None
    dynamic: bool = False

    @property
    def centre(self) -> tuple[float, float, float]:
        return (self.x + self.dx / 2.0, self.y + self.dy / 2.0, self.z + self.dz / 2.0)


@dataclass
class GroupStyle:
    label: str | None
    color: str


@dataclass
class Build:
    boxes: list[Entry]
    groups: dict[str, GroupStyle]
    title: str = ""
    note: str = ""
    part: str | None = None


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_part_path() -> Path:
    return repo_root() / "parts" / "firebrick.json"


def load_part(path: Path | str) -> Part:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a part object")
    size = tuple(float(v) for v in data["size"]) if "size" in data else None
    if size is not None and len(size) != 3:
        raise ValueError(f"{path} size must have three lengths")
    shape = data.get("shape", "box")
    if shape != "box":
        raise ValueError(f"{path} shape must be box, got {shape}")
    return Part(
        name=str(data.get("name", path.stem)),
        shape=shape,
        size=size,
        material=_material(data.get("material", {})),
        path=path,
    )


def _material(material) -> Material:
    if not isinstance(material, dict) or "density" not in material:
        raise ValueError("material needs a density")
    return Material(name=str(material.get("name", "")), density=float(material["density"]))


def load_build(path: Path | str, default_part: Path | str | None = None) -> Build:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"build file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a build object")
    base = load_build(_resolve_against(path.parent, data["include"]), default_part) if "include" in data else None
    if "boxes" not in data and base is None:
        raise ValueError(f"{path} has no boxes array")
    build_dir = path.parent
    top_part = data.get("part")
    cache: dict[str, Part] = {}

    def resolve(spec: str | None) -> Part:
        if spec:
            return _cached_part(_resolve_against(build_dir, spec), cache)
        if isinstance(top_part, str) and top_part:
            return _cached_part(_resolve_against(build_dir, top_part), cache)
        if default_part is not None:
            return _cached_part(Path(default_part), cache)
        raise ValueError(f"{path} entry has no part and no default part was given")

    boxes = list(base.boxes) if base else []
    seen = {e.name for e in boxes}
    for raw in data.get("boxes", []):
        entry = _load_entry(raw, resolve)
        if entry.name in seen:
            raise ValueError(f"duplicate name {entry.name}")
        seen.add(entry.name)
        boxes.append(entry)
    groups = dict(base.groups) if base else {}
    for key, raw in data.get("groups", {}).items():
        raw = raw or {}
        groups[key] = GroupStyle(label=raw.get("label"), color=raw.get("color", "#e9b48a"))
    return Build(
        boxes=boxes,
        groups=groups,
        title=str(data["title"]) if "title" in data else (base.title if base else ""),
        note=str(data["note"]) if "note" in data else (base.note if base else ""),
        part=top_part if isinstance(top_part, str) else (base.part if base else None),
    )


def _load_entry(raw: dict, resolve) -> Entry:
    size = (float(raw["dx"]), float(raw["dy"]), float(raw["dz"]))
    if min(size) <= 0.0:
        raise ValueError(f"Part {raw.get('name', '?')} size must be positive")
    part_spec = raw.get("part")
    part = resolve(part_spec if isinstance(part_spec, str) else None)
    if part.size is None:
        raise ValueError(f"Part {part.name} has no size")
    if not _is_permutation(size, part.size, SIZE_TOL_MM):
        sx, sy, sz = part.size
        raise ValueError(
            f"Part {raw.get('name', '?')} size "
            f"{size[0]:g} x {size[1]:g} x {size[2]:g} mm is not a permutation of "
            f"{part.name} {sx:g} x {sy:g} x {sz:g} mm"
        )
    rotation = as_unit(raw["rotation"]) if "rotation" in raw else IDENTITY
    return Entry(
        name=str(raw["name"]),
        group=str(raw.get("group", "")),
        x=float(raw["x"]),
        y=float(raw["y"]),
        z=float(raw["z"]),
        dx=size[0],
        dy=size[1],
        dz=size[2],
        part=part,
        rotation=rotation,
        color=raw.get("color"),
        dynamic=bool(raw.get("dynamic", False)),
    )


def _is_permutation(size, part_size, tol: float) -> bool:
    return all(abs(a - b) <= tol for a, b in zip(sorted(size), sorted(part_size)))


def _resolve_against(base: Path, spec: str) -> Path:
    path = Path(spec)
    if path.is_absolute():
        return path
    return base / path


def _cached_part(path: Path, cache: dict[str, Part]) -> Part:
    key = str(path.resolve()) if path.exists() else str(path)
    if key not in cache:
        cache[key] = load_part(path)
    return cache[key]
