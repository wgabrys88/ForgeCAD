"""Load and save part files and build files. JSON stays the model."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from forgecad.quat import IDENTITY, as_unit, is_identity
from forgecad.shapes import get_shape
from forgecad.vec import centre as box_centre

SIZE_TOL_MM = 0.01

_PART_KEYS = {"name", "shape", "size", "material"}
_MATERIAL_KEYS = {"name", "density"}
_ENTRY_KEYS = {
    "name",
    "group",
    "x",
    "y",
    "z",
    "dx",
    "dy",
    "dz",
    "label_at",
    "phantom",
    "part",
    "state",
    "props",
    "rotation",
    "color",
    "edge",
}
_BUILD_KEYS = {"title", "note", "boxes", "groups", "part"}


@dataclass
class Material:
    name: str
    density: float
    extra: dict = field(default_factory=dict)


@dataclass
class Part:
    name: str
    shape: str
    size: tuple[float, float, float] | None
    material: Material
    extra: dict = field(default_factory=dict)
    path: Path | None = None
    material_ref: str | None = None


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
    label_at: str | None = None
    phantom: bool = False
    state: dict = field(default_factory=dict)
    props: dict = field(default_factory=dict)
    rotation: tuple[float, float, float, float] = IDENTITY
    part_ref: str | None = None
    color: str | None = None
    edge: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def centre(self) -> tuple[float, float, float]:
        return box_centre(self)


@dataclass
class GroupStyle:
    label: str | None
    color: str
    edge: str
    extra: dict = field(default_factory=dict)


@dataclass
class Build:
    boxes: list[Entry]
    groups: dict[str, GroupStyle]
    title: str = ""
    note: str = ""
    part: str | None = None
    extra: dict = field(default_factory=dict)
    source_path: Path | None = None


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
    material = data.get("material", {})
    material_ref = material if isinstance(material, str) else None
    material = resolve_material(path.parent, material)
    shape = data.get("shape", "box")
    get_shape(shape)
    return Part(
        name=str(data.get("name", path.stem)),
        shape=shape,
        size=size,  # type: ignore[arg-type]
        material=Material(
            name=str(material.get("name", "")),
            density=float(material["density"]),
            extra={k: v for k, v in material.items() if k not in _MATERIAL_KEYS},
        ),
        extra={k: v for k, v in data.items() if k not in _PART_KEYS},
        path=path,
        material_ref=material_ref,
    )


def load_materials(folder: Path) -> dict:
    return json.loads((folder / "materials.json").read_text(encoding="utf-8"))


def resolve_material(folder: Path, material) -> dict:
    """The one place where material units are converted: a string key into
    materials.json (SI, rho kg/m3) becomes {name, density kg/mm3, ...SI values}.
    An object material keeps its density and gains SI values from a matching alias."""
    if isinstance(material, str):
        data = dict(load_materials(folder)[material])
        return {"name": material, "density": data["rho"] * 1e-9, **data}
    if not isinstance(material, dict) or "density" not in material:
        raise ValueError("material needs a density")
    library = folder / "materials.json"
    if library.is_file():
        for key, data in load_materials(folder).items():
            if material.get("name") in data.get("aliases", []):
                return {**data, **material, "key": key}
    return material


def save_part(part: Part, path: Path | str) -> None:
    path = Path(path)
    material = part.material_ref or {"name": part.material.name, "density": part.material.density, **part.material.extra}
    payload = {
        "name": part.name,
        "shape": part.shape,
        "material": material,
    }
    if part.size is not None:
        payload["size"] = [_num(v) for v in part.size]
    payload.update(part.extra)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_build(path: Path | str, default_part: Path | str | None = None) -> Build:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"build file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "boxes" not in data:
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

    boxes = []
    seen = set()
    for raw in data["boxes"]:
        entry = _load_entry(raw, resolve)
        if entry.name in seen:
            raise ValueError(f"duplicate name {entry.name}")
        seen.add(entry.name)
        boxes.append(entry)
    groups = {}
    for key, raw in data.get("groups", {}).items():
        raw = raw or {}
        groups[key] = GroupStyle(
            label=raw.get("label"),
            color=raw.get("color", "#e9b48a"),
            edge=raw.get("edge", "#000000"),
            extra={k: v for k, v in raw.items() if k not in {"label", "color", "edge"}},
        )
    return Build(
        boxes=boxes,
        groups=groups,
        title=str(data.get("title", "")),
        note=str(data.get("note", "")),
        part=top_part if isinstance(top_part, str) else None,
        extra={k: v for k, v in data.items() if k not in _BUILD_KEYS},
        source_path=path,
    )


def save_build(build: Build, path: Path | str) -> None:
    path = Path(path)
    payload: dict = {}
    if build.title:
        payload["title"] = build.title
    if build.note:
        payload["note"] = build.note
    if build.part:
        payload["part"] = build.part
    payload.update(build.extra)
    payload["boxes"] = [_dump_entry(entry) for entry in build.boxes]
    payload["groups"] = {
        key: _dump_group(style) for key, style in build.groups.items()
    }
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def _load_entry(raw: dict, resolve) -> Entry:
    size = (float(raw["dx"]), float(raw["dy"]), float(raw["dz"]))
    if min(size) <= 0.0:
        raise ValueError(f"Part {raw.get('name', '?')} size must be positive")
    part_ref = raw.get("part")
    part = resolve(part_ref if isinstance(part_ref, str) else None)
    props = raw.get("props", {})
    shape = get_shape(part.shape)
    if hasattr(shape, "check_size"):
        shape.check_size(raw.get("name", "?"), size, part, props)
    elif not _is_permutation(size, part.size, SIZE_TOL_MM):
        sx, sy, sz = part.size
        raise ValueError(
            f"Part {raw.get('name', '?')} size "
            f"{size[0]:g} x {size[1]:g} x {size[2]:g} mm is not a permutation of "
            f"{part.name} {sx:g} x {sy:g} x {sz:g} mm"
        )
    rotation = as_unit(raw["rotation"]) if "rotation" in raw else IDENTITY
    state = raw.get("state", {})
    if state is None:
        state = {}
    if not isinstance(state, dict):
        raise ValueError(f"Part {raw.get('name', '?')} state must be an object")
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
        label_at=raw.get("label_at"),
        phantom=bool(raw.get("phantom", False)),
        state=dict(state),
        props=dict(props),
        rotation=rotation,
        part_ref=part_ref if isinstance(part_ref, str) else None,
        color=raw.get("color"),
        edge=raw.get("edge"),
        extra={k: v for k, v in raw.items() if k not in _ENTRY_KEYS},
    )


def _dump_entry(entry: Entry) -> dict:
    raw = {
        "name": entry.name,
        "x": _num(entry.x),
        "y": _num(entry.y),
        "z": _num(entry.z),
        "dx": _num(entry.dx),
        "dy": _num(entry.dy),
        "dz": _num(entry.dz),
    }
    if entry.label_at is not None:
        raw["label_at"] = entry.label_at
    raw["group"] = entry.group
    if entry.phantom:
        raw["phantom"] = True
    if entry.part_ref:
        raw["part"] = entry.part_ref
    if entry.color is not None:
        raw["color"] = entry.color
    if entry.edge is not None:
        raw["edge"] = entry.edge
    if entry.props:
        raw["props"] = entry.props
    if entry.state:
        raw["state"] = entry.state
    if not is_identity(entry.rotation):
        raw["rotation"] = [entry.rotation[0], entry.rotation[1], entry.rotation[2], entry.rotation[3]]
    raw.update(entry.extra)
    return raw


def _dump_group(style: GroupStyle) -> dict:
    raw = {"label": style.label, "color": style.color, "edge": style.edge}
    raw.update(style.extra)
    return raw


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


def _num(value: float):
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value
