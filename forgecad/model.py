"""Build geometry in mm, named materials in SI. Includes are read-only input layers."""

import json
from dataclasses import dataclass
from pathlib import Path

from forgecad import config
from forgecad.quat import IDENTITY, as_unit


@dataclass
class Material:
    id: int
    name: str
    raw: dict

    @property
    def density(self):
        return self.raw["density"]


@dataclass
class Part:
    path: Path
    name: str
    shape: str
    material: Material
    raw: dict


@dataclass
class Entry:
    name: str
    x: float
    y: float
    z: float
    dx: float
    dy: float
    dz: float
    raw: dict
    part: Part | None = None
    group: str = ""
    rotation: tuple = IDENTITY
    color: str | None = None
    dynamic: bool = False
    initial_C: float | None = None

    @property
    def centre(self):
        return self.x + self.dx / 2, self.y + self.dy / 2, self.z + self.dz / 2


@dataclass
class GroupStyle:
    color: str
    label: str | None = None


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _entry(raw, part):
    size = tuple(raw[k] for k in ("dx", "dy", "dz"))
    name = raw["name"]
    if min(size) <= 0:
        raise ValueError(f"{name} needs positive dimensions")
    if part and "size" in part.raw:
        spec = part.raw["size"]
        if any(abs(a - b) > config.SIZE_TOL_MM for a, b in zip(sorted(size), sorted(spec), strict=True)):
            raise ValueError(f"{name} dimensions {size} do not match {part.name} {spec} mm")
    return Entry(name, raw["x"], raw["y"], raw["z"], *size, raw, part, raw.get("group", ""),
                 as_unit(raw.get("rotation", IDENTITY)), raw.get("color"), raw.get("dynamic", False), raw.get("initial_C"))


class Build:
    def __init__(self, path):
        self.path = path
        self.raw = _read(path)
        layers = [(path.parent, self.raw)]
        while "include" in layers[0][1]:
            base, raw = layers[0]
            src = base / raw["include"]
            layers.insert(0, (src.parent, _read(src)))

        parts, groups, entries = {}, {}, {}
        for base, data in layers:
            if "materials" in data:
                catalog = _read(base / data["materials"])
                self.materials = {key: Material(i, key, props) for i, (key, props) in enumerate(catalog.items())}
            if "gas" in data:
                gas = data["gas"]
            groups.update(data.get("groups", {}))
            for name, changes in data.get("overrides", {}).items():
                entries[name][0].update(changes)
            for collection in ("boxes", "regions"):
                for raw in data.get(collection, []):
                    name = raw["name"]
                    if name in entries:
                        raise ValueError(f"duplicate entry {name}")
                    source = base / (raw.get("part") or data["part"]) if collection == "boxes" else None
                    entries[name] = raw.copy(), source

        self.gas = self.materials[gas]
        self.groups = {key: GroupStyle(**style) for key, style in groups.items()}
        self.boxes, self.regions = [], []
        for raw, source in entries.values():
            if source is None:
                self.regions.append(_entry(raw, None))
                continue
            if source not in parts:
                p = _read(source)
                parts[source] = Part(source, p["name"], p["shape"], self.materials[p["material"]], p)
            self.boxes.append(_entry(raw, parts[source]))


def load_build(path):
    return Build(Path(path))
