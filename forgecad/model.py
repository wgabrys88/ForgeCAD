"""Build geometry in mm, named materials in SI. Includes are read-only input layers."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from forgecad import config
from forgecad.quat import IDENTITY, as_unit, rotate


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
    holes: tuple = ()

    @property
    def centre(self):
        return self.x + self.dx / 2, self.y + self.dy / 2, self.z + self.dz / 2


@dataclass
class GroupStyle:
    color: str
    label: str | None = None


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _tube(raw, part, outlet):
    tip = raw["tip_mm"]
    x, y, z = (b - a for a, b in zip(outlet, tip))
    yaw, tilt = math.atan2(y, x) / 2, math.atan2(math.hypot(x, y), z) / 2
    c, s, u, v = math.cos(yaw), math.sin(yaw), math.cos(tilt), math.sin(tilt)
    d = part.raw["outer_mm"]
    size = d, d, math.hypot(x, y, z)
    corner = [(a + b - h) / 2 for a, b, h in zip(outlet, tip, size)]
    return Entry(raw["name"], *corner, *size, raw, part, raw.get("group", ""), (c*u, -s*v, c*v, s*u),
                 raw.get("color"), initial_C=raw.get("initial_C"))


def _crosses(pipe, box):
    """Closest point of the centre segment to a box, in the box frame."""
    axes = np.array([rotate(box.rotation, axis) for axis in np.eye(3)])
    p = axes @ (np.array(pipe.centre) - box.centre)
    v = axes @ rotate(pipe.rotation, (0, 0, 1))
    h = np.array([box.dx, box.dy, box.dz]) / 2
    r = pipe.dz / 2
    if abs(p @ v) >= h @ abs(v) + r:
        return False
    # Distance squared is quadratic between crossings of box face planes.
    cuts = sorted([-r, r] + [t for a, b, d in zip(p, v, h) if b for t in ((d-a)/b, (-d-a)/b) if -r < t < r])
    for lo, hi in zip(cuts, cuts[1:]):
        mid = p + v * ((lo + hi) / 2)
        w = v * (abs(mid) > h)
        t = np.clip((np.clip(mid, -h, h) - p) @ w / (w @ w), lo, hi) if w.any() else lo
        if np.linalg.norm(np.maximum(abs(p + v*t) - h, 0)) < pipe.dx / 2:
            return True
    return False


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
        self.scan = None
        for base, data in layers:
            if "materials" in data:
                catalog = _read(base / data["materials"])
                self.materials = {key: Material(i, key, props) for i, (key, props) in enumerate(catalog.items())}
            if "gas" in data:
                gas = data["gas"]
            if "scan" in data:
                self.scan = data["scan"]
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
            part = parts[source]
            if part.shape == "tube":
                self.boxes.append(_tube(raw, part, entries[raw["blower"]][0]["outlet_mm"]))
            else:
                self.boxes.append(_entry(raw, part))
        by_name = {e.name: e for e in self.boxes}
        for _, layer in layers:
            for h in layer.get("holes", []):
                host, pipe = by_name[h["host"]], by_name[h["pipe"]]
                if h["diameter_mm"] < pipe.dx:
                    raise ValueError(f"{host.name} opening is smaller than {pipe.name}")
                host.holes += ((pipe, h["diameter_mm"]),)
        for pipe in (e for e in self.boxes if e.part.shape == "tube"):
            for wall in self.boxes:
                if wall.part.shape == "box" and not wall.dynamic and wall.name != pipe.raw["blower"]:
                    if all(p is not pipe for p, _ in wall.holes) and _crosses(pipe, wall):
                        raise ValueError(f"{pipe.name} needs an opening in {wall.name}")

    def _write(self, changes):
        data = _read(self.path)
        local = {item["name"]: item for key in ("boxes", "regions") for item in data.get(key, [])}
        for name, patch in changes.items():
            target = local[name] if name in local else data.setdefault("overrides", {}).setdefault(name, {})
            target.update(patch)
        text = json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False, default=lambda v: v.tolist())
        tmp = self.path.with_suffix(".json.tmp")
        try:
            tmp.write_text(text + "\n", encoding="utf-8")
            Build(tmp)  # Reject invalid tube crossings before replacing the launched file.
            tmp.replace(self.path)
        finally:
            tmp.unlink(missing_ok=True)
        self.raw = data
        for e in self.boxes + self.regions:
            e.raw.update(changes.get(e.name, {}))

    def save_results(self, temperatures, poses):
        changes = {}
        for e in self.boxes + self.regions:
            state = temperatures[e.name].copy()
            if e.dynamic:
                x, y, z, *q = poses[e.name]
                state["pose"] = dict(x=x, y=y, z=z, rotation=list(as_unit(q)))
            changes[e.name] = {"state": state}
        self._write(changes)

    def save_poses(self, poses):
        """Only explicit edits change inputs. A tube's local +Z endpoint sets its tip."""
        changes = {}
        for e in self.boxes:
            if e.name not in poses:
                continue
            x, y, z, *q = poses[e.name]
            q = as_unit(q)
            centre = np.array((x + e.dx/2, y + e.dy/2, z + e.dz/2))
            raw = e.raw
            if e.part.shape == "tube":
                tip = centre + rotate(q, (0, 0, e.dz/2))
                if np.linalg.norm(tip - raw["tip_mm"]) > config.SIZE_TOL_MM:
                    changes[e.name] = {"tip_mm": tip.tolist()}
                continue
            patch = {k: v for k, v in zip("xyz", (x, y, z)) if abs(v - raw[k]) > config.SIZE_TOL_MM}
            old = np.array(raw.get("rotation", IDENTITY))
            if round(min(np.linalg.norm(old - q), np.linalg.norm(old + q)), config.POSE_ROT_DIGITS):
                patch["rotation"] = list(q)
            if patch:
                if "outlet_mm" in raw:
                    delta = np.array(raw["outlet_mm"]) - _entry(raw, e.part).centre
                    local = rotate((old[0], *-old[1:]), delta)
                    patch["outlet_mm"] = (centre + rotate(q, local)).tolist()
                changes[e.name] = patch
        if changes:
            self._write(changes)


def load_build(path):
    return Build(Path(path))
