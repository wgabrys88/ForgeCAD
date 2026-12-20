import argparse
import json
import logging
import math
import sys
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
FPS = 24
K = 273.15
G = 9.81
CFL = 0.18
FACES = ("x-", "x+", "y-", "y+", "z-", "z+")
LOG = True
log = logging.getLogger("ForgeCAD")


def start_logging() -> None:
    if not LOG:
        logging.disable(logging.CRITICAL)
        return
    logging.disable(logging.NOTSET)
    if log.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


class Kind(StrEnum):
    JET = "jet"
    HEAT = "heat-source"
    OUTLET = "outlet"
    POROUS = "porous"
    SPECIES = "species"
    WATER = "water"


@dataclass(slots=True, frozen=True)
class Material:
    density: float
    cp: float
    conductivity: float
    emissivity: float
    color: list[float]
    metallic: float
    young: float
    poisson: float
    alpha: float
    reference_c: float
    volatiles: float
    pyrolysis_c: float

    def __post_init__(self) -> None:
        if not (min(self.density, self.cp, self.conductivity, self.young) > 0 and -1 < self.poisson < 0.5
                and 0 < self.emissivity <= 1 and 0 <= self.volatiles <= 1 and len(self.color) == 3):
            raise ValueError(self)


@dataclass(slots=True)
class Region:
    kind: Kind
    center: np.ndarray
    radius: np.ndarray
    direction: np.ndarray
    a: float
    b: float

    @classmethod
    def parse(cls, kind: Kind, row: list[float], ambient: float) -> "Region":
        if not all(map(math.isfinite, row)):
            raise ValueError(row)
        x, y, z, *tail = row
        axis = np.zeros(3)
        a = b = 0.0
        match kind:
            case Kind.JET | Kind.OUTLET:
                if kind == Kind.JET:
                    if len(tail) == 5:
                        tail.append(ambient)
                    b = tail.pop() + K
                dx, dy, dz, r, a = tail
                axis = np.array([dx, dy, dz], float)
                if not axis.any() or (kind == Kind.JET and (a < 0 or b <= 0)):
                    raise ValueError(row)
                axis /= np.linalg.norm(axis)
                radius = np.full(3, r)
            case Kind.SPECIES:
                if len(tail) == 2:
                    tail.append(2e-5)
                r, a, b = tail
                radius = np.full(3, r)
            case _:
                radius = np.array(tail[:3])
                params = tail[3:]
                if kind == Kind.HEAT:
                    if len(params) == 2:
                        b = params.pop() + K
                        if b <= 0:
                            raise ValueError(row)
                    a, = params
                elif kind == Kind.POROUS:
                    a, b = params
                elif params:
                    raise ValueError(row)
        if len(radius) != 3 or min(radius) <= 0 or (kind in (Kind.SPECIES, Kind.POROUS) and min(a, b) < 0):
            raise ValueError(row)
        return cls(kind, np.array([x, y, z]), radius, axis, a, b)


@dataclass(slots=True)
class Options:
    mesh: Path
    up_axis: str
    scale: float
    h: float
    shell: float
    padding: float
    seat: bool
    ground: float | None
    walls: int
    wind: np.ndarray
    ambient: float
    material: str
    temperature: float
    materials: dict[str, Material]
    parts: dict[str, str]
    dynamic: set[str]
    constraints: dict[str, str]
    regions: list[Region]
    air: dict[str, float]
    liquid: dict[str, Any]
    contact: dict[str, Any]
    refine: bool
    start: bool
    stop_at: int
    shot: Path | None
    quit: bool
    lines: bool
    stress: bool


def numbers(raw: str) -> list[float]:
    return [float(s) for s in raw.split(",")]


def overlay(base: dict[str, Any], patch: dict[str, Any]) -> None:
    for key, value in patch.items():
        if isinstance(value, dict) and key in base:
            overlay(base[key], value)
        else:
            base[key] = value


def options() -> Options:
    parser = argparse.ArgumentParser(prog="ForgeCAD")
    add = parser.add_argument
    add("mesh", type=Path)
    add("--config", type=Path)
    add("--up-axis", choices="XYZ")
    add("--material")
    add("--wind", type=numbers)
    add("--walls", type=lambda s: s.split(","))
    add("--seat", action=argparse.BooleanOptionalAction)
    for name in ("cell", "scale", "shell", "ground", "temperature", "wind-speed"):
        add("--" + name, type=float)
    for kind in Kind:
        add("--" + kind, dest=kind.value, action="append", type=numbers, default=[])
    for name in ("dynamic", "fix", "body-material"):
        add("--" + name, action="append", default=[])
    for name in ("start", "quit", "no-refine", "fea", "wind-streamlines"):
        add("--" + name, action="store_true")
    add("--stop-at", type=int, default=1_000_000)
    add("--shot", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    mesh = args.mesh.resolve()
    if mesh.suffix.lower() != ".obj" or not mesh.is_file():
        parser.error(f"An existing OBJ is required, received {mesh}")
    cfg = json.loads((HERE / "world.json").read_text(encoding="utf-8"))
    sidecar = Path(str(mesh) + ".json") if args.config is None else args.config
    if args.config is not None or sidecar.is_file():
        patch = json.loads(sidecar.read_text(encoding="utf-8-sig"))
        if extra := patch.keys() - cfg.keys():
            parser.error(f"Unknown settings {extra}")
        overlay(cfg, patch)
    for key, value in vars(args).items():
        if key in cfg and value is not None:
            if isinstance(value, list) and key not in ("wind", "walls"):
                cfg[key].extend(value)
            else:
                cfg[key] = value
    json.dumps(cfg, allow_nan=False)
    if min(cfg["cell"], cfg["padding"], cfg["scale"], args.stop_at) <= 0 or cfg["shell"] < 0:
        parser.error("Positive cell, padding, scale and duration and nonnegative shell required")
    if cfg["seat"] and cfg["ground"] is None:
        parser.error("Seating requires an explicit ground elevation")
    w = np.array(cfg["wind"], float)
    if w.shape != (3,) or cfg["up_axis"] not in ("X", "Y", "Z"):
        parser.error("Expected a 3D wind and an X, Y or Z up axis")
    speed = args.wind_speed
    if speed is not None:
        if not math.isfinite(speed) or speed < 0 or (speed > 0 and not w.any()):
            parser.error("Wind speed must be nonnegative and positive speed requires a direction")
        w = np.zeros(3) if speed == 0 else w * (speed / np.linalg.norm(w))
    walls = set(cfg["walls"])
    if cfg["ground"] is not None:
        walls.add("z-")
    mask = sum(1 << FACES.index(face) for face in walls)
    fix = dict(s.rsplit(":", 1) for s in cfg["fix"])
    if (args.fea and not fix) or any(face not in FACES for face in fix.values()):
        parser.error("FEA requires --fix Body:z- or another named support face")
    cfg["parts"].update(s.rsplit(":", 1) for s in args.body_material)
    ambient = cfg["ambient_c"]
    temp = ambient if cfg["temperature"] is None else cfg["temperature"]
    liquid, air, contact = cfg["liquid"], cfg["air"], cfg["contact"]
    if min(air[k] for k in ("density", "cp", "conductivity", "viscosity", "heat", "oxygen_ratio")) <= 0:
        parser.error("Invalid gas properties")
    if min(air["oxygen"], air["soot_yield"], air["reaction_rate"]) < 0 or air["ignition_c"] <= -K:
        parser.error("Invalid combustion law")
    if min(liquid[k] for k in ("density", "cp", "latent", "natural_h", "film_h", "chf", "pressure_iterations")) <= 0:
        parser.error("Invalid liquid properties")
    if not 0 <= contact["restitution"] <= 1 or contact["friction"] < 0 or contact["iterations"] < 1:
        parser.error("Invalid contact law")
    if cfg["material"] not in cfg["materials"] and cfg["material"].casefold() != Kind.WATER:
        parser.error(f"Unknown solid material {cfg['material']}")
    if min(ambient, temp) <= -K or not 0 < liquid["onset_k"] < liquid["critical_k"] < liquid["leidenfrost_k"]:
        parser.error("Invalid absolute temperature or boiling curve")
    return Options(mesh, cfg["up_axis"], cfg["scale"], cfg["cell"] * 0.001, cfg["shell"] * 0.001,
                   cfg["padding"], cfg["seat"], cfg["ground"], mask, w, ambient + K, cfg["material"], temp + K,
                   {k: Material(**v) for k, v in cfg["materials"].items()}, cfg["parts"], set(cfg["dynamic"]),
                   fix, [Region.parse(k, row, ambient) for k in Kind for row in cfg[k]], cfg["air"], liquid,
                   cfg["contact"], not args.no_refine, args.start, args.stop_at, args.shot, args.quit,
                   args.wind_streamlines, args.fea)
