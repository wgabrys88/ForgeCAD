"""Mesh physics. OBJ is the only geometry. Vendor kernels live in iris.py and nvidia.py."""

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass, replace
from enum import StrEnum, auto
from pathlib import Path

ROOT = Path(__file__).resolve().parent

import bmesh
import bpy
import gpu
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

NVIDIA = False

type XYZ = tuple[float, float, float]
type Rotation = tuple[float, float, float, float]
type Curve = tuple[tuple[float, float], ...]
type Arrays = dict[str, np.ndarray]

IDENTITY = (1., 0., 0., 0.)
K0 = 273.15
MM = 0.001
WORKGROUP = 64
SUBSTEPS_PER_BATCH = 24
Q = 19
FACE_LINKS = 6
EDGE_LINKS = 12
MAX_MATERIALS = 8
TABLE_COUNT = 8192
TABLE_TOP_C = 5000.
SUBCELL = 3
NEAR_FACTOR = 1.1
SURFACE_FACTOR = 0.195
SIGN_FACTOR = 2.
LATTICE_REST = 1. / 3.
LATTICE_FACE = 1. / 18.
LATTICE_EDGE = 1. / 36.
EQ_LINEAR = 3.
EQ_QUADRATIC = 4.5
EQ_SPEED = 1.5
CS2 = 1. / 3.
BOUNCE = 6.
TAU_HALF = 0.5
TAU_VISC = 3.
SMAG = 25.455844
ERGUN_VISC = 150.
ERGUN_INERTIA = 1.75
POROUS_SOLVE = 2.
POSITIVITY = 0.999
HALF = 0.5
SHEAR_WEIGHT = 2.
FOUR = 4.
STEFAN = 5.670374419e-8
VISC_REF = 1.716e-5
VISC_T0 = 273.
VISC_EXP = 1.5
VISC_SUTHERLAND = 384.
VISC_OFFSET = 111.
NUSSELT_BASE = 2.
NUSSELT_RE = 1.1
NUSSELT_EXP = 0.6
PR_EXP = 1. / 3.
SPECIFIC_AREA = 6.
# Imported bodies are inert masonry. Earth is warm soil. Neither has a heating value.
SOLID_NAME = "Solid"
SOLID_DENSITY = 1760.
SOLID_CP = 880.
SOLID_CONDUCTIVITY = 0.62
SOLID_COLOR = (0.62, 0.24, 0.14)
SOLID_ROUGHNESS = 0.84
SOLID_EMISSIVITY = 0.91
SOLID_INITIAL_C = 18.
SOLID_GRAIN_MM = 80.
SOLID_HEATING_VALUE = 0.
SOLID_BURN_RATE = 0.
SOLID_MOISTURE = 0.
SOLID_SOOT = 0.
EARTH_NAME = "Earth"
EARTH_DENSITY = 1550.
EARTH_CP = 1260.
EARTH_CONDUCTIVITY = 0.85
EARTH_COLOR = (0.40, 0.26, 0.12)
EARTH_ROUGHNESS = 0.96
EARTH_EMISSIVITY = 0.95
EARTH_GRAIN_MM = 240.
EARTH_INITIAL_C = 22.
EARTH_DEPTH_MM = 2000.
EARTH_APRON_MM = 12000.
EARTH_HEATING_VALUE = 0.
EARTH_BURN_RATE = 0.
EARTH_MOISTURE = 0.30
AIR_AMBIENT_C = 14.
DEFAULT_MATERIAL = "Firebrick"
EEVEE_VOLUME_TILE = "2"
EEVEE_VOLUME_SAMPLES = 128
EEVEE_VOLUME_END_M = 40.
# Wind keys are (time in seconds, speed in m/s, azimuth in degrees).
# The first key is at time 0 and the last key is at a positive time. Wind is the air.
# Azimuth 0 blows toward +X. This is a light wind from that one side.
AIR_WIND: tuple[XYZ, ...] = ((0., 2.4, 0.), (30., 2.4, 0.))
SHOT_WIDTH = 1600
SHOT_HEIGHT = 900
MESH_MARGIN_MM: XYZ = (400., 400., 400.)
SEAT_CLEARANCE_MM = 2.
VAPOR_SATURATION = 0.016
VAPOR_LAYER = 0.011
COURSED = "coursed"
GRAIN = "grain"
SOIL = "soil"
METAL = "metal"
SOIL_DARK = (0.22, 0.12, 0.05)
SOIL_LIGHT = (0.40, 0.24, 0.10)
SOIL_SCALE = 0.55
SOIL_DETAIL = 2.
SOIL_BUMP = 0.12
BRICK_SCALE = 1.
BRICK_WIDTH = 0.28
BRICK_ROW = 0.12
BRICK_MORTAR = 0.008
BRICK_MORTAR_SMOOTH = 0.04
BRICK_LIGHT_GAIN = 1.12
BRICK_DARK_GAIN = 0.55
BRICK_BUMP = 0.32
TILE_COLOR = (0.30, 0.18, 0.13)
TILE_SCALE = 1.
TILE_WIDTH = 0.34
TILE_ROW = 0.15
TILE_MORTAR = 0.012
TILE_LIGHT_GAIN = 1.
TILE_DARK_GAIN = 0.62
TILE_BUMP = 0.18
MORTAR_COLOR = (0.48, 0.45, 0.41)
ROOF_NORMAL_Z = 0.45
BRICK_BUMP_M = 0.01
GRAIN_STOPS = (0.24, 0.76)
GRAIN_GAINS = (0.28, 1.65)
GRAIN_DETAIL = 5.
GRAIN_NOISE_ROUGHNESS = 0.68
GRAIN_BUMP = 0.42
GRAIN_RELIEF = 0.00035
PLANCK_SLOPE = -22135.
INCANDESCENT_GAIN = 1.4e9
# Altitude in degrees, azimuth in degrees, irradiance in W/m^2.
DEFAULT_SUN = (38., 196., 5.)
# The sky sets only the look; no solver reads it. Light comes from the whole overcast dome,
# so no hard lamp shadow falls from solids while the air casts none.
SKY_LIGHT = 0.85
WORK_AREA_SHARE = 4
VIEW_EXPOSURE = 0.
SHOT_SETTLE_S = 0.45
# A foreground slice returns so the window can draw. The device runs the frames inside it.
SOLVE_SLICE_S = 1.
DRAW_YIELD_S = 0.01
FALL_HALF = 0.5
SENSOR_HEIGHT_MM = 24.
VIEW_MARGIN = 1.08
VIEW_ELEVATION = 64.
VIEW_AZIMUTH = -36.
SUBJECT_LENS_MM = 50.
SUBJECT_SENSOR_MM = 72.
SUBJECT_FILL = 0.76
SUBJECT_AIM = 0.42
SUBJECT_HEADROOM = 0.22
SUBJECT_MIN_DISTANCE_M = 0.8
CLIP_START = 0.01
CLIP_END = 1000.
STATE_STRIDE = 16
GEOM_STRIDE = 8
GAS_STRIDE = 4
VEL_STRIDE = 4
WEIGHT_PACKS = (Q + 3) // 4
DOMAIN_FLOATS = 13 * 4 + Q * 4 + WEIGHT_PACKS * 4 + MAX_MATERIALS * 12
S_SOLID, S_FUEL, S_VAPOR, S_RADIATION = 0, 1, 2, 3
S_GT, S_GK, S_GCP = 4, 5, 6
S_ST, S_SK, S_SCP = 7, 8, 9
S_POWER, S_EMISSION, S_BURNED = 10, 11, 12
S_STEAM = 13
GAS_ENTHALPY, GAS_OXYGEN, GAS_FUEL, GAS_VAPOR = 0, 1, 2, 3
G_MATERIAL, G_POROSITY, G_WALL, G_JET = 0, 1, 2, 5


def lattice_directions() -> tuple[tuple[int, int, int], ...]:
    directions = [(0, 0, 0)]
    for vector in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0),
                   (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1)):
        directions.extend((vector, tuple(-component for component in vector)))
    if len(directions) != Q:
        raise RuntimeError(f"Lattice has {len(directions)} directions")
    return tuple(directions)


LATTICE_DIRECTIONS = lattice_directions()
LATTICE_WEIGHTS = (LATTICE_REST, *([LATTICE_FACE] * FACE_LINKS), *([LATTICE_EDGE] * EDGE_LINKS))
if len(LATTICE_WEIGHTS) != Q:
    raise RuntimeError("Lattice weights do not match the directions")


@dataclass(frozen=True, slots=True)
class Config:
    cell_mm: float = 20.
    margin_mm: XYZ = (300., 300., 600.)
    calm_margin_mm: XYZ = (200., 200., 400.)
    fps: int = 24
    gravity: float = 9.81
    lattice_speed: float = 0.085
    smagorinsky: float = 0.14
    ambient_c: float = 20.
    air_density: float = 1.2041183
    oxygen: float = 0.2314
    heat_per_oxygen: float = 12_298_000.
    diffusivity: float = 2.e-5
    # Wolfram ThermodynamicData["Air", "IsobaricHeatCapacity"], knots in Celsius.
    air_cp: Curve = ((14., 1006.37), (226.85, 1029.87), (526.85, 1098.69),
                     (726.85, 1140.95), (1026.85, 1187.83), (1326.85, 1219.11))
    oxidation_rate: float = 240.
    gas_ignition_c: float = 376.85
    gas_hot_c: float = 826.85
    gas_soot_yield: float = .012
    soot_oxidation: float = 6.
    smoke_extinction: float = 450.
    run_seconds: float = 20.
    end_frame: int = 1_000_000


@dataclass(frozen=True, slots=True)
class Material:
    name: str
    density: float
    cp: Curve
    conductivity: Curve
    color: XYZ
    roughness: float
    metallic: float = 0.
    emissivity: float = 0.9
    grain_mm: float = 4.
    void: float = 0.
    particle_mm: float = 0.
    heating_value: float = 0.
    ignition_c: float = 0.
    hot_c: float = 0.
    rate: float = 0.
    volatile_share: float = 0.
    soot_yield: float = 0.
    finish: str = GRAIN


class Shape(StrEnum):
    BOX = auto()
    FRAGMENT = auto()
    CHANNEL = auto()
    MESH = auto()


@dataclass(frozen=True, slots=True)
class Region:
    name: str
    low: XYZ
    high: XYZ

    def contains(self, points: np.ndarray) -> np.ndarray:
        return np.all((points >= self.low) & (points < self.high), axis=-1)


@dataclass(frozen=True, slots=True)
class Environment:
    file: str
    material: str
    scale_mm: float = 1000.
    rotation: Rotation = IDENTITY
    offset_mm: XYZ = (0., 0., 0.)
    terrain: bool = False
    materials: tuple[Region, ...] = ()
    replace: tuple[Region, ...] = ()
    initial_c: float = 20.


@dataclass(frozen=True, slots=True)
class Source:
    flow_m3_h: float
    outlet: str
    diameter_mm: float
    point: XYZ
    direction: XYZ


@dataclass(frozen=True, slots=True)
class Item:
    """Lengths in mm. Position is the centre. Paths and ports use body-local axes."""
    name: str
    material: str
    position: XYZ
    size: XYZ
    shape: Shape = Shape.BOX
    rotation: Rotation = IDENTITY
    initial_c: float = 20.
    fixed_to: str = ""
    path: tuple[XYZ, ...] = ()
    source: Source | None = None
    file: str = ""
    photo: bool = False


@dataclass(frozen=True, slots=True)
class Variant:
    name: str
    items: tuple[Item, ...]


@dataclass(frozen=True, slots=True)
class Scene:
    name: str
    environment: Environment
    materials: tuple[Material, ...]
    items: tuple[Item, ...]
    variants: tuple[Variant, ...]
    regions: tuple[Region, ...]
    # Wind keys are (time in seconds, speed in m/s, azimuth in degrees).
    wind: tuple[XYZ, ...]
    view: tuple[float, ...]
    sun: XYZ

    def select(self, name: str) -> Variant:
        if not name:
            if not self.variants:
                return Variant("", ())
            return self.variants[0]
        for variant in self.variants:
            if variant.name == name:
                return variant
        raise ValueError(f"Unknown variant {name!r} in {self.name}")


def forge_materials(ambient: float) -> tuple[Material, ...]:
    """Published properties. Emissivity is what lets a surface glow and trade radiation.

    Carbon density and heat capacity, and iron's density, heat capacity, and conductivity,
    are ElementData. Charcoal's energy content and autoignition are the Wolfram fuel values.
    Air heat capacity is ThermodynamicData. A lump conducts at 0.084 W/m/K, not as crystal
    carbon. Emissivities are the tabulated totals: soot and carbon black 0.95, fireclay
    brick 0.75, oxidized steel 0.79. Brick and steel do not burn. Charcoal does, once it
    is above autoignition.
    """
    # ElementData carbon is the crystal. A lump is mostly pores, so oxygen can enter.
    charcoal_void = 0.80
    return (
        Material("Soil", EARTH_DENSITY, ((ambient, EARTH_CP),), ((ambient, EARTH_CONDUCTIVITY),),
                 EARTH_COLOR, EARTH_ROUGHNESS, emissivity=EARTH_EMISSIVITY,
                 grain_mm=EARTH_GRAIN_MM, finish=SOIL),
        Material("Firebrick", 2100., ((ambient, 960.),), ((ambient, 1.15),),
                 (0.62, 0.30, 0.18), 0.88, emissivity=0.75, grain_mm=6., finish=COURSED),
        Material("Charcoal", 2260., ((25., 710.),), ((25., 0.084),),
                 (0.12, 0.10, 0.09), 0.92, emissivity=0.95, grain_mm=8.,
                 void=charcoal_void, particle_mm=10., heating_value=26_400_000.,
                 ignition_c=485., hot_c=900., rate=1.5, finish=GRAIN),
        Material("Steel", 7874., ((25., 449.),), ((25., 80.),),
                 (0.32, 0.30, 0.28), 0.48, metallic=1., emissivity=0.79, finish=METAL),
    )


def parse_body(token: str) -> tuple[str, float, str, str]:
    """Material@celsius@name or Material@celsius@name@fixedto."""
    parts = token.split("@")
    if len(parts) not in (3, 4) or any(not part for part in parts):
        raise ValueError(
            f"Object {token!r} must be Material@celsius@name or Material@celsius@name@fixedto")
    material, raw, name = parts[0], parts[1], parts[2]
    parent = parts[3] if len(parts) == 4 else ""
    try:
        temperature = float(raw)
    except ValueError as error:
        raise ValueError(f"Temperature in {token!r} is not a number") from error
    if not math.isfinite(temperature):
        raise ValueError(f"Temperature in {token!r} is not finite")
    return material, temperature, name, parent


_TOKENS: dict[str, list[str]] = {}


def photo_mapped(path: Path) -> bool:
    """The OBJ names a material library that maps a photo texture."""
    with path.open(encoding="utf-8", errors="replace") as lines:
        libraries = [word for line in lines if line.startswith("mtllib ") for word in line.split()[1:]]
    for library in libraries:
        mtl = path.parent / library
        if mtl.is_file():
            with mtl.open(encoding="utf-8", errors="replace") as lines:
                if any(line.startswith("map_Kd ") for line in lines):
                    return True
    return False


def body_tokens(path: Path) -> list[str]:
    """ForgeCAD Material@celsius@name objects. A plain OBJ (no object carries @) such as a
    photo scan, a Blender export of one, or a simple mesh with plain names has none."""
    key = str(path.resolve())
    if key not in _TOKENS:
        with path.open(encoding="utf-8", errors="replace") as lines:
            tokens = [line[2:].strip() for line in lines if line.startswith("o ")]
        if any("@" in token for token in tokens):
            _KIND[key] = "bodies"
        else:
            _KIND[key] = "photo" if not tokens or photo_mapped(path) else "plain"
            tokens = []
        _TOKENS[key] = tokens
    return _TOKENS[key]


_KIND: dict[str, str] = {}


def plain_kind(path: Path) -> str:
    """'bodies', 'photo' (Y-up scan drawn with its own texture), or 'plain' (Z-up, default material)."""
    body_tokens(path)
    return _KIND[str(path.resolve())]


def make_wind_keys(speed: float, angle_deg: float) -> tuple[XYZ, ...]:
    if speed <= 0.:
        return ()
    ang = float(angle_deg) % 360.
    return ((0., float(speed), ang), (30., float(speed), ang))


def bodies_scene(path: Path, config: Config, material: str, celsius: float,
                 wind_speed: float = 2.4, wind_angle: float = 0.) -> Scene:
    """Every OBJ object is its own body, material, and temperature.
    A plain OBJ is one body of the default material, drawn with its own photo texture."""
    materials = forge_materials(config.ambient_c)
    known = {row.name for row in materials}
    relative = path.resolve().relative_to(ROOT).as_posix()
    tokens = body_tokens(path)
    photo = plain_kind(path) == "photo"
    specs = [parse_body(token) for token in tokens] or [(material, celsius, path.stem, "")]
    names = [name for _material, _temperature, name, _parent in specs]
    if len(names) != len(set(names)):
        raise ValueError(f"Body names in {path.name} must be unique")
    items = []
    for material, temperature, name, parent in specs:
        if material not in known:
            raise ValueError(f"Unknown material {material} on {name}")
        if parent and parent not in names:
            raise ValueError(f"{name} is fixed to unknown body {parent}")
        items.append(Item(name, material, (0., 0., 0.), (0., 0., 0.), Shape.MESH,
                          initial_c=temperature, fixed_to=parent, file=relative, photo=photo))
    ground = Environment("", "Soil", terrain=True, initial_c=config.ambient_c)
    wind = make_wind_keys(wind_speed, wind_angle)
    return Scene(path.stem, ground, materials, tuple(items), (), (), wind, (), DEFAULT_SUN)


SCENES: dict[str, Scene] = {}



# Geometry and units
def unit(vec: np.ndarray) -> np.ndarray:
    return vec / np.linalg.norm(vec)


def basis(pose: np.ndarray) -> np.ndarray:
    return np.array(Quaternion(pose[3:]).normalized().to_matrix())


def rest(item: Item) -> np.ndarray:
    return np.array((*item.position, *item.rotation), float)


def bounds(item: Item, pose: np.ndarray, local=None) -> tuple[np.ndarray, np.ndarray]:
    if item.shape == Shape.MESH:
        if local is None:
            raise ValueError(f"Mesh bounds are unknown for {item.name}")
        lo, hi = (np.asarray(local[0], float), np.asarray(local[1], float))
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        world = corners @ basis(pose).T + pose[:3]
        return world.min(0), world.max(0)
    if item.shape == Shape.CHANNEL:
        points = np.array(item.path) @ basis(pose).T + pose[:3]
        pad = item.size[0] / math.sqrt(2.)
        return points.min(0) - pad, points.max(0) + pad
    radius = np.abs(basis(pose)) @ np.array(item.size) * .5
    return pose[:3] - radius, pose[:3] + radius


@dataclass(slots=True)
class Grid:
    low: np.ndarray
    shape: np.ndarray
    step: float

    @classmethod
    def around(cls, items: tuple[Item, ...], config: Config, calm: bool, local_bounds=(),
               margin: XYZ | None = None, sink_mm: float = 0.):
        boxes = np.stack([bounds(item, rest(item), local_bounds[index] if index < len(local_bounds) else None)
                          for index, item in enumerate(items)])
        if margin is None:
            x, y, z = config.calm_margin_mm if calm else config.margin_mm
        else:
            x, y, z = margin
        h = config.cell_mm
        below = sink_mm if sink_mm else min(x, y)
        lo = np.floor((boxes[:, 0].min(0) - (x, y, below)) / h)
        hi = np.ceil((boxes[:, 1].max(0) + (x, y, z)) / h)
        return cls(lo * h, (hi - lo).astype(int), h)

    @property
    def count(self) -> int:
        return int(self.shape.prod())

    @property
    def high(self) -> np.ndarray:
        return self.low + self.shape * self.step

    def indices(self, xyz: np.ndarray) -> np.ndarray:
        x, y, z = np.clip(np.floor((xyz - self.low) / self.step).astype(int), 0, self.shape - 1).T
        return x + self.shape[0] * (y + self.shape[1] * z)

    def centres(self, ids: np.ndarray) -> np.ndarray:
        nx, ny, nz = self.shape
        xyz = np.column_stack((ids % nx, ids // nx % ny, ids // (nx * ny)))
        return self.low + (xyz + .5) * self.step

    def cells(self, low: XYZ, high: XYZ) -> np.ndarray:
        begin = np.maximum(0, np.floor((low - self.low) / self.step).astype(int))
        end = np.minimum(self.shape, np.ceil((high - self.low) / self.step).astype(int))
        x, y, z = (np.arange(a, b) for a, b in zip(begin, end))
        return (x + self.shape[0] * (y[:, None] + self.shape[1] * z[:, None, None])).ravel()


def wind_at(keys: tuple[XYZ, ...], seconds: float) -> np.ndarray:
    if not keys:
        return np.zeros(3)
    t = seconds % keys[-1][0]
    for a, b in zip(keys, keys[1:]):
        if t < b[0]:
            f = .5 - .5 * math.cos(math.pi * (t - a[0]) / (b[0] - a[0]))
            speed = a[1] + f * (b[1] - a[1])
            angle = math.radians(a[2] + f * math.remainder(b[2] - a[2], 360))
            return speed * np.array((math.cos(angle), math.sin(angle), 0.))
    raise ValueError("Wind keys must start at zero and end at a positive time")



class Tables:
    def __init__(self, materials: tuple[Material, ...], config: Config):
        self.ids = {m.name: i for i, m in enumerate(materials, 1)}
        air = Material("Atmosphere", config.air_density, config.air_cp, (), (1, 1, 1), 0)
        self.rows = (air, *materials)
        self.capacity = np.array([m.density * m.heating_value / config.heat_per_oxygen
                                  for m in self.rows])
        count = TABLE_COUNT
        t = np.linspace(config.ambient_c, TABLE_TOP_C, count)
        kelvin = t + K0
        self.step = np.empty(len(self.rows))
        self.curves = np.empty((len(self.rows), count, 3), np.float32)
        for i, m in enumerate(self.rows):
            cp = np.interp(t, *zip(*m.cp)) * m.density
            if i:
                k = np.interp(t, *zip(*m.conductivity))
            else:
                k = .0241 * (kelvin / 273.) ** 1.5 * 467. / (kelvin + 194.)
            h = np.r_[0., np.cumsum(.5 * (cp[1:] + cp[:-1]) * np.diff(t))]
            self.step[i] = h[-1] / (count - 1)
            energy = np.arange(count) * self.step[i]
            self.curves[i] = np.column_stack([np.interp(energy, h, v) for v in (kelvin, k, cp)])
        self.device = None
        if NVIDIA:
            from nvidia import bind_tables
            self.device = bind_tables(self)

    def enthalpy(self, m: int, celsius: float) -> float:
        curve = self.curves[m, :, 0]
        return self.step[m] * np.interp(celsius + K0, curve, np.arange(curve.size))


def _nearest(bvh, point, reach):
    return bvh.find_nearest((float(point[0]), float(point[1]), float(point[2])), float(reach))


def _inside(hit, point) -> bool:
    location, normal, _index, _distance = hit
    if location is None:
        return False
    return float(np.dot(np.subtract(point, location), normal)) < 0.0


def _ray_up(bvh, point, reach) -> bool:
    cast = bvh.ray_cast((float(point[0]), float(point[1]), float(point[2])), (0., 0., 1.), float(reach))
    return cast[0] is not None and float(cast[1][2]) > 0.0


def cell_fraction(bvh, centre, offsets, step: float, far: float, terrain: bool, ray: float) -> float:
    if _nearest(bvh, centre, NEAR_FACTOR * step)[0] is not None:
        hits = 0
        for offset in offsets:
            point = centre + offset
            if _nearest(bvh, point, SURFACE_FACTOR * step)[0] is not None:
                hits += 1
            elif terrain and _ray_up(bvh, point, ray):
                hits += 1
            elif not terrain and _inside(_nearest(bvh, point, SIGN_FACTOR * step), point):
                hits += 1
        return hits / float(SUBCELL ** 3)
    if terrain:
        return 1. if _ray_up(bvh, centre, ray) else 0.
    return 1. if _inside(_nearest(bvh, centre, far), centre) else 0.


def raster_bvh(grid: Grid, points: np.ndarray, triangles: np.ndarray, terrain: bool) -> np.ndarray:
    polygons = [tuple(int(index) for index in tri) for tri in triangles]
    bvh = BVHTree.FromPolygons(points.tolist(), polygons)
    centres = grid.centres(np.arange(grid.count))
    step = float(grid.step)
    far = float(np.linalg.norm(grid.shape)) * step
    ray = float(grid.shape[2]) * step
    offsets = (np.indices((SUBCELL, SUBCELL, SUBCELL)).reshape(3, -1).T - 1.) * (step / SUBCELL)
    solid = np.empty(grid.count, np.float32)
    for index, centre in enumerate(centres):
        solid[index] = cell_fraction(bvh, centre, offsets, step, far, terrain, ray)
    return solid


def sample_environment(grid: Grid, env: Environment, objects: list[bpy.types.Object],
                       tables: Tables) -> tuple[np.ndarray, np.ndarray]:
    air = np.zeros(grid.count, np.int32), np.ones(grid.count, np.float32)
    if not objects:
        return air
    vertices, faces = [], []
    offset = 0
    for ob in objects:
        mesh = ob.data
        coords = np.empty((len(mesh.vertices), 3), np.float32)
        mesh.vertices.foreach_get("co", coords.ravel())
        matrix = np.array(ob.matrix_world)
        world = (coords @ matrix[:3, :3].T + matrix[:3, 3]) / MM
        mesh.calc_loop_triangles()
        tris = np.empty((len(mesh.loop_triangles), 3), np.int32)
        mesh.loop_triangles.foreach_get("vertices", tris.ravel())
        for chunk in np.array_split(tris, 1 + len(tris) // 100000):
            points = world[chunk]
            choose = np.all((points.max(1) >= grid.low) & (points.min(1) <= grid.high), axis=1)
            faces.append(chunk[choose] + offset)
        vertices.append(world)
        offset += len(world)
    chunks = [chunk for chunk in faces if len(chunk)]
    if not chunks:
        return air
    indices = np.concatenate(chunks)
    if not indices.size:
        return air
    used, flat = np.unique(indices.ravel(), return_inverse=True)
    points = np.vstack(vertices)[used]
    if NVIDIA:
        from nvidia import sample_solid
        solid = sample_solid(grid, points, flat, env.terrain)
    else:
        solid = raster_bvh(grid, points, flat.reshape(-1, 3), env.terrain)
    mid = np.where(solid > 0, tables.ids[env.material], 0).astype(np.int32)
    for region in env.materials:
        ids = grid.cells(region.low, region.high)
        mid[ids[solid[ids] > 0]] = tables.ids[region.name]
    return mid, 1. - solid * np.array([1. - r.void for r in tables.rows], np.float32)[mid]


def port_speed(port: Source) -> float:
    return port.flow_m3_h / (3600 * math.pi * (.5 * MM * port.diameter_mm) ** 2)


def translate_cells(block: np.ndarray, shift: tuple[int, int, int]) -> np.ndarray:
    """Move a (z, y, x, ...) lattice by an integer cell offset. Vacated cells stay put."""
    ox, oy, oz = (int(v) for v in shift)
    if ox == 0 and oy == 0 and oz == 0:
        return block
    out = block.copy()
    nz, ny, nx = block.shape[:3]

    def span(count: int, delta: int) -> tuple[slice, slice]:
        if delta >= 0:
            return slice(0, count - delta), slice(delta, count)
        return slice(-delta, count), slice(0, count + delta)

    zs, zd = span(nz, oz)
    ys, yd = span(ny, oy)
    xs, xd = span(nx, ox)
    out[zd, yd, xd] = block[zs, ys, xs]
    return out


def shift_lattice(values: np.ndarray, grid: Grid, shift: tuple[int, int, int], stride: int,
                  population: bool = False) -> np.ndarray:
    """Shift cell-major channels, or a q-major population, by `shift` cells."""
    if shift == (0, 0, 0):
        return np.asarray(values)
    nx, ny, nz = (int(v) for v in grid.shape)
    flat = np.ascontiguousarray(values, np.float32).ravel()
    if population:
        vol = flat.reshape(stride, nz, ny, nx).transpose(1, 2, 3, 0)
        moved = translate_cells(vol, shift).transpose(3, 0, 1, 2)
        return np.ascontiguousarray(moved).ravel()
    vol = flat.reshape(nz, ny, nx, stride)
    return np.ascontiguousarray(translate_cells(vol, shift)).reshape(np.shape(values))


def shift_stored(grid: Grid, shift: tuple[int, int, int], fields) -> None:
    """Slide each stored field with the window. An entry is read, write, stride, and population order."""
    if shift == (0, 0, 0):
        return
    for read, write, stride, population in fields:
        data = read()
        write(shift_lattice(data, grid, shift, stride, population).reshape(np.shape(data)))


def nearest_occupied(grid: Grid, occupied: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Cell of `occupied` nearest each point. A point that already lies in one stays there."""
    guess = grid.indices(np.asarray(points, np.float64))
    occupied = np.asarray(occupied, np.int64)
    member = np.zeros(int(grid.count), np.bool_)
    member[occupied] = True
    donor = guess.copy()
    missing = np.flatnonzero(~member[guess])
    if missing.size == 0:
        return donor
    nx, ny, nz = (int(v) for v in grid.shape)
    base = guess[missing]
    bx = (base % nx).astype(np.int32)
    by = ((base // nx) % ny).astype(np.int32)
    bz = (base // (nx * ny)).astype(np.int32)
    unresolved = np.ones(missing.size, np.bool_)
    chosen = np.full(missing.size, int(occupied[0]), np.int64)
    for radius in range(1, 31):
        axis = np.arange(-radius, radius + 1, dtype=np.int32)
        ox, oy, oz = np.meshgrid(axis, axis, axis, indexing="ij")
        ox, oy, oz = ox.ravel(), oy.ravel(), oz.ravel()
        shell = np.maximum(np.maximum(np.abs(ox), np.abs(oy)), np.abs(oz)) == radius
        ox, oy, oz = ox[shell], oy[shell], oz[shell]
        still = np.flatnonzero(unresolved)
        if still.size == 0:
            break
        for start in range(0, still.size, 2048):
            part = still[start:start + 2048]
            x = bx[part, None] + ox
            y = by[part, None] + oy
            z = bz[part, None] + oz
            valid = (x >= 0) & (x < nx) & (y >= 0) & (y < ny) & (z >= 0) & (z < nz)
            linear = np.where(valid, x + nx * (y + ny * z), 0).astype(np.int64)
            hit = np.where(valid, member[linear], False)
            found = hit.any(axis=1)
            if not found.any():
                continue
            pick = hit.argmax(axis=1)
            rows = np.flatnonzero(found)
            chosen[part[rows]] = linear[rows, pick[rows]]
            unresolved[part[rows]] = False
        if not unresolved.any():
            break
    donor[missing] = chosen
    return donor


def relocate_bodies(solver, poses: np.ndarray, expose, read_extensive, write_extensive,
                    after_carry=None) -> None:
    """Pull solid energy and fuel by the inverse rigid transform, then normalize the new weights."""
    geo = solver.geo
    old_cells, old_p, old_poses, old_owner = geo.cells, geo.p, geo.poses, geo.owner
    geo.update(poses, 1. / solver.config.fps)
    poses = geo.poses
    solver.carry_fields(geo.carry)
    if after_carry is not None:
        after_carry()
    freed = np.flatnonzero((old_p == 0) & (geo.p > 0))
    if freed.size:
        expose(freed)
    energy, fuel = read_extensive()
    previous = np.column_stack((energy, fuel))
    covered = (old_owner < 0) & (geo.owner >= 0)
    solver.buried[covered] = previous[covered]
    uncovered = (old_owner >= 0) & (geo.owner < 0)
    energy[uncovered], fuel[uncovered] = solver.buried[uncovered].T
    for old, new, before, now in zip(old_cells, geo.cells, old_poses, poses):
        if not len(new):
            continue
        if not len(old):
            energy[new] = 0.
            fuel[new] = solver.tables.capacity[geo.mid[new]]
            continue
        points = (solver.grid.centres(new) - now[:3]) @ basis(now) @ basis(before).T + before[:3]
        sample = nearest_occupied(solver.grid, old, points)
        values = previous[sample]
        total = (1. - old_p[old]).astype(float) @ previous[old]
        weight = 1. - geo.p[new]
        for k in range(2):
            integral = weight.astype(float) @ values[:, k]
            if integral > 0.:
                values[:, k] *= total[k] / integral
            else:
                values[:, k] = total[k] / weight.sum()
        energy[new], fuel[new] = values.T
    write_extensive(energy, fuel)


def require_physical(frame: int, data: dict) -> dict:
    if not all(np.isfinite(v).all() for v in data.values()):
        raise FloatingPointError(f"Nonfinite physical state at frame {frame}")
    if min(data["temperature"].min(), data["surface"].min()) <= 0.:
        raise FloatingPointError(f"Invalid absolute temperature at frame {frame}")
    if data["rho"].min() <= 0. or data["gas"][:, 1:].min() < -1.e-6:
        raise FloatingPointError(f"Invalid density or concentration at frame {frame}")
    return data


def live_mesh(obj: bpy.types.Object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The object in bpy is the body: world vertices in mm, triangles, and pose."""
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        coords = np.empty((len(mesh.vertices), 3), np.float32)
        mesh.vertices.foreach_get("co", coords.ravel())
        matrix = np.array(evaluated.matrix_world)
        world = (coords.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]) / MM
        mesh.calc_loop_triangles()
        triangles = np.empty((len(mesh.loop_triangles), 3), np.int32)
        mesh.loop_triangles.foreach_get("vertices", triangles.ravel())
    finally:
        evaluated.to_mesh_clear()
    pose = np.array((*(evaluated.matrix_world.translation / MM), *evaluated.matrix_world.to_quaternion()), float)
    return world, triangles.reshape(-1, 3), pose


class Occupancy:
    """Cut cells taken from the current Blender meshes, plus the other bodies."""

    def __init__(self, grid: Grid, items: tuple[Item, ...], tables: Tables,
                 background: tuple[np.ndarray, np.ndarray], scale: float, bodies=()):
        self.grid, self.items, self.db = grid, items, tables
        self.background, self.scale = background, scale
        self.bodies = tuple(bodies)
        self.ports = [(item.source, next(i for i, target in enumerate(items)
                                       if target.name == item.source.outlet))
                      for item in items if item.source]
        self.device = None
        if NVIDIA:
            from nvidia import bind_geometry
            self.device = bind_geometry(grid)
        self.poses = np.stack([rest(item) for item in items]) if items else np.zeros((0, 7))
        self.carry = (0, 0, 0)
        self.update(self.poses, 1.)

    def coverage(self, item: Item, pose: np.ndarray, index: int = 0) -> tuple[np.ndarray, np.ndarray]:
        ids = self.grid.cells(*bounds(item, pose))
        centres = self.grid.centres(ids)
        rot = basis(pose)
        h = self.grid.step
        xyz = ((np.indices((3, 3, 3)).reshape(3, -1).T - 1) * (h / 3.)) @ rot
        points = ((centres - pose[:3]) @ rot)[:, None, :] + xyz
        match item.shape:
            case Shape.CHANNEL:
                # The unresolved bore is a flow conduit with a prescribed terminal flux.
                entry = np.zeros(points.shape[:2], bool)
                for a, b in zip(item.path, item.path[1:]):
                    delta = np.subtract(b, a)
                    span = np.linalg.norm(delta)
                    axis = delta / span
                    local = points - a
                    along = local @ axis
                    radial = np.linalg.norm(local - along[..., None] * axis, axis=-1)
                    entry |= (along >= 0.) & (along < span) & (radial < item.size[0] * .5)
            case Shape.FRAGMENT:
                entry = ((points * 2. / item.size) ** 4).sum(axis=-1) <= 1.
            case Shape.BOX:
                entry = np.all(np.abs(points) <= np.multiply(.5, item.size), axis=-1)
        share = entry.mean(1)
        return ids[share > 0], share[share > 0]

    def mesh_coverage(self, bvh, low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ids = self.grid.cells(tuple(low.tolist()), tuple(high.tolist()))
        if not ids.size:
            return ids, np.empty(0, np.float32)
        centres = self.grid.centres(ids)
        step = float(self.grid.step)
        offsets = (np.indices((SUBCELL, SUBCELL, SUBCELL)).reshape(3, -1).T - 1.) * (step / SUBCELL)
        far = float(np.linalg.norm(self.grid.shape)) * step
        share = np.array([cell_fraction(bvh, centre, offsets, step, far, False, far)
                          for centre in centres], np.float32)
        keep = share > 0
        return ids[keep], share[keep]

    def outlet(self, port: Source, pose: np.ndarray, jet: np.ndarray):
        # Integrate equal-area patches over the actual aperture, then project onto
        # the first downstream lattice plane. The vector always follows the body.
        rot = basis(pose)
        axis = unit(rot @ port.direction)
        centre = pose[:3] + rot @ port.point
        main = np.argmax(np.abs(axis))
        h = self.grid.step
        tangent = unit(np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))]))
        side = np.cross(axis, tangent)
        count = max(256, math.ceil(64 * (port.diameter_mm / h) ** 2))
        k = np.arange(count) + .5
        r = port.diameter_mm * .5 * np.sqrt(k / count)
        theta = k * (math.pi * (3. - math.sqrt(5.)))
        samples = centre + np.outer(r * np.cos(theta), tangent) + np.outer(r * np.sin(theta), side)
        plane = self.grid.low[main] + h * (math.floor((centre[main] - self.grid.low[main]) / h)
                                                 + .5 + np.sign(axis[main]))
        samples += np.outer((plane - samples[:, main]) / axis[main], axis)
        ids, weights = np.unique(self.grid.indices(samples), return_counts=True)
        if np.any(self.p[ids] == 0):
            raise ValueError(f"Obstructed outlet on {port.outlet}")
        flux = port.flow_m3_h / 3600.
        area = abs(axis[main]) * (h * MM) ** 2
        speed = flux * weights / (count * area * self.p[ids])
        jet[ids] = np.outer(speed / self.scale, axis)

    def update(self, poses: np.ndarray, dt: float):
        n = self.grid.count
        poses = np.array(poses, float, copy=True)
        bpy.context.view_layer.update()
        live = []
        for index, item in enumerate(self.items):
            if item.shape != Shape.MESH:
                live.append(None)
                continue
            if index >= len(self.bodies):
                raise RuntimeError(f"No Blender object for {item.name}")
            world, triangles, pose = live_mesh(self.bodies[index])
            poses[index] = pose
            if world.size == 0 or triangles.size == 0:
                live.append(None)
                continue
            polygons = [tuple(int(vertex) for vertex in face) for face in triangles]
            live.append((BVHTree.FromPolygons(world.tolist(), polygons), world.min(0), world.max(0)))
        self.mid, self.p = (a.copy() for a in self.background)
        self.owner = np.full(n, -1, np.int32)
        self.wall = np.zeros((n, 3), np.float32)
        jet = np.zeros_like(self.wall)
        self.cells = []
        mesh_shifts = []
        kept = []
        for i, (item, old, pose) in enumerate(zip(self.items, self.poses, poses)):
            if item.shape == Shape.MESH:
                if live[i] is None:
                    ids, share = np.empty(0, np.int64), np.empty(0, np.float32)
                else:
                    bvh, low, high = live[i]
                    ids, share = self.mesh_coverage(bvh, low, high)
            else:
                ids, share = self.coverage(item, pose, i)
            material = self.db.ids[item.material]
            # A contact cell belongs to the greater occupied fraction.
            keep = share >= 1. - self.p[ids]
            ids, share = ids[keep], share[keep]
            self.mid[ids] = material
            self.owner[ids] = i
            self.p[ids] = 1. - share * (1. - self.db.rows[material].void)
            local = (self.grid.centres(ids) - pose[:3]) @ basis(pose)
            slide = pose[:3] - old[:3]
            whole = np.rint(slide / float(self.grid.step))
            if item.shape == Shape.MESH:
                mesh_shifts.append(tuple(int(v) for v in whole))
            full = slide + local @ (basis(pose) - basis(old)).T
            kept.append((ids, full, full - whole * float(self.grid.step)))
            self.cells.append(ids)
        self.cells = [ids[self.owner[ids] == i] for i, ids in enumerate(self.cells)]
        self.carry = mesh_shifts[0] if mesh_shifts and all(shift == mesh_shifts[0] for shift in mesh_shifts) else (0, 0, 0)
        factor = MM / (dt * self.scale)
        for ids, full, remainder in kept:
            self.wall[ids] = (remainder if self.carry != (0, 0, 0) else full) * factor
        self.poses = poses
        for port, index in self.ports:
            self.outlet(port, poses[index], jet)
        self.jet = jet
        if self.device is not None:
            self.device.material.assign(self.mid)
            self.device.porosity.assign(self.p)
            self.device.wall.assign(self.wall)
            self.device.port.assign(jet)


def paces(config: Config, grid: Grid, keys: tuple[XYZ, ...], items: tuple[Item, ...]) -> tuple[float, float, int]:
    dx = float(grid.step) * MM
    speeds = [math.sqrt(2 * config.gravity * float(grid.shape[2]) * dx)]
    speeds.extend(key[1] for key in keys)
    speeds.extend(port_speed(item.source) for item in items if item.source)
    steps = math.ceil(max(speeds) / (config.lattice_speed * dx * config.fps))
    return dx, 1. / (config.fps * steps), steps


def lay_vapor(gas: np.ndarray, geo: Occupancy, earth: int) -> int:
    """A thin layer of vapor in the air cells that sit on soil."""
    nx, ny, nz = (int(axis) for axis in geo.grid.shape)
    void = geo.p.reshape(nz, ny, nx)
    mid = geo.mid.reshape(nz, ny, nx)
    solid = (mid == earth) & (void < HALF)
    air = void > HALF
    below = np.zeros_like(solid)
    if nz > 1:
        below[1:] = solid[:-1]
    layer = (air & below).ravel()
    gas[layer, GAS_VAPOR] = VAPOR_LAYER
    return int(layer.sum())


def prime_state(gas: np.ndarray, solid: np.ndarray, geo: Occupancy, scene: Scene) -> None:
    """Temperatures of the imported body and the ground. Moisture is not fuel."""
    tables = geo.db
    for item, ids in zip(geo.items, geo.cells):
        if len(ids) == 0:
            continue
        solid[ids] = tables.enthalpy(tables.ids[item.material], item.initial_c)
        gas[ids, GAS_ENTHALPY] = tables.enthalpy(0, item.initial_c)
    name = scene.environment.material
    if not name or name not in tables.ids:
        return
    earth = tables.ids[name]
    row = tables.rows[earth]
    body = np.flatnonzero((geo.mid == earth) & (geo.owner < 0) & (geo.p < 1.))
    if body.size:
        solid[body] = tables.enthalpy(earth, scene.environment.initial_c)
        pores = body[geo.p[body] > 0.]
        gas[pores, GAS_ENTHALPY] = tables.enthalpy(0, scene.environment.initial_c)
    if row.rate == 0. and row.volatile_share > 0.:
        seeded = lay_vapor(gas, geo, earth)
        print(f"Ground cells {body.size}  vapor cells {seeded}", flush=True)



# Blender geometry and dynamics
def project(path: str | Path) -> Path:
    result = (ROOT / path).resolve()
    if not result.is_relative_to(ROOT):
        raise ValueError(f"Outside the project directory: {path}")
    return result


def link(name: str, data) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def select(obj: bpy.types.Object):
    for selected in bpy.context.selected_objects:
        selected.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def load_environment(env: Environment) -> list[bpy.types.Object]:
    if not env.file:
        return []
    path = project(env.file)
    before = set(bpy.data.objects)
    match path.suffix.lower():
        case ".obj":
            bpy.ops.wm.obj_import(filepath=str(path), forward_axis="Y", up_axis="Z")
        case ".ply":
            bpy.ops.wm.ply_import(filepath=str(path))
        case ".stl":
            bpy.ops.wm.stl_import(filepath=str(path))
        case ".gltf" | ".glb":
            bpy.ops.import_scene.gltf(filepath=str(path))
        case ".fbx":
            bpy.ops.import_scene.fbx(filepath=str(path))
        case _:
            raise ValueError(f"Unsupported mesh file {path.name}")
    added = [o for o in bpy.data.objects if o not in before]
    transform = Matrix.LocRotScale(Vector(env.offset_mm) * MM, Quaternion(env.rotation).normalized(),
                                    Vector((env.scale_mm * MM,) * 3))
    for obj in added:
        if obj.parent is None:
            obj.matrix_world = transform @ obj.matrix_world
    bpy.context.view_layer.update()
    objects = [o for o in added if o.type == "MESH"]
    for obj in objects:
        if env.replace:
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            centres = np.array([obj.matrix_world @ f.calc_center_median() for f in bm.faces]) / MM
            remove = np.logical_or.reduce([r.contains(centres) for r in env.replace])
            bmesh.ops.delete(bm, geom=[f for f, drop in zip(bm.faces, remove) if drop], context="FACES")
            bm.to_mesh(obj.data)
            bm.free()
        obj.select_set(False)
    return objects


def channel_mesh(item: Item, mesh: bpy.types.Mesh):
    # Intersect adjoining circular sections on their common mitre plane.
    points = np.array(item.path)
    axes = [unit(b - a) for a, b in zip(points, points[1:])]
    side = unit(np.cross(axes[0], np.eye(3)[np.argmin(np.abs(axes[0]))]))
    sides = 48
    angles = np.arange(sides) * math.tau / sides
    verts, faces = [], []
    for i, centre in enumerate(points):
        prev, nxt = axes[max(i - 1, 0)], axes[min(i, len(axes) - 1)]
        normal = unit(prev + nxt)
        ring = np.outer(np.cos(angles), side) + np.outer(np.sin(angles), np.cross(prev, side))
        ring -= np.outer(ring @ normal / (prev @ normal), prev)
        side = unit(ring[0] - nxt * (ring[0] @ nxt))
        for diameter in item.size[:2]:
            verts.extend((centre + .5 * diameter * ring) * MM)
    end = (len(points) - 1) * 2 * sides
    for j in range(sides):
        k = (j + 1) % sides
        faces.append((j, j + sides, k + sides, k))
        faces.append((end + j, end + k, end + k + sides, end + j + sides))
        for a in range(0, end, sides * 2):
            b = a + sides * 2
            faces.append((a + j, a + k, b + k, b + j))
            faces.append((a + sides + k, a + sides + j, b + sides + j, b + sides + k))
    mesh.from_pydata(verts, [], faces)
    for polygon in mesh.polygons:
        polygon.use_smooth = polygon.index % (2 * len(points)) >= 2


_NAMED_MESHES: dict[str, dict[str, tuple[bpy.types.Mesh, float]]] = {}


def _closed_volume(mesh: bpy.types.Mesh, label: str) -> float:
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.normal_update()
    volume = float(bm.calc_volume())
    if volume < 0.:
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        volume = float(bm.calc_volume())
    for face in bm.faces:
        face.smooth = False
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    if volume <= 0. or not math.isfinite(volume):
        raise ValueError(f"Non-positive volume for {label}")
    return volume


def import_named_meshes(path: Path) -> dict[str, tuple[bpy.types.Mesh, float]]:
    """One mesh per OBJ object. Objects stay separate bodies."""
    key = str(path.resolve())
    cached = _NAMED_MESHES.get(key)
    if cached is not None:
        return cached
    before = set(bpy.data.objects)
    if plain_kind(path) == "photo":
        # A plain OBJ (a Meshroom or assimp scan) keeps the OBJ convention: Y is up.
        bpy.ops.wm.obj_import(filepath=str(path), forward_axis="NEGATIVE_Z", up_axis="Y")
    else:
        bpy.ops.wm.obj_import(filepath=str(path), forward_axis="Y", up_axis="Z")
    added = [obj for obj in bpy.data.objects if obj not in before and obj.type == "MESH"]
    if not added:
        raise ValueError(f"No mesh in {path.name}")
    if not body_tokens(path):
        # Every plain OBJ becomes one body, whatever plain names its objects carry.
        with bpy.context.temp_override(active_object=added[0], selected_editable_objects=added):
            if len(added) > 1:
                bpy.ops.object.join()
        added = [added[0]]
        added[0].data.transform(added[0].matrix_world)
        added[0].matrix_world = Matrix.Identity(4)
        added[0].name = f"{DEFAULT_MATERIAL}@{AIR_AMBIENT_C:g}@{path.stem}"
    found = {}
    for obj in added:
        _material, _temperature, name, _parent = parse_body(obj.name)
        if name in found:
            raise ValueError(f"Duplicate body {name} in {path.name}")
        mesh = obj.data
        mesh.use_fake_user = True
        found[name] = (mesh, _closed_volume(mesh, name))
    for obj in added:
        bpy.data.objects.remove(obj, do_unlink=True)
    _NAMED_MESHES[key] = found
    return found


def body_mesh(item: Item) -> tuple[bpy.types.Mesh, float]:
    if item.shape == Shape.MESH:
        meshes = import_named_meshes(project(item.file))
        if item.name not in meshes:
            raise ValueError(f"No object for {item.name}")
        return meshes[item.name]
    mesh = bpy.data.meshes.new(item.name)
    bm = bmesh.new()
    match item.shape:
        case Shape.CHANNEL:
            channel_mesh(item, mesh)
            bm.from_mesh(mesh)
        case Shape.BOX:
            bmesh.ops.create_cube(bm, size=1.)
            bmesh.ops.scale(bm, vec=Vector(item.size) * MM, verts=list(bm.verts))
            bmesh.ops.bevel(bm, geom=list(bm.edges), offset=min(.0018, min(item.size) * MM * .12),
                            segments=3, affect="EDGES")
        case Shape.FRAGMENT:
            bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.)
            rng = np.random.default_rng(list(item.name.encode()))
            for v in bm.verts:
                xyz = np.array(v.co)
                xyz *= rng.uniform(.87, 1.) / np.linalg.norm(xyz, ord=4)
                v.co = Vector(xyz * np.array(item.size) * (.5 * MM))
    bm.normal_update()
    volume = bm.calc_volume()
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return mesh, volume


def place(obj: bpy.types.Object, pose: np.ndarray):
    obj.location = pose[:3] * MM
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = pose[3:]


class Dynamics:
    def __init__(self, view, items: tuple[Item, ...], config: Config):
        scene = bpy.context.scene
        scene.gravity = (0., 0., -config.gravity)
        for obj in view.environment:
            self.attach(obj, "PASSIVE", "MESH")
        shapes = {Shape.BOX: "BOX", Shape.FRAGMENT: "CONVEX_HULL", Shape.CHANNEL: "MESH",
                  Shape.MESH: "CONVEX_HULL"}
        # Linked collision instances keep the visible transforms at the last
        # complete frame while the GPU advances. The environment is shared directly.
        self.objects = {}
        for item, visible, mass in zip(items, view.bodies, view.masses):
            ob = link(f"Motion {item.name}", visible.data)
            place(ob, rest(item))
            ob.hide_render = True
            self.attach(ob, "ACTIVE", shapes[item.shape])
            ob.rigid_body.mass = mass
            ob.rigid_body.use_deactivation = True
            self.objects[item.name] = ob
        world = scene.rigidbody_world
        world.substeps_per_frame = 24
        world.solver_iterations = 40
        world.point_cache.frame_start, world.point_cache.frame_end = 1, config.end_frame
        for item in items:
            if item.fixed_to:
                joint = link(f"Mount {item.name}", None)
                joint.location = self.objects[item.name].location
                bpy.context.view_layer.update()
                select(joint)
                bpy.ops.rigidbody.constraint_add(type="FIXED")
                connection = joint.rigid_body_constraint
                connection.object1 = self.objects[item.fixed_to]
                connection.object2 = self.objects[item.name]
                connection.disable_collisions = True
                joint.hide_set(True)
        for obj in self.objects.values():
            obj.hide_set(True)
        scene.frame_set(1)

    @staticmethod
    def attach(obj: bpy.types.Object, kind: str, shape: str):
        bpy.context.view_layer.update()
        select(obj)
        bpy.ops.rigidbody.object_add(type=kind)
        body = obj.rigid_body
        body.collision_shape = shape
        body.mesh_source = "BASE"
        body.use_margin = True
        body.collision_margin = .0001
        body.friction = .75
        body.restitution = 0.

    def advance(self, frame: int) -> np.ndarray:
        bpy.context.scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        matrices = (obj.evaluated_get(graph).matrix_world for obj in self.objects.values())
        return np.array([(*(matrix.translation / MM), *matrix.to_quaternion()) for matrix in matrices])


class Nodes:
    def __init__(self, tree: bpy.types.NodeTree):
        self.tree = tree

    def node(self, kind: str, **inputs):
        node = self.tree.nodes.new(kind)
        for name, value in inputs.items():
            node.inputs[name.replace("_", " ")].default_value = value
        return node

    def wire(self, src, output: str | int, dst, socket: str | int):
        self.tree.links.new(src.outputs[output], dst.inputs[socket])

    def attribute(self, name: str):
        node = self.node("ShaderNodeAttribute")
        node.attribute_name = name
        return node

    def scalar(self, op: str, source, output: str | int, value: float):
        node = self.node("ShaderNodeMath")
        node.operation = op
        self.wire(source, output, node, 0)
        node.inputs[1].default_value = value
        return node


def incandescence(nodes: Nodes, emissivity: float):
    temperature = nodes.attribute("kelvin")
    color = nodes.node("ShaderNodeBlackbody")
    nodes.wire(temperature, "Fac", color, "Temperature")
    # Visible-band approximation to Planck radiance near the red end of the spectrum.
    ratio = nodes.node("ShaderNodeMath")
    ratio.operation = "DIVIDE"
    ratio.inputs[0].default_value = PLANCK_SLOPE
    nodes.wire(temperature, "Fac", ratio, 1)
    intensity = nodes.scalar("EXPONENT", ratio, 0, 0.)
    strength = nodes.scalar("MULTIPLY", intensity, 0, emissivity * INCANDESCENT_GAIN)
    return color, strength


def rgba(color: XYZ, gain: float = 1.) -> tuple[float, float, float, float]:
    red, green, blue = np.clip(np.multiply(color, gain), 0., 1.)
    return (float(red), float(green), float(blue), 1.)


def course_vector(nodes: Nodes):
    """Brick rows follow the face. Object XY would stripe a vertical wall."""
    coord = nodes.node("ShaderNodeTexCoord")
    geom = nodes.node("ShaderNodeNewGeometry")
    absolute = nodes.node("ShaderNodeVectorMath")
    absolute.operation = "ABSOLUTE"
    nodes.wire(geom, "Normal", absolute, 0)
    parts = nodes.node("ShaderNodeSeparateXYZ")
    nodes.wire(coord, "Object", parts, "Vector")
    weights = nodes.node("ShaderNodeSeparateXYZ")
    nodes.wire(absolute, "Vector", weights, "Vector")
    span = nodes.node("ShaderNodeMath")
    span.operation = "ADD"
    span_y = nodes.node("ShaderNodeMath")
    span_y.operation = "ADD"
    nodes.wire(weights, "Y", span_y, 0)
    nodes.wire(weights, "Z", span_y, 1)
    nodes.wire(weights, "X", span, 0)
    nodes.wire(span_y, "Value", span, 1)
    total = None
    for weight, along, up in (("X", "Y", "Z"), ("Y", "X", "Z"), ("Z", "X", "Y")):
        share = nodes.node("ShaderNodeMath")
        share.operation = "DIVIDE"
        nodes.wire(weights, weight, share, 0)
        nodes.wire(span, "Value", share, 1)
        made = nodes.node("ShaderNodeCombineXYZ")
        nodes.wire(parts, along, made, "X")
        nodes.wire(parts, up, made, "Y")
        scaled = nodes.node("ShaderNodeVectorMath")
        scaled.operation = "SCALE"
        nodes.wire(made, "Vector", scaled, 0)
        nodes.wire(share, "Value", scaled, "Scale")
        if total is None:
            total = scaled
            continue
        added = nodes.node("ShaderNodeVectorMath")
        added.operation = "ADD"
        nodes.wire(total, "Vector", added, 0)
        nodes.wire(scaled, "Vector", added, 1)
        total = added
    return total


def brick_node(nodes: Nodes, vector, scale: float, width: float, row: float, mortar: float,
               primary: tuple[float, float, float, float], secondary: tuple[float, float, float, float],
               mortar_color: tuple[float, float, float, float]):
    brick = nodes.node("ShaderNodeTexBrick", Scale=scale, Mortar_Size=mortar,
                       Mortar_Smooth=BRICK_MORTAR_SMOOTH, Brick_Width=width, Row_Height=row)
    brick.inputs["Color1"].default_value = primary
    brick.inputs["Color2"].default_value = secondary
    brick.inputs["Mortar"].default_value = mortar_color
    nodes.wire(vector, "Vector", brick, "Vector")
    return brick


def patterned_bsdf(nodes: Nodes, data: Material, texture, bump: float):
    bsdf = nodes.node("ShaderNodeBsdfPrincipled", Roughness=data.roughness, Metallic=data.metallic)
    nodes.wire(texture, "Color", bsdf, "Base Color")
    relief = nodes.node("ShaderNodeBump", Strength=bump, Distance=BRICK_BUMP_M)
    nodes.wire(texture, "Fac", relief, "Height")
    nodes.wire(relief, "Normal", bsdf, "Normal")
    color, strength = incandescence(nodes, data.emissivity)
    nodes.wire(color, "Color", bsdf, "Emission Color")
    nodes.wire(strength, 0, bsdf, "Emission Strength")
    return bsdf


def grain_surface(nodes: Nodes, data: Material, output) -> None:
    bsdf = nodes.node("ShaderNodeBsdfPrincipled", Roughness=data.roughness, Metallic=data.metallic)
    nodes.wire(bsdf, "BSDF", output, "Surface")
    coords = nodes.node("ShaderNodeTexCoord")
    texture = nodes.node("ShaderNodeTexNoise", Scale=1. / (data.grain_mm * MM),
                         Detail=GRAIN_DETAIL, Roughness=GRAIN_NOISE_ROUGHNESS)
    nodes.wire(coords, "Object", texture, "Vector")
    tone = nodes.node("ShaderNodeValToRGB")
    for marker, level, gain in zip(tone.color_ramp.elements, GRAIN_STOPS, GRAIN_GAINS):
        marker.position = level
        marker.color = rgba(data.color, gain)
    nodes.wire(texture, "Fac", tone, "Fac")
    nodes.wire(tone, "Color", bsdf, "Base Color")
    relief = nodes.node("ShaderNodeBump", Strength=GRAIN_BUMP, Distance=data.grain_mm * GRAIN_RELIEF)
    nodes.wire(texture, "Fac", relief, "Height")
    nodes.wire(relief, "Normal", bsdf, "Normal")
    color, strength = incandescence(nodes, data.emissivity)
    nodes.wire(color, "Color", bsdf, "Emission Color")
    nodes.wire(strength, 0, bsdf, "Emission Strength")


def soil_surface(nodes: Nodes, data: Material, output) -> None:
    bsdf = nodes.node("ShaderNodeBsdfPrincipled", Roughness=data.roughness, Metallic=data.metallic)
    nodes.wire(bsdf, "BSDF", output, "Surface")
    coords = nodes.node("ShaderNodeTexCoord")
    texture = nodes.node("ShaderNodeTexNoise", Scale=SOIL_SCALE, Detail=SOIL_DETAIL,
                         Roughness=GRAIN_NOISE_ROUGHNESS)
    nodes.wire(coords, "Object", texture, "Vector")
    tone = nodes.node("ShaderNodeValToRGB")
    tone.color_ramp.elements[0].position = GRAIN_STOPS[0]
    tone.color_ramp.elements[0].color = rgba(SOIL_DARK)
    tone.color_ramp.elements[1].position = GRAIN_STOPS[1]
    tone.color_ramp.elements[1].color = rgba(SOIL_LIGHT)
    nodes.wire(texture, "Fac", tone, "Fac")
    nodes.wire(tone, "Color", bsdf, "Base Color")
    relief = nodes.node("ShaderNodeBump", Strength=SOIL_BUMP, Distance=BRICK_BUMP_M)
    nodes.wire(texture, "Fac", relief, "Height")
    nodes.wire(relief, "Normal", bsdf, "Normal")
    color, strength = incandescence(nodes, data.emissivity)
    nodes.wire(color, "Color", bsdf, "Emission Color")
    nodes.wire(strength, 0, bsdf, "Emission Strength")


def coursed_surface(nodes: Nodes, data: Material, output) -> None:
    """Steep faces read as brick. Shallow upward faces read as darker tile."""
    geom = nodes.node("ShaderNodeNewGeometry")
    split = nodes.node("ShaderNodeSeparateXYZ")
    nodes.wire(geom, "Normal", split, "Vector")
    slope = nodes.node("ShaderNodeMath")
    slope.operation = "GREATER_THAN"
    nodes.wire(split, "Z", slope, 0)
    slope.inputs[1].default_value = ROOF_NORMAL_Z
    mortar = rgba(MORTAR_COLOR)
    vector = course_vector(nodes)
    brick = brick_node(nodes, vector, BRICK_SCALE, BRICK_WIDTH, BRICK_ROW, BRICK_MORTAR,
                       rgba(data.color, BRICK_LIGHT_GAIN), rgba(data.color, BRICK_DARK_GAIN), mortar)
    tile = brick_node(nodes, vector, TILE_SCALE, TILE_WIDTH, TILE_ROW, TILE_MORTAR,
                      rgba(TILE_COLOR, TILE_LIGHT_GAIN), rgba(TILE_COLOR, TILE_DARK_GAIN), mortar)
    wall = patterned_bsdf(nodes, data, brick, BRICK_BUMP)
    roof = patterned_bsdf(nodes, data, tile, TILE_BUMP)
    mix = nodes.node("ShaderNodeMixShader")
    nodes.wire(slope, "Value", mix, 0)
    nodes.wire(wall, "BSDF", mix, 1)
    nodes.wire(roof, "BSDF", mix, 2)
    nodes.wire(mix, "Shader", output, "Surface")


def metal_surface(nodes: Nodes, data: Material, output) -> None:
    bsdf = nodes.node("ShaderNodeBsdfPrincipled", Roughness=data.roughness, Metallic=data.metallic)
    nodes.wire(bsdf, "BSDF", output, "Surface")
    bsdf.inputs["Base Color"].default_value = rgba(data.color)
    color, strength = incandescence(nodes, data.emissivity)
    nodes.wire(color, "Color", bsdf, "Emission Color")
    nodes.wire(strength, 0, bsdf, "Emission Strength")


def surface_material(data: Material) -> bpy.types.Material:
    material = bpy.data.materials.new(data.name)
    material.use_nodes = True
    nodes = Nodes(material.node_tree)
    nodes.tree.nodes.clear()
    output = nodes.node("ShaderNodeOutputMaterial")
    if data.finish == COURSED:
        coursed_surface(nodes, data, output)
    elif data.finish == SOIL:
        soil_surface(nodes, data, output)
    elif data.finish == METAL:
        metal_surface(nodes, data, output)
    else:
        grain_surface(nodes, data, output)
    return material


def add_glow(existing: bpy.types.Material, emissivity: float) -> None:
    """Keep a photo shader and add thermal light from the kelvin attribute."""
    existing.use_nodes = True
    nodes = Nodes(existing.node_tree)
    for output in list(nodes.tree.nodes):
        if output.type != "OUTPUT_MATERIAL" or not output.inputs["Surface"].is_linked:
            continue
        prior = output.inputs["Surface"].links[0].from_socket
        color, strength = incandescence(nodes, emissivity)
        light = nodes.node("ShaderNodeEmission")
        nodes.wire(color, "Color", light, "Color")
        nodes.wire(strength, 0, light, "Strength")
        add = nodes.node("ShaderNodeAddShader")
        nodes.tree.links.new(prior, add.inputs[0])
        nodes.wire(light, 0, add, 1)
        nodes.wire(add, 0, output, "Surface")


class EnvironmentHeat:
    """Keep the original photo shader and add only thermal light on the same triangles."""

    def __init__(self, objects: list[bpy.types.Object], grid: Grid, default, ambient: float):
        self.samples = []
        self.ambient = ambient
        linked = set()
        material, shader = default
        for obj in objects:
            mesh = obj.data
            coords = np.empty((len(mesh.vertices), 3), np.float32)
            mesh.vertices.foreach_get("co", coords.ravel())
            matrix = np.array(obj.matrix_world)
            world = (coords @ matrix[:3, :3].T + matrix[:3, 3]) / MM
            vertices = np.flatnonzero(np.all((world >= grid.low) & (world < grid.high), axis=1))
            if not vertices.size:
                continue
            kelvin = np.full(len(coords), ambient, np.float32)
            mesh.attributes.new("kelvin", "FLOAT", "POINT").data.foreach_set("value", kelvin)
            self.samples.append((mesh, vertices, grid.indices(world[vertices]), kelvin))
            if not mesh.materials:
                mesh.materials.append(shader)
            for existing in mesh.materials:
                if existing == shader or existing in linked:
                    continue
                linked.add(existing)
                add_glow(existing, material.emissivity)

    def update(self, frame: Arrays):
        for mesh, vertices, ids, kelvin in self.samples:
            values = frame["surface"][ids]
            hot = (frame["owner"][ids] < 0) & (frame["void"][ids] < 1.) & (values > 700.)
            if hot.any() or kelvin.max() > 700.:
                kelvin[vertices] = np.where(hot, values, self.ambient)
                mesh.attributes["kelvin"].data.foreach_set("value", kelvin)
                mesh.update()


def lighting(spec: Scene, config: Config):
    scene = bpy.context.scene
    # Cycles path-traces the house on the CPU, so the solve keeps the GPU.
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 32
    scene.cycles.preview_samples = 8
    scene.cycles.use_denoising = True
    scene.cycles.use_preview_denoising = True
    scene.cycles.use_adaptive_sampling = True
    if hasattr(scene.cycles, "preview_denoising_start_sample"):
        scene.cycles.preview_denoising_start_sample = 1
    addon = bpy.context.preferences.addons.get("cycles")
    try:
        if addon is not None and hasattr(addon.preferences, "compute_device_type"):
            addon.preferences.compute_device_type = "NONE"
    except (TypeError, ValueError):
        pass
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = VIEW_EXPOSURE
    scene.world = bpy.data.worlds.new("Atmosphere")
    scene.world.use_nodes = True
    nodes = Nodes(scene.world.node_tree)
    nodes.tree.nodes.clear()
    # No lamp: the overcast sky dome lights solids and air alike, so no hard shadow falls
    # from the solids alone. The sun angles only tint the sky; physics never reads them.
    altitude, azimuth, _power = spec.sun
    sky = nodes.node("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_elevation, sky.sun_rotation = math.radians(altitude), math.radians(azimuth)
    sky.sun_disc = False
    dome = nodes.node("ShaderNodeBackground", Strength=SKY_LIGHT)
    nodes.wire(sky, "Color", dome, "Color")
    nodes.wire(dome, "Background", nodes.node("ShaderNodeOutputWorld"), "Surface")
    # EEVEE would turn the brightest sky patch into a shadowing sun; keep the dome soft.
    if hasattr(scene.world, "use_sun_shadow"):
        scene.world.use_sun_shadow = False
    if hasattr(scene.world, "sun_threshold"):
        scene.world.sun_threshold = 1e4



AIR_VOXEL_MM = 50.
AIR_PAD = 2
AIR_REACH = 2
AIR_FLOOR = 1e-3
AIR_FILES = 2
AIR_FOLDER = "forgecad-air"
AIR_CACHE_MB = 256
STREAM_ACROSS = 15
STREAM_HEIGHT = 5
STREAM_CAVITY_TARGET = 90
STREAM_MIN_SPEED = 0.005
STREAM_SIDES = 5
TRACER_ACROSS = 11
TRACER_HEIGHT = 4
TRACER_CAVITY_TARGET = 20
TRACER_DENSITY = 5.4
TRACER_FLOOR = 0.02
# Heat ramp: kelvin above ambient to the color of the glow, warm amber through orange to white.
HEAT_STOPS = (0., 60., 250., 600., 1200.)
HEAT_COLORS = ((0.50, 0.08, 0.01), (0.85, 0.20, 0.02), (1.00, 0.38, 0.05), (1.00, 0.58, 0.18), (1.00, 0.80, 0.50))


def _resample(field: np.ndarray, factor: int, axis: int) -> np.ndarray:
    """Cell-centred linear resample by a whole factor along one axis."""
    count = field.shape[axis]
    at = np.clip((np.arange(count * factor) + HALF) / factor - HALF, 0., count - 1.)
    low = np.floor(at).astype(np.intp)
    high = np.minimum(low + 1, count - 1)
    shape = [1] * field.ndim
    shape[axis] = -1
    weight = (at - low).reshape(shape).astype(np.float32)
    return np.take(field, low, axis) * (1. - weight) + np.take(field, high, axis) * weight


def _box(field: np.ndarray, width: int, axis: int) -> np.ndarray:
    """Running mean over width voxels. After the linear resample it rounds every kink."""
    if width < 2:
        return field
    pad = [(0, 0)] * field.ndim
    pad[axis] = (width // 2, width - 1 - width // 2)
    total = np.cumsum(np.pad(field, pad, mode="edge"), axis=axis, dtype=np.float32)
    total = np.concatenate((np.zeros_like(np.take(total, [0], axis)), total), axis)
    size = total.shape[axis]
    return ((np.take(total, np.arange(width, size), axis) - np.take(total, np.arange(0, size - width), axis))
            / width)


def _refine(field: np.ndarray, factor: int) -> np.ndarray:
    for axis in range(3):
        field = _box(_resample(field, factor, axis), factor, axis)
    return field


def _into_solids(field: np.ndarray, air: np.ndarray) -> np.ndarray:
    """Solid cells take the mean of their air neighbours, so the gas runs smooth up to every wall.

    The opaque surface hides whatever lies inside the solid. A zero there would darken a rim of
    gas along each wall.
    """
    value = np.where(air, field, 0.).astype(np.float32)
    known = air.astype(np.float32)
    for _ in range(AIR_REACH):
        v, k = np.pad(value * known, 1), np.pad(known, 1)
        total = v[2:, 1:-1, 1:-1] + v[:-2, 1:-1, 1:-1] + v[1:-1, 2:, 1:-1] + v[1:-1, :-2, 1:-1] \
            + v[1:-1, 1:-1, 2:] + v[1:-1, 1:-1, :-2]
        weight = k[2:, 1:-1, 1:-1] + k[:-2, 1:-1, 1:-1] + k[1:-1, 2:, 1:-1] + k[1:-1, :-2, 1:-1] \
            + k[1:-1, 1:-1, 2:] + k[1:-1, 1:-1, :-2]
        grow = (known == 0.) & (weight > 0.)
        value = np.where(grow, total / np.maximum(weight, 1.), value)
        known = np.where(grow, 1., known)
    return value


def air_signals(grid: Grid, data: Arrays) -> dict[str, np.ndarray]:
    """What the air carries per cell, zero for still ambient air, as (z, y, x) arrays."""
    nx, ny, nz = (int(v) for v in grid.shape)
    shape = (nz, ny, nx)

    def cube(flat) -> np.ndarray:
        return np.asarray(flat, np.float32).reshape(shape)

    gas = np.asarray(data["gas"], np.float32)
    air = np.asarray(data["material"]).reshape(shape) == 0
    oxygen = cube(gas[:, GAS_OXYGEN])
    vapor = cube(gas[:, GAS_VAPOR])
    full = max(float(np.median(oxygen[air])), 1e-4)
    wind = np.asarray(data["wind"], np.float32).reshape(3)
    velocity = np.asarray(data["velocity"], np.float32).reshape(shape + (3,))
    radiation = cube(data["radiation"]) if "radiation" in data else np.zeros(shape, np.float32)
    raw = {
        "heat": np.maximum(cube(data["temperature"]) - (AIR_AMBIENT_C + K0), 0.),
        "spent": np.clip(1. - oxygen / full, 0., 1.),
        "stir": np.linalg.norm(velocity - wind, axis=-1) / max(float(np.linalg.norm(wind)), 0.5),
        "vapor": np.maximum(vapor - float(np.median(vapor[air])), 0.),
        "fuel": np.maximum(cube(gas[:, GAS_FUEL]), 0.),
        "flame": np.maximum(cube(data["flame"]), 0.),
        "radiation": radiation,
    }
    return {name: _into_solids(field, air) for name, field in raw.items()}


def air_look(grid: Grid, data: Arrays,
             tracer: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Density, scatter color and glow per voxel, (x, y, z) ordered for OpenVDB.

    Every signal is refined from the solver cells to voxels of about AIR_VOXEL_MM, so the gas
    is one smooth field. Still ambient air has density zero and leaves the voxel inactive.
    """
    factor = max(1, round(float(grid.step) / AIR_VOXEL_MM))
    shape = tuple((int(v) + 2 * AIR_PAD) * factor for v in grid.shape)
    signals = air_signals(grid, data)
    if tracer is not None and tracer.any():
        nx, ny, nz = (int(v) for v in grid.shape)
        air = np.asarray(data["material"]).reshape((nz, ny, nx)) == 0
        signals["tracer"] = _into_solids(tracer, air)
    # A field the solver leaves at zero stays one zero instead of a full grid of them.
    s = {name: _refine(np.pad(field, AIR_PAD).transpose(2, 1, 0), factor) if field.any() else np.float32(0.)
         for name, field in signals.items()}
    heat = s["heat"]
    warm = 1. - np.exp(-heat / 120.)
    hot = np.clip(heat / 900., 0., 1.)
    fire = 1. - np.exp(-s["flame"] / 2.e4)
    rad = np.sign(s["radiation"]) * np.clip((np.abs(s["radiation"]) - 2.e4) / 1.6e5, 0., 1.)
    # Density per metre and scatter color of each thing the air carries.
    parts = [(1.2 * warm, (1.00, 0.70, 0.45)),
             (1.5 * np.clip(s["spent"], 0., 1.), (0.55, 0.55, 0.57)),
             (0.08 * np.clip((s["stir"] - 0.3) / 0.7, 0., 1.), (0.80, 0.90, 1.00)),
             (3.0 * (1. - np.exp(-s["vapor"] / 0.004)), (0.95, 0.95, 0.97)),
             (1.5 * (1. - np.exp(-s["fuel"] / 0.004)), (0.85, 0.70, 0.25)),
             (0.5 * fire, (1.00, 0.80, 0.50))]
    if "tracer" in s:
        smoke = np.clip((s["tracer"] - TRACER_FLOOR) / (0.46 - TRACER_FLOOR), 0., 1.)
        parts.append((TRACER_DENSITY * smoke, (0.12, 0.36, 0.74)))
    density = np.zeros(shape, np.float32)
    for part, _tint in parts:
        density += part
    active = density >= AIR_FLOOR
    density[~active] = 0.

    def on(field) -> np.ndarray:
        return field[active] if np.ndim(field) else np.asarray(field)

    color = np.zeros(shape + (3,), np.float32)
    glow = np.zeros(shape + (3,), np.float32)
    mix = sum(on(part)[..., None] * np.array(tint, np.float32) for part, tint in parts)
    color[active] = mix / density[active][..., None]
    shine = on(heat)
    ramp = np.stack([np.interp(shine, HEAT_STOPS, [c[k] for c in HEAT_COLORS]) for k in range(3)], -1)
    lit = ramp * (8. * on(warm) ** 2 + 60. * on(hot))[..., None]
    lit = lit + np.array((1.00, 0.85, 0.55), np.float32) * (12. * on(fire))[..., None]
    lit = lit + np.where(on(rad)[..., None] >= 0., np.array((0.90, 0.15, 0.05)), np.array((0.20, 0.40, 1.00))) \
        * (0.8 * np.abs(on(rad)))[..., None]
    glow[active] = lit
    return density, color, glow, factor



def _air_material() -> bpy.types.Material:
    """Principled Volume read from the named grids. No Blender simulation drives it."""
    material = bpy.data.materials.new("Air volume")
    material.use_nodes = True
    nodes = Nodes(material.node_tree)
    nodes.tree.nodes.clear()
    gas = nodes.node("ShaderNodeVolumePrincipled", Anisotropy=0.3, Emission_Strength=1.)
    nodes.wire(nodes.attribute("density"), "Fac", gas, "Density")
    nodes.wire(nodes.attribute("color"), "Color", gas, "Color")
    nodes.wire(nodes.attribute("glow"), "Color", gas, "Emission Color")
    nodes.wire(gas, "Volume", nodes.node("ShaderNodeOutputMaterial"), "Volume")
    return material


class AirVolume:
    """The solver's air written as OpenVDB grids and shown as a Blender Volume object.

    Each update writes a new file and points the volume at it. Blender caches a volume file by
    its path, so rewriting one file in place would keep showing the old grids.
    """

    def __init__(self):
        import openvdb
        self.vdb = openvdb
        # Blender's session folder, which Blender empties when it quits.
        self.folder = Path(bpy.app.tempdir) / AIR_FOLDER
        self.folder.mkdir(parents=True, exist_ok=True)
        # Blender keeps each VDB file it loaded in its memory cache, 4 GB by default, and every
        # update is a new file. A small cache keeps the session flat. Not saved to the preferences.
        preferences = bpy.context.preferences
        preferences.system.memory_cache_limit = AIR_CACHE_MB
        preferences.is_dirty = False
        self.obj = None
        self.serial = 0
        self.files = []

    def _grid(self, kind, name: str, values: np.ndarray, voxel: float):
        grid = kind()
        grid.copyFromArray(values)
        grid.name = name
        grid.transform = self.vdb.createLinearTransform(voxelSize=voxel)
        return grid

    def update(self, grid: Grid, data: Arrays, tracer: np.ndarray | None = None) -> None:
        clock = time.perf_counter()
        density, color, glow, factor = air_look(grid, data, tracer)
        voxel = float(grid.step) * MM / factor
        self.serial += 1
        path = self.folder / f"air-{self.serial:06d}.vdb"
        self.vdb.write(str(path), grids=[self._grid(self.vdb.FloatGrid, "density", density, voxel),
                                         self._grid(self.vdb.Vec3SGrid, "color", color, voxel),
                                         self._grid(self.vdb.Vec3SGrid, "glow", glow, voxel)])
        if self.obj is None:
            volume = bpy.data.volumes.new("Air")
            volume.filepath = str(path)
            volume.materials.append(_air_material())
            self.obj = link("Air", volume)
            # A voxel centre sits on its index, so the first voxel centre lands on the first cell's.
            origin = (np.asarray(grid.low, float) - AIR_PAD * float(grid.step)) * MM + HALF * voxel
            self.obj.location = Vector(origin.tolist())
        else:
            self.obj.data.filepath = str(path)
        self.files.append(path)
        while len(self.files) > AIR_FILES:
            self.files.pop(0).unlink()
        shown = int(np.count_nonzero(density))
        print(f"Air volume {density.shape[0]}x{density.shape[1]}x{density.shape[2]} voxels of "
              f"{voxel / MM:.0f} mm, {shown} active, peak density {float(density.max()):.2f}, "
              f"written in {time.perf_counter() - clock:.3f} s", flush=True)


def _wind_basis(wind: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    w = np.asarray(wind, np.float32).reshape(3)
    horiz = np.array((float(w[0]), float(w[1]), 0.), np.float32)
    speed = float(np.linalg.norm(horiz))
    w_dir = horiz / speed if speed > 0.05 else np.array((1., 0., 0.), np.float32)
    w_perp = np.array((-w_dir[1], w_dir[0], 0.), np.float32)
    return w_dir, w_perp, max(float(np.linalg.norm(w)), 0.5)


def _rake_bounds(grid: Grid, subject_box: tuple[np.ndarray, np.ndarray] | None,
                 w_dir: np.ndarray, w_perp: np.ndarray):
    lo_g = np.asarray(grid.low, np.float32) * MM
    hi_g = np.asarray(grid.high, np.float32) * MM
    if subject_box is not None:
        lo_s, hi_s = (np.asarray(subject_box[0], np.float32), np.asarray(subject_box[1], np.float32))
    else:
        lo_s, hi_s = lo_g, hi_g
    corners = np.array([(x, y, z) for x in (lo_s[0], hi_s[0])
                        for y in (lo_s[1], hi_s[1])
                        for z in (lo_s[2], hi_s[2])], np.float32)
    u_vals = corners @ w_dir
    v_vals = corners @ w_perp
    return lo_g, hi_g, lo_s, hi_s, float(u_vals.min()), float(u_vals.max()), float(v_vals.min()), float(v_vals.max())


def _sample_trilinear(field: np.ndarray, ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> np.ndarray:
    nz, ny, nx = field.shape[:3]
    x = np.clip(ix, 0., nx - 1.0001)
    y = np.clip(iy, 0., ny - 1.0001)
    z = np.clip(iz, 0., nz - 1.0001)
    x0 = np.floor(x).astype(np.intp)
    y0 = np.floor(y).astype(np.intp)
    z0 = np.floor(z).astype(np.intp)
    x1 = np.minimum(x0 + 1, nx - 1)
    y1 = np.minimum(y0 + 1, ny - 1)
    z1 = np.minimum(z0 + 1, nz - 1)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    fz = (z - z0).astype(np.float32)
    if field.ndim == 4:
        fx, fy, fz = fx[..., None], fy[..., None], fz[..., None]
    c000 = field[z0, y0, x0]
    c100 = field[z0, y0, x1]
    c010 = field[z0, y1, x0]
    c110 = field[z0, y1, x1]
    c001 = field[z1, y0, x0]
    c101 = field[z1, y0, x1]
    c011 = field[z1, y1, x0]
    c111 = field[z1, y1, x1]
    c00 = c000 * (1. - fx) + c100 * fx
    c10 = c010 * (1. - fx) + c110 * fx
    c01 = c001 * (1. - fx) + c101 * fx
    c11 = c011 * (1. - fx) + c111 * fx
    c0 = c00 * (1. - fy) + c10 * fy
    c1 = c01 * (1. - fy) + c11 * fy
    return c0 * (1. - fz) + c1 * fz


def _stream_material() -> bpy.types.Material:
    existing = bpy.data.materials.get("Wind streamlines")
    if existing is not None:
        return existing
    material = bpy.data.materials.new("Wind streamlines")
    material.use_nodes = True
    nodes = Nodes(material.node_tree)
    nodes.tree.nodes.clear()
    color = nodes.attribute("stream_color")
    bsdf = nodes.node("ShaderNodeBsdfPrincipled", Roughness=0.35, Emission_Strength=0.18)
    nodes.wire(color, "Color", bsdf, "Base Color")
    nodes.wire(color, "Color", bsdf, "Emission Color")
    nodes.wire(bsdf, "BSDF", nodes.node("ShaderNodeOutputMaterial"), "Surface")
    return material


def _speed_rgba(ratio: np.ndarray) -> np.ndarray:
    """Map speed / |wind| to deep indigo (slow interior eddies) -> cobalt -> teal (ambient) -> orange-red (accelerated)."""
    stops = np.array((0.03, 0.28, 0.78, 1.18), np.float32)
    r = np.interp(ratio, stops, (0.18, 0.00, 0.00, 0.96)).astype(np.float32)
    g = np.interp(ratio, stops, (0.04, 0.24, 0.58, 0.26)).astype(np.float32)
    b = np.interp(ratio, stops, (0.76, 0.90, 0.56, 0.02)).astype(np.float32)
    a = np.ones_like(r)
    return np.stack((r, g, b, a), axis=-1)


def _interior_cavity_mask(grid: Grid, air: np.ndarray,
                          subject_box: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
    """Detect sheltered interior air cells (e.g., brick forge hearth) bounded by solid walls."""
    nz, ny, nx = air.shape
    step_m = float(grid.step) * MM
    lo_g = np.asarray(grid.low, np.float32) * MM
    if subject_box is None:
        return np.zeros_like(air, dtype=bool)
    lo_s, hi_s = (np.asarray(subject_box[0], np.float32), np.asarray(subject_box[1], np.float32))
    ix0 = max(1, int(math.floor((float(lo_s[0]) - float(lo_g[0])) / step_m)))
    ix1 = min(nx - 1, int(math.ceil((float(hi_s[0]) - float(lo_g[0])) / step_m)))
    iy0 = max(1, int(math.floor((float(lo_s[1]) - float(lo_g[1])) / step_m)))
    iy1 = min(ny - 1, int(math.ceil((float(hi_s[1]) - float(lo_g[1])) / step_m)))
    iz0 = max(1, int(math.floor((float(lo_s[2]) + 0.5 * step_m - float(lo_g[2])) / step_m)))
    iz1 = min(nz - 1, int(math.ceil((float(hi_s[2]) - 0.5 * step_m - float(lo_g[2])) / step_m)))
    if ix1 <= ix0 or iy1 <= iy0 or iz1 <= iz0:
        return np.zeros_like(air, dtype=bool)

    solid = (~air).astype(np.int32)
    r_xy = max(4, min(28, int(round(0.55 / step_m))))
    r_z = max(3, min(20, int(round(0.45 / step_m))))

    # Cumulative sums along X, Y, Z give O(N) horizontal wall-enclosure checks.
    cx = np.pad(np.cumsum(solid, axis=2), ((0, 0), (0, 0), (1, 0)))
    x_idx = np.arange(nx)
    solid_px = (cx[:, :, np.minimum(nx, x_idx + 1 + r_xy)] - cx[:, :, x_idx + 1]) > 0
    solid_nx = (cx[:, :, x_idx] - cx[:, :, np.maximum(0, x_idx - r_xy)]) > 0

    cy = np.pad(np.cumsum(solid, axis=1), ((0, 0), (1, 0), (0, 0)))
    y_idx = np.arange(ny)
    solid_py = (cy[:, np.minimum(ny, y_idx + 1 + r_xy), :] - cy[:, y_idx + 1, :]) > 0
    solid_ny = (cy[:, y_idx, :] - cy[:, np.maximum(0, y_idx - r_xy), :]) > 0

    cz = np.pad(np.cumsum(solid, axis=0), ((1, 0), (0, 0), (0, 0)))
    z_idx = np.arange(nz)
    solid_below = (cz[z_idx, :, :] - cz[np.maximum(0, z_idx - r_z), :, :]) > 0

    n_sides = (solid_px.astype(np.int8) + solid_nx.astype(np.int8)
               + solid_py.astype(np.int8) + solid_ny.astype(np.int8))
    enclosed = (n_sides >= 3) | (solid_px & solid_nx) | (solid_py & solid_ny)
    in_box = np.zeros_like(air, dtype=bool)
    in_box[iz0:iz1, iy0:iy1, ix0:ix1] = True
    return air & in_box & solid_below & enclosed


def _sample_cavity_seeds(grid: Grid, cavity_mask: np.ndarray, target: int) -> np.ndarray:
    """Sample up to ~target evenly spaced 3D world-space seed points inside cavity_mask."""
    coords = np.argwhere(cavity_mask)  # (N, 3) as (z, y, x)
    if len(coords) == 0 or target <= 0:
        return np.empty((0, 3), np.float32)
    if len(coords) > target:
        stride = max(1, int(round((len(coords) / float(target)) ** (1.0 / 3.0))))
        sub = coords[((coords[:, 0] % stride == 0) & (coords[:, 1] % stride == 0) & (coords[:, 2] % stride == 0))]
        if len(sub) < max(8, target // 3):
            step = max(1, len(coords) // target)
            sub = coords[::step]
        coords = sub
    if len(coords) > int(target * 1.4):
        idx = np.linspace(0, len(coords) - 1, target, dtype=np.intp)
        coords = coords[idx]
    step_m = float(grid.step) * MM
    lo_g = np.asarray(grid.low, np.float32) * MM
    wx = lo_g[0] + (coords[:, 2].astype(np.float32) + 0.5) * step_m
    wy = lo_g[1] + (coords[:, 1].astype(np.float32) + 0.5) * step_m
    wz = lo_g[2] + (coords[:, 0].astype(np.float32) + 0.5) * step_m
    return np.stack((wx, wy, wz), axis=-1)


class WindStreamlines:
    """3D speed-colored streamlines integrated through the live solver velocity field."""

    def __init__(self):
        self.obj = None

    def hide(self) -> None:
        if self.obj is not None:
            self.obj.hide_viewport = True
            self.obj.hide_render = True

    @staticmethod
    def _integrate(seeds: np.ndarray, vel_air: np.ndarray, air: np.ndarray,
                   lo_g: np.ndarray, hi_g: np.ndarray, step_m: float,
                   sign: float, max_steps: int) -> tuple[list[list[np.ndarray]], list[list[float]]]:
        nz, ny, nx = air.shape
        pts = seeds.copy()
        n_lines = len(pts)
        ds = 0.45 * step_m
        active = np.ones(n_lines, dtype=bool)
        idx0 = np.clip(np.floor((pts - lo_g) / step_m).astype(np.intp), 0, (nx - 1, ny - 1, nz - 1))
        active &= air[idx0[:, 2], idx0[:, 1], idx0[:, 0]]
        traces: list[list[np.ndarray]] = [[] for _ in range(n_lines)]
        speeds: list[list[float]] = [[] for _ in range(n_lines)]

        def sample_v(p_arr: np.ndarray) -> np.ndarray:
            g = (p_arr - lo_g) / step_m - 0.5
            return _sample_trilinear(vel_air, g[:, 0], g[:, 1], g[:, 2])

        for _ in range(max_steps):
            if not active.any():
                break
            ids = np.flatnonzero(active)
            p_cur = pts[ids]
            v1 = sample_v(p_cur)
            s1 = np.linalg.norm(v1, axis=-1)
            ok1 = s1 >= STREAM_MIN_SPEED
            if not ok1.any():
                active[ids] = False
                break
            for k, line_id in enumerate(ids):
                if ok1[k]:
                    traces[line_id].append(p_cur[k].copy())
                    speeds[line_id].append(float(s1[k]))
                else:
                    active[line_id] = False
            ids = ids[ok1]
            p_cur = p_cur[ok1]
            d1 = (sign * v1[ok1]) / s1[ok1, None]
            p_mid = p_cur + 0.5 * ds * d1
            v2 = sample_v(p_mid)
            s2 = np.linalg.norm(v2, axis=-1)
            ok2 = s2 >= STREAM_MIN_SPEED
            p_next = p_cur.copy()
            p_next[ok2] = p_cur[ok2] + ds * ((sign * v2[ok2]) / s2[ok2, None])
            in_box = np.all((p_next >= lo_g + 0.5 * step_m) & (p_next <= hi_g - 0.5 * step_m), axis=-1)
            idx_n = np.clip(np.floor((p_next - lo_g) / step_m).astype(np.intp), 0, (nx - 1, ny - 1, nz - 1))
            in_air = air[idx_n[:, 2], idx_n[:, 1], idx_n[:, 0]]
            keep = ok2 & in_box & in_air
            pts[ids[keep]] = p_next[keep]
            active[ids[~keep]] = False
        return traces, speeds

    def update(self, grid: Grid, data: Arrays,
               subject_box: tuple[np.ndarray, np.ndarray] | None) -> None:
        clock = time.perf_counter()
        nx, ny, nz = (int(v) for v in grid.shape)
        step_m = float(grid.step) * MM
        air = np.asarray(data["material"]).reshape((nz, ny, nx)) == 0
        vel = np.asarray(data["velocity"], np.float32).reshape((nz, ny, nx, 3))
        vel_air = np.where(air[..., None], vel, 0.0)
        w_dir, w_perp, w_ref = _wind_basis(data["wind"])
        lo_g, hi_g, lo_s, hi_s, u_min, u_max, v_min, v_max = _rake_bounds(grid, subject_box, w_dir, w_perp)
        u_seed = u_min - max(0.20, 3.0 * step_m)
        vs = np.linspace(v_min, v_max, STREAM_ACROSS, dtype=np.float32)
        z_lo = max(float(lo_s[2]) + 0.03, float(lo_g[2]) + 1.1 * step_m, 0.03)
        z_hi = min(float(hi_s[2]) + 0.03, float(hi_g[2]) - 1.5 * step_m)
        zs = np.linspace(z_lo, max(z_hi, z_lo + 0.1), STREAM_HEIGHT, dtype=np.float32)
        rake_seeds = []
        for z in zs:
            for v in vs:
                p = u_seed * w_dir + v * w_perp + np.array((0., 0., float(z)), np.float32)
                p = np.clip(p, lo_g + 0.75 * step_m, hi_g - 0.75 * step_m)
                rake_seeds.append(p)
        rake_pts = np.asarray(rake_seeds, np.float32)
        ds = 0.45 * step_m
        span = float(np.linalg.norm(hi_g - lo_g))
        max_steps = max(48, min(320, int(math.ceil(1.55 * span / ds))))

        traces, speeds = self._integrate(rake_pts, vel_air, air, lo_g, hi_g, step_m, 1.0, max_steps)
        is_cavity = [False] * len(traces)

        # Interior cavity seeds: integrate both forward and backward to reveal hearth eddies.
        cavity_mask = _interior_cavity_mask(grid, air, subject_box)
        cavity_pts = _sample_cavity_seeds(grid, cavity_mask, STREAM_CAVITY_TARGET)
        n_cavity_kept = 0
        if len(cavity_pts):
            cav_steps = max(40, min(220, int(math.ceil(1.0 * span / ds))))
            fwd_t, fwd_s = self._integrate(cavity_pts, vel_air, air, lo_g, hi_g, step_m, 1.0, cav_steps)
            bwd_t, bwd_s = self._integrate(cavity_pts, vel_air, air, lo_g, hi_g, step_m, -1.0, cav_steps)
            for ft, fs, bt, bs in zip(fwd_t, fwd_s, bwd_t, bwd_s):
                if len(bt) > 1 and len(ft) >= 1:
                    comb_t = bt[:0:-1] + ft
                    comb_s = bs[:0:-1] + fs
                elif len(ft) >= len(bt):
                    comb_t, comb_s = ft, fs
                else:
                    comb_t, comb_s = bt[::-1], bs[::-1]
                if len(comb_t) >= 4:
                    n_cavity_kept += 1
                    traces.append(comb_t)
                    speeds.append(comb_s)
                    is_cavity.append(True)

        # Build one crisp tube mesh; cavity streamlines are slightly bolder than outer rake threads.
        r_ext = max(0.0024, 0.068 * step_m)
        r_cav = max(0.0036, 0.105 * step_m)
        angles = np.linspace(0., 2. * math.pi, STREAM_SIDES, endpoint=False, dtype=np.float32)
        cos_a, sin_a = np.cos(angles), np.sin(angles)
        all_verts = []
        all_faces = []
        all_colors = []
        vert_offset = 0
        kept_lines = 0
        for pts_list, spd_list, cav_flag in zip(traces, speeds, is_cavity):
            radius = r_cav if cav_flag else r_ext
            if len(pts_list) < 4:
                continue
            kept_lines += 1
            P = np.asarray(pts_list, np.float32)
            S = np.asarray(spd_list, np.float32)
            n = len(P)
            T = np.empty_like(P)
            T[0] = P[1] - P[0]
            T[-1] = P[-1] - P[-2]
            T[1:-1] = P[2:] - P[:-2]
            T /= np.maximum(np.linalg.norm(T, axis=-1, keepdims=True), 1e-6)
            ref = np.array((0., 0., 1.), np.float32) if abs(float(T[0, 2])) < 0.9 else np.array((0., 1., 0.), np.float32)
            N = np.cross(T[0], ref)
            N /= max(float(np.linalg.norm(N)), 1e-6)
            rings = np.empty((n, STREAM_SIDES, 3), np.float32)
            for i in range(n):
                if i > 0:
                    N = N - float(np.dot(N, T[i])) * T[i]
                    n_len = float(np.linalg.norm(N))
                    if n_len < 1e-5:
                        alt = np.array((0., 0., 1.), np.float32) if abs(float(T[i, 2])) < 0.9 else np.array((1., 0., 0.), np.float32)
                        N = np.cross(T[i], alt)
                        n_len = max(float(np.linalg.norm(N)), 1e-6)
                    N /= n_len
                B = np.cross(T[i], N)
                rings[i] = P[i] + radius * (cos_a[:, None] * N + sin_a[:, None] * B)
            all_verts.append(rings.reshape(-1, 3))
            rgba_ring = np.repeat(_speed_rgba(S / w_ref), STREAM_SIDES, axis=0)
            all_colors.append(rgba_ring)
            i_idx = np.arange(n - 1, dtype=np.int32)[:, None]
            k_idx = np.arange(STREAM_SIDES, dtype=np.int32)[None, :]
            k_next = (k_idx + 1) % STREAM_SIDES
            v00 = vert_offset + i_idx * STREAM_SIDES + k_idx
            v01 = vert_offset + i_idx * STREAM_SIDES + k_next
            v11 = vert_offset + (i_idx + 1) * STREAM_SIDES + k_next
            v10 = vert_offset + (i_idx + 1) * STREAM_SIDES + k_idx
            all_faces.append(np.stack((v00, v01, v11, v10), axis=-1).reshape(-1, 4))
            vert_offset += n * STREAM_SIDES

        if not all_verts:
            self.hide()
            return
        verts = np.concatenate(all_verts, axis=0)
        faces = np.concatenate(all_faces, axis=0)
        colors = np.concatenate(all_colors, axis=0)
        mesh = bpy.data.meshes.new("Wind Streamlines")
        mesh.from_pydata(verts.tolist(), [], faces.tolist())
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        attr = mesh.color_attributes.new("stream_color", "FLOAT_COLOR", "POINT")
        attr.data.foreach_set("color", colors.ravel().tolist())
        mesh.materials.append(_stream_material())
        mesh.update()
        if self.obj is None:
            self.obj = link("Wind Streamlines", mesh)
        else:
            old = self.obj.data
            self.obj.data = mesh
            if old.users == 0:
                bpy.data.meshes.remove(old)
        self.obj.hide_viewport = False
        self.obj.hide_render = False
        print(f"Wind streamlines: {kept_lines} lines ({n_cavity_kept} cavity), {len(verts)} verts "
              f"in {time.perf_counter() - clock:.3f} s", flush=True)


class WindSmokeTracer:
    """Upwind + interior cavity smoke tracer ribbons advected through the live velocity field."""

    def __init__(self):
        self.field: np.ndarray | None = None
        self.last_frame: int | None = None
        self._coords: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._shape: tuple[int, int, int] | None = None
        self._emitter: np.ndarray | None = None
        self._emitter_key = None
        self._gpu = None

    def reset(self) -> None:
        self.field = None
        self.last_frame = None
        self._emitter = None
        self._emitter_key = None
        if self._gpu is not None:
            self._gpu.reset()

    def _build_emitter(self, grid: Grid, air: np.ndarray,
                       subject_box: tuple[np.ndarray, np.ndarray] | None,
                       w_dir: np.ndarray, w_perp: np.ndarray) -> tuple[np.ndarray, float, float, int]:
        nz, ny, nx = air.shape
        step_m = float(grid.step) * MM
        lo_g, hi_g, lo_s, hi_s, u_min, u_max, v_min, v_max = _rake_bounds(grid, subject_box, w_dir, w_perp)
        u_emit = u_min - max(0.18, 2.8 * step_m)
        vs = np.linspace(v_min - 0.06, v_max + 0.06, TRACER_ACROSS, dtype=np.float32)
        z_lo = max(float(lo_s[2]) + 0.04, float(lo_g[2]) + 1.1 * step_m, 0.04)
        z_hi = min(float(hi_s[2]) - 0.03, float(hi_g[2]) - 1.5 * step_m)
        zs = np.linspace(z_lo, max(z_hi, z_lo + 0.08), TRACER_HEIGHT, dtype=np.float32)
        x_g, y_g, z_g = self._coords
        wx = lo_g[0] + (x_g + 0.5) * step_m
        wy = lo_g[1] + (y_g + 0.5) * step_m
        wz = lo_g[2] + (z_g + 0.5) * step_m
        r2 = max(0.023, 0.95 * step_m) ** 2
        emitter = np.zeros((nz, ny, nx), np.float32)
        # Compute each small Gaussian emitter only over its local bounding box for speed.
        rad_cells = max(2, int(math.ceil(math.sqrt(r2 * 3.0) / step_m)))

        def stamp(p: np.ndarray, gain: float):
            cx = int(round((float(p[0]) - float(lo_g[0])) / step_m - 0.5))
            cy = int(round((float(p[1]) - float(lo_g[1])) / step_m - 0.5))
            cz = int(round((float(p[2]) - float(lo_g[2])) / step_m - 0.5))
            x0, x1 = max(0, cx - rad_cells), min(nx, cx + rad_cells + 1)
            y0, y1 = max(0, cy - rad_cells), min(ny, cy + rad_cells + 1)
            z0, z1 = max(0, cz - rad_cells), min(nz, cz + rad_cells + 1)
            if x0 >= x1 or y0 >= y1 or z0 >= z1:
                return
            d2 = ((wx[z0:z1, y0:y1, x0:x1] - p[0]) ** 2
                  + (wy[z0:z1, y0:y1, x0:x1] - p[1]) ** 2
                  + (wz[z0:z1, y0:y1, x0:x1] - p[2]) ** 2)
            blob = (gain * np.exp(-d2 / (0.65 * r2))).astype(np.float32)
            emitter[z0:z1, y0:y1, x0:x1] = np.maximum(emitter[z0:z1, y0:y1, x0:x1], blob)

        for z in zs:
            for v in vs:
                p = u_emit * w_dir + v * w_perp + np.array((0., 0., float(z)), np.float32)
                p = np.clip(p, lo_g + 0.75 * step_m, hi_g - 0.75 * step_m)
                stamp(p, 1.0)

        cavity_mask = _interior_cavity_mask(grid, air, subject_box)
        cavity_pts = _sample_cavity_seeds(grid, cavity_mask, TRACER_CAVITY_TARGET)
        for p in cavity_pts:
            stamp(p, 1.0)

        emitter = np.where((emitter > 0.10) & air, emitter, 0.0).astype(np.float32)
        return emitter, u_min, u_max, len(cavity_pts)

    def step(self, grid: Grid, data: Arrays, frame: int, fps: float,
             subject_box: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
        clock = time.perf_counter()
        nx, ny, nz = (int(v) for v in grid.shape)
        shape = (nz, ny, nx)
        step_m = float(grid.step) * MM
        air = np.asarray(data["material"]).reshape(shape) == 0
        vel = np.asarray(data["velocity"], np.float32).reshape(shape + (3,))
        vel_air = np.where(air[..., None], vel, 0.0)
        if self._shape != shape or self._coords is None:
            self.field = np.zeros(shape, np.float32)
            self._shape = shape
            z_g, y_g, x_g = np.meshgrid(np.arange(nz, dtype=np.float32),
                                        np.arange(ny, dtype=np.float32),
                                        np.arange(nx, dtype=np.float32), indexing="ij")
            self._coords = (x_g, y_g, z_g)
            self.last_frame = None
            self._emitter = None
            self._emitter_key = None
            self._gpu = None

        w_dir, w_perp, w_ref = _wind_basis(data["wind"])
        key = (shape, round(float(w_dir[0]), 3), round(float(w_dir[1]), 3))
        if self._emitter is None or self._emitter_key != key:
            self._emitter, self._u_min, self._u_max, self._n_cav = self._build_emitter(
                grid, air, subject_box, w_dir, w_perp)
            self._emitter_key = key
            self.last_frame = None
            if self.field is not None:
                self.field.fill(0.0)
            if self._gpu is not None:
                self._gpu.reset()

        if self.last_frame is None or frame <= self.last_frame:
            span_u = max(self._u_max - self._u_min + 0.8, 1.2)
            dt_sim = min(2.2, 1.25 * span_u / max(w_ref, 0.5))
        else:
            dt_sim = min((frame - self.last_frame) / max(fps, 1.0), 1.5)
        self.last_frame = frame

        max_v = max(float(np.linalg.norm(vel_air, axis=-1).max()), w_ref, 0.5)
        n_sub = max(1, min(24, int(math.ceil(max_v * dt_sim / (1.15 * step_m)))))
        sub_dt = dt_sim / n_sub
        scale = float(sub_dt / step_m)

        backend = "CPU"
        if NVIDIA:
            from nvidia import TracerGPU
            if self._gpu is None or self._gpu.shape != shape:
                self._gpu = TracerGPU(shape)
            f = self._gpu.step(vel_air, air, self._emitter, key, n_sub, scale)
            backend = "GPU"
        else:
            x_g, y_g, z_g = self._coords
            s32 = np.float32(scale)
            bx = x_g - vel_air[..., 0] * s32
            by = y_g - vel_air[..., 1] * s32
            bz = z_g - vel_air[..., 2] * s32
            fx = x_g + vel_air[..., 0] * s32
            fy = y_g + vel_air[..., 1] * s32
            fz = z_g + vel_air[..., 2] * s32
            oob = (bx < 0.) | (bx > nx - 1.) | (by < 0.) | (by > ny - 1.) | (bz < 0.) | (bz > nz - 1.)
            f = self.field
            emitter = self._emitter
            for _ in range(n_sub):
                f = np.maximum(f, emitter)
                phi_hat = _sample_trilinear(f, bx, by, bz)
                phi_back = _sample_trilinear(phi_hat, fx, fy, fz)
                adv = np.clip(phi_hat + np.float32(0.45) * (f - phi_back), np.float32(0.0), np.float32(1.0))
                f = np.where(air & ~oob, adv * np.float32(0.997), np.float32(0.0))
            f = np.where(air, np.maximum(f, emitter), np.float32(0.0))
        self.field = f
        print(f"Wind smoke tracer ({backend}): {n_sub} substeps ({dt_sim:.2f} s sim, {self._n_cav} cavity), "
              f"peak {float(f.max()):.2f} in {time.perf_counter() - clock:.3f} s", flush=True)
        return f

class View:
    def __init__(self, config: Config, view_azimuth: float = VIEW_AZIMUTH,
                 view_elevation: float = VIEW_ELEVATION):
        self.window = bpy.context.window_manager.windows[0]
        self.area = next(a for a in self.window.screen.areas if a.type == "VIEW_3D")
        self.region = next(r for r in self.area.regions if r.type == "WINDOW")
        self.ui = next(r for r in self.area.regions if r.type == "UI")
        self.space = self.area.spaces.active
        self.space.show_region_ui = True
        self.space.overlay.show_overlays = False
        self.space.show_gizmo = False
        self.config = config
        self.bodies = []
        self.glowing = set()
        self.subject_box = None
        self.view_azimuth = float(view_azimuth)
        self.view_elevation = float(view_elevation)
        self.streamlines = None
        self.smoke_tracer = None

    def context(self):
        return bpy.context.temp_override(window=self.window, area=self.area, region=self.region)

    def load(self, spec: Scene):
        for obj in list(bpy.context.scene.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        self.bodies.clear()
        self.fields = None
        self.streamlines = None
        self.smoke_tracer = None
        self.subject_box = None
        self.environment = load_environment(spec.environment)
        self.materials = {m.name: (m, surface_material(m)) for m in spec.materials}
        self.ground = spec.environment.material
        lighting(spec, self.config)
        region = self.space.region_3d
        region.view_perspective = "PERSP"
        if len(spec.view) >= 8:
            region.view_location = spec.view[:3]
            region.view_rotation = Quaternion(spec.view[3:7]).normalized()
            region.view_distance = spec.view[7]
        self.space.clip_start = CLIP_START
        self.space.clip_end = CLIP_END
        # Material preview draws the air volume with EEVEE in about a frame, so orbit and zoom
        # stay live while the solver writes new grids. Fine froxels keep the plume smooth.
        eevee = bpy.context.scene.eevee
        eevee.use_taa_reprojection = False
        eevee.volumetric_tile_size = EEVEE_VOLUME_TILE
        eevee.volumetric_samples = EEVEE_VOLUME_SAMPLES
        eevee.use_volumetric_shadows = True
        eevee.volumetric_end = EEVEE_VOLUME_END_M
        self.space.shading.type = "MATERIAL"
        self.space.shading.use_scene_lights = True
        self.space.shading.use_scene_world = True
        self.space.shading.use_scene_lights_render = True
        self.space.shading.use_scene_world_render = True

    def assemble(self, items: tuple[Item, ...]):
        for body in self.bodies:
            mesh = body.data
            bpy.data.objects.remove(body, do_unlink=True)
            bpy.data.meshes.remove(mesh)
        self.bodies, self.masses, self.vertices = [], [], []
        self.local_bounds = []
        for item in items:
            material, shader = self.materials[item.material]
            mesh, volume = body_mesh(item)
            if item.photo and len(mesh.materials):
                for skin in mesh.materials:
                    if skin is not None and skin.name not in self.glowing:
                        add_glow(skin, material.emissivity)
                        self.glowing.add(skin.name)
            else:
                if item.shape == Shape.MESH:
                    mesh.materials.clear()
                    for polygon in mesh.polygons:
                        polygon.material_index = 0
                mesh.materials.append(shader)
            mesh.use_fake_user = False
            coords = np.empty((len(mesh.vertices), 3), np.float32)
            mesh.vertices.foreach_get("co", coords.ravel())
            local = coords / MM
            self.vertices.append(local)
            if item.shape == Shape.MESH:
                self.local_bounds.append((local.min(0), local.max(0)))
            else:
                self.local_bounds.append(None)
            attr = mesh.attributes.new("kelvin", "FLOAT", "POINT")
            attr.data.foreach_set("value", np.full(len(coords), item.initial_c + K0, np.float32))
            obj = link(item.name, mesh)
            place(obj, rest(item))
            self.bodies.append(obj)
            self.masses.append(volume * material.density * (1. - material.void))
        bpy.context.view_layer.objects.active = None
        self.area.tag_redraw()

    def frame_grid(self, grid: Grid, config: Config):
        seconds = config.run_seconds / config.fps
        fall = FALL_HALF * config.gravity * seconds * seconds
        low = np.array(grid.low, float) * MM
        high = np.array(grid.high, float) * MM
        low = low.copy()
        low[2] -= fall
        center = (low + high) * 0.5
        radius = 0.5 * float(np.linalg.norm(high - low))
        half = math.atan((SENSOR_HEIGHT_MM * 0.5) / float(self.space.lens))
        region = self.space.region_3d
        region.view_perspective = "PERSP"
        region.view_location = Vector(center.tolist())
        region.view_distance = VIEW_MARGIN * radius / math.sin(half)
        region.view_rotation = Euler((math.radians(self.view_elevation), 0., math.radians(self.view_azimuth)),
                                     "XYZ").to_quaternion()
        self.area.tag_redraw()

    def frame_subject(self, items: tuple[Item, ...]) -> None:
        boxes = [bounds(item, rest(item), self.local_bounds[index]) for index, item in enumerate(items)]
        lo = np.min([box[0] for box in boxes], axis=0)
        hi = np.max([box[1] for box in boxes], axis=0)
        lo_m = lo * MM
        hi_m = hi * MM
        self.subject_box = (lo_m, hi_m)
        span = hi_m - lo_m
        hi_framed = hi_m.copy()
        hi_framed[2] += SUBJECT_HEADROOM * max(float(span[0]), float(span[1]))
        center_m = (lo_m + hi_m) * HALF
        center_m[2] = lo_m[2] + span[2] * SUBJECT_AIM
        rot_e = Euler((math.radians(self.view_elevation), 0., math.radians(self.view_azimuth)), "XYZ")
        rot_m = np.array(rot_e.to_matrix(), float)
        corners = np.array([(x, y, z) for x in (lo_m[0], hi_framed[0])
                            for y in (lo_m[1], hi_framed[1])
                            for z in (lo_m[2], hi_framed[2])], float)
        rel = (corners - center_m) @ rot_m
        aspect = (self.region.width / self.region.height) if self.region.height > 1 and self.region.width > 1 else 1.35
        half_sensor = SUBJECT_SENSOR_MM * HALF
        if aspect >= 1.:
            tan_x = half_sensor / SUBJECT_LENS_MM
            tan_y = tan_x / aspect
        else:
            tan_y = half_sensor / SUBJECT_LENS_MM
            tan_x = tan_y * aspect
        dx = np.max(np.abs(rel[:, 0]) / (SUBJECT_FILL * tan_x) + rel[:, 2])
        dy = np.max(np.abs(rel[:, 1]) / (SUBJECT_FILL * tan_y) + rel[:, 2])
        distance = max(float(dx), float(dy), SUBJECT_MIN_DISTANCE_M)
        self.space.lens = SUBJECT_LENS_MM
        region = self.space.region_3d
        region.view_perspective = "PERSP"
        region.view_location = Vector(center_m.tolist())
        region.view_distance = distance
        region.view_rotation = rot_e.to_quaternion()
        self.area.tag_redraw()
        print(f"Camera {distance:.2f} m  lens {SUBJECT_LENS_MM:.0f} mm  "
              f"subject {span[0]:.2f}x{span[1]:.2f}x{span[2]:.2f} m", flush=True)

    def clear_earth(self) -> None:
        kept = []
        for obj in self.environment:
            if obj.name != "Ground":
                kept.append(obj)
                continue
            mesh = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)
        self.environment = kept

    def build_earth(self, items: tuple[Item, ...]) -> None:
        boxes = [bounds(item, rest(item), self.local_bounds[index]) for index, item in enumerate(items)]
        lo = np.min([box[0] for box in boxes], axis=0)
        hi = np.max([box[1] for box in boxes], axis=0)
        low = np.array((lo[0] - EARTH_APRON_MM, lo[1] - EARTH_APRON_MM, -EARTH_DEPTH_MM), float)
        high = np.array((hi[0] + EARTH_APRON_MM, hi[1] + EARTH_APRON_MM, 0.), float)
        mesh = bpy.data.meshes.new("Ground")
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.)
        size = (high - low) * MM
        centre = (high + low) * 0.5 * MM
        bmesh.ops.scale(bm, vec=Vector((float(size[0]), float(size[1]), float(size[2]))), verts=list(bm.verts))
        bmesh.ops.translate(bm, vec=Vector((float(centre[0]), float(centre[1]), float(centre[2]))), verts=list(bm.verts))
        for face in bm.faces:
            face.smooth = False
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
        kelvin = mesh.attributes.new("kelvin", "FLOAT", "POINT")
        kelvin.data.foreach_set("value", np.full(len(mesh.vertices), EARTH_INITIAL_C + K0, np.float32))
        shown = replace(self.materials[self.ground][0], name="Ground", finish=SOIL)
        mesh.materials.append(surface_material(shown))
        self.environment.append(link("Ground", mesh))
        bpy.context.view_layer.update()

    def present(self, grid: Grid, data: Arrays, frame: int = 1,
                wind_streamlines: bool = False, wind_smoke: bool = False):
        self.environment_heat.update(data)
        for index, (obj, coords, pose) in enumerate(zip(self.bodies, self.vertices, data["pose"])):
            place(obj, pose)
            world = coords @ basis(pose).T + pose[:3]
            ids = grid.indices(world)
            missed = data["owner"][ids] != index
            if missed.any():
                samples = np.flatnonzero(data["owner"] == index)
                if not samples.size:
                    continue
                centres = grid.centres(samples)
                for k in np.flatnonzero(missed):
                    ids[k] = samples[np.argmin(np.sum((centres - world[k]) ** 2, axis=1))]
            obj.data.attributes["kelvin"].data.foreach_set("value", data["surface"][ids])
            obj.data.update()
        tracer = None
        if wind_smoke:
            if self.smoke_tracer is None:
                self.smoke_tracer = WindSmokeTracer()
            tracer = self.smoke_tracer.step(grid, data, frame, self.config.fps, self.subject_box)
        elif self.smoke_tracer is not None:
            self.smoke_tracer.reset()
        if getattr(self, "fields", None) is None:
            self.fields = AirVolume()
        self.fields.update(grid, data, tracer)
        if wind_streamlines:
            if self.streamlines is None:
                self.streamlines = WindStreamlines()
            self.streamlines.update(grid, data, self.subject_box)
        elif self.streamlines is not None:
            self.streamlines.hide()
        self.area.tag_redraw()

    def screenshot(self, path: Path):
        destination = project(path)
        destination.parent.mkdir(exist_ok=True, parents=True)
        if bpy.app.background:
            self.render_shot(destination)
            return
        bpy.ops.screen.screenshot(filepath=str(destination), check_existing=False)

    def render_shot(self, destination: Path):
        """Background Blender has no window, so the shot is a Cycles still of this view."""
        scene = bpy.context.scene
        region = self.space.region_3d
        rotation = region.view_rotation
        camera = bpy.data.objects.get("Shot camera")
        if camera is None:
            camera = link("Shot camera", bpy.data.cameras.new("Shot camera"))
        camera.location = Vector(region.view_location) + rotation @ Vector((0., 0., region.view_distance))
        camera.rotation_mode = "QUATERNION"
        camera.rotation_quaternion = rotation
        lens = camera.data
        lens.lens = self.space.lens
        lens.sensor_fit = "VERTICAL"
        lens.sensor_height = SENSOR_HEIGHT_MM
        lens.clip_start = self.space.clip_start
        lens.clip_end = self.space.clip_end
        scene.camera = camera
        scene.render.resolution_x = SHOT_WIDTH
        scene.render.resolution_y = SHOT_HEIGHT
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(destination)
        bpy.context.view_layer.update()
        bpy.ops.render.render(write_still=True)



class Phase(StrEnum):
    READY = "Ready"
    RUNNING = "Running"
    PAUSED = "Paused"
    FINISHED = "Finished"


PROOF_VALUES = (1., 2., 3., 4.)
PROOF_FACTOR = 2.


def processor_name() -> str:
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            name, _kind = winreg.QueryValueEx(key, "ProcessorNameString")
        return str(name).strip()
    import platform
    return platform.processor() or platform.machine()


def log_hardware():
    threads = os.cpu_count()
    if not threads:
        raise RuntimeError("CPU thread count is unavailable")
    print(f"CPU {processor_name()} {threads} threads", flush=True)
    if NVIDIA:
        print("Backend warp CUDA device cuda:0", flush=True)
        return
    gpu.init()
    device = gpu.platform.devices_get()[0]
    print(f"GPU {gpu.platform.renderer_get()} driver {gpu.platform.version_get()}", flush=True)
    print(f"Backend gpu.compute {gpu.platform.backend_type_get()} "
          f"version {gpu.platform.version_get()} device {gpu.platform.device_type_get()} {device.name}",
          flush=True)
    info = gpu.types.GPUShaderCreateInfo()
    info.storage_buf(0, "float", "values[]", qualifiers={"READ", "WRITE"})
    info.local_group_size(len(PROOF_VALUES), 1, 1)
    info.compute_source(f"""
void main()
{{
  uint i = gl_GlobalInvocationID.x;
  values[i] = values[i] * {PROOF_FACTOR:.1f};
}}
""")
    shader = gpu.shader.create_from_info(info)
    data = gpu.types.Buffer("FLOAT", (len(PROOF_VALUES),), PROOF_VALUES)
    buf = gpu.types.GPUStorageBuf(data)
    shader.bind()
    shader.storage_block("values", buf)
    gpu.compute.dispatch(shader, 1, 1, 1)
    read = np.frombuffer(memoryview(buf.read()).tobytes(), dtype=np.float32)
    print(f"Compute proof {tuple(float(value) for value in read)}", flush=True)
    expected = np.array(PROOF_VALUES, np.float32) * np.float32(PROOF_FACTOR)
    if not np.array_equal(read, expected):
        raise RuntimeError(f"Compute proof readback {read.tolist()}")


class Application:
    def __init__(self, args: argparse.Namespace):
        log_hardware()
        if NVIDIA:
            self.shaders = None
        else:
            from iris import FieldLibrary
            self.shaders = FieldLibrary()
        self.args = args
        self.phase = Phase.READY
        self.earth = True
        self.frame = 0
        self.shots = {}
        for number, path in args.shot_at:
            self.shots.setdefault(int(number), []).append(Path(path))
        self.calm = args.calm
        self.wind_speed = 0. if args.calm else float(args.wind_speed)
        self.wind_angle = float(args.wind_angle) % 360.
        self.wind_streamlines = bool(args.wind_streamlines)
        self.wind_smoke = bool(args.wind_smoke)
        self.last_data = None
        self.config = Config(cell_mm=args.cell, ambient_c=AIR_AMBIENT_C)
        scene, variant = bodies_scene(args.mesh, self.config, args.material, args.temperature,
                                      self.wind_speed, self.wind_angle), ""
        SCENES[scene.name] = scene
        self.last = self.config.end_frame
        if args.stop_at:
            self.last = min(self.last, args.stop_at)
        world = bpy.context.scene
        world.render.fps, world.render.fps_base = self.config.fps, 1.
        world.frame_start, world.frame_end = 1, self.config.end_frame
        world.frame_set(1)
        world.unit_settings.system = "METRIC"
        az = VIEW_AZIMUTH if args.view_azimuth is None else float(args.view_azimuth)
        el = VIEW_ELEVATION if args.view_elevation is None else float(args.view_elevation)
        self.view = View(self.config, view_azimuth=az, view_elevation=el)
        with self.view.context():
            self.view.load(scene)
            self.choose(scene, variant)

    def choose(self, scene: Scene, name: str):
        if self.frame:
            raise RuntimeError("Scene changes require a new session")
        variant = scene.select(name)
        self.spec, self.variant = scene, variant.name
        self.items = scene.items + variant.items
        self.view.assemble(self.items)
        if self.earth:
            self.items = self.seat_imported(self.items)
            self.view.clear_earth()
            self.view.build_earth(self.items)

    def seat_imported(self, items: tuple[Item, ...]) -> tuple[Item, ...]:
        """One shift for the whole assembly, so bodies keep their places beside each other."""
        boxes = [local for local in self.view.local_bounds if local is not None]
        if not boxes:
            return items
        lo = np.min([box[0] for box in boxes], axis=0)
        hi = np.max([box[1] for box in boxes], axis=0)
        mid = (lo + hi) * HALF
        offset = (float(-mid[0]), float(-mid[1]), float(-lo[2] + SEAT_CLEARANCE_MM))
        seated = []
        for item, local in zip(items, self.view.local_bounds):
            if local is None:
                seated.append(item)
                continue
            seated.append(replace(item, position=offset))
            print(f"Seated {item.name} {item.material} {item.initial_c:.0f} C "
                  f"at {offset[0]:.1f} {offset[1]:.1f} {offset[2]:.1f} mm", flush=True)
        for item, obj in zip(seated, self.view.bodies):
            place(obj, rest(item))
        return tuple(seated)

    def report_heat(self, data: Arrays) -> None:
        surface = np.asarray(data["surface"], float) - K0
        parts = []
        ignition = None
        tables = self.solver.tables
        owner = np.asarray(data["owner"])
        for index, item in enumerate(self.items):
            if item.material != "Charcoal":
                continue
            cells = owner == index
            if not np.any(cells):
                continue
            temps = surface[cells]
            parts.append(f"{item.name} mean {float(np.mean(temps)):.2f} max {float(np.max(temps)):.1f} C")
            ignition = tables.rows[tables.ids[item.material]].ignition_c
        if not parts:
            return
        text = "  ".join(parts)
        if ignition is not None:
            text += f"  ignition {ignition:.0f} C"
        print(text, flush=True)


    def start(self):
        self.phase = Phase.RUNNING
        self.frame = 1
        self.clock = time.perf_counter()
        self._poses = None
        self._continued = False
        local = self.view.local_bounds
        margin = MESH_MARGIN_MM if self.earth else None
        sink = EARTH_DEPTH_MM if self.earth else 0.
        self.grid = Grid.around(self.items, self.config, self.calm, local, margin, sink)
        print(f"Grid {'x'.join(str(int(v)) for v in self.grid.shape)} at {self.grid.step:g} mm", flush=True)
        self.motion = Dynamics(self.view, self.items, self.config)
        if NVIDIA:
            from nvidia import Solver
            self.solver = Solver(self.spec, self.items, self.grid, self.config,
                                 self.view.environment, self.calm, self.view.bodies)
        else:
            from iris import VulkanSolver
            self.solver = VulkanSolver(self.spec, self.items, self.grid, self.config,
                                       self.view.environment, self.calm, self.shaders,
                                       self.view.bodies)
        if self.args.wall is None or self.args.stop_at:
            self.solver.wall_end = time.perf_counter() + 1e9
        else:
            self.solver.wall_end = self.clock + self.args.wall
        if self.marching():
            return
        if not self.spec.view:
            if self.earth or any(item.shape == Shape.MESH for item in self.items):
                self.view.frame_subject(self.items)
            else:
                self.view.frame_grid(self.grid, self.config)
        self.view.environment_heat = EnvironmentHeat(
            self.view.environment, self.grid, self.view.materials[self.spec.environment.material],
            self.config.ambient_c + K0)
        if NVIDIA and bpy.app.background and self.args.wall is not None and not self.args.stop_at:
            self._poses = self.motion.advance(self.frame)
            self.frame = self.solver.burst(self._poses, self.frame, self.clock + self.args.wall)
            self.finish()
            return

    def marching(self) -> bool:
        """A background wall run stays on the device until the clock ends."""
        solver = getattr(self, "solver", None)
        return (bpy.app.background and self.phase == Phase.RUNNING and solver is not None
                and self.args.wall is not None and not self.args.stop_at and hasattr(solver, "saturate"))

    def solve_slice(self):
        """One device slice, then one finite read that paints the house. No file and no pause."""
        if self.frame >= self.last:
            self.finish()
            return
        if self.args.wall is not None and time.perf_counter() >= self.clock + self.args.wall:
            self.solver.snapshot(self.frame)
            self.finish()
            return
        horizon = time.perf_counter() + SOLVE_SLICE_S
        if self.args.wall is not None:
            horizon = min(horizon, self.clock + self.args.wall)
        if NVIDIA:
            if self._poses is None:
                self._poses = self.motion.advance(self.frame)
            start = self.frame if not self._continued else self.frame + 1
            self.frame = self.solver.burst(self._poses, start, horizon)
        else:
            start = 2 if not self._continued else self.frame + 1
            self.frame = self.solver.saturate(horizon, start)
        self._continued = True
        data = self.solver.snapshot(self.frame)
        self.last_data = data
        self.view.present(self.grid, data, self.frame, self.wind_streamlines, self.wind_smoke)
        self.report_heat(data)
        bpy.context.scene.frame_current = min(self.frame, self.config.end_frame)
        for number in [n for n in self.shots if n <= self.frame]:
            for path in self.shots.pop(number):
                self.view.screenshot(path)
        self.view.ui.tag_redraw()
        if (self.frame >= self.last or (self.args.wall is not None
                                        and time.perf_counter() >= self.clock + self.args.wall)):
            self.finish()

    def finish(self):
        if self.phase == Phase.FINISHED:
            return
        self.phase = Phase.PAUSED
        self.view.area.tag_redraw()
        self.phase = Phase.FINISHED
        self.view.area.tag_redraw()
        if self.args.shot:
            if not bpy.app.background:
                settle = time.perf_counter() + SHOT_SETTLE_S
                while time.perf_counter() < settle:
                    bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
            self.view.screenshot(self.args.shot)
        elif not bpy.app.background:
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
        elapsed = time.perf_counter() - self.clock
        solver = getattr(self, "solver", None)
        if NVIDIA and bpy.app.background and solver is not None and solver.done.is_complete:
            solver.snapshot(self.frame)
        print(f"Frames {self.frame}", flush=True)
        print("State stayed finite", flush=True)
        print(f"Elapsed {elapsed:.3f} s", flush=True)
        if solver is not None and len(solver.geo.poses):
            print(f"Body centre {solver.geo.poses[0, :3].tolist()} mm", flush=True)
        self.view.ui.tag_redraw()
        if self.args.start:
            bpy.context.preferences.view.use_save_prompt = False
            bpy.ops.wm.quit_blender()

    def tick(self):
        if self.phase != Phase.RUNNING:
            return
        if self.marching():
            self.frame = self.solver.saturate(self.clock + self.args.wall)
            self.solver.snapshot(self.frame)
            self.finish()
            return
        self.solve_slice()

    def set_wind_angle(self, angle_deg: float) -> None:
        self.wind_angle = float(angle_deg) % 360.
        keys = () if self.calm else make_wind_keys(self.wind_speed, self.wind_angle)
        self.spec = replace(self.spec, wind=keys)
        solver = getattr(self, "solver", None)
        if solver is not None:
            solver.wind = keys
        if self.view.smoke_tracer is not None:
            self.view.smoke_tracer.reset()
        self.view.ui.tag_redraw()

    def refresh_wind_viz(self) -> None:
        if self.last_data is not None and getattr(self, "grid", None) is not None:
            with self.view.context():
                self.view.present(self.grid, self.last_data, self.frame,
                                  self.wind_streamlines, self.wind_smoke)
        self.view.ui.tag_redraw()

    def timer(self) -> float | None:
        with self.view.context():
            self.tick()
        if self.phase != Phase.FINISHED:
            return DRAW_YIELD_S



class ChooseScene(bpy.types.Operator):
    bl_idname = "forgecad.choose"
    bl_label = "Select configuration"
    scene_name: bpy.props.StringProperty()
    variant: bpy.props.StringProperty()

    def execute(self, context):
        scene = SCENES[self.scene_name]
        with APP.view.context():
            if scene is not APP.spec:
                APP.view.load(scene)
            APP.choose(scene, self.variant)
        return {"FINISHED"}


class Playback(bpy.types.Operator):
    bl_idname = "forgecad.playback"
    bl_label = "Simulation playback"

    def execute(self, context):
        match APP.phase:
            case Phase.READY:
                with APP.view.context():
                    APP.start()
                bpy.app.timers.register(APP.timer)
            case Phase.RUNNING:
                APP.phase = Phase.PAUSED
            case Phase.PAUSED:
                APP.phase = Phase.RUNNING
        APP.view.ui.tag_redraw()
        return {"FINISHED"}

class ToggleWindViz(bpy.types.Operator):
    bl_idname = "forgecad.toggle_wind_viz"
    bl_label = "Toggle wind visualization"
    mode: bpy.props.StringProperty()

    def execute(self, context):
        if self.mode == "streamlines":
            APP.wind_streamlines = not APP.wind_streamlines
        elif self.mode == "smoke":
            APP.wind_smoke = not APP.wind_smoke
        APP.refresh_wind_viz()
        return {"FINISHED"}


class SetWindDirection(bpy.types.Operator):
    bl_idname = "forgecad.set_wind_direction"
    bl_label = "Rotate wind direction"
    delta: bpy.props.FloatProperty(default=45.)

    def execute(self, context):
        APP.set_wind_angle(APP.wind_angle + self.delta)
        return {"FINISHED"}


class Sidebar(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_forgecad"
    bl_label = "Simulation"
    bl_category = "ForgeCAD"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    def draw(self, context):
        layout = self.layout
        layout.label(text=f"{APP.spec.name} / {APP.variant}")
        if APP.phase == Phase.FINISHED:
            layout.label(text="Finished")
        else:
            label = {Phase.READY: "Start", Phase.RUNNING: "Pause", Phase.PAUSED: "Resume"}[APP.phase]
            layout.operator(Playback.bl_idname, text=label,
                            icon="PAUSE" if APP.phase == Phase.RUNNING else "PLAY")
        solved = (APP.frame - 1) / APP.config.fps if APP.frame else 0.
        layout.label(text=f"Frame {APP.frame}")
        layout.label(text=f"Solved {solved:.2f} s")
        box = layout.box()
        box.label(text="Wind Visualization")
        op_s = box.operator(ToggleWindViz.bl_idname, text="Streamlines",
                            depress=APP.wind_streamlines, icon="FORCE_WIND")
        op_s.mode = "streamlines"
        op_m = box.operator(ToggleWindViz.bl_idname, text="Smoke Tracer",
                            depress=APP.wind_smoke, icon="VOLUME_DATA")
        op_m.mode = "smoke"
        if not APP.calm and APP.wind_speed > 0.:
            box.label(text=f"Wind {APP.wind_speed:.1f} m/s @ {APP.wind_angle:.0f} deg")
            row = box.row(align=True)
            op_l = row.operator(SetWindDirection.bl_idname, text="-45")
            op_l.delta = -45.
            op_f = row.operator(SetWindDirection.bl_idname, text="180")
            op_f.delta = 180.
            op_r = row.operator(SetWindDirection.bl_idname, text="+45")
            op_r.delta = 45.


def dock_window() -> bool:
    """Windows: fill the right three quarters of the work area, leaving the left column free."""
    if sys.platform != "win32":
        return True
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    work = wintypes.RECT()
    user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(work), 0)  # SPI_GETWORKAREA
    found = []
    pid = os.getpid()

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _):
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        name = ctypes.create_unicode_buffer(64)
        user32.GetClassNameW(hwnd, name, 64)
        if owner.value == pid and name.value == "GHOST_WindowClass" and user32.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True

    user32.EnumWindows(visit, 0)
    if not found:
        return False
    hwnd = found[0]
    if user32.IsZoomed(hwnd) or user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    width, height = work.right - work.left, work.bottom - work.top
    x, y = work.left + width // WORK_AREA_SHARE, work.top
    w, h = width - width // WORK_AREA_SHARE, height
    # The visible frame is smaller than the window rect by the invisible resize borders.
    outer, frame = wintypes.RECT(), wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(outer))
    if ctypes.windll.dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(frame), ctypes.sizeof(frame)):
        frame = outer
    left, top = frame.left - outer.left, frame.top - outer.top
    right, bottom = outer.right - frame.right, outer.bottom - frame.bottom
    user32.SetWindowPos(hwnd, 0, x - left, y - top, w + left + right, h + top + bottom, 0x0014)
    print(f"Window {x} {y} {w}x{h} in work area {work.left} {work.top} {work.right} {work.bottom}",
          flush=True)
    return True


def open_panel():
    view = APP.view
    # The outliner and properties column only takes room from the 3D view.
    for side in [a for a in view.window.screen.areas if a.type in ("OUTLINER", "PROPERTIES")]:
        with bpy.context.temp_override(window=view.window, screen=view.window.screen, area=side):
            bpy.ops.screen.area_close()
    if not dock_window():
        return 0.25
    ui = next(r for r in view.area.regions if r.type == "UI")
    # Tabs exist only after the sidebar has drawn once; until then the category is read-only.
    try:
        ui.active_panel_category = Sidebar.bl_category
    except (AttributeError, TypeError):
        view.area.tag_redraw()
        return 0.25
    view.area.tag_redraw()
    return None


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="ForgeCAD")
    parser.add_argument("target", nargs="?")
    parser.add_argument("--variant", default="")
    parser.add_argument("--cell", type=float, default=Config().cell_mm)
    parser.add_argument("--material", default=DEFAULT_MATERIAL,
                        help="Material of a plain OBJ that names no objects")
    parser.add_argument("--temperature", type=float, default=Config().ambient_c,
                        help="Celsius of a plain OBJ that names no objects")
    for flag in ("calm", "start", "save"):
        parser.add_argument(f"--{flag}", action="store_true")
    parser.add_argument("--wind-streamlines", action="store_true",
                        help="Show 3D wind streamlines through the live velocity field")
    parser.add_argument("--wind-smoke", action="store_true",
                        help="Inject upwind wind smoke tracer ribbons into the air volume")
    parser.add_argument("--wind-angle", type=float, default=0.,
                        help="Wind azimuth in degrees (0=+X, 90=+Y, 180=-X into forge mouth)")
    parser.add_argument("--wind-speed", type=float, default=2.4,
                        help="Wind speed in m/s (default 2.4)")
    parser.add_argument("--view-azimuth", type=float, default=None,
                        help="Optional viewport camera azimuth in degrees")
    parser.add_argument("--view-elevation", type=float, default=None,
                        help="Optional viewport camera elevation in degrees")
    parser.add_argument("--shot", type=Path)
    parser.add_argument("--shot-at", nargs=2, action="append", default=[], metavar=("FRAME", "PATH"))
    parser.add_argument("--stop-at", type=int)
    parser.add_argument("--wall", type=float, metavar="SECONDS")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if not args.target:
        parser.error("Pass an OBJ file")
    args.mesh = None
    mesh = project(args.target)
    if mesh.suffix.lower() != ".obj" or not mesh.is_file():
        parser.error("Pass an OBJ file")
    if args.variant:
        parser.error("An object file has no variant")
    args.mesh = mesh
    if not math.isfinite(args.temperature):
        parser.error("Temperature must be finite")
    if args.cell <= 0. or not math.isfinite(args.cell) or args.cell >= 400.:
        parser.error("Cell size must be positive, finite, and finer than 400 mm")
    if args.wall is not None and (args.wall <= 0. or not math.isfinite(args.wall)):
        parser.error("Wall-clock limit must be positive and finite")
    if args.wind_speed < 0. or not math.isfinite(args.wind_speed):
        parser.error("Wind speed must be non-negative and finite")
    if not math.isfinite(args.wind_angle):
        parser.error("Wind angle must be finite")
    return args

