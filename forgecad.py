"""ForgeCAD | Any mesh in open air: warm ground, wind, and heat, solved in Blender."""

import argparse
import json
import math
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass, replace
from enum import StrEnum, auto
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"

import bmesh
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

NVIDIA = shutil.which("nvidia-smi") is not None
if NVIDIA:
    sys.path.insert(0, str(ROOT / ".warp"))
    import warp as wp
    wp.config.kernel_cache_dir = str(ROOT / ".warp-cache")
else:
    class _WarpConfig:
        kernel_cache_dir = ""

    class _WarpTypes:
        @staticmethod
        def vector(length, dtype):
            return tuple

    class _Warp:
        config = _WarpConfig()
        types = _WarpTypes
        float32 = float
        float64 = float
        uint64 = int
        vec2 = tuple
        vec3 = tuple
        vec3i = tuple
        vec4 = tuple

        def array(self, *args, **kwargs):
            return None

        def array2d(self, *args, **kwargs):
            return None

        @staticmethod
        def struct(cls):
            return cls

        @staticmethod
        def kernel(fn):
            return fn

        @staticmethod
        def func(fn):
            return fn

        def __getattr__(self, name):
            return self.array

    wp = _Warp()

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
STEFAN = 5.6703744e-8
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
# Wind keys are (time in seconds, speed in m/s, azimuth in degrees).
# The first key is at time 0 and the last key is at a positive time. Wind is the air.
AIR_WIND: tuple[XYZ, ...] = ((0., 2.6, 30.), (8., 3.4, 55.), (16., 2.2, 18.))
# Sparse velocity glyphs for an imported body. The sidebar button still toggles them.
AIR_ARROW_COUNT = 36
AIR_ARROW_INTERIOR = 18
AIR_ARROW_WIDTH = 3.
AIR_ARROW_ALPHA = 0.95
AIR_ARROW_COLOR: XYZ = (1., 0.86, 0.18)
MESH_MARGIN_MM: XYZ = (400., 400., 400.)
SEAT_CLEARANCE_MM = 2.
VAPOR_SATURATION = 0.016
VAPOR_LAYER = 0.011
VAPOR_VISUAL = 28.
VAPOR_DENSITY_CAP = 0.45
COURSED = "coursed"
GRAIN = "grain"
SOIL = "soil"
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
FLAME_VIEW_GAIN = 2.e-7
STEAM_COLOR = (0.80, 0.85, 0.88, 1.)
STEAM_ANISOTROPY = 0.08
# Altitude in degrees, azimuth in degrees, irradiance in W/m^2.
DEFAULT_SUN = (38., 196., 5.)
SUN_DISC_DEG = 0.53
SKY_STRENGTH = 0.045
SKY_VIEW = 0.85
VIEW_EXPOSURE = 0.
SHOT_SETTLE_S = 0.45
EEVEE_SHADOW_RAYS = 4
EEVEE_SHADOW_SCALE = 1.
FALL_HALF = 0.5
SENSOR_HEIGHT_MM = 24.
VIEW_MARGIN = 1.08
VIEW_ELEVATION = 64.
VIEW_AZIMUTH = -36.
SUBJECT_DISTANCE_M = 10.5
SUBJECT_LENS_MM = 58.
SUBJECT_AIM = 0.40
CLIP_START = 0.01
CLIP_END = 1000.
STATE_STRIDE = 16
GEOM_STRIDE = 8
GAS_STRIDE = 4
VEL_STRIDE = 4
WEIGHT_PACKS = (Q + 3) // 4
DOMAIN_FLOATS = 13 * 4 + Q * 4 + WEIGHT_PACKS * 4 + MAX_MATERIALS * 8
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
    air_cp: Curve = ((20, 1006), (500, 1093), (1000, 1185), (1500, 1235),
                     (2000, 1265), (2500, 1286))
    oxidation_rate: float = 240.
    gas_ignition_c: float = 376.85
    gas_hot_c: float = 826.85
    gas_soot_yield: float = .012
    soot_oxidation: float = 6.
    smoke_extinction: float = 450.
    render_seconds: float = 1.5
    run_seconds: float = 20.
    preview_samples: int = 64
    arrow_samples: int = 6000
    arrow_interior: int = 0
    arrow_void: float = 0.
    arrow_min_speed: float = 0.002
    arrow_color: XYZ = (0.25, 0.85, 1.)
    arrow_width: float = 1.15
    arrow_alpha: float = 0.7
    arrow_enabled: bool = False
    timer_seconds: float = 0.02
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


# Example scene. These dimensions use the registered mesh's coordinate system.
def outdoor() -> Scene:
    steel_cp = ((20, 439.8), (100, 487.6), (200, 529.8), (300, 564.7), (400, 605.9),
                (500, 666.5), (600, 760.2), (650, 813.8), (700, 1008.2), (720, 1388.3),
                (730, 2291.2), (733, 3266.4), (734, 3916.5), (735, 5000), (736, 4109),
                (737, 3515), (740, 2525), (750, 1482.9), (760, 1159.5), (800, 803.3),
                (850, 694.7), (900, 650), (1200, 650))
    steel_k = ((20, 53.334), (800, 27.3), (1200, 27.3))
    materials = (
        Material("Stone", 2400, ((20, 880),), ((20, 2.2),), (.31, .29, .26), .89),
        Material("Firebrick", 2085.717, ((20, 962),), ((20, 1.04),), (.72, .43, .23), .82),
        Material("Steel", 7850, steel_cp, steel_k, (.29, .34, .38), .36, .86, .48, .8),
        Material("Motor assembly", 1350, steel_cp, steel_k, (.035, .105, .13), .38, .56),
        Material("Coke", 980, ((20, 850),), ((20, 1.7),), (.024, .019, .017), .92,
                 void=.45, particle_mm=15, heating_value=28_200_000, ignition_c=650,
                 hot_c=1000, rate=100, volatile_share=.42, soot_yield=.018),
    )
    mesh = Environment(
        "texturedMesh.obj", "Stone", 874.4958,
        (.7151590670110168, .697629044300291, .0016108533543516, .0431118379574036),
        (337.4381072432, 145.5509710861, -124.3386556551), True,
        (Region("Firebrick", (-92, 26, -48), (490, 342, 370)),))
    # Two beds of loose bodies. Leave the approach and the vertical outlet clear.
    pieces = tuple(
        Item(f"Coke {i + 1}", "Coke", centre, size, Shape.FRAGMENT, initial_c=temp)
        for i, (centre, size, temp) in enumerate((
            ((30, 147, 51), (78, 64, 62), 20), ((112, 147, 57), (80, 64, 64), 20),
            ((196, 147, 60), (80, 64, 64), 20), ((30, 218, 52), (78, 64, 62), 20),
            ((112, 218, 57), (80, 64, 64), 20), ((196, 218, 60), (80, 64, 64), 20),
            ((152, 180, 122), (80, 74, 63), 900),
            ((31, 148, 443), (63, 60, 62), 800), ((103, 148, 443), (65, 60, 62), 20),
            ((37, 217, 446), (66, 60, 62), 20), ((113, 217, 446), (64, 60, 62), 900),
            ((67, 151, 522), (63, 61, 64), 20), ((85, 218, 532), (62, 60, 64), 20),
        )))
    base = Item("Plinth", "Steel", (780, 180, 19), (200, 158, 40))
    feet = tuple(Item(f"Foot {i}", "Steel", (x, y, -1 - length / 2),
                      (26, 26, length), fixed_to=base.name)
                 for i, (x, y, length) in enumerate(((697, 116, 6), (697, 244, 7),
                                                     (863, 116, 2), (863, 244, 2))))

    def installation(name: str, centre: XYZ, route: tuple[XYZ, ...], axis: XYZ) -> Variant:
        pipe = Item("Feed", "Steel", centre, (33.7, 27.3, 0), Shape.CHANNEL,
                    fixed_to="Blower", path=route)
        blower = Item("Blower", "Motor assembly", (780, 180, 119), (120, 122, 160),
                      fixed_to=base.name, source=Source(40, pipe.name, 27.3, route[-1], axis))
        return Variant(name, (blower, pipe))

    parallel = installation("parallel", (508, 180, 132),
                            ((212, 0, 0), (-212, 0, 0)), (-1, 0, 0))
    down = installation("down", (504, 180, 409),
                        ((276, 0, -210), (276, 0, 68), (-276, 0, 68), (-276, 0, -152)),
                        (0, 0, -1))
    return Scene(
        "scene", mesh, materials, (base, *feet, *pieces), (parallel, down),
        (Region("Fire bed", (-28, 110, 0), (285, 260, 185)),
         Region("Opening", (290, 110, 85), (490, 260, 265)),
         Region("Plume", (-30, 105, 200), (330, 270, 700))),
        ((0, 2.5, 180), (2, 3.5, 135), (4, 2, 90), (6, 4, 53.13),
         (8, 2.5, 101.31), (10, 3, 90), (12, 2.5, 180)),
        (.33, .18, .19, .821, .404, .178, .36, 1.92), (42, -35, 3.5))


SCENES = {s.name: s for s in (outdoor(),)}


def mesh_scene(path: Path, config: Config) -> Scene:
    """Any imported body. Warm soil, gravity, and the wind. No blower and no fuel."""
    relative = path.resolve().relative_to(ROOT).as_posix()
    earth = Material(
        EARTH_NAME, EARTH_DENSITY, ((config.ambient_c, EARTH_CP),),
        ((config.ambient_c, EARTH_CONDUCTIVITY),), EARTH_COLOR, EARTH_ROUGHNESS,
        emissivity=EARTH_EMISSIVITY, grain_mm=EARTH_GRAIN_MM,
        heating_value=EARTH_HEATING_VALUE, rate=EARTH_BURN_RATE,
        volatile_share=EARTH_MOISTURE, finish=SOIL)
    solid = Material(
        SOLID_NAME, SOLID_DENSITY, ((config.ambient_c, SOLID_CP),),
        ((config.ambient_c, SOLID_CONDUCTIVITY),), SOLID_COLOR, SOLID_ROUGHNESS,
        emissivity=SOLID_EMISSIVITY, grain_mm=SOLID_GRAIN_MM, finish=COURSED,
        heating_value=SOLID_HEATING_VALUE, rate=SOLID_BURN_RATE,
        volatile_share=SOLID_MOISTURE, soot_yield=SOLID_SOOT)
    body = Item(Path(relative).stem, SOLID_NAME, (0., 0., 0.), (0., 0., 0.), Shape.MESH,
                initial_c=SOLID_INITIAL_C, file=relative)
    ground = Environment("", EARTH_NAME, terrain=True, initial_c=EARTH_INITIAL_C)
    return Scene(path.stem, ground, (earth, solid), (body,), (), (), AIR_WIND, (), DEFAULT_SUN)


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

# GPU state. Flattened arrays use x as the fastest axis. All kernel quantities are SI
# except population velocities (cells per step) and temperatures (kelvin).
@wp.struct
class Domain:
    n: wp.vec3i
    dx: float
    dt: float
    gravity: float
    cs: float
    air: wp.vec4       # ambient temperature, density, oxygen concentration, diffusivity
    energy: float
    oxidation: wp.vec3
    aerosol: wp.vec2
    vapor_cap: float
    directions: wp.array(dtype=wp.vec3i)
    weights: wp.array(dtype=float)


@wp.struct
class Geometry:
    material: wp.array(dtype=int)
    void: wp.array(dtype=float)
    wall: wp.array(dtype=wp.vec3)
    port: wp.array(dtype=wp.vec3)


@wp.struct
class Substance:
    table: wp.array2d(dtype=wp.vec3)  # T, conductivity, heat capacity per volume
    interval: wp.array(dtype=float)
    surface: wp.array(dtype=wp.vec2)  # emissivity, characteristic length
    chemistry: wp.array(dtype=wp.vec4)  # ignition, inverse range, rate, volatile share
    soot: wp.array(dtype=float)


@wp.struct
class Fields:
    velocity: wp.array(dtype=wp.vec3)
    gas: wp.array(dtype=wp.vec4)     # enthalpy, oxygen, fuel in O2 equivalents, vapor or aerosol
    solid: wp.array(dtype=wp.float64)  # energy per occupied volume
    fuel: wp.array(dtype=wp.float64)   # remaining oxidation capacity per occupied volume
    gas_props: wp.array(dtype=wp.vec3)
    solid_props: wp.array(dtype=wp.vec3)
    radiation: wp.array(dtype=float)
    vapor: wp.array(dtype=float)
    steam: wp.array(dtype=float)
    power: wp.array(dtype=float)
    emission: wp.array(dtype=float)
    burned: wp.array(dtype=wp.float64)
    density: wp.array(dtype=float)


@wp.func
def coord(i: int, n: wp.vec3i):
    return wp.vec3i(i % n[0], i // n[0] % n[1], i // (n[0] * n[1]))


@wp.func
def address(p: wp.vec3i, n: wp.vec3i):
    if p[0] < 0 or p[1] < 0 or p[2] < 0 or p[0] >= n[0] or p[1] >= n[1] or p[2] >= n[2]:
        return int(-1)
    return p[0] + n[0] * (p[1] + n[1] * p[2])


@wp.kernel
def sample_mesh(mesh: wp.uint64, low: wp.vec3, n: wp.vec3i, h: float, terrain: int,
                fraction: wp.array(dtype=float)):
    i = wp.tid()
    centre = low + (wp.vec3(coord(i, n)) + wp.vec3(0.5)) * h
    near = wp.mesh_query_point_no_sign(mesh, centre, 1.1 * h)
    # A thin open surface occupies subcells even where it does not enclose a volume.
    if near.result:
        hits = int(0)
        for k in range(27):
            offset = wp.vec3(coord(k, wp.vec3i(3, 3, 3))) - wp.vec3(1.0)
            p = centre + offset * (h / 3.0)
            sample = wp.mesh_query_point_no_sign(mesh, p, 0.195 * h)
            if sample.result:
                hits += 1
            elif terrain == 0:
                signed = wp.mesh_query_point_sign_normal(mesh, p, 2.0 * h)
                if signed.result and signed.sign < 0.0:
                    hits += 1
            else:
                up = wp.mesh_query_ray(mesh, p, wp.vec3(0.0, 0.0, 1.0), float(n[2]) * h)
                if up.result and up.normal[2] > 0.0:
                    hits += 1
        fraction[i] = float(hits) / 27.0
    elif terrain == 1:
        roof = wp.mesh_query_ray(mesh, centre, wp.vec3(0.0, 0.0, 1.0), float(n[2]) * h)
        if roof.result and roof.normal[2] > 0.0:
            fraction[i] = 1.0
    else:
        inside = wp.mesh_query_point_sign_normal(mesh, centre, wp.length(wp.vec3(n)) * h)
        if inside.result and inside.sign < 0.0:
            fraction[i] = 1.0


@wp.func
def equilibrium(e: wp.vec3, u: wp.vec3, weight: float):
    v = wp.dot(e, u)
    return weight * (1.0 + 3.0 * v + 4.5 * v * v - 1.5 * wp.dot(u, u))


@wp.kernel
def initialize_flow(d: Domain, geom: Geometry, wind: wp.vec3, f: wp.array(dtype=float),
                    u: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    v = wind * geom.void[i]
    u[i] = v
    for q in range(19):
        f[q * u.shape[0] + i] = equilibrium(wp.vec3(d.directions[q]), v, d.weights[q])


@wp.kernel
def expose(d: Domain, geom: Geometry, ids: wp.array(dtype=int), f: wp.array(dtype=float),
           u: wp.array(dtype=wp.vec3)):
    i = ids[wp.tid()]
    v = geom.wall[i]
    u[i] = v
    for q in range(19):
        f[q * u.shape[0] + i] = equilibrium(wp.vec3(d.directions[q]), v, d.weights[q])


@wp.func
def viscosity(t: float, a: wp.vec4):
    return 1.716e-5 * wp.pow(t / 273.0, 1.5) * 384.0 / (t + 111.0) * t / (a[0] * a[1])


Populations = wp.types.vector(length=19, dtype=wp.float32)


@wp.kernel
def flow(d: Domain, geom: Geometry, mat: Substance, state: Fields, wind: wp.vec3,
         f: wp.array(dtype=float), out: wp.array(dtype=float), previous: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    p = geom.void[i]
    if p == 0.0:
        state.velocity[i] = geom.wall[i]
        return
    n = d.n
    count = geom.void.shape[0]
    pos = coord(i, n)
    rho = float(0.0)
    momentum = wp.vec3(0.0)
    normal = wp.vec3(0.0)
    shear = wp.vec3(0.0)
    for q in range(19):
        direction = d.directions[q]
        e = wp.vec3(direction)
        w = d.weights[q]
        src = pos - direction
        j = address(src, n)
        val = float(0.0)
        if j < 0:
            # Incoming faces prescribe atmospheric velocity. Open faces exchange
            # with a reservoir at unit density and extrapolated local velocity.
            incoming = bool(False)
            for axis in range(3):
                if (src[axis] < 0 and wind[axis] > 0.0) or (src[axis] >= n[axis] and wind[axis] < 0.0):
                    incoming = bool(True)
            boundary = previous[i]
            if incoming:
                boundary = wind
            val = equilibrium(e, boundary, w)
        elif geom.void[j] == 0.0:
            reverse = q + 2 * (q % 2) - 1
            val = wp.max(0.0, f[reverse * count + i] + 6.0 * w * wp.dot(e, geom.wall[j]))
        else:
            val = f[q * count + j]
        rho += val
        momentum += val * e
        normal += val * wp.cw_mul(e, e)
        shear += val * wp.vec3(e[0] * e[1], e[0] * e[2], e[1] * e[2])

    u = momentum / rho
    normal -= rho * (wp.cw_mul(u, u) + wp.vec3(1.0 / 3.0))
    shear -= rho * wp.vec3(u[0] * u[1], u[0] * u[2], u[1] * u[2])
    stress = wp.sqrt(wp.dot(normal, normal) + 2.0 * wp.dot(shear, shear))
    t = state.gas_props[i][0]
    nu = viscosity(t, d.air)
    tau = 0.5 + 3.0 * nu * d.dt / (d.dx * d.dx)
    tau = 0.5 * (tau + wp.sqrt(tau * tau + 25.455844 * d.cs * d.cs * stress / rho))
    force = wp.vec3(0.0, 0.0, d.gravity * d.dt * d.dt / d.dx * (1.0 - d.air[0] / t))
    target = u + force
    if p < 1.0:
        # Implicit Ergun resistance relative to the moving matrix.
        scale = mat.surface[geom.material[i]][1]
        if scale == 0.0:
            scale = d.dx
        ratio = (1.0 - p) / scale
        a = 1.0 + 150.0 * nu * d.dt * ratio * ratio / (p * p * p)
        b = 1.75 * d.dx * ratio / (p * p * p)
        rel = target - geom.wall[i]
        target = geom.wall[i] + 2.0 * rel / (a + wp.sqrt(a * a + 4.0 * b * wp.length(rel)))
    relaxation = 1.0 - 1.0 / tau
    port = geom.port[i]
    if wp.dot(port, port) > 0.0:
        target = port
        rho = 1.0
        relaxation = 0.0
    state.velocity[i] = target
    state.density[i] = rho
    # Regularized collision. Limit the entire non-equilibrium tensor together
    # so the positivity correction preserves its zero mass and first moment.
    factor = float(1.0)
    delta = Populations()
    for q in range(19):
        e = wp.vec3(d.directions[q])
        diag = wp.cw_mul(e, e) - wp.vec3(1.0 / 3.0)
        off = wp.vec3(e[0] * e[1], e[0] * e[2], e[1] * e[2])
        dq = 4.5 * d.weights[q] * relaxation * (wp.dot(diag, normal) + 2.0 * wp.dot(off, shear))
        delta[q] = dq
        if dq < 0.0:
            factor = wp.min(factor, -0.999 * rho * equilibrium(e, target, d.weights[q]) / dq)
    for q in range(19):
        eq = equilibrium(wp.vec3(d.directions[q]), target, d.weights[q])
        out[q * count + i] = rho * eq + factor * delta[q]


@wp.func
def properties(m: int, h: float, db: Substance):
    x = h / db.interval[m]
    k = wp.clamp(int(x), 0, db.table.shape[1] - 2)
    return wp.lerp(db.table[m, k], db.table[m, k + 1], x - float(k))


@wp.kernel
def temperatures(geom: Geometry, db: Substance, s: Fields):
    i = wp.tid()
    s.gas_props[i] = properties(0, s.gas[i][0], db)
    s.solid_props[i] = properties(geom.material[i], float(s.solid[i]), db)


@wp.func
def fourth(t: float):
    return t * t * t * t


@wp.kernel
def radiate(d: Domain, geom: Geometry, db: Substance, s: Fields):
    # Six discrete ordinates. Each unobstructed pair sees equal and opposite
    # net grey-body flux. Unoccluded directions see the ambient environment.
    i = wp.tid()
    if geom.void[i] == 1.0:
        return
    x = coord(i, d.n)
    e = db.surface[geom.material[i]][0]
    local = fourth(s.solid_props[i][0])
    flux = float(0.0)
    for q in range(1, 7):
        ray = d.directions[q]
        cursor = x + ray
        j = address(cursor, d.n)
        if j < 0 or geom.void[j] == 1.0:
            while j >= 0:
                if geom.void[j] < 1.0:
                    break
                cursor = cursor + ray
                j = address(cursor, d.n)
            remote = fourth(d.air[0])
            eff = e * (1.0 - geom.void[i])
            if j >= 0:
                other = db.surface[geom.material[j]][0]
                eff = (1.0 - wp.max(geom.void[i], geom.void[j])) / (1.0 / e + 1.0 / other - 1.0)
                remote = fourth(s.solid_props[j][0])
            flux += eff * (remote - local)
    s.radiation[i] = 5.6703744e-8 * flux / d.dx


@wp.func
def harmonic(a: float, b: float):
    return 2.0 * a * b / (a + b)


@wp.kernel
def devolatilize(d: Domain, geom: Geometry, db: Substance, s: Fields):
    # Moist soil releases steam. Fuel, when a material actually has a burn rate, still
    # releases combustible vapour. Steam never enters the fuel channel.
    i = wp.tid()
    if geom.void[i] != 0.0:
        return
    law = db.chemistry[geom.material[i]]
    pos = coord(i, d.n)
    if law[2] == 0.0:
        if law[3] <= 0.0:
            return
        amount = law[3] * d.dt / float(FACE_LINKS)
        for q in range(1, FACE_LINKS + 1):
            j = address(pos + d.directions[q], d.n)
            if j >= 0 and geom.void[j] > 0.0:
                wp.atomic_add(s.steam, j, amount)
        return
    if float(s.fuel[i]) <= 0.0:
        return
    activation = wp.clamp((s.solid_props[i][0] - law[0]) * law[1], 0.0, 1.0)
    if activation == 0.0:
        return
    amount = wp.min(float(s.fuel[i]) / float(FACE_LINKS), d.air[2] * law[2] * activation * d.dt / float(FACE_LINKS))
    for q in range(1, FACE_LINKS + 1):
        j = address(pos + d.directions[q], d.n)
        if j >= 0 and geom.void[j] > 0.0:
            wp.atomic_add(s.vapor, j, amount)
            s.fuel[i] = s.fuel[i] - wp.float64(amount)


@wp.kernel
def exchange(d: Domain, geom: Geometry, db: Substance, s: Fields, updated: wp.array(dtype=wp.vec4)):
    i = wp.tid()
    p = geom.void[i]
    pos = coord(i, d.n)
    g = s.gas[i]
    fluid = s.gas_props[i]
    body = s.solid_props[i]
    m = geom.material[i]
    ambient = wp.vec4(0.0, d.air[2], 0.0, 0.0)
    diff = d.dt / (d.dx * d.dx)
    gas_heat = float(0.0)
    solid_heat = s.radiation[i] * d.dt
    incoming = wp.vec4(0.0)
    weight = float(0.0)
    for q in range(1, 7):
        axis = d.directions[q]
        j = address(pos + axis, d.n)
        if j < 0:
            v = wp.max(0.0, -wp.dot(wp.vec3(axis), s.velocity[i]))
            incoming += v * ambient
            weight += v
        else:
            r = geom.void[j]
            if p < 1.0 and r < 1.0:
                b = s.solid_props[j]
                solid_heat += diff * (1.0 - wp.max(p, r)) * harmonic(b[1], body[1]) * (b[0] - body[0])
            if p > 0.0 and r > 0.0:
                a = s.gas_props[j]
                common = wp.min(p, r)
                gas_heat += common * diff * harmonic(a[1], fluid[1]) * (a[0] - fluid[0])
                v = -0.5 * wp.dot(wp.vec3(axis), s.velocity[i] + s.velocity[j])
                f = common / p * (wp.max(v, 0.0) + d.air[3] * diff)
                incoming += f * s.gas[j]
                weight += f
            if p > r:
                other = s.solid_props[j]
                gas_heat += (p - r) * diff * harmonic(fluid[1], other[1]) * (other[0] - fluid[0])
            elif r > p:
                air = s.gas_props[j]
                solid_heat += (r - p) * diff * harmonic(body[1], air[1]) * (air[0] - body[0])

    if p > 0.0:
        # Donor mixture in the available pore volume, normalized by incoming mass.
        g = (g + incoming) / (1.0 + weight)
        g[0] += gas_heat / p
        g[2] += s.vapor[i] / p
        steam = s.steam[i] / p
        if steam > 0.0:
            room = wp.max(0.0, d.vapor_cap - g[3])
            g[3] = g[3] + wp.min(steam, room)
        s.vapor[i] = 0.0
        s.steam[i] = 0.0
        if p < 1.0:
            diameter = db.surface[m][1]
            if diameter == 0.0:
                diameter = d.dx
            nu = viscosity(fluid[0], d.air)
            re = wp.length(s.velocity[i] - geom.wall[i]) * d.dx * diameter / (d.dt * nu)
            pr = nu * fluid[2] / fluid[1]
            h = (2.0 + 1.1 * wp.pow(re, 0.6) * wp.pow(pr, 1.0 / 3.0)) * fluid[1] / diameter
            coupling = 6.0 * (1.0 - p) * h * d.dt / diameter
            inverse = 1.0 / (p * fluid[2]) + 1.0 / ((1.0 - p) * body[2])
            transfer = coupling * (body[0] - fluid[0]) / (1.0 + coupling * inverse)
            g[0] += transfer / p
            solid_heat -= transfer

        law = db.chemistry[m]
        released = float(0.0)
        if float(s.fuel[i]) > 0.0 and p < 1.0:
            active = wp.clamp((body[0] - law[0]) * law[1], 0.0, 1.0)
            react = g[1] * (1.0 - wp.exp(-law[2] * active * d.dt))
            consumed = wp.min(react, float(s.fuel[i]) * (1.0 - p) / p)
            s.fuel[i] = s.fuel[i] - wp.float64(consumed * p / (1.0 - p))
            released = consumed * (1.0 - law[3])
            g[1] -= released
            g[2] += consumed * law[3]
            g[3] += consumed * db.soot[m]
            solid_heat += released * p * d.energy

        activation = wp.clamp((fluid[0] - d.oxidation[0]) * d.oxidation[1], 0.0, 1.0)
        flame = wp.min(g[1], g[2]) * (1.0 - wp.exp(-d.oxidation[2] * activation * d.dt))
        g[1] -= flame
        g[2] -= flame
        g[0] += flame * d.energy
        g[3] = (g[3] + d.aerosol[0] * flame) * wp.exp(-activation * g[1] * d.aerosol[1] * d.dt)
        if wp.dot(geom.port[i], geom.port[i]) > 0.0:
            g = ambient
        s.burned[i] = s.burned[i] + wp.float64((flame + released) * p)
        s.power[i] = (flame + released) * p * d.energy / d.dt
        s.emission[i] = flame * p * d.energy / d.dt
    else:
        g = ambient
        s.power[i] = 0.0
        s.emission[i] = 0.0
    if p < 1.0:
        s.solid[i] = s.solid[i] + wp.float64(solid_heat / (1.0 - p))
    updated[i] = g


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
            db = Substance()
            db.table = wp.array(self.curves, dtype=wp.vec3)
            db.interval = wp.array(self.step, dtype=float)
            db.surface = wp.array([(m.emissivity, m.particle_mm * MM) for m in self.rows], dtype=wp.vec2)
            db.chemistry = wp.array([(m.ignition_c + K0, 1. / (m.hot_c - m.ignition_c) if m.rate else 0.,
                                      m.rate, m.volatile_share) for m in self.rows], dtype=wp.vec4)
            db.soot = wp.array([m.soot_yield for m in self.rows], dtype=float)
            self.device = db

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
        fraction = wp.zeros(grid.count, dtype=float)
        surface = wp.Mesh(points=wp.array(points * MM, dtype=wp.vec3),
                          indices=wp.array(flat.ravel(), dtype=int))
        wp.launch(sample_mesh, grid.count, [surface.id, wp.vec3(*(grid.low * MM)),
                  wp.vec3i(*grid.shape), grid.step * MM, int(env.terrain), fraction])
        solid = fraction.numpy()
    else:
        solid = raster_bvh(grid, points, flat.reshape(-1, 3), env.terrain)
    mid = np.where(solid > 0, tables.ids[env.material], 0).astype(np.int32)
    for region in env.materials:
        ids = grid.cells(region.low, region.high)
        mid[ids[solid[ids] > 0]] = tables.ids[region.name]
    return mid, 1. - solid * np.array([1. - r.void for r in tables.rows], np.float32)[mid]


def port_speed(port: Source) -> float:
    return port.flow_m3_h / (3600 * math.pi * (.5 * MM * port.diameter_mm) ** 2)


class Occupancy:
    """Static cut cells and a sparse set of moving material samples."""

    def __init__(self, grid: Grid, items: tuple[Item, ...], tables: Tables,
                 background: tuple[np.ndarray, np.ndarray], scale: float, surfaces=(), local_bounds=()):
        self.grid, self.items, self.db = grid, items, tables
        self.background, self.scale = background, scale
        self.local_bounds = local_bounds
        self.ports = [(item.source, next(i for i, target in enumerate(items)
                                       if target.name == item.source.outlet))
                      for item in items if item.source]
        self.bvhs = []
        for index, item in enumerate(items):
            if item.shape != Shape.MESH:
                self.bvhs.append(None)
                continue
            verts, polygons = surfaces[index]
            self.bvhs.append(BVHTree.FromPolygons(np.asarray(verts).tolist(), polygons))
        self.device = None
        if NVIDIA:
            self.device = Geometry()
            self.device.material = wp.empty(grid.count, dtype=int)
            self.device.void = wp.empty(grid.count, dtype=float)
            self.device.wall = wp.empty(grid.count, dtype=wp.vec3)
            self.device.port = wp.empty(grid.count, dtype=wp.vec3)
        self.poses = np.stack([rest(item) for item in items]) if items else np.zeros((0, 7))
        self.update(self.poses, 1.)

    def coverage(self, item: Item, pose: np.ndarray, index: int = 0) -> tuple[np.ndarray, np.ndarray]:
        local = self.local_bounds[index] if index < len(self.local_bounds) else None
        if item.shape == Shape.MESH:
            return self.mesh_coverage(index, pose, local)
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

    def mesh_coverage(self, index: int, pose: np.ndarray, local) -> tuple[np.ndarray, np.ndarray]:
        item = self.items[index]
        ids = self.grid.cells(*bounds(item, pose, local))
        if not ids.size:
            return ids, np.empty(0, np.float32)
        centres = self.grid.centres(ids)
        rot = basis(pose)
        step = float(self.grid.step)
        offsets = ((np.indices((SUBCELL, SUBCELL, SUBCELL)).reshape(3, -1).T - 1.) * (step / SUBCELL)) @ rot
        local_centres = (centres - pose[:3]) @ rot
        far = float(np.linalg.norm(self.grid.shape)) * step
        share = np.array([cell_fraction(self.bvhs[index], centre, offsets, step, far, False, far)
                          for centre in local_centres], np.float32)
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
        self.mid, self.p = (a.copy() for a in self.background)
        self.owner = np.full(n, -1, np.int32)
        self.wall = np.zeros((n, 3), np.float32)
        jet = np.zeros_like(self.wall)
        self.cells = []
        for i, (item, old, pose) in enumerate(zip(self.items, self.poses, poses)):
            ids, share = self.coverage(item, pose, i)
            material = self.db.ids[item.material]
            # A contact cell belongs to the greater occupied fraction.
            keep = share >= 1. - self.p[ids]
            ids, share = ids[keep], share[keep]
            self.mid[ids] = material
            self.owner[ids] = i
            self.p[ids] = 1. - share * (1. - self.db.rows[material].void)
            local = (self.grid.centres(ids) - pose[:3]) @ basis(pose)
            displacement = pose[:3] - old[:3] + local @ (basis(pose) - basis(old)).T
            self.wall[ids] = displacement * (MM / (dt * self.scale))
            self.cells.append(ids)
        self.cells = [ids[self.owner[ids] == i] for i, ids in enumerate(self.cells)]
        self.poses = poses
        for port, index in self.ports:
            self.outlet(port, poses[index], jet)
        self.jet = jet
        if self.device is not None:
            self.device.material.assign(self.mid)
            self.device.void.assign(self.p)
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


def lattice(config: Config, grid: Grid, keys: tuple[XYZ, ...], items: tuple[Item, ...]) -> tuple[Domain, int]:
    dx, dt, steps = paces(config, grid, keys, items)
    d = Domain()
    d.directions = wp.array(LATTICE_DIRECTIONS, dtype=wp.vec3i)
    d.weights = wp.array(LATTICE_WEIGHTS, dtype=float)
    d.n = wp.vec3i(*grid.shape)
    d.dx = dx
    d.dt = dt
    d.gravity = config.gravity
    d.cs = config.smagorinsky
    d.air = wp.vec4(config.ambient_c + K0, config.air_density,
                    config.air_density * config.oxygen, config.diffusivity)
    d.energy = config.heat_per_oxygen
    d.oxidation = wp.vec3(config.gas_ignition_c + K0, 1. / (config.gas_hot_c - config.gas_ignition_c),
                          config.oxidation_rate)
    d.aerosol = wp.vec2(config.gas_soot_yield, config.soot_oxidation)
    d.vapor_cap = VAPOR_SATURATION
    return d, steps


class Solver:
    def __init__(self, scene: Scene, items: tuple[Item, ...], grid: Grid, config: Config,
                 objects: list[bpy.types.Object], calm: bool, surfaces=(), local_bounds=()):
        wp.init()
        wp.set_device("cuda:0")
        self.grid, self.config = grid, config
        self.wind = () if calm else scene.wind
        self.d, self.steps = lattice(config, grid, self.wind, items)
        self.scale = self.d.dx / self.d.dt
        self.tables = Tables(scene.materials, config)
        static = sample_environment(grid, scene.environment, objects, self.tables)
        self.geo = Occupancy(grid, items, self.tables, static, self.scale, surfaces, local_bounds)
        self.buried = np.zeros((grid.count, 2), np.float64)
        self.buried[:, 1] = self.tables.capacity[static[0]]
        self.done = wp.Event()
        n = grid.count
        self.f = wp.empty(n * 19, dtype=float)
        self.next_f = wp.empty_like(self.f)
        s = self.s = Fields()
        s.velocity = wp.zeros(n, dtype=wp.vec3)
        self.old_u = wp.empty_like(s.velocity)
        gas = np.zeros((n, 4), np.float32)
        gas[:, GAS_OXYGEN] = self.d.air[2]
        solid = np.zeros(n, np.float32)
        prime_state(gas, solid, self.geo, scene)
        s.solid = wp.array(solid, dtype=wp.float64)
        s.fuel = wp.array(self.tables.capacity[self.geo.mid], dtype=wp.float64)
        s.gas = wp.array(gas, dtype=wp.vec4)
        self.next_gas = wp.empty_like(s.gas)
        s.gas_props = wp.empty(n, dtype=wp.vec3)
        s.solid_props = wp.empty_like(s.gas_props)
        s.radiation = wp.zeros(n, dtype=float)
        s.vapor = wp.zeros(n, dtype=float)
        s.steam = wp.zeros(n, dtype=float)
        s.power = wp.zeros(n, dtype=float)
        s.emission = wp.zeros(n, dtype=float)
        s.burned = wp.zeros(n, dtype=wp.float64)
        s.density = wp.ones(n, dtype=float)
        wind = wp.vec3(*(wind_at(self.wind, 0.) / self.scale))
        wp.launch(initialize_flow, n, [self.d, self.geo.device, wind, self.f, s.velocity])
        wp.launch(temperatures, n, [self.geo.device, self.tables.device, s])

    def move(self, poses: np.ndarray):
        geo = self.geo
        old_cells, old_p, old_poses, old_owner = geo.cells, geo.p, geo.poses, geo.owner
        geo.update(poses, 1. / self.config.fps)
        freed = np.flatnonzero((old_p == 0) & (geo.p > 0))
        if freed.size:
            wp.launch(expose, len(freed), [self.d, geo.device, wp.array(freed, dtype=int),
                                           self.f, self.s.velocity])
        # Pull by the inverse rigid transform, then normalize extensive quantities
        # over the new quadrature weights. Uncovered pores retain their local gas.
        energy, fuel = self.s.solid.numpy(), self.s.fuel.numpy()
        previous = np.column_stack((energy, fuel))
        covered = (old_owner < 0) & (geo.owner >= 0)
        self.buried[covered] = previous[covered]
        uncovered = (old_owner >= 0) & (geo.owner < 0)
        energy[uncovered], fuel[uncovered] = self.buried[uncovered].T
        for old, new, before, now in zip(old_cells, geo.cells, old_poses, poses):
            if not len(new):
                continue
            if not len(old):
                energy[new] = 0.
                fuel[new] = self.tables.capacity[geo.mid[new]]
                continue
            points = (self.grid.centres(new) - now[:3]) @ basis(now) @ basis(before).T + before[:3]
            sample = self.grid.indices(points)
            outside = ~np.isin(sample, old)
            if outside.any():
                src = self.grid.centres(old)
                for k in np.flatnonzero(outside):
                    sample[k] = old[np.argmin(np.sum((src - points[k]) ** 2, axis=1))]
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
        self.s.solid.assign(energy)
        self.s.fuel.assign(fuel)

    def advance(self, poses: np.ndarray, frame: int):
        self.move(poses)
        wp.launch(temperatures, self.grid.count, [self.geo.device, self.tables.device, self.s])
        self.substep = 0
        self.batch(frame)

    def batch(self, frame: int):
        # Bound the amount of work queued before returning control to Blender.
        n, g, db, s = self.grid.count, self.geo.device, self.tables.device, self.s
        end = min(self.steps, self.substep + SUBSTEPS_PER_BATCH)
        wp.launch(radiate, n, [self.d, g, db, s])
        for k in range(self.substep, end):
            seconds = (frame - 2 + (k + .5) / self.steps) / self.config.fps
            wind = wp.vec3(*(wind_at(self.wind, seconds) / self.scale))
            self.old_u, s.velocity = s.velocity, self.old_u
            wp.launch(flow, n, [self.d, g, db, s, wind, self.f, self.next_f, self.old_u])
            self.f, self.next_f = self.next_f, self.f
            wp.launch(devolatilize, n, [self.d, g, db, s])
            wp.launch(exchange, n, [self.d, g, db, s, self.next_gas])
            s.gas, self.next_gas = self.next_gas, s.gas
            wp.launch(temperatures, n, [g, db, s])
        self.substep = end
        wp.record_event(self.done)

    def snapshot(self, frame: int) -> Arrays:
        s = self.s
        data = dict(pose=self.geo.poses, void=self.geo.p, owner=self.geo.owner,
                    material=self.geo.mid, velocity=s.velocity.numpy() * self.scale,
                    gas=s.gas.numpy(), temperature=s.gas_props.numpy()[:, 0], rho=s.density.numpy(),
                    surface=s.solid_props.numpy()[:, 0], flame=s.emission.numpy(),
                    power=s.power.numpy(), fuel=s.fuel.numpy(), oxygen_used=s.burned.numpy(),
                    wind=wind_at(self.wind, (frame - 1) / self.config.fps))
        if not all(np.isfinite(v).all() for v in data.values()):
            raise FloatingPointError(f"Nonfinite physical state at frame {frame}")
        if min(data["temperature"].min(), data["surface"].min()) <= 0.:
            raise FloatingPointError(f"Invalid absolute temperature at frame {frame}")
        if data["rho"].min() <= 0. or data["gas"][:, 1:].min() < -1.e-6:
            raise FloatingPointError(f"Invalid density or concentration at frame {frame}")
        return data


# Vulkan field. The Warp kernels above stay for CUDA; this machine dispatches the same
# mathematics as float32 storage buffers. Channel numbers are the Python constants.
WIND_OFFSET = 48
DOMAIN_GLSL = f"""
struct Domain {{
  ivec4 n;
  vec4 air;
  vec4 timing;
  vec4 oxidation;
  vec4 aerosol;
  vec4 eq;
  vec4 flow;
  vec4 porous;
  vec4 moment;
  vec4 viscosity;
  vec4 heat;
  vec4 transfer;
  vec4 wind;
  ivec4 direction[{Q}];
  vec4 weight[{WEIGHT_PACKS}];
  vec4 surface[{MAX_MATERIALS}];
  vec4 chemistry[{MAX_MATERIALS}];
}};
"""
COMMON = (
    f"const int STATE_STRIDE = {STATE_STRIDE};\n"
    f"const int VEL_STRIDE = {VEL_STRIDE};\n"
    f"const int GAS_STRIDE = {GAS_STRIDE};\n"
    f"const int Q_COUNT = {Q};\n"
    f"const int FACE_COUNT = {FACE_LINKS};\n"
    f"const int WALL_STRIDE = 3;\n"
    f"const int S_SOLID = {S_SOLID};\nconst int S_FUEL = {S_FUEL};\nconst int S_VAPOR = {S_VAPOR};\n"
    f"const int S_RADIATION = {S_RADIATION};\nconst int S_GT = {S_GT};\nconst int S_GK = {S_GK};\n"
    f"const int S_GCP = {S_GCP};\nconst int S_ST = {S_ST};\nconst int S_SK = {S_SK};\n"
    f"const int S_SCP = {S_SCP};\nconst int S_POWER = {S_POWER};\nconst int S_EMISSION = {S_EMISSION};\n"
    f"const int S_BURNED = {S_BURNED};\nconst int S_STEAM = {S_STEAM};\n"
    f"const float VAPOR_SATURATION = {VAPOR_SATURATION:.6f};\n"
    + """
int addr(ivec3 p) {
  if (p.x < 0 || p.y < 0 || p.z < 0 || p.x >= domain.n.x || p.y >= domain.n.y || p.z >= domain.n.z)
    return -1;
  return p.x + domain.n.x * (p.y + domain.n.y * p.z);
}

ivec3 cell_of(int i) {
  int nx = domain.n.x;
  int nxy = nx * domain.n.y;
  return ivec3(i % nx, (i / nx) % domain.n.y, i / nxy);
}

ivec3 dir_of(int q) {
  return domain.direction[q].xyz;
}

float weight_of(int q) {
  vec4 packed = domain.weight[q >> 2];
  int lane = q & 3;
  if (lane == 0) return packed.x;
  if (lane == 1) return packed.y;
  if (lane == 2) return packed.z;
  return packed.w;
}

float equilibrium(vec3 e, vec3 u, float weight) {
  float align = dot(e, u);
  return weight * (1.0 + domain.eq.x * align + domain.eq.y * align * align - domain.eq.z * dot(u, u));
}

float viscosity_of(float t) {
  return domain.viscosity.x * pow(t / domain.viscosity.y, domain.viscosity.z) * domain.viscosity.w
      / (t + domain.heat.x) * t / (domain.air.x * domain.air.y);
}

float fourth(float t) {
  return t * t * t * t;
}

float harmonic(float a, float b) {
  return domain.moment.y * a * b / (a + b);
}

bool live(uint gid) {
  return gid < uint(domain.n.w);
}
""")
LOAD = {
    "velocity": "vec3 vel3(int i) { return vec3(velocity[i * VEL_STRIDE], velocity[i * VEL_STRIDE + 1], velocity[i * VEL_STRIDE + 2]); }\n",
    "prior": "vec3 prior3(int i) { return vec3(prior[i * VEL_STRIDE], prior[i * VEL_STRIDE + 1], prior[i * VEL_STRIDE + 2]); }\n",
    "wall": "vec3 wall3(int i) { return vec3(wall[i * WALL_STRIDE], wall[i * WALL_STRIDE + 1], wall[i * WALL_STRIDE + 2]); }\n",
    "jet": "vec3 jet3(int i) { return vec3(jet[i * WALL_STRIDE], jet[i * WALL_STRIDE + 1], jet[i * WALL_STRIDE + 2]); }\n",
    "gas": "vec4 gas4(int i) { return vec4(gas[i * GAS_STRIDE], gas[i * GAS_STRIDE + 1], gas[i * GAS_STRIDE + 2], gas[i * GAS_STRIDE + 3]); }\n",
}
DEVOL = """
float release_of(int j) {
  if (porosity[j] != 0.0 || cell[j * STATE_STRIDE + S_FUEL] <= 0.0) return 0.0;
  int m = int(material[j] + 0.5);
  vec4 law = domain.chemistry[m];
  float activation = clamp((cell[j * STATE_STRIDE + S_ST] - law.x) * law.y, 0.0, 1.0);
  if (activation == 0.0) return 0.0;
  float stock = cell[j * STATE_STRIDE + S_FUEL];
  return min(stock / float(FACE_COUNT), domain.air.z * law.z * activation * domain.timing.y / float(FACE_COUNT));
}
"""


class FieldBuffer:
    def __init__(self, values: np.ndarray):
        self.host = np.ascontiguousarray(values, np.float32).ravel()
        self.gpu = gpu.types.GPUStorageBuf(self.block())

    def block(self):
        return gpu.types.Buffer("FLOAT", (self.host.size,), self.host)

    def upload(self, values: np.ndarray):
        flat = np.ascontiguousarray(values, np.float32).ravel()
        if flat.shape != self.host.shape:
            raise ValueError(f"Field length {flat.size} does not match {self.host.size}")
        self.host[:] = flat
        self.gpu.update(self.block())

    def download(self) -> np.ndarray:
        raw = memoryview(self.gpu.read()).tobytes()
        if len(raw) != self.host.nbytes:
            raise RuntimeError(f"Readback is {len(raw)} bytes, expected {self.host.nbytes}")
        return np.frombuffer(raw, np.float32).copy()


class Uniform:
    def __init__(self, values: np.ndarray):
        self.host = np.ascontiguousarray(values, np.float32).ravel()
        self.gpu = gpu.types.GPUUniformBuf(self.block())

    def block(self):
        return gpu.types.Buffer("FLOAT", (self.host.size,), self.host)

    def upload(self):
        self.gpu.update(self.block())


class Program:
    def __init__(self, source: str, names: tuple[str, ...]):
        info = gpu.types.GPUShaderCreateInfo()
        info.typedef_source(DOMAIN_GLSL)
        info.uniform_buf(0, "Domain", "domain")
        for slot, name in enumerate(names, start=1):
            info.storage_buf(slot, "float", f"{name}[]", qualifiers={"READ", "WRITE"})
        info.local_group_size(WORKGROUP, 1, 1)
        loads = "".join(LOAD[name] for name in names if name in LOAD)
        info.compute_source(COMMON + loads + source)
        self.shader = gpu.shader.create_from_info(info)
        self.names = names

    def dispatch(self, threads: int, uniform: Uniform, bound: dict[str, FieldBuffer]):
        if threads <= 0:
            return
        self.shader.bind()
        self.shader.uniform_block("domain", uniform.gpu)
        for name in self.names:
            self.shader.storage_block(name, bound[name].gpu)
        gpu.compute.dispatch(self.shader, (threads + WORKGROUP - 1) // WORKGROUP, 1, 1)


class FieldLibrary:
    def __init__(self):
        self.initialize = Program("""
void main() {
  uint gid = gl_GlobalInvocationID.x;
  if (!live(gid)) return;
  int i = int(gid);
  vec3 v = domain.wind.xyz * porosity[i];
  velocity[i * VEL_STRIDE] = v.x;
  velocity[i * VEL_STRIDE + 1] = v.y;
  velocity[i * VEL_STRIDE + 2] = v.z;
  for (int q = 0; q < Q_COUNT; q++)
    population[q * domain.n.w + i] = equilibrium(vec3(dir_of(q)), v, weight_of(q));
}
""", ("porosity", "velocity", "population"))
        self.expose = Program("""
void main() {
  uint gid = gl_GlobalInvocationID.x;
  if (gid >= uint(domain.wind.w)) return;
  int i = int(freed[gid] + 0.5);
  vec3 v = wall3(i);
  velocity[i * VEL_STRIDE] = v.x;
  velocity[i * VEL_STRIDE + 1] = v.y;
  velocity[i * VEL_STRIDE + 2] = v.z;
  for (int q = 0; q < Q_COUNT; q++)
    population[q * domain.n.w + i] = equilibrium(vec3(dir_of(q)), v, weight_of(q));
}
""", ("wall", "velocity", "population", "freed"))
        self.flow = Program("""
void main() {
  uint gid = gl_GlobalInvocationID.x;
  if (!live(gid)) return;
  int i = int(gid);
  int count = domain.n.w;
  float p = porosity[i];
  if (p == 0.0) {
    vec3 v = wall3(i);
    velocity[i * VEL_STRIDE] = v.x;
    velocity[i * VEL_STRIDE + 1] = v.y;
    velocity[i * VEL_STRIDE + 2] = v.z;
    return;
  }
  ivec3 pos = cell_of(i);
  float rho = 0.0;
  vec3 momentum = vec3(0.0);
  vec3 normal = vec3(0.0);
  vec3 shear = vec3(0.0);
  for (int q = 0; q < Q_COUNT; q++) {
    ivec3 direction = dir_of(q);
    vec3 e = vec3(direction);
    float w = weight_of(q);
    ivec3 src = pos - direction;
    int j = addr(src);
    float val = 0.0;
    if (j < 0) {
      vec3 wind = domain.wind.xyz;
      bool incoming = (src.x < 0 && wind.x > 0.0) || (src.x >= domain.n.x && wind.x < 0.0)
                   || (src.y < 0 && wind.y > 0.0) || (src.y >= domain.n.y && wind.y < 0.0)
                   || (src.z < 0 && wind.z > 0.0) || (src.z >= domain.n.z && wind.z < 0.0);
      vec3 boundary = incoming ? wind : prior3(i);
      val = equilibrium(e, boundary, w);
    } else if (porosity[j] == 0.0) {
      int reverse = q + 2 * (q % 2) - 1;
      val = max(0.0, population[reverse * count + i] + domain.flow.x * w * dot(e, wall3(j)));
    } else {
      val = population[q * count + j];
    }
    rho += val;
    momentum += val * e;
    normal += val * e * e;
    shear += val * vec3(e.x * e.y, e.x * e.z, e.y * e.z);
  }
  vec3 u = momentum / rho;
  normal -= rho * (u * u + vec3(domain.eq.w));
  shear -= rho * vec3(u.x * u.y, u.x * u.z, u.y * u.z);
  float stress = sqrt(dot(normal, normal) + domain.moment.y * dot(shear, shear));
  float t = cell[i * STATE_STRIDE + S_GT];
  float nu = viscosity_of(t);
  float dx = domain.timing.x;
  float dt = domain.timing.y;
  float tau = domain.flow.y + domain.flow.z * nu * dt / (dx * dx);
  float cs = domain.timing.w;
  tau = domain.flow.y * (tau + sqrt(tau * tau + domain.flow.w * cs * cs * stress / rho));
  vec3 force = vec3(0.0, 0.0, domain.timing.z * dt * dt / dx * (1.0 - domain.air.x / t));
  vec3 target = u + force;
  if (p < 1.0) {
    int m = int(material[i] + 0.5);
    float scale = domain.surface[m].y;
    if (scale == 0.0) scale = dx;
    float ratio = (1.0 - p) / scale;
    float pore = p * p * p;
    float a = 1.0 + domain.porous.x * nu * dt * ratio * ratio / pore;
    float b = domain.porous.y * dx * ratio / pore;
    vec3 wallv = wall3(i);
    vec3 rel = target - wallv;
    target = wallv + domain.porous.z * rel / (a + sqrt(a * a + domain.moment.z * b * length(rel)));
  }
  float relaxation = 1.0 - 1.0 / tau;
  vec3 port = jet3(i);
  if (dot(port, port) > 0.0) {
    target = port;
    rho = 1.0;
    relaxation = 0.0;
  }
  velocity[i * VEL_STRIDE] = target.x;
  velocity[i * VEL_STRIDE + 1] = target.y;
  velocity[i * VEL_STRIDE + 2] = target.z;
  velocity[i * VEL_STRIDE + 3] = rho;
  float factor = 1.0;
  float delta[Q_COUNT];
  for (int q = 0; q < Q_COUNT; q++) {
    vec3 e = vec3(dir_of(q));
    vec3 diag = e * e - vec3(domain.eq.w);
    vec3 off = vec3(e.x * e.y, e.x * e.z, e.y * e.z);
    float dq = domain.eq.y * weight_of(q) * relaxation * (dot(diag, normal) + domain.moment.y * dot(off, shear));
    delta[q] = dq;
    if (dq < 0.0)
      factor = min(factor, -domain.porous.w * rho * equilibrium(e, target, weight_of(q)) / dq);
  }
  for (int q = 0; q < Q_COUNT; q++)
    streamed[q * count + i] = rho * equilibrium(vec3(dir_of(q)), target, weight_of(q)) + factor * delta[q];
}
""", ("porosity", "material", "wall", "jet", "velocity", "prior", "cell", "population", "streamed"))
        self.vapor = Program(DEVOL + """
float moisture_of(int j) {
  if (porosity[j] != 0.0) return 0.0;
  vec4 law = domain.chemistry[int(material[j] + 0.5)];
  if (law.z != 0.0 || law.w <= 0.0) return 0.0;
  return law.w * domain.timing.y / float(FACE_COUNT);
}

void main() {
  uint gid = gl_GlobalInvocationID.x;
  if (!live(gid)) return;
  int i = int(gid);
  if (porosity[i] <= 0.0) return;
  ivec3 pos = cell_of(i);
  float added = 0.0;
  float moist = 0.0;
  for (int q = 1; q <= FACE_COUNT; q++) {
    int j = addr(pos + dir_of(q));
    if (j >= 0) {
      added += release_of(j);
      moist += moisture_of(j);
    }
  }
  cell[i * STATE_STRIDE + S_VAPOR] += added;
  cell[i * STATE_STRIDE + S_STEAM] += moist;
}
""", ("porosity", "material", "cell"))
        self.fuel = Program(DEVOL + """
void main() {
  uint gid = gl_GlobalInvocationID.x;
  if (!live(gid)) return;
  int i = int(gid);
  float amount = release_of(i);
  if (amount == 0.0) return;
  ivec3 pos = cell_of(i);
  int exposed = 0;
  for (int q = 1; q <= FACE_COUNT; q++) {
    int j = addr(pos + dir_of(q));
    if (j >= 0 && porosity[j] > 0.0) exposed++;
  }
  cell[i * STATE_STRIDE + S_FUEL] -= amount * float(exposed);
}
""", ("porosity", "material", "cell"))
        self.exchange = Program("""
void main() {
  uint gid = gl_GlobalInvocationID.x;
  if (!live(gid)) return;
  int i = int(gid);
  float p = porosity[i];
  ivec3 pos = cell_of(i);
  vec4 g = gas4(i);
  vec3 fluid = vec3(cell[i * STATE_STRIDE + S_GT], cell[i * STATE_STRIDE + S_GK], cell[i * STATE_STRIDE + S_GCP]);
  vec3 body = vec3(cell[i * STATE_STRIDE + S_ST], cell[i * STATE_STRIDE + S_SK], cell[i * STATE_STRIDE + S_SCP]);
  int m = int(material[i] + 0.5);
  vec4 ambient = vec4(0.0, domain.air.z, 0.0, 0.0);
  float diff = domain.timing.y / (domain.timing.x * domain.timing.x);
  float gas_heat = 0.0;
  float solid_heat = cell[i * STATE_STRIDE + S_RADIATION] * domain.timing.y;
  vec4 incoming = vec4(0.0);
  float inflow = 0.0;
  vec3 self_v = vel3(i);
  for (int q = 1; q <= FACE_COUNT; q++) {
    ivec3 axis = dir_of(q);
    int j = addr(pos + axis);
    if (j < 0) {
      float face = max(0.0, -dot(vec3(axis), self_v));
      incoming += face * ambient;
      inflow += face;
    } else {
      float r = porosity[j];
      if (p < 1.0 && r < 1.0) {
        vec3 neighbour = vec3(cell[j * STATE_STRIDE + S_ST], cell[j * STATE_STRIDE + S_SK], cell[j * STATE_STRIDE + S_SCP]);
        solid_heat += diff * (1.0 - max(p, r)) * harmonic(neighbour.y, body.y) * (neighbour.x - body.x);
      }
      if (p > 0.0 && r > 0.0) {
        vec3 neighbour = vec3(cell[j * STATE_STRIDE + S_GT], cell[j * STATE_STRIDE + S_GK], cell[j * STATE_STRIDE + S_GCP]);
        float overlap = min(p, r);
        gas_heat += overlap * diff * harmonic(neighbour.y, fluid.y) * (neighbour.x - fluid.x);
        float face = -domain.moment.x * dot(vec3(axis), self_v + vel3(j));
        float coeff = overlap / p * (max(face, 0.0) + domain.air.w * diff);
        incoming += coeff * gas4(j);
        inflow += coeff;
      }
      if (p > r) {
        vec3 neighbour = vec3(cell[j * STATE_STRIDE + S_ST], cell[j * STATE_STRIDE + S_SK], cell[j * STATE_STRIDE + S_SCP]);
        gas_heat += (p - r) * diff * harmonic(fluid.y, neighbour.y) * (neighbour.x - fluid.x);
      } else if (r > p) {
        vec3 neighbour = vec3(cell[j * STATE_STRIDE + S_GT], cell[j * STATE_STRIDE + S_GK], cell[j * STATE_STRIDE + S_GCP]);
        solid_heat += (r - p) * diff * harmonic(body.y, neighbour.y) * (neighbour.x - body.x);
      }
    }
  }
  if (p > 0.0) {
    g = (g + incoming) / (1.0 + inflow);
    g.x += gas_heat / p;
    g.z += cell[i * STATE_STRIDE + S_VAPOR] / p;
    float steam = cell[i * STATE_STRIDE + S_STEAM] / p;
    if (steam > 0.0) {
      float room = max(0.0, VAPOR_SATURATION - g.w);
      g.w += min(steam, room);
    }
    cell[i * STATE_STRIDE + S_VAPOR] = 0.0;
    cell[i * STATE_STRIDE + S_STEAM] = 0.0;
    if (p < 1.0) {
      float diameter = domain.surface[m].y;
      if (diameter == 0.0) diameter = domain.timing.x;
      float nu = viscosity_of(fluid.x);
      float re = length(self_v - wall3(i)) * domain.timing.x * diameter / (domain.timing.y * nu);
      float pr = nu * fluid.z / fluid.y;
      float film = (domain.heat.y + domain.heat.z * pow(re, domain.heat.w) * pow(pr, domain.transfer.x))
                 * fluid.y / diameter;
      float coupling = domain.transfer.y * (1.0 - p) * film * domain.timing.y / diameter;
      float inverse = 1.0 / (p * fluid.z) + 1.0 / ((1.0 - p) * body.z);
      float moved = coupling * (body.x - fluid.x) / (1.0 + coupling * inverse);
      g.x += moved / p;
      solid_heat -= moved;
    }
    vec4 law = domain.chemistry[m];
    float released = 0.0;
    if (cell[i * STATE_STRIDE + S_FUEL] > 0.0 && p < 1.0) {
      float heated = clamp((body.x - law.x) * law.y, 0.0, 1.0);
      float react = g.y * (1.0 - exp(-law.z * heated * domain.timing.y));
      float consumed = min(react, cell[i * STATE_STRIDE + S_FUEL] * (1.0 - p) / p);
      cell[i * STATE_STRIDE + S_FUEL] -= consumed * p / (1.0 - p);
      released = consumed * (1.0 - law.w);
      g.y -= released;
      g.z += consumed * law.w;
      g.w += consumed * domain.surface[m].z;
      solid_heat += released * p * domain.oxidation.w;
    }
    float activation = clamp((fluid.x - domain.oxidation.x) * domain.oxidation.y, 0.0, 1.0);
    float flame = min(g.y, g.z) * (1.0 - exp(-domain.oxidation.z * activation * domain.timing.y));
    g.y -= flame;
    g.z -= flame;
    g.x += flame * domain.oxidation.w;
    g.w = (g.w + domain.aerosol.x * flame) * exp(-activation * g.y * domain.aerosol.y * domain.timing.y);
    if (dot(jet3(i), jet3(i)) > 0.0) g = ambient;
    float produced = (flame + released) * p;
    cell[i * STATE_STRIDE + S_BURNED] += produced;
    cell[i * STATE_STRIDE + S_POWER] = produced * domain.oxidation.w / domain.timing.y;
    cell[i * STATE_STRIDE + S_EMISSION] = flame * p * domain.oxidation.w / domain.timing.y;
  } else {
    g = ambient;
    cell[i * STATE_STRIDE + S_POWER] = 0.0;
    cell[i * STATE_STRIDE + S_EMISSION] = 0.0;
  }
  if (p < 1.0)
    cell[i * STATE_STRIDE + S_SOLID] += solid_heat / (1.0 - p);
  updated[i * GAS_STRIDE] = g.x;
  updated[i * GAS_STRIDE + 1] = g.y;
  updated[i * GAS_STRIDE + 2] = g.z;
  updated[i * GAS_STRIDE + 3] = g.w;
}
""", ("porosity", "material", "wall", "jet", "velocity", "gas", "updated", "cell"))
        self.radiate = Program("""
void main() {
  uint gid = gl_GlobalInvocationID.x;
  if (!live(gid)) return;
  int i = int(gid);
  float p = porosity[i];
  if (p == 1.0) return;
  ivec3 x = cell_of(i);
  int m = int(material[i] + 0.5);
  float e = domain.surface[m].x;
  float local = fourth(cell[i * STATE_STRIDE + S_ST]);
  float flux = 0.0;
  for (int q = 1; q <= FACE_COUNT; q++) {
    ivec3 ray = dir_of(q);
    ivec3 cursor = x + ray;
    int j = addr(cursor);
    if (j < 0 || porosity[j] == 1.0) {
      while (j >= 0) {
        if (porosity[j] < 1.0) break;
        cursor += ray;
        j = addr(cursor);
      }
      float remote = fourth(domain.air.x);
      float eff = e * (1.0 - p);
      if (j >= 0) {
        float other = domain.surface[int(material[j] + 0.5)].x;
        eff = (1.0 - max(p, porosity[j])) / (1.0 / e + 1.0 / other - 1.0);
        remote = fourth(cell[j * STATE_STRIDE + S_ST]);
      }
      flux += eff * (remote - local);
    }
  }
  cell[i * STATE_STRIDE + S_RADIATION] = domain.moment.w * flux / domain.timing.x;
}
""", ("porosity", "material", "cell"))
        self.temperatures = Program("""
vec3 properties(int m, float enthalpy) {
  float x = enthalpy / domain.surface[m].w;
  int k = clamp(int(x), 0, int(domain.transfer.w));
  float blend = x - float(k);
  int base = (m * int(domain.transfer.z) + k) * 3;
  return mix(vec3(curves[base], curves[base + 1], curves[base + 2]),
             vec3(curves[base + 3], curves[base + 4], curves[base + 5]), blend);
}

void main() {
  uint gid = gl_GlobalInvocationID.x;
  if (!live(gid)) return;
  int i = int(gid);
  vec3 gas_row = properties(0, gas[i * GAS_STRIDE]);
  vec3 solid_row = properties(int(material[i] + 0.5), cell[i * STATE_STRIDE + S_SOLID]);
  cell[i * STATE_STRIDE + S_GT] = gas_row.x;
  cell[i * STATE_STRIDE + S_GK] = gas_row.y;
  cell[i * STATE_STRIDE + S_GCP] = gas_row.z;
  cell[i * STATE_STRIDE + S_ST] = solid_row.x;
  cell[i * STATE_STRIDE + S_SK] = solid_row.y;
  cell[i * STATE_STRIDE + S_SCP] = solid_row.z;
}
""", ("material", "gas", "cell", "curves"))
        self.proof = Program("""
void main() {
  proof[0] = float(domain.n.x);
  proof[1] = domain.air.x;
  proof[2] = domain.timing.x;
  proof[3] = domain.timing.z;
  proof[4] = float(domain.direction[1].x);
  proof[5] = float(domain.direction[2].x);
  proof[6] = domain.weight[0].x;
  proof[7] = domain.surface[0].x;
}
""", ("proof",))
        print("Field shaders ready", flush=True)


class Ready:
    is_complete = True


class VulkanSolver:
    """Float32 lattice on Blender gpu.compute. The Warp kernels remain the CUDA path."""

    def __init__(self, scene: Scene, items: tuple[Item, ...], grid: Grid, config: Config,
                 objects: list[bpy.types.Object], calm: bool, shaders: FieldLibrary,
                 surfaces=(), local_bounds=()):
        self.grid, self.config, self.shaders = grid, config, shaders
        self.wind = () if calm else scene.wind
        self.dx, self.dt, self.steps = paces(config, grid, self.wind, items)
        self.scale = self.dx / self.dt
        self.tables = Tables(scene.materials, config)
        static = sample_environment(grid, scene.environment, objects, self.tables)
        self.geo = Occupancy(grid, items, self.tables, static, self.scale, surfaces, local_bounds)
        self.buried = np.zeros((grid.count, 2), np.float64)
        self.buried[:, 1] = self.tables.capacity[static[0]]
        self.done = Ready()
        self.wall_end = None
        self.substep = 0
        count = grid.count
        cell = np.zeros((count, STATE_STRIDE), np.float32)
        cell[:, S_FUEL] = self.tables.capacity[self.geo.mid]
        gas = np.zeros((count, GAS_STRIDE), np.float32)
        gas[:, GAS_OXYGEN] = config.air_density * config.oxygen
        prime_state(gas, cell[:, S_SOLID], self.geo, scene)
        velocity = np.zeros((count, VEL_STRIDE), np.float32)
        velocity[:, 3] = 1.
        self.host_cell = cell
        self.solid = cell[:, S_SOLID].astype(np.float64)
        self.fuel = cell[:, S_FUEL].astype(np.float64)
        self.cell = FieldBuffer(cell)
        self.gas = FieldBuffer(gas)
        self.updated = FieldBuffer(np.zeros_like(gas))
        self.velocity = FieldBuffer(velocity)
        self.prior = FieldBuffer(velocity.copy())
        self.population = FieldBuffer(np.zeros(count * Q, np.float32))
        self.streamed = FieldBuffer(np.zeros(count * Q, np.float32))
        self.porosity = FieldBuffer(self.geo.p)
        self.material = FieldBuffer(self.geo.mid.astype(np.float32))
        self.wall = FieldBuffer(self.geo.wall)
        self.jet = FieldBuffer(self.geo.jet)
        self.curves = FieldBuffer(self.tables.curves.reshape(-1))
        self.freed = FieldBuffer(np.zeros(count, np.float32))
        self.proof = FieldBuffer(np.zeros(8, np.float32))
        self.domain_values = self.pack_domain(wind_at(self.wind, 0.) / self.scale)
        self.uniform = Uniform(self.domain_values)
        self.check_domain()
        bound = self.bindings()
        self.shaders.initialize.dispatch(count, self.uniform, bound)
        prior = dict(bound)
        prior["velocity"] = self.prior
        self.shaders.initialize.dispatch(count, self.uniform, prior)
        self.shaders.temperatures.dispatch(count, self.uniform, bound)

    def pack_domain(self, wind: np.ndarray) -> np.ndarray:
        values = np.zeros(DOMAIN_FLOATS, np.float32)
        ints = values.view(np.int32)
        cursor = 0

        def ivec(row):
            nonlocal cursor
            ints[cursor:cursor + 4] = row
            cursor += 4

        def vec(row):
            nonlocal cursor
            values[cursor:cursor + 4] = row
            cursor += 4

        shape = self.grid.shape.astype(int)
        ivec((int(shape[0]), int(shape[1]), int(shape[2]), int(self.grid.count)))
        vec((self.config.ambient_c + K0, self.config.air_density,
             self.config.air_density * self.config.oxygen, self.config.diffusivity))
        vec((self.dx, self.dt, self.config.gravity, self.config.smagorinsky))
        vec((self.config.gas_ignition_c + K0, 1. / (self.config.gas_hot_c - self.config.gas_ignition_c),
             self.config.oxidation_rate, self.config.heat_per_oxygen))
        vec((self.config.gas_soot_yield, self.config.soot_oxidation, float(Q), float(FACE_LINKS)))
        vec((EQ_LINEAR, EQ_QUADRATIC, EQ_SPEED, CS2))
        vec((BOUNCE, TAU_HALF, TAU_VISC, SMAG))
        vec((ERGUN_VISC, ERGUN_INERTIA, POROUS_SOLVE, POSITIVITY))
        vec((HALF, SHEAR_WEIGHT, FOUR, STEFAN))
        vec((VISC_REF, VISC_T0, VISC_EXP, VISC_SUTHERLAND))
        vec((VISC_OFFSET, NUSSELT_BASE, NUSSELT_RE, NUSSELT_EXP))
        vec((PR_EXP, SPECIFIC_AREA, float(TABLE_COUNT), float(TABLE_COUNT - 2)))
        if cursor != WIND_OFFSET:
            raise RuntimeError(f"Wind uniform starts at {cursor}, expected {WIND_OFFSET}")
        vec((float(wind[0]), float(wind[1]), float(wind[2]), float(self.grid.count)))
        for direction in LATTICE_DIRECTIONS:
            ivec((int(direction[0]), int(direction[1]), int(direction[2]), 0))
        packed = np.zeros(WEIGHT_PACKS * 4, np.float32)
        packed[:Q] = LATTICE_WEIGHTS
        for row in packed.reshape(WEIGHT_PACKS, 4):
            vec(row)
        if len(self.tables.rows) > MAX_MATERIALS:
            raise ValueError(f"Material table holds {MAX_MATERIALS} rows")
        surface = np.zeros((MAX_MATERIALS, 4), np.float32)
        chemistry = np.zeros((MAX_MATERIALS, 4), np.float32)
        for index, material in enumerate(self.tables.rows):
            inverse = 1. / (material.hot_c - material.ignition_c) if material.rate else 0.
            surface[index] = (material.emissivity, material.particle_mm * MM,
                              material.soot_yield, float(self.tables.step[index]))
            chemistry[index] = (material.ignition_c + K0, inverse, material.rate, material.volatile_share)
        for row in surface:
            vec(row)
        for row in chemistry:
            vec(row)
        if cursor != DOMAIN_FLOATS:
            raise RuntimeError(f"Domain uniform is {cursor} floats, expected {DOMAIN_FLOATS}")
        self.surface0 = float(surface[0, 0])
        return values

    def check_domain(self):
        self.shaders.proof.dispatch(1, self.uniform, self.bindings())
        got = self.proof.download()
        expected = np.array((self.grid.shape[0], self.config.ambient_c + K0, self.dx, self.config.gravity,
                             LATTICE_DIRECTIONS[1][0], LATTICE_DIRECTIONS[2][0], LATTICE_REST, self.surface0),
                            np.float32)
        if not np.array_equal(got, expected):
            raise RuntimeError(f"Domain uniform layout {got.tolist()} != {expected.tolist()}")

    def bindings(self) -> dict[str, FieldBuffer]:
        return {"porosity": self.porosity, "material": self.material, "wall": self.wall, "jet": self.jet,
                "velocity": self.velocity, "prior": self.prior, "gas": self.gas, "updated": self.updated,
                "cell": self.cell, "population": self.population, "streamed": self.streamed,
                "curves": self.curves, "freed": self.freed, "proof": self.proof}

    def set_wind(self, wind: np.ndarray, launch: float | None = None):
        self.domain_values[WIND_OFFSET:WIND_OFFSET + 3] = np.array(wind, np.float32)
        self.domain_values[WIND_OFFSET + 3] = float(self.grid.count if launch is None else launch)
        self.uniform.host[:] = self.domain_values
        self.uniform.upload()

    def upload_geom(self):
        geo = self.geo
        self.porosity.upload(geo.p)
        self.material.upload(geo.mid.astype(np.float32))
        self.wall.upload(geo.wall)
        self.jet.upload(geo.jet)

    def expose(self, freed: np.ndarray):
        slots = np.zeros(self.grid.count, np.float32)
        slots[:freed.size] = freed
        self.freed.upload(slots)
        wind = self.domain_values[WIND_OFFSET:WIND_OFFSET + 3].copy()
        self.set_wind(wind, float(freed.size))
        self.shaders.expose.dispatch(int(freed.size), self.uniform, self.bindings())
        self.set_wind(wind)

    def move(self, poses: np.ndarray):
        geo = self.geo
        old_cells, old_p, old_poses, old_owner = geo.cells, geo.p, geo.poses, geo.owner
        geo.update(poses, 1. / self.config.fps)
        self.upload_geom()
        freed = np.flatnonzero((old_p == 0) & (geo.p > 0))
        if freed.size:
            self.expose(freed)
        energy, fuel = self.solid.copy(), self.fuel.copy()
        previous = np.column_stack((energy, fuel))
        covered = (old_owner < 0) & (geo.owner >= 0)
        self.buried[covered] = previous[covered]
        uncovered = (old_owner >= 0) & (geo.owner < 0)
        energy[uncovered], fuel[uncovered] = self.buried[uncovered].T
        for old, new, before, now in zip(old_cells, geo.cells, old_poses, poses):
            if not len(new):
                continue
            if not len(old):
                energy[new] = 0.
                fuel[new] = self.tables.capacity[geo.mid[new]]
                continue
            points = (self.grid.centres(new) - now[:3]) @ basis(now) @ basis(before).T + before[:3]
            sample = self.grid.indices(points)
            outside = ~np.isin(sample, old)
            if outside.any():
                src = self.grid.centres(old)
                for k in np.flatnonzero(outside):
                    sample[k] = old[np.argmin(np.sum((src - points[k]) ** 2, axis=1))]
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
        self.solid, self.fuel = energy, fuel
        self.host_cell[:, S_SOLID] = energy
        self.host_cell[:, S_FUEL] = fuel
        self.cell.upload(self.host_cell)

    def advance(self, poses: np.ndarray, frame: int):
        self.move(poses)
        self.shaders.temperatures.dispatch(self.grid.count, self.uniform, self.bindings())
        self.substep = 0
        self.batch(frame)

    def batch(self, frame: int):
        if self.wall_end is None:
            raise RuntimeError("Simulation clock is unset")
        end = min(self.steps, self.substep + SUBSTEPS_PER_BATCH)
        if time.perf_counter() >= self.wall_end:
            return
        count = self.grid.count
        self.shaders.radiate.dispatch(count, self.uniform, self.bindings())
        for step in range(self.substep, end):
            if time.perf_counter() >= self.wall_end:
                break
            seconds = (frame - 2 + (step + .5) / self.steps) / self.config.fps
            self.set_wind(wind_at(self.wind, seconds) / self.scale)
            self.velocity, self.prior = self.prior, self.velocity
            self.shaders.flow.dispatch(count, self.uniform, self.bindings())
            self.population, self.streamed = self.streamed, self.population
            self.shaders.vapor.dispatch(count, self.uniform, self.bindings())
            self.shaders.fuel.dispatch(count, self.uniform, self.bindings())
            self.shaders.exchange.dispatch(count, self.uniform, self.bindings())
            self.gas, self.updated = self.updated, self.gas
            self.shaders.temperatures.dispatch(count, self.uniform, self.bindings())
            self.substep = step + 1

    def snapshot(self, frame: int) -> Arrays:
        count = self.grid.count
        cell = self.cell.download().reshape(count, STATE_STRIDE)
        gas = self.gas.download().reshape(count, GAS_STRIDE)
        velocity = self.velocity.download().reshape(count, VEL_STRIDE)
        self.host_cell = cell
        self.solid = cell[:, S_SOLID].astype(np.float64)
        self.fuel = cell[:, S_FUEL].astype(np.float64)
        data = dict(pose=self.geo.poses, void=self.geo.p, owner=self.geo.owner, material=self.geo.mid,
                    velocity=velocity[:, :3] * self.scale, gas=gas, temperature=cell[:, S_GT],
                    rho=velocity[:, 3], surface=cell[:, S_ST], flame=cell[:, S_EMISSION],
                    power=cell[:, S_POWER], fuel=self.fuel, oxygen_used=cell[:, S_BURNED].astype(np.float64),
                    wind=wind_at(self.wind, (frame - 1) / self.config.fps))
        if not all(np.isfinite(v).all() for v in data.values()):
            raise FloatingPointError(f"Nonfinite physical state at frame {frame}")
        if min(data["temperature"].min(), data["surface"].min()) <= 0.:
            raise FloatingPointError(f"Invalid absolute temperature at frame {frame}")
        if data["rho"].min() <= 0. or data["gas"][:, 1:].min() < -1.e-6:
            raise FloatingPointError(f"Invalid density or concentration at frame {frame}")
        return data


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


def imported_mesh(item: Item) -> tuple[bpy.types.Mesh, float]:
    path = project(item.file)
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=str(path), forward_axis="Y", up_axis="Z")
    added = [obj for obj in bpy.data.objects if obj not in before]
    meshes = [obj.data for obj in added if obj.type == "MESH"]
    if len(meshes) != 1:
        raise ValueError(f"Expected one mesh in {path.name}")
    mesh = meshes[0]
    mesh.use_fake_user = True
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
        raise ValueError(f"Non-positive volume for {path.name}")
    for obj in added:
        bpy.data.objects.remove(obj, do_unlink=True)
    return mesh, volume


def body_mesh(item: Item) -> tuple[bpy.types.Mesh, float]:
    if item.shape == Shape.MESH:
        return imported_mesh(item)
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
    else:
        grain_surface(nodes, data, output)
    return material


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
                existing.use_nodes = True
                nodes = Nodes(existing.node_tree)
                for output in list(nodes.tree.nodes):
                    if output.type != "OUTPUT_MATERIAL" or not output.inputs["Surface"].is_linked:
                        continue
                    prior = output.inputs["Surface"].links[0].from_socket
                    color, strength = incandescence(nodes, material.emissivity)
                    light = nodes.node("ShaderNodeEmission")
                    nodes.wire(color, "Color", light, "Color")
                    nodes.wire(strength, 0, light, "Strength")
                    add = nodes.node("ShaderNodeAddShader")
                    nodes.tree.links.new(prior, add.inputs[0])
                    nodes.wire(light, 0, add, 1)
                    nodes.wire(add, 0, output, "Surface")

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
    # The field stays on Vulkan compute. The viewport is EEVEE so this Iris Xe
    # shows the mesh, the sun, and a shadow without a path-traced sample cloud.
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.use_shadows = True
    scene.eevee.shadow_ray_count = EEVEE_SHADOW_RAYS
    scene.eevee.shadow_resolution_scale = EEVEE_SHADOW_SCALE
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = VIEW_EXPOSURE
    scene.world = bpy.data.worlds.new("Atmosphere")
    scene.world.use_nodes = True
    nodes = Nodes(scene.world.node_tree)
    nodes.tree.nodes.clear()
    altitude, azimuth, power = spec.sun
    sun = bpy.data.lights.new("Sun", "SUN")
    sun.energy, sun.angle = power, math.radians(SUN_DISC_DEG)
    if hasattr(sun, "use_shadow"):
        sun.use_shadow = True
    lamp = link("Sun", sun)
    lamp.rotation_euler = (math.radians(90 - altitude), 0., math.radians(azimuth))
    sky = nodes.node("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_elevation, sky.sun_rotation = math.radians(altitude), math.radians(azimuth)
    sky.sun_disc = False
    # Camera rays see a blue sky. Bounce light stays dim so the soil keeps its colour.
    seen = nodes.node("ShaderNodeBackground", Strength=SKY_VIEW)
    bounce = nodes.node("ShaderNodeBackground", Strength=SKY_STRENGTH)
    nodes.wire(sky, "Color", seen, "Color")
    nodes.wire(sky, "Color", bounce, "Color")
    path = nodes.node("ShaderNodeLightPath")
    mix = nodes.node("ShaderNodeMixShader")
    nodes.wire(path, "Is Camera Ray", mix, 0)
    nodes.wire(bounce, "Background", mix, 1)
    nodes.wire(seen, "Background", mix, 2)
    nodes.wire(mix, "Shader", nodes.node("ShaderNodeOutputWorld"), "Surface")


class Volume:
    """One reusable geometry node tree evaluates the lattice into named VDB grids."""

    def __init__(self, grid: Grid, config: Config):
        self.cloud = bpy.data.pointclouds.new("Samples")
        self.cloud.resize(grid.count)
        holder = link("Samples", self.cloud)
        holder.hide_render = True
        holder.hide_set(True)
        centre = (grid.centres(np.arange(grid.count)) * MM).astype(np.float32)
        self.cloud.attributes["position"].data.foreach_set("vector", centre.ravel())
        volume = link("Atmospheric fields", bpy.data.volumes.new("Atmosphere"))
        tree = bpy.data.node_groups.new("Lattice fields", "GeometryNodeTree")
        tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        nodes = Nodes(tree)
        source = nodes.node("GeometryNodeObjectInfo", Object=holder)
        topology = nodes.node("GeometryNodeCubeGridTopology",
                              Bounds_Min=(grid.low + grid.step * .5) * MM,
                              Bounds_Max=(grid.high + grid.step * .5) * MM)
        for axis, value in zip("XYZ", grid.shape):
            topology.inputs[f"Resolution {axis}"].default_value = int(value)
        voxels = nodes.node("GeometryNodeGridVoxelize")
        voxels.data_type = "BOOLEAN"
        nodes.wire(topology, "Topology", voxels, "Grid")
        index = nodes.node("GeometryNodeInputVoxelIndex")
        value, socket = index, "Z"
        for axis, size in (("Y", grid.shape[1]), ("X", grid.shape[0])):
            mul = nodes.node("FunctionNodeIntegerMath")
            mul.operation = "MULTIPLY"
            mul.inputs[1].default_value = int(size)
            nodes.wire(value, socket, mul, 0)
            value = nodes.node("FunctionNodeIntegerMath")
            value.operation = "ADD"
            nodes.wire(mul, 0, value, 0)
            nodes.wire(index, axis, value, 1)
            socket = 0
        convert = nodes.node("GeometryNodeFieldToGrid")
        convert.data_type = "BOOLEAN"
        convert.grid_items.clear()
        nodes.wire(voxels, "Grid", convert, "Topology")
        prior, output = nodes.node("NodeGroupInput"), "Geometry"
        for name in ("density", "gas_kelvin", "reaction"):
            self.cloud.attributes.new(name, "FLOAT", "POINT")
            field = nodes.node("GeometryNodeInputNamedAttribute", Name=name)
            field.data_type = "FLOAT"
            sample = nodes.node("GeometryNodeSampleIndex")
            sample.data_type, sample.domain = "FLOAT", "POINT"
            nodes.wire(source, "Geometry", sample, "Geometry")
            nodes.wire(field, "Attribute", sample, "Value")
            nodes.wire(value, socket, sample, "Index")
            convert.grid_items.new("FLOAT", name)
            nodes.wire(sample, "Value", convert, name)
            store = nodes.node("GeometryNodeStoreNamedGrid", Name=name)
            store.data_type = "FLOAT"
            nodes.wire(convert, name, store, "Grid")
            nodes.wire(prior, output, store, "Volume")
            prior, output = store, "Volume"
        assign = nodes.node("GeometryNodeSetMaterial", Material=self.shader())
        nodes.wire(prior, output, assign, "Geometry")
        nodes.wire(assign, "Geometry", nodes.node("NodeGroupOutput"), "Geometry")
        volume.modifiers.new("Fields", "NODES").node_group = tree

    @staticmethod
    def shader() -> bpy.types.Material:
        material = bpy.data.materials.new("Participating medium")
        material.use_nodes = True
        nodes = Nodes(material.node_tree)
        nodes.tree.nodes.clear()
        shader = nodes.node("ShaderNodeVolumePrincipled", Density_Attribute="density",
                            Temperature_Attribute="", Color=STEAM_COLOR, Anisotropy=STEAM_ANISOTROPY)
        nodes.wire(nodes.attribute("gas_kelvin"), "Fac", shader, "Temperature")
        nodes.wire(nodes.attribute("reaction"), "Fac", shader, "Blackbody Intensity")
        nodes.wire(shader, "Volume", nodes.node("ShaderNodeOutputMaterial"), "Volume")
        return material

    def update(self, frame: Arrays):
        gas, t, p = frame["gas"], frame["temperature"], frame["void"]
        vapor = np.maximum(gas[:, GAS_VAPOR], 0.)
        density = np.minimum(p * VAPOR_VISUAL * vapor, VAPOR_DENSITY_CAP)
        emission = frame["flame"] * FLAME_VIEW_GAIN
        for key, array in (("density", density), ("gas_kelvin", t), ("reaction", emission)):
            self.cloud.attributes[key].data.foreach_set("value", np.ascontiguousarray(array, np.float32))
        self.cloud.update_tag()


class Arrows:
    def __init__(self, config: Config):
        self.config = config
        self.vertices = np.empty((0, 3), np.float32)
        self.enabled = config.arrow_enabled
        bpy.types.SpaceView3D.draw_handler_add(self.draw, (), "WINDOW", "POST_VIEW")

    def select(self, grid: Grid, frame: Arrays, speed: np.ndarray) -> np.ndarray:
        moving = (frame["void"] > self.config.arrow_void) & (speed > self.config.arrow_min_speed)
        ids = np.flatnonzero(moving)
        limit = self.config.arrow_samples
        if ids.size <= limit:
            return ids
        interior = self.config.arrow_interior
        if interior <= 0 or "owner" not in frame:
            return ids[np.linspace(0, ids.size - 1, limit, dtype=int)]
        solid = np.flatnonzero(frame["owner"] >= 0)
        if not solid.size:
            return ids[np.linspace(0, ids.size - 1, limit, dtype=int)]
        box = grid.centres(solid)
        low, high = box.min(0), box.max(0)
        centre = grid.centres(ids)
        inside = np.all((centre >= low) & (centre <= high), axis=1)
        return self.fill(ids[inside], ids[~inside], limit, interior)

    @staticmethod
    def fill(inner: np.ndarray, outer: np.ndarray, limit: int, interior: int) -> np.ndarray:
        keep_in = min(int(inner.size), interior, limit)
        keep_out = min(int(outer.size), limit - keep_in)
        if keep_in + keep_out < limit:
            keep_in = min(int(inner.size), limit - keep_out)

        def take(pool: np.ndarray, count: int) -> np.ndarray:
            if pool.size <= count:
                return pool
            return pool[np.linspace(0, pool.size - 1, count, dtype=int)]

        return np.concatenate((take(inner, keep_in), take(outer, keep_out)))

    def update(self, grid: Grid, frame: Arrays):
        u = frame["velocity"]
        speed = np.linalg.norm(u, axis=1)
        ids = self.select(grid, frame, speed)
        if not ids.size:
            self.vertices = np.empty((0, 3), np.float32)
            return
        base = grid.centres(ids) * MM
        axis = u[ids] / speed[ids, None]
        perpendicular = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis), axis=1)])
        perpendicular /= np.linalg.norm(perpendicular, axis=1, keepdims=True)
        pitch = grid.step * MM * max(1., (grid.count / self.config.arrow_samples) ** (1 / 3))
        length = pitch * (.2 + .75 * np.tanh(speed[ids, None] / 3.))
        tip = base + axis * length
        left = tip + (.16 * perpendicular - .29 * axis) * length
        right = tip - (.16 * perpendicular + .29 * axis) * length
        self.vertices = np.ascontiguousarray(np.vstack((np.stack((base, tip), 1),
                   np.stack((tip, left), 1), np.stack((tip, right), 1))).reshape(-1, 3), np.float32)

    def draw(self):
        if not self.enabled or not len(self.vertices):
            return
        shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        lines = batch_for_shader(shader, "LINES", {"pos": self.vertices})
        depth, blend = gpu.state.depth_test_get(), gpu.state.blend_get()
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("ALPHA")
        shader.bind()
        shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        shader.uniform_float("lineWidth", self.config.arrow_width)
        shader.uniform_float("color", (*self.config.arrow_color, self.config.arrow_alpha))
        lines.draw(shader)
        gpu.state.blend_set(blend)
        gpu.state.depth_test_set(depth)


class View:
    def __init__(self, config: Config):
        self.window = bpy.context.window_manager.windows[0]
        self.area = next(a for a in self.window.screen.areas if a.type == "VIEW_3D")
        self.region = next(r for r in self.area.regions if r.type == "WINDOW")
        self.ui = next(r for r in self.area.regions if r.type == "UI")
        self.space = self.area.spaces.active
        self.space.show_region_ui = True
        self.space.overlay.show_overlays = False
        self.space.show_gizmo = False
        self.arrows = Arrows(config)
        self.config = config
        self.bodies = []

    def context(self):
        return bpy.context.temp_override(window=self.window, area=self.area, region=self.region)

    def load(self, spec: Scene):
        for obj in list(bpy.context.scene.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        self.bodies.clear()
        self.environment = load_environment(spec.environment)
        self.materials = {m.name: (m, surface_material(m)) for m in spec.materials}
        lighting(spec, self.config)
        region = self.space.region_3d
        region.view_perspective = "PERSP"
        if len(spec.view) >= 8:
            region.view_location = spec.view[:3]
            region.view_rotation = Quaternion(spec.view[3:7]).normalized()
            region.view_distance = spec.view[7]
        self.space.clip_start = CLIP_START
        self.space.clip_end = CLIP_END
        self.space.shading.type = "RENDERED"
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
        self.surfaces, self.local_bounds = [], []
        for item in items:
            material, shader = self.materials[item.material]
            mesh, volume = body_mesh(item)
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
                polygons = [tuple(int(index) for index in polygon.vertices) for polygon in mesh.polygons]
                self.surfaces.append((local.copy(), polygons))
                self.local_bounds.append((local.min(0), local.max(0)))
            else:
                self.surfaces.append(None)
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
        seconds = config.run_seconds / config.render_seconds / config.fps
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
        region.view_rotation = Euler((math.radians(VIEW_ELEVATION), 0., math.radians(VIEW_AZIMUTH)),
                                     "XYZ").to_quaternion()
        self.area.tag_redraw()

    def frame_subject(self, items: tuple[Item, ...]) -> None:
        boxes = [bounds(item, rest(item), self.local_bounds[index]) for index, item in enumerate(items)]
        lo = np.min([box[0] for box in boxes], axis=0)
        hi = np.max([box[1] for box in boxes], axis=0)
        center = (lo + hi) * HALF
        center = np.array((center[0], center[1], lo[2] + (hi[2] - lo[2]) * SUBJECT_AIM), float)
        self.space.lens = SUBJECT_LENS_MM
        region = self.space.region_3d
        region.view_perspective = "PERSP"
        region.view_location = Vector((center * MM).tolist())
        region.view_distance = SUBJECT_DISTANCE_M
        region.view_rotation = Euler((math.radians(VIEW_ELEVATION), 0., math.radians(VIEW_AZIMUTH)),
                                     "XYZ").to_quaternion()
        self.area.tag_redraw()
        print(f"Camera {SUBJECT_DISTANCE_M:.1f} m  lens {SUBJECT_LENS_MM:.0f} mm", flush=True)

    def clear_earth(self) -> None:
        kept = []
        for obj in self.environment:
            if obj.name != EARTH_NAME:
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
        mesh = bpy.data.meshes.new(EARTH_NAME)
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
        mesh.materials.append(self.materials[EARTH_NAME][1])
        self.environment.append(link(EARTH_NAME, mesh))
        bpy.context.view_layer.update()

    def present(self, grid: Grid, data: Arrays):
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
        self.volume.update(data)
        self.arrows.update(grid, data)
        self.area.tag_redraw()

    def screenshot(self, path: Path):
        destination = project(path)
        destination.parent.mkdir(exist_ok=True, parents=True)
        bpy.ops.screen.screenshot(filepath=str(destination), check_existing=False)


# Recording is opt-in. The manifest contains the complete scene declaration,
# including all parameters needed to display it after the declaration changes.
def decode_scene(raw: dict) -> Scene:
    def region(value: dict) -> Region:
        return Region(**value)

    def item(value: dict) -> Item:
        value["shape"] = Shape(value["shape"])
        if value["source"]:
            value["source"] = Source(**value["source"])
        return Item(**value)

    env = raw["environment"]
    for key in ("materials", "replace"):
        env[key] = tuple(map(region, env[key]))
    return Scene(raw["name"], Environment(**env), tuple(Material(**m) for m in raw["materials"]),
                 tuple(map(item, raw["items"])),
                 tuple(Variant(v["name"], tuple(map(item, v["items"]))) for v in raw["variants"]),
                 tuple(map(region, raw["regions"])), tuple(raw["wind"]), raw["view"], raw["sun"])


class Recording:
    def __init__(self, spec: Scene, variant: str, config: Config, grid: Grid, calm: bool):
        self.folder = OUT / "runs" / f"{spec.name}-{variant}-{time.time_ns()}"
        self.folder.mkdir(parents=True)
        np.savez_compressed(self.folder / "run.npz", scene=json.dumps(asdict(spec)),
                            variant=variant, config=json.dumps(asdict(config)), calm=calm,
                            low=grid.low, shape=grid.shape, step=grid.step)
        print(f"Recording to {self.folder.relative_to(ROOT)}", flush=True)

    def write(self, frame: int, data: Arrays):
        np.savez_compressed(self.folder / f"{frame:08d}.npz", **data)


class Replay:
    def __init__(self, folder: Path):
        location = project(folder)
        with np.load(location / "run.npz", allow_pickle=False) as run:
            self.spec = decode_scene(json.loads(run["scene"].item()))
            self.variant = str(run["variant"].item())
            self.config = Config(**json.loads(run["config"].item()))
            self.calm = bool(run["calm"].item())
            self.grid = Grid(run["low"], run["shape"], float(run["step"].item()))
        self.files = sorted(location.glob("[0-9]*.npz"))
        if not self.files:
            raise ValueError(f"No recorded frames in {location}")

    def read(self, number: int) -> Arrays:
        with np.load(self.files[number - 1], allow_pickle=False) as record:
            return dict(record)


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
        self.shaders = None if NVIDIA else FieldLibrary()
        self.args = args
        self.phase = Phase.READY
        self.replay = Replay(args.replay) if args.replay else None
        self.recording = None
        self.pending = False
        self.earth = False
        self.frame = 0
        self.rows = []
        self.shots = {}
        for number, path in args.shot_at:
            self.shots.setdefault(int(number), []).append(Path(path))
        if self.replay:
            self.config, self.calm = self.replay.config, self.replay.calm
            scene, variant = self.replay.spec, self.replay.variant
        else:
            self.calm = args.calm
            if args.mesh:
                self.earth = True
                self.config = Config(
                    cell_mm=args.cell, ambient_c=AIR_AMBIENT_C,
                    arrow_samples=AIR_ARROW_COUNT, arrow_interior=AIR_ARROW_INTERIOR,
                    arrow_void=HALF, arrow_color=AIR_ARROW_COLOR, arrow_width=AIR_ARROW_WIDTH,
                    arrow_alpha=AIR_ARROW_ALPHA, arrow_enabled=True)
                scene, variant = mesh_scene(args.mesh, self.config), ""
            else:
                self.config = Config(cell_mm=args.cell)
                scene, variant = SCENES[args.scene], args.variant
        self.last = len(self.replay.files) if self.replay else self.config.end_frame
        if args.stop_at:
            self.last = min(self.last, args.stop_at)
        world = bpy.context.scene
        world.render.fps, world.render.fps_base = self.config.fps, 1.
        world.frame_start, world.frame_end = 1, self.config.end_frame
        world.frame_set(1)
        world.unit_settings.system = "METRIC"
        self.view = View(self.config)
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
        seated = []
        for item, local in zip(items, self.view.local_bounds):
            if local is None:
                seated.append(item)
                continue
            lo, hi = local
            mid = (lo + hi) * HALF
            position = (float(-mid[0]), float(-mid[1]), float(-lo[2] + SEAT_CLEARANCE_MM))
            seated.append(replace(item, position=position))
            print(f"Seated {item.name} at {position[0]:.1f} {position[1]:.1f} {position[2]:.1f} mm",
                  flush=True)
        for item, obj in zip(seated, self.view.bodies):
            place(obj, rest(item))
        return tuple(seated)

    def start(self):
        self.phase = Phase.RUNNING
        self.frame = 1
        self.clock = time.perf_counter()
        self.started = self.clock
        if self.replay:
            self.grid = self.replay.grid
        else:
            local = self.view.local_bounds
            margin = MESH_MARGIN_MM if self.earth else None
            sink = EARTH_DEPTH_MM if self.earth else 0.
            self.grid = Grid.around(self.items, self.config, self.calm, local, margin, sink)
            print(f"Grid {'x'.join(str(int(v)) for v in self.grid.shape)} at {self.grid.step:g} mm", flush=True)
            self.motion = Dynamics(self.view, self.items, self.config)
            if NVIDIA:
                self.solver = Solver(self.spec, self.items, self.grid, self.config,
                                     self.view.environment, self.calm, self.view.surfaces, local)
            else:
                self.solver = VulkanSolver(self.spec, self.items, self.grid, self.config,
                                           self.view.environment, self.calm, self.shaders,
                                           self.view.surfaces, local)
            self.solver.wall_end = self.clock + self.config.run_seconds
            if self.args.save:
                self.recording = Recording(self.spec, self.variant, self.config, self.grid, self.calm)
        if not self.spec.view:
            if self.earth:
                self.view.frame_subject(self.items)
            else:
                self.view.frame_grid(self.grid, self.config)
        self.view.volume = Volume(self.grid, self.config)
        self.view.environment_heat = EnvironmentHeat(
            self.view.environment, self.grid, self.view.materials[self.spec.environment.material],
            self.config.ambient_c + K0)
        self.samples = [(r.name, self.grid.cells(r.low, r.high)) for r in self.spec.regions]
        self.publish()

    def publish(self):
        if self.replay:
            bpy.context.scene.frame_set(self.frame)
            data = self.replay.read(self.frame)
        else:
            data = self.solver.snapshot(self.frame)
        self.view.present(self.grid, data)
        if self.recording:
            self.recording.write(self.frame, data)
        self.measure(data)
        self.deadline = time.perf_counter() + self.config.render_seconds
        self.pending = False

    def measure(self, data: Arrays):
        dt = time.perf_counter() - self.started
        p = data["void"]
        u = np.linalg.norm(data["velocity"], axis=1)
        t = data["temperature"] - K0
        body = data["surface"] - K0
        volume = (self.grid.step * MM) ** 3
        seconds = (self.frame - 1) / self.config.fps
        rows = [f"Frame {self.frame}   {seconds:.3f} s", f"Frame time  {dt:.3f} s",
                f"Wind  {np.linalg.norm(data['wind']):.2f} m/s",
                f"Air peak  {u[p > 0].max():.2f} m/s",
                f"Gas peak  {t[p > 0].max():.1f} °C",
                f"Surface peak  {body[p < 1].max():.1f} °C",
                f"Release  {data['power'].sum() * volume / 1000:.3f} kW",
                f"O₂ used  {data['oxygen_used'].sum() * volume * 1000:.3f} g"]
        if self.earth:
            earth_id = self.solver.tables.ids[self.spec.environment.material]
            ground = (data["material"] == earth_id) & (data["owner"] < 0) & (p < 1.)
            if ground.any():
                rows.append(f"{self.spec.environment.material}  {float(body[ground].mean()):.1f} °C")
            for index, item in enumerate(self.items):
                owned = data["owner"] == index
                if owned.any():
                    rows.append(f"{item.name}  {float(body[owned].mean()):.1f} °C")
            rows.append(f"Vapor  {float(data['gas'][:, GAS_VAPOR].max()) * 1000.:.1f} g/m³")
        for item in self.items:
            if item.source:
                rows.append(f"{item.name}  {item.source.flow_m3_h:g} m³/h")
        for name, ids in self.samples:
            fluid = ids[p[ids] > 0]
            occupied = ids[p[ids] < 1]
            rows.append(name)
            if fluid.size:
                rows.append(f"  {u[fluid].mean():.2f} m/s   {t[fluid].mean():.1f} °C")
            if occupied.size:
                rows.append(f"  Solid  {body[occupied].mean():.1f} °C")
        self.rows = rows
        print(" | ".join(rows), flush=True)
        print(
            f"Readout wind {np.linalg.norm(data['wind']):.2f} m/s "
            f"gas {float(t[p > 0].max()):.1f} C "
            f"surface {float(body[p < 1].max()):.1f} C "
            f"release {float(data['power'].sum() * volume / 1000):.3f} kW "
            f"oxygen {float(data['oxygen_used'].sum() * volume * 1000):.3f} g "
            f"vapor {float(data['gas'][:, GAS_VAPOR].max()):.6f}",
            flush=True)
        self.view.ui.tag_redraw()

    def expired(self) -> bool:
        return hasattr(self, "clock") and time.perf_counter() >= self.clock + self.config.run_seconds

    def finish(self):
        if self.phase == Phase.FINISHED:
            return
        self.phase = Phase.FINISHED
        self.view.area.tag_redraw()
        if self.args.shot:
            settle = time.perf_counter() + SHOT_SETTLE_S
            while time.perf_counter() < settle:
                bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
            self.view.screenshot(self.args.shot)
        else:
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
        print(f"Frames {self.frame}", flush=True)
        print("State stayed finite", flush=True)
        print(f"Elapsed {time.perf_counter() - self.clock:.3f} s", flush=True)
        solver = getattr(self, "solver", None)
        if solver is not None and len(solver.geo.poses):
            print(f"Body centre {solver.geo.poses[0, :3].tolist()} mm", flush=True)
        self.view.ui.tag_redraw()
        if self.args.start:
            bpy.context.preferences.view.use_save_prompt = False
            bpy.ops.wm.quit_blender()

    def tick(self):
        if self.phase == Phase.FINISHED:
            return
        expired = self.expired()
        if self.pending:
            if self.solver.done.is_complete:
                if self.solver.substep == self.solver.steps or expired:
                    self.publish()
                    if expired:
                        self.finish()
                elif self.phase == Phase.RUNNING:
                    self.solver.batch(self.frame)
            return
        if self.phase == Phase.RUNNING and expired:
            self.finish()
            return
        if self.phase != Phase.RUNNING or time.perf_counter() < self.deadline:
            return
        for path in self.shots.pop(self.frame, ()):
            self.view.screenshot(path)
        if self.args.shot and self.frame == self.last:
            self.view.screenshot(self.args.shot)
        if self.frame == self.last:
            self.phase = Phase.FINISHED
            self.view.ui.tag_redraw()
            if self.args.stop_at:
                bpy.context.preferences.view.use_save_prompt = False
                bpy.ops.wm.quit_blender()
            return
        self.frame += 1
        self.started = time.perf_counter()
        if self.replay:
            self.publish()
        else:
            self.solver.advance(self.motion.advance(self.frame), self.frame)
            self.pending = True

    def timer(self) -> float | None:
        with self.view.context():
            self.tick()
        if self.phase != Phase.FINISHED:
            return self.config.timer_seconds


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

class ToggleVectors(bpy.types.Operator):
    bl_idname = "forgecad.vectors"
    bl_label = "Air velocity"

    def execute(self, context):
        APP.view.arrows.enabled = not APP.view.arrows.enabled
        APP.view.area.tag_redraw()
        return {"FINISHED"}


class Sidebar(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_forgecad"
    bl_label = "Simulation"
    bl_category = "ForgeCAD"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    def draw(self, context):
        layout = self.layout
        if APP.phase == Phase.READY and not APP.replay:
            layout.label(text="Scene")
            for name in SCENES:
                op = layout.operator(ChooseScene.bl_idname, text=name, depress=APP.spec.name == name)
                op.scene_name = name
            layout.label(text="Variant")
            for v in APP.spec.variants:
                op = layout.operator(ChooseScene.bl_idname, text=v.name, depress=v.name == APP.variant)
                op.scene_name, op.variant = APP.spec.name, v.name
        else:
            layout.label(text=f"{APP.spec.name} / {APP.variant}")
        if APP.phase == Phase.FINISHED:
            layout.label(text="Finished")
        else:
            label = {Phase.READY: "Start", Phase.RUNNING: "Pause", Phase.PAUSED: "Resume"}[APP.phase]
            layout.operator(Playback.bl_idname, text=label,
                            icon="PAUSE" if APP.phase == Phase.RUNNING else "PLAY")
        layout.operator(ToggleVectors.bl_idname, depress=APP.view.arrows.enabled)
        column = layout.column(align=True)
        for row in APP.rows:
            column.label(text=row)


def open_panel():
    APP.view.ui.active_panel_category = Sidebar.bl_category
    APP.view.area.tag_redraw()
    if APP.args.start or APP.replay:
        with APP.view.context():
            bpy.ops.forgecad.playback("EXEC_DEFAULT")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="ForgeCAD")
    parser.add_argument("target", nargs="?")
    parser.add_argument("--variant", default="")
    parser.add_argument("--cell", type=float, default=Config().cell_mm)
    for flag in ("calm", "start", "save"):
        parser.add_argument(f"--{flag}", action="store_true")
    parser.add_argument("--shot", type=Path)
    parser.add_argument("--shot-at", nargs=2, action="append", default=[], metavar=("FRAME", "PATH"))
    parser.add_argument("--stop-at", type=int)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if bool(args.target) == bool(args.replay):
        parser.error("Choose a scene, an object, or a recording")
    if args.replay and (args.save or args.variant or args.calm):
        parser.error("Replay uses the recorded configuration")
    args.scene, args.mesh = "", None
    if args.target:
        if args.target in SCENES:
            args.scene = args.target
        else:
            mesh = project(args.target)
            if mesh.suffix.lower() != ".obj" or not mesh.is_file():
                parser.error("Choose a scene, an object, or a recording")
            if args.variant:
                parser.error("An object file has no variant")
            args.mesh = mesh
    if args.cell <= 0. or not math.isfinite(args.cell):
        parser.error("Cell size must be positive and finite")
    return args


bpy.context.preferences.view.show_splash = False
APP = Application(arguments())
for ui_class in (ChooseScene, Playback, ToggleVectors, Sidebar):
    bpy.utils.register_class(ui_class)
bpy.app.timers.register(open_panel, first_interval=.5)

