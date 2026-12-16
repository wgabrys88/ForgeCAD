"""Mesh physics. OBJ is the only geometry. Vendor kernels live in iris.py and nvidia.py."""

import argparse
import json
import math
import os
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
import openvdb as vdb
from gpu_extras.batch import batch_for_shader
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
# Velocity glyphs stay on the sidebar toggle. The default air picture is the voxel field.
AIR_ARROW_COUNT = 36
AIR_ARROW_INTERIOR = 18
AIR_ARROW_WIDTH = 3.
AIR_ARROW_ALPHA = 0.95
AIR_ARROW_COLOR: XYZ = (1., 0.86, 0.18)
AIR_QUIET = 0.15
AIR_FRACTION_FLOOR = 0.08
# OpenFOAM rainbow, HSV between the stops. Fire is the black-body table, RGB.
RAINBOW: tuple[tuple[float, XYZ], ...] = (
    (0., (0., 0., 1.)),
    (0.5, (0., 1., 0.)),
    (1., (1., 0., 0.)),
)
FIRE: tuple[tuple[float, XYZ], ...] = (
    (0., (0., 0., 0.)),
    (0.4, (0.901961, 0., 0.)),
    (0.8, (0.901961, 0.901961, 0.)),
    (1., (1., 1., 1.)),
)
AIR_MAPS = (
    ("speed", "Speed"),
    ("pressure", "Pressure"),
    ("temperature", "Temperature"),
    ("vapor", "Vapor"),
    ("oxygen", "Oxygen used"),
    ("heat", "Heat"),
    ("turbulence", "Turbulence"),
)
SHOT_WIDTH = 1600
SHOT_HEIGHT = 900
MESH_MARGIN_MM: XYZ = (400., 400., 400.)
SEAT_CLEARANCE_MM = 2.
VAPOR_SATURATION = 0.016
VAPOR_LAYER = 0.011
VAPOR_VISUAL = 28.
VAPOR_DENSITY_CAP = 0.45
AIR_CARRIER = 0.18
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

def stock_materials(ambient: float) -> tuple[Material, ...]:
    """Wolfram values only. Emissivity is unknown, so it stays 0 and radiation is off."""
    return (
        Material("Concrete", 2370., ((ambient, 1000.),), ((ambient, 0.4),),
                 (0.62, 0.60, 0.56), 0.86, emissivity=0.),
        Material("Wood", 630., ((ambient, 390.),), ((ambient, 0.14),),
                 (0.45, 0.28, 0.12), 0.72, emissivity=0., finish=GRAIN),
        Material("Charcoal", 305., ((ambient, 1000.),), ((ambient, 0.2),),
                 (0.12, 0.10, 0.09), 0.9, emissivity=0., heating_value=26_400_000.),
    )


def mesh_scene(path: Path, config: Config, material: str, initial_c: float = 18.) -> Scene:
    """One OBJ on a concrete ground. The mesh is the only solid."""
    names = {row.name for row in stock_materials(config.ambient_c)}
    if material not in names:
        raise ValueError(f"Unknown material {material}")
    relative = path.resolve().relative_to(ROOT).as_posix()
    body = Item(Path(relative).stem, material, (0., 0., 0.), (0., 0., 0.), Shape.MESH,
                initial_c=initial_c, file=relative)
    ground = Environment("", "Concrete", terrain=True, initial_c=22.)
    return Scene(path.stem, ground, stock_materials(config.ambient_c), (body,), (), (),
                 AIR_WIND, (), DEFAULT_SUN)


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


def imported_mesh(item: Item) -> tuple[bpy.types.Mesh, float]:
    path = project(item.file)
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=str(path), forward_axis="Y", up_axis="Z")
    added = [obj for obj in bpy.data.objects if obj not in before]
    added = [obj for obj in added if obj.type == "MESH"]
    if not added:
        raise ValueError(f"No mesh in {path.name}")
    for obj in list(bpy.context.view_layer.objects):
        obj.select_set(False)
    for obj in added:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = added[0]
    if len(added) > 1:
        bpy.ops.object.join()
    mesh = bpy.context.view_layer.objects.active.data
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
    bpy.data.objects.remove(bpy.context.view_layer.objects.active, do_unlink=True)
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
    scene.eevee.volumetric_tile_size = "2"
    scene.eevee.volumetric_samples = 64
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


def hsv_to_rgb(hue: np.ndarray, saturation: np.ndarray, value: np.ndarray) -> np.ndarray:
    hue = np.mod(hue, 1.).astype(np.float64)
    sector = np.floor(hue * 6.).astype(np.int32) % 6
    local = hue * 6. - np.floor(hue * 6.)
    floor = value * (1. - saturation)
    fade_down = value * (1. - saturation * local)
    fade_up = value * (1. - saturation * (1. - local))
    red = np.choose(sector, (value, fade_down, floor, floor, fade_up, value))
    green = np.choose(sector, (fade_up, value, value, fade_down, floor, floor))
    blue = np.choose(sector, (floor, floor, fade_up, value, value, fade_down))
    return np.stack((red, green, blue), axis=1).astype(np.float32)


def rgb_to_hsv(color: XYZ) -> tuple[float, float, float]:
    red, green, blue = color
    peak = max(red, green, blue)
    span = peak - min(red, green, blue)
    if span == 0.:
        hue = 0.
    elif peak == red:
        hue = ((green - blue) / span) % 6.
    elif peak == green:
        hue = (blue - red) / span + 2.
    else:
        hue = (red - green) / span + 4.
    return hue / 6., (0. if peak == 0. else span / peak), peak


def sample_ramp(fraction: np.ndarray, stops: tuple[tuple[float, XYZ], ...], hsv: bool) -> np.ndarray:
    fraction = np.clip(np.asarray(fraction, np.float64), 0., 1.)
    rgb = np.empty((fraction.shape[0], 3), np.float32)
    pairs = list(zip(stops, stops[1:]))
    for index, ((start, first), (end, second)) in enumerate(pairs):
        blend = np.clip((fraction - start) / (end - start), 0., 1.)
        if index == len(pairs) - 1:
            mask = (fraction >= start) & (fraction <= end)
        else:
            mask = (fraction >= start) & (fraction < end)
        if hsv:
            h0, s0, v0 = rgb_to_hsv(first)
            h1, s1, v1 = rgb_to_hsv(second)
            turn = (h1 - h0 + 0.5) % 1. - 0.5
            hue = (h0 + turn * blend) % 1.
            sat = s0 + (s1 - s0) * blend
            val = v0 + (v1 - v0) * blend
            mixed = hsv_to_rgb(hue, sat, val)
        else:
            weight = blend.astype(np.float32)[:, None]
            mixed = (1. - weight) * np.array(first, np.float32) + weight * np.array(second, np.float32)
        rgb[mask] = mixed[mask]
    return rgb


def rising(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    values = np.asarray(values, np.float64)
    low, high = float(values.min()), float(values.max())
    peak = max(high, 0.)
    if peak <= 1e-12:
        return np.zeros(values.shape, np.float32), low, high
    return np.clip(values / peak, 0., 1.).astype(np.float32), low, high


def neighbor_gap(grid: Grid, velocity: np.ndarray, fluid: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Mean speed difference from fluid face neighbors. Display only, never recorded."""
    nx, ny, nz = (int(v) for v in grid.shape)
    x = ids % nx
    y = (ids // nx) % ny
    z = ids // (nx * ny)
    here = velocity[ids]
    total = np.zeros(ids.shape[0], np.float64)
    seen = np.zeros(ids.shape[0], np.float64)
    for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        xx, yy, zz = x + dx, y + dy, z + dz
        inside = (xx >= 0) & (xx < nx) & (yy >= 0) & (yy < ny) & (zz >= 0) & (zz < nz)
        neighbor = np.where(inside, xx + nx * (yy + ny * zz), 0)
        live = inside & fluid[neighbor]
        gap = np.linalg.norm(here - velocity[neighbor], axis=1)
        total += np.where(live, gap, 0.)
        seen += live
    out = np.zeros(ids.shape[0], np.float64)
    has = seen > 0.
    out[has] = total[has] / seen[has]
    return out


class Air:
    """One EEVEE volume for the air. The sidebar chooses which scalar colors it."""

    def __init__(self, grid: Grid):
        self.mode = "speed"
        self.caption = "Speed"
        self.grid = grid
        self.frame = None
        self.object = None
        self.slot = 0
        self.path = OUT / "display" / "air-a.vdb"
        self.material = self.shader()

    @staticmethod
    def shader() -> bpy.types.Material:
        material = bpy.data.materials.new("Air flow")
        material.use_nodes = True
        nodes = Nodes(material.node_tree)
        nodes.tree.nodes.clear()
        shader = nodes.node("ShaderNodeVolumePrincipled", Density=1., Density_Attribute="density",
                            Temperature=1000., Temperature_Attribute="temperature",
                            Blackbody_Intensity=1., Color=(1., 1., 1., 1.), Color_Attribute="color")
        nodes.wire(nodes.attribute("flame"), "Fac", shader, "Blackbody Intensity")
        nodes.wire(shader, "Volume", nodes.node("ShaderNodeOutputMaterial"), "Volume")
        return material

    def use(self, mode: str):
        if mode not in {name for name, _label in AIR_MAPS}:
            return
        self.mode = mode
        if self.grid is not None and self.frame is not None:
            self.update(self.grid, self.frame)

    def map_label(self) -> str:
        for name, label in AIR_MAPS:
            if name == self.mode:
                return label
        return self.mode

    def update(self, grid: Grid, frame: Arrays):
        self.grid, self.frame = grid, frame
        void = np.asarray(frame["void"], np.float64)
        air = np.flatnonzero(void > 0.)
        vapor = np.maximum(np.asarray(frame["gas"])[:, GAS_VAPOR], 0.)
        density = np.minimum(np.clip(void, 0., None) * VAPOR_VISUAL * vapor, VAPOR_DENSITY_CAP)
        density = density.astype(np.float32)
        density[void <= 0.] = 0.
        temperature = np.zeros(void.shape, np.float32)
        flame = np.zeros(void.shape, np.float32)
        color = np.ones((void.shape[0], 3), np.float32)
        if air.size:
            temperature[air] = np.asarray(frame["temperature"], np.float32)[air] / 1000.
            rgb, keep = self.colors(frame, air)
            chosen = air[keep]
            density[chosen] = np.minimum(np.maximum(density[chosen], AIR_CARRIER), VAPOR_DENSITY_CAP)
            color[chosen] = rgb[keep]
            if self.mode == "heat":
                flame[chosen] = self.heat_fraction(frame, air)[keep]
            else:
                flame[density > 0.] = 1.
        else:
            self.caption = self.map_label()
        self.publish(grid, frame, density, temperature, color, flame, air)

    def colors(self, frame: Arrays, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.mode == "temperature":
            values = frame["temperature"][ids] - K0
            fraction, low, high = self.stretch(values)
            self.caption = f"Temperature  {low:.1f} - {high:.1f} °C"
            return sample_ramp(fraction, FIRE, False), np.ones(ids.shape, dtype=bool)
        if self.mode == "pressure":
            source = frame["pressure"] if "pressure" in frame else frame["rho"]
            fraction, low, high = self.stretch(np.asarray(source)[ids])
            self.caption = f"Pressure  {low:.4f} - {high:.4f}"
            return sample_ramp(fraction, RAINBOW, True), fraction >= AIR_FRACTION_FLOOR
        if self.mode == "vapor":
            vapor = np.maximum(frame["gas"][ids, GAS_VAPOR], 0.)
            fraction, low, high = rising(vapor)
            self.caption = f"Vapor  {low * 1000:.1f} - {high * 1000:.1f} g/m³"
            return sample_ramp(fraction, RAINBOW, True), fraction >= AIR_FRACTION_FLOOR
        if self.mode == "oxygen":
            used = np.maximum(frame["oxygen_used"][ids], 0.)
            fraction, low, high = rising(used)
            self.caption = f"Oxygen used  {low * 1000:.3f} - {high * 1000:.3f} g/m³"
            return sample_ramp(fraction, RAINBOW, True), fraction >= AIR_FRACTION_FLOOR
        if self.mode == "heat":
            power = frame["power"][ids]
            fraction, low, high = rising(power)
            self.caption = f"Heat  {low:.3f} - {high:.3f} W/m³"
            return sample_ramp(fraction, RAINBOW, True), fraction >= AIR_FRACTION_FLOOR
        if self.mode == "turbulence":
            gap = neighbor_gap(self.grid, frame["velocity"], frame["void"] > 0., ids)
            low, high = float(gap.min()), float(gap.max())
            fraction = np.clip(gap / max(high, 1e-6), 0., 1.).astype(np.float32)
            self.caption = f"Turbulence  {low:.2f} - {high:.2f} m/s"
            return sample_ramp(fraction, RAINBOW, True), fraction >= AIR_FRACTION_FLOOR
        _velocity = frame["velocity"][ids]
        speed, fraction = self.stream(_velocity)
        low, high = float(speed.min()), float(speed.max())
        self.caption = f"Speed  {low:.2f} - {high:.2f} m/s"
        return sample_ramp(fraction, RAINBOW, True), (speed >= AIR_QUIET) & (fraction >= AIR_FRACTION_FLOOR)

    @staticmethod
    def heat_fraction(frame: Arrays, ids: np.ndarray) -> np.ndarray:
        flame = np.asarray(frame["flame"])[ids]
        if float(np.max(flame)) > 1e-8:
            fraction, _low, _high = rising(flame)
            return fraction
        fraction, _low, _high = rising(np.maximum(np.asarray(frame["power"])[ids], 0.))
        return fraction

    def publish(self, grid: Grid, frame: Arrays, density: np.ndarray, temperature: np.ndarray,
                color: np.ndarray, flame: np.ndarray, air: np.ndarray):
        # A new path each frame. Blender keeps the first file when the path does not change.
        self.slot ^= 1
        self.path = OUT / "display" / ("air-a.vdb" if self.slot else "air-b.vdb")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        transform = vdb.createLinearTransform(self.lattice(grid))
        fields = (
            ("density", vdb.FloatGrid(), density),
            ("temperature", vdb.FloatGrid(), temperature),
            ("flame", vdb.FloatGrid(), flame),
            ("color", vdb.Vec3SGrid(), color),
            ("velocity", vdb.Vec3SGrid(), np.asarray(frame["velocity"], np.float32)),
        )
        written = []
        for name, store, values in fields:
            store.name = name
            store.transform = transform
            accessor = store.getAccessor()
            if name in ("density", "flame", "color"):
                ids = np.flatnonzero(density > 0.)
            else:
                ids = air
            coords = self.coordinates(grid.shape, ids)
            if name == "color":
                for coord, value in zip(coords, values[ids]):
                    accessor.setValueOn((int(coord[0]), int(coord[1]), int(coord[2])),
                                        (float(value[0]), float(value[1]), float(value[2])))
            elif name == "velocity":
                for coord, value in zip(coords, values[ids]):
                    accessor.setValueOn((int(coord[0]), int(coord[1]), int(coord[2])),
                                        (float(value[0]), float(value[1]), float(value[2])))
            else:
                for coord, value in zip(coords, values[ids]):
                    accessor.setValueOn((int(coord[0]), int(coord[1]), int(coord[2])), float(value))
            written.append(store)
        try:
            written[0].gridClass = vdb.GridClass.FOG_VOLUME
        except Exception:
            pass
        vdb.write(str(self.path), grids=written)
        self.attach()

    @staticmethod
    def lattice(grid: Grid) -> list[list[float]]:
        step = float(grid.step) * MM
        origin = np.asarray(grid.low, np.float64) * MM
        return [
            [step, 0., 0., 0.],
            [0., step, 0., 0.],
            [0., 0., step, 0.],
            [float(origin[0]), float(origin[1]), float(origin[2]), 1.],
        ]

    @staticmethod
    def coordinates(shape: np.ndarray, ids: np.ndarray) -> np.ndarray:
        if not len(ids):
            return np.empty((0, 3), np.int32)
        nx, ny, _nz = (int(v) for v in shape)
        x = ids % nx
        y = (ids // nx) % ny
        z = ids // (nx * ny)
        return np.column_stack((x, y, z))

    def attach(self):
        if self.object is None:
            before = set(bpy.data.objects)
            window = bpy.context.window_manager.windows[0]
            area = next(item for item in window.screen.areas if item.type == "VIEW_3D")
            region = next(item for item in area.regions if item.type == "WINDOW")
            with bpy.context.temp_override(window=window, area=area, region=region):
                bpy.ops.object.volume_import(filepath=str(self.path))
            created = [obj for obj in bpy.data.objects if obj not in before and obj.type == "VOLUME"]
            self.object = created[0]
            self.object.name = "Air"
            self.object.location = (0., 0., 0.)
            self.object.rotation_euler = (0., 0., 0.)
            self.object.scale = (1., 1., 1.)
            data = self.object.data
            data.materials.clear()
            data.materials.append(self.material)
            data.display.wireframe_type = "NONE"
        else:
            data = self.object.data
            data.grids.unload()
            data.filepath = str(self.path)
        data = self.object.data
        data.grids.load()
        if not len(data.grids):
            raise RuntimeError(data.grids.error_message or "Air volume did not load")
        data.velocity_grid = "velocity"
        data.velocity_unit = "SECOND"
        data.velocity_scale = 1.
        data.is_sequence = False
        bpy.context.view_layer.update()

    @staticmethod
    def stream(velocity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Departure from the free stream. Not a stretch of this frame's min and max."""
        speed = np.linalg.norm(velocity, axis=1)
        moving = speed >= AIR_QUIET
        fraction = np.zeros(speed.shape, np.float32)
        if not np.any(moving):
            return speed, fraction
        median = float(np.median(speed[moving]))
        mean = velocity[moving].mean(axis=0)
        mean_speed = float(np.linalg.norm(mean))
        departure = np.abs(speed - median) / max(median, AIR_QUIET)
        if mean_speed < 1e-8:
            turn = np.zeros(speed.shape, np.float64)
        else:
            direction = velocity / np.maximum(speed, 1e-8)[:, None]
            alignment = np.clip(direction @ (mean / mean_speed), -1., 1.)
            turn = (1. - alignment) * 0.5
        fraction = np.clip(departure + turn, 0., 1.).astype(np.float32)
        return speed, fraction

    @staticmethod
    def stretch(values: np.ndarray) -> tuple[np.ndarray, float, float]:
        low, high = float(values.min()), float(values.max())
        span = high - low
        if span <= 1e-8:
            return np.full(values.shape, 0.5, np.float32), low, high
        return ((values - low) / span).astype(np.float32), low, high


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
        self.air = None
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
        self.local_bounds = []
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
        mesh.materials.append(self.materials[self.ground][1])
        self.environment.append(link("Ground", mesh))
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
        if self.air is not None:
            self.air.update(grid, data)
        self.arrows.update(grid, data)
        self.area.tag_redraw()

    def screenshot(self, path: Path):
        destination = project(path)
        destination.parent.mkdir(exist_ok=True, parents=True)
        if bpy.app.background:
            self.render_shot(destination)
            return
        bpy.ops.screen.screenshot(filepath=str(destination), check_existing=False)

    def render_shot(self, destination: Path):
        """Background Blender has no window, so the shot is an EEVEE still of this view."""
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
        self._frames = []

    def write(self, frame: int, data: Arrays):
        alias = ("pose", "void", "owner", "material")
        held = {key: np.array(value, copy=True) if key in alias else value for key, value in data.items()}
        self._frames.append((frame, held))

    def close(self):
        for frame, data in self._frames:
            np.savez(self.folder / f"{frame:08d}.npz", **data)
        self._frames.clear()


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
        if NVIDIA:
            self.shaders = None
        else:
            from iris import FieldLibrary
            self.shaders = FieldLibrary()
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
                    arrow_alpha=AIR_ARROW_ALPHA, arrow_enabled=False)
                scene, variant = mesh_scene(args.mesh, self.config, args.material, args.temperature), ""
                SCENES[scene.name] = scene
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
            if not (NVIDIA and bpy.app.background):
                self.recording = Recording(self.spec, self.variant, self.config, self.grid, self.calm)
        if not self.spec.view:
            if self.earth or any(item.shape == Shape.MESH for item in self.items):
                self.view.frame_subject(self.items)
            else:
                self.view.frame_grid(self.grid, self.config)
        self.view.air = Air(self.grid)
        self.view.air.use(self.args.air_map)
        self.view.environment_heat = EnvironmentHeat(
            self.view.environment, self.grid, self.view.materials[self.spec.environment.material],
            self.config.ambient_c + K0)
        self.samples = [(r.name, self.grid.cells(r.low, r.high)) for r in self.spec.regions]
        if NVIDIA and bpy.app.background and not self.replay and self.args.wall is not None and not self.args.stop_at:
            poses = self.motion.advance(self.frame)
            self.frame = self.solver.burst(poses, self.frame, self.clock + self.args.wall)
            self.finish()
            return
        self.publish()

    def marching(self) -> bool:
        """A timed wall run stays on the device. It does not record, draw, or print a frame."""
        solver = getattr(self, "solver", None)
        return (self.phase == Phase.RUNNING and solver is not None and self.args.wall is not None
                and not self.args.stop_at and not self.replay and hasattr(solver, "saturate"))

    def publish(self):
        pipelined = False
        quiet = NVIDIA and bpy.app.background and not self.replay
        if quiet:
            if self.pending and self.phase == Phase.RUNNING and not self.expired() and self.frame != self.last:
                nxt = self.frame + 1
                opened = time.perf_counter()
                self.solver.advance(self.motion.advance(nxt), nxt)
                pipelined = True
        elif self.replay:
            bpy.context.scene.frame_set(self.frame)
            data = self.replay.read(self.frame)
            self.view.present(self.grid, data)
            self.measure(data)
        else:
            data = self.solver.snapshot(self.frame)
            self.view.present(self.grid, data)
            if self.recording:
                self.recording.write(self.frame, data)
            self.measure(data)
        pause = 0. if quiet else self.config.render_seconds
        self.deadline = time.perf_counter() + pause
        self.pending = False
        if pipelined:
            self.frame = nxt
            self.started = opened
            self.pending = True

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
        if self.args.stop_at or self.replay or self.args.wall is None:
            return False
        return hasattr(self, "clock") and time.perf_counter() >= self.clock + self.args.wall

    def finish(self):
        if self.phase == Phase.FINISHED:
            return
        if self.pending:
            self.frame -= 1
            self.pending = False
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
        if NVIDIA and bpy.app.background and not self.replay and solver is not None and solver.done.is_complete:
            solver.snapshot(self.frame)
        print(f"Frames {self.frame}", flush=True)
        print("State stayed finite", flush=True)
        print(f"Elapsed {elapsed:.3f} s", flush=True)
        if self.recording:
            self.recording.close()
        if solver is not None and len(solver.geo.poses):
            print(f"Body centre {solver.geo.poses[0, :3].tolist()} mm", flush=True)
        self.view.ui.tag_redraw()
        if self.args.start:
            bpy.context.preferences.view.use_save_prompt = False
            bpy.ops.wm.quit_blender()

    def tick(self):
        if self.phase == Phase.FINISHED:
            return
        if self.marching():
            self.frame = self.solver.saturate(self.clock + self.args.wall)
            self.pending = False
            self.solver.snapshot(self.frame)
            self.finish()
            return
        expired = self.expired()
        if self.pending:
            if self.solver.done.is_complete:
                if self.solver.substep == self.solver.steps:
                    self.publish()
                    if expired:
                        self.finish()
                elif expired:
                    self.finish()
                elif self.phase == Phase.RUNNING:
                    self.solver.batch(self.frame)
            elif expired:
                self.finish()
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


class SetAirMap(bpy.types.Operator):
    bl_idname = "forgecad.air_map"
    bl_label = "Air map"
    mode: bpy.props.StringProperty()

    def execute(self, context):
        air = APP.view.air
        if air is not None:
            air.use(self.mode)
            APP.view.area.tag_redraw()
            APP.view.ui.tag_redraw()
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
        air = APP.view.air
        if air is not None:
            layout.label(text=air.caption)
            maps = layout.column(align=True)
            for mode, text in AIR_MAPS:
                op = maps.operator(SetAirMap.bl_idname, text=text, depress=air.mode == mode)
                op.mode = mode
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
    parser.add_argument("--wall", type=float, metavar="SECONDS")
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--air-map", default="speed", choices=[name for name, _label in AIR_MAPS])
    parser.add_argument("--material", default="Concrete")
    parser.add_argument("--temperature", type=float, default=18.)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if bool(args.target) == bool(args.replay):
        parser.error("Pass an OBJ file or --replay")
    if args.replay and (args.save or args.variant or args.calm):
        parser.error("Replay uses the recorded configuration")
    args.mesh = None
    if args.target:
        mesh = project(args.target)
        if mesh.suffix.lower() != ".obj" or not mesh.is_file():
            parser.error("Pass an OBJ file or a recording")
        if args.variant:
            parser.error("An object file has no variant")
        args.mesh = mesh
    if args.cell <= 0. or not math.isfinite(args.cell) or args.cell >= 400.:
        parser.error("Cell size must be positive, finite, and finer than 400 mm")
    if args.wall is not None and (args.wall <= 0. or not math.isfinite(args.wall)):
        parser.error("Wall-clock limit must be positive and finite")
    if not math.isfinite(args.temperature):
        parser.error("Temperature must be finite")
    return args

