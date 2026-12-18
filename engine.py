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
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

type XYZ = tuple[float, float, float]
type Rotation = tuple[float, float, float, float]
type Curve = tuple[tuple[float, float], ...]
type Arrays = dict[str, np.ndarray]

# --- Core constants & scene/view/viz configuration ---
IDENTITY = (1., 0., 0., 0.)
K0, MM, HALF = 273.15, 0.001, 0.5
SUBSTEPS_PER_BATCH, Q, FACE_LINKS, EDGE_LINKS = 24, 19, 6, 12
TABLE_COUNT, TABLE_TOP_C = 8192, 5000.
SUBCELL, NEAR_FACTOR, SURFACE_FACTOR, SIGN_FACTOR = 3, 1.1, 0.195, 2.
LATTICE_REST, LATTICE_FACE, LATTICE_EDGE = 1. / 3., 1. / 18., 1. / 36.
GAS_ENTHALPY, GAS_OXYGEN, GAS_FUEL, GAS_VAPOR = 0, 1, 2, 3

EARTH_DENSITY, EARTH_CP, EARTH_CONDUCTIVITY = 1550., 1260., 0.85
EARTH_COLOR, EARTH_ROUGHNESS, EARTH_EMISSIVITY = (0.40, 0.26, 0.12), 0.96, 0.95
EARTH_GRAIN_MM, EARTH_INITIAL_C, EARTH_DEPTH_MM, EARTH_APRON_MM = 240., 22., 2000., 12000.
AIR_AMBIENT_C, DEFAULT_MATERIAL = 14., "Firebrick"
MESH_MARGIN_MM, SEAT_CLEARANCE_MM, VAPOR_SATURATION = (400., 400., 400.), 2., 0.016

COURSED, GRAIN, SOIL, METAL = "coursed", "grain", "soil", "metal"
SOIL_DARK, SOIL_LIGHT, SOIL_SCALE, SOIL_DETAIL, SOIL_BUMP = (0.22, 0.12, 0.05), (0.40, 0.24, 0.10), 0.55, 2., 0.12
BRICK_SCALE, BRICK_WIDTH, BRICK_ROW, BRICK_MORTAR, BRICK_MORTAR_SMOOTH = 1., 0.28, 0.12, 0.008, 0.04
BRICK_LIGHT_GAIN, BRICK_DARK_GAIN, BRICK_BUMP, BRICK_BUMP_M = 1.12, 0.55, 0.32, 0.01
TILE_COLOR, TILE_SCALE, TILE_WIDTH, TILE_ROW, TILE_MORTAR = (0.30, 0.18, 0.13), 1., 0.34, 0.15, 0.012
TILE_LIGHT_GAIN, TILE_DARK_GAIN, TILE_BUMP = 1., 0.62, 0.18
MORTAR_COLOR, ROOF_NORMAL_Z = (0.48, 0.45, 0.41), 0.45
GRAIN_STOPS, GRAIN_GAINS, GRAIN_DETAIL, GRAIN_NOISE_ROUGHNESS, GRAIN_BUMP, GRAIN_RELIEF = (0.24, 0.76), (0.28, 1.65), 5., 0.68, 0.42, 0.00035
PLANCK_SLOPE, INCANDESCENT_GAIN = -22135., 1.4e9

DEFAULT_SUN, SKY_LIGHT, WORK_AREA_SHARE = (38., 196., 5.), 0.85, 4
EEVEE_VOLUME_TILE, EEVEE_VOLUME_SAMPLES, EEVEE_VOLUME_END_M = "2", 128, 40.
SHOT_WIDTH, SHOT_HEIGHT, SENSOR_HEIGHT_MM, VIEW_EXPOSURE, SHOT_SETTLE_S = 1600, 900, 24., 0., 0.45
SOLVE_SLICE_S, DRAW_YIELD_S = 1., 0.01
VIEW_ELEVATION, VIEW_AZIMUTH = 64., -36.
SUBJECT_LENS_MM, SUBJECT_SENSOR_MM, SUBJECT_FILL, SUBJECT_AIM, SUBJECT_HEADROOM, SUBJECT_MIN_DISTANCE_M = 50., 72., 0.76, 0.42, 0.22, 0.8
CLIP_START, CLIP_END = 0.01, 1000.

AIR_VOXEL_MM, AIR_PAD, AIR_REACH, AIR_FLOOR, AIR_FILES, AIR_CACHE_MB, AIR_FOLDER = 50., 2, 2, 1e-3, 2, 256, "forgecad-air"
STREAM_ACROSS, STREAM_HEIGHT, STREAM_CAVITY_TARGET, STREAM_MIN_SPEED, STREAM_SIDES = 15, 5, 90, 0.005, 5
TRACER_ACROSS, TRACER_HEIGHT, TRACER_CAVITY_TARGET, TRACER_DENSITY, TRACER_FLOOR = 11, 4, 20, 5.4, 0.02
HEAT_STOPS = (0., 60., 250., 600., 1200.)
HEAT_COLORS = ((0.50, 0.08, 0.01), (0.85, 0.20, 0.02), (1.00, 0.38, 0.05), (1.00, 0.58, 0.18), (1.00, 0.80, 0.50))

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

@dataclass(frozen=True, slots=True)
class Environment:
    material: str
    terrain: bool = True
    initial_c: float = 20.

@dataclass(frozen=True, slots=True)
class Item:
    name: str
    material: str
    position: XYZ
    initial_c: float = 20.
    fixed_to: str = ""
    file: str = ""
    photo: bool = False
    rotation: Rotation = IDENTITY

@dataclass(frozen=True, slots=True)
class Scene:
    name: str
    environment: Environment
    materials: tuple[Material, ...]
    items: tuple[Item, ...]
    wind: tuple[XYZ, ...]
    sun: XYZ

def forge_materials(ambient: float) -> tuple[Material, ...]:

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
    body_tokens(path)
    return _KIND[str(path.resolve())]

def make_wind_keys(speed: float, angle_deg: float) -> tuple[XYZ, ...]:
    if speed <= 0.:
        return ()
    ang = float(angle_deg) % 360.
    return ((0., float(speed), ang), (30., float(speed), ang))

def bodies_scene(path: Path, config: Config, material: str, celsius: float,
                 wind_speed: float = 2.4, wind_angle: float = 0.) -> Scene:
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
        items.append(Item(name, material, (0., 0., 0.), initial_c=temperature, fixed_to=parent, file=relative, photo=photo))
    ground = Environment("Soil", terrain=True, initial_c=config.ambient_c)
    return Scene(path.stem, ground, materials, tuple(items), make_wind_keys(wind_speed, wind_angle), DEFAULT_SUN)

def basis(pose: np.ndarray) -> np.ndarray:
    return np.array(Quaternion(pose[3:]).normalized().to_matrix())

def rest(item: Item) -> np.ndarray:
    return np.array((*item.position, *item.rotation), float)

def bounds(item: Item, pose: np.ndarray, local=None) -> tuple[np.ndarray, np.ndarray]:
    if local is None:
        raise ValueError(f"Mesh bounds are unknown for {item.name}")
    lo, hi = (np.asarray(local[0], float), np.asarray(local[1], float))
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    world = corners @ basis(pose).T + pose[:3]
    return world.min(0), world.max(0)

def subject_bounds(items: tuple[Item, ...], local_bounds) -> tuple[np.ndarray, np.ndarray]:
    boxes = np.stack([bounds(item, rest(item), local_bounds[i]) for i, item in enumerate(items)])
    return boxes[:, 0].min(0), boxes[:, 1].max(0)

def mesh_world(mesh: bpy.types.Mesh, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    coords = np.empty((len(mesh.vertices), 3), np.float32)
    mesh.vertices.foreach_get("co", coords.ravel())
    world = (coords @ matrix[:3, :3].T + matrix[:3, 3]) / MM
    mesh.calc_loop_triangles()
    tris = np.empty((len(mesh.loop_triangles), 3), np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris.ravel())
    return world, tris

@dataclass(slots=True)
class Grid:
    low: np.ndarray
    shape: np.ndarray
    step: float

    @classmethod
    def around(cls, items: tuple[Item, ...], config: Config, calm: bool, local_bounds=(),
               margin: XYZ | None = None, sink_mm: float = 0.):
        b_lo, b_hi = subject_bounds(items, local_bounds)
        if margin is None:
            x, y, z = config.calm_margin_mm if calm else config.margin_mm
        else:
            x, y, z = margin
        h = config.cell_mm
        below = sink_mm if sink_mm else min(x, y)
        lo = np.floor((b_lo - (x, y, below)) / h)
        hi = np.ceil((b_hi + (x, y, z)) / h)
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
        from nvidia import bind_tables
        self.device = bind_tables(self)

    def enthalpy(self, m: int, celsius: float) -> float:
        curve = self.curves[m, :, 0]
        return self.step[m] * np.interp(celsius + K0, curve, np.arange(curve.size))

def cell_fraction(bvh, centre, offsets, step: float, far: float, terrain: bool, ray: float) -> float:
    near = lambda p, r: bvh.find_nearest((float(p[0]), float(p[1]), float(p[2])), float(r))
    inside = lambda h, p: h[0] is not None and float(np.dot(np.subtract(p, h[0]), h[1])) < 0.0
    up = lambda p: (c := bvh.ray_cast((float(p[0]), float(p[1]), float(p[2])), (0., 0., 1.), float(ray)))[0] is not None and float(c[1][2]) > 0.0
    if near(centre, NEAR_FACTOR * step)[0] is not None:
        hits = sum(
            near(p, SURFACE_FACTOR * step)[0] is not None
            or (up(p) if terrain else inside(near(p, SIGN_FACTOR * step), p))
            for p in (centre + offsets)
        )
        return hits / float(SUBCELL ** 3)
    return 1. if (up(centre) if terrain else inside(near(centre, far), centre)) else 0.

def sample_environment(grid: Grid, env: Environment, objects: list[bpy.types.Object],
                       tables: Tables) -> tuple[np.ndarray, np.ndarray]:
    air = np.zeros(grid.count, np.int32), np.ones(grid.count, np.float32)
    if not objects:
        return air
    vertices, faces = [], []
    offset = 0
    for ob in objects:
        world, tris = mesh_world(ob.data, np.array(ob.matrix_world))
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
    from nvidia import sample_solid
    solid = sample_solid(grid, points, flat, env.terrain)
    mid = np.where(solid > 0, tables.ids[env.material], 0).astype(np.int32)
    return mid, 1. - solid * np.array([1. - r.void for r in tables.rows], np.float32)[mid]

def shift_stored(grid: Grid, shift: tuple[int, int, int], fields) -> None:
    ox, oy, oz = (int(v) for v in shift)
    if (ox, oy, oz) == (0, 0, 0):
        return
    nx, ny, nz = (int(v) for v in grid.shape)
    span = lambda n, d: (slice(0, n - d), slice(d, n)) if d >= 0 else (slice(-d, n), slice(0, n + d))
    (zs, zd), (ys, yd), (xs, xd) = span(nz, oz), span(ny, oy), span(nx, ox)
    for read, write, stride, population in fields:
        data = read()
        flat = np.ascontiguousarray(data, np.float32).ravel()
        vol = flat.reshape(stride, nz, ny, nx).transpose(1, 2, 3, 0) if population else flat.reshape(nz, ny, nx, stride)
        out = vol.copy()
        out[zd, yd, xd] = vol[zs, ys, xs]
        moved = out.transpose(3, 0, 1, 2) if population else out
        write(np.ascontiguousarray(moved).reshape(np.shape(data)))

def nearest_occupied(grid: Grid, occupied: np.ndarray, points: np.ndarray) -> np.ndarray:
    guess = grid.indices(np.asarray(points, np.float64))
    occupied = np.asarray(occupied, np.int64)
    member = np.zeros(int(grid.count), np.bool_); member[occupied] = True
    donor = guess.copy()
    missing = np.flatnonzero(~member[guess])
    if not missing.size:
        return donor
    nx, ny, nz = (int(v) for v in grid.shape)
    base = guess[missing]
    bx, by, bz = (base % nx).astype(np.int32), ((base // nx) % ny).astype(np.int32), (base // (nx * ny)).astype(np.int32)
    unresolved = np.ones(missing.size, np.bool_)
    chosen = np.full(missing.size, int(occupied[0]), np.int64)
    for r in range(1, 31):
        still = np.flatnonzero(unresolved)
        if not still.size: break
        ax = np.arange(-r, r + 1, dtype=np.int32)
        ox, oy, oz = (a.ravel() for a in np.meshgrid(ax, ax, ax, indexing="ij"))
        sh = np.maximum(np.maximum(np.abs(ox), np.abs(oy)), np.abs(oz)) == r
        ox, oy, oz = ox[sh], oy[sh], oz[sh]
        for s in range(0, still.size, 2048):
            part = still[s:s + 2048]
            x, y, z = bx[part, None] + ox, by[part, None] + oy, bz[part, None] + oz
            valid = (x >= 0) & (x < nx) & (y >= 0) & (y < ny) & (z >= 0) & (z < nz)
            lin = np.where(valid, x + nx * (y + ny * z), 0).astype(np.int64)
            hit = np.where(valid, member[lin], False)
            rows = np.flatnonzero(hit.any(axis=1))
            if rows.size:
                chosen[part[rows]] = lin[rows, hit[rows].argmax(axis=1)]
                unresolved[part[rows]] = False
    donor[missing] = chosen
    return donor

def relocate_bodies(solver, poses: np.ndarray, expose, read_extensive, write_extensive,
                    after_carry=None) -> None:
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
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        world, triangles = mesh_world(mesh, np.array(evaluated.matrix_world))
    finally:
        evaluated.to_mesh_clear()
    pose = np.array((*(evaluated.matrix_world.translation / MM), *evaluated.matrix_world.to_quaternion()), float)
    return world, triangles, pose

class Occupancy:
    def __init__(self, grid: Grid, items: tuple[Item, ...], tables: Tables, background: tuple[np.ndarray, np.ndarray], scale: float, bodies=()):
        self.grid, self.items, self.db, self.background, self.scale, self.bodies = grid, items, tables, background, scale, tuple(bodies)
        from nvidia import bind_geometry
        self.device = bind_geometry(grid)
        self.poses = np.stack([rest(item) for item in items]) if items else np.zeros((0, 7))
        self.carry = (0, 0, 0)
        self.update(self.poses, 1.)

    def mesh_coverage(self, bvh, low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ids = self.grid.cells(tuple(low.tolist()), tuple(high.tolist()))
        if not ids.size: return ids, np.empty(0, np.float32)
        step, far = float(self.grid.step), float(np.linalg.norm(self.grid.shape)) * float(self.grid.step)
        offsets = (np.indices((SUBCELL, SUBCELL, SUBCELL)).reshape(3, -1).T - 1.) * (step / SUBCELL)
        share = np.array([cell_fraction(bvh, c, offsets, step, far, False, far) for c in self.grid.centres(ids)], np.float32)
        keep = share > 0
        return ids[keep], share[keep]

    def update(self, poses: np.ndarray, dt: float):
        n = self.grid.count; poses = np.array(poses, float, copy=True)
        bpy.context.view_layer.update()
        live = []
        for idx, item in enumerate(self.items):
            if idx >= len(self.bodies): raise RuntimeError(f"No Blender object for {item.name}")
            world, tris, pose = live_mesh(self.bodies[idx]); poses[idx] = pose
            live.append(None if not world.size or not tris.size else (BVHTree.FromPolygons(world.tolist(), [tuple(int(v) for v in f) for f in tris]), world.min(0), world.max(0)))
        self.mid, self.p = (a.copy() for a in self.background)
        self.owner, self.wall = np.full(n, -1, np.int32), np.zeros((n, 3), np.float32)
        jet = np.zeros_like(self.wall); self.cells, mesh_shifts, kept = [], [], []
        for i, (item, old, pose) in enumerate(zip(self.items, self.poses, poses)):
            ids, share = (np.empty(0, np.int64), np.empty(0, np.float32)) if live[i] is None else self.mesh_coverage(*live[i])
            mat = self.db.ids[item.material]
            keep = share >= 1. - self.p[ids]; ids, share = ids[keep], share[keep]
            self.mid[ids], self.owner[ids], self.p[ids] = mat, i, 1. - share * (1. - self.db.rows[mat].void)
            local, slide = (self.grid.centres(ids) - pose[:3]) @ basis(pose), pose[:3] - old[:3]
            whole = np.rint(slide / float(self.grid.step))
            mesh_shifts.append(tuple(int(v) for v in whole))
            full = slide + local @ (basis(pose) - basis(old)).T
            kept.append((ids, full, full - whole * float(self.grid.step))); self.cells.append(ids)
        self.cells = [ids[self.owner[ids] == i] for i, ids in enumerate(self.cells)]
        self.carry = mesh_shifts[0] if mesh_shifts and all(s == mesh_shifts[0] for s in mesh_shifts) else (0, 0, 0)
        factor = MM / (dt * self.scale)
        for ids, full, rem in kept:
            self.wall[ids] = (rem if self.carry != (0, 0, 0) else full) * factor
        self.poses, self.jet = poses, jet
        self.device.material.assign(self.mid); self.device.porosity.assign(self.p)
        self.device.wall.assign(self.wall); self.device.port.assign(jet)

def paces(config: Config, grid: Grid, keys: tuple[XYZ, ...], items: tuple[Item, ...]) -> tuple[float, float, int]:
    dx = float(grid.step) * MM
    speeds = [math.sqrt(2 * config.gravity * float(grid.shape[2]) * dx)]
    speeds.extend(key[1] for key in keys)
    steps = math.ceil(max(speeds) / (config.lattice_speed * dx * config.fps))
    return dx, 1. / (config.fps * steps), steps

def prime_state(gas: np.ndarray, solid: np.ndarray, geo: Occupancy, scene: Scene) -> None:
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
    body = np.flatnonzero((geo.mid == earth) & (geo.owner < 0) & (geo.p < 1.))
    if body.size:
        solid[body] = tables.enthalpy(earth, scene.environment.initial_c)
        pores = body[geo.p[body] > 0.]
        gas[pores, GAS_ENTHALPY] = tables.enthalpy(0, scene.environment.initial_c)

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

_NAMED_MESHES: dict[str, dict[str, tuple[bpy.types.Mesh, float]]] = {}

def _closed_volume(mesh: bpy.types.Mesh, label: str) -> float:
    bm = bmesh.new(); bm.from_mesh(mesh); bm.normal_update()
    vol = float(bm.calc_volume())
    if vol < 0.:
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces)); vol = float(bm.calc_volume())
    for f in bm.faces: f.smooth = False
    bm.to_mesh(mesh); bm.free(); mesh.update()
    if vol <= 0. or not math.isfinite(vol): raise ValueError(f"Non-positive volume for {label}")
    return vol

def import_named_meshes(path: Path) -> dict[str, tuple[bpy.types.Mesh, float]]:
    key = str(path.resolve())
    if (cached := _NAMED_MESHES.get(key)) is not None: return cached
    before = set(bpy.data.objects)
    if plain_kind(path) == "photo":
        bpy.ops.wm.obj_import(filepath=str(path), forward_axis="NEGATIVE_Z", up_axis="Y")
    else:
        bpy.ops.wm.obj_import(filepath=str(path), forward_axis="Y", up_axis="Z")
    added = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    if not added: raise ValueError(f"No mesh in {path.name}")
    if not body_tokens(path):
        if len(added) > 1:
            with bpy.context.temp_override(active_object=added[0], selected_editable_objects=added):
                bpy.ops.object.join()
        added = [added[0]]
        added[0].data.transform(added[0].matrix_world); added[0].matrix_world = Matrix.Identity(4)
        added[0].name = f"{DEFAULT_MATERIAL}@{AIR_AMBIENT_C:g}@{path.stem}"
    found = {}
    for obj in added:
        _, _, name, _ = parse_body(obj.name)
        if name in found: raise ValueError(f"Duplicate body {name} in {path.name}")
        obj.data.use_fake_user = True
        found[name] = (obj.data, _closed_volume(obj.data, name))
        bpy.data.objects.remove(obj, do_unlink=True)
    _NAMED_MESHES[key] = found
    return found

def body_mesh(item: Item) -> tuple[bpy.types.Mesh, float]:
    meshes = import_named_meshes(project(item.file))
    if item.name not in meshes:
        raise ValueError(f"No object for {item.name}")
    return meshes[item.name]

def place(obj: bpy.types.Object, pose: np.ndarray):
    obj.location = pose[:3] * MM
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = pose[3:]

class Dynamics:
    def __init__(self, view, items: tuple[Item, ...], config: Config):
        scene = bpy.context.scene; scene.gravity = (0., 0., -config.gravity)
        for obj in view.environment: self.attach(obj, "PASSIVE", "MESH")
        self.objects = {}
        for item, visible, mass in zip(items, view.bodies, view.masses):
            ob = link(f"Motion {item.name}", visible.data)
            place(ob, rest(item)); ob.hide_render = True
            self.attach(ob, "ACTIVE", "CONVEX_HULL")
            ob.rigid_body.mass, ob.rigid_body.use_deactivation = mass, True
            self.objects[item.name] = ob
        w = scene.rigidbody_world
        w.substeps_per_frame, w.solver_iterations = 24, 40
        w.point_cache.frame_start, w.point_cache.frame_end = 1, config.end_frame
        for item in items:
            if item.fixed_to:
                j = link(f"Mount {item.name}", None); j.location = self.objects[item.name].location
                bpy.context.view_layer.update(); select(j); bpy.ops.rigidbody.constraint_add(type="FIXED")
                c = j.rigid_body_constraint
                c.object1, c.object2, c.disable_collisions = self.objects[item.fixed_to], self.objects[item.name], True
                j.hide_set(True)
        for obj in self.objects.values(): obj.hide_set(True)
        scene.frame_set(1)

    @staticmethod
    def attach(obj: bpy.types.Object, kind: str, shape: str):
        bpy.context.view_layer.update(); select(obj); bpy.ops.rigidbody.object_add(type=kind)
        b = obj.rigid_body
        b.collision_shape, b.mesh_source, b.use_margin, b.collision_margin, b.friction, b.restitution = shape, "BASE", True, .0001, .75, 0.

    def advance(self, frame: int) -> np.ndarray:
        bpy.context.scene.frame_set(frame)
        g = bpy.context.evaluated_depsgraph_get()
        return np.array([(*(m.translation / MM), *m.to_quaternion()) for m in (o.evaluated_get(g).matrix_world for o in self.objects.values())])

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
    parts = nodes.node("ShaderNodeSeparateXYZ")
    nodes.wire(nodes.node("ShaderNodeTexCoord"), "Object", parts, "Vector")
    ab = nodes.node("ShaderNodeVectorMath"); ab.operation = "ABSOLUTE"
    nodes.wire(nodes.node("ShaderNodeNewGeometry"), "Normal", ab, 0)
    w = nodes.node("ShaderNodeSeparateXYZ"); nodes.wire(ab, "Vector", w, "Vector")
    sy = nodes.node("ShaderNodeMath"); sy.operation = "ADD"
    nodes.wire(w, "Y", sy, 0); nodes.wire(w, "Z", sy, 1)
    span = nodes.node("ShaderNodeMath"); span.operation = "ADD"
    nodes.wire(w, "X", span, 0); nodes.wire(sy, "Value", span, 1)
    total = None
    for wt, along, up in (("X", "Y", "Z"), ("Y", "X", "Z"), ("Z", "X", "Y")):
        share = nodes.node("ShaderNodeMath"); share.operation = "DIVIDE"
        nodes.wire(w, wt, share, 0); nodes.wire(span, "Value", share, 1)
        made = nodes.node("ShaderNodeCombineXYZ")
        nodes.wire(parts, along, made, "X"); nodes.wire(parts, up, made, "Y")
        sc = nodes.node("ShaderNodeVectorMath"); sc.operation = "SCALE"
        nodes.wire(made, "Vector", sc, 0); nodes.wire(share, "Value", sc, "Scale")
        if total is None:
            total = sc
        else:
            add = nodes.node("ShaderNodeVectorMath"); add.operation = "ADD"
            nodes.wire(total, "Vector", add, 0); nodes.wire(sc, "Vector", add, 1)
            total = add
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

def _glow_bsdf(nodes: Nodes, data: Material):
    bsdf = nodes.node("ShaderNodeBsdfPrincipled", Roughness=data.roughness, Metallic=data.metallic)
    color, strength = incandescence(nodes, data.emissivity)
    nodes.wire(color, "Color", bsdf, "Emission Color")
    nodes.wire(strength, 0, bsdf, "Emission Strength")
    return bsdf

def patterned_bsdf(nodes: Nodes, data: Material, texture, bump: float):
    bsdf = _glow_bsdf(nodes, data)
    nodes.wire(texture, "Color", bsdf, "Base Color")
    relief = nodes.node("ShaderNodeBump", Strength=bump, Distance=BRICK_BUMP_M)
    nodes.wire(texture, "Fac", relief, "Height")
    nodes.wire(relief, "Normal", bsdf, "Normal")
    return bsdf

def _noise_surface(nodes: Nodes, data: Material, output, scale: float, detail: float,
                   colors: tuple[tuple, tuple], bump: float, distance: float) -> None:
    bsdf = _glow_bsdf(nodes, data)
    nodes.wire(bsdf, "BSDF", output, "Surface")
    tex = nodes.node("ShaderNodeTexNoise", Scale=scale, Detail=detail, Roughness=GRAIN_NOISE_ROUGHNESS)
    nodes.wire(nodes.node("ShaderNodeTexCoord"), "Object", tex, "Vector")
    tone = nodes.node("ShaderNodeValToRGB")
    for marker, level, col in zip(tone.color_ramp.elements, GRAIN_STOPS, colors):
        marker.position, marker.color = level, col
    nodes.wire(tex, "Fac", tone, "Fac")
    nodes.wire(tone, "Color", bsdf, "Base Color")
    relief = nodes.node("ShaderNodeBump", Strength=bump, Distance=distance)
    nodes.wire(tex, "Fac", relief, "Height")
    nodes.wire(relief, "Normal", bsdf, "Normal")

def coursed_surface(nodes: Nodes, data: Material, output) -> None:
    split = nodes.node("ShaderNodeSeparateXYZ")
    nodes.wire(nodes.node("ShaderNodeNewGeometry"), "Normal", split, "Vector")
    slope = nodes.scalar("GREATER_THAN", split, "Z", ROOF_NORMAL_Z)
    mortar, vector = rgba(MORTAR_COLOR), course_vector(nodes)
    brick = brick_node(nodes, vector, BRICK_SCALE, BRICK_WIDTH, BRICK_ROW, BRICK_MORTAR,
                       rgba(data.color, BRICK_LIGHT_GAIN), rgba(data.color, BRICK_DARK_GAIN), mortar)
    tile = brick_node(nodes, vector, TILE_SCALE, TILE_WIDTH, TILE_ROW, TILE_MORTAR,
                      rgba(TILE_COLOR, TILE_LIGHT_GAIN), rgba(TILE_COLOR, TILE_DARK_GAIN), mortar)
    mix = nodes.node("ShaderNodeMixShader")
    nodes.wire(slope, "Value", mix, 0)
    nodes.wire(patterned_bsdf(nodes, data, brick, BRICK_BUMP), "BSDF", mix, 1)
    nodes.wire(patterned_bsdf(nodes, data, tile, TILE_BUMP), "BSDF", mix, 2)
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
        _noise_surface(nodes, data, output, SOIL_SCALE, SOIL_DETAIL, (rgba(SOIL_DARK), rgba(SOIL_LIGHT)), SOIL_BUMP, BRICK_BUMP_M)
    elif data.finish == METAL:
        bsdf = _glow_bsdf(nodes, data)
        bsdf.inputs["Base Color"].default_value = rgba(data.color)
        nodes.wire(bsdf, "BSDF", output, "Surface")
    else:
        _noise_surface(nodes, data, output, 1. / (data.grain_mm * MM), GRAIN_DETAIL, tuple(rgba(data.color, g) for g in GRAIN_GAINS), GRAIN_BUMP, data.grain_mm * GRAIN_RELIEF)
    return material

def add_glow(existing: bpy.types.Material, emissivity: float) -> None:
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
    def __init__(self, objects: list[bpy.types.Object], grid: Grid, default, ambient: float):
        self.samples, self.ambient, linked = [], ambient, set()
        material, shader = default
        for obj in objects:
            mesh = obj.data
            world, _ = mesh_world(mesh, np.array(obj.matrix_world))
            verts = np.flatnonzero(np.all((world >= grid.low) & (world < grid.high), axis=1))
            if not verts.size:
                continue
            kelvin = np.full(len(world), ambient, np.float32)
            attr = mesh.attributes.get("kelvin") or mesh.attributes.new("kelvin", "FLOAT", "POINT")
            attr.data.foreach_set("value", kelvin)
            self.samples.append((mesh, verts, grid.indices(world[verts]), kelvin))
            if not mesh.materials:
                mesh.materials.append(shader)
            for m in mesh.materials:
                if m != shader and m not in linked:
                    linked.add(m); add_glow(m, material.emissivity)

    def update(self, frame: Arrays):
        for mesh, verts, ids, kelvin in self.samples:
            vals = frame["surface"][ids]
            hot = (frame["owner"][ids] < 0) & (frame["void"][ids] < 1.) & (vals > 700.)
            if hot.any() or kelvin.max() > 700.:
                kelvin[verts] = np.where(hot, vals, self.ambient)
                mesh.attributes["kelvin"].data.foreach_set("value", kelvin)
                mesh.update()

def lighting(spec: Scene, config: Config):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Punchy"
    scene.view_settings.exposure = VIEW_EXPOSURE
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = True
    nodes = Nodes(scene.world.node_tree); nodes.tree.nodes.clear()
    alt, az, _ = spec.sun
    sky = nodes.node("ShaderNodeTexSky")
    sky.sky_type, sky.sun_elevation, sky.sun_rotation, sky.sun_disc = "MULTIPLE_SCATTERING", math.radians(alt), math.radians(az), False
    dome = nodes.node("ShaderNodeBackground", Strength=SKY_LIGHT)
    nodes.wire(sky, "Color", dome, "Color")
    nodes.wire(dome, "Background", nodes.node("ShaderNodeOutputWorld"), "Surface")
    if hasattr(scene.world, "use_sun_shadow"): scene.world.use_sun_shadow = False
    if hasattr(scene.world, "sun_threshold"): scene.world.sun_threshold = 1e4

def _resample(field: np.ndarray, factor: int, axis: int) -> np.ndarray:
    count = field.shape[axis]
    at = np.clip((np.arange(count * factor) + HALF) / factor - HALF, 0., count - 1.)
    lo = np.floor(at).astype(np.intp); hi = np.minimum(lo + 1, count - 1)
    sh = [1] * field.ndim; sh[axis] = -1
    w = (at - lo).reshape(sh).astype(np.float32)
    return np.take(field, lo, axis) * (1. - w) + np.take(field, hi, axis) * w

def _box(field: np.ndarray, width: int, axis: int) -> np.ndarray:
    if width < 2:
        return field
    pad = [(0, 0)] * field.ndim; pad[axis] = (width // 2, width - 1 - width // 2)
    tot = np.cumsum(np.pad(field, pad, mode="edge"), axis=axis, dtype=np.float32)
    tot = np.concatenate((np.zeros_like(np.take(tot, [0], axis)), tot), axis)
    n = tot.shape[axis]
    return (np.take(tot, np.arange(width, n), axis) - np.take(tot, np.arange(0, n - width), axis)) / width

def _refine(field: np.ndarray, factor: int) -> np.ndarray:
    for axis in range(3):
        field = _box(_resample(field, factor, axis), factor, axis)
    return field

def _into_solids(field: np.ndarray, air: np.ndarray) -> np.ndarray:
    val, known = np.where(air, field, 0.).astype(np.float32), air.astype(np.float32)
    for _ in range(AIR_REACH):
        v, k = np.pad(val * known, 1), np.pad(known, 1)
        tot = v[2:, 1:-1, 1:-1] + v[:-2, 1:-1, 1:-1] + v[1:-1, 2:, 1:-1] + v[1:-1, :-2, 1:-1] + v[1:-1, 1:-1, 2:] + v[1:-1, 1:-1, :-2]
        wt = k[2:, 1:-1, 1:-1] + k[:-2, 1:-1, 1:-1] + k[1:-1, 2:, 1:-1] + k[1:-1, :-2, 1:-1] + k[1:-1, 1:-1, 2:] + k[1:-1, 1:-1, :-2]
        grow = (known == 0.) & (wt > 0.)
        val, known = np.where(grow, tot / np.maximum(wt, 1.), val), np.where(grow, 1., known)
    return val

def air_signals(grid: Grid, data: Arrays) -> dict[str, np.ndarray]:
    nx, ny, nz = (int(v) for v in grid.shape); shape = (nz, ny, nx)
    cube = lambda a: np.asarray(a, np.float32).reshape(shape)
    gas = np.asarray(data["gas"], np.float32)
    air = np.asarray(data["material"]).reshape(shape) == 0
    ox, vap = cube(gas[:, GAS_OXYGEN]), cube(gas[:, GAS_VAPOR])
    wind = np.asarray(data["wind"], np.float32).reshape(3)
    vel = np.asarray(data["velocity"], np.float32).reshape(shape + (3,))
    raw = {
        "heat": np.maximum(cube(data["temperature"]) - (AIR_AMBIENT_C + K0), 0.),
        "spent": np.clip(1. - ox / max(float(np.median(ox[air])), 1e-4), 0., 1.),
        "stir": np.linalg.norm(vel - wind, axis=-1) / max(float(np.linalg.norm(wind)), 0.5),
        "vapor": np.maximum(vap - float(np.median(vap[air])), 0.),
        "fuel": np.maximum(cube(gas[:, GAS_FUEL]), 0.),
        "flame": np.maximum(cube(data["flame"]), 0.),
        "radiation": cube(data["radiation"]) if "radiation" in data else np.zeros(shape, np.float32),
    }
    return {k: (_into_solids(v, air) if v.any() else v) for k, v in raw.items()}

def air_look(grid: Grid, data: Arrays, tracer: np.ndarray | None = None):
    factor = max(1, round(float(grid.step) / AIR_VOXEL_MM))
    shape = tuple((int(v) + 2 * AIR_PAD) * factor for v in grid.shape)
    signals = air_signals(grid, data)
    if tracer is not None and tracer.any():
        nx, ny, nz = (int(v) for v in grid.shape)
        signals["tracer"] = _into_solids(tracer, np.asarray(data["material"]).reshape((nz, ny, nx)) == 0)
    s = {k: (_refine(np.pad(v, AIR_PAD).transpose(2, 1, 0), factor) if v.any() else np.float32(0.)) for k, v in signals.items()}
    heat = s["heat"]; warm = 1. - np.exp(-heat / 120.); hot = np.clip(heat / 900., 0., 1.)
    fire = 1. - np.exp(-s["flame"] / 2.e4)
    rad = np.sign(s["radiation"]) * np.clip((np.abs(s["radiation"]) - 2.e4) / 1.6e5, 0., 1.)
    parts = [
        (1.2 * warm, (1.00, 0.70, 0.45)),
        (1.5 * np.clip(s["spent"], 0., 1.), (0.55, 0.55, 0.57)),
        (0.08 * np.clip((s["stir"] - 0.3) / 0.7, 0., 1.), (0.80, 0.90, 1.00)),
        (3.0 * (1. - np.exp(-s["vapor"] / 0.004)), (0.95, 0.95, 0.97)),
        (1.5 * (1. - np.exp(-s["fuel"] / 0.004)), (0.85, 0.70, 0.25)),
        (0.5 * fire, (1.00, 0.80, 0.50)),
    ]
    if "tracer" in s:
        parts.append((TRACER_DENSITY * np.clip((s["tracer"] - TRACER_FLOOR) / (0.46 - TRACER_FLOOR), 0., 1.), (0.12, 0.36, 0.74)))
    density = np.zeros(shape, np.float32)
    for part, _ in parts: density += part
    active = density >= AIR_FLOOR; density[~active] = 0.
    on = lambda f: f[active] if np.ndim(f) else np.asarray(f)
    color, glow = np.zeros(shape + (3,), np.float32), np.zeros(shape + (3,), np.float32)
    color[active] = sum(on(p)[..., None] * np.array(t, np.float32) for p, t in parts) / density[active][..., None]
    shine = on(heat)
    ramp = np.stack([np.interp(shine, HEAT_STOPS, [c[k] for c in HEAT_COLORS]) for k in range(3)], -1)
    lit = ramp * (8. * on(warm) ** 2 + 60. * on(hot))[..., None]
    lit += np.array((1.00, 0.85, 0.55), np.float32) * (12. * on(fire))[..., None]
    lit += np.where(on(rad)[..., None] >= 0., np.array((0.90, 0.15, 0.05)), np.array((0.20, 0.40, 1.00))) * (0.8 * np.abs(on(rad)))[..., None]
    glow[active] = lit
    return density, color, glow, factor

def _air_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("Air volume"); mat.use_nodes = True
    nodes = Nodes(mat.node_tree); nodes.tree.nodes.clear()
    gas = nodes.node("ShaderNodeVolumePrincipled", Anisotropy=0.3, Emission_Strength=1.)
    nodes.wire(nodes.attribute("density"), "Fac", gas, "Density")
    nodes.wire(nodes.attribute("color"), "Color", gas, "Color")
    nodes.wire(nodes.attribute("glow"), "Color", gas, "Emission Color")
    nodes.wire(gas, "Volume", nodes.node("ShaderNodeOutputMaterial"), "Volume")
    return mat

class AirVolume:
    def __init__(self):
        import openvdb
        self.vdb = openvdb
        self.folder = Path(bpy.app.tempdir) / AIR_FOLDER
        self.folder.mkdir(parents=True, exist_ok=True)
        bpy.context.preferences.system.memory_cache_limit = AIR_CACHE_MB
        bpy.context.preferences.is_dirty = False
        self.obj, self.serial, self.files = None, 0, []

    def _grid(self, kind, name: str, values: np.ndarray, voxel: float):
        g = kind(); g.copyFromArray(values); g.name = name
        g.transform = self.vdb.createLinearTransform(voxelSize=voxel)
        return g

    def update(self, grid: Grid, data: Arrays, tracer: np.ndarray | None = None) -> None:
        clock = time.perf_counter()
        density, color, glow, factor = air_look(grid, data, tracer)
        voxel = float(grid.step) * MM / factor
        self.serial += 1
        path = self.folder / f"air-{self.serial:06d}.vdb"
        self.vdb.write(str(path), grids=[
            self._grid(self.vdb.FloatGrid, "density", density, voxel),
            self._grid(self.vdb.Vec3SGrid, "color", color, voxel),
            self._grid(self.vdb.Vec3SGrid, "glow", glow, voxel),
        ])
        if self.obj is None:
            vol = bpy.data.volumes.new("Air"); vol.filepath = str(path); vol.materials.append(_air_material())
            self.obj = link("Air", vol)
            self.obj.location = Vector(((np.asarray(grid.low, float) - AIR_PAD * float(grid.step)) * MM + HALF * voxel).tolist())
        else:
            self.obj.data.filepath = str(path)
        self.files.append(path)
        while len(self.files) > AIR_FILES:
            self.files.pop(0).unlink()
        print(f"Air volume {density.shape[0]}x{density.shape[1]}x{density.shape[2]} voxels of {voxel / MM:.0f} mm, {int(np.count_nonzero(density))} active, peak density {float(density.max()):.2f}, written in {time.perf_counter() - clock:.3f} s", flush=True)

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
    x = np.clip(ix, 0., nx - 1.0001); y = np.clip(iy, 0., ny - 1.0001); z = np.clip(iz, 0., nz - 1.0001)
    x0, y0, z0 = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp), np.floor(z).astype(np.intp)
    x1, y1, z1 = np.minimum(x0 + 1, nx - 1), np.minimum(y0 + 1, ny - 1), np.minimum(z0 + 1, nz - 1)
    fx, fy, fz = (x - x0).astype(np.float32), (y - y0).astype(np.float32), (z - z0).astype(np.float32)
    if field.ndim == 4:
        fx, fy, fz = fx[..., None], fy[..., None], fz[..., None]
    c0 = (field[z0, y0, x0] * (1. - fx) + field[z0, y0, x1] * fx) * (1. - fy) + (field[z0, y1, x0] * (1. - fx) + field[z0, y1, x1] * fx) * fy
    c1 = (field[z1, y0, x0] * (1. - fx) + field[z1, y0, x1] * fx) * (1. - fy) + (field[z1, y1, x0] * (1. - fx) + field[z1, y1, x1] * fx) * fy
    return c0 * (1. - fz) + c1 * fz

def _stream_material() -> bpy.types.Material:
    if (existing := bpy.data.materials.get("Wind streamlines")) is not None:
        return existing
    mat = bpy.data.materials.new("Wind streamlines"); mat.use_nodes = True
    nodes = Nodes(mat.node_tree); nodes.tree.nodes.clear()
    col = nodes.attribute("stream_color")
    bsdf = nodes.node("ShaderNodeBsdfPrincipled", Roughness=0.35, Emission_Strength=0.18)
    nodes.wire(col, "Color", bsdf, "Base Color"); nodes.wire(col, "Color", bsdf, "Emission Color")
    nodes.wire(bsdf, "BSDF", nodes.node("ShaderNodeOutputMaterial"), "Surface")
    return mat

def _speed_rgba(ratio: np.ndarray) -> np.ndarray:
    stops = np.array((0.03, 0.28, 0.78, 1.18), np.float32)
    r = np.interp(ratio, stops, (0.18, 0.00, 0.00, 0.96)).astype(np.float32)
    g = np.interp(ratio, stops, (0.04, 0.24, 0.58, 0.26)).astype(np.float32)
    b = np.interp(ratio, stops, (0.76, 0.90, 0.56, 0.02)).astype(np.float32)
    return np.stack((r, g, b, np.ones_like(r)), axis=-1)

def _rake_seeds(lo_g, hi_g, w_dir, w_perp, step_m, u_pos, v0, v1, n_v, z0, z1, n_z) -> np.ndarray:
    vs = np.linspace(v0, v1, n_v, dtype=np.float32)
    zs = np.linspace(z0, max(z1, z0 + 0.08), n_z, dtype=np.float32)
    pts = [np.clip(u_pos * w_dir + v * w_perp + np.array((0., 0., float(z)), np.float32),
                   lo_g + 0.75 * step_m, hi_g - 0.75 * step_m) for z in zs for v in vs]
    return np.asarray(pts, np.float32)

def _interior_cavity_mask(grid: Grid, air: np.ndarray,
                          subject_box: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
    nz, ny, nx = air.shape
    step_m, lo_g = float(grid.step) * MM, np.asarray(grid.low, np.float32) * MM
    solid = (~air).astype(np.int32)
    if subject_box is not None:
        lo_s, hi_s = (np.asarray(subject_box[0], np.float32), np.asarray(subject_box[1], np.float32))
        i0 = np.clip(np.floor((lo_s - lo_g) / step_m).astype(int), 0, (nx, ny, nz))
        i1 = np.clip(np.ceil((hi_s - lo_g) / step_m).astype(int), 0, (nx, ny, nz))
    else:
        i0, i1 = np.zeros(3, int), np.array((nx, ny, nz), int)
    r_xy, r_z = max(4, int(round(0.32 / step_m))), max(3, int(round(0.28 / step_m)))
    cx = np.pad(np.cumsum(solid, axis=2), ((0, 0), (0, 0), (1, 0)))
    cy = np.pad(np.cumsum(solid, axis=1), ((0, 0), (1, 0), (0, 0)))
    cz = np.pad(np.cumsum(solid, axis=0), ((1, 0), (0, 0), (0, 0)))
    xi, yi, zi = np.arange(nx), np.arange(ny), np.arange(nz)
    spx = (cx[:, :, np.minimum(nx, xi + r_xy + 1)] - cx[:, :, xi + 1]) > 0
    snx = (cx[:, :, xi] - cx[:, :, np.maximum(0, xi - r_xy)]) > 0
    spy = (cy[:, np.minimum(ny, yi + r_xy + 1), :] - cy[:, yi + 1, :]) > 0
    sny = (cy[:, yi, :] - cy[:, np.maximum(0, yi - r_xy), :]) > 0
    below = (cz[zi, :, :] - cz[np.maximum(0, zi - r_z), :, :]) > 0
    enclosed = ((spx.astype(np.int8) + snx + spy + sny) >= 3) | (spx & snx) | (spy & sny)
    in_box = np.zeros_like(air, dtype=bool)
    in_box[i0[2]:i1[2], i0[1]:i1[1], i0[0]:i1[0]] = True
    return air & in_box & below & enclosed

def _sample_cavity_seeds(grid: Grid, cavity_mask: np.ndarray, target: int) -> np.ndarray:
    coords = np.argwhere(cavity_mask)
    if not len(coords) or target <= 0:
        return np.empty((0, 3), np.float32)
    if len(coords) > target:
        s = max(1, int(round((len(coords) / float(target)) ** (1. / 3.))))
        sub = coords[(coords[:, 0] % s == 0) & (coords[:, 1] % s == 0) & (coords[:, 2] % s == 0)]
        coords = sub if len(sub) >= max(8, target // 3) else coords[::max(1, len(coords) // target)]
    if len(coords) > int(target * 1.4):
        coords = coords[np.linspace(0, len(coords) - 1, target, dtype=np.intp)]
    step_m, lo_g = float(grid.step) * MM, np.asarray(grid.low, np.float32) * MM
    return lo_g + (coords[:, ::-1].astype(np.float32) + 0.5) * step_m

class WindStreamlines:
    def __init__(self):
        self.obj = None

    def hide(self) -> None:
        if self.obj is not None:
            self.obj.hide_viewport = self.obj.hide_render = True

    @staticmethod
    def _integrate(seeds: np.ndarray, vel_air: np.ndarray, air: np.ndarray,
                   lo_g: np.ndarray, hi_g: np.ndarray, step_m: float, sign: float, max_steps: int):
        nz, ny, nx = air.shape
        pts, ds = seeds.copy(), 0.45 * step_m
        idx0 = np.clip(np.floor((pts - lo_g) / step_m).astype(np.intp), 0, (nx - 1, ny - 1, nz - 1))
        active = air[idx0[:, 2], idx0[:, 1], idx0[:, 0]].copy()
        traces, speeds = [[] for _ in range(len(pts))], [[] for _ in range(len(pts))]
        sample_v = lambda p: _sample_trilinear(vel_air, *((p - lo_g) / step_m - 0.5).T)
        for _ in range(max_steps):
            ids = np.flatnonzero(active)
            if not ids.size:
                break
            p_cur = pts[ids]
            v1 = sample_v(p_cur); s1 = np.linalg.norm(v1, axis=-1); ok1 = s1 >= STREAM_MIN_SPEED
            for k, lid in enumerate(ids):
                if ok1[k]:
                    traces[lid].append(p_cur[k].copy()); speeds[lid].append(float(s1[k]))
                else:
                    active[lid] = False
            if not ok1.any():
                break
            ids, p_cur = ids[ok1], p_cur[ok1]
            v2 = sample_v(p_cur + 0.5 * ds * (sign * v1[ok1]) / s1[ok1, None])
            s2 = np.linalg.norm(v2, axis=-1); ok2 = s2 >= STREAM_MIN_SPEED
            p_next = p_cur.copy()
            p_next[ok2] = p_cur[ok2] + ds * (sign * v2[ok2]) / s2[ok2, None]
            in_box = np.all((p_next >= lo_g + 0.5 * step_m) & (p_next <= hi_g - 0.5 * step_m), axis=-1)
            idx_n = np.clip(np.floor((p_next - lo_g) / step_m).astype(np.intp), 0, (nx - 1, ny - 1, nz - 1))
            keep = ok2 & in_box & air[idx_n[:, 2], idx_n[:, 1], idx_n[:, 0]]
            pts[ids[keep]] = p_next[keep]; active[ids[~keep]] = False
        return traces, speeds

    def update(self, grid: Grid, data: Arrays, subject_box: tuple[np.ndarray, np.ndarray] | None) -> None:
        clock = time.perf_counter()
        nx, ny, nz = (int(v) for v in grid.shape)
        step_m = float(grid.step) * MM
        air = np.asarray(data["material"]).reshape((nz, ny, nx)) == 0
        vel_air = np.where(air[..., None], np.asarray(data["velocity"], np.float32).reshape((nz, ny, nx, 3)), 0.)
        w_dir, w_perp, w_ref = _wind_basis(data["wind"])
        lo_g, hi_g, lo_s, hi_s, u_min, _u_max, v_min, v_max = _rake_bounds(grid, subject_box, w_dir, w_perp)
        rake_pts = _rake_seeds(lo_g, hi_g, w_dir, w_perp, step_m, u_min - max(0.20, 3. * step_m), v_min, v_max,
                               STREAM_ACROSS, max(float(lo_s[2]) + 0.03, float(lo_g[2]) + 1.1 * step_m, 0.03),
                               min(float(hi_s[2]) + 0.03, float(hi_g[2]) - 1.5 * step_m), STREAM_HEIGHT)
        ds, span = 0.45 * step_m, float(np.linalg.norm(hi_g - lo_g))
        traces, speeds = self._integrate(rake_pts, vel_air, air, lo_g, hi_g, step_m, 1., max(48, min(320, int(math.ceil(1.55 * span / ds)))))
        is_cavity = [False] * len(traces)
        cavity_pts = _sample_cavity_seeds(grid, _interior_cavity_mask(grid, air, subject_box), STREAM_CAVITY_TARGET)
        n_cav = 0
        if len(cavity_pts):
            c_steps = max(40, min(220, int(math.ceil(span / ds))))
            ft_l, fs_l = self._integrate(cavity_pts, vel_air, air, lo_g, hi_g, step_m, 1., c_steps)
            bt_l, bs_l = self._integrate(cavity_pts, vel_air, air, lo_g, hi_g, step_m, -1., c_steps)
            for ft, fs, bt, bs in zip(ft_l, fs_l, bt_l, bs_l):
                ct, cs = (bt[:0:-1] + ft, bs[:0:-1] + fs) if len(bt) > 1 and ft else ((ft, fs) if len(ft) >= len(bt) else (bt[::-1], bs[::-1]))
                if len(ct) >= 4:
                    n_cav += 1; traces.append(ct); speeds.append(cs); is_cavity.append(True)
        r_ext, r_cav = max(0.0024, 0.068 * step_m), max(0.0036, 0.105 * step_m)
        ang = np.linspace(0., math.tau, STREAM_SIDES, endpoint=False, dtype=np.float32)
        cos_a, sin_a = np.cos(ang)[:, None], np.sin(ang)[:, None]
        k_idx = np.arange(STREAM_SIDES, dtype=np.int32)[None, :]; k_next = (k_idx + 1) % STREAM_SIDES
        all_v, all_f, all_c, v_off, kept = [], [], [], 0, 0
        for pts_list, spd_list, cav in zip(traces, speeds, is_cavity):
            if len(pts_list) < 4:
                continue
            kept += 1; P = np.asarray(pts_list, np.float32); S = np.asarray(spd_list, np.float32); n = len(P)
            T = np.empty_like(P); T[0] = P[1] - P[0]; T[-1] = P[-1] - P[-2]; T[1:-1] = P[2:] - P[:-2]
            T /= np.maximum(np.linalg.norm(T, axis=-1, keepdims=True), 1e-6)
            ref = np.array((0., 0., 1.), np.float32) if abs(float(T[0, 2])) < 0.9 else np.array((0., 1., 0.), np.float32)
            N = np.cross(T[0], ref); N /= max(float(np.linalg.norm(N)), 1e-6)
            rings = np.empty((n, STREAM_SIDES, 3), np.float32); rad = r_cav if cav else r_ext
            for i in range(n):
                if i:
                    N = N - float(np.dot(N, T[i])) * T[i]
                    if (nl := float(np.linalg.norm(N))) < 1e-5:
                        N = np.cross(T[i], np.array((0., 0., 1.) if abs(float(T[i, 2])) < 0.9 else (1., 0., 0.), np.float32))
                        nl = max(float(np.linalg.norm(N)), 1e-6)
                    N /= nl
                rings[i] = P[i] + rad * (cos_a * N + sin_a * np.cross(T[i], N))
            all_v.append(rings.reshape(-1, 3))
            all_c.append(np.repeat(_speed_rgba(S / w_ref), STREAM_SIDES, axis=0))
            ii = np.arange(n - 1, dtype=np.int32)[:, None]
            v00, v01 = v_off + ii * STREAM_SIDES + k_idx, v_off + ii * STREAM_SIDES + k_next
            all_f.append(np.stack((v00, v01, v01 + STREAM_SIDES, v00 + STREAM_SIDES), axis=-1).reshape(-1, 4))
            v_off += n * STREAM_SIDES
        if not all_v:
            self.hide(); return
        verts, faces, colors = np.concatenate(all_v), np.concatenate(all_f), np.concatenate(all_c)
        mesh = bpy.data.meshes.new("Wind Streamlines")
        mesh.from_pydata(verts.tolist(), [], faces.tolist())
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        mesh.color_attributes.new("stream_color", "FLOAT_COLOR", "POINT").data.foreach_set("color", colors.ravel().tolist())
        mesh.materials.append(_stream_material()); mesh.update()
        if self.obj is None:
            self.obj = link("Wind Streamlines", mesh)
        else:
            old, self.obj.data = self.obj.data, mesh
            if old.users == 0: bpy.data.meshes.remove(old)
        self.obj.hide_viewport = self.obj.hide_render = False
        print(f"Wind streamlines: {kept} lines ({n_cav} cavity), {len(verts)} verts in {time.perf_counter() - clock:.3f} s", flush=True)

class WindSmokeTracer:
    def __init__(self):
        self.field = self.last_frame = self._shape = self._emitter = self._emitter_key = self._gpu = None

    def reset(self) -> None:
        self.field = self.last_frame = self._emitter = self._emitter_key = None
        if self._gpu is not None:
            self._gpu.reset()

    def _build_emitter(self, grid: Grid, air: np.ndarray, subject_box, w_dir: np.ndarray, w_perp: np.ndarray):
        nz, ny, nx = air.shape
        step_m = float(grid.step) * MM
        lo_g, hi_g, lo_s, hi_s, u_min, u_max, v_min, v_max = _rake_bounds(grid, subject_box, w_dir, w_perp)
        rake = _rake_seeds(lo_g, hi_g, w_dir, w_perp, step_m, u_min - max(0.18, 2.8 * step_m),
                           v_min - 0.06, v_max + 0.06, TRACER_ACROSS,
                           max(float(lo_s[2]) + 0.04, float(lo_g[2]) + 1.1 * step_m, 0.04),
                           min(float(hi_s[2]) - 0.03, float(hi_g[2]) - 1.5 * step_m), TRACER_HEIGHT)
        cav = _sample_cavity_seeds(grid, _interior_cavity_mask(grid, air, subject_box), TRACER_CAVITY_TARGET)
        r2 = max(0.023, 0.95 * step_m) ** 2
        rad = max(2, int(math.ceil(math.sqrt(r2 * 3.) / step_m)))
        emitter = np.zeros((nz, ny, nx), np.float32)
        for p in (np.vstack((rake, cav)) if len(cav) else rake):
            cx, cy, cz = (int(round((float(p[k]) - float(lo_g[k])) / step_m - 0.5)) for k in range(3))
            x0, x1 = max(0, cx - rad), min(nx, cx + rad + 1)
            y0, y1 = max(0, cy - rad), min(ny, cy + rad + 1)
            z0, z1 = max(0, cz - rad), min(nz, cz + rad + 1)
            if x0 < x1 and y0 < y1 and z0 < z1:
                wx = lo_g[0] + (np.arange(x0, x1, dtype=np.float32) + 0.5) * step_m
                wy = lo_g[1] + (np.arange(y0, y1, dtype=np.float32) + 0.5) * step_m
                wz = lo_g[2] + (np.arange(z0, z1, dtype=np.float32) + 0.5) * step_m
                d2 = (wz[:, None, None] - p[2]) ** 2 + (wy[None, :, None] - p[1]) ** 2 + (wx[None, None, :] - p[0]) ** 2
                emitter[z0:z1, y0:y1, x0:x1] = np.maximum(emitter[z0:z1, y0:y1, x0:x1], np.exp(-d2 / (0.65 * r2)).astype(np.float32))
        return np.where((emitter > 0.10) & air, emitter, 0.).astype(np.float32), u_min, u_max, len(cav)

    def step(self, grid: Grid, data: Arrays, frame: int, fps: float, subject_box) -> np.ndarray:
        clock = time.perf_counter()
        nx, ny, nz = (int(v) for v in grid.shape); shape, step_m = (nz, ny, nx), float(grid.step) * MM
        air = np.asarray(data["material"]).reshape(shape) == 0
        vel_air = np.where(air[..., None], np.asarray(data["velocity"], np.float32).reshape(shape + (3,)), 0.)
        if self._shape != shape:
            self.field, self._shape = np.zeros(shape, np.float32), shape
            self.last_frame = self._emitter = self._emitter_key = self._gpu = None
        w_dir, w_perp, w_ref = _wind_basis(data["wind"])
        key = (shape, round(float(w_dir[0]), 3), round(float(w_dir[1]), 3))
        if self._emitter is None or self._emitter_key != key:
            self._emitter, self._u_min, self._u_max, self._n_cav = self._build_emitter(grid, air, subject_box, w_dir, w_perp)
            self._emitter_key, self.last_frame = key, None
            if self.field is not None: self.field.fill(0.)
            if self._gpu is not None: self._gpu.reset()
        dt_sim = (min(2.2, 1.25 * max(self._u_max - self._u_min + 0.8, 1.2) / max(w_ref, 0.5))
                  if self.last_frame is None or frame <= self.last_frame
                  else min((frame - self.last_frame) / max(fps, 1.), 1.5))
        self.last_frame = frame
        max_v = max(float(np.linalg.norm(vel_air, axis=-1).max()), w_ref, 0.5)
        n_sub = max(1, min(24, int(math.ceil(max_v * dt_sim / (1.15 * step_m)))))
        from nvidia import TracerGPU
        if self._gpu is None or self._gpu.shape != shape:
            self._gpu = TracerGPU(shape)
        self.field = self._gpu.step(vel_air, air, self._emitter, key, n_sub, float(dt_sim / (n_sub * step_m)))
        print(f"Wind smoke tracer (GPU): {n_sub} substeps ({dt_sim:.2f} s sim, {self._n_cav} cavity), peak {float(self.field.max()):.2f} in {time.perf_counter() - clock:.3f} s", flush=True)
        return self.field

class View:
    def __init__(self, config: Config, view_azimuth: float = VIEW_AZIMUTH, view_elevation: float = VIEW_ELEVATION):
        self.window = bpy.context.window_manager.windows[0]
        self.area = next(a for a in self.window.screen.areas if a.type == "VIEW_3D")
        self.region = next(r for r in self.area.regions if r.type == "WINDOW")
        self.ui = next(r for r in self.area.regions if r.type == "UI")
        self.space = self.area.spaces.active
        self.space.show_region_ui = True
        self.space.overlay.show_overlays = self.space.show_gizmo = False
        self.config, self.bodies, self.glowing = config, [], set()
        self.view_azimuth, self.view_elevation = float(view_azimuth), float(view_elevation)
        self.subject_box = self.streamlines = self.smoke_tracer = self.fields = None

    def context(self):
        return bpy.context.temp_override(window=self.window, area=self.area, region=self.region)

    def load(self, spec: Scene):
        for obj in list(bpy.context.scene.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        self.bodies.clear(); self.environment = []
        self.fields = self.streamlines = self.smoke_tracer = self.subject_box = None
        self.materials = {m.name: (m, surface_material(m)) for m in spec.materials}
        self.ground = spec.environment.material
        lighting(spec, self.config)
        self.space.region_3d.view_perspective = "PERSP"
        self.space.clip_start, self.space.clip_end = CLIP_START, CLIP_END
        eevee = bpy.context.scene.eevee
        eevee.use_taa_reprojection, eevee.use_volumetric_shadows = False, True
        eevee.volumetric_tile_size, eevee.volumetric_samples, eevee.volumetric_end = EEVEE_VOLUME_TILE, EEVEE_VOLUME_SAMPLES, EEVEE_VOLUME_END_M
        sh = self.space.shading; sh.type = "MATERIAL"
        sh.use_scene_lights = sh.use_scene_world = sh.use_scene_lights_render = sh.use_scene_world_render = True

    def assemble(self, items: tuple[Item, ...]):
        for body in self.bodies:
            m = body.data; bpy.data.objects.remove(body, do_unlink=True); bpy.data.meshes.remove(m)
        self.bodies, self.masses, self.vertices, self.local_bounds = [], [], [], []
        for item in items:
            material, shader = self.materials[item.material]
            mesh, volume = body_mesh(item)
            if item.photo and len(mesh.materials):
                for skin in mesh.materials:
                    if skin is not None and skin.name not in self.glowing:
                        add_glow(skin, material.emissivity); self.glowing.add(skin.name)
            else:
                mesh.materials.clear()
                for poly in mesh.polygons: poly.material_index = 0
                mesh.materials.append(shader)
            mesh.use_fake_user = False
            coords = np.empty((len(mesh.vertices), 3), np.float32)
            mesh.vertices.foreach_get("co", coords.ravel())
            local = coords / MM
            self.vertices.append(local); self.local_bounds.append((local.min(0), local.max(0)))
            mesh.attributes.new("kelvin", "FLOAT", "POINT").data.foreach_set("value", np.full(len(coords), item.initial_c + K0, np.float32))
            obj = link(item.name, mesh); place(obj, rest(item))
            self.bodies.append(obj); self.masses.append(volume * material.density * (1. - material.void))
        bpy.context.view_layer.objects.active = None
        self.area.tag_redraw()

    def frame_subject(self, items: tuple[Item, ...]) -> None:
        lo, hi = subject_bounds(items, self.local_bounds)
        lo_m, hi_m = lo * MM, hi * MM; self.subject_box = (lo_m, hi_m)
        span = hi_m - lo_m; hi_f = hi_m.copy(); hi_f[2] += SUBJECT_HEADROOM * max(float(span[0]), float(span[1]))
        center_m = (lo_m + hi_m) * HALF; center_m[2] = lo_m[2] + span[2] * SUBJECT_AIM
        rot_e = Euler((math.radians(self.view_elevation), 0., math.radians(self.view_azimuth)), "XYZ")
        corners = np.array([(x, y, z) for x in (lo_m[0], hi_f[0]) for y in (lo_m[1], hi_f[1]) for z in (lo_m[2], hi_f[2])], float)
        rel = (corners - center_m) @ np.array(rot_e.to_matrix(), float)
        aspect = (self.region.width / self.region.height) if self.region.height > 1 and self.region.width > 1 else 1.35
        base_tan = (SUBJECT_SENSOR_MM * HALF) / SUBJECT_LENS_MM
        tan_x, tan_y = (base_tan, base_tan / aspect) if aspect >= 1. else (base_tan * aspect, base_tan)
        dx = np.max(np.abs(rel[:, 0]) / (SUBJECT_FILL * tan_x) + rel[:, 2])
        dy = np.max(np.abs(rel[:, 1]) / (SUBJECT_FILL * tan_y) + rel[:, 2])
        distance = max(float(dx), float(dy), SUBJECT_MIN_DISTANCE_M)
        self.space.lens = SUBJECT_LENS_MM; reg = self.space.region_3d
        reg.view_perspective, reg.view_location, reg.view_distance, reg.view_rotation = "PERSP", Vector(center_m.tolist()), distance, rot_e.to_quaternion()
        self.area.tag_redraw()
        print(f"Camera {distance:.2f} m  lens {SUBJECT_LENS_MM:.0f} mm  subject {span[0]:.2f}x{span[1]:.2f}x{span[2]:.2f} m", flush=True)

    def clear_earth(self) -> None:
        kept = []
        for obj in self.environment:
            if obj.name != "Ground": kept.append(obj); continue
            m = obj.data; bpy.data.objects.remove(obj, do_unlink=True)
            if m.users == 0: bpy.data.meshes.remove(m)
        self.environment = kept

    def build_earth(self, items: tuple[Item, ...]) -> None:
        lo, hi = subject_bounds(items, self.local_bounds)
        low = np.array((lo[0] - EARTH_APRON_MM, lo[1] - EARTH_APRON_MM, -EARTH_DEPTH_MM), float)
        high = np.array((hi[0] + EARTH_APRON_MM, hi[1] + EARTH_APRON_MM, 0.), float)
        mesh, bm = bpy.data.meshes.new("Ground"), bmesh.new()
        bmesh.ops.create_cube(bm, size=1.)
        bmesh.ops.scale(bm, vec=Vector(((high - low) * MM).tolist()), verts=list(bm.verts))
        bmesh.ops.translate(bm, vec=Vector(((high + low) * 0.5 * MM).tolist()), verts=list(bm.verts))
        for f in bm.faces: f.smooth = False
        bm.to_mesh(mesh); bm.free(); mesh.update()
        mesh.attributes.new("kelvin", "FLOAT", "POINT").data.foreach_set("value", np.full(len(mesh.vertices), EARTH_INITIAL_C + K0, np.float32))
        mesh.materials.append(surface_material(replace(self.materials[self.ground][0], name="Ground", finish=SOIL)))
        self.environment.append(link("Ground", mesh))
        bpy.context.view_layer.update()

    def present(self, grid: Grid, data: Arrays, frame: int = 1, wind_streamlines: bool = False, wind_smoke: bool = False):
        self.environment_heat.update(data)
        for index, (obj, coords, pose) in enumerate(zip(self.bodies, self.vertices, data["pose"])):
            place(obj, pose)
            world = coords @ basis(pose).T + pose[:3]
            ids = grid.indices(world)
            missed = data["owner"][ids] != index
            if missed.any():
                samples = np.flatnonzero(data["owner"] == index)
                if not samples.size: continue
                centres = grid.centres(samples)
                for k in np.flatnonzero(missed):
                    ids[k] = samples[np.argmin(np.sum((centres - world[k]) ** 2, axis=1))]
            obj.data.attributes["kelvin"].data.foreach_set("value", data["surface"][ids])
            obj.data.update()
        tracer = None
        if wind_smoke:
            if self.smoke_tracer is None: self.smoke_tracer = WindSmokeTracer()
            tracer = self.smoke_tracer.step(grid, data, frame, self.config.fps, self.subject_box)
        elif self.smoke_tracer is not None:
            self.smoke_tracer.reset()
        if self.fields is None: self.fields = AirVolume()
        self.fields.update(grid, data, tracer)
        if wind_streamlines:
            if self.streamlines is None: self.streamlines = WindStreamlines()
            self.streamlines.update(grid, data, self.subject_box)
        elif self.streamlines is not None:
            self.streamlines.hide()
        self.area.tag_redraw()

    def screenshot(self, path: Path):
        dest = project(path); dest.parent.mkdir(exist_ok=True, parents=True)
        if not bpy.app.background:
            bpy.ops.screen.screenshot(filepath=str(dest), check_existing=False); return
        scene, reg = bpy.context.scene, self.space.region_3d
        cam = bpy.data.objects.get("Shot camera") or link("Shot camera", bpy.data.cameras.new("Shot camera"))
        cam.location = Vector(reg.view_location) + reg.view_rotation @ Vector((0., 0., reg.view_distance))
        cam.rotation_mode, cam.rotation_quaternion = "QUATERNION", reg.view_rotation
        cam.data.lens, cam.data.sensor_fit, cam.data.sensor_height = self.space.lens, "VERTICAL", SENSOR_HEIGHT_MM
        cam.data.clip_start, cam.data.clip_end = self.space.clip_start, self.space.clip_end
        scene.camera, scene.render.resolution_x, scene.render.resolution_y = cam, SHOT_WIDTH, SHOT_HEIGHT
        scene.render.image_settings.file_format, scene.render.filepath = "PNG", str(dest)
        bpy.context.view_layer.update(); bpy.ops.render.render(write_still=True)

class Phase(StrEnum):
    READY = "Ready"
    RUNNING = "Running"
    PAUSED = "Paused"
    FINISHED = "Finished"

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
    print("Backend warp CUDA device cuda:0", flush=True)

class Application:
    def __init__(self, args: argparse.Namespace):
        log_hardware()
        self.args, self.phase, self.frame, self.last_data, self.shots = args, Phase.READY, 0, None, {}
        for number, path in args.shot_at:
            self.shots.setdefault(int(number), []).append(Path(path))
        self.calm = args.calm
        self.wind_speed = 0. if args.calm else float(args.wind_speed)
        self.wind_angle = float(args.wind_angle) % 360.
        self.wind_streamlines, self.wind_smoke = bool(args.wind_streamlines), bool(args.wind_smoke)
        self.config = Config(cell_mm=args.cell, ambient_c=AIR_AMBIENT_C)
        scene = bodies_scene(args.mesh, self.config, args.material, args.temperature, self.wind_speed, self.wind_angle)
        self.last = min(self.config.end_frame, args.stop_at) if args.stop_at else self.config.end_frame
        w = bpy.context.scene
        w.render.fps, w.render.fps_base = self.config.fps, 1.
        w.frame_start, w.frame_end = 1, self.config.end_frame
        w.frame_set(1); w.unit_settings.system = "METRIC"
        az = VIEW_AZIMUTH if args.view_azimuth is None else float(args.view_azimuth)
        el = VIEW_ELEVATION if args.view_elevation is None else float(args.view_elevation)
        self.view = View(self.config, view_azimuth=az, view_elevation=el)
        with self.view.context():
            self.view.load(scene); self.choose(scene)

    def choose(self, scene: Scene):
        self.spec, self.items = scene, scene.items
        self.view.assemble(self.items)
        self.items = self.seat_imported(self.items)
        self.view.clear_earth(); self.view.build_earth(self.items)

    def seat_imported(self, items: tuple[Item, ...]) -> tuple[Item, ...]:
        boxes = [b for b in self.view.local_bounds if b is not None]
        if not boxes: return items
        lo, hi = np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)
        mid = (lo + hi) * HALF
        offset = (float(-mid[0]), float(-mid[1]), float(-lo[2] + SEAT_CLEARANCE_MM))
        seated = []
        for item, local in zip(items, self.view.local_bounds):
            seated.append(item if local is None else replace(item, position=offset))
            if local is not None:
                print(f"Seated {item.name} {item.material} {item.initial_c:.0f} C at {offset[0]:.1f} {offset[1]:.1f} {offset[2]:.1f} mm", flush=True)
        for item, obj in zip(seated, self.view.bodies): place(obj, rest(item))
        return tuple(seated)

    def report_heat(self, data: Arrays) -> None:
        surface, parts, ignition, tables = np.asarray(data["surface"], float) - K0, [], None, self.solver.tables
        for i, item in enumerate(self.items):
            cells = data["owner"] == i
            if np.any(cells):
                t = surface[cells]
                parts.append(f"{item.name} mean {float(np.mean(t)):.2f} max {float(np.max(t)):.1f} C")
                ignition = tables.rows[tables.ids[item.material]].ignition_c
        if parts:
            print("  ".join(parts) + (f"  ignition {ignition:.0f} C" if ignition is not None else ""), flush=True)

    def start(self):
        self.phase, self.frame, self.clock, self._poses, self._continued = Phase.RUNNING, 1, time.perf_counter(), None, False
        self.grid = Grid.around(self.items, self.config, self.calm, self.view.local_bounds, MESH_MARGIN_MM, EARTH_DEPTH_MM)
        print(f"Grid {'x'.join(str(int(v)) for v in self.grid.shape)} at {self.grid.step:g} mm", flush=True)
        self.motion = Dynamics(self.view, self.items, self.config)
        from nvidia import Solver
        self.solver = Solver(self.spec, self.items, self.grid, self.config, self.view.environment, self.calm, self.view.bodies)
        self.solver.wall_end = time.perf_counter() + 1e9 if (self.args.wall is None or self.args.stop_at) else self.clock + self.args.wall
        self.view.frame_subject(self.items)
        self.view.environment_heat = EnvironmentHeat(self.view.environment, self.grid, self.view.materials[self.spec.environment.material], self.config.ambient_c + K0)
        if bpy.app.background and self.args.wall is not None and not self.args.stop_at:
            self._poses = self.motion.advance(self.frame)
            self.frame = self.solver.burst(self._poses, self.frame, self.clock + self.args.wall)
            self.finish()

    def solve_slice(self):
        wall_hit = lambda: self.args.wall is not None and time.perf_counter() >= self.clock + self.args.wall
        if self.frame >= self.last:
            self.finish(); return
        if wall_hit():
            self.solver.snapshot(self.frame); self.finish(); return
        horizon = time.perf_counter() + SOLVE_SLICE_S
        if self.args.wall is not None: horizon = min(horizon, self.clock + self.args.wall)
        if self._poses is None: self._poses = self.motion.advance(self.frame)
        self.frame = self.solver.burst(self._poses, self.frame + int(self._continued), horizon)
        self._continued = True
        data = self.last_data = self.solver.snapshot(self.frame)
        self.view.present(self.grid, data, self.frame, self.wind_streamlines, self.wind_smoke)
        self.report_heat(data)
        bpy.context.scene.frame_current = min(self.frame, self.config.end_frame)
        for n in [k for k in self.shots if k <= self.frame]:
            for path in self.shots.pop(n): self.view.screenshot(path)
        self.view.ui.tag_redraw()
        if self.frame >= self.last or wall_hit(): self.finish()

    def finish(self):
        if self.phase == Phase.FINISHED: return
        self.phase = Phase.FINISHED; self.view.area.tag_redraw()
        if self.args.shot:
            if not bpy.app.background:
                settle = time.perf_counter() + SHOT_SETTLE_S
                while time.perf_counter() < settle: bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
            self.view.screenshot(self.args.shot)
        elif not bpy.app.background:
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
        solver = getattr(self, "solver", None)
        if bpy.app.background and solver is not None and solver.done.is_complete:
            solver.snapshot(self.frame)
        print(f"Frames {self.frame}\nState stayed finite\nElapsed {time.perf_counter() - self.clock:.3f} s", flush=True)
        if solver is not None and len(solver.geo.poses):
            print(f"Body centre {solver.geo.poses[0, :3].tolist()} mm", flush=True)
        self.view.ui.tag_redraw()
        if self.args.start:
            bpy.context.preferences.view.use_save_prompt = False; bpy.ops.wm.quit_blender()

    def tick(self):
        if self.phase == Phase.RUNNING: self.solve_slice()

    def set_wind_angle(self, angle_deg: float) -> None:
        self.wind_angle = float(angle_deg) % 360.
        keys = () if self.calm else make_wind_keys(self.wind_speed, self.wind_angle)
        self.spec = replace(self.spec, wind=keys)
        if (solver := getattr(self, "solver", None)) is not None: solver.wind = keys
        if self.view.smoke_tracer is not None: self.view.smoke_tracer.reset()
        self.view.ui.tag_redraw()

    def refresh_wind_viz(self) -> None:
        if self.last_data is not None and getattr(self, "grid", None) is not None:
            with self.view.context():
                self.view.present(self.grid, self.last_data, self.frame, self.wind_streamlines, self.wind_smoke)
        self.view.ui.tag_redraw()

    def timer(self) -> float | None:
        with self.view.context(): self.tick()
        return DRAW_YIELD_S if self.phase != Phase.FINISHED else None

class Playback(bpy.types.Operator):
    bl_idname, bl_label = "forgecad.playback", "Run"
    def execute(self, context):
        if APP.phase == Phase.READY:
            APP.start(); bpy.app.timers.register(APP.timer, first_interval=0.)
        elif APP.phase == Phase.RUNNING:
            APP.phase = Phase.PAUSED
        elif APP.phase == Phase.PAUSED:
            APP.phase = Phase.RUNNING
        APP.view.ui.tag_redraw()
        return {"FINISHED"}

class ToggleWindViz(bpy.types.Operator):
    bl_idname, bl_label = "forgecad.toggle_wind_viz", "Toggle Wind Visualization"
    mode: bpy.props.StringProperty()
    def execute(self, context):
        if self.mode == "streamlines": APP.wind_streamlines = not APP.wind_streamlines
        elif self.mode == "smoke": APP.wind_smoke = not APP.wind_smoke
        APP.refresh_wind_viz()
        return {"FINISHED"}

class SetWindDirection(bpy.types.Operator):
    bl_idname, bl_label = "forgecad.set_wind_dir", "Set Wind Direction"
    delta: bpy.props.FloatProperty(default=0.)
    def execute(self, context):
        APP.set_wind_angle(180. if abs(self.delta - 180.) < 1e-3 else APP.wind_angle + self.delta)
        return {"FINISHED"}

class Sidebar(bpy.types.Panel):
    bl_idname, bl_label, bl_category, bl_space_type, bl_region_type = "FORGECAD_PT_panel", "ForgeCAD", "ForgeCAD", "VIEW_3D", "UI"
    def draw(self, context):
        layout = self.layout; layout.label(text=APP.spec.name)
        if APP.phase == Phase.FINISHED:
            layout.label(text="Finished")
        else:
            lbl = {Phase.READY: "Start", Phase.RUNNING: "Pause", Phase.PAUSED: "Resume"}[APP.phase]
            layout.operator(Playback.bl_idname, text=lbl, icon="PAUSE" if APP.phase == Phase.RUNNING else "PLAY")
        layout.label(text=f"Frame {APP.frame}")
        layout.label(text=f"Solved {(APP.frame - 1) / APP.config.fps if APP.frame else 0.:.2f} s")
        box = layout.box(); box.label(text="Wind Visualization")
        box.operator(ToggleWindViz.bl_idname, text="Streamlines", depress=APP.wind_streamlines, icon="FORCE_WIND").mode = "streamlines"
        box.operator(ToggleWindViz.bl_idname, text="Smoke Tracer", depress=APP.wind_smoke, icon="VOLUME_DATA").mode = "smoke"
        if not APP.calm and APP.wind_speed > 0.:
            box.label(text=f"Wind {APP.wind_speed:.1f} m/s @ {APP.wind_angle:.0f} deg")
            row = box.row(align=True)
            for txt, val in (("-45", -45.), ("180", 180.), ("+45", 45.)):
                row.operator(SetWindDirection.bl_idname, text=txt).delta = val

def dock_window() -> bool:
    if sys.platform != "win32":
        return True
    import ctypes
    from ctypes import wintypes
    u32, work, found, pid = ctypes.windll.user32, wintypes.RECT(), [], os.getpid()
    u32.SystemParametersInfoW(0x0030, 0, ctypes.byref(work), 0)
    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _):
        owner, name = wintypes.DWORD(), ctypes.create_unicode_buffer(64)
        u32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner)); u32.GetClassNameW(hwnd, name, 64)
        if owner.value == pid and name.value == "GHOST_WindowClass" and u32.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True
    u32.EnumWindows(visit, 0)
    if not found:
        return False
    hwnd = found[0]
    if u32.IsZoomed(hwnd) or u32.IsIconic(hwnd): u32.ShowWindow(hwnd, 9)
    width, height = work.right - work.left, work.bottom - work.top
    x, y, w, h = work.left + width // WORK_AREA_SHARE, work.top, width - width // WORK_AREA_SHARE, height
    outer, frame = wintypes.RECT(), wintypes.RECT()
    u32.GetWindowRect(hwnd, ctypes.byref(outer))
    if ctypes.windll.dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(frame), ctypes.sizeof(frame)):
        frame = outer
    l, t, r, b = frame.left - outer.left, frame.top - outer.top, outer.right - frame.right, outer.bottom - frame.bottom
    u32.SetWindowPos(hwnd, 0, x - l, y - t, w + l + r, h + t + b, 0x0014)
    print(f"Window {x} {y} {w}x{h} in work area {work.left} {work.top} {work.right} {work.bottom}", flush=True)
    return True

def open_panel():
    view = APP.view
    for side in [a for a in view.window.screen.areas if a.type in ("OUTLINER", "PROPERTIES")]:
        with bpy.context.temp_override(window=view.window, screen=view.window.screen, area=side):
            bpy.ops.screen.area_close()
    if not dock_window():
        return 0.25
    try:
        next(r for r in view.area.regions if r.type == "UI").active_panel_category = Sidebar.bl_category
    except (AttributeError, TypeError):
        view.area.tag_redraw(); return 0.25
    view.area.tag_redraw()
    return None

def arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="ForgeCAD")
    p.add_argument("target", nargs="?")
    p.add_argument("--cell", type=float, default=Config().cell_mm)
    p.add_argument("--material", default=DEFAULT_MATERIAL)
    p.add_argument("--temperature", type=float, default=Config().ambient_c)
    for flag in ("calm", "start", "wind-streamlines", "wind-smoke"):
        p.add_argument(f"--{flag}", action="store_true")
    p.add_argument("--wind-angle", type=float, default=0.)
    p.add_argument("--wind-speed", type=float, default=2.4)
    p.add_argument("--view-azimuth", type=float, default=None)
    p.add_argument("--view-elevation", type=float, default=None)
    p.add_argument("--shot", type=Path)
    p.add_argument("--shot-at", nargs=2, action="append", default=[], metavar=("FRAME", "PATH"))
    p.add_argument("--stop-at", type=int)
    p.add_argument("--wall", type=float, metavar="SECONDS")
    args = p.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if not args.target:
        p.error("Pass an OBJ file")
    mesh = project(args.target)
    if mesh.suffix.lower() != ".obj" or not mesh.is_file():
        p.error("Pass an OBJ file")
    args.mesh = mesh
    if not math.isfinite(args.temperature) or not math.isfinite(args.wind_angle):
        p.error("Temperature and wind angle must be finite")
    if args.cell <= 0. or not math.isfinite(args.cell) or args.cell >= 400.:
        p.error("Cell size must be positive, finite, and finer than 400 mm")
    if args.wall is not None and (args.wall <= 0. or not math.isfinite(args.wall)):
        p.error("Wall-clock limit must be positive and finite")
    if args.wind_speed < 0. or not math.isfinite(args.wind_speed):
        p.error("Wind speed must be non-negative and finite")
    return args
