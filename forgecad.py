"""ForgeCAD | Interactive multiphysics in Blender. Scene declarations follow the data model."""

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from enum import StrEnum, auto
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
sys.path.insert(0, str(ROOT / ".warp"))

import bmesh
import bpy
import gpu
import numpy as np
import warp as wp
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Quaternion, Vector

wp.config.kernel_cache_dir = str(ROOT / ".warp-cache")

type XYZ = tuple[float, float, float]
type Rotation = tuple[float, float, float, float]
type Curve = tuple[tuple[float, float], ...]
type Arrays = dict[str, np.ndarray]

IDENTITY = (1., 0., 0., 0.)
K0 = 273.15
MM = 0.001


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
    preview_samples: int = 64
    arrow_samples: int = 6000
    arrow_color: XYZ = (0.25, 0.85, 1.)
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


class Shape(StrEnum):
    BOX = auto()
    FRAGMENT = auto()
    CHANNEL = auto()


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


# Geometry and units
def unit(vec: np.ndarray) -> np.ndarray:
    return vec / np.linalg.norm(vec)


def basis(pose: np.ndarray) -> np.ndarray:
    return np.array(Quaternion(pose[3:]).normalized().to_matrix())


def rest(item: Item) -> np.ndarray:
    return np.array((*item.position, *item.rotation), float)


def bounds(item: Item, pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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
    def around(cls, items: tuple[Item, ...], config: Config, calm: bool) -> Grid:
        boxes = np.array([bounds(item, rest(item)) for item in items])
        x, y, z = config.calm_margin_mm if calm else config.margin_mm
        h = config.cell_mm
        lo = np.floor((boxes[:, 0].min(0) - (x, y, min(x, y))) / h)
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
    gas: wp.array(dtype=wp.vec4)     # enthalpy, oxygen, fuel in O2 equivalents, aerosol
    solid: wp.array(dtype=wp.float64)  # energy per occupied volume
    fuel: wp.array(dtype=wp.float64)   # remaining oxidation capacity per occupied volume
    gas_props: wp.array(dtype=wp.vec3)
    solid_props: wp.array(dtype=wp.vec3)
    radiation: wp.array(dtype=float)
    vapor: wp.array(dtype=float)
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
    # Impermeable fuels release vapour at exposed faces. Porous fuels react in situ.
    i = wp.tid()
    if geom.void[i] != 0.0 or float(s.fuel[i]) <= 0.0:
        return
    law = db.chemistry[geom.material[i]]
    activation = wp.clamp((s.solid_props[i][0] - law[0]) * law[1], 0.0, 1.0)
    if activation == 0.0:
        return
    pos = coord(i, d.n)
    amount = wp.min(float(s.fuel[i]) / 6.0, d.air[2] * law[2] * activation * d.dt / 6.0)
    for q in range(1, 7):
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
        s.vapor[i] = 0.0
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
        count = 8192
        t = np.linspace(config.ambient_c, 5000., count)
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


def sample_environment(grid: Grid, env: Environment, objects: list[bpy.types.Object],
                       tables: Tables) -> tuple[np.ndarray, np.ndarray]:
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
    fraction = wp.zeros(grid.count, dtype=float)
    indices = np.concatenate(faces)
    if indices.size:
        used, flat = np.unique(indices.ravel(), return_inverse=True)
        surface = wp.Mesh(points=wp.array(np.vstack(vertices)[used] * MM, dtype=wp.vec3),
                          indices=wp.array(flat.ravel(), dtype=int))
        wp.launch(sample_mesh, grid.count, [surface.id, wp.vec3(*(grid.low * MM)),
                  wp.vec3i(*grid.shape), grid.step * MM, int(env.terrain), fraction])
    solid = fraction.numpy()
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
                 background: tuple[np.ndarray, np.ndarray], scale: float):
        self.grid, self.items, self.db = grid, items, tables
        self.background, self.scale = background, scale
        self.ports = [(item.source, next(i for i, target in enumerate(items)
                                       if target.name == item.source.outlet))
                      for item in items if item.source]
        self.device = Geometry()
        self.device.material = wp.empty(grid.count, dtype=int)
        self.device.void = wp.empty(grid.count, dtype=float)
        self.device.wall = wp.empty(grid.count, dtype=wp.vec3)
        self.device.port = wp.empty(grid.count, dtype=wp.vec3)
        self.poses = np.stack([rest(item) for item in items])
        self.update(self.poses, 1.)

    def coverage(self, item: Item, pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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
            ids, share = self.coverage(item, pose)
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
        self.device.material.assign(self.mid)
        self.device.void.assign(self.p)
        self.device.wall.assign(self.wall)
        self.device.port.assign(jet)


def lattice(config: Config, grid: Grid, keys: tuple[XYZ, ...], items: tuple[Item, ...]) -> tuple[Domain, int]:
    directions = [(0, 0, 0)]
    for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0),
              (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1)):
        directions.extend((v, tuple(-x for x in v)))
    d = Domain()
    d.directions = wp.array(directions, dtype=wp.vec3i)
    d.weights = wp.array([1 / 3] + [1 / 18] * 6 + [1 / 36] * 12, dtype=float)
    d.n = wp.vec3i(*grid.shape)
    d.dx = grid.step * MM
    speeds = [math.sqrt(2 * config.gravity * grid.shape[2] * d.dx)]
    speeds.extend(key[1] for key in keys)
    speeds.extend(port_speed(i.source) for i in items if i.source)
    steps = math.ceil(max(speeds) / (config.lattice_speed * d.dx * config.fps))
    d.dt = 1. / (config.fps * steps)
    d.gravity = config.gravity
    d.cs = config.smagorinsky
    d.air = wp.vec4(config.ambient_c + K0, config.air_density,
                    config.air_density * config.oxygen, config.diffusivity)
    d.energy = config.heat_per_oxygen
    d.oxidation = wp.vec3(config.gas_ignition_c + K0, 1. / (config.gas_hot_c - config.gas_ignition_c),
                          config.oxidation_rate)
    d.aerosol = wp.vec2(config.gas_soot_yield, config.soot_oxidation)
    return d, steps


class Solver:
    def __init__(self, scene: Scene, items: tuple[Item, ...], grid: Grid, config: Config,
                 objects: list[bpy.types.Object], calm: bool):
        wp.init()
        wp.set_device("cuda:0")
        self.grid, self.config = grid, config
        self.wind = () if calm else scene.wind
        self.d, self.steps = lattice(config, grid, self.wind, items)
        self.scale = self.d.dx / self.d.dt
        self.tables = Tables(scene.materials, config)
        static = sample_environment(grid, scene.environment, objects, self.tables)
        self.geo = Occupancy(grid, items, self.tables, static, self.scale)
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
        gas[:, 1] = self.d.air[2]
        solid = np.zeros(n, np.float32)
        for item, ids in zip(items, self.geo.cells):
            solid[ids] = self.tables.enthalpy(self.tables.ids[item.material], item.initial_c)
            gas[ids, 0] = self.tables.enthalpy(0, item.initial_c)
        s.solid = wp.array(solid, dtype=wp.float64)
        s.fuel = wp.array(self.tables.capacity[self.geo.mid], dtype=wp.float64)
        s.gas = wp.array(gas, dtype=wp.vec4)
        self.next_gas = wp.empty_like(s.gas)
        s.gas_props = wp.empty(n, dtype=wp.vec3)
        s.solid_props = wp.empty_like(s.gas_props)
        s.radiation = wp.zeros(n, dtype=float)
        s.vapor = wp.zeros(n, dtype=float)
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
        end = min(self.steps, self.substep + 24)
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


def body_mesh(item: Item) -> tuple[bpy.types.Mesh, float]:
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
        shapes = {Shape.BOX: "BOX", Shape.FRAGMENT: "CONVEX_HULL", Shape.CHANNEL: "MESH"}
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
    ratio.inputs[0].default_value = -22135.
    nodes.wire(temperature, "Fac", ratio, 1)
    intensity = nodes.scalar("EXPONENT", ratio, 0, 0.)
    strength = nodes.scalar("MULTIPLY", intensity, 0, emissivity * 1.4e9)
    return color, strength


def surface_material(data: Material) -> bpy.types.Material:
    material = bpy.data.materials.new(data.name)
    material.use_nodes = True
    nodes = Nodes(material.node_tree)
    nodes.tree.nodes.clear()
    output = nodes.node("ShaderNodeOutputMaterial")
    bsdf = nodes.node("ShaderNodeBsdfPrincipled", Roughness=data.roughness, Metallic=data.metallic)
    nodes.wire(bsdf, "BSDF", output, "Surface")
    coords = nodes.node("ShaderNodeTexCoord")
    texture = nodes.node("ShaderNodeTexNoise", Scale=1. / (data.grain_mm * MM), Detail=5., Roughness=.68)
    nodes.wire(coords, "Object", texture, "Vector")
    tone = nodes.node("ShaderNodeValToRGB")
    for marker, level, gain in zip(tone.color_ramp.elements, (.24, .76), (.28, 1.65)):
        marker.position = level
        marker.color = (*np.multiply(data.color, gain), 1.)
    nodes.wire(texture, "Fac", tone, "Fac")
    nodes.wire(tone, "Color", bsdf, "Base Color")
    relief = nodes.node("ShaderNodeBump", Strength=.42, Distance=data.grain_mm * .00035)
    nodes.wire(texture, "Fac", relief, "Height")
    nodes.wire(relief, "Normal", bsdf, "Normal")
    color, strength = incandescence(nodes, data.emissivity)
    nodes.wire(color, "Color", bsdf, "Emission Color")
    nodes.wire(strength, 0, bsdf, "Emission Strength")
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
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "CUDA"
    prefs.refresh_devices()
    for device in prefs.devices:
        device.use = device.type == "CUDA"
    scene.cycles.device = "GPU"
    scene.cycles.preview_samples = config.preview_samples
    scene.cycles.use_preview_denoising = True
    scene.cycles.preview_denoiser = "OPENIMAGEDENOISE"
    scene.cycles.preview_denoising_start_sample = 2
    scene.view_settings.view_transform = "AgX"
    scene.world = bpy.data.worlds.new("Atmosphere")
    scene.world.use_nodes = True
    nodes = Nodes(scene.world.node_tree)
    nodes.tree.nodes.clear()
    altitude, azimuth, power = spec.sun
    sun = bpy.data.lights.new("Sun", "SUN")
    sun.energy, sun.angle = power, math.radians(.53)
    lamp = link("Sun", sun)
    lamp.rotation_euler = (math.radians(90 - altitude), 0., math.radians(azimuth))
    sky = nodes.node("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_elevation, sky.sun_rotation = math.radians(altitude), math.radians(azimuth)
    sky.sun_disc = False
    background = nodes.node("ShaderNodeBackground", Strength=.35)
    nodes.wire(sky, "Color", background, "Color")
    nodes.wire(background, "Background", nodes.node("ShaderNodeOutputWorld"), "Surface")


class Volume:
    """One reusable geometry node tree evaluates the lattice into named VDB grids."""

    def __init__(self, grid: Grid, config: Config):
        self.extinction = config.smoke_extinction
        self.ambient = config.ambient_c + K0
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
                            Temperature_Attribute="", Color=(.46, .43, .40, 1.), Anisotropy=.32)
        nodes.wire(nodes.attribute("gas_kelvin"), "Fac", shader, "Temperature")
        nodes.wire(nodes.attribute("reaction"), "Fac", shader, "Blackbody Intensity")
        nodes.wire(shader, "Volume", nodes.node("ShaderNodeOutputMaterial"), "Volume")
        return material

    def update(self, frame: Arrays):
        gas, t, p = frame["gas"], frame["temperature"], frame["void"]
        rise = np.maximum(0., t - self.ambient)
        density = p * (self.extinction * gas[:, 3] + .00008 * rise)
        emission = frame["flame"] * 2.e-7 + p * gas[:, 3] * 4.
        for key, array in (("density", density), ("gas_kelvin", t), ("reaction", emission)):
            self.cloud.attributes[key].data.foreach_set("value", np.ascontiguousarray(array, np.float32))
        self.cloud.update_tag()


class Arrows:
    def __init__(self, config: Config):
        self.config = config
        self.vertices = np.empty((0, 3), np.float32)
        self.enabled = False
        bpy.types.SpaceView3D.draw_handler_add(self.draw, (), "WINDOW", "POST_VIEW")

    def update(self, grid: Grid, frame: Arrays):
        u = frame["velocity"]
        speed = np.linalg.norm(u, axis=1)
        ids = np.flatnonzero((frame["void"] > 0) & (speed > .002))
        if ids.size > self.config.arrow_samples:
            ids = ids[np.linspace(0, ids.size - 1, self.config.arrow_samples, dtype=int)]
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
        shader.uniform_float("lineWidth", 1.15)
        shader.uniform_float("color", (*self.config.arrow_color, .7))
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
        region.view_location = spec.view[:3]
        region.view_rotation = Quaternion(spec.view[3:7]).normalized()
        region.view_distance = spec.view[7]
        self.space.shading.type = "RENDERED"
        self.space.shading.use_scene_lights_render = True
        self.space.shading.use_scene_world_render = True

    def assemble(self, items: tuple[Item, ...]):
        for body in self.bodies:
            mesh = body.data
            bpy.data.objects.remove(body, do_unlink=True)
            bpy.data.meshes.remove(mesh)
        self.bodies, self.masses, self.vertices = [], [], []
        for item in items:
            material, shader = self.materials[item.material]
            mesh, volume = body_mesh(item)
            mesh.materials.append(shader)
            coords = np.empty((len(mesh.vertices), 3), np.float32)
            mesh.vertices.foreach_get("co", coords.ravel())
            self.vertices.append(coords / MM)
            attr = mesh.attributes.new("kelvin", "FLOAT", "POINT")
            attr.data.foreach_set("value", np.full(len(coords), item.initial_c + K0, np.float32))
            obj = link(item.name, mesh)
            place(obj, rest(item))
            self.bodies.append(obj)
            self.masses.append(volume * material.density * (1. - material.void))
        bpy.context.view_layer.objects.active = None
        self.area.tag_redraw()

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


class Application:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.phase = Phase.READY
        self.replay = Replay(args.replay) if args.replay else None
        self.recording = None
        self.pending = False
        self.frame = 0
        self.rows = []
        self.shots = {}
        for number, path in args.shot_at:
            self.shots.setdefault(int(number), []).append(Path(path))
        if self.replay:
            self.config, self.calm = self.replay.config, self.replay.calm
            scene, variant = self.replay.spec, self.replay.variant
        else:
            self.config, self.calm = Config(cell_mm=args.cell), args.calm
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

    def start(self):
        self.phase = Phase.RUNNING
        self.frame = 1
        self.started = time.perf_counter()
        if self.replay:
            self.grid = self.replay.grid
        else:
            self.grid = Grid.around(self.items, self.config, self.calm or not self.spec.wind)
            self.motion = Dynamics(self.view, self.items, self.config)
            self.solver = Solver(self.spec, self.items, self.grid, self.config,
                                 self.view.environment, self.calm)
            if self.args.save:
                self.recording = Recording(self.spec, self.variant, self.config, self.grid, self.calm)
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
        self.view.ui.tag_redraw()

    def tick(self):
        if self.pending:
            if self.solver.done.is_complete:
                if self.solver.substep == self.solver.steps:
                    self.publish()
                elif self.phase == Phase.RUNNING:
                    self.solver.batch(self.frame)
            return
        if self.phase != Phase.RUNNING or time.perf_counter() < self.deadline:
            return
        for path in self.shots.pop(self.frame, ()):
            self.view.screenshot(path)
        if self.args.shot and (self.frame == self.last or
                               (self.frame == 1 and not self.args.stop_at and not self.replay)):
            self.view.screenshot(self.args.shot)
        if self.frame == self.last:
            self.phase = Phase.FINISHED
            self.view.ui.tag_redraw()
            if self.args.stop_at:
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
    parser.add_argument("scene", choices=tuple(SCENES), nargs="?")
    parser.add_argument("--variant", default="")
    parser.add_argument("--cell", type=float, default=Config().cell_mm)
    for flag in ("calm", "start", "save"):
        parser.add_argument(f"--{flag}", action="store_true")
    parser.add_argument("--shot", type=Path)
    parser.add_argument("--shot-at", nargs=2, action="append", default=[], metavar=("FRAME", "PATH"))
    parser.add_argument("--stop-at", type=int)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if bool(args.scene) == bool(args.replay):
        parser.error("Choose a scene or a recording")
    if args.replay and (args.save or args.variant or args.calm):
        parser.error("Replay uses the recorded configuration")
    if args.cell <= 0. or not math.isfinite(args.cell):
        parser.error("Cell size must be positive and finite")
    return args


bpy.context.preferences.view.show_splash = False
APP = Application(arguments())
for ui_class in (ChooseScene, Playback, ToggleVectors, Sidebar):
    bpy.utils.register_class(ui_class)
bpy.app.timers.register(open_panel, first_interval=.5)

