from dataclasses import dataclass
from itertools import product

import numpy as np
import warp as wp

from settings import Options, log

UNITS = 1073741824
DIRECTIONS = tuple(wp.vec3i(*(sign if a == axis else 0 for a in range(3)))
                   for axis in range(3) for sign in (-1, 1))
CORNERS = tuple(wp.vec3i(*p) for p in product(range(2), repeat=3))


@wp.struct
class Box:
    n: wp.vec3i
    lo: wp.vec3
    h: float


@wp.struct
class Geometry:
    box: Box
    owner: wp.array(dtype=int)
    distance: wp.array(dtype=float)


@wp.struct
class Matter:
    temperature: wp.array(dtype=wp.float64)
    gas: wp.array(dtype=wp.vec4)
    tracer: wp.array2d(dtype=float)
    fuel: wp.array(dtype=float)
    expansion: wp.array(dtype=float)


@wp.struct
class Bodies:
    center: wp.array(dtype=wp.vec3)
    velocity: wp.array(dtype=wp.vec3)
    spin: wp.array(dtype=wp.vec3)
    impulse: wp.array(dtype=wp.vec3)
    moment: wp.array(dtype=wp.vec3)
    thermal: wp.array(dtype=wp.vec4)
    initial: wp.array(dtype=wp.vec2)
    dynamic: wp.array(dtype=int)


@wp.struct
class Sources:
    index: wp.array(dtype=int)
    jet: wp.array(dtype=wp.vec4)
    outlet: wp.array(dtype=wp.vec4)
    heat: wp.array(dtype=wp.vec2)
    porous: wp.array(dtype=wp.vec2)
    injection: wp.array2d(dtype=float)
    diffusion: wp.array(dtype=float)


@wp.func
def inside(p: wp.vec3i, n: wp.vec3i) -> bool:
    return p[0] >= 0 and p[0] < n[0] and p[1] >= 0 and p[1] < n[1] and p[2] >= 0 and p[2] < n[2]


@wp.func
def index(p: wp.vec3i, n: wp.vec3i) -> int:
    return (p[0] * n[1] + p[1]) * n[2] + p[2]


@wp.func
def coord(i: int, n: wp.vec3i) -> wp.vec3i:
    return wp.vec3i(i // (n[1] * n[2]), i // n[2] % n[1], i % n[2])


@wp.func
def position(b: Box, p: wp.vec3i) -> wp.vec3:
    return b.lo + (wp.vec3(p) + wp.vec3(0.5)) * b.h


@wp.func
def locate(b: Box, x: wp.vec3) -> wp.vec3i:
    r = (x - b.lo) / b.h
    return wp.vec3i(int(wp.floor(r[0])), int(wp.floor(r[1])), int(wp.floor(r[2])))


@wp.func
def vector(v: wp.vec4) -> wp.vec3:
    return wp.vec3(v[0], v[1], v[2])


@wp.func
def pack(v: wp.vec3, w: float) -> wp.vec4:
    return wp.vec4(v[0], v[1], v[2], w)


@wp.func
def wall(b: Bodies, k: int, x: wp.vec3) -> wp.vec3:
    return b.velocity[k] + wp.cross(b.spin[k], x - b.center[k])


@wp.func
def react(b: Bodies, k: int, x: wp.vec3, impulse: wp.vec3) -> None:
    if b.dynamic[k] != 0:
        wp.atomic_add(b.impulse, k, impulse)
        wp.atomic_add(b.moment, k, wp.cross(x - b.center[k], impulse))


@dataclass(slots=True, frozen=True)
class Grid:
    lo: np.ndarray
    shape: np.ndarray
    h: float

    @property
    def box(self) -> Box:
        result = Box()
        result.n = wp.vec3i(*self.shape.tolist())
        result.lo = wp.vec3(*self.lo.tolist())
        result.h = self.h
        return result

    @property
    def size(self) -> int:
        return int(self.shape.prod())

    @property
    def hi(self) -> np.ndarray:
        return self.lo + self.shape * self.h

    def region(self, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (np.maximum(0, np.floor((lo - self.lo) / self.h).astype(int)),
                np.minimum(self.shape, np.ceil((hi - self.lo) / self.h).astype(int)))

    def cells(self, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.region(lo, hi)
        p = np.indices(b - a).reshape(3, -1).T + a
        return np.ravel_multi_index(p.T, self.shape), self.lo + (p + 0.5) * self.h


@dataclass(slots=True)
class Domain:
    grid: Grid
    air: list[Grid]
    bounds: np.ndarray

    @classmethod
    def build(cls, cfg: Options, points: np.ndarray) -> "Domain":
        bounds = np.stack((points.min(0), points.max(0)))
        lo, hi = bounds
        stride = 2 if cfg.refine else 1
        H = cfg.h * stride
        span = float(max(hi - lo))
        margin = max(4 * H, span * cfg.padding)
        count = np.ceil((hi - lo + 2.0 * margin) / H).astype(int)
        base = 0.5 * (lo + hi) - 0.5 * count * H
        if cfg.ground is not None:
            base[2] = cfg.ground
            if hi[2] <= base[2]:
                raise ValueError("Entire scene is below ground")
            count[2] = max(int(count[2]), int(np.ceil((hi[2] + margin - base[2]) / H)))
        grid = Grid(base, count * stride, cfg.h)
        levels = [Grid(base, count, H)]
        if cfg.refine:
            pad = max(2 * H, margin * 0.4)
            a, b = levels[0].region(lo - pad, hi + pad)
            levels.append(Grid(base + a * H, 2 * (b - a), cfg.h))
        log.info("Domain %s to %s m, field %s, air %s", grid.lo, grid.hi, grid.shape, [g.shape for g in levels])
        return cls(grid, levels, bounds)


def geometry(g: Grid) -> Geometry:
    geo = Geometry()
    geo.box = g.box
    geo.owner = wp.full(g.size, -1, dtype=int)
    geo.distance = wp.full(g.size, 4.0 * g.h, dtype=float)
    return geo


def matter(n: int, species: int) -> Matter:
    state = Matter()
    state.temperature = wp.empty(n, dtype=wp.float64)
    state.gas = wp.empty(n, dtype=wp.vec4)
    state.tracer = wp.zeros((species, n), dtype=float)
    state.fuel = wp.empty(n, dtype=float)
    state.expansion = wp.empty(n, dtype=float)
    return state
