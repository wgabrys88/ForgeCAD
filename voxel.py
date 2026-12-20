from time import perf_counter

import numpy as np
import warp as wp

from assembly import Assembly, Part
from domain import Bodies, Geometry, Matter, coord, geometry, index, inside, locate, matter, position
from settings import K, Kind, Options, log


@wp.kernel
def transform(rest: wp.array(dtype=wp.vec3), pose: wp.mat44, points: wp.array(dtype=wp.vec3)) -> None:
    i = wp.tid()
    points[i] = wp.transform_point(pose, rest[i])


@wp.kernel
def clear(g: Geometry, start: wp.vec3i) -> None:
    x, y, z = wp.tid()
    i = index(start + wp.vec3i(x, y, z), g.box.n)
    g.distance[i] = 4.0 * g.box.h
    g.owner[i] = -1


@wp.kernel
def raster(g: Geometry, start: wp.vec3i, mesh: wp.uint64, body: int, width: float, reach: float) -> None:
    x, y, z = wp.tid()
    p = start + wp.vec3i(x, y, z)
    i = index(p, g.box.n)
    center = position(g.box, p)
    query = wp.mesh_query_point_sign_winding_number(mesh, center, reach)
    if query.result:
        r = wp.length(center - wp.mesh_eval_position(mesh, query.face, query.u, query.v))
        sdf = r * query.sign
        if width > 0.0:
            sdf = r - width * 0.5
        if sdf < g.distance[i]:
            g.distance[i] = sdf
            if sdf <= 0.0:
                g.owner[i] = body


@wp.kernel
def remap(g: Geometry, old: wp.array(dtype=int), back: wp.array(dtype=wp.mat44), b: Bodies,
          src: Matter, dst: Matter, ambient: float, oxygen: float, first: int) -> None:
    i = wp.tid()
    body = g.owner[i]
    temp = wp.float64(ambient)
    fuel = float(0.0)
    gas = wp.vec4(oxygen, 0.0, 0.0, 0.0)
    expansion = float(0.0)
    if body >= 0:
        temp = wp.float64(b.initial[body][0])
        fuel = b.initial[body][1]
        if first == 0:
            x = wp.transform_point(back[body], position(g.box, coord(i, g.box.n)))
            base = locate(g.box, x)
            best = 4.0 * g.box.h
            for k in range(27):
                p = base + coord(k, wp.vec3i(3)) - wp.vec3i(1)
                if inside(p, g.box.n):
                    j = index(p, g.box.n)
                    if old[j] == body:
                        r = wp.length(position(g.box, p) - x)
                        if r < best:
                            best = r
                            temp = src.temperature[j]
                            fuel = src.fuel[j]
    elif first == 0:
        if old[i] < 0:
            temp = src.temperature[i]
            gas = src.gas[i]
            expansion = src.expansion[i]
    dst.temperature[i] = temp
    dst.fuel[i] = fuel
    dst.gas[i] = gas
    dst.expansion[i] = expansion
    for s in range(src.tracer.shape[0]):
        value = float(0.0)
        if body < 0 and old[i] < 0:
            value = src.tracer[s, i]
        dst.tracer[s, i] = value


def body_data(parts: list[Part]) -> Bodies:
    data = Bodies()
    data.dynamic = wp.array([int(p.mass > 0) for p in parts], dtype=int)
    thermal = [(p.material.density * p.material.cp, p.material.conductivity,
                p.material.emissivity, p.material.pyrolysis_c + K) for p in parts]
    initial = [(p.temperature, p.material.density * p.material.volatiles) for p in parts]
    data.thermal = wp.array(np.array(thermal, np.float32).reshape(-1, 4), dtype=wp.vec4)
    data.initial = wp.array(np.array(initial, np.float32).reshape(-1, 2), dtype=wp.vec2)
    data.center, data.velocity, data.spin, data.impulse, data.moment = (
        wp.zeros(len(parts), dtype=wp.vec3) for _ in range(5))
    return data


class Canvas:
    def __init__(self, cfg: Options, scene: Assembly) -> None:
        self.cfg = cfg
        self.grid = scene.domain.grid
        self.parts = scene.parts
        self.bodies = body_data(scene.parts)
        self.geo = geometry(self.grid)
        self.previous = wp.empty_like(self.geo.owner)
        species = sum(s.kind == Kind.SPECIES for s in cfg.regions)
        self.state, self.scratch = (matter(self.grid.size, species) for _ in range(2))
        self.pose = np.array([p.pose for p in self.parts]).reshape(-1, 4, 4)
        self.extent = np.array([p.extent for p in self.parts]).reshape(-1, 2, 3)
        self.update(True)
        occupied = np.unique(self.geo.owner.numpy())
        for k, part in enumerate(self.parts):
            if k not in occupied:
                raise ValueError(f"{part.obj.name} has no resolved solid voxels at {self.grid.h:g} m")

    def update(self, first: bool = False) -> bool:
        bodies, geo, g = self.bodies, self.geo, self.grid
        poses = np.array([p.pose for p in self.parts]).reshape(-1, 4, 4)
        if self.parts:
            bodies.center.assign(np.ascontiguousarray(poses[:, :3, 3], np.float32))
            bodies.velocity.assign(np.array([p.velocity for p in self.parts], np.float32))
            bodies.spin.assign(np.array([p.spin for p in self.parts], np.float32))
        changed = np.flatnonzero(np.any(poses != self.pose, axis=(1, 2)))
        if not first and not len(changed):
            return False
        wp.synchronize_device()
        start = perf_counter()
        wp.copy(self.previous, geo.owner)
        pad = 4 * g.h + self.cfg.shell / 2
        extents = np.array([p.extent for p in self.parts]).reshape(-1, 2, 3)
        if first:
            low, high = g.lo, g.hi
        else:
            for k in changed:
                part = self.parts[k]
                wp.launch(transform, len(part.rest), [part.rest, wp.mat44(*part.pose.ravel().tolist()), part.mesh.points])
                part.mesh.refit()
            dirty = np.vstack((self.extent[changed], extents[changed]))
            low, high = dirty[:, 0].min(0) - pad, dirty[:, 1].max(0) + pad
            a, z = g.region(low, high)
            wp.launch(clear, tuple((z - a).tolist()), [geo, wp.vec3i(*a.tolist())])
        for k, part in enumerate(self.parts):
            lo, hi = extents[k]
            a, z = g.region(np.maximum(low, lo - pad), np.minimum(high, hi + pad))
            if np.all(z > a):
                reach = float(np.linalg.norm(hi - lo) + 2 * pad)
                wp.launch(raster, tuple((z - a).tolist()), [geo, wp.vec3i(*a.tolist()), part.mesh.id, k,
                                                           self.cfg.shell, reach])
        back = wp.array(self.pose @ np.linalg.inv(poses), dtype=wp.mat44)
        wp.launch(remap, g.size, [geo, self.previous, back, bodies, self.state, self.scratch,
                                  self.cfg.ambient, self.cfg.air["oxygen"], int(first)])
        self.state, self.scratch = self.scratch, self.state
        self.pose, self.extent = poses, extents
        wp.synchronize_device()
        log.info("Voxelization and material transport %.2f ms", 1000 * (perf_counter() - start))
        return True
