import numpy as np
import warp as wp

from assembly import Assembly
from boiling import Water, fraction, quench, water_fields
from domain import Bodies, CORNERS, DIRECTIONS, Geometry, UNITS, coord, index, inside, position, react, wall
from lattice import Air, sample
from settings import G, Kind, Options
from voxel import Canvas


@wp.kernel
def fill(g: Geometry, w: Water, lo: wp.vec3, hi: wp.vec3, mesh: wp.uint64, t: float) -> None:
    i = wp.tid()
    if g.owner[i] >= 0:
        return
    x = position(g.box, coord(i, g.box.n))
    share = float(1.0)
    if mesh == wp.uint64(0):
        for k in range(3):
            lower = wp.max(x[k] - 0.5 * g.box.h, lo[k])
            upper = wp.min(x[k] + 0.5 * g.box.h, hi[k])
            share *= wp.clamp((upper - lower) / g.box.h, 0.0, 1.0)
    else:
        for k in range(3):
            if x[k] < lo[k] or x[k] >= hi[k]:
                return
        hit = wp.mesh_query_point_sign_winding_number(mesh, x, wp.length(hi - lo))
        if not hit.result or hit.sign > 0.0:
            return
    amount = int(share * float(UNITS))
    if amount > w.units[i]:
        w.units[i] = amount
        w.energy[i] = wp.float64(w.density * w.cp * fraction(w, i)) * wp.float64(t - w.boil)


@wp.func
def transfer(w: Water, src: int, dst: int, limit: int) -> None:
    amount = wp.min(limit, wp.min(w.units[src], UNITS - w.units[dst]))
    if amount > 0:
        energy = w.energy[src] * (wp.float64(amount) / wp.float64(w.units[src]))
        w.units[src] -= amount
        w.units[dst] += amount
        w.energy[src] -= energy
        w.energy[dst] += energy


@wp.kernel
def displace(g: Geometry, w: Water, axis: int, step: wp.vec3i) -> None:
    line = wp.vec3i(g.box.n[0], g.box.n[1], g.box.n[2])
    line[axis] = 1
    p = coord(wp.tid(), line)
    for k in range(g.box.n[axis]):
        p[axis] = k
        i = index(p, g.box.n)
        if g.owner[i] < 0 or w.units[i] == 0:
            continue
        q = p + step
        while inside(q, g.box.n):
            j = index(q, g.box.n)
            if g.owner[j] < 0:
                transfer(w, i, j, w.units[i])
                if w.units[i] == 0:
                    break
            elif g.owner[j] != g.owner[i]:
                break
            q += step


@wp.kernel
def hydrostatic(g: Geometry, w: Water, pressure: wp.array(dtype=float)) -> None:
    x, y = wp.tid()
    depth = float(0.0)
    for k in range(g.box.n[2]):
        i = index(wp.vec3i(x, y, g.box.n[2] - 1 - k), g.box.n)
        if w.units[i] > 0:
            layer = fraction(w, i) * g.box.h
            pressure[i] = w.density * G * (depth + 0.5 * layer)
            depth += layer
        elif g.owner[i] < 0:
            depth = 0.0


@wp.func
def advect(g: Geometry, velocity: wp.array(dtype=wp.vec3), p: wp.vec3i, dt: float) -> wp.vec3:
    back = wp.vec3(p) - velocity[index(p, g.box.n)] * (dt / g.box.h)
    base = wp.vec3i(int(wp.floor(back[0])), int(wp.floor(back[1])), int(wp.floor(back[2])))
    delta = back - wp.vec3(base)
    result = wp.vec3(0.0)
    for k in range(8):
        offset = wp.static(CORNERS[k])
        q = base + offset
        if inside(q, g.box.n):
            weight = float(1.0)
            for axis in range(3):
                if offset[axis] == 1:
                    weight *= delta[axis]
                else:
                    weight *= 1.0 - delta[axis]
            result += velocity[index(q, g.box.n)] * weight
    return result


@wp.kernel
def predict(g: Geometry, b: Bodies, a: Air, w: Water, dt: float, velocity: wp.array(dtype=wp.vec3),
            faces: wp.array(dtype=wp.vec3)) -> None:
    i = wp.tid()
    p = coord(i, g.box.n)
    v = advect(g, velocity, p, dt)
    v[2] -= G * dt
    if w.units[i] > 0:
        exposure = 1.0 - fraction(w, i)
        for k in range(6):
            neighbor = p + wp.static(DIRECTIONS[k])
            if inside(neighbor, g.box.n):
                cell = index(neighbor, g.box.n)
                if g.owner[cell] < 0:
                    exposure = wp.max(exposure, 1.0 - fraction(w, cell))
        wind = sample(a, p) - v
        v += wind * (exposure * w.drag * a.density / w.density * wp.length(wind) * dt / g.box.h)
    out = wp.vec3(0.0)
    for axis in range(3):
        step = wp.static(DIRECTIONS[2 * axis + 1])
        q = p + step
        if inside(q, g.box.n):
            j = index(q, g.box.n)
            body = wp.max(g.owner[i], g.owner[j])
            if body >= 0:
                x = position(g.box, p) + wp.vec3(step) * (0.5 * g.box.h)
                out[axis] = wall(b, body, x)[axis]
            elif w.units[i] > 0 or w.units[j] > 0:
                out[axis] = v[axis]
    faces[i] = out


@wp.kernel
def poisson(g: Geometry, w: Water, dt: float, faces: wp.array(dtype=wp.vec3), src: wp.array(dtype=float),
            dst: wp.array(dtype=float)) -> None:
    i = wp.tid()
    dst[i] = 0.0
    if w.units[i] == 0:
        return
    p = coord(i, g.box.n)
    total = float(0.0)
    div = float(0.0)
    degree = float(0.0)
    for k in range(6):
        step = wp.static(DIRECTIONS[k])
        q = p + step
        if inside(q, g.box.n):
            j = index(q, g.box.n)
            if g.owner[j] < 0:
                degree += 1.0
                if w.units[j] > 0:
                    total += src[j]
            face = faces[i] if k % 2 == 1 else faces[j]
            div += wp.dot(wp.vec3(step), face)
    if degree > 0.0:
        pressure = (total - w.density * g.box.h * div / dt) / degree
        dst[i] = wp.lerp(src[i], wp.max(0.0, pressure), 0.8)


@wp.kernel
def project(g: Geometry, b: Bodies, w: Water, dt: float, faces: wp.array(dtype=wp.vec3),
            pressure: wp.array(dtype=float), velocity: wp.array(dtype=wp.vec3)) -> None:
    i = wp.tid()
    p = coord(i, g.box.n)
    h = g.box.h
    result = faces[i]
    if g.owner[i] < 0:
        for k in range(6):
            step = wp.static(DIRECTIONS[k])
            q = p + step
            if inside(q, g.box.n):
                j = index(q, g.box.n)
                body = g.owner[j]
                if body >= 0 and w.units[i] > 0:
                    normal = wp.vec3(step)
                    point = position(g.box, p) + normal * (0.5 * h)
                    stress = wp.max(0.0, pressure[i] - normal[2] * 0.5 * h * w.density * G)
                    react(b, body, point, normal * (stress * h * h * dt * fraction(w, i)))
                elif body < 0 and k % 2 == 1:
                    result[k // 2] -= (pressure[j] - pressure[i]) * dt / (w.density * h)
    velocity[i] = result


@wp.kernel
def sweep(g: Geometry, w: Water, velocity: wp.array(dtype=wp.vec3), axis: int, phase: int, dt: float) -> None:
    i = wp.tid()
    p = coord(i, g.box.n)
    if p[axis] % 2 != phase or g.owner[i] >= 0:
        return
    q = p
    q[axis] += 1
    if not inside(q, g.box.n):
        return
    j = index(q, g.box.n)
    if g.owner[j] >= 0:
        return
    v = velocity[i][axis]
    src = i if v >= 0.0 else j
    dst = j if v >= 0.0 else i
    courant = wp.min(1.0, wp.abs(v) * dt / g.box.h)
    transfer(w, src, dst, int(courant * float(w.units[src])))


class Liquid:
    def __init__(self, cfg: Options, scene: Assembly, canvas: Canvas) -> None:
        self.grid = g = canvas.grid
        self.iterations = cfg.liquid["pressure_iterations"]
        self.w = w = water_fields(cfg, g.size)
        self.velocity, self.faces = (wp.zeros(g.size, dtype=wp.vec3) for _ in range(2))
        self.pressure, self.work = (wp.zeros(g.size, dtype=float) for _ in range(2))
        self.parity = 0
        boxes = [(s.center - s.radius, s.center + s.radius, 0, cfg.ambient) for s in cfg.regions if s.kind == Kind.WATER]
        for lo, hi, mesh, t in boxes + [(*p.extent, p.mesh.id, p.temperature) for p in scene.pools]:
            wp.launch(fill, g.size, [canvas.geo, w, wp.vec3(*lo.tolist()), wp.vec3(*hi.tolist()), mesh, t])
        self.initial = int(w.units.numpy().sum(dtype=np.int64))
        if self.initial == 0:
            raise ValueError("No liquid cells resolved outside solids")
        wp.launch(hydrostatic, tuple(g.shape[:2].tolist()), [canvas.geo, w, self.pressure])
        self.balance()

    def move(self, geo: Geometry) -> None:
        for k in (5, 0, 1, 2, 3, 4):
            axis = k // 2
            count = self.grid.size // int(self.grid.shape[axis])
            wp.launch(displace, count, [geo, self.w, axis, DIRECTIONS[k]])
        if np.any(self.w.units.numpy()[geo.owner.numpy() >= 0]):
            raise ValueError("Movement trapped liquid without free capacity along a grid axis")

    def advance(self, c: Canvas, air: Air, dt: float) -> None:
        n, g, w = self.grid.size, c.geo, self.w
        wp.launch(predict, n, [g, c.bodies, air, w, dt, self.velocity, self.faces])
        for _ in range(self.iterations):
            wp.launch(poisson, n, [g, w, dt, self.faces, self.pressure, self.work])
            self.pressure, self.work = self.work, self.pressure
        wp.launch(project, n, [g, c.bodies, w, dt, self.faces, self.pressure, self.velocity])
        for k in range(6):
            side = k if self.parity == 0 else 5 - k
            wp.launch(sweep, n, [g, w, self.velocity, side // 2, side % 2, dt])
        self.parity ^= 1
        for direction in DIRECTIONS:
            wp.launch(quench, n, [g, c.bodies, c.state, w, direction, dt])

    def balance(self) -> None:
        cells = self.w.units.numpy()
        liquid = int(cells.sum(dtype=np.int64))
        vapor = int(self.w.evaporated.numpy().sum(dtype=np.int64))
        drift = (liquid + vapor - self.initial) / self.initial
        if drift or cells.min() < 0 or cells.max() > UNITS:
            raise ArithmeticError(f"VOF drift {drift}, range {cells.min()} to {cells.max()}")
        scale = self.grid.h ** 3 / UNITS
        print(f"Liquid {liquid * scale:.9g} m3, steam {vapor * scale * self.w.density:.9g} kg, "
              f"phi [{cells.min() / UNITS:g}, {cells.max() / UNITS:g}], relative drift {drift:g}")
