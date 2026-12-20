import numpy as np
import warp as wp
import warp.optim.linear as linear

from assembly import Assembly
from boiling import Water, fraction, quench, water_fields
from domain import Bodies, CORNERS, DIRECTIONS, Geometry, UNITS, coord, index, inside, position, react, wall
from lattice import Air, sample
from settings import G, Kind, Options
from voxel import Canvas

STENCIL = tuple(wp.vec3i(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)
                if x or y or z)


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
def displace(g: Geometry, w: Water) -> None:
    if wp.tid() != 0:
        return
    limit = wp.max(g.box.n[0], wp.max(g.box.n[1], g.box.n[2]))
    for i in range(g.box.n[0] * g.box.n[1] * g.box.n[2]):
        if g.owner[i] < 0 or w.units[i] == 0:
            continue
        p = coord(i, g.box.n)
        for r in range(1, limit):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    for dz in range(-r, r + 1):
                        if wp.max(wp.abs(dx), wp.max(wp.abs(dy), wp.abs(dz))) != r:
                            continue
                        q = p + wp.vec3i(dx, dy, dz)
                        if inside(q, g.box.n):
                            j = index(q, g.box.n)
                            if g.owner[j] < 0 and w.units[j] < UNITS:
                                transfer(w, i, j, w.units[i])
                                if w.units[i] == 0:
                                    break
                    if w.units[i] == 0:
                        break
                if w.units[i] == 0:
                    break
            if w.units[i] == 0:
                break


@wp.kernel
def untrap(g: Geometry, w: Water) -> None:
    i = wp.tid()
    if g.owner[i] < 0 or w.units[i] == 0:
        return
    p = coord(i, g.box.n)
    best = i
    best_room = int(0)
    for k in range(26):
        q = p + wp.static(STENCIL[k])
        if inside(q, g.box.n):
            j = index(q, g.box.n)
            if g.owner[j] < 0:
                room = UNITS - w.units[j]
                if room > best_room:
                    best_room = room
                    best = j
    if best != i:
        transfer(w, i, best, w.units[i])


def hydrostatic(g: Geometry, w: Water, pressure: wp.array(dtype=float)) -> None:
    shape = tuple(int(v) for v in g.box.n)
    units = w.units.numpy().reshape(shape)
    owner = g.owner.numpy().reshape(shape)
    wet = units > UNITS // 2
    surface = np.full(shape[:2], -1, np.int32)
    for z in range(shape[2]):
        open_above = np.ones(shape[:2], bool) if z + 1 == shape[2] else ~wet[:, :, z + 1] & (owner[:, :, z + 1] < 0)
        surface[wet[:, :, z] & open_above] = z
    covered = np.any(wet, axis=2) & (surface < 0)
    while covered.any():
        near = surface.copy()
        near[1:] = np.maximum(near[1:], surface[:-1])
        near[:-1] = np.maximum(near[:-1], surface[1:])
        near[:, 1:] = np.maximum(near[:, 1:], surface[:, :-1])
        near[:, :-1] = np.maximum(near[:, :-1], surface[:, 1:])
        surface[covered] = near[covered]
        covered = np.any(wet, axis=2) & (surface < 0)
    field = np.zeros(shape, np.float32)
    z = np.arange(shape[2])
    phi = units / UNITS
    theta = np.maximum(phi - 0.5, 0.001) / np.maximum(phi, 0.001)
    top = np.take_along_axis(theta, np.clip(surface, 0, shape[2] - 1)[:, :, None], axis=2)
    depth = (surface[:, :, None] - z) * g.box.h + top * g.box.h
    field[wet] = (w.density * G * depth)[wet]
    pressure.assign(field.ravel())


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


@wp.func
def wet_liquid(g: Geometry, w: Water, i: int) -> bool:
    return g.owner[i] < 0 and w.units[i] > UNITS // 2


@wp.func
def surface_theta(w: Water, i: int) -> float:
    return wp.max(fraction(w, i) - 0.5, 0.001) / wp.max(fraction(w, i), 0.001)


@wp.kernel
def predict(g: Geometry, b: Bodies, a: Air, w: Water, dt: float, velocity: wp.array(dtype=wp.vec3)) -> None:
    i = wp.tid()
    p = coord(i, g.box.n)
    v = advect(g, velocity, p, dt)
    if wet_liquid(g, w, i):
        v[2] -= G * dt
        exposure = 1.0 - fraction(w, i)
        for k in range(6):
            neighbor = p + wp.static(DIRECTIONS[k])
            if inside(neighbor, g.box.n):
                cell = index(neighbor, g.box.n)
                if g.owner[cell] < 0:
                    exposure = wp.max(exposure, 1.0 - fraction(w, cell))
        wind = sample(a, p) - v
        v += wind * (exposure * w.drag * a.density / w.density * wp.length(wind) * dt / g.box.h)
    velocity[i] = v


@wp.kernel
def mac_faces(g: Geometry, b: Bodies, w: Water, velocity: wp.array(dtype=wp.vec3),
              faces: wp.array(dtype=wp.vec3)) -> None:
    i = wp.tid()
    p = coord(i, g.box.n)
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
            else:
                wet_i = wet_liquid(g, w, i)
                wet_j = wet_liquid(g, w, j)
                if wet_i and wet_j:
                    out[axis] = 0.5 * (velocity[i][axis] + velocity[j][axis])
                elif wet_i:
                    out[axis] = velocity[i][axis]
                elif wet_j:
                    out[axis] = velocity[j][axis]
                elif w.units[i] > 0 or w.units[j] > 0:
                    out[axis] = 0.5 * (velocity[i][axis] + velocity[j][axis])
    faces[i] = out


@wp.kernel
def pressure_rhs(g: Geometry, w: Water, dt: float, faces: wp.array(dtype=wp.vec3),
                 rhs: wp.array(dtype=wp.float64), diagonal: wp.array(dtype=wp.float64)) -> None:
    i = wp.tid()
    rhs[i] = wp.float64(0.0)
    diagonal[i] = wp.float64(1.0)
    if not wet_liquid(g, w, i):
        return
    p = coord(i, g.box.n)
    div = float(0.0)
    degree = float(0.0)
    for k in range(6):
        step = wp.static(DIRECTIONS[k])
        q = p + step
        if inside(q, g.box.n):
            j = index(q, g.box.n)
            face = faces[i] if k % 2 == 1 else faces[j]
            div += wp.dot(wp.vec3(step), face)
            if g.owner[j] < 0:
                if wet_liquid(g, w, j):
                    degree += 1.0
                else:
                    degree += 1.0 / surface_theta(w, i)
    if degree > 0.0:
        rhs[i] = wp.float64(-w.density * g.box.h * div / dt)
        diagonal[i] = wp.float64(degree)


@wp.kernel
def pressure_multiply(g: Geometry, w: Water, x: wp.array(dtype=wp.float64),
                      result: wp.array(dtype=wp.float64)) -> None:
    i = wp.tid()
    if not wet_liquid(g, w, i):
        result[i] = x[i]
        return
    p = coord(i, g.box.n)
    total = wp.float64(0.0)
    for k in range(6):
        q = p + wp.static(DIRECTIONS[k])
        if inside(q, g.box.n):
            j = index(q, g.box.n)
            if g.owner[j] < 0:
                if wet_liquid(g, w, j):
                    total += x[i] - x[j]
                else:
                    total += x[i] / wp.float64(surface_theta(w, i))
    result[i] = total


@wp.kernel
def pressure_combine(x: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64), z: wp.array(dtype=wp.float64),
                     alpha: wp.float64, beta: wp.float64, diagonal: wp.array(dtype=wp.float64), scale: int) -> None:
    i = wp.tid()
    v = alpha * x[i]
    if scale != 0:
        v /= diagonal[i]
    if beta != wp.float64(0.0):
        v += beta * y[i]
    z[i] = v


@wp.kernel
def pressure_store(src: wp.array(dtype=wp.float64), dst: wp.array(dtype=float), w: Water, g: Geometry) -> None:
    i = wp.tid()
    dst[i] = float(src[i]) if wet_liquid(g, w, i) else 0.0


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
                    pj = pressure[j]
                    if not wet_liquid(g, w, j):
                        theta = surface_theta(w, i)
                        pj = -(1.0 - theta) / theta * pressure[i]
                    result[k // 2] -= (pj - pressure[i]) * dt / (w.density * h)
        faces[i] = result
    velocity[i] = result


@wp.kernel
def collocate(g: Geometry, b: Bodies, w: Water, faces: wp.array(dtype=wp.vec3),
              velocity: wp.array(dtype=wp.vec3)) -> None:
    i = wp.tid()
    if g.owner[i] >= 0:
        velocity[i] = wp.vec3(0.0)
        return
    p = coord(i, g.box.n)
    h = g.box.h
    v = wp.vec3(0.0)
    for axis in range(3):
        plus = faces[i][axis]
        minus = plus
        q = p - wp.static(DIRECTIONS[2 * axis + 1])
        if inside(q, g.box.n):
            j = index(q, g.box.n)
            if g.owner[j] >= 0:
                x = position(g.box, q) + wp.vec3(wp.static(DIRECTIONS[2 * axis + 1])) * (0.5 * h)
                minus = wall(b, g.owner[j], x)[axis]
            else:
                minus = faces[j][axis]
        v[axis] = 0.5 * (minus + plus)
    if w.units[i] == 0:
        wet_neighbor = int(0)
        for k in range(6):
            nq = p + wp.static(DIRECTIONS[k])
            if inside(nq, g.box.n) and w.units[index(nq, g.box.n)] > 0:
                wet_neighbor = 1
        if wet_neighbor == 0:
            v = wp.vec3(0.0)
    velocity[i] = v


@wp.kernel
def extend(g: Geometry, w: Water, velocity: wp.array(dtype=wp.vec3)) -> None:
    i = wp.tid()
    if g.owner[i] >= 0 or w.units[i] == 0 or wet_liquid(g, w, i):
        return
    p = coord(i, g.box.n)
    total = wp.vec3(0.0)
    weight = float(0.0)
    for k in range(6):
        q = p + wp.static(DIRECTIONS[k])
        if inside(q, g.box.n):
            j = index(q, g.box.n)
            if wet_liquid(g, w, j):
                total += velocity[j]
                weight += 1.0
    if weight > 0.0:
        velocity[i] = total / weight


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
    phi = fraction(w, src)
    left = float(0.0)
    right = float(0.0)
    ps = coord(src, g.box.n)
    back = ps
    back[axis] -= 1
    fwd = ps
    fwd[axis] += 1
    if inside(back, g.box.n):
        left = fraction(w, index(back, g.box.n))
    if inside(fwd, g.box.n):
        right = fraction(w, index(fwd, g.box.n))
    slab0 = 0.0 if left >= right else 1.0 - phi
    slab1 = slab0 + phi
    out0 = 1.0 - courant if v >= 0.0 else 0.0
    out1 = 1.0 if v >= 0.0 else courant
    flux = wp.max(0.0, wp.min(slab1, out1) - wp.max(slab0, out0))
    transfer(w, src, dst, int(flux * float(UNITS)))


class Liquid:
    def __init__(self, cfg: Options, scene: Assembly, canvas: Canvas) -> None:
        self.grid = g = canvas.grid
        self.canvas_geo = canvas.geo
        self.iterations = cfg.liquid["pressure_iterations"]
        self.w = w = water_fields(cfg, g.size)
        self.velocity, self.faces = (wp.zeros(g.size, dtype=wp.vec3) for _ in range(2))
        self.pressure = wp.zeros(g.size, dtype=float)
        self.unknown, self.rhs, self.diag, self.product = (
            wp.zeros(g.size, dtype=wp.float64) for _ in range(4))
        self.A = linear.LinearOperator((g.size, g.size), wp.float64, self.unknown.device, self.multiply)
        self.M = linear.LinearOperator((g.size, g.size), wp.float64, self.unknown.device, self.jacobi)
        self.parity = 0
        boxes = [(s.center - s.radius, s.center + s.radius, 0, cfg.ambient) for s in cfg.regions if s.kind == Kind.WATER]
        for lo, hi, mesh, t in boxes + [(*p.extent, p.mesh.id, p.temperature) for p in scene.pools]:
            wp.launch(fill, g.size, [canvas.geo, w, wp.vec3(*lo.tolist()), wp.vec3(*hi.tolist()), mesh, t])
        self.initial = int(w.units.numpy().sum(dtype=np.int64))
        if self.initial == 0:
            raise ValueError("No liquid cells resolved outside solids")
        hydrostatic(canvas.geo, w, self.pressure)
        self.unknown.assign(self.pressure.numpy().astype(np.float64))
        self.balance()

    def multiply(self, x: wp.array, y: wp.array, z: wp.array, alpha: float, beta: float) -> None:
        wp.launch(pressure_multiply, self.grid.size, [self.canvas_geo, self.w, x, self.product])
        wp.launch(pressure_combine, self.grid.size, [self.product, y, z, alpha, beta, self.diag, 0])

    def jacobi(self, x: wp.array, y: wp.array, z: wp.array, alpha: float, beta: float) -> None:
        wp.launch(pressure_combine, self.grid.size, [x, y, z, alpha, beta, self.diag, 1])

    def move(self, geo: Geometry) -> None:
        wp.launch(displace, 1, [geo, self.w])
        for _ in range(int(self.grid.shape.max())):
            if not np.any(self.w.units.numpy()[geo.owner.numpy() >= 0]):
                break
            wp.launch(untrap, self.grid.size, [geo, self.w])
        if np.any(self.w.units.numpy()[geo.owner.numpy() >= 0]):
            raise ValueError("Movement trapped liquid without free capacity in the 26-cell neighborhood")

    def advance(self, c: Canvas, air: Air, dt: float) -> None:
        n, g, w = self.grid.size, c.geo, self.w
        self.canvas_geo = g
        wp.launch(predict, n, [g, c.bodies, air, w, dt, self.velocity])
        wp.launch(mac_faces, n, [g, c.bodies, w, self.velocity, self.faces])
        wp.launch(pressure_rhs, n, [g, w, dt, self.faces, self.rhs, self.diag])
        linear.cg(self.A, self.rhs, self.unknown, M=self.M, tol=1e-5, atol=1e-4,
                  maxiter=self.iterations, check_every=0, use_graph=False)
        wp.launch(pressure_store, n, [self.unknown, self.pressure, w, g])
        wp.launch(project, n, [g, c.bodies, w, dt, self.faces, self.pressure, self.velocity])
        wp.launch(collocate, n, [g, c.bodies, w, self.faces, self.velocity])
        wp.launch(extend, n, [g, w, self.velocity])
        for k in range(6):
            side = k if self.parity == 0 else 5 - k
            wp.launch(sweep, n, [g, w, self.velocity, side // 2, side % 2, dt])
        self.parity ^= 1
        wp.launch(quench, n, [g, c.bodies, c.state, w, dt])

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
