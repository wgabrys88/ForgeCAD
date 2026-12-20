import numpy as np
import warp as wp

from domain import Bodies, Box, CORNERS, Geometry, Grid, Matter, Sources, UNITS, coord, index, inside, pack, position, react, vector, wall
from settings import CFL, G, Options
from voxel import Canvas

AXES = tuple(wp.vec3i(*e) for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0),
                                   (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1)))
WEIGHTS = (1.0 / 18,) * 3 + (1.0 / 36,) * 6
Populations = wp.types.vector(length=19, dtype=wp.float32)


@wp.struct
class Level:
    box: Box
    offset: wp.vec3i
    stride: int
    phase: int
    speed: float
    f: wp.array(dtype=wp.float16)
    flow: wp.array(dtype=wp.vec4)


@wp.struct
class Air:
    outer: Level
    inner: Level
    wind: wp.vec3
    walls: int
    ambient: float
    density: float
    viscosity: float
    water: wp.array(dtype=int)
    current: wp.array(dtype=wp.vec3)


@wp.func
def wet(a: Air, g: Geometry, site: wp.vec3i, stride: int) -> bool:
    if a.water.shape[0] == 0:
        return False
    for x in range(stride):
        for y in range(stride):
            for z in range(stride):
                q = site + wp.vec3i(x, y, z)
                if inside(q, g.box.n) and a.water[index(q, g.box.n)] > UNITS // 2:
                    return True
    return False


@wp.func
def sample(a: Air, p: wp.vec3i) -> wp.vec3:
    q = p - a.inner.offset
    if inside(q, a.inner.box.n):
        return vector(a.inner.flow[index(q, a.inner.box.n)]) * a.inner.speed
    parent = wp.vec3i(p[0] // 2, p[1] // 2, p[2] // 2)
    if inside(parent, a.outer.box.n):
        return vector(a.outer.flow[index(parent, a.outer.box.n)]) * a.outer.speed
    return a.wind


@wp.func
def equilibrium(e: wp.vec3, w: float, state: wp.vec4) -> float:
    v = vector(state)
    u = wp.dot(v, e)
    return w * (state[3] + (1.0 + state[3]) * (3.0 * u + 4.5 * u * u - 1.5 * wp.dot(v, v)))


@wp.func
def slot(l: Level, p: wp.vec3i, axis: wp.vec3i, pair: int, side: int) -> int:
    anchor = p - axis * side + wp.vec3i(1)
    pitch = (l.f.shape[0] - l.flow.shape[0]) // 18
    return l.flow.shape[0] + (2 * pair + (side ^ l.phase)) * pitch + index(anchor, l.box.n + wp.vec3i(2))


@wp.func
def encode(value: float) -> wp.float16:
    return wp.float16(value * 32768.0)


@wp.func
def decode(value: wp.float16) -> float:
    return float(value) * (1.0 / 32768.0)


@wp.func
def seed(l: Level, p: wp.vec3i, v: wp.vec4) -> None:
    i = index(p, l.box.n)
    l.flow[i] = v
    l.f[i] = encode(equilibrium(wp.vec3(0.0), 1.0 / 3.0, v))
    for k in range(9):
        axis = wp.static(AXES[k])
        for side in range(2):
            e = wp.vec3(axis) * float(1 - 2 * side)
            l.f[slot(l, p, axis, k, side)] = encode(equilibrium(e, wp.static(WEIGHTS[k]), v))


@wp.kernel
def initialize(l: Level, a: Air, g: Geometry, old: wp.array(dtype=int), first: int) -> None:
    p = coord(wp.tid(), l.box.n)
    i = index(l.offset + p * l.stride, g.box.n)
    if first != 0 or old[i] != g.owner[i]:
        velocity = a.wind / l.speed
        if g.owner[i] >= 0:
            velocity = wp.vec3(0.0)
        elif wet(a, g, l.offset + p * l.stride, l.stride):
            velocity = a.current[i] / l.speed
        seed(l, p, pack(velocity, 0.0))


@wp.func
def incoming(l: Level, a: Air, g: Geometry, b: Bodies, history: wp.array(dtype=wp.vec4), p: wp.vec3i,
             axis: wp.vec3i, k: int, side: int, w: float, blend: float, nested: int) -> None:
    step = axis * (1 - 2 * side)
    e = wp.vec3(step)
    next_cell = p + step
    site = l.offset + p * l.stride
    other = site + step * l.stride
    outgoing = slot(l, p, axis, k, side)
    dest = outgoing + (1 - 2 * (side ^ l.phase)) * ((l.f.shape[0] - l.flow.shape[0]) // 18)
    value = decode(l.f[outgoing])
    if not inside(other, g.box.n):
        closed = int(0)
        normal = wp.vec3(0.0)
        for j in range(3):
            if other[j] < 0:
                normal[j] = -1.0
                closed = closed | (a.walls & (1 << (2 * j)))
            elif other[j] >= g.box.n[j]:
                normal[j] = 1.0
                closed = closed | (a.walls & (2 << (2 * j)))
        if closed == 0:
            u = vector(l.flow[index(p, l.box.n)])
            if wp.dot(a.wind, normal) < 0.0:
                u = a.wind / l.speed
            speed = wp.length(u)
            if speed > CFL:
                u = u * (CFL / speed)
            value = equilibrium(-e, w, pack(u, 0.0))
    else:
        j2 = index(other, g.box.n)
        body = g.owner[j2]
        obstacle = wet(a, g, other, l.stride)
        if body >= 0:
            dist = g.distance[index(site, g.box.n)]
            fraction = wp.clamp(dist / (dist - g.distance[j2]), 0.001, 1.0)
            hit = position(l.box, p) + e * (l.box.h * fraction)
            motion = wp.dot(wall(b, body, hit), e) / l.speed
            f0 = value
            if fraction < 0.5:
                upstream = p - step
                if inside(upstream, l.box.n):
                    near = index(site - step * l.stride, g.box.n)
                    if g.owner[near] < 0:
                        neighbor = decode(l.f[slot(l, upstream, axis, k, side)])
                        value = wp.lerp(neighbor, value, 2.0 * fraction)
                value -= 6.0 * w * motion
            else:
                reverse = decode(l.f[slot(l, p, axis, k, 1 - side)])
                value = (value + (2.0 * fraction - 1.0) * reverse - 6.0 * w * motion) / (2.0 * fraction)
            if nested != 0 or l.stride == 1 or not inside(site - a.inner.offset, a.inner.box.n):
                h = l.box.h
                react(b, body, hit, e * ((value + f0) * a.density * h * h * h * l.speed))
        elif obstacle:
            reverse = decode(l.f[slot(l, p, axis, k, 1 - side)])
            motion = wp.dot(a.current[j2], e) / l.speed
            value = 0.5 * (value + reverse) - 6.0 * w * motion
        elif not inside(next_cell, l.box.n):
            parent = wp.vec3i(other[0] // 2, other[1] // 2, other[2] // 2)
            if inside(parent, a.outer.box.n):
                t = index(parent, a.outer.box.n)
                value = equilibrium(-e, w, wp.lerp(history[t], a.outer.flow[t], blend))
        else:
            return
    l.f[dest] = encode(value)


@wp.kernel
def links(l: Level, a: Air, g: Geometry, b: Bodies, history: wp.array(dtype=wp.vec4),
          blend: float, nested: int) -> None:
    p = coord(wp.tid(), l.box.n)
    site = l.offset + p * l.stride
    i = index(site, g.box.n)
    if g.owner[i] >= 0:
        return
    if wet(a, g, site, l.stride):
        return
    if g.distance[i] > 1.42 * l.box.h and inside(p - wp.vec3i(1), l.box.n - wp.vec3i(2)):
        near_water = int(0)
        if a.water.shape[0] > 0:
            for k in range(9):
                axis = wp.static(AXES[k])
                for side in range(2):
                    if wet(a, g, site + axis * (1 - 2 * side) * l.stride, l.stride):
                        near_water = 1
        if near_water == 0:
            return
    for k in range(9):
        for side in range(2):
            incoming(l, a, g, b, history, p, wp.static(AXES[k]), k, side, wp.static(WEIGHTS[k]), blend, nested)


@wp.kernel
def collide(l: Level, a: Air, g: Geometry, m: Matter, sources: Sources) -> None:
    i = wp.tid()
    p = coord(i, l.box.n)
    j = index(l.offset + p * l.stride, g.box.n)
    if g.owner[j] >= 0:
        return
    site = l.offset + p * l.stride
    if wet(a, g, site, l.stride):
        seed(l, p, pack(a.current[j] / l.speed, 0.0))
        return
    pop = Populations()
    pop[0] = decode(l.f[i])
    dr = pop[0]
    momentum = wp.vec3(0.0)
    for k in range(9):
        axis = wp.static(AXES[k])
        plus = decode(l.f[slot(l, p, axis, k, 1)])
        minus = decode(l.f[slot(l, p, axis, k, 0)])
        pop[2 * k + 1] = plus
        pop[2 * k + 2] = minus
        dr += plus + minus
        momentum += wp.vec3(axis) * (plus - minus)
    dt = l.box.h / l.speed
    u = momentum / (1.0 + dr)
    prior = pack(u, dr)
    steam = wp.clamp(m.gas[j][3] / a.density, 0.0, 1.0)
    relative_density = a.ambient / (float(m.temperature[j]) * (1.0 + 0.608 * steam))
    u[2] += G * (1.0 - relative_density) * dt / l.speed
    dr += wp.clamp(m.expansion[j] * dt, -0.02, 0.02)
    s = sources.index[j]
    if s >= 0:
        jet = sources.jet[s]
        port = sources.outlet[s]
        drag = sources.porous[s]
        if jet[3] > 0.0:
            u = vector(jet) / l.speed
        if wp.dot(vector(port), vector(port)) > 0.0:
            dr = 3.0 * port[3] / (a.density * l.speed * l.speed)
        u /= 1.0 + dt * (drag[0] + drag[1] * wp.length(u) * l.speed)
    v = pack(u, dr)
    l.flow[i] = v
    tau = 0.5 + 3.0 * a.viscosity * dt / (l.box.h * l.box.h)
    pi = wp.mat33(0.0)
    pop[0] -= equilibrium(wp.vec3(0.0), 1.0 / 3.0, prior)
    for k in range(9):
        direction = wp.vec3(wp.static(AXES[k]))
        for side in range(2):
            q = 2 * k + 1 + side
            e = direction * float(1 - 2 * side)
            pop[q] -= equilibrium(e, wp.static(WEIGHTS[k]), prior)
            pi += wp.outer(e, e) * pop[q]
    tau = 0.5 * (tau + wp.sqrt(tau * tau + 1.8 * wp.sqrt(wp.ddot(pi, pi))))
    relax = 1.0 - 1.0 / tau
    l.f[i] = encode(equilibrium(wp.vec3(0.0), 1.0 / 3.0, v) + relax * pop[0])
    for k in range(9):
        direction2 = wp.static(AXES[k])
        for side in range(2):
            q2 = 2 * k + 1 + side
            e = wp.vec3(direction2) * float(1 - 2 * side)
            l.f[slot(l, p, direction2, k, side)] = encode(equilibrium(e, wp.static(WEIGHTS[k]), v) + relax * pop[q2])


@wp.kernel
def restrict_air(parent: Level, child: Level, shape: wp.vec3i) -> None:
    p = coord(wp.tid(), shape)
    total = wp.vec4(0.0)
    for k in range(8):
        total += child.flow[index(2 * p + wp.static(CORNERS[k]), child.box.n)]
    q = child.offset + 2 * p
    seed(parent, wp.vec3i(q[0] // 2, q[1] // 2, q[2] // 2), total * 0.125)


@wp.kernel
def retime(l: Level, ratio: float) -> None:
    i = wp.tid()
    state = l.flow[i]
    seed(l, coord(i, l.box.n), pack(vector(state) * ratio, state[3] * ratio * ratio))


class Wind:
    def __init__(self, cfg: Options, levels: list[Grid], canvas: Canvas, speed: float) -> None:
        self.air = a = Air()
        self.levels = []
        for grid in levels:
            l = Level()
            l.box, l.speed = grid.box, speed
            l.offset = wp.vec3i(*np.rint((grid.lo - canvas.grid.lo) / canvas.grid.h).astype(int).tolist())
            l.stride, l.phase = round(grid.h / canvas.grid.h), 0
            l.f = wp.empty(grid.size + 18 * int((grid.shape + 2).prod()), dtype=wp.float16)
            l.flow = wp.empty(grid.size, dtype=wp.vec4)
            self.levels.append(l)
        a.outer, a.inner = self.levels[0], self.levels[-1]
        a.wind, a.walls = wp.vec3(*cfg.wind.tolist()), cfg.walls
        a.ambient, a.density, a.viscosity = cfg.ambient, cfg.air["density"], cfg.air["viscosity"]
        a.water = wp.empty(0, dtype=int)
        a.current = wp.zeros(1, dtype=wp.vec3)
        self.history = wp.empty_like(a.outer.flow)
        self.cover = levels[-1].shape // 2
        self.refresh(canvas, True)

    def configure(self, wind: np.ndarray, speed: float) -> None:
        self.air.wind = wp.vec3(*wind.tolist())
        for l in self.levels:
            if l.speed != speed:
                wp.launch(retime, len(l.flow), [l, l.speed / speed])
                l.speed = speed
        self.air.outer, self.air.inner = self.levels[0], self.levels[-1]

    def refresh(self, canvas: Canvas, first: bool = False) -> None:
        for l in self.levels:
            wp.launch(initialize, len(l.flow), [l, self.air, canvas.geo, canvas.previous, int(first)])

    def step(self, canvas: Canvas, sources: Sources, sub: int) -> None:
        if sub == 0 and len(self.levels) == 2:
            wp.copy(self.history, self.air.outer.flow)
        for level in range(sub, len(self.levels)):
            l = self.levels[level]
            wp.launch(links, len(l.flow), [l, self.air, canvas.geo, canvas.bodies, self.history, sub * 0.5, level])
            l.phase ^= 1
            wp.launch(collide, len(l.flow), [l, self.air, canvas.geo, canvas.state, sources])
        if sub == 1:
            wp.launch(restrict_air, int(self.cover.prod()), [*self.levels, wp.vec3i(*self.cover.tolist())])
