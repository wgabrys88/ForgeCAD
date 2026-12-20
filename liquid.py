import numpy as np
import warp as wp
import warp.optim.linear as linear

from assembly import Assembly
from boiling import Water, fraction, quench, water_fields
from domain import Bodies, CORNERS, DIRECTIONS, Geometry, UNITS, coord, index, inside, locate, position, react, wall
from lattice import Air, sample
from settings import G, Kind, Options, log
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


@wp.func
def portion(amount: int, weight: int, total: int) -> int:
    return int(wp.int64(amount) * wp.int64(weight) // wp.int64(total))


@wp.kernel
def displace(g: Geometry, w: Water, hold: wp.array(dtype=int), claim: wp.array(dtype=int)) -> None:
    if wp.tid() != 0:
        return
    n = g.box.n
    size = n[0] * n[1] * n[2]
    for i in range(size):
        hold[i] = w.units[i]
        claim[i] = 0
    for i in range(size):
        if g.owner[i] < 0 or hold[i] == 0:
            continue
        p = coord(i, n)
        top = int(-1)
        room = int(0)
        for k in range(26):
            q = p + wp.static(STENCIL[k])
            if inside(q, n):
                j = index(q, n)
                if g.owner[j] < 0 and hold[j] < UNITS and q[2] > top:
                    top = q[2]
        if top < 0:
            continue
        for k in range(26):
            q = p + wp.static(STENCIL[k])
            if inside(q, n) and q[2] == top:
                j = index(q, n)
                if g.owner[j] < 0 and hold[j] < UNITS:
                    room += UNITS - hold[j]
        give = wp.min(hold[i], room)
        for k in range(26):
            q = p + wp.static(STENCIL[k])
            if inside(q, n) and q[2] == top:
                j = index(q, n)
                if g.owner[j] < 0 and hold[j] < UNITS:
                    claim[j] += portion(give, UNITS - hold[j], room)
    for i in range(size):
        if g.owner[i] < 0 or hold[i] == 0:
            continue
        p = coord(i, n)
        top = int(-1)
        room = int(0)
        for k in range(26):
            q = p + wp.static(STENCIL[k])
            if inside(q, n):
                j = index(q, n)
                if g.owner[j] < 0 and hold[j] < UNITS and q[2] > top:
                    top = q[2]
        if top < 0:
            continue
        for k in range(26):
            q = p + wp.static(STENCIL[k])
            if inside(q, n) and q[2] == top:
                j = index(q, n)
                if g.owner[j] < 0 and hold[j] < UNITS:
                    room += UNITS - hold[j]
        give = wp.min(hold[i], room)
        for k in range(26):
            q = p + wp.static(STENCIL[k])
            if inside(q, n) and q[2] == top:
                j = index(q, n)
                if g.owner[j] < 0 and hold[j] < UNITS:
                    offer = portion(give, UNITS - hold[j], room)
                    space = UNITS - hold[j]
                    if claim[j] > space:
                        offer = portion(offer, space, claim[j])
                    transfer(w, i, j, offer)


@wp.kernel
def untrap(g: Geometry, w: Water) -> None:
    if wp.tid() != 0:
        return
    n = g.box.n
    for i in range(n[0] * n[1] * n[2]):
        if g.owner[i] < 0 or w.units[i] == 0:
            continue
        p = coord(i, n)
        room = int(0)
        for k in range(26):
            q = p + wp.static(STENCIL[k])
            if inside(q, n):
                j = index(q, n)
                if g.owner[j] < 0 and w.units[j] < UNITS:
                    room += UNITS - w.units[j]
        if room == 0:
            continue
        give = wp.min(w.units[i], room)
        left = give
        for k in range(26):
            q = p + wp.static(STENCIL[k])
            if inside(q, n):
                j = index(q, n)
                if g.owner[j] < 0 and w.units[j] < UNITS:
                    offer = portion(give, UNITS - w.units[j], room)
                    transfer(w, i, j, offer)
                    left -= offer
        for k in range(26):
            if left == 0:
                break
            q = p + wp.static(STENCIL[k])
            if inside(q, n):
                j = index(q, n)
                if g.owner[j] < 0 and w.units[j] < UNITS:
                    before = w.units[i]
                    transfer(w, i, j, left)
                    left -= before - w.units[i]


@wp.kernel
def refill(g: Geometry, previous: wp.array(dtype=int), w: Water, hold: wp.array(dtype=int),
           claim: wp.array(dtype=int)) -> None:
    if wp.tid() != 0:
        return
    n = g.box.n
    size = n[0] * n[1] * n[2]
    progress = int(1)
    while progress != 0:
        progress = int(0)
        for i in range(size):
            hold[i] = w.units[i]
            claim[i] = 0
        for i in range(size):
            if g.owner[i] >= 0 or previous[i] < 0 or hold[i] == UNITS:
                continue
            p = coord(i, n)
            room = UNITS - hold[i]
            available = int(0)
            for k in range(26):
                q = p + wp.static(STENCIL[k])
                if inside(q, n) and q[2] >= p[2]:
                    j = index(q, n)
                    if previous[j] < 0 and g.owner[j] < 0 and hold[j] > 0:
                        available += hold[j]
            if available == 0:
                for k in range(26):
                    q = p + wp.static(STENCIL[k])
                    if inside(q, n):
                        j = index(q, n)
                        if previous[j] >= 0 and g.owner[j] < 0 and hold[j] > hold[i]:
                            available += hold[j]
            if available == 0:
                for k in range(26):
                    q = p + wp.static(STENCIL[k])
                    if inside(q, n) and q[2] < p[2]:
                        j = index(q, n)
                        if previous[j] < 0 and g.owner[j] < 0 and hold[j] > 0:
                            available += hold[j]
            if available == 0:
                continue
            take = wp.min(room, available)
            opened = int(0)
            for k in range(26):
                q = p + wp.static(STENCIL[k])
                if inside(q, n) and q[2] >= p[2]:
                    j = index(q, n)
                    if previous[j] < 0 and g.owner[j] < 0 and hold[j] > 0:
                        opened = 1
            for k in range(26):
                q = p + wp.static(STENCIL[k])
                if inside(q, n):
                    j = index(q, n)
                    donor = int(0)
                    if opened != 0 and q[2] >= p[2] and previous[j] < 0 and g.owner[j] < 0 and hold[j] > 0:
                        donor = 1
                    elif opened == 0 and previous[j] >= 0 and g.owner[j] < 0 and hold[j] > hold[i]:
                        donor = 1
                    elif opened == 0 and q[2] < p[2] and previous[j] < 0 and g.owner[j] < 0 and hold[j] > 0:
                        below = int(1)
                        for m in range(26):
                            r = p + wp.static(STENCIL[m])
                            if inside(r, n):
                                s = index(r, n)
                                if previous[s] >= 0 and g.owner[s] < 0 and hold[s] > hold[i]:
                                    below = 0
                        if below != 0:
                            donor = 1
                    if donor != 0:
                        claim[j] += portion(take, hold[j], available)
        for i in range(size):
            if g.owner[i] >= 0 or previous[i] < 0 or w.units[i] == UNITS:
                continue
            p = coord(i, n)
            room = UNITS - hold[i]
            available = int(0)
            opened = int(0)
            cascade = int(0)
            for k in range(26):
                q = p + wp.static(STENCIL[k])
                if inside(q, n) and q[2] >= p[2]:
                    j = index(q, n)
                    if previous[j] < 0 and g.owner[j] < 0 and hold[j] > 0:
                        available += hold[j]
                        opened = 1
            if opened == 0:
                for k in range(26):
                    q = p + wp.static(STENCIL[k])
                    if inside(q, n):
                        j = index(q, n)
                        if previous[j] >= 0 and g.owner[j] < 0 and hold[j] > hold[i]:
                            available += hold[j]
                            cascade = 1
            if opened == 0 and cascade == 0:
                for k in range(26):
                    q = p + wp.static(STENCIL[k])
                    if inside(q, n) and q[2] < p[2]:
                        j = index(q, n)
                        if previous[j] < 0 and g.owner[j] < 0 and hold[j] > 0:
                            available += hold[j]
            if available == 0:
                continue
            take = wp.min(room, available)
            for k in range(26):
                q = p + wp.static(STENCIL[k])
                if inside(q, n):
                    j = index(q, n)
                    donor = int(0)
                    if opened != 0 and q[2] >= p[2] and previous[j] < 0 and g.owner[j] < 0 and hold[j] > 0:
                        donor = 1
                    elif opened == 0 and cascade != 0 and previous[j] >= 0 and g.owner[j] < 0 and hold[j] > hold[i]:
                        donor = 1
                    elif opened == 0 and cascade == 0 and q[2] < p[2] and previous[j] < 0 and g.owner[j] < 0 and hold[j] > 0:
                        donor = 1
                    if donor != 0:
                        offer = portion(take, hold[j], available)
                        if claim[j] > hold[j]:
                            offer = portion(offer, hold[j], claim[j])
                        before = w.units[i]
                        transfer(w, j, i, offer)
                        if w.units[i] != before:
                            progress = int(1)
        settled = int(1)
        while settled != 0:
            settled = int(0)
            for z in range(n[2] - 2, -1, -1):
                for x in range(n[0]):
                    for y in range(n[1]):
                        src = index(wp.vec3i(x, y, z + 1), n)
                        dst = index(wp.vec3i(x, y, z), n)
                        if (previous[src] < 0 and previous[dst] < 0 and g.owner[src] < 0 and g.owner[dst] < 0
                                and w.units[src] > 0 and w.units[dst] < UNITS):
                            transfer(w, src, dst, UNITS - w.units[dst])
                            settled = int(1)
                            progress = int(1)


@wp.kernel
def repair(g: Geometry, w: Water, hold: wp.array(dtype=int), claim: wp.array(dtype=int)) -> None:
    if wp.tid() != 0:
        return
    n = g.box.n
    size = n[0] * n[1] * n[2]
    progress = int(1)
    while progress != 0:
        progress = int(0)
        for i in range(size):
            hold[i] = w.units[i]
            claim[i] = 0
        for i in range(size):
            if g.owner[i] >= 0 or hold[i] == UNITS:
                continue
            p = coord(i, n)
            covered = int(0)
            if p[2] + 1 < n[2]:
                above = index(p + wp.vec3i(0, 0, 1), n)
                if g.owner[above] >= 0 or hold[above] == UNITS:
                    covered = 1
            if covered == 0:
                continue
            available = int(0)
            for axis in range(4):
                q = p + wp.static(DIRECTIONS[axis])
                if inside(q, n):
                    j = index(q, n)
                    if g.owner[j] < 0 and hold[j] == UNITS:
                        available += hold[j]
            if available == 0:
                continue
            take = wp.min(UNITS - hold[i], available)
            for axis in range(4):
                q = p + wp.static(DIRECTIONS[axis])
                if inside(q, n):
                    j = index(q, n)
                    if g.owner[j] < 0 and hold[j] == UNITS:
                        claim[j] += portion(take, hold[j], available)
        for i in range(size):
            if g.owner[i] >= 0 or hold[i] == UNITS:
                continue
            p = coord(i, n)
            covered = int(0)
            if p[2] + 1 < n[2]:
                above = index(p + wp.vec3i(0, 0, 1), n)
                if g.owner[above] >= 0 or hold[above] == UNITS:
                    covered = 1
            if covered == 0:
                continue
            available = int(0)
            for axis in range(4):
                q = p + wp.static(DIRECTIONS[axis])
                if inside(q, n):
                    j = index(q, n)
                    if g.owner[j] < 0 and hold[j] == UNITS:
                        available += hold[j]
            if available == 0:
                continue
            take = wp.min(UNITS - hold[i], available)
            for axis in range(4):
                q = p + wp.static(DIRECTIONS[axis])
                if inside(q, n):
                    j = index(q, n)
                    if g.owner[j] < 0 and hold[j] == UNITS:
                        offer = portion(take, hold[j], available)
                        if claim[j] > hold[j]:
                            offer = portion(offer, hold[j], claim[j])
                        before = w.units[i]
                        transfer(w, j, i, offer)
                        if w.units[i] != before:
                            progress = int(1)
        settled = int(1)
        while settled != 0:
            settled = int(0)
            for z in range(n[2] - 2, -1, -1):
                for x in range(n[0]):
                    for y in range(n[1]):
                        src = index(wp.vec3i(x, y, z + 1), n)
                        dst = index(wp.vec3i(x, y, z), n)
                        if g.owner[src] < 0 and g.owner[dst] < 0 and w.units[src] > 0 and w.units[dst] < UNITS:
                            transfer(w, src, dst, UNITS - w.units[dst])
                            settled = int(1)
                            progress = int(1)


@wp.kernel
def column_crest(g: Geometry, w: Water, surface: wp.array(dtype=int), crest: wp.array(dtype=float)) -> None:
    x, y = wp.tid()
    n = g.box.n
    top = int(-1)
    phi = float(0.0)
    for z in range(n[2]):
        i = index(wp.vec3i(x, y, z), n)
        if wet_liquid(g, w, i):
            above = int(0)
            if z + 1 < n[2]:
                j = index(wp.vec3i(x, y, z + 1), n)
                if g.owner[j] < 0 and not wet_liquid(g, w, j):
                    above = 1
            else:
                above = 1
            if above != 0:
                top = z
                phi = fraction(w, i)
    surface[x * n[1] + y] = top
    crest[x * n[1] + y] = phi


@wp.kernel
def spread_crest(g: Geometry, surface: wp.array(dtype=int), crest: wp.array(dtype=float)) -> None:
    if wp.tid() != 0:
        return
    n = g.box.n
    changed = int(1)
    while changed != 0:
        changed = int(0)
        for x in range(n[0]):
            for y in range(n[1]):
                s = x * n[1] + y
                if surface[s] >= 0:
                    continue
                best = int(-1)
                phi = float(0.0)
                for dx in range(-1, 2):
                    for dy in range(-1, 2):
                        q = wp.vec3i(x + dx, y + dy, 0)
                        if (dx != 0 or dy != 0) and inside(q, n):
                            t = q[0] * n[1] + q[1]
                            if surface[t] > best:
                                best = surface[t]
                                phi = crest[t]
                if best >= 0:
                    surface[s] = best
                    crest[s] = phi
                    changed = int(1)


@wp.kernel
def hydro_pressure(g: Geometry, w: Water, surface: wp.array(dtype=int), crest: wp.array(dtype=float),
                   pressure: wp.array(dtype=float)) -> None:
    i = wp.tid()
    pressure[i] = 0.0
    if not wet_liquid(g, w, i):
        return
    p = coord(i, g.box.n)
    s = p[0] * g.box.n[1] + p[1]
    top = surface[s]
    if top < 0:
        return
    theta = wp.max(crest[s] - 0.5, 0.001) / wp.max(crest[s], 0.001)
    depth = float(top - p[2]) * g.box.h + theta * g.box.h
    pressure[i] = w.density * G * depth


def hydrostatic(g: Geometry, w: Water, pressure: wp.array(dtype=float)) -> None:
    shape = tuple(int(v) for v in g.box.n)
    units = w.units.numpy().reshape(shape)
    owner = g.owner.numpy().reshape(shape)
    wet = (owner < 0) & (units > UNITS // 2)
    air = (owner < 0) & (units == 0)
    partial = (owner < 0) & (units > 0) & (units <= UNITS // 2)
    open_air = np.zeros(shape, bool)
    open_air[1:] |= air[:-1]
    open_air[:-1] |= air[1:]
    open_air[:, 1:] |= air[:, :-1]
    open_air[:, :-1] |= air[:, 1:]
    open_air[:, :, 1:] |= air[:, :, :-1]
    open_air[:, :, :-1] |= air[:, :, 1:]
    wet |= partial & ~open_air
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
    if g.owner[i] >= 0 or w.units[i] == 0:
        return False
    if w.units[i] > UNITS // 2:
        return True
    p = coord(i, g.box.n)
    for k in range(6):
        q = p + wp.static(DIRECTIONS[k])
        if inside(q, g.box.n):
            j = index(q, g.box.n)
            if g.owner[j] < 0 and w.units[j] == 0:
                return False
        else:
            return False
    return True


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
def project(g: Geometry, w: Water, dt: float, faces: wp.array(dtype=wp.vec3),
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
                if body < 0 and k % 2 == 1:
                    pj = pressure[j]
                    if not wet_liquid(g, w, j):
                        theta = surface_theta(w, i)
                        pj = -(1.0 - theta) / theta * pressure[i]
                    result[k // 2] -= (pj - pressure[i]) * dt / (w.density * h)
        faces[i] = result
    velocity[i] = result


@wp.kernel
def buoyancy(g: Geometry, b: Bodies, w: Water, pressure: wp.array(dtype=float),
             points: wp.array(dtype=wp.vec3), indices: wp.array(dtype=int), body: int, dt: float) -> None:
    t = wp.tid()
    a = points[indices[3 * t]]
    c = points[indices[3 * t + 1]]
    d = points[indices[3 * t + 2]]
    cross = wp.cross(c - a, d - a)
    area = 0.5 * wp.length(cross)
    normal = cross / wp.length(cross)
    span = wp.max(wp.length(c - a), wp.max(wp.length(d - a), wp.length(d - c)))
    depth = int(0)
    edge = span
    while edge > g.box.h:
        edge *= 0.5
        depth += 1
    leaves = int(1)
    for level in range(depth):
        leaves *= 4
    share = area / float(leaves) * dt
    for leaf in range(leaves):
        a0, b0, c0 = float(1.0), float(0.0), float(0.0)
        a1, b1, c1 = float(0.0), float(1.0), float(0.0)
        a2, b2, c2 = float(0.0), float(0.0), float(1.0)
        code = leaf
        for level in range(depth):
            child = code % 4
            code = code // 4
            mab0, mab1, mab2 = 0.5 * (a0 + a1), 0.5 * (b0 + b1), 0.5 * (c0 + c1)
            mbc0, mbc1, mbc2 = 0.5 * (a1 + a2), 0.5 * (b1 + b2), 0.5 * (c1 + c2)
            mca0, mca1, mca2 = 0.5 * (a2 + a0), 0.5 * (b2 + b0), 0.5 * (c2 + c0)
            if child == 0:
                a1, b1, c1 = mab0, mab1, mab2
                a2, b2, c2 = mca0, mca1, mca2
            elif child == 1:
                a0, b0, c0 = mab0, mab1, mab2
                a2, b2, c2 = mbc0, mbc1, mbc2
            elif child == 2:
                a0, b0, c0 = mca0, mca1, mca2
                a1, b1, c1 = mbc0, mbc1, mbc2
            else:
                a0, b0, c0 = mab0, mab1, mab2
                a1, b1, c1 = mbc0, mbc1, mbc2
                a2, b2, c2 = mca0, mca1, mca2
        point = a * ((a0 + a1 + a2) / 3.0) + c * ((b0 + b1 + b2) / 3.0) + d * ((c0 + c1 + c2) / 3.0)
        wet = int(-1)
        for side in range(2):
            probe = point - normal * (g.box.h * (0.5 - float(side)))
            cell = locate(g.box, probe)
            if inside(cell, g.box.n):
                i = index(cell, g.box.n)
                if g.owner[i] < 0 and w.units[i] > 0:
                    wet = i
        if wet >= 0:
            z = position(g.box, coord(wet, g.box.n))[2]
            stress = wp.max(0.0, pressure[wet] + w.density * G * (z - point[2]))
            react(b, body, point, -normal * (stress * share * fraction(w, wet)))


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
        self.hydro = wp.zeros(g.size, dtype=float)
        self.surface = wp.zeros(int(g.shape[0] * g.shape[1]), dtype=int)
        self.crest = wp.zeros(int(g.shape[0] * g.shape[1]), dtype=float)
        self.hold = wp.zeros(g.size, dtype=int)
        self.claim = wp.zeros(g.size, dtype=int)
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

    def move(self, canvas: Canvas) -> None:
        geo = canvas.geo
        for _ in range(int(self.grid.shape.max())):
            if not np.any(self.w.units.numpy()[geo.owner.numpy() >= 0]):
                break
            wp.launch(displace, 1, [geo, self.w, self.hold, self.claim])
            wp.launch(untrap, 1, [geo, self.w])
        if np.any(self.w.units.numpy()[geo.owner.numpy() >= 0]):
            raise ValueError("Movement trapped liquid without free capacity in the 26-cell neighborhood")
        wp.launch(refill, 1, [geo, canvas.previous, self.w, self.hold, self.claim])
        wp.launch(repair, 1, [geo, self.w, self.hold, self.claim])

    def advance(self, c: Canvas, air: Air, dt: float) -> None:
        n, g, w = self.grid.size, c.geo, self.w
        self.canvas_geo = g
        wp.launch(predict, n, [g, c.bodies, air, w, dt, self.velocity])
        wp.launch(mac_faces, n, [g, c.bodies, w, self.velocity, self.faces])
        wp.launch(pressure_rhs, n, [g, w, dt, self.faces, self.rhs, self.diag])
        linear.cg(self.A, self.rhs, self.unknown, M=self.M, tol=1e-5, atol=1e-4,
                  maxiter=self.iterations, check_every=0, use_graph=False)
        wp.launch(pressure_store, n, [self.unknown, self.pressure, w, g])
        wp.launch(project, n, [g, w, dt, self.faces, self.pressure, self.velocity])
        wp.launch(column_crest, (self.grid.shape[0], self.grid.shape[1]), [g, w, self.surface, self.crest])
        wp.launch(spread_crest, 1, [g, self.surface, self.crest])
        wp.launch(hydro_pressure, n, [g, w, self.surface, self.crest, self.hydro])
        for body, part in enumerate(c.parts):
            if part.mass > 0.0:
                wp.launch(buoyancy, len(part.mesh.indices) // 3,
                          [g, c.bodies, w, self.hydro, part.mesh.points, part.mesh.indices, body, dt])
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
        log.info("Liquid %.9g m3, steam %.9g kg, phi [%g, %g], relative drift %g",
                 liquid * scale, vapor * scale * self.w.density,
                 cells.min() / UNITS, cells.max() / UNITS, drift)
