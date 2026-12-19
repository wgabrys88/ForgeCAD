import math
from dataclasses import dataclass
from itertools import product
from time import perf_counter

import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False, "max_unroll": 19})
K, FPS, RHO, GRAVITY = 273.15, 24, 1.2041183, 9.81
OXYGEN, HEAT = RHO * 0.2314, 12_298_000.0
AXES = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0),
        (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1))
E = tuple(wp.vec3i(*e) for e in AXES)
W = (1 / 18.0,) * 3 + (1 / 36.0,) * 6
LINKS = (wp.vec3i(0), *(wp.vec3i(*(s * x for x in e)) for e in AXES for s in (1, -1)))
WEIGHTS = (1.0 / 3.0, *(w for w in W for _ in range(2)))
FACES = LINKS[1:7]
CORNERS = tuple(wp.vec3i(*p) for p in product(range(2), repeat=3))


@wp.struct
class Box:
    n: wp.vec3i
    lo: wp.vec3
    h: float


@wp.struct
class Medium:
    table: wp.array2d(dtype=wp.vec3)
    index: wp.array(dtype=wp.vec2)
    surface: wp.array(dtype=wp.vec3)
    reaction: wp.array(dtype=wp.vec4)
    ambient: float
    oxidation: wp.vec3
    soot: wp.vec2


@wp.struct
class Phase:
    rho: float
    boil: float
    latent: float
    exchange: float
    compress: float
    nucleate_h: float
    film_h: float
    leidenfrost: float
    chf: float
    film_eps: float


@wp.struct
class Level:
    box: Box
    dt: float
    wind: wp.array(dtype=wp.vec3)
    mat: wp.array(dtype=int)
    porosity: wp.array(dtype=float)
    wall: wp.array(dtype=wp.vec3)
    energy: wp.array(dtype=wp.float64)
    fuel: wp.array(dtype=wp.float64)
    burned: wp.array(dtype=wp.float64)
    vapor: wp.array(dtype=float)
    radiation: wp.array(dtype=float)
    power: wp.array(dtype=wp.vec2)
    source: wp.array(dtype=int)
    forcing: wp.array2d(dtype=wp.vec4)
    diffusion: wp.array(dtype=float)
    injection: wp.array2d(dtype=float)
    thermal: int
    species: int


@wp.struct
class State:
    f: wp.array(dtype=wp.float16)
    flow: wp.array(dtype=wp.vec4)
    gas: wp.array(dtype=wp.vec4)
    air: wp.array(dtype=wp.vec3)
    solid: wp.array(dtype=wp.vec3)
    dye: wp.array2d(dtype=float)


@wp.func
def xyz(i: int, n: wp.vec3i):
    return wp.vec3i(i % n[0], i // n[0] % n[1], i // (n[0] * n[1]))


@wp.func
def linear(p: wp.vec3i, n: wp.vec3i):
    return p[0] + n[0] * (p[1] + n[1] * p[2])


@wp.func
def inside(p: wp.vec3i, n: wp.vec3i):
    return p[0] >= 0 and p[0] < n[0] and p[1] >= 0 and p[1] < n[1] and p[2] >= 0 and p[2] < n[2]


@wp.func
def center(b: Box, i: int):
    return b.lo + (wp.vec3(xyz(i, b.n)) + wp.vec3(0.5)) * b.h


@wp.kernel
def voxelize(mesh: wp.uint64, b: Box, ids: wp.array(dtype=int), thickness: int,
             sign: float, fraction: wp.array(dtype=float)):
    k = wp.tid()
    x = center(b, ids[k])
    h = b.h
    hit = wp.mesh_query_point_no_sign(mesh, x, wp.max(1.1, 0.5 * float(thickness) + 0.05) * h)
    fill = float(0.0)
    if hit.result:
        if thickness > 0 and wp.length(x - wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)) <= (0.5 * float(thickness) + 0.05) * h:
            fill = 1.0
        else:
            samples = int(0)
            for s in range(27):
                offset = wp.vec3(xyz(s, wp.vec3i(3))) - wp.vec3(1.0)
                p = x + offset * (h / 3.0)
                q = wp.mesh_query_point_sign_normal(mesh, p, 2.0 * h)
                if q.result:
                    dist = wp.length(p - wp.mesh_eval_position(mesh, q.face, q.u, q.v))
                    if dist < 0.195 * h or q.sign * sign < 0.0:
                        samples += 1
            fill = float(samples) / 27.0
    else:
        side = wp.mesh_query_point_sign_normal(mesh, x, wp.length(wp.vec3(b.n)) * h)
        if side.result and side.sign * sign < 0.0:
            fill = 1.0
    fraction[k] = fill


@wp.func
def props(db: Medium, m: int, h: float):
    a = db.index[m]
    x = wp.clamp((h - a[0]) * a[1], 0.0, float(db.table.shape[1] - 1))
    j = wp.min(int(x), db.table.shape[1] - 2)
    return wp.lerp(db.table[m, j], db.table[m, j + 1], x - float(j))


@wp.func
def velocity(v: wp.vec4):
    return wp.vec3(v[0], v[1], v[2])


@wp.func
def pack(u: wp.vec3, dr: float):
    return wp.vec4(u[0], u[1], u[2], dr)


@wp.func
def viscosity(t: float, ambient: float):
    # Sutherland dynamic viscosity divided by rho_amb * T_amb/T.
    r = t / 273.0
    return (1.716e-5 * 384.0 / RHO) * r * wp.sqrt(r) * t / ((t + 111.0) * ambient)


@wp.func
def tau0(d: Level, nu: float):
    return 0.5 + 3.0 * nu * d.dt / (d.box.h * d.box.h)


@wp.func
def eq(e: wp.vec3, w: float, v: wp.vec4):
    u = velocity(v)
    s = wp.dot(e, u)
    return w * (v[3] + (1.0 + v[3]) * (3.0 * s + 4.5 * s * s - 1.5 * wp.dot(u, u)))


@wp.func
def equilibrium(a: State, i: int, v: wp.vec4):
    a.flow[i] = v
    n = a.flow.shape[0]
    a.f[i] = wp.float16(eq(wp.vec3(0.0), 1.0 / 3.0, v))
    for k in range(9):
        e = wp.vec3(wp.static(E[k]))
        w = wp.static(W[k])
        a.f[(2 * k + 1) * n + i] = wp.float16(eq(e, w, v))
        a.f[(2 * k + 2) * n + i] = wp.float16(eq(-e, w, v))


@wp.kernel
def reset(d: Level, db: Medium, ids: wp.array(dtype=int), a: State,
          enthalpy: wp.array(dtype=float), old: wp.array(dtype=wp.vec4), initial: int):
    k = wp.tid()
    i = ids[k]
    p = d.porosity[i]
    u = d.wind[0] * p
    if initial == 0 and p == 1.0:
        total = wp.vec3(0.0)
        count = float(0.0)
        for q in range(6):
            x = xyz(i, d.box.n) + wp.static(FACES[q])
            if inside(x, d.box.n):
                j = linear(x, d.box.n)
                if d.porosity[j] > 0.0:
                    total += velocity(old[j])
                    count += 1.0
        if count > 0.0:
            u = total / count
    equilibrium(a, i, pack(u, 0.0))
    a.gas[i] = wp.vec4(enthalpy[k], OXYGEN, 0.0, 0.0)
    a.air[i] = props(db, 0, enthalpy[k])
    a.solid[i] = props(db, d.mat[i], float(d.energy[i]))
    d.power[i] = wp.vec2(0.0)
    d.radiation[i] = 0.0
    for s in range(d.species):
        a.dye[s, i] = 0.0


@wp.func
def pull(d: Level, db: Medium, a: State, i: int, x: wp.vec3i, e: wp.vec3i, w: float, q: int, rev: int):
    n = d.box.n
    count = a.flow.shape[0]
    y = x - e
    if not inside(y, n):
        normal = wp.vec3(0.0)
        for axis in range(3):
            if y[axis] < 0:
                normal[axis] = -1.0
            elif y[axis] >= n[axis]:
                normal[axis] = 1.0
        u = velocity(a.flow[i])
        if wp.dot(normal, d.wind[0]) < 0.0 or wp.dot(normal, u) <= 0.0:
            u = d.wind[0]
        return eq(wp.vec3(e), w, pack(u, 0.0))
    j = linear(y, n)
    streamed = float(a.f[q * count + j])
    pore = db.surface[d.mat[j]][2]
    solid = 1.0 - d.porosity[j]
    if d.mat[j] != 0 and pore == 0.0 and solid > 0.0:
        bounce = float(a.f[rev * count + i]) + 6.0 * w * wp.dot(wp.vec3(e), d.wall[j])
        if solid >= 1.0 or d.porosity[j] == 0.0:
            return wp.max(-0.999 * w, bounce)
        qw = wp.clamp(d.porosity[j], 0.05, 0.95)
        if qw < 0.5:
            mixed = (2.0 * qw) * bounce + (1.0 - 2.0 * qw) * float(a.f[rev * count + i])
        else:
            mixed = bounce / (2.0 * qw) + ((2.0 * qw - 1.0) / (2.0 * qw)) * streamed
        return wp.max(-0.999 * w, mixed)
    return streamed


@wp.func
def cross_terms(u: wp.vec3):
    return wp.vec3(u[0] * u[1], u[0] * u[2], u[1] * u[2])


@wp.func
def drag(u: wp.vec3, a: float, b: float):
    return u * (2.0 / (a + wp.sqrt(a * a + 4.0 * b * wp.length(u))))


@wp.func
def drive(d: Level, db: Medium, i: int, u: wp.vec3, dr: float, nu: float):
    p = d.porosity[i]
    v = u
    pressure = dr
    if p < 1.0:
        diameter = db.surface[d.mat[i]][1]
        r = (1.0 - p) / (diameter if diameter > 0.0 else d.box.h)
        inv = 1.0 / (p * p * p)
        v = d.wall[i] + drag(v - d.wall[i], 1.0 + 150.0 * nu * d.dt * r * r * inv, 1.75 * d.box.h * r * inv)
    k = d.source[i]
    if k >= 0:
        jet = d.forcing[k, 0]
        port = d.forcing[k, 1]
        law = d.forcing[k, 2]
        v = wp.lerp(v, velocity(jet), jet[3]) + velocity(port)
        pressure = wp.lerp(dr, port[3], law[2])
        v = drag(v, 1.0 + d.dt * law[0], d.box.h * law[1])
    return pack(v, pressure)


@wp.func
def scatter(a: State, i: int, u: wp.vec3, dr: float, diag: wp.vec3, shear: wp.vec3, norm: float, relax: float):
    n = a.flow.shape[0]
    rho = 1.0 + dr
    tr = (diag[0] + diag[1] + diag[2]) / 3.0
    bias = dr - 1.5 * rho * wp.dot(u, u)
    bound = 7.794229 * wp.abs(relax) * norm
    factor = wp.min(1.0, 0.999 * rho * (0.5 - 1.5 * wp.dot(u, u)) / wp.max(bound, 1.0e-20))
    r = 4.5 * relax
    a.f[i] = wp.float16((bias - factor * r * tr) / 3.0)
    for k in range(9):
        e = wp.vec3(wp.static(E[k]))
        w = wp.static(W[k])
        v = wp.dot(e, u)
        stress = r * (wp.dot(wp.cw_mul(e, e), diag) - tr + 2.0 * wp.dot(cross_terms(e), shear))
        even = w * (bias + 4.5 * rho * v * v + factor * stress)
        odd = 3.0 * w * rho * v
        a.f[(2 * k + 1) * n + i] = wp.float16(even + odd)
        a.f[(2 * k + 2) * n + i] = wp.float16(even - odd)
    a.flow[i] = pack(u, dr)


def flow_kernel(boundary, liquid):
    def decorate(fn):
        fn.__name__ = f"flow_b{int(boundary)}_l{int(liquid)}"
        fn.__qualname__ = fn.__name__
        return wp.kernel(fn)

    @decorate
    def advance(d: Level, db: Medium, ids: wp.array(dtype=int), a: State, b: State, phi: wp.array(dtype=float)):
        i = ids[wp.tid()]
        n = a.flow.shape[0]
        dr = float(a.f[i])
        mom = wp.vec3(0.0)
        diag = wp.vec3(0.0)
        shear = wp.vec3(0.0)
        for k in range(9):
            axis = wp.static(E[k])
            e = wp.vec3(axis)
            q = 2 * k + 1
            if wp.static(boundary):
                w = wp.static(W[k])
                pos = xyz(i, d.box.n)
                plus = pull(d, db, a, i, pos, axis, w, q, q + 1)
                minus = pull(d, db, a, i, pos, -axis, w, q + 1, q)
            else:
                stride = linear(axis, d.box.n)
                plus = float(a.f[q * n + i - stride])
                minus = float(a.f[(q + 1) * n + i + stride])
            dr += plus + minus
            mom += e * (plus - minus)
            diag += wp.cw_mul(e, e) * (plus + minus)
            shear += cross_terms(e) * (plus + minus)
        rho = 1.0 + dr
        u = mom / rho
        diag -= wp.vec3(dr / 3.0) + wp.cw_mul(u, mom)
        shear -= cross_terms(u) * rho
        stress = wp.sqrt(wp.dot(diag, diag) + 2.0 * wp.dot(shear, shear))
        t = a.air[i][0] if d.thermal != 0 else db.ambient
        nu = viscosity(t, db.ambient)
        tau = tau0(d, nu)
        tau = 0.5 * (tau + wp.sqrt(tau * tau + (25.455844 * 0.14 * 0.14) * stress / rho))
        g_lat = GRAVITY * d.dt * d.dt / d.box.h
        if wp.static(liquid):
            wet = phi[i]
            u[2] += g_lat * ((1.0 - db.ambient / t) * (1.0 - wet) - wet)
        else:
            # Isobaric ideal-gas buoyancy. Density deviation stays the pressure carrier.
            u[2] += g_lat * (1.0 - db.ambient / t)
        if wp.static(boundary):
            forced = drive(d, db, i, u, dr, nu)
            u = velocity(forced)
            dr = forced[3]
        if wp.dot(u, u) > 0.04:
            u = wp.normalize(u) * 0.2
        scatter(b, i, u, dr, diag, shear, stress, 1.0 - 1.0 / tau)
    return advance


bulk, boundary_flow = flow_kernel(False, False), flow_kernel(True, False)
bulk_w, boundary_w = flow_kernel(False, True), flow_kernel(True, True)


@wp.func
def fourth(t: float):
    return t * t * t * t


@wp.kernel
def radiation(d: Level, db: Medium, a: State, solids: wp.array(dtype=int)):
    i = solids[wp.tid()]
    e = db.surface[d.mat[i]][0]
    pos = xyz(i, d.box.n)
    local = fourth(a.solid[i][0])
    flux = float(0.0)
    for k in range(6):
        step = wp.static(FACES[k])
        x = pos + step
        eps = e * (1.0 - d.porosity[i])
        t = db.ambient
        while inside(x, d.box.n):
            j = linear(x, d.box.n)
            if d.mat[j] != 0:
                other = db.surface[d.mat[j]][0]
                eps = 0.0
                if e * other > 0.0 and linear(x - step, d.box.n) != i:
                    eps = (1.0 - wp.max(d.porosity[i], d.porosity[j])) / (1.0 / e + 1.0 / other - 1.0)
                t = a.solid[j][0]
                break
            x = x + step
        flux += eps * (fourth(t) - local)
    d.radiation[i] = 5.670374419e-8 * flux / d.box.h


@wp.func
def activation(t: float, law: wp.vec4):
    return wp.clamp((t - law[0]) * law[1], 0.0, 1.0)


@wp.kernel
def outgas(d: Level, db: Medium, a: State, solids: wp.array(dtype=int)):
    i = solids[wp.tid()]
    law = db.reaction[d.mat[i]]
    rate = law[2] * activation(a.solid[i][0], law)
    if rate > 0.0 and d.porosity[i] == 0.0 and d.fuel[i] > wp.float64(0.0):
        mass = wp.min(float(d.fuel[i]), OXYGEN * rate * d.dt) / 6.0
        used = float(0.0)
        for k in range(6):
            pos = xyz(i, d.box.n) + wp.static(FACES[k])
            if inside(pos, d.box.n):
                j = linear(pos, d.box.n)
                if d.porosity[j] > 0.0:
                    wp.atomic_add(d.vapor, j, mass)
                    used += mass
        d.fuel[i] = d.fuel[i] - wp.float64(used)


@wp.func
def conduction(a: wp.vec3, b: wp.vec3, common: float, ca: float, cb: float, dt_h2: float):
    k = 2.0 * a[1] * b[1] / wp.max(a[1] + b[1], 1.0e-12)
    return wp.min(dt_h2 * common * k, 0.14 * wp.min(ca * a[2], cb * b[2])) * (b[0] - a[0])


@wp.func
def incoming(axis: wp.vec3i, a: State, i: int, j: int):
    return wp.max(0.0, -0.5 * wp.dot(wp.vec3(axis), velocity(a.flow[i]) + velocity(a.flow[j])))


@wp.kernel
def thermal_step(d: Level, db: Medium, a: State, b: State):
    i = wp.tid()
    m = d.mat[i]
    p = d.porosity[i]
    x = xyz(i, d.box.n)
    h = d.box.h
    dt = d.dt
    diff = dt / (h * h)
    t = a.air[i]
    s = a.solid[i]
    gas = a.gas[i]
    ambient = wp.vec4(0.0, OXYGEN, 0.0, 0.0)
    adv = wp.vec4(0.0)
    wt = float(0.0)
    qg = float(0.0)
    qs = dt * d.radiation[i]
    for k in range(6):
        axis = wp.static(FACES[k])
        y = x + axis
        if inside(y, d.box.n):
            j = linear(y, d.box.n)
            r = d.porosity[j]
            if p < 1.0 and r < 1.0:
                qs += conduction(s, a.solid[j], 1.0 - wp.max(p, r), 1.0 - p, 1.0 - r, diff)
            if p > 0.0 and r > 0.0:
                common = wp.min(p, r)
                qg += conduction(t, a.air[j], common, p, r, diff)
                w = common / p * (incoming(axis, a, i, j) + 2.0e-5 * diff)
                adv += a.gas[j] * w
                wt += w
            if p > r:
                qg += conduction(t, a.solid[j], p - r, p, 1.0 - r, diff)
            elif p < r:
                qs += conduction(s, a.air[j], r - p, 1.0 - p, r, diff)
        else:
            inlet = incoming(axis, a, i, i)
            adv += ambient * inlet
            wt += inlet
    gas = (gas + adv) / (1.0 + wt)
    idx = d.source[i]
    power = float(0.0)
    flame = float(0.0)
    if p > 0.0:
        gas[0] += qg / p
        gas[2] += d.vapor[i] / p
        d.vapor[i] = 0.0
        if p < 1.0:
            surface = db.surface[m]
            diameter = surface[1] if surface[1] > 0.0 else h
            nu = viscosity(t[0], db.ambient)
            re = wp.length(velocity(a.flow[i]) - d.wall[i]) * h * diameter / (dt * nu)
            pr = nu * t[2] / t[1]
            nu_d = 2.0 + 1.1 * wp.pow(re, 0.6) * wp.pow(pr, 1.0 / 3.0)
            coupling = 6.0 * (1.0 - p) * nu_d * t[1] * dt / (diameter * diameter)
            capacity = 1.0 / (p * t[2]) + 1.0 / ((1.0 - p) * s[2])
            transfer = coupling * (s[0] + qs / ((1.0 - p) * s[2]) - props(db, 0, gas[0])[0]) / (1.0 + coupling * capacity)
            gas[0] += transfer / p
            qs -= transfer
            if d.fuel[i] > wp.float64(0.0):
                law = db.reaction[m]
                active = activation(s[0], law)
                burn = gas[1] * (1.0 - wp.exp(-law[2] * active * dt))
                if surface[2] > 0.0 and p > surface[2]:
                    burn *= surface[2] * (1.0 - p) / ((1.0 - surface[2]) * p)
                burn = wp.min(burn, float(d.fuel[i]) * (1.0 - p) / p)
                d.fuel[i] = d.fuel[i] - wp.float64(burn * p / (1.0 - p))
                gas[1] -= burn
                gas[3] += burn * law[3]
                power = burn * p
                qs += power * HEAT
        ox = db.oxidation
        hot = wp.clamp((t[0] - ox[0]) * ox[1], 0.0, 1.0)
        flame = wp.min(gas[1], gas[2]) * (1.0 - wp.exp(-ox[2] * hot * dt))
        gas[1] -= flame
        gas[2] -= flame
        gas[0] += flame * HEAT
        gas[3] = (gas[3] + flame * db.soot[0]) * wp.exp(-hot * gas[1] * db.soot[1] * dt)
        power += flame * p
        if power > 0.0:
            d.burned[i] = d.burned[i] + wp.float64(power)
    else:
        gas = ambient
    power *= HEAT / dt
    if idx >= 0:
        jet = d.forcing[idx, 0]
        heat = d.forcing[idx, 3]
        if p > 0.0:
            gas = wp.lerp(gas, wp.vec4(heat[3], OXYGEN, 0.0, 0.0), jet[3])
        addition = heat[0] * dt
        if heat[2] > 0.0:
            phase = s if m != 0 else t
            addition += heat[2] * phase[2] * (heat[1] - phase[0]) * (1.0 - p if m != 0 else 1.0)
        if m != 0:
            qs += addition
        else:
            gas[0] += addition
        power += addition / dt
    if p < 1.0:
        energy = d.energy[i] + wp.float64(qs / (1.0 - p))
        d.energy[i] = wp.max(energy, wp.float64(db.index[m][0]))
        b.solid[i] = props(db, m, float(d.energy[i]))
    else:
        b.solid[i] = a.solid[i]
    gas[0] = wp.clamp(gas[0], db.index[0][0], db.index[0][0] + float(db.table.shape[1] - 1) / db.index[0][1])
    b.gas[i] = gas
    b.air[i] = props(db, 0, gas[0])
    d.power[i] = wp.vec2(power, flame * p * HEAT / dt)


@wp.kernel
def transport(d: Level, a: State, b: State):
    i, s = wp.tid()
    p = d.porosity[i]
    c = float(0.0)
    if p > 0.0:
        x = xyz(i, d.box.n)
        rate = d.diffusion[s] * d.dt / (d.box.h * d.box.h)
        weight = float(0.0)
        c = a.dye[s, i]
        for k in range(6):
            axis = wp.static(FACES[k])
            y = x + axis
            if inside(y, d.box.n):
                j = linear(y, d.box.n)
                w = wp.min(p, d.porosity[j]) / p * (rate + incoming(axis, a, i, j))
                c += w * a.dye[s, j]
                weight += w
            else:
                weight += incoming(axis, a, i, i)
        c /= 1.0 + weight
        idx = d.source[i]
        if idx >= 0:
            c += d.dt * d.injection[s, idx]
    b.dye[s, i] = c


@wp.func
def corner_weight(f: wp.vec3, delta: wp.vec3i):
    w = float(1.0)
    for j in range(3):
        w *= f[j] if delta[j] == 1 else 1.0 - f[j]
    return w


@wp.kernel
def prolong(c: Level, f: Level, db: Medium, ids: wp.array(dtype=int), off: wp.vec3i,
            a: State, b: State, t: float, dst: State, history: wp.array(dtype=float), track: int):
    i = ids[wp.tid()]
    child = xyz(i, f.box.n)
    pos = wp.vec3(off) + wp.vec3(child) * 0.5 - wp.vec3(0.25)
    base = wp.vec3i(int(wp.floor(pos[0])), int(wp.floor(pos[1])), int(wp.floor(pos[2])))
    frac = pos - wp.vec3(base)
    flow = wp.vec4(0.0)
    gas = wp.vec4(0.0)
    weight = float(0.0)
    best = float(0.0)
    nearest = int(0)
    for k in range(8):
        delta = wp.static(CORNERS[k])
        j = linear(base + delta, c.box.n)
        w = corner_weight(frac, delta) * c.porosity[j]
        weight += w
        flow += wp.lerp(a.flow[j], b.flow[j], t) * w
        if c.thermal != 0:
            gas += wp.lerp(a.gas[j], b.gas[j], t) * w
        if w > best:
            nearest = j
            best = w
    inv = 1.0 / wp.max(weight, 1.0e-10)
    flow *= inv
    dst.flow[i] = flow
    temp = db.ambient
    if c.thermal != 0 and f.porosity[i] < 1.0:
        parent = linear(off + wp.vec3i(child[0] // 2, child[1] // 2, child[2] // 2), c.box.n)
        if c.mat[parent] == f.mat[i]:
            dst.solid[i] = wp.lerp(a.solid[parent], b.solid[parent], t)
            f.energy[i] = c.energy[parent]
            f.fuel[i] = c.fuel[parent]
    if f.porosity[i] == 0.0:
        dst.flow[i] = pack(f.wall[i], 0.0)
        return
    if c.thermal != 0:
        gas = gas * inv if weight > 0.0 else wp.vec4(0.0, OXYGEN, 0.0, 0.0)
        dst.gas[i] = gas
        dst.air[i] = props(db, 0, gas[0])
        temp = dst.air[i][0]
    for s in range(c.species):
        total = float(0.0)
        for k in range(8):
            j = linear(base + wp.static(CORNERS[k]), c.box.n)
            total += corner_weight(frac, wp.static(CORNERS[k])) * c.porosity[j] * wp.lerp(a.dye[s, j], b.dye[s, j], t)
        dst.dye[s, i] = total * inv
    if track != 0:
        history[i] = temp
    nu = viscosity(temp, db.ambient)
    ratio = 0.5 * tau0(f, nu) / tau0(c, nu) if weight > 0.0 else 0.0
    ref = wp.lerp(a.flow[nearest], b.flow[nearest], t)
    for q in range(19):
        e, wq = wp.vec3(wp.static(LINKS[q])), wp.static(WEIGHTS[q])
        idx = q * a.flow.shape[0] + nearest
        neq = wp.lerp(float(a.f[idx]), float(b.f[idx]), t) - eq(e, wq, ref)
        dst.f[q * dst.flow.shape[0] + i] = wp.float16(wp.max(-0.999 * wq, eq(e, wq, flow) + ratio * neq))


@wp.kernel
def restrict_patch(c: Level, f: Level, db: Medium, ids: wp.array(dtype=int),
                   off: wp.vec3i, src: State, dst: State):
    i = ids[wp.tid()]
    base = linear((xyz(i, c.box.n) - off) * 2, f.box.n)
    flow = wp.vec4(0.0)
    gas = wp.vec4(0.0)
    power = wp.vec2(0.0)
    energy = wp.float64(0.0)
    fuel = wp.float64(0.0)
    burned = wp.float64(0.0)
    fluid = float(0.0)
    solid = float(0.0)
    for k in range(8):
        j = base + linear(wp.static(CORNERS[k]), f.box.n)
        p = f.porosity[j]
        fluid += p
        flow += src.flow[j] * p
        if c.thermal != 0:
            gas += src.gas[j] * p
            power += f.power[j]
            burned += f.burned[j]
            if p < 1.0 and f.mat[j] == c.mat[i]:
                solid += 1.0 - p
                energy += wp.float64(1.0 - p) * f.energy[j]
                fuel += wp.float64(1.0 - p) * f.fuel[j]
    if c.thermal != 0:
        c.power[i] = power * 0.125
        c.burned[i] = burned * wp.float64(0.125)
        if solid > 0.0:
            c.energy[i] = energy / wp.float64(solid)
            c.fuel[i] = fuel / wp.float64(solid)
            dst.solid[i] = props(db, c.mat[i], float(c.energy[i]))
    if fluid > 0.0 and c.porosity[i] > 0.0:
        inv = 1.0 / fluid
        flow *= inv
        dst.flow[i] = flow
        temp = db.ambient
        if c.thermal != 0:
            dst.gas[i] = gas * inv
            dst.air[i] = props(db, 0, gas[0] * inv)
            temp = dst.air[i][0]
        for s in range(c.species):
            dye = float(0.0)
            for k in range(8):
                j = base + linear(wp.static(CORNERS[k]), f.box.n)
                dye += src.dye[s, j] * f.porosity[j]
            dst.dye[s, i] = dye * inv
        nu = viscosity(temp, db.ambient)
        ratio = wp.min(1.5, 2.0 * tau0(c, nu) / tau0(f, nu))
        for q in range(19):
            g = float(0.0)
            for k in range(8):
                j = base + linear(wp.static(CORNERS[k]), f.box.n)
                g += float(src.f[q * src.flow.shape[0] + j]) * f.porosity[j]
            e, wq = wp.vec3(wp.static(LINKS[q])), wp.static(WEIGHTS[q])
            geq = eq(e, wq, flow)
            value = geq + ratio * (g * inv - geq)
            dst.f[q * dst.flow.shape[0] + i] = wp.float16(wp.clamp(value, -0.999 * wq, 2.0 * wq))


# region lowmach
@wp.kernel
def dilate(d: Level, db: Medium, a: State, b: State, history: wp.array(dtype=float),
           phi: wp.array(dtype=float), wet: int):
    # d(rho)/rho = -dT/T at constant pressure. Add only the increment so acoustic dr survives.
    i = wp.tid()
    if d.porosity[i] == 0.0:
        return
    t = a.air[i][0]
    if wet != 0 and phi[i] > 0.5:
        history[i] = t
        return
    told = history[i]
    if told < 1.0:
        history[i] = t
        return
    full = db.ambient * (told - t) / wp.max(told * t, 1.0)
    v = b.flow[i]
    rho = 1.0 + v[3]
    mass = wp.clamp(full, -0.08, 0.08)
    rho2 = wp.clamp(rho + mass, 0.12, 1.35)
    mass = rho2 - rho
    saturated = (rho2 <= 0.120001 or rho2 >= 1.349999) and wp.abs(mass) + 1.0e-6 < wp.abs(full)
    if saturated or wp.abs(full) <= 1.0e-6:
        history[i] = t
    else:
        history[i] = told + (t - told) * (mass / full)
    if mass != 0.0:
        b.flow[i] = pack(velocity(v), v[3] + mass)
        n = b.flow.shape[0]
        for q in range(19):
            wq = wp.static(WEIGHTS[q])
            j = q * n + i
            value = float(b.f[j]) + wq * mass
            b.f[j] = wp.float16(wp.clamp(value, -0.999 * wq, 2.0 * wq))


@wp.kernel
def remember(a: State, history: wp.array(dtype=float), ids: wp.array(dtype=int)):
    i = ids[wp.tid()]
    history[i] = a.air[i][0]


@wp.kernel
def remember_all(a: State, history: wp.array(dtype=float)):
    i = wp.tid()
    history[i] = a.air[i][0]


@wp.kernel
def lock_temp(ids: wp.array(dtype=int), air: wp.array(dtype=wp.vec3), history: wp.array(dtype=float)):
    i = ids[wp.tid()]
    history[i] = air[i][0]
# endregion lowmach


# region water
@wp.kernel
def hydrostatic_water(d: Level, a: State, phi: wp.array(dtype=float)):
    i = wp.tid()
    if d.porosity[i] <= 0.0 or phi[i] <= 0.0:
        return
    pos = xyz(i, d.box.n)
    depth = float(0.0)
    z = pos[2]
    live = int(1)
    for _rise in range(256):
        if live != 0:
            z = z + 1
            if z < d.box.n[2]:
                j = linear(wp.vec3i(pos[0], pos[1], z), d.box.n)
                if d.porosity[j] > 0.0:
                    depth += phi[j]
            else:
                live = 0
    g_lat = GRAVITY * d.dt * d.dt / d.box.h
    equilibrium(a, i, pack(wp.vec3(0.0), 3.0 * g_lat * depth))


@wp.kernel
def water_advect(d: Level, src: wp.array(dtype=float), dst: wp.array(dtype=float), flow: wp.array(dtype=wp.vec4)):
    i = wp.tid()
    p = d.porosity[i]
    if p == 0.0:
        dst[i] = 0.0
        return
    x = xyz(i, d.box.n)
    u = velocity(flow[i])
    c = src[i]
    moved = float(0.0)
    for k in range(6):
        step = wp.static(FACES[k])
        y = x + step
        n = wp.vec3(step)
        face = wp.dot(n, u)
        donor = c
        open_p = p
        if inside(y, d.box.n):
            j = linear(y, d.box.n)
            if d.porosity[j] == 0.0:
                continue
            face = 0.5 * wp.dot(n, u + velocity(flow[j]))
            open_p = wp.min(p, d.porosity[j])
            if face < 0.0:
                donor = src[j]
            moved += face * donor * open_p
    dst[i] = c - moved / p


@wp.kernel
def water_compress(d: Level, water: Phase, src: wp.array(dtype=float), dst: wp.array(dtype=float)):
    i = wp.tid()
    p = d.porosity[i]
    if p == 0.0:
        dst[i] = 0.0
        return
    c = src[i]
    x = xyz(i, d.box.n)
    moved = float(0.0)
    for k in range(6):
        y = x + wp.static(FACES[k])
        if not inside(y, d.box.n):
            continue
        j = linear(y, d.box.n)
        pj = d.porosity[j]
        if pj == 0.0:
            continue
        other = src[j]
        lim = wp.max(0.0, wp.min(wp.min(c, 1.0 - c), wp.min(other, 1.0 - other)))
        moved += water.compress * (c - other) * lim * wp.min(p, pj)
    dst[i] = c + moved / p


@wp.func
def boil_flux(water: Phase, t: float):
    dT = wp.max(t - water.boil, 0.0)
    if t < water.leidenfrost:
        flux = water.nucleate_h * dT
    else:
        flux = water.film_h * dT + water.film_eps * 5.670374419e-8 * (fourth(t) - fourth(water.boil))
    return wp.min(flux, water.chf)


@wp.kernel
def solid_quench(d: Level, db: Medium, water: Phase, b: State, phi: wp.array(dtype=float), ids: wp.array(dtype=int),
                 owned: wp.array(dtype=int), split: int):
    i = ids[wp.tid()]
    p = d.porosity[i]
    t = b.solid[i][0]
    if split != 0 and owned[i] != 0:
        return
    if p >= 1.0 or t <= water.boil:
        return
    x = xyz(i, d.box.n)
    h = d.box.h
    area = float(0.0)
    wet = float(0.0)
    nwet = int(0)
    for k in range(6):
        y = x + wp.static(FACES[k])
        if inside(y, d.box.n):
            j = linear(y, d.box.n)
            if d.porosity[j] > 0.0 and phi[j] > 0.02:
                area += h * h * (1.0 - p)
                wet += phi[j]
                nwet += 1
    if nwet == 0:
        return
    flux = boil_flux(water, t) * (wet / float(nwet))
    take = flux * area * d.dt / (h * h * h * wp.max(1.0 - p, 1.0e-6))
    room = float(d.energy[i] - wp.float64(db.index[d.mat[i]][0]))
    take = wp.min(take, wp.max(room, 0.0))
    if take <= 0.0:
        return
    d.energy[i] = d.energy[i] - wp.float64(take)
    b.solid[i] = props(db, d.mat[i], float(d.energy[i]))
    share = take * (1.0 - p) / (water.latent * float(nwet))
    for k in range(6):
        y = x + wp.static(FACES[k])
        if inside(y, d.box.n):
            j = linear(y, d.box.n)
            if d.porosity[j] > 0.0 and phi[j] > 0.02:
                wp.atomic_add(d.vapor, j, share)


@wp.kernel
def water_boil(d: Level, db: Medium, water: Phase, b: State, phi: wp.array(dtype=float),
               owned: wp.array(dtype=int), split: int):
    i = wp.tid()
    p = d.porosity[i]
    if p == 0.0 or (split != 0 and owned[i] != 0):
        return
    h = d.box.h
    vol = h * h * h
    fill = phi[i]
    vapor = d.vapor[i]
    d.vapor[i] = 0.0
    if fill <= 0.0 and vapor <= 0.0:
        return
    gas = b.gas[i]
    t = b.air[i]
    steam = vapor * p * vol
    if fill > 0.0 and t[0] > water.boil and t[2] > 0.0:
        steam += (t[0] - water.boil) * t[2] * p * vol / water.latent
    if p < 1.0 and fill > 0.0 and b.solid[i][0] > water.boil:
        flux = boil_flux(water, b.solid[i][0]) * fill
        take = flux * d.dt / h
        room = float(d.energy[i] - wp.float64(db.index[d.mat[i]][0]))
        take = wp.min(take, wp.max(room, 0.0))
        if take > 0.0:
            d.energy[i] = d.energy[i] - wp.float64(take)
            b.solid[i] = props(db, d.mat[i], float(d.energy[i]))
            steam += take * vol / water.latent
    if steam <= 0.0:
        return
    held = fill * water.rho * vol * p
    steam = wp.min(steam, wp.min(held, water.exchange * d.dt * h * h))
    if steam <= 0.0:
        return
    phi[i] = wp.max(0.0, fill - steam / (water.rho * vol * p))
    gas[3] += steam / (RHO * vol)
    gas[0] -= steam * water.latent / (p * vol)
    lo = db.index[0][0]
    hi = lo + float(db.table.shape[1] - 1) / db.index[0][1]
    gas[0] = wp.clamp(gas[0], lo, hi)
    b.gas[i] = gas
    b.air[i] = props(db, 0, gas[0])


@wp.kernel
def restrict_phi(c: Level, f: Level, ids: wp.array(dtype=int), off: wp.vec3i,
                 src: wp.array(dtype=float), dst: wp.array(dtype=float), extra: wp.array(dtype=float)):
    i = ids[wp.tid()]
    base = linear((xyz(i, c.box.n) - off) * 2, f.box.n)
    water = float(0.0)
    for k in range(8):
        j = base + linear(wp.static(CORNERS[k]), f.box.n)
        water += src[j] * f.porosity[j]
    p = c.porosity[i]
    if p > 0.0:
        raw = 0.125 * water / p
        dst[i] = wp.min(raw, 1.0)
        extra[i] = wp.max(raw - 1.0, 0.0) * p
    else:
        dst[i] = 0.0
        extra[i] = 0.125 * water


@wp.kernel
def zero_phi(phi: wp.array(dtype=float)):
    phi[wp.tid()] = 0.0


@wp.kernel
def hop_extra(d: Level, phi: wp.array(dtype=float), src: wp.array(dtype=float), dst: wp.array(dtype=float)):
    i = wp.tid()
    give = src[i]
    if give <= 0.0:
        return
    x = xyz(i, d.box.n)
    nfluid = int(0)
    nsolid = int(0)
    for k in range(6):
        y = x + wp.static(FACES[k])
        if inside(y, d.box.n):
            j = linear(y, d.box.n)
            if d.porosity[j] > 0.0:
                nfluid += 1
            else:
                nsolid += 1
    p = d.porosity[i]
    if p > 0.0:
        room = wp.max(0.0, 1.0 - phi[i]) * p
        keep = wp.min(give, room)
        if keep > 0.0:
            wp.atomic_add(phi, i, keep / p)
            give -= keep
        if give <= 0.0:
            return
    if nfluid > 0:
        share = give / float(nfluid)
        for k in range(6):
            y = x + wp.static(FACES[k])
            if inside(y, d.box.n):
                j = linear(y, d.box.n)
                pore = d.porosity[j]
                if pore > 0.0:
                    room = wp.max(0.0, 1.0 - phi[j]) * pore
                    take = wp.min(share, room)
                    if take > 0.0:
                        wp.atomic_add(phi, j, take / pore)
                        give -= take
                    left = share - take
                    if left > 0.0:
                        wp.atomic_add(dst, j, left)
                        give -= left
    elif nsolid > 0:
        share = give / float(nsolid)
        for k in range(6):
            y = x + wp.static(FACES[k])
            if inside(y, d.box.n):
                j = linear(y, d.box.n)
                if d.porosity[j] == 0.0:
                    wp.atomic_add(dst, j, share)
                    give -= share
    if give > 0.0:
        wp.atomic_add(dst, i, give)


@wp.kernel
def inject_phi(c: Level, f: Level, ids: wp.array(dtype=int), off: wp.vec3i,
               src: wp.array(dtype=float), dst: wp.array(dtype=float)):
    i = ids[wp.tid()]
    base = linear((xyz(i, c.box.n) - off) * 2, f.box.n)
    pore = float(0.0)
    for k in range(8):
        pore += f.porosity[base + linear(wp.static(CORNERS[k]), f.box.n)]
    sat = 8.0 * src[i] * c.porosity[i] / pore if pore > 0.0 else 0.0
    for k in range(8):
        j = base + linear(wp.static(CORNERS[k]), f.box.n)
        dst[j] = sat if f.porosity[j] > 0.0 else 0.0


@wp.kernel
def water_advect_open(d: Level, src: wp.array(dtype=float), dst: wp.array(dtype=float),
                      flow: wp.array(dtype=wp.vec4), core: wp.array(dtype=int)):
    i = wp.tid()
    p = d.porosity[i]
    if p == 0.0:
        dst[i] = 0.0
        return
    if core[i] != 0:
        dst[i] = src[i]
        return
    x = xyz(i, d.box.n)
    u = velocity(flow[i])
    c = src[i]
    moved = float(0.0)
    for k in range(6):
        step = wp.static(FACES[k])
        y = x + step
        n = wp.vec3(step)
        face = wp.dot(n, u)
        donor = c
        open_p = p
        if inside(y, d.box.n):
            j = linear(y, d.box.n)
            if d.porosity[j] == 0.0 or core[j] != 0:
                continue
            face = 0.5 * wp.dot(n, u + velocity(flow[j]))
            open_p = wp.min(p, d.porosity[j])
            if face < 0.0:
                donor = src[j]
            moved += face * donor * open_p
    dst[i] = c - moved / p


@wp.kernel
def water_compress_open(d: Level, water: Phase, src: wp.array(dtype=float), dst: wp.array(dtype=float),
                        core: wp.array(dtype=int)):
    i = wp.tid()
    p = d.porosity[i]
    if p == 0.0:
        dst[i] = 0.0
        return
    if core[i] != 0:
        dst[i] = src[i]
        return
    c = src[i]
    x = xyz(i, d.box.n)
    moved = float(0.0)
    for k in range(6):
        y = x + wp.static(FACES[k])
        if not inside(y, d.box.n):
            continue
        j = linear(y, d.box.n)
        pj = d.porosity[j]
        if pj == 0.0 or core[j] != 0:
            continue
        other = src[j]
        lim = wp.max(0.0, wp.min(wp.min(c, 1.0 - c), wp.min(other, 1.0 - other)))
        moved += water.compress * (c - other) * lim * wp.min(p, pj)
    dst[i] = c + moved / p


@wp.kernel
def paint_box(d: Level, lo: wp.vec3, hi: wp.vec3, phi: wp.array(dtype=float)):
    i = wp.tid()
    if d.porosity[i] <= 0.0:
        return
    x = center(d.box, i)
    if x[0] < lo[0] or x[0] > hi[0] or x[1] < lo[1] or x[1] > hi[1] or x[2] < lo[2] or x[2] > hi[2]:
        return
    phi[i] = 1.0


@wp.kernel
def push_phi(d: Level, src: wp.array(dtype=float), dst: wp.array(dtype=float)):
    i = wp.tid()
    dst[i] = src[i]


@wp.kernel
def init_fluid_distance(d: Level, dist: wp.array(dtype=float), closed: wp.array(dtype=int), split: int):
    i = wp.tid()
    dist[i] = 0.0 if connected_fluid(d, i, closed, split) != 0 else 1.0e6


@wp.kernel
def relax_fluid_distance(d: Level, src: wp.array(dtype=float), dst: wp.array(dtype=float)):
    i = wp.tid()
    best = src[i]
    x = xyz(i, d.box.n)
    for k in range(6):
        y = x + wp.static(FACES[k])
        if inside(y, d.box.n):
            best = wp.min(best, src[linear(y, d.box.n)] + 1.0)
    dst[i] = best


@wp.kernel
def clear_ids(ids: wp.array(dtype=int), phi: wp.array(dtype=float)):
    phi[ids[wp.tid()]] = 0.0


@wp.kernel
def spill_phi_gpu(d: Level, dist: wp.array(dtype=float), src: wp.array(dtype=float), dst: wp.array(dtype=float),
                  closed: wp.array(dtype=int), split: int):
    i = wp.tid()
    if d.porosity[i] > 0.0 or src[i] <= 0.0 or (split != 0 and closed[i] != 0):
        return
    x = xyz(i, d.box.n)
    room = float(0.0)
    nsolid = int(0)
    for k in range(6):
        y = x + wp.static(FACES[k])
        if inside(y, d.box.n):
            j = linear(y, d.box.n)
            if split != 0 and closed[j] != 0:
                continue
            if dist[j] < dist[i]:
                pore = d.porosity[j]
                if pore > 0.0:
                    room += wp.max(0.0, 1.0 - src[j]) * pore
                else:
                    nsolid += 1
    give = wp.min(src[i], room) if room > 0.0 else wp.min(src[i], float(nsolid))
    if give <= 0.0:
        return
    wp.atomic_add(dst, i, -give)
    left = give
    if room > 0.0:
        for k in range(6):
            y = x + wp.static(FACES[k])
            if inside(y, d.box.n):
                j = linear(y, d.box.n)
                if split != 0 and closed[j] != 0:
                    continue
                if dist[j] < dist[i] and d.porosity[j] > 0.0:
                    take = wp.min(left, wp.max(0.0, 1.0 - src[j]) * d.porosity[j])
                    if take > 0.0:
                        wp.atomic_add(dst, j, take / d.porosity[j])
                        left -= take
    elif nsolid > 0:
        share = give / float(nsolid)
        for k in range(6):
            y = x + wp.static(FACES[k])
            if inside(y, d.box.n):
                j = linear(y, d.box.n)
                if split != 0 and closed[j] != 0:
                    continue
                if dist[j] < dist[i] and d.porosity[j] == 0.0:
                    wp.atomic_add(dst, j, share)
                    left -= share
    if left > 0.0:
        wp.atomic_add(dst, i, left)


@wp.kernel
def stash_solids(d: Level, src: wp.array(dtype=float), dst: wp.array(dtype=float), extra: wp.array(dtype=float)):
    i = wp.tid()
    if d.porosity[i] == 0.0:
        extra[i] = src[i]
        dst[i] = 0.0
    else:
        extra[i] = 0.0
        dst[i] = src[i]


@wp.kernel
def eject_phi(d: Level, src: wp.array(dtype=float), dst: wp.array(dtype=float),
              closed: wp.array(dtype=int), split: int):
    i = wp.tid()
    if d.porosity[i] > 0.0 or src[i] <= 0.0 or (split != 0 and closed[i] != 0):
        return
    x = xyz(i, d.box.n)
    n = int(0)
    for k in range(6):
        y = x + wp.static(FACES[k])
        if inside(y, d.box.n):
            j = linear(y, d.box.n)
            if d.porosity[j] > 0.0 and (split == 0 or closed[j] == 0):
                n += 1
    if n == 0:
        return
    room = float(0.0)
    for k in range(6):
        y = x + wp.static(FACES[k])
        if inside(y, d.box.n):
            j = linear(y, d.box.n)
            pore = d.porosity[j]
            if pore > 0.0 and (split == 0 or closed[j] == 0):
                room += wp.max(0.0, 1.0 - src[j]) * pore
    give = wp.min(src[i], room)
    if give <= 0.0:
        return
    wp.atomic_add(dst, i, -give)
    left = give
    for k in range(6):
        y = x + wp.static(FACES[k])
        if inside(y, d.box.n):
            j = linear(y, d.box.n)
            pore = d.porosity[j]
            if pore > 0.0 and (split == 0 or closed[j] == 0):
                take = wp.min(left, wp.max(0.0, 1.0 - src[j]) * pore)
                if take > 0.0:
                    wp.atomic_add(dst, j, take / pore)
                    left -= take


@wp.kernel
def hold_phi(d: Level, src: wp.array(dtype=float), dst: wp.array(dtype=float), extra: wp.array(dtype=float)):
    i = wp.tid()
    p = d.porosity[i]
    if p == 0.0:
        dst[i] = 0.0
        extra[i] = 0.0
        return
    c = src[i]
    if c > 1.0:
        dst[i] = 1.0
        extra[i] = (c - 1.0) * p
    elif c < 0.0:
        dst[i] = 0.0
        extra[i] = c * p
    else:
        dst[i] = c
        extra[i] = 0.0


@wp.func
def fluid_neighbors(d: Level, i: int):
    x = xyz(i, d.box.n)
    n = int(0)
    for k in range(6):
        y = x + wp.static(FACES[k])
        if inside(y, d.box.n) and d.porosity[linear(y, d.box.n)] > 0.0:
            n += 1
    return n


@wp.func
def connected_fluid(d: Level, i: int, closed: wp.array(dtype=int), split: int):
    if d.porosity[i] <= 0.0 or (split != 0 and closed[i] != 0):
        return 0
    return 1 if fluid_neighbors(d, i) > 0 else 0


@wp.kernel
def gather_phi_owned(d: Level, sat: wp.array(dtype=float), extra: wp.array(dtype=float),
                     dst: wp.array(dtype=float), owned: wp.array(dtype=int)):
    i = wp.tid()
    p = d.porosity[i]
    if p == 0.0:
        dst[i] = 0.0
        return
    c = sat[i]
    x = xyz(i, d.box.n)
    n = int(0)
    for k in range(6):
        y = x + wp.static(FACES[k])
        if inside(y, d.box.n):
            j = linear(y, d.box.n)
            if d.porosity[j] > 0.0 and owned[j] == owned[i]:
                n += 1
    if n == 0:
        dst[i] = c + extra[i] / p
        return
    for k in range(6):
        y = x + wp.static(FACES[k])
        if not inside(y, d.box.n):
            continue
        j = linear(y, d.box.n)
        if d.porosity[j] == 0.0 or owned[j] != owned[i]:
            continue
        give = extra[j]
        nj = int(0)
        qpos = xyz(j, d.box.n)
        for q in range(6):
            z = qpos + wp.static(FACES[q])
            if inside(z, d.box.n):
                m = linear(z, d.box.n)
                if d.porosity[m] > 0.0 and owned[m] == owned[j]:
                    nj += 1
        if give != 0.0 and nj > 0:
            c = c + give / float(nj) / p
    dst[i] = c


@wp.kernel
def gather_phi(d: Level, sat: wp.array(dtype=float), extra: wp.array(dtype=float), dst: wp.array(dtype=float)):
    i = wp.tid()
    p = d.porosity[i]
    if p == 0.0:
        dst[i] = 0.0
        return
    c = sat[i]
    n = fluid_neighbors(d, i)
    if n == 0:
        dst[i] = c + extra[i] / p
        return
    x = xyz(i, d.box.n)
    for k in range(6):
        y = x + wp.static(FACES[k])
        if not inside(y, d.box.n):
            continue
        j = linear(y, d.box.n)
        if d.porosity[j] == 0.0:
            continue
        give = extra[j]
        nj = fluid_neighbors(d, j)
        if give != 0.0 and nj > 0:
            c = c + give / float(nj) / p
    dst[i] = c


@wp.func
def open_neighbors(d: Level, core: wp.array(dtype=int), i: int):
    x = xyz(i, d.box.n)
    n = int(0)
    for k in range(6):
        y = x + wp.static(FACES[k])
        if inside(y, d.box.n):
            j = linear(y, d.box.n)
            if d.porosity[j] > 0.0 and core[j] == 0:
                n += 1
    return n


@wp.kernel
def gather_phi_open(d: Level, sat: wp.array(dtype=float), extra: wp.array(dtype=float),
                    dst: wp.array(dtype=float), core: wp.array(dtype=int)):
    i = wp.tid()
    p = d.porosity[i]
    if p == 0.0:
        dst[i] = 0.0
        return
    if core[i] != 0:
        dst[i] = sat[i] + extra[i] / p
        return
    c = sat[i]
    n = open_neighbors(d, core, i)
    if n == 0:
        dst[i] = c + extra[i] / p
        return
    x = xyz(i, d.box.n)
    for k in range(6):
        y = x + wp.static(FACES[k])
        if not inside(y, d.box.n):
            continue
        j = linear(y, d.box.n)
        if d.porosity[j] == 0.0 or core[j] != 0:
            continue
        give = extra[j]
        nj = open_neighbors(d, core, j)
        if give != 0.0 and nj > 0:
            c = c + give / float(nj) / p
    dst[i] = c


@wp.kernel
def keep_solid_extra(d: Level, extra: wp.array(dtype=float)):
    i = wp.tid()
    if d.porosity[i] > 0.0:
        extra[i] = 0.0


@wp.kernel
def place_solid_extra(d: Level, dist: wp.array(dtype=float), phi: wp.array(dtype=float),
                      src: wp.array(dtype=float), dst: wp.array(dtype=float), hops: int):
    i = wp.tid()
    give = src[i]
    if give <= 0.0:
        return
    if d.porosity[i] > 0.0:
        wp.atomic_add(dst, i, give)
        return
    pos = i
    for _step in range(hops):
        x = xyz(pos, d.box.n)
        best = pos
        best_d = dist[pos]
        for k in range(6):
            y = x + wp.static(FACES[k])
            if inside(y, d.box.n):
                j = linear(y, d.box.n)
                if dist[j] < best_d:
                    best = j
                    best_d = dist[j]
        if best == pos:
            break
        pos = best
        if d.porosity[pos] > 0.0:
            wp.atomic_add(phi, pos, give / d.porosity[pos])
            return
    wp.atomic_add(dst, pos, give)


@wp.kernel
def add_solid_extra(d: Level, src: wp.array(dtype=float), dst: wp.array(dtype=float)):
    i = wp.tid()
    if d.porosity[i] == 0.0 and src[i] > 0.0:
        dst[i] = dst[i] + src[i]


@wp.kernel
def return_phi(d: Level, phi: wp.array(dtype=float), extra: wp.array(dtype=float)):
    i = wp.tid()
    p = d.porosity[i]
    if p > 0.0:
        phi[i] = phi[i] + extra[i] / p


@wp.kernel
def vent_phi(d: Level, dist: wp.array(dtype=float), src: wp.array(dtype=float), dst: wp.array(dtype=float),
             closed: wp.array(dtype=int), split: int):
    i = wp.tid()
    p = d.porosity[i]
    dst[i] = src[i]
    if p <= 0.0 or src[i] <= 1.0 or fluid_neighbors(d, i) > 0:
        return
    if split != 0 and closed[i] != 0:
        return
    x = xyz(i, d.box.n)
    best = dist[i]
    jbest = int(-1)
    for k in range(6):
        y = x + wp.static(FACES[k])
        if inside(y, d.box.n):
            j = linear(y, d.box.n)
            if split != 0 and closed[j] != 0:
                continue
            if dist[j] < best:
                best = dist[j]
                jbest = j
    if jbest < 0:
        return
    excess = (src[i] - 1.0) * p
    wp.atomic_add(dst, i, -(src[i] - 1.0))
    pore = d.porosity[jbest]
    if pore > 0.0:
        wp.atomic_add(dst, jbest, excess / pore)
    else:
        wp.atomic_add(dst, jbest, excess)
# endregion water


# region fsi
@wp.func
def wet_column(d: Level, phi: wp.array(dtype=float), pos: wp.vec3i):
    submerged = int(0)
    zlev = pos[2]
    for _rise in range(128):
        if zlev < d.box.n[2] and submerged == 0:
            for q in range(4):
                dx = 1
                dy = 0
                if q == 1:
                    dx = -1
                elif q == 2:
                    dx = 0
                    dy = 1
                elif q == 3:
                    dx = 0
                    dy = -1
                xwalk = pos[0]
                ywalk = pos[1]
                open_face = int(0)
                for _walk in range(64):
                    xwalk = xwalk + dx
                    ywalk = ywalk + dy
                    y = wp.vec3i(xwalk, ywalk, zlev)
                    if submerged == 0 and inside(y, d.box.n):
                        j = linear(y, d.box.n)
                        if d.porosity[j] > 0.0:
                            open_face = 1
                            if phi[j] > 0.5:
                                submerged = 1
                        elif open_face != 0:
                            xwalk = d.box.n[0]
                            ywalk = d.box.n[1]
        zlev = zlev + 1
    return submerged


@wp.kernel
def fsi_force(d: Level, db: Medium, a: State, owner: wp.array(dtype=int), dynamic: wp.array(dtype=int),
              com: wp.array(dtype=wp.vec3), force: wp.array(dtype=float), torque: wp.array(dtype=float),
              phi: wp.array(dtype=float), wet: int, scale: float, rho_w: float):
    i = wp.tid()
    body = owner[i]
    if body < 0 or dynamic[body] == 0 or d.porosity[i] >= 1.0:
        return
    pos = xyz(i, d.box.n)
    h = d.box.h
    area = h * h
    x = center(d.box, i)
    f = wp.vec3(0.0)
    for k in range(6):
        step = wp.static(FACES[k])
        y = pos + step
        if not inside(y, d.box.n):
            continue
        j = linear(y, d.box.n)
        if d.porosity[j] == 0.0:
            continue
        n = wp.vec3(step)
        t = a.air[j][0]
        dr = a.flow[j][3]
        thermo = db.ambient / t - 1.0
        if wet != 0 and phi[j] > 0.5:
            thermo = 0.0
        pressure = (dr - thermo) * (RHO * scale * scale / 3.0)
        f -= n * (pressure * area)
        urel = velocity(a.flow[j]) * scale - d.wall[i] * scale
        tang = urel - n * wp.dot(urel, n)
        mu = viscosity(t, db.ambient) * RHO * db.ambient / wp.max(t, 1.0)
        f += tang * (mu * area / h)
    if wet != 0 and wet_column(d, phi, pos) != 0:
        f[2] += rho_w * GRAVITY * h * h * h * (1.0 - d.porosity[i])
    arm = x - com[body]
    tq = wp.cross(arm, f)
    for axis in range(3):
        wp.atomic_add(force, body * 3 + axis, f[axis])
        wp.atomic_add(torque, body * 3 + axis, tq[axis])


@wp.kernel
def submerged_volume(d: Level, owner: wp.array(dtype=int), dynamic: wp.array(dtype=int),
                     phi: wp.array(dtype=float), vsub: wp.array(dtype=float)):
    i = wp.tid()
    body = owner[i]
    if body < 0 or dynamic[body] == 0 or d.porosity[i] >= 1.0:
        return
    if wet_column(d, phi, xyz(i, d.box.n)) != 0:
        wp.atomic_add(vsub, body, d.box.h * d.box.h * d.box.h * (1.0 - d.porosity[i]))


@wp.kernel
def fsi_euler(force: wp.array(dtype=float), torque: wp.array(dtype=float), mass: wp.array(dtype=float),
              volume: wp.array(dtype=float), vsub: wp.array(dtype=float), inv_i: wp.array(dtype=float),
              vel: wp.array(dtype=wp.vec3), omega: wp.array(dtype=wp.vec3), dt: float, h: float,
              rho_w: float, added: float):
    k = wp.tid()
    m = mass[k]
    if m <= 0.0:
        vel[k] = wp.vec3(0.0)
        omega[k] = wp.vec3(0.0)
        return
    m_eff = m + added * rho_w * vsub[k]
    f = wp.vec3(force[3 * k], force[3 * k + 1], force[3 * k + 2])
    f[2] += -m * GRAVITY + volume[k] * RHO * GRAVITY
    tq = wp.vec3(torque[3 * k], torque[3 * k + 1], torque[3 * k + 2])
    vel[k] = vel[k] + f / m_eff * dt
    omega[k] = omega[k] + tq * inv_i[k] * dt
    cap = 0.5 * h
    speed = wp.length(vel[k]) * dt
    if speed > cap:
        vel[k] *= cap / speed
    ang = wp.length(omega[k]) * dt
    if ang > 0.15:
        omega[k] *= 0.15 / ang
# endregion fsi


# region fea
@wp.func
def solid_at(d: Level, p: wp.vec3i):
    if not inside(p, d.box.n):
        return 0
    j = linear(p, d.box.n)
    if d.mat[j] == 0 or d.porosity[j] >= 1.0:
        return 0
    return 1


@wp.func
def taken(d: Level, u: wp.array(dtype=wp.vec3), p: wp.vec3i, fallback: wp.vec3):
    if solid_at(d, p) == 0:
        return fallback
    return u[linear(p, d.box.n)]


@wp.func
def div_at(d: Level, u: wp.array(dtype=wp.vec3), p: wp.vec3i):
    if solid_at(d, p) == 0:
        return 0.0
    here = u[linear(p, d.box.n)]
    acc = float(0.0)
    h = d.box.h
    for axis in range(3):
        e = wp.static(FACES[2 * axis])
        em = wp.static(FACES[2 * axis + 1])
        up = taken(d, u, p + e, here)
        um = taken(d, u, p + em, here)
        acc += (up[axis] - um[axis]) * 0.5 / h
    return acc


@wp.kernel
def elastic_jacobi(d: Level, a: State, u0: wp.array(dtype=wp.vec3), u1: wp.array(dtype=wp.vec3),
                   fixed: wp.array(dtype=int), young: wp.array(dtype=float), nu: wp.array(dtype=float),
                   alpha: wp.array(dtype=float), tref: wp.array(dtype=float), scale: float, ambient: float):
    i = wp.tid()
    pos = xyz(i, d.box.n)
    if solid_at(d, pos) == 0 or fixed[i] != 0 or young[d.mat[i]] <= 0.0:
        u1[i] = wp.vec3(0.0)
        return
    m = d.mat[i]
    nup = nu[m]
    mu = young[m] / (2.0 * (1.0 + nup))
    lam = young[m] * nup / ((1.0 + nup) * wp.max(1.0 - 2.0 * nup, 0.05))
    h = d.box.h
    here = u0[i]
    lap = wp.vec3(0.0)
    gdiv = wp.vec3(0.0)
    gT = wp.vec3(0.0)
    force = wp.vec3(0.0)
    for axis in range(3):
        e = wp.static(FACES[2 * axis])
        em = wp.static(FACES[2 * axis + 1])
        up = taken(d, u0, pos + e, here)
        um = taken(d, u0, pos + em, here)
        lap += up + um - here * 2.0
        gdiv[axis] = (div_at(d, u0, pos + e) - div_at(d, u0, pos + em)) * 0.5 / h
        tp = a.solid[linear(pos + e, d.box.n)][0] if solid_at(d, pos + e) != 0 else a.solid[i][0]
        tm = a.solid[linear(pos + em, d.box.n)][0] if solid_at(d, pos + em) != 0 else a.solid[i][0]
        gT[axis] = (tp - tm) * 0.5 / h
        for side in range(2):
            step = e if side == 0 else em
            y = pos + step
            if not inside(y, d.box.n):
                continue
            j = linear(y, d.box.n)
            if d.porosity[j] == 0.0 or d.mat[j] != 0:
                continue
            n = wp.vec3(step)
            t = wp.max(a.air[j][0], 1.0)
            thermo = ambient / t - 1.0
            pressure = (a.flow[j][3] - thermo) * (RHO * scale * scale / 3.0)
            force -= n * (pressure / h)
            urel = velocity(a.flow[j]) * scale - d.wall[i] * scale
            tang = urel - n * wp.dot(urel, n)
            mu_f = viscosity(t, ambient) * RHO * ambient / t
            force += tang * (mu_f / (h * h))
    lap /= h * h
    stiff = 3.0 * lam + 2.0 * mu
    residual = lap * mu + gdiv * (lam + mu) - gT * (stiff * alpha[m]) + force
    delta = residual * (0.15 * h * h / (lam + 2.0 * mu))
    mag = wp.length(delta)
    limit = 0.25 * h
    if mag > limit:
        delta *= limit / mag
    u1[i] = here + delta


@wp.kernel
def elastic_stress(d: Level, a: State, u: wp.array(dtype=wp.vec3), vm: wp.array(dtype=float),
                   young: wp.array(dtype=float), nu: wp.array(dtype=float), alpha: wp.array(dtype=float),
                   tref: wp.array(dtype=float)):
    i = wp.tid()
    pos = xyz(i, d.box.n)
    if solid_at(d, pos) == 0 or young[d.mat[i]] <= 0.0:
        vm[i] = 0.0
        return
    m = d.mat[i]
    nup = nu[m]
    mu = young[m] / (2.0 * (1.0 + nup))
    lam = young[m] * nup / ((1.0 + nup) * wp.max(1.0 - 2.0 * nup, 0.05))
    h = d.box.h
    here = u[i]
    exx = float(0.0)
    eyy = float(0.0)
    ezz = float(0.0)
    exy = float(0.0)
    exz = float(0.0)
    eyz = float(0.0)
    for axis in range(3):
        e = wp.static(FACES[2 * axis])
        em = wp.static(FACES[2 * axis + 1])
        deriv = (taken(d, u, pos + e, here) - taken(d, u, pos + em, here)) * (0.5 / h)
        if axis == 0:
            exx = deriv[0]
            exy = deriv[1]
            exz = deriv[2]
        elif axis == 1:
            eyy = deriv[1]
            exy = 0.5 * (exy + deriv[0])
            eyz = deriv[2]
        else:
            ezz = deriv[2]
            exz = 0.5 * (exz + deriv[0])
            eyz = 0.5 * (eyz + deriv[1])
    eth = alpha[m] * (a.solid[i][0] - tref[m])
    exx -= eth
    eyy -= eth
    ezz -= eth
    tr = exx + eyy + ezz
    sxx = lam * tr + 2.0 * mu * exx
    syy = lam * tr + 2.0 * mu * eyy
    szz = lam * tr + 2.0 * mu * ezz
    sxy = 2.0 * mu * exy
    sxz = 2.0 * mu * exz
    syz = 2.0 * mu * eyz
    vm[i] = wp.sqrt(0.5 * ((sxx - syy) * (sxx - syy) + (syy - szz) * (syy - szz) + (szz - sxx) * (szz - sxx))
                    + 3.0 * (sxy * sxy + sxz * sxz + syz * syz))
# endregion fea


@wp.kernel
def validate(d: Level, a: State, bad: wp.array(dtype=int)):
    i = wp.tid()
    v = a.flow[i]
    g = a.gas[i]
    if not (wp.isfinite(wp.dot(v, v)) and v[3] > -1.0 and wp.isfinite(wp.dot(g, g))
            and g[1] >= 0.0 and g[2] >= 0.0 and g[3] >= 0.0 and a.air[i][0] > 0.0
            and a.solid[i][0] > 0.0 and wp.isfinite(d.energy[i]) and wp.isfinite(d.fuel[i])
            and wp.isfinite(d.burned[i]) and wp.isfinite(wp.dot(d.power[i], d.power[i]))):
        wp.atomic_max(bad, 0, 1)
    for s in range(d.species):
        if not wp.isfinite(a.dye[s, i]):
            wp.atomic_max(bad, 0, 1)


@wp.kernel
def retime(a: State, ratio: float):
    i = wp.tid()
    old = a.flow[i]
    equilibrium(a, i, pack(velocity(old) * ratio, old[3] * ratio * ratio))


@dataclass
class Source:
    kind: str
    pos: np.ndarray
    rot: np.ndarray
    size: np.ndarray
    a: float
    b: float | None


class Materials:
    def __init__(self, cfg):
        w = cfg["world"]
        self.ambient = w["ambient_c"]
        air = dict(density=RHO, cp=[(14, 1006.37), (226.85, 1029.87), (526.85, 1098.69),
                                    (726.85, 1140.95), (1026.85, 1187.83), (1326.85, 1219.11)])
        rows = [air, *cfg["materials"]]
        self.ids = {r["name"]: i for i, r in enumerate(rows) if i}
        self.pore = np.array([r.get("void", 0.0) for r in rows], np.float32)
        self.capacity = np.array([r["density"] * r.get("heating_value", 0.0) / HEAT for r in rows])
        self.density = np.array([r["density"] for r in rows], np.float64)
        self.temperatures = np.linspace(-173.15, 5000.0, 8192)
        t = self.temperatures
        kelvin = t + K
        self.energy = []
        curves, indices, laws = [], [], []
        for i, m in enumerate(rows):
            cp = m["density"] * np.interp(t, *zip(*m["cp"]))
            k = (np.interp(t, *zip(*m["conductivity"])) if i else
                 0.0241 * (kelvin / 273.0) ** 1.5 * 467.0 / (kelvin + 194.0))
            energy = np.r_[0.0, np.cumsum((cp[1:] + cp[:-1]) * (0.5 * (t[1] - t[0])))]
            energy -= np.interp(self.ambient, t, energy)
            self.energy.append(energy)
            samples = np.linspace(energy[0], energy[-1], len(t))
            indices.append((energy[0], 1.0 / (samples[1] - samples[0])))
            curves.append(np.column_stack([np.interp(samples, energy, v) for v in (kelvin, k, cp)]))
            rate = m.get("rate", 0.0)
            ignition = m.get("ignition_c", 0.0)
            laws.append((ignition + K, 1 / (m["hot_c"] - ignition) if rate else 0.0, rate, m.get("soot_yield", 0.0)))
        db = self.db = Medium()
        db.table = wp.array(np.array(curves, np.float32), dtype=wp.vec3)
        db.index = wp.array(indices, dtype=wp.vec2)
        db.surface = wp.array([(m.get("emissivity", 0.9), m.get("particle_mm", 0.0) * 0.001, p)
                               for m, p in zip(rows, self.pore)], dtype=wp.vec3)
        db.reaction = wp.array(laws, dtype=wp.vec4)
        db.ambient = self.ambient + K
        ignition = w.get("gas_ignition_c", 376.85)
        db.oxidation = wp.vec3(ignition + K, 1 / (w.get("gas_hot_c", 826.85) - ignition), w.get("oxidation_rate", 240.0))
        db.soot = wp.vec2(w.get("gas_soot_yield", 0.012), w.get("soot_oxidation", 6.0))
        spec = cfg.get("structural", {})
        default = {"E": 3.0e10, "nu": 0.25, "alpha": 1.0e-5, "T_ref_c": self.ambient}
        default.update(spec.get("default", {}))
        young, nu, alpha, tref = [], [], [], []
        for i, m in enumerate(rows):
            row = dict(default)
            if i == 0:
                row["E"] = 0.0
            else:
                row.update(spec.get(m["name"], {}))
            row["nu"] = min(float(row["nu"]), 0.45)
            young.append(float(row["E"]))
            nu.append(float(row["nu"]))
            alpha.append(float(row["alpha"]))
            tref.append(float(row["T_ref_c"]) + K)
        self.young = wp.array(np.array(young, np.float32), dtype=float)
        self.nu = wp.array(np.array(nu, np.float32), dtype=float)
        self.alpha = wp.array(np.array(alpha, np.float32), dtype=float)
        self.tref = wp.array(np.array(tref, np.float32), dtype=float)
        fluid = cfg["water"]
        phase = self.phase = Phase()
        phase.rho = float(fluid["density"])
        phase.boil = float(fluid["boil_c"]) + K
        phase.latent = float(fluid["latent"])
        phase.exchange = float(fluid["gas_exchange"])
        phase.compress = float(fluid["compress"])
        self.bound_sweeps = int(fluid["bound_sweeps"])
        phase.nucleate_h = float(fluid["nucleate_h"])
        phase.film_h = float(fluid["film_h"])
        phase.leidenfrost = float(fluid["leidenfrost_c"]) + K
        phase.chf = float(fluid["chf_wm2"])
        phase.film_eps = float(fluid["film_emissivity"])
        self.rho_w = phase.rho
        self.added_mass = float(fluid["added_mass"])
        self.drag_cd = float(fluid["drag_cd"])
        self.water_rgb = tuple(fluid["color"])

    def H(self, m, c):
        return np.interp(c, self.temperatures, self.energy[m])


def plan(bounds, sources, wind, ground, thermal, args, device):
    lo, hi = bounds
    span = hi - lo
    L = np.clip(max(span[2], 0.45 * min(span[:2])), 0.4, 2.2)
    lateral = max(0.65, 1.35 * L)
    direction = wind[:2] / max(np.linalg.norm(wind), 1e-8)
    projection = np.stack((-direction, direction))
    margins = lateral + np.maximum(projection, 0) * (4.8 * L - lateral)
    margins += np.maximum(-projection, 0) * (max(0.6, 1.3 * L) - lateral)
    outer_lo, outer_hi = lo.copy(), hi.copy()
    for s in sources:
        extent = abs(s.rot) @ s.size
        outer_lo = np.minimum(outer_lo, s.pos - extent)
        outer_hi = np.maximum(outer_hi, s.pos + extent)
    nested = not args.no_refine
    budget = (1_800_000 if thermal else 1_600_000) * np.clip(device.total_memory / (6 * 2**30), 0.35, 4.0)
    h = args.cell * 0.001 * (2 if nested else 1)
    if nested:
        def patch(pad):
            extra = h + pad * (np.maximum(h, 0.08 * span) + np.minimum(0.4, 0.35 * L) * np.abs(np.r_[direction, 0.0]))
            extra[2] = h + pad * max(h, 0.15 * span[2])
            start = np.floor((lo - extra) / h).astype(int)
            if ground["enabled"]:
                start[2] = min(-1, int(np.floor(lo[2] / h)) - 1)
            end = np.ceil((hi + extra) / h).astype(int)
            return start, end
        while True:
            start, end = patch(0.0)
            cells = 8 * np.prod(end - start)
            if cells <= budget:
                break
            h = max(h + 0.01, math.ceil(100 * h * (cells / budget) ** (1 / 3)) / 100)
        for pad in np.linspace(1.0, 0.0, 17):
            start, end = patch(pad)
            if 8 * np.prod(end - start) <= budget:
                break
    depth = min(ground["depth_m"], max(0.3, 3 * h) if thermal else 2 * h) if ground["enabled"] else lateral
    padding = np.array([[*margins[0], depth], [*margins[1], max(0.9, (2 if thermal else 1.5) * L)]])
    minimum = np.full((2, 3), max(0.4, 3 * h))
    if ground["enabled"]:
        minimum[0, 2] = depth
    limit = np.clip(3 * np.prod(np.ceil(span / h)), 180_000 if thermal and nested else 550_000,
                    580_000 if thermal and nested else 1_150_000)
    for blend in np.linspace(1.0, 0.0, 33):
        left, right = minimum + blend * np.maximum(0.0, padding - minimum)
        low = np.floor(np.minimum(lo - left, outer_lo - 2 * h) / h).astype(int)
        high = np.ceil(np.maximum(hi + right, outer_hi + 2 * h) / h).astype(int)
        if nested:
            low, high = np.minimum(low, start - 1), np.maximum(high, end + 1)
        if np.prod(high - low) <= limit:
            break
    yield low * h, high - low, h
    if nested:
        yield start * h, 2 * (end - start), h * 0.5


def device_ids(ids):
    return wp.array(np.asarray(ids, np.int32), dtype=int)


def new_state(n):
    a = State()
    a.f = wp.zeros(19 * n, dtype=wp.float16)
    a.flow = wp.zeros(n, dtype=wp.vec4)
    a.gas = wp.empty(n, dtype=wp.vec4)
    a.air = wp.empty(n, dtype=wp.vec3)
    a.solid = wp.empty_like(a.air)
    a.dye = wp.zeros((1, 1), dtype=float)
    return a


class Grid:
    def __init__(self, lo, shape, h, soil, wall_cells, fine):
        self.lo, self.shape, self.h, self.high = lo, shape, h, lo + shape * h
        n = self.count = int(shape.prod())
        self.vol = tuple(map(int, shape[::-1]))
        self.wall_cells = wall_cells
        self.d = d = Level()
        d.box.n, d.box.lo, d.box.h = wp.vec3i(*shape.tolist()), wp.vec3(*lo.tolist()), h
        d.species = 0
        d.wind = wp.zeros(1, dtype=wp.vec3)
        d.wall = wp.zeros(n, dtype=wp.vec3)
        d.mat, d.porosity = wp.empty(n, dtype=int), wp.empty(n, dtype=float)
        d.energy, d.fuel, d.burned = (wp.zeros(n, dtype=wp.float64) for _ in range(3))
        d.vapor, d.radiation = (wp.zeros(n, dtype=float) for _ in range(2))
        d.power = wp.zeros(n, dtype=wp.vec2)
        self.states = (new_state(n), new_state(n))
        self.base = np.zeros(n, np.int32)
        if soil:
            self.base.reshape(self.vol)[lo[2] + h * (np.arange(shape[2]) + 0.5) < 0] = soil
        self.mat = self.base.copy()
        self.owner = np.full(n, -1, np.int32)
        self.p = np.ones(n, np.float32)
        self.cover = {}
        self.shell = np.ones(self.vol, bool)
        self.shell[1:-1, 1:-1, 1:-1] = False
        self.fine = fine
        self.offset = np.array([1, shape[0], shape[0] * shape[1]], np.int32)
        self.history = None
        self.phi = None
        self.u0 = self.u1 = self.vm = self.fixed = None
        self.owner_d = None

    def cells(self, lo, hi):
        a = np.maximum(np.floor((lo - self.lo) / self.h).astype(int), 0)
        b = np.minimum(np.ceil((hi - self.lo) / self.h).astype(int), self.shape)
        x, y, z = (np.arange(i, j, dtype=np.int32) for i, j in zip(a, b))
        return (x + self.offset[1] * y[:, None] + self.offset[2] * z[:, None, None]).ravel()

    def centers(self, ids):
        return self.lo + (np.column_stack(np.unravel_index(ids, self.vol)[::-1]) + 0.5) * self.h

    def indices(self, pts):
        ijk = np.floor((pts - self.lo) / self.h).astype(np.int32)
        return np.clip(ijk, 0, self.shape - 1) @ self.offset

    def raster(self, k, mesh, lo, hi, sign):
        margin = max(1.1, self.wall_cells * 0.5 + 0.05) * self.h
        ids = self.cells(lo - margin, hi + margin)
        if len(ids):
            frac = wp.empty(len(ids), dtype=float)
            wp.launch(voxelize, len(ids), [mesh.id, self.d.box, device_ids(ids), self.wall_cells, sign, frac])
            fill = frac.numpy()
            hit = fill > 0
            self.cover[k] = (ids[hit], fill[hit])
        else:
            self.cover[k] = (ids, np.empty(0, np.float32))

    def geometry(self, solver, changes, initial):
        db, d = solver.materials, self.d
        affected = np.full(self.count, initial, bool)
        if not initial:
            for k, (old, new) in changes.items():
                affected[self.cells(*old)] = True
                affected[self.cells(*new)] = True
        dirty = np.flatnonzero(affected)
        old_owner = self.owner.copy()
        old_p = self.p.copy()
        self.owner[dirty] = -1
        self.mat[dirty] = self.base[dirty]
        self.p[dirty] = 1.0 - (self.mat[dirty] != 0) * (1.0 - db.pore[self.mat[dirty]])
        for k, (cells, share) in self.cover.items():
            use = affected[cells] & (share >= 1.0 - self.p[cells])
            ids = cells[use]
            m = solver.mids[k]
            self.owner[ids], self.mat[ids] = k, m
            self.p[ids] = 1.0 - share[use] * (1.0 - db.pore[m])
        if solver.water_boxes:
            pts = self.centers(np.arange(self.count, dtype=np.int32))
            soil = solver.materials.ids["Soil"]
            wall = np.zeros(self.count, bool)
            for lo, hi in solver.water_boxes:
                inside = ((pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0])
                          & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1]))
                near = ((pts[:, 0] >= lo[0] - self.h) & (pts[:, 0] <= hi[0] + self.h)
                        & (pts[:, 1] >= lo[1] - self.h) & (pts[:, 1] <= hi[1] + self.h))
                wall |= near & ~inside & (pts[:, 2] >= 0.0)
            wall &= self.owner < 0
            self.p[wall] = 0.0
            self.mat[wall] = soil
        d.mat.assign(self.mat)
        d.porosity.assign(self.p)
        if solver.phi_ready and self.phi is not None and not initial:
            slot = 0 if self.fine else solver.slot
            phi = self.phi[slot].numpy()
            volume = phi.astype(np.float64) * old_p.astype(np.float64)
            opened = self.p > 0.0
            phi_new = np.zeros(self.count, np.float32)
            extra = np.zeros(self.count, np.float32)
            raw = np.zeros(self.count, np.float64)
            raw[opened] = volume[opened] / self.p[opened]
            phi_new[opened] = np.minimum(raw[opened], 1.0).astype(np.float32)
            extra[opened] = (np.maximum(raw[opened] - 1.0, 0.0) * self.p[opened]).astype(np.float32)
            phi_new[~opened] = volume[~opened].astype(np.float32)
            self.phi[0].assign(phi_new)
            self.phi_extra.assign(extra)
            held, nxt = self.phi_extra, self.phi_tmp
            hops = int(max(self.shape)) + 2
            for _hop in range(hops):
                nxt.zero_()
                wp.launch(hop_extra, self.count, [self.d, self.phi[0], held, nxt])
                held, nxt = nxt, held
            wp.launch(return_phi, self.count, [self.d, self.phi[0], held])
            self.phi[1].assign(self.phi[0].numpy())
        wall = np.zeros((self.count, 3), np.float32)
        if initial:
            energy = np.zeros(self.count, np.float64)
            fuel = db.capacity[self.mat]
            reset_ids = dirty
        else:
            energy, fuel = d.energy.numpy().copy(), d.fuel.numpy().copy()
            before = np.column_stack((energy, fuel))
            changed = old_owner != self.owner
            energy[changed], fuel[changed] = 0.0, db.capacity[self.mat[changed]]
            reset_ids = np.flatnonzero(changed | ((self.p == 0) != (old_p == 0)))
        gases = np.zeros(len(reset_ids), np.float32)
        for k, body in enumerate(solver.bodies):
            m = solver.mids[k]
            new = np.flatnonzero(self.owner == k)
            gases[self.owner[reset_ids] == k] = db.H(0, body["initial_c"])
            if initial:
                energy[new] = db.H(m, body["initial_c"])
                continue
            if not len(new) or (k not in changes and not np.any(changed[new])):
                continue
            pose = np.asarray(body.matrix_world)
            transform = solver.poses[k] @ np.linalg.inv(pose)
            pts = self.centers(new)
            prior = pts @ transform[:3, :3].T + transform[:3, 3]
            motion = (pts - prior) * (FPS / solver.scale)
            wall[new] = motion / np.maximum(1.0, np.linalg.norm(motion, axis=1, keepdims=True) / 0.14)
            if not solver.thermal:
                continue
            old = np.flatnonzero(old_owner == k)
            if len(old):
                donor = self.indices(prior)
                values = before[donor].copy()
                missed = old_owner[donor] != k
                if np.any(missed):
                    miss_pts = prior[missed]
                    base = np.clip(np.floor((miss_pts - self.lo) / self.h).astype(int), 1, self.shape - 2)
                    pick = donor[missed].copy()
                    found = np.zeros(len(miss_pts), bool)
                    for dz in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            for dx in (-1, 0, 1):
                                ids = self.indices(self.lo + (base + (dx, dy, dz) + 0.5) * self.h)
                                hit = (~found) & (old_owner[ids] == k)
                                pick[hit] = ids[hit]
                                found |= hit
                    values[missed] = before[pick]
                vol_old = 1.0 - old_p[old]
                vol_new = 1.0 - self.p[new]
                mass_new = float(vol_new.sum())
                for c in range(2):
                    held = float(vol_old @ before[old, c])
                    got = float(vol_new @ values[:, c])
                    if mass_new > 0.0:
                        values[:, c] += (held - got) / mass_new
                energy[new], fuel[new] = values.T
            else:
                energy[new] = db.H(m, body["initial_c"])
        d.energy.assign(energy)
        d.fuel.assign(fuel)
        d.wall.assign(wall)
        slot = 0 if self.fine else solver.slot
        a, b = self.states[slot], self.states[1 - slot]
        if len(reset_ids):
            if not initial:
                wp.copy(b.flow, a.flow)
            wp.launch(reset, len(reset_ids), [d, db.db, device_ids(reset_ids), a,
                                              wp.array(gases, dtype=float), b.flow, int(initial)])
            if solver.dilate and self.history is not None:
                wp.launch(remember, len(reset_ids), [a, self.history, device_ids(reset_ids)])
        if initial:
            wp.copy(b.flow, a.flow)
            wp.copy(b.gas, a.gas)
            wp.copy(b.air, a.air)
            wp.copy(b.solid, a.solid)
        elif len(dirty):
            wp.launch(refresh_solids, len(dirty), [d, db.db, a, b, device_ids(dirty)])
        self.classify()

    def classify(self):
        air = (self.p > 0).reshape(self.vol)
        active = air & ~self.shell if self.fine else air
        core = (self.p == 1).reshape(self.vol) & ~self.shell & (self.lookup.reshape(self.vol) < 0)
        nz, ny, nx = self.vol
        for ex, ey, ez in AXES:
            for s in (-1, 1):
                x, y, z = s * ex, s * ey, s * ez
                core[1:-1, 1:-1, 1:-1] &= air[1 + z:nz - 1 + z, 1 + y:ny - 1 + y, 1 + x:nx - 1 + x]
        self.fast = device_ids(np.flatnonzero(core))
        self.edge = device_ids(np.flatnonzero(active & ~core))
        self.solids = device_ids(np.flatnonzero(self.mat))
        if self.fine:
            self.ghost = device_ids(np.flatnonzero(self.shell))

    def sources(self, solver):
        d, h = self.d, self.h
        d.dt = h / solver.scale
        d.wind.assign((solver.wind / solver.scale).astype(np.float32).reshape(1, 3))
        d.thermal = int(solver.thermal)
        groups = []
        for s in solver.sources:
            extent = np.abs(s.rot) @ s.size + 2 * h
            ids = self.cells(s.pos - extent, s.pos + extent)
            x = (self.centers(ids) - s.pos) @ s.rot
            if s.kind in ("heat", "porous"):
                overlap = np.minimum(s.size, x + 0.5 * h) - np.maximum(-s.size, x - 0.5 * h)
                w = np.maximum(0.0, overlap / h).prod(1)
            elif s.kind == "species":
                r = np.linalg.norm(x, axis=1) / max(s.size[0], 1.1 * h)
                w = np.where(r < 1.0, 1.0 - 0.65 * r, 0.0)
            else:
                r = np.linalg.norm(x[:, :2], axis=1) / max(s.size[0], h)
                u = np.clip(2 * r - 1.0, 0.0, 1.0)
                w = (1 - u * u * (3 - 2 * u)) * (np.abs(x[:, 2] - 0.5 * h) <= 1.01 * h)
            groups.append((s, ids[w > 0], w[w > 0]))
        lookup = self.lookup = np.full(self.count, -1, np.int32)
        for _, ids, _ in groups:
            lookup[ids] = 0
        count = np.count_nonzero(lookup == 0)
        lookup[lookup == 0] = np.arange(count, dtype=np.int32)
        forcing = np.zeros((max(1, count), 4, 4), np.float32)
        weight = np.zeros(len(forcing))
        diffusion = []
        rates = []
        for s, ids, w in groups:
            ix = lookup[ids]
            direction = s.rot[:, 2]
            if s.kind == "jet":
                weight[ix] += w
                forcing[ix, 0, :3] += (s.a / solver.scale) * w[:, None] * direction
                forcing[ix, 0, 3] = np.maximum(forcing[ix, 0, 3], 0.85 * w)
                temp = solver.materials.ambient if s.b is None else s.b
                forcing[ix, 3, 3] += solver.materials.H(0, temp) * w
            elif s.kind == "outlet":
                dp = s.a / (RHO * solver.scale**2)
                forcing[ix, 1, :3] -= np.clip(dp * 0.5, -0.04, 0.04) * w[:, None] * direction
                forcing[ix, 1, 3] += np.clip(3 * dp, -0.08, 0.08) * w
                forcing[ix, 2, 2] = np.maximum(forcing[ix, 2, 2], 0.45 * w)
            elif s.kind == "porous":
                forcing[ix, 2, :2] += w[:, None] * np.array([s.a, s.b])
            elif s.kind == "heat":
                if s.b is None:
                    forcing[ix, 3, 0] += w * s.a / (8 * np.prod(s.size))
                else:
                    forcing[ix, 3, 1] = s.b + K
                    forcing[ix, 3, 2] = 1 - np.exp(-w * d.dt * 120)
            else:
                diffusion.append(s.b)
                rate = np.zeros(len(forcing), np.float32)
                rate[ix] = w * s.a
                rates.append(rate)
        jets = weight > 0
        forcing[jets, 0, :3] /= weight[jets, None]
        forcing[jets, 3, 3] /= weight[jets]
        d.source = device_ids(lookup)
        d.forcing = wp.array(forcing, dtype=wp.vec4)
        d.diffusion = wp.array(diffusion or [0.0], dtype=float)
        d.injection = wp.array(np.asarray(rates or [[0.0]], np.float32), dtype=float)
        if len(diffusion) != d.species:
            for a in self.states:
                dye = wp.zeros((max(len(diffusion), 1), self.count), dtype=float)
                keep = min(d.species, len(diffusion))
                if keep:
                    wp.copy(dye, a.dye, count=keep * self.count)
                a.dye = dye
            d.species = len(diffusion)


@wp.kernel
def refresh_solids(d: Level, db: Medium, a: State, b: State, ids: wp.array(dtype=int)):
    i = ids[wp.tid()]
    a.solid[i] = props(db, d.mat[i], float(d.energy[i]))
    b.solid[i] = a.solid[i]
    if d.porosity[i] == 0.0:
        a.flow[i] = wp.vec4(0.0)
        b.flow[i] = wp.vec4(0.0)


class Solver:
    def __init__(self, args, cfg, bodies, bounds, meshes, wind, sources, dilate, water, fsi, fea,
                 water_boxes, water_meshes, dynamic):
        wp.init()
        device = wp.get_device("cuda:0")
        wp.set_device(device)
        wp.load_module(device=device)
        print("Backend warp CUDA " + device.name, flush=True)
        self.device, self.bodies = device, bodies
        self.materials = db = Materials(cfg)
        self.phase = db.phase
        self.rho_w = db.rho_w
        self.added_mass = db.added_mass
        self.drag_cd = db.drag_cd
        self.water_rgb = db.water_rgb
        self.bound_sweeps = db.bound_sweeps
        self.mids = [db.ids[o["material"]] for o in bodies]
        self.thermal = any(o["initial_c"] != db.ambient for o in bodies)
        self.thermal |= any(s.kind == "heat" or (s.kind == "jet" and s.b is not None) for s in sources)
        ground = cfg["world"]["ground"]
        soil = db.ids[ground["material"]] if ground["enabled"] else 0
        self.combustion = bool(np.any(db.capacity[[soil, *self.mids]])) if self.mids else bool(db.capacity[soil])
        self.thermal |= any(m.get("rate", 0) > 0 and db.ambient > m["ignition_c"]
                            for i, m in enumerate(cfg["materials"], 1) if i == soil or i in self.mids)
        self.levels = [Grid(*spec, soil, args.min_wall_cells, i != 0)
                       for i, spec in enumerate(plan(bounds, sources, wind, ground, self.thermal, args, device))]
        self.grid = c = self.levels[0]
        self.fine = None
        self.slot = self.revision = 0
        self.bad = wp.zeros(1, dtype=int)
        self.one = wp.zeros(1, dtype=float)
        self.poses, self.boxes = {}, {}
        self.lowmach = bool(dilate)
        self.dilate = self.lowmach and self.thermal
        self.water_boxes = list(water_boxes or [])
        self.water_meshes = list(water_meshes or [])
        self.phi_ready = bool(water)
        self.water_on = self.phi_ready
        self.dynamic = np.asarray(dynamic if dynamic is not None else np.zeros(len(bodies), np.int32), np.int32)
        self.has_dynamic = bool(np.any(self.dynamic))
        self.fsi_on = bool(fsi and self.has_dynamic)
        self.fea_on = bool(fea)
        self.fea_sweeps = int(cfg["visuals"]["fea_sweeps"])
        self.force = None
        self._pin_rev = self._inertia_rev = -1
        self.u_latest = None
        print(f"Grid {c.vol[::-1]} at {1000 * c.h:g} mm")
        if len(self.levels) == 2:
            self.fine = f = self.levels[1]
            off = np.rint((f.lo - c.lo) / c.h).astype(int)
            self.off = wp.vec3i(*off.tolist())
            box = tuple(slice(a + 1, a + n // 2 - 1) for a, n in zip(off[::-1], f.vol))
            ids = np.arange(c.count, dtype=np.int32).reshape(c.vol)[box]
            self.restrict = device_ids(ids.ravel())
            cover = np.zeros(c.vol, bool)
            slices = []
            for a, n, m in zip(off[::-1], f.vol, c.vol):
                lo_i, hi_i = max(int(a), 0), min(int(a + n // 2), m)
                slices.append(slice(lo_i, hi_i))
            cover[tuple(slices)] = True
            inner = np.zeros(c.vol, bool)
            inner[1:-1, 1:-1, 1:-1] = (
                cover[1:-1, 1:-1, 1:-1]
                & cover[:-2, 1:-1, 1:-1] & cover[2:, 1:-1, 1:-1]
                & cover[1:-1, :-2, 1:-1] & cover[1:-1, 2:, 1:-1]
                & cover[1:-1, 1:-1, :-2] & cover[1:-1, 1:-1, 2:])
            rim = cover & ~inner
            core = np.zeros(c.count, np.int32)
            owned = np.zeros(c.count, np.int32)
            core.reshape(c.vol)[inner] = 1
            owned.reshape(c.vol)[cover] = 1
            self.cover = device_ids(np.flatnonzero(cover.ravel()))
            self.rim = device_ids(np.flatnonzero(rim.ravel()))
            self.core = wp.array(core, dtype=int)
            self.owned = wp.array(owned, dtype=int)
            print(f"Nested fine solver {f.vol[::-1]} at {1000 * f.h:g} mm "
                  f"lo {f.lo} hi {f.high} cover {int(cover.sum())} rim {int(rim.sum())}", flush=True)
        else:
            self.restrict = device_ids(np.empty(0, np.int32))
            self.cover = self.rim = self.core = self.owned = None
        if self.dilate:
            for g in self.levels:
                g.history = wp.zeros(g.count, dtype=float)
        if self.phi_ready:
            for g in self.levels:
                g.phi = (wp.zeros(g.count, dtype=float), wp.zeros(g.count, dtype=float))
                g.phi_tmp = wp.zeros(g.count, dtype=float)
                g.phi_extra = wp.zeros(g.count, dtype=float)
                g.owned = wp.zeros(g.count, dtype=int)
            if self.owned is not None:
                self.grid.owned = self.owned
        self.configure(wind, sources, initial=True)
        self.revoxelize(meshes, initial=True)
        print(f"Systems low-mach={int(self.dilate)} water={int(self.water_on)} "
              f"fsi={int(self.fsi_on)} fea={int(self.fea_on)}", flush=True)

    def state(self, grid):
        return grid.states[0 if grid.fine else self.slot]

    def configure(self, wind, sources, initial=False):
        self.wind, self.sources = wind, sources
        if not initial:
            self.thermal |= any(s.kind == "heat" or (s.kind == "jet" and s.b is not None) for s in sources)
            self.dilate = self.lowmach and self.thermal
            if self.dilate and self.grid.history is None:
                for g in self.levels:
                    g.history = wp.zeros(g.count, dtype=float)
                    wp.launch(remember_all, g.count, [self.state(g), g.history])
        g = self.grid
        speed = max(0.5, 1.35 * np.linalg.norm(wind))
        if self.thermal:
            speed = max(speed, math.sqrt(2 * GRAVITY * (g.high[2] - g.lo[2])))
        for s in sources:
            if s.kind == "jet":
                speed = max(speed, s.a)
            elif s.kind == "outlet":
                speed = max(speed, math.sqrt(2 * abs(s.a) / RHO))
        steps = math.ceil(speed / (0.085 * FPS * g.h))
        if self.water_boxes:
            depth = max(float(hi[2]) for _lo, hi in self.water_boxes)
            fine_h = self.fine.h if self.fine is not None else g.h
            need = math.sqrt(3.0 * GRAVITY * max(depth, fine_h) / (0.25 * fine_h * fine_h))
            steps = max(steps, math.ceil(need * fine_h / (FPS * g.h)))
        if not initial:
            steps = max(steps, self.steps)
            if steps != self.steps:
                for level in self.levels:
                    wp.launch(retime, level.count, [self.state(level), self.steps / steps])
        self.steps, self.scale = steps, FPS * steps * g.h
        for level in self.levels:
            level.sources(self)
            if not initial:
                level.classify()
        if not initial:
            self.capture()
        counts = " ".join(f"{key}={sum(s.kind == key for s in sources)}"
                          for key in ("heat", "outlet", "porous", "species", "jet"))
        print(f"Primitives active: {counts} | {steps} steps/frame, {self.scale:g} m/s per lattice unit")

    def set_flags(self, dilate, water, fsi, fea):
        self.lowmach = bool(dilate)
        if self.lowmach and self.thermal and self.grid.history is None:
            for g in self.levels:
                g.history = wp.zeros(g.count, dtype=float)
                wp.launch(remember_all, g.count, [self.state(g), g.history])
        new_d = self.lowmach and self.thermal
        new_w = bool(water and self.phi_ready)
        relit = new_d != self.dilate or new_w != self.water_on
        self.dilate, self.water_on = new_d, new_w
        self.fsi_on = bool(fsi and self.has_dynamic)
        self.fea_on = bool(fea)
        if relit:
            self.capture()

    def revoxelize(self, meshes, initial=False):
        start = perf_counter()
        changes = {}
        for k, (verts, triangles, sign) in meshes.items():
            if not len(triangles):
                for grid in self.levels:
                    grid.cover[k] = (np.empty(0, np.int32), np.empty(0, np.float32))
                changes[k] = (self.boxes[k], self.boxes[k])
                continue
            low, high = verts.min(0), verts.max(0)
            margin = 2 * self.grid.h
            box = low - margin, high + margin
            changes[k] = self.boxes.get(k, box), box
            self.boxes[k] = box
            mesh = wp.Mesh(points=wp.array(verts, dtype=wp.vec3), indices=device_ids(triangles.ravel()))
            for grid in self.levels:
                grid.raster(k, mesh, low, high, sign)
        for grid in self.levels:
            grid.geometry(self, changes, initial)
        if self.phi_ready:
            if initial:
                self.seed_water()
            else:
                if self.fine is None:
                    wp.copy(self.grid.phi[0], self.grid.phi[self.slot])
                    self.spill_phi(self.grid)
                else:
                    c, f = self.grid, self.fine
                    self.spill_phi(f)
                    wp.copy(c.phi[0], c.phi[self.slot])
                    wp.launch(clear_ids, len(self.cover), [self.cover, c.phi[0]])
                    self.spill_phi(c, closed=True)
                    self.sync_water()
                self.fill_submerged_voids()
        self.poses.update({k: np.array(self.bodies[k].matrix_world) for k in changes})
        self.revision += 1
        self.capture()
        wp.synchronize_device(self.device)
        return 1000 * (perf_counter() - start)

    def spill_phi(self, grid, closed=False):
        src, dst = grid.phi[0], grid.phi_tmp
        dist_a = wp.empty(grid.count, dtype=float)
        dist_b = wp.empty(grid.count, dtype=float)
        mask = self.owned if closed else grid.owned
        wp.launch(init_fluid_distance, grid.count, [grid.d, dist_a, mask, int(closed)])
        sweeps = int(max(grid.shape)) + 2
        dist_src, dist_dst = dist_a, dist_b
        for _relax in range(sweeps):
            wp.launch(relax_fluid_distance, grid.count, [grid.d, dist_src, dist_dst])
            dist_src, dist_dst = dist_dst, dist_src
        for _sweep in range(sweeps):
            wp.launch(push_phi, grid.count, [grid.d, src, dst])
            wp.launch(spill_phi_gpu, grid.count, [grid.d, dist_src, src, dst, mask, int(closed)])
            src, dst = dst, src
        wp.launch(push_phi, grid.count, [grid.d, src, dst])
        wp.launch(eject_phi, grid.count, [grid.d, src, dst, mask, int(closed)])
        src, dst = dst, src
        extra = wp.empty(grid.count, dtype=float)
        wp.launch(stash_solids, grid.count, [grid.d, src, dst, extra])
        held, nxt = extra, grid.phi_extra
        hops = int(max(grid.shape)) + 2
        for _hop in range(hops):
            wp.launch(zero_phi, grid.count, [nxt])
            wp.launch(hop_extra, grid.count, [grid.d, dst, held, nxt])
            held, nxt = nxt, held
        wp.launch(return_phi, grid.count, [grid.d, dst, held])
        src = dst
        dst = grid.phi[0] if src is not grid.phi[0] else grid.phi_tmp
        for _clamp in range(sweeps):
            wp.launch(hold_phi, grid.count, [grid.d, src, dst, extra])
            wp.launch(gather_phi, grid.count, [grid.d, dst, extra, src])
        wp.launch(hold_phi, grid.count, [grid.d, src, dst, extra])
        wp.launch(return_phi, grid.count, [grid.d, dst, extra])
        src, dst = dst, src
        for _vent in range(sweeps):
            wp.launch(vent_phi, grid.count, [grid.d, dist_src, src, dst, mask, int(closed)])
            src, dst = dst, src
        for _clamp in range(self.bound_sweeps):
            wp.launch(hold_phi, grid.count, [grid.d, src, dst, extra])
            wp.launch(gather_phi, grid.count, [grid.d, dst, extra, src])
        wp.launch(hold_phi, grid.count, [grid.d, src, dst, extra])
        wp.launch(return_phi, grid.count, [grid.d, dst, extra])
        src, dst = dst, src
        if src is not grid.phi[0]:
            wp.copy(grid.phi[0], src)
        wp.launch(hold_phi, grid.count, [grid.d, grid.phi[0], grid.phi_tmp, grid.phi_extra])
        held, nxt = grid.phi_extra, extra
        hops = int(max(grid.shape)) + 2
        for _hop in range(hops):
            wp.launch(zero_phi, grid.count, [nxt])
            wp.launch(hop_extra, grid.count, [grid.d, grid.phi_tmp, held, nxt])
            held, nxt = nxt, held
        wp.launch(return_phi, grid.count, [grid.d, grid.phi_tmp, held])
        src, dst = grid.phi_tmp, grid.phi[0]
        for _clamp in range(self.bound_sweeps):
            wp.launch(hold_phi, grid.count, [grid.d, src, dst, grid.phi_extra])
            wp.launch(gather_phi, grid.count, [grid.d, dst, grid.phi_extra, src])
        wp.launch(hold_phi, grid.count, [grid.d, src, dst, grid.phi_extra])
        wp.launch(return_phi, grid.count, [grid.d, dst, grid.phi_extra])
        wp.copy(grid.phi[0], dst)
        wp.copy(grid.phi[1], grid.phi[0])

    def seed_water(self):
        for grid in self.levels:
            grid.phi[0].zero_()
            for lo, hi in self.water_boxes:
                wp.launch(paint_box, grid.count, [grid.d, wp.vec3(*lo.tolist()), wp.vec3(*hi.tolist()), grid.phi[0]])
            for verts, tris, sign in self.water_meshes:
                self.paint_mesh(grid, verts, tris, sign)
            self.spill_phi(grid)
            phi = grid.phi[0].numpy()
            print(f"Seed water {grid.h * 1000:g} mm volume {float((phi * grid.p).sum() * grid.h ** 3):.6f} m3", flush=True)
        self.sync_water()
        self.rest_water()

    def rest_water(self):
        for grid in self.levels:
            for state in grid.states:
                wp.launch(hydrostatic_water, grid.count, [grid.d, state, grid.phi[0]])

    def sync_water(self):
        if self.fine is None:
            return
        c, f = self.grid, self.fine
        self.restrict_water(f.phi[0], c.phi[0])
        wp.copy(c.phi[1], c.phi[0])

    def restrict_water(self, src, dst):
        c, f = self.grid, self.fine
        c.phi_extra.zero_()
        wp.launch(restrict_phi, len(self.cover), [c.d, f.d, self.cover, self.off, src, dst, c.phi_extra], block_dim=128)
        held, nxt = c.phi_extra, c.phi_tmp
        hops = int(max(c.shape)) + 2
        for _hop in range(hops):
            wp.launch(zero_phi, c.count, [nxt])
            wp.launch(hop_extra, c.count, [c.d, dst, held, nxt])
            held, nxt = nxt, held
        wp.launch(return_phi, c.count, [c.d, dst, held])
        wp.launch(keep_solid_extra, c.count, [c.d, held])
        nxt = c.phi_tmp
        for _hop in range(hops):
            wp.launch(zero_phi, c.count, [nxt])
            wp.launch(hop_extra, c.count, [c.d, dst, held, nxt])
            held, nxt = nxt, held
        wp.launch(return_phi, c.count, [c.d, dst, held])
        wp.launch(keep_solid_extra, c.count, [c.d, held])
        extra = wp.empty(c.count, dtype=float)
        wp.launch(stash_solids, c.count, [c.d, dst, c.phi_tmp, extra])
        wp.launch(add_solid_extra, c.count, [c.d, held, extra])
        held, nxt = extra, c.phi_extra
        for _hop in range(hops):
            wp.launch(zero_phi, c.count, [nxt])
            wp.launch(hop_extra, c.count, [c.d, c.phi_tmp, held, nxt])
            held, nxt = nxt, held
        wp.launch(return_phi, c.count, [c.d, c.phi_tmp, held])
        wp.launch(keep_solid_extra, c.count, [c.d, held])
        dist_a = wp.empty(c.count, dtype=float)
        dist_b = wp.empty(c.count, dtype=float)
        wp.launch(init_fluid_distance, c.count, [c.d, dist_a, c.owned, 0])
        dist_src, dist_dst = dist_a, dist_b
        for _relax in range(hops):
            wp.launch(relax_fluid_distance, c.count, [c.d, dist_src, dist_dst])
            dist_src, dist_dst = dist_dst, dist_src
        wp.launch(zero_phi, c.count, [c.phi_extra])
        wp.launch(place_solid_extra, c.count, [c.d, dist_src, c.phi_tmp, held, c.phi_extra, hops])
        wp.copy(held, c.phi_extra)
        wp.launch(return_phi, c.count, [c.d, c.phi_tmp, held])
        wp.launch(hold_phi, c.count, [c.d, c.phi_tmp, dst, c.phi_extra])
        wp.launch(return_phi, c.count, [c.d, dst, c.phi_extra])
        held, nxt = dst, c.phi_tmp
        sweeps = int(max(c.shape)) + 2
        for _bound in range(sweeps):
            wp.launch(hold_phi, c.count, [c.d, held, nxt, c.phi_extra])
            wp.launch(gather_phi_owned, c.count, [c.d, nxt, c.phi_extra, held, c.owned])
        wp.launch(hold_phi, c.count, [c.d, held, nxt, c.phi_extra])
        wp.launch(return_phi, c.count, [c.d, nxt, c.phi_extra])
        wp.copy(dst, nxt)

    def fill_submerged_voids(self):
        grid = self.fine if self.fine is not None else self.grid
        phi = grid.phi[0].numpy().reshape(grid.vol).astype(np.float64)
        pore = grid.p.reshape(grid.vol).astype(np.float64)
        open_ = pore > 0.0
        wet = open_ & (phi > 0.5)
        nz = grid.vol[0]
        z = np.arange(nz)[:, None, None]
        surface = np.where(wet, z, -1).max(0)
        live = surface >= 0
        if not np.any(live):
            return
        waterline = float(np.median(surface[live]))
        solid = pore <= 0.0
        roof = np.zeros_like(solid)
        roof[:-1] = np.logical_or.accumulate(solid[::-1], axis=0)[::-1][1:]
        cavity = open_ & (z < waterline) & roof
        need = np.where(cavity & (phi < 0.5), (1.0 - phi) * pore, 0.0)
        want = float(need.sum())
        if want <= 1.0e-12:
            return
        yy, xx = np.indices(surface.shape)
        top = np.clip(surface, 0, nz - 1)
        need_col = need.sum(0) > 0.0
        donor_col = live & ~need_col
        avail = float((phi[top[donor_col], yy[donor_col], xx[donor_col]] * pore[top[donor_col], yy[donor_col], xx[donor_col]]).sum()) if np.any(donor_col) else 0.0
        take = min(want, avail)
        if take <= 1.0e-12:
            return
        scale = take / want
        phi = np.where(need > 0.0, phi + (need * scale) / np.maximum(pore, 1.0e-12), phi)
        drop = take / avail
        phi[top[donor_col], yy[donor_col], xx[donor_col]] *= (1.0 - drop)
        grid.phi[0].assign(phi.astype(np.float32).ravel())
        src, dst = grid.phi[0], grid.phi_tmp
        extra = grid.phi_extra
        for _clamp in range(self.bound_sweeps):
            wp.launch(hold_phi, grid.count, [grid.d, src, dst, extra])
            wp.launch(gather_phi, grid.count, [grid.d, dst, extra, src])
        wp.launch(hold_phi, grid.count, [grid.d, src, dst, extra])
        wp.launch(return_phi, grid.count, [grid.d, dst, extra])
        wp.copy(grid.phi[0], dst)
        wp.copy(grid.phi[1], grid.phi[0])
        if self.fine is not None:
            self.sync_water()

    def paint_mesh(self, grid, verts, tris, sign):
        if not len(tris):
            return
        low, high = verts.min(0), verts.max(0)
        margin = max(1.1, grid.wall_cells * 0.5 + 0.05) * grid.h
        ids = grid.cells(low - margin, high + margin)
        if not len(ids):
            return
        mesh = wp.Mesh(points=wp.array(verts, dtype=wp.vec3), indices=device_ids(tris.ravel()))
        frac = wp.empty(len(ids), dtype=float)
        wp.launch(voxelize, len(ids), [mesh.id, grid.d.box, device_ids(ids), grid.wall_cells, sign, frac])
        fill = frac.numpy()
        dest = grid.phi[0].numpy()
        hit = fill > 0.5
        open_hit = hit & (grid.p[ids] > 0.0)
        dest[ids[open_hit]] = np.maximum(dest[ids[open_hit]], fill[open_hit])
        grid.phi[0].assign(dest)

    def capture(self):
        self.graphs = {}
        for slot in ({0, 1} if self.steps % 2 else {self.slot}):
            with wp.ScopedCapture(device=self.device) as cap:
                self.schedule(slot)
            self.graphs[slot] = cap.graph

    def advance(self, grid, slot, radiate):
        a, b = grid.states[slot], grid.states[1 - slot]
        d, db = grid.d, self.materials.db
        # water: wet collision reads phi; dry collision is a separate specialization
        if self.water_on:
            pair = ((bulk_w, grid.fast, grid.phi[slot]), (boundary_w, grid.edge, grid.phi[slot]))
        else:
            pair = ((bulk, grid.fast, self.one), (boundary_flow, grid.edge, self.one))
        for kernel, ids, phi in pair:
            if len(ids):
                wp.launch(kernel, len(ids), [d, db, ids, a, b, phi], block_dim=256)
        if self.dilate:
            phi = grid.phi[slot] if self.water_on else self.one
            wp.launch(dilate, grid.count, [d, db, a, b, grid.history, phi, int(self.water_on)])
        if self.thermal:
            if len(grid.solids):
                if radiate:
                    wp.launch(radiation, len(grid.solids), [d, db, a, grid.solids])
                if self.combustion:
                    wp.launch(outgas, len(grid.solids), [d, db, a, grid.solids])
            wp.launch(thermal_step, grid.count, [d, db, a, b])
        if d.species:
            wp.launch(transport, (grid.count, d.species), [d, a, b])
        return a, b

    def flow_water(self, grid, state, read, split=False):
        src, dst = grid.phi[read], grid.phi[1 - read]
        if split:
            wp.launch(water_advect_open, grid.count, [grid.d, src, dst, state.flow, self.core])
        else:
            wp.launch(water_advect, grid.count, [grid.d, src, dst, state.flow])
        held, nxt = dst, grid.phi_tmp
        sweeps = max(self.bound_sweeps, 12)
        for _bound in range(sweeps):
            wp.launch(hold_phi, grid.count, [grid.d, held, nxt, grid.phi_extra])
            if split:
                wp.launch(gather_phi_open, grid.count, [grid.d, nxt, grid.phi_extra, held, self.core])
            else:
                wp.launch(gather_phi, grid.count, [grid.d, nxt, grid.phi_extra, held])
        wp.launch(hold_phi, grid.count, [grid.d, held, nxt, grid.phi_extra])
        wp.launch(return_phi, grid.count, [grid.d, nxt, grid.phi_extra])
        if split:
            wp.launch(water_compress_open, grid.count, [grid.d, self.phase, nxt, dst, self.core])
        else:
            wp.launch(water_compress, grid.count, [grid.d, self.phase, nxt, dst])
        held, nxt = dst, grid.phi_tmp
        for _bound in range(sweeps):
            wp.launch(hold_phi, grid.count, [grid.d, held, nxt, grid.phi_extra])
            if split:
                wp.launch(gather_phi_open, grid.count, [grid.d, nxt, grid.phi_extra, held, self.core])
            else:
                wp.launch(gather_phi, grid.count, [grid.d, nxt, grid.phi_extra, held])
        wp.launch(hold_phi, grid.count, [grid.d, held, nxt, grid.phi_extra])
        wp.launch(return_phi, grid.count, [grid.d, nxt, grid.phi_extra])
        wp.copy(dst, nxt)
        if len(grid.solids):
            wp.launch(solid_quench, len(grid.solids),
                      [grid.d, self.materials.db, self.phase, state, dst, grid.solids, grid.owned, int(split)])
        wp.launch(water_boil, grid.count, [grid.d, self.materials.db, self.phase, state, dst, grid.owned, int(split)])

    def schedule(self, slot):
        c, f = self.grid, self.fine
        db = self.materials.db
        for step in range(self.steps):
            _a, b = self.advance(c, slot, step % 24 == 0)
            if self.water_on:
                self.flow_water(c, b, slot, f is not None)
                if f and len(self.rim):
                    wp.launch(inject_phi, len(self.rim), [c.d, f.d, self.rim, self.off, c.phi[1 - slot], f.phi[0]],
                              block_dim=128)
                    wp.copy(f.phi[1], f.phi[0])
            if f:
                args = [c.d, f.d, db]
                for sub in range(2):
                    if len(f.ghost):
                        hist = f.history if self.dilate else self.one
                        wp.launch(prolong, len(f.ghost), [*args, f.ghost, self.off, _a, b, 0.5 * sub, f.states[sub],
                                                         hist, int(self.dilate)])
                    _fa, fb = self.advance(f, sub, (2 * step + sub) % 24 == 0)
                    if self.water_on:
                        self.flow_water(f, fb, sub)
                        self.restrict_water(f.phi[1 - sub], c.phi[1 - slot])
                if len(self.restrict):
                    wp.launch(restrict_patch, len(self.restrict), [*args, self.restrict, self.off, f.states[0], b],
                              block_dim=128)
                    if self.dilate:
                        wp.launch(lock_temp, len(self.restrict), [self.restrict, b.air, c.history])
            slot = 1 - slot

    def step(self):
        wp.capture_launch(self.graphs[self.slot])
        self.slot ^= self.steps % 2

    def ensure_fsi(self):
        if self.force is not None:
            return
        n = len(self.bodies)
        self.force = wp.zeros(3 * max(n, 1), dtype=float)
        self.torque = wp.zeros(3 * max(n, 1), dtype=float)
        self.mass_d = wp.zeros(max(n, 1), dtype=float)
        self.volume_d = wp.zeros(max(n, 1), dtype=float)
        self.inv_i = wp.zeros(max(n, 1), dtype=float)
        self.vsub = wp.zeros(max(n, 1), dtype=float)
        self.vel = wp.zeros(max(n, 1), dtype=wp.vec3)
        self.omega = wp.zeros(max(n, 1), dtype=wp.vec3)
        self.com = wp.zeros(max(n, 1), dtype=wp.vec3)
        self.dynamic_d = wp.array(self.dynamic.astype(np.int32), dtype=int)
        for level in self.levels:
            level.owner_d = wp.zeros(level.count, dtype=int)

    def rigid_inertia(self):
        g, n = self.grid, len(self.bodies)
        mass = np.zeros(max(n, 1), np.float32)
        volume = np.zeros(max(n, 1), np.float32)
        inv_i = np.zeros(max(n, 1), np.float32)
        com = np.zeros((max(n, 1), 3), np.float32)
        for k in range(n):
            if not self.dynamic[k]:
                continue
            ids = np.flatnonzero(g.owner == k)
            if not len(ids):
                continue
            w = 1.0 - g.p[ids]
            vol = float(w.sum() * g.h ** 3)
            volume[k] = vol
            mass[k] = max(vol * float(self.materials.density[self.mids[k]]), 1e-6)
            com[k] = (g.centers(ids) * w[:, None]).sum(0) / max(float(w.sum()), 1e-12)
            ext = np.ptp(g.centers(ids), axis=0)
            inv_i[k] = 1.0 / max(mass[k] * float(np.dot(ext, ext)) / 6.0, 1e-8)
        self.mass_d.assign(mass)
        self.volume_d.assign(volume)
        self.inv_i.assign(inv_i)
        self.com.assign(com)

    def rigid_step(self):
        if not self.fsi_on:
            return None
        self.ensure_fsi()
        if self._inertia_rev != self.revision:
            self.rigid_inertia()
            self._inertia_rev = self.revision
        g = self.fine if self.fine is not None and self.water_on else self.grid
        g.owner_d.assign(g.owner)
        self.force.zero_()
        self.torque.zero_()
        phi = g.phi[0 if g.fine else self.slot] if self.water_on else self.one
        wp.launch(fsi_force, g.count, [g.d, self.materials.db, self.state(g), g.owner_d, self.dynamic_d, self.com,
                                      self.force, self.torque, phi, int(self.water_on), self.scale, self.rho_w])
        self.vsub.zero_()
        if self.water_on:
            wp.launch(submerged_volume, g.count, [g.d, g.owner_d, self.dynamic_d, phi, self.vsub])
            force = self.force.numpy()
            vel = self.vel.numpy()
            volume = self.volume_d.numpy()
            vsub = self.vsub.numpy()
            for k in range(len(self.bodies)):
                if not self.dynamic[k]:
                    continue
                speed = float(np.linalg.norm(vel[k]))
                if speed <= 0.0:
                    continue
                area = float(volume[k]) ** (2.0 / 3.0)
                wet = min(1.0, float(vsub[k]) / max(float(volume[k]), 1.0e-12))
                force[3 * k:3 * k + 3] -= 0.5 * self.drag_cd * self.rho_w * area * wet * speed * vel[k]
            self.force.assign(force)
        wp.launch(fsi_euler, len(self.bodies), [self.force, self.torque, self.mass_d, self.volume_d, self.vsub,
                                                self.inv_i, self.vel, self.omega, 1.0 / FPS, g.h,
                                                self.rho_w, self.added_mass if self.water_on else 0.0])
        return self.vel.numpy(), self.omega.numpy(), self.com.numpy()

    def ensure_fea(self):
        g = self.grid
        if g.u0 is not None:
            return
        g.u0 = wp.zeros(g.count, dtype=wp.vec3)
        g.u1 = wp.zeros(g.count, dtype=wp.vec3)
        g.vm = wp.zeros(g.count, dtype=float)
        g.fixed = wp.zeros(g.count, dtype=int)

    def rebuild_pins(self):
        g = self.grid
        fixed = np.zeros(g.count, np.int32)
        solid = (g.mat != 0) & (g.p < 1.0)
        fixed[(g.owner < 0) & solid] = 1
        for k in range(len(self.bodies)):
            ids = np.flatnonzero((g.owner == k) & solid)
            if not len(ids):
                continue
            pts = g.centers(ids)
            fixed[ids[np.argmin(np.linalg.norm(pts - pts.mean(0), axis=1))]] = 1
        g.fixed.assign(fixed)

    def solve_fea(self):
        if not self.fea_on:
            return
        self.ensure_fea()
        if self._pin_rev != self.revision:
            self.rebuild_pins()
            self._pin_rev = self.revision
        g = self.grid
        a = self.state(g)
        src, dst = g.u0, g.u1
        for _sweep in range(self.fea_sweeps):
            wp.launch(elastic_jacobi, g.count, [g.d, a, src, dst, g.fixed, self.materials.young, self.materials.nu,
                                                self.materials.alpha, self.materials.tref, self.scale, self.materials.db.ambient])
            src, dst = dst, src
        self.u_latest = src
        wp.launch(elastic_stress, g.count, [g.d, a, src, g.vm, self.materials.young, self.materials.nu,
                                            self.materials.alpha, self.materials.tref])

    def snapshot(self, frame, full=True):
        self.bad.zero_()
        for g in self.levels:
            wp.launch(validate, g.count, [g.d, self.state(g), self.bad])
        if self.bad.numpy()[0]:
            raise FloatingPointError(f"Invalid physical state at frame {frame}")
        g = self.grid
        a = self.state(g)
        flow = a.flow.numpy()
        if self.thermal:
            temp = a.air.numpy()[:, 0]
        else:
            temp = np.full(g.count, self.materials.db.ambient, np.float32)
        data = dict(velocity=flow[:, :3] * self.scale, wind=self.wind, temperature=temp,
                    owner=g.owner, material=g.mat, void=g.p)
        if not full:
            data["surface"] = a.solid.numpy()[:, 0] if self.thermal else temp
            return data
        dr = flow[:, 3]
        thermo = self.materials.db.ambient / np.maximum(temp, 1.0) - 1.0 if self.thermal else 0.0
        if self.water_on:
            thermo = np.where(g.phi[self.slot].numpy() > 0.5, 0.0, thermo)
        data.update(rho=dr + 1.0, pressure=(dr - thermo) * (RHO * self.scale**2 / 3.0))
        if self.thermal:
            power = g.d.power.numpy()
            data.update(surface=a.solid.numpy()[:, 0], gas=a.gas.numpy(), power=power[:, 0], flame=power[:, 1],
                        oxygen_used=g.d.burned.numpy(), fuel=g.d.fuel.numpy(), radiation=g.d.radiation.numpy())
        else:
            data.update(surface=temp, power=np.zeros(g.count, np.float32))
        data["species"] = a.dye.numpy().sum(0) if g.d.species else np.zeros(g.count, np.float32)
        data["laws"] = self.laws()
        return data

    def laws(self):
        g = self.grid
        vol = g.h ** 3
        solid = g.p < 1.0
        energy = g.d.energy.numpy()
        enthalpy = float(((1.0 - g.p[solid]) * energy[solid]).sum() * vol) if self.thermal else 0.0
        water = 0.0
        if self.water_on:
            phi = g.phi[self.slot].numpy().astype(np.float64)
            pore = g.p.astype(np.float64)
            water = float((phi * pore).sum() * vol)
            wet = (pore > 0.0) & (phi > 0.5)
            out_phi = float(phi[pore > 0.0].max()) if np.any(pore > 0.0) else 0.0
            out_z = float(g.centers(np.flatnonzero(wet))[:, 2].max()) if np.any(wet) else 0.0
        flow = self.state(g).flow.numpy()
        mass = float(((1.0 + flow[:, 3]) * g.p).sum() * vol)
        mom = (flow[:, :3] * self.scale * (g.p * vol)[:, None]).sum(0)
        out = dict(enthalpy_j=enthalpy, water_m3=water, fluid_mass=mass,
                   momentum=mom, vmax=float(np.linalg.norm(flow[:, :3], axis=1).max() * self.scale))
        if self.water_on:
            out.update(phi_max=out_phi, wet_zmax=out_z)
        if self.fea_on and g.vm is not None:
            vm = g.vm.numpy()
            live = vm[solid]
            if live.size:
                out.update(vm_min=float(live.min()), vm_p50=float(np.percentile(live, 50)),
                           vm_p99=float(np.percentile(live, 99)), vm_max=float(live.max()))
        return out
