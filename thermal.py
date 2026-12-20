import warp as wp

from domain import Bodies, DIRECTIONS, Geometry, Matter, Sources, UNITS, coord, index, inside
from lattice import Air, sample
from settings import K, Options

SIGMA = 5.670374419e-8


@wp.struct
class GasLaw:
    capacity: float
    conductivity: float
    oxygen: float
    ignition: float
    rate: float
    heat: float
    ratio: float
    soot: float


def gas_law(cfg: Options) -> GasLaw:
    spec = cfg.air
    law = GasLaw()
    law.capacity = spec["density"] * spec["cp"]
    law.conductivity = spec["conductivity"]
    law.oxygen = spec["oxygen"]
    law.ignition = spec["ignition_c"] + K
    law.rate = spec["reaction_rate"]
    law.heat = spec["heat"]
    law.ratio = spec["oxygen_ratio"]
    law.soot = spec["soot_yield"]
    return law


@wp.func
def fourth(t: float) -> float:
    return t * t * t * t


@wp.func
def irradiance(g: Geometry, b: Bodies, src: Matter, water: wp.array(dtype=int), p: wp.vec3i, step: wp.vec3i,
               eps: float, t: float, ambient: float) -> float:
    q = p + step
    env = ambient
    coupling = eps
    while inside(q, g.box.n):
        j = index(q, g.box.n)
        if water.shape[0] > 0:
            if water[j] > UNITS // 2:
                return 0.0
        other = g.owner[j]
        if other >= 0:
            env = float(src.temperature[j])
            coupling = 1.0 / (1.0 / eps + 1.0 / b.thermal[other][2] - 1.0)
            break
        q = q + step
    return SIGMA * coupling * (fourth(env) - fourth(t))


@wp.func
def release(src: Matter, i: int, ignition: float, dt: float, h: float) -> float:
    activity = wp.clamp((float(src.temperature[i]) - ignition) / 150.0, 0.0, 1.0)
    return wp.min(src.fuel[i] / 6.0, activity * 0.18 * dt * 0.025 / h)


@wp.func
def dry_fraction(water: wp.array(dtype=int), i: int) -> float:
    if water.shape[0] > 0:
        return 1.0 - float(water[i]) / float(UNITS)
    return 1.0


@wp.kernel
def exchange(g: Geometry, b: Bodies, a: Air, law: GasLaw, sources: Sources, water: wp.array(dtype=int),
             src: Matter, dst: Matter, dt: float) -> None:
    i = wp.tid()
    h = g.box.h
    p = coord(i, g.box.n)
    owner = g.owner[i]
    solid = owner >= 0
    prop = wp.vec4(law.capacity, law.conductivity, 0.0, 0.0)
    if solid:
        prop = b.thermal[owner]
    t = float(src.temperature[i])
    gas = src.gas[i]
    u = sample(a, p)
    heat = float(0.0)
    fuel = src.fuel[i]
    mixing = wp.vec4(0.0)
    feed = float(0.0)
    weight = float(0.0)
    advected = float(0.0)
    active = sources.index[i]
    diffusion = a.viscosity
    for k in range(6):
        step = wp.static(DIRECTIONS[k])
        q = p + step
        surface = solid
        if inside(q, g.box.n):
            j = index(q, g.box.n)
            neighbor = g.owner[j]
            other = wp.vec2(law.capacity, law.conductivity)
            if neighbor >= 0:
                data = b.thermal[neighbor]
                other = wp.vec2(data[0], data[1])
                surface = False
            tj = float(src.temperature[j])
            conduct = 2.0 * prop[1] * other[1] / (prop[1] + other[1])
            contact = float(1.0)
            if solid and neighbor < 0:
                contact = dry_fraction(water, j)
                fuel -= release(src, i, prop[3], dt, h) * contact
            elif not solid and neighbor >= 0:
                contact = dry_fraction(water, i)
                feed += release(src, j, b.thermal[neighbor][3], dt, h) * contact
            elif not solid:
                inward = -0.5 * wp.dot(wp.vec3(step), u + sample(a, q))
                amount = wp.max(inward, 0.0) * dt / h
                mixing += (src.gas[j] - gas) * (amount + diffusion * dt / (h * h))
                weight += amount + diffusion * dt / (h * h)
                advected += (tj - t) * amount
            coeff = wp.min(conduct * dt / (h * h), 0.12 * wp.min(prop[0], other[0]))
            heat += contact * coeff * (tj - t)
        elif not solid and (a.walls & (1 << k)) == 0:
            inlet = wp.max(0.0, -wp.dot(wp.vec3(step), a.wind)) * dt / h
            mixing += (wp.vec4(law.oxygen, 0.0, 0.0, 0.0) - gas) * inlet
            advected += (a.ambient - t) * inlet
            weight += inlet
        if surface:
            heat += irradiance(g, b, src, water, p, step, prop[2], t, a.ambient) * dt / h
    gas += mixing / wp.max(1.0, weight)
    gas[1] += feed
    expansion = float(0.0)
    if active >= 0:
        heater = sources.heat[active]
        watts = heater[0] * dt
        if heater[1] > 0.0:
            watts = wp.clamp((heater[1] - t) * prop[0], wp.min(watts, 0.0), wp.max(watts, 0.0))
        heat += watts
        if not solid:
            jet = sources.jet[active]
            if jet[3] > 0.0:
                advected = jet[3] - t
                gas[0] = law.oxygen
    if not solid:
        activation = wp.clamp((t + advected - law.ignition) / 180.0, 0.0, 1.0)
        burnt = wp.min(gas[1], gas[0] / law.ratio) * (1.0 - wp.exp(-activation * law.rate * dt))
        gas[0] -= burnt * law.ratio
        gas[1] -= burnt
        gas[2] += burnt * law.soot
        heat += burnt * law.heat
        expansion = heat / (prop[0] * t * dt)
    dst.temperature[i] = src.temperature[i] + wp.float64(advected + heat / prop[0])
    dst.gas[i] = gas
    dst.fuel[i] = fuel
    dst.expansion[i] = expansion


@wp.kernel
def transport(g: Geometry, a: Air, sources: Sources, src: Matter, dst: Matter, dt: float) -> None:
    s, i = wp.tid()
    value = float(0.0)
    if g.owner[i] < 0:
        p = coord(i, g.box.n)
        u = sample(a, p)
        h = g.box.h
        rate = sources.diffusion[s] * dt / (h * h)
        total = float(0.0)
        weight = float(0.0)
        for k in range(6):
            step = wp.static(DIRECTIONS[k])
            q = p + step
            if inside(q, g.box.n):
                j = index(q, g.box.n)
                if g.owner[j] < 0:
                    inward = -0.5 * wp.dot(wp.vec3(step), u + sample(a, q))
                    amount = wp.max(inward, 0.0) * dt / h + rate
                    total += amount * src.tracer[s, j]
                    weight += amount
            elif (a.walls & (1 << k)) == 0:
                weight += wp.max(0.0, -wp.dot(wp.vec3(step), a.wind)) * dt / h
        value = (src.tracer[s, i] + total) / (1.0 + weight)
        active = sources.index[i]
        if active >= 0:
            value += sources.injection[s, active] * dt
    dst.tracer[s, i] = value
