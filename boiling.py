import warp as wp

from domain import Bodies, Geometry, Matter, UNITS, coord, index, inside
from settings import K, Options
from thermal import SIGMA, fourth


@wp.struct
class Water:
    units: wp.array(dtype=int)
    energy: wp.array(dtype=wp.float64)
    evaporated: wp.array(dtype=wp.int64)
    density: float
    cp: float
    boil: float
    latent: float
    convection: float
    onset: float
    peak: float
    chf: float
    leidenfrost: float
    film: float
    emissivity: float
    drag: float


def water_fields(cfg: Options, size: int) -> Water:
    s = cfg.liquid
    w = Water()
    w.units = wp.zeros(size, dtype=int)
    w.energy = wp.zeros(size, dtype=wp.float64)
    w.evaporated = wp.zeros(size, dtype=wp.int64)
    w.density, w.cp, w.latent = s["density"], s["cp"], s["latent"]
    w.boil, w.convection = s["boil_c"] + K, s["natural_h"]
    w.onset, w.peak, w.chf = s["onset_k"], s["critical_k"], s["chf"]
    w.leidenfrost, w.film = s["leidenfrost_k"], s["film_h"]
    w.emissivity, w.drag = s["emissivity"], s["drag"]
    return w


@wp.func
def fraction(w: Water, i: int) -> float:
    return float(w.units[i]) / float(UNITS)


@wp.func
def film(w: Water, excess: float) -> float:
    return w.film * excess + SIGMA * w.emissivity * (fourth(w.boil + excess) - fourth(w.boil))


@wp.func
def nukiyama(w: Water, surface: float, liquid: float) -> float:
    d = surface - w.boil
    if d <= w.onset:
        return w.convection * (surface - liquid)
    if d <= w.peak:
        r = (d - w.onset) / (w.peak - w.onset)
        return wp.lerp(w.convection * (w.boil + w.onset - liquid), w.chf, r * r * r)
    if d <= w.leidenfrost:
        r = (d - w.peak) / (w.leidenfrost - w.peak)
        return wp.lerp(w.chf, film(w, w.leidenfrost), r)
    return film(w, d)


@wp.kernel
def quench(g: Geometry, b: Bodies, m: Matter, w: Water, step: wp.vec3i, dt: float) -> None:
    i = wp.tid()
    if w.units[i] == 0:
        return
    q = coord(i, g.box.n) + step
    if not inside(q, g.box.n):
        return
    j = index(q, g.box.n)
    body = g.owner[j]
    if body < 0:
        return
    cap = b.thermal[body][0]
    rho = w.density * fraction(w, i)
    liquid = w.boil + float(w.energy[i]) / (w.cp * rho)
    surface = float(m.temperature[j])
    flux = nukiyama(w, surface, liquid) * fraction(w, i) * dt / g.box.h
    balance = (surface - liquid) / (1.0 / cap + 1.0 / (w.cp * rho))
    if surface > w.boil:
        balance = wp.max(balance, (surface - w.boil) * cap)
    heat = wp.float64(wp.clamp(flux, wp.min(balance, 0.0), wp.max(balance, 0.0)))
    quantum = wp.float64(w.density) * wp.float64(w.latent) / wp.float64(UNITS)
    heat = wp.min(heat, wp.float64(w.units[i]) * quantum - w.energy[i])
    m.temperature[j] -= heat / wp.float64(cap)
    energy = w.energy[i] + heat
    subcooling = wp.max(0.0, w.boil - liquid)
    vapor_heat = wp.float64(0.0)
    if surface > w.boil and surface > liquid:
        vapor_heat = heat * wp.float64((surface - w.boil) / (surface - liquid))
    ablation = vapor_heat / (quantum * wp.float64(1.0 + subcooling * w.cp / w.latent))
    lost = wp.min(w.units[i], int(wp.floor(wp.max(ablation, energy / quantum))))
    w.energy[i] = energy - quantum * wp.float64(lost)
    w.units[i] -= lost
    w.evaporated[i] += wp.int64(lost)
    vapor = w.density * (float(lost) / float(UNITS))
    gas = m.gas[i]
    gas[3] += vapor
    m.gas[i] = gas
