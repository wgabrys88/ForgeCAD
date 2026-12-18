import time
import bpy
import numpy as np
import warp as wp

ACTIVE_DEVICE: str = "cuda:0"
DEVICE_INFO: dict = {
    "device": "cuda:0",
    "name": "uninitialized",
    "is_cuda": True,
    "vram_gb": 6.0,
    "arch": 0,
}

def detect_compute_device(requested: str = "auto") -> dict:
    global ACTIVE_DEVICE, DEVICE_INFO
    wp.init()
    req = (requested or "auto").strip().lower()
    use_cuda = False
    dev_name = "cpu"
    if req != "cpu":
        try:
            cuda_devs = [d for d in wp.get_cuda_devices()]
        except Exception:
            cuda_devs = []
        if cuda_devs:
            dev_name = "cuda:0" if req in ("auto", "cuda", "gpu") else req
            use_cuda = True
        elif req not in ("auto",):
            raise RuntimeError(f"Requested CUDA device {requested!r} but no CUDA GPU is available")
    dev = wp.get_device(dev_name)
    wp.set_device(dev_name)
    ACTIVE_DEVICE = dev_name
    vram_gb = float(getattr(dev, "total_memory", 0) or 0) / float(1024 ** 3) if use_cuda else 0.0
    arch = int(getattr(dev, "arch", 0) or 0) if use_cuda else 0
    DEVICE_INFO = {
        "device": dev_name,
        "name": str(getattr(dev, "name", dev_name)),
        "is_cuda": use_cuda,
        "vram_gb": round(vram_gb, 2),
        "arch": arch,
    }
    return dict(DEVICE_INFO)

def auto_fine_budget(thermal_active: bool) -> int:
    if not DEVICE_INFO.get("is_cuda", True):
        return 350_000 if thermal_active else 400_000
    vram = float(DEVICE_INFO.get("vram_gb", 6.0))
    base = 1_800_000 if thermal_active else 1_600_000
    if 5.0 <= vram <= 7.0:
        return base
    if vram > 7.0:
        scale = min(4.0, (vram / 6.0) ** 0.85)
        return int(round((base * scale) / 100_000.0) * 100_000)
    scale = max(0.35, vram / 6.0)
    return int(round((base * scale) / 50_000.0) * 50_000)

import domain as _domain
from domain import (
    Arrays, Config, FACE_LINKS, GAS_OXYGEN, Grid, HeatSource, Item, Jet, K0,
    LATTICE_DIRECTIONS, LATTICE_WEIGHTS, MAX_JETS, MAX_PRIMITIVES, MM, Occupancy,
    PorousZone, PressureOutlet, Q, SUBSTEPS_PER_BATCH, Scene, SpeciesSource, Tables, XYZ,
    paces, prime_state, relocate_bodies, require_physical, scene_physics_flags,
    sample_environment, shift_stored, wind_at,
)

@wp.struct
class Domain:
    n: wp.vec3i
    dx: float
    dt: float
    gravity: float
    cs: float
    air: wp.vec4
    energy: float
    oxidation: wp.vec3
    aerosol: wp.vec2
    directions: wp.array(dtype=wp.vec3i)
    weights: wp.array(dtype=float)

@wp.struct
class Geometry:
    material: wp.array(dtype=int)
    porosity: wp.array(dtype=float)
    wall: wp.array(dtype=wp.vec3)

@wp.struct
class Substance:
    table: wp.array2d(dtype=wp.vec3)
    interval: wp.array(dtype=float)
    surface: wp.array(dtype=wp.vec2)
    chemistry: wp.array(dtype=wp.vec3)
    soot: wp.array(dtype=float)
    pore: wp.array(dtype=float)

@wp.struct
class Fields:
    velocity: wp.array(dtype=wp.vec3)
    gas: wp.array(dtype=wp.vec4)
    solid: wp.array(dtype=wp.float64)
    fuel: wp.array(dtype=wp.float64)
    gas_props: wp.array(dtype=wp.vec3)
    solid_props: wp.array(dtype=wp.vec3)
    radiation: wp.array(dtype=float)
    vapor: wp.array(dtype=float)
    power: wp.array(dtype=float)
    emission: wp.array(dtype=float)
    burned: wp.array(dtype=wp.float64)
    density: wp.array(dtype=float)

@wp.struct
class Published:
    velocity: wp.vec3
    gas: wp.vec4
    temperature: float
    rho: float
    surface: float
    flame: float
    power: float
    fuel: wp.float64
    burned: wp.float64
    radiation: float

@wp.kernel
def publish_state(velocity: wp.array(dtype=wp.vec3), gas: wp.array(dtype=wp.vec4),
                  props: wp.array(dtype=wp.vec3), density: wp.array(dtype=float),
                  solid: wp.array(dtype=wp.vec3), emission: wp.array(dtype=float),
                  power: wp.array(dtype=float), fuel: wp.array(dtype=wp.float64),
                  burned: wp.array(dtype=wp.float64), radiation: wp.array(dtype=float),
                  out: wp.array(dtype=Published), bad: wp.array(dtype=int)):
    i = wp.tid()
    v = velocity[i]
    g = gas[i]
    t = props[i][0]
    r = density[i]
    sf = solid[i][0]
    em = emission[i]
    pw = power[i]
    fu = fuel[i]
    bn = burned[i]
    rd = radiation[i]
    out[i] = Published(v, g, t, r, sf, em, pw, fu, bn, rd)
    ok = (wp.isfinite(v[0]) and wp.isfinite(v[1]) and wp.isfinite(v[2])
          and wp.isfinite(g[0]) and wp.isfinite(g[1]) and wp.isfinite(g[2]) and wp.isfinite(g[3])
          and wp.isfinite(t) and wp.isfinite(r) and wp.isfinite(sf)
          and wp.isfinite(em) and wp.isfinite(pw)
          and wp.isfinite(float(fu)) and wp.isfinite(float(bn)) and wp.isfinite(rd)
          and t > 0.0 and sf > 0.0 and r > 0.0
          and g[1] >= -1.0e-6 and g[2] >= -1.0e-6 and g[3] >= -1.0e-6)
    if not ok:
        bad[0] = 1

@wp.func
def coord(i: int, n: wp.vec3i):
    return wp.vec3i(i % n[0], i // n[0] % n[1], i // (n[0] * n[1]))

@wp.func
def address(p: wp.vec3i, n: wp.vec3i):
    if p[0] < 0 or p[1] < 0 or p[2] < 0 or p[0] >= n[0] or p[1] >= n[1] or p[2] >= n[2]:
        return int(-1)
    return p[0] + n[0] * (p[1] + n[1] * p[2])

@wp.func
def _sample_cell(mesh: wp.uint64, low: wp.vec3, n: wp.vec3i, h: float, terrain: int, min_wall_cells: int, i: int) -> float:
    centre = low + (wp.vec3(coord(i, n)) + wp.vec3(0.5)) * h
    if terrain == 0 and min_wall_cells > 0:
        shell_r = (0.55 + 0.5 * float(min_wall_cells - 1)) * h
        shell_hit = wp.mesh_query_point_no_sign(mesh, centre, shell_r)
        if shell_hit.result:
            return 1.0
    near = wp.mesh_query_point_no_sign(mesh, centre, 1.1 * h)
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
        return float(hits) / 27.0
    if terrain == 1:
        roof = wp.mesh_query_ray(mesh, centre, wp.vec3(0.0, 0.0, 1.0), float(n[2]) * h)
        if roof.result and roof.normal[2] > 0.0:
            return 1.0
        return 0.0
    inside = wp.mesh_query_point_sign_normal(mesh, centre, wp.length(wp.vec3(n)) * h)
    if inside.result and inside.sign < 0.0:
        return 1.0
    return 0.0

@wp.kernel
def sample_mesh(mesh: wp.uint64, low: wp.vec3, n: wp.vec3i, h: float, terrain: int,
                min_wall_cells: int, fraction: wp.array(dtype=float)):
    i = wp.tid()
    fraction[i] = _sample_cell(mesh, low, n, h, terrain, min_wall_cells, i)

@wp.kernel
def sample_mesh_ids(mesh: wp.uint64, low: wp.vec3, n: wp.vec3i, h: float, terrain: int,
                    min_wall_cells: int, ids: wp.array(dtype=int), fraction: wp.array(dtype=float)):
    k = wp.tid()
    fraction[k] = _sample_cell(mesh, low, n, h, terrain, min_wall_cells, ids[k])

@wp.func
def equilibrium_dev(e: wp.vec3, u: wp.vec3, weight: float):
    v = wp.dot(e, u)
    return weight * (3.0 * v + 4.5 * v * v - 1.5 * wp.dot(u, u))

@wp.kernel
def initialize_flow(d: Domain, geom: Geometry, wind: wp.vec3, f: wp.array(dtype=wp.float16),
                    u: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    p = geom.porosity[i]
    v = wind * p if p > 0.0 else geom.wall[i]
    u[i] = v
    count = u.shape[0]
    for q in range(19):
        f[q * count + i] = wp.float16(equilibrium_dev(wp.vec3(d.directions[q]), v, d.weights[q]))

@wp.kernel(enable_backward=False)
def set_solid_velocity(geom: Geometry, u0: wp.array(dtype=wp.vec3), u1: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    if geom.porosity[i] == 0.0:
        w = geom.wall[i]
        u0[i] = w
        u1[i] = w

@wp.kernel
def expose(d: Domain, geom: Geometry, ids: wp.array(dtype=int), f: wp.array(dtype=wp.float16),
           u: wp.array(dtype=wp.vec3)):
    i = ids[wp.tid()]
    pos = coord(i, d.n)
    v_acc = wp.vec3(0.0, 0.0, 0.0)
    n_nb = float(0.0)
    for q in range(1, 7):
        j = address(pos + d.directions[q], d.n)
        if j >= 0 and geom.porosity[j] > 0.0:
            v_acc = v_acc + u[j]
            n_nb = n_nb + 1.0
    v = (v_acc / n_nb) if n_nb > 0.0 else geom.wall[i]
    spd = wp.length(v)
    if spd > 0.15:
        v = v * (0.15 / spd)
    u[i] = v
    count = u.shape[0]
    for q in range(19):
        f[q * count + i] = wp.float16(equilibrium_dev(wp.vec3(d.directions[q]), v, d.weights[q]))

@wp.func
def viscosity(t: float, a: wp.vec4):
    tr = t / 273.0
    return 1.716e-5 * (tr * wp.sqrt(tr)) * 384.0 / (t + 111.0) * t / (a[0] * a[1])

@wp.func
def _pos_lim(factor: float, dq: float, num: float) -> float:
    return wp.min(factor, num / dq) if dq < 0.0 else factor

@wp.func
def _collide_and_write(i: int, count: int, drho: float, rho: float,
                       tx: float, ty: float, tz: float,
                       nxx: float, nyy: float, nzz: float,
                       sxy: float, sxz: float, syz: float,
                       tau: float, out: wp.array(dtype=wp.float16)):
    W0 = 1.0 / 3.0; W1 = 1.0 / 18.0; W2 = 1.0 / 36.0
    relaxation = 1.0 - 1.0 / tau
    u2 = 1.5 * (tx * tx + ty * ty + tz * tz)
    trN = (nxx + nyy + nzz) * W0
    c0 = 1.5 * relaxation; c1 = 0.25 * relaxation; c2 = 0.125 * relaxation
    r0 = -0.999 * rho * W0; r1 = -0.999 * rho * W1; r2 = -0.999 * rho * W2

    factor = _pos_lim(1.0, c0 * (-trN), r0 * (1.0 - u2))
    factor = _pos_lim(factor, c1 * (nxx - trN), r1 * (1.0 + 4.5 * tx * tx - u2 - 3.0 * wp.abs(tx)))
    factor = _pos_lim(factor, c1 * (nyy - trN), r1 * (1.0 + 4.5 * ty * ty - u2 - 3.0 * wp.abs(ty)))
    factor = _pos_lim(factor, c1 * (nzz - trN), r1 * (1.0 + 4.5 * tz * tz - u2 - 3.0 * wp.abs(tz)))
    v = tx + ty; factor = _pos_lim(factor, c2 * (nxx + nyy - trN + 2.0 * sxy), r2 * (1.0 + 4.5 * v * v - u2 - 3.0 * wp.abs(v)))
    v = tx - ty; factor = _pos_lim(factor, c2 * (nxx + nyy - trN - 2.0 * sxy), r2 * (1.0 + 4.5 * v * v - u2 - 3.0 * wp.abs(v)))
    v = tx + tz; factor = _pos_lim(factor, c2 * (nxx + nzz - trN + 2.0 * sxz), r2 * (1.0 + 4.5 * v * v - u2 - 3.0 * wp.abs(v)))
    v = tx - tz; factor = _pos_lim(factor, c2 * (nxx + nzz - trN - 2.0 * sxz), r2 * (1.0 + 4.5 * v * v - u2 - 3.0 * wp.abs(v)))
    v = ty + tz; factor = _pos_lim(factor, c2 * (nyy + nzz - trN + 2.0 * syz), r2 * (1.0 + 4.5 * v * v - u2 - 3.0 * wp.abs(v)))
    v = ty - tz; factor = _pos_lim(factor, c2 * (nyy + nzz - trN - 2.0 * syz), r2 * (1.0 + 4.5 * v * v - u2 - 3.0 * wp.abs(v)))

    k1 = 3.0 * W1 * rho; k2 = 3.0 * W2 * rho
    out[i] = wp.float16(W0 * (drho - rho * u2) + factor * (c0 * (-trN)))
    ev = W1 * (drho + rho * (4.5 * tx * tx - u2)) + factor * (c1 * (nxx - trN)); od = k1 * tx
    out[ 1 * count + i] = wp.float16(ev + od); out[ 2 * count + i] = wp.float16(ev - od)
    ev = W1 * (drho + rho * (4.5 * ty * ty - u2)) + factor * (c1 * (nyy - trN)); od = k1 * ty
    out[ 3 * count + i] = wp.float16(ev + od); out[ 4 * count + i] = wp.float16(ev - od)
    ev = W1 * (drho + rho * (4.5 * tz * tz - u2)) + factor * (c1 * (nzz - trN)); od = k1 * tz
    out[ 5 * count + i] = wp.float16(ev + od); out[ 6 * count + i] = wp.float16(ev - od)
    v = tx + ty; ev = W2 * (drho + rho * (4.5 * v * v - u2)) + factor * (c2 * (nxx + nyy - trN + 2.0 * sxy)); od = k2 * v
    out[ 7 * count + i] = wp.float16(ev + od); out[ 8 * count + i] = wp.float16(ev - od)
    v = tx - ty; ev = W2 * (drho + rho * (4.5 * v * v - u2)) + factor * (c2 * (nxx + nyy - trN - 2.0 * sxy)); od = k2 * v
    out[ 9 * count + i] = wp.float16(ev + od); out[10 * count + i] = wp.float16(ev - od)
    v = tx + tz; ev = W2 * (drho + rho * (4.5 * v * v - u2)) + factor * (c2 * (nxx + nzz - trN + 2.0 * sxz)); od = k2 * v
    out[11 * count + i] = wp.float16(ev + od); out[12 * count + i] = wp.float16(ev - od)
    v = tx - tz; ev = W2 * (drho + rho * (4.5 * v * v - u2)) + factor * (c2 * (nxx + nzz - trN - 2.0 * sxz)); od = k2 * v
    out[13 * count + i] = wp.float16(ev + od); out[14 * count + i] = wp.float16(ev - od)
    v = ty + tz; ev = W2 * (drho + rho * (4.5 * v * v - u2)) + factor * (c2 * (nyy + nzz - trN + 2.0 * syz)); od = k2 * v
    out[15 * count + i] = wp.float16(ev + od); out[16 * count + i] = wp.float16(ev - od)
    v = ty - tz; ev = W2 * (drho + rho * (4.5 * v * v - u2)) + factor * (c2 * (nyy + nzz - trN - 2.0 * syz)); od = k2 * v
    out[17 * count + i] = wp.float16(ev + od); out[18 * count + i] = wp.float16(ev - od)

@wp.kernel(enable_backward=False)
def flow_interior(d: Domain, state: Fields,
                  interior_ids: wp.array(dtype=int),
                  f: wp.array(dtype=wp.float16), out: wp.array(dtype=wp.float16)):
    i = interior_ids[wp.tid()]
    nx = d.n[0]
    nxy = nx * d.n[1]
    count = state.density.shape[0]

    # Branch-free unrolled pull of FP16 deviations g_q = f_q - w_q, accumulating on the fly
    g = float(f[i]); drho = g
    g = float(f[ 1 * count + i - 1]);          drho += g; mx =  g; nxx = g
    g = float(f[ 2 * count + i + 1]);          drho += g; mx -= g; nxx += g
    g = float(f[ 3 * count + i - nx]);         drho += g; my =  g; nyy = g
    g = float(f[ 4 * count + i + nx]);         drho += g; my -= g; nyy += g
    g = float(f[ 5 * count + i - nxy]);        drho += g; mz =  g; nzz = g
    g = float(f[ 6 * count + i + nxy]);        drho += g; mz -= g; nzz += g

    g = float(f[ 7 * count + i - 1 - nx]);     drho += g; mx += g; my += g; nxx += g; nyy += g; sxy =  g
    g = float(f[ 8 * count + i + 1 + nx]);     drho += g; mx -= g; my -= g; nxx += g; nyy += g; sxy += g
    g = float(f[ 9 * count + i - 1 + nx]);     drho += g; mx += g; my -= g; nxx += g; nyy += g; sxy -= g
    g = float(f[10 * count + i + 1 - nx]);     drho += g; mx -= g; my += g; nxx += g; nyy += g; sxy -= g

    g = float(f[11 * count + i - 1 - nxy]);    drho += g; mx += g; mz += g; nxx += g; nzz += g; sxz =  g
    g = float(f[12 * count + i + 1 + nxy]);    drho += g; mx -= g; mz -= g; nxx += g; nzz += g; sxz += g
    g = float(f[13 * count + i - 1 + nxy]);    drho += g; mx += g; mz -= g; nxx += g; nzz += g; sxz -= g
    g = float(f[14 * count + i + 1 - nxy]);    drho += g; mx -= g; mz += g; nxx += g; nzz += g; sxz -= g

    g = float(f[15 * count + i - nx - nxy]);   drho += g; my += g; mz += g; nyy += g; nzz += g; syz =  g
    g = float(f[16 * count + i + nx + nxy]);   drho += g; my -= g; mz -= g; nyy += g; nzz += g; syz += g
    g = float(f[17 * count + i - nx + nxy]);   drho += g; my += g; mz -= g; nyy += g; nzz += g; syz -= g
    g = float(f[18 * count + i + nx - nxy]);   drho += g; my -= g; mz += g; nyy += g; nzz += g; syz -= g

    rho = 1.0 + drho
    inv_rho = 1.0 / rho
    ux = mx * inv_rho; uy = my * inv_rho; uz = mz * inv_rho
    W0 = 1.0 / 3.0; W1 = 1.0 / 18.0; W2 = 1.0 / 36.0
    nxx = nxx - drho * W0 - rho * ux * ux
    nyy = nyy - drho * W0 - rho * uy * uy
    nzz = nzz - drho * W0 - rho * uz * uz
    sxy = sxy - rho * ux * uy
    sxz = sxz - rho * ux * uz
    syz = syz - rho * uy * uz

    stress = wp.sqrt(nxx * nxx + nyy * nyy + nzz * nzz + 2.0 * (sxy * sxy + sxz * sxz + syz * syz))
    t = state.gas_props[i][0]
    nu = viscosity(t, d.air)
    tau = 0.5 + 3.0 * nu * d.dt / (d.dx * d.dx)
    tau = 0.5 * (tau + wp.sqrt(tau * tau + 25.455844 * d.cs * d.cs * stress * inv_rho))
    tx = ux; ty = uy; tz = uz + d.gravity * d.dt * d.dt / d.dx * (1.0 - d.air[0] / t)
    state.velocity[i] = wp.vec3(tx, ty, tz)
    state.density[i] = rho

    relaxation = 1.0 - 1.0 / tau
    u2 = 1.5 * (tx * tx + ty * ty + tz * tz)
    trN = (nxx + nyy + nzz) * W0
    c0 = 1.5 * relaxation; c1 = 0.25 * relaxation; c2 = 0.125 * relaxation
    r0 = -0.999 * rho * W0; r1 = -0.999 * rho * W1; r2 = -0.999 * rho * W2

    factor = float(1.0)
    dq = c0 * (-trN)
    if dq < 0.0: factor = wp.min(factor, r0 * (1.0 - u2) / dq)
    dq = c1 * (nxx - trN)
    if dq < 0.0: factor = wp.min(factor, r1 * (1.0 + 4.5 * tx * tx - u2 - 3.0 * wp.abs(tx)) / dq)
    dq = c1 * (nyy - trN)
    if dq < 0.0: factor = wp.min(factor, r1 * (1.0 + 4.5 * ty * ty - u2 - 3.0 * wp.abs(ty)) / dq)
    dq = c1 * (nzz - trN)
    if dq < 0.0: factor = wp.min(factor, r1 * (1.0 + 4.5 * tz * tz - u2 - 3.0 * wp.abs(tz)) / dq)
    v = tx + ty; dq = c2 * (nxx + nyy - trN + 2.0 * sxy)
    if dq < 0.0: factor = wp.min(factor, r2 * (1.0 + 4.5 * v * v - u2 - 3.0 * wp.abs(v)) / dq)
    v = tx - ty; dq = c2 * (nxx + nyy - trN - 2.0 * sxy)
    if dq < 0.0: factor = wp.min(factor, r2 * (1.0 + 4.5 * v * v - u2 - 3.0 * wp.abs(v)) / dq)
    v = tx + tz; dq = c2 * (nxx + nzz - trN + 2.0 * sxz)
    if dq < 0.0: factor = wp.min(factor, r2 * (1.0 + 4.5 * v * v - u2 - 3.0 * wp.abs(v)) / dq)
    v = tx - tz; dq = c2 * (nxx + nzz - trN - 2.0 * sxz)
    if dq < 0.0: factor = wp.min(factor, r2 * (1.0 + 4.5 * v * v - u2 - 3.0 * wp.abs(v)) / dq)
    v = ty + tz; dq = c2 * (nyy + nzz - trN + 2.0 * syz)
    if dq < 0.0: factor = wp.min(factor, r2 * (1.0 + 4.5 * v * v - u2 - 3.0 * wp.abs(v)) / dq)
    v = ty - tz; dq = c2 * (nyy + nzz - trN - 2.0 * syz)
    if dq < 0.0: factor = wp.min(factor, r2 * (1.0 + 4.5 * v * v - u2 - 3.0 * wp.abs(v)) / dq)

    k1 = 3.0 * W1 * rho; k2 = 3.0 * W2 * rho
    out[i] = wp.float16(W0 * (drho - rho * u2) + factor * (c0 * (-trN)))
    ev = W1 * (drho + rho * (4.5 * tx * tx - u2)) + factor * (c1 * (nxx - trN)); od = k1 * tx
    out[ 1 * count + i] = wp.float16(ev + od); out[ 2 * count + i] = wp.float16(ev - od)
    ev = W1 * (drho + rho * (4.5 * ty * ty - u2)) + factor * (c1 * (nyy - trN)); od = k1 * ty
    out[ 3 * count + i] = wp.float16(ev + od); out[ 4 * count + i] = wp.float16(ev - od)
    ev = W1 * (drho + rho * (4.5 * tz * tz - u2)) + factor * (c1 * (nzz - trN)); od = k1 * tz
    out[ 5 * count + i] = wp.float16(ev + od); out[ 6 * count + i] = wp.float16(ev - od)
    v = tx + ty; ev = W2 * (drho + rho * (4.5 * v * v - u2)) + factor * (c2 * (nxx + nyy - trN + 2.0 * sxy)); od = k2 * v
    out[ 7 * count + i] = wp.float16(ev + od); out[ 8 * count + i] = wp.float16(ev - od)
    v = tx - ty; ev = W2 * (drho + rho * (4.5 * v * v - u2)) + factor * (c2 * (nxx + nyy - trN - 2.0 * sxy)); od = k2 * v
    out[ 9 * count + i] = wp.float16(ev + od); out[10 * count + i] = wp.float16(ev - od)
    v = tx + tz; ev = W2 * (drho + rho * (4.5 * v * v - u2)) + factor * (c2 * (nxx + nzz - trN + 2.0 * sxz)); od = k2 * v
    out[11 * count + i] = wp.float16(ev + od); out[12 * count + i] = wp.float16(ev - od)
    v = tx - tz; ev = W2 * (drho + rho * (4.5 * v * v - u2)) + factor * (c2 * (nxx + nzz - trN - 2.0 * sxz)); od = k2 * v
    out[13 * count + i] = wp.float16(ev + od); out[14 * count + i] = wp.float16(ev - od)
    v = ty + tz; ev = W2 * (drho + rho * (4.5 * v * v - u2)) + factor * (c2 * (nyy + nzz - trN + 2.0 * syz)); od = k2 * v
    out[15 * count + i] = wp.float16(ev + od); out[16 * count + i] = wp.float16(ev - od)
    v = ty - tz; ev = W2 * (drho + rho * (4.5 * v * v - u2)) + factor * (c2 * (nyy + nzz - trN - 2.0 * syz)); od = k2 * v
    out[17 * count + i] = wp.float16(ev + od); out[18 * count + i] = wp.float16(ev - od)

@wp.kernel(enable_backward=False)
def flow_boundary(d: Domain, geom: Geometry, mat: Substance, state: Fields,
                  boundary_ids: wp.array(dtype=int),
                  gust: wp.array(dtype=wp.vec3), gust_i: int,
                  f: wp.array(dtype=wp.float16), out: wp.array(dtype=wp.float16), previous: wp.array(dtype=wp.vec3)):
    i = boundary_ids[wp.tid()]
    p = geom.porosity[i]
    wind = gust[gust_i]
    prev_u = previous[i]
    nx = d.n[0]; ny = d.n[1]; nz = d.n[2]
    count = geom.porosity.shape[0]
    x = i % nx
    y = (i // nx) % ny
    z = i // (nx * ny)

    drho = float(f[i])
    mx = float(0.0); my = float(0.0); mz = float(0.0)
    nxx = float(0.0); nyy = float(0.0); nzz = float(0.0)
    sxy = float(0.0); sxz = float(0.0); syz = float(0.0)

    for q in range(1, 19):
        direction = d.directions[q]
        ex = direction[0]; ey = direction[1]; ez = direction[2]
        w = d.weights[q]
        sx = x - ex; sy = y - ey; sz = z - ez
        g_val = float(0.0)
        if sx < 0 or sy < 0 or sz < 0 or sx >= nx or sy >= ny or sz >= nz:
            wind_in = int(0); leaving = float(0.0)
            if sx < 0:
                leaving -= prev_u[0]
                if wind[0] > 0.0: wind_in = 1
            elif sx >= nx:
                leaving += prev_u[0]
                if wind[0] < 0.0: wind_in = 1
            if sy < 0:
                leaving -= prev_u[1]
                if wind[1] > 0.0: wind_in = 1
            elif sy >= ny:
                leaving += prev_u[1]
                if wind[1] < 0.0: wind_in = 1
            if sz < 0:
                leaving -= prev_u[2]
                if wind[2] > 0.0: wind_in = 1
            elif sz >= nz:
                leaving += prev_u[2]
                if wind[2] < 0.0: wind_in = 1
            bnd_u = wind if (wind_in != 0 or leaving <= 0.0) else prev_u
            v = float(ex) * bnd_u[0] + float(ey) * bnd_u[1] + float(ez) * bnd_u[2]
            g_val = w * (3.0 * v + 4.5 * v * v - 1.5 * wp.dot(bnd_u, bnd_u))
        else:
            j = sx + nx * (sy + ny * sz)
            if geom.porosity[j] == 0.0:
                rev = q + 2 * (q % 2) - 1
                uw = geom.wall[j]
                raw = w + float(f[rev * count + i]) + 6.0 * w * (float(ex) * uw[0] + float(ey) * uw[1] + float(ez) * uw[2])
                g_val = wp.max(0.0, raw) - w
            else:
                g_val = float(f[q * count + j])
        drho += g_val
        fex = float(ex); fey = float(ey); fez = float(ez)
        mx += g_val * fex; my += g_val * fey; mz += g_val * fez
        nxx += g_val * (fex * fex); nyy += g_val * (fey * fey); nzz += g_val * (fez * fez)
        sxy += g_val * (fex * fey); sxz += g_val * (fex * fez); syz += g_val * (fey * fez)

    rho = 1.0 + drho
    inv_rho = 1.0 / rho
    ux = mx * inv_rho; uy = my * inv_rho; uz = mz * inv_rho
    W0 = 1.0 / 3.0; W1 = 1.0 / 18.0; W2 = 1.0 / 36.0
    nxx = nxx - drho * W0 - rho * ux * ux
    nyy = nyy - drho * W0 - rho * uy * uy
    nzz = nzz - drho * W0 - rho * uz * uz
    sxy = sxy - rho * ux * uy
    sxz = sxz - rho * ux * uz
    syz = syz - rho * uy * uz

    stress = wp.sqrt(nxx * nxx + nyy * nyy + nzz * nzz + 2.0 * (sxy * sxy + sxz * sxz + syz * syz))
    t = state.gas_props[i][0]
    nu = viscosity(t, d.air)
    tau = 0.5 + 3.0 * nu * d.dt / (d.dx * d.dx)
    tau = 0.5 * (tau + wp.sqrt(tau * tau + 25.455844 * d.cs * d.cs * stress * inv_rho))
    target = wp.vec3(ux, uy, uz + d.gravity * d.dt * d.dt / d.dx * (1.0 - d.air[0] / t))
    if p < 1.0:
        scale = mat.surface[geom.material[i]][1]
        if scale == 0.0:
            scale = d.dx
        ratio = (1.0 - p) / scale
        a = 1.0 + 150.0 * nu * d.dt * ratio * ratio / (p * p * p)
        b = 1.75 * d.dx * ratio / (p * p * p)
        rel = target - geom.wall[i]
        target = geom.wall[i] + 2.0 * rel / (a + wp.sqrt(a * a + 4.0 * b * wp.length(rel)))
    state.velocity[i] = target
    state.density[i] = rho

    _collide_and_write(i, count, drho, rho, target[0], target[1], target[2], nxx, nyy, nzz, sxy, sxz, syz, tau, out)


@wp.func
def _eq_dev_rho(e: wp.vec3, rho: float, drho: float, u: wp.vec3, weight: float) -> float:
    v = wp.dot(e, u)
    return weight * (drho + rho * (3.0 * v + 4.5 * v * v - 1.5 * wp.dot(u, u)))


@wp.kernel(enable_backward=False)
def apply_jets_flow(
    d: Domain, geom: Geometry, state: Fields, low_m: wp.vec3,
    jet_count: wp.array(dtype=int),
    jet_pos: wp.array(dtype=wp.vec3),
    jet_dir: wp.array(dtype=wp.vec3),
    jet_params: wp.array(dtype=wp.vec4),
    f_dst: wp.array(dtype=wp.float16),
):
    n_jets = jet_count[0]
    if n_jets <= 0:
        return
    i = wp.tid()
    if geom.material[i] != 0 or geom.porosity[i] <= 0.0:
        return
    nx = d.n[0]; ny = d.n[1]
    x = i % nx
    y = (i // nx) % ny
    z = i // (nx * ny)
    dx = d.dx
    px = low_m[0] + (float(x) + 0.5) * dx
    py = low_m[1] + (float(y) + 0.5) * dx
    pz = low_m[2] + (float(z) + 0.5) * dx

    best_w = float(0.0)
    w_sum = float(0.0)
    u_acc = wp.vec3(0.0, 0.0, 0.0)
    for k in range(n_jets):
        pos = jet_pos[k]
        jdir = jet_dir[k]
        prm = jet_params[k]
        rad = wp.max(prm[0], 0.85 * dx)
        spd = prm[1]
        if spd <= 0.0:
            continue
        rx = px - pos[0]; ry = py - pos[1]; rz = pz - pos[2]
        axial = rx * jdir[0] + ry * jdir[1] + rz * jdir[2]
        if axial >= -0.5 * dx and axial <= 1.5 * dx:
            ox = rx - axial * jdir[0]
            oy = ry - axial * jdir[1]
            oz = rz - axial * jdir[2]
            r2 = ox * ox + oy * oy + oz * oz
            if r2 <= rad * rad:
                rn = wp.sqrt(r2) / rad
                t = wp.clamp((rn - 0.5) / 0.5, 0.0, 1.0)
                w_rad = 1.0 - t * t * (3.0 - 2.0 * t)
                if w_rad > 0.0:
                    u_acc = u_acc + jdir * (spd * w_rad)
                    w_sum = w_sum + w_rad
                    if w_rad > best_w:
                        best_w = w_rad
    if best_w <= 0.0:
        return
    u_tgt = u_acc / wp.max(w_sum, 1.0e-6)
    spd_t = wp.length(u_tgt)
    if spd_t > 0.16:
        u_tgt = u_tgt * (0.16 / spd_t)
    blend = 0.85 * best_w
    u_cur = state.velocity[i]
    u_new = u_cur * (1.0 - blend) + u_tgt * blend
    state.velocity[i] = u_new
    drho = wp.clamp(state.density[i] - 1.0, -0.08, 0.08)
    rho = 1.0 + drho
    state.density[i] = rho
    count = geom.porosity.shape[0]
    for q in range(19):
        e_i = d.directions[q]
        e = wp.vec3(float(e_i[0]), float(e_i[1]), float(e_i[2]))
        feq = _eq_dev_rho(e, rho, drho, u_new, d.weights[q])
        f_old = float(f_dst[q * count + i])
        f_dst[q * count + i] = wp.float16((1.0 - blend) * f_old + blend * feq)


@wp.kernel(enable_backward=False)
def apply_jets_thermal(
    d: Domain, geom: Geometry, db: Substance, state: Fields, low_m: wp.vec3,
    jet_count: wp.array(dtype=int),
    jet_pos: wp.array(dtype=wp.vec3),
    jet_dir: wp.array(dtype=wp.vec3),
    jet_params: wp.array(dtype=wp.vec4),
    gas_dst: wp.array(dtype=wp.vec4),
):
    n_jets = jet_count[0]
    if n_jets <= 0:
        return
    i = wp.tid()
    if geom.material[i] != 0 or geom.porosity[i] <= 0.0:
        return
    nx = d.n[0]; ny = d.n[1]
    x = i % nx
    y = (i // nx) % ny
    z = i // (nx * ny)
    dx = d.dx
    px = low_m[0] + (float(x) + 0.5) * dx
    py = low_m[1] + (float(y) + 0.5) * dx
    pz = low_m[2] + (float(z) + 0.5) * dx

    best_w = float(0.0)
    w_sum = float(0.0)
    h_acc = float(0.0)
    for k in range(n_jets):
        pos = jet_pos[k]
        jdir = jet_dir[k]
        prm = jet_params[k]
        rad = wp.max(prm[0], 0.85 * dx)
        if prm[1] <= 0.0:
            continue
        rx = px - pos[0]; ry = py - pos[1]; rz = pz - pos[2]
        axial = rx * jdir[0] + ry * jdir[1] + rz * jdir[2]
        if axial >= -0.5 * dx and axial <= 1.5 * dx:
            ox = rx - axial * jdir[0]
            oy = ry - axial * jdir[1]
            oz = rz - axial * jdir[2]
            r2 = ox * ox + oy * oy + oz * oz
            if r2 <= rad * rad:
                rn = wp.sqrt(r2) / rad
                t = wp.clamp((rn - 0.5) / 0.5, 0.0, 1.0)
                w_rad = 1.0 - t * t * (3.0 - 2.0 * t)
                if w_rad > 0.0:
                    h_acc = h_acc + prm[2] * w_rad
                    w_sum = w_sum + w_rad
                    if w_rad > best_w:
                        best_w = w_rad
    if best_w <= 0.0:
        return
    h_tgt = h_acc / wp.max(w_sum, 1.0e-6)
    blend = 0.85 * best_w
    g_old = gas_dst[i]
    g_tgt = wp.vec4(h_tgt, d.air[2], 0.0, 0.0)
    g_new = g_old * (1.0 - blend) + g_tgt * blend
    gas_dst[i] = g_new
    state.gas_props[i] = properties(0, g_new[0], db)


@wp.kernel(enable_backward=False)
def apply_outlets_and_porous(
    d: Domain, geom: Geometry, state: Fields, low_m: wp.vec3, scale: float,
    outlet_count: wp.array(dtype=int),
    outlet_pos: wp.array(dtype=wp.vec3),
    outlet_dir: wp.array(dtype=wp.vec3),
    outlet_params: wp.array(dtype=wp.vec4),
    porous_count: wp.array(dtype=int),
    porous_pos: wp.array(dtype=wp.vec3),
    porous_hs: wp.array(dtype=wp.vec3),
    porous_params: wp.array(dtype=wp.vec4),
    f_dst: wp.array(dtype=wp.float16),
):
    n_out = outlet_count[0]
    n_por = porous_count[0]
    if n_out <= 0 and n_por <= 0:
        return
    i = wp.tid()
    if geom.material[i] != 0 or geom.porosity[i] <= 0.0:
        return
    nx = d.n[0]; ny = d.n[1]
    x = i % nx; y = (i // nx) % ny; z = i // (nx * ny)
    dx = d.dx
    px = low_m[0] + (float(x) + 0.5) * dx
    py = low_m[1] + (float(y) + 0.5) * dx
    pz = low_m[2] + (float(z) + 0.5) * dx

    u_cur = state.velocity[i]
    u_new = u_cur
    drho = wp.clamp(state.density[i] - 1.0, -0.08, 0.08)
    modified = float(0.0)
    blend = float(0.0)

    # 1. PressureOutlet / FanZone (axial momentum source or suction sink)
    if n_out > 0:
        du_acc = wp.vec3(0.0, 0.0, 0.0)
        best_w = float(0.0)
        dp_eff = float(0.0)
        for k in range(n_out):
            pos = outlet_pos[k]
            odir = outlet_dir[k]
            prm = outlet_params[k]
            rad = wp.max(prm[0], 0.85 * dx)
            dp_pa = prm[1]
            if wp.abs(dp_pa) < 1.0e-5:
                continue
            rx = px - pos[0]; ry = py - pos[1]; rz = pz - pos[2]
            axial = rx * odir[0] + ry * odir[1] + rz * odir[2]
            if axial >= -1.0 * dx and axial <= 1.5 * dx:
                ox = rx - axial * odir[0]; oy = ry - axial * odir[1]; oz = rz - axial * odir[2]
                r2 = ox * ox + oy * oy + oz * oz
                if r2 <= rad * rad:
                    rn = wp.sqrt(r2) / rad
                    t = wp.clamp((rn - 0.5) / 0.5, 0.0, 1.0)
                    w_rad = 1.0 - t * t * (3.0 - 2.0 * t)
                    if w_rad > 0.0:
                        thick = wp.max(2.5 * dx, 0.05)
                        accel = dp_pa / (wp.max(d.air[0], 0.5) * thick)
                        du_lat = wp.clamp((accel * d.dt) / wp.max(scale, 1.0e-6), -0.04, 0.04)
                        du_acc = du_acc + odir * (du_lat * w_rad)
                        dp_eff = dp_eff + dp_pa * w_rad
                        if w_rad > best_w:
                            best_w = w_rad
        if best_w > 0.0:
            u_new = u_new + du_acc
            drho = wp.clamp(drho + wp.clamp(dp_eff / 101325.0, -0.02, 0.02) * best_w, -0.08, 0.08)
            modified = 1.0
            blend = wp.max(blend, 0.45 * best_w)

    # 2. PorousZone (semi-implicit unconditionally stable Darcy-Forchheimer drag)
    if n_por > 0:
        drag_total = float(0.0)
        u_phys_spd = wp.length(u_new) * scale
        for k in range(n_por):
            pos = porous_pos[k]
            hs = porous_hs[k]
            prm = porous_params[k]
            if (wp.abs(px - pos[0]) <= hs[0] + 0.5 * dx and
                wp.abs(py - pos[1]) <= hs[1] + 0.5 * dx and
                wp.abs(pz - pos[2]) <= hs[2] + 0.5 * dx):
                drag_total = drag_total + (prm[0] + prm[1] * u_phys_spd) * d.dt
        if drag_total > 0.0:
            damp = 1.0 / (1.0 + drag_total)
            u_new = u_new * damp
            modified = 1.0
            blend = wp.max(blend, 1.0 - damp)

    if modified <= 0.0:
        return
    spd = wp.length(u_new)
    if spd > 0.16:
        u_new = u_new * (0.16 / spd)
    state.velocity[i] = u_new
    rho = 1.0 + drho
    state.density[i] = rho
    count = geom.porosity.shape[0]
    b = wp.clamp(blend, 0.05, 0.95)
    for q in range(19):
        e_i = d.directions[q]
        e = wp.vec3(float(e_i[0]), float(e_i[1]), float(e_i[2]))
        feq = _eq_dev_rho(e, rho, drho, u_new, d.weights[q])
        f_old = float(f_dst[q * count + i])
        f_dst[q * count + i] = wp.float16((1.0 - b) * f_old + b * feq)


@wp.kernel(enable_backward=False)
def apply_heat_sources(
    d: Domain, geom: Geometry, db: Substance, state: Fields, low_m: wp.vec3,
    heat_count: wp.array(dtype=int),
    heat_pos: wp.array(dtype=wp.vec3),
    heat_hs: wp.array(dtype=wp.vec3),
    heat_params: wp.array(dtype=wp.vec4),
    gas_dst: wp.array(dtype=wp.vec4),
):
    n_h = heat_count[0]
    if n_h <= 0:
        return
    i = wp.tid()
    nx = d.n[0]; ny = d.n[1]
    x = i % nx; y = (i // nx) % ny; z = i // (nx * ny)
    dx = d.dx
    px = low_m[0] + (float(x) + 0.5) * dx
    py = low_m[1] + (float(y) + 0.5) * dx
    pz = low_m[2] + (float(z) + 0.5) * dx

    for k in range(n_h):
        pos = heat_pos[k]
        hs = heat_hs[k]
        prm = heat_params[k]
        # prm: (q_vol_W_m3, has_target, h_gas_target, h_solid_target_unused_or_temp_k)
        if (wp.abs(px - pos[0]) <= wp.max(hs[0], 0.6 * dx) and
            wp.abs(py - pos[1]) <= wp.max(hs[1], 0.6 * dx) and
            wp.abs(pz - pos[2]) <= wp.max(hs[2], 0.6 * dx)):
            mat_id = geom.material[i]
            if mat_id == 0 and geom.porosity[i] > 0.0:
                g = gas_dst[i]
                if prm[1] > 0.5:
                    h_new = g[0] * 0.75 + prm[2] * 0.25
                else:
                    dh = wp.clamp(prm[0] * d.dt, -5.0e4, 5.0e4)
                    h_new = wp.clamp(g[0] + dh, 0.0, 4.0e6)
                gas_dst[i] = wp.vec4(h_new, g[1], g[2], g[3])
            elif mat_id > 0:
                if prm[1] > 0.5:
                    # Target temperature mode on solid: approximate via solid cp * (T_tgt - T_amb)
                    t_cur = state.solid_props[i][0]
                    cp_vol = wp.max(state.solid_props[i][2], 1.0e4)
                    dh = wp.clamp(cp_vol * (prm[3] - t_cur) * 0.15, -5.0e6, 5.0e6)
                    state.solid[i] = wp.float64(wp.max(0.0, float(state.solid[i]) + dh))
                else:
                    dh = wp.clamp(prm[0] * d.dt, -5.0e6, 5.0e6)
                    state.solid[i] = wp.float64(wp.max(0.0, float(state.solid[i]) + dh))


@wp.kernel(enable_backward=False)
def step_species_kernel(
    d: Domain, geom: Geometry, vel: wp.array(dtype=wp.vec3), low_m: wp.vec3, scale: float,
    src_count: wp.array(dtype=int),
    src_pos: wp.array(dtype=wp.vec3),
    src_params: wp.array(dtype=wp.vec4),
    c_in: wp.array(dtype=float),
    c_out: wp.array(dtype=float),
):
    i = wp.tid()
    nx = d.n[0]; ny = d.n[1]; nz = d.n[2]
    if geom.porosity[i] <= 0.0:
        c_out[i] = 0.0
        return
    x = i % nx; y = (i // nx) % ny; z = i // (nx * ny)
    # Outflow boundary zero-gradient / ambient 0 on inflow faces
    if x == 0 or x == nx - 1 or y == 0 or y == ny - 1 or z == 0 or z == nz - 1:
        c_out[i] = c_in[i] * 0.92
        return
    u = vel[i]
    # Semi-Lagrangian backtrace in cell coordinates (u is already in dx/dt lattice units!)
    bx = wp.clamp(float(x) - u[0], 0.5, float(nx) - 1.5)
    by = wp.clamp(float(y) - u[1], 0.5, float(ny) - 1.5)
    bz = wp.clamp(float(z) - u[2], 0.5, float(nz) - 1.5)
    c_adv = _sample_scalar_trilinear(c_in, bx, by, bz, nx, ny, nz)
    # Mild isotropic diffusion (stability-clamped)
    c0 = c_in[i]
    lap = (c_in[i - 1] + c_in[i + 1] + c_in[i - nx] + c_in[i + nx] +
           c_in[i - nx * ny] + c_in[i + nx * ny] - 6.0 * c0)
    n_src = src_count[0]
    diff = float(1.0e-4)
    if n_src > 0:
        diff = src_params[0][2]
    alpha = wp.clamp(diff * d.dt / wp.max(d.dx * d.dx, 1.0e-6), 0.0, 0.10)
    c_val = c_adv + alpha * lap
    # Source injection
    dx = d.dx
    px = low_m[0] + (float(x) + 0.5) * dx
    py = low_m[1] + (float(y) + 0.5) * dx
    pz = low_m[2] + (float(z) + 0.5) * dx
    for k in range(n_src):
        pos = src_pos[k]
        prm = src_params[k]
        rad = wp.max(prm[0], 1.1 * dx)
        rx = px - pos[0]; ry = py - pos[1]; rz = pz - pos[2]
        r2 = rx * rx + ry * ry + rz * rz
        if r2 <= rad * rad:
            w = 1.0 - wp.sqrt(r2) / rad
            c_val = c_val + prm[1] * d.dt * (0.35 + 0.65 * w)
    c_out[i] = wp.clamp(c_val * 0.9992, 0.0, 10.0)

@wp.kernel(enable_backward=False)
def coarse_to_fine(
    d_c: Domain, d_f: Domain,
    geom_c: Geometry,
    c_vel0: wp.array(dtype=wp.vec3), c_vel1: wp.array(dtype=wp.vec3),
    c_rho0: wp.array(dtype=float), c_rho1: wp.array(dtype=float),
    c_f0: wp.array(dtype=wp.float16), c_f1: wp.array(dtype=wp.float16),
    c_temp: float, alpha: float,
    off_x: int, off_y: int, off_z: int,
    ghost_ids: wp.array(dtype=int),
    f_f: wp.array(dtype=wp.float16),
    f_vel: wp.array(dtype=wp.vec3),
    f_rho: wp.array(dtype=float),
):
    i_f = ghost_ids[wp.tid()]
    fnx = d_f.n[0]; fny = d_f.n[1]
    cnx = d_c.n[0]; cny = d_c.n[1]; cnz = d_c.n[2]
    f_count = f_rho.shape[0]
    c_count = c_rho0.shape[0]

    xf = i_f % fnx
    yf = (i_f // fnx) % fny
    zf = i_f // (fnx * fny)

    xc = float(off_x) + 0.5 * float(xf) - 0.25
    yc = float(off_y) + 0.5 * float(yf) - 0.25
    zc = float(off_z) + 0.5 * float(zf) - 0.25

    xc_cl = wp.clamp(xc, 0.0, float(cnx - 1) - 1.0e-4)
    yc_cl = wp.clamp(yc, 0.0, float(cny - 1) - 1.0e-4)
    zc_cl = wp.clamp(zc, 0.0, float(cnz - 1) - 1.0e-4)

    x0 = int(wp.floor(xc_cl)); y0 = int(wp.floor(yc_cl)); z0 = int(wp.floor(zc_cl))
    x1 = wp.min(x0 + 1, cnx - 1); y1 = wp.min(y0 + 1, cny - 1); z1 = wp.min(z0 + 1, cnz - 1)
    fx = xc_cl - float(x0); fy = yc_cl - float(y0); fz = zc_cl - float(z0)

    w_sum = float(0.0)
    rho_acc = float(0.0)
    u_acc = wp.vec3(0.0)
    best_w = float(-1.0)
    near_idx = int(-1)
    a0 = 1.0 - alpha

    for dz in range(2):
        cz = z0 if dz == 0 else z1
        wz = (1.0 - fz) if dz == 0 else fz
        for dy in range(2):
            cy = y0 if dy == 0 else y1
            wy = (1.0 - fy) if dy == 0 else fy
            for dx in range(2):
                cx = x0 if dx == 0 else x1
                wx = (1.0 - fx) if dx == 0 else fx
                ci = (cz * cny + cy) * cnx + cx
                if geom_c.porosity[ci] > 0.0:
                    w = wx * wy * wz
                    rc = a0 * c_rho0[ci] + alpha * c_rho1[ci]
                    uc = a0 * c_vel0[ci] + alpha * c_vel1[ci]
                    rho_acc += w * rc
                    u_acc += w * uc
                    w_sum += w
                    if w > best_w:
                        best_w = w
                        near_idx = ci

    if w_sum > 1.0e-6:
        rho = wp.clamp(rho_acc / w_sum, 0.85, 1.15)
        u = u_acc / w_sum
    else:
        rho = 1.0
        u = wp.vec3(0.0)
    drho = rho - 1.0
    f_vel[i_f] = u
    f_rho[i_f] = rho

    nu = viscosity(c_temp, d_c.air)
    tau_c = 0.5 + 3.0 * nu * d_c.dt / (d_c.dx * d_c.dx)
    tau_f = 0.5 + 3.0 * nu * d_f.dt / (d_f.dx * d_f.dx)
    scale_c2f = wp.clamp(tau_f / (2.0 * tau_c), 0.0, 1.0)

    r_n = float(1.0)
    u_n = wp.vec3(0.0)
    if near_idx >= 0:
        r_n = wp.clamp(a0 * c_rho0[near_idx] + alpha * c_rho1[near_idx], 0.85, 1.15)
        u_n = a0 * c_vel0[near_idx] + alpha * c_vel1[near_idx]

    for q in range(19):
        w_q = d_f.weights[q]
        e_q = wp.vec3(d_f.directions[q])
        g_eq_f = _eq_dev_rho(e_q, rho, drho, u, w_q)
        g_out = g_eq_f
        if near_idx >= 0:
            g_c_q = a0 * float(c_f0[q * c_count + near_idx]) + alpha * float(c_f1[q * c_count + near_idx])
            g_neq = g_c_q - _eq_dev_rho(e_q, r_n, r_n - 1.0, u_n, w_q)
            g_out = g_eq_f + scale_c2f * g_neq
        f_f[q * f_count + i_f] = wp.float16(wp.clamp(g_out, -0.999 * w_q, 2.0 * w_q))

@wp.kernel(enable_backward=False)
def fine_to_coarse(
    d_c: Domain, d_f: Domain,
    geom_f: Geometry,
    off_x: int, off_y: int, off_z: int,
    restrict_ids: wp.array(dtype=int),
    f_f: wp.array(dtype=wp.float16),
    f_vel: wp.array(dtype=wp.vec3),
    f_rho: wp.array(dtype=float),
    c_temp: float,
    c_f: wp.array(dtype=wp.float16),
    c_vel: wp.array(dtype=wp.vec3),
    c_rho: wp.array(dtype=float),
):
    i_c = restrict_ids[wp.tid()]
    cnx = d_c.n[0]; cny = d_c.n[1]
    fnx = d_f.n[0]; fny = d_f.n[1]
    f_count = f_rho.shape[0]
    c_count = c_rho.shape[0]

    xc = i_c % cnx
    yc = (i_c // cnx) % cny
    zc = i_c // (cnx * cny)

    bx = 2 * (xc - off_x)
    by = 2 * (yc - off_y)
    bz = 2 * (zc - off_z)

    n_fl = int(0)
    rho_sum = float(0.0)
    u_sum = wp.vec3(0.0)
    for dz in range(2):
        for dy in range(2):
            for dx in range(2):
                jf = ((bz + dz) * fny + (by + dy)) * fnx + (bx + dx)
                if geom_f.porosity[jf] > 0.0:
                    n_fl += 1
                    rho_sum += f_rho[jf]
                    u_sum += f_vel[jf]

    if n_fl == 0:
        return
    inv_n = 1.0 / float(n_fl)
    rho_avg = wp.clamp(rho_sum * inv_n, 0.85, 1.15)
    drho_avg = rho_avg - 1.0
    u_avg = u_sum * inv_n
    c_vel[i_c] = u_avg
    c_rho[i_c] = rho_avg

    nu = viscosity(c_temp, d_c.air)
    tau_c = 0.5 + 3.0 * nu * d_c.dt / (d_c.dx * d_c.dx)
    tau_f = 0.5 + 3.0 * nu * d_f.dt / (d_f.dx * d_f.dx)
    scale_f2c = wp.clamp((2.0 * tau_c) / tau_f, 0.0, 1.5)

    for q in range(19):
        g_sum = float(0.0)
        q_off = q * f_count
        for dz in range(2):
            for dy in range(2):
                for dx in range(2):
                    jf = ((bz + dz) * fny + (by + dy)) * fnx + (bx + dx)
                    if geom_f.porosity[jf] > 0.0:
                        g_sum += float(f_f[q_off + jf])
        g_avg = g_sum * inv_n
        w_q = d_c.weights[q]
        e_q = wp.vec3(d_c.directions[q])
        g_eq_c = _eq_dev_rho(e_q, rho_avg, drho_avg, u_avg, w_q)
        g_out = g_eq_c + scale_f2c * (g_avg - g_eq_c)
        c_f[q * c_count + i_c] = wp.float16(wp.clamp(g_out, -0.999 * w_q, 2.0 * w_q))

@wp.kernel(enable_backward=False)
def check_fine_finite(vel: wp.array(dtype=wp.vec3), rho: wp.array(dtype=float), bad: wp.array(dtype=int)):
    i = wp.tid()
    v = vel[i]
    r = rho[i]
    if not (wp.isfinite(v[0]) and wp.isfinite(v[1]) and wp.isfinite(v[2]) and wp.isfinite(r) and r > 0.0):
        bad[0] = 1

@wp.func
def properties(m: int, h: float, db: Substance):
    x = h / db.interval[m]
    k = wp.clamp(int(x), 0, db.table.shape[1] - 2)
    return wp.lerp(db.table[m, k], db.table[m, k + 1], x - float(k))

@wp.kernel(enable_backward=False)
def coarse_to_fine_thermal(
    d_c: Domain, d_f: Domain,
    geom_c: Geometry, db: Substance,
    c_vel0: wp.array(dtype=wp.vec3), c_vel1: wp.array(dtype=wp.vec3),
    c_rho0: wp.array(dtype=float), c_rho1: wp.array(dtype=float),
    c_f0: wp.array(dtype=wp.float16), c_f1: wp.array(dtype=wp.float16),
    c_gas0: wp.array(dtype=wp.vec4), c_gas1: wp.array(dtype=wp.vec4),
    alpha: float,
    off_x: int, off_y: int, off_z: int,
    ghost_ids: wp.array(dtype=int),
    f_f: wp.array(dtype=wp.float16),
    f_vel: wp.array(dtype=wp.vec3),
    f_rho: wp.array(dtype=float),
    f_gas: wp.array(dtype=wp.vec4),
    f_gas_props: wp.array(dtype=wp.vec3),
):
    i_f = ghost_ids[wp.tid()]
    fnx = d_f.n[0]; fny = d_f.n[1]
    cnx = d_c.n[0]; cny = d_c.n[1]; cnz = d_c.n[2]
    f_count = f_rho.shape[0]
    c_count = c_rho0.shape[0]

    xf = i_f % fnx
    yf = (i_f // fnx) % fny
    zf = i_f // (fnx * fny)

    xc = float(off_x) + 0.5 * float(xf) - 0.25
    yc = float(off_y) + 0.5 * float(yf) - 0.25
    zc = float(off_z) + 0.5 * float(zf) - 0.25

    xc_cl = wp.clamp(xc, 0.0, float(cnx - 1) - 1.0e-4)
    yc_cl = wp.clamp(yc, 0.0, float(cny - 1) - 1.0e-4)
    zc_cl = wp.clamp(zc, 0.0, float(cnz - 1) - 1.0e-4)

    x0 = int(wp.floor(xc_cl)); y0 = int(wp.floor(yc_cl)); z0 = int(wp.floor(zc_cl))
    x1 = wp.min(x0 + 1, cnx - 1); y1 = wp.min(y0 + 1, cny - 1); z1 = wp.min(z0 + 1, cnz - 1)
    fx = xc_cl - float(x0); fy = yc_cl - float(y0); fz = zc_cl - float(z0)

    w_sum = float(0.0)
    rho_acc = float(0.0)
    u_acc = wp.vec3(0.0)
    g_acc = wp.vec4(0.0)
    best_w = float(-1.0)
    near_idx = int(-1)
    a0 = 1.0 - alpha

    for dz in range(2):
        cz = z0 if dz == 0 else z1
        wz = (1.0 - fz) if dz == 0 else fz
        for dy in range(2):
            cy = y0 if dy == 0 else y1
            wy = (1.0 - fy) if dy == 0 else fy
            for dx in range(2):
                cx = x0 if dx == 0 else x1
                wx = (1.0 - fx) if dx == 0 else fx
                ci = (cz * cny + cy) * cnx + cx
                if geom_c.porosity[ci] > 0.0:
                    w = wx * wy * wz
                    rc = a0 * c_rho0[ci] + alpha * c_rho1[ci]
                    uc = a0 * c_vel0[ci] + alpha * c_vel1[ci]
                    gc = a0 * c_gas0[ci] + alpha * c_gas1[ci]
                    rho_acc += w * rc
                    u_acc += w * uc
                    g_acc += w * gc
                    w_sum += w
                    if w > best_w:
                        best_w = w
                        near_idx = ci

    if w_sum > 1.0e-6:
        inv_w = 1.0 / w_sum
        rho = wp.clamp(rho_acc * inv_w, 0.85, 1.15)
        u = u_acc * inv_w
        gf = g_acc * inv_w
        gf = wp.vec4(gf[0], wp.max(gf[1], 0.0), wp.max(gf[2], 0.0), wp.max(gf[3], 0.0))
    else:
        rho = 1.0
        u = wp.vec3(0.0)
        gf = wp.vec4(0.0, d_c.air[2], 0.0, 0.0)

    drho = rho - 1.0
    f_vel[i_f] = u
    f_rho[i_f] = rho
    f_gas[i_f] = gf
    gp = properties(0, gf[0], db)
    f_gas_props[i_f] = gp

    nu = viscosity(gp[0], d_c.air)
    tau_c = 0.5 + 3.0 * nu * d_c.dt / (d_c.dx * d_c.dx)
    tau_f = 0.5 + 3.0 * nu * d_f.dt / (d_f.dx * d_f.dx)
    scale_c2f = wp.clamp(tau_f / (2.0 * tau_c), 0.0, 1.0)

    r_n = float(1.0)
    u_n = wp.vec3(0.0)
    if near_idx >= 0:
        r_n = wp.clamp(a0 * c_rho0[near_idx] + alpha * c_rho1[near_idx], 0.85, 1.15)
        u_n = a0 * c_vel0[near_idx] + alpha * c_vel1[near_idx]

    for q in range(19):
        w_q = d_f.weights[q]
        e_q = wp.vec3(d_f.directions[q])
        g_eq_f = _eq_dev_rho(e_q, rho, drho, u, w_q)
        g_out = g_eq_f
        if near_idx >= 0:
            g_c_q = a0 * float(c_f0[q * c_count + near_idx]) + alpha * float(c_f1[q * c_count + near_idx])
            g_neq = g_c_q - _eq_dev_rho(e_q, r_n, r_n - 1.0, u_n, w_q)
            g_out = g_eq_f + scale_c2f * g_neq
        f_f[q * f_count + i_f] = wp.float16(wp.clamp(g_out, -0.999 * w_q, 2.0 * w_q))


@wp.kernel(enable_backward=False)
def fine_to_coarse_thermal(
    d_c: Domain, d_f: Domain,
    geom_c: Geometry, geom_f: Geometry, db: Substance,
    off_x: int, off_y: int, off_z: int,
    restrict_ids: wp.array(dtype=int),
    f_f: wp.array(dtype=wp.float16),
    f_vel: wp.array(dtype=wp.vec3),
    f_rho: wp.array(dtype=float),
    f_gas: wp.array(dtype=wp.vec4),
    f_emission: wp.array(dtype=float),
    f_power: wp.array(dtype=float),
    f_solid: wp.array(dtype=wp.float64),
    c_f: wp.array(dtype=wp.float16),
    c_vel: wp.array(dtype=wp.vec3),
    c_rho: wp.array(dtype=float),
    c_gas: wp.array(dtype=wp.vec4),
    c_gas_props: wp.array(dtype=wp.vec3),
    c_emission: wp.array(dtype=float),
    c_power: wp.array(dtype=float),
    c_solid: wp.array(dtype=wp.float64),
    c_solid_props: wp.array(dtype=wp.vec3),
):
    i_c = restrict_ids[wp.tid()]
    cnx = d_c.n[0]; cny = d_c.n[1]
    fnx = d_f.n[0]; fny = d_f.n[1]
    f_count = f_rho.shape[0]
    c_count = c_rho.shape[0]

    xc = i_c % cnx
    yc = (i_c // cnx) % cny
    zc = i_c // (cnx * cny)

    bx = 2 * (xc - off_x)
    by = 2 * (yc - off_y)
    bz = 2 * (zc - off_z)

    cp = geom_c.porosity[i_c]
    cm = geom_c.material[i_c]

    if cp > 0.0:
        n_fl = int(0)
        rho_sum = float(0.0)
        u_sum = wp.vec3(0.0)
        g_sum = wp.vec4(0.0)
        em_sum = float(0.0)
        pw_sum = float(0.0)
        for dz in range(2):
            for dy in range(2):
                for dx in range(2):
                    jf = ((bz + dz) * fny + (by + dy)) * fnx + (bx + dx)
                    if geom_f.porosity[jf] > 0.0:
                        n_fl += 1
                        rho_sum += f_rho[jf]
                        u_sum += f_vel[jf]
                        g_sum += f_gas[jf]
                        em_sum += f_emission[jf]
                        pw_sum += f_power[jf]
        if n_fl > 0:
            inv_n = 1.0 / float(n_fl)
            rho_avg = wp.clamp(rho_sum * inv_n, 0.85, 1.15)
            drho_avg = rho_avg - 1.0
            u_avg = u_sum * inv_n
            gas_avg = g_sum * inv_n
            gas_avg = wp.vec4(gas_avg[0], wp.max(gas_avg[1], 0.0), wp.max(gas_avg[2], 0.0), wp.max(gas_avg[3], 0.0))
            c_vel[i_c] = u_avg
            c_rho[i_c] = rho_avg
            c_gas[i_c] = gas_avg
            gp = properties(0, gas_avg[0], db)
            c_gas_props[i_c] = gp
            c_emission[i_c] = em_sum * inv_n
            c_power[i_c] = pw_sum * inv_n

            nu = viscosity(gp[0], d_c.air)
            tau_c = 0.5 + 3.0 * nu * d_c.dt / (d_c.dx * d_c.dx)
            tau_f = 0.5 + 3.0 * nu * d_f.dt / (d_f.dx * d_f.dx)
            scale_f2c = wp.clamp((2.0 * tau_c) / tau_f, 0.0, 1.5)

            for q in range(19):
                fq_sum = float(0.0)
                q_off = q * f_count
                for dz in range(2):
                    for dy in range(2):
                        for dx in range(2):
                            jf = ((bz + dz) * fny + (by + dy)) * fnx + (bx + dx)
                            if geom_f.porosity[jf] > 0.0:
                                fq_sum += float(f_f[q_off + jf])
                g_avg = fq_sum * inv_n
                w_q = d_c.weights[q]
                e_q = wp.vec3(d_c.directions[q])
                g_eq_c = _eq_dev_rho(e_q, rho_avg, drho_avg, u_avg, w_q)
                g_out = g_eq_c + scale_f2c * (g_avg - g_eq_c)
                c_f[q * c_count + i_c] = wp.float16(wp.clamp(g_out, -0.999 * w_q, 2.0 * w_q))

    if cp < 1.0:
        w_sol = float(0.0)
        h_sol = wp.float64(0.0)
        for dz in range(2):
            for dy in range(2):
                for dx in range(2):
                    jf = ((bz + dz) * fny + (by + dy)) * fnx + (bx + dx)
                    fp = geom_f.porosity[jf]
                    if fp < 1.0 and geom_f.material[jf] == cm:
                        ws = 1.0 - fp
                        w_sol += ws
                        h_sol = h_sol + wp.float64(ws) * f_solid[jf]
        if w_sol > 1.0e-6:
            h_avg = h_sol / wp.float64(w_sol)
            c_solid[i_c] = h_avg
            c_solid_props[i_c] = properties(cm, float(h_avg), db)


@wp.kernel(enable_backward=False)
def check_fine_thermal_finite(
    vel: wp.array(dtype=wp.vec3), rho: wp.array(dtype=float),
    gas: wp.array(dtype=wp.vec4), gas_props: wp.array(dtype=wp.vec3),
    bad: wp.array(dtype=int),
):
    i = wp.tid()
    v = vel[i]; r = rho[i]; g = gas[i]; gp = gas_props[i]
    if not (wp.isfinite(v[0]) and wp.isfinite(v[1]) and wp.isfinite(v[2])
            and wp.isfinite(r) and r > 0.0
            and wp.isfinite(g[0]) and wp.isfinite(g[1]) and wp.isfinite(g[2]) and wp.isfinite(g[3])
            and wp.isfinite(gp[0]) and gp[0] > 0.0):
        bad[0] = 1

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
    i = wp.tid()
    if geom.porosity[i] == 1.0:
        return
    x = coord(i, d.n)
    e = db.surface[geom.material[i]][0]
    if e <= 0.0:
        s.radiation[i] = 0.0
        return
    local = fourth(s.solid_props[i][0])
    flux = float(0.0)
    for q in range(1, 7):
        ray = d.directions[q]
        cursor = x + ray
        j = address(cursor, d.n)
        if j < 0 or geom.porosity[j] == 1.0:
            while j >= 0:
                if geom.porosity[j] < 1.0:
                    break
                cursor = cursor + ray
                j = address(cursor, d.n)
            remote = fourth(d.air[0])
            eff = e * (1.0 - geom.porosity[i])
            if j >= 0:
                other = db.surface[geom.material[j]][0]
                remote = fourth(s.solid_props[j][0])
                if other > 0.0:
                    eff = (1.0 - wp.max(geom.porosity[i], geom.porosity[j])) / (1.0 / e + 1.0 / other - 1.0)
                else:
                    eff = 0.0
            flux += eff * (remote - local)
    s.radiation[i] = 5.670374419e-8 * flux / d.dx

@wp.func
def harmonic(a: float, b: float):
    return 2.0 * a * b / wp.max(a + b, 1.0e-12)

@wp.kernel
def devolatilize(d: Domain, geom: Geometry, db: Substance, s: Fields):
    i = wp.tid()
    if geom.porosity[i] != 0.0:
        return
    law = db.chemistry[geom.material[i]]
    if law[2] == 0.0 or float(s.fuel[i]) <= 0.0:
        return
    activation = wp.clamp((s.solid_props[i][0] - law[0]) * law[1], 0.0, 1.0)
    if activation == 0.0:
        return
    pos = coord(i, d.n)
    amount = wp.min(float(s.fuel[i]) / float(FACE_LINKS), d.air[2] * law[2] * activation * d.dt / float(FACE_LINKS))
    for q in range(1, FACE_LINKS + 1):
        j = address(pos + d.directions[q], d.n)
        if j >= 0 and geom.porosity[j] > 0.0:
            wp.atomic_add(s.vapor, j, amount)
            s.fuel[i] = s.fuel[i] - wp.float64(amount)

@wp.kernel(enable_backward=False)
def exchange(d: Domain, geom: Geometry, db: Substance, s: Fields, updated: wp.array(dtype=wp.vec4)):
    i = wp.tid()
    p = geom.porosity[i]
    pos = coord(i, d.n)
    g = s.gas[i]
    fluid = s.gas_props[i]
    body = s.solid_props[i] if p < 1.0 else wp.vec3(0.0)
    m = geom.material[i]
    ambient = wp.vec4(0.0, d.air[2], 0.0, 0.0)
    diff = d.dt / (d.dx * d.dx)
    gas_heat = float(0.0)
    solid_heat = (s.radiation[i] * d.dt) if p < 1.0 else float(0.0)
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
            r = geom.porosity[j]
            if p < 1.0 and r < 1.0:
                b = s.solid_props[j]
                k_eff = harmonic(b[1], body[1])
                c_lim = 0.14 * wp.min(body[2], b[2])
                coeff = wp.min(diff * (1.0 - wp.max(p, r)) * k_eff, c_lim)
                solid_heat += coeff * (b[0] - body[0])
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
            owned = db.pore[m]
            if owned > 0.0 and p > owned:
                react = react * (owned * (1.0 - p) / ((1.0 - owned) * p))
            consumed = wp.min(react, float(s.fuel[i]) * (1.0 - p) / p)
            s.fuel[i] = s.fuel[i] - wp.float64(consumed * p / (1.0 - p))
            released = consumed
            g[1] -= released
            g[3] += consumed * db.soot[m]
            solid_heat += released * p * d.energy

        activation = wp.clamp((fluid[0] - d.oxidation[0]) * d.oxidation[1], 0.0, 1.0)
        flame = wp.min(g[1], g[2]) * (1.0 - wp.exp(-d.oxidation[2] * activation * d.dt))
        g[1] -= flame
        g[2] -= flame
        g[0] += flame * d.energy
        g[3] = (g[3] + d.aerosol[0] * flame) * wp.exp(-activation * g[1] * d.aerosol[1] * d.dt)
        burn_tot = (flame + released) * p
        if burn_tot > 0.0:
            s.burned[i] = s.burned[i] + wp.float64(burn_tot)
        s.power[i] = burn_tot * d.energy / d.dt
        s.emission[i] = flame * p * d.energy / d.dt
        s.gas_props[i] = properties(0, g[0], db)
    else:
        g = ambient
        s.power[i] = 0.0
        s.emission[i] = 0.0
    if p < 1.0:
        new_solid = wp.max(wp.float64(0.0), s.solid[i] + wp.float64(solid_heat / (1.0 - p)))
        s.solid[i] = new_solid
        s.solid_props[i] = properties(m, float(new_solid), db)
    updated[i] = g

def lattice(config: Config, grid: Grid, keys: tuple[XYZ, ...], items: tuple[Item, ...],
            thermal_active: bool = True, ground_enabled: bool = True,
            jets: tuple[Jet, ...] = ()) -> tuple[Domain, int]:
    dx, dt, steps = paces(config, grid, keys, items, thermal_active=thermal_active, ground_enabled=ground_enabled, jets=jets)
    d = Domain()
    d.directions = wp.array(LATTICE_DIRECTIONS, dtype=wp.vec3i)
    d.weights = wp.array(LATTICE_WEIGHTS, dtype=float)
    d.n = wp.vec3i(*grid.shape)
    d.dx, d.dt, d.gravity, d.cs = dx, dt, config.gravity, config.smagorinsky
    d.air = wp.vec4(config.ambient_c + K0, config.air_density,
                    config.air_density * config.oxygen, config.diffusivity)
    d.energy = config.heat_per_oxygen
    d.oxidation = wp.vec3(config.gas_ignition_c + K0, 1. / (config.gas_hot_c - config.gas_ignition_c),
                          config.oxidation_rate)
    d.aerosol = wp.vec2(config.gas_soot_yield, config.soot_oxidation)
    return d, steps

class Solver:
    def __init__(self, scene: Scene, items: tuple[Item, ...], grid: Grid, config: Config,
                 objects: list[bpy.types.Object], calm: bool, bodies=(),
                 fine_grid: Grid | None = None, fine_offset: tuple[int, int, int] | None = None):
        detect_compute_device(getattr(config, "device", "auto"))
        self.device = ACTIVE_DEVICE
        self.is_cuda = bool(DEVICE_INFO.get("is_cuda", True))
        self.grid, self.config = grid, config
        self.wind = () if calm else scene.wind
        self.thermal_active, self.combustion_active, _ = scene_physics_flags(scene, items, config)
        self.jets: tuple[Jet, ...] = tuple(getattr(scene, "jets", ()))
        self.heat_sources: tuple[HeatSource, ...] = tuple(getattr(scene, "heat_sources", ()))
        self.outlets: tuple[PressureOutlet, ...] = tuple(getattr(scene, "outlets", ()))
        self.porous_zones: tuple[PorousZone, ...] = tuple(getattr(scene, "porous_zones", ()))
        self.species_sources: tuple[SpeciesSource, ...] = tuple(getattr(scene, "species_sources", ()))
        self.d, self.steps = lattice(config, grid, self.wind, items,
                                     thermal_active=self.thermal_active,
                                     ground_enabled=scene.ground_enabled,
                                     jets=self.jets)
        mode = ("coupled thermal" + (" + combustion" if self.combustion_active else "")) if self.thermal_active else "isothermal flow-only"
        print(f"Solver mode: {mode} ({self.steps} substeps/frame, dt={self.d.dt * 1e3:.3f} ms)", flush=True)
        self.scale = self.d.dx / self.d.dt
        self.tables = Tables(scene.materials, config)
        _p = _domain.ACTIVE_PROFILER
        _t0 = time.perf_counter() if _p is not None else 0.0
        static = sample_environment(grid, scene.environment, objects, self.tables)
        if _p is not None:
            wp.synchronize()
            _p.add_startup("voxel_env_s", time.perf_counter() - _t0)
            _t0 = time.perf_counter()
        self.geo = Occupancy(grid, items, self.tables, static, self.scale, bodies, min_wall_cells=getattr(config, "min_wall_cells", 1))
        if _p is not None:
            wp.synchronize()
            _p.add_startup("voxel_bodies_s", time.perf_counter() - _t0)
            _t0 = time.perf_counter()
        self.buried = np.zeros((grid.count, 2), np.float64)
        self.buried[:, 1] = self.tables.capacity[static[0]]
        self.done = wp.Event() if self.is_cuda else None
        n = grid.count
        self.f = wp.empty(n * 19, dtype=wp.float16)
        self.next_f = wp.empty_like(self.f)
        s = self.s = Fields()
        s.velocity = wp.zeros(n, dtype=wp.vec3)
        self.old_u = wp.empty_like(s.velocity)
        gas = np.zeros((n, 4), np.float32)
        gas[:, GAS_OXYGEN] = self.d.air[2]
        solid = np.zeros(n, np.float32)
        prime_state(gas, solid, self.geo, scene)
        s.solid = wp.array(solid, dtype=wp.float64)
        s.fuel = wp.array(self.tables.capacity[self.geo.mid], dtype=wp.float64)
        s.gas = wp.array(gas, dtype=wp.vec4)
        self.next_gas = wp.empty_like(s.gas)
        s.gas_props = wp.empty(n, dtype=wp.vec3)
        s.solid_props = wp.empty_like(s.gas_props)
        s.radiation, s.vapor, s.power, s.emission = (wp.zeros(n, dtype=float) for _ in range(4))
        s.burned, s.density = wp.zeros(n, dtype=wp.float64), wp.ones(n, dtype=float)
        wind = wp.vec3(*(wind_at(self.wind, 0.) / self.scale))
        wp.launch(initialize_flow, n, [self.d, self.geo.device, wind, self.f, s.velocity])
        wp.launch(temperatures, n, [self.geo.device, self.tables.device, s])
        self._active_np = None
        self._update_active_cells()
        self.gusts = (wp.zeros(self.steps, dtype=wp.vec3), wp.zeros(self.steps, dtype=wp.vec3))
        self._wind_buf = (np.empty((self.steps, 3), np.float32), np.empty((self.steps, 3), np.float32))
        self.published = wp.empty(n, dtype=Published)
        self._bad = wp.zeros(1, dtype=int)
        self.stream = wp.Stream(self.device, priority=-1) if self.is_cuda else None
        self.ready = (wp.Event(), wp.Event()) if self.is_cuda else (None, None)
        wp.launch(publish_state, n, [s.velocity, s.gas, s.gas_props, s.density, s.solid_props,
                  s.emission, s.power, s.fuel, s.burned, s.radiation, self.published, self._bad])
        self.fine_grid = fine_grid if (fine_grid is not None) else None
        self.fine_offset = fine_offset if self.fine_grid is not None else None
        self.old_rho = wp.ones(n, dtype=float) if self.fine_grid is not None else None
        self.fine_steps = 2 * self.steps if self.fine_grid is not None else 0
        self.fine_geo = self.fine_d = self.fine_s = self.fine_f = self.fine_next_f = self.fine_old_u = self.fine_next_gas = None
        self.fine_gusts = self._fine_wind_buf = None
        self._fine_active_np = None
        self.n_fine_interior = self.n_fine_boundary = self.n_fine_ghost = self.n_restrict_coarse = 0
        if self.fine_grid is not None:
            fg = self.fine_grid
            nf = fg.count
            fine_d = Domain()
            fine_d.n = wp.vec3i(*fg.shape)
            fine_d.dx = self.d.dx * 0.5
            fine_d.dt = self.d.dt * 0.5
            fine_d.gravity = self.d.gravity
            fine_d.cs = self.d.cs
            fine_d.air = self.d.air
            fine_d.energy = self.d.energy
            fine_d.oxidation = self.d.oxidation
            fine_d.aerosol = self.d.aerosol
            fine_d.directions = self.d.directions
            fine_d.weights = self.d.weights
            self.fine_d = fine_d
            fine_static = sample_environment(fg, scene.environment, objects, self.tables)
            self.fine_geo = Occupancy(fg, items, self.tables, fine_static, self.scale, bodies, min_wall_cells=getattr(config, "min_wall_cells", 1))
            self.fine_f = wp.empty(nf * 19, dtype=wp.float16)
            self.fine_next_f = wp.empty_like(self.fine_f)
            fs = self.fine_s = Fields()
            fs.velocity = wp.zeros(nf, dtype=wp.vec3)
            self.fine_old_u = wp.empty_like(fs.velocity)
            fs.density = wp.ones(nf, dtype=float)
            if self.thermal_active:
                fgas = np.zeros((nf, 4), np.float32)
                fgas[:, GAS_OXYGEN] = self.d.air[2]
                fsolid = np.zeros(nf, np.float32)
                prime_state(fgas, fsolid, self.fine_geo, scene)
                fs.solid = wp.array(fsolid, dtype=wp.float64)
                fs.fuel = wp.array(self.tables.capacity[self.fine_geo.mid], dtype=wp.float64)
                fs.gas = wp.array(fgas, dtype=wp.vec4)
                self.fine_next_gas = wp.empty_like(fs.gas)
                fs.gas_props = wp.empty(nf, dtype=wp.vec3)
                fs.solid_props = wp.empty_like(fs.gas_props)
                fs.radiation, fs.vapor, fs.power, fs.emission = (wp.zeros(nf, dtype=float) for _ in range(4))
                fs.burned = wp.zeros(nf, dtype=wp.float64)
                wp.launch(temperatures, nf, [self.fine_geo.device, self.tables.device, fs])
            else:
                amb_k = float(config.ambient_c + K0)
                fs.gas_props = wp.array(np.tile(np.array([amb_k, 0.025, 1006.0], np.float32), (nf, 1)), dtype=wp.vec3)
            wp.launch(initialize_flow, nf, [self.fine_d, self.fine_geo.device, wind, self.fine_f, fs.velocity])
            wp.copy(self.fine_old_u, fs.velocity)
            wp.copy(self.old_u, s.velocity)
            wp.copy(self.old_rho, s.density)
            self._update_fine_active_cells()
            self.fine_gusts = (wp.zeros(self.fine_steps, dtype=wp.vec3), wp.zeros(self.fine_steps, dtype=wp.vec3))
            self._fine_wind_buf = (np.empty((self.fine_steps, 3), np.float32), np.empty((self.fine_steps, 3), np.float32))
            print(f"Nested fine solver: {'x'.join(str(int(v)) for v in fg.shape)} at {fg.step:g} mm ({self.n_fine_interior} int, {self.n_fine_boundary} bnd, {self.n_fine_ghost} ghost, {self.n_restrict_coarse} restrict; {self.fine_steps} fine substeps/frame)", flush=True)
        self._coarse_low_m = wp.vec3(*(grid.low * MM).tolist())
        self._fine_low_m = wp.vec3(*(self.fine_grid.low * MM).tolist()) if self.fine_grid is not None else wp.vec3(0.0, 0.0, 0.0)
        self.jet_count = wp.zeros(1, dtype=int)
        self.jet_pos = wp.zeros(MAX_JETS, dtype=wp.vec3)
        self.jet_dir = wp.zeros(MAX_JETS, dtype=wp.vec3)
        self.jet_params = wp.zeros(MAX_JETS, dtype=wp.vec4)
        self._jets_in_graph = any(j.enabled and j.speed_ms > 0.0 for j in self.jets)
        self._upload_jets(self.jets)
        if self._jets_in_graph:
            active_n = sum(1 for j in self.jets if j.enabled and j.speed_ms > 0.0)
            print(f"Forced-air jets active: {active_n}", flush=True)
        # Stage 2 composable physics primitives GPU buffers
        self.heat_count = wp.zeros(1, dtype=int)
        self.heat_pos = wp.zeros(MAX_PRIMITIVES, dtype=wp.vec3)
        self.heat_hs = wp.zeros(MAX_PRIMITIVES, dtype=wp.vec3)
        self.heat_params = wp.zeros(MAX_PRIMITIVES, dtype=wp.vec4)
        self.outlet_count = wp.zeros(1, dtype=int)
        self.outlet_pos = wp.zeros(MAX_PRIMITIVES, dtype=wp.vec3)
        self.outlet_dir = wp.zeros(MAX_PRIMITIVES, dtype=wp.vec3)
        self.outlet_params = wp.zeros(MAX_PRIMITIVES, dtype=wp.vec4)
        self.porous_count = wp.zeros(1, dtype=int)
        self.porous_pos = wp.zeros(MAX_PRIMITIVES, dtype=wp.vec3)
        self.porous_hs = wp.zeros(MAX_PRIMITIVES, dtype=wp.vec3)
        self.porous_params = wp.zeros(MAX_PRIMITIVES, dtype=wp.vec4)
        self.species_count = wp.zeros(1, dtype=int)
        self.species_pos = wp.zeros(MAX_PRIMITIVES, dtype=wp.vec3)
        self.species_params = wp.zeros(MAX_PRIMITIVES, dtype=wp.vec4)
        self._heat_in_graph = any(h.enabled and (abs(h.watts) > 1e-6 or h.target_c is not None) for h in self.heat_sources)
        self._outlets_in_graph = any(o.enabled and abs(o.dp_pa) > 1e-6 for o in self.outlets)
        self._porous_in_graph = any(p.enabled and (p.darcy > 0.0 or p.forchheimer > 0.0) for p in self.porous_zones)
        self._species_in_graph = any(sp.enabled and sp.rate > 0.0 for sp in self.species_sources)
        self.species = wp.zeros(n, dtype=float) if self._species_in_graph else None
        self.next_species = wp.zeros(n, dtype=float) if self._species_in_graph else None
        self._upload_primitives()
        if any((self._heat_in_graph, self._outlets_in_graph, self._porous_in_graph, self._species_in_graph)):
            print(f"Primitives active: heat={len(self.heat_sources)} outlet={len(self.outlets)} porous={len(self.porous_zones)} species={len(self.species_sources)}", flush=True)
        self._posed = None
        if _p is not None:
            wp.synchronize()
            _p.add_startup("solver_alloc_init_s", time.perf_counter() - _t0)
            _t0 = time.perf_counter()
        self._record()
        if _p is not None:
            wp.synchronize()
            _p.add_startup("cuda_graph_record_s", time.perf_counter() - _t0)

    def _upload_jets(self, jets: tuple[Jet, ...]) -> None:
        active = [j for j in jets if j.enabled and j.speed_ms > 0.0][:MAX_JETS]
        pos_np = np.zeros((MAX_JETS, 3), dtype=np.float32)
        dir_np = np.zeros((MAX_JETS, 3), dtype=np.float32)
        prm_np = np.zeros((MAX_JETS, 4), dtype=np.float32)
        for k, j in enumerate(active):
            pos_np[k] = j.position
            dir_np[k] = j.direction
            spd_lat = min(float(j.speed_ms) / max(self.scale, 1e-6), 0.16)
            temp_c = self.config.ambient_c if j.temperature_c is None else float(j.temperature_c)
            h_jet = float(self.tables.enthalpy(0, temp_c))
            prm_np[k] = (float(j.radius_m), spd_lat, h_jet, 0.0)
        wp.copy(self.jet_count, wp.array(np.array([len(active)], dtype=np.int32), dtype=int))
        wp.copy(self.jet_pos, wp.array(pos_np, dtype=wp.vec3))
        wp.copy(self.jet_dir, wp.array(dir_np, dtype=wp.vec3))
        wp.copy(self.jet_params, wp.array(prm_np, dtype=wp.vec4))

    def set_jets(self, jets: tuple[Jet, ...]) -> None:
        self.jets = tuple(jets)
        self._upload_jets(self.jets)
        if not self._jets_in_graph and any(j.enabled and j.speed_ms > 0.0 for j in self.jets):
            wp.synchronize()
            self._jets_in_graph = True
            self._record()

    def _upload_primitives(self) -> None:
        # Heat sources
        h_act = [h for h in self.heat_sources if h.enabled and (abs(h.watts) > 1e-6 or h.target_c is not None)][:MAX_PRIMITIVES]
        hp = np.zeros((MAX_PRIMITIVES, 3), np.float32); hh = np.zeros((MAX_PRIMITIVES, 3), np.float32); hr = np.zeros((MAX_PRIMITIVES, 4), np.float32)
        for k, h in enumerate(h_act):
            hp[k] = h.position; hh[k] = h.half_size
            vol = max(8.0 * h.half_size[0] * h.half_size[1] * h.half_size[2], self.d.dx ** 3)
            q_vol = float(h.watts) / vol
            has_t = 1.0 if h.target_c is not None else 0.0
            h_gas = float(self.tables.enthalpy(0, h.target_c)) if h.target_c is not None else 0.0
            t_k = float(h.target_c + K0) if h.target_c is not None else 0.0
            hr[k] = (q_vol, has_t, h_gas, t_k)
        wp.copy(self.heat_count, wp.array(np.array([len(h_act)], np.int32), dtype=int))
        wp.copy(self.heat_pos, wp.array(hp, dtype=wp.vec3)); wp.copy(self.heat_hs, wp.array(hh, dtype=wp.vec3)); wp.copy(self.heat_params, wp.array(hr, dtype=wp.vec4))
        # Pressure outlets / fans
        o_act = [o for o in self.outlets if o.enabled and abs(o.dp_pa) > 1e-6][:MAX_PRIMITIVES]
        op = np.zeros((MAX_PRIMITIVES, 3), np.float32); od = np.zeros((MAX_PRIMITIVES, 3), np.float32); orp = np.zeros((MAX_PRIMITIVES, 4), np.float32)
        for k, o in enumerate(o_act):
            op[k] = o.position; od[k] = o.direction; orp[k] = (float(o.radius_m), float(o.dp_pa), 0.0, 0.0)
        wp.copy(self.outlet_count, wp.array(np.array([len(o_act)], np.int32), dtype=int))
        wp.copy(self.outlet_pos, wp.array(op, dtype=wp.vec3)); wp.copy(self.outlet_dir, wp.array(od, dtype=wp.vec3)); wp.copy(self.outlet_params, wp.array(orp, dtype=wp.vec4))
        # Porous zones
        p_act = [p for p in self.porous_zones if p.enabled and (p.darcy > 0.0 or p.forchheimer > 0.0)][:MAX_PRIMITIVES]
        pp = np.zeros((MAX_PRIMITIVES, 3), np.float32); ph = np.zeros((MAX_PRIMITIVES, 3), np.float32); pr = np.zeros((MAX_PRIMITIVES, 4), np.float32)
        for k, pz in enumerate(p_act):
            pp[k] = pz.position; ph[k] = pz.half_size; pr[k] = (float(pz.darcy), float(pz.forchheimer), 0.0, 0.0)
        wp.copy(self.porous_count, wp.array(np.array([len(p_act)], np.int32), dtype=int))
        wp.copy(self.porous_pos, wp.array(pp, dtype=wp.vec3)); wp.copy(self.porous_hs, wp.array(ph, dtype=wp.vec3)); wp.copy(self.porous_params, wp.array(pr, dtype=wp.vec4))
        # Species sources
        s_act = [sp for sp in self.species_sources if sp.enabled and sp.rate > 0.0][:MAX_PRIMITIVES]
        sp_p = np.zeros((MAX_PRIMITIVES, 3), np.float32); sp_r = np.zeros((MAX_PRIMITIVES, 4), np.float32)
        for k, sp in enumerate(s_act):
            sp_p[k] = sp.position; sp_r[k] = (float(sp.radius_m), float(sp.rate), float(sp.diffusivity), 0.0)
        wp.copy(self.species_count, wp.array(np.array([len(s_act)], np.int32), dtype=int))
        wp.copy(self.species_pos, wp.array(sp_p, dtype=wp.vec3)); wp.copy(self.species_params, wp.array(sp_r, dtype=wp.vec4))

    def set_primitives(self, heat_sources=None, outlets=None, porous_zones=None, species_sources=None) -> None:
        if heat_sources is not None: self.heat_sources = tuple(heat_sources)
        if outlets is not None: self.outlets = tuple(outlets)
        if porous_zones is not None: self.porous_zones = tuple(porous_zones)
        if species_sources is not None: self.species_sources = tuple(species_sources)
        self._upload_primitives()
        need_rec = False
        if not self._heat_in_graph and any(h.enabled and (abs(h.watts) > 1e-6 or h.target_c is not None) for h in self.heat_sources):
            self._heat_in_graph = True; need_rec = True
        if not self._outlets_in_graph and any(o.enabled and abs(o.dp_pa) > 1e-6 for o in self.outlets):
            self._outlets_in_graph = True; need_rec = True
        if not self._porous_in_graph and any(p.enabled and (p.darcy > 0.0 or p.forchheimer > 0.0) for p in self.porous_zones):
            self._porous_in_graph = True; need_rec = True
        if not self._species_in_graph and any(sp.enabled and sp.rate > 0.0 for sp in self.species_sources):
            self._species_in_graph = True
            self.species = wp.zeros(self.grid.count, dtype=float)
            self.next_species = wp.zeros(self.grid.count, dtype=float)
            need_rec = True
        if need_rec:
            wp.synchronize()
            self._record()

    def carry_fields(self, shift: tuple[int, int, int]):
        def bind(array, stride: int, population: bool = False):
            return array.numpy, (lambda values, array=array: array.assign(values)), stride, population
        shift_stored(self.grid, shift, (
            bind(self.s.velocity, 3), bind(self.old_u, 3), bind(self.s.gas, 4),
            bind(self.s.density, 1), bind(self.f, Q, True),
        ))

    def _update_active_cells(self) -> bool:
        nx, ny, nz = (int(v) for v in self.grid.shape)
        p3 = self.geo.p.reshape((nz, ny, nx))
        fluid = p3 > 0.0
        interior = np.zeros_like(fluid)
        if nx > 2 and ny > 2 and nz > 2:
            inner = p3[1:-1, 1:-1, 1:-1] == 1.0
            for ex, ey, ez in LATTICE_DIRECTIONS[1:]:
                inner &= fluid[1 - ez : nz - 1 - ez, 1 - ey : ny - 1 - ey, 1 - ex : nx - 1 - ex]
            interior[1:-1, 1:-1, 1:-1] = inner
        int_np = np.flatnonzero(interior.ravel()).astype(np.int32)
        bnd_np = np.flatnonzero((fluid & ~interior).ravel()).astype(np.int32)
        changed = (self._active_np is None or
                   not np.array_equal(int_np, self._active_np[0]) or
                   not np.array_equal(bnd_np, self._active_np[1]))
        if changed:
            self._active_np = (int_np, bnd_np)
            self.n_interior = int(int_np.size)
            self.n_boundary = int(bnd_np.size)
            self.n_active = self.n_interior + self.n_boundary
            self.interior_ids = wp.array(int_np, dtype=int) if self.n_interior > 0 else wp.empty(1, dtype=int)
            self.boundary_ids = wp.array(bnd_np, dtype=int) if self.n_boundary > 0 else wp.empty(1, dtype=int)
        wp.launch(set_solid_velocity, self.grid.count, [self.geo.device, self.s.velocity, self.old_u])
        return changed

    def _update_fine_active_cells(self) -> bool:
        if self.fine_grid is None:
            return False
        fg = self.fine_grid
        fnx, fny, fnz = (int(v) for v in fg.shape)
        cnx, cny, cnz = (int(v) for v in self.grid.shape)
        i0, j0, k0 = self.fine_offset
        i1, j1, k1 = i0 + fnx // 2, j0 + fny // 2, k0 + fnz // 2

        p3 = self.fine_geo.p.reshape((fnz, fny, fnx))
        fluid = p3 > 0.0

        # Outer 1-cell shell on faces that border interior coarse cells -> ghost cells
        ghost = np.zeros_like(fluid)
        if i0 > 0: ghost[:, :, 0] = True
        if i1 < cnx: ghost[:, :, -1] = True
        if j0 > 0: ghost[:, 0, :] = True
        if j1 < cny: ghost[:, -1, :] = True
        if k0 > 0: ghost[0, :, :] = True
        if k1 < cnz: ghost[-1, :, :] = True
        ghost &= fluid

        solved = fluid & ~ghost
        interior = np.zeros_like(fluid)
        if fnx > 2 and fny > 2 and fnz > 2:
            inner = (p3[1:-1, 1:-1, 1:-1] == 1.0) & solved[1:-1, 1:-1, 1:-1]
            for ex, ey, ez in LATTICE_DIRECTIONS[1:]:
                inner &= fluid[1 - ez : fnz - 1 - ez, 1 - ey : fny - 1 - ey, 1 - ex : fnx - 1 - ex]
            interior[1:-1, 1:-1, 1:-1] = inner

        int_np = np.flatnonzero(interior.ravel()).astype(np.int32)
        bnd_np = np.flatnonzero((solved & ~interior).ravel()).astype(np.int32)
        gh_np = np.flatnonzero(ghost.ravel()).astype(np.int32)

        # Interior coarse cells strictly inside fine patch (1-coarse-cell buffer from coupled faces)
        c_p3 = self.geo.p.reshape((cnz, cny, cnx))
        r_mask = np.zeros((cnz, cny, cnx), dtype=bool)
        rx0 = i0 + (1 if i0 > 0 else 0)
        rx1 = i1 - (1 if i1 < cnx else 0)
        ry0 = j0 + (1 if j0 > 0 else 0)
        ry1 = j1 - (1 if j1 < cny else 0)
        rz0 = k0 + (1 if k0 > 0 else 0)
        rz1 = k1 - (1 if k1 < cnz else 0)
        if rx0 < rx1 and ry0 < ry1 and rz0 < rz1:
            r_mask[rz0:rz1, ry0:ry1, rx0:rx1] = True if self.thermal_active else (c_p3[rz0:rz1, ry0:ry1, rx0:rx1] > 0.0)
        res_np = np.flatnonzero(r_mask.ravel()).astype(np.int32)

        changed = (
            self._fine_active_np is None
            or not np.array_equal(int_np, self._fine_active_np[0])
            or not np.array_equal(bnd_np, self._fine_active_np[1])
            or not np.array_equal(gh_np, self._fine_active_np[2])
            or not np.array_equal(res_np, self._fine_active_np[3])
        )
        if changed:
            self._fine_active_np = (int_np, bnd_np, gh_np, res_np)
            self.n_fine_interior = int(int_np.size)
            self.n_fine_boundary = int(bnd_np.size)
            self.n_fine_ghost = int(gh_np.size)
            self.n_restrict_coarse = int(res_np.size)
            self.fine_interior_ids = wp.array(int_np, dtype=int) if self.n_fine_interior > 0 else wp.empty(1, dtype=int)
            self.fine_boundary_ids = wp.array(bnd_np, dtype=int) if self.n_fine_boundary > 0 else wp.empty(1, dtype=int)
            self.fine_ghost_ids = wp.array(gh_np, dtype=int) if self.n_fine_ghost > 0 else wp.empty(1, dtype=int)
            self.restrict_coarse_ids = wp.array(res_np, dtype=int) if self.n_restrict_coarse > 0 else wp.empty(1, dtype=int)
        wp.launch(set_solid_velocity, fg.count, [self.fine_geo.device, self.fine_s.velocity, self.fine_old_u])
        return changed

    def move(self, poses: np.ndarray):
        def expose_freed(freed: np.ndarray):
            wp.launch(expose, len(freed), [self.d, self.geo.device, wp.array(freed, dtype=int),
                                           self.f, self.s.velocity])
        def read():
            return self.s.solid.numpy(), self.s.fuel.numpy()
        def write(energy, fuel):
            self.s.solid.assign(energy); self.s.fuel.assign(fuel)
        relocate_bodies(self, poses, expose_freed, read, write)
        changed = self._update_active_cells()
        if self.fine_grid is not None:
            old_fp = self.fine_geo.p.copy()
            self.fine_geo.update(poses, 1.0 / self.config.fps)
            freed_f = np.flatnonzero((old_fp == 0.0) & (self.fine_geo.p > 0.0))
            if freed_f.size:
                wp.launch(expose, len(freed_f), [self.fine_d, self.fine_geo.device, wp.array(freed_f.astype(np.int32), dtype=int),
                                                 self.fine_f, self.fine_s.velocity])
            changed = self._update_fine_active_cells() or changed
        if changed:
            self._record()

    def hot_revoxelize(self, dirty_indices: list[int] | None = None) -> float:
        t0 = time.perf_counter()
        wp.synchronize()
        freed, newly_solid = self.geo.update_dirty(dirty_indices)
        if freed.size:
            wp.launch(expose, len(freed), [self.d, self.geo.device, wp.array(freed.astype(np.int32), dtype=int),
                                           self.f, self.s.velocity], device=self.device)
        if newly_solid.size:
            # Cleanly initialize newly solid cells with ambient solid enthalpy and zero velocity
            wp.launch(set_solid_velocity, self.grid.count, [self.geo.device, self.s.velocity, self.old_u], device=self.device)
            if self.thermal_active:
                solid_np = self.s.solid.numpy()
                solid_np[newly_solid] = 0.0
                self.s.solid.assign(solid_np)
                wp.launch(temperatures, self.grid.count, [self.geo.device, self.tables.device, self.s], device=self.device)
        changed = self._update_active_cells()
        if self.fine_grid is not None:
            freed_f, newly_solid_f = self.fine_geo.update_dirty(dirty_indices)
            if freed_f.size:
                wp.launch(expose, len(freed_f), [self.fine_d, self.fine_geo.device, wp.array(freed_f.astype(np.int32), dtype=int),
                                                 self.fine_f, self.fine_s.velocity], device=self.device)
            if newly_solid_f.size:
                wp.launch(set_solid_velocity, self.fine_grid.count, [self.fine_geo.device, self.fine_s.velocity, self.fine_old_u], device=self.device)
                if self.thermal_active:
                    fsolid_np = self.fine_s.solid.numpy()
                    fsolid_np[newly_solid_f] = 0.0
                    self.fine_s.solid.assign(fsolid_np)
                    wp.launch(temperatures, self.fine_grid.count, [self.fine_geo.device, self.tables.device, self.fine_s], device=self.device)
            changed = self._update_fine_active_cells() or changed
        if changed:
            self._record()
        wp.synchronize()
        self._posed = np.array(self.geo.poses, copy=True)
        ms = (time.perf_counter() - t0) * 1000.0
        print(f"Hot re-voxelization: {ms:.1f} ms (freed={freed.size}, newly_solid={newly_solid.size})", flush=True)
        return ms

    def _record(self):
        if not self.is_cuda:
            self.graphs = [None, None]
            return
        n, g, db, s = self.grid.count, self.geo.device, self.tables.device, self.s
        pop, vel, gas = (self.f, self.next_f), (s.velocity, self.old_u), (s.gas, self.next_gas)
        wp.load_module(device=self.device)
        block = {kernel: wp.get_suggested_block_size(kernel, device=self.device)[0]
                 for kernel in (temperatures, radiate, flow_interior, flow_boundary, devolatilize, exchange)}
        self.graphs = []
        for slot in range(2):
            s.velocity, s.gas = vel[0], gas[0]
            with wp.ScopedCapture(device="cuda:0") as capture:
                if not self.thermal_active and self.fine_grid is not None:
                    rhos = (s.density, self.old_rho)
                    fg_dev, fs = self.fine_geo.device, self.fine_s
                    f_pop, f_vel = (self.fine_f, self.fine_next_f), (fs.velocity, self.fine_old_u)
                    ox, oy, oz = self.fine_offset
                    amb_k = float(self.config.ambient_c + K0)
                    for step in range(self.steps):
                        src, dst = step % 2, 1 - (step % 2)
                        # 1. Advance coarse grid t -> t + dt_c
                        s.velocity = vel[dst]
                        s.density = rhos[dst]
                        if self.n_interior > 0:
                            wp.launch(flow_interior, self.n_interior, [self.d, s, self.interior_ids, pop[src], pop[dst]],
                                      device="cuda:0", block_dim=256)
                        if self.n_boundary > 0:
                            wp.launch(flow_boundary, self.n_boundary, [self.d, g, db, s, self.boundary_ids, self.gusts[slot], step, pop[src], pop[dst], vel[src]],
                                      device="cuda:0", block_dim=block[flow_boundary])
                        if self._jets_in_graph:
                            wp.launch(apply_jets_flow, n, [self.d, g, s, self._coarse_low_m, self.jet_count, self.jet_pos, self.jet_dir, self.jet_params, pop[dst]],
                                      device="cuda:0", block_dim=256)
                        if self._outlets_in_graph or self._porous_in_graph:
                            wp.launch(apply_outlets_and_porous, n, [self.d, g, s, self._coarse_low_m, self.scale, self.outlet_count, self.outlet_pos, self.outlet_dir, self.outlet_params, self.porous_count, self.porous_pos, self.porous_hs, self.porous_params, pop[dst]],
                                      device="cuda:0", block_dim=256)
                        if self._species_in_graph:
                            wp.launch(step_species_kernel, n, [self.d, g, s.velocity, self._coarse_low_m, self.scale, self.species_count, self.species_pos, self.species_params, self.species if (step % 2 == 0) else self.next_species, self.next_species if (step % 2 == 0) else self.species],
                                      device="cuda:0", block_dim=256)
                        for fsub, alpha in ((0, 0.0), (1, 0.5)):
                            fsrc, fdst = fsub, 1 - fsub
                            if self.n_fine_ghost > 0:
                                wp.launch(coarse_to_fine, self.n_fine_ghost,
                                          [self.d, self.fine_d, g, vel[src], vel[dst], rhos[src], rhos[dst],
                                           pop[src], pop[dst], amb_k, alpha, ox, oy, oz, self.fine_ghost_ids,
                                           f_pop[fsrc], f_vel[fsrc], fs.density],
                                          device="cuda:0", block_dim=256)
                            fs.velocity = f_vel[fdst]
                            if self.n_fine_interior > 0:
                                wp.launch(flow_interior, self.n_fine_interior, [self.fine_d, fs, self.fine_interior_ids, f_pop[fsrc], f_pop[fdst]],
                                          device="cuda:0", block_dim=256)
                            if self.n_fine_boundary > 0:
                                wp.launch(flow_boundary, self.n_fine_boundary, [self.fine_d, fg_dev, db, fs, self.fine_boundary_ids, self.fine_gusts[slot], 2 * step + fsub, f_pop[fsrc], f_pop[fdst], f_vel[fsrc]],
                                          device="cuda:0", block_dim=block[flow_boundary])
                            if self._jets_in_graph:
                                wp.launch(apply_jets_flow, self.fine_grid.count, [self.fine_d, fg_dev, fs, self._fine_low_m, self.jet_count, self.jet_pos, self.jet_dir, self.jet_params, f_pop[fdst]],
                                          device="cuda:0", block_dim=256)
                            if self._outlets_in_graph or self._porous_in_graph:
                                wp.launch(apply_outlets_and_porous, self.fine_grid.count, [self.fine_d, fg_dev, fs, self._fine_low_m, self.scale, self.outlet_count, self.outlet_pos, self.outlet_dir, self.outlet_params, self.porous_count, self.porous_pos, self.porous_hs, self.porous_params, f_pop[fdst]],
                                          device="cuda:0", block_dim=256)
                        # 4. Restrict fine -> interior coarse at t + dt_c
                        if self.n_restrict_coarse > 0:
                            wp.launch(fine_to_coarse, self.n_restrict_coarse,
                                      [self.d, self.fine_d, fg_dev, ox, oy, oz, self.restrict_coarse_ids,
                                       f_pop[0], f_vel[0], fs.density, amb_k,
                                       pop[dst], vel[dst], rhos[dst]],
                                      device="cuda:0", block_dim=256)
                    if self.steps % 2:
                        wp.copy(pop[0], pop[1]); wp.copy(vel[0], vel[1]); wp.copy(rhos[0], rhos[1])
                    # Sync fine ghost velocity at t_end for seamless streamlines
                    if self.n_fine_ghost > 0:
                        wp.launch(coarse_to_fine, self.n_fine_ghost,
                                  [self.d, self.fine_d, g, vel[0], vel[0], rhos[0], rhos[0],
                                   pop[0], pop[0], amb_k, 1.0, ox, oy, oz, self.fine_ghost_ids,
                                   f_pop[0], f_vel[0], fs.density],
                                  device="cuda:0", block_dim=256)
                    s.density = rhos[0]
                    fs.velocity = f_vel[0]
                elif not self.thermal_active:
                    for step in range(self.steps):
                        src, dst = step % 2, 1 - (step % 2)
                        s.velocity = vel[dst]
                        if self.n_interior > 0:
                            wp.launch(flow_interior, self.n_interior, [self.d, s, self.interior_ids, pop[src], pop[dst]],
                                      device="cuda:0", block_dim=256)
                        if self.n_boundary > 0:
                            wp.launch(flow_boundary, self.n_boundary, [self.d, g, db, s, self.boundary_ids, self.gusts[slot], step, pop[src], pop[dst], vel[src]],
                                      device="cuda:0", block_dim=block[flow_boundary])
                        if self._jets_in_graph:
                            wp.launch(apply_jets_flow, n, [self.d, g, s, self._coarse_low_m, self.jet_count, self.jet_pos, self.jet_dir, self.jet_params, pop[dst]],
                                      device="cuda:0", block_dim=256)
                        if self._outlets_in_graph or self._porous_in_graph:
                            wp.launch(apply_outlets_and_porous, n, [self.d, g, s, self._coarse_low_m, self.scale, self.outlet_count, self.outlet_pos, self.outlet_dir, self.outlet_params, self.porous_count, self.porous_pos, self.porous_hs, self.porous_params, pop[dst]],
                                      device="cuda:0", block_dim=256)
                        if self._species_in_graph:
                            wp.launch(step_species_kernel, n, [self.d, g, s.velocity, self._coarse_low_m, self.scale, self.species_count, self.species_pos, self.species_params, self.species if (step % 2 == 0) else self.next_species, self.next_species if (step % 2 == 0) else self.species],
                                      device="cuda:0", block_dim=256)
                    if self.steps % 2:
                        wp.copy(pop[0], pop[1]); wp.copy(vel[0], vel[1])
                        if self._species_in_graph: wp.copy(self.species, self.next_species)
                elif self.fine_grid is not None:
                    rhos = (s.density, self.old_rho)
                    fg_dev, fs, nf = self.fine_geo.device, self.fine_s, self.fine_grid.count
                    f_pop, f_vel, f_gas = (self.fine_f, self.fine_next_f), (fs.velocity, self.fine_old_u), (fs.gas, self.fine_next_gas)
                    ox, oy, oz = self.fine_offset
                    wp.launch(temperatures, n, [g, db, s], device="cuda:0", block_dim=block[temperatures])
                    wp.launch(temperatures, nf, [fg_dev, db, fs], device="cuda:0", block_dim=block[temperatures])
                    step = 0
                    while step < self.steps:
                        s.velocity, s.gas = vel[step % 2], gas[step % 2]
                        fs.velocity, fs.gas = f_vel[0], f_gas[0]
                        wp.launch(radiate, n, [self.d, g, db, s], device="cuda:0", block_dim=block[radiate])
                        wp.launch(radiate, nf, [self.fine_d, fg_dev, db, fs], device="cuda:0", block_dim=block[radiate])
                        end = min(self.steps, step + SUBSTEPS_PER_BATCH)
                        while step < end:
                            src, dst = step % 2, 1 - (step % 2)
                            # 1. Advance coarse t -> t + dt_c
                            s.velocity, s.density, s.gas = vel[dst], rhos[dst], gas[src]
                            if self.n_interior > 0:
                                wp.launch(flow_interior, self.n_interior, [self.d, s, self.interior_ids, pop[src], pop[dst]],
                                          device="cuda:0", block_dim=256)
                            if self.n_boundary > 0:
                                wp.launch(flow_boundary, self.n_boundary, [self.d, g, db, s, self.boundary_ids, self.gusts[slot], step, pop[src], pop[dst], vel[src]],
                                          device="cuda:0", block_dim=block[flow_boundary])
                            if self._jets_in_graph:
                                wp.launch(apply_jets_flow, n, [self.d, g, s, self._coarse_low_m, self.jet_count, self.jet_pos, self.jet_dir, self.jet_params, pop[dst]],
                                          device="cuda:0", block_dim=256)
                            if self._outlets_in_graph or self._porous_in_graph:
                                wp.launch(apply_outlets_and_porous, n, [self.d, g, s, self._coarse_low_m, self.scale, self.outlet_count, self.outlet_pos, self.outlet_dir, self.outlet_params, self.porous_count, self.porous_pos, self.porous_hs, self.porous_params, pop[dst]],
                                          device="cuda:0", block_dim=256)
                            if self._species_in_graph:
                                wp.launch(step_species_kernel, n, [self.d, g, s.velocity, self._coarse_low_m, self.scale, self.species_count, self.species_pos, self.species_params, self.species if (step % 2 == 0) else self.next_species, self.next_species if (step % 2 == 0) else self.species],
                                          device="cuda:0", block_dim=256)
                            if self.combustion_active:
                                wp.launch(devolatilize, n, [self.d, g, db, s], device="cuda:0", block_dim=block[devolatilize])
                            wp.launch(exchange, n, [self.d, g, db, s, gas[dst]], device="cuda:0", block_dim=block[exchange])
                            if self._jets_in_graph:
                                wp.launch(apply_jets_thermal, n, [self.d, g, db, s, self._coarse_low_m, self.jet_count, self.jet_pos, self.jet_dir, self.jet_params, gas[dst]],
                                          device="cuda:0", block_dim=256)
                            if self._heat_in_graph:
                                wp.launch(apply_heat_sources, n, [self.d, g, db, s, self._coarse_low_m, self.heat_count, self.heat_pos, self.heat_hs, self.heat_params, gas[dst]],
                                          device="cuda:0", block_dim=256)
                            s.gas = gas[dst]
                            # 2. Advance fine 2 substeps
                            for fsub, alpha in ((0, 0.0), (1, 0.5)):
                                fsrc, fdst = fsub, 1 - fsub
                                if self.n_fine_ghost > 0:
                                    wp.launch(coarse_to_fine_thermal, self.n_fine_ghost,
                                              [self.d, self.fine_d, g, db, vel[src], vel[dst], rhos[src], rhos[dst],
                                               pop[src], pop[dst], gas[src], gas[dst], alpha, ox, oy, oz, self.fine_ghost_ids,
                                               f_pop[fsrc], f_vel[fsrc], fs.density, f_gas[fsrc], fs.gas_props],
                                              device="cuda:0", block_dim=256)
                                fs.velocity, fs.gas = f_vel[fdst], f_gas[fsrc]
                                if self.n_fine_interior > 0:
                                    wp.launch(flow_interior, self.n_fine_interior, [self.fine_d, fs, self.fine_interior_ids, f_pop[fsrc], f_pop[fdst]],
                                              device="cuda:0", block_dim=256)
                                if self.n_fine_boundary > 0:
                                    wp.launch(flow_boundary, self.n_fine_boundary, [self.fine_d, fg_dev, db, fs, self.fine_boundary_ids, self.fine_gusts[slot], 2 * step + fsub, f_pop[fsrc], f_pop[fdst], f_vel[fsrc]],
                                              device="cuda:0", block_dim=block[flow_boundary])
                                if self._jets_in_graph:
                                    wp.launch(apply_jets_flow, nf, [self.fine_d, fg_dev, fs, self._fine_low_m, self.jet_count, self.jet_pos, self.jet_dir, self.jet_params, f_pop[fdst]],
                                              device="cuda:0", block_dim=256)
                                if self.combustion_active:
                                    wp.launch(devolatilize, nf, [self.fine_d, fg_dev, db, fs], device="cuda:0", block_dim=block[devolatilize])
                                wp.launch(exchange, nf, [self.fine_d, fg_dev, db, fs, f_gas[fdst]], device="cuda:0", block_dim=block[exchange])
                                if self._jets_in_graph:
                                    wp.launch(apply_jets_thermal, nf, [self.fine_d, fg_dev, db, fs, self._fine_low_m, self.jet_count, self.jet_pos, self.jet_dir, self.jet_params, f_gas[fdst]],
                                              device="cuda:0", block_dim=256)
                                fs.gas = f_gas[fdst]
                            # 3. Restrict fine -> interior coarse at t + dt_c
                            if self.n_restrict_coarse > 0:
                                wp.launch(fine_to_coarse_thermal, self.n_restrict_coarse,
                                          [self.d, self.fine_d, g, fg_dev, db, ox, oy, oz, self.restrict_coarse_ids,
                                           f_pop[0], f_vel[0], fs.density, f_gas[0], fs.emission, fs.power, fs.solid,
                                           pop[dst], vel[dst], rhos[dst], gas[dst], s.gas_props, s.emission, s.power, s.solid, s.solid_props],
                                          device="cuda:0", block_dim=256)
                            step += 1
                    if self.steps % 2:
                        wp.copy(pop[0], pop[1]); wp.copy(vel[0], vel[1]); wp.copy(rhos[0], rhos[1]); wp.copy(gas[0], gas[1])
                    if self.n_fine_ghost > 0:
                        wp.launch(coarse_to_fine_thermal, self.n_fine_ghost,
                                  [self.d, self.fine_d, g, db, vel[0], vel[0], rhos[0], rhos[0],
                                   pop[0], pop[0], gas[0], gas[0], 1.0, ox, oy, oz, self.fine_ghost_ids,
                                   f_pop[0], f_vel[0], fs.density, f_gas[0], fs.gas_props],
                                  device="cuda:0", block_dim=256)
                    s.density = rhos[0]
                    fs.velocity, fs.gas = f_vel[0], f_gas[0]
                else:
                    wp.launch(temperatures, n, [g, db, s], device="cuda:0", block_dim=block[temperatures])
                    step = 0
                    while step < self.steps:
                        s.velocity, s.gas = vel[step % 2], gas[step % 2]
                        wp.launch(radiate, n, [self.d, g, db, s], device="cuda:0", block_dim=block[radiate])
                        end = min(self.steps, step + SUBSTEPS_PER_BATCH)
                        while step < end:
                            src, dst = step % 2, 1 - (step % 2)
                            s.velocity, s.gas = vel[dst], gas[src]
                            if self.n_interior > 0:
                                wp.launch(flow_interior, self.n_interior, [self.d, s, self.interior_ids, pop[src], pop[dst]],
                                          device="cuda:0", block_dim=256)
                            if self.n_boundary > 0:
                                wp.launch(flow_boundary, self.n_boundary, [self.d, g, db, s, self.boundary_ids, self.gusts[slot], step, pop[src], pop[dst], vel[src]],
                                          device="cuda:0", block_dim=block[flow_boundary])
                            if self._jets_in_graph:
                                wp.launch(apply_jets_flow, n, [self.d, g, s, self._coarse_low_m, self.jet_count, self.jet_pos, self.jet_dir, self.jet_params, pop[dst]],
                                          device="cuda:0", block_dim=256)
                            if self._outlets_in_graph or self._porous_in_graph:
                                wp.launch(apply_outlets_and_porous, n, [self.d, g, s, self._coarse_low_m, self.scale, self.outlet_count, self.outlet_pos, self.outlet_dir, self.outlet_params, self.porous_count, self.porous_pos, self.porous_hs, self.porous_params, pop[dst]],
                                          device="cuda:0", block_dim=256)
                            if self._species_in_graph:
                                wp.launch(step_species_kernel, n, [self.d, g, s.velocity, self._coarse_low_m, self.scale, self.species_count, self.species_pos, self.species_params, self.species if (step % 2 == 0) else self.next_species, self.next_species if (step % 2 == 0) else self.species],
                                          device="cuda:0", block_dim=256)
                            if self.combustion_active:
                                wp.launch(devolatilize, n, [self.d, g, db, s], device="cuda:0", block_dim=block[devolatilize])
                            wp.launch(exchange, n, [self.d, g, db, s, gas[dst]], device="cuda:0", block_dim=block[exchange])
                            if self._jets_in_graph:
                                wp.launch(apply_jets_thermal, n, [self.d, g, db, s, self._coarse_low_m, self.jet_count, self.jet_pos, self.jet_dir, self.jet_params, gas[dst]],
                                          device="cuda:0", block_dim=256)
                            if self._heat_in_graph:
                                wp.launch(apply_heat_sources, n, [self.d, g, db, s, self._coarse_low_m, self.heat_count, self.heat_pos, self.heat_hs, self.heat_params, gas[dst]],
                                          device="cuda:0", block_dim=256)
                            s.gas = gas[dst]
                            step += 1
                    if self.steps % 2:
                        wp.copy(pop[0], pop[1]); wp.copy(vel[0], vel[1]); wp.copy(gas[0], gas[1])
                        if self._species_in_graph: wp.copy(self.species, self.next_species)
            self.graphs.append(capture.graph)
        s.velocity, s.gas = vel[0], gas[0]
        self.f, self.next_f, self.old_u, self.next_gas = *pop, vel[1], gas[1]

    def _fill_wind(self, frame: int, slot: int):
        buf = self._wind_buf[slot]
        if not self.wind:
            buf.fill(0.)
            if self._fine_wind_buf is not None:
                self._fine_wind_buf[slot].fill(0.)
            return
        inv, fps, steps = 1. / self.scale, self.config.fps, self.steps
        for step in range(steps):
            buf[step] = wind_at(self.wind, (frame - 2 + (step + .5) / steps) / fps) * inv
        if self._fine_wind_buf is not None:
            fbuf, fsteps = self._fine_wind_buf[slot], self.fine_steps
            for step in range(fsteps):
                fbuf[step] = wind_at(self.wind, (frame - 2 + (step + .5) / fsteps) / fps) * inv

    def _run_cpu_frame(self, slot: int):
        n, g, db, s = self.grid.count, self.geo.device, self.tables.device, self.s
        pop, vel, gas = (self.f, self.next_f), (s.velocity, self.old_u), (s.gas, self.next_gas)
        s.velocity, s.gas = vel[0], gas[0]
        if not self.thermal_active:
            for step in range(self.steps):
                src, dst = step % 2, 1 - (step % 2)
                s.velocity = vel[dst]
                if self.n_interior > 0:
                    wp.launch(flow_interior, self.n_interior, [self.d, s, self.interior_ids, pop[src], pop[dst]], device=self.device)
                if self.n_boundary > 0:
                    wp.launch(flow_boundary, self.n_boundary, [self.d, g, db, s, self.boundary_ids, self.gusts[slot], step, pop[src], pop[dst], vel[src]], device=self.device)
                if self._jets_in_graph:
                    wp.launch(apply_jets_flow, n, [self.d, g, s, self._coarse_low_m, self.jet_count, self.jet_pos, self.jet_dir, self.jet_params, pop[dst]], device=self.device)
            if self.steps % 2:
                wp.copy(pop[0], pop[1]); wp.copy(vel[0], vel[1])
                if self._species_in_graph: wp.copy(self.species, self.next_species)
        else:
            for step in range(self.steps):
                src, dst = step % 2, 1 - (step % 2)
                wp.launch(temperatures, n, [g, db, s], device=self.device)
                wp.launch(radiate, n, [self.d, g, db, s], device=self.device)
                s.velocity = vel[dst]
                if self.n_interior > 0:
                    wp.launch(flow_interior, self.n_interior, [self.d, s, self.interior_ids, pop[src], pop[dst]], device=self.device)
                if self.n_boundary > 0:
                    wp.launch(flow_boundary, self.n_boundary, [self.d, g, db, s, self.boundary_ids, self.gusts[slot], step, pop[src], pop[dst], vel[src]], device=self.device)
                if self._jets_in_graph:
                    wp.launch(apply_jets_flow, n, [self.d, g, s, self._coarse_low_m, self.jet_count, self.jet_pos, self.jet_dir, self.jet_params, pop[dst]], device=self.device)
                if self.combustion_active:
                    wp.launch(devolatilize, n, [self.d, g, db, s], device=self.device)
                wp.launch(exchange, n, [self.d, g, db, s, gas[dst]], device=self.device)
                if self._jets_in_graph:
                    wp.launch(apply_jets_thermal, n, [self.d, g, db, s, self._coarse_low_m, self.jet_count, self.jet_pos, self.jet_dir, self.jet_params, gas[dst]], device=self.device)
                s.gas = gas[dst]
            if self.steps % 2:
                wp.copy(pop[0], pop[1]); wp.copy(vel[0], vel[1]); wp.copy(gas[0], gas[1])
                if self._species_in_graph: wp.copy(self.species, self.next_species)
        s.velocity, s.gas = vel[0], gas[0]

    def _queue(self, slot: int, frame: int):
        self._fill_wind(frame, slot)
        self.gusts[slot].assign(self._wind_buf[slot])
        if self.fine_gusts is not None:
            self.fine_gusts[slot].assign(self._fine_wind_buf[slot])
        if not self.is_cuda:
            self._run_cpu_frame(slot)
            return
        wp.capture_launch(self.graphs[slot])
        wp.record_event(self.ready[slot])

    def burst(self, poses: np.ndarray, frame: int, wall_end: float) -> int:
        held = (self._posed is not None and poses.shape == self._posed.shape
                and np.allclose(poses, self._posed, rtol=0., atol=1e-3))
        self._posed = np.array(poses, copy=True)
        if not held:
            self.move(poses)
        if not self.is_cuda:
            self._queue(0, frame)
            done = frame
            while time.perf_counter() < wall_end:
                done += 1
                self._queue(0, done)
            return done
        with wp.ScopedStream(self.stream, sync_enter=True, sync_exit=False):
            self._queue(0, frame)
            done, slot = frame, 0
            if time.perf_counter() < wall_end:
                self._queue(1, frame + 1)
                done, slot = frame + 1, 1
            while time.perf_counter() < wall_end:
                prev = slot ^ 1
                wp.synchronize_event(self.ready[prev])
                if time.perf_counter() >= wall_end:
                    break
                self._queue(prev, done + 1)
                slot, done = prev, done + 1
            wp.synchronize_event(self.ready[slot])
            wp.record_event(self.done)
            wp.synchronize_event(self.done)
        return done

    def _readout(self, raw, frame: int, bad: int = 0) -> Arrays:
        wind = wind_at(self.wind, (frame - 1) / self.config.fps)
        data = dict(pose=self.geo.poses, void=self.geo.p, owner=self.geo.owner,
                    material=self.geo.mid, velocity=raw["velocity"] * self.scale,
                    gas=raw["gas"], temperature=raw["temperature"], rho=raw["rho"],
                    surface=raw["surface"], flame=raw["flame"], power=raw["power"],
                    fuel=raw["fuel"], oxygen_used=raw["burned"], radiation=raw["radiation"],
                    wind=wind,
                    species=(self.species.numpy() if self.species is not None else None))
        if bad or not (np.isfinite(self.geo.poses).all() and np.isfinite(wind).all()):
            return require_physical(frame, data)
        return data

    def snapshot(self, frame: int) -> Arrays:
        s, _p = self.s, _domain.ACTIVE_PROFILER
        _t0 = time.perf_counter() if _p is not None else 0.0
        self._bad.zero_()
        wp.launch(publish_state, self.grid.count, [s.velocity, s.gas, s.gas_props, s.density, s.solid_props,
                  s.emission, s.power, s.fuel, s.burned, s.radiation, self.published, self._bad])
        if self.fine_grid is not None:
            if self.thermal_active:
                wp.launch(check_fine_thermal_finite, self.fine_grid.count,
                          [self.fine_s.velocity, self.fine_s.density, self.fine_s.gas, self.fine_s.gas_props, self._bad])
            else:
                wp.launch(check_fine_finite, self.fine_grid.count, [self.fine_s.velocity, self.fine_s.density, self._bad])
        if _p is not None:
            wp.synchronize(); _p.add_stage("snapshot_publish_gpu", time.perf_counter() - _t0)
            _t0 = time.perf_counter()
        raw, bad = self.published.numpy(), int(self._bad.numpy()[0])
        if _p is not None:
            _p.add_stage("snapshot_d2h_numpy", time.perf_counter() - _t0); _t0 = time.perf_counter()
        out = self._readout(raw, frame, bad)
        if _p is not None:
            _p.add_stage("snapshot_require_physical", time.perf_counter() - _t0)
        return out

    def profile_kernels(self) -> dict:
        n, g, db, s = self.grid.count, self.geo.device, self.tables.device, self.s
        pop, vel, gas = (self.f, self.next_f), (s.velocity, self.old_u), (s.gas, self.next_gas)
        block = {k: wp.get_suggested_block_size(k, device="cuda:0")[0]
                 for k in (temperatures, radiate, flow_interior, flow_boundary, devolatilize, exchange)}
        wp.synchronize()
        tg0 = time.perf_counter()
        for _ in range(3):
            wp.capture_launch(self.graphs[0])
        wp.synchronize()
        graphed_frame_ms = (time.perf_counter() - tg0) * 1000.0 / 3.0

        totals = {"temperatures": 0.0, "radiate": 0.0, "flow": 0.0, "devolatilize": 0.0, "exchange": 0.0}
        counts = dict.fromkeys(totals, 0)
        def _timed(name, fn, count, args, bdim=256):
            t0 = time.perf_counter()
            if count > 0:
                wp.launch(fn, count, args, device="cuda:0", block_dim=bdim)
            wp.synchronize()
            dt = time.perf_counter() - t0
            totals[name] = totals.get(name, 0.0) + dt
            counts[name] = counts.get(name, 0) + 1
            return dt

        s.velocity, s.gas = vel[0], gas[0]
        wp.synchronize()
        if not self.thermal_active and self.fine_grid is not None:
            rhos, fg_dev, fs = (s.density, self.old_rho), self.fine_geo.device, self.fine_s
            f_pop, f_vel = (self.fine_f, self.fine_next_f), (fs.velocity, self.fine_old_u)
            ox, oy, oz = self.fine_offset
            amb_k = float(self.config.ambient_c + K0)
            for step in range(self.steps):
                src, dst = step % 2, 1 - (step % 2)
                s.velocity, s.density = vel[dst], rhos[dst]
                dt_i = _timed("flow_interior", flow_interior, self.n_interior, [self.d, s, self.interior_ids, pop[src], pop[dst]])
                dt_b = _timed("flow_boundary", flow_boundary, self.n_boundary, [self.d, g, db, s, self.boundary_ids, self.gusts[0], step, pop[src], pop[dst], vel[src]], block[flow_boundary])
                totals["flow"] += dt_i + dt_b; counts["flow"] += 1
                for fsub, alpha in ((0, 0.0), (1, 0.5)):
                    fsrc, fdst = fsub, 1 - fsub
                    _timed("coarse_to_fine", coarse_to_fine, self.n_fine_ghost, [self.d, self.fine_d, g, vel[src], vel[dst], rhos[src], rhos[dst], pop[src], pop[dst], amb_k, alpha, ox, oy, oz, self.fine_ghost_ids, f_pop[fsrc], f_vel[fsrc], fs.density])
                    fs.velocity = f_vel[fdst]
                    _timed("flow_fine_interior", flow_interior, self.n_fine_interior, [self.fine_d, fs, self.fine_interior_ids, f_pop[fsrc], f_pop[fdst]])
                    _timed("flow_fine_boundary", flow_boundary, self.n_fine_boundary, [self.fine_d, fg_dev, db, fs, self.fine_boundary_ids, self.fine_gusts[0], 2 * step + fsub, f_pop[fsrc], f_pop[fdst], f_vel[fsrc]], block[flow_boundary])
                _timed("fine_to_coarse", fine_to_coarse, self.n_restrict_coarse, [self.d, self.fine_d, fg_dev, ox, oy, oz, self.restrict_coarse_ids, f_pop[0], f_vel[0], fs.density, amb_k, pop[dst], vel[dst], rhos[dst]])
            s.density, fs.velocity = rhos[0], f_vel[0]
        elif not self.thermal_active:
            for step in range(self.steps):
                src, dst = step % 2, 1 - (step % 2)
                s.velocity = vel[dst]
                t0 = time.perf_counter()
                if self.n_interior > 0: wp.launch(flow_interior, self.n_interior, [self.d, s, self.interior_ids, pop[src], pop[dst]], device="cuda:0", block_dim=256)
                if self.n_boundary > 0: wp.launch(flow_boundary, self.n_boundary, [self.d, g, db, s, self.boundary_ids, self.gusts[0], step, pop[src], pop[dst], vel[src]], device="cuda:0", block_dim=block[flow_boundary])
                wp.synchronize(); totals["flow"] += time.perf_counter() - t0; counts["flow"] += 1
        elif self.fine_grid is not None:
            rhos, fg_dev, fs, nf = (s.density, self.old_rho), self.fine_geo.device, self.fine_s, self.fine_grid.count
            f_pop, f_vel, f_gas = (self.fine_f, self.fine_next_f), (fs.velocity, self.fine_old_u), (fs.gas, self.fine_next_gas)
            ox, oy, oz = self.fine_offset
            _timed("temperatures", temperatures, n, [g, db, s], block[temperatures])
            _timed("temperatures_fine", temperatures, nf, [fg_dev, db, fs], block[temperatures])
            step = 0
            while step < self.steps:
                s.velocity, s.gas = vel[step % 2], gas[step % 2]
                fs.velocity, fs.gas = f_vel[0], f_gas[0]
                _timed("radiate", radiate, n, [self.d, g, db, s], block[radiate])
                _timed("radiate_fine", radiate, nf, [self.fine_d, fg_dev, db, fs], block[radiate])
                end = min(self.steps, step + SUBSTEPS_PER_BATCH)
                while step < end:
                    src, dst = step % 2, 1 - (step % 2)
                    s.velocity, s.density, s.gas = vel[dst], rhos[dst], gas[src]
                    dt_i = _timed("flow_interior", flow_interior, self.n_interior, [self.d, s, self.interior_ids, pop[src], pop[dst]])
                    dt_b = _timed("flow_boundary", flow_boundary, self.n_boundary, [self.d, g, db, s, self.boundary_ids, self.gusts[0], step, pop[src], pop[dst], vel[src]], block[flow_boundary])
                    totals["flow"] += dt_i + dt_b; counts["flow"] += 1
                    if self.combustion_active:
                        _timed("devolatilize", devolatilize, n, [self.d, g, db, s], block[devolatilize])
                    _timed("exchange", exchange, n, [self.d, g, db, s, gas[dst]], block[exchange])
                    s.gas = gas[dst]
                    for fsub, alpha in ((0, 0.0), (1, 0.5)):
                        fsrc, fdst = fsub, 1 - fsub
                        _timed("coarse_to_fine", coarse_to_fine_thermal, self.n_fine_ghost,
                               [self.d, self.fine_d, g, db, vel[src], vel[dst], rhos[src], rhos[dst],
                                pop[src], pop[dst], gas[src], gas[dst], alpha, ox, oy, oz, self.fine_ghost_ids,
                                f_pop[fsrc], f_vel[fsrc], fs.density, f_gas[fsrc], fs.gas_props])
                        fs.velocity, fs.gas = f_vel[fdst], f_gas[fsrc]
                        _timed("flow_fine_interior", flow_interior, self.n_fine_interior, [self.fine_d, fs, self.fine_interior_ids, f_pop[fsrc], f_pop[fdst]])
                        _timed("flow_fine_boundary", flow_boundary, self.n_fine_boundary, [self.fine_d, fg_dev, db, fs, self.fine_boundary_ids, self.fine_gusts[0], 2 * step + fsub, f_pop[fsrc], f_pop[fdst], f_vel[fsrc]], block[flow_boundary])
                        if self.combustion_active:
                            _timed("devolatilize_fine", devolatilize, nf, [self.fine_d, fg_dev, db, fs], block[devolatilize])
                        _timed("exchange_fine", exchange, nf, [self.fine_d, fg_dev, db, fs, f_gas[fdst]], block[exchange])
                        fs.gas = f_gas[fdst]
                    _timed("fine_to_coarse", fine_to_coarse_thermal, self.n_restrict_coarse,
                           [self.d, self.fine_d, g, fg_dev, db, ox, oy, oz, self.restrict_coarse_ids,
                            f_pop[0], f_vel[0], fs.density, f_gas[0], fs.emission, fs.power, fs.solid,
                            pop[dst], vel[dst], rhos[dst], gas[dst], s.gas_props, s.emission, s.power, s.solid, s.solid_props])
                    step += 1
            s.density, fs.velocity, fs.gas = rhos[0], f_vel[0], f_gas[0]
        else:
            _timed("temperatures", temperatures, n, [g, db, s], block[temperatures])
            step = 0
            while step < self.steps:
                s.velocity, s.gas = vel[step % 2], gas[step % 2]
                _timed("radiate", radiate, n, [self.d, g, db, s], block[radiate])
                end = min(self.steps, step + SUBSTEPS_PER_BATCH)
                while step < end:
                    src, dst = step % 2, 1 - (step % 2)
                    s.velocity, s.gas = vel[dst], gas[src]
                    t0 = time.perf_counter()
                    if self.n_interior > 0: wp.launch(flow_interior, self.n_interior, [self.d, s, self.interior_ids, pop[src], pop[dst]], device="cuda:0", block_dim=256)
                    if self.n_boundary > 0: wp.launch(flow_boundary, self.n_boundary, [self.d, g, db, s, self.boundary_ids, self.gusts[0], step, pop[src], pop[dst], vel[src]], device="cuda:0", block_dim=block[flow_boundary])
                    wp.synchronize(); totals["flow"] += time.perf_counter() - t0; counts["flow"] += 1
                    if self.combustion_active:
                        _timed("devolatilize", devolatilize, n, [self.d, g, db, s], block[devolatilize])
                    _timed("exchange", exchange, n, [self.d, g, db, s, gas[dst]], block[exchange])
                    s.gas = gas[dst]; step += 1
        s.velocity, s.gas = vel[0], gas[0]
        ungraphed_tot_ms = sum(totals.values()) * 1000.0
        kernels = {
            k: {
                "launches_per_frame": counts[k],
                "ms_per_frame": round(sec * 1000.0, 3),
                "us_per_launch": round((sec * 1e6) / max(counts[k], 1), 1),
                "pct_of_ungraphed_frame": round(100.0 * sec * 1000.0 / max(ungraphed_tot_ms, 1e-9), 2),
            }
            for k, sec in totals.items()
        }
        flow_us = kernels["flow"]["us_per_launch"]
        flow_gb_s = round((self.n_active * 104.0) / max(flow_us * 1e-6, 1e-9) / 1e9, 2) if flow_us > 0 else 0.0
        return {
            "graphed_frame_ms": round(graphed_frame_ms, 3),
            "ungraphed_frame_ms": round(ungraphed_tot_ms, 3),
            "n_active_cells": int(self.n_active),
            "n_interior_cells": int(self.n_interior),
            "n_boundary_cells": int(self.n_boundary),
            "flow_dtype": "float16_deviation_soa_split",
            "flow_effective_gb_s": flow_gb_s,
            "kernels": kernels,
        }

def bind_tables(tables: Tables):
    db = Substance()
    db.table = wp.array(tables.curves, dtype=wp.vec3)
    db.interval = wp.array(tables.step, dtype=float)
    db.surface = wp.array([(m.emissivity, m.particle_mm * MM) for m in tables.rows], dtype=wp.vec2)
    db.chemistry = wp.array([(m.ignition_c + K0, 1. / (m.hot_c - m.ignition_c) if m.rate else 0.,
                              m.rate) for m in tables.rows], dtype=wp.vec3)
    db.soot = wp.array([m.soot_yield for m in tables.rows], dtype=float)
    db.pore = wp.array([m.void for m in tables.rows], dtype=float)
    return db

def sample_solid(grid: Grid, points, flat, terrain: bool, ids: np.ndarray | None = None,
                 min_wall_cells: int = 0) -> np.ndarray:
    surface = wp.Mesh(points=wp.array(points * MM, dtype=wp.vec3),
                      indices=wp.array(flat.ravel(), dtype=int))
    low, shape, step = wp.vec3(*(grid.low * MM)), wp.vec3i(*grid.shape), grid.step * MM
    mwc = max(0, int(min_wall_cells)) if not terrain else 0
    if ids is None:
        fraction = wp.zeros(grid.count, dtype=float)
        wp.launch(sample_mesh, grid.count, [surface.id, low, shape, step, int(terrain), mwc, fraction])
    else:
        fraction = wp.zeros(len(ids), dtype=float)
        wp.launch(sample_mesh_ids, len(ids), [surface.id, low, shape, step, int(terrain), mwc,
                  wp.array(ids.astype(np.int32), dtype=int), fraction])
    return fraction.numpy()

def bind_geometry(grid: Grid):
    device = Geometry()
    device.material = wp.empty(grid.count, dtype=int)
    device.porosity = wp.empty(grid.count, dtype=float)
    device.wall = wp.empty(grid.count, dtype=wp.vec3)
    return device

@wp.func
def _sample_scalar_trilinear(field: wp.array(dtype=float), px: float, py: float, pz: float,
                             nx: int, ny: int, nz: int) -> float:
    x = wp.clamp(px, 0.0, float(nx - 1) - 1.0e-4)
    y = wp.clamp(py, 0.0, float(ny - 1) - 1.0e-4)
    z = wp.clamp(pz, 0.0, float(nz - 1) - 1.0e-4)
    x0, y0, z0 = int(wp.floor(x)), int(wp.floor(y)), int(wp.floor(z))
    x1, y1, z1 = wp.min(x0 + 1, nx - 1), wp.min(y0 + 1, ny - 1), wp.min(z0 + 1, nz - 1)
    fx, fy, fz = x - float(x0), y - float(y0), z - float(z0)
    c00 = field[(z0 * ny + y0) * nx + x0] * (1.0 - fx) + field[(z0 * ny + y0) * nx + x1] * fx
    c10 = field[(z0 * ny + y1) * nx + x0] * (1.0 - fx) + field[(z0 * ny + y1) * nx + x1] * fx
    c01 = field[(z1 * ny + y0) * nx + x0] * (1.0 - fx) + field[(z1 * ny + y0) * nx + x1] * fx
    c11 = field[(z1 * ny + y1) * nx + x0] * (1.0 - fx) + field[(z1 * ny + y1) * nx + x1] * fx
    return (c00 * (1.0 - fy) + c10 * fy) * (1.0 - fz) + (c01 * (1.0 - fy) + c11 * fy) * fz

@wp.func
def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = wp.clamp((x - edge0) / wp.max(edge1 - edge0, 1.0e-5), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

@wp.func
def _sample_vel_trilinear(vel: wp.array(dtype=wp.vec3), mat: wp.array(dtype=int),
                          vel_scale: float, gx: float, gy: float, gz: float,
                          nx: int, ny: int, nz: int) -> wp.vec3:
    x = wp.clamp(gx, 0.0, float(nx - 1) - 1.0e-4)
    y = wp.clamp(gy, 0.0, float(ny - 1) - 1.0e-4)
    z = wp.clamp(gz, 0.0, float(nz - 1) - 1.0e-4)
    x0, y0, z0 = int(wp.floor(x)), int(wp.floor(y)), int(wp.floor(z))
    x1, y1, z1 = wp.min(x0 + 1, nx - 1), wp.min(y0 + 1, ny - 1), wp.min(z0 + 1, nz - 1)
    fx, fy, fz = x - float(x0), y - float(y0), z - float(z0)
    i000 = (z0 * ny + y0) * nx + x0; i100 = (z0 * ny + y0) * nx + x1
    i010 = (z0 * ny + y1) * nx + x0; i110 = (z0 * ny + y1) * nx + x1
    i001 = (z1 * ny + y0) * nx + x0; i101 = (z1 * ny + y0) * nx + x1
    i011 = (z1 * ny + y1) * nx + x0; i111 = (z1 * ny + y1) * nx + x1
    v000 = vel[i000] if mat[i000] == 0 else wp.vec3(0.0)
    v100 = vel[i100] if mat[i100] == 0 else wp.vec3(0.0)
    v010 = vel[i010] if mat[i010] == 0 else wp.vec3(0.0)
    v110 = vel[i110] if mat[i110] == 0 else wp.vec3(0.0)
    v001 = vel[i001] if mat[i001] == 0 else wp.vec3(0.0)
    v101 = vel[i101] if mat[i101] == 0 else wp.vec3(0.0)
    v011 = vel[i011] if mat[i011] == 0 else wp.vec3(0.0)
    v111 = vel[i111] if mat[i111] == 0 else wp.vec3(0.0)
    c00 = v000 * (1.0 - fx) + v100 * fx
    c10 = v010 * (1.0 - fx) + v110 * fx
    c01 = v001 * (1.0 - fx) + v101 * fx
    c11 = v011 * (1.0 - fx) + v111 * fx
    return ((c00 * (1.0 - fy) + c10 * fy) * (1.0 - fz) + (c01 * (1.0 - fy) + c11 * fy) * fz) * vel_scale

@wp.func
def _is_solid_nested(
    p: wp.vec3,
    mat: wp.array(dtype=int), lo_g: wp.vec3, inv_step: float, nx: int, ny: int, nz: int,
    f_mat: wp.array(dtype=int), f_lo: wp.vec3, f_hi: wp.vec3, f_inv_step: float, fnx: int, fny: int, fnz: int,
) -> int:
    if (p[0] >= f_lo[0] and p[0] <= f_hi[0] and
        p[1] >= f_lo[1] and p[1] <= f_hi[1] and
        p[2] >= f_lo[2] and p[2] <= f_hi[2]):
        ix = wp.clamp(int(wp.floor((p[0] - f_lo[0]) * f_inv_step)), 0, fnx - 1)
        iy = wp.clamp(int(wp.floor((p[1] - f_lo[1]) * f_inv_step)), 0, fny - 1)
        iz = wp.clamp(int(wp.floor((p[2] - f_lo[2]) * f_inv_step)), 0, fnz - 1)
        return 1 if f_mat[(iz * fny + iy) * fnx + ix] != 0 else 0
    ix = wp.clamp(int(wp.floor((p[0] - lo_g[0]) * inv_step)), 0, nx - 1)
    iy = wp.clamp(int(wp.floor((p[1] - lo_g[1]) * inv_step)), 0, ny - 1)
    iz = wp.clamp(int(wp.floor((p[2] - lo_g[2]) * inv_step)), 0, nz - 1)
    return 1 if mat[(iz * ny + iy) * nx + ix] != 0 else 0

@wp.func
def _sample_vel_nested(
    p: wp.vec3,
    vel: wp.array(dtype=wp.vec3), mat: wp.array(dtype=int), vel_scale: float,
    lo_g: wp.vec3, inv_step: float, nx: int, ny: int, nz: int,
    f_vel: wp.array(dtype=wp.vec3), f_mat: wp.array(dtype=int),
    f_lo: wp.vec3, f_hi: wp.vec3, f_step_m: float, f_inv_step: float, fnx: int, fny: int, fnz: int,
) -> wp.vec3:
    pad = 0.5 * f_step_m
    if (p[0] >= f_lo[0] + pad and p[0] <= f_hi[0] - pad and
        p[1] >= f_lo[1] + pad and p[1] <= f_hi[1] - pad and
        p[2] >= f_lo[2] + pad and p[2] <= f_hi[2] - pad):
        return _sample_vel_trilinear(
            f_vel, f_mat, vel_scale,
            (p[0] - f_lo[0]) * f_inv_step - 0.5,
            (p[1] - f_lo[1]) * f_inv_step - 0.5,
            (p[2] - f_lo[2]) * f_inv_step - 0.5,
            fnx, fny, fnz,
        )
    return _sample_vel_trilinear(
        vel, mat, vel_scale,
        (p[0] - lo_g[0]) * inv_step - 0.5,
        (p[1] - lo_g[1]) * inv_step - 0.5,
        (p[2] - lo_g[2]) * inv_step - 0.5,
        nx, ny, nz,
    )

@wp.kernel(enable_backward=False)
def _into_solids_init(src: wp.array(dtype=float), air: wp.array(dtype=wp.int8),
                      val: wp.array(dtype=float), known: wp.array(dtype=float)):
    i = wp.tid()
    if air[i] != wp.int8(0):
        val[i] = src[i]
        known[i] = 1.0
    else:
        val[i] = 0.0
        known[i] = 0.0

@wp.kernel(enable_backward=False)
def _into_solids_step(val: wp.array(dtype=float), known: wp.array(dtype=float),
                      dst_val: wp.array(dtype=float), dst_known: wp.array(dtype=float),
                      nx: int, ny: int, nz: int):
    i = wp.tid()
    if known[i] > 0.0:
        dst_val[i] = val[i]
        dst_known[i] = 1.0
        return
    x = i % nx
    y = (i // nx) % ny
    z = i // (nx * ny)
    tot = float(0.0)
    wt = float(0.0)
    xy = nx * ny
    if x > 0:
        j = i - 1; k = known[j]; tot += val[j] * k; wt += k
    if x + 1 < nx:
        j = i + 1; k = known[j]; tot += val[j] * k; wt += k
    if y > 0:
        j = i - nx; k = known[j]; tot += val[j] * k; wt += k
    if y + 1 < ny:
        j = i + nx; k = known[j]; tot += val[j] * k; wt += k
    if z > 0:
        j = i - xy; k = known[j]; tot += val[j] * k; wt += k
    if z + 1 < nz:
        j = i + xy; k = known[j]; tot += val[j] * k; wt += k
    if wt > 0.0:
        dst_val[i] = tot / wt
        dst_known[i] = 1.0
    else:
        dst_val[i] = val[i]
        dst_known[i] = 0.0

_INTO_SOLIDS_CACHE: dict[str, object] = {}

@wp.kernel(enable_backward=False)
def _tracer_sample_domain_uniform(
    vel: wp.array(dtype=wp.vec3), mat: wp.array(dtype=int), vel_scale: float,
    lo_g: wp.vec3, c_inv_step: float, cnx: int, cny: int, cnz: int,
    t_step_m: float, tnx: int, tny: int, tnz: int,
    out_vel: wp.array(dtype=wp.vec3), out_air: wp.array(dtype=wp.int8),
):
    i = wp.tid()
    tx = i % tnx
    ty = (i // tnx) % tny
    tz = i // (tnx * tny)
    p = lo_g + wp.vec3((float(tx) + 0.5) * t_step_m, (float(ty) + 0.5) * t_step_m, (float(tz) + 0.5) * t_step_m)
    ix = wp.clamp(int(wp.floor((p[0] - lo_g[0]) * c_inv_step)), 0, cnx - 1)
    iy = wp.clamp(int(wp.floor((p[1] - lo_g[1]) * c_inv_step)), 0, cny - 1)
    iz = wp.clamp(int(wp.floor((p[2] - lo_g[2]) * c_inv_step)), 0, cnz - 1)
    if mat[(iz * cny + iy) * cnx + ix] != 0:
        out_air[i] = wp.int8(0)
        out_vel[i] = wp.vec3(0.0)
        return
    out_air[i] = wp.int8(1)
    out_vel[i] = _sample_vel_trilinear(
        vel, mat, vel_scale,
        (p[0] - lo_g[0]) * c_inv_step - 0.5,
        (p[1] - lo_g[1]) * c_inv_step - 0.5,
        (p[2] - lo_g[2]) * c_inv_step - 0.5,
        cnx, cny, cnz,
    )

@wp.kernel(enable_backward=False)
def _tracer_sample_domain_nested(
    vel: wp.array(dtype=wp.vec3), mat: wp.array(dtype=int), vel_scale: float,
    lo_g: wp.vec3, c_inv_step: float, cnx: int, cny: int, cnz: int,
    f_vel: wp.array(dtype=wp.vec3), f_mat: wp.array(dtype=int),
    f_lo: wp.vec3, f_hi: wp.vec3, f_step_m: float, f_inv_step: float, fnx: int, fny: int, fnz: int,
    t_step_m: float, tnx: int, tny: int, tnz: int,
    out_vel: wp.array(dtype=wp.vec3), out_air: wp.array(dtype=wp.int8),
):
    i = wp.tid()
    tx = i % tnx
    ty = (i // tnx) % tny
    tz = i // (tnx * tny)
    p = lo_g + wp.vec3((float(tx) + 0.5) * t_step_m, (float(ty) + 0.5) * t_step_m, (float(tz) + 0.5) * t_step_m)
    if _is_solid_nested(p, mat, lo_g, c_inv_step, cnx, cny, cnz, f_mat, f_lo, f_hi, f_inv_step, fnx, fny, fnz) != 0:
        out_air[i] = wp.int8(0)
        out_vel[i] = wp.vec3(0.0)
        return
    out_air[i] = wp.int8(1)
    out_vel[i] = _sample_vel_nested(
        p, vel, mat, vel_scale, lo_g, c_inv_step, cnx, cny, cnz,
        f_vel, f_mat, f_lo, f_hi, f_step_m, f_inv_step, fnx, fny, fnz,
    )

@wp.kernel(enable_backward=False)
def _tracer_build_emitter(
    air: wp.array(dtype=wp.int8),
    lo_g: wp.vec3, t_step_m: float, nx: int, ny: int, nz: int,
    w_dir: wp.vec3, w_perp: wp.vec3,
    u_emit: float, sigma_u: float,
    v0: float, v1: float, feather_v: float,
    z0: float, z1: float, feather_z: float,
    emitter: wp.array(dtype=float),
):
    i = wp.tid()
    if air[i] == wp.int8(0):
        emitter[i] = 0.0
        return
    tx = i % nx
    ty = (i // nx) % ny
    tz = i // (nx * ny)
    p = lo_g + wp.vec3((float(tx) + 0.5) * t_step_m, (float(ty) + 0.5) * t_step_m, (float(tz) + 0.5) * t_step_m)
    u = wp.dot(p, w_dir)
    v = wp.dot(p, w_perp)
    z = p[2]
    du = (u - u_emit) / sigma_u
    wu = wp.exp(-0.5 * du * du)
    wv = _smoothstep(v0, v0 + feather_v, v) * (1.0 - _smoothstep(v1 - feather_v, v1, v))
    wz = _smoothstep(z0, z0 + feather_z, z) * (1.0 - _smoothstep(z1 - feather_z, z1, z))
    val = wu * wv * wz
    emitter[i] = val if val > 0.005 else 0.0

@wp.kernel(enable_backward=False)
def _tracer_add_jet_emitters(
    air: wp.array(dtype=wp.int8), lo_g: wp.vec3, t_step_m: float,
    tnx: int, tny: int, tnz: int,
    n_jets: int,
    jet_pos: wp.array(dtype=wp.vec3),
    jet_dir: wp.array(dtype=wp.vec3),
    jet_rad: wp.array(dtype=float),
    emitter: wp.array(dtype=float),
):
    idx = wp.tid()
    if air[idx] == wp.int8(0):
        return
    ix = idx % tnx
    iy = (idx // tnx) % tny
    iz = idx // (tnx * tny)
    px = lo_g[0] + (float(ix) + 0.5) * t_step_m
    py = lo_g[1] + (float(iy) + 0.5) * t_step_m
    pz = lo_g[2] + (float(iz) + 0.5) * t_step_m
    val = emitter[idx]
    for k in range(n_jets):
        pos = jet_pos[k]
        jdir = jet_dir[k]
        rad = wp.max(jet_rad[k], 1.1 * t_step_m)
        rx = px - pos[0]; ry = py - pos[1]; rz = pz - pos[2]
        axial = rx * jdir[0] + ry * jdir[1] + rz * jdir[2]
        if axial >= -0.25 * t_step_m and axial <= wp.max(2.5 * t_step_m, 1.5 * rad):
            ox = rx - axial * jdir[0]
            oy = ry - axial * jdir[1]
            oz = rz - axial * jdir[2]
            r2 = ox * ox + oy * oy + oz * oz
            if r2 <= rad * rad:
                rn = wp.sqrt(r2) / rad
                t = wp.clamp((rn - 0.35) / 0.65, 0.0, 1.0)
                w_rad = 1.0 - t * t * (3.0 - 2.0 * t)
                val = wp.max(val, 0.95 * w_rad)
    emitter[idx] = val


@wp.kernel(enable_backward=False)
def _tracer_inject(src: wp.array(dtype=float), emitter: wp.array(dtype=float),
                   dst: wp.array(dtype=float)):
    i = wp.tid()
    dst[i] = wp.max(src[i], emitter[i])

@wp.kernel(enable_backward=False)
def _tracer_semi_lagrangian(src: wp.array(dtype=float), vel: wp.array(dtype=wp.vec3),
                            scale: float, nx: int, ny: int, nz: int,
                            phi_hat: wp.array(dtype=float)):
    i = wp.tid()
    v = vel[i]
    phi_hat[i] = _sample_scalar_trilinear(
        src, float(i % nx) - v[0] * scale, float((i // nx) % ny) - v[1] * scale,
        float(i // (nx * ny)) - v[2] * scale, nx, ny, nz)

@wp.kernel(enable_backward=False)
def _tracer_maccormack(src: wp.array(dtype=float), phi_hat: wp.array(dtype=float),
                       vel: wp.array(dtype=wp.vec3), air: wp.array(dtype=wp.int8),
                       scale: float, nx: int, ny: int, nz: int,
                       dst: wp.array(dtype=float)):
    i = wp.tid()
    if air[i] == wp.int8(0):
        dst[i] = 0.0
        return
    x, y, z, v = float(i % nx), float((i // nx) % ny), float(i // (nx * ny)), vel[i]
    bx, by, bz = x - v[0] * scale, y - v[1] * scale, z - v[2] * scale
    if bx < 0.0 or bx > float(nx - 1) or by < 0.0 or by > float(ny - 1) or bz < 0.0 or bz > float(nz - 1):
        dst[i] = 0.0
        return
    phi_back = _sample_scalar_trilinear(phi_hat, x + v[0] * scale, y + v[1] * scale, z + v[2] * scale, nx, ny, nz)
    dst[i] = wp.clamp(phi_hat[i] + 0.45 * (src[i] - phi_back), 0.0, 1.0) * 0.997

@wp.kernel(enable_backward=False)
def _tracer_finish(src: wp.array(dtype=float), emitter: wp.array(dtype=float),
                   air: wp.array(dtype=wp.int8), dst: wp.array(dtype=float)):
    i = wp.tid()
    dst[i] = wp.max(src[i], emitter[i]) if air[i] != wp.int8(0) else 0.0

@wp.kernel(enable_backward=False)
def _tracer_smooth_3d(src: wp.array(dtype=float), air: wp.array(dtype=wp.int8),
                      nx: int, ny: int, nz: int,
                      lo_g: wp.vec3, t_step_m: float, w_dir: wp.vec3,
                      u_min_dom: float, u_max_dom: float,
                      dst: wp.array(dtype=float)):
    i = wp.tid()
    if air[i] == wp.int8(0):
        dst[i] = 0.0
        return
    x = i % nx
    y = (i // nx) % ny
    z = i // (nx * ny)
    xy = nx * ny
    tot = src[i] * 2.0
    wt = 2.0
    if x > 0 and air[i - 1] != wp.int8(0):
        tot += src[i - 1]; wt += 1.0
    if x + 1 < nx and air[i + 1] != wp.int8(0):
        tot += src[i + 1]; wt += 1.0
    if y > 0 and air[i - nx] != wp.int8(0):
        tot += src[i - nx]; wt += 1.0
    if y + 1 < ny and air[i + nx] != wp.int8(0):
        tot += src[i + nx]; wt += 1.0
    if z > 0 and air[i - xy] != wp.int8(0):
        tot += src[i - xy]; wt += 1.0
    if z + 1 < nz and air[i + xy] != wp.int8(0):
        tot += src[i + xy]; wt += 1.0
    # Smooth outer-boundary & downwind wake fade so no rectangular box wall is ever visible
    fx_n = (float(x) + 0.5) / float(nx)
    fy_n = (float(y) + 0.5) / float(ny)
    fz_n = (float(z) + 0.5) / float(nz)
    env = (_smoothstep(0.0, 0.09, fx_n) * (1.0 - _smoothstep(0.91, 1.0, fx_n)) *
           _smoothstep(0.0, 0.09, fy_n) * (1.0 - _smoothstep(0.91, 1.0, fy_n)) *
           (1.0 - _smoothstep(0.84, 1.0, fz_n)))
    p = lo_g + wp.vec3((float(x) + 0.5) * t_step_m, (float(y) + 0.5) * t_step_m, (float(z) + 0.5) * t_step_m)
    u = wp.dot(p, w_dir)
    u_span = wp.max(u_max_dom - u_min_dom, 0.5)
    u_frac = (u - u_min_dom) / u_span
    env = env * _smoothstep(0.02, 0.24, u_frac) * (1.0 - _smoothstep(0.74, 0.99, u_frac))
    dst[i] = (tot / wt) * env

class TracerGPU:
    def __init__(self, shape: tuple[int, int, int]):
        self.shape, (nz, ny, nx) = shape, shape
        self.n = nx * ny * nz
        self.f = wp.zeros(self.n, dtype=float, device="cuda:0")
        self.f_inj, self.phi_hat, self.f_next, self.emitter = (wp.empty(self.n, dtype=float, device="cuda:0") for _ in range(4))
        self.k0, self.k1 = wp.empty(self.n, dtype=float, device="cuda:0"), wp.empty(self.n, dtype=float, device="cuda:0")
        self.vel = wp.empty(self.n, dtype=wp.vec3, device="cuda:0")
        self.air = wp.empty(self.n, dtype=wp.int8, device="cuda:0")
        self.out_gpu = None
        self._emitter_key = None

    def reset(self):
        self.f.zero_()
        self.out_gpu = None
        self._emitter_key = None

    def step(self, solver, lo_g: np.ndarray, t_step_m: float,
             emitter_params: tuple, emitter_key, n_sub: int, scale: float, reach: int,
             return_numpy: bool = False, has_wind: bool = True, jets: tuple[Jet, ...] = ()):
        tnz, tny, tnx = self.shape
        _p = _domain.ACTIVE_PROFILER
        _t0 = time.perf_counter() if _p is not None else 0.0
        cgrid = solver.grid
        cnx, cny, cnz = (int(v) for v in cgrid.shape)
        c_inv_step = 1.0 / (float(cgrid.step) * MM)
        lo_v = wp.vec3(*lo_g.tolist())
        if solver.fine_grid is not None:
            fg = solver.fine_grid
            fnx, fny, fnz = (int(v) for v in fg.shape)
            f_step_m = float(fg.step) * MM
            wp.launch(
                _tracer_sample_domain_nested, self.n,
                [solver.s.velocity, solver.geo.device.material, float(solver.scale),
                 lo_v, float(c_inv_step), cnx, cny, cnz,
                 solver.fine_s.velocity, solver.fine_geo.device.material,
                 wp.vec3(*(fg.low * MM).tolist()), wp.vec3(*(fg.high * MM).tolist()),
                 f_step_m, 1.0 / f_step_m, fnx, fny, fnz,
                 float(t_step_m), tnx, tny, tnz, self.vel, self.air],
                device="cuda:0",
            )
        else:
            wp.launch(
                _tracer_sample_domain_uniform, self.n,
                [solver.s.velocity, solver.geo.device.material, float(solver.scale),
                 lo_v, float(c_inv_step), cnx, cny, cnz,
                 float(t_step_m), tnx, tny, tnz, self.vel, self.air],
                device="cuda:0",
            )
        if emitter_key != self._emitter_key:
            if has_wind:
                w_dir, w_perp, u_emit, sigma_u, v0, v1, feather_v, z0, z1, feather_z, _, _ = emitter_params
                wp.launch(
                    _tracer_build_emitter, self.n,
                    [self.air, lo_v, float(t_step_m), tnx, tny, tnz,
                     wp.vec3(*w_dir.tolist()), wp.vec3(*w_perp.tolist()),
                     float(u_emit), float(sigma_u), float(v0), float(v1), float(feather_v),
                     float(z0), float(z1), float(feather_z), self.emitter],
                    device="cuda:0",
                )
            else:
                self.emitter.zero_()
            active_jets = [j for j in jets if j.enabled and j.speed_ms > 0.0][:MAX_JETS]
            if active_jets:
                jp = wp.array(np.array([j.position for j in active_jets], dtype=np.float32), dtype=wp.vec3)
                jd = wp.array(np.array([j.direction for j in active_jets], dtype=np.float32), dtype=wp.vec3)
                jr = wp.array(np.array([j.radius_m for j in active_jets], dtype=np.float32), dtype=float)
                wp.launch(
                    _tracer_add_jet_emitters, self.n,
                    [self.air, lo_v, float(t_step_m), tnx, tny, tnz, len(active_jets), jp, jd, jr, self.emitter],
                    device="cuda:0",
                )
            self._emitter_key = emitter_key
        for _ in range(n_sub):
            wp.launch(_tracer_inject, self.n, [self.f, self.emitter, self.f_inj], device="cuda:0")
            wp.launch(_tracer_semi_lagrangian, self.n, [self.f_inj, self.vel, float(scale), tnx, tny, tnz, self.phi_hat], device="cuda:0")
            wp.launch(_tracer_maccormack, self.n, [self.f_inj, self.phi_hat, self.vel, self.air, float(scale), tnx, tny, tnz, self.f_next], device="cuda:0")
            self.f, self.f_next = self.f_next, self.f
        wp.launch(_tracer_finish, self.n, [self.f, self.emitter, self.air, self.f_next], device="cuda:0")
        self.f, self.f_next = self.f_next, self.f
        # Smooth + outer-boundary fade + bleed into solid boundaries directly on GPU
        w_dir = emitter_params[0]
        u_min_dom, u_max_dom = float(emitter_params[10]), float(emitter_params[11])
        wp.launch(
            _tracer_smooth_3d, self.n,
            [self.f, self.air, tnx, tny, tnz, lo_v, float(t_step_m), wp.vec3(*w_dir.tolist()),
             u_min_dom, u_max_dom, self.f_inj],
            device="cuda:0",
        )
        v0, k0, v1, k1 = self.phi_hat, self.k0, self.f_next, self.k1
        wp.launch(_into_solids_init, self.n, [self.f_inj, self.air, v0, k0], device="cuda:0")
        for _ in range(reach):
            wp.launch(_into_solids_step, self.n, [v0, k0, v1, k1, tnx, tny, tnz], device="cuda:0")
            v0, v1 = v1, v0
            k0, k1 = k1, k0
        self.out_gpu = v0
        if _p is not None:
            wp.synchronize()
            _p.add_stage("tracer_gpu_kernels", time.perf_counter() - _t0)
            _t0 = time.perf_counter()
        if not return_numpy:
            return v0
        out = v0.numpy().reshape(self.shape)
        if _p is not None:
            _p.add_stage("tracer_d2h_download", time.perf_counter() - _t0)
        return out

@wp.func
def _interp_color_ramp(val: float, stops: wp.array(dtype=float), colors: wp.array(dtype=wp.vec3), n_stops: int) -> wp.vec3:
    if val <= stops[0]:
        return colors[0]
    if val >= stops[n_stops - 1]:
        return colors[n_stops - 1]
    for i in range(n_stops - 1):
        s0 = stops[i]
        s1 = stops[i + 1]
        if val <= s1:
            t = (val - s0) / wp.max(s1 - s0, 1e-6)
            return colors[i] * (1.0 - t) + colors[i + 1] * t
    return colors[n_stops - 1]

@wp.kernel(enable_backward=False)
def _extract_fine_signals(
    f_mat: wp.array(dtype=int),
    f_gas: wp.array(dtype=wp.vec4),
    f_gas_props: wp.array(dtype=wp.vec3),
    f_emission: wp.array(dtype=float),
    t_amb: float, inv_ox_med: float, vap_med: float,
    out_air: wp.array(dtype=wp.int8),
    out_heat: wp.array(dtype=float),
    out_spent: wp.array(dtype=float),
    out_vapor: wp.array(dtype=float),
    out_fuel: wp.array(dtype=float),
    out_flame: wp.array(dtype=float),
):
    i = wp.tid()
    out_air[i] = wp.int8(1) if f_mat[i] == 0 else wp.int8(0)
    g = f_gas[i]
    out_heat[i] = wp.max(f_gas_props[i][0] - t_amb, 0.0)
    out_spent[i] = wp.clamp(1.0 - g[1] * inv_ox_med, 0.0, 1.0)
    out_fuel[i] = wp.max(g[2], 0.0)
    out_vapor[i] = wp.max(g[3] - vap_med, 0.0)
    out_flame[i] = wp.max(f_emission[i], 0.0)


@wp.func
def _sample_nested_scalar(
    c_arr: wp.array(dtype=float), cx: float, cy: float, cz: float, cnx: int, cny: int, cnz: int,
    f_arr: wp.array(dtype=float), fx_i: float, fy_i: float, fz_i: float, fnx: int, fny: int, fnz: int,
    w_fine: float,
) -> float:
    if w_fine <= 0.001:
        return _sample_scalar_trilinear(c_arr, cx, cy, cz, cnx, cny, cnz)
    if w_fine >= 0.999:
        return _sample_scalar_trilinear(f_arr, fx_i, fy_i, fz_i, fnx, fny, fnz)
    cv = _sample_scalar_trilinear(c_arr, cx, cy, cz, cnx, cny, cnz)
    fv = _sample_scalar_trilinear(f_arr, fx_i, fy_i, fz_i, fnx, fny, fnz)
    return (1.0 - w_fine) * cv + w_fine * fv


@wp.kernel(enable_backward=False)
def _air_look_kernel(
    ox: int, oy: int, oz: int, pad: int, factor: int,
    cnx: int, cny: int, cnz: int, tnx: int, tny: int, tnz: int,
    ground_enabled: int, air_floor: float,
    has_heat: int, has_spent: int, has_vapor: int, has_fuel: int, has_flame: int,
    has_comb: int, has_tracer: int, write_glow: int,
    has_fine_comb: int, fnx: int, fny: int, fnz: int, off_x: int, off_y: int, off_z: int,
    opacity: float, tf: float, smoke_rgb: wp.vec3,
    heat_arr: wp.array(dtype=float), spent_arr: wp.array(dtype=float),
    vapor_arr: wp.array(dtype=float), fuel_arr: wp.array(dtype=float),
    flame_arr: wp.array(dtype=float),
    f_heat_arr: wp.array(dtype=float), f_spent_arr: wp.array(dtype=float),
    f_vapor_arr: wp.array(dtype=float), f_fuel_arr: wp.array(dtype=float),
    f_flame_arr: wp.array(dtype=float),
    tracer_arr: wp.array(dtype=float),
    heat_stops: wp.array(dtype=float), heat_colors: wp.array(dtype=wp.vec3), n_hstops: int,
    out_density: wp.array(dtype=float),
    out_color: wp.array(dtype=wp.vec3),
    out_glow: wp.array(dtype=wp.vec3),
    out_active: wp.array(dtype=int),
):
    idx = wp.tid()
    iz = idx % oz
    iy = (idx // oz) % oy
    ix = idx // (oy * oz)

    ux = ix - pad
    uy = iy - pad
    uz = iz - pad
    if ux < 0 or ux >= tnx or uy < 0 or uy >= tny or uz < 0 or uz >= tnz:
        out_density[idx] = 0.0
        out_color[idx] = wp.vec3(0.0, 0.0, 0.0)
        if write_glow != 0:
            out_glow[idx] = wp.vec3(0.0, 0.0, 0.0)
        return

    fx = (float(ix) + 0.5) / float(ox)
    fy = (float(iy) + 0.5) / float(oy)
    fz = (float(iz) + 0.5) / float(oz)
    ex = _smoothstep(0.0, 0.10, fx) * (1.0 - _smoothstep(0.90, 1.0, fx))
    ey = _smoothstep(0.0, 0.10, fy) * (1.0 - _smoothstep(0.90, 1.0, fy))
    ez = 1.0 - _smoothstep(0.86, 1.0, fz)
    if ground_enabled == 0:
        ez = ez * _smoothstep(0.0, 0.10, fz)
    env = ex * ey * ez

    inv_f = 1.0 / float(factor)
    cx = (float(ux) + 0.5) * inv_f - 0.5
    cy = (float(uy) + 0.5) * inv_f - 0.5
    cz = (float(uz) + 0.5) * inv_f - 0.5

    w_fine = float(0.0)
    fx_i = float(0.0)
    fy_i = float(0.0)
    fz_i = float(0.0)
    if has_fine_comb != 0:
        fx_i = 2.0 * (cx + 0.5 - float(off_x)) - 0.5
        fy_i = 2.0 * (cy + 0.5 - float(off_y)) - 0.5
        fz_i = 2.0 * (cz + 0.5 - float(off_z)) - 0.5
        if (fx_i >= 0.0 and fx_i <= float(fnx - 1) and
            fy_i >= 0.0 and fy_i <= float(fny - 1) and
            fz_i >= 0.0 and fz_i <= float(fnz - 1)):
            wx_lo = _smoothstep(0.5, 2.5, fx_i) if off_x > 0 else 1.0
            wx_hi = (1.0 - _smoothstep(float(fnx) - 3.5, float(fnx) - 1.5, fx_i)) if (off_x + fnx // 2 < cnx) else 1.0
            wy_lo = _smoothstep(0.5, 2.5, fy_i) if off_y > 0 else 1.0
            wy_hi = (1.0 - _smoothstep(float(fny) - 3.5, float(fny) - 1.5, fy_i)) if (off_y + fny // 2 < cny) else 1.0
            wz_lo = _smoothstep(0.5, 2.5, fz_i) if off_z > 0 else 1.0
            wz_hi = (1.0 - _smoothstep(float(fnz) - 3.5, float(fnz) - 1.5, fz_i)) if (off_z + fnz // 2 < cnz) else 1.0
            w_fine = wx_lo * wx_hi * wy_lo * wy_hi * wz_lo * wz_hi

    heat_v = float(0.0)
    incand = float(0.0)
    fire_v = float(0.0)
    comb_d = float(0.0)
    col_acc = wp.vec3(0.0, 0.0, 0.0)

    if has_comb != 0:
        if has_heat != 0:
            heat_v = _sample_nested_scalar(heat_arr, cx, cy, cz, cnx, cny, cnz, f_heat_arr, fx_i, fy_i, fz_i, fnx, fny, fnz, w_fine)
            incand = wp.clamp((heat_v - 380.0) / 720.0, 0.0, 1.0)
        if has_flame != 0:
            fl_v = _sample_nested_scalar(flame_arr, cx, cy, cz, cnx, cny, cnz, f_flame_arr, fx_i, fy_i, fz_i, fnx, fny, fnz, w_fine)
            fire_v = 1.0 - wp.exp(-fl_v / 1.8e4)
        if has_spent != 0:
            sp_v = wp.clamp(_sample_nested_scalar(spent_arr, cx, cy, cz, cnx, cny, cnz, f_spent_arr, fx_i, fy_i, fz_i, fnx, fny, fnz, w_fine), 0.0, 1.0)
            p_soot = 6.5 * (1.0 - wp.exp(-sp_v / 0.12))
            comb_d = comb_d + p_soot
            col_acc = col_acc + wp.vec3(0.09, 0.09, 0.10) * p_soot
        if has_vapor != 0:
            vp_v = _sample_nested_scalar(vapor_arr, cx, cy, cz, cnx, cny, cnz, f_vapor_arr, fx_i, fy_i, fz_i, fnx, fny, fnz, w_fine)
            p_vap = 2.6 * (1.0 - wp.exp(-vp_v / 0.004))
            comb_d = comb_d + p_vap
            col_acc = col_acc + wp.vec3(0.92, 0.94, 0.96) * p_vap
        if has_fuel != 0:
            fu_v = _sample_nested_scalar(fuel_arr, cx, cy, cz, cnx, cny, cnz, f_fuel_arr, fx_i, fy_i, fz_i, fnx, fny, fnz, w_fine)
            p_fuel = 1.6 * (1.0 - wp.exp(-fu_v / 0.004))
            comb_d = comb_d + p_fuel
            col_acc = col_acc + wp.vec3(0.26, 0.20, 0.14) * p_fuel
        if has_flame != 0 or has_heat != 0:
            inc_p = wp.pow(incand, 1.35) if (has_heat != 0 and incand > 0.0) else 0.0
            flame_d = wp.max(fire_v, inc_p) if (has_flame != 0 and has_heat != 0) else (fire_v if has_flame != 0 else inc_p)
            p_fl = 0.65 * flame_d
            comb_d = comb_d + p_fl
            col_acc = col_acc + wp.vec3(1.00, 0.60, 0.16) * p_fl

    t_d = float(0.0)
    if has_tracer != 0:
        t_val = tracer_arr[(uz * tny + uy) * tnx + ux]
        t_norm = wp.clamp((t_val - tf) / wp.max(0.55 - tf, 0.05), 0.0, 1.0)
        t_d = (1.10 * opacity) * (t_norm * t_norm * (3.0 - 2.0 * t_norm))
        if has_comb != 0:
            t_d = t_d * wp.exp(-3.8 * comb_d)
        col_acc = col_acc + smoke_rgb * t_d

    d_raw = comb_d + t_d
    d = d_raw * env
    if d >= air_floor:
        out_density[idx] = d
        out_color[idx] = col_acc / wp.max(d_raw, 1e-6)
        if write_glow != 0:
            lit = wp.vec3(0.0, 0.0, 0.0)
            if has_heat != 0 and incand > 0.0:
                ramp = _interp_color_ramp(heat_v, heat_stops, heat_colors, n_hstops)
                lit = lit + ramp * (45.0 * wp.pow(incand, 1.6))
            if has_flame != 0 and fire_v > 0.0:
                lit = lit + wp.vec3(1.00, 0.76, 0.28) * (28.0 * fire_v)
            out_glow[idx] = lit * env
        wp.atomic_add(out_active, 0, 1)
    else:
        out_density[idx] = 0.0
        out_color[idx] = wp.vec3(0.0, 0.0, 0.0)
        if write_glow != 0:
            out_glow[idx] = wp.vec3(0.0, 0.0, 0.0)


class AirLookGPU:
    # Fused GPU voxel builder for OpenVDB density/color/glow (replaces CPU air_signals + air_look).
    def __init__(self):
        self._out_n = 0
        self._coarse_n = 0
        self._fine_n = 0
        self._dummy = wp.zeros(1, dtype=float, device="cuda:0")
        self._active = wp.zeros(1, dtype=int, device="cuda:0")
        self._density = self._color = self._glow = None
        self._air = self._c_buf0 = self._c_buf1 = self._c_k0 = self._c_k1 = None
        self._sig_bufs: dict[str, wp.array] = {}
        self._f_air = self._f_buf0 = self._f_buf1 = self._f_k0 = self._f_k1 = None
        self._f_raw_bufs: dict[str, wp.array] = {}
        self._f_sig_bufs: dict[str, wp.array] = {}
        self._hstops_key = None
        self._hstops = self._hcolors = None

    def _ensure_out(self, n: int, need_glow: bool):
        if n > self._out_n:
            self._out_n = n
            self._density = wp.empty(n, dtype=float, device="cuda:0")
            self._color = wp.empty(n, dtype=wp.vec3, device="cuda:0")
            self._glow = wp.empty(n, dtype=wp.vec3, device="cuda:0") if need_glow else None
        elif need_glow and (self._glow is None or len(self._glow) < self._out_n):
            self._glow = wp.empty(self._out_n, dtype=wp.vec3, device="cuda:0")

    def _ensure_coarse(self, n: int):
        if n != self._coarse_n:
            self._coarse_n = n
            self._air = wp.empty(n, dtype=wp.int8, device="cuda:0")
            self._c_buf0 = wp.empty(n, dtype=float, device="cuda:0")
            self._c_buf1 = wp.empty(n, dtype=float, device="cuda:0")
            self._c_k0 = wp.empty(n, dtype=float, device="cuda:0")
            self._c_k1 = wp.empty(n, dtype=float, device="cuda:0")
            self._sig_bufs = {k: wp.empty(n, dtype=float, device="cuda:0") for k in ("heat", "spent", "vapor", "fuel", "flame")}

    def _ensure_fine(self, n: int):
        if n != self._fine_n:
            self._fine_n = n
            self._f_air = wp.empty(n, dtype=wp.int8, device="cuda:0")
            self._f_buf0 = wp.empty(n, dtype=float, device="cuda:0")
            self._f_buf1 = wp.empty(n, dtype=float, device="cuda:0")
            self._f_k0 = wp.empty(n, dtype=float, device="cuda:0")
            self._f_k1 = wp.empty(n, dtype=float, device="cuda:0")
            self._f_raw_bufs = {k: wp.empty(n, dtype=float, device="cuda:0") for k in ("heat", "spent", "vapor", "fuel", "flame")}
            self._f_sig_bufs = {k: wp.empty(n, dtype=float, device="cuda:0") for k in ("heat", "spent", "vapor", "fuel", "flame")}

    def _into_solids_device(self, key: str, arr_np: np.ndarray, nx: int, ny: int, nz: int, reach: int) -> wp.array:
        n = nx * ny * nz
        src = wp.array(np.ascontiguousarray(arr_np, dtype=np.float32).ravel(), dtype=float, device="cuda:0")
        v0, k0, v1, k1 = self._c_buf0, self._c_k0, self._c_buf1, self._c_k1
        wp.launch(_into_solids_init, n, [src, self._air, v0, k0], device="cuda:0")
        for _ in range(reach):
            wp.launch(_into_solids_step, n, [v0, k0, v1, k1, nx, ny, nz], device="cuda:0")
            v0, v1 = v1, v0
            k0, k1 = k1, k0
        dst = self._sig_bufs[key]
        wp.copy(dst, v0)
        return dst

    def _into_solids_fine_gpu(self, key: str, fnx: int, fny: int, fnz: int, reach: int) -> wp.array:
        n = fnx * fny * fnz
        src = self._f_raw_bufs[key]
        v0, k0, v1, k1 = self._f_buf0, self._f_k0, self._f_buf1, self._f_k1
        wp.launch(_into_solids_init, n, [src, self._f_air, v0, k0], device="cuda:0")
        for _ in range(reach):
            wp.launch(_into_solids_step, n, [v0, k0, v1, k1, fnx, fny, fnz], device="cuda:0")
            v0, v1 = v1, v0
            k0, k1 = k1, k0
        dst = self._f_sig_bufs[key]
        wp.copy(dst, v0)
        return dst

    def compute(self, grid: Grid, data: dict, ambient_c: float, vis: dict, factor: int,
                tracer_gpu=None, tracer_np: np.ndarray | None = None,
                ground_enabled: bool = True, solver=None):
        pad, reach = int(vis["air_pad"]), int(vis["air_reach"])
        cnx, cny, cnz = (int(v) for v in grid.shape)
        tnx, tny, tnz = cnx * factor, cny * factor, cnz * factor
        ox, oy, oz = tnx + 2 * pad, tny + 2 * pad, tnz + 2 * pad
        shape = (ox, oy, oz)
        n_out = ox * oy * oz

        thermal_on = (solver is None) or bool(getattr(solver, "thermal_active", True))
        has_heat = has_spent = has_vapor = has_fuel = has_flame = 0
        heat_arr = spent_arr = vapor_arr = fuel_arr = flame_arr = self._dummy
        has_fine_comb = 0
        fnx = fny = fnz = off_x = off_y = off_z = 0
        f_heat_arr = f_spent_arr = f_vapor_arr = f_fuel_arr = f_flame_arr = self._dummy

        if thermal_on:
            cshape = (cnz, cny, cnx)
            cn = cnx * cny * cnz
            air_np = (np.asarray(data["material"]).reshape(cshape) == 0)
            gas = np.asarray(data["gas"], np.float32)
            t_arr = np.asarray(data["temperature"], np.float32)
            t_amb = np.float32(ambient_c + K0)
            ox_med = 1.0
            vap_med = 0.0
            raw_sigs: dict[str, np.ndarray] = {}
            if float(t_arr.max()) > float(t_amb):
                h = np.maximum(t_arr.reshape(cshape) - t_amb, 0.0)
                if h.any(): raw_sigs["heat"] = h
            ox_g = gas[:, _domain.GAS_OXYGEN]
            if float(ox_g.max()) - float(ox_g.min()) > 1e-6:
                ox3 = ox_g.reshape(cshape)
                ox_med = max(float(np.median(ox3[air_np])), 1e-4)
                sp = np.clip(1.0 - ox3 / ox_med, 0.0, 1.0)
                if sp.any(): raw_sigs["spent"] = sp
            vap_g = gas[:, _domain.GAS_VAPOR]
            if float(vap_g.max()) > 0.0:
                vap3 = vap_g.reshape(cshape)
                vap_med = float(np.median(vap3[air_np]))
                vp = np.maximum(vap3 - vap_med, 0.0)
                if vp.any(): raw_sigs["vapor"] = vp
            fuel_g = gas[:, _domain.GAS_FUEL]
            if float(fuel_g.max()) > 0.0:
                fu = np.maximum(fuel_g.reshape(cshape), 0.0)
                if fu.any(): raw_sigs["fuel"] = fu
            fl_g = np.asarray(data["flame"], np.float32)
            if float(fl_g.max()) > 0.0:
                fl = np.maximum(fl_g.reshape(cshape), 0.0)
                if fl.any(): raw_sigs["flame"] = fl
            if raw_sigs:
                self._ensure_coarse(cn)
                self._air.assign(air_np.astype(np.int8).ravel())
                if "heat" in raw_sigs:
                    heat_arr = self._into_solids_device("heat", raw_sigs["heat"], cnx, cny, cnz, reach); has_heat = 1
                if "spent" in raw_sigs:
                    spent_arr = self._into_solids_device("spent", raw_sigs["spent"], cnx, cny, cnz, reach); has_spent = 1
                if "vapor" in raw_sigs:
                    vapor_arr = self._into_solids_device("vapor", raw_sigs["vapor"], cnx, cny, cnz, reach); has_vapor = 1
                if "fuel" in raw_sigs:
                    fuel_arr = self._into_solids_device("fuel", raw_sigs["fuel"], cnx, cny, cnz, reach); has_fuel = 1
                if "flame" in raw_sigs:
                    flame_arr = self._into_solids_device("flame", raw_sigs["flame"], cnx, cny, cnz, reach); has_flame = 1
                fg = getattr(solver, "fine_grid", None) if solver is not None else None
                if fg is not None and getattr(solver, "fine_s", None) is not None:
                    fnx, fny, fnz = (int(v) for v in fg.shape)
                    off_x, off_y, off_z = (int(v) for v in solver.fine_offset)
                    fn = fnx * fny * fnz
                    self._ensure_fine(fn)
                    fs = solver.fine_s
                    wp.launch(
                        _extract_fine_signals, fn,
                        [solver.fine_geo.device.material, fs.gas, fs.gas_props, fs.emission,
                         float(t_amb), float(1.0 / ox_med), float(vap_med),
                         self._f_air,
                         self._f_raw_bufs["heat"], self._f_raw_bufs["spent"],
                         self._f_raw_bufs["vapor"], self._f_raw_bufs["fuel"], self._f_raw_bufs["flame"]],
                        device="cuda:0",
                    )
                    f_reach = max(1, reach)
                    if has_heat: f_heat_arr = self._into_solids_fine_gpu("heat", fnx, fny, fnz, f_reach)
                    if has_spent: f_spent_arr = self._into_solids_fine_gpu("spent", fnx, fny, fnz, f_reach)
                    if has_vapor: f_vapor_arr = self._into_solids_fine_gpu("vapor", fnx, fny, fnz, f_reach)
                    if has_fuel: f_fuel_arr = self._into_solids_fine_gpu("fuel", fnx, fny, fnz, f_reach)
                    if has_flame: f_flame_arr = self._into_solids_fine_gpu("flame", fnx, fny, fnz, f_reach)
                    has_fine_comb = 1

        has_comb = 1 if (has_heat or has_spent or has_vapor or has_fuel or has_flame) else 0
        write_glow = 1 if (has_heat or has_flame) else 0

        opacity = float(np.clip(vis.get("wind_smoke_opacity", 0.22), 0.0, 1.0))
        has_tracer = 0
        tracer_arr = self._dummy
        if opacity > 1e-4:
            if tracer_gpu is not None:
                tracer_arr = tracer_gpu
                has_tracer = 1
            elif tracer_np is not None and tracer_np.any():
                tracer_arr = wp.array(np.ascontiguousarray(tracer_np, dtype=np.float32).ravel(), dtype=float, device="cuda:0")
                has_tracer = 1

        if not has_comb and not has_tracer:
            return None, None, None, factor, 0, 0.0

        hkey = (tuple(vis["heat_stops"]), tuple(tuple(c) for c in vis["heat_colors"]))
        if self._hstops_key != hkey:
            self._hstops_key = hkey
            self._hstops = wp.array(np.asarray(vis["heat_stops"], dtype=np.float32), dtype=float, device="cuda:0")
            self._hcolors = wp.array(np.asarray(vis["heat_colors"], dtype=np.float32), dtype=wp.vec3, device="cuda:0")

        self._ensure_out(n_out, bool(write_glow))
        self._active.zero_()
        smoke_rgb = tuple(float(np.clip(c, 0.0, 1.0)) for c in vis.get("wind_smoke_color", (0.58, 0.78, 0.96)))
        glow_arg = self._glow if write_glow else self._color  # unused when write_glow==0
        wp.launch(
            _air_look_kernel, n_out,
            [ox, oy, oz, pad, factor, cnx, cny, cnz, tnx, tny, tnz,
             1 if ground_enabled else 0, float(vis["air_floor"]),
             has_heat, has_spent, has_vapor, has_fuel, has_flame,
             has_comb, has_tracer, write_glow,
             has_fine_comb, fnx, fny, fnz, off_x, off_y, off_z,
             opacity, float(vis.get("tracer_floor", 0.015)), wp.vec3(*smoke_rgb),
             heat_arr, spent_arr, vapor_arr, fuel_arr, flame_arr,
             f_heat_arr, f_spent_arr, f_vapor_arr, f_fuel_arr, f_flame_arr,
             tracer_arr,
             self._hstops, self._hcolors, len(vis["heat_stops"]),
             self._density, self._color, glow_arg, self._active],
            device="cuda:0",
        )
        n_active = int(self._active.numpy()[0])
        if n_active == 0:
            return None, None, None, factor, 0, 0.0
        density = self._density.numpy()[:n_out].reshape(shape)
        color = self._color.numpy()[:n_out].reshape(shape + (3,))
        glow = self._glow.numpy()[:n_out].reshape(shape + (3,)) if write_glow else None
        peak = float(density.max())
        return density, color, glow, factor, n_active, peak


@wp.kernel(enable_backward=False)
def _streamline_integrate_kernel(
    seeds: wp.array(dtype=wp.vec3),
    signs: wp.array(dtype=float),
    step_limits: wp.array(dtype=int),
    vel: wp.array(dtype=wp.vec3),
    mat: wp.array(dtype=int),
    vel_scale: float,
    lo_g: wp.vec3,
    hi_g: wp.vec3,
    step_m: float,
    min_speed: float,
    nx: int, ny: int, nz: int,
    max_steps: int,
    out_pts: wp.array(dtype=wp.vec3),
    out_spd: wp.array(dtype=float),
    counts: wp.array(dtype=int),
):
    sid = wp.tid()
    p = seeds[sid]
    sign = signs[sid]
    n_lim = step_limits[sid]
    inv_step = 1.0 / step_m
    ix = wp.clamp(int(wp.floor((p[0] - lo_g[0]) * inv_step)), 0, nx - 1)
    iy = wp.clamp(int(wp.floor((p[1] - lo_g[1]) * inv_step)), 0, ny - 1)
    iz = wp.clamp(int(wp.floor((p[2] - lo_g[2]) * inv_step)), 0, nz - 1)
    if mat[(iz * ny + iy) * nx + ix] != 0:
        counts[sid] = 0
        return
    ds = 0.45 * step_m
    lo_box = lo_g + wp.vec3(0.5 * step_m)
    hi_box = hi_g - wp.vec3(0.5 * step_m)
    base = sid * max_steps
    cnt = int(0)
    for step_i in range(n_lim):
        v1 = _sample_vel_trilinear(
            vel, mat, vel_scale,
            (p[0] - lo_g[0]) * inv_step - 0.5,
            (p[1] - lo_g[1]) * inv_step - 0.5,
            (p[2] - lo_g[2]) * inv_step - 0.5,
            nx, ny, nz,
        )
        s1 = wp.length(v1)
        if s1 < min_speed:
            break
        out_pts[base + step_i] = p
        out_spd[base + step_i] = s1
        cnt = step_i + 1
        pm = p + (0.5 * ds * sign / s1) * v1
        v2 = _sample_vel_trilinear(
            vel, mat, vel_scale,
            (pm[0] - lo_g[0]) * inv_step - 0.5,
            (pm[1] - lo_g[1]) * inv_step - 0.5,
            (pm[2] - lo_g[2]) * inv_step - 0.5,
            nx, ny, nz,
        )
        s2 = wp.length(v2)
        if s2 < min_speed:
            break
        pn = p + (ds * sign / s2) * v2
        if (pn[0] < lo_box[0] or pn[0] > hi_box[0] or
            pn[1] < lo_box[1] or pn[1] > hi_box[1] or
            pn[2] < lo_box[2] or pn[2] > hi_box[2]):
            break
        ix2 = wp.clamp(int(wp.floor((pn[0] - lo_g[0]) * inv_step)), 0, nx - 1)
        iy2 = wp.clamp(int(wp.floor((pn[1] - lo_g[1]) * inv_step)), 0, ny - 1)
        iz2 = wp.clamp(int(wp.floor((pn[2] - lo_g[2]) * inv_step)), 0, nz - 1)
        if mat[(iz2 * ny + iy2) * nx + ix2] != 0:
            break
        p = pn
    counts[sid] = cnt

@wp.kernel(enable_backward=False)
def _streamline_integrate_nested_kernel(
    seeds: wp.array(dtype=wp.vec3),
    signs: wp.array(dtype=float),
    step_limits: wp.array(dtype=int),
    vel: wp.array(dtype=wp.vec3), mat: wp.array(dtype=int), vel_scale: float,
    lo_g: wp.vec3, hi_g: wp.vec3, step_m: float, nx: int, ny: int, nz: int,
    f_vel: wp.array(dtype=wp.vec3), f_mat: wp.array(dtype=int),
    f_lo: wp.vec3, f_hi: wp.vec3, f_step_m: float, fnx: int, fny: int, fnz: int,
    min_speed: float, max_steps: int,
    out_pts: wp.array(dtype=wp.vec3), out_spd: wp.array(dtype=float), counts: wp.array(dtype=int),
):
    sid = wp.tid()
    p = seeds[sid]
    sign = signs[sid]
    n_lim = step_limits[sid]
    inv_step = 1.0 / step_m
    f_inv_step = 1.0 / f_step_m
    if _is_solid_nested(p, mat, lo_g, inv_step, nx, ny, nz, f_mat, f_lo, f_hi, f_inv_step, fnx, fny, fnz) != 0:
        counts[sid] = 0
        return
    lo_box = lo_g + wp.vec3(0.5 * step_m)
    hi_box = hi_g - wp.vec3(0.5 * step_m)
    base = sid * max_steps
    cnt = int(0)
    for step_i in range(n_lim):
        v1 = _sample_vel_nested(p, vel, mat, vel_scale, lo_g, inv_step, nx, ny, nz,
                                f_vel, f_mat, f_lo, f_hi, f_step_m, f_inv_step, fnx, fny, fnz)
        s1 = wp.length(v1)
        if s1 < min_speed:
            break
        out_pts[base + step_i] = p
        out_spd[base + step_i] = s1
        cnt = step_i + 1
        in_fine = (p[0] >= f_lo[0] and p[0] <= f_hi[0] and
                   p[1] >= f_lo[1] and p[1] <= f_hi[1] and
                   p[2] >= f_lo[2] and p[2] <= f_hi[2])
        ds = (0.45 * f_step_m) if in_fine else (0.45 * step_m)
        pm = p + (0.5 * ds * sign / s1) * v1
        v2 = _sample_vel_nested(pm, vel, mat, vel_scale, lo_g, inv_step, nx, ny, nz,
                                f_vel, f_mat, f_lo, f_hi, f_step_m, f_inv_step, fnx, fny, fnz)
        s2 = wp.length(v2)
        if s2 < min_speed:
            break
        pn = p + (ds * sign / s2) * v2
        if (pn[0] < lo_box[0] or pn[0] > hi_box[0] or
            pn[1] < lo_box[1] or pn[1] > hi_box[1] or
            pn[2] < lo_box[2] or pn[2] > hi_box[2]):
            break
        if _is_solid_nested(pn, mat, lo_g, inv_step, nx, ny, nz, f_mat, f_lo, f_hi, f_inv_step, fnx, fny, fnz) != 0:
            break
        p = pn
    counts[sid] = cnt

@wp.kernel(enable_backward=False)
def _streamlines_build_tubes_kernel(
    pts: wp.array(dtype=wp.vec3),
    spd: wp.array(dtype=float),
    rad: wp.array(dtype=float),
    lengths: wp.array(dtype=int),
    ref_idx: wp.array(dtype=int),
    m_cap: int, sides: int, inv_w_ref: float,
    stops: wp.array(dtype=float), rgb: wp.array(dtype=wp.vec3), n_stops: int,
    cos_a: wp.array(dtype=float), sin_a: wp.array(dtype=float),
    out_verts: wp.array(dtype=wp.vec3),
    out_colors: wp.array(dtype=wp.vec4),
):
    tid = wp.tid()
    li = tid // m_cap
    pi = tid % m_cap
    line_len = lengths[li]
    base = li * m_cap
    vbase = tid * sides

    if line_len < 2:
        p0 = pts[base]
        c0 = wp.vec4(0.0, 0.0, 0.0, 1.0)
        for k in range(sides):
            out_verts[vbase + k] = p0
            out_colors[vbase + k] = c0
        return

    clamped_i = wp.min(pi, line_len - 1)
    p = pts[base + clamped_i]
    r = rad[base + pi] if pi < line_len else 0.0
    col3 = _interp_color_ramp(spd[base + clamped_i] * inv_w_ref, stops, rgb, n_stops)
    col4 = wp.vec4(col3[0], col3[1], col3[2], 1.0)

    if r <= 0.0:
        for k in range(sides):
            out_verts[vbase + k] = p
            out_colors[vbase + k] = col4
        return

    i0 = wp.max(0, clamped_i - 1)
    i1 = wp.min(line_len - 1, clamped_i + 1)
    T = pts[base + i1] - pts[base + i0]
    tlen = wp.length(T)
    T = (T / tlen) if tlen > 1e-6 else wp.vec3(1.0, 0.0, 0.0)

    ri = ref_idx[li]
    ref = wp.vec3(1.0, 0.0, 0.0) if ri == 0 else (wp.vec3(0.0, 1.0, 0.0) if ri == 1 else wp.vec3(0.0, 0.0, 1.0))
    N = wp.cross(T, ref)
    nl = wp.length(N)
    if nl < 1e-4:
        ri2 = (ri + 1) % 3
        ref2 = wp.vec3(1.0, 0.0, 0.0) if ri2 == 0 else (wp.vec3(0.0, 1.0, 0.0) if ri2 == 1 else wp.vec3(0.0, 0.0, 1.0))
        N = wp.cross(T, ref2)
        nl = wp.length(N)
    N = N / wp.max(nl, 1e-6)
    B = wp.cross(T, N)

    for k in range(sides):
        out_verts[vbase + k] = p + (N * cos_a[k] + B * sin_a[k]) * r
        out_colors[vbase + k] = col4


class StreamlinesGPU:
    def __init__(self):
        self._cap_pts = 0
        self._cap_seeds = 0
        self._seeds = self._pts = self._spd = self._counts = None
        self._tube_cap_lines = 0
        self._tube_cap_pts = 0
        self._tube_cap_verts = 0
        self._t_pts = self._t_spd = self._t_rad = self._t_len = self._t_ref = None
        self._t_verts = self._t_colors = None
        self._ramp_key = None
        self._stops = self._rgb = None
        self._sides_key = None
        self._cos_a = self._sin_a = None

    def _ensure(self, n_seeds: int, max_out: int):
        need_pts = n_seeds * max_out
        if n_seeds > self._cap_seeds:
            self._cap_seeds = n_seeds
            self._seeds = wp.empty(n_seeds, dtype=wp.vec3, device="cuda:0")
            self._signs = wp.empty(n_seeds, dtype=float, device="cuda:0")
            self._lims = wp.empty(n_seeds, dtype=int, device="cuda:0")
            self._counts = wp.empty(n_seeds, dtype=int, device="cuda:0")
        if need_pts > self._cap_pts:
            self._cap_pts = need_pts
            self._pts = wp.empty(need_pts, dtype=wp.vec3, device="cuda:0")
            self._spd = wp.empty(need_pts, dtype=float, device="cuda:0")

    def integrate_batch(self, seeds: np.ndarray, signs: np.ndarray, step_limits: np.ndarray,
                        shape: tuple[int, int, int],
                        lo_g: np.ndarray, hi_g: np.ndarray, step_m: float,
                        min_speed: float, max_steps: int,
                        gpu_vel, gpu_mat, vel_scale: float = 1.0,
                        fine_vel=None, fine_mat=None, fine_lo: np.ndarray | None = None,
                        fine_hi: np.ndarray | None = None, fine_step_m: float = 0.0,
                        fine_shape: tuple[int, int, int] | None = None):
        n_seeds = int(len(seeds))
        if n_seeds == 0:
            return [], []
        nz, ny, nx = shape
        self._ensure(n_seeds, max_steps)
        s_arr = np.ascontiguousarray(seeds, dtype=np.float32)
        sg_arr = np.ascontiguousarray(signs, dtype=np.float32)
        lm_arr = np.ascontiguousarray(step_limits, dtype=np.int32)
        if n_seeds == self._cap_seeds:
            self._seeds.assign(s_arr); self._signs.assign(sg_arr); self._lims.assign(lm_arr)
            seeds_arg, signs_arg, lims_arg = self._seeds, self._signs, self._lims
        else:
            seeds_arg = wp.array(s_arr, dtype=wp.vec3, device="cuda:0")
            signs_arg = wp.array(sg_arr, dtype=float, device="cuda:0")
            lims_arg = wp.array(lm_arr, dtype=int, device="cuda:0")
        if fine_vel is not None and fine_mat is not None and fine_shape is not None:
            fnz, fny, fnx = fine_shape
            wp.launch(
                _streamline_integrate_nested_kernel, n_seeds,
                [seeds_arg, signs_arg, lims_arg, gpu_vel, gpu_mat, float(vel_scale),
                 wp.vec3(*lo_g.tolist()), wp.vec3(*hi_g.tolist()), float(step_m), int(nx), int(ny), int(nz),
                 fine_vel, fine_mat, wp.vec3(*fine_lo.tolist()), wp.vec3(*fine_hi.tolist()),
                 float(fine_step_m), int(fnx), int(fny), int(fnz),
                 float(min_speed), int(max_steps),
                 self._pts, self._spd, self._counts],
                device="cuda:0",
            )
        else:
            wp.launch(
                _streamline_integrate_kernel, n_seeds,
                [seeds_arg, signs_arg, lims_arg, gpu_vel, gpu_mat, float(vel_scale),
                 wp.vec3(*lo_g.tolist()), wp.vec3(*hi_g.tolist()), float(step_m),
                 float(min_speed), int(nx), int(ny), int(nz), int(max_steps),
                 self._pts, self._spd, self._counts],
                device="cuda:0",
            )
        total = n_seeds * max_steps
        pts_np = self._pts.numpy()[:total].reshape(n_seeds, max_steps, 3)
        spd_np = self._spd.numpy()[:total].reshape(n_seeds, max_steps)
        cnt_np = self._counts.numpy()[:n_seeds]
        traces = [pts_np[j, :int(c)].copy() for j, c in enumerate(cnt_np)]
        speeds = [spd_np[j, :int(c)].copy() for j, c in enumerate(cnt_np)]
        return traces, speeds

    def build_tubes(self, p_pad: np.ndarray, s_pad: np.ndarray, r_pad: np.ndarray,
                    lengths: np.ndarray, ref_idx: np.ndarray,
                    w_ref: float, sides: int, stops, rgb) -> tuple[np.ndarray, np.ndarray]:
        n_lines, m_cap = int(p_pad.shape[0]), int(p_pad.shape[1])
        n_pts = n_lines * m_cap
        n_verts = n_pts * sides
        if n_lines > self._tube_cap_lines:
            self._tube_cap_lines = n_lines
            self._t_len = wp.empty(n_lines, dtype=int, device="cuda:0")
            self._t_ref = wp.empty(n_lines, dtype=int, device="cuda:0")
        if n_pts > self._tube_cap_pts:
            self._tube_cap_pts = n_pts
            self._t_pts = wp.empty(n_pts, dtype=wp.vec3, device="cuda:0")
            self._t_spd = wp.empty(n_pts, dtype=float, device="cuda:0")
            self._t_rad = wp.empty(n_pts, dtype=float, device="cuda:0")
        if n_verts > self._tube_cap_verts:
            self._tube_cap_verts = n_verts
            self._t_verts = wp.empty(n_verts, dtype=wp.vec3, device="cuda:0")
            self._t_colors = wp.empty(n_verts, dtype=wp.vec4, device="cuda:0")

        rkey = (tuple(stops), tuple(tuple(c) for c in rgb))
        if self._ramp_key != rkey:
            self._ramp_key = rkey
            self._stops = wp.array(np.asarray(stops, dtype=np.float32), dtype=float, device="cuda:0")
            self._rgb = wp.array(np.asarray(rgb, dtype=np.float32), dtype=wp.vec3, device="cuda:0")
        if self._sides_key != sides:
            self._sides_key = sides
            ang = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False, dtype=np.float32)
            self._cos_a = wp.array(np.cos(ang), dtype=float, device="cuda:0")
            self._sin_a = wp.array(np.sin(ang), dtype=float, device="cuda:0")

        p_arg = wp.array(np.ascontiguousarray(p_pad, dtype=np.float32).reshape(-1, 3), dtype=wp.vec3, device="cuda:0") if n_pts != self._tube_cap_pts else self._t_pts
        s_arg = wp.array(np.ascontiguousarray(s_pad, dtype=np.float32).ravel(), dtype=float, device="cuda:0") if n_pts != self._tube_cap_pts else self._t_spd
        r_arg = wp.array(np.ascontiguousarray(r_pad, dtype=np.float32).ravel(), dtype=float, device="cuda:0") if n_pts != self._tube_cap_pts else self._t_rad
        l_arg = wp.array(np.ascontiguousarray(lengths, dtype=np.int32).ravel(), dtype=int, device="cuda:0") if n_lines != self._tube_cap_lines else self._t_len
        rf_arg = wp.array(np.ascontiguousarray(ref_idx, dtype=np.int32).ravel(), dtype=int, device="cuda:0") if n_lines != self._tube_cap_lines else self._t_ref
        if n_pts == self._tube_cap_pts:
            self._t_pts.assign(np.ascontiguousarray(p_pad, dtype=np.float32).reshape(-1, 3))
            self._t_spd.assign(np.ascontiguousarray(s_pad, dtype=np.float32).ravel())
            self._t_rad.assign(np.ascontiguousarray(r_pad, dtype=np.float32).ravel())
        if n_lines == self._tube_cap_lines:
            self._t_len.assign(np.ascontiguousarray(lengths, dtype=np.int32).ravel())
            self._t_ref.assign(np.ascontiguousarray(ref_idx, dtype=np.int32).ravel())

        wp.launch(
            _streamlines_build_tubes_kernel, n_pts,
            [p_arg, s_arg, r_arg, l_arg, rf_arg, m_cap, sides, 1.0 / max(float(w_ref), 1e-6),
             self._stops, self._rgb, len(stops), self._cos_a, self._sin_a,
             self._t_verts, self._t_colors],
            device="cuda:0",
        )
        verts = self._t_verts.numpy()[:n_verts].reshape(n_verts, 3)
        colors = self._t_colors.numpy()[:n_verts].reshape(n_verts, 4)
        return verts, colors
