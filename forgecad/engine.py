"""One cell grid and frame clock for material geometry and D3Q19 airflow."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import warp as wp

from forgecad import config
from forgecad.model import load_build
from forgecad.thermal import Thermal
from forgecad.quat import rotate

C = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1), (1, 1, 0), (-1, -1, 0), (1, -1, 0), (-1, 1, 0),
     (1, 0, 1), (-1, 0, -1), (1, 0, -1), (-1, 0, 1), (0, 1, 1), (0, -1, -1), (0, 1, -1), (0, -1, 1)]
W = [1 / 3] + [1 / 18] * 6 + [1 / 36] * 12
OPP = [C.index(tuple(-v for v in c)) for c in C]


def _unit(direction):
    vector = np.asarray(direction, float)
    return vector / np.linalg.norm(vector)


def wind_velocity(keys, t):
    """Free-stream m/s at simulated time. Cosine blend, then the direction is renormalised."""
    if t <= keys[0]["t"]:
        return keys[0]["speed"] * _unit(keys[0]["direction"])
    if t >= keys[-1]["t"]:
        return keys[-1]["speed"] * _unit(keys[-1]["direction"])
    for earlier, later in zip(keys, keys[1:]):
        if t <= later["t"]:
            span = later["t"] - earlier["t"]
            blend = 0.0 if span == 0.0 else (t - earlier["t"]) / span
            ease = 0.5 - 0.5 * math.cos(math.pi * blend)
            direction = (1.0 - ease) * _unit(earlier["direction"]) + ease * _unit(later["direction"])
            return ((1.0 - ease) * earlier["speed"] + ease * later["speed"]) * direction / np.linalg.norm(direction)


def _swings(keys):
    """True when the schedule is not one cardinal horizontal direction."""
    axes = []
    for key in keys:
        direction = np.asarray(key["direction"], float)
        horizontal = np.abs(direction[:2])
        if horizontal[0] > 1e-8 and horizontal[1] > 1e-8:
            return True
        axes.append((horizontal[0] > 1e-8, horizontal[1] > 1e-8, np.sign(direction[0]), np.sign(direction[1])))
    return len(set(axes)) > 1


@wp.func
def feq_in(q: int, uin: wp.vec3, cx: wp.array(dtype=int), cy: wp.array(dtype=int), cz: wp.array(dtype=int), w: wp.array(dtype=float)):
    cu = wp.dot(wp.vec3(float(cx[q]), float(cy[q]), float(cz[q])), uin)
    return w[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * wp.dot(uin, uin))


@wp.kernel
def k_voxel(n: wp.vec3i, lo: wp.vec3, dx: float, ne: int, cen: wp.array(dtype=wp.vec3), r0: wp.array(dtype=wp.vec3), r1: wp.array(dtype=wp.vec3),
            r2: wp.array(dtype=wp.vec3), half: wp.array(dtype=wp.vec3), solid: wp.array(dtype=int), vlin: wp.array(dtype=wp.vec3),
            omg: wp.array(dtype=wp.vec3), ul: float, uwall: wp.array(dtype=wp.vec3),
            ids: wp.array(dtype=int), owner: wp.array(dtype=int), mat: wp.array(dtype=int)):
    i = wp.tid()
    p = lo + wp.vec3((float(i % n[0]) + 0.5) * dx, (float((i // n[0]) % n[1]) + 0.5) * dx, (float(i // (n[0] * n[1])) + 0.5) * dx)
    s = int(0)
    body = int(0)
    uw = wp.vec3(0.0, 0.0, 0.0)
    for e in range(ne):
        d = p - cen[e]
        h = half[e]
        if wp.abs(wp.dot(d, r0[e])) < h[0] and wp.abs(wp.dot(d, r1[e])) < h[1] and wp.abs(wp.dot(d, r2[e])) < h[2]:
            s = 1
            body = e + 1
            uw = (vlin[e] + wp.cross(omg[e], d)) / ul
    solid[i] = s
    owner[i] = body
    mat[i] = ids[body]
    uwall[i] = uw


@wp.kernel
def k_step(n: wp.vec3i, f: wp.array(dtype=float), g: wp.array(dtype=float), solid: wp.array(dtype=int), sfull: wp.array(dtype=float),
           spres: wp.array(dtype=float), tau0: float, cs: float, uin: wp.vec3, far: int, avg: int, acc: wp.array(dtype=wp.vec4), uu: wp.array(dtype=wp.vec3),
           cx: wp.array(dtype=int), cy: wp.array(dtype=int), cz: wp.array(dtype=int), w: wp.array(dtype=float), opp: wp.array(dtype=int),
           uwall: wp.array(dtype=wp.vec3), live_rho: wp.array(dtype=float), T: wp.array(dtype=float), gas: wp.vec4, gravity: float,
           resistance: wp.array(dtype=wp.vec2), mat: wp.array(dtype=int), porosity: wp.array(dtype=float),
           inlet: wp.array(dtype=float), to_density: float, meter: wp.array(dtype=int), flux: wp.array(dtype=wp.vec3),
           oxygen: wp.array(dtype=float), adv: wp.array(dtype=wp.vec4), vent: wp.array(dtype=float), cp: float,
           jet: wp.array(dtype=wp.vec3), enthalpy: wp.array(dtype=float)):
    i = wp.tid()
    if solid[i] == 1:
        return
    nn = n[0] * n[1] * n[2]
    x = i % n[0]
    y = (i // n[0]) % n[1]
    z = i // (n[0] * n[1])
    fl = wp.vector(dtype=float, length=19)
    fe = wp.vector(dtype=float, length=19)
    rho = float(0.0)
    mom = wp.vec3(0.0, 0.0, 0.0)
    transfer = wp.vec4(0.0)
    for q in range(19):
        a = x - cx[q]
        b = y - cy[q]
        c = z - cz[q]
        v = float(0.0)
        if c < 0:
            v = f[opp[q] * nn + i]
        else:
            # A fixed cardinal wind keeps one outlet face. A schedule that swings uses equilibrium
            # on every open face, because moving that outlet made the run NaN as the old downstream face closed.
            ax = wp.abs(uin[0])
            ay = wp.abs(uin[1])
            stride = int(0)
            strength = float(0.0)
            if far == 0 and a < 0 and uin[0] < 0.0 and ax >= ay:
                stride = 1
                strength = ax
            if far == 0 and a >= n[0] and uin[0] > 0.0 and ax >= ay and ax > strength:
                stride = -1
                strength = ax
            if far == 0 and b < 0 and uin[1] < 0.0 and ay > ax:
                stride = n[0]
                strength = ay
            if far == 0 and b >= n[1] and uin[1] > 0.0 and ay > ax and ay > strength:
                stride = -n[0]
                strength = ay
            if strength > 0.0:
                v = f[q * nn + i + stride]
            elif a < 0 or a >= n[0] or b < 0 or b >= n[1] or c >= n[2]:
                v = feq_in(q, uin, cx, cy, cz, w)
            else:
                j = a + n[0] * (b + n[1] * c)
                if solid[j] == 1:
                    uw = uwall[j]
                    v = f[opp[q] * nn + i] + 6.0 * w[q] * (float(cx[q]) * uw[0] + float(cy[q]) * uw[1] + float(cz[q]) * uw[2])
                else:
                    v = f[q * nn + j]
        # Net populations crossing a link conserve mass even beside cutouts and moving walls.
        if T and q != 0 and c >= 0:
            net = v - f[opp[q] * nn + i]
            if a < 0 or a >= n[0] or b < 0 or b >= n[1] or c >= n[2]:
                transfer[2] += wp.max(net, 0.0)
                transfer[3] += wp.max(-net, 0.0)
            else:
                neighbour = a + n[0] * (b + n[1] * c)
                if solid[neighbour] == 0:
                    up = wp.where(net > 0.0, neighbour, i)
                    transfer[0] += net * enthalpy[up]
                    if oxygen:
                        transfer[1] += net * oxygen[up]
        fl[q] = v
        rho += v
        mom += wp.vec3(float(cx[q]), float(cy[q]), float(cz[q])) * v
    if T:
        # Both sponge terms restore density to unity. Account for their exchanged air
        # at ambient conditions on entry and local conditions on exit.
        exchange = (sfull[i] + spres[i]) * (1.0 - rho)
        transfer[2] += wp.max(0.0, exchange)
        transfer[3] += wp.max(0.0, -exchange)
        loss = transfer[3] * enthalpy[i]
        transfer[0] -= loss
        vent[i] += loss
        adv[i] = transfer
    u = mom / rho
    usq = wp.dot(u, u)
    pxx = float(0.0)
    pyy = float(0.0)
    pzz = float(0.0)
    pxy = float(0.0)
    pxz = float(0.0)
    pyz = float(0.0)
    for q in range(19):
        ea = float(cx[q])
        eb = float(cy[q])
        ec = float(cz[q])
        cu = ea * u[0] + eb * u[1] + ec * u[2]
        fe[q] = w[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq)
        d = fl[q] - fe[q]
        pxx += ea * ea * d
        pyy += eb * eb * d
        pzz += ec * ec * d
        pxy += ea * eb * d
        pxz += ea * ec * d
        pyz += eb * ec * d
    pn = wp.sqrt(pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz))
    local_tau = tau0
    du = wp.vec3(0.0, 0.0, 0.0)
    if T:
        t = T[i]
        ratio = t / gas[1]
        local_tau = 0.5 + gas[3] * ratio * wp.sqrt(ratio) * (gas[1] + gas[2]) / (t + gas[2]) * t / gas[0]
        du[2] = gravity * (1.0 - gas[0] / t)
    # Ergun drag in superficial velocity. Solve the nonlinear half-step analytically.
    if porosity[i] < 1.0:
        drag = resistance[mat[i]]
        visc = (local_tau - 0.5) / (tau0 - 0.5)
        vhalf = u + du * 0.5
        a_drag = 1.0 + 0.5 * drag[0] * visc
        mid = 2.0 * vhalf / (a_drag + wp.sqrt(a_drag * a_drag + 2.0 * drag[1] * wp.length(vhalf)))
        du = 2.0 * (mid - u)
    target = u + du
    tau = 0.5 * (local_tau + wp.sqrt(local_tau * local_tau + 18.0 * wp.sqrt(2.0) * cs * cs * pn / rho))
    om = 1.0 - 1.0 / tau
    sf = sfull[i]
    sp = spres[i]
    for q in range(19):
        ea = float(cx[q])
        eb = float(cy[q])
        ec = float(cz[q])
        f1 = 4.5 * w[q] * ((ea * ea - 1.0 / 3.0) * pxx + (eb * eb - 1.0 / 3.0) * pyy + (ec * ec - 1.0 / 3.0) * pzz + 2.0 * (ea * eb * pxy + ea * ec * pxz + eb * ec * pyz))
        v2 = fe[q] + om * f1
        if T or porosity[i] < 1.0:
            v2 = rho * feq_in(q, target, cx, cy, cz, w) + om * f1
        v2 += sf * (feq_in(q, uin, cx, cy, cz, w) - v2) + sp * (fe[q] / rho - fe[q])
        cu_jet = ea * jet[i][0] + eb * jet[i][1] + ec * jet[i][2]
        g[q * nn + i] = v2 + w[q] * inlet[i] * to_density * (1.0 + 3.0 * cu_jet)
    u += 0.5 * du
    if avg == 1:
        acc[i] = acc[i] + wp.vec4(rho, rho * u[0], rho * u[1], rho * u[2])
    uu[i] = u
    live_rho[i] = rho
    if meter and meter[i] >= 0:
        flux[meter[i]] += u


@wp.kernel
def k_refill(n: wp.vec3i, freed: wp.array(dtype=int), prev: wp.array(dtype=int), uu: wp.array(dtype=wp.vec3), f: wp.array(dtype=float),
             g: wp.array(dtype=float), cx: wp.array(dtype=int), cy: wp.array(dtype=int), cz: wp.array(dtype=int), wgt: wp.array(dtype=float)):
    """Equilibrium at rho = 1 and the mean velocity of neighbours that were already fluid."""
    t = wp.tid()
    i = freed[t]
    nx = n[0]
    ny = n[1]
    x = i % nx
    y = (i // nx) % ny
    z = i // (nx * ny)
    acc = wp.vec3(0.0, 0.0, 0.0)
    m = int(0)
    if x > 0 and prev[i - 1] == 0:
        acc = acc + uu[i - 1]
        m = m + 1
    if x + 1 < nx and prev[i + 1] == 0:
        acc = acc + uu[i + 1]
        m = m + 1
    if y > 0 and prev[i - nx] == 0:
        acc = acc + uu[i - nx]
        m = m + 1
    if y + 1 < ny and prev[i + nx] == 0:
        acc = acc + uu[i + nx]
        m = m + 1
    stride = nx * ny
    if z > 0 and prev[i - stride] == 0:
        acc = acc + uu[i - stride]
        m = m + 1
    if z + 1 < n[2] and prev[i + stride] == 0:
        acc = acc + uu[i + stride]
        m = m + 1
    u = wp.vec3(0.0, 0.0, 0.0)
    if m > 0:
        u = acc / float(m)
    usq = wp.dot(u, u)
    nn = nx * ny * n[2]
    for q in range(19):
        cu = float(cx[q]) * u[0] + float(cy[q]) * u[1] + float(cz[q]) * u[2]
        fe = wgt[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq)
        f[q * nn + i] = fe
        g[q * nn + i] = fe


def _pose_key(poses):
    """Rounded pose, so a resting body does not revoxelise. Digits live in config."""
    pd, rd = config.POSE_POS_DIGITS, config.POSE_ROT_DIGITS
    return tuple(tuple(round(float(v), pd) for v in p[:3]) + tuple(round(float(v), rd) for v in p[3:]) for p in poses)


def _omega(q0, q1, dt):
    """Angular velocity (rad/s) from two quaternions w x y z over dt seconds."""
    w0, x0, y0, z0 = q0
    w1, x1, y1, z1 = q1
    cw, cx, cy, cz = w0, -x0, -y0, -z0
    dw = w1 * cw - x1 * cx - y1 * cy - z1 * cz
    dx = w1 * cx + x1 * cw + y1 * cz - z1 * cy
    dy = w1 * cy - x1 * cz + y1 * cw + z1 * cx
    dz = w1 * cz + x1 * cy - y1 * cx + z1 * cw
    if dw < 0.0:
        dw, dx, dy, dz = -dw, -dx, -dy, -dz
    s = math.sqrt(dx * dx + dy * dy + dz * dz)
    if s < 1e-8:
        return (0.0, 0.0, 0.0)
    ang = 2.0 * math.atan2(s, dw) / dt
    return (dx / s * ang, dy / s * ang, dz / s * ang)


class Engine:
    def __init__(self, build_path, cell_mm=config.WIND_CELL_MM, wind=False, heat=False, blower=False, fire=False, gravity=False):
        self.fire = fire
        self.gravity = gravity
        if fire and not heat:
            raise ValueError("--fire requires --heat")
        self.blower = blower
        self.wind = wind
        self.thermal = None
        wp.init()
        self.device = wp.get_device(config.WARP_DEVICE)
        wp.set_device(self.device)
        self.build = load_build(build_path)
        spec = self.build.raw.get("wind") if wind else None
        self.wind_keys = spec["keyframes"] if spec else None
        self.swings = bool(self.wind_keys) and _swings(self.wind_keys)
        self.scale_ms = max(float(key["speed"]) for key in self.wind_keys) if self.wind_keys else config.REFERENCE_MS
        b = [e for e in self.build.boxes if not e.dynamic]
        pad = config.GRID_PAD_MM
        centres = np.array([e.centre for e in b])
        radii = [np.abs([rotate(e.rotation, row) for row in np.eye(3)]).T @ [e.dx/2, e.dy/2, e.dz/2] for e in b]
        blo, bhi = (centres - radii).min(0), (centres + radii).max(0)
        self.blo, self.bhi = blo, bhi
        m, s, dx = config.MARGIN_MM, config.SPONGE_MM, cell_mm
        if not wind:
            m, s = config.CALM_MARGIN_MM.copy(), config.CALM_SPONGE_MM
            top = max(e.z + e.dz for e in self.build.boxes)
            m["top"] = max(m["top"], top - bhi[2] + dx)
        if self.swings:
            left = np.array([m["down"], m["down"], 0.0])
            right = np.array([m["down"], m["down"], m["top"]], float)
        else:
            direction = np.array(config.WIND_DIRECTION, float)
            left = np.where(direction < 0, m["down"], np.where(direction > 0, m["up"], m["side"]))
            right = np.where(direction > 0, m["down"], np.where(direction < 0, m["up"], m["side"]))
            right[2] = m["top"]
        lo = np.floor((blo - left - s - pad) / dx) * dx
        lo[2] = config.GROUND_Z_MM
        self.n = np.ceil((bhi + right + s + pad - lo) / dx).astype(int)
        self.lo_mm, self.dx_mm, self.dx = lo, dx, dx / 1000
        self.cells = int(self.n.prod())
        self.dt = config.U_LB * self.dx / self.scale_ms
        self.ul = self.dx / self.dt
        self.tau0 = 0.5 + 3 * config.NU_AIR * self.dt / self.dx ** 2
        if self.wind_keys:
            self.uin = wind_velocity(self.wind_keys, 0.0) / self.ul
        else:
            self.uin = np.array(config.WIND_DIRECTION, float) * (config.WIND_MS / self.ul if wind else 0.0)
        self.done = wp.Event()
        ft = int(self.n[0] / config.U_LB)
        self.spin = int(config.SPIN_FT * ft)
        self._sponges(self.uin)
        self.cx, self.cy, self.cz = (wp.array([c[k] for c in C], dtype=int) for k in range(3))
        self.w, self.opp = wp.array(W, dtype=float), wp.array(OPP, dtype=int)
        self.solid = wp.zeros(self.cells, dtype=int)
        self.owner = wp.zeros(self.cells, dtype=int)
        self.mat = wp.zeros(self.cells, dtype=int)
        self.ids = wp.array([self.build.gas.id] + [e.part.material.id for e in self.build.boxes], dtype=int)
        self.live_rho = wp.ones(self.cells, dtype=float)
        self.uwall = wp.zeros(self.cells, dtype=wp.vec3)
        self.vlin = np.zeros((len(self.build.boxes), 3), np.float32)
        self.omg = np.zeros((len(self.build.boxes), 3), np.float32)
        self.acc = wp.zeros(self.cells, dtype=wp.vec4)
        self.uu = wp.zeros(self.cells, dtype=wp.vec3)
        self.f = None
        self.poses = None
        self.vox_key = None
        self.porosity = wp.zeros(self.cells, dtype=float)
        self.void = np.array([1.0] + [e.part.material.raw["voidage"] if e.part.shape == "porous" else 0.0
                                     for e in self.build.boxes], np.float32)
        drag = np.zeros((len(self.build.materials), 2))
        for m in self.build.materials.values():
            if "voidage" in m.raw:
                eps, d = m.raw["voidage"], m.raw["diameter"]
                ratio = (1 - eps) / d
                drag[m.id] = (config.ERGUN_A * config.NU_AIR * ratio**2 * self.dt / eps**3,
                              config.ERGUN_B * ratio * self.dx / eps**3)
        self.resistance = wp.array(drag, dtype=wp.vec2)
        self.inlet = wp.zeros(self.cells, dtype=float)
        self.meter = self.flux = None
        self.tubes = [e for e in self.build.boxes if e.part.shape == "tube"]
        self.ports = {}
        self.jet = wp.zeros(self.cells, dtype=wp.vec3)
        self.enthalpy = wp.zeros(self.cells, dtype=float)
        self.set_geometry({})
        cu = np.asarray(C) @ self.uin
        feq = (np.array(W) * (1 + 3 * cu + 4.5 * cu**2 - 1.5 * self.uin.dot(self.uin))).astype(np.float32)
        f = np.repeat(feq, self.cells).reshape(19, self.cells)
        f[:, self.solid.numpy() == 1] = 0
        self.f, self.g = wp.array(f.ravel(), dtype=float), wp.array(f.ravel(), dtype=float)
        self.steps = 0
        g = self.build.gas.raw
        if heat:
            self.thermal = Thermal(self)
        self.gas = wp.vec4(config.AMBIENT_C + 273.15, g["T0_K"], g["S_mu"], 3 * g["mu0"] * self.dt / (g["density"] * self.dx**2))

    def set_geometry(self, positions: dict):
        """positions: entry name -> (min corner mm of the unrotated box, rotation w x y z); re-voxelises only when a pose changed."""
        for e in self.build.boxes:
            if e.name in positions:
                p = positions[e.name]
                e.x, e.y, e.z = p[:3]
                e.rotation = tuple(p[3:])
        poses = [(e.x, e.y, e.z, *e.rotation) for e in self.build.boxes]
        key = _pose_key(poses)
        held = self.vox_key is not None and key == self.vox_key
        self._walls(self.poses, poses)
        self.poses = poses
        if held:
            self.vlin.fill(0.0)
            self.omg.fill(0.0)
            self.uwall.zero_()
            return
        self.vox_key = key
        b = self.build.boxes
        axes = [[rotate(e.rotation, (float(k == 0), float(k == 1), float(k == 2))) for k in range(3)] for e in b]
        v3 = lambda rows: wp.array(rows, dtype=wp.vec3)
        wp.launch(k_voxel, self.cells, [wp.vec3i(*self.n), wp.vec3(*(self.lo_mm / 1000)), self.dx, len(b), v3([[c / 1000 for c in e.centre] for e in b]),
                  v3([a[0] for a in axes]), v3([a[1] for a in axes]), v3([a[2] for a in axes]), v3([[e.dx / 2000, e.dy / 2000, e.dz / 2000] if e.part.shape not in ("tube", "heightmap") else [0, 0, 0] for e in b]),
                  self.solid, v3(self.vlin), v3(self.omg), self.ul, self.uwall, self.ids, self.owner, self.mat])
        new = self.solid.numpy()
        if self.tubes:
            self._channels()
        self._heightmaps()
        self.eps = self.void[self.owner.numpy()]
        self.porosity.assign(self.eps)
        new[:] = self.eps == 0
        self.solid.assign(new)
        self.solid_cells = int(new.sum())
        if self.f is None:
            self.solid_prev = new.copy()
        else:
            self._refill(new)
            if self.thermal:
                self.thermal.remap()

    def _channels(self):
        """Seal each discrete bore with a one-link sleeve. Fractional inlet weights conserve volume."""
        owner = self.owner.numpy()
        inlet = np.zeros(self.cells, np.float32)
        jet = np.zeros((self.cells, 3), np.float32)
        self.ports = {}
        by_name = {e.name: e for e in self.build.boxes}
        dx = self.dx_mm
        for pipe in self.tubes:
            fan = by_name[pipe.raw["blower"]]
            axis = np.array(rotate(pipe.rotation, (0, 0, 1)))
            start = np.array(pipe.centre) - axis * pipe.dz / 2
            end = start + axis * pipe.dz
            area = math.pi * (pipe.part.raw["inner_mm"] / 2)**2
            # Work only in a local bounding box, even on a large wind grid.
            pad = pipe.dx / 2 + 2 * dx
            lower = np.floor((np.minimum(start, end) - pad - self.lo_mm) / dx).astype(int).clip(0, self.n)
            upper = np.ceil((np.maximum(start, end) + pad - self.lo_mm) / dx).astype(int).clip(0, self.n)
            grid = np.indices(upper - lower).reshape(3, -1).T + lower
            offset = self.lo_mm + (grid + 0.5) * dx - start
            along = offset @ axis
            radius = np.linalg.norm(offset - np.outer(along, axis), axis=1)
            inside = (along >= 0) & (along < pipe.dz)
            ids = np.ravel_multi_index(grid.T[::-1], self.n[::-1])
            for h, obj in enumerate(self.build.boxes, 1):
                for tube, diameter in obj.holes:
                    if tube is pipe:
                        owner[ids[inside & (radius < diameter / 2) & (owner[ids] == h)]] = 0

            # Collect a connected cross-section in every dominant-axis layer.
            a = abs(axis).argmax()
            layers = np.unique(grid[inside & (radius <= dx), a])[::int(np.sign(axis[a]))]
            inner = pipe.part.raw["inner_mm"] / 2
            rings = []
            for layer in layers:
                cells = np.flatnonzero(inside & (grid[:, a] == layer))
                order = np.argsort(radius[cells])
                chosen = order[radius[cells[order]] <= inner]
                rings.append(cells[chosen] if len(chosen) else cells[order[:1]])
            bore = np.concatenate(rings)
            neighbours = grid[bore, None, :] + np.asarray(C)
            sleeve = np.unique(np.ravel_multi_index(neighbours.reshape(-1, 3).T[::-1], self.n[::-1]))
            wall = inside & ((radius < pipe.dx / 2) | np.isin(ids, sleeve))
            owner[ids[wall]] = self.build.boxes.index(pipe) + 1
            owner[ids[bore]] = 0
            flow = fan.raw["flow_m3_h"] / 3600 if self.blower else 0.0
            inlet[ids[rings[0]]] = flow / len(rings[0])
            if area > 0.0:
                jet[ids[rings[0]]] = axis * ((flow * 1e6 / area) / self.ul)
            self.ports[pipe.name] = (ids[rings[-1]], axis, area, flow)
        tips = np.concatenate([port[0] for port in self.ports.values()])
        lookup = np.full(self.cells, -1, np.int32)
        lookup[tips] = np.arange(len(tips))
        self.meter = wp.array(lookup, dtype=int)
        self.flux = wp.zeros(len(tips), dtype=wp.vec3)
        self.inlet.assign(inlet)
        self.jet.assign(jet)
        self.owner.assign(owner)
        self.mat.assign(self.ids.numpy()[owner])

    def _heightmaps(self):
        """Fill air under a height map. Cells already owned by another part stay as they are."""
        maps = [(i, e) for i, e in enumerate(self.build.boxes, 1) if e.part.shape == "heightmap"]
        if not maps:
            return
        owner = self.owner.numpy()
        nx, ny, nz = (int(v) for v in self.n)
        cx = self.lo_mm[0] + (np.arange(nx) + 0.5) * self.dx_mm
        cy = self.lo_mm[1] + (np.arange(ny) + 0.5) * self.dx_mm
        cz = self.lo_mm[2] + (np.arange(nz) + 0.5) * self.dx_mm
        for index, entry in maps:
            pitch = float(entry.part.raw["pitch_mm"])
            field = np.asarray(entry.part.raw["heights_mm"], np.float32)
            rows, cols = field.shape
            fx = (cx - entry.x) / pitch - 0.5
            fy = (cy - entry.y) / pitch - 0.5
            i0 = np.floor(fx).astype(int)
            j0 = np.floor(fy).astype(int)
            valid_x = (i0 >= 0) & (i0 < cols - 1)
            valid_y = (j0 >= 0) & (j0 < rows - 1)
            if not valid_x.any() or not valid_y.any():
                continue
            tx = fx[valid_x] - i0[valid_x]
            ty = fy[valid_y] - j0[valid_y]
            ii, jj = i0[valid_x], j0[valid_y]
            h00 = field[np.ix_(jj, ii)]
            h10 = field[np.ix_(jj, ii + 1)]
            h01 = field[np.ix_(jj + 1, ii)]
            h11 = field[np.ix_(jj + 1, ii + 1)]
            height = ((1 - ty)[:, None] * ((1 - tx) * h00 + tx * h10) + ty[:, None] * ((1 - tx) * h01 + tx * h11))
            xs = np.flatnonzero(valid_x)
            ys = np.flatnonzero(valid_y)
            for ky, y in enumerate(ys):
                for kx, x in enumerate(xs):
                    top = entry.z + float(height[ky, kx])
                    for z, centre in enumerate(cz):
                        if centre >= top:
                            break
                        flat = x + nx * (y + ny * z)
                        if owner[flat] == 0:
                            owner[flat] = index
        self.owner.assign(owner)
        self.mat.assign(self.ids.numpy()[owner])

    def port_metrics(self):
        metrics = {}
        if self.tubes:
            u = self.uu.numpy() * self.ul
            frame = self.flux.numpy() * (self.ul / self.frame_steps)
            offset = 0
            for name, (idx, axis, area, flow) in self.ports.items():
                a = abs(axis).argmax()
                meshed = len(idx) * self.dx_mm**2
                instant = np.sign(axis[a]) * u[idx, a].sum() * self.dx**2
                volume = np.sign(axis[a]) * frame[offset:offset+len(idx), a].sum() * self.dx**2
                offset += len(idx)
                metrics.update({f"{name}.{k}": v for k, v in dict(area_mm2=area, grid_mm2=meshed,
                                inlet_ms=flow * 1e6 / area, grid_ms=volume * 1e6 / meshed,
                                tip_ms=volume * 1e6 / area, m3_h=volume * 3600, instant_m3_h=instant * 3600,
                                momentum_ratio=(volume * 1e6 / meshed) ** 2 * meshed / ((flow * 1e6 / area) ** 2 * area) if flow else 0.0).items()})
        return metrics

    def _walls(self, old, poses):
        v = np.zeros((len(poses), 3), np.float32)
        w = np.zeros((len(poses), 3), np.float32)
        if old is not None:
            dt = 1.0 / config.LIVE_FPS
            for i, (a, b) in enumerate(zip(old, poses)):
                v[i] = (np.asarray(b[:3]) - np.asarray(a[:3])) / dt / 1000.0
                w[i] = _omega(a[3:], b[3:], dt)
        self.vlin, self.omg = v, w

    def _refill(self, new):
        prev = self.solid_prev
        freed = np.flatnonzero((prev == 1) & (new == 0))
        self.solid_prev = new.copy()
        if len(freed) == 0:
            return
        wp.launch(k_refill, len(freed), [wp.vec3i(*self.n), wp.array(freed, dtype=int), wp.array(prev, dtype=int), self.uu, self.f, self.g,
                  self.cx, self.cy, self.cz, self.w])

    def _sponges(self, uin):
        """Pressure sponge on faces the wind leaves through, velocity sponge on the other open faces."""
        nx, ny, nz = (int(v) for v in self.n)
        z, y, x = np.meshgrid(*[np.arange(k, dtype=float) for k in (nz, ny, nx)], indexing="ij")
        thickness = (config.SPONGE_MM if self.wind else config.CALM_SPONGE_MM) / self.dx_mm
        ramp = lambda d: config.SPONGE_MAX * np.clip(1 - d / thickness, 0, 1) ** 2
        dist = [x, nx - 1 - x, y, ny - 1 - y, nz - 1 - z]
        if not self.wind:
            pressure = ramp(np.minimum.reduce(dist))
            full = np.zeros(self.cells, np.float32)
        elif self.swings:
            edge = ramp(np.minimum.reduce(dist))
            pressure, full = edge, edge
        else:
            ux, uy = float(uin[0]), float(uin[1])
            ax, ay = abs(ux), abs(uy)
            leaves = (ux < 0.0 and ax >= ay, ux > 0.0 and ax >= ay, uy < 0.0 and ay > ax, uy > 0.0 and ay > ax)
            outflow = [dist[i] for i, flag in enumerate(leaves) if flag]
            inflow = [dist[i] for i, flag in enumerate(leaves) if not flag]
            inflow.append(dist[4])
            pressure = ramp(np.maximum.reduce(outflow))
            full = ramp(np.minimum.reduce(inflow))
        self.spres = wp.array(np.ascontiguousarray(pressure, np.float32).ravel(), dtype=float)
        self.sfull = wp.array(np.ascontiguousarray(full, np.float32).ravel(), dtype=float)

    def advance(self, steps: int):
        if self.wind_keys:
            uin = wind_velocity(self.wind_keys, self.steps * self.dt) / self.ul
            if not np.allclose(uin, self.uin):
                self.uin = uin
                if not self.swings:
                    self._sponges(uin)
        if float(np.max(np.abs(self.vlin))) <= config.WALL_EPS and float(np.max(np.abs(self.omg))) <= config.WALL_EPS:
            self.uwall.zero_()
        n = wp.vec3i(*self.n)
        if self.tubes:
            self.frame_steps = steps
            self.flux.zero_()
        for step in range(steps):
            wp.launch(k_step, self.cells, [n, self.f, self.g, self.solid, self.sfull, self.spres, self.tau0, config.CS, wp.vec3(*self.uin), int(self.swings),
                      int(self.wind and self.steps >= self.spin), self.acc, self.uu, self.cx, self.cy, self.cz, self.w, self.opp, self.uwall, self.live_rho,
                      self.thermal.T if self.thermal else None, self.gas, (config.GRAVITY_MS2 if self.gravity else 0.0) * self.dt / self.ul,
                      self.resistance, self.mat, self.porosity, self.inlet, self.dt / self.dx**3, self.meter, self.flux,
                      self.thermal.O if self.fire else None, self.thermal.adv if self.thermal else None,
                      self.thermal.outlet if self.thermal else None, self.thermal.gas[0] if self.thermal else 0.0,
                      self.jet, self.enthalpy])
            if self.thermal:
                self.thermal.step()
            self.f, self.g = self.g, self.f
            self.steps += 1
        wp.record_event(self.done)

    def _field(self):
        """Region and slice velocity. Density is included once wind averaging has started."""
        nx, ny, nz = (int(v) for v in self.n)
        solid = self.solid.numpy().reshape(nz, ny, nx).astype(bool)
        if self.wind and self.steps > self.spin:
            a = self.acc.numpy().reshape(nz, ny, nx, 4)
            u = a[..., 1:] / np.where(solid | (a[..., 0] == 0), 1, a[..., 0])[..., None]
            rho = a[..., 0] / (self.steps - self.spin)
        else:
            u = self.uu.numpy().reshape(nz, ny, nx, 3)
            rho = None
        return u, solid, rho

    def region(self, entry):
        c = [self.lo_mm[k] + (np.arange(self.n[k]) + 0.5) * self.dx_mm for k in range(3)]
        idx = [np.flatnonzero((a > low) & (a < low + length)) for a, low, length in
               zip(c, (entry.x, entry.y, entry.z), (entry.dx, entry.dy, entry.dz))]
        return np.ix_(*idx[::-1])

    def measure(self, u, solid):
        result = {}
        if self.thermal:
            self.temperature = self.thermal.T.numpy().reshape(solid.shape) - np.float32(273.15)
            self.matrix_C = self.thermal.Ts.numpy().reshape(solid.shape) - np.float32(273.15)
            if not np.isfinite(self.temperature).all() or not np.isfinite(self.matrix_C).all():
                raise FloatingPointError("Nonfinite temperature")
        pressure = (self.live_rho.numpy().reshape(solid.shape) - 1) * (self.ul**2 * self.build.gas.density / 3)
        for region in self.build.regions:
            sl = self.region(region)
            v = u[sl][~solid[sl]] * self.ul
            if len(v):
                result[region.name] = dict(still=float((np.linalg.norm(v, axis=1) < config.DEAD * config.REFERENCE_MS).mean()),
                                           vz=float(v[:, 2].mean()), vz_max=float(v[:, 2].max()),
                                           pressure_Pa=float(pressure[sl][~solid[sl]].mean()))
                result[region.name]["speed"] = float(np.linalg.norm(v, axis=1).mean())
                if self.thermal:
                    t = self.temperature[sl][~solid[sl]]
                    result[region.name].update(mean_C=float(t.mean()), max_C=float(t.max()))
                    material = self.matrix_C[sl][self.eps.reshape(solid.shape)[sl] < 1]
                    if material.size:
                        result[region.name].update(solid_mean_C=float(material.mean()), solid_max_C=float(material.max()))
        return result

    def results(self, regions):
        out = {}
        owner = self.owner.numpy()
        for i, e in enumerate(self.build.boxes, 1):
            values = self.matrix_C.ravel()[owner == i] if self.thermal else np.array([config.AMBIENT_C])
            out[e.name] = dict(mean_C=float(values.mean()) if values.size else None,
                               max_C=float(values.max()) if values.size else None)
        for region in self.build.regions:
            stats = regions.get(region.name, {})
            t = config.AMBIENT_C if stats else None
            out[region.name] = dict(mean_C=t, max_C=t) | stats
        return out

    def flow(self):
        """Velocity, density and the solid mask for the NPZ snapshot."""
        u, solid, rho = self._field()
        if rho is None:
            rho = self.live_rho.numpy().reshape(u.shape[:3])
        return u, rho, solid

    def save(self, path):
        """Mean (or instantaneous) velocity, density, solid mask, grid origin, cell size, steps, sim time."""
        u, rho, solid = self.flow()
        path = Path(path)
        path.parent.mkdir(exist_ok=True)
        extra = {"temperature_C": self.temperature} if self.thermal else {}
        if self.thermal:
            extra.update(solid_C=self.matrix_C, porosity=self.eps.reshape(solid.shape))
        if self.fire:
            extra["oxygen_kg_m3"] = self.thermal.O.numpy().reshape(solid.shape)
        np.savez_compressed(path, **extra, velocity=np.ascontiguousarray(u, dtype=np.float32), density=np.ascontiguousarray(rho, dtype=np.float32),
                            owner=self.owner.numpy().reshape(solid.shape), material=self.mat.numpy().reshape(solid.shape),
                            solid=solid.astype(np.uint8), origin_mm=np.asarray(self.lo_mm, dtype=np.float64), cell_mm=np.float64(self.dx_mm),
                            steps=np.int32(self.steps), sim_t=np.float64(self.steps * self.dt))
