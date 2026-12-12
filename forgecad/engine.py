"""Wind on the GPU (NVIDIA Warp): every box of the build JSON is voxelised as solid cells, and air is a D3Q19
lattice Boltzmann flow (regularised BGK + Smagorinsky LES). Uniform wind along -x, parallel to the ground:
far field and sponges on the inlet (x max), sides and top, zero-gradient outlet at x min, bounce-back floor and
bricks. Mean wind is averaged after SPIN_FT flow-through times; dead() gives the still-air share of the pit."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import warp as wp

from forgecad import config
from forgecad.model import default_part_path, load_build
from forgecad.quat import rotate

C = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1), (1, 1, 0), (-1, -1, 0), (1, -1, 0), (-1, 1, 0),
     (1, 0, 1), (-1, 0, -1), (1, 0, -1), (-1, 0, 1), (0, 1, 1), (0, -1, -1), (0, 1, -1), (0, -1, 1)]
W = [1 / 3] + [1 / 18] * 6 + [1 / 36] * 12
OPP = [C.index(tuple(-v for v in c)) for c in C]


@wp.func
def feq_in(q: int, uin: float, cx: wp.array(dtype=int), w: wp.array(dtype=float)):
    cu = float(cx[q]) * uin
    return w[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * uin * uin)


@wp.kernel
def k_voxel(n: wp.vec3i, lo: wp.vec3, dx: float, ne: int, cen: wp.array(dtype=wp.vec3), r0: wp.array(dtype=wp.vec3), r1: wp.array(dtype=wp.vec3),
            r2: wp.array(dtype=wp.vec3), half: wp.array(dtype=wp.vec3), solid: wp.array(dtype=int), vlin: wp.array(dtype=wp.vec3),
            omg: wp.array(dtype=wp.vec3), ul: float, uwall: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    p = lo + wp.vec3((float(i % n[0]) + 0.5) * dx, (float((i // n[0]) % n[1]) + 0.5) * dx, (float(i // (n[0] * n[1])) + 0.5) * dx)
    s = int(0)
    uw = wp.vec3(0.0, 0.0, 0.0)
    for e in range(ne):
        d = p - cen[e]
        h = half[e]
        if wp.abs(wp.dot(d, r0[e])) < h[0] and wp.abs(wp.dot(d, r1[e])) < h[1] and wp.abs(wp.dot(d, r2[e])) < h[2]:
            s = 1
            uw = (vlin[e] + wp.cross(omg[e], d)) / ul
    solid[i] = s
    uwall[i] = uw


@wp.kernel
def k_step(n: wp.vec3i, f: wp.array(dtype=float), g: wp.array(dtype=float), solid: wp.array(dtype=int), sfull: wp.array(dtype=float),
           spres: wp.array(dtype=float), tau0: float, cs: float, uin: float, avg: int, acc: wp.array(dtype=wp.vec4), uu: wp.array(dtype=wp.vec3),
           cx: wp.array(dtype=int), cy: wp.array(dtype=int), cz: wp.array(dtype=int), w: wp.array(dtype=float), opp: wp.array(dtype=int)):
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
    for q in range(19):
        a = x - cx[q]
        b = y - cy[q]
        c = z - cz[q]
        v = float(0.0)
        if c < 0:
            v = f[opp[q] * nn + i]
        elif a < 0:
            v = f[q * nn + i + 1]
        elif a >= n[0] or b < 0 or b >= n[1] or c >= n[2]:
            v = feq_in(q, uin, cx, w)
        else:
            j = a + n[0] * (b + n[1] * c)
            if solid[j] == 1:
                v = f[opp[q] * nn + i]
            else:
                v = f[q * nn + j]
        fl[q] = v
        rho += v
        mom += wp.vec3(float(cx[q]), float(cy[q]), float(cz[q])) * v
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
    tau = 0.5 * (tau0 + wp.sqrt(tau0 * tau0 + 18.0 * wp.sqrt(2.0) * cs * cs * pn / rho))
    om = 1.0 - 1.0 / tau
    sf = sfull[i]
    sp = spres[i]
    for q in range(19):
        ea = float(cx[q])
        eb = float(cy[q])
        ec = float(cz[q])
        f1 = 4.5 * w[q] * ((ea * ea - 1.0 / 3.0) * pxx + (eb * eb - 1.0 / 3.0) * pyy + (ec * ec - 1.0 / 3.0) * pzz + 2.0 * (ea * eb * pxy + ea * ec * pxz + eb * ec * pyz))
        v2 = fe[q] + om * f1
        v2 += sf * (feq_in(q, uin, cx, w) - v2) + sp * (fe[q] / rho - fe[q])
        g[q * nn + i] = v2
    if avg == 1:
        acc[i] = acc[i] + wp.vec4(rho, rho * u[0], rho * u[1], rho * u[2])
    uu[i] = u


@wp.kernel
def k_move(n: wp.vec3i, f: wp.array(dtype=float), g: wp.array(dtype=float), solid: wp.array(dtype=int), sfull: wp.array(dtype=float),
           spres: wp.array(dtype=float), tau0: float, cs: float, uin: float, avg: int, acc: wp.array(dtype=wp.vec4), uu: wp.array(dtype=wp.vec3),
           cx: wp.array(dtype=int), cy: wp.array(dtype=int), cz: wp.array(dtype=int), w: wp.array(dtype=float), opp: wp.array(dtype=int),
           uwall: wp.array(dtype=wp.vec3)):
    """k_step plus the Ladd term on a moving solid neighbour. Static runs keep launching k_step."""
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
    for q in range(19):
        a = x - cx[q]
        b = y - cy[q]
        c = z - cz[q]
        v = float(0.0)
        if c < 0:
            v = f[opp[q] * nn + i]
        elif a < 0:
            v = f[q * nn + i + 1]
        elif a >= n[0] or b < 0 or b >= n[1] or c >= n[2]:
            v = feq_in(q, uin, cx, w)
        else:
            j = a + n[0] * (b + n[1] * c)
            if solid[j] == 1:
                uw = uwall[j]
                v = f[opp[q] * nn + i] + 6.0 * w[q] * (float(cx[q]) * uw[0] + float(cy[q]) * uw[1] + float(cz[q]) * uw[2])
            else:
                v = f[q * nn + j]
        fl[q] = v
        rho += v
        mom += wp.vec3(float(cx[q]), float(cy[q]), float(cz[q])) * v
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
    tau = 0.5 * (tau0 + wp.sqrt(tau0 * tau0 + 18.0 * wp.sqrt(2.0) * cs * cs * pn / rho))
    om = 1.0 - 1.0 / tau
    sf = sfull[i]
    sp = spres[i]
    for q in range(19):
        ea = float(cx[q])
        eb = float(cy[q])
        ec = float(cz[q])
        f1 = 4.5 * w[q] * ((ea * ea - 1.0 / 3.0) * pxx + (eb * eb - 1.0 / 3.0) * pyy + (ec * ec - 1.0 / 3.0) * pzz + 2.0 * (ea * eb * pxy + ea * ec * pxz + eb * ec * pyz))
        v2 = fe[q] + om * f1
        v2 += sf * (feq_in(q, uin, cx, w) - v2) + sp * (fe[q] / rho - fe[q])
        g[q * nn + i] = v2
    if avg == 1:
        acc[i] = acc[i] + wp.vec4(rho, rho * u[0], rho * u[1], rho * u[2])
    uu[i] = u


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


@wp.kernel
def k_markers(n: wp.vec3i, lo: wp.vec3, dx: float, ul: float, solid: wp.array(dtype=int), uu: wp.array(dtype=wp.vec3), pos: wp.array(dtype=wp.vec3),
              age: wp.array(dtype=float), dt: float, steps: int, amax: float):
    i = wp.tid()
    if age[i] < 0.0:
        return
    p = pos[i]
    for s in range(steps):
        g = (p - lo) / dx
        if g[0] < 0.0 or g[1] < 0.0 or g[2] < 0.0 or g[0] >= float(n[0]) or g[1] >= float(n[1]) or g[2] >= float(n[2]):
            age[i] = -1.0
            return
        j = int(g[0]) + n[0] * (int(g[1]) + n[1] * int(g[2]))
        if solid[j] == 1:
            age[i] = -1.0
            return
        p = p + uu[j] * ul * dt
    pos[i] = p
    age[i] = age[i] + dt * float(steps)
    if age[i] > amax:
        age[i] = -1.0


def _pose_key(poses):
    """Millimetre positions to 0.1 mm and quaternion components to 1e-4, so a resting body does not revoxelise."""
    return tuple(tuple(round(float(v), 1) for v in p[:3]) + tuple(round(float(v), 4) for v in p[3:]) for p in poses)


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


class Wind:
    """Grid, sponges and lattice of one build; advance(steps) runs the GPU, dead() measures still air in PIT_MM."""

    def __init__(self, build_path: str, cell_mm: float = config.WIND_CELL_MM, tracers: int = config.LIVE_TRACERS):
        wp.init()
        self.device = wp.get_device(config.WARP_DEVICE)
        wp.set_device(self.device)
        self.build = load_build(build_path, default_part=default_part_path())
        b = self.build.boxes
        blo = np.array([[e.x, e.y, e.z] for e in b]).min(0)
        bhi = np.array([[e.x + e.dx, e.y + e.dy, e.z + e.dz] for e in b]).max(0)
        self.blo, self.bhi = blo, bhi
        m, s, dx = config.MARGIN_MM, config.SPONGE_MM, cell_mm
        lo = np.floor((blo - [m["down"] + s, m["side"] + s, 0]) / dx) * dx
        lo[2] = 0.0
        self.n = np.ceil((bhi + [m["up"] + s, m["side"] + s, m["top"] + s] - lo) / dx).astype(int)
        self.lo_mm, self.dx_mm, self.dx = lo, dx, dx / 1000
        self.cells = int(self.n.prod())
        self.dt = config.U_LB * self.dx / config.WIND_MS
        self.ul = self.dx / self.dt
        self.tau0 = 0.5 + 3 * config.NU_AIR * self.dt / self.dx ** 2
        self.uin = -config.U_LB
        ft = int(self.n[0] / config.U_LB)
        self.spin, self.total = int(config.SPIN_FT * ft), int((config.SPIN_FT + config.AVG_FT) * ft)
        nx, ny, nz = self.n
        Z, Y, X = np.meshgrid(*[np.arange(k, dtype=float) for k in (nz, ny, nx)], indexing="ij")
        ns = s / dx
        ramp = lambda d: config.SPONGE_MAX * np.clip(1 - d / ns, 0, 1) ** 2
        self.sfull = wp.array(np.maximum.reduce([ramp(nx - 1 - X), ramp(Y), ramp(ny - 1 - Y), ramp(nz - 1 - Z)]).ravel(), dtype=float)
        self.spres = wp.array(ramp(X).ravel(), dtype=float)
        self.cx, self.cy, self.cz = (wp.array([c[k] for c in C], dtype=int) for k in range(3))
        self.w, self.opp = wp.array(W, dtype=float), wp.array(OPP, dtype=int)
        self.solid = wp.zeros(self.cells, dtype=int)
        self.uwall = wp.zeros(self.cells, dtype=wp.vec3)
        self.vlin = np.zeros((len(self.build.boxes), 3), np.float32)
        self.omg = np.zeros((len(self.build.boxes), 3), np.float32)
        self.acc = wp.zeros(self.cells, dtype=wp.vec4)
        self.uu = wp.zeros(self.cells, dtype=wp.vec3)
        self.f = None
        self.poses = None
        self.set_geometry({})
        feq = np.array([w * (1 + 3 * c[0] * self.uin + 4.5 * (c[0] * self.uin) ** 2 - 1.5 * self.uin ** 2) for c, w in zip(C, W)], dtype=np.float32)
        f = np.repeat(feq, self.cells).reshape(19, self.cells)
        f[:, self.solid.numpy() == 1] = 0
        self.f, self.g = wp.array(f.ravel(), dtype=float), wp.array(f.ravel(), dtype=float)
        self.steps, self.cap, self.due = 0, tracers, 0.0
        self.pos, self.age = wp.zeros(tracers, dtype=wp.vec3), wp.full(tracers, -1.0, dtype=float)
        self.rng = np.random.default_rng(7)

    def set_geometry(self, positions: dict):
        """positions: entry name -> (min corner mm of the unrotated box, rotation w x y z); re-voxelises only when a pose changed."""
        for e in self.build.boxes:
            if e.name in positions:
                p = positions[e.name]
                e.x, e.y, e.z = p[:3]
                e.rotation = tuple(p[3:])
        poses = [(e.x, e.y, e.z, *e.rotation) for e in self.build.boxes]
        if self.poses is not None and _pose_key(poses) == _pose_key(self.poses):
            self.vlin.fill(0.0)
            self.omg.fill(0.0)
            return
        self._walls(self.poses, poses)
        self.poses = poses
        b = self.build.boxes
        axes = [[rotate(e.rotation, (float(k == 0), float(k == 1), float(k == 2))) for k in range(3)] for e in b]
        v3 = lambda rows: wp.array(rows, dtype=wp.vec3)
        wp.launch(k_voxel, self.cells, [wp.vec3i(*self.n), wp.vec3(*(self.lo_mm / 1000)), self.dx, len(b), v3([[c / 1000 for c in e.centre] for e in b]),
                  v3([a[0] for a in axes]), v3([a[1] for a in axes]), v3([a[2] for a in axes]), v3([[e.dx / 2000, e.dy / 2000, e.dz / 2000] for e in b]),
                  self.solid, v3(self.vlin), v3(self.omg), self.ul, self.uwall])
        new = self.solid.numpy()
        self.solid_cells = int(new.sum())
        if self.f is None:
            self.solid_prev = new.copy()
        else:
            self._refill(new)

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

    def advance(self, steps: int):
        n = wp.vec3i(*self.n)
        moving = float(np.max(np.abs(self.vlin))) > 1e-4 or float(np.max(np.abs(self.omg))) > 1e-4
        for _ in range(steps):
            args = [n, self.f, self.g, self.solid, self.sfull, self.spres, self.tau0, config.CS, self.uin, int(self.steps >= self.spin),
                    self.acc, self.uu, self.cx, self.cy, self.cz, self.w, self.opp]
            wp.launch(k_move if moving else k_step, self.cells, args + ([self.uwall] if moving else []))
            self.f, self.g = self.g, self.f
            self.steps += 1
        self._markers(steps * self.dt)
        wp.synchronize_device(self.device)

    def _markers(self, dt):
        age = self.age.numpy()
        self.due = min(self.due + config.LIVE_TRACER_PER_S * dt, float((age < 0).sum()))
        free = np.flatnonzero(age < 0)[: int(self.due)]
        if len(free):
            self.due -= len(free)
            w = config.LIVE_TRACER_WINDOW_MM
            k = len(free)
            p = np.stack([np.full(k, self.lo_mm[0] + (self.n[0] - 1) * self.dx_mm - config.SPONGE_MM),
                          self.rng.uniform(self.blo[1] - w, self.bhi[1] + w, k), self.rng.uniform(self.dx_mm, self.bhi[2] + w, k)], 1) / 1000
            pos = self.pos.numpy()
            pos[free], age[free] = p, 0.0
            self.pos, self.age = wp.array(pos, dtype=wp.vec3), wp.array(age, dtype=float)
        sub = max(1, round(dt * config.WIND_MS / (0.3 * self.dx)))
        wp.launch(k_markers, self.cap, [wp.vec3i(*self.n), wp.vec3(*(self.lo_mm / 1000)), self.dx, self.ul, self.solid, self.uu, self.pos, self.age,
                  dt / sub, sub, config.LIVE_TRACER_AGE_S])

    def markers(self) -> list:
        """(x, y, z mm, speed / free stream) per live marker."""
        age, pos = self.age.numpy(), self.pos.numpy()
        live = np.flatnonzero(age >= 0)
        u = self.uu.numpy()
        g = np.clip(((pos[live] - self.lo_mm / 1000) / self.dx).astype(int), 0, self.n - 1)
        sp = np.linalg.norm(u[g[:, 0] + self.n[0] * (g[:, 1] + self.n[1] * g[:, 2])], axis=1) / config.U_LB
        return [(*(pos[i] * 1000), s) for i, s in zip(live, sp)]

    def dead(self) -> float:
        """Share of pit air cells whose mean speed (instantaneous before averaging starts) is below DEAD x free stream."""
        nx, ny, nz = self.n
        solid = self.solid.numpy().reshape(nz, ny, nx).astype(bool)
        if self.steps > self.spin:
            a = self.acc.numpy().reshape(nz, ny, nx, 4)
            u = a[..., 1:] / np.where(solid, 1, a[..., 0])[..., None]
        else:
            u = self.uu.numpy().reshape(nz, ny, nx, 3)
        sp = np.where(solid, 0, np.linalg.norm(u, axis=-1)) / config.U_LB
        c = [self.lo_mm[k] + (np.arange(self.n[k]) + 0.5) * self.dx_mm for k in range(3)]
        idx = [np.where((c[k] > r[0]) & (c[k] < r[1]))[0] for k, r in enumerate(config.PIT_MM.values())]
        sl = np.ix_(idx[2], idx[1], idx[0])
        air = ~solid[sl]
        return float(((sp[sl] < config.DEAD) & air).sum() / air.sum())

    def flow(self):
        """Velocity field dead() uses, mean density (sum of f before averaging), and the solid mask."""
        nx, ny, nz = self.n
        solid = self.solid.numpy().reshape(nz, ny, nx).astype(bool)
        if self.steps > self.spin:
            a = self.acc.numpy().reshape(nz, ny, nx, 4)
            u = a[..., 1:] / np.where(solid, 1, a[..., 0])[..., None]
            rho = a[..., 0] / (self.steps - self.spin)
        else:
            u = self.uu.numpy().reshape(nz, ny, nx, 3)
            rho = self.f.numpy().reshape(19, self.cells).sum(0).reshape(nz, ny, nx)
        return u, rho, solid

    def save(self, path):
        """Mean (or instantaneous) velocity, density, solid mask, grid origin, cell size, steps, sim time."""
        u, rho, solid = self.flow()
        path = Path(path)
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, velocity=np.ascontiguousarray(u, dtype=np.float32), density=np.ascontiguousarray(rho, dtype=np.float32),
                            solid=solid.astype(np.uint8), origin_mm=np.asarray(self.lo_mm, dtype=np.float64), cell_mm=np.float64(self.dx_mm),
                            steps=np.int32(self.steps), sim_t=np.float64(self.steps * self.dt))
