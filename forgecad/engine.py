"""Wind on the GPU (NVIDIA Warp): every box of the build JSON is voxelised as solid cells, and air is a D3Q19
lattice Boltzmann flow (regularised BGK + Smagorinsky LES). Uniform wind along -x, parallel to the ground:
far field and sponges on the inlet (x max), sides and top, zero-gradient outlet at x min, bounce-back floor and
bricks. Mean wind is averaged after SPIN_FT flow-through times; dead() gives the still-air share of the pit."""

from __future__ import annotations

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
            r2: wp.array(dtype=wp.vec3), half: wp.array(dtype=wp.vec3), solid: wp.array(dtype=int)):
    i = wp.tid()
    p = lo + wp.vec3((float(i % n[0]) + 0.5) * dx, (float((i // n[0]) % n[1]) + 0.5) * dx, (float(i // (n[0] * n[1])) + 0.5) * dx)
    s = int(0)
    for e in range(ne):
        d = p - cen[e]
        h = half[e]
        if wp.abs(wp.dot(d, r0[e])) < h[0] and wp.abs(wp.dot(d, r1[e])) < h[1] and wp.abs(wp.dot(d, r2[e])) < h[2]:
            s = 1
    solid[i] = s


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
        self.acc = wp.zeros(self.cells, dtype=wp.vec4)
        self.uu = wp.zeros(self.cells, dtype=wp.vec3)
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
        if poses == self.poses:
            return
        self.poses = poses
        b = self.build.boxes
        axes = [[rotate(e.rotation, (float(k == 0), float(k == 1), float(k == 2))) for k in range(3)] for e in b]
        v3 = lambda rows: wp.array(rows, dtype=wp.vec3)
        wp.launch(k_voxel, self.cells, [wp.vec3i(*self.n), wp.vec3(*(self.lo_mm / 1000)), self.dx, len(b), v3([[c / 1000 for c in e.centre] for e in b]),
                  v3([a[0] for a in axes]), v3([a[1] for a in axes]), v3([a[2] for a in axes]), v3([[e.dx / 2000, e.dy / 2000, e.dz / 2000] for e in b]), self.solid])
        self.solid_cells = int(self.solid.numpy().sum())

    def advance(self, steps: int):
        n = wp.vec3i(*self.n)
        for _ in range(steps):
            wp.launch(k_step, self.cells, [n, self.f, self.g, self.solid, self.sfull, self.spres, self.tau0, config.CS, self.uin, int(self.steps >= self.spin),
                      self.acc, self.uu, self.cx, self.cy, self.cz, self.w, self.opp])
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
