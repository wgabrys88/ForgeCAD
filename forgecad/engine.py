"""GPU engine (NVIDIA Warp, CUDA). Every part of the build JSON becomes cells of one voxel grid
(air, porous coke, solid with its material). Air: D3Q19 lattice Boltzmann (Smagorinsky BGK), solids
bounce back, open faces at constant density (no gravity, so no hydrostatic error), floor is a wall,
inlet cells at the blower outlet inside the tube bore. Coke cells: Ergun drag. Heat: upwind advection
plus diffusion in air, conduction in solids, one temperature field. Fire: heat release = air mass
flow entering the coke cells x FIRE_J_PER_KG_AIR, shared by coke cells by local speed. advance(dt)
moves air, heat, fire and air markers together to the same sim time."""

from __future__ import annotations

import math

import numpy as np
import warp as wp

from forgecad import config
from forgecad.model import default_part_path, load_build, load_materials, repo_root
from forgecad.quat import rotate

AIR, POROUS, SOLID, INLET = 0, 1, 2, 3
C = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1), (1, 1, 0), (-1, -1, 0), (1, -1, 0), (-1, 1, 0),
     (1, 0, 1), (-1, 0, -1), (1, 0, -1), (-1, 0, 1), (0, 1, 1), (0, -1, -1), (0, 1, -1), (0, -1, 1)]
W = [1 / 3] + [1 / 18] * 6 + [1 / 36] * 12
OPP = [C.index(tuple(-v for v in c)) for c in C]


@wp.func
def feq(q: int, rho: float, u: wp.vec3, cx: wp.array(dtype=int), cy: wp.array(dtype=int), cz: wp.array(dtype=int), w: wp.array(dtype=float)):
    cu = float(cx[q]) * u[0] + float(cy[q]) * u[1] + float(cz[q]) * u[2]
    return w[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * wp.dot(u, u))


@wp.kernel
def k_voxel(n: wp.vec3i, lo: wp.vec3, dx: float, ne: int, kind: wp.array(dtype=int), cen: wp.array(dtype=wp.vec3), r0: wp.array(dtype=wp.vec3),
            r1: wp.array(dtype=wp.vec3), r2: wp.array(dtype=wp.vec3), half: wp.array(dtype=wp.vec3), axis: wp.array(dtype=int), ro: wp.array(dtype=float),
            ri: wp.array(dtype=float), mat: wp.array(dtype=int), nl: int, lumps: wp.array(dtype=wp.vec3), lr: float, ic: wp.vec3, i0: wp.vec3, i1: wp.vec3,
            i2: wp.vec3, ih: wp.vec3, bmat: int, bown: int, mk: wp.array(dtype=float), mrc: wp.array(dtype=float), typ: wp.array(dtype=int), k: wp.array(dtype=float),
            rc: wp.array(dtype=float), owner: wp.array(dtype=int), count: wp.array(dtype=float), f: wp.array(dtype=float), uu: wp.array(dtype=wp.vec3),
            cx: wp.array(dtype=int), cy: wp.array(dtype=int), cz: wp.array(dtype=int), w: wp.array(dtype=float)):
    i = wp.tid()
    x = i % n[0]
    y = (i // n[0]) % n[1]
    z = i // (n[0] * n[1])
    p = lo + wp.vec3((float(x) + 0.5) * dx, (float(y) + 0.5) * dx, (float(z) + 0.5) * dx)
    t = int(AIR)
    m = int(0)
    o = int(-1)
    bore = int(0)
    for e in range(ne):
        d = p - cen[e]
        l = wp.vec3(wp.dot(d, r0[e]), wp.dot(d, r1[e]), wp.dot(d, r2[e]))
        h = half[e]
        if wp.abs(l[0]) <= h[0] and wp.abs(l[1]) <= h[1] and wp.abs(l[2]) <= h[2]:
            if kind[e] == 1:
                rr = wp.dot(l, l) - l[axis[e]] * l[axis[e]]
                if rr <= ri[e] * ri[e]:
                    bore = 1
                elif rr <= ro[e] * ro[e]:
                    t = SOLID
                    m = mat[e]
                    o = e
            elif kind[e] == 2:
                if nl == 0 and t == AIR:
                    t = POROUS
                    m = mat[e]
                    o = e
            else:
                t = SOLID
                m = mat[e]
                o = e
    d = p - ic
    nozzle = wp.abs(wp.dot(d, i0)) <= ih[0] and wp.abs(wp.dot(d, i1)) <= ih[1] and wp.abs(wp.dot(d, i2)) <= ih[2]
    if bore == 1:
        t = AIR
        m = 0
        o = -1
        if nozzle:
            t = INLET
    if t == AIR:
        for j in range(nl):
            if wp.length(p - lumps[j]) <= lr:
                t = POROUS
                m = 1
                o = ne + j
    if t == AIR or t == INLET:
        m = 0
    if typ[i] == SOLID and t != SOLID:
        for q in range(19):
            f[q * n[0] * n[1] * n[2] + i] = w[q]
        uu[i] = wp.vec3(0.0, 0.0, 0.0)
    typ[i] = t
    k[i] = mk[m]
    rc[i] = mrc[m]
    owner[i] = o
    if o >= 0:
        wp.atomic_add(count, o, 1.0)


@wp.kernel
def k_lbm(n: wp.vec3i, f0: wp.array(dtype=float), f1: wp.array(dtype=float), typ: wp.array(dtype=int), uu: wp.array(dtype=wp.vec3),
          tau0: float, smag: float, umax: float, drag_lin: float, drag_quad: float, fan: float, fdir: wp.vec3, fsum: wp.array(dtype=float), cx: wp.array(dtype=int), cy: wp.array(dtype=int), cz: wp.array(dtype=int),
          w: wp.array(dtype=float), opp: wp.array(dtype=int)):
    i = wp.tid()
    t = typ[i]
    if t == SOLID:
        return
    nn = n[0] * n[1] * n[2]
    x = i % n[0]
    y = (i // n[0]) % n[1]
    z = i // (n[0] * n[1])
    up = uu[i]
    fl = wp.vector(dtype=float, length=19)
    rho = float(0.0)
    mom = wp.vec3(0.0, 0.0, 0.0)
    for q in range(19):
        sx = x - cx[q]
        sy = y - cy[q]
        sz = z - cz[q]
        v = float(0.0)
        if sz < 0:
            v = f0[opp[q] * nn + i]
        elif sx < 0 or sy < 0 or sx >= n[0] or sy >= n[1] or sz >= n[2]:
            v = feq(q, 1.0, wp.vec3(0.0, 0.0, 0.0), cx, cy, cz, w)
        else:
            j = sx + n[0] * (sy + n[1] * sz)
            if typ[j] == SOLID:
                v = f0[opp[q] * nn + i]
            else:
                v = f0[q * nn + j]
        fl[q] = v
        rho += v
        mom += wp.vec3(float(cx[q]), float(cy[q]), float(cz[q])) * v
    u = mom / rho
    sp = wp.length(u)
    if sp > umax:
        u = u * (umax / sp)
    if t == INLET:
        wp.atomic_add(fsum, 0, wp.dot(u, fdir))
        u = u + fan * fdir
        sp = wp.length(u)
        if sp > umax:
            u = u * (umax / sp)
    if t == POROUS:
        u = u / (1.0 + drag_lin + drag_quad * wp.length(u))
    pxx = float(0.0)
    pyy = float(0.0)
    pzz = float(0.0)
    pxy = float(0.0)
    pxz = float(0.0)
    pyz = float(0.0)
    for q in range(19):
        ne = fl[q] - feq(q, rho, u, cx, cy, cz, w)
        a = float(cx[q])
        b = float(cy[q])
        c = float(cz[q])
        pxx += a * a * ne
        pyy += b * b * ne
        pzz += c * c * ne
        pxy += a * b * ne
        pxz += a * c * ne
        pyz += b * c * ne
    pi = wp.sqrt(pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz))
    tau = 0.5 * (tau0 + wp.sqrt(tau0 * tau0 + smag * pi / rho))
    for q in range(19):
        e = feq(q, rho, u, cx, cy, cz, w)
        f1[q * nn + i] = fl[q] - (fl[q] - e) / tau
    uu[i] = u


@wp.kernel
def k_fire(n: wp.vec3i, typ: wp.array(dtype=int), uu: wp.array(dtype=wp.vec3), flux: float, sums: wp.array(dtype=float)):
    i = wp.tid()
    if typ[i] != POROUS:
        return
    x = i % n[0]
    y = (i // n[0]) % n[1]
    z = i // (n[0] * n[1])
    wp.atomic_add(sums, 1, wp.length(uu[i]))
    for s in range(6):
        d = wp.vec3i(0, 0, 0)
        d[s // 2] = 1 - 2 * (s % 2)
        xx = x + d[0]
        yy = y + d[1]
        zz = z + d[2]
        if xx >= 0 and yy >= 0 and zz >= 0 and xx < n[0] and yy < n[1] and zz < n[2]:
            j = xx + n[0] * (yy + n[1] * zz)
            if typ[j] == AIR or typ[j] == INLET:
                un = -wp.dot(uu[j], wp.vec3(float(d[0]), float(d[1]), float(d[2])))
                if un > 0.0:
                    wp.atomic_add(sums, 0, un * flux)


@wp.kernel
def k_heat(n: wp.vec3i, typ: wp.array(dtype=int), uu: wp.array(dtype=wp.vec3), t0: wp.array(dtype=float), t1: wp.array(dtype=float),
           k: wp.array(dtype=float), rc: wp.array(dtype=float), sums: wp.array(dtype=float), dt: float, dx: float, ul: float, rca: float,
           tamb: float, tin: float, jkg: float, tmax: float, on_fire: int, on_adv: int):
    i = wp.tid()
    if typ[i] == INLET:
        t1[i] = tin
        return
    x = i % n[0]
    y = (i // n[0]) % n[1]
    z = i // (n[0] * n[1])
    ti = t0[i]
    fluid = typ[i] != SOLID
    s = float(0.0)
    for f in range(6):
        d = wp.vec3i(0, 0, 0)
        d[f // 2] = 1 - 2 * (f % 2)
        xx = x + d[0]
        yy = y + d[1]
        zz = z + d[2]
        inside = xx >= 0 and yy >= 0 and zz >= 0 and xx < n[0] and yy < n[1] and zz < n[2]
        tj = tamb
        jf = False
        un = float(0.0)
        dv = wp.vec3(float(d[0]), float(d[1]), float(d[2]))
        if inside:
            j = xx + n[0] * (yy + n[1] * zz)
            tj = t0[j]
            jf = typ[j] != SOLID
            s += 2.0 * k[i] * k[j] / (k[i] + k[j]) * (tj - ti) / (dx * dx)
            un = 0.5 * wp.dot(uu[i] + uu[j], dv) * ul
        elif zz >= 0:
            jf = True
            un = wp.dot(uu[i], dv) * ul
        if on_adv == 1 and fluid and jf and un < 0.0:
            s -= rca * un * (tj - ti) / dx
    if on_fire == 1 and typ[i] == POROUS and sums[1] > 0.0:
        s += sums[0] * jkg * wp.length(uu[i]) / sums[1] / (dx * dx * dx)
    t1[i] = wp.min(ti + dt * s / rc[i], tmax)


@wp.kernel
def k_sum(t: wp.array(dtype=float), owner: wp.array(dtype=int), out: wp.array(dtype=float)):
    i = wp.tid()
    if owner[i] >= 0:
        wp.atomic_add(out, owner[i], t[i])
    wp.atomic_max(out, out.shape[0] - 1, t[i])


@wp.kernel
def k_markers(n: wp.vec3i, lo: wp.vec3, dx: float, ul: float, typ: wp.array(dtype=int), uu: wp.array(dtype=wp.vec3), pos: wp.array(dtype=wp.vec3),
              age: wp.array(dtype=float), dt: float, steps: int, amax: float):
    i = wp.tid()
    if age[i] < 0.0:
        return
    p = pos[i]
    for s in range(steps):
        g = (p - lo) / dx
        x = int(g[0])
        y = int(g[1])
        z = int(g[2])
        if g[0] < 0.0 or g[1] < 0.0 or g[2] < 0.0 or x >= n[0] or y >= n[1] or z >= n[2]:
            age[i] = -1.0
            return
        j = x + n[0] * (y + n[1] * z)
        if typ[j] == SOLID:
            age[i] = -1.0
            return
        p = p + uu[j] * ul * dt
    pos[i] = p
    age[i] = age[i] + dt * float(steps)
    if age[i] > amax:
        age[i] = -1.0


class Engine:
    """Voxel grid + GPU physics of one build. set_geometry() re-voxelises moved parts and lumps, advance(dt) steps everything to sim_s + dt."""

    def __init__(self, build_path: str, tracers: int = config.LIVE_TRACERS):
        wp.init()
        self.device = wp.get_device(config.WARP_DEVICE)
        wp.set_device(self.device)
        self.build = load_build(build_path, default_part=default_part_path())
        self.materials = load_materials(repo_root() / "parts")
        b, m = self.build, self.materials
        self.dx = config.CELL_MM / 1000.0
        boxes = [self._aabb(e) for e in b.boxes]
        g = config.DOMAIN_MARGIN_MM
        lo = [min(a[i][0] for a in boxes) - g[2 * i] for i in range(3)]
        hi = [max(a[i][1] for a in boxes) + g[2 * i + 1] for i in range(3)]
        self.n = [math.ceil((hi[i] - lo[i]) / config.CELL_MM) for i in range(3)]
        self.lo = [v / 1000.0 for v in lo]
        self.cells = self.n[0] * self.n[1] * self.n[2]
        blower = next(e for e in b.boxes if "blower" in e.props)
        bl = blower.props["blower"]
        self.flow = bl["flow_m3h"] / 3600.0
        air = m["air"]
        self.rho_air = config.AIR_RHO
        self.rca = self.rho_air * air["cp"]
        bed = next(e for e in b.boxes if e.part.shape == "granular_bed")
        coke = m[bed.part.material.extra.get("key", bed.part.material.name)]
        eps, dp = coke["voidage"], coke["particle_diameter_mm"] / 1000.0
        self.lump_r = config.LUMP_POROUS_SCALE * dp / 2
        names = sorted({self._key(e) for e in b.boxes if e.part.shape != "granular_bed"})
        self.mat_index = {"air": 0, "coke": 1, **{k: i + 2 for i, k in enumerate(names)}}
        mk = [air["k"], coke["k"]] + [m[k]["k"] for k in names]
        mrc = [self.rca, eps * self.rca + (1 - eps) * coke["particle_density_kg_m3"] * coke["cp"]] + [m[k]["rho"] * m[k]["cp"] for k in names]
        tube = next(e for e in b.boxes if e.part.shape == "tube")
        bore = (tube.part.extra["outer_diameter_mm"] - 2 * tube.part.extra["wall_mm"]) / 1000.0
        self.u_phys = self.flow / (math.pi / 4 * bore * bore)
        self.dt = config.LBM_U_LATTICE * self.dx / self.u_phys
        self.ul = self.dx / self.dt
        nu = air["mu"] / self.rho_air * self.dt / (self.dx * self.dx)
        self.tau0 = max(0.5 + 3 * nu, config.LBM_TAU_MIN)
        self.drag_lin = config.ON_DRAG * air["mu"] / self.rho_air * 150 * (1 - eps) ** 2 / (eps ** 3 * dp * dp) * self.dt
        self.drag_quad = config.ON_DRAG * 0.5 * 2 * 1.75 * (1 - eps) / (eps ** 3 * dp) * self.dx
        self.tamb = b.extra["ambient"]["temperature_c"] + 273.15
        self.tin = bl["temperature_c"] + 273.15
        self.blower = blower
        d = lambda dt, v=0.0: wp.full(self.cells, v, dtype=dt, device=self.device)
        self.cx, self.cy, self.cz = (wp.array([c[k] for c in C], dtype=int) for k in range(3))
        self.w, self.opp = wp.array(W, dtype=float), wp.array(OPP, dtype=int)
        self.f0 = wp.array(np.repeat(np.array(W, dtype=np.float32), self.cells), dtype=float)
        self.f1 = wp.zeros_like(self.f0)
        self.typ, self.k, self.rc, self.owner = d(int, SOLID), d(float), d(float), d(int, -1)
        self.uu = wp.zeros(self.cells, dtype=wp.vec3)
        self.t0, self.t1 = d(float, self.tamb), d(float, self.tamb)
        self.mk, self.mrc = wp.array(mk, dtype=float), wp.array(mrc, dtype=float)
        self.sums = wp.zeros(2, dtype=float)
        self.fsum = wp.zeros(1, dtype=float)
        self.fan = 0.01 * config.ON_AIR  # fan push per step (lattice velocity), tuned each frame so the bore carries the blower flow
        self.cap = tracers
        self.pos = wp.zeros(tracers, dtype=wp.vec3)
        self.age = wp.full(tracers, -1.0, dtype=float)
        self.rng = np.random.default_rng(7)
        self.due, self.sim_s, self.steps, self.q_w, self.mdot = 0.0, 0.0, 0, 0.0, 0.0
        self.nl, self.entries = 0, list(b.boxes)

    def _key(self, e):
        return e.part.material.extra.get("key", e.part.material.name)

    def _aabb(self, e):
        r = [rotate(e.rotation, (float(k == 0), float(k == 1), float(k == 2))) for k in range(3)]
        h, c = [e.dx / 2, e.dy / 2, e.dz / 2], e.centre
        ext = [sum(abs(r[k][i]) * h[k] for k in range(3)) for i in range(3)]
        return [(c[i] - ext[i], c[i] + ext[i]) for i in range(3)]

    def set_geometry(self, positions: dict, lumps: list):
        """positions: entry name -> (min corner mm of the unrotated box, rotation w x y z); lumps: lump centres (mm)."""
        for e in self.entries:
            if e.name in positions:
                p = positions[e.name]
                e.x, e.y, e.z = p[:3]
                e.rotation = tuple(p[3:])
        rows = []
        for e in self.entries:
            r = [rotate(e.rotation, (float(k == 0), float(k == 1), float(k == 2))) for k in range(3)]
            shape = e.part.shape
            kind = 1 if shape == "tube" else 2 if shape == "granular_bed" else 0
            ax = "xyz".index(e.props.get("axis", "z"))
            ro = e.part.extra.get("outer_diameter_mm", 0.0) / 2000
            ri = ro - e.part.extra.get("wall_mm", 0.0) / 1000
            ro = max(ro, ri + 1.5 * self.dx) if kind == 1 else ro  # wall at least 1.5 cells, else air leaks between cell centres (also diagonally)
            mat = 1 if kind == 2 else self.mat_index[self._key(e)]
            half = [e.dx / 2000, e.dy / 2000, e.dz / 2000]
            if kind == 1:
                half = [half[i] if i == ax else ro for i in range(3)]
            rows.append((kind, [v / 1000 for v in e.centre], *r, half, ax, ro, ri, mat))
        col = lambda i, dt: wp.array([row[i] for row in rows], dtype=dt)
        bl = self.blower
        face = bl.props["blower"]["outlet_face"]
        a = "xyz".index(face[1])
        s = -1.0 if face[0] == "-" else 1.0
        r = [rotate(bl.rotation, (float(k == 0), float(k == 1), float(k == 2))) for k in range(3)]
        h = [bl.dx / 2000, bl.dy / 2000, bl.dz / 2000]
        out = [s * v for v in r[a]]
        c = [bl.centre[i] / 1000 + out[i] * (h[a] + config.INLET_CELLS * self.dx / 2) for i in range(3)]
        ih = list(h)
        ih[a] = config.INLET_CELLS * self.dx / 2
        self.fdir = wp.vec3(*out)
        self.nl = len(lumps)
        lp = wp.array([[v / 1000 for v in p] for p in lumps] or [[0.0, 0.0, 0.0]], dtype=wp.vec3)
        self.count = wp.zeros(len(self.entries) + max(self.nl, 1), dtype=float)
        wp.launch(k_voxel, self.cells, [wp.vec3i(*self.n), wp.vec3(*self.lo), self.dx, len(rows), col(0, int), col(1, wp.vec3), col(2, wp.vec3),
                  col(3, wp.vec3), col(4, wp.vec3), col(5, wp.vec3), col(6, int), col(7, float), col(8, float), col(9, int), self.nl, lp, self.lump_r,
                  wp.vec3(*c), wp.vec3(*r[0]), wp.vec3(*r[1]), wp.vec3(*r[2]), wp.vec3(*ih), self.mat_index[self._key(bl)], self.entries.index(bl), self.mk, self.mrc, self.typ, self.k, self.rc, self.owner,
                  self.count, self.f0, self.uu, self.cx, self.cy, self.cz, self.w])
        typ = self.typ.numpy()
        self.counts = {"air": int((typ == AIR).sum()), "coke": int((typ == POROUS).sum()), "solid": int((typ == SOLID).sum()), "inlet": int((typ == INLET).sum())}
        g = (np.argwhere(typ.reshape(self.n[2], self.n[1], self.n[0]) == INLET)[:, ::-1] + 0.5) * self.dx + np.array(self.lo)
        self.inlet_pts = g

    def advance(self, dt: float):
        """Air, heat, fire and markers to sim_s + dt, all on the GPU, then sync."""
        steps = max(1, round(dt / self.dt))
        n = wp.vec3i(*self.n)
        self.fsum.zero_()
        jkg = config.FIRE_J_PER_KG_AIR
        for _ in range(steps):
            if config.ON_AIR or config.ON_DRAG:
                wp.launch(k_lbm, self.cells, [n, self.f0, self.f1, self.typ, self.uu, self.tau0, config.LBM_SMAGORINSKY, config.LBM_U_MAX, self.drag_lin, self.drag_quad,
                          self.fan, self.fdir, self.fsum, self.cx, self.cy, self.cz, self.w, self.opp])
                self.f0, self.f1 = self.f1, self.f0
            self.sums.zero_()
            if config.ON_FIRE:
                wp.launch(k_fire, self.cells, [n, self.typ, self.uu, self.rho_air * self.ul * self.dx * self.dx, self.sums])
            if config.ON_HEAT:
                wp.launch(k_heat, self.cells, [n, self.typ, self.uu, self.t0, self.t1, self.k, self.rc, self.sums, self.dt, self.dx, self.ul, self.rca,
                          self.tamb, self.tin, jkg, config.FIRE_TMAX_C + 273.15, int(config.ON_FIRE), int(config.ON_AIR)])
                self.t0, self.t1 = self.t1, self.t0
        self._markers(steps * self.dt)
        mean = float(self.fsum.numpy()[0]) / max(1, self.counts["inlet"] * steps)
        self.fan = self.fan * min(max(config.LBM_U_LATTICE / mean, 0.5), 2.0) if mean > 0 else self.fan * 2.0
        self.fan = min(self.fan, config.FAN_MAX) * config.ON_AIR
        self.fsum.zero_()
        self.inlet_speed = mean * self.ul
        wp.synchronize_device(self.device)
        self.steps += steps
        self.sim_s += steps * self.dt
        self.mdot = float(self.sums.numpy()[0])
        self.q_w = self.mdot * jkg if config.ON_FIRE else 0.0

    def _markers(self, dt):
        age = self.age.numpy()
        self.due = min(self.due + self.flow * 1000.0 * dt * config.LIVE_TRACER_PER_L * config.ON_AIR, float((age < 0).sum()))
        free = np.flatnonzero(age < 0)[: int(self.due)]
        if len(free) and len(self.inlet_pts):
            self.due -= len(free)
            pos = self.pos.numpy()
            pos[free] = self.inlet_pts[self.rng.integers(0, len(self.inlet_pts), len(free))] + self.rng.uniform(-0.5, 0.5, (len(free), 3)) * self.dx
            age[free] = 0.0
            self.pos, self.age = wp.array(pos, dtype=wp.vec3), wp.array(age, dtype=float)
        sub = max(1, round(dt / (0.3 * self.dx / self.u_phys)))
        wp.launch(k_markers, self.cap, [wp.vec3i(*self.n), wp.vec3(*self.lo), self.dx, self.ul, self.typ, self.uu, self.pos, self.age, dt / sub, sub, config.LIVE_TRACER_AGE_S])

    def result(self) -> dict:
        """Mean T (C) per entry and lump, live markers (x y z mm, T C), fire and flow numbers."""
        ne = len(self.entries)
        s = wp.zeros(ne + max(self.nl, 1) + 1, dtype=float)
        wp.launch(k_sum, self.cells, [self.t0, self.owner, s])
        tot, cnt = s.numpy(), self.count.numpy()
        mean = [tot[i] / cnt[i] - 273.15 if cnt[i] else None for i in range(len(cnt))]
        age, pos = self.age.numpy(), self.pos.numpy()
        live = np.flatnonzero(age >= 0)
        t = self.t0.numpy()
        g = np.clip(((pos[live] - np.array(self.lo)) / self.dx).astype(int), 0, np.array(self.n) - 1)
        mt = t[g[:, 0] + self.n[0] * (g[:, 1] + self.n[1] * g[:, 2])] - 273.15 if len(live) else []
        return {"entries": {e.name: round(mean[i], 1) for i, e in enumerate(self.entries) if mean[i] is not None},
                "lumps": [round(mean[ne + j], 1) if mean[ne + j] is not None else 20.0 for j in range(self.nl)],
                "markers": [(*(pos[i] * 1000), mt[k]) for k, i in enumerate(live)], "t_max_c": round(float(tot[-1]) - 273.15, 1),
                "sim_s": self.sim_s, "steps": self.steps, "q_w": self.q_w, "pipe_kg_h": self.inlet_speed * self.rho_air * self.counts["inlet"] / config.INLET_CELLS * self.dx * self.dx * 3600, "mdot_kg_h": self.mdot * 3600, "cells": self.counts}
