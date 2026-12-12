"""Conservative face fluxes in SI. Stored energy is sensible enthalpy per bulk volume."""
import numpy as np
import warp as wp

from forgecad import config


@wp.func
def solid_properties(m: int, energy: float, bins: wp.array(dtype=float), table: wp.array2d(dtype=wp.vec2)):
    x = energy / bins[m]
    j = wp.clamp(int(x), 0, table.shape[1] - 2)
    return wp.lerp(table[m, j], table[m, j + 1], x - float(j))


@wp.kernel
def properties(solid: wp.array(dtype=int), mat: wp.array(dtype=int), bins: wp.array(dtype=float), table: wp.array2d(dtype=wp.vec2),
               gas: wp.vec4, ambient: float, E: wp.array(dtype=wp.float64), T: wp.array(dtype=float), K: wp.array(dtype=float)):
    i = wp.tid()
    if solid[i] == 1:
        tk = solid_properties(mat[i], float(E[i]), bins, table)
        T[i] = tk[0]
        K[i] = tk[1]
    else:
        t = ambient + float(E[i]) / gas[0]
        r = t / gas[2]
        T[i] = t
        K[i] = gas[1] * r * wp.sqrt(r) * (gas[2] + gas[3]) / (t + gas[3])


@wp.func
def face(k: float, l: float):
    return 2.0 * k * l / (k + l)


@wp.kernel
def transport(n: wp.vec3i, dx: float, dt: float, capacity: float, ambient: float, ul: float,
              u: wp.array(dtype=wp.vec3), solid: wp.array(dtype=int), T: wp.array(dtype=float), K: wp.array(dtype=float),
              E: wp.array(dtype=wp.float64), outlet: wp.array(dtype=float)):
    i = wp.tid()
    coords = wp.vec3i(i % n[0], (i // n[0]) % n[1], i // (n[0] * n[1]))
    stride = wp.vec3i(1, n[0], n[0] * n[1])
    q = float(0.0)
    for f in range(6):
        a = f // 2
        s = 2 * (f % 2) - 1
        p = coords[a] + s
        if p >= 0 and p < n[a]:
            j = i + s * stride[a]
            q += face(K[i], K[j]) * (T[j] - T[i]) / dx
            if solid[i] == 0 and solid[j] == 0:
                v = float(s) * 0.5 * ul * (u[i][a] + u[j][a])
                q -= capacity * v * (wp.where(v > 0.0, T[i], T[j]) - ambient)
        elif solid[i] == 0 and not (a == 2 and p < 0):
            flux = wp.max(0.0, float(s) * ul * u[i][a]) * capacity * (T[i] - ambient)
            q -= flux
            outlet[i] += dt * flux / dx
    E[i] = E[i] + wp.float64(dt * q / dx)


def enthalpy_table(build, ambient):
    """Tabulate T and k versus integrated volumetric heat capacity at equal energy increments."""
    count = config.ENTHALPY_BINS
    bins = np.ones(len(build.materials))
    table = np.zeros((len(bins), count, 2))
    for m in build.materials.values():
        if m is build.gas:
            continue
        d = m.raw
        cp, k = (d.get(key + "_curve", [[ambient, d[key]]]) for key in ("cp", "k"))
        end = max(cp[-1][0], k[-1][0]) if len(cp) + len(k) > 2 else ambient + count - 1
        t = np.linspace(ambient, end, count)
        c = np.interp(t, *zip(*cp)) * m.density
        energy = np.r_[0, np.cumsum((c[1:] + c[:-1]) * np.diff(t) * 0.5)]
        bins[m.id] = energy[-1] / (count - 1)
        temps = np.interp(np.linspace(0, energy[-1], count), energy, t)
        table[m.id, :, 0] = temps + 273.15
        table[m.id, :, 1] = np.interp(temps, *zip(*k))
    return bins, table


class Thermal:
    def __init__(self, engine):
        e = self.e = engine
        g = e.build.gas.raw
        self.t0 = config.AMBIENT_C + 273.15
        self.rho = g["pressure"] / (g["R"] * self.t0)
        self.gas = wp.vec4(self.rho * g["cp"], g["k0"], g["T0_K"], g["S_k"])
        bins, table = enthalpy_table(e.build, config.AMBIENT_C)
        self.bins, self.table = wp.array(bins, dtype=float), wp.array(table, dtype=wp.vec2)
        self.owner = e.owner.numpy()
        energy = np.zeros(e.cells)
        for idx, obj in enumerate(e.build.boxes, 1):
            m = obj.part.material.id
            def initialize(cells, celsius):
                temperatures = table[m, :, 0]
                value = celsius + 273.15
                j = np.clip(np.searchsorted(temperatures, value) - 1, 0, len(temperatures) - 2)
                energy[cells] = bins[m] * (j + (value - temperatures[j]) / (temperatures[j + 1] - temperatures[j]))
            cells = np.flatnonzero(self.owner == idx)
            if obj.initial_C is not None:
                initialize(cells, obj.initial_C)
            for zone in obj.raw.get("zones", []):
                pos = (np.array(np.unravel_index(cells, e.n[::-1])).T[:, ::-1] + 0.5) * e.dx_mm + e.lo_mm
                low, span = (np.array([zone[p + a] for a in "xyz"]) for p in ("", "d"))
                initialize(cells[np.all((pos >= low) & (pos < low + span), axis=1)], zone["initial_C"])
        self.E = wp.array(energy, dtype=wp.float64)
        self.T, self.K, self.outlet = (wp.zeros(e.cells, dtype=float) for _ in range(3))
        self.Ts = self.T
        self.initial = self.E.numpy().sum(dtype=float) * e.dx**3
        self.remapped = 0.0
        self.properties()

    def properties(self):
        e = self.e
        wp.launch(properties, e.cells, [e.solid, e.mat, self.bins, self.table, self.gas, self.t0, self.E, self.T, self.K])

    def step(self):
        e = self.e
        wp.launch(transport, e.cells, [wp.vec3i(*e.n), e.dx, e.dt, self.gas[0], self.t0, e.ul,
                                      e.uu, e.solid, self.T, self.K, self.E, self.outlet])
        self.properties()

    def remap(self):
        """Carry the moving body's mean specific enthalpy. Newly uncovered air starts at ambient."""
        e = self.e
        owner = e.owner.numpy()
        energy = self.E.numpy()
        moved = owner != self.owner
        new = energy.copy()
        new[moved] = 0.0
        for idx in np.unique(owner[moved]):
            if idx:
                old = energy[self.owner == idx]
                new[owner == idx] = old.mean() if len(old) else 0.0
        self.remapped += (new - energy).sum(dtype=float) * e.dx**3
        self.owner = owner
        self.E.assign(new)
        self.properties()

    def report(self):
        vol = self.e.dx**3
        energy = self.E.numpy()
        gas = energy[self.e.solid.numpy() == 0].sum(dtype=float) * vol
        total = energy.sum(dtype=float) * vol - self.initial
        out = self.outlet.numpy().sum(dtype=float) * vol
        return dict(gas_J=gas, solid_J=total - gas, out_J=out, remap_J=self.remapped, initial_J=self.initial,
                    error_J=total + out - self.remapped)
