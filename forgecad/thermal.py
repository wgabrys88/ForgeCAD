"""Conservative face fluxes in SI. Stored energy and oxygen are per unit bulk volume."""
import numpy as np
import warp as wp

from forgecad import config


@wp.kernel
def properties(eps: wp.array(dtype=float), mat: wp.array(dtype=int), bins: wp.array(dtype=float), table: wp.array2d(dtype=wp.vec2),
               gas: wp.vec4, ambient: float, E: wp.array(dtype=wp.float64), H: wp.array(dtype=wp.float64),
               T: wp.array(dtype=float), K: wp.array(dtype=float), Ts: wp.array(dtype=float), Ks: wp.array(dtype=float),
               fire: int, oxygen: wp.array(dtype=wp.float64), O: wp.array(dtype=float),
               gas_bin: float, gas_temps: wp.array(dtype=float), enthalpy: wp.array(dtype=float)):
    i = wp.tid()
    p = eps[i]
    t = float(0.0)
    k = float(0.0)
    if p > 0.0:
        x = float(E[i]) / (gas_bin * p)
        j = wp.clamp(int(x), 0, gas_temps.shape[0] - 2)
        t = wp.lerp(gas_temps[j], gas_temps[j + 1], x - float(j))
        enthalpy[i] = float(E[i]) / p
        r = t / gas[2]
        k = gas[1] * r * wp.sqrt(r) * (gas[2] + gas[3]) / (t + gas[3])
        if fire:
            O[i] = float(oxygen[i]) / p
    if p < 1.0:
        m = mat[i]
        x = float(H[i]) / ((1.0 - p) * bins[m])
        j = wp.clamp(int(x), 0, table.shape[1] - 2)
        tk = wp.lerp(table[m, j], table[m, j + 1], x - float(j))
        Ts[i] = tk[0]
        Ks[i] = tk[1]
        if p == 0.0:
            t = tk[0]
            k = tk[1]
    else:
        Ts[i] = t
    T[i] = t
    K[i] = k


@wp.func
def face(k: float, l: float):
    return 2.0 * k * l / (k + l)


@wp.kernel
def transport(n: wp.vec3i, dx: float, dt: float, capacity: float, ambient: float, ul: float,
              u: wp.array(dtype=wp.vec3), mat: wp.array(dtype=int), eps: wp.array(dtype=float),
              T: wp.array(dtype=float), K: wp.array(dtype=float), Ts: wp.array(dtype=float), Ks: wp.array(dtype=float),
              E: wp.array(dtype=wp.float64), H: wp.array(dtype=wp.float64), adv: wp.array(dtype=wp.vec4),
              fluid: wp.vec4, nu: wp.vec3, bed: wp.array(dtype=wp.vec2), reaction: wp.array(dtype=wp.vec3),
              fire: int, chem: wp.vec3, inlet: wp.array(dtype=float), oxygen: wp.array(dtype=wp.float64),
              O: wp.array(dtype=float), totals: wp.array(dtype=wp.vec4)):
    i = wp.tid()
    coords = wp.vec3i(i % n[0], (i // n[0]) % n[1], i // (n[0] * n[1]))
    stride = wp.vec3i(1, n[0], n[0] * n[1])
    p = eps[i]
    q = float(0.0)
    qs = float(0.0)
    flow = float(0.0)
    balance = wp.vec4(0.0)
    for f in range(6):
        a = f // 2
        s = 2 * (f % 2) - 1
        b = coords[a] + s
        if b >= 0 and b < n[a]:
            j = i + s * stride[a]
            r = eps[j]
            if p < 1.0 and r < 1.0:
                qs += (1.0 - wp.max(p, r)) * face(Ks[i], Ks[j]) * (Ts[j] - Ts[i]) / dx
            if p > 0.0 and r > 0.0:
                q += wp.min(p, r) * face(K[i], K[j]) * (T[j] - T[i]) / dx
                if fire:
                    flow += wp.min(p, r) * chem[2] * (O[j] - O[i]) / dx
            elif p > 0.0 or r > 0.0:
                exchange = wp.max(p, r) * face(K[i], K[j]) * (T[j] - T[i]) / dx
                if p == 0.0:
                    qs += exchange
                else:
                    q += exchange

        gas_delta = q * dt / dx + adv[i][0]
    solid_delta = qs * dt / dx
    if p > 0.0 and p < 1.0:
        # Wakao packed-bed heat transfer, particle area per bulk volume = 6(1-epsilon)/diameter.
        diameter = bed[mat[i]][0]
        ratio = T[i] / fluid[2]
        mu = fluid[1] * ratio * wp.sqrt(ratio) * (fluid[2] + fluid[3]) / (T[i] + fluid[3])
        re = fluid[0] * ambient / T[i] * wp.length(u[i]) * ul * diameter / mu
        pr = mu * capacity / (K[i] * fluid[0])
        h = (nu[0] + nu[1] * wp.pow(re, nu[2]) * wp.pow(pr, 1.0 / 3.0)) * K[i] / diameter
        transfer = dt * h * (Ts[i] - T[i]) * 6.0 * (1.0 - p) / diameter
        gas_delta += transfer
        solid_delta -= transfer
    if fire and p > 0.0:
        balance[0] = adv[i][2] * chem[0]
        balance[1] = adv[i][3] * O[i]
        balance[3] = chem[0] * dt * inlet[i] / (dx * dx * dx)
        left = oxygen[i] + wp.float64(flow * dt / dx + adv[i][1] + balance[0] - balance[1] + balance[3])
        if p < 1.0 and reaction[mat[i]][2] > 0.0:
            params = reaction[mat[i]]
            rate = params[2] * wp.clamp((Ts[i] - params[0]) / (params[1] - params[0]), 0.0, 1.0)
            available = bed[mat[i]][1] * (1.0 - p) - totals[i][2]
            balance[2] = wp.min(wp.max(available, 0.0), float(left) * (1.0 - wp.exp(-rate * dt)))
            solid_delta += balance[2] * chem[1]
        oxygen[i] = left - wp.float64(balance[2])
        if wp.dot(balance, balance) > 0.0:
            totals[i] = totals[i] + balance
    if p > 0.0:
        E[i] = E[i] + wp.float64(gas_delta)
    if p < 1.0:
        H[i] = H[i] + wp.float64(solid_delta)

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
        curve = g.get("cp_curve", [[config.AMBIENT_C, g["cp"]]])
        temps_c = np.linspace(config.AMBIENT_C, max(curve[-1][0], config.AMBIENT_C + 1), config.ENTHALPY_BINS)
        cpv = np.interp(temps_c, *zip(*curve)) * self.rho
        vol = np.r_[0, np.cumsum((cpv[1:] + cpv[:-1]) * np.diff(temps_c) * 0.5)]
        self.gas_bin = float(vol[-1] / (config.ENTHALPY_BINS - 1))
        self.gas_kelvin = np.interp(np.linspace(0, vol[-1], config.ENTHALPY_BINS), vol, temps_c) + 273.15
        self.gas_temps = wp.array(self.gas_kelvin.astype(np.float32), dtype=float)
        bins, table = enthalpy_table(e.build, config.AMBIENT_C)
        self.bins, self.table = wp.array(bins, dtype=float), wp.array(table, dtype=wp.vec2)
        self.owner = e.owner.numpy()
        energy = np.zeros(e.cells)
        gas_energy = np.zeros(e.cells)
        porosity = e.porosity.numpy()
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
                mask = cells[np.all((pos >= low) & (pos < low + span), axis=1)]
                initialize(mask, zone["initial_C"])
                gas_energy[mask] = porosity[mask] * self._gas_joules(zone["initial_C"])
        self.E = wp.array(gas_energy, dtype=wp.float64)
        self.H = wp.array(energy * (1.0 - e.porosity.numpy()), dtype=wp.float64)
        self.T, self.K, self.Ts, self.Ks, self.outlet = (wp.zeros(e.cells, dtype=float) for _ in range(5))
        self.adv = wp.zeros(e.cells, dtype=wp.vec4)
        self.fluid = wp.vec4(self.rho, g["mu0"], g["T0_K"], g["S_mu"])
        self.chem = wp.vec3(self.rho * g["oxygen"], g["J_kg_O2"], g["diffusivity"])
        self.nu = wp.vec3(*config.BED_NU)
        bed, reaction = np.zeros((len(bins), 2)), np.zeros((len(bins), 3))
        for m in e.build.materials.values():
            d = m.raw
            if "diameter" in d:
                bed[m.id] = d["diameter"], m.density * d.get("LHV", 0) / self.chem[1]
            if "rate" in d:
                reaction[m.id] = d["ignition_C"] + 273.15, d["hot_C"] + 273.15, d["rate"]
        self.bed = wp.array(bed, dtype=wp.vec2)
        self.reaction = wp.array(reaction, dtype=wp.vec3)
        self.fuel = np.divide([m.density for m in e.build.materials.values()], bed[:, 1],
                              out=np.zeros(len(bins)), where=bed[:, 1] > 0)
        oxygen = e.porosity.numpy() * self.chem[0] if e.fire else np.empty(0)
        self.oxygen = wp.array(oxygen, dtype=wp.float64)
        self.O = wp.zeros(len(oxygen), dtype=float)
        self.totals = wp.zeros(len(oxygen), dtype=wp.vec4)
        self.initial_O = oxygen.sum(dtype=float) * e.dx**3
        self.initial = self.H.numpy().sum() * e.dx**3
        self.initial_E = float(gas_energy.sum()) * e.dx**3
        self.remapped = self.remapped_O = self.last_burn = self.last_fuel = self.last_t = 0.0
        self.power = self.use = 0.0
        self.properties()

    def _gas_joules(self, celsius):
        value = celsius + 273.15
        temps = self.gas_kelvin
        j = int(np.clip(np.searchsorted(temps, value) - 1, 0, len(temps) - 2))
        span = temps[j + 1] - temps[j]
        frac = 0.0 if span == 0 else (value - temps[j]) / span
        return self.gas_bin * (j + frac)

    def properties(self):
        e = self.e
        wp.launch(properties, e.cells, [e.porosity, e.mat, self.bins, self.table, self.gas, self.t0, self.E,
                                       self.H, self.T, self.K, self.Ts, self.Ks, int(e.fire), self.oxygen, self.O,
                                       self.gas_bin, self.gas_temps, e.enthalpy])

    def step(self):
        e = self.e
        wp.launch(transport, e.cells, [wp.vec3i(*e.n), e.dx, e.dt, self.gas[0], self.t0, e.ul,
                                      e.uu, e.mat, e.porosity, self.T, self.K, self.Ts, self.Ks,
                                      self.E, self.H, self.adv, self.fluid, self.nu, self.bed, self.reaction,
                                      int(e.fire), self.chem, e.inlet, self.oxygen, self.O, self.totals])
        self.properties()

    def remap(self):
        """Carry the moving body's mean specific enthalpy. Newly uncovered air starts at ambient."""
        e = self.e
        owner = e.owner.numpy()
        energy, gas = self.H.numpy(), self.E.numpy()
        moved = owner != self.owner
        new = energy.copy()
        new[moved] = 0.0
        for idx in np.unique(owner[moved]):
            if idx:
                old = energy[self.owner == idx]
                new[owner == idx] = old.mean() if len(old) else 0.0
        self.remapped += ((new - energy).sum() - gas[moved].sum()) * e.dx**3
        gas[moved] = 0.0
        self.owner = owner
        self.H.assign(new)
        self.E.assign(gas)
        if e.fire:
            oxygen = self.oxygen.numpy()
            fresh = e.porosity.numpy()[moved] * self.chem[0]
            self.remapped_O += (fresh - oxygen[moved]).sum() * e.dx**3
            oxygen[moved] = fresh
            self.oxygen.assign(oxygen)
        self.properties()

    def report(self):
        e = self.e
        vol = e.dx**3
        gas = self.E.numpy().sum() * vol - self.initial_E
        solid = self.H.numpy().sum() * vol - self.initial
        out = self.outlet.numpy().sum(dtype=float) * vol
        report = dict(gas_J=gas, solid_J=solid, out_J=out, remap_J=self.remapped, initial_J=self.initial)
        burn = 0.0
        if e.fire:
            balance = self.totals.numpy()
            air, vent, used, blower = balance.sum(axis=0, dtype=float) * vol
            delta = self.oxygen.numpy().sum() * vol - self.initial_O
            err = air + blower - vent - used + self.remapped_O - delta
            burn = used * self.chem[1]
            fuel = np.dot(np.bincount(e.mat.numpy(), weights=balance[:, 2], minlength=len(self.fuel)), self.fuel) * vol
            t = e.steps * e.dt
            if t > self.last_t:
                self.power = (burn - self.last_burn) / (t - self.last_t)
                self.use = (fuel - self.last_fuel) * 3600 / (t - self.last_t)
                self.last_t, self.last_burn, self.last_fuel = t, burn, fuel
            report.update(Q_W=self.power, fuel_kg_h=self.use, burn_J=burn, fuel_kg=fuel, O2_burn_kg=used,
                          ambient_O2_kg=air, blower_O2_kg=blower, O2_in_kg=air + blower, O2_out_kg=vent,
                          O2_delta_kg=delta, O2_error_kg=err, O2_pct=100 * abs(err) / used if used else 0.0)
        error = gas + solid + out - self.remapped - burn
        return dict(report, error_J=error, energy_pct=100 * abs(error) / burn if burn else 0.0)
