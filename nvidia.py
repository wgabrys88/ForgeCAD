"""NVIDIA field. CUDA only. This file does not run on Iris Xe."""

import shutil
from pathlib import Path

import numpy as np
import warp as wp

wp.config.kernel_cache_dir = str(Path(__file__).resolve().parent / ".warp-cache")

STRIDE = 9


@wp.func
def address(p: wp.vec3i, n: wp.vec3i) -> int:
    if p[0] < 0 or p[1] < 0 or p[2] < 0 or p[0] >= n[0] or p[1] >= n[1] or p[2] >= n[2]:
        return -1
    return p[0] + n[0] * (p[1] + n[1] * p[2])


@wp.func
def coord(i: int, n: wp.vec3i) -> wp.vec3i:
    return wp.vec3i(i % n[0], (i // n[0]) % n[1], i // (n[0] * n[1]))


@wp.func
def at(state: wp.array(dtype=float), i: int, c: int) -> float:
    return state[i * STRIDE + c]


@wp.func
def lane(packed: wp.vec4, m: int) -> float:
    if m == 1:
        return packed[1]
    if m == 2:
        return packed[2]
    return packed[3]


@wp.func
def harmonic(a: float, b: float) -> float:
    return 2.0 * a * b / (a + b)


@wp.func
def component(v: wp.vec3, axis: int) -> float:
    if axis == 0:
        return v[0]
    if axis == 1:
        return v[1]
    return v[2]


@wp.func
def shift(p: wp.vec3i, axis: int, step: int) -> wp.vec3i:
    if axis == 0:
        return wp.vec3i(p[0] + step, p[1], p[2])
    if axis == 1:
        return wp.vec3i(p[0], p[1] + step, p[2])
    return wp.vec3i(p[0], p[1], p[2] + step)


@wp.func
def direction(axis: int, sign: float) -> wp.vec3:
    if axis == 0:
        return wp.vec3(sign, 0.0, 0.0)
    if axis == 1:
        return wp.vec3(0.0, sign, 0.0)
    return wp.vec3(0.0, 0.0, sign)


@wp.func
def burned_mass(i: int, m: int, n: wp.vec3i, dt: float, dx: float, stoich: float,
                heating: wp.vec4, state: wp.array(dtype=float), kind: wp.array(dtype=float)) -> float:
    heatv = lane(heating, m)
    if heatv < 0.0:
        return 0.0
    fuel = at(state, i, 7)
    if fuel <= 0.0:
        return 0.0
    burned = float(0.0)
    p = coord(i, n)
    for f in range(6):
        axis = f >> 1
        sign = float(-1 if (f & 1) == 0 else 1)
        j = address(shift(p, axis, -1 if sign < 0.0 else 1), n)
        if j >= 0 and kind[j] < 0.5:
            vj = wp.vec3(at(state, j, 0), at(state, j, 1), at(state, j, 2))
            toward = wp.max(0.0, -wp.dot(vj, direction(axis, sign)))
            incoming = at(state, j, 8) * toward * dt / dx
            burned += wp.min(fuel / 6.0, incoming / stoich)
    return burned


@wp.kernel
def integrate(n: wp.vec3i, dx: float, dt: float, gravity: float, sigma: float,
         rho_air: float, cp_air: float, k_air: float, tamb: float,
         wind: wp.vec3, t_ground: float, vapor_ground: float, oxygen: float, stoich: float,
         rho: wp.vec4, cp: wp.vec4, conduct: wp.vec4, heating: wp.vec4,
         state: wp.array(dtype=float), nxt: wp.array(dtype=float),
         kind: wp.array(dtype=float), radiation: wp.array(dtype=float)):
    i = wp.tid()
    m = int(kind[i] + 0.5)
    p = coord(i, n)
    base = i * STRIDE
    if m == 4:
        nxt[base] = 0.0
        nxt[base + 1] = 0.0
        nxt[base + 2] = 0.0
        nxt[base + 3] = t_ground
        nxt[base + 4] = t_ground
        nxt[base + 5] = vapor_ground
        nxt[base + 6] = 0.0
        nxt[base + 7] = 0.0
        nxt[base + 8] = 0.0
        radiation[i] = sigma * (t_ground * t_ground * t_ground * t_ground - tamb * tamb * tamb * tamb)
        return
    if m == 0:
        vel = wp.vec3(at(state, i, 0), at(state, i, 1), at(state, i, 2))
        tg = at(state, i, 3)
        vapor = at(state, i, 5)
        soot = at(state, i, 6)
        o2 = at(state, i, 8)
        for axis in range(3):
            delta = component(vel, axis) * dt / dx
            if delta != 0.0:
                step_i = -1
                if delta < 0.0:
                    step_i = 1
                use = wp.min(wp.abs(delta), 1.0)
                j = address(shift(p, axis, step_i), n)
                donor_v = vel
                donor_t = tg
                donor_q = vapor
                donor_s = soot
                donor_o = o2
                if j < 0:
                    donor_v = wind
                    donor_t = tamb
                    donor_q = 0.0
                    donor_s = 0.0
                    donor_o = oxygen
                elif kind[j] > 0.5:
                    donor_v = wp.vec3(0.0, 0.0, 0.0)
                else:
                    donor_v = wp.vec3(at(state, j, 0), at(state, j, 1), at(state, j, 2))
                    donor_t = at(state, j, 3)
                    donor_q = at(state, j, 5)
                    donor_s = at(state, j, 6)
                    donor_o = at(state, j, 8)
                vel = wp.lerp(vel, donor_v, use)
                tg = wp.lerp(tg, donor_t, use)
                vapor = wp.lerp(vapor, donor_q, use)
                soot = wp.lerp(soot, donor_s, use)
                o2 = wp.lerp(o2, donor_o, use)
        told = at(state, i, 3)
        qold = at(state, i, 5)
        vel = wp.vec3(vel[0], vel[1], vel[2] + dt * gravity * (1.0 - tamb / told))
        qsum = float(0.0)
        vsum = float(0.0)
        o2_loss = float(0.0)
        alpha = k_air / (rho_air * cp_air)
        self_v = wp.vec3(at(state, i, 0), at(state, i, 1), at(state, i, 2))
        for f in range(6):
            axis = f >> 1
            sign = float(-1 if (f & 1) == 0 else 1)
            j = address(shift(p, axis, -1 if sign < 0.0 else 1), n)
            if j >= 0:
                mj = int(kind[j] + 0.5)
                if mj == 4:
                    qsum += k_air * (t_ground - told) / dx
                    vsum += alpha * (vapor_ground - qold) / (dx * dx)
                elif mj == 0:
                    qsum += k_air * (at(state, j, 3) - told) / dx
                    vsum += alpha * (at(state, j, 5) - qold) / (dx * dx)
                else:
                    ks = lane(conduct, mj)
                    qsum += harmonic(k_air, ks) * (at(state, j, 4) - told) / dx
                    if mj == 3:
                        toward = wp.max(0.0, wp.dot(self_v, direction(axis, sign)))
                        incoming = at(state, i, 8) * toward * dt / dx
                        face = wp.min(at(state, j, 7) / 6.0, incoming / stoich)
                        o2_loss += face * stoich
        tg += qsum * dt / (rho_air * cp_air * dx)
        vapor += vsum * dt
        o2 -= o2_loss
        nxt[base] = vel[0]
        nxt[base + 1] = vel[1]
        nxt[base + 2] = vel[2]
        nxt[base + 3] = tg
        nxt[base + 4] = tg
        nxt[base + 5] = vapor
        nxt[base + 6] = soot
        nxt[base + 7] = 0.0
        nxt[base + 8] = o2
        radiation[i] = sigma * (tg * tg * tg * tg - tamb * tamb * tamb * tamb)
        return
    ks = lane(conduct, m)
    body_rho = lane(rho, m)
    body_cp = lane(cp, m)
    told = at(state, i, 4)
    qsum = float(0.0)
    for f in range(6):
        axis = f >> 1
        sign = float(-1 if (f & 1) == 0 else 1)
        j = address(shift(p, axis, -1 if sign < 0.0 else 1), n)
        if j >= 0:
            mj = int(kind[j] + 0.5)
            if mj == 4:
                qsum += ks * (t_ground - told) / dx
            elif mj == 0:
                qsum += harmonic(ks, k_air) * (at(state, j, 3) - told) / dx
            else:
                qsum += harmonic(ks, lane(conduct, mj)) * (at(state, j, 4) - told) / dx
    burned = burned_mass(i, m, n, dt, dx, stoich, heating, state, kind)
    ts = told + qsum * dt / (body_rho * body_cp * dx)
    if burned > 0.0:
        ts += burned * lane(heating, m) / (body_rho * body_cp)
    nxt[base] = 0.0
    nxt[base + 1] = 0.0
    nxt[base + 2] = 0.0
    nxt[base + 3] = ts
    nxt[base + 4] = ts
    nxt[base + 5] = 0.0
    nxt[base + 6] = 0.0
    nxt[base + 7] = at(state, i, 7) - burned
    nxt[base + 8] = 0.0
    radiation[i] = sigma * (ts * ts * ts * ts - tamb * tamb * tamb * tamb)


class Field:
    def __init__(self, shape, dx, dt, state, kind, const, rho, cp, conduct, heating):
        if shutil.which("nvidia-smi") is None:
            raise RuntimeError("NVIDIA CUDA is required and nvidia-smi is missing")
        wp.init()
        wp.set_device("cuda:0")
        self.count = int(state.shape[0])
        self.n = wp.vec3i(*[int(v) for v in shape])
        self.dx = float(dx)
        self.dt = float(dt)
        self.const = const
        self.rho = wp.vec4(*[float(v) for v in rho])
        self.cp = wp.vec4(*[float(v) for v in cp])
        self.conduct = wp.vec4(*[float(v) for v in conduct])
        self.heating = wp.vec4(*[float(v) for v in heating])
        self.state = wp.array(np.ascontiguousarray(state, np.float32).ravel(), dtype=float, device="cuda:0")
        self.nxt = wp.zeros(state.size, dtype=float, device="cuda:0")
        self.kind = wp.array(np.ascontiguousarray(kind, np.float32).ravel(), dtype=float, device="cuda:0")
        self.radiation = wp.zeros(self.count, dtype=float, device="cuda:0")
        print(f"NVIDIA field {int(shape[0])}x{int(shape[1])}x{int(shape[2])}", flush=True)

    def step(self, wind):
        wp.launch(integrate, dim=self.count, inputs=[
            self.n, self.dx, self.dt, float(self.const["g"]), float(self.const["sigma"]),
            float(self.const["air_density"]), float(self.const["air_cp"]), float(self.const["air_k"]),
            float(self.const["ambient_k"]), wp.vec3(float(wind[0]), float(wind[1]), float(wind[2])),
            float(self.const["ground_k"]), float(self.const["vapor_ground"]), float(self.const["oxygen"]),
            float(self.const["stoich"]), self.rho, self.cp, self.conduct, self.heating,
            self.state, self.nxt, self.kind, self.radiation], device="cuda:0")
        self.state, self.nxt = self.nxt, self.state

    def read(self):
        wp.synchronize()
        state = self.state.numpy()
        if state.size != self.count * STRIDE:
            raise RuntimeError(f"Field length {state.size} is not {self.count * STRIDE}")
        return state.reshape(self.count, STRIDE), self.radiation.numpy()
